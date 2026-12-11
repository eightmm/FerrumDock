//! Opt-in, auditable PDB cleanup that drops isolated monatomic Cl/Na/K
//! spectator ions provably outside every downstream scoring interaction range.
//!
//! Experimental CPU FP64 clearance preview. [`CLEANUP_SCOPE_ID`] covers only
//! CPU FP64 atom coordinates enclosed by the declared search box and
//! Vina-family (`Vina` / `Vinardo`) finite-cutoff grids whose contributing
//! nodes lie within one cell diagonal of that box. CUDA paths (including FP32
//! grid quantization) and unrestricted direct scoring outside the search box
//! are excluded; direct evaluation needs a runtime box-enclosure guard before
//! using the derived receptor.

use super::{NativeReceptorError as Error, MAX_RECEPTOR_BYTES};
use crate::gateway::{
    parse_pdb_raw_records, AtomRecordKind, PdbAtomInfo, PdbAtomRecord, PdbDialect, PdbOtherRecord,
    PdbRecords,
};
use crate::sha256_hex;
use fd_scoring::{profile_for, ScorerProfileId, SearchBox};
use std::collections::{BTreeMap, BTreeSet};

/// Identifies the CPU FP64 box-enclosure and Vina-family finite-grid clearance domain.
pub const CLEANUP_SCOPE_ID: &str = "fd-pdb-spectator-ion-cleanup-v1";

/// Explicit CPU FP64 scope of one cleanup (CUDA and unrestricted out-of-box
/// direct scoring excluded). The caller owns enforcing box coordinate and
/// grid-node enclosure at every score site.
#[derive(Clone, Debug)]
pub struct SpectatorIonCleanupScope {
    pub search_box: SearchBox,
    /// Largest grid spacing of any downstream grid, in angstroms.
    pub max_grid_spacing_angstrom: f64,
    /// Every profile that will score the cleaned receptor.
    pub profiles: Vec<ScorerProfileId>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IonRetention {
    /// Cl/Na/K candidate within (or exactly at) the padded interaction range.
    WithinPaddedCutoff,
    NotMonatomicResidue,
    AlternateLocation,
    PartialOccupancy,
    InconsistentIdentity,
    FormalChargeMismatch,
    ConectReference,
    CrossRecordReference(String),
    TerFollows,
    MasterRecordPresent,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RemovedIon {
    pub serial: i64,
    pub line: usize,
    pub model: Option<i64>,
    pub chain: char,
    pub residue_name: String,
    pub residue_seq: i32,
    pub insertion_code: Option<char>,
    pub atom_name: String,
    /// Euclidean distance to the nearest point of the search box.
    pub box_distance_angstrom: f64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetainedIon {
    pub serial: i64,
    pub line: usize,
    pub reason: IonRetention,
}

#[derive(Clone, Debug)]
pub struct SpectatorIonCleanup {
    /// CPU FP64 enclosure and padded-grid clearance scope.
    pub scope_id: &'static str,
    pub search_box: SearchBox,
    /// Profiles supplied for the validated cleanup, in caller order.
    pub profiles: Vec<ScorerProfileId>,
    pub cleaned_bytes: Vec<u8>,
    pub original_sha256: String,
    pub derived_sha256: String,
    pub removed: Vec<RemovedIon>,
    /// Declared Cl/Na/K HETATM candidates that were kept, with the reason.
    pub retained: Vec<RetainedIon>,
    pub cutoff_angstrom: f64,
    pub max_grid_spacing_angstrom: f64,
    /// Strict lower bound on box clearance (cutoff + sqrt(3) spacing + roundoff).
    pub required_clearance_angstrom: f64,
}

type ResidueId = (char, i32, Option<char>);

fn residue_id(info: &PdbAtomInfo) -> ResidueId {
    (info.chain, info.residue_seq, info.insertion_code)
}

fn expected_charge(name: &str) -> Option<i8> {
    match name {
        "CL" => Some(-1),
        "NA" | "K" => Some(1),
        _ => None,
    }
}

fn element_symbol(name: &str) -> &'static str {
    match name {
        "CL" => "Cl",
        "NA" => "Na",
        _ => "K",
    }
}

#[derive(Default)]
struct RecordProtection<'a> {
    connected: BTreeSet<i64>,
    ter_sites: BTreeSet<ResidueId>,
    ambiguous_ter: bool,
    serials: BTreeMap<i64, &'a PdbOtherRecord>,
    sites: BTreeMap<ResidueId, &'a PdbOtherRecord>,
    names: BTreeMap<&'a str, &'a PdbOtherRecord>,
    ambiguous: Option<&'a PdbOtherRecord>,
    master: bool,
}

impl<'a> RecordProtection<'a> {
    fn from_records(records: &'a PdbRecords, bytes: &[u8]) -> Self {
        let mut protection = Self {
            connected: records
                .conect
                .iter()
                .flat_map(|c| std::iter::once(c.serial).chain(c.bonded.iter().copied()))
                .collect(),
            ..Self::default()
        };
        protection.index_terminators(records, bytes);
        for record in &records.other {
            if protection.index(record).is_none() {
                protection.ambiguous.get_or_insert(record);
            }
        }
        protection
    }

    fn index_terminators(&mut self, records: &PdbRecords, bytes: &[u8]) {
        let mut lines = bytes.split(|&b| b == b'\n').enumerate();
        let mut atoms = records.atoms.iter().peekable();
        for &line_number in &records.ter_lines {
            // Both gateway lists are in source order. Comments and blank
            // lines do not end the atom stream between terminators.
            let mut previous = None;
            while atoms.peek().is_some_and(|atom| atom.line < line_number) {
                previous = atoms.next();
            }
            if let Some(atom) = previous {
                self.ter_sites.insert(residue_id(&atom.info));
            }
            let Some((_, raw)) = lines.find(|(index, _)| index + 1 == line_number) else {
                self.ambiguous_ter = true;
                return;
            };
            let raw = raw.strip_suffix(b"\r").unwrap_or(raw);
            if raw.get(6..).unwrap_or_default().iter().all(|&b| b == b' ') {
                self.ambiguous_ter |= previous.is_none();
            } else if let Some(site) = std::str::from_utf8(raw).ok().and_then(ter_site) {
                self.ter_sites.insert(site);
            } else {
                self.ambiguous_ter = true;
            }
        }
    }

    fn protect_name(&mut self, name: &str, record: &'a PdbOtherRecord) {
        if let Some(ion) = ION_NAMES
            .into_iter()
            .find(|ion| name.eq_ignore_ascii_case(ion))
        {
            self.names.entry(ion).or_insert(record);
        }
    }

    fn index(&mut self, record: &'a PdbOtherRecord) -> Option<()> {
        let line = record.text.as_str();
        match record.name.as_str() {
            "MASTER" => self.master = true,
            "ANISOU" | "SIGATM" | "SIGUIJ" => {
                let serial = line.get(6..11)?.trim().parse().ok()?;
                self.serials.entry(serial).or_insert(record);
            }
            "LINK" => {
                // The atom name, altLoc and residue name occupy adjacent fields.
                blank_columns(line, 6, 12)?;
                blank_columns(line, 27, 42)?;
                pdb_name(line, 12, 16)?;
                pdb_name(line, 42, 46)?;
                for name_start in [17, 47] {
                    pdb_id_char(*line.as_bytes().get(name_start - 1)?)?;
                    let site = pdb_site(line, name_start, name_start + 4, name_start + 5)?;
                    self.sites.entry(site).or_insert(record);
                }
            }
            "HET" | "MODRES" | "SEQADV" => {
                let (name_start, chain_column, seq_start) = if record.name == "HET" {
                    (7, 12, 13)
                } else {
                    (12, 16, 18)
                };
                let site = pdb_site(line, name_start, chain_column, seq_start)?;
                self.sites.entry(site).or_insert(record);
            }
            "CISPEP" | "SSBOND" => {
                for name_start in [11, 25] {
                    let site = pdb_site(line, name_start, name_start + 4, name_start + 6)?;
                    self.sites.entry(site).or_insert(record);
                }
            }
            "SITE" => {
                let line_number: usize = line.get(7..10)?.trim().parse().ok()?;
                pdb_name(line, 11, 14)?;
                let count: usize = line.get(15..17)?.trim().parse().ok()?;
                let already_listed = line_number.checked_sub(1)?.checked_mul(4)?;
                let entries = count.checked_sub(already_listed)?.min(4);
                if entries == 0 {
                    return None;
                }
                for start in (18..).step_by(11).take(entries) {
                    blank_columns(line, start - 1, start)?;
                    let site = pdb_site(line, start, start + 4, start + 5)?;
                    self.sites.entry(site).or_insert(record);
                }
                // An unexpected populated slot could carry another reference.
                if line
                    .get(17 + entries * 11..)
                    .is_some_and(|tail| !tail.trim().is_empty())
                {
                    return None;
                }
            }
            "HETNAM" | "HETSYN" | "FORMUL" => {
                let start = if record.name == "FORMUL" { 12 } else { 11 };
                let name = pdb_name(line, start, start + 3)?;
                self.protect_name(name, record);
            }
            "SEQRES" => {
                blank_columns(line, 6, 7)?;
                blank_columns(line, 10, 11)?;
                blank_columns(line, 12, 13)?;
                blank_columns(line, 17, 19)?;
                pdb_id_char(*line.as_bytes().get(11)?)?;
                let number: usize = line.get(7..10)?.trim_matches(' ').parse().ok()?;
                let count: usize = line.get(13..17)?.trim_matches(' ').parse().ok()?;
                let earlier = number.checked_sub(1)?.checked_mul(13)?;
                let entries = count.checked_sub(earlier)?.min(13);
                if entries == 0 {
                    return None;
                }
                for start in (19..).step_by(4).take(entries) {
                    blank_columns(line, start - 1, start)?;
                    self.protect_name(pdb_name(line, start, start + 3)?, record);
                }
                if line
                    .get(18 + entries * 4..)
                    .is_some_and(|tail| !tail.bytes().all(|b| b == b' '))
                {
                    return None;
                }
            }
            // Legacy connectivity and residue ranges lack a supported
            // identity mapping here.
            "HYDBND" | "SLTBRG" | "DBREF" | "DBREF1" | "DBREF2" | "HELIX" | "SHEET" => {
                return None;
            }
            _ => {}
        }
        Some(())
    }

    fn retention(&self, atom: &PdbAtomRecord) -> Option<IonRetention> {
        let info = &atom.info;
        if self.connected.contains(&info.serial) {
            return Some(IonRetention::ConectReference);
        }
        if self.ambiguous_ter || self.ter_sites.contains(&residue_id(info)) {
            return Some(IonRetention::TerFollows);
        }
        if self.master {
            return Some(IonRetention::MasterRecordPresent);
        }
        [
            self.serials.get(&info.serial).copied(),
            self.sites.get(&residue_id(info)).copied(),
            self.names.get(info.residue_name.as_str()).copied(),
            self.ambiguous,
        ]
        .into_iter()
        .flatten()
        .min_by_key(|record| record.line)
        .map(|record| {
            IonRetention::CrossRecordReference(format!("{} line {}", record.name, record.line))
        })
    }
}

fn pdb_name(line: &str, start: usize, end: usize) -> Option<&str> {
    let name = line.get(start..end)?.trim_matches(' ');
    (!name.is_empty() && name.bytes().all(|b| b.is_ascii_graphic())).then_some(name)
}

fn blank_columns(line: &str, start: usize, end: usize) -> Option<()> {
    line.as_bytes()
        .get(start..end)?
        .iter()
        .all(|&b| b == b' ')
        .then_some(())
}

fn pdb_id_char(byte: u8) -> Option<char> {
    (byte == b' ' || byte.is_ascii_alphanumeric()).then_some(char::from(byte))
}

fn pdb_site(
    line: &str,
    name_start: usize,
    chain_column: usize,
    seq_start: usize,
) -> Option<ResidueId> {
    pdb_name(line, name_start, name_start + 3)?;
    blank_columns(line, name_start + 3, chain_column)?;
    blank_columns(line, chain_column + 1, seq_start)?;
    let bytes = line.as_bytes();
    let chain = pdb_id_char(*bytes.get(chain_column)?)?;
    let seq_end = seq_start + 4;
    let seq = line
        .get(seq_start..seq_end)?
        .trim_matches(' ')
        .parse()
        .ok()?;
    let insertion = pdb_id_char(bytes.get(seq_end).copied().unwrap_or(b' '))?;
    Some((chain, seq, (insertion != ' ').then_some(insertion)))
}

fn ter_site(line: &str) -> Option<ResidueId> {
    let _: i64 = line.get(6..11)?.trim_matches(' ').parse().ok()?;
    blank_columns(line, 11, 17)?;
    blank_columns(line, 27.min(line.len()), line.len())?;
    pdb_site(line, 17, 21, 22)
}

const ION_NAMES: [&str; 3] = ["CL", "NA", "K"];

fn candidate_name(atom: &PdbAtomRecord) -> Option<&'static str> {
    if atom.info.kind != AtomRecordKind::Hetatm {
        return None;
    }
    ION_NAMES
        .into_iter()
        .find(|n| atom.info.residue_name == *n || atom.info.name == *n)
}

fn classify(
    protection: &RecordProtection<'_>,
    atom: &PdbAtomRecord,
    name: &'static str,
    group_sizes: &BTreeMap<ResidueId, usize>,
) -> Option<IonRetention> {
    let info = &atom.info;
    if info.residue_name != name || info.name != name {
        return Some(IonRetention::InconsistentIdentity);
    }
    if atom.element.known().map(String::as_str) != Some(element_symbol(name)) {
        return Some(IonRetention::InconsistentIdentity);
    }
    match atom.formal_charge.known() {
        None => {}
        Some(&c) if Some(c) == expected_charge(name) => {}
        Some(_) => return Some(IonRetention::FormalChargeMismatch),
    }
    if info.altloc.is_some() {
        return Some(IonRetention::AlternateLocation);
    }
    if info.occupancy != Some(1.0) {
        return Some(IonRetention::PartialOccupancy);
    }
    if group_sizes.get(&residue_id(info)) != Some(&1) {
        return Some(IonRetention::NotMonatomicResidue);
    }
    protection.retention(atom)
}

fn clearance_threshold(search_box: &SearchBox, padded: f64, point_extent: f64) -> f64 {
    let extent = [search_box.min_corner(), search_box.max_corner()]
        .iter()
        .flat_map(|p| [p.x.abs(), p.y.abs(), p.z.abs()])
        .fold(point_extent.max(padded), f64::max);
    padded + 1e-9 + 64.0 * f64::EPSILON * extent
}

fn validate_scope(scope: &SpectatorIonCleanupScope) -> Result<(f64, f64), Error> {
    scope
        .search_box
        .validate()
        .map_err(|e| Error::Policy(format!("invalid cleanup search box: {e}")))?;
    let spacing = scope.max_grid_spacing_angstrom;
    if !spacing.is_finite() || spacing <= 0.0 {
        return Err(Error::Policy(
            "cleanup requires a finite positive grid spacing".to_owned(),
        ));
    }
    if scope.profiles.is_empty() {
        return Err(Error::Policy(
            "cleanup requires a scoring profile".to_owned(),
        ));
    }
    let cutoff = scope
        .profiles
        .iter()
        .map(|&p| profile_for(p).cutoff_angstrom())
        .fold(0.0_f64, f64::max);
    if !cutoff.is_finite() || cutoff <= 0.0 {
        return Err(Error::Policy(
            "cleanup requires a finite positive scoring cutoff".to_owned(),
        ));
    }
    Ok((cutoff, spacing))
}

/// Removes the qualifying isolated distant Cl/Na/K HETATM lines from `bytes`.
///
/// Errors leave the caller with the original source. With no removal the
/// returned bytes are the input bytes and both SHA-256 values are equal.
pub fn clean_isolated_spectator_ions(
    bytes: &[u8],
    scope: &SpectatorIonCleanupScope,
) -> Result<SpectatorIonCleanup, Error> {
    if bytes.len() > MAX_RECEPTOR_BYTES {
        return Err(Error::Limit(format!(
            "receptor input exceeds {MAX_RECEPTOR_BYTES} bytes"
        )));
    }
    let (cutoff, spacing) = validate_scope(scope)?;
    let records =
        parse_pdb_raw_records(bytes, PdbDialect::Pdb).map_err(|e| Error::Parse(e.to_string()))?;
    if !records.models.is_empty() {
        return Err(Error::Policy(
            "spectator-ion cleanup does not support MODEL records".to_owned(),
        ));
    }
    let padded = cutoff + 3.0_f64.sqrt() * spacing;

    let mut group_sizes = BTreeMap::new();
    let mut extent = 0.0_f64;
    for a in &records.atoms {
        *group_sizes.entry(residue_id(&a.info)).or_insert(0usize) += 1;
        extent = extent.max(
            a.position
                .x
                .abs()
                .max(a.position.y.abs())
                .max(a.position.z.abs()),
        );
    }
    let threshold = clearance_threshold(&scope.search_box, padded, extent);
    if !threshold.is_finite() {
        return Err(Error::Policy(
            "cleanup clearance bound overflowed".to_owned(),
        ));
    }
    let protection = RecordProtection::from_records(&records, bytes);

    let mut removed = Vec::new();
    let mut retained = Vec::new();
    for atom in &records.atoms {
        let Some(name) = candidate_name(atom) else {
            continue;
        };
        let info = &atom.info;
        let keep = |reason| RetainedIon {
            serial: info.serial,
            line: atom.line,
            reason,
        };
        if let Some(reason) = classify(&protection, atom, name, &group_sizes) {
            retained.push(keep(reason));
            continue;
        }
        let delta = atom.position - scope.search_box.clamp(atom.position);
        let distance = delta.x.hypot(delta.y).hypot(delta.z);
        if !distance.is_finite() {
            return Err(Error::Policy(format!(
                "cleanup box distance overflowed at source line {}",
                atom.line
            )));
        }
        if distance <= threshold {
            retained.push(keep(IonRetention::WithinPaddedCutoff));
            continue;
        }
        removed.push(RemovedIon {
            serial: info.serial,
            line: atom.line,
            model: info.model,
            chain: info.chain,
            residue_name: info.residue_name.clone(),
            residue_seq: info.residue_seq,
            insertion_code: info.insertion_code,
            atom_name: info.name.clone(),
            box_distance_angstrom: distance,
        });
    }

    let cleaned_bytes = if removed.is_empty() {
        bytes.to_vec()
    } else {
        let mut out = Vec::with_capacity(bytes.len());
        for (index, line) in bytes.split_inclusive(|&b| b == b'\n').enumerate() {
            if removed
                .binary_search_by_key(&(index + 1), |r| r.line)
                .is_err()
            {
                out.extend_from_slice(line);
            }
        }
        out
    };
    let derived_sha256 = sha256_hex(&cleaned_bytes);
    if !removed.is_empty() {
        verify_derived(&records, &cleaned_bytes, &removed, &derived_sha256)?;
    }
    Ok(SpectatorIonCleanup {
        scope_id: CLEANUP_SCOPE_ID,
        search_box: scope.search_box,
        profiles: scope.profiles.clone(),
        cleaned_bytes,
        original_sha256: records.source_sha256,
        derived_sha256,
        removed,
        retained,
        cutoff_angstrom: cutoff,
        max_grid_spacing_angstrom: spacing,
        required_clearance_angstrom: threshold,
    })
}

/// Reparses the derived source and checks that exactly the receipted atoms are
/// gone while every other atom, CONECT, TER and annotation survives intact.
fn verify_derived(
    original: &PdbRecords,
    cleaned: &[u8],
    removed: &[RemovedIon],
    derived_sha256: &str,
) -> Result<(), Error> {
    let fail = |m: &str| Error::Parse(format!("derived source verification failed: {m}"));
    let derived =
        parse_pdb_raw_records(cleaned, PdbDialect::Pdb).map_err(|e| Error::Parse(e.to_string()))?;
    if derived.source_sha256 != derived_sha256 {
        return Err(fail("source digest mismatch"));
    }
    let kept: Vec<&PdbAtomRecord> = original
        .atoms
        .iter()
        .filter(|a| removed.binary_search_by_key(&a.line, |r| r.line).is_err())
        .collect();
    if kept.len() != derived.atoms.len()
        || kept.iter().zip(&derived.atoms).any(|(a, b)| {
            a.info != b.info
                || a.position != b.position
                || a.element != b.element
                || a.formal_charge != b.formal_charge
        })
    {
        return Err(fail("retained atoms differ"));
    }
    fn conect_identity(c: &crate::gateway::PdbConect) -> (Option<i64>, i64, &[i64]) {
        (c.model, c.serial, &c.bonded)
    }
    if !derived
        .conect
        .iter()
        .map(conect_identity)
        .eq(original.conect.iter().map(conect_identity))
        || !derived.ter_lines.iter().copied().eq(original
            .ter_lines
            .iter()
            .map(|&line| derived_line(line, removed)))
        || derived.end_line != original.end_line.map(|line| derived_line(line, removed))
        || !derived
            .other
            .iter()
            .map(|r| &r.text)
            .eq(original.other.iter().map(|r| &r.text))
    {
        return Err(fail("non-atom records changed"));
    }
    Ok(())
}

fn derived_line(original_line: usize, removed: &[RemovedIon]) -> usize {
    original_line - removed.partition_point(|ion| ion.line < original_line)
}
