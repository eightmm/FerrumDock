//! Stratified decoy pose dataset builder (P2 #24).
//!
//! Given a reference (crystal) pose and docking candidates, select a bounded
//! number of decoys per RMSD bin or per relative-energy bin, then write SDF,
//! JSONL and a manifest with full provenance.
//!
//! * RMSD is heavy-atom RMSD in the fixed receptor frame to the reference,
//!   using the caller's metric (symmetry-aware when supplied).
//! * Energy bins are relative to the lowest `search_objective` among the
//!   eligible candidates of this build. Labels are the pinned profile's
//!   physics-based scores, not binding affinities.
//! * A bin that cannot be filled is reported as a [`BinShortfall`]. Nothing
//!   is padded, duplicated, jittered or synthesized.
//! * Atom order is the caller's order; nothing is reordered, added or removed.
//!
//! Selection is deterministic: candidates in a bin are visited in an order
//! keyed by `(SplitMix64(seed, candidate_id), candidate_id)`; a candidate is
//! taken if its heavy-atom RMSD to every decoy already taken in that bin is at
//! least `min_pairwise_rmsd`.

use crate::mc_search::{CandidatePose, SplitMix64};
use crate::rmsd::{compute_rmsd, RmsdError, RmsdMetric};
use fd_core::Vec3;
use std::collections::BTreeSet;
use std::fmt::{self, Write as _};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

pub const DECOY_SCHEMA: &str = "fd-decoy/1";
pub const MANIFEST_SCHEMA: &str = "fd-decoy-manifest/1";
pub const SDF_FILE: &str = "decoys.sdf";
pub const JSONL_FILE: &str = "decoys.jsonl";
pub const MANIFEST_FILE: &str = "manifest.json";
pub const PUBLISH_LOCK_FILE: &str = ".fd-decoy-publish.lock";
/// SDF V2000 count fields are three digits wide.
const SDF_MAX_COUNT: usize = 999;
/// SDF V2000 coordinate fields are `10.4`: keep values representable.
const SDF_MAX_ABS_COORD: f64 = 9999.0;

// ------------------------------------------------------------------ config

/// `[lo, hi)` heavy-atom RMSD to the reference, in angstroms. `hi` may be
/// `f64::INFINITY` for an open-ended bin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RmsdBin {
    pub lo: f64,
    pub hi: f64,
}

/// `[lo, hi)` kcal/mol above the best eligible candidate's `search_objective`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnergyBin {
    pub lo_kcal: f64,
    pub hi_kcal: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum StratifyBy {
    Rmsd(Vec<RmsdBin>),
    Energy(Vec<EnergyBin>),
}

impl StratifyBy {
    fn intervals(&self) -> Vec<(f64, f64)> {
        match self {
            Self::Rmsd(b) => b.iter().map(|b| (b.lo, b.hi)).collect(),
            Self::Energy(b) => b.iter().map(|b| (b.lo_kcal, b.hi_kcal)).collect(),
        }
    }

    pub fn validate(&self) -> Result<(), DatasetError> {
        let iv = self.intervals();
        if iv.is_empty() {
            return Err(DatasetError::InvalidBins("at least one bin is required"));
        }
        for &(lo, hi) in &iv {
            if !lo.is_finite() || lo < 0.0 || hi.is_nan() || hi <= lo {
                return Err(DatasetError::InvalidBins(
                    "each bin needs finite lo >= 0 and hi > lo (hi may be +infinity)",
                ));
            }
        }
        for w in iv.windows(2) {
            if w[0].1 > w[1].0 {
                return Err(DatasetError::InvalidBins(
                    "bins must be sorted ascending and disjoint",
                ));
            }
        }
        Ok(())
    }

    fn bin_of(&self, value: f64) -> Option<usize> {
        self.intervals()
            .iter()
            .position(|&(lo, hi)| value >= lo && value < hi)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatasetConfig {
    /// Maximum decoys taken per bin.
    pub per_bin: usize,
    pub stratify: StratifyBy,
    /// Minimum heavy-atom RMSD between two decoys of the same bin; `0.0`
    /// disables the constraint.
    pub min_pairwise_rmsd: f64,
    pub require_feasible: bool,
    pub rmsd_metric: RmsdMetric,
    pub seed: u64,
}

impl DatasetConfig {
    pub fn validate(&self) -> Result<(), DatasetError> {
        if self.per_bin == 0 {
            return Err(DatasetError::InvalidConfig("per_bin must be positive"));
        }
        if !self.min_pairwise_rmsd.is_finite() || self.min_pairwise_rmsd < 0.0 {
            return Err(DatasetError::InvalidConfig(
                "min_pairwise_rmsd must be finite and non-negative",
            ));
        }
        self.stratify.validate()
    }
}

// ------------------------------------------------------------------- input

/// Elements, bonds, formal charges and isotopes for the SDF V2000 writer, in
/// the same atom order as every coordinate list. Bond orders are 1..=3.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LigandTopology {
    pub elements: Vec<String>,
    pub bonds: Vec<(usize, usize, u8)>,
    /// Per-atom formal charge in `-15..=15` (`0` = neutral).
    pub formal_charges: Vec<i8>,
    /// Per-atom mass number (`0` = natural isotope abundance; `1..=999` writes `M  ISO`).
    pub isotopes: Vec<u16>,
}

/// Everything needed to reproduce and audit a dataset. String fields must be
/// single-line and free of control characters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunProvenance {
    pub complex_id: String,
    pub scorer_profile: String,
    /// For example `mc-chains@1`.
    pub strategy: String,
    pub backend: String,
    pub search_seed: u64,
    /// 64 lowercase hex digits.
    pub request_digest: String,
    pub kernel_digest: Option<String>,
    pub input_digests: Vec<(String, String)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecoyInput {
    pub reference_atom_coords: Vec<Vec3>,
    /// Indices into every atom-coordinate list used for RMSD.
    pub heavy_indices: Vec<usize>,
    pub topology: LigandTopology,
    pub provenance: RunProvenance,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecoyCandidate {
    pub candidate_id: u64,
    pub chain_id: usize,
    pub proposal_index: usize,
    pub atom_coords: Vec<Vec3>,
    pub intermolecular: f64,
    pub intramolecular: f64,
    pub search_objective: f64,
    pub feasible: bool,
}

impl From<&CandidatePose> for DecoyCandidate {
    fn from(c: &CandidatePose) -> Self {
        Self {
            candidate_id: c.candidate_id,
            chain_id: c.chain_id,
            proposal_index: c.proposal_index,
            atom_coords: c.atom_coords.clone(),
            intermolecular: c.energy.intermolecular,
            intramolecular: c.energy.intramolecular,
            search_objective: c.energy.search_objective,
            feasible: c.feasible,
        }
    }
}

// ------------------------------------------------------------------ output

#[derive(Clone, Debug, PartialEq)]
pub struct DecoyRecord {
    pub complex_id: String,
    pub decoy_id: String,
    pub candidate_id: u64,
    pub bin_index: usize,
    pub rmsd_to_reference: f64,
    pub rmsd_metric: &'static str,
    pub rmsd_exact: bool,
    pub relative_energy_kcal: f64,
    pub search_objective: f64,
    pub intermolecular: f64,
    pub intramolecular: f64,
    pub feasible: bool,
    /// SHA-256 of the exact atom coordinates (see [`coords_sha256`]).
    pub coords_sha256: String,
    pub provenance: RunProvenance,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Decoy {
    pub record: DecoyRecord,
    pub atom_coords: Vec<Vec3>,
}

/// A bin that holds fewer decoys than requested. `eligible` counts the
/// candidates that landed in the bin before the pairwise filter, so a reader
/// can tell "too few candidates" from "too similar to each other".
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinShortfall {
    pub bin_index: usize,
    pub requested: usize,
    pub found: usize,
    pub eligible: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecoyBuild {
    pub decoys: Vec<Decoy>,
    pub shortfalls: Vec<BinShortfall>,
    /// Eligible candidates outside every bin.
    pub unbinned: usize,
    pub excluded_infeasible: usize,
    /// Bit-identical coordinate duplicates dropped (lowest candidate id kept).
    pub duplicate_coordinates_dropped: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManifestFile {
    pub name: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DatasetManifest {
    pub record_count: usize,
    pub files: Vec<ManifestFile>,
}

#[derive(Debug)]
pub enum DatasetError {
    InvalidConfig(&'static str),
    InvalidBins(&'static str),
    InvalidField(&'static str),
    /// A candidate's atom count differs from the reference.
    AtomCountMismatch {
        candidate_id: u64,
        expected: usize,
        actual: usize,
    },
    NonFinite {
        candidate_id: Option<u64>,
        what: &'static str,
    },
    DuplicateCandidateId(u64),
    Rmsd(RmsdError),
    /// `manifest.json` exists and `overwrite` was not requested.
    AlreadyExists,
    /// Another writer holds [`PUBLISH_LOCK_FILE`], or an unclean kill left it
    /// behind. Call [`clear_publish_lock`] only after verifying no writer runs.
    PublishLocked,
    Io(io::Error),
}

impl fmt::Display for DatasetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "decoy dataset error: {self:?}")
    }
}

impl std::error::Error for DatasetError {}

impl From<RmsdError> for DatasetError {
    fn from(e: RmsdError) -> Self {
        Self::Rmsd(e)
    }
}

impl From<io::Error> for DatasetError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

// --------------------------------------------------------------- validation

fn check_text(s: &str, what: &'static str) -> Result<(), DatasetError> {
    if s.is_empty() || s.chars().any(char::is_control) {
        return Err(DatasetError::InvalidField(what));
    }
    Ok(())
}

const ELEMENT_SYMBOLS: [&str; 118] = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl",
    "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As",
    "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In",
    "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
    "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl",
    "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk",
    "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh",
    "Fl", "Mc", "Lv", "Ts", "Og",
];

fn is_hex64(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

impl RunProvenance {
    pub fn validate(&self) -> Result<(), DatasetError> {
        check_text(&self.complex_id, "complex_id")?;
        check_text(&self.scorer_profile, "scorer_profile")?;
        check_text(&self.strategy, "strategy")?;
        check_text(&self.backend, "backend")?;
        if !is_hex64(&self.request_digest) {
            return Err(DatasetError::InvalidField("request_digest"));
        }
        if let Some(k) = &self.kernel_digest {
            if !is_hex64(k) {
                return Err(DatasetError::InvalidField("kernel_digest"));
            }
        }
        for (name, digest) in &self.input_digests {
            check_text(name, "input_digests name")?;
            if !is_hex64(digest) {
                return Err(DatasetError::InvalidField("input_digests digest"));
            }
        }
        Ok(())
    }
}

impl DecoyInput {
    pub fn validate(&self) -> Result<(), DatasetError> {
        self.provenance.validate()?;
        let n = self.reference_atom_coords.len();
        if n == 0 || n > SDF_MAX_COUNT {
            return Err(DatasetError::InvalidField(
                "reference atom count must be 1..=999",
            ));
        }
        check_coords(&self.reference_atom_coords, None, "reference coordinates")?;
        if self.heavy_indices.is_empty() || self.heavy_indices.iter().any(|&i| i >= n) {
            return Err(DatasetError::InvalidField(
                "heavy_indices must be non-empty and in range",
            ));
        }
        let unique: BTreeSet<_> = self.heavy_indices.iter().collect();
        if unique.len() != self.heavy_indices.len() {
            return Err(DatasetError::InvalidField("heavy_indices must be unique"));
        }
        let t = &self.topology;
        if t.elements.len() != n {
            return Err(DatasetError::InvalidField(
                "topology element count must equal atom count",
            ));
        }
        for e in &t.elements {
            if !ELEMENT_SYMBOLS.contains(&e.as_str()) {
                return Err(DatasetError::InvalidField("element symbol"));
            }
        }
        if t.formal_charges.len() != n {
            return Err(DatasetError::InvalidField(
                "topology formal_charges length must equal atom count",
            ));
        }
        if t.formal_charges.iter().any(|&q| !(-15..=15).contains(&q)) {
            return Err(DatasetError::InvalidField(
                "formal charge exceeds SDF V2000 range -15..=15",
            ));
        }
        if t.isotopes.len() != n {
            return Err(DatasetError::InvalidField(
                "topology isotopes length must equal atom count",
            ));
        }
        if t.isotopes.iter().any(|&iso| iso > 999) {
            return Err(DatasetError::InvalidField(
                "isotope exceeds SDF V2000 width 0..=999",
            ));
        }
        if t.bonds.len() > SDF_MAX_COUNT {
            return Err(DatasetError::InvalidField("bond count must be <= 999"));
        }
        for &(a, b, order) in &t.bonds {
            if a >= n || b >= n || a == b || !(1..=3).contains(&order) {
                return Err(DatasetError::InvalidField("bond endpoint or order"));
            }
        }
        Ok(())
    }
}

fn check_coords(
    coords: &[Vec3],
    candidate_id: Option<u64>,
    what: &'static str,
) -> Result<(), DatasetError> {
    for c in coords {
        if !c.is_finite() {
            return Err(DatasetError::NonFinite { candidate_id, what });
        }
        if c.x.abs() >= SDF_MAX_ABS_COORD
            || c.y.abs() >= SDF_MAX_ABS_COORD
            || c.z.abs() >= SDF_MAX_ABS_COORD
        {
            return Err(DatasetError::InvalidField(
                "coordinate magnitude exceeds the SDF field width",
            ));
        }
    }
    Ok(())
}

// ------------------------------------------------------------------- build

/// Select stratified decoys. See the module docs for the exact rules.
pub fn build_decoys(
    input: &DecoyInput,
    candidates: &[DecoyCandidate],
    cfg: &DatasetConfig,
) -> Result<DecoyBuild, DatasetError> {
    cfg.validate()?;
    input.validate()?;
    let n_atoms = input.reference_atom_coords.len();

    let mut seen_ids = BTreeSet::new();
    for c in candidates {
        if !seen_ids.insert(c.candidate_id) {
            return Err(DatasetError::DuplicateCandidateId(c.candidate_id));
        }
        if c.atom_coords.len() != n_atoms {
            return Err(DatasetError::AtomCountMismatch {
                candidate_id: c.candidate_id,
                expected: n_atoms,
                actual: c.atom_coords.len(),
            });
        }
        check_coords(
            &c.atom_coords,
            Some(c.candidate_id),
            "candidate coordinates",
        )?;
        for v in [c.intermolecular, c.intramolecular, c.search_objective] {
            if !v.is_finite() {
                return Err(DatasetError::NonFinite {
                    candidate_id: Some(c.candidate_id),
                    what: "candidate energy",
                });
            }
        }
    }

    let mut excluded_infeasible = 0;
    let mut pool: Vec<(&DecoyCandidate, String)> = Vec::new();
    for c in candidates {
        if cfg.require_feasible && !c.feasible {
            excluded_infeasible += 1;
            continue;
        }
        pool.push((c, coords_sha256(&c.atom_coords)));
    }
    // Identical coordinates carry no new information: keep the lowest id.
    pool.sort_by(|a, b| a.1.cmp(&b.1).then(a.0.candidate_id.cmp(&b.0.candidate_id)));
    let before = pool.len();
    pool.dedup_by(|later, kept| later.1 == kept.1);
    let duplicate_coordinates_dropped = before - pool.len();

    let bins = cfg.stratify.intervals();
    let mut shortfalls = Vec::new();
    let mut decoys = Vec::new();
    let mut unbinned = 0;

    let best = pool
        .iter()
        .map(|(c, _)| c.search_objective + 0.0)
        .min_by(|a, b| a.total_cmp(b));
    let Some(best) = best else {
        for bin_index in 0..bins.len() {
            shortfalls.push(BinShortfall {
                bin_index,
                requested: cfg.per_bin,
                found: 0,
                eligible: 0,
            });
        }
        return Ok(DecoyBuild {
            decoys,
            shortfalls,
            unbinned,
            excluded_infeasible,
            duplicate_coordinates_dropped,
        });
    };

    struct Scored<'a> {
        cand: &'a DecoyCandidate,
        sha: String,
        rmsd: f64,
        exact: bool,
        metric: &'static str,
        rel_energy: f64,
        heavy: Vec<Vec3>,
    }
    let heavy_of =
        |coords: &[Vec3]| -> Vec<Vec3> { input.heavy_indices.iter().map(|&i| coords[i]).collect() };
    let ref_heavy = heavy_of(&input.reference_atom_coords);

    let mut per_bin: Vec<Vec<Scored>> = (0..bins.len()).map(|_| Vec::new()).collect();
    for (cand, sha) in pool {
        let heavy = heavy_of(&cand.atom_coords);
        let m = compute_rmsd(&ref_heavy, &heavy, &cfg.rmsd_metric)?;
        let rel = (cand.search_objective + 0.0) - best;
        let key = match &cfg.stratify {
            StratifyBy::Rmsd(_) => m.rmsd_angstrom,
            StratifyBy::Energy(_) => rel,
        };
        match cfg.stratify.bin_of(key) {
            Some(b) => per_bin[b].push(Scored {
                cand,
                sha,
                rmsd: m.rmsd_angstrom,
                exact: m.exact,
                metric: m.metric_name,
                rel_energy: rel,
                heavy,
            }),
            None => unbinned += 1,
        }
    }

    for (bin_index, mut members) in per_bin.into_iter().enumerate() {
        let eligible = members.len();
        members.sort_by_key(|s| {
            let id = s.cand.candidate_id;
            (
                SplitMix64::new(cfg.seed ^ id.rotate_left(32)).next_u64(),
                id,
            )
        });
        let mut taken: Vec<Scored> = Vec::new();
        for s in members {
            if taken.len() == cfg.per_bin {
                break;
            }
            let mut separated = true;
            for t in &taken {
                let d = compute_rmsd(&t.heavy, &s.heavy, &cfg.rmsd_metric)?.rmsd_angstrom;
                if d < cfg.min_pairwise_rmsd {
                    separated = false;
                    break;
                }
            }
            if separated {
                taken.push(s);
            }
        }
        if taken.len() < cfg.per_bin {
            shortfalls.push(BinShortfall {
                bin_index,
                requested: cfg.per_bin,
                found: taken.len(),
                eligible,
            });
        }
        for s in taken {
            let c = s.cand;
            decoys.push(Decoy {
                record: DecoyRecord {
                    complex_id: input.provenance.complex_id.clone(),
                    decoy_id: format!(
                        "{}-b{bin_index:02}-{:08}",
                        input.provenance.complex_id, c.candidate_id
                    ),
                    candidate_id: c.candidate_id,
                    bin_index,
                    rmsd_to_reference: s.rmsd,
                    rmsd_metric: s.metric,
                    rmsd_exact: s.exact,
                    relative_energy_kcal: s.rel_energy,
                    search_objective: c.search_objective,
                    intermolecular: c.intermolecular,
                    intramolecular: c.intramolecular,
                    feasible: c.feasible,
                    coords_sha256: s.sha,
                    provenance: input.provenance.clone(),
                },
                atom_coords: c.atom_coords.clone(),
            });
        }
    }

    Ok(DecoyBuild {
        decoys,
        shortfalls,
        unbinned,
        excluded_infeasible,
        duplicate_coordinates_dropped,
    })
}

/// Pairs `(coords_sha256, complex_ids)` where bit-identical coordinates appear
/// under more than one complex. A dataset assembled from several complexes
/// should have none.
pub fn find_coordinate_collisions(records: &[DecoyRecord]) -> Vec<(String, Vec<String>)> {
    let mut by_sha: std::collections::BTreeMap<&str, BTreeSet<&str>> = Default::default();
    for r in records {
        by_sha
            .entry(&r.coords_sha256)
            .or_default()
            .insert(&r.complex_id);
    }
    by_sha
        .into_iter()
        .filter(|(_, ids)| ids.len() > 1)
        .map(|(sha, ids)| (sha.to_string(), ids.into_iter().map(String::from).collect()))
        .collect()
}

// ------------------------------------------------------------------ writing

fn json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Finite floats only (checked at build time); Rust's shortest round-trip
/// form never uses an exponent, so it is valid JSON.
fn json_f64(out: &mut String, v: f64) {
    let _ = write!(out, "{v}");
}

fn record_json(r: &DecoyRecord) -> String {
    let mut s = String::from("{");
    let field = |s: &mut String, key: &str, first: bool| {
        if !first {
            s.push(',');
        }
        json_str(s, key);
        s.push(':');
    };
    field(&mut s, "schema", true);
    json_str(&mut s, DECOY_SCHEMA);
    for (k, v) in [
        ("complex_id", r.complex_id.as_str()),
        ("decoy_id", r.decoy_id.as_str()),
    ] {
        field(&mut s, k, false);
        json_str(&mut s, v);
    }
    field(&mut s, "candidate_id", false);
    let _ = write!(s, "{}", r.candidate_id);
    field(&mut s, "bin_index", false);
    let _ = write!(s, "{}", r.bin_index);
    for (k, v) in [
        ("rmsd_to_reference", r.rmsd_to_reference),
        ("relative_energy_kcal", r.relative_energy_kcal),
        ("search_objective", r.search_objective),
        ("intermolecular", r.intermolecular),
        ("intramolecular", r.intramolecular),
    ] {
        field(&mut s, k, false);
        json_f64(&mut s, v);
    }
    field(&mut s, "rmsd_metric", false);
    json_str(&mut s, r.rmsd_metric);
    field(&mut s, "rmsd_exact", false);
    s.push_str(if r.rmsd_exact { "true" } else { "false" });
    field(&mut s, "feasible", false);
    s.push_str(if r.feasible { "true" } else { "false" });
    field(&mut s, "coords_sha256", false);
    json_str(&mut s, &r.coords_sha256);
    let p = &r.provenance;
    for (k, v) in [
        ("scorer_profile", p.scorer_profile.as_str()),
        ("strategy", p.strategy.as_str()),
        ("backend", p.backend.as_str()),
        ("request_digest", p.request_digest.as_str()),
    ] {
        field(&mut s, k, false);
        json_str(&mut s, v);
    }
    field(&mut s, "search_seed", false);
    let _ = write!(s, "{}", p.search_seed);
    field(&mut s, "kernel_digest", false);
    match &p.kernel_digest {
        Some(k) => json_str(&mut s, k),
        None => s.push_str("null"),
    }
    field(&mut s, "input_digests", false);
    s.push('{');
    for (i, (name, d)) in p.input_digests.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        json_str(&mut s, name);
        s.push(':');
        json_str(&mut s, d);
    }
    s.push_str("}}");
    s
}

fn sdf_atom_charge_code(q: i8) -> u8 {
    match q {
        3 => 1,
        2 => 2,
        1 => 3,
        -1 => 5,
        -2 => 6,
        -3 => 7,
        _ => 0,
    }
}

fn write_sdf_property_chunks(out: &mut String, tag: &str, entries: &[(usize, i32)]) {
    for chunk in entries.chunks(8) {
        let _ = write!(out, "M  {tag}{:>3}", chunk.len());
        for &(atom_1based, value) in chunk {
            let _ = write!(out, " {atom_1based:>3} {value:>3}");
        }
        let _ = writeln!(out);
    }
}

fn sdf_block(d: &Decoy, topo: &LigandTopology) -> String {
    let r = &d.record;
    let mut s = String::new();
    let _ = writeln!(s, "{}", r.decoy_id);
    let _ = writeln!(s, "  fd-optim decoy_dataset {DECOY_SCHEMA}");
    let _ = writeln!(s);
    let _ = writeln!(
        s,
        "{:3}{:3}  0  0  0  0  0  0  0  0999 V2000",
        d.atom_coords.len(),
        topo.bonds.len()
    );
    let mut chg_entries = Vec::new();
    let mut iso_entries = Vec::new();
    for (idx, ((c, el), (&q, &iso))) in d
        .atom_coords
        .iter()
        .zip(&topo.elements)
        .zip(topo.formal_charges.iter().zip(&topo.isotopes))
        .enumerate()
    {
        let chg_code = sdf_atom_charge_code(q);
        let _ = writeln!(
            s,
            "{:10.4}{:10.4}{:10.4} {:<3} 0{:3}  0  0  0  0  0  0  0  0  0  0",
            c.x, c.y, c.z, el, chg_code
        );
        if q != 0 {
            chg_entries.push((idx + 1, i32::from(q)));
        }
        if iso != 0 {
            iso_entries.push((idx + 1, i32::from(iso)));
        }
    }
    for &(a, b, order) in &topo.bonds {
        let _ = writeln!(s, "{:3}{:3}{:3}  0", a + 1, b + 1, order);
    }
    write_sdf_property_chunks(&mut s, "CHG", &chg_entries);
    write_sdf_property_chunks(&mut s, "ISO", &iso_entries);
    let _ = writeln!(s, "M  END");
    let mut tag = |name: &str, value: String| {
        let _ = writeln!(s, "> <{name}>\n{value}\n");
    };
    tag("decoy_id", r.decoy_id.clone());
    tag("complex_id", r.complex_id.clone());
    tag("candidate_id", r.candidate_id.to_string());
    tag("bin_index", r.bin_index.to_string());
    tag("rmsd_to_reference", r.rmsd_to_reference.to_string());
    tag("rmsd_metric", r.rmsd_metric.to_string());
    tag("relative_energy_kcal", r.relative_energy_kcal.to_string());
    tag("search_objective", r.search_objective.to_string());
    tag("intermolecular", r.intermolecular.to_string());
    tag("intramolecular", r.intramolecular.to_string());
    tag("feasible", r.feasible.to_string());
    tag("coords_sha256", r.coords_sha256.clone());
    tag("scorer_profile", r.provenance.scorer_profile.clone());
    tag("strategy", r.provenance.strategy.clone());
    tag("request_digest", r.provenance.request_digest.clone());
    if let Some(k) = &r.provenance.kernel_digest {
        tag("kernel_digest", k.clone());
    }
    let _ = writeln!(s, "$$$$");
    s
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), DatasetError> {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let name = path
        .file_name()
        .ok_or(DatasetError::InvalidField("path"))?
        .to_string_lossy()
        .into_owned();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!(".{name}.tmp-{}-{nanos}-{seq}", std::process::id()));
    let mut f = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
    let result = (|| -> Result<(), DatasetError> {
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp, path)?;
        File::open(dir)?.sync_all()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

struct PublishLock(PathBuf);

impl Drop for PublishLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn acquire_publish_lock(dir: &Path) -> Result<PublishLock, DatasetError> {
    let lock_path = dir.join(PUBLISH_LOCK_FILE);
    match OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&lock_path)
    {
        Ok(mut f) => {
            let _ = writeln!(f, "{}", std::process::id());
            Ok(PublishLock(lock_path))
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Err(DatasetError::PublishLocked),
        Err(e) => Err(e.into()),
    }
}

/// Remove a leftover [`PUBLISH_LOCK_FILE`] left behind by an unclean process
/// termination (`SIGKILL`, OOM, or Slurm preemption).
///
/// Only call this after confirming no active writer is running against `dir`.
pub fn clear_publish_lock(dir: &Path) -> Result<bool, DatasetError> {
    match fs::remove_file(dir.join(PUBLISH_LOCK_FILE)) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e.into()),
    }
}

/// Write `decoys.sdf`, `decoys.jsonl` and, last, `manifest.json` into `dir`.
///
/// Acquires an exclusive [`PUBLISH_LOCK_FILE`] (`O_CREAT | O_EXCL`) inside
/// `dir` so concurrent writers never interleave data files and manifests;
/// contention fails closed with [`DatasetError::PublishLocked`] regardless of
/// `overwrite`. If a writer is killed uncleanly without running `Drop`,
/// [`PUBLISH_LOCK_FILE`] stays in place and must be removed explicitly (or via
/// [`clear_publish_lock`]) once no live writer remains. If `manifest.json`
/// already exists, returns [`DatasetError::AlreadyExists`] unless `overwrite`
/// is set; with `overwrite`, removes the old manifest first so an interrupted
/// rewrite leaves no stale manifest. The manifest is written last and atomically.
pub fn write_dataset(
    dir: &Path,
    input: &DecoyInput,
    build: &DecoyBuild,
    overwrite: bool,
) -> Result<DatasetManifest, DatasetError> {
    input.validate()?;
    for d in &build.decoys {
        if d.atom_coords.len() != input.reference_atom_coords.len()
            || d.record.provenance != input.provenance
            || !is_hex64(&d.record.coords_sha256)
            || coords_sha256(&d.atom_coords) != d.record.coords_sha256
        {
            return Err(DatasetError::InvalidField(
                "decoy does not match the dataset input",
            ));
        }
        check_coords(
            &d.atom_coords,
            Some(d.record.candidate_id),
            "decoy coordinates",
        )?;
    }
    fs::create_dir_all(dir)?;
    let _lock = acquire_publish_lock(dir)?;
    let manifest_path = dir.join(MANIFEST_FILE);
    if manifest_path.exists() {
        if !overwrite {
            return Err(DatasetError::AlreadyExists);
        }
        fs::remove_file(&manifest_path)?;
    }

    let sdf: String = build
        .decoys
        .iter()
        .map(|d| sdf_block(d, &input.topology))
        .collect();
    let mut jsonl = String::new();
    for d in &build.decoys {
        jsonl.push_str(&record_json(&d.record));
        jsonl.push('\n');
    }
    write_atomic(&dir.join(SDF_FILE), sdf.as_bytes())?;
    write_atomic(&dir.join(JSONL_FILE), jsonl.as_bytes())?;
    let files = vec![
        ManifestFile {
            name: SDF_FILE.into(),
            bytes: sdf.len() as u64,
            sha256: sha256_hex(sdf.as_bytes()),
        },
        ManifestFile {
            name: JSONL_FILE.into(),
            bytes: jsonl.len() as u64,
            sha256: sha256_hex(jsonl.as_bytes()),
        },
    ];

    let p = &input.provenance;
    let mut m = String::from("{\n  \"schema\": ");
    json_str(&mut m, MANIFEST_SCHEMA);
    m.push_str(",\n  \"decoy_schema\": ");
    json_str(&mut m, DECOY_SCHEMA);
    for (k, v) in [
        ("complex_id", p.complex_id.as_str()),
        ("scorer_profile", p.scorer_profile.as_str()),
        ("strategy", p.strategy.as_str()),
        ("backend", p.backend.as_str()),
        ("request_digest", p.request_digest.as_str()),
    ] {
        let _ = write!(m, ",\n  \"{k}\": ");
        json_str(&mut m, v);
    }
    let _ = write!(
        m,
        ",\n  \"search_seed\": {},\n  \"record_count\": {},\n  \"unbinned\": {},\n  \"excluded_infeasible\": {},\n  \"duplicate_coordinates_dropped\": {},\n  \"shortfalls\": [",
        p.search_seed,
        build.decoys.len(),
        build.unbinned,
        build.excluded_infeasible,
        build.duplicate_coordinates_dropped
    );
    for (i, s) in build.shortfalls.iter().enumerate() {
        let _ = write!(
            m,
            "{}{{\"bin_index\": {}, \"requested\": {}, \"found\": {}, \"eligible\": {}}}",
            if i > 0 { ", " } else { "" },
            s.bin_index,
            s.requested,
            s.found,
            s.eligible
        );
    }
    m.push_str("],\n  \"files\": [");
    for (i, f) in files.iter().enumerate() {
        m.push_str(if i > 0 { ",\n    " } else { "\n    " });
        m.push_str("{\"name\": ");
        json_str(&mut m, &f.name);
        let _ = write!(
            m,
            ", \"bytes\": {}, \"sha256\": \"{}\"}}",
            f.bytes, f.sha256
        );
    }
    m.push_str("\n  ]\n}\n");
    write_atomic(&manifest_path, m.as_bytes())?;
    if let Ok(d) = File::open(dir) {
        let _ = d.sync_all();
    }
    Ok(DatasetManifest {
        record_count: build.decoys.len(),
        files,
    })
}

// --------------------------------------------------------------- SHA-256

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Lowercase-hex SHA-256 (FIPS 180-4). Private to this module: the crate has
/// no shared hashing module in this change set.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&((data.len() as u64).wrapping_mul(8)).to_be_bytes());
    for block in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(v);
        }
    }
    h.iter().fold(String::with_capacity(64), |mut out, w| {
        let _ = write!(out, "{w:08x}");
        out
    })
}

/// SHA-256 over `"fd-decoy-coords/1\0" | atom_count u64 LE | x,y,z f64 LE bits`
/// with `-0.0` canonicalized to `0.0`. Hashes the exact coordinates, not the
/// 4-decimal values stored in the SDF.
pub fn coords_sha256(coords: &[Vec3]) -> String {
    let mut buf = Vec::with_capacity(24 + coords.len() * 24);
    buf.extend_from_slice(b"fd-decoy-coords/1\0");
    buf.extend_from_slice(&(coords.len() as u64).to_le_bytes());
    for c in coords {
        for v in [c.x, c.y, c.z] {
            buf.extend_from_slice(&(v + 0.0).to_bits().to_le_bytes());
        }
    }
    sha256_hex(&buf)
}
