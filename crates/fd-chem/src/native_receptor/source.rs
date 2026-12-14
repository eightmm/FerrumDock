//! Strict PDB and mmCIF receptor admission, residue topology matching,
//! peptide/disulfide bonding, and deterministic hydrogen placement.

use super::templates::{build_residue_template, resolve_residue_name, Hybrid, ResidueTemplate};
use super::{
    AltlocPolicy, DisulfidePolicy, FixedIonPolicy, HeteroPolicy, InferredDisulfide,
    NativeReceptorError as Error, NativeReceptorOptions, OmittedResidue, OmittedSolventGroup,
    SolventOmissionScope, MAX_RECEPTOR_ATOMS, MAX_RECEPTOR_BYTES,
    OMIT_INCOMPLETE_MIN_DISTANCE_ANGSTROM,
};
use crate::gateway::{
    parse_mmcif_atom_sites, parse_pdb_raw_records, AtomRecordKind, Declared, PdbAtomInfo,
    PdbAtomRecord, PdbDialect, PdbModelSelection, PdbRecords,
};
use crate::{Bond, BondOrder, Element};
use fd_core::Vec3;
use fd_scoring::SearchBox;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ResidueKey {
    pub chain: char,
    pub residue_seq: i32,
    pub insertion_code: Option<char>,
}

impl std::fmt::Display for ResidueKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}{}", self.chain, self.residue_seq)?;
        if let Some(ic) = self.insertion_code {
            write!(f, "{ic}")?;
        }
        Ok(())
    }
}

/// How complete neutral EDO/GOL `HETATM` groups are treated. `Omit` is the
/// experimental box-scoped API; `Retain` keeps them as fixed receptor atoms.
#[derive(Clone, Copy)]
pub(super) enum SolventMode<'a> {
    Off,
    Omit(&'a SolventOmissionScope),
    Retain,
    /// [`SolventMode::Retain`] that also admits a GOL with exactly one
    /// missing hydroxyl hydrogen (the modelled-OH opt-in).
    RetainModelGolOh,
}

/// Source record of a fixed ion; `None` for every polymer atom and hydrogen.
#[derive(Clone, Debug)]
pub(super) struct IonSource {
    pub serial: i64,
    pub line: usize,
    pub model: Option<i64>,
}

/// Where an atom came from: the exact source record, or none when the
/// hydrogen was constructed from heavy-atom geometry.
#[derive(Clone, Debug)]
pub(super) enum AtomSource {
    Record {
        info: PdbAtomInfo,
        line: usize,
        ordinal: usize,
        declared_formal_charge: Declared<i8>,
    },
    Generated,
}

impl AtomSource {
    fn of(rec: &PdbAtomRecord) -> Self {
        Self::Record {
            info: rec.info.clone(),
            line: rec.line,
            ordinal: rec.ordinal,
            declared_formal_charge: rec.formal_charge,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct ReceptorAtom {
    pub atom_name: String,
    pub residue_name: String,
    pub chain: char,
    pub residue_seq: i32,
    pub insertion_code: Option<char>,
    pub element: Element,
    pub position_angstrom: Vec3,
    pub formal_charge: i8,
    pub hybrid: Hybrid,
    pub aromatic_donor: bool,
    pub delocalized_nitrogen: bool,
    pub partial_charge_e: f64,
    pub is_cys_disulfide: bool,
    pub ion_source: Option<IonSource>,
    /// Atom of a retained complete EDO/GOL group (heavy atom or generated H).
    pub retained_solvent: bool,
    /// Atom of a retained complete SO4 group (see [`SulfateSpec`]).
    pub retained_sulfate: bool,
    /// Atom of a retained complete DMS group (CCD `DMS`; see [`DMS_SPEC`]).
    pub retained_dms: bool,
    /// Atom of a retained standalone PEG group (CCD `PEG`; see [`PEG_SPEC`]).
    pub retained_peg: bool,
    pub source: AtomSource,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum ResonanceTarget {
    Carboxylate(usize, usize),
    Guanidinium(usize, usize, usize),
    Imidazolium(usize, usize),
    /// The four O of a retained sulfate (CCD `O1`..`O4`).
    Sulfate(usize, usize, usize, usize),
}

/// One observed hydrogen of a retained EDO/GOL group (source identity).
#[derive(Clone, Debug)]
pub(super) struct SolventSourceHydrogenDecl {
    pub chain: char,
    pub residue_seq: i32,
    pub insertion_code: Option<char>,
    pub atom_name: String,
    pub parent_atom_name: String,
    pub source_serial: i64,
    pub source_line: usize,
    /// 1-based atom-record ordinal in the source file.
    pub source_ordinal: usize,
    /// Source columns 79-80 formal charge as declared (`None` when blank).
    pub source_formal_charge: Option<i8>,
}

/// One hydroxyl hydrogen of a retained GOL that has no source record and was
/// modelled from heavy-atom geometry in an otherwise observed group.
#[derive(Clone, Debug)]
pub(super) struct ModeledSolventHydrogenDecl {
    pub chain: char,
    pub residue_seq: i32,
    pub insertion_code: Option<char>,
    pub atom_name: String,
    pub parent_atom_name: String,
}

#[derive(Clone, Debug)]
pub(super) struct ReceptorGraph {
    pub source_sha256: String,
    pub atoms: Vec<ReceptorAtom>,
    pub bonds: Vec<Bond>,
    pub adj: Vec<Vec<(usize, usize)>>,
    pub resonance: Vec<ResonanceTarget>,
    pub residue_count: usize,
    pub disulfide_count: usize,
    pub inferred_disulfides: Vec<InferredDisulfide>,
    pub omitted_incomplete_residues: Vec<OmittedResidue>,
    pub omitted_solvent_groups: Vec<OmittedSolventGroup>,
    /// Observed EDO/GOL hydrogens, recorded before united-atom merging.
    pub solvent_source_hydrogens: Vec<SolventSourceHydrogenDecl>,
    /// Observed DMS hydrogens (own receipts; never mixed with EDO/GOL).
    pub dms_source_hydrogens: Vec<SolventSourceHydrogenDecl>,
    /// Observed PEG hydrogens (own receipts; never mixed with EDO/GOL).
    pub peg_source_hydrogens: Vec<SolventSourceHydrogenDecl>,
    /// Modelled GOL hydroxyl hydrogens of groups that are otherwise observed.
    pub modeled_solvent_hydrogens: Vec<ModeledSolventHydrogenDecl>,
    pub peptide_bond_count: usize,
    pub chain_breaks: usize,
    pub dropped_hetero_count: usize,
    pub n_termini_count: usize,
    pub c_termini_count: usize,
}

#[derive(Clone, Debug)]
struct SsbondDecl {
    first: ResidueKey,
    second: ResidueKey,
}

/// Source-admission lane. `Typed` (#232) applies `HeteroPolicy::Reject`
/// before alternate-location selection and counts `DropSelected` hetero
/// records skipped as unselected alternates; `Export` keeps the original
/// order and counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SourceLane {
    Export,
    Typed,
}

pub(super) fn parse_and_build_pdb(
    bytes: &[u8],
    options: &NativeReceptorOptions,
    solvent: SolventMode<'_>,
    sulfate: bool,
    dms: bool,
    peg: bool,
    lane: SourceLane,
) -> Result<ReceptorGraph, Error> {
    if bytes.len() > MAX_RECEPTOR_BYTES {
        return Err(Error::Limit(format!(
            "receptor input exceeds {MAX_RECEPTOR_BYTES} bytes"
        )));
    }
    let records =
        parse_pdb_raw_records(bytes, PdbDialect::Pdb).map_err(|e| Error::Parse(e.to_string()))?;
    let ssbonds = parse_ssbonds(&records)?;
    build_from_records(
        &records, &ssbonds, options, solvent, sulfate, dms, peg, lane,
    )
}

pub(super) fn parse_and_build_mmcif(
    bytes: &[u8],
    options: &NativeReceptorOptions,
) -> Result<ReceptorGraph, Error> {
    if bytes.len() > MAX_RECEPTOR_BYTES {
        return Err(Error::Limit(format!(
            "receptor input exceeds {MAX_RECEPTOR_BYTES} bytes"
        )));
    }
    let records = parse_mmcif_atom_sites(bytes).map_err(|e| Error::Parse(e.to_string()))?;
    build_from_records(
        &records,
        &[],
        options,
        SolventMode::Off,
        false,
        false,
        false,
        SourceLane::Export,
    )
}

fn parse_ssbonds(records: &PdbRecords) -> Result<Vec<SsbondDecl>, Error> {
    let mut out = Vec::new();
    for rec in &records.other {
        if rec.name != "SSBOND" {
            continue;
        }
        let line = rec.text.as_bytes();
        if line.len() < 36 {
            return Err(Error::Parse(format!(
                "SSBOND line {} is truncated (< 36 columns)",
                rec.line
            )));
        }
        let r1 = std::str::from_utf8(&line[11..14]).unwrap_or("").trim();
        let r2 = std::str::from_utf8(&line[25..28]).unwrap_or("").trim();
        if !matches!(r1, "CYS" | "CYX") || !matches!(r2, "CYS" | "CYX") {
            return Err(Error::Policy(format!(
                "SSBOND line {} references non-CYS residues ({r1:?}/{r2:?})",
                rec.line
            )));
        }
        let c1 = line[15] as char;
        let c2 = line[29] as char;
        let seq1: i32 = std::str::from_utf8(&line[17..21])
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .ok_or_else(|| Error::Parse(format!("SSBOND line {} invalid resseq1", rec.line)))?;
        let seq2: i32 = std::str::from_utf8(&line[31..35])
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .ok_or_else(|| Error::Parse(format!("SSBOND line {} invalid resseq2", rec.line)))?;
        let ic1 = (line[21] as char != ' ').then_some(line[21] as char);
        let ic2 = (line[35] as char != ' ').then_some(line[35] as char);
        out.push(SsbondDecl {
            first: ResidueKey {
                chain: c1,
                residue_seq: seq1,
                insertion_code: ic1,
            },
            second: ResidueKey {
                chain: c2,
                residue_seq: seq2,
                insertion_code: ic2,
            },
        });
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn build_from_records(
    records: &PdbRecords,
    ssbonds: &[SsbondDecl],
    options: &NativeReceptorOptions,
    solvent: SolventMode<'_>,
    sulfate: bool,
    dms: bool,
    peg: bool,
    lane: SourceLane,
) -> Result<ReceptorGraph, Error> {
    let target_model: Option<i64> = match options.model {
        PdbModelSelection::NoModelRecords => {
            if !records.models.is_empty() {
                return Err(Error::Policy(
                    "multi-MODEL PDB/mmCIF requires explicit --model selection".to_owned(),
                ));
            }
            None
        }
        PdbModelSelection::Model(m) => {
            if !records.models.iter().any(|span| span.serial == m) {
                return Err(Error::Policy(format!("requested MODEL {m} is absent")));
            }
            Some(m)
        }
    };

    let selected_chains: Option<BTreeSet<char>> = options
        .chains
        .as_ref()
        .map(|cs| cs.iter().copied().collect());
    if let Some(chains) = &selected_chains {
        if chains.is_empty() {
            return Err(Error::Policy("chain selection cannot be empty".to_owned()));
        }
        let available: BTreeSet<char> = records
            .atoms
            .iter()
            .filter(|a| a.info.model == target_model)
            .map(|a| a.info.chain)
            .collect();
        for ch in chains {
            if !available.contains(ch) {
                return Err(Error::Policy(format!(
                    "requested chain '{ch}' is absent in selected model"
                )));
            }
        }
    }

    if let SolventMode::Omit(scope) = solvent {
        scope
            .search_box
            .validate()
            .map_err(|e| Error::Policy(format!("invalid omit-solvent search box: {e}")))?;
    }
    let mut omitted_solvent_groups: Vec<OmittedSolventGroup> = Vec::new();
    let mut retained_solvent: Vec<(ResKey, SolventSpec, Vec<&PdbAtomRecord>)> = Vec::new();
    let mut solvent_source_hydrogens: Vec<SolventSourceHydrogenDecl> = Vec::new();
    let mut solvent_ctx: Option<SolventContext<'_>> = None;
    let mut sulfate_groups: Vec<(ResKey, Vec<&PdbAtomRecord>)> = Vec::new();
    let mut sulfate_ctx: Option<SolventContext<'_>> = None;
    let mut dms_ctx: Option<SolventContext<'_>> = None;
    let mut peg_ctx: Option<SolventContext<'_>> = None;
    let mut dropped_hetero_count = 0usize;
    let mut polymer_records: Vec<&PdbAtomRecord> = Vec::new();
    let mut ion_records: Vec<(&PdbAtomRecord, Element)> = Vec::new();
    let mut ion_context: Option<FixedIonContext> = None;
    for rec in &records.atoms {
        if rec.info.model != target_model {
            continue;
        }
        if let Some(chains) = &selected_chains {
            if !chains.contains(&rec.info.chain) {
                continue;
            }
        }
        if rec.info.kind == AtomRecordKind::Hetatm {
            if let Some(spec) = candidate_ion_spec(options.fixed_ions, rec) {
                if ion_context.is_none() {
                    ion_context = Some(FixedIonContext::build(
                        records,
                        target_model,
                        match options.fixed_ions {
                            FixedIonPolicy::ZincPdbHetatm => "fixed zinc",
                            _ => "fixed divalent ion",
                        },
                    )?);
                }
                if let Some(ctx) = &ion_context {
                    admit_fixed_ion(rec, spec, ctx)?;
                }
                ion_records.push((rec, spec.element));
                continue;
            }
            if sulfate && rec.info.residue_name.trim() == SULFATE_SPEC.code {
                if sulfate_ctx.is_none() {
                    sulfate_ctx =
                        Some(SolventContext::build(records, target_model, "SO4 sulfate")?);
                }
                if let Some(ctx) = &sulfate_ctx {
                    let key = (
                        rec.info.chain,
                        rec.info.residue_seq,
                        rec.info.insertion_code,
                    );
                    if !sulfate_groups.iter().any(|(k, _)| *k == key) {
                        let group = admit_sulfate_group(rec, ctx)?.to_vec();
                        sulfate_groups.push((key, group));
                    }
                }
                continue;
            }
            if dms && rec.info.residue_name.trim() == DMS_SPEC.code {
                if dms_ctx.is_none() {
                    dms_ctx = Some(SolventContext::build(records, target_model, "DMS")?);
                }
                if let Some(ctx) = &dms_ctx {
                    let key = (
                        rec.info.chain,
                        rec.info.residue_seq,
                        rec.info.insertion_code,
                    );
                    if !retained_solvent.iter().any(|(k, _, _)| *k == key) {
                        let group = admit_dms_group(rec, ctx)?.to_vec();
                        retained_solvent.push((key, DMS_SPEC, group));
                    }
                }
                continue;
            }
            if peg && rec.info.residue_name.trim() == PEG_SPEC.code {
                if peg_ctx.is_none() {
                    peg_ctx = Some(SolventContext::build(records, target_model, "PEG")?);
                }
                if let Some(ctx) = &peg_ctx {
                    let key = (
                        rec.info.chain,
                        rec.info.residue_seq,
                        rec.info.insertion_code,
                    );
                    if !retained_solvent.iter().any(|(k, _, _)| *k == key) {
                        let group = admit_peg_group(rec, ctx)?.to_vec();
                        retained_solvent.push((key, PEG_SPEC, group));
                    }
                }
                continue;
            }
            if let (true, Some(spec)) = (!matches!(solvent, SolventMode::Off), solvent_spec(rec)) {
                if solvent_ctx.is_none() {
                    solvent_ctx = Some(SolventContext::build(
                        records,
                        target_model,
                        "EDO/GOL solvent",
                    )?);
                }
                if let Some(ctx) = &solvent_ctx {
                    let key = (
                        rec.info.chain,
                        rec.info.residue_seq,
                        rec.info.insertion_code,
                    );
                    match solvent {
                        SolventMode::Omit(scope) => {
                            if !omitted_solvent_groups
                                .iter()
                                .any(|g| (g.chain, g.residue_seq, g.insertion_code) == key)
                            {
                                omitted_solvent_groups
                                    .push(admit_omitted_solvent(rec, spec, ctx, scope)?);
                            }
                        }
                        SolventMode::Retain | SolventMode::RetainModelGolOh => {
                            if !retained_solvent.iter().any(|(k, _, _)| *k == key) {
                                let model_oh = matches!(solvent, SolventMode::RetainModelGolOh);
                                let group =
                                    admit_retained_solvent(rec, spec, ctx, model_oh)?.to_vec();
                                retained_solvent.push((key, *spec, group));
                            }
                        }
                        SolventMode::Off => {}
                    }
                }
                continue;
            }
            // Altloc filtering must not hide a hetero record the opt-in or the
            // typed lane rejects.
            if (options.fixed_ions != FixedIonPolicy::None
                || !matches!(solvent, SolventMode::Off)
                || sulfate
                || dms
                || peg
                || lane == SourceLane::Typed)
                && options.hetero == HeteroPolicy::Reject
            {
                return Err(Error::Policy(format!(
                    "line {}: unsupported HETATM {} ({}{}) without --drop-hetero",
                    rec.line, rec.info.residue_name, rec.info.chain, rec.info.residue_seq
                )));
            }
        }
        if let Some(alt) = rec.info.altloc {
            match options.altloc {
                AltlocPolicy::RejectAmbiguous => {
                    return Err(Error::Policy(format!(
                        "line {}: ambiguous alternate location '{alt}' on {} {} (specify --altloc)",
                        rec.line, rec.info.residue_name, rec.info.residue_seq
                    )));
                }
                AltlocPolicy::Select(chosen) if alt != chosen => {
                    // Typed DropSelected keeps a count of hetero records that
                    // the alternate selection would otherwise hide.
                    if lane == SourceLane::Typed
                        && rec.info.kind == AtomRecordKind::Hetatm
                        && options.hetero == HeteroPolicy::DropSelected
                    {
                        dropped_hetero_count += 1;
                    }
                    continue;
                }
                AltlocPolicy::Select(_) => {}
            }
        }
        if rec.info.kind == AtomRecordKind::Hetatm {
            match options.hetero {
                HeteroPolicy::Reject => {
                    return Err(Error::Policy(format!(
                        "line {}: unsupported HETATM {} ({}{}) without --drop-hetero",
                        rec.line, rec.info.residue_name, rec.info.chain, rec.info.residue_seq
                    )));
                }
                HeteroPolicy::DropSelected => {
                    dropped_hetero_count += 1;
                    continue;
                }
            }
        }
        if !rec.position.is_finite() {
            return Err(Error::Geometry(format!(
                "line {}: non-finite atom coordinate",
                rec.line
            )));
        }
        polymer_records.push(rec);
    }

    if polymer_records.is_empty() {
        return Err(Error::Policy(
            "no polymer ATOM records remain after selection".to_owned(),
        ));
    }

    // Group contiguous ATOM records per residue, tracking TER boundaries.
    struct RawResidue<'a> {
        key: ResidueKey,
        resname: String,
        ter_before: bool,
        records: Vec<&'a PdbAtomRecord>,
    }

    let ter_set: BTreeSet<usize> = records.ter_lines.iter().copied().collect();
    let mut residues: Vec<RawResidue<'_>> = Vec::new();
    let mut seen_keys: BTreeSet<ResidueKey> = BTreeSet::new();
    let mut prev_line = 0usize;

    for rec in polymer_records {
        let key = ResidueKey {
            chain: rec.info.chain,
            residue_seq: rec.info.residue_seq,
            insertion_code: rec.info.insertion_code,
        };
        let has_ter_since_prev = ter_set.range(prev_line..rec.line).next().is_some();
        prev_line = rec.line;

        if let Some(last) = residues.last_mut() {
            if last.key == key && !has_ter_since_prev {
                if last.resname != rec.info.residue_name {
                    return Err(Error::Chemistry(format!(
                        "residue {} mixes names {:?} and {:?}",
                        key, last.resname, rec.info.residue_name
                    )));
                }
                last.records.push(rec);
                continue;
            }
        }
        if !seen_keys.insert(key.clone()) {
            return Err(Error::Chemistry(format!(
                "discontiguous or duplicate residue key {key}"
            )));
        }
        residues.push(RawResidue {
            key,
            resname: rec.info.residue_name.clone(),
            ter_before: has_ter_since_prev,
            records: vec![rec],
        });
    }

    // Opt-in: omit incomplete residues strictly outside the interaction shell.
    let mut omitted_incomplete_residues: Vec<OmittedResidue> = Vec::new();
    if let Some(search_box) = &options.omit_incomplete_outside_box {
        search_box
            .validate()
            .map_err(|e| Error::Policy(format!("invalid omit-incomplete search box: {e}")))?;
        let mut kept: Vec<RawResidue<'_>> = Vec::with_capacity(residues.len());
        let mut force_break = false;
        for mut res in residues {
            let missing = incomplete_heavy_atoms(&res.resname, &res.records, options);
            if missing.is_empty() {
                if force_break {
                    res.ter_before = true;
                    force_break = false;
                }
                kept.push(res);
                continue;
            }
            let min_distance = res
                .records
                .iter()
                .map(|r| box_shell_distance(r.position, search_box))
                .fold(f64::INFINITY, f64::min);
            if min_distance.is_nan() || min_distance <= OMIT_INCOMPLETE_MIN_DISTANCE_ANGSTROM {
                return Err(Error::Chemistry(format!(
                    "residue {} ({}) missing required heavy atom(s) {} and lies {:.3} A from the search box (min_distance_to_box <= {:.1} A); refusing to omit",
                    res.key,
                    res.resname,
                    missing.join(","),
                    min_distance,
                    OMIT_INCOMPLETE_MIN_DISTANCE_ANGSTROM
                )));
            }
            omitted_incomplete_residues.push(OmittedResidue {
                chain: res.key.chain,
                residue_seq: res.key.residue_seq,
                insertion_code: res.key.insertion_code,
                residue_name: res.resname.clone(),
                missing_atoms: missing,
                min_distance_to_box_angstrom: min_distance,
            });
            force_break = true;
        }
        residues = kept;
        if residues.is_empty() {
            return Err(Error::Policy(
                "no polymer residues remain after omitting incomplete residues".to_owned(),
            ));
        }
    }

    // Map declared SSBOND disulfides within the selected residues.
    let mut disulfide_pairs: Vec<(usize, usize)> = Vec::new();
    let mut disulfide_res: BTreeSet<usize> = BTreeSet::new();
    let res_index_by_key: BTreeMap<ResidueKey, usize> = residues
        .iter()
        .enumerate()
        .map(|(i, r)| (r.key.clone(), i))
        .collect();

    {
        for sb in ssbonds {
            let (Some(&i), Some(&j)) = (
                res_index_by_key.get(&sb.first),
                res_index_by_key.get(&sb.second),
            ) else {
                // Skip SSBOND only if neither chain/residue is in selected chains.
                let in_a = selected_chains
                    .as_ref()
                    .is_none_or(|c| c.contains(&sb.first.chain));
                let in_b = selected_chains
                    .as_ref()
                    .is_none_or(|c| c.contains(&sb.second.chain));
                if in_a || in_b {
                    return Err(Error::Chemistry(format!(
                        "SSBOND {} -- {} missing in selected polymer",
                        sb.first, sb.second
                    )));
                }
                continue;
            };
            if i == j {
                return Err(Error::Chemistry(format!(
                    "self-referential SSBOND on {}",
                    sb.first
                )));
            }
            let sg_i = residues[i]
                .records
                .iter()
                .find(|r| r.info.name == "SG")
                .ok_or_else(|| Error::Chemistry(format!("SSBOND {} missing SG", sb.first)))?;
            let sg_j = residues[j]
                .records
                .iter()
                .find(|r| r.info.name == "SG")
                .ok_or_else(|| Error::Chemistry(format!("SSBOND {} missing SG", sb.second)))?;
            let dist = (sg_i.position - sg_j.position).norm();
            if !(1.6..=2.5).contains(&dist) {
                return Err(Error::Geometry(format!(
                    "SSBOND {} -- {} SG-SG distance {:.3} A outside [1.6, 2.5] A",
                    sb.first, sb.second, dist
                )));
            }
            if !disulfide_res.insert(i) || !disulfide_res.insert(j) {
                return Err(Error::Chemistry(format!(
                    "cysteine involved in multiple disulfides ({} / {})",
                    sb.first, sb.second
                )));
            }
            disulfide_pairs.push(if i < j { (i, j) } else { (j, i) });
        }
    }

    let mut inferred_disulfides: Vec<InferredDisulfide> = Vec::new();
    if options.disulfides == DisulfidePolicy::Infer {
        let sgs: Vec<(usize, Vec3)> = residues
            .iter()
            .enumerate()
            .filter(|(i, r)| r.resname.trim() == "CYS" && !disulfide_res.contains(i))
            .filter_map(|(i, r)| {
                r.records
                    .iter()
                    .find(|a| a.info.name == "SG")
                    .map(|a| (i, a.position))
            })
            .collect();
        // One partner slot per SG: a second contact is rejected immediately,
        // so memory stays O(n) even for densely overlapping cysteines.
        let mut partner: Vec<Option<usize>> = vec![None; sgs.len()];
        for a in 0..sgs.len() {
            for b in (a + 1)..sgs.len() {
                if (sgs[a].1 - sgs[b].1).norm() < 2.5 {
                    if let Some(over) = [a, b].into_iter().find(|&k| partner[k].is_some()) {
                        return Err(Error::Chemistry(format!(
                            "ambiguous CYS SG contacts: {} is within 2.5 A of at least 2 other cysteine SG atoms; declare SSBOND records",
                            residues[sgs[over].0].key
                        )));
                    }
                    partner[a] = Some(b);
                    partner[b] = Some(a);
                }
            }
        }
        for (a, p) in partner.iter().enumerate() {
            let Some(b) = *p else { continue };
            if b < a {
                continue;
            }
            let dist = (sgs[a].1 - sgs[b].1).norm();
            if dist < 1.6 {
                return Err(Error::Geometry(format!(
                    "inferred disulfide {} -- {} SG-SG distance {:.3} A outside [1.6, 2.5] A",
                    residues[sgs[a].0].key, residues[sgs[b].0].key, dist
                )));
            }
            let (i, j) = (sgs[a].0, sgs[b].0);
            disulfide_res.insert(i);
            disulfide_res.insert(j);
            disulfide_pairs.push((i.min(j), i.max(j)));
            inferred_disulfides.push(InferredDisulfide {
                first: residues[i].key.clone(),
                second: residues[j].key.clone(),
                sg_distance_angstrom: dist,
            });
        }
    }

    // Fail closed if non-disulfide CYS residues have SG-SG < 2.5 A.
    let cys_sgs: Vec<(usize, Vec3)> = residues
        .iter()
        .enumerate()
        .filter(|(i, r)| r.resname.trim() == "CYS" && !disulfide_res.contains(i))
        .filter_map(|(i, r)| {
            r.records
                .iter()
                .find(|a| a.info.name == "SG")
                .map(|a| (i, a.position))
        })
        .collect();
    for a in 0..cys_sgs.len() {
        for b in (a + 1)..cys_sgs.len() {
            let d = (cys_sgs[a].1 - cys_sgs[b].1).norm();
            if d < 2.5 {
                return Err(Error::Chemistry(format!(
                    "undeclared close CYS SG-SG contact ({:.3} A) between {} and {}; add SSBOND or select CYX explicitly",
                    d, residues[cys_sgs[a].0].key, residues[cys_sgs[b].0].key
                )));
            }
        }
    }

    // Determine peptide bonds and polymer segment breaks before picking templates (N-termini).
    let mut has_prev_peptide = vec![false; residues.len()];
    let mut peptide_links: Vec<(usize, usize)> = Vec::new();
    let mut chain_breaks = 0usize;

    for i in 1..residues.len() {
        let prev = &residues[i - 1];
        let cur = &residues[i];
        if cur.ter_before || prev.key.chain != cur.key.chain {
            chain_breaks += 1;
            continue;
        }
        let c_prev = prev.records.iter().find(|r| r.info.name == "C");
        let n_cur = cur.records.iter().find(|r| r.info.name == "N");
        match (c_prev, n_cur) {
            (Some(c), Some(n)) => {
                let d = (c.position - n.position).norm();
                if d <= 1.85 {
                    has_prev_peptide[i] = true;
                    peptide_links.push((i - 1, i));
                } else if d <= 2.50 {
                    return Err(Error::Geometry(format!(
                        "ambiguous peptide bond distance {:.3} A between {} and {}",
                        d, prev.key, cur.key
                    )));
                } else {
                    chain_breaks += 1;
                }
            }
            _ => {
                chain_breaks += 1;
            }
        }
    }

    // Materialize heavy atoms + intra-residue bonds per residue.
    let mut atoms: Vec<ReceptorAtom> = Vec::new();
    let mut bonds: Vec<Bond> = Vec::new();
    let mut resonance: Vec<ResonanceTarget> = Vec::new();
    let mut res_atom_maps: Vec<BTreeMap<String, usize>> = Vec::with_capacity(residues.len());
    let mut res_templates: Vec<ResidueTemplate> = Vec::with_capacity(residues.len());
    let mut source_hydrogens: Vec<BTreeMap<String, &PdbAtomRecord>> =
        Vec::with_capacity(residues.len());
    let mut n_termini_count = 0usize;
    let mut c_termini_count = 0usize;

    for (i, res) in residues.iter().enumerate() {
        let canonical = resolve_residue_name(
            &res.resname,
            options.his_default,
            disulfide_res.contains(&i),
        )
        .ok_or_else(|| {
            Error::Chemistry(format!(
                "unsupported noncanonical residue {:?} at {}",
                res.resname, res.key
            ))
        })?;
        let is_n_term = !has_prev_peptide[i];
        let has_oxt = res.records.iter().any(|r| r.info.name == "OXT");
        if is_n_term {
            n_termini_count += 1;
        }
        if has_oxt {
            c_termini_count += 1;
        }
        let tmpl = build_residue_template(canonical, is_n_term, has_oxt, options.termini)
            .ok_or_else(|| Error::Chemistry(format!("no template for residue {canonical}")))?;

        let mut source_by_name: BTreeMap<String, &PdbAtomRecord> = BTreeMap::new();
        let mut h_by_name: BTreeMap<String, &PdbAtomRecord> = BTreeMap::new();
        for rec in &res.records {
            let elem_str = rec.element.known().map(|s| s.as_str()).unwrap_or("");
            if elem_str == "H" || (elem_str.is_empty() && rec.info.name.starts_with('H')) {
                if h_by_name.insert(rec.info.name.clone(), rec).is_some() {
                    return Err(Error::Chemistry(format!(
                        "duplicate hydrogen {} in {}",
                        rec.info.name, res.key
                    )));
                }
            } else if source_by_name.insert(rec.info.name.clone(), rec).is_some() {
                return Err(Error::Chemistry(format!(
                    "duplicate heavy atom {} in {}",
                    rec.info.name, res.key
                )));
            }
        }

        let mut atom_idx_map: BTreeMap<String, usize> = BTreeMap::new();
        for spec in &tmpl.heavy {
            let rec = source_by_name.remove(spec.name).ok_or_else(|| {
                Error::Chemistry(format!(
                    "residue {} ({}) missing required heavy atom {}",
                    res.key, res.resname, spec.name
                ))
            })?;
            if let Some(el) = rec.element.known() {
                let expected = spec.element.symbol();
                if el != expected {
                    return Err(Error::Chemistry(format!(
                        "atom {} in {} declared element {el:?}, expected {expected:?}",
                        spec.name, res.key
                    )));
                }
            }
            if atoms.len() >= MAX_RECEPTOR_ATOMS {
                return Err(Error::Limit(format!(
                    "receptor atom count exceeds {MAX_RECEPTOR_ATOMS}"
                )));
            }
            let idx = atoms.len();
            atoms.push(ReceptorAtom {
                atom_name: spec.name.to_owned(),
                residue_name: if canonical == "HID" || canonical == "HIE" || canonical == "HIP" {
                    res.resname.clone()
                } else {
                    canonical.to_owned()
                },
                chain: res.key.chain,
                residue_seq: res.key.residue_seq,
                insertion_code: res.key.insertion_code,
                element: spec.element,
                position_angstrom: rec.position,
                formal_charge: spec.formal_charge,
                hybrid: spec.hybrid,
                aromatic_donor: spec.aromatic_donor,
                delocalized_nitrogen: spec.delocalized_nitrogen,
                partial_charge_e: f64::NAN,
                is_cys_disulfide: canonical == "CYX",
                ion_source: None,
                retained_solvent: false,
                retained_sulfate: false,
                retained_dms: false,
                retained_peg: false,
                source: AtomSource::of(rec),
            });
            atom_idx_map.insert(spec.name.to_owned(), idx);
        }

        if let Some((extra, _)) = source_by_name.into_iter().next() {
            return Err(Error::Chemistry(format!(
                "unexpected heavy atom {extra:?} in residue {} ({})",
                res.key, res.resname
            )));
        }

        for b in &tmpl.bonds {
            let a_idx = atom_idx_map[b.atom_a];
            let b_idx = atom_idx_map[b.atom_b];
            bonds.push(Bond {
                atom_a: a_idx,
                atom_b: b_idx,
                order: b.order,
                aromatic: b.aromatic,
                rotatable: false,
            });
        }
        for rkind in &tmpl.resonance {
            let target = match *rkind {
                super::templates::ResonanceKind::Carboxylate(a, b) => {
                    ResonanceTarget::Carboxylate(atom_idx_map[a], atom_idx_map[b])
                }
                super::templates::ResonanceKind::Guanidinium(a, b, c) => {
                    ResonanceTarget::Guanidinium(atom_idx_map[a], atom_idx_map[b], atom_idx_map[c])
                }
                super::templates::ResonanceKind::Imidazolium(a, b) => {
                    ResonanceTarget::Imidazolium(atom_idx_map[a], atom_idx_map[b])
                }
            };
            resonance.push(target);
        }

        res_atom_maps.push(atom_idx_map);
        res_templates.push(tmpl);
        source_hydrogens.push(h_by_name);
    }

    // Add inter-residue peptide bonds and disulfide SG-SG bonds.
    for &(r_prev, r_cur) in &peptide_links {
        let c_idx = res_atom_maps[r_prev]["C"];
        let n_idx = res_atom_maps[r_cur]["N"];
        bonds.push(Bond {
            atom_a: c_idx,
            atom_b: n_idx,
            order: BondOrder::Single,
            aromatic: false,
            rotatable: false,
        });
    }
    for &(r_a, r_b) in &disulfide_pairs {
        let sg_a = res_atom_maps[r_a]["SG"];
        let sg_b = res_atom_maps[r_b]["SG"];
        bonds.push(Bond {
            atom_a: sg_a,
            atom_b: sg_b,
            order: BondOrder::Single,
            aromatic: false,
            rotatable: false,
        });
    }

    // Add hydrogens per residue using complete heavy adjacency.
    let heavy_count = atoms.len();
    let heavy_adj = build_adj(heavy_count, &bonds);

    for (i, res) in residues.iter().enumerate() {
        let tmpl = &res_templates[i];
        let map = &res_atom_maps[i];
        let src_h = &source_hydrogens[i];

        for hspec in &tmpl.hydrogens {
            let parent_idx = map[hspec.parent];
            let missing_count = hspec.hydrogens.len();

            // Reuse exact source hydrogens only if all expected names for this parent are present and sane.
            let mut matched_src = Vec::with_capacity(missing_count);
            for &hname in hspec.hydrogens {
                if let Some(&rec) = src_h.get(hname) {
                    let d = (rec.position - atoms[parent_idx].position_angstrom).norm();
                    if SOURCE_H_BOND_RANGE_ANGSTROM.contains(&d) {
                        matched_src.push(rec);
                    }
                }
            }

            // All-or-nothing per parent: a partial match regenerates every
            // hydrogen of that parent, so none of them claims a source record.
            let h_placed: Vec<(Vec3, AtomSource)> = if matched_src.len() == missing_count {
                matched_src
                    .into_iter()
                    .map(|rec| (rec.position, AtomSource::of(rec)))
                    .collect()
            } else {
                place_hydrogens(&atoms, &heavy_adj, parent_idx, missing_count)
                    .ok_or_else(|| {
                        Error::Geometry(format!(
                            "cannot construct hydrogen geometry for {}.{}:{}",
                            res.key, res.resname, hspec.parent
                        ))
                    })?
                    .into_iter()
                    .map(|pos| (pos, AtomSource::Generated))
                    .collect()
            };

            for (&hname, (pos, source)) in hspec.hydrogens.iter().zip(h_placed) {
                if atoms.len() >= MAX_RECEPTOR_ATOMS {
                    return Err(Error::Limit(format!(
                        "receptor atom count exceeds {MAX_RECEPTOR_ATOMS}"
                    )));
                }
                if !pos.is_finite() {
                    return Err(Error::Geometry(format!(
                        "non-finite generated hydrogen coordinate {}.{}:{}",
                        res.key, res.resname, hname
                    )));
                }
                let h_idx = atoms.len();
                atoms.push(ReceptorAtom {
                    atom_name: hname.to_owned(),
                    residue_name: atoms[parent_idx].residue_name.clone(),
                    chain: atoms[parent_idx].chain,
                    residue_seq: atoms[parent_idx].residue_seq,
                    insertion_code: atoms[parent_idx].insertion_code,
                    element: Element::H,
                    position_angstrom: pos,
                    formal_charge: 0,
                    hybrid: Hybrid::Tetrahedral,
                    aromatic_donor: false,
                    delocalized_nitrogen: false,
                    partial_charge_e: f64::NAN,
                    is_cys_disulfide: false,
                    ion_source: None,
                    retained_solvent: false,
                    retained_sulfate: false,
                    retained_dms: false,
                    retained_peg: false,
                    source,
                });
                bonds.push(Bond {
                    atom_a: parent_idx,
                    atom_b: h_idx,
                    order: BondOrder::Single,
                    aromatic: false,
                    rotatable: false,
                });
            }
        }
    }

    // Fixed ions are appended after the polymer and stay bond-free: no bond,
    // hydrogen or charge exchange is ever inferred for them.
    for &(rec, element) in &ion_records {
        if atoms.len() >= MAX_RECEPTOR_ATOMS {
            return Err(Error::Limit(format!(
                "receptor atom count exceeds {MAX_RECEPTOR_ATOMS}"
            )));
        }
        atoms.push(ReceptorAtom {
            atom_name: rec.info.name.clone(),
            residue_name: rec.info.residue_name.clone(),
            chain: rec.info.chain,
            residue_seq: rec.info.residue_seq,
            insertion_code: rec.info.insertion_code,
            element,
            position_angstrom: rec.position,
            formal_charge: 2,
            hybrid: Hybrid::Tetrahedral,
            aromatic_donor: false,
            delocalized_nitrogen: false,
            partial_charge_e: f64::NAN,
            is_cys_disulfide: false,
            ion_source: Some(IonSource {
                serial: rec.info.serial,
                line: rec.line,
                model: rec.info.model,
            }),
            retained_solvent: false,
            retained_sulfate: false,
            retained_dms: false,
            retained_peg: false,
            source: AtomSource::of(rec),
        });
    }

    // Retained EDO/GOL (and DMS): actual source heavy-atom coordinates in CCD
    // order, CCD bonds, constructed or observed hydrogens; no bond to any other
    // residue. DMS atoms carry `retained_dms`, never `retained_solvent`.
    let mut dms_source_hydrogens: Vec<SolventSourceHydrogenDecl> = Vec::new();
    let mut peg_source_hydrogens: Vec<SolventSourceHydrogenDecl> = Vec::new();
    let mut modeled_solvent_hydrogens: Vec<ModeledSolventHydrogenDecl> = Vec::new();
    // Heavy-only PEG groups: every hydrogen is constructed, so each is checked
    // against the whole receptor once all residues exist (no GOL receipts).
    let mut generated_peg_groups: Vec<ResKey> = Vec::new();
    // Complete observed-H PEG groups: their source hydrogens get the same
    // whole-receptor clash floors against every atom outside the group.
    let mut observed_peg_groups: Vec<ResKey> = Vec::new();
    for (key, spec, group) in &retained_solvent {
        let is_dms = spec.code == DMS_SPEC.code;
        let is_peg = spec.code == PEG_SPEC.code;
        let mut idx_by_name: BTreeMap<&str, usize> = BTreeMap::new();
        for name in spec.atoms {
            let rec = group
                .iter()
                .find(|r| r.info.name.trim() == *name)
                .ok_or_else(|| Error::Chemistry(format!("solvent atom {name} missing")))?;
            if atoms.len() >= MAX_RECEPTOR_ATOMS {
                return Err(Error::Limit(format!(
                    "receptor atom count exceeds {MAX_RECEPTOR_ATOMS}"
                )));
            }
            idx_by_name.insert(name, atoms.len());
            atoms.push(ReceptorAtom {
                atom_name: (*name).to_owned(),
                residue_name: spec.code.to_owned(),
                chain: key.0,
                residue_seq: key.1,
                insertion_code: key.2,
                element: match name.as_bytes()[0] {
                    b'C' => Element::C,
                    b'S' => Element::S,
                    _ => Element::O,
                },
                position_angstrom: rec.position,
                formal_charge: 0,
                // CCD S=O is a double bond: use the double-bonded (sp2) O row.
                hybrid: if is_dms && *name == "O" {
                    Hybrid::Planar
                } else {
                    Hybrid::Tetrahedral
                },
                aromatic_donor: false,
                delocalized_nitrogen: false,
                partial_charge_e: f64::NAN,
                is_cys_disulfide: false,
                ion_source: None,
                retained_solvent: !is_dms && !is_peg,
                retained_sulfate: false,
                retained_dms: is_dms,
                retained_peg: is_peg,
                source: AtomSource::of(rec),
            });
        }
        for &(p, q) in spec.bonds {
            bonds.push(Bond {
                atom_a: idx_by_name[p],
                atom_b: idx_by_name[q],
                order: if spec.double_bonds.contains(&(p, q)) {
                    BondOrder::Double
                } else {
                    BondOrder::Single
                },
                aromatic: false,
                rotatable: false,
            });
        }
        let group_adj = build_adj(atoms.len(), &bonds);
        // Admission guarantees heavy atoms only, every CCD hydrogen, or (modelled-OH
        // opt-in) every CCD hydrogen but one GOL hydroxyl hydrogen.
        let observed = group.len() > spec.atoms.len();
        if is_peg {
            if observed {
                observed_peg_groups.push(*key);
            } else {
                generated_peg_groups.push(*key);
            }
        }
        for &(parent, hnames) in spec.hydrogens {
            let parent_idx = idx_by_name[parent];
            // Observed groups reuse every source hydrogen; the single hydroxyl H
            // an admitted partial GOL lacks is modelled from heavy-atom geometry.
            let absent: Vec<&str> = if observed {
                hnames
                    .iter()
                    .copied()
                    .filter(|h| !group.iter().any(|r| r.info.name.trim() == *h))
                    .collect()
            } else {
                Vec::new()
            };
            let placed: Vec<(Vec3, AtomSource)> = if !absent.is_empty() {
                if spec.code != GOL_SPEC.code
                    || !GOL_OH_HYDROGENS.contains(&absent[0])
                    || absent.len() != 1
                    || hnames.len() != 1
                {
                    return Err(Error::Chemistry(format!(
                        "solvent hydrogen {} missing",
                        absent[0]
                    )));
                }
                modeled_solvent_hydrogens.push(ModeledSolventHydrogenDecl {
                    chain: key.0,
                    residue_seq: key.1,
                    insertion_code: key.2,
                    atom_name: absent[0].to_owned(),
                    parent_atom_name: parent.to_owned(),
                });
                place_hydrogens(&atoms, &group_adj, parent_idx, 1)
                    .ok_or_else(|| {
                        Error::Geometry(format!(
                            "cannot construct hydrogen geometry for solvent {}{}.{}:{parent}",
                            key.0, key.1, spec.code
                        ))
                    })?
                    .into_iter()
                    .map(|pos| (pos, AtomSource::Generated))
                    .collect()
            } else if observed {
                hnames
                    .iter()
                    .map(|&hname| {
                        let rec = group
                            .iter()
                            .find(|r| r.info.name.trim() == hname)
                            .ok_or_else(|| {
                                Error::Chemistry(format!("solvent hydrogen {hname} missing"))
                            })?;
                        let sink = if is_dms {
                            &mut dms_source_hydrogens
                        } else if is_peg {
                            &mut peg_source_hydrogens
                        } else {
                            &mut solvent_source_hydrogens
                        };
                        sink.push(SolventSourceHydrogenDecl {
                            chain: key.0,
                            residue_seq: key.1,
                            insertion_code: key.2,
                            atom_name: hname.to_owned(),
                            parent_atom_name: parent.to_owned(),
                            source_serial: rec.info.serial,
                            source_line: rec.line,
                            source_ordinal: rec.ordinal,
                            source_formal_charge: rec.formal_charge.known().copied(),
                        });
                        Ok((rec.position, AtomSource::of(rec)))
                    })
                    .collect::<Result<_, Error>>()?
            } else {
                place_hydrogens(&atoms, &group_adj, parent_idx, hnames.len())
                    .ok_or_else(|| {
                        Error::Geometry(format!(
                            "cannot construct hydrogen geometry for solvent {}{}.{}:{parent}",
                            key.0, key.1, spec.code
                        ))
                    })?
                    .into_iter()
                    .map(|pos| (pos, AtomSource::Generated))
                    .collect()
            };
            for (&hname, (pos, source)) in hnames.iter().zip(placed) {
                if atoms.len() >= MAX_RECEPTOR_ATOMS {
                    return Err(Error::Limit(format!(
                        "receptor atom count exceeds {MAX_RECEPTOR_ATOMS}"
                    )));
                }
                if !pos.is_finite() {
                    return Err(Error::Geometry(format!(
                        "non-finite hydrogen coordinate solvent {}{}.{hname}",
                        key.0, key.1
                    )));
                }
                let h_idx = atoms.len();
                atoms.push(ReceptorAtom {
                    atom_name: hname.to_owned(),
                    residue_name: spec.code.to_owned(),
                    chain: key.0,
                    residue_seq: key.1,
                    insertion_code: key.2,
                    element: Element::H,
                    position_angstrom: pos,
                    formal_charge: 0,
                    hybrid: Hybrid::Tetrahedral,
                    aromatic_donor: false,
                    delocalized_nitrogen: false,
                    partial_charge_e: f64::NAN,
                    is_cys_disulfide: false,
                    ion_source: None,
                    retained_solvent: !is_dms && !is_peg,
                    retained_sulfate: false,
                    retained_dms: is_dms,
                    retained_peg: is_peg,
                    source,
                });
                bonds.push(Bond {
                    atom_a: parent_idx,
                    atom_b: h_idx,
                    order: BondOrder::Single,
                    aromatic: false,
                    rotatable: false,
                });
            }
        }
    }

    // Retained SO4: actual source coordinates in CCD order, CCD bond orders,
    // CCD formal charges (O3/O4 -1, total -2); bond-free to the rest.
    for (key, group) in &sulfate_groups {
        let mut idx_by_name: BTreeMap<&str, usize> = BTreeMap::new();
        for &(name, element, formal_charge) in SULFATE_SPEC.atoms {
            let rec = group
                .iter()
                .find(|r| r.info.name.trim() == name)
                .ok_or_else(|| Error::Chemistry(format!("sulfate atom {name} missing")))?;
            if atoms.len() >= MAX_RECEPTOR_ATOMS {
                return Err(Error::Limit(format!(
                    "receptor atom count exceeds {MAX_RECEPTOR_ATOMS}"
                )));
            }
            idx_by_name.insert(name, atoms.len());
            atoms.push(ReceptorAtom {
                atom_name: name.to_owned(),
                residue_name: SULFATE_SPEC.code.to_owned(),
                chain: key.0,
                residue_seq: key.1,
                insertion_code: key.2,
                element,
                position_angstrom: rec.position,
                formal_charge,
                hybrid: Hybrid::Tetrahedral,
                aromatic_donor: false,
                delocalized_nitrogen: false,
                partial_charge_e: f64::NAN,
                is_cys_disulfide: false,
                ion_source: None,
                retained_solvent: false,
                retained_sulfate: true,
                retained_dms: false,
                retained_peg: false,
                source: AtomSource::of(rec),
            });
        }
        for &(o, order) in SULFATE_SPEC.bonds {
            bonds.push(Bond {
                atom_a: idx_by_name["S"],
                atom_b: idx_by_name[o],
                order,
                aromatic: false,
                rotatable: false,
            });
        }
        resonance.push(ResonanceTarget::Sulfate(
            idx_by_name["O1"],
            idx_by_name["O2"],
            idx_by_name["O3"],
            idx_by_name["O4"],
        ));
    }

    let adj = build_adj(atoms.len(), &bonds);
    check_modeled_hydrogens(&atoms, &adj, &modeled_solvent_hydrogens)?;
    check_generated_peg_hydrogens(&atoms, &adj, &generated_peg_groups)?;
    check_observed_peg_hydrogen_clashes(&atoms, &observed_peg_groups)?;

    Ok(ReceptorGraph {
        source_sha256: records.source_sha256.clone(),
        atoms,
        bonds,
        adj,
        resonance,
        residue_count: residues.len(),
        disulfide_count: disulfide_pairs.len(),
        inferred_disulfides,
        omitted_incomplete_residues,
        omitted_solvent_groups,
        solvent_source_hydrogens,
        dms_source_hydrogens,
        peg_source_hydrogens,
        modeled_solvent_hydrogens,
        peptide_bond_count: peptide_links.len(),
        chain_breaks,
        dropped_hetero_count,
        n_termini_count,
        c_termini_count,
    })
}

/// Required template heavy atoms absent from a residue's source records.
fn incomplete_heavy_atoms(
    resname: &str,
    records: &[&PdbAtomRecord],
    options: &NativeReceptorOptions,
) -> Vec<String> {
    let Some(canonical) = resolve_residue_name(resname, options.his_default, false) else {
        return Vec::new();
    };
    let Some(tmpl) = build_residue_template(canonical, false, false, options.termini) else {
        return Vec::new();
    };
    tmpl.heavy
        .iter()
        .filter(|spec| !records.iter().any(|r| r.info.name == spec.name))
        .map(|spec| spec.name.to_owned())
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DivalentIonSpec {
    element: Element,
    pdb_code: &'static str,
    label: &'static str,
}

const ZN_SPEC: DivalentIonSpec = DivalentIonSpec {
    element: Element::Zn,
    pdb_code: "ZN",
    label: "zinc",
};

const DIVALENT_SPECS: [DivalentIonSpec; 4] = [
    ZN_SPEC,
    DivalentIonSpec {
        element: Element::Mg,
        pdb_code: "MG",
        label: "magnesium",
    },
    DivalentIonSpec {
        element: Element::Ca,
        pdb_code: "CA",
        label: "calcium",
    },
    DivalentIonSpec {
        element: Element::Mn,
        pdb_code: "MN",
        label: "manganese",
    },
];

fn allowed_ion_specs(policy: FixedIonPolicy) -> &'static [DivalentIonSpec] {
    match policy {
        FixedIonPolicy::None => &[],
        FixedIonPolicy::ZincPdbHetatm => std::slice::from_ref(&ZN_SPEC),
        FixedIonPolicy::DivalentPdbHetatm => &DIVALENT_SPECS,
    }
}

fn candidate_ion_spec(policy: FixedIonPolicy, rec: &PdbAtomRecord) -> Option<DivalentIonSpec> {
    let specs = allowed_ion_specs(policy);
    if specs.is_empty() {
        return None;
    }
    if let Some(el) = rec.element.known() {
        if let Some(&spec) = specs.iter().find(|s| s.element.symbol() == el) {
            return Some(spec);
        }
    }
    let res = rec.info.residue_name.trim();
    if let Some(&spec) = specs.iter().find(|s| res.eq_ignore_ascii_case(s.pdb_code)) {
        return Some(spec);
    }
    let name = rec.info.name.trim();
    specs.iter().copied().find(|s| {
        (rec.element.is_unknown() || s.pdb_code == "ZN") && name.eq_ignore_ascii_case(s.pdb_code)
    })
}

type ResKey = (char, i32, Option<char>);

/// Plausible observed X-H bond length (A) for reusing a source hydrogen
/// (polymer residues and retained EDO/GOL share this range).
const SOURCE_H_BOND_RANGE_ANGSTROM: std::ops::RangeInclusive<f64> = 0.70..=1.40;
/// Observed solvent H-parent-neighbour angle (degrees) around the sp3 value.
const SOLVENT_H_ANGLE_DEGREES: std::ops::RangeInclusive<f64> = 85.0..=135.0;
/// A solvent hydrogen must lie at least this far (A) from every non-parent
/// heavy atom, and no two group atoms may be closer than the pair minima.
const SOLVENT_H_NON_PARENT_MIN_ANGSTROM: f64 = 1.5;
const SOLVENT_ATOM_COINCIDENT_MIN_ANGSTROM: f64 = 0.5;
const SOLVENT_H_H_MIN_ANGSTROM: f64 = 1.0;
/// Minimum |(n1-p)x(n2-p)| (A^2) for the heavy-neighbour plane to be defined.
const SOLVENT_PLANE_MIN_CROSS: f64 = 0.1;
/// Minimum out-of-plane offset (A) of each geminal hydrogen.
const SOLVENT_GEMINAL_MIN_OFFSET_ANGSTROM: f64 = 0.3;

/// Selected-model facts shared by every ion: built once per receptor.
struct FixedIonContext {
    residue_counts: std::collections::HashMap<ResKey, usize>,
    conect_global: std::collections::HashSet<i64>,
    conect_model: std::collections::HashSet<(Option<i64>, i64)>,
    linked_keys: std::collections::HashSet<ResKey>,
}

impl FixedIonContext {
    fn build(records: &PdbRecords, target_model: Option<i64>, prefix: &str) -> Result<Self, Error> {
        let mut residue_counts = std::collections::HashMap::new();
        for a in records
            .atoms
            .iter()
            .filter(|a| a.info.model == target_model)
        {
            let key = (a.info.chain, a.info.residue_seq, a.info.insertion_code);
            *residue_counts.entry(key).or_insert(0usize) += 1;
        }
        let mut conect_global = std::collections::HashSet::new();
        let mut conect_model = std::collections::HashSet::new();
        for c in &records.conect {
            for s in std::iter::once(c.serial).chain(c.bonded.iter().copied()) {
                match c.model {
                    None => {
                        conect_global.insert(s);
                    }
                    Some(_) => {
                        conect_model.insert((c.model, s));
                    }
                }
            }
        }
        let mut linked_keys = std::collections::HashSet::new();
        for other in &records.other {
            if !matches!(other.name.as_str(), "LINK" | "SLTBRG") {
                continue;
            }
            // Both sequence-number fields must be present in the original
            // bytes; only the optional trailing insertion code may be blank.
            if other.text.len() < 56 {
                return Err(Error::Policy(format!(
                    "{prefix}: a LINK/SLTBRG record is not column-readable"
                )));
            }
            let line = format!("{:<57}", other.text);
            let field = |a: usize, b: usize| line.get(a..b).map(str::trim);
            for (chain, seq, ic) in [(21, 22, 26), (51, 52, 56)] {
                let (Some(ch), Some(sq)) = (field(chain, chain + 1), field(seq, seq + 4)) else {
                    return Err(Error::Policy(format!(
                        "{prefix}: a LINK/SLTBRG record is not column-readable"
                    )));
                };
                let Ok(sq) = sq.parse::<i32>() else {
                    return Err(Error::Policy(format!(
                        "{prefix}: a LINK/SLTBRG record has an unreadable residue number"
                    )));
                };
                let ic = field(ic, ic + 1).and_then(|t| t.chars().next());
                linked_keys.insert((ch.chars().next().unwrap_or(' '), sq, ic));
            }
        }
        Ok(Self {
            residue_counts,
            conect_global,
            conect_model,
            linked_keys,
        })
    }
}

/// Strict admission of one source `HETATM` as a fixed, bond-free divalent ion.
/// Nothing is inferred: element, charge, occupancy and identity must be
/// declared, and no `CONECT`/`LINK`/`SLTBRG` or residue key may involve it.
/// A LINK/SLTBRG naming the ion's residue key under any spelling is ambiguous
/// and rejected.
fn admit_fixed_ion(
    rec: &PdbAtomRecord,
    spec: DivalentIonSpec,
    ctx: &FixedIonContext,
) -> Result<(), Error> {
    let info = &rec.info;
    let reject = |why: &str| {
        Err(Error::Policy(format!(
            "line {}: fixed {} HETATM {}{}{} rejected: {why}",
            rec.line,
            spec.label,
            info.chain,
            info.residue_seq,
            info.insertion_code.unwrap_or(' ')
        )))
    };
    let expected_symbol = spec.element.symbol();
    if rec.element.known().map(String::as_str) != Some(expected_symbol) {
        return reject(&format!(
            "columns 77-78 must declare element {expected_symbol}"
        ));
    }
    if info.residue_name.trim() != spec.pdb_code || info.name.trim() != spec.pdb_code {
        return reject(&format!(
            "residue and atom name must both be {}",
            spec.pdb_code
        ));
    }
    if rec.formal_charge.known() != Some(&2) {
        return reject("columns 79-80 must declare an explicit 2+ formal charge");
    }
    if info.occupancy != Some(1.0) {
        return reject("occupancy must be exactly 1.00");
    }
    if info.altloc.is_some() {
        return reject("alternate locations are ambiguous");
    }
    if !rec.position.is_finite() {
        return reject("non-finite coordinate");
    }
    let key = (info.chain, info.residue_seq, info.insertion_code);
    if ctx.residue_counts.get(&key).copied() != Some(1) {
        return reject("residue identifier is shared with another atom record");
    }
    if ctx.conect_global.contains(&info.serial)
        || ctx.conect_model.contains(&(info.model, info.serial))
    {
        return reject("a CONECT record involves this atom");
    }
    if ctx.linked_keys.contains(&key) {
        return reject("a LINK/SLTBRG record involves this residue key");
    }
    Ok(())
}

/// Distance (A) from `p` to the search box (0 inside it); NaN when any
/// intermediate is non-finite, so callers' `NaN` rejection also covers
/// overflowing coordinates. Scaled by the largest axis excess so squaring
/// cannot overflow.
fn box_shell_distance(p: Vec3, search_box: &SearchBox) -> f64 {
    let half = search_box.size * 0.5;
    let d = p - search_box.center;
    let excess = [
        (d.x.abs() - half.x).max(0.0),
        (d.y.abs() - half.y).max(0.0),
        (d.z.abs() - half.z).max(0.0),
    ];
    if !p.is_finite() || !half.is_finite() || excess.iter().any(|e| !e.is_finite()) {
        return f64::NAN;
    }
    let m = excess.iter().copied().fold(0.0, f64::max);
    if m == 0.0 {
        return 0.0;
    }
    let sum: f64 = excess.iter().map(|e| (e / m) * (e / m)).sum();
    let dist = m * sum.sqrt();
    if dist.is_finite() {
        dist
    } else {
        f64::NAN
    }
}

/// Complete PDB-CCD heavy-atom identity of an omittable/retainable solvent group.
#[derive(Clone, Copy)]
struct SolventSpec {
    code: &'static str,
    atoms: &'static [&'static str],
    /// CCD single bonds; a CONECT set must equal this exactly or be absent.
    bonds: &'static [(&'static str, &'static str)],
    /// CCD hydrogen names per heavy parent, in CCD order (retention only).
    hydrogens: &'static [(&'static str, &'static [&'static str])],
    /// Subset of `bonds` that are CCD double bonds (all others are single).
    double_bonds: &'static [(&'static str, &'static str)],
    /// Require every declared CONECT pair from both atoms even without
    /// observed hydrogens (EDO/GOL keep their historical directed-set rule).
    strict_conect: bool,
}

const EDO_SPEC: SolventSpec = SolventSpec {
    code: "EDO",
    atoms: &["C1", "O1", "C2", "O2"],
    bonds: &[("C1", "O1"), ("C1", "C2"), ("C2", "O2")],
    hydrogens: &[
        ("C1", &["H11", "H12"]),
        ("O1", &["HO1"]),
        ("C2", &["H21", "H22"]),
        ("O2", &["HO2"]),
    ],
    double_bonds: &[],
    strict_conect: false,
};
/// Covalent-range floor (A) of other-residue heavy atoms to a partial GOL.
const GOL_CONTACT_MIN_ANGSTROM: f64 = 2.0;
/// Hydroxyl hydrogens of CCD `GOL`; only one of these may be modelled.
const GOL_OH_HYDROGENS: [&str; 3] = ["HO1", "HO2", "HO3"];

const GOL_SPEC: SolventSpec = SolventSpec {
    code: "GOL",
    atoms: &["C1", "O1", "C2", "O2", "C3", "O3"],
    bonds: &[
        ("C1", "O1"),
        ("C1", "C2"),
        ("C2", "O2"),
        ("C2", "C3"),
        ("C3", "O3"),
    ],
    hydrogens: &[
        ("C1", &["H11", "H12"]),
        ("O1", &["HO1"]),
        ("C2", &["H2"]),
        ("O2", &["HO2"]),
        ("C3", &["H31", "H32"]),
        ("O3", &["HO3"]),
    ],
    double_bonds: &[],
    strict_conect: false,
};

/// RCSB chemical-component-dictionary `DMS` (dimethyl sulfoxide, neutral
/// C2H6OS): heavy atoms `S`, `O`, `C1`, `C2`; bonds S=O (double), S-C1, S-C2
/// (single); hydrogens H11-H13 on C1 and H21-H23 on C2. No stereogenic atom
/// (the two methyls are constitutionally identical).
const DMS_SPEC: SolventSpec = SolventSpec {
    code: "DMS",
    atoms: &["S", "O", "C1", "C2"],
    bonds: &[("S", "O"), ("S", "C1"), ("S", "C2")],
    hydrogens: &[
        ("C1", &["H11", "H12", "H13"]),
        ("C2", &["H21", "H22", "H23"]),
    ],
    double_bonds: &[("S", "O")],
    strict_conect: true,
};

/// RCSB chemical-component-dictionary `PEG` (di(hydroxyethyl)ether, neutral
/// C4H10O3, CC0): the standalone chain O1-C1-C2-O2-C3-C4-O4, all single
/// bonds; O1/O4 are terminal hydroxyls (`HO1`/`HO4`), O2 is the ether oxygen.
/// Hydrogens are H11/H12, H21/H22, H31/H32, H41/H42 on C1-C4. No stereocentre.
const PEG_SPEC: SolventSpec = SolventSpec {
    code: "PEG",
    atoms: &["O1", "C1", "C2", "O2", "C3", "C4", "O4"],
    bonds: &[
        ("O1", "C1"),
        ("C1", "C2"),
        ("C2", "O2"),
        ("O2", "C3"),
        ("C3", "C4"),
        ("C4", "O4"),
    ],
    hydrogens: &[
        ("O1", &["HO1"]),
        ("C1", &["H11", "H12"]),
        ("C2", &["H21", "H22"]),
        ("C3", &["H31", "H32"]),
        ("C4", &["H41", "H42"]),
        ("O4", &["HO4"]),
    ],
    double_bonds: &[],
    strict_conect: true,
};

impl SolventSpec {
    /// Plausible heavy-atom bond length window (A) for retained groups.
    fn bond_range(&self, p: &str, q: &str) -> (f64, f64) {
        if self.code == DMS_SPEC.code {
            return if p == "O" || q == "O" {
                DMS_S_O_RANGE_ANGSTROM
            } else {
                DMS_S_C_RANGE_ANGSTROM
            };
        }
        if p.starts_with('C') && q.starts_with('C') {
            (1.30, 1.75)
        } else {
            (1.15, 1.65)
        }
    }
}

fn solvent_spec(rec: &PdbAtomRecord) -> Option<&'static SolventSpec> {
    match rec.info.residue_name.trim() {
        "EDO" => Some(&EDO_SPEC),
        "GOL" => Some(&GOL_SPEC),
        _ => None,
    }
}

/// Selected-model atom records by residue key plus the shared link/CONECT
/// facts; built once, only when an EDO/GOL HETATM is met.
struct SolventContext<'a> {
    groups: std::collections::HashMap<ResKey, Vec<&'a PdbAtomRecord>>,
    links: FixedIonContext,
    ter_lines: &'a [usize],
    /// Directed CONECT (from, to) serial pairs applying to the selected model.
    conect_edges: Vec<(i64, i64)>,
}

impl<'a> SolventContext<'a> {
    fn build(
        records: &'a PdbRecords,
        target_model: Option<i64>,
        prefix: &str,
    ) -> Result<Self, Error> {
        let mut groups: std::collections::HashMap<ResKey, Vec<&PdbAtomRecord>> =
            std::collections::HashMap::new();
        for a in records
            .atoms
            .iter()
            .filter(|a| a.info.model == target_model)
        {
            groups
                .entry((a.info.chain, a.info.residue_seq, a.info.insertion_code))
                .or_default()
                .push(a);
        }
        let conect_edges = records
            .conect
            .iter()
            .filter(|c| c.model.is_none() || c.model == target_model)
            .flat_map(|c| c.bonded.iter().map(move |b| (c.serial, *b)))
            .collect();
        Ok(Self {
            groups,
            links: FixedIonContext::build(records, target_model, prefix)?,
            ter_lines: &records.ter_lines,
            conect_edges,
        })
    }
}

/// Admission of one complete, neutral, unlinked EDO/GOL source group. Every
/// atom of the residue key must be a HETATM of the same code, exactly the CCD
/// heavy-atom set (each once, contiguous records, declared C/O element, no
/// altloc, occupancy 1.00, charge blank or 0, and for retention CCD-plausible
/// bond lengths), with no CONECT/LINK/SLTBRG involvement beyond the exact CCD
/// bond set. For retention only, the group may instead carry the complete CCD
/// hydrogen set (EDO 6, GOL 8) on top of the heavy atoms, each once with
/// literal CCD names, declared element H, the same occupancy/altloc/charge
/// rules, a plausible bond length to its named CCD parent, no other heavy atom
/// as close as the parent, a plausible H-parent-neighbour angle and no
/// coincident atoms; any partial, duplicate or unknown hydrogen rejects. A
/// CONECT set is either absent, the heavy CCD bonds, or the heavy bonds plus
/// every CCD parent-H bond (the latter only with observed hydrogens); in the
/// observed-hydrogen and modelled-OH lanes every declared pair must be listed
/// from both atoms, and the modelled-OH lane declares exactly the seven observed
/// parent-H bonds. For omission, a supplied CONECT set must also declare every
/// bond in both directions. Returns the group records in source order.
fn admit_solvent_group<'c, 'a>(
    rec: &PdbAtomRecord,
    spec: &SolventSpec,
    ctx: &'c SolventContext<'a>,
    retain: bool,
    model_oh: bool,
    require_reciprocal_conect: bool,
) -> Result<&'c [&'a PdbAtomRecord], Error> {
    let info = &rec.info;
    let key = (info.chain, info.residue_seq, info.insertion_code);
    let reject = |why: &str| {
        Err(Error::Policy(format!(
            "line {}: solvent {} {}{}{} rejected: {why}",
            rec.line,
            spec.code,
            info.chain,
            info.residue_seq,
            info.insertion_code.unwrap_or(' ')
        )))
    };
    let heavy_n = spec.atoms.len();
    let h_n: usize = spec.hydrogens.iter().map(|(_, h)| h.len()).sum();
    let group = ctx.groups.get(&key).map(Vec::as_slice).unwrap_or_default();
    let with_h = retain && group.len() == heavy_n + h_n;
    // Modelled-OH opt-in: GOL with all heavy atoms and 7 of its 8 CCD H.
    let partial_oh =
        retain && model_oh && spec.code == GOL_SPEC.code && group.len() + 1 == heavy_n + h_n;
    if group.len() != heavy_n && !with_h && !partial_oh {
        return reject(&if retain {
            format!(
                "residue key has {} atom record(s), expected the complete {heavy_n}-atom heavy set or the complete {}-atom set with every CCD hydrogen (no partial hydrogen set)",
                group.len(),
                heavy_n + h_n
            )
        } else {
            format!(
                "residue key has {} atom record(s), expected the complete {heavy_n}-atom set (heavy atoms only; source hydrogens are not admitted)",
                group.len()
            )
        });
    }
    if group.windows(2).any(|w| w[1].ordinal != w[0].ordinal + 1) {
        return reject("atom records are not contiguous");
    }
    if let (Some(first), Some(last)) = (group.first(), group.last()) {
        if ctx
            .ter_lines
            .iter()
            .any(|t| *t > first.line && *t < last.line)
        {
            return reject("atom records are not contiguous (TER inside the group)");
        }
    }
    let h_names: Vec<&str> = spec
        .hydrogens
        .iter()
        .flat_map(|(_, hs)| hs.iter().copied())
        .collect();
    let mut names: Vec<&str> = Vec::with_capacity(group.len());
    for a in group {
        let ai = &a.info;
        if ai.kind != AtomRecordKind::Hetatm || ai.residue_name.trim() != spec.code {
            return reject("residue key is shared with a different residue");
        }
        let name = ai.name.trim();
        let Some(expected) = spec
            .atoms
            .iter()
            .chain(h_names.iter().filter(|_| retain))
            .find(|n| **n == name)
        else {
            return reject(&format!("unexpected atom name {name:?}"));
        };
        if names.contains(expected) {
            return reject(&format!("duplicate atom {name}"));
        }
        names.push(expected);
        let want = &expected[..1];
        if a.element.known().map(String::as_str) != Some(want) {
            return reject(&format!(
                "atom {name} must declare element {want} in columns 77-78"
            ));
        }
        if matches!(a.formal_charge.known(), Some(&c) if c != 0) {
            return reject("a nonzero formal charge is declared");
        }
        if ai.altloc.is_some() {
            return reject("alternate locations are ambiguous");
        }
        if ai.occupancy != Some(1.0) {
            return reject("occupancy must be exactly 1.00");
        }
        if !a.position.is_finite() {
            return reject("non-finite coordinate");
        }
    }
    if !spec.atoms.iter().all(|n| names.contains(n)) {
        return reject("the CCD heavy-atom set is incomplete");
    }
    // The one absent hydrogen of a partial GOL must be a hydroxyl hydrogen;
    // a missing C-bound hydrogen is never modelled.
    let absent_h: Option<&str> = if partial_oh {
        let absent: Vec<&str> = h_names
            .iter()
            .copied()
            .filter(|n| !names.contains(n))
            .collect();
        match absent.as_slice() {
            [n] if GOL_OH_HYDROGENS.contains(n) => Some(*n),
            [n] => {
                return reject(&format!(
                    "the missing hydrogen {n} is C-bound; only one missing hydroxyl hydrogen may be modelled"
                ))
            }
            _ => return reject("exactly one hydroxyl hydrogen may be missing"),
        }
    } else {
        None
    };
    let position = |n: &str| {
        group
            .iter()
            .find(|a| a.info.name.trim() == n)
            .map(|a| a.position)
    };
    for &(p, q) in spec.bonds.iter().filter(|_| retain) {
        let (Some(pp), Some(qp)) = (position(p), position(q)) else {
            return reject("a CCD bond atom is missing");
        };
        let d = (pp - qp).norm();
        let (lo, hi) = spec.bond_range(p, q);
        if !(lo..=hi).contains(&d) {
            return reject(&format!(
                "{p}-{q} distance {d:.3} A is outside the plausible [{lo}, {hi}] A range"
            ));
        }
    }
    if with_h || partial_oh {
        if let Err(why) = check_observed_hydrogens(spec, group, absent_h) {
            return reject(&why);
        }
    }
    // Intra-residue CONECT covering every CCD bond (each directed pair at most
    // once) is admitted; any external, unknown, repeated or partial set is not.
    // Omission additionally requires each supplied bond in both directions.
    let serial_name: std::collections::HashMap<i64, &str> = group
        .iter()
        .map(|a| (a.info.serial, a.info.name.trim()))
        .collect();
    if serial_name.len() != group.len() {
        return reject("atom serials are not unique within the group");
    }
    let h_bonds: Vec<(&str, &str)> = spec
        .hydrogens
        .iter()
        .flat_map(|&(p, hs)| hs.iter().map(move |&h| (p, h)))
        .collect();
    let mut directed = std::collections::HashSet::new();
    let mut declared = std::collections::BTreeSet::new();
    for &(from, to) in &ctx.conect_edges {
        let (f, t) = (serial_name.get(&from), serial_name.get(&to));
        if f.is_none() && t.is_none() {
            continue;
        }
        let (Some(f), Some(t)) = (f, t) else {
            return reject("a CONECT record links this group to another atom");
        };
        // Heavy bonds keep their CCD orientation; other pairs stay name-sorted.
        let edge = if spec.bonds.contains(&(*f, *t)) {
            (*f, *t)
        } else if spec.bonds.contains(&(*t, *f)) || f >= t {
            (*t, *f)
        } else {
            (*f, *t)
        };
        let heavy_bond = spec.bonds.contains(&edge);
        // Parent-H CCD bond in either spelling of the pair.
        let h_bond = h_bonds.contains(&(*f, *t)) || h_bonds.contains(&(*t, *f));
        if !heavy_bond && !h_bond {
            return reject(&format!("CONECT {f}-{t} is not a {} CCD bond", spec.code));
        }
        if !directed.insert((from, to)) {
            return reject("a CONECT bond is repeated");
        }
        declared.insert(edge);
    }
    // Complete observed-hydrogen lane: every declared covalent pair must be
    // listed from both atoms (wwPDB CONECT is directed), exactly once each.
    // Heavy-only groups keep their historical directed-set acceptance.
    if with_h || partial_oh || spec.strict_conect {
        let serial_of = |n: &str| {
            group
                .iter()
                .find(|a| a.info.name.trim() == n)
                .map(|a| a.info.serial)
        };
        for &(p, q) in &declared {
            let (Some(sp), Some(sq)) = (serial_of(p), serial_of(q)) else {
                return reject("a CONECT atom is missing");
            };
            if !directed.contains(&(sp, sq)) || !directed.contains(&(sq, sp)) {
                return reject(&format!(
                    "CONECT {p}-{q} is not declared reciprocally from both atoms"
                ));
            }
        }
    }
    let declared_h = declared.iter().filter(|e| !spec.bonds.contains(e)).count();
    let declared_heavy = declared.len() - declared_h;
    if !declared.is_empty() && declared_heavy != spec.bonds.len() {
        return reject("CONECT declares only part of the CCD bond set");
    }
    // A partial GOL can only declare the bonds of its observed hydrogens.
    if declared_h != 0 && declared_h != h_bonds.len() - usize::from(partial_oh) {
        return reject("CONECT declares only part of the CCD hydrogen bond set");
    }
    if require_reciprocal_conect {
        let mut one_way: Vec<(&str, &str)> = directed
            .iter()
            .filter(|&&(from, to)| !directed.contains(&(to, from)))
            .map(|(from, to)| (serial_name[from], serial_name[to]))
            .collect();
        one_way.sort_unstable();
        if let Some((f, t)) = one_way.first() {
            return reject(&format!(
                "CONECT {f}-{t} is not declared in both directions (omission needs reciprocal CONECT)"
            ));
        }
    }
    if ctx.links.linked_keys.contains(&key) {
        return reject("a LINK/SLTBRG record involves this residue key");
    }
    Ok(group)
}

/// RCSB chemical-component-dictionary `SO4` (sulfate ion, formal charge -2):
/// atoms `S`, `O1`, `O2`, `O3`, `O4`; bonds S=O1, S=O2 (double), S-O3, S-O4
/// (single); formal charge -1 on `O3`/`O4`, 0 elsewhere.
struct SulfateSpec {
    code: &'static str,
    atoms: &'static [(&'static str, Element, i8)],
    bonds: &'static [(&'static str, BondOrder)],
}

const SULFATE_SPEC: SulfateSpec = SulfateSpec {
    code: "SO4",
    atoms: &[
        ("S", Element::S, 0),
        ("O1", Element::O, 0),
        ("O2", Element::O, 0),
        ("O3", Element::O, -1),
        ("O4", Element::O, -1),
    ],
    bonds: &[
        ("O1", BondOrder::Double),
        ("O2", BondOrder::Double),
        ("O3", BondOrder::Single),
        ("O4", BondOrder::Single),
    ],
};

/// Source S-O length (A) of a retained sulfate (ideal 1.47; PDB models vary).
const SULFATE_S_O_RANGE_ANGSTROM: std::ops::RangeInclusive<f64> = 1.30..=1.70;
/// O-S-O angle (degrees) of a retained sulfate (ideal tetrahedral 109.5).
const SULFATE_O_S_O_DEGREES: std::ops::RangeInclusive<f64> = 95.0..=125.0;
/// A heavy atom of another residue closer than this to a sulfate O (to its S:
/// `SULFATE_S_CONTACT_MIN_ANGSTROM`) is a covalent-range contact, not a
/// non-bonded neighbour; the sulfate is then not a standalone ion.
const SULFATE_O_CONTACT_MIN_ANGSTROM: f64 = 2.0;
const SULFATE_S_CONTACT_MIN_ANGSTROM: f64 = 2.4;
/// A metal (or HETATM of undeclared element) this close to a sulfate O is a
/// possible coordination context the fixed-sulfate model does not represent.
const SULFATE_METAL_CONTACT_MAX_ANGSTROM: f64 = 3.2;

/// Elements that cannot form a coordination context with a sulfate O.
fn is_nonmetal_symbol(symbol: &str) -> bool {
    matches!(
        symbol,
        "H" | "D"
            | "B"
            | "C"
            | "N"
            | "O"
            | "F"
            | "Si"
            | "P"
            | "S"
            | "Cl"
            | "Se"
            | "Br"
            | "I"
            | "As"
    )
}

/// Admission of one standalone sulfate dianion: exactly the five CCD atoms
/// once each (`S`, `O1`..`O4`), contiguous `HETATM` records of code `SO4`,
/// declared S/O elements, no source hydrogen or other atom, no altloc,
/// occupancy exactly 1.00, a declared formal charge (columns 79-80) only where
/// it equals the CCD charge (blank is accepted per atom, never guessed away),
/// S-O and O-S-O geometry within the sulfate ranges, no LINK/SLTBRG, CONECT
/// either absent or exactly the four S-O bonds listed once from both atoms,
/// and no covalent-range contact with, nor metal/undeclared-element `HETATM`
/// within coordination distance of, any other atom of the selected model.
fn admit_sulfate_group<'c, 'a>(
    rec: &PdbAtomRecord,
    ctx: &'c SolventContext<'a>,
) -> Result<&'c [&'a PdbAtomRecord], Error> {
    let info = &rec.info;
    let key = (info.chain, info.residue_seq, info.insertion_code);
    let reject = |why: &str| {
        Err(Error::Policy(format!(
            "line {}: sulfate SO4 {}{}{} rejected: {why}",
            rec.line,
            info.chain,
            info.residue_seq,
            info.insertion_code.unwrap_or(' ')
        )))
    };
    let group = ctx.groups.get(&key).map(Vec::as_slice).unwrap_or_default();
    if group.len() != SULFATE_SPEC.atoms.len() {
        return reject(&format!(
            "residue key has {} atom record(s), expected exactly the {} CCD atoms (no source hydrogen, no partial group)",
            group.len(),
            SULFATE_SPEC.atoms.len()
        ));
    }
    if group.windows(2).any(|w| w[1].ordinal != w[0].ordinal + 1) {
        return reject("atom records are not contiguous");
    }
    if let (Some(first), Some(last)) = (group.first(), group.last()) {
        if ctx
            .ter_lines
            .iter()
            .any(|t| *t > first.line && *t < last.line)
        {
            return reject("atom records are not contiguous (TER inside the group)");
        }
    }
    let mut seen: Vec<&str> = Vec::with_capacity(group.len());
    for a in group {
        let ai = &a.info;
        if ai.kind != AtomRecordKind::Hetatm || ai.residue_name.trim() != SULFATE_SPEC.code {
            return reject("residue key is shared with a different residue");
        }
        let name = ai.name.trim();
        let Some(&(expected, element, formal)) =
            SULFATE_SPEC.atoms.iter().find(|(n, _, _)| *n == name)
        else {
            return reject(&format!("unexpected atom name {name:?}"));
        };
        if seen.contains(&expected) {
            return reject(&format!("duplicate atom {name}"));
        }
        seen.push(expected);
        if a.element.known().map(String::as_str) != Some(element.symbol()) {
            return reject(&format!(
                "atom {name} must declare element {} in columns 77-78",
                element.symbol()
            ));
        }
        match a.formal_charge.known() {
            Some(&c) if c != formal => {
                return reject(&format!(
                    "atom {name} declares formal charge {c}, conflicting with the CCD SO4 charge {formal}"
                ));
            }
            _ => {}
        }
        if ai.altloc.is_some() {
            return reject("alternate locations are ambiguous");
        }
        if ai.occupancy != Some(1.0) {
            return reject("occupancy must be exactly 1.00");
        }
        if !a.position.is_finite() {
            return reject("non-finite coordinate");
        }
    }
    let at = |n: &str| {
        group
            .iter()
            .find(|a| a.info.name.trim() == n)
            .map(|a| a.position)
    };
    let Some(s) = at("S") else {
        return reject("the CCD atom set is incomplete");
    };
    let mut o_vecs: Vec<Vec3> = Vec::with_capacity(4);
    for (o, _) in SULFATE_SPEC.bonds {
        let Some(op) = at(o) else {
            return reject("the CCD atom set is incomplete");
        };
        let d = (op - s).norm();
        if !SULFATE_S_O_RANGE_ANGSTROM.contains(&d) {
            return reject(&format!(
                "S-{o} distance {d:.3} A is outside the plausible [{}, {}] A range",
                SULFATE_S_O_RANGE_ANGSTROM.start(),
                SULFATE_S_O_RANGE_ANGSTROM.end()
            ));
        }
        o_vecs.push(op - s);
    }
    for i in 0..o_vecs.len() {
        for j in (i + 1)..o_vecs.len() {
            let (u, v) = (o_vecs[i], o_vecs[j]);
            let cos = (u.dot(v) / (u.norm() * v.norm())).clamp(-1.0, 1.0);
            let deg = cos.acos().to_degrees();
            if !SULFATE_O_S_O_DEGREES.contains(&deg) {
                return reject(&format!(
                    "O{}-S-O{} angle {deg:.1} degrees is outside the tetrahedral [{}, {}] range",
                    i + 1,
                    j + 1,
                    SULFATE_O_S_O_DEGREES.start(),
                    SULFATE_O_S_O_DEGREES.end()
                ));
            }
        }
    }
    // CONECT: absent, or exactly S-Ox for the four oxygens, each directed edge
    // once from both atoms (wwPDB lists every covalent pair from both ends).
    let serial_name: std::collections::HashMap<i64, &str> = group
        .iter()
        .map(|a| (a.info.serial, a.info.name.trim()))
        .collect();
    if serial_name.len() != group.len() {
        return reject("atom serials are not unique within the group");
    }
    let mut directed = std::collections::HashSet::new();
    for &(from, to) in &ctx.conect_edges {
        let (f, t) = (serial_name.get(&from), serial_name.get(&to));
        if f.is_none() && t.is_none() {
            continue;
        }
        let (Some(f), Some(t)) = (f, t) else {
            return reject("a CONECT record links this group to another atom");
        };
        let s_o = (*f == "S") != (*t == "S");
        if !s_o {
            return reject(&format!("CONECT {f}-{t} is not an SO4 CCD bond"));
        }
        if !directed.insert((from, to)) {
            return reject("a CONECT bond is repeated");
        }
    }
    // Distinct directed S-O edges number 8 only when all four bonds are listed
    // from both atoms, so this also rejects one-way declarations.
    if !directed.is_empty() && directed.len() != 2 * SULFATE_SPEC.bonds.len() {
        return reject("CONECT declares only part of the SO4 CCD bond set (each S-O bond must be listed from both atoms)");
    }
    if ctx.links.linked_keys.contains(&key) {
        return reject("a LINK/SLTBRG record involves this residue key");
    }
    if let Err(why) = check_component_contacts(group, ctx, key, "fixed-sulfate", |n| {
        (
            if n == "S" {
                SULFATE_S_CONTACT_MIN_ANGSTROM
            } else {
                SULFATE_O_CONTACT_MIN_ANGSTROM
            },
            n != "S",
        )
    }) {
        return reject(&why);
    }
    Ok(group)
}

/// Bounded contact context of one retained component against every other atom
/// of the selected model (any chain, even when not selected). `site(name)`
/// gives the covalent-range floor (A) of a heavy atom and whether it is a
/// possible metal-coordinating site. Hydrogens of either side are ignored.
fn check_component_contacts(
    group: &[&PdbAtomRecord],
    ctx: &SolventContext<'_>,
    key: ResKey,
    model_label: &str,
    site: impl Fn(&str) -> (f64, bool),
) -> Result<(), String> {
    let mut others: Vec<&&PdbAtomRecord> = ctx
        .groups
        .iter()
        .filter(|(k, _)| **k != key)
        .flat_map(|(_, v)| v)
        .collect();
    others.sort_by_key(|a| a.ordinal);
    for other in others {
        let element = other.element.known().map(String::as_str);
        let is_h = matches!(element, Some("H" | "D"));
        let metal_like = match element {
            Some(sym) => !is_nonmetal_symbol(sym),
            None => other.info.kind == AtomRecordKind::Hetatm,
        };
        for a in group
            .iter()
            .filter(|a| !matches!(a.element.known().map(String::as_str), Some("H")))
        {
            let name = a.info.name.trim();
            let d = (other.position - a.position).norm();
            if !d.is_finite() {
                return Err("non-finite contact distance".to_owned());
            }
            let (covalent_min, coordinating) = site(name);
            if !is_h && d < covalent_min {
                return Err(format!(
                    "{name} lies {d:.3} A from {} {} (line {}), a covalent-range contact",
                    other.info.name.trim(),
                    other.info.residue_name.trim(),
                    other.line
                ));
            }
            if coordinating && metal_like && d <= SULFATE_METAL_CONTACT_MAX_ANGSTROM {
                return Err(format!(
                    "{name} lies {d:.3} A from {} {} (line {}), a possible metal coordination context that the {model_label} model does not represent",
                    other.info.name.trim(),
                    other.info.residue_name.trim(),
                    other.line
                ));
            }
        }
    }
    Ok(())
}

/// DMS heavy-atom geometry windows. Reference values: Reuter 2017, "Structural
/// parameters of dimethyl sulfoxide, DMSO, at 100 K" (Acta Cryst. E 73,
/// https://journals.iucr.org/e/issues/2017/10/00/wm5409/): mean O-S-C
/// 106.57 deg, C-S-C 97.73 deg, S-O 1.5040 A, mean S-C 1.783 A. The half-widths
/// (0.15 A, 15 deg) follow the existing SO4 margin pattern and are policy
/// tolerances, not fitted to any dataset. The inclusive S=O and S-C windows
/// meet at 1.65 A; the O/C atom identities are still enforced separately.
const DMS_S_O_RANGE_ANGSTROM: (f64, f64) = (1.35, 1.65);
const DMS_S_C_RANGE_ANGSTROM: (f64, f64) = (1.65, 1.95);
const DMS_C_S_C_DEGREES: std::ops::RangeInclusive<f64> = 82.0..=113.0;
const DMS_O_S_C_DEGREES: std::ops::RangeInclusive<f64> = 92.0..=122.0;
/// Covalent-range floors (A) of other-residue heavy atoms to DMS atoms; the S
/// and O floors equal the SO4 ones, C uses the O floor.
const DMS_C_CONTACT_MIN_ANGSTROM: f64 = 2.0;

/// Admission of one standalone neutral DMS group: the shared EDO/GOL-style
/// group admission (4 heavy atoms or 4 + the complete 6 named methyl H, exact
/// names/elements, no altloc, occupancy 1.00, neutral or blank charge, no
/// LINK/SLTBRG, CONECT absent or exactly the CCD bonds reciprocally) with
/// sulfoxide bond lengths, then pyramidal S angles and the contact context
/// (covalent-range overlap, and a metal or undeclared-element `HETATM` within
/// coordination distance of either O or S).
fn admit_dms_group<'c, 'a>(
    rec: &PdbAtomRecord,
    ctx: &'c SolventContext<'a>,
) -> Result<&'c [&'a PdbAtomRecord], Error> {
    let group = admit_solvent_group(rec, &DMS_SPEC, ctx, true, false, false)?;
    let info = &rec.info;
    let key = (info.chain, info.residue_seq, info.insertion_code);
    let reject = |why: &str| {
        Err(Error::Policy(format!(
            "line {}: DMS {}{}{} rejected: {why}",
            rec.line,
            info.chain,
            info.residue_seq,
            info.insertion_code.unwrap_or(' ')
        )))
    };
    let at = |n: &str| {
        group
            .iter()
            .find(|a| a.info.name.trim() == n)
            .map(|a| a.position)
    };
    let (Some(s), Some(o), Some(c1), Some(c2)) = (at("S"), at("O"), at("C1"), at("C2")) else {
        return reject("the CCD heavy-atom set is incomplete");
    };
    let angle = |a: Vec3, b: Vec3| {
        let (u, v) = (a - s, b - s);
        (u.dot(v) / (u.norm() * v.norm()))
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees()
    };
    for (label, deg, window) in [
        ("O-S-C1", angle(o, c1), &DMS_O_S_C_DEGREES),
        ("O-S-C2", angle(o, c2), &DMS_O_S_C_DEGREES),
        ("C1-S-C2", angle(c1, c2), &DMS_C_S_C_DEGREES),
    ] {
        if !window.contains(&deg) {
            return reject(&format!(
                "{label} angle {deg:.1} degrees is outside the sulfoxide [{}, {}] range",
                window.start(),
                window.end()
            ));
        }
    }
    if let Err(why) = check_component_contacts(group, ctx, key, "fixed-DMS", |n| match n {
        "S" => (SULFATE_S_CONTACT_MIN_ANGSTROM, true),
        "O" => (SULFATE_O_CONTACT_MIN_ANGSTROM, true),
        _ => (DMS_C_CONTACT_MIN_ANGSTROM, false),
    }) {
        return reject(&why);
    }
    Ok(group)
}

/// Covalent-range floor (A) of other-residue heavy atoms to any PEG heavy atom.
const PEG_CONTACT_MIN_ANGSTROM: f64 = 2.0;

/// Admission of one standalone neutral PEG group: the shared group admission
/// (7 heavy atoms or 7 + the complete 10 CCD hydrogens, exact names/elements,
/// no altloc, occupancy 1.00, neutral or blank charge, no LINK/SLTBRG, CONECT
/// absent or exactly the reciprocal CCD bonds) followed by the contact context:
/// no covalent-range other-residue heavy atom, and no metal or
/// undeclared-element `HETATM` within coordination distance of an oxygen.
fn admit_peg_group<'c, 'a>(
    rec: &PdbAtomRecord,
    ctx: &'c SolventContext<'a>,
) -> Result<&'c [&'a PdbAtomRecord], Error> {
    let group = admit_solvent_group(rec, &PEG_SPEC, ctx, true, false, false)?;
    let info = &rec.info;
    let key = (info.chain, info.residue_seq, info.insertion_code);
    if let Err(why) = check_component_contacts(group, ctx, key, "fixed-PEG", |n| {
        (PEG_CONTACT_MIN_ANGSTROM, n.starts_with('O'))
    }) {
        return Err(Error::Policy(format!(
            "line {}: PEG {}{}{} rejected: {why}",
            rec.line,
            info.chain,
            info.residue_seq,
            info.insertion_code.unwrap_or(' ')
        )));
    }
    Ok(group)
}

/// Geometry of a complete observed hydrogen set against the CCD parents.
fn check_observed_hydrogens(
    spec: &SolventSpec,
    group: &[&PdbAtomRecord],
    absent: Option<&str>,
) -> Result<(), String> {
    let at = |n: &str| {
        group
            .iter()
            .find(|a| a.info.name.trim() == n)
            .map(|a| a.position)
    };
    let missing = || Err("a CCD atom is missing".to_owned());
    for &(parent, hnames) in spec.hydrogens {
        let Some(pp) = at(parent) else {
            return missing();
        };
        let neighbours: Vec<Vec3> = spec
            .bonds
            .iter()
            .filter_map(|&(a, b)| match (a == parent, b == parent) {
                (true, _) => at(b),
                (_, true) => at(a),
                _ => None,
            })
            .collect();
        for &h in hnames {
            if absent == Some(h) {
                continue;
            }
            let Some(hp) = at(h) else {
                return missing();
            };
            let d = (hp - pp).norm();
            if !SOURCE_H_BOND_RANGE_ANGSTROM.contains(&d) {
                return Err(format!(
                    "hydrogen {h} lies {d:.3} A from its parent {parent}, outside the plausible [{}, {}] A range",
                    SOURCE_H_BOND_RANGE_ANGSTROM.start(),
                    SOURCE_H_BOND_RANGE_ANGSTROM.end()
                ));
            }
            for other in spec.atoms.iter().filter(|n| **n != parent) {
                let Some(op) = at(other) else {
                    return missing();
                };
                let od = (hp - op).norm();
                if od <= d || od < SOLVENT_H_NON_PARENT_MIN_ANGSTROM {
                    return Err(format!(
                        "hydrogen {h} is {od:.3} A from {other}, not clearly bonded to its CCD parent {parent}"
                    ));
                }
            }
            for np in &neighbours {
                let (u, v) = (hp - pp, *np - pp);
                let cos = (u.dot(v) / (u.norm() * v.norm())).clamp(-1.0, 1.0);
                let angle = cos.acos().to_degrees();
                if !SOLVENT_H_ANGLE_DEGREES.contains(&angle) {
                    return Err(format!(
                        "hydrogen {h} makes an implausible {angle:.1} degree angle at parent {parent}"
                    ));
                }
            }
        }
    }
    for (i, a) in group.iter().enumerate() {
        for b in &group[i + 1..] {
            let d = (a.position - b.position).norm();
            let both_h = a.element.known().map(String::as_str) == Some("H")
                && b.element.known().map(String::as_str) == Some("H");
            let floor = if both_h {
                SOLVENT_H_H_MIN_ANGSTROM
            } else {
                SOLVENT_ATOM_COINCIDENT_MIN_ANGSTROM
            };
            if d.is_nan() || d < floor {
                return Err(format!(
                    "atoms {} and {} are coincident ({d:.3} A apart)",
                    a.info.name.trim(),
                    b.info.name.trim()
                ));
            }
        }
    }
    // Geminal hydrogens of a parent with two heavy neighbours and a defined
    // neighbour plane must sit in opposite hemispheres of that plane.
    for &(parent, hnames) in spec.hydrogens {
        let &[h1, h2] = hnames else { continue };
        let neighbours: Vec<Vec3> = spec
            .bonds
            .iter()
            .filter_map(|&(a, b)| match (a == parent, b == parent) {
                (true, _) => at(b),
                (_, true) => at(a),
                _ => None,
            })
            .collect();
        let (Some(pp), Some(p1), Some(p2), [n1, n2]) =
            (at(parent), at(h1), at(h2), neighbours.as_slice())
        else {
            continue;
        };
        let normal = (*n1 - pp).cross(*n2 - pp);
        let len = normal.norm();
        if len <= SOLVENT_PLANE_MIN_CROSS {
            continue;
        }
        let (s1, s2) = (normal.dot(p1 - pp) / len, normal.dot(p2 - pp) / len);
        if s1 * s2 >= 0.0
            || s1.abs() < SOLVENT_GEMINAL_MIN_OFFSET_ANGSTROM
            || s2.abs() < SOLVENT_GEMINAL_MIN_OFFSET_ANGSTROM
        {
            return Err(format!(
                "geminal hydrogens {h1} and {h2} of {parent} are not in opposite hemispheres of the heavy-neighbour plane"
            ));
        }
    }
    Ok(())
}

/// Retention admission of one EDO/GOL group. With `model_oh`, a GOL missing
/// exactly one hydroxyl hydrogen is additionally admitted when no covalent-range
/// atom or metal/undeclared-element `HETATM` lies near it; every other group is
/// admitted exactly as before.
fn admit_retained_solvent<'c, 'a>(
    rec: &PdbAtomRecord,
    spec: &SolventSpec,
    ctx: &'c SolventContext<'a>,
    model_oh: bool,
) -> Result<&'c [&'a PdbAtomRecord], Error> {
    let group = admit_solvent_group(rec, spec, ctx, true, model_oh, false)?;
    let full = spec.atoms.len() + spec.hydrogens.iter().map(|(_, h)| h.len()).sum::<usize>();
    if group.len() + 1 != full || !model_oh || spec.code != GOL_SPEC.code {
        return Ok(group);
    }
    let info = &rec.info;
    let key = (info.chain, info.residue_seq, info.insertion_code);
    let absent = GOL_SPEC
        .hydrogens
        .iter()
        .find(|(_, hs)| {
            hs.iter()
                .all(|h| !group.iter().any(|a| a.info.name.trim() == *h))
        })
        .map(|(parent, _)| *parent);
    if let Err(why) = check_component_contacts(group, ctx, key, "modelled-GOL-OH", |n| {
        (GOL_CONTACT_MIN_ANGSTROM, Some(n) == absent)
    }) {
        return Err(Error::Policy(format!(
            "line {}: solvent GOL {}{}{} rejected: {why}",
            rec.line,
            info.chain,
            info.residue_seq,
            info.insertion_code.unwrap_or(' ')
        )));
    }
    Ok(group)
}

/// Admission of one complete solvent group for box-scoped omission: the common
/// group admission plus strict clearance from the search box.
fn admit_omitted_solvent(
    rec: &PdbAtomRecord,
    spec: &SolventSpec,
    ctx: &SolventContext<'_>,
    scope: &SolventOmissionScope,
) -> Result<OmittedSolventGroup, Error> {
    let info = &rec.info;
    let key = (info.chain, info.residue_seq, info.insertion_code);
    let group = admit_solvent_group(rec, spec, ctx, false, false, true)?;
    let mut min_distance = f64::INFINITY;
    for a in group {
        let d = box_shell_distance(a.position, &scope.search_box);
        if !d.is_finite() {
            return Err(Error::Policy(format!(
                "line {}: omitted-solvent {} rejected: box distance is not finite",
                rec.line, spec.code
            )));
        }
        min_distance = min_distance.min(d);
    }
    if min_distance <= scope.required_clearance_angstrom {
        return Err(Error::Policy(format!(
            "line {}: omitted-solvent {} {}{}{} rejected: lies {min_distance:.3} A from the search box (<= {:.3} A cutoff+grid clearance); in-pocket solvent is not omitted",
            rec.line,
            spec.code,
            info.chain,
            info.residue_seq,
            info.insertion_code.unwrap_or(' '),
            scope.required_clearance_angstrom
        )));
    }
    Ok(OmittedSolventGroup {
        chain: key.0,
        residue_seq: key.1,
        insertion_code: key.2,
        residue_name: spec.code.to_owned(),
        model: info.model,
        atom_names: group
            .iter()
            .map(|a| a.info.name.trim().to_owned())
            .collect(),
        source_serials: group.iter().map(|a| a.info.serial).collect(),
        source_lines: group.iter().map(|a| a.line).collect(),
        min_distance_to_box_angstrom: min_distance,
    })
}

pub(super) fn build_adj(n: usize, bonds: &[Bond]) -> Vec<Vec<(usize, usize)>> {
    let mut adj = vec![Vec::new(); n];
    for (edge, b) in bonds.iter().enumerate() {
        adj[b.atom_a].push((b.atom_b, edge));
        adj[b.atom_b].push((b.atom_a, edge));
    }
    adj
}

fn unit(v: Vec3) -> Option<Vec3> {
    v.try_normalize(1e-6).ok()
}

fn orthogonal(v: Vec3) -> Option<Vec3> {
    let axis = [
        Vec3::new(1., 0., 0.),
        Vec3::new(0., 1., 0.),
        Vec3::new(0., 0., 1.),
    ]
    .into_iter()
    .min_by(|a, b| v.dot(*a).abs().total_cmp(&v.dot(*b).abs()))?;
    unit(axis - v * axis.dot(v))
}

fn spatial_order(a: Vec3, b: Vec3) -> std::cmp::Ordering {
    a.x.total_cmp(&b.x)
        .then_with(|| a.y.total_cmp(&b.y))
        .then_with(|| a.z.total_cmp(&b.z))
}

/// Local geometry of one generated solvent hydrogen `h` on `parent`: plausible
/// X-H length, plausible angle to every other neighbour of the parent, and the
/// existing solvent-hydrogen floors (non-parent heavy atom 1.5 A, other
/// hydrogen 1.0 A) to every other atom of the whole receptor.
fn check_generated_hydrogen_geometry(
    label: &str,
    parent_name: &str,
    atoms: &[ReceptorAtom],
    adj: &[Vec<(usize, usize)>],
    h: usize,
    parent: usize,
) -> Result<(), Error> {
    let (ha, pa) = (&atoms[h], &atoms[parent]);
    let (hp, pp) = (ha.position_angstrom, pa.position_angstrom);
    let length = (hp - pp).norm();
    if !hp.is_finite() || !SOURCE_H_BOND_RANGE_ANGSTROM.contains(&length) {
        return Err(Error::Geometry(format!(
            "{label} has an implausible O-H length {length:.3} A"
        )));
    }
    for &(n, _) in &adj[parent] {
        if n == h {
            continue;
        }
        let (u, v) = (hp - pp, atoms[n].position_angstrom - pp);
        let angle = (u.dot(v) / (u.norm() * v.norm()))
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees();
        if !SOLVENT_H_ANGLE_DEGREES.contains(&angle) {
            return Err(Error::Geometry(format!(
                "{label} makes an implausible {angle:.1} degree angle at {}",
                parent_name
            )));
        }
    }
    for (i, other) in atoms.iter().enumerate() {
        if i == h || i == parent {
            continue;
        }
        let dist = (other.position_angstrom - hp).norm();
        let floor = if other.element == Element::H {
            SOLVENT_H_H_MIN_ANGSTROM
        } else {
            SOLVENT_H_NON_PARENT_MIN_ANGSTROM
        };
        if dist.is_nan() || dist < floor {
            return Err(Error::Geometry(format!(
                "{label} would lie {dist:.3} A from {} {}{} (< {floor} A)",
                other.atom_name, other.residue_name, other.residue_seq
            )));
        }
    }
    Ok(())
}

/// Each modelled hydroxyl H must be unique, finite, bonded only to its named O
/// parent at a plausible length and angle, and clear of every other atom of the
/// whole receptor by the existing solvent-hydrogen floors (non-parent heavy
/// atom 1.5 A, other hydrogen 1.0 A).
fn check_modeled_hydrogens(
    atoms: &[ReceptorAtom],
    adj: &[Vec<(usize, usize)>],
    decls: &[ModeledSolventHydrogenDecl],
) -> Result<(), Error> {
    for d in decls {
        let label = format!(
            "modelled hydrogen {} of GOL {}{}{}",
            d.atom_name,
            d.chain,
            d.residue_seq,
            d.insertion_code.unwrap_or(' ')
        );
        let same = |a: &ReceptorAtom| {
            (a.chain, a.residue_seq, a.insertion_code) == (d.chain, d.residue_seq, d.insertion_code)
                && a.retained_solvent
        };
        let mut found = atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| same(a) && a.atom_name == d.atom_name);
        let (Some((h, ha)), None) = (found.next(), found.next()) else {
            return Err(Error::Geometry(format!("{label} is not unique")));
        };
        let &[(parent, _)] = adj[h].as_slice() else {
            return Err(Error::Geometry(format!("{label} is not singly bonded")));
        };
        let pa = &atoms[parent];
        if ha.element != Element::H
            || !matches!(ha.source, AtomSource::Generated)
            || pa.element != Element::O
            || pa.atom_name != d.parent_atom_name
            || !same(pa)
        {
            return Err(Error::Geometry(format!(
                "{label} does not sit on its CCD hydroxyl parent {}",
                d.parent_atom_name
            )));
        }
        check_generated_hydrogen_geometry(&label, &d.parent_atom_name, atoms, adj, h, parent)?;
    }
    Ok(())
}

/// Every hydrogen constructed for a heavy-only PEG group gets the modelled-H
/// local geometry and whole-receptor clash checks (existing 1.5 A heavy / 1.0 A
/// hydrogen floors), so a placement that collides with another residue fails
/// closed even though all heavy-atom contacts passed admission.
fn check_generated_peg_hydrogens(
    atoms: &[ReceptorAtom],
    adj: &[Vec<(usize, usize)>],
    groups: &[ResKey],
) -> Result<(), Error> {
    for (h, ha) in atoms.iter().enumerate() {
        if !(ha.retained_peg
            && ha.element == Element::H
            && matches!(ha.source, AtomSource::Generated)
            && groups.contains(&(ha.chain, ha.residue_seq, ha.insertion_code)))
        {
            continue;
        }
        let label = format!(
            "modelled hydrogen {} of PEG {}{}{}",
            ha.atom_name,
            ha.chain,
            ha.residue_seq,
            ha.insertion_code.unwrap_or(' ')
        );
        let &[(parent, _)] = adj[h].as_slice() else {
            return Err(Error::Geometry(format!("{label} is not singly bonded")));
        };
        check_generated_hydrogen_geometry(&label, &atoms[parent].atom_name, atoms, adj, h, parent)?;
    }
    Ok(())
}

/// Every source hydrogen of a complete observed PEG gets the same whole-receptor
/// floors as a constructed one (non-parent heavy atom 1.5 A, other hydrogen
/// 1.0 A) against every atom outside its own group. Bonded and within-group
/// pairs are already justified by `check_observed_hydrogens`.
fn check_observed_peg_hydrogen_clashes(
    atoms: &[ReceptorAtom],
    groups: &[ResKey],
) -> Result<(), Error> {
    let key = |a: &ReceptorAtom| (a.chain, a.residue_seq, a.insertion_code);
    for ha in atoms.iter().filter(|a| {
        a.retained_peg
            && a.element == Element::H
            && !matches!(a.source, AtomSource::Generated)
            && groups.contains(&key(a))
    }) {
        for other in atoms.iter().filter(|o| key(o) != key(ha)) {
            let dist = (other.position_angstrom - ha.position_angstrom).norm();
            let floor = if other.element == Element::H {
                SOLVENT_H_H_MIN_ANGSTROM
            } else {
                SOLVENT_H_NON_PARENT_MIN_ANGSTROM
            };
            if dist.is_nan() || dist < floor {
                return Err(Error::Geometry(format!(
                    "observed hydrogen {} of PEG {}{}{} lies {dist:.3} A from {} {}{} (< {floor} A)",
                    ha.atom_name,
                    ha.chain,
                    ha.residue_seq,
                    ha.insertion_code.unwrap_or(' '),
                    other.atom_name,
                    other.residue_name,
                    other.residue_seq
                )));
            }
        }
    }
    Ok(())
}

fn place_hydrogens(
    atoms: &[ReceptorAtom],
    adj: &[Vec<(usize, usize)>],
    i: usize,
    missing: usize,
) -> Option<Vec<Vec3>> {
    let atom = &atoms[i];
    let center = atom.position_angstrom;
    let mut neighbors: Vec<(usize, Vec3)> = adj[i]
        .iter()
        .map(|&(j, _)| unit(atoms[j].position_angstrom - center).map(|dir| (j, dir)))
        .collect::<Option<_>>()?;
    neighbors.sort_by(|a, b| spatial_order(a.1, b.1));
    let directions: Vec<Vec3> = neighbors.iter().map(|&(_, d)| d).collect();
    let h = atom.hybrid;
    let generated = match (h, directions.as_slice(), missing) {
        (Hybrid::Planar, [a, b], 1) => {
            let bisector = unit(-(*a + *b)).or_else(|| orthogonal(*a))?;
            vec![bisector]
        }
        (Hybrid::Tetrahedral, [a, b, c], 1) => {
            let dir = unit(-(*a + *b + *c))
                .or_else(|| unit(a.cross(*b)))
                .or_else(|| orthogonal(*a))?;
            vec![dir]
        }
        (Hybrid::Tetrahedral, [a, b], 1 | 2) => {
            let anti_dir = unit(-(*a + *b)).or_else(|| orthogonal(*a))?;
            let normal_dir = unit(a.cross(*b)).or_else(|| orthogonal(*a))?;
            let anti = anti_dir * (1_f64 / 3.).sqrt();
            let normal = normal_dir * (2_f64 / 3.).sqrt();
            [anti + normal, anti - normal][..missing].to_vec()
        }
        (Hybrid::Planar | Hybrid::Tetrahedral, [a], 1..=3) => {
            let neighbor = neighbors[0].0;
            let other = adj[neighbor]
                .iter()
                .filter(|&&(j, _)| j != i)
                .filter_map(|&(j, _)| {
                    let v = atoms[j].position_angstrom - atoms[neighbor].position_angstrom;
                    let proj = v - *a * v.dot(*a);
                    unit(proj)
                })
                .min_by(|u, v| spatial_order(*u, *v));
            let side = match other {
                Some(ref o) => -*o,
                None => orthogonal(*a)?,
            };
            let normal = unit(a.cross(side))?;
            let cosine = match h {
                Hybrid::Planar => -0.5,
                Hybrid::Tetrahedral => -1. / 3.,
            };
            let increment = match h {
                Hybrid::Planar => std::f64::consts::PI,
                Hybrid::Tetrahedral => 2. * std::f64::consts::FRAC_PI_3,
            };
            (0..missing)
                .map(|k| {
                    let (sin, cos) = (k as f64 * increment).sin_cos();
                    *a * cosine + (side * cos + normal * sin) * (1. - cosine * cosine).sqrt()
                })
                .collect()
        }
        _ => return None,
    };
    let length = match (atom.element, h) {
        (Element::C, Hybrid::Tetrahedral) => 1.09,
        (Element::C, Hybrid::Planar) => 1.08,
        (Element::N, _) => 1.01,
        (Element::O, _) => 0.96,
        (Element::S, _) => 1.34,
        _ => return None,
    };
    Some(
        generated
            .into_iter()
            .map(|dir| center + dir * length)
            .collect(),
    )
}
