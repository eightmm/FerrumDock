//! Strict PDB and mmCIF receptor admission, residue topology matching,
//! peptide/disulfide bonding, and deterministic hydrogen placement.

use super::templates::{build_residue_template, resolve_residue_name, Hybrid, ResidueTemplate};
use super::{
    AltlocPolicy, DisulfidePolicy, HeteroPolicy, InferredDisulfide, NativeReceptorError as Error,
    NativeReceptorOptions, OmittedResidue, MAX_RECEPTOR_ATOMS, MAX_RECEPTOR_BYTES,
    OMIT_INCOMPLETE_MIN_DISTANCE_ANGSTROM,
};
use crate::gateway::{
    parse_mmcif_atom_sites, parse_pdb_raw_records, AtomRecordKind, PdbAtomRecord, PdbDialect,
    PdbModelSelection, PdbRecords,
};
use crate::{Bond, BondOrder, Element};
use fd_core::Vec3;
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
}

#[derive(Clone, Copy, Debug)]
pub(super) enum ResonanceTarget {
    Carboxylate(usize, usize),
    Guanidinium(usize, usize, usize),
    Imidazolium(usize, usize),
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

pub(super) fn parse_and_build_pdb(
    bytes: &[u8],
    options: &NativeReceptorOptions,
) -> Result<ReceptorGraph, Error> {
    if bytes.len() > MAX_RECEPTOR_BYTES {
        return Err(Error::Limit(format!(
            "receptor input exceeds {MAX_RECEPTOR_BYTES} bytes"
        )));
    }
    let records =
        parse_pdb_raw_records(bytes, PdbDialect::Pdb).map_err(|e| Error::Parse(e.to_string()))?;
    let ssbonds = parse_ssbonds(&records)?;
    build_from_records(&records, &ssbonds, options)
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
    build_from_records(&records, &[], options)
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

fn build_from_records(
    records: &PdbRecords,
    ssbonds: &[SsbondDecl],
    options: &NativeReceptorOptions,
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

    let mut dropped_hetero_count = 0usize;
    let mut polymer_records: Vec<&PdbAtomRecord> = Vec::new();
    for rec in &records.atoms {
        if rec.info.model != target_model {
            continue;
        }
        if let Some(chains) = &selected_chains {
            if !chains.contains(&rec.info.chain) {
                continue;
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
                AltlocPolicy::Select(chosen) if alt != chosen => continue,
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
        let half = search_box.size * 0.5;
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
                .map(|r| {
                    let d = r.position - search_box.center;
                    let dx = (d.x.abs() - half.x).max(0.0);
                    let dy = (d.y.abs() - half.y).max(0.0);
                    let dz = (d.z.abs() - half.z).max(0.0);
                    (dx * dx + dy * dy + dz * dz).sqrt()
                })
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
                if let Some(rec) = src_h.get(hname) {
                    let d = (rec.position - atoms[parent_idx].position_angstrom).norm();
                    if (0.70..=1.40).contains(&d) {
                        matched_src.push(rec.position);
                    }
                }
            }

            let h_positions = if matched_src.len() == missing_count {
                matched_src
            } else {
                place_hydrogens(&atoms, &heavy_adj, parent_idx, missing_count).ok_or_else(|| {
                    Error::Geometry(format!(
                        "cannot construct hydrogen geometry for {}.{}:{}",
                        res.key, res.resname, hspec.parent
                    ))
                })?
            };

            for (&hname, pos) in hspec.hydrogens.iter().zip(h_positions) {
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

    let adj = build_adj(atoms.len(), &bonds);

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
