//! Canonical `receptor.pdbqt` + `receptor.fdmol` serialization and
//! strict `fd_chem::prepare_molecule` round-trip validation.

use super::charges::{MergedSolventHydrogen, TypedReceptorGraph};
use super::source::{AtomSource, ReceptorAtom, SolventSourceHydrogenDecl};
use super::{
    FixedIonSite, ModeledSolventHydrogen, NativeReceptorError as Error, PreparedReceptor,
    RetainedSolventGroup, RetainedSolventSourceHydrogen, RetainedSulfateGroup,
    SolventSourceHydrogenDisposition, MODELED_GOL_OH_POLICY, RETAINED_SULFATE_POLICY,
};
use crate::{prepare_molecule, sha256_hex, BondOrder, Element, HydrogenPolicy};
use std::collections::{hash_map::Entry, HashMap};
use std::fmt::Write as _;

pub const PDBQT_NAME: &str = "receptor.pdbqt";
pub const FDMOL_NAME: &str = "receptor.fdmol";
pub const PREPARATION_TOOL: &str = "ferrumdock-native";
pub(crate) const TYPING_POLICY: &str = "vina-xs-bb64e5e-v1";
pub(crate) const CHARGE_DOMAIN_REMARK: &str =
    "REMARK FerrumDock charge-domain rdkit-gasteiger12-v1";
/// Polymer Gasteiger-Marsili charges plus explicit source formal charges on
/// bond-free fixed ions. Not an AD4 charge model.
pub const FIXED_ION_CHARGE_DOMAIN: &str = "native-gasteiger12-fixed-formal-ion-v1";
pub(crate) const FIXED_ION_OPTION_TOKEN: &str = "fixed-ions=zn-pdb-hetatm-v1";
pub(crate) const FIXED_DIVALENT_ION_OPTION_TOKEN: &str = "fixed-ions=divalent-pdb-hetatm-v1";

/// Polymer Gasteiger-Marsili charges plus an approximate, symmetry-seeded
/// Gasteiger charge set on retained sulfate dianions. Not an AD4 charge model.
pub const SULFATE_CHARGE_DOMAIN: &str = "native-gasteiger12-sulfate-approx-v1";
pub(crate) const SULFATE_OPTION_TOKEN: &str = "retain-sulfate=so4-ccd-v1";

/// True when a prepared receptor carries the native fixed-sulfate marker
/// (charge-domain remark) or option provenance. Either alone suffices, so a
/// stripped remark or an externally relabelled tool cannot hide the artifact.
pub(crate) fn is_native_sulfate_receptor(molecule: &crate::PreparedMolecule) -> bool {
    has_native_marker(molecule, SULFATE_CHARGE_DOMAIN, SULFATE_OPTION_TOKEN)
}

/// Polymer Gasteiger-Marsili charges plus an approximate Gasteiger charge set
/// on retained neutral DMS. Not an AD4 charge model.
pub const DMS_CHARGE_DOMAIN: &str = "native-gasteiger12-dms-approx-v1";
/// Mixed observed/modelled GOL hydrogens; replaces `observed-complete-v1`.
pub(crate) const MODELED_GOL_OH_OPTION_TOKEN: &str =
    "solvent-hydrogens=observed-with-modeled-gol-oh-v1";

/// True when option provenance records a modelled GOL hydroxyl hydrogen.
pub(crate) fn is_native_modeled_gol_oh_receptor(molecule: &crate::PreparedMolecule) -> bool {
    molecule.provenance.preparation_tool == PREPARATION_TOOL
        && molecule
            .provenance
            .preparation_options
            .split_whitespace()
            .any(|t| t == MODELED_GOL_OH_OPTION_TOKEN)
}

pub(crate) const DMS_OPTION_TOKEN: &str = "retain-dms=dms-ccd-v1";

/// Same remark-or-option gate as sulfate, for native fixed-DMS receptors.
pub(crate) fn is_native_dms_receptor(molecule: &crate::PreparedMolecule) -> bool {
    has_native_marker(molecule, DMS_CHARGE_DOMAIN, DMS_OPTION_TOKEN)
}

pub(crate) const PEG_OPTION_TOKEN: &str = "retain-peg=peg-ccd-v1";

/// True when option provenance records a retained fixed PEG. PEG keeps the
/// generic Gasteiger charge domain, so the option token is the only marker.
pub(crate) fn is_native_peg_receptor(molecule: &crate::PreparedMolecule) -> bool {
    molecule.provenance.preparation_tool == PREPARATION_TOOL
        && molecule
            .provenance
            .preparation_options
            .split_whitespace()
            .any(|t| t == PEG_OPTION_TOKEN)
}

fn has_native_marker(molecule: &crate::PreparedMolecule, domain: &str, token: &str) -> bool {
    let domain = format!("REMARK FerrumDock charge-domain {domain}");
    molecule.remarks.iter().any(|line| *line == domain)
        || (molecule.provenance.preparation_tool == PREPARATION_TOOL
            && molecule
                .provenance
                .preparation_options
                .split_whitespace()
                .any(|t| t == token))
}

pub(crate) fn is_fixed_ion_option_token(token: &str) -> bool {
    matches!(
        token,
        FIXED_ION_OPTION_TOKEN | FIXED_DIVALENT_ION_OPTION_TOKEN
    )
}

fn format_pdb_atom_name(name: &str, element: Element) -> String {
    let trimmed = name.trim();
    if trimmed.len() >= 4 {
        trimmed[..4].to_owned()
    } else if element.symbol().len() == 1 && !trimmed.starts_with(char::is_numeric) {
        format!(" {trimmed:<3}")
    } else {
        format!("{trimmed:<4}")
    }
}

fn coord_field(value: f64, serial: usize) -> Result<String, Error> {
    if !value.is_finite() {
        return Err(Error::Export(format!(
            "atom {serial}: non-finite coordinate"
        )));
    }
    let formatted = format!("{value:>8.3}");
    if formatted.len() != 8 {
        return Err(Error::Export(format!(
            "atom {serial}: coordinate {value} overflows 8.3 PDBQT column"
        )));
    }
    Ok(formatted)
}

type CoordKey = [[u8; 8]; 3];

fn canonical_coord_bytes(field: &str) -> [u8; 8] {
    let bytes: [u8; 8] = field
        .as_bytes()
        .try_into()
        .expect("coord_field validated 8 ASCII bytes");
    if &bytes == b"  -0.000" {
        *b"   0.000"
    } else {
        bytes
    }
}

fn atom_colocation_label(atom: &ReceptorAtom, serial: usize) -> String {
    let ic = atom.insertion_code.map_or(String::new(), |c| c.to_string());
    if let Some(src) = &atom.ion_source {
        format!(
            "fixed ion {} {}{}{ic} (source line {}, output serial {serial})",
            atom.residue_name.trim(),
            atom.chain,
            atom.residue_seq,
            src.line,
        )
    } else {
        format!(
            "atom {} {} {}{}{ic} (output serial {serial})",
            atom.atom_name.trim(),
            atom.residue_name.trim(),
            atom.chain,
            atom.residue_seq,
        )
    }
}

fn colocated_ion_error(
    ion: &ReceptorAtom,
    ion_serial: usize,
    other: &ReceptorAtom,
    other_serial: usize,
    key: &CoordKey,
) -> Error {
    fn axis(bytes: &[u8; 8]) -> &str {
        std::str::from_utf8(bytes)
            .expect("coord_field validated ASCII")
            .trim()
    }
    Error::Geometry(format!(
        "{} shares exact 8.3 PDBQT coordinate ({}, {}, {}) with {}",
        atom_colocation_label(ion, ion_serial),
        axis(&key[0]),
        axis(&key[1]),
        axis(&key[2]),
        atom_colocation_label(other, other_serial),
    ))
}

/// Which retained family a receipt list covers.
#[derive(Clone, Copy)]
enum ReceiptFamily {
    EdoGol,
    Dms,
    Peg,
}

/// Receipts of the retained EDO/GOL, DMS or PEG groups.
fn receipt_groups(
    atoms: &[ReceptorAtom],
    source_hydrogens: &[SolventSourceHydrogenDecl],
    merged: &[MergedSolventHydrogen],
    family: ReceiptFamily,
) -> Result<Vec<RetainedSolventGroup>, Error> {
    let member = |a: &ReceptorAtom| match family {
        ReceiptFamily::EdoGol => a.retained_solvent,
        ReceiptFamily::Dms => a.retained_dms,
        ReceiptFamily::Peg => a.retained_peg,
    };
    let mut groups: Vec<RetainedSolventGroup> = Vec::new();
    for (idx, atom) in atoms.iter().enumerate().filter(|(_, a)| member(a)) {
        let new_group = groups.last().is_none_or(|g| {
            (g.chain, g.residue_seq, g.insertion_code)
                != (atom.chain, atom.residue_seq, atom.insertion_code)
        });
        if new_group {
            groups.push(RetainedSolventGroup {
                chain: atom.chain,
                residue_seq: atom.residue_seq,
                insertion_code: atom.insertion_code,
                residue_name: atom.residue_name.clone(),
                model: None,
                atom_names: Vec::new(),
                source_serials: Vec::new(),
                source_lines: Vec::new(),
                output_serials: Vec::new(),
                source_hydrogens: Vec::new(),
            });
        }
        let group = groups.last_mut().expect("group pushed above");
        group.output_serials.push(idx + 1);
        if let AtomSource::Record { info, line, .. } = &atom.source {
            group.model = info.model;
            if atom.element != Element::H {
                group.atom_names.push(atom.atom_name.clone());
                group.source_serials.push(info.serial);
                group.source_lines.push(*line);
            }
        }
    }
    // Observed hydrogens: each declaration must resolve to exactly one of a
    // retained atom carrying that very source record, or a recorded
    // united-atom merge into the declared parent. Anything else is a lost or
    // contradictory provenance and fails explicitly.
    for decl in source_hydrogens {
        let key = (decl.chain, decl.residue_seq, decl.insertion_code);
        let label = format!(
            "observed solvent hydrogen {} of {}{}{}",
            decl.atom_name,
            decl.chain,
            decl.residue_seq,
            decl.insertion_code.unwrap_or(' ')
        );
        let fail = |why: &str| Err(Error::Export(format!("{label}: {why}")));
        let Some(group) = groups
            .iter_mut()
            .find(|g| (g.chain, g.residue_seq, g.insertion_code) == key)
        else {
            return fail("its retained group is missing from the artifact");
        };
        let find = |name: &str| {
            atoms.iter().position(|a| {
                member(a)
                    && (a.chain, a.residue_seq, a.insertion_code) == key
                    && a.atom_name == name
            })
        };
        let merges: Vec<&MergedSolventHydrogen> = merged
            .iter()
            .filter(|m| {
                (m.chain, m.residue_seq, m.insertion_code) == key && m.atom_name == decl.atom_name
            })
            .collect();
        let disposition = match (find(&decl.atom_name), merges.as_slice()) {
            (Some(idx), []) => {
                let atom = &atoms[idx];
                let matches_source = matches!(
                    &atom.source,
                    AtomSource::Record { info, line, ordinal, .. }
                        if info.serial == decl.source_serial
                            && *line == decl.source_line
                            && *ordinal == decl.source_ordinal
                );
                if atom.element != Element::H || !matches_source {
                    return fail("the retained atom does not carry its source record");
                }
                SolventSourceHydrogenDisposition::Retained {
                    output_serial: idx + 1,
                }
            }
            (None, [m]) => {
                if m.parent_atom_name != decl.parent_atom_name {
                    return fail("the merge recorded a different parent than the CCD parent");
                }
                let Some(parent) = find(&decl.parent_atom_name) else {
                    return fail("the merge parent is not in the artifact");
                };
                if !m.transferred_charge_e.is_finite() {
                    return fail("the transferred charge is not finite");
                }
                SolventSourceHydrogenDisposition::MergedIntoParent {
                    parent_output_serial: parent + 1,
                    transferred_charge_e: m.transferred_charge_e,
                }
            }
            _ => {
                return fail(
                    "it is neither exactly one retained atom nor exactly one recorded merge",
                )
            }
        };
        group.source_hydrogens.push(RetainedSolventSourceHydrogen {
            atom_name: decl.atom_name.clone(),
            parent_atom_name: decl.parent_atom_name.clone(),
            source_serial: decl.source_serial,
            source_line: decl.source_line,
            source_ordinal: decl.source_ordinal,
            source_formal_charge: decl.source_formal_charge,
            disposition,
        });
    }
    Ok(groups)
}

/// Receipts of modelled GOL hydroxyl hydrogens, resolved against the final
/// (post-merge) atom list: each must be exactly one retained generated H bonded
/// to exactly its named O parent.
fn modeled_hydrogen_receipts(
    typed: &TypedReceptorGraph,
) -> Result<Vec<ModeledSolventHydrogen>, Error> {
    let atoms = &typed.graph.atoms;
    let mut out = Vec::new();
    for d in &typed.graph.modeled_solvent_hydrogens {
        let key = (d.chain, d.residue_seq, d.insertion_code);
        let fail = |why: &str| {
            Err(Error::Export(format!(
                "modelled hydrogen {} of GOL {}{}{}: {why}",
                d.atom_name,
                d.chain,
                d.residue_seq,
                d.insertion_code.unwrap_or(' ')
            )))
        };
        let find = |name: &str| {
            atoms
                .iter()
                .enumerate()
                .filter(|(_, a)| {
                    a.retained_solvent
                        && (a.chain, a.residue_seq, a.insertion_code) == key
                        && a.atom_name == name
                })
                .map(|(i, _)| i)
                .collect::<Vec<_>>()
        };
        let (&[h], &[parent]) = (
            find(&d.atom_name).as_slice(),
            find(&d.parent_atom_name).as_slice(),
        ) else {
            return fail("the atom or its parent is not unique in the artifact");
        };
        let bonded = typed.graph.adj[h].as_slice();
        if atoms[h].element != Element::H
            || !matches!(atoms[h].source, AtomSource::Generated)
            || atoms[parent].element != Element::O
            || bonded.len() != 1
            || bonded[0].0 != parent
        {
            return fail("it is not a generated hydrogen bonded only to its CCD oxygen");
        }
        if !atoms[h].position_angstrom.is_finite() {
            return fail("its coordinate is not finite");
        }
        out.push(ModeledSolventHydrogen {
            chain: d.chain,
            residue_seq: d.residue_seq,
            insertion_code: d.insertion_code,
            residue_name: atoms[h].residue_name.clone(),
            atom_name: d.atom_name.clone(),
            parent_atom_name: d.parent_atom_name.clone(),
            output_serial: h + 1,
            parent_output_serial: parent + 1,
            position_angstrom: atoms[h].position_angstrom,
            policy: MODELED_GOL_OH_POLICY,
        });
    }
    Ok(out)
}

fn retained_sulfate_groups(atoms: &[ReceptorAtom]) -> Result<Vec<RetainedSulfateGroup>, Error> {
    let mut groups: Vec<RetainedSulfateGroup> = Vec::new();
    for (idx, atom) in atoms.iter().enumerate().filter(|(_, a)| a.retained_sulfate) {
        let AtomSource::Record {
            info,
            line,
            ordinal,
            declared_formal_charge,
        } = &atom.source
        else {
            return Err(Error::Export(format!(
                "retained sulfate atom {} has no source record",
                atom.atom_name
            )));
        };
        let new_group = groups.last().is_none_or(|g| {
            (g.chain, g.residue_seq, g.insertion_code)
                != (atom.chain, atom.residue_seq, atom.insertion_code)
        });
        if new_group {
            groups.push(RetainedSulfateGroup {
                chain: atom.chain,
                residue_seq: atom.residue_seq,
                insertion_code: atom.insertion_code,
                residue_name: atom.residue_name.clone(),
                model: info.model,
                policy: RETAINED_SULFATE_POLICY,
                charge_domain: SULFATE_CHARGE_DOMAIN,
                atom_names: Vec::new(),
                source_serials: Vec::new(),
                source_lines: Vec::new(),
                source_ordinals: Vec::new(),
                source_formal_charges: Vec::new(),
                formal_charges: Vec::new(),
                partial_charges_e: Vec::new(),
                formal_total_e: 0,
                partial_total_e: 0.0,
                output_serials: Vec::new(),
            });
        }
        let group = groups.last_mut().expect("group pushed above");
        group.atom_names.push(atom.atom_name.clone());
        group.source_serials.push(info.serial);
        group.source_lines.push(*line);
        group.source_ordinals.push(*ordinal);
        group
            .source_formal_charges
            .push(declared_formal_charge.known().copied());
        group.formal_charges.push(atom.formal_charge);
        group.partial_charges_e.push(atom.partial_charge_e);
        group.formal_total_e += i32::from(atom.formal_charge);
        group.partial_total_e += atom.partial_charge_e;
        group.output_serials.push(idx + 1);
    }
    for g in &groups {
        if g.atom_names != ["S", "O1", "O2", "O3", "O4"] || g.formal_total_e != -2 {
            return Err(Error::Export(format!(
                "retained sulfate {}{}: expected CCD atoms S,O1..O4 with total formal charge -2",
                g.chain, g.residue_seq
            )));
        }
    }
    Ok(groups)
}

pub(super) fn serialize_and_validate(
    typed: TypedReceptorGraph,
    molecule_id: &str,
    preparation_options: &str,
    hydrogen_policy: HydrogenPolicy,
) -> Result<PreparedReceptor, Error> {
    serialize_and_validate_with_modeled(typed, molecule_id, preparation_options, hydrogen_policy)
        .map(|(receptor, _)| receptor)
}

/// [`serialize_and_validate`] that also returns the modelled-hydrogen receipts
/// (empty for every ordinary lane), kept out of [`PreparedReceptor`].
pub(super) fn serialize_and_validate_with_modeled(
    typed: TypedReceptorGraph,
    molecule_id: &str,
    preparation_options: &str,
    hydrogen_policy: HydrogenPolicy,
) -> Result<(PreparedReceptor, Vec<ModeledSolventHydrogen>), Error> {
    serialize_and_validate_all(typed, molecule_id, preparation_options, hydrogen_policy)
        .map(|(receptor, modeled, _)| (receptor, modeled))
}

/// [`serialize_and_validate_with_modeled`] that also returns the retained-PEG
/// receipts (empty unless a PEG group was admitted).
pub(super) fn serialize_and_validate_all(
    typed: TypedReceptorGraph,
    molecule_id: &str,
    preparation_options: &str,
    hydrogen_policy: HydrogenPolicy,
) -> Result<
    (
        PreparedReceptor,
        Vec<ModeledSolventHydrogen>,
        Vec<RetainedSolventGroup>,
    ),
    Error,
> {
    if molecule_id.is_empty()
        || molecule_id
            .chars()
            .any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(Error::Policy(
            "molecule_id must be non-empty ASCII without whitespace".to_owned(),
        ));
    }

    let mut pdbqt = String::new();
    writeln!(
        pdbqt,
        "REMARK FerrumDock native receptor preparation {molecule_id}"
    )
    .expect("String write");
    let fixed_ions: Vec<FixedIonSite> = typed
        .graph
        .atoms
        .iter()
        .enumerate()
        .filter_map(|(idx, atom)| {
            atom.ion_source.as_ref().map(|src| FixedIonSite {
                source_serial: src.serial,
                source_line: src.line,
                model: src.model,
                chain: atom.chain,
                residue_name: atom.residue_name.clone(),
                residue_seq: atom.residue_seq,
                insertion_code: atom.insertion_code,
                atom_name: atom.atom_name.clone(),
                element: atom.element,
                formal_charge: atom.formal_charge,
                position_angstrom: atom.position_angstrom,
                output_serial: idx + 1,
            })
        })
        .collect();
    let retained_solvent_groups = receipt_groups(
        &typed.graph.atoms,
        &typed.graph.solvent_source_hydrogens,
        &typed.merged_solvent_hydrogens,
        ReceiptFamily::EdoGol,
    )?;
    let retained_dms_groups = receipt_groups(
        &typed.graph.atoms,
        &typed.graph.dms_source_hydrogens,
        &typed.merged_dms_hydrogens,
        ReceiptFamily::Dms,
    )?;
    let retained_peg_groups = receipt_groups(
        &typed.graph.atoms,
        &typed.graph.peg_source_hydrogens,
        &typed.merged_peg_hydrogens,
        ReceiptFamily::Peg,
    )?;
    let retained_sulfate_groups = retained_sulfate_groups(&typed.graph.atoms)?;
    let modeled_solvent_hydrogens = modeled_hydrogen_receipts(&typed)?;
    if fixed_ions.is_empty() && retained_sulfate_groups.is_empty() && retained_dms_groups.is_empty()
    {
        writeln!(pdbqt, "{CHARGE_DOMAIN_REMARK}").expect("String write");
    }
    if !fixed_ions.is_empty() {
        writeln!(
            pdbqt,
            "REMARK FerrumDock charge-domain {FIXED_ION_CHARGE_DOMAIN}"
        )
        .expect("String write");
    }
    if !retained_sulfate_groups.is_empty() {
        writeln!(
            pdbqt,
            "REMARK FerrumDock charge-domain {SULFATE_CHARGE_DOMAIN}"
        )
        .expect("String write");
    }

    if !retained_dms_groups.is_empty() {
        writeln!(pdbqt, "REMARK FerrumDock charge-domain {DMS_CHARGE_DOMAIN}")
            .expect("String write");
    }

    let check_colocation = !fixed_ions.is_empty()
        || !retained_solvent_groups.is_empty()
        || !retained_sulfate_groups.is_empty()
        || !retained_dms_groups.is_empty()
        || !retained_peg_groups.is_empty();
    let mut seen_coords: HashMap<CoordKey, usize> = if !check_colocation {
        HashMap::new()
    } else {
        HashMap::with_capacity(typed.graph.atoms.len())
    };

    for (idx, atom) in typed.graph.atoms.iter().enumerate() {
        let serial = idx + 1;
        if serial > 99_999 {
            return Err(Error::Limit(
                "receptor PDBQT serial exceeds 5-digit PDB limit (99999)".to_owned(),
            ));
        }
        let name = format_pdb_atom_name(&atom.atom_name, atom.element);
        let resname = format!("{:>3}", atom.residue_name.trim());
        let ic = atom.insertion_code.unwrap_or(' ');
        let x = coord_field(atom.position_angstrom.x, serial)?;
        let y = coord_field(atom.position_angstrom.y, serial)?;
        let z = coord_field(atom.position_angstrom.z, serial)?;
        if check_colocation {
            let key = [
                canonical_coord_bytes(&x),
                canonical_coord_bytes(&y),
                canonical_coord_bytes(&z),
            ];
            let is_ion = atom.ion_source.is_some()
                || atom.retained_solvent
                || atom.retained_sulfate
                || atom.retained_dms
                || atom.retained_peg;
            match seen_coords.entry(key) {
                Entry::Vacant(slot) => {
                    slot.insert(idx);
                }
                Entry::Occupied(slot) => {
                    let prev_idx = *slot.get();
                    let prev_atom = &typed.graph.atoms[prev_idx];
                    if is_ion
                        || prev_atom.ion_source.is_some()
                        || prev_atom.retained_solvent
                        || prev_atom.retained_sulfate
                        || prev_atom.retained_dms
                        || prev_atom.retained_peg
                    {
                        let (ion_idx, other_idx) = if is_ion {
                            (idx, prev_idx)
                        } else {
                            (prev_idx, idx)
                        };
                        return Err(colocated_ion_error(
                            &typed.graph.atoms[ion_idx],
                            ion_idx + 1,
                            &typed.graph.atoms[other_idx],
                            other_idx + 1,
                            &key,
                        ));
                    }
                }
            }
        }
        if !atom.partial_charge_e.is_finite() {
            return Err(Error::Export(format!("atom {serial}: non-finite charge")));
        }
        let charge = format!("{:>+8.3}", atom.partial_charge_e);
        if charge.len() > 8 {
            return Err(Error::Export(format!(
                "atom {serial}: partial charge {} overflows 8-column PDBQT field",
                atom.partial_charge_e
            )));
        }
        let ad = typed.ad_types[idx].code();
        let record = if atom.ion_source.is_some()
            || atom.retained_solvent
            || atom.retained_sulfate
            || atom.retained_dms
            || atom.retained_peg
        {
            "HETATM"
        } else {
            "ATOM  "
        };
        writeln!(
            pdbqt,
            "{record}{serial:>5} {name} {resname} {chain}{res:>4}{ic}   {x}{y}{z}  1.00  0.00  {charge:>8} {ad:<2}",
            chain = atom.chain,
            res = atom.residue_seq,
        )
        .expect("String write");
    }

    let pdbqt_sha256 = sha256_hex(pdbqt.as_bytes());
    let mut fdmol = String::new();
    writeln!(
        fdmol,
        "# Generated by ferrumdock prepare-receptor-native; see preparation.json."
    )
    .expect("String write");
    writeln!(fdmol, "schema_version fdmol-v1").expect("String write");
    writeln!(fdmol, "molecule_id {molecule_id}").expect("String write");
    writeln!(fdmol, "role receptor").expect("String write");
    writeln!(fdmol, "pdbqt {PDBQT_NAME}").expect("String write");
    writeln!(fdmol, "input_sha256 {pdbqt_sha256}").expect("String write");
    writeln!(fdmol, "coordinate_unit angstrom").expect("String write");
    writeln!(fdmol, "charge_unit elementary_charge").expect("String write");
    writeln!(fdmol, "preparation_tool {PREPARATION_TOOL}").expect("String write");
    writeln!(
        fdmol,
        "preparation_version fd-chem-{}",
        env!("CARGO_PKG_VERSION")
    )
    .expect("String write");
    writeln!(fdmol, "preparation_options {preparation_options}").expect("String write");
    writeln!(fdmol, "typing_policy {TYPING_POLICY}").expect("String write");
    let hp_str = match hydrogen_policy {
        HydrogenPolicy::UnitedNonpolarPolarRetained => "united-nonpolar-polar-retained",
        HydrogenPolicy::ExplicitAll => "explicit-all",
        HydrogenPolicy::Unknown => {
            return Err(Error::Policy(
                "hydrogen_policy must be united-nonpolar-polar-retained or explicit-all".to_owned(),
            ));
        }
    };
    writeln!(fdmol, "hydrogen_policy {hp_str}").expect("String write");
    writeln!(fdmol, "bond_source authoritative-graph").expect("String write");

    for (idx, atom) in typed.graph.atoms.iter().enumerate() {
        let serial = idx + 1;
        if atom.element == Element::H {
            let &[(parent, _)] = typed.graph.adj[idx].as_slice() else {
                return Err(Error::Export(format!(
                    "hydrogen serial {serial} does not have exactly one parent bond"
                )));
            };
            writeln!(
                fdmol,
                "atom {serial} retained_parent={} formal_charge={}",
                parent + 1,
                atom.formal_charge
            )
            .expect("String write");
        } else if atom.formal_charge != 0 {
            writeln!(fdmol, "atom {serial} formal_charge={}", atom.formal_charge)
                .expect("String write");
        }
    }

    for b in &typed.graph.bonds {
        let (a, c) = (b.atom_a + 1, b.atom_b + 1);
        let order = match b.order {
            BondOrder::Single => "single",
            BondOrder::Double => "double",
            BondOrder::Triple => "triple",
            BondOrder::Aromatic => "aromatic",
        };
        let (sa, sb) = if a < c { (a, c) } else { (c, a) };
        writeln!(
            fdmol,
            "bond {sa} {sb} {order} aromatic={} rotatable=false",
            b.aromatic
        )
        .expect("String write");
    }

    let fdmol_sha256 = sha256_hex(fdmol.as_bytes());
    let prepared = prepare_molecule(&fdmol, &pdbqt)
        .map_err(|e| Error::Export(format!("round-trip fdmol validation failed: {e}")))?;

    Ok((
        PreparedReceptor {
            prepared,
            pdbqt,
            fdmol,
            pdbqt_sha256,
            fdmol_sha256,
            source_sha256: typed.graph.source_sha256,
            charges: typed.charges,
            xs_profile: typed.xs_profile,
            xs_types: typed.xs_types,
            residue_count: typed.graph.residue_count,
            disulfide_count: typed.graph.disulfide_count,
            inferred_disulfides: typed.graph.inferred_disulfides,
            omitted_incomplete_residues: typed.graph.omitted_incomplete_residues,
            omitted_solvent_groups: typed.graph.omitted_solvent_groups,
            solvent_omission_scope: None,
            retained_solvent_groups,
            retained_sulfate_groups,
            retained_dms_groups,
            peptide_bond_count: typed.graph.peptide_bond_count,
            chain_breaks: typed.graph.chain_breaks,
            dropped_hetero_count: typed.graph.dropped_hetero_count,
            n_termini_count: typed.graph.n_termini_count,
            c_termini_count: typed.graph.c_termini_count,
            nonpolar_h_merged_count: typed.nonpolar_h_merged_count,
            nonpolar_h_transferred_charge_e: typed.nonpolar_h_transferred_charge_e,
            fixed_ions,
        },
        modeled_solvent_hydrogens,
        retained_peg_groups,
    ))
}
