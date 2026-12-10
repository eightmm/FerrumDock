//! Canonical `ligand.pdbqt` + `ligand.fdmol` serialization of a native
//! [`PreparedLigandSystem`].
//!
//! Serials are the 1-based prepared atom order. The PDBQT file lists atoms in
//! torsion-tree order (each `ROOT`/`BRANCH` block's direct atoms, then its
//! nested branches), so file order can differ from serial order. Coordinates
//! and partial charges are rounded to the three decimals of the fixed-column
//! PDBQT record.

use super::scoring::Typing;
use super::{HydrogenProvenance, NativeAtomId, PreparedLigandSystem};
use crate::gateway::Isotope;
use crate::{sha256_hex, AdAtomType, BondOrder, Element, TYPING_POLICY};
use std::fmt::{self, Write};
use std::str::FromStr;

pub(crate) const CHARGE_DOMAIN_PREFIX: &str = "REMARK FerrumDock charge-domain";
pub(crate) const GASTEIGER_DOMAIN: &str = "rdkit-gasteiger12-v1";
pub(crate) const APPROXIMATE_DOMAIN: &str = "approximate-sigma-v1";
pub(crate) const APPROXIMATE_AD4_ERROR: &str =
    "AD4 scoring does not support approximate-sigma-v1 ligand charges";

pub const PDBQT_NAME: &str = "ligand.pdbqt";
pub const PREPARATION_TOOL: &str = "ferrumdock-native";

#[derive(Clone, Copy, Debug)]
pub struct ExportOptions<'a> {
    /// Printable ASCII, no leading or trailing blanks.
    pub molecule_id: &'a str,
    /// Free printable-ASCII provenance text for `preparation_options`.
    pub preparation_options: &'a str,
    /// Every supplied or generated hydrogen, including those merged into carbon.
    pub hydrogens: &'a [HydrogenProvenance],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportedLigand {
    pub pdbqt: String,
    pub fdmol: String,
}

#[derive(Debug, PartialEq, Eq)]
pub enum ExportError {
    /// The scoring profile has no AD4/PDBQT atom-type representation.
    UnsupportedProfile,
    ApproximateAd4Charges,
    UnsupportedAtom(usize, &'static str),
    Text(&'static str),
    Tree(&'static str),
    Coordinate(usize),
}

impl fmt::Display for ExportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ApproximateAd4Charges => f.write_str(APPROXIMATE_AD4_ERROR),
            Self::UnsupportedProfile => {
                f.write_str("the ferrum-s0 profile has no PDBQT atom-type representation")
            }
            Self::UnsupportedAtom(serial, detail) => write!(f, "atom {serial}: {detail}"),
            Self::Text(detail) | Self::Tree(detail) => f.write_str(detail),
            Self::Coordinate(serial) => write!(
                f,
                "atom {serial}: coordinate or charge does not fit a fixed-column PDBQT field"
            ),
        }
    }
}

impl std::error::Error for ExportError {}

pub fn export_ligand(
    system: &PreparedLigandSystem,
    options: ExportOptions<'_>,
) -> Result<ExportedLigand, ExportError> {
    for text in [options.molecule_id, options.preparation_options] {
        if !text.bytes().all(|b| b == b' ' || b.is_ascii_graphic()) {
            return Err(ExportError::Text("manifest text must be printable ASCII"));
        }
    }
    if options.molecule_id.trim() != options.molecule_id || options.molecule_id.is_empty() {
        return Err(ExportError::Text(
            "molecule_id must be non-empty without edge blanks",
        ));
    }
    if options.preparation_options.trim() != options.preparation_options {
        return Err(ExportError::Text(
            "preparation_options must not have edge blanks",
        ));
    }
    let labels = ad_labels(system, options.hydrogens)?;
    let tree = Tree::build(system)?;
    let pdbqt = pdbqt_text(system, &labels, &tree, options.molecule_id)?;
    let fdmol = manifest_text(system, &pdbqt, options)?;
    Ok(ExportedLigand { pdbqt, fdmol })
}

fn ad_labels(
    system: &PreparedLigandSystem,
    hydrogens: &[HydrogenProvenance],
) -> Result<Vec<&'static str>, ExportError> {
    let n = system.atoms.len();
    let mut neighbors = vec![Vec::new(); n];
    for bond in &system.bonds {
        neighbors[bond.atom_a].push(bond.atom_b);
        neighbors[bond.atom_b].push(bond.atom_a);
    }
    let labels: Vec<&'static str> = match &system.typing {
        Typing::FerrumS0(_) => return Err(ExportError::UnsupportedProfile),
        Typing::Ad4TypesOnly(_) => return Err(ExportError::ApproximateAd4Charges),
        Typing::Ad4(_) => (0..n)
            .map(|i| system.ad4_atom_type(i).map(|t| t.code()))
            .collect::<Option<_>>()
            .ok_or(ExportError::UnsupportedProfile)?,
        Typing::Xs(_, xs) => {
            use crate::XsAtomType::{NA, NDA, OA, ODA};
            (0..n)
                .map(|i| {
                    let element = system.atoms[i].element;
                    let aromatic = system
                        .bonds
                        .iter()
                        .any(|b| b.aromatic && (b.atom_a == i || b.atom_b == i));
                    let acceptor = matches!(xs[i], Some(NA | NDA | OA | ODA));
                    let source = match system.atoms[i].id {
                        NativeAtomId::Source(id) => Some(id),
                        NativeAtomId::GeneratedHydrogen { .. } => None,
                    };
                    Ok(match element {
                        Element::H => {
                            let polar = neighbors[i].first().map(|&p| {
                                matches!(system.atoms[p].element, Element::N | Element::O)
                            });
                            if polar == Some(true) {
                                "HD"
                            } else {
                                "H"
                            }
                        }
                        Element::C if aromatic => "A",
                        Element::C => "C",
                        Element::N if acceptor => "NA",
                        Element::N => "N",
                        Element::O if acceptor => "OA",
                        Element::O => "O",
                        // SA marks sulfur without any (possibly merged) hydrogen.
                        Element::S => {
                            if source.is_some_and(|id| hydrogens.iter().any(|h| h.parent == id)) {
                                "S"
                            } else {
                                "SA"
                            }
                        }
                        Element::F => "F",
                        Element::P => "P",
                        Element::Cl => "Cl",
                        Element::Br => "Br",
                        Element::I => "I",
                        _ => {
                            return Err(ExportError::UnsupportedAtom(
                                i + 1,
                                "element has no native PDBQT type",
                            ))
                        }
                    })
                })
                .collect::<Result<_, _>>()?
        }
    };
    for (i, label) in labels.iter().enumerate() {
        if AdAtomType::from_str(label).is_err() {
            return Err(ExportError::UnsupportedAtom(
                i + 1,
                "AD type is not a PDBQT atom type",
            ));
        }
    }
    Ok(labels)
}

/// Owning torsion block of every atom and the block forest.
struct Tree {
    /// `None` is the root body, `Some(k)` the subtree of joint `k`.
    owner: Vec<Option<usize>>,
    /// Enclosing block of every joint.
    enclosing: Vec<Option<usize>>,
}

impl Tree {
    fn build(system: &PreparedLigandSystem) -> Result<Self, ExportError> {
        let joints = system.kinematics.joints();
        let mut owner = vec![None; system.atoms.len()];
        for (k, joint) in joints.iter().enumerate() {
            // Joints are parent-before-child, so the last containing one is the deepest.
            for &atom in joint.moving_atoms.iter().chain([&joint.child_atom]) {
                owner[atom] = Some(k);
            }
        }
        let enclosing = joints.iter().map(|j| owner[j.parent_atom]).collect();
        let tree = Self { owner, enclosing };
        let rotatable = system.bonds.iter().filter(|b| b.rotatable).count();
        let all_axes = joints.iter().all(|j| {
            let axis = (
                j.parent_atom.min(j.child_atom),
                j.parent_atom.max(j.child_atom),
            );
            system
                .bonds
                .iter()
                .any(|b| b.rotatable && (b.atom_a.min(b.atom_b), b.atom_a.max(b.atom_b)) == axis)
        });
        if rotatable != joints.len() || !all_axes {
            return Err(ExportError::Tree(
                "rotatable bonds and torsion joints disagree",
            ));
        }
        if !tree.owner.contains(&None) {
            return Err(ExportError::Tree("torsion tree has an empty ROOT"));
        }
        Ok(tree)
    }
}

fn field(value: f64, width: usize, decimals: usize, serial: usize) -> Result<String, ExportError> {
    let text = format!("{value:.decimals$}");
    if !value.is_finite() || text.len() > width {
        return Err(ExportError::Coordinate(serial));
    }
    Ok(format!("{text:>width$}"))
}

fn atom_line(
    system: &PreparedLigandSystem,
    labels: &[&str],
    index: usize,
) -> Result<String, ExportError> {
    let atom = &system.atoms[index];
    let serial = index + 1;
    let symbol = atom.element.symbol();
    let name = if symbol.len() == 1 {
        format!(" {symbol:<3}")
    } else {
        format!("{symbol:<4}")
    };
    let p = atom.position_angstrom;
    let charge = format!("{:+.3}", atom.partial_charge_e);
    if !atom.partial_charge_e.is_finite() || charge.len() > 8 {
        return Err(ExportError::Coordinate(serial));
    }
    Ok(format!(
        "HETATM{serial:>5} {name} UNL A{res:>4}    {x}{y}{z}{occ}{temp}  {charge:>8} {label:<2}",
        res = 1,
        x = field(p.x, 8, 3, serial)?,
        y = field(p.y, 8, 3, serial)?,
        z = field(p.z, 8, 3, serial)?,
        occ = "  1.00",
        temp = "  0.00",
        label = labels[index],
    ))
}

fn pdbqt_text(
    system: &PreparedLigandSystem,
    labels: &[&str],
    tree: &Tree,
    molecule_id: &str,
) -> Result<String, ExportError> {
    enum Step {
        Block(Option<usize>),
        End(usize),
    }
    let joints = system.kinematics.joints();
    let mut out = format!("REMARK FerrumDock native ligand preparation {molecule_id}\n");
    let domain = match system.charge_model {
        super::PartialChargeModel::RdkitGasteiger12V1 => GASTEIGER_DOMAIN,
        super::PartialChargeModel::ApproximateSigmaV1 => APPROXIMATE_DOMAIN,
    };
    writeln!(out, "{CHARGE_DOMAIN_PREFIX} {domain}").unwrap();
    let mut stack = vec![Step::Block(None)];
    while let Some(step) = stack.pop() {
        match step {
            Step::End(k) => {
                let j = &joints[k];
                let _ = writeln!(
                    out,
                    "ENDBRANCH {:>3} {:>3}",
                    j.parent_atom + 1,
                    j.child_atom + 1
                );
            }
            Step::Block(key) => {
                let mut direct: Vec<usize> = (0..system.atoms.len())
                    .filter(|&i| tree.owner[i] == key)
                    .collect();
                match key {
                    None => out.push_str("ROOT\n"),
                    Some(k) => {
                        let j = &joints[k];
                        let _ = writeln!(
                            out,
                            "BRANCH {:>3} {:>3}",
                            j.parent_atom + 1,
                            j.child_atom + 1
                        );
                        direct.retain(|&i| i != j.child_atom);
                        direct.insert(0, j.child_atom);
                    }
                }
                for i in direct {
                    let _ = writeln!(out, "{}", atom_line(system, labels, i)?);
                }
                if key.is_none() {
                    out.push_str("ENDROOT\n");
                } else if let Some(k) = key {
                    stack.push(Step::End(k));
                }
                // Reverse push so nested branches pop in joint order.
                for k in (0..joints.len())
                    .rev()
                    .filter(|&k| tree.enclosing[k] == key)
                {
                    stack.push(Step::Block(Some(k)));
                }
            }
        }
    }
    let _ = writeln!(out, "TORSDOF {}", system.torsions.active);
    Ok(out)
}

fn manifest_text(
    system: &PreparedLigandSystem,
    pdbqt: &str,
    options: ExportOptions<'_>,
) -> Result<String, ExportError> {
    let mut out = String::new();
    let w = |out: &mut String, line: fmt::Arguments<'_>| {
        out.write_fmt(line).expect("write to String");
        out.push('\n');
    };
    w(
        &mut out,
        format_args!("# Generated by ferrumdock prepare-ligand-native; see preparation.json."),
    );
    w(&mut out, format_args!("schema_version fdmol-v1"));
    w(
        &mut out,
        format_args!("molecule_id {}", options.molecule_id),
    );
    w(&mut out, format_args!("role ligand"));
    w(&mut out, format_args!("pdbqt {PDBQT_NAME}"));
    w(
        &mut out,
        format_args!("input_sha256 {}", sha256_hex(pdbqt.as_bytes())),
    );
    w(&mut out, format_args!("coordinate_unit angstrom"));
    w(&mut out, format_args!("charge_unit elementary_charge"));
    w(
        &mut out,
        format_args!("preparation_tool {PREPARATION_TOOL}"),
    );
    w(
        &mut out,
        format_args!("preparation_version fd-chem-{}", env!("CARGO_PKG_VERSION")),
    );
    w(
        &mut out,
        format_args!("preparation_options {}", options.preparation_options),
    );
    w(&mut out, format_args!("typing_policy {TYPING_POLICY}"));
    w(
        &mut out,
        format_args!("hydrogen_policy united-nonpolar-polar-retained"),
    );
    w(&mut out, format_args!("bond_source authoritative-graph"));

    let mut parent = vec![None; system.atoms.len()];
    for bond in &system.bonds {
        for (h, p) in [(bond.atom_a, bond.atom_b), (bond.atom_b, bond.atom_a)] {
            if system.atoms[h].element == Element::H && parent[h].replace(p).is_some() {
                return Err(ExportError::UnsupportedAtom(
                    h + 1,
                    "hydrogen has more than one bond",
                ));
            }
        }
    }
    for (i, atom) in system.atoms.iter().enumerate() {
        let mut line = format!("atom {} formal_charge={}", i + 1, atom.formal_charge);
        match atom.isotope {
            Isotope::Default => {}
            Isotope::MassNumber(mass) => write!(line, " isotope={mass}").expect("write to String"),
            Isotope::MassDifference(_) => {
                return Err(ExportError::UnsupportedAtom(
                    i + 1,
                    "isotope mass difference has no absolute mass",
                ))
            }
        }
        if atom.element == Element::H {
            let p = parent[i].ok_or(ExportError::UnsupportedAtom(
                i + 1,
                "retained hydrogen has no parent",
            ))?;
            write!(line, " retained_parent={}", p + 1).expect("write to String");
        }
        w(&mut out, format_args!("{line}"));
    }
    let mut bonds: Vec<_> = system
        .bonds
        .iter()
        .map(|b| (b.atom_a.min(b.atom_b) + 1, b.atom_a.max(b.atom_b) + 1, b))
        .collect();
    bonds.sort_unstable_by_key(|&(a, b, _)| (a, b));
    for (a, b, bond) in bonds {
        let order = match bond.order {
            BondOrder::Single => "single",
            BondOrder::Double => "double",
            BondOrder::Triple => "triple",
            BondOrder::Aromatic => "aromatic",
        };
        w(
            &mut out,
            format_args!(
                "bond {a} {b} {order} aromatic={} rotatable={}",
                bond.aromatic, bond.rotatable
            ),
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gateway::SdfVersion;
    use crate::native_embedding::{embed, parse_smiles, EmbedOptions};
    use crate::native_ligand::{
        prepare_sdf_ligand, HydrogenAddition, NativeLigandOptions, NativeProfile,
    };
    use crate::{parse_manifest, prepare_molecule, PreparedMolecule};

    const BUTANOL: &str = include_str!("../../tests/fixtures/native_score/butanol.sdf");

    fn export(
        system: &PreparedLigandSystem,
        hydrogens: &[HydrogenProvenance],
    ) -> (ExportedLigand, PreparedMolecule) {
        let exported = export_ligand(
            system,
            ExportOptions {
                molecule_id: "unit-test",
                preparation_options: "test",
                hydrogens,
            },
        )
        .unwrap();
        parse_manifest(&exported.fdmol).unwrap();
        let loaded = prepare_molecule(&exported.fdmol, &exported.pdbqt).unwrap();
        (exported, loaded)
    }

    fn assert_round_trip(system: &PreparedLigandSystem, loaded: &PreparedMolecule) {
        assert_eq!(loaded.atoms.len(), system.atoms().len());
        assert_eq!(loaded.active_torsion_count, system.torsions().active);
        assert_eq!(loaded.reported_torsdof, Some(system.torsions().active));
        assert_eq!(loaded.bonds.len(), system.bonds().len());
        let (_, xs) = system.xs_types().unwrap();
        for (i, native) in system.atoms().iter().enumerate() {
            let atom = &loaded.atoms[loaded.serial_to_index[&(i as u32 + 1)]];
            let d = atom.raw.position_angstrom - native.position_angstrom;
            assert!(d.norm() < 1e-3, "atom {i} moved by {}", d.norm());
            assert!((atom.raw.partial_charge - native.partial_charge_e).abs() <= 5.1e-4);
            assert_eq!(atom.formal_charge, Some(native.formal_charge));
            assert_eq!(atom.element, native.element);
            assert_eq!(atom.xs_type, xs[i], "atom {i}");
        }
        let key = |a: usize, b: usize| (a.min(b) as u32 + 1, a.max(b) as u32 + 1);
        let serial = |index: usize| loaded.atoms[index].raw.serial;
        let mut expected: Vec<_> = system
            .bonds()
            .iter()
            .map(|b| (key(b.atom_a, b.atom_b), b.order, b.aromatic, b.rotatable))
            .collect();
        let mut actual: Vec<_> = loaded
            .bonds
            .iter()
            .map(|b| {
                let (a, c) = (serial(b.atom_a), serial(b.atom_b));
                ((a.min(c), a.max(c)), b.order, b.aromatic, b.rotatable)
            })
            .collect();
        expected.sort_by_key(|e| e.0);
        actual.sort_by_key(|e| e.0);
        assert_eq!(expected, actual);
        assert_eq!(
            loaded.bonded_exclusions.len(),
            system.bonded_exclusions().len()
        );
    }

    #[test]
    fn sdf_round_trip_preserves_tree_and_graph() {
        for profile in [NativeProfile::Vina, NativeProfile::Vinardo] {
            let prepared = prepare_sdf_ligand(
                BUTANOL.as_bytes(),
                SdfVersion::V3000,
                NativeLigandOptions {
                    profile,
                    hydrogen_addition: HydrogenAddition::ExplicitOnly,
                },
            )
            .unwrap();
            let system = prepared.prepared();
            assert!(system.torsions().active >= 2);
            let (exported, loaded) = export(system, prepared.hydrogens());
            crate::ad4::validate_prepared_charge_domain(&loaded).unwrap();
            assert!(exported.pdbqt.contains("\nROOT\n"));
            assert!(exported.pdbqt.contains("\nBRANCH "));
            assert!(exported
                .pdbqt
                .ends_with(&format!("TORSDOF {}\n", system.torsions().active)));
            assert!(exported.fdmol.contains(&format!(
                "input_sha256 {}",
                sha256_hex(exported.pdbqt.as_bytes())
            )));
            assert_round_trip(system, &loaded);
        }
    }

    #[test]
    fn smiles_round_trip_and_ad4_types() {
        let graph = parse_smiles("Nc1ccc(S(N)(=O)=O)cc1").unwrap();
        let conformer = embed(&graph, EmbedOptions::default())
            .unwrap()
            .conformers
            .remove(0);
        for profile in [
            NativeProfile::Vina,
            NativeProfile::Vinardo,
            NativeProfile::Ad4,
        ] {
            let prep = conformer.prepare(&graph, profile).unwrap();
            if profile == NativeProfile::Ad4 {
                assert!(prep.prepared.ad4_atom_type(0).is_some());
                let options = ExportOptions {
                    molecule_id: "unit-test",
                    preparation_options: "",
                    hydrogens: &prep.hydrogens,
                };
                assert_eq!(
                    export_ligand(&prep.prepared, options),
                    Err(ExportError::ApproximateAd4Charges)
                );
                continue;
            }
            let (exported, loaded) = export(&prep.prepared, &prep.hydrogens);
            assert_eq!(
                crate::ad4::validate_prepared_charge_domain(&loaded),
                Err(fd_core::EvalError::InvalidInput(APPROXIMATE_AD4_ERROR))
            );
            assert!(exported.fdmol.contains("retained_parent="));
            assert_round_trip(&prep.prepared, &loaded);
        }
    }

    #[test]
    fn native_ad4_export_requires_a_single_validated_charge_marker() {
        let prep = prepare_sdf_ligand(
            BUTANOL.as_bytes(),
            SdfVersion::V3000,
            NativeLigandOptions {
                profile: NativeProfile::Ad4,
                hydrogen_addition: HydrogenAddition::ExplicitOnly,
            },
        )
        .unwrap();
        let (_, mut loaded) = export(prep.prepared(), prep.hydrogens());
        for (i, _) in prep.prepared().atoms().iter().enumerate() {
            let atom = &loaded.atoms[loaded.serial_to_index[&(i as u32 + 1)]];
            assert_eq!(
                atom.raw.raw_ad_type,
                prep.prepared().ad4_atom_type(i).unwrap().code()
            );
        }
        crate::ad4::validate_prepared_charge_domain(&loaded).unwrap();
        let marker = format!("{CHARGE_DOMAIN_PREFIX} {GASTEIGER_DOMAIN}");
        loaded.remarks.push(marker.clone());
        assert!(crate::ad4::validate_prepared_charge_domain(&loaded).is_err());
        loaded.remarks.retain(|line| line != &marker);
        assert!(crate::ad4::validate_prepared_charge_domain(&loaded).is_err());
        loaded
            .remarks
            .push(format!("{CHARGE_DOMAIN_PREFIX} unknown"));
        assert!(crate::ad4::validate_prepared_charge_domain(&loaded).is_err());
    }

    #[test]
    fn ferrum_profile_and_unsafe_text_are_rejected() {
        let prepared = prepare_sdf_ligand(
            BUTANOL.as_bytes(),
            SdfVersion::V3000,
            NativeLigandOptions {
                profile: NativeProfile::FerrumS0,
                hydrogen_addition: HydrogenAddition::ExplicitOnly,
            },
        )
        .unwrap();
        let options = ExportOptions {
            molecule_id: "id",
            preparation_options: "",
            hydrogens: &[],
        };
        assert_eq!(
            export_ligand(prepared.prepared(), options),
            Err(ExportError::UnsupportedProfile)
        );
        let prepared = prepare_sdf_ligand(
            BUTANOL.as_bytes(),
            SdfVersion::V3000,
            NativeLigandOptions {
                profile: NativeProfile::Vina,
                hydrogen_addition: HydrogenAddition::ExplicitOnly,
            },
        )
        .unwrap();
        for bad in ["", " x", "x\ny", "é"] {
            assert!(export_ligand(
                prepared.prepared(),
                ExportOptions {
                    molecule_id: bad,
                    ..options
                }
            )
            .is_err());
        }
    }
}
