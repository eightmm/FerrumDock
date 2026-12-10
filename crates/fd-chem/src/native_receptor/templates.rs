//! Self-contained standard protein residue topologies, protonation states,
//! and terminal templates (Apache-2.0, zero external force-field data).

use super::{HistidineState, TerminiPolicy};
use crate::{BondOrder, Element};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Hybrid {
    Tetrahedral,
    Planar,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct HeavyAtomSpec {
    pub name: &'static str,
    pub element: Element,
    pub hybrid: Hybrid,
    pub formal_charge: i8,
    pub aromatic_donor: bool,
    pub delocalized_nitrogen: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BondSpec {
    pub atom_a: &'static str,
    pub atom_b: &'static str,
    pub order: BondOrder,
    pub aromatic: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct HydrogensSpec {
    pub parent: &'static str,
    pub hydrogens: &'static [&'static str],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ResonanceKind {
    Carboxylate(&'static str, &'static str),
    Guanidinium(&'static str, &'static str, &'static str),
    Imidazolium(&'static str, &'static str),
}

#[derive(Clone, Debug)]
pub(super) struct ResidueTemplate {
    pub heavy: Vec<HeavyAtomSpec>,
    pub bonds: Vec<BondSpec>,
    pub hydrogens: Vec<HydrogensSpec>,
    pub resonance: Vec<ResonanceKind>,
}

const fn ha(name: &'static str, element: Element, hybrid: Hybrid) -> HeavyAtomSpec {
    HeavyAtomSpec {
        name,
        element,
        hybrid,
        formal_charge: 0,
        aromatic_donor: false,
        delocalized_nitrogen: false,
    }
}

const fn ha_q(
    name: &'static str,
    element: Element,
    hybrid: Hybrid,
    formal_charge: i8,
) -> HeavyAtomSpec {
    HeavyAtomSpec {
        name,
        element,
        hybrid,
        formal_charge,
        aromatic_donor: false,
        delocalized_nitrogen: false,
    }
}

const fn ha_deloc_n(name: &'static str) -> HeavyAtomSpec {
    HeavyAtomSpec {
        name,
        element: Element::N,
        hybrid: Hybrid::Planar,
        formal_charge: 0,
        aromatic_donor: false,
        delocalized_nitrogen: true,
    }
}

const fn ha_arom_donor_n(name: &'static str) -> HeavyAtomSpec {
    HeavyAtomSpec {
        name,
        element: Element::N,
        hybrid: Hybrid::Planar,
        formal_charge: 0,
        aromatic_donor: true,
        delocalized_nitrogen: false,
    }
}

const fn single(a: &'static str, b: &'static str) -> BondSpec {
    BondSpec {
        atom_a: a,
        atom_b: b,
        order: BondOrder::Single,
        aromatic: false,
    }
}

const fn double(a: &'static str, b: &'static str) -> BondSpec {
    BondSpec {
        atom_a: a,
        atom_b: b,
        order: BondOrder::Double,
        aromatic: false,
    }
}

const fn arom(a: &'static str, b: &'static str) -> BondSpec {
    BondSpec {
        atom_a: a,
        atom_b: b,
        order: BondOrder::Aromatic,
        aromatic: true,
    }
}

const fn hyd(parent: &'static str, hydrogens: &'static [&'static str]) -> HydrogensSpec {
    HydrogensSpec { parent, hydrogens }
}

pub(super) fn resolve_residue_name(
    raw_name: &str,
    his_default: HistidineState,
    is_disulfide: bool,
) -> Option<&'static str> {
    let trimmed = raw_name.trim();
    match trimmed {
        "ALA" => Some("ALA"),
        "ARG" => Some("ARG"),
        "ARN" => Some("ARN"),
        "ASN" => Some("ASN"),
        "ASP" => Some("ASP"),
        "ASH" => Some("ASH"),
        "CYS" => Some(if is_disulfide { "CYX" } else { "CYS" }),
        "CYX" => Some("CYX"),
        "GLN" => Some("GLN"),
        "GLU" => Some("GLU"),
        "GLH" => Some("GLH"),
        "GLY" => Some("GLY"),
        "HIS" => Some(match his_default {
            HistidineState::Hie => "HIE",
            HistidineState::Hid => "HID",
            HistidineState::Hip => "HIP",
        }),
        "HID" | "HSD" => Some("HID"),
        "HIE" | "HSE" => Some("HIE"),
        "HIP" | "HSP" => Some("HIP"),
        "ILE" => Some("ILE"),
        "LEU" => Some("LEU"),
        "LYS" => Some("LYS"),
        "LYN" => Some("LYN"),
        "MET" => Some("MET"),
        "PHE" => Some("PHE"),
        "PRO" => Some("PRO"),
        "SER" => Some("SER"),
        "THR" => Some("THR"),
        "TRP" => Some("TRP"),
        "TYR" => Some("TYR"),
        "VAL" => Some("VAL"),
        _ => None,
    }
}

pub(super) fn build_residue_template(
    canonical_name: &'static str,
    n_terminal: bool,
    c_terminal_oxt: bool,
    termini: TerminiPolicy,
) -> Option<ResidueTemplate> {
    let is_pro = canonical_name == "PRO";
    let mut heavy = vec![
        if n_terminal && termini == TerminiPolicy::Charged {
            ha_q("N", Element::N, Hybrid::Tetrahedral, 1)
        } else {
            ha_deloc_n("N")
        },
        ha("CA", Element::C, Hybrid::Tetrahedral),
        ha("C", Element::C, Hybrid::Planar),
        ha("O", Element::O, Hybrid::Planar),
    ];
    let mut bonds = vec![single("N", "CA"), single("CA", "C"), double("C", "O")];

    let n_hydrogens: &[&str] = match (n_terminal, termini, is_pro) {
        (true, TerminiPolicy::Charged, true) => &["H2", "H3"],
        (true, TerminiPolicy::Charged, false) => &["H1", "H2", "H3"],
        (_, _, true) => &[],
        (_, _, false) => &["H"],
    };
    let mut hydrogens = Vec::new();
    if !n_hydrogens.is_empty() {
        hydrogens.push(hyd("N", n_hydrogens));
    }
    if canonical_name == "GLY" {
        hydrogens.push(hyd("CA", &["HA2", "HA3"]));
    } else {
        hydrogens.push(hyd("CA", &["HA"]));
    }

    let mut resonance = Vec::new();
    if c_terminal_oxt {
        heavy.push(ha_q("OXT", Element::O, Hybrid::Planar, -1));
        bonds.push(single("C", "OXT"));
        resonance.push(ResonanceKind::Carboxylate("O", "OXT"));
    }

    match canonical_name {
        "GLY" => {}
        "ALA" => {
            heavy.push(ha("CB", Element::C, Hybrid::Tetrahedral));
            bonds.push(single("CA", "CB"));
            hydrogens.push(hyd("CB", &["HB1", "HB2", "HB3"]));
        }
        "VAL" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("CG1", Element::C, Hybrid::Tetrahedral),
                ha("CG2", Element::C, Hybrid::Tetrahedral),
            ]);
            bonds.extend([single("CA", "CB"), single("CB", "CG1"), single("CB", "CG2")]);
            hydrogens.extend([
                hyd("CB", &["HB"]),
                hyd("CG1", &["HG11", "HG12", "HG13"]),
                hyd("CG2", &["HG21", "HG22", "HG23"]),
            ]);
        }
        "LEU" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("CG", Element::C, Hybrid::Tetrahedral),
                ha("CD1", Element::C, Hybrid::Tetrahedral),
                ha("CD2", Element::C, Hybrid::Tetrahedral),
            ]);
            bonds.extend([
                single("CA", "CB"),
                single("CB", "CG"),
                single("CG", "CD1"),
                single("CG", "CD2"),
            ]);
            hydrogens.extend([
                hyd("CB", &["HB2", "HB3"]),
                hyd("CG", &["HG"]),
                hyd("CD1", &["HD11", "HD12", "HD13"]),
                hyd("CD2", &["HD21", "HD22", "HD23"]),
            ]);
        }
        "ILE" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("CG1", Element::C, Hybrid::Tetrahedral),
                ha("CG2", Element::C, Hybrid::Tetrahedral),
                ha("CD1", Element::C, Hybrid::Tetrahedral),
            ]);
            bonds.extend([
                single("CA", "CB"),
                single("CB", "CG1"),
                single("CB", "CG2"),
                single("CG1", "CD1"),
            ]);
            hydrogens.extend([
                hyd("CB", &["HB"]),
                hyd("CG1", &["HG12", "HG13"]),
                hyd("CG2", &["HG21", "HG22", "HG23"]),
                hyd("CD1", &["HD11", "HD12", "HD13"]),
            ]);
        }
        "PRO" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("CG", Element::C, Hybrid::Tetrahedral),
                ha("CD", Element::C, Hybrid::Tetrahedral),
            ]);
            bonds.extend([
                single("CA", "CB"),
                single("CB", "CG"),
                single("CG", "CD"),
                single("CD", "N"),
            ]);
            hydrogens.extend([
                hyd("CB", &["HB2", "HB3"]),
                hyd("CG", &["HG2", "HG3"]),
                hyd("CD", &["HD2", "HD3"]),
            ]);
        }
        "SER" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("OG", Element::O, Hybrid::Tetrahedral),
            ]);
            bonds.extend([single("CA", "CB"), single("CB", "OG")]);
            hydrogens.extend([hyd("CB", &["HB2", "HB3"]), hyd("OG", &["HG"])]);
        }
        "THR" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("OG1", Element::O, Hybrid::Tetrahedral),
                ha("CG2", Element::C, Hybrid::Tetrahedral),
            ]);
            bonds.extend([single("CA", "CB"), single("CB", "OG1"), single("CB", "CG2")]);
            hydrogens.extend([
                hyd("CB", &["HB"]),
                hyd("OG1", &["HG1"]),
                hyd("CG2", &["HG21", "HG22", "HG23"]),
            ]);
        }
        "CYS" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("SG", Element::S, Hybrid::Tetrahedral),
            ]);
            bonds.extend([single("CA", "CB"), single("CB", "SG")]);
            hydrogens.extend([hyd("CB", &["HB2", "HB3"]), hyd("SG", &["HG"])]);
        }
        "CYX" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("SG", Element::S, Hybrid::Tetrahedral),
            ]);
            bonds.extend([single("CA", "CB"), single("CB", "SG")]);
            hydrogens.push(hyd("CB", &["HB2", "HB3"]));
        }
        "MET" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("CG", Element::C, Hybrid::Tetrahedral),
                ha("SD", Element::S, Hybrid::Tetrahedral),
                ha("CE", Element::C, Hybrid::Tetrahedral),
            ]);
            bonds.extend([
                single("CA", "CB"),
                single("CB", "CG"),
                single("CG", "SD"),
                single("SD", "CE"),
            ]);
            hydrogens.extend([
                hyd("CB", &["HB2", "HB3"]),
                hyd("CG", &["HG2", "HG3"]),
                hyd("CE", &["HE1", "HE2", "HE3"]),
            ]);
        }
        "ASN" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("CG", Element::C, Hybrid::Planar),
                ha("OD1", Element::O, Hybrid::Planar),
                ha_deloc_n("ND2"),
            ]);
            bonds.extend([
                single("CA", "CB"),
                single("CB", "CG"),
                double("CG", "OD1"),
                single("CG", "ND2"),
            ]);
            hydrogens.extend([hyd("CB", &["HB2", "HB3"]), hyd("ND2", &["HD21", "HD22"])]);
        }
        "GLN" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("CG", Element::C, Hybrid::Tetrahedral),
                ha("CD", Element::C, Hybrid::Planar),
                ha("OE1", Element::O, Hybrid::Planar),
                ha_deloc_n("NE2"),
            ]);
            bonds.extend([
                single("CA", "CB"),
                single("CB", "CG"),
                single("CG", "CD"),
                double("CD", "OE1"),
                single("CD", "NE2"),
            ]);
            hydrogens.extend([
                hyd("CB", &["HB2", "HB3"]),
                hyd("CG", &["HG2", "HG3"]),
                hyd("NE2", &["HE21", "HE22"]),
            ]);
        }
        "ASP" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("CG", Element::C, Hybrid::Planar),
                ha("OD1", Element::O, Hybrid::Planar),
                ha_q("OD2", Element::O, Hybrid::Planar, -1),
            ]);
            bonds.extend([
                single("CA", "CB"),
                single("CB", "CG"),
                double("CG", "OD1"),
                single("CG", "OD2"),
            ]);
            hydrogens.push(hyd("CB", &["HB2", "HB3"]));
            resonance.push(ResonanceKind::Carboxylate("OD1", "OD2"));
        }
        "ASH" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("CG", Element::C, Hybrid::Planar),
                ha("OD1", Element::O, Hybrid::Planar),
                ha("OD2", Element::O, Hybrid::Tetrahedral),
            ]);
            bonds.extend([
                single("CA", "CB"),
                single("CB", "CG"),
                double("CG", "OD1"),
                single("CG", "OD2"),
            ]);
            hydrogens.extend([hyd("CB", &["HB2", "HB3"]), hyd("OD2", &["HD2"])]);
        }
        "GLU" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("CG", Element::C, Hybrid::Tetrahedral),
                ha("CD", Element::C, Hybrid::Planar),
                ha("OE1", Element::O, Hybrid::Planar),
                ha_q("OE2", Element::O, Hybrid::Planar, -1),
            ]);
            bonds.extend([
                single("CA", "CB"),
                single("CB", "CG"),
                single("CG", "CD"),
                double("CD", "OE1"),
                single("CD", "OE2"),
            ]);
            hydrogens.extend([hyd("CB", &["HB2", "HB3"]), hyd("CG", &["HG2", "HG3"])]);
            resonance.push(ResonanceKind::Carboxylate("OE1", "OE2"));
        }
        "GLH" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("CG", Element::C, Hybrid::Tetrahedral),
                ha("CD", Element::C, Hybrid::Planar),
                ha("OE1", Element::O, Hybrid::Planar),
                ha("OE2", Element::O, Hybrid::Tetrahedral),
            ]);
            bonds.extend([
                single("CA", "CB"),
                single("CB", "CG"),
                single("CG", "CD"),
                double("CD", "OE1"),
                single("CD", "OE2"),
            ]);
            hydrogens.extend([
                hyd("CB", &["HB2", "HB3"]),
                hyd("CG", &["HG2", "HG3"]),
                hyd("OE2", &["HE2"]),
            ]);
        }
        "LYS" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("CG", Element::C, Hybrid::Tetrahedral),
                ha("CD", Element::C, Hybrid::Tetrahedral),
                ha("CE", Element::C, Hybrid::Tetrahedral),
                ha_q("NZ", Element::N, Hybrid::Tetrahedral, 1),
            ]);
            bonds.extend([
                single("CA", "CB"),
                single("CB", "CG"),
                single("CG", "CD"),
                single("CD", "CE"),
                single("CE", "NZ"),
            ]);
            hydrogens.extend([
                hyd("CB", &["HB2", "HB3"]),
                hyd("CG", &["HG2", "HG3"]),
                hyd("CD", &["HD2", "HD3"]),
                hyd("CE", &["HE2", "HE3"]),
                hyd("NZ", &["HZ1", "HZ2", "HZ3"]),
            ]);
        }
        "LYN" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("CG", Element::C, Hybrid::Tetrahedral),
                ha("CD", Element::C, Hybrid::Tetrahedral),
                ha("CE", Element::C, Hybrid::Tetrahedral),
                ha("NZ", Element::N, Hybrid::Tetrahedral),
            ]);
            bonds.extend([
                single("CA", "CB"),
                single("CB", "CG"),
                single("CG", "CD"),
                single("CD", "CE"),
                single("CE", "NZ"),
            ]);
            hydrogens.extend([
                hyd("CB", &["HB2", "HB3"]),
                hyd("CG", &["HG2", "HG3"]),
                hyd("CD", &["HD2", "HD3"]),
                hyd("CE", &["HE2", "HE3"]),
                hyd("NZ", &["HZ2", "HZ3"]),
            ]);
        }
        "ARG" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("CG", Element::C, Hybrid::Tetrahedral),
                ha("CD", Element::C, Hybrid::Tetrahedral),
                ha_deloc_n("NE"),
                ha("CZ", Element::C, Hybrid::Planar),
                ha_deloc_n("NH1"),
                HeavyAtomSpec {
                    name: "NH2",
                    element: Element::N,
                    hybrid: Hybrid::Planar,
                    formal_charge: 1,
                    aromatic_donor: false,
                    delocalized_nitrogen: true,
                },
            ]);
            bonds.extend([
                single("CA", "CB"),
                single("CB", "CG"),
                single("CG", "CD"),
                single("CD", "NE"),
                single("NE", "CZ"),
                single("CZ", "NH1"),
                double("CZ", "NH2"),
            ]);
            hydrogens.extend([
                hyd("CB", &["HB2", "HB3"]),
                hyd("CG", &["HG2", "HG3"]),
                hyd("CD", &["HD2", "HD3"]),
                hyd("NE", &["HE"]),
                hyd("NH1", &["HH11", "HH12"]),
                hyd("NH2", &["HH21", "HH22"]),
            ]);
            resonance.push(ResonanceKind::Guanidinium("NE", "NH1", "NH2"));
        }
        "ARN" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("CG", Element::C, Hybrid::Tetrahedral),
                ha("CD", Element::C, Hybrid::Tetrahedral),
                ha_deloc_n("NE"),
                ha("CZ", Element::C, Hybrid::Planar),
                ha("NH1", Element::N, Hybrid::Planar),
                ha_deloc_n("NH2"),
            ]);
            bonds.extend([
                single("CA", "CB"),
                single("CB", "CG"),
                single("CG", "CD"),
                single("CD", "NE"),
                single("NE", "CZ"),
                double("CZ", "NH1"),
                single("CZ", "NH2"),
            ]);
            hydrogens.extend([
                hyd("CB", &["HB2", "HB3"]),
                hyd("CG", &["HG2", "HG3"]),
                hyd("CD", &["HD2", "HD3"]),
                hyd("NE", &["HE"]),
                hyd("NH1", &["HH11"]),
                hyd("NH2", &["HH21", "HH22"]),
            ]);
        }
        "HIE" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("CG", Element::C, Hybrid::Planar),
                ha("ND1", Element::N, Hybrid::Planar),
                ha("CD2", Element::C, Hybrid::Planar),
                ha("CE1", Element::C, Hybrid::Planar),
                ha_arom_donor_n("NE2"),
            ]);
            bonds.extend([
                single("CA", "CB"),
                single("CB", "CG"),
                arom("CG", "ND1"),
                arom("CG", "CD2"),
                arom("ND1", "CE1"),
                arom("CD2", "NE2"),
                arom("CE1", "NE2"),
            ]);
            hydrogens.extend([
                hyd("CB", &["HB2", "HB3"]),
                hyd("CD2", &["HD2"]),
                hyd("CE1", &["HE1"]),
                hyd("NE2", &["HE2"]),
            ]);
        }
        "HID" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("CG", Element::C, Hybrid::Planar),
                ha_arom_donor_n("ND1"),
                ha("CD2", Element::C, Hybrid::Planar),
                ha("CE1", Element::C, Hybrid::Planar),
                ha("NE2", Element::N, Hybrid::Planar),
            ]);
            bonds.extend([
                single("CA", "CB"),
                single("CB", "CG"),
                arom("CG", "ND1"),
                arom("CG", "CD2"),
                arom("ND1", "CE1"),
                arom("CD2", "NE2"),
                arom("CE1", "NE2"),
            ]);
            hydrogens.extend([
                hyd("CB", &["HB2", "HB3"]),
                hyd("ND1", &["HD1"]),
                hyd("CD2", &["HD2"]),
                hyd("CE1", &["HE1"]),
            ]);
        }
        "HIP" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("CG", Element::C, Hybrid::Planar),
                ha_arom_donor_n("ND1"),
                ha("CD2", Element::C, Hybrid::Planar),
                ha("CE1", Element::C, Hybrid::Planar),
                HeavyAtomSpec {
                    name: "NE2",
                    element: Element::N,
                    hybrid: Hybrid::Planar,
                    formal_charge: 1,
                    aromatic_donor: true,
                    delocalized_nitrogen: false,
                },
            ]);
            bonds.extend([
                single("CA", "CB"),
                single("CB", "CG"),
                arom("CG", "ND1"),
                arom("CG", "CD2"),
                arom("ND1", "CE1"),
                arom("CD2", "NE2"),
                arom("CE1", "NE2"),
            ]);
            hydrogens.extend([
                hyd("CB", &["HB2", "HB3"]),
                hyd("ND1", &["HD1"]),
                hyd("CD2", &["HD2"]),
                hyd("CE1", &["HE1"]),
                hyd("NE2", &["HE2"]),
            ]);
            resonance.push(ResonanceKind::Imidazolium("ND1", "NE2"));
        }
        "PHE" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("CG", Element::C, Hybrid::Planar),
                ha("CD1", Element::C, Hybrid::Planar),
                ha("CD2", Element::C, Hybrid::Planar),
                ha("CE1", Element::C, Hybrid::Planar),
                ha("CE2", Element::C, Hybrid::Planar),
                ha("CZ", Element::C, Hybrid::Planar),
            ]);
            bonds.extend([
                single("CA", "CB"),
                single("CB", "CG"),
                arom("CG", "CD1"),
                arom("CG", "CD2"),
                arom("CD1", "CE1"),
                arom("CD2", "CE2"),
                arom("CE1", "CZ"),
                arom("CE2", "CZ"),
            ]);
            hydrogens.extend([
                hyd("CB", &["HB2", "HB3"]),
                hyd("CD1", &["HD1"]),
                hyd("CD2", &["HD2"]),
                hyd("CE1", &["HE1"]),
                hyd("CE2", &["HE2"]),
                hyd("CZ", &["HZ"]),
            ]);
        }
        "TYR" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("CG", Element::C, Hybrid::Planar),
                ha("CD1", Element::C, Hybrid::Planar),
                ha("CD2", Element::C, Hybrid::Planar),
                ha("CE1", Element::C, Hybrid::Planar),
                ha("CE2", Element::C, Hybrid::Planar),
                ha("CZ", Element::C, Hybrid::Planar),
                ha("OH", Element::O, Hybrid::Planar),
            ]);
            bonds.extend([
                single("CA", "CB"),
                single("CB", "CG"),
                arom("CG", "CD1"),
                arom("CG", "CD2"),
                arom("CD1", "CE1"),
                arom("CD2", "CE2"),
                arom("CE1", "CZ"),
                arom("CE2", "CZ"),
                single("CZ", "OH"),
            ]);
            hydrogens.extend([
                hyd("CB", &["HB2", "HB3"]),
                hyd("CD1", &["HD1"]),
                hyd("CD2", &["HD2"]),
                hyd("CE1", &["HE1"]),
                hyd("CE2", &["HE2"]),
                hyd("OH", &["HH"]),
            ]);
        }
        "TRP" => {
            heavy.extend([
                ha("CB", Element::C, Hybrid::Tetrahedral),
                ha("CG", Element::C, Hybrid::Planar),
                ha("CD1", Element::C, Hybrid::Planar),
                ha("CD2", Element::C, Hybrid::Planar),
                ha_arom_donor_n("NE1"),
                ha("CE2", Element::C, Hybrid::Planar),
                ha("CE3", Element::C, Hybrid::Planar),
                ha("CZ2", Element::C, Hybrid::Planar),
                ha("CZ3", Element::C, Hybrid::Planar),
                ha("CH2", Element::C, Hybrid::Planar),
            ]);
            bonds.extend([
                single("CA", "CB"),
                single("CB", "CG"),
                arom("CG", "CD1"),
                arom("CG", "CD2"),
                arom("CD1", "NE1"),
                arom("NE1", "CE2"),
                arom("CD2", "CE2"),
                arom("CD2", "CE3"),
                arom("CE2", "CZ2"),
                arom("CE3", "CZ3"),
                arom("CZ2", "CH2"),
                arom("CZ3", "CH2"),
            ]);
            hydrogens.extend([
                hyd("CB", &["HB2", "HB3"]),
                hyd("CD1", &["HD1"]),
                hyd("NE1", &["HE1"]),
                hyd("CE3", &["HE3"]),
                hyd("CZ2", &["HZ2"]),
                hyd("CZ3", &["HZ3"]),
                hyd("CH2", &["HH2"]),
            ]);
        }
        _ => return None,
    }

    Some(ResidueTemplate {
        heavy,
        bonds,
        hydrogens,
        resonance,
    })
}
