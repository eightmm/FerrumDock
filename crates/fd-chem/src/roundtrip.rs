//! Atom-identity and stereochemistry round-trip verifier (P0 #10).
//!
//! A [`MoleculeSnapshot`] is a format-neutral view of one stage of a molecule
//! (source file, prepared internal form, written output): stable atom ids in
//! order, element, formal charge, isotope, bonds, coordinates, and the stereo
//! the source declared. [`verify_chain`] compares every later stage with the
//! first and returns every violation, or a report that also lists the checks
//! it could not make. Nothing is skipped silently.
//!
//! Checked: id and order stability, no dropped, added or reordered atoms,
//! element, formal-charge and isotope conservation, bond graph, tetrahedral
//! parity and double-bond cis/trans retention, and agreement of declared SDF
//! parity with the geometry.
//!
//! Geometry rules:
//! * Tetrahedral parity uses the CTfile V2000 definition: neighbours ordered
//!   by atom id, with the highest (or the implicit hydrogen of a 3-neighbour
//!   centre) pointing away from the viewer; the rest clockwise is odd (1),
//!   counter-clockwise even (2). It is derived from 3D coordinates only; 2D
//!   structures carry parity through wedge bonds, which are not interpreted
//!   here, so those centres are reported as skipped. This sign convention was
//!   derived from the CTfile text, not cross-checked against an external
//!   toolkit.
//! * Double-bond cis/trans compares the lowest-id other neighbour on each end
//!   (not CIP priority), so it detects change, not the E/Z label.
//! * Only declared stereo is checked. Undeclared centres may change.
//!
//! SMILES has no reader in this crate. A caller can build a snapshot from
//! SMILES-derived data (without coordinates, so geometry checks are skipped);
//! no SMILES text is parsed here.

use crate::gateway::{BondStereo, DeclaredBondOrder, Dimensionality, Isotope, SdfRecord};
use crate::molecule::{BondOrder, PreparedMolecule};
use fd_core::Vec3;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IsotopeSpec {
    Default,
    MassNumber(u16),
    /// SDF atom-block mass difference, raw. Never equal to a mass number:
    /// converting needs an isotope table this crate does not carry.
    MassDifference(i8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SnapshotBondOrder {
    Single,
    Double,
    Triple,
    Aromatic,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AtomSnapshot {
    /// Stable id: SDF atom number, PDBQT serial, or caller-assigned.
    pub id: u64,
    pub element: String,
    /// `None` means not declared (never assumed to be 0).
    pub formal_charge: Option<i8>,
    pub isotope: IsotopeSpec,
    pub position: Option<Vec3>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BondSnapshot {
    pub a: u64,
    pub b: u64,
    pub order: SnapshotBondOrder,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MoleculeSnapshot {
    atoms: Vec<AtomSnapshot>,
    bonds: Vec<BondSnapshot>,
    /// Declared SDF atom parity 0..=3 by atom id.
    declared_parity: BTreeMap<u64, u8>,
    /// Double bonds declared "cis/trans either" (normalized `(min, max)`).
    either_bonds: BTreeSet<(u64, u64)>,
    three_d: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SnapshotError {
    DuplicateAtomId(u64),
    UnknownBondAtom(u64),
    SelfBond(u64),
    DuplicateBond(u64, u64),
    InvalidParity {
        id: u64,
        parity: u8,
    },
    PositionCountMismatch {
        expected: usize,
        actual: usize,
    },
    NonFinitePosition(u64),
    /// An id remap that is not a bijection over all atoms.
    InvalidRemap,
}

impl fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid molecule snapshot: {self:?}")
    }
}

impl std::error::Error for SnapshotError {}

fn norm_pair(a: u64, b: u64) -> (u64, u64) {
    (a.min(b), a.max(b))
}

impl MoleculeSnapshot {
    pub fn new(
        atoms: Vec<AtomSnapshot>,
        bonds: Vec<BondSnapshot>,
        declared_parity: BTreeMap<u64, u8>,
        either_bonds: BTreeSet<(u64, u64)>,
        three_d: bool,
    ) -> Result<Self, SnapshotError> {
        let mut ids = BTreeSet::new();
        for a in &atoms {
            if !ids.insert(a.id) {
                return Err(SnapshotError::DuplicateAtomId(a.id));
            }
            if a.position.is_some_and(|p| !p.is_finite()) {
                return Err(SnapshotError::NonFinitePosition(a.id));
            }
        }
        let mut seen = BTreeSet::new();
        for b in &bonds {
            for id in [b.a, b.b] {
                if !ids.contains(&id) {
                    return Err(SnapshotError::UnknownBondAtom(id));
                }
            }
            if b.a == b.b {
                return Err(SnapshotError::SelfBond(b.a));
            }
            if !seen.insert(norm_pair(b.a, b.b)) {
                return Err(SnapshotError::DuplicateBond(b.a.min(b.b), b.a.max(b.b)));
            }
        }
        for (&id, &parity) in &declared_parity {
            if !ids.contains(&id) || parity > 3 {
                return Err(SnapshotError::InvalidParity { id, parity });
            }
        }
        Ok(Self {
            atoms,
            bonds,
            declared_parity,
            either_bonds,
            three_d,
        })
    }

    pub fn atoms(&self) -> &[AtomSnapshot] {
        &self.atoms
    }
    pub fn bonds(&self) -> &[BondSnapshot] {
        &self.bonds
    }

    /// Snapshot of one parsed SDF record. Ids are the 1-based atom numbers.
    pub fn from_sdf_record(rec: &SdfRecord) -> Result<Self, SnapshotError> {
        let atoms = rec
            .atoms
            .iter()
            .map(|a| AtomSnapshot {
                id: a.number as u64,
                element: a.symbol.clone(),
                formal_charge: Some(a.formal_charge),
                isotope: match a.isotope {
                    Isotope::Default => IsotopeSpec::Default,
                    Isotope::MassNumber(m) => IsotopeSpec::MassNumber(m),
                    Isotope::MassDifference(d) => IsotopeSpec::MassDifference(d),
                },
                position: Some(a.position),
            })
            .collect();
        let bonds = rec
            .bonds
            .iter()
            .map(|b| BondSnapshot {
                a: b.first as u64,
                b: b.second as u64,
                order: match b.order {
                    DeclaredBondOrder::Single => SnapshotBondOrder::Single,
                    DeclaredBondOrder::Double => SnapshotBondOrder::Double,
                    DeclaredBondOrder::Triple => SnapshotBondOrder::Triple,
                    DeclaredBondOrder::Aromatic => SnapshotBondOrder::Aromatic,
                },
            })
            .collect();
        let parity = rec
            .atoms
            .iter()
            .filter(|a| a.stereo_parity != 0)
            .map(|a| (a.number as u64, a.stereo_parity))
            .collect();
        let either = rec
            .bonds
            .iter()
            .filter(|b| b.stereo == BondStereo::CisTransEither)
            .map(|b| norm_pair(b.first as u64, b.second as u64))
            .collect();
        Self::new(
            atoms,
            bonds,
            parity,
            either,
            rec.dimensionality == Dimensionality::Declared3d,
        )
    }

    /// Snapshot of a prepared molecule. Ids are the PDBQT serials. The
    /// manifest declares no stereo, so only geometry checks apply to it.
    pub fn from_prepared(mol: &PreparedMolecule) -> Result<Self, SnapshotError> {
        let atoms: Vec<AtomSnapshot> = mol
            .atoms
            .iter()
            .map(|a| AtomSnapshot {
                id: u64::from(a.raw.serial),
                element: format!("{:?}", a.element),
                formal_charge: a.formal_charge,
                isotope: a
                    .isotope
                    .map_or(IsotopeSpec::Default, IsotopeSpec::MassNumber),
                position: Some(a.raw.position_angstrom),
            })
            .collect();
        let bonds = mol
            .bonds
            .iter()
            .map(|b| BondSnapshot {
                a: u64::from(mol.atoms[b.atom_a].raw.serial),
                b: u64::from(mol.atoms[b.atom_b].raw.serial),
                order: if b.aromatic {
                    SnapshotBondOrder::Aromatic
                } else {
                    match b.order {
                        BondOrder::Single => SnapshotBondOrder::Single,
                        BondOrder::Double => SnapshotBondOrder::Double,
                        BondOrder::Triple => SnapshotBondOrder::Triple,
                        BondOrder::Aromatic => SnapshotBondOrder::Aromatic,
                    }
                },
            })
            .collect();
        Self::new(atoms, bonds, BTreeMap::new(), BTreeSet::new(), true)
    }

    /// The same molecule with new coordinates, one per atom in atom order.
    pub fn with_positions(&self, positions: &[Vec3]) -> Result<Self, SnapshotError> {
        if positions.len() != self.atoms.len() {
            return Err(SnapshotError::PositionCountMismatch {
                expected: self.atoms.len(),
                actual: positions.len(),
            });
        }
        let mut out = self.clone();
        for (a, &p) in out.atoms.iter_mut().zip(positions) {
            if !p.is_finite() {
                return Err(SnapshotError::NonFinitePosition(a.id));
            }
            a.position = Some(p);
        }
        Ok(out)
    }

    /// Rename ids by an explicit map that must cover every atom and be
    /// one-to-one. Atom order is unchanged.
    pub fn remap_ids(&self, map: &BTreeMap<u64, u64>) -> Result<Self, SnapshotError> {
        let targets: BTreeSet<_> = map.values().collect();
        if map.len() != self.atoms.len()
            || targets.len() != map.len()
            || self.atoms.iter().any(|a| !map.contains_key(&a.id))
        {
            return Err(SnapshotError::InvalidRemap);
        }
        let r = |id: u64| map[&id];
        Self::new(
            self.atoms
                .iter()
                .map(|a| AtomSnapshot {
                    id: r(a.id),
                    ..a.clone()
                })
                .collect(),
            self.bonds
                .iter()
                .map(|b| BondSnapshot {
                    a: r(b.a),
                    b: r(b.b),
                    order: b.order,
                })
                .collect(),
            self.declared_parity
                .iter()
                .map(|(&k, &v)| {
                    let orig_n = self.neighbors(k);
                    let mapped_v = if (v == 1 || v == 2) && (orig_n.len() == 3 || orig_n.len() == 4)
                    {
                        let mapped_seq: Vec<u64> = orig_n.iter().map(|&nid| r(nid)).collect();
                        let mut inversions = 0usize;
                        for i in 0..mapped_seq.len() {
                            for j in (i + 1)..mapped_seq.len() {
                                if mapped_seq[i] > mapped_seq[j] {
                                    inversions += 1;
                                }
                            }
                        }
                        if inversions % 2 == 1 {
                            if v == 1 {
                                2
                            } else {
                                1
                            }
                        } else {
                            v
                        }
                    } else {
                        v
                    };
                    (r(k), mapped_v)
                })
                .collect(),
            self.either_bonds
                .iter()
                .map(|&(a, b)| norm_pair(r(a), r(b)))
                .collect(),
            self.three_d,
        )
    }

    fn atom(&self, id: u64) -> Option<&AtomSnapshot> {
        self.atoms.iter().find(|a| a.id == id)
    }

    fn neighbors(&self, id: u64) -> Vec<u64> {
        let mut n: Vec<u64> = self
            .bonds
            .iter()
            .filter_map(|b| match (b.a == id, b.b == id) {
                (true, _) => Some(b.b),
                (_, true) => Some(b.a),
                _ => None,
            })
            .collect();
        n.sort_unstable();
        n
    }

    fn bond_set(&self) -> BTreeMap<(u64, u64), SnapshotBondOrder> {
        self.bonds
            .iter()
            .map(|b| (norm_pair(b.a, b.b), b.order))
            .collect()
    }
}

// ----------------------------------------------------------------- policy

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoundTripPolicy {
    /// Allow hydrogens to be added or removed between stages. Heavy atoms
    /// never may. Default `false`: hydrogens are not added or removed silently.
    pub allow_hydrogen_changes: bool,
    /// Treat an undeclared formal charge as equal to a declared 0.
    pub undeclared_formal_charge_equals_zero: bool,
    pub compare_bond_orders: bool,
    /// Declared SDF parity must match the 3D geometry in every stage.
    pub require_declared_parity_matches_geometry: bool,
    /// `|signed volume|` (cubic angstrom) at or below which a centre is
    /// treated as planar and indeterminate.
    pub planar_volume_epsilon: f64,
}

impl Default for RoundTripPolicy {
    fn default() -> Self {
        Self {
            allow_hydrogen_changes: false,
            undeclared_formal_charge_equals_zero: false,
            compare_bond_orders: true,
            require_declared_parity_matches_geometry: true,
            planar_volume_epsilon: 1e-3,
        }
    }
}

// ------------------------------------------------------------- violations

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ViolationKind {
    HeavyAtomDropped {
        id: u64,
        element: String,
    },
    HeavyAtomAdded {
        id: u64,
        element: String,
    },
    HydrogenRemoved {
        id: u64,
    },
    HydrogenAdded {
        id: u64,
    },
    /// The surviving atoms appear in a different order.
    SerialReordered {
        position: usize,
        expected: u64,
        actual: u64,
    },
    ElementChanged {
        id: u64,
        expected: String,
        actual: String,
    },
    FormalChargeChanged {
        id: u64,
        expected: Option<i8>,
        actual: Option<i8>,
    },
    IsotopeChanged {
        id: u64,
        expected: IsotopeSpec,
        actual: IsotopeSpec,
    },
    BondMissing {
        a: u64,
        b: u64,
    },
    BondAdded {
        a: u64,
        b: u64,
    },
    BondOrderChanged {
        a: u64,
        b: u64,
    },
    /// A declared tetrahedral centre has the opposite handedness.
    ChiralityInverted {
        id: u64,
    },
    /// The centre was determinate in the source but is not in this stage.
    ChiralityLost {
        id: u64,
    },
    /// A double bond's cis/trans relation changed.
    DoubleBondGeometryChanged {
        a: u64,
        b: u64,
    },
    DoubleBondGeometryLost {
        a: u64,
        b: u64,
    },
    /// Geometry needed for a declared stereo check is missing in this stage.
    MissingCoordinates {
        id: u64,
    },
    /// The declared parity disagrees with the 3D geometry of this stage.
    DeclaredParityDisagreesWithGeometry {
        id: u64,
        declared: u8,
        derived: u8,
    },
    /// The stage declares a different parity than the source.
    DeclaredParityChanged {
        id: u64,
        expected: u8,
        actual: Option<u8>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Violation {
    pub stage: String,
    pub kind: ViolationKind,
}

/// A check that was not performed, with the reason. A skipped check is never
/// a pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Skipped {
    pub stage: String,
    pub what: String,
    pub reason: &'static str,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RoundTripReport {
    pub stages_compared: usize,
    pub atoms_checked: usize,
    pub bonds_checked: usize,
    pub tetrahedral_centers_checked: usize,
    pub double_bonds_checked: usize,
    pub skipped: Vec<Skipped>,
}

// --------------------------------------------------------------- geometry

fn triple(a: Vec3, b: Vec3, c: Vec3) -> f64 {
    a.cross(b).dot(c)
}

/// CTfile parity (1 odd, 2 even) of `center`, or the reason it cannot be
/// derived.
fn derive_parity(m: &MoleculeSnapshot, center: u64, eps: f64) -> Result<u8, &'static str> {
    if !m.three_d {
        return Err("2D coordinates: parity is carried by wedge bonds, which are not interpreted");
    }
    let n = m.neighbors(center);
    if n.len() != 3 && n.len() != 4 {
        return Err("centre does not have 3 or 4 neighbours");
    }
    let pos = |id: u64| m.atom(id).and_then(|a| a.position);
    let (Some(c), Some(p1), Some(p2), Some(p3)) = (pos(center), pos(n[0]), pos(n[1]), pos(n[2]))
    else {
        return Err("missing coordinates");
    };
    let (v1, v2, v3) = (p1 - c, p2 - c, p3 - c);
    let vol = triple(v1, v2, v3);
    if vol.abs() <= eps {
        return Err("centre is planar within the tolerance");
    }
    if n.len() == 4 {
        let Some(p4) = pos(n[3]) else {
            return Err("missing coordinates");
        };
        // In a tetrahedron the centre and the fourth vertex lie on the same
        // side of the plane through the other three.
        let plane_n = (p2 - p1).cross(p3 - p1);
        if plane_n.dot(c - p1) * plane_n.dot(p4 - p1) <= 0.0 {
            return Err("neighbours do not surround the centre");
        }
    }
    // Highest neighbour away from the viewer; clockwise rest is odd (1).
    Ok(if vol < 0.0 { 1 } else { 2 })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CisTrans {
    Cis,
    Trans,
}

fn derive_cis_trans(m: &MoleculeSnapshot, a: u64, b: u64) -> Result<CisTrans, &'static str> {
    let ref_neighbor = |end: u64, other: u64| m.neighbors(end).into_iter().find(|&n| n != other);
    let (Some(ra), Some(rb)) = (ref_neighbor(a, b), ref_neighbor(b, a)) else {
        return Err("an end of the double bond has no substituent");
    };
    let pos = |id: u64| m.atom(id).and_then(|x| x.position);
    let (Some(pa), Some(pb), Some(pra), Some(prb)) = (pos(a), pos(b), pos(ra), pos(rb)) else {
        return Err("missing coordinates");
    };
    let axis = pb - pa;
    let len = axis.norm();
    if len == 0.0 {
        return Err("coincident double-bond atoms");
    }
    let axis = axis * (1.0 / len);
    let perp = |v: Vec3| v - axis * v.dot(axis);
    let (u, w) = (perp(pra - pa), perp(prb - pb));
    let (nu, nw) = (u.norm(), w.norm());
    if nu < 1e-6 || nw < 1e-6 {
        return Err("a substituent is collinear with the double bond");
    }
    let cos = u.dot(w) / (nu * nw);
    if cos.abs() < 1e-3 {
        return Err("substituents are perpendicular: cis/trans is indeterminate");
    }
    Ok(if cos > 0.0 {
        CisTrans::Cis
    } else {
        CisTrans::Trans
    })
}

// ------------------------------------------------------------ verification

fn is_h(element: &str) -> bool {
    element == "H"
}

fn charge_eq(policy: &RoundTripPolicy, a: Option<i8>, b: Option<i8>) -> bool {
    a == b
        || (policy.undeclared_formal_charge_equals_zero
            && a.unwrap_or(0) == 0
            && b.unwrap_or(0) == 0)
}

fn compare_stage(
    name: &str,
    src: &MoleculeSnapshot,
    cand: &MoleculeSnapshot,
    policy: &RoundTripPolicy,
    report: &mut RoundTripReport,
    out: &mut Vec<Violation>,
) {
    let mut push = |kind| {
        out.push(Violation {
            stage: name.to_string(),
            kind,
        })
    };
    let skip = |report: &mut RoundTripReport, what: String, reason| {
        report.skipped.push(Skipped {
            stage: name.to_string(),
            what,
            reason,
        })
    };
    report.stages_compared += 1;

    // Presence.
    let cand_ids: BTreeSet<u64> = cand.atoms.iter().map(|a| a.id).collect();
    let src_ids: BTreeSet<u64> = src.atoms.iter().map(|a| a.id).collect();
    for a in &src.atoms {
        if !cand_ids.contains(&a.id) {
            push(if is_h(&a.element) {
                if policy.allow_hydrogen_changes {
                    continue;
                }
                ViolationKind::HydrogenRemoved { id: a.id }
            } else {
                ViolationKind::HeavyAtomDropped {
                    id: a.id,
                    element: a.element.clone(),
                }
            });
        }
    }
    for a in &cand.atoms {
        if !src_ids.contains(&a.id) {
            push(if is_h(&a.element) {
                if policy.allow_hydrogen_changes {
                    continue;
                }
                ViolationKind::HydrogenAdded { id: a.id }
            } else {
                ViolationKind::HeavyAtomAdded {
                    id: a.id,
                    element: a.element.clone(),
                }
            });
        }
    }
    // Order of the atoms present in both.
    let common_src: Vec<u64> = src
        .atoms
        .iter()
        .map(|a| a.id)
        .filter(|i| cand_ids.contains(i))
        .collect();
    let common_cand: Vec<u64> = cand
        .atoms
        .iter()
        .map(|a| a.id)
        .filter(|i| src_ids.contains(i))
        .collect();
    if let Some(pos) = (0..common_src.len()).find(|&i| common_src[i] != common_cand[i]) {
        push(ViolationKind::SerialReordered {
            position: pos,
            expected: common_src[pos],
            actual: common_cand[pos],
        });
    }
    // Per-atom attributes.
    for a in &src.atoms {
        let Some(b) = cand.atom(a.id) else { continue };
        report.atoms_checked += 1;
        if a.element != b.element {
            push(ViolationKind::ElementChanged {
                id: a.id,
                expected: a.element.clone(),
                actual: b.element.clone(),
            });
        }
        if !charge_eq(policy, a.formal_charge, b.formal_charge) {
            push(ViolationKind::FormalChargeChanged {
                id: a.id,
                expected: a.formal_charge,
                actual: b.formal_charge,
            });
        }
        if a.isotope != b.isotope {
            push(ViolationKind::IsotopeChanged {
                id: a.id,
                expected: a.isotope,
                actual: b.isotope,
            });
        }
    }
    // Bonds among atoms present in both.
    let (sb, cb) = (src.bond_set(), cand.bond_set());
    let both = |p: &(u64, u64)| {
        cand_ids.contains(&p.0)
            && cand_ids.contains(&p.1)
            && src_ids.contains(&p.0)
            && src_ids.contains(&p.1)
    };
    for (pair, order) in sb.iter().filter(|(p, _)| both(p)) {
        report.bonds_checked += 1;
        match cb.get(pair) {
            None => push(ViolationKind::BondMissing {
                a: pair.0,
                b: pair.1,
            }),
            Some(o) if policy.compare_bond_orders && o != order => {
                push(ViolationKind::BondOrderChanged {
                    a: pair.0,
                    b: pair.1,
                })
            }
            _ => {}
        }
    }
    for pair in cb.keys().filter(|p| both(p)) {
        if !sb.contains_key(pair) {
            push(ViolationKind::BondAdded {
                a: pair.0,
                b: pair.1,
            });
        }
    }

    // Stereo: tetrahedral centres declared by the source.
    let eps = policy.planar_volume_epsilon;
    for (&id, &declared) in &src.declared_parity {
        match declared {
            1 | 2 => {}
            3 => {
                skip(
                    report,
                    format!("atom {id}"),
                    "declared parity 3 (either): nothing to retain",
                );
                continue;
            }
            _ => continue,
        }
        let Some(cand_atom) = cand.atom(id) else {
            continue;
        };
        if src.neighbors(id) != cand.neighbors(id) {
            skip(
                report,
                format!("atom {id}"),
                "neighbour set differs (reported as bond violations)",
            );
            continue;
        }
        let src_derived = derive_parity(src, id, eps);
        let cand_derived = derive_parity(cand, id, eps);
        match (&src_derived, &cand_derived) {
            (Err(why), _) => {
                skip(report, format!("atom {id}"), why);
                continue;
            }
            (Ok(_), Err(why)) => {
                if cand_atom.position.is_none() {
                    push(ViolationKind::MissingCoordinates { id });
                } else if cand.three_d {
                    push(ViolationKind::ChiralityLost { id });
                } else {
                    skip(report, format!("atom {id}"), why);
                }
                continue;
            }
            _ => {}
        }
        let (s, c) = (src_derived.unwrap(), cand_derived.unwrap());
        report.tetrahedral_centers_checked += 1;
        if c != s {
            push(ViolationKind::ChiralityInverted { id });
        }
        if let Some(&cd) = cand.declared_parity.get(&id) {
            if policy.require_declared_parity_matches_geometry && (cd == 1 || cd == 2) && c != cd {
                push(ViolationKind::DeclaredParityDisagreesWithGeometry {
                    id,
                    declared: cd,
                    derived: c,
                });
            }
            if cd != declared {
                push(ViolationKind::DeclaredParityChanged {
                    id,
                    expected: declared,
                    actual: Some(cd),
                });
            }
        } else if !cand.declared_parity.is_empty() {
            push(ViolationKind::DeclaredParityChanged {
                id,
                expected: declared,
                actual: None,
            });
        }
    }

    // Double-bond cis/trans.
    for (&(a, b), &order) in &sb {
        if order != SnapshotBondOrder::Double || !both(&(a, b)) {
            continue;
        }
        if src.either_bonds.contains(&(a, b)) {
            skip(report, format!("bond {a}-{b}"), "declared cis/trans either");
            continue;
        }
        if cb.get(&(a, b)) != Some(&SnapshotBondOrder::Double)
            || src.neighbors(a) != cand.neighbors(a)
            || src.neighbors(b) != cand.neighbors(b)
        {
            skip(
                report,
                format!("bond {a}-{b}"),
                "bond or neighbours changed (reported separately)",
            );
            continue;
        }
        let s = match derive_cis_trans(src, a, b) {
            Ok(v) => v,
            Err(why) => {
                skip(report, format!("bond {a}-{b}"), why);
                continue;
            }
        };
        match derive_cis_trans(cand, a, b) {
            Ok(c) => {
                report.double_bonds_checked += 1;
                if c != s {
                    push(ViolationKind::DoubleBondGeometryChanged { a, b });
                }
            }
            Err("missing coordinates") => push(ViolationKind::MissingCoordinates { id: a }),
            Err(_) => push(ViolationKind::DoubleBondGeometryLost { a, b }),
        }
    }
}

/// Compare every stage with the first (the source). `Ok` carries the report;
/// `Err` carries every violation found, in a stable order.
pub fn verify_chain(
    stages: &[(&str, &MoleculeSnapshot)],
    policy: &RoundTripPolicy,
) -> Result<RoundTripReport, Vec<Violation>> {
    let mut report = RoundTripReport::default();
    let mut violations = Vec::new();
    if let Some(((_, src), rest)) = stages.split_first() {
        for (name, cand) in rest {
            compare_stage(name, src, cand, policy, &mut report, &mut violations);
        }
        // The source itself must be self-consistent with its declarations.
        let mut self_report = RoundTripReport::default();
        compare_stage(
            "source",
            src,
            src,
            policy,
            &mut self_report,
            &mut violations,
        );
        report.tetrahedral_centers_checked = report
            .tetrahedral_centers_checked
            .max(self_report.tetrahedral_centers_checked);
        report.double_bonds_checked = report
            .double_bonds_checked
            .max(self_report.double_bonds_checked);
        report.stages_compared = rest.len();
        if rest.is_empty() {
            report.skipped.extend(self_report.skipped);
        }
    }
    violations.dedup();
    if violations.is_empty() {
        Ok(report)
    } else {
        Err(violations)
    }
}
