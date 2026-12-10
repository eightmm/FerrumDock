use super::input::Receptor;
use super::library::BackboneAngles;
use super::{
    bounded, label, wrap, Digest, RotamerError, MAX_MOBILE_RESIDUES, MAX_SPAN, MIN_GEOMETRY,
};
use crate::gateway::{AtomId, AtomRecordKind, ResidueKey};
use crate::{Element, ElementCategory};
use fd_core::{UnitQuaternion, Vec3};
use fd_scoring::grid_binning::ReceptorCellList;
use fd_scoring::SearchBox;
use std::collections::BTreeSet;

const BACKBONE: [&str; 4] = ["N", "CA", "C", "O"];
const BACKBONE_EDGES: &[(&str, &str)] = &[("N", "CA"), ("CA", "C"), ("C", "O")];
const METAL_CLEARANCE_ANGSTROM: f64 = 3.0;
const GEOMETRY_TOLERANCE: f64 = 1e-7;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PocketRegion {
    Box(SearchBox),
    Sphere { center: Vec3, radius_angstrom: f64 },
}

#[derive(Clone, Debug, PartialEq)]
pub struct PocketSelection {
    pub region: PocketRegion,
    pub frame_id: String,
    pub max_mobile_residues: usize,
}

impl PocketSelection {
    fn validate(&self) -> Result<(), RotamerError> {
        if !label(&self.frame_id, 128)
            || !(1..=MAX_MOBILE_RESIDUES).contains(&self.max_mobile_residues)
        {
            return Err(RotamerError::InvalidPolicy(
                "invalid frame ID or mobile residue cap",
            ));
        }
        let valid = match self.region {
            PocketRegion::Box(region) => {
                region.validate().is_ok()
                    && bounded(region.min_corner())
                    && bounded(region.max_corner())
                    && (0..3).all(|i| {
                        component(region.min_corner(), i) < component(region.max_corner(), i)
                    })
            }
            PocketRegion::Sphere {
                center,
                radius_angstrom,
            } => bounded(center) && radius_angstrom > 0.0 && radius_angstrom <= MAX_SPAN,
        };
        if !valid {
            return Err(RotamerError::InvalidPolicy("invalid pocket box or sphere"));
        }
        Ok(())
    }

    fn distance_sq(&self, point: Vec3) -> Option<f64> {
        match self.region {
            PocketRegion::Box(region) => {
                let min = region.min_corner();
                let max = region.max_corner();
                (0..3)
                    .all(|i| (component(min, i)..=component(max, i)).contains(&component(point, i)))
                    .then(|| (point - region.center).norm_sq())
            }
            PocketRegion::Sphere {
                center,
                radius_angstrom,
            } => {
                let distance = (point - center).norm_sq();
                (distance <= radius_angstrom.powi(2)).then_some(distance)
            }
        }
    }

    pub(super) fn fingerprint(&self, digest: &mut Digest) {
        digest.text(&self.frame_id);
        digest.u64(self.max_mobile_residues as u64);
        match self.region {
            PocketRegion::Box(region) => {
                digest.text("box");
                digest.point(region.center);
                digest.point(region.size);
            }
            PocketRegion::Sphere {
                center,
                radius_angstrom,
            } => {
                digest.text("sphere");
                digest.point(center);
                digest.float(radius_angstrom);
            }
        }
    }
}

fn component(point: Vec3, axis: usize) -> f64 {
    [point.x, point.y, point.z][axis]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exclusion {
    Glycine,
    Alanine,
    CyclicProline,
    Disulfide,
    UnsupportedResidue,
    MissingHeavyAtoms,
    InvalidSideChainGraph,
    UnknownBackboneAngles,
    DegenerateChi,
    CovalentOrMetalContext,
    MobileResidueCap,
    MissingRotamerPrior,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExcludedResidue {
    pub residue: ResidueKey,
    pub residue_name: String,
    pub reason: Exclusion,
}

/// Dihedral atom IDs in chemical order. The middle two define the axis.
/// Moving atoms are strictly distal to that axis. Downstream chi subtrees
/// nest within one residue, and different residues have disjoint subtrees.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChiAxis {
    pub dihedral_atoms: [AtomId; 4],
    pub moving_atoms: Vec<AtomId>,
    dihedral: [usize; 4],
    moving: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MobileResidue {
    pub residue: ResidueKey,
    pub residue_name: String,
    pub backbone: BackboneAngles,
    pub reference_chi: Vec<f64>,
    pub axes: Vec<ChiAxis>,
    pub(super) moving: Vec<usize>,
    /// Centers whose bond lengths, angles or stereochemical volumes can change.
    geometry_centers: Vec<usize>,
}

pub struct Pocket<'a> {
    pub(super) receptor: &'a Receptor,
    pub(super) selection: PocketSelection,
    pub(super) mobile: Vec<MobileResidue>,
    pub(super) excluded: Vec<ExcludedResidue>,
}

impl<'a> Pocket<'a> {
    /// A residue enters the selection when any of its heavy atom centers lies
    /// inside the closed region. The cap takes the closest eligible residues
    /// by their nearest in-region heavy atom, with ties by residue key.
    pub fn select(
        receptor: &'a Receptor,
        selection: PocketSelection,
    ) -> Result<Self, RotamerError> {
        selection.validate()?;
        let metals: Vec<_> = receptor
            .atoms
            .iter()
            .filter(|atom| atom.element.category() == ElementCategory::Metal)
            .map(|atom| atom.position)
            .collect();
        let metal_sites = ReceptorCellList::new(&metals, METAL_CLEARANCE_ANGSTROM + 1e-8)
            .map_err(|_| RotamerError::InputLimit("metal site binning extent"))?;
        let mut in_region = Vec::new();
        for (&key, indices) in &receptor.residues {
            let distance = indices
                .iter()
                .filter(|&&i| receptor.atoms[i].element != Element::H)
                .filter_map(|&index| selection.distance_sq(receptor.coordinates[index]))
                .min_by(f64::total_cmp);
            if let Some(distance) = distance {
                in_region.push((distance, key, indices));
            }
        }
        in_region
            .sort_unstable_by(|(a, left, _), (b, right, _)| a.total_cmp(b).then(left.cmp(right)));
        let metal_near = |point: Vec3| {
            !metals.is_empty()
                && metal_sites
                    .neighbors(point)
                    .expect("bounded receptor coordinates")
                    .iter()
                    .any(|&i| {
                        (point - metals[i as usize]).norm_sq() <= METAL_CLEARANCE_ANGSTROM.powi(2)
                    })
        };
        let mut excluded = Vec::new();
        let mut mobile = Vec::new();
        for (_, key, indices) in in_region {
            let reason = match chart(receptor, key, indices, &metal_near) {
                Ok(chart) if mobile.len() < selection.max_mobile_residues => {
                    mobile.push(chart);
                    continue;
                }
                Ok(_) => Exclusion::MobileResidueCap,
                Err(reason) => reason,
            };
            excluded.push(excluded_residue(receptor, key, reason));
        }
        mobile.sort_unstable_by_key(|chart| chart.residue);
        excluded.sort_unstable_by_key(|row| row.residue);
        Ok(Self {
            receptor,
            selection,
            mobile,
            excluded,
        })
    }

    pub fn mobile_residues(&self) -> &[MobileResidue] {
        &self.mobile
    }

    pub fn excluded_residues(&self) -> &[ExcludedResidue] {
        &self.excluded
    }

    /// Apply absolute chi targets in mobile-residue order. Return positions in
    /// input atom order. Targets outside the principal interval are wrapped.
    pub fn coordinates_for(&self, targets: &[Vec<f64>]) -> Result<Vec<Vec3>, RotamerError> {
        if targets.len() != self.mobile.len() {
            return Err(RotamerError::InvalidInput(
                "one chi target row is required per mobile residue",
            ));
        }
        let mut coordinates = self.receptor.coordinates.clone();
        for (chart, angles) in self.mobile.iter().zip(targets) {
            chart.apply(self.receptor, angles, &mut coordinates)?;
        }
        Ok(self.receptor.in_input_order(&coordinates))
    }
}

pub(super) fn excluded_residue(
    receptor: &Receptor,
    key: ResidueKey,
    reason: Exclusion,
) -> ExcludedResidue {
    ExcludedResidue {
        residue: key,
        residue_name: receptor.atoms[receptor.residues[&key][0]]
            .residue_name
            .clone(),
        reason,
    }
}

type Edge = (&'static str, &'static str);
type Chi = [&'static str; 4];

pub(super) struct ResidueTemplate {
    edges: &'static [Edge],
    pub chis: &'static [Chi],
    pub terminal_planar: bool,
}

pub(super) const SUPPORTED_NAMES: &[&str] = &[
    "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "SER",
    "THR", "TRP", "TYR", "VAL",
];

pub(super) fn template(name: &str) -> Option<ResidueTemplate> {
    const CHI1: Chi = ["N", "CA", "CB", "CG"];
    const CHI2: Chi = ["CA", "CB", "CG", "CD"];
    let (edges, chis, terminal_planar): (&[Edge], &[Chi], _) = match name {
        "ARG" => (
            &[
                ("CB", "CG"),
                ("CG", "CD"),
                ("CD", "NE"),
                ("NE", "CZ"),
                ("CZ", "NH1"),
                ("CZ", "NH2"),
            ],
            &[
                CHI1,
                CHI2,
                ["CB", "CG", "CD", "NE"],
                ["CG", "CD", "NE", "CZ"],
            ],
            false,
        ),
        "ASN" => (
            &[("CB", "CG"), ("CG", "OD1"), ("CG", "ND2")],
            &[CHI1, ["CA", "CB", "CG", "OD1"]],
            true,
        ),
        "ASP" => (
            &[("CB", "CG"), ("CG", "OD1"), ("CG", "OD2")],
            &[CHI1, ["CA", "CB", "CG", "OD1"]],
            true,
        ),
        "CYS" => (&[("CB", "SG")], &[["N", "CA", "CB", "SG"]], false),
        "GLN" => (
            &[("CB", "CG"), ("CG", "CD"), ("CD", "OE1"), ("CD", "NE2")],
            &[CHI1, CHI2, ["CB", "CG", "CD", "OE1"]],
            true,
        ),
        "GLU" => (
            &[("CB", "CG"), ("CG", "CD"), ("CD", "OE1"), ("CD", "OE2")],
            &[CHI1, CHI2, ["CB", "CG", "CD", "OE1"]],
            true,
        ),
        "HIS" => (
            &[
                ("CB", "CG"),
                ("CG", "ND1"),
                ("CG", "CD2"),
                ("ND1", "CE1"),
                ("CD2", "NE2"),
                ("CE1", "NE2"),
            ],
            &[CHI1, ["CA", "CB", "CG", "ND1"]],
            true,
        ),
        "ILE" => (
            &[("CB", "CG1"), ("CB", "CG2"), ("CG1", "CD1")],
            &[["N", "CA", "CB", "CG1"], ["CA", "CB", "CG1", "CD1"]],
            false,
        ),
        "LEU" => (
            &[("CB", "CG"), ("CG", "CD1"), ("CG", "CD2")],
            &[CHI1, ["CA", "CB", "CG", "CD1"]],
            false,
        ),
        "LYS" => (
            &[("CB", "CG"), ("CG", "CD"), ("CD", "CE"), ("CE", "NZ")],
            &[
                CHI1,
                CHI2,
                ["CB", "CG", "CD", "CE"],
                ["CG", "CD", "CE", "NZ"],
            ],
            false,
        ),
        "MET" => (
            &[("CB", "CG"), ("CG", "SD"), ("SD", "CE")],
            &[CHI1, ["CA", "CB", "CG", "SD"], ["CB", "CG", "SD", "CE"]],
            false,
        ),
        "PHE" => (
            &[
                ("CB", "CG"),
                ("CG", "CD1"),
                ("CG", "CD2"),
                ("CD1", "CE1"),
                ("CD2", "CE2"),
                ("CE1", "CZ"),
                ("CE2", "CZ"),
            ],
            &[CHI1, ["CA", "CB", "CG", "CD1"]],
            true,
        ),
        "SER" => (&[("CB", "OG")], &[["N", "CA", "CB", "OG"]], false),
        "THR" => (
            &[("CB", "OG1"), ("CB", "CG2")],
            &[["N", "CA", "CB", "OG1"]],
            false,
        ),
        "TRP" => (
            &[
                ("CB", "CG"),
                ("CG", "CD1"),
                ("CG", "CD2"),
                ("CD1", "NE1"),
                ("NE1", "CE2"),
                ("CD2", "CE2"),
                ("CD2", "CE3"),
                ("CE2", "CZ2"),
                ("CE3", "CZ3"),
                ("CZ2", "CH2"),
                ("CZ3", "CH2"),
            ],
            &[CHI1, ["CA", "CB", "CG", "CD1"]],
            true,
        ),
        "TYR" => (
            &[
                ("CB", "CG"),
                ("CG", "CD1"),
                ("CG", "CD2"),
                ("CD1", "CE1"),
                ("CD2", "CE2"),
                ("CE1", "CZ"),
                ("CE2", "CZ"),
                ("CZ", "OH"),
            ],
            &[CHI1, ["CA", "CB", "CG", "CD1"]],
            true,
        ),
        "VAL" => (
            &[("CB", "CG1"), ("CB", "CG2")],
            &[["N", "CA", "CB", "CG1"]],
            false,
        ),
        _ => return None,
    };
    Some(ResidueTemplate {
        edges,
        chis,
        terminal_planar,
    })
}

fn chart(
    receptor: &Receptor,
    key: ResidueKey,
    indices: &[usize],
    metal_near: &impl Fn(Vec3) -> bool,
) -> Result<MobileResidue, Exclusion> {
    let residue = &receptor.atoms[indices[0]];
    match residue.residue_name.as_str() {
        "GLY" => return Err(Exclusion::Glycine),
        "ALA" => return Err(Exclusion::Alanine),
        "PRO" => return Err(Exclusion::CyclicProline),
        "CYX" => return Err(Exclusion::Disulfide),
        _ => {}
    }
    let template = template(&residue.residue_name).ok_or(Exclusion::UnsupportedResidue)?;
    if residue.kind != AtomRecordKind::Atom {
        return Err(Exclusion::UnsupportedResidue);
    }

    let peptide = peptide_neighbors(receptor, key, indices)?;
    let find = |name: &str| named_atom(receptor, indices, name);
    let expected = BACKBONE_EDGES
        .iter()
        .chain(&[("CA", "CB")])
        .chain(template.edges);
    let mut expected_edges = BTreeSet::new();
    let mut heavy = BTreeSet::new();
    for &(a, b) in expected {
        let first = find(a).ok_or(Exclusion::MissingHeavyAtoms)?;
        let second = find(b).ok_or(Exclusion::MissingHeavyAtoms)?;
        expected_edges.insert(ordered(first, second));
        heavy.extend([first, second]);
    }
    if let Some(oxt) = find("OXT") {
        expected_edges.insert(ordered(find("C").expect("validated backbone"), oxt));
        heavy.insert(oxt);
    }
    let actual_heavy: BTreeSet<_> = indices
        .iter()
        .copied()
        .filter(|&i| receptor.atoms[i].element != Element::H)
        .collect();
    if heavy != actual_heavy {
        return Err(Exclusion::InvalidSideChainGraph);
    }
    let actual_edges: BTreeSet<_> = heavy
        .iter()
        .flat_map(|&a| {
            let heavy = &heavy;
            receptor.neighbors[a].iter().filter_map(move |edge| {
                (a < edge.index && heavy.contains(&edge.index)).then_some((a, edge.index))
            })
        })
        .collect();
    if actual_edges != expected_edges {
        return Err(Exclusion::InvalidSideChainGraph);
    }
    if heavy.iter().any(|&i| {
        let atom = &receptor.atoms[i];
        atom.element.symbol().as_bytes() != &atom.name.as_bytes()[..1]
    }) {
        return Err(Exclusion::InvalidSideChainGraph);
    }
    if heavy.iter().any(|&i| metal_near(receptor.coordinates[i])) {
        return Err(Exclusion::CovalentOrMetalContext);
    }
    let [Some(previous_c), Some(next_n)] = peptide else {
        return Err(Exclusion::UnknownBackboneAngles);
    };
    let [Some(n), Some(ca), Some(c), Some(_)] = BACKBONE.map(find) else {
        return Err(Exclusion::MissingHeavyAtoms);
    };
    let phi = dihedral([previous_c, n, ca, c], &receptor.coordinates)
        .ok_or(Exclusion::UnknownBackboneAngles)?;
    let psi = dihedral([n, ca, c, next_n], &receptor.coordinates)
        .ok_or(Exclusion::UnknownBackboneAngles)?;
    let cb = find("CB").expect("validated beta carbon");
    if volume(
        receptor.coordinates[ca],
        [n, c, cb].map(|i| receptor.coordinates[i]),
    )
    .abs()
        <= MIN_GEOMETRY
    {
        return Err(Exclusion::DegenerateChi);
    }
    if let Some(branch) = match residue.residue_name.as_str() {
        "ILE" => Some(["CG1", "CG2"]),
        "THR" => Some(["OG1", "CG2"]),
        _ => None,
    } {
        let [Some(a), Some(b)] = branch.map(find) else {
            return Err(Exclusion::MissingHeavyAtoms);
        };
        if volume(
            receptor.coordinates[cb],
            [ca, a, b].map(|i| receptor.coordinates[i]),
        )
        .abs()
            <= MIN_GEOMETRY
        {
            return Err(Exclusion::DegenerateChi);
        }
    }

    let mut axes = Vec::new();
    let mut reference_chi = Vec::new();
    let mut all_moving = BTreeSet::new();
    for &names in template.chis {
        let [Some(a), Some(b), Some(c), Some(d)] = names.map(find) else {
            return Err(Exclusion::MissingHeavyAtoms);
        };
        let dihedral_atoms = [a, b, c, d];
        let moving = moving_subtree(receptor, key, b, c, d)?;
        reference_chi
            .push(dihedral(dihedral_atoms, &receptor.coordinates).ok_or(Exclusion::DegenerateChi)?);
        all_moving.extend(moving.iter().copied());
        axes.push(ChiAxis {
            dihedral_atoms: dihedral_atoms.map(|i| receptor.atoms[i].id),
            moving_atoms: moving.iter().map(|&i| receptor.atoms[i].id).collect(),
            dihedral: dihedral_atoms,
            moving,
        });
    }
    let geometry_centers = all_moving
        .iter()
        .flat_map(|&i| {
            std::iter::once(i).chain(receptor.neighbors[i].iter().map(|edge| edge.index))
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    Ok(MobileResidue {
        residue: key,
        residue_name: residue.residue_name.clone(),
        backbone: BackboneAngles { phi, psi },
        reference_chi,
        axes,
        moving: all_moving.into_iter().collect(),
        geometry_centers,
    })
}

fn named_atom(receptor: &Receptor, indices: &[usize], name: &str) -> Option<usize> {
    indices
        .iter()
        .copied()
        .find(|&i| receptor.atoms[i].name == name)
}

fn ordered(first: usize, second: usize) -> (usize, usize) {
    (first.min(second), first.max(second))
}

fn peptide_neighbors(
    receptor: &Receptor,
    key: ResidueKey,
    indices: &[usize],
) -> Result<[Option<usize>; 2], Exclusion> {
    let mut neighbors = [None, None];
    for &first in indices {
        let a = &receptor.atoms[first];
        for &edge in &receptor.neighbors[first] {
            let second = edge.index;
            let b = &receptor.atoms[second];
            if b.residue == key {
                continue;
            }
            if a.element == Element::S && b.element == Element::S {
                return Err(Exclusion::Disulfide);
            }
            let direction = match (a.name.as_str(), a.element, b.name.as_str(), b.element) {
                ("N", Element::N, "C", Element::C) if b.residue < key => 0,
                ("C", Element::C, "N", Element::N) if b.residue > key => 1,
                _ => return Err(Exclusion::CovalentOrMetalContext),
            };
            if b.residue.chain != key.chain
                || b.kind != AtomRecordKind::Atom
                || !edge.single
                || neighbors[direction].replace(second).is_some()
            {
                return Err(Exclusion::CovalentOrMetalContext);
            }
        }
    }
    Ok(neighbors)
}

fn moving_subtree(
    receptor: &Receptor,
    key: ResidueKey,
    b: usize,
    c: usize,
    d: usize,
) -> Result<Vec<usize>, Exclusion> {
    if !receptor.neighbors[b]
        .iter()
        .any(|edge| edge.index == c && edge.single)
    {
        return Err(Exclusion::InvalidSideChainGraph);
    }
    let mut visited = BTreeSet::from([c]);
    let mut stack = vec![c];
    while let Some(i) = stack.pop() {
        for edge in &receptor.neighbors[i] {
            let next = edge.index;
            if i == c && next == b {
                continue;
            }
            let atom = &receptor.atoms[next];
            if next == b
                || atom.residue != key
                || BACKBONE.contains(&atom.name.as_str())
                || atom.name == "OXT"
            {
                return Err(Exclusion::InvalidSideChainGraph);
            }
            if visited.insert(next) {
                stack.push(next);
            }
        }
    }
    visited.remove(&c);
    if !visited.contains(&d) {
        return Err(Exclusion::InvalidSideChainGraph);
    }
    Ok(visited.into_iter().collect())
}

fn dihedral(atoms: [usize; 4], coordinates: &[Vec3]) -> Option<f64> {
    let [a, b, c, d] = atoms.map(|i| coordinates[i]);
    let axis = (c - b).try_normalize(MIN_GEOMETRY).ok()?;
    let ab = a - b;
    let dc = d - c;
    let first = ab - axis * ab.dot(axis);
    let last = dc - axis * dc.dot(axis);
    if first.norm() <= MIN_GEOMETRY || last.norm() <= MIN_GEOMETRY {
        return None;
    }
    Some(wrap(axis.cross(first).dot(last).atan2(first.dot(last))))
}

impl MobileResidue {
    pub(super) fn varies_distance(&self, a: usize, b: usize) -> bool {
        self.axes.iter().any(|axis| {
            let on_axis = |i| i == axis.dihedral[1] || i == axis.dihedral[2];
            let moves = |i| axis.moving.binary_search(&i).is_ok();
            !on_axis(a) && !on_axis(b) && moves(a) != moves(b)
        })
    }

    pub(super) fn apply(
        &self,
        receptor: &Receptor,
        targets: &[f64],
        coordinates: &mut [Vec3],
    ) -> Result<(), RotamerError> {
        if targets.len() != self.axes.len() || targets.iter().any(|x| !x.is_finite()) {
            return Err(RotamerError::InvalidInput(
                "invalid chi target count or value",
            ));
        }
        for (axis, &target) in self.axes.iter().zip(targets) {
            let current =
                dihedral(axis.dihedral, coordinates).ok_or(RotamerError::InvalidGeometry)?;
            let delta = wrap(wrap(target) - current);
            if delta.abs() <= 1e-14 {
                continue;
            }
            let [_, b, c, _] = axis.dihedral.map(|i| coordinates[i]);
            let unit = (c - b)
                .try_normalize(MIN_GEOMETRY)
                .map_err(|_| RotamerError::InvalidGeometry)?;
            let rotation = UnitQuaternion::from_rotation_vector(unit * delta)
                .map_err(|_| RotamerError::InvalidGeometry)?;
            for &i in &axis.moving {
                coordinates[i] = b + rotation.rotate_vec(coordinates[i] - b);
            }
        }
        if self.moving.iter().any(|&i| !coordinates[i].is_finite())
            || self.axes.iter().zip(targets).any(|(axis, &target)| {
                dihedral(axis.dihedral, coordinates)
                    .is_none_or(|angle| wrap(angle - wrap(target)).abs() > GEOMETRY_TOLERANCE)
            })
            || !self
                .geometry_centers
                .iter()
                .all(|&i| local_geometry_matches(receptor, coordinates, i))
        {
            return Err(RotamerError::InvalidGeometry);
        }
        Ok(())
    }
}

fn volume(center: Vec3, [a, b, c]: [Vec3; 3]) -> f64 {
    (a - center).cross(b - center).dot(c - center)
}

fn local_geometry_matches(receptor: &Receptor, positions: &[Vec3], i: usize) -> bool {
    let reference = &receptor.coordinates;
    let neighbors = &receptor.neighbors[i];
    let same_distance = |a: usize, b: usize| {
        ((positions[a] - positions[b]).norm() - (reference[a] - reference[b]).norm()).abs()
            <= GEOMETRY_TOLERANCE
    };
    for (j, a) in neighbors.iter().enumerate() {
        if !same_distance(i, a.index) {
            return false;
        }
        for (k, b) in neighbors[..j].iter().enumerate() {
            // All three distances determine the bond angle at the center.
            if !same_distance(a.index, b.index) {
                return false;
            }
            for c in &neighbors[..k] {
                let ids = [a.index, b.index, c.index];
                let old = volume(reference[i], ids.map(|j| reference[j]));
                let new = volume(positions[i], ids.map(|j| positions[j]));
                if (new - old).abs() > GEOMETRY_TOLERANCE * old.abs().max(1.0)
                    || (old.abs() > MIN_GEOMETRY && old.signum() != new.signum())
                {
                    return false;
                }
            }
        }
    }
    true
}
