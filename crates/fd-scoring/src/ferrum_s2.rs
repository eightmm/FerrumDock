//! CPU FP64 reference for the optional, caller-parameterized J10–J12 terms.
//! Feature membership uses indices into the prepared heavy-atom arrays. The
//! producer validates chemical topology before constructing these features.
mod differential;
use self::differential::{add, cross, dot, norm, point, sub, unit, Scalar, Vector};
use crate::ferrum::FerrumAtom;
use crate::ferrum_interactions::{
    cone_gate, frame_backprop, q5, site_frame, HbondSite, InteractionFeatures,
};
use fd_core::{EvalError, Vec3};
use std::collections::BTreeSet;

pub const S2_PROFILE_ID: &str = "ferrum-s2-declared-v1";

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Well {
    pub preferred_angstrom: f64,
    pub half_width_angstrom: f64,
}

impl Well {
    fn valid(self) -> bool {
        self.half_width_angstrom > 0.
            && self.half_width_angstrom <= self.preferred_angstrom
            && (self.preferred_angstrom + self.half_width_angstrom).is_finite()
    }
    fn occupancy(self, distance: &Scalar) -> Scalar {
        let z = (distance.value - self.preferred_angstrom) / self.half_width_angstrom;
        let (value, slope) = rise(1. - z.abs());
        distance.map(value, -slope * z.signum() / self.half_width_angstrom)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Face {
    pub well: Well,
    pub offset_limit_angstrom: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Halogen {
    pub well: Well,
    pub depth_kcal_mol: f64,
    pub donor_half_width_deg: f64,
    pub acceptor_half_width_deg: f64,
}

/// Positive depths are in kcal/mol, matching the pre-existing S1 objective.
/// The three halogen rows are ordered Cl, Br, I. There are no defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct S2Parameters {
    pub parallel: Face,
    pub edge: Face,
    pub cation: Face,
    pub pi_depth_kcal_mol: f64,
    pub cation_depth_kcal_mol: f64,
    pub ring_full_double_area_angstrom2: f64,
    pub ring_plane_rms_limit_angstrom: f64,
    pub donor_full_length_angstrom: f64,
    pub halogens: [Halogen; 3],
}

impl S2Parameters {
    pub fn validate(self) -> Result<(), EvalError> {
        let positive = |v: f64| v.is_finite() && v > 0.;
        let angle = |v: f64| positive(v) && v <= 180. && 1. - v.to_radians().cos() >= f64::EPSILON;
        if ![self.parallel, self.edge, self.cation]
            .iter()
            .all(|f| f.well.valid() && positive(f.offset_limit_angstrom))
            || ![
                self.pi_depth_kcal_mol,
                self.cation_depth_kcal_mol,
                self.ring_full_double_area_angstrom2,
                self.ring_plane_rms_limit_angstrom,
                self.donor_full_length_angstrom,
            ]
            .into_iter()
            .all(positive)
            || !self.halogens.iter().all(|h| {
                h.well.valid()
                    && positive(h.depth_kcal_mol)
                    && angle(h.donor_half_width_deg)
                    && angle(h.acceptor_half_width_deg)
            })
        {
            return Err(EvalError::InvalidInput(
                "invalid S2 distance, depth, area or cone parameter",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct S2Side {
    pub s1: InteractionFeatures,
    /// Systems of edge-fused aromatic cycles, each cycle in bonded order.
    pub ring_systems: Vec<Vec<Vec<usize>>>,
    /// (covalently bound carbon parent, halogen).
    pub halogen_donors: Vec<(usize, usize)>,
}

fn edges(ring: &[usize]) -> BTreeSet<(usize, usize)> {
    ring.iter()
        .copied()
        .zip(ring.iter().copied().cycle().skip(1))
        .map(|(a, b)| (a.min(b), a.max(b)))
        .collect()
}

// FP64 sparse-reference admission limit. Counts atom contributions in every
// possible cross-side pair, without depending on the pose or cutoff. Saturating
// arithmetic rejects overflow by making the estimate exceed the finite cap.
const MAX_S2_WORK: usize = 1 << 20;
#[derive(Default)]
struct FeatureWork {
    frame: usize,
    ring: usize,
    cation: usize,
    donor: usize,
    acceptor: usize,
}
impl FeatureWork {
    fn count(side: &S2Side) -> Self {
        let mut w = Self::default();
        for system in &side.ring_systems {
            w.frame = w
                .frame
                .saturating_add(system.len().saturating_mul(system.len()));
            for cycle in system {
                w.ring = w.ring.saturating_add(cycle.len());
                w.frame = w
                    .frame
                    .saturating_add(cycle.len().saturating_mul(cycle.len()));
            }
        }
        for group in side.s1.charge_groups.iter().filter(|g| g.charge == 1) {
            w.cation = w.cation.saturating_add(group.members.len());
        }
        w.donor = side.halogen_donors.len().saturating_mul(2);
        for a in &side.s1.hbond.acceptors {
            w.acceptor = w
                .acceptor
                .saturating_add(a.neighbors.len().saturating_add(1));
        }
        w
    }
}
fn validate_work(receptor: &S2Side, ligand: &S2Side) -> Result<(), EvalError> {
    let r = FeatureWork::count(receptor);
    let l = FeatureWork::count(ligand);
    let cost = [
        r.frame,
        l.frame,
        r.ring.saturating_mul(l.ring),
        r.cation.saturating_mul(l.ring),
        l.cation.saturating_mul(r.ring),
        r.donor.saturating_mul(l.acceptor),
        l.donor.saturating_mul(r.acceptor),
    ]
    .into_iter()
    .fold(0usize, usize::saturating_add);
    if cost > MAX_S2_WORK {
        Err(EvalError::InvalidInput(
            "S2 reference feature work limit exceeded",
        ))
    } else {
        Ok(())
    }
}

impl S2Side {
    fn validate(&self, atoms: &[FerrumAtom]) -> Result<(), EvalError> {
        let invalid = |s| EvalError::InvalidInput(s);
        let mut used_edges = BTreeSet::new();
        let mut seen_cycles = BTreeSet::new();
        for system in &self.ring_systems {
            if system.is_empty() {
                return Err(invalid("empty S2 ring system"));
            }
            let mut cycles = Vec::new();
            for ring in system {
                if ring.len() < 3
                    || ring.iter().any(|&i| i >= atoms.len())
                    || ring.iter().collect::<BTreeSet<_>>().len() != ring.len()
                {
                    return Err(invalid("invalid S2 ring membership"));
                }
                let e = edges(ring);
                if !seen_cycles.insert(e.clone()) || !used_edges.is_disjoint(&e) {
                    return Err(invalid(
                        "duplicate aromatic cycle or split fused ring system",
                    ));
                }
                cycles.push(e);
            }
            let mut joined = cycles.remove(0);
            while !cycles.is_empty() {
                let index = cycles
                    .iter()
                    .position(|e| !joined.is_disjoint(e))
                    .ok_or(invalid("disconnected fused ring system"))?;
                joined.extend(cycles.swap_remove(index));
            }
            used_edges.extend(joined);
        }
        let mut seen = BTreeSet::new();
        for &(c, x) in &self.halogen_donors {
            if atoms.get(c).map(|a| a.atomic_number) != Some(6)
                || !matches!(atoms.get(x).map(|a| a.atomic_number), Some(17 | 35 | 53))
                || !seen.insert(x)
            {
                return Err(invalid(
                    "S2 halogen donor requires unique covalent C-Cl, C-Br or C-I",
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct S2Terms {
    pub pi_stacking: f64,
    pub cation_pi: f64,
    pub halogen_bond: f64,
}
impl S2Terms {
    pub fn total(self) -> f64 {
        self.pi_stacking + self.cation_pi + self.halogen_bond
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Frame {
    center: Vector,
    axis: Vector,
    quality: Scalar,
}
#[derive(Clone, Debug, PartialEq)]
struct Ring {
    frame: Frame,
    charged: bool,
    hydrophobic: bool,
}
#[derive(Clone, Debug, PartialEq)]
struct Cation {
    center: Vector,
    hydrophobic: bool,
}
#[derive(Clone, Debug, PartialEq)]
struct Geometry {
    rings: Vec<Vec<Ring>>,
    cations: Vec<Cation>,
    donors: Vec<(Frame, usize)>,
    acceptors: Vec<(Frame, f64)>,
}

// Evaluate the upper half from the complementary quintic so round-off cannot
// turn a nearly full occupancy into a value greater than one.
fn rise(x: f64) -> (f64, f64) {
    if x > 0.5 {
        let (value, slope) = q5(1. - x);
        (1. - value, slope)
    } else {
        q5(x)
    }
}

fn quality(length: &Scalar, full: f64) -> Scalar {
    let (v, d) = rise(length.value / full);
    length.map(v, d / full)
}

fn acceptor(coords: &[Vec3], site: &HbondSite, mobile: bool) -> Frame {
    let indices: Vec<_> = std::iter::once(site.atom)
        .chain(site.neighbors.iter().copied())
        .collect();
    let local: Vec<_> = indices.iter().map(|&i| coords[i]).collect();
    let local_site = HbondSite {
        atom: 0,
        neighbors: (1..indices.len()).collect(),
        target_cosine: site.target_cosine,
    };
    let f = site_frame(&local, &local_site);
    let component = |value, axis, q| {
        let mut out = Scalar::constant(value);
        if mobile {
            let mut gradients = vec![Vec3::ZERO; indices.len()];
            frame_backprop(0, &f, axis, q, &mut gradients);
            out.gradient.extend(indices.iter().copied().zip(gradients));
        }
        out
    };
    Frame {
        center: point(coords[site.atom], mobile.then_some(site.atom)),
        axis: [
            component(f.direction.x, Vec3::new(1., 0., 0.), 0.),
            component(f.direction.y, Vec3::new(0., 1., 0.), 0.),
            component(f.direction.z, Vec3::new(0., 0., 1.), 0.),
        ],
        quality: component(f.quality, Vec3::ZERO, 1.),
    }
}

fn ring_frame(cycle: &[usize], atom: &impl Fn(usize) -> Vector, p: S2Parameters) -> Frame {
    let n = cycle.len() as f64;
    let center = cycle
        .iter()
        .fold(point(Vec3::ZERO, None), |sum, &i| add(&sum, &atom(i)))
        .map(|s| s.scale(1. / n));
    let offsets: Vec<_> = cycle.iter().map(|&i| sub(&atom(i), &center)).collect();
    let area = offsets
        .iter()
        .zip(offsets.iter().cycle().skip(1))
        .fold(point(Vec3::ZERO, None), |sum, (a, b)| {
            add(&sum, &cross(a, b))
        });
    let length = norm(&area);
    let axis = unit(&area, &length);
    // Squared normalized RMS distance from the polygon's own mean plane.
    let mean_square = offsets
        .iter()
        .fold(Scalar::default(), |sum, offset| {
            let height = dot(offset, &axis).scale(1. / p.ring_plane_rms_limit_angstrom);
            sum.add(&height.mul(&height))
        })
        .scale(1. / n);
    let planarity = quality(&mean_square, 1.).complement();
    Frame {
        center,
        axis,
        quality: quality(&length, p.ring_full_double_area_angstrom2).mul(&planarity),
    }
}

impl Geometry {
    fn build(
        coords: &[Vec3],
        elements: &[u8],
        side: &S2Side,
        p: S2Parameters,
        mobile: bool,
    ) -> Self {
        let atom = |i: usize| point(coords[i], mobile.then_some(i));
        let hydros: BTreeSet<_> = side.s1.hydrophobes.iter().copied().collect();
        let charged: BTreeSet<_> = side
            .s1
            .charge_groups
            .iter()
            .flat_map(|g| g.members.iter().map(|m| m.0))
            .collect();
        let rings = side
            .ring_systems
            .iter()
            .map(|system| {
                system
                    .iter()
                    .map(|cycle| Ring {
                        frame: ring_frame(cycle, &atom, p),
                        charged: cycle.iter().any(|i| charged.contains(i)),
                        hydrophobic: cycle.iter().any(|i| hydros.contains(i)),
                    })
                    .collect()
            })
            .collect();
        let cations = side
            .s1
            .charge_groups
            .iter()
            .filter(|g| g.charge == 1)
            .map(|g| {
                let mut center = point(Vec3::ZERO, None);
                for &(i, w) in &g.members {
                    center = add(&center, &atom(i).map(|s| s.scale(w)));
                }
                Cation {
                    center,
                    hydrophobic: g.members.iter().any(|m| hydros.contains(&m.0)),
                }
            })
            .collect();
        let donors = side
            .halogen_donors
            .iter()
            .map(|&(c, x)| {
                let axis = sub(&atom(x), &atom(c));
                let length = norm(&axis);
                (
                    Frame {
                        center: atom(x),
                        axis: unit(&axis, &length),
                        quality: quality(&length, p.donor_full_length_angstrom),
                    },
                    match elements[x] {
                        17 => 0,
                        35 => 1,
                        _ => 2,
                    },
                )
            })
            .collect();
        let acceptors = side
            .s1
            .hbond
            .acceptors
            .iter()
            .map(|s| (acceptor(coords, s, mobile), s.target_cosine))
            .collect();
        Self {
            rings,
            cations,
            donors,
            acceptors,
        }
    }
}

fn face(delta: &Vector, normal: &Vector, limit: f64) -> Scalar {
    // |delta x n| is the lateral offset for a unit normal, sign invariant.
    let lateral = norm(&cross(delta, normal));
    quality(&lateral, limit).complement()
}

fn separation(a: &Vector, b: &Vector) -> f64 {
    (a[0].value - b[0].value)
        .hypot(a[1].value - b[1].value)
        .hypot(a[2].value - b[2].value)
}
fn outside(well: Well, d: f64) -> bool {
    d.is_finite() && (d - well.preferred_angstrom).abs() >= well.half_width_angstrom
}
fn pi_pair(a: &Frame, b: &Frame, p: S2Parameters) -> Scalar {
    let d = separation(&a.center, &b.center);
    if outside(p.parallel.well, d) && outside(p.edge.well, d) {
        return Scalar::default();
    }
    let delta = sub(&a.center, &b.center);
    let distance = norm(&delta);
    let alignment = dot(&a.axis, &b.axis);
    let parallel = if alignment.value.abs() >= 1. {
        Scalar::constant(1.)
    } else {
        alignment.mul(&alignment)
    };
    let pa = p
        .parallel
        .well
        .occupancy(&distance)
        .mul(&face(&delta, &a.axis, p.parallel.offset_limit_angstrom))
        .mul(&face(&delta, &b.axis, p.parallel.offset_limit_angstrom));
    let fa = face(&delta, &a.axis, p.edge.offset_limit_angstrom);
    let fb = face(&delta, &b.axis, p.edge.offset_limit_angstrom);
    let edge = fa
        .mul(&fb.complement())
        .add(&fb.mul(&fa.complement()))
        .mul(&p.edge.well.occupancy(&distance));
    parallel
        .mul(&pa)
        .add(&parallel.complement().mul(&edge))
        .mul(&a.quality)
        .mul(&b.quality)
}

fn cation_pi(cations: &[Cation], systems: &[Vec<Ring>], p: S2Parameters) -> Scalar {
    let mut sum = Scalar::default();
    for c in cations {
        for system in systems {
            let mut occ = Scalar::default();
            for r in system {
                if r.charged || (r.hydrophobic && c.hydrophobic) {
                    continue;
                }
                if outside(p.cation.well, separation(&c.center, &r.frame.center)) {
                    continue;
                }
                let delta = sub(&c.center, &r.frame.center);
                let q = p
                    .cation
                    .well
                    .occupancy(&norm(&delta))
                    .mul(&face(&delta, &r.frame.axis, p.cation.offset_limit_angstrom))
                    .mul(&r.frame.quality);
                occ = occ.union(&q);
            }
            sum = sum.add(&occ);
        }
    }
    sum.scale(-p.cation_depth_kcal_mol)
}

fn halogen_bonds(donors: &[(Frame, usize)], acceptors: &[(Frame, f64)], p: S2Parameters) -> Scalar {
    let mut sum = Scalar::default();
    for (x, index) in donors {
        let h = p.halogens[*index];
        for (a, target) in acceptors {
            if outside(h.well, separation(&a.center, &x.center)) {
                continue;
            }
            let delta = sub(&a.center, &x.center);
            let distance = norm(&delta);
            let radial = h.well.occupancy(&distance);
            if radial.value == 0. {
                continue;
            }
            let dir = unit(&delta, &distance);
            let gate = |c: Scalar, t, w| {
                let (v, d) = cone_gate(c.value, t, w);
                c.map(v, d)
            };
            let gx = gate(dot(&dir, &x.axis), 1., h.donor_half_width_deg);
            let ga = gate(
                dot(&dir, &a.axis).scale(-1.),
                *target,
                h.acceptor_half_width_deg,
            );
            sum = sum.add(
                &radial
                    .mul(&gx)
                    .mul(&ga)
                    .mul(&x.quality)
                    .mul(&a.quality)
                    .scale(-h.depth_kcal_mol),
            );
        }
    }
    sum
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PreparedS2 {
    receptor: Geometry,
    ligand: S2Side,
    elements: Vec<u8>,
    parameters: S2Parameters,
}
impl PreparedS2 {
    pub(crate) fn new(
        receptor: &[FerrumAtom],
        ligand: &[FerrumAtom],
        rec: &S2Side,
        lig: &S2Side,
        p: S2Parameters,
    ) -> Result<Self, EvalError> {
        p.validate()?;
        validate_work(rec, lig)?;
        rec.validate(receptor)?;
        lig.validate(ligand)?;
        let coords: Vec<_> = receptor.iter().map(|a| a.position).collect();
        let elements: Vec<_> = receptor.iter().map(|a| a.atomic_number).collect();
        Ok(Self {
            receptor: Geometry::build(&coords, &elements, rec, p, false),
            ligand: lig.clone(),
            elements: ligand.iter().map(|a| a.atomic_number).collect(),
            parameters: p,
        })
    }

    pub(crate) fn accumulate(
        &self,
        coords: &[Vec3],
        gradient: &mut [Vec3],
    ) -> Result<S2Terms, EvalError> {
        let p = self.parameters;
        let r = &self.receptor;
        let l = Geometry::build(coords, &self.elements, &self.ligand, p, true);
        let mut pi = Scalar::default();
        for rs in &r.rings {
            for ls in &l.rings {
                let mut occ = Scalar::default();
                for a in rs {
                    for b in ls {
                        occ = occ.union(&pi_pair(&a.frame, &b.frame, p));
                    }
                }
                pi = pi.add(&occ);
            }
        }
        let pi = pi.scale(-p.pi_depth_kcal_mol);
        let cat = cation_pi(&r.cations, &l.rings, p).add(&cation_pi(&l.cations, &r.rings, p));
        let hal = halogen_bonds(&r.donors, &l.acceptors, p).add(&halogen_bonds(
            &l.donors,
            &r.acceptors,
            p,
        ));
        for t in [&pi, &cat, &hal] {
            if !t.value.is_finite() || t.gradient.values().any(|d| !d.is_finite()) {
                return Err(EvalError::NonFinite("S2 term or gradient"));
            }
            for (&i, &d) in &t.gradient {
                gradient[i] = gradient[i] + d;
            }
        }
        Ok(S2Terms {
            pi_stacking: pi.value,
            cation_pi: cat.value,
            halogen_bond: hal.value,
        })
    }
}

#[cfg(test)]
mod tests;
