//! Trilinear rigid-receptor grid for the 19 XS probe types.
//!
//! The interpolated objective is `G(clamp(x)) + E_box(x)`, where `clamp`
//! projects onto the [`SearchBox`] (not onto the possibly larger lattice
//! extent, which overshoots the box when `size / spacing` is not an integer).
//! Energy and derivative come from the same eight corners. Consequently, on an
//! axis outside the box the interpolated part has no derivative and only the box
//! penalty contributes. At an interior cell face the upper cell owns the point,
//! so the derivative there is one-sided; on a box face the in-box derivative is
//! returned.
//!
//! Node values apply the scorer's hard cutoff, so interpolated values differ
//! from direct scoring by a resolution-dependent error.

use crate::grid_binning::{conservative_cutoff, ReceptorCellList};
use crate::molecular::SiteEnergy;
use crate::profiles::profile_for;
use crate::{
    MolecularSystem, ScoringProfileId, SearchBox, VinaPairScorer, VinaWeights, XsSiteTemplate,
    XS_TYPE_COUNT,
};
use fd_core::{EvalError, Vec3};

/// Everything that determines grid contents and boundary behavior.
///
/// Equality compares floating-point fields by bit pattern, with `-0.0` equal to
/// `0.0`. Keys are built from validated finite values.
#[derive(Clone, Debug)]
pub struct GridCacheKey {
    /// SHA-256 of the receptor PDBQT bytes, supplied by the importer.
    pub receptor_sha256: String,
    /// Fingerprint of the typed receptor sites. The PDBQT hash alone does not
    /// cover the separately declared bond graph that determines XS types.
    /// FNV-1a: it detects accidental differences, not adversarial collisions.
    pub receptor_site_fingerprint: u64,
    pub typing_policy: String,
    pub scorer_name: String,
    /// Selects the term shapes, cutoff and probe radii of every node value.
    pub scoring_profile: ScoringProfileId,
    pub weights: VinaWeights,
    pub cutoff_angstrom: f64,
    pub box_center: Vec3,
    pub box_size: Vec3,
    /// Does not change node values, but changes the boundary behavior that the
    /// grid evaluates.
    pub box_penalty_stiffness: f64,
    pub spacing_angstrom: f64,
    pub precision: &'static str,
}

impl GridCacheKey {
    fn float_bits(&self) -> [u64; 14] {
        let w = self.weights;
        let (c, s) = (self.box_center, self.box_size);
        [
            w.gauss1,
            w.gauss2,
            w.repulsion,
            w.hydrophobic,
            w.hydrogen_bond,
            self.cutoff_angstrom,
            c.x,
            c.y,
            c.z,
            s.x,
            s.y,
            s.z,
            self.box_penalty_stiffness,
            self.spacing_angstrom,
        ]
        .map(canonical_bits)
    }
}

impl PartialEq for GridCacheKey {
    fn eq(&self, other: &Self) -> bool {
        self.receptor_sha256 == other.receptor_sha256
            && self.receptor_site_fingerprint == other.receptor_site_fingerprint
            && self.typing_policy == other.typing_policy
            && self.scorer_name == other.scorer_name
            && self.scoring_profile == other.scoring_profile
            && self.precision == other.precision
            && self.float_bits() == other.float_bits()
    }
}

impl Eq for GridCacheKey {}

fn canonical_bits(value: f64) -> u64 {
    (value + 0.0).to_bits()
}

fn fingerprint(sites: &[(Vec3, XsSiteTemplate)]) -> u64 {
    sites
        .iter()
        .flat_map(|(position, site)| {
            [
                canonical_bits(position.x),
                canonical_bits(position.y),
                canonical_bits(position.z),
                u64::from(site.xs_type_id),
            ]
        })
        .flat_map(u64::to_le_bytes)
        .fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

#[derive(Clone, Debug)]
pub struct ReceptorGrid {
    key: GridCacheKey,
    scoring_profile: ScoringProfileId,
    search_box: SearchBox,
    origin: Vec3,
    nodes: [usize; 3],
    /// `[type][k][j][i]`, x fastest.
    values: Vec<f64>,
}

impl ReceptorGrid {
    /// Upper bound on stored `f64` values (512 MiB), over all probe types.
    pub const MAX_VALUES: usize = 1 << 26;

    /// Precompute all probe types for the receptor, scorer and box of `system`
    /// under the system's own scoring profile (`Vina` for every system that
    /// does not select another).
    pub fn build(
        system: &MolecularSystem,
        receptor_sha256: &str,
        typing_policy: &str,
        spacing_angstrom: f64,
    ) -> Result<Self, EvalError> {
        Self::build_with_profile(
            system,
            receptor_sha256,
            typing_policy,
            spacing_angstrom,
            system.scoring_profile(),
        )
    }

    /// [`Self::build`] with an explicit profile, which must be the profile of
    /// `system`: its receptor templates already carry that profile's radii.
    pub fn build_with_profile(
        system: &MolecularSystem,
        receptor_sha256: &str,
        typing_policy: &str,
        spacing_angstrom: f64,
        scoring_profile: ScoringProfileId,
    ) -> Result<Self, EvalError> {
        system.validate()?;
        if scoring_profile != system.scoring_profile() {
            return Err(EvalError::InvalidInput(
                "grid and molecular system scoring profiles differ",
            ));
        }
        let profile = profile_for(scoring_profile);
        let key = Self::cache_key(system, receptor_sha256, typing_policy, spacing_angstrom)?;
        let nodes = node_counts(&system.search_box, spacing_angstrom)?;
        let node_count = nodes[0] * nodes[1] * nodes[2];
        let origin = system.search_box.min_corner();
        let mut probes = Vec::with_capacity(XS_TYPE_COUNT);
        for type_id in 0..XS_TYPE_COUNT as u8 {
            probes.push(
                XsSiteTemplate::from_type_id_with_profile(0, type_id, scoring_profile)?
                    .site_at(Vec3::ZERO),
            );
        }
        let mut values = vec![0.0; XS_TYPE_COUNT * node_count];
        let positions: Vec<Vec3> = system.receptor_sites.iter().map(|(p, _)| *p).collect();
        let cells =
            match ReceptorCellList::new(&positions, conservative_cutoff(profile.cutoff_angstrom()))
            {
                Ok(list) => Some(list),
                Err(EvalError::NonFinite("binning extent/cutoff ratio too large")) => None,
                Err(err) => return Err(err),
            };
        let mut near = Vec::new();
        let mut node = 0;
        for k in 0..nodes[2] {
            for j in 0..nodes[1] {
                for i in 0..nodes[0] {
                    let point = origin + Vec3::new(i as f64, j as f64, k as f64) * spacing_angstrom;
                    if let Some(cells) = &cells {
                        cells.neighbors_into(point, &mut near)?;
                    } else {
                        near.clear();
                        near.extend(0..positions.len() as u32);
                    }
                    for &index in &near {
                        let (position, receptor) = &system.receptor_sites[index as usize];
                        let r = (point - *position).norm();
                        if r >= profile.cutoff_angstrom() {
                            continue;
                        }
                        let right = receptor.site_at(*position);
                        for (type_id, probe) in probes.iter().enumerate() {
                            values[type_id * node_count + node] +=
                                system.scorer.evaluate_profile_energy_at_distance(
                                    scoring_profile,
                                    r,
                                    probe,
                                    &right,
                                )?;
                        }
                    }
                    node += 1;
                }
            }
        }
        if !values.iter().all(|v| v.is_finite()) {
            return Err(EvalError::NonFinite("grid values"));
        }
        Ok(Self {
            key,
            scoring_profile,
            search_box: system.search_box,
            origin,
            nodes,
            values,
        })
    }

    /// The identity [`Self::build`] would give, without computing any node.
    pub fn cache_key(
        system: &MolecularSystem,
        receptor_sha256: &str,
        typing_policy: &str,
        spacing_angstrom: f64,
    ) -> Result<GridCacheKey, EvalError> {
        system.search_box.validate()?;
        system.scorer.validate_weights()?;
        if !spacing_angstrom.is_finite() || spacing_angstrom <= 0.0 {
            return Err(EvalError::InvalidInput(
                "grid spacing must be finite and positive",
            ));
        }
        if receptor_sha256.is_empty() || typing_policy.is_empty() {
            return Err(EvalError::InvalidInput(
                "grid identity needs a receptor hash and typing policy",
            ));
        }
        Ok(GridCacheKey {
            receptor_sha256: receptor_sha256.to_owned(),
            receptor_site_fingerprint: fingerprint(&system.receptor_sites),
            typing_policy: typing_policy.to_owned(),
            scorer_name: VinaPairScorer::METADATA.name.to_owned(),
            scoring_profile: system.scoring_profile(),
            weights: system.scorer.weights,
            cutoff_angstrom: profile_for(system.scoring_profile()).cutoff_angstrom(),
            box_center: system.search_box.center,
            box_size: system.search_box.size,
            box_penalty_stiffness: system.search_box.penalty_stiffness,
            spacing_angstrom,
            precision: "f64",
        })
    }

    pub fn scoring_profile(&self) -> ScoringProfileId {
        self.scoring_profile
    }

    pub fn key(&self) -> &GridCacheKey {
        &self.key
    }

    /// Lattice node counts along x, y and z.
    pub fn node_counts(&self) -> [usize; 3] {
        self.nodes
    }

    /// Reject use with another receptor, scorer or box. The receptor hash and
    /// typing policy strings are cache identity only; the typed sites
    /// themselves are compared here by fingerprint.
    pub(crate) fn check_matches(&self, system: &MolecularSystem) -> Result<(), EvalError> {
        if self.key.scoring_profile != system.scoring_profile() {
            return Err(EvalError::InvalidInput(
                "grid and molecular system scoring profiles differ",
            ));
        }
        if self.search_box != system.search_box {
            return Err(EvalError::InvalidInput(
                "grid was built for a different search box",
            ));
        }
        if self.key.weights != system.scorer.weights {
            return Err(EvalError::InvalidInput(
                "grid was built with different scorer weights",
            ));
        }
        if self.key.receptor_site_fingerprint != fingerprint(&system.receptor_sites) {
            return Err(EvalError::InvalidInput(
                "grid was built for a different receptor",
            ));
        }
        Ok(())
    }

    /// Interpolated energy plus box penalty for one probe, with its derivative.
    pub fn evaluate_point(&self, xs_type_id: u8, pos: Vec3) -> Result<(f64, Vec3), EvalError> {
        let value = self.sample(xs_type_id, pos)?;
        Ok((value.intermolecular + value.box_penalty, value.gradient))
    }

    pub(crate) fn sample(&self, xs_type_id: u8, pos: Vec3) -> Result<SiteEnergy, EvalError> {
        if usize::from(xs_type_id) >= XS_TYPE_COUNT {
            return Err(EvalError::InvalidInput("unknown XS type ID"));
        }
        if !pos.is_finite() {
            return Err(EvalError::NonFinite("grid query position"));
        }
        let h = self.key.spacing_angstrom;
        let clamped = self.search_box.clamp(pos);
        let local = [
            (clamped.x - self.origin.x) / h,
            (clamped.y - self.origin.y) / h,
            (clamped.z - self.origin.z) / h,
        ];
        let mut cell = [0_usize; 3];
        let mut basis = [[0.0; 2]; 3];
        for axis in 0..3 {
            let last_cell = (self.nodes[axis] - 2) as f64;
            let index = local[axis].floor().clamp(0.0, last_cell);
            let fraction = (local[axis] - index).clamp(0.0, 1.0);
            cell[axis] = index as usize;
            basis[axis] = [1.0 - fraction, fraction];
        }
        let [nx, ny, nz] = self.nodes;
        let base = usize::from(xs_type_id) * nx * ny * nz;
        // d b_0 / dt = -1 and d b_1 / dt = 1.
        let slope = [-1.0, 1.0];
        let mut energy = 0.0;
        let mut derivative = [0.0; 3];
        for c in 0..2 {
            for b in 0..2 {
                for a in 0..2 {
                    let corner =
                        self.values[base + cell[0] + a + nx * (cell[1] + b + ny * (cell[2] + c))];
                    let (u, v, w) = (basis[0][a], basis[1][b], basis[2][c]);
                    energy += u * v * w * corner;
                    derivative[0] += slope[a] * v * w * corner;
                    derivative[1] += u * slope[b] * w * corner;
                    derivative[2] += u * v * slope[c] * corner;
                }
            }
        }
        let (box_penalty, box_gradient) = self.search_box.penalty(pos);
        // Clamped-axis chain rule: d clamp(x) / dx is zero outside the box.
        let axis_gradient = |interpolated: f64, boundary: f64, raw: f64, held: f64| {
            if raw != held {
                boundary
            } else {
                interpolated / h
            }
        };
        let gradient = Vec3::new(
            axis_gradient(derivative[0], box_gradient.x, pos.x, clamped.x),
            axis_gradient(derivative[1], box_gradient.y, pos.y, clamped.y),
            axis_gradient(derivative[2], box_gradient.z, pos.z, clamped.z),
        );
        if !energy.is_finite() || !box_penalty.is_finite() || !gradient.is_finite() {
            return Err(EvalError::NonFinite("grid energy or gradient"));
        }
        Ok(SiteEnergy {
            intermolecular: energy,
            box_penalty,
            gradient,
        })
    }
}

/// `max(ceil(size / spacing), 1) + 1` nodes per axis, with a memory bound.
fn node_counts(search_box: &SearchBox, spacing: f64) -> Result<[usize; 3], EvalError> {
    let too_large = EvalError::InvalidInput(
        "grid exceeds the value limit; increase spacing or reduce the search box",
    );
    let mut nodes = [0; 3];
    let size = [search_box.size.x, search_box.size.y, search_box.size.z];
    for (count, extent) in nodes.iter_mut().zip(size) {
        let cells = (extent / spacing).ceil().max(1.0);
        if cells >= ReceptorGrid::MAX_VALUES as f64 {
            return Err(too_large);
        }
        *count = cells as usize + 1;
    }
    let total = nodes
        .iter()
        .try_fold(XS_TYPE_COUNT, |total, &count| total.checked_mul(count));
    match total {
        Some(total) if total <= ReceptorGrid::MAX_VALUES => Ok(nodes),
        _ => Err(too_large),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fd_core::{MolecularKinematics, Pose};

    /// Size is deliberately not a multiple of the spacings used below.
    fn system() -> MolecularSystem {
        let site = |index, type_id| XsSiteTemplate::from_type_id(index, type_id).unwrap();
        MolecularSystem {
            receptor_sites: vec![
                // Coincides with the minimum-corner lattice node.
                (Vec3::new(-2.0, -2.5, -1.5), site(0, 0)),
                (Vec3::new(3.7, 0.4, 0.9), site(1, 9)),
                (Vec3::new(0.3, 4.1, -0.6), site(2, 4)),
            ],
            ligand_sites: vec![site(0, 3)],
            intra_pairs: vec![],
            kinematics: MolecularKinematics::new(vec![Vec3::ZERO], Vec3::ZERO, vec![]).unwrap(),
            scorer: VinaPairScorer::default(),
            search_box: SearchBox::new(Vec3::ZERO, Vec3::new(4.0, 5.0, 3.0)).unwrap(),
        }
    }

    fn build(system: &MolecularSystem, spacing: f64) -> ReceptorGrid {
        ReceptorGrid::build(system, "hash", "policy", spacing).unwrap()
    }

    fn components(v: Vec3) -> [f64; 3] {
        [v.x, v.y, v.z]
    }

    fn finite_difference(grid: &ReceptorGrid, type_id: u8, x: Vec3) -> [f64; 3] {
        let h = 1e-6;
        [
            Vec3::new(h, 0.0, 0.0),
            Vec3::new(0.0, h, 0.0),
            Vec3::new(0.0, 0.0, h),
        ]
        .map(|step| {
            (grid.evaluate_point(type_id, x + step).unwrap().0
                - grid.evaluate_point(type_id, x - step).unwrap().0)
                / (2.0 * h)
        })
    }

    #[test]
    fn nodes_equal_direct_sums_including_a_coincident_receptor_atom() {
        let system = system();
        let grid = build(&system, 0.7);
        assert_eq!(grid.node_counts(), [7, 9, 6]);
        let origin = system.search_box.min_corner();
        for type_id in 0..XS_TYPE_COUNT as u8 {
            let probe = XsSiteTemplate::from_type_id(0, type_id).unwrap();
            // In-box nodes only; the last node of each axis overshoots the box.
            for (i, j, k) in [(0, 0, 0), (1, 2, 3), (5, 7, 4), (3, 0, 4)] {
                let x = origin + Vec3::new(i as f64, j as f64, k as f64) * 0.7;
                let direct: f64 = system
                    .receptor_sites
                    .iter()
                    .map(|(position, receptor)| {
                        system
                            .scorer
                            .evaluate_energy_at_distance(
                                (x - *position).norm(),
                                &probe.site_at(x),
                                &receptor.site_at(*position),
                            )
                            .unwrap()
                    })
                    .sum();
                let (energy, _) = grid.evaluate_point(type_id, x).unwrap();
                assert!((energy - direct).abs() < 1e-12, "{type_id} {i} {j} {k}");
            }
        }
    }

    #[test]
    fn linear_fields_are_reproduced_exactly() {
        let mut grid = build(&system(), 0.7);
        let field = |x: Vec3| 0.4 + 1.5 * x.x - 2.25 * x.y + 0.75 * x.z;
        let [nx, ny, nz] = grid.nodes;
        for index in 0..grid.values.len() {
            let node = index % (nx * ny * nz);
            let steps = Vec3::new(
                (node % nx) as f64,
                (node / nx % ny) as f64,
                (node / (nx * ny)) as f64,
            );
            grid.values[index] = field(grid.origin + steps * 0.7);
        }
        // Interior points, a cell face, box faces and corners.
        for x in [
            Vec3::new(0.11, -0.37, 0.53),
            Vec3::new(1.97, 2.47, 1.49),
            Vec3::new(-0.6, 0.31, -0.2),
            Vec3::new(2.0, 2.5, 1.5),
            Vec3::new(-2.0, -2.5, -1.5),
        ] {
            let (energy, gradient) = grid.evaluate_point(5, x).unwrap();
            assert!((energy - field(x)).abs() < 1e-12, "{x:?}");
            assert!((gradient - Vec3::new(1.5, -2.25, 0.75)).norm() < 1e-12);
        }
    }

    #[test]
    fn interior_derivative_matches_finite_differences() {
        let grid = build(&system(), 0.7);
        // At least 0.05 cells from every cell face and inside the box.
        for x in [
            Vec3::new(-1.63, -2.11, -1.17),
            Vec3::new(0.42, 0.13, 0.31),
            Vec3::new(1.87, 2.31, 1.38),
        ] {
            for type_id in [0, 3, 9, 18] {
                let (_, gradient) = grid.evaluate_point(type_id, x).unwrap();
                for (a, n) in components(gradient)
                    .iter()
                    .zip(finite_difference(&grid, type_id, x))
                {
                    assert!((a - n).abs() < 1e-6, "{x:?} {type_id}: {a} {n}");
                }
            }
        }
    }

    #[test]
    fn outside_axes_use_only_the_penalty_derivative() {
        let system = system();
        let grid = build(&system, 0.7);
        // +x lies between the box face (2.0) and the lattice extent (2.2); the
        // other points are far outside on one, two and three axes.
        for x in [
            Vec3::new(2.11, 0.13, 0.31),
            Vec3::new(5.0, 0.13, 0.31),
            Vec3::new(-3.2, 3.9, 0.31),
            Vec3::new(-3.2, 3.9, -2.4),
        ] {
            let held = system.search_box.clamp(x);
            let (energy, gradient) = grid.evaluate_point(3, x).unwrap();
            let (penalty, penalty_gradient) = system.search_box.penalty(x);
            let (surface, surface_gradient) = grid.evaluate_point(3, held).unwrap();
            assert!((energy - surface - penalty).abs() < 1e-12);
            let mut checked_nonzero_grid_slope = false;
            for axis in 0..3 {
                let outside = components(x)[axis] != components(held)[axis];
                if outside {
                    assert_eq!(
                        components(gradient)[axis],
                        components(penalty_gradient)[axis]
                    );
                    checked_nonzero_grid_slope |= components(surface_gradient)[axis].abs() > 1e-4;
                } else {
                    assert_eq!(
                        components(gradient)[axis],
                        components(surface_gradient)[axis]
                    );
                }
            }
            // Otherwise adding the grid slope would go unnoticed.
            assert!(checked_nonzero_grid_slope, "{x:?}");
            for (a, n) in components(gradient)
                .iter()
                .zip(finite_difference(&grid, 3, x))
            {
                assert!((a - n).abs() < 1e-6, "{x:?}: {a} {n}");
            }
        }
    }

    #[test]
    fn every_identity_field_invalidates_the_cache_key() {
        let base = ReceptorGrid::cache_key(&system(), "hash", "policy", 0.5).unwrap();
        assert_eq!(
            base,
            ReceptorGrid::cache_key(&system(), "hash", "policy", 0.5).unwrap()
        );
        assert_eq!(&base, build(&system(), 0.5).key());
        let edits: [fn(&mut GridCacheKey); 19] = [
            |k| k.receptor_sha256.push('x'),
            |k| k.receptor_site_fingerprint ^= 1,
            |k| k.typing_policy.push('x'),
            |k| k.scorer_name.push('x'),
            |k| k.weights.gauss1 += 1e-9,
            |k| k.weights.gauss2 += 1e-9,
            |k| k.weights.repulsion += 1e-9,
            |k| k.weights.hydrophobic += 1e-9,
            |k| k.weights.hydrogen_bond += 1e-9,
            |k| k.cutoff_angstrom += 1e-9,
            |k| k.box_center.x += 1e-9,
            |k| k.box_center.y += 1e-9,
            |k| k.box_center.z += 1e-9,
            |k| k.box_size.x += 1e-9,
            |k| k.box_size.y += 1e-9,
            |k| k.box_size.z += 1e-9,
            |k| k.box_penalty_stiffness += 1e-9,
            |k| k.spacing_angstrom += 1e-9,
            |k| k.precision = "f32",
        ];
        for (index, edit) in edits.iter().enumerate() {
            let mut changed = base.clone();
            edit(&mut changed);
            assert_ne!(base, changed, "edit {index}");
        }
        let mut zero = base.clone();
        zero.box_center.x = -0.0;
        assert_eq!(base, zero);
    }

    #[test]
    fn mismatched_systems_and_invalid_requests_are_rejected() {
        let grid = build(&system(), 0.7);
        let pose = Pose::identity(0);
        assert!(system().evaluate_grid(&grid, &pose).is_ok());
        let edits: [fn(&mut MolecularSystem); 4] = [
            |s| s.receptor_sites[1].0.x += 0.1,
            |s| s.receptor_sites[1].1 = XsSiteTemplate::from_type_id(1, 8).unwrap(),
            |s| s.scorer.weights.repulsion = 1.0,
            |s| s.search_box.penalty_stiffness = 1.0,
        ];
        for edit in edits {
            let mut other = system();
            edit(&mut other);
            assert!(other.evaluate_grid(&grid, &pose).is_err());
        }
        for spacing in [0.0, -1.0, f64::NAN, 1e-3, 1e-300] {
            assert!(
                ReceptorGrid::build(&system(), "hash", "policy", spacing).is_err(),
                "{spacing}"
            );
        }
        assert!(grid
            .evaluate_point(XS_TYPE_COUNT as u8, Vec3::ZERO)
            .is_err());
        assert!(grid
            .evaluate_point(0, Vec3::new(f64::NAN, 0.0, 0.0))
            .is_err());
        // A spacing larger than the box still yields one cell per axis.
        assert_eq!(build(&system(), 10.0).node_counts(), [2, 2, 2]);
    }
}

#[cfg(test)]
mod binning_tests {
    use super::*;
    use fd_core::MolecularKinematics;

    fn system(receptor: Vec<Vec3>) -> MolecularSystem {
        let site = |index, type_id| XsSiteTemplate::from_type_id(index, type_id).unwrap();
        MolecularSystem {
            receptor_sites: receptor
                .into_iter()
                .enumerate()
                .map(|(i, p)| (p, site(i, (i % 5) as u8)))
                .collect(),
            ligand_sites: vec![site(0, 3)],
            intra_pairs: vec![],
            kinematics: MolecularKinematics::new(vec![Vec3::ZERO], Vec3::ZERO, vec![]).unwrap(),
            scorer: VinaPairScorer::default(),
            search_box: SearchBox::new(Vec3::ZERO, Vec3::new(3.0, 3.0, 3.0)).unwrap(),
        }
    }

    fn brute(system: &MolecularSystem, spacing: f64) -> Vec<f64> {
        let profile = profile_for(system.scoring_profile());
        let nodes = node_counts(&system.search_box, spacing).unwrap();
        let n = nodes[0] * nodes[1] * nodes[2];
        let origin = system.search_box.min_corner();
        let probes: Vec<_> = (0..XS_TYPE_COUNT as u8)
            .map(|t| {
                XsSiteTemplate::from_type_id(0, t)
                    .unwrap()
                    .site_at(Vec3::ZERO)
            })
            .collect();
        let mut values = vec![0.0; XS_TYPE_COUNT * n];
        let mut node = 0;
        for k in 0..nodes[2] {
            for j in 0..nodes[1] {
                for i in 0..nodes[0] {
                    let point = origin + Vec3::new(i as f64, j as f64, k as f64) * spacing;
                    for (p, rec) in &system.receptor_sites {
                        let r = (point - *p).norm();
                        if r >= profile.cutoff_angstrom() {
                            continue;
                        }
                        for (t, probe) in probes.iter().enumerate() {
                            values[t * n + node] += system
                                .scorer
                                .evaluate_profile_energy_at_distance(
                                    system.scoring_profile(),
                                    r,
                                    probe,
                                    &rec.site_at(*p),
                                )
                                .unwrap();
                        }
                    }
                    node += 1;
                }
            }
        }
        values
    }

    #[test]
    fn binned_grid_matches_brute_force_with_negative_outside_and_cutoff_sites() {
        let cutoff = profile_for(ScoringProfileId::Vina).cutoff_angstrom();
        let system = system(vec![
            Vec3::new(-3.1, -2.2, -4.7),
            Vec3::new(1.5, 1.5, 1.5 + cutoff), // exactly r == cutoff from node (1.5,1.5,1.5)
            Vec3::new(2.0, 1.0, 1.0 - cutoff + 1e-13),
            Vec3::new(0.5 + cutoff, 0.0, 0.0),
            Vec3::new(-cutoff + 0.5, 1.0, 2.0),
            Vec3::new(9.0, 9.0, 9.0),
        ]);
        let grid = ReceptorGrid::build(&system, "hash", "policy", 0.5).unwrap();
        let reference = brute(&system, 0.5);
        assert_eq!(grid.values.len(), reference.len());
        for (a, b) in grid.values.iter().zip(&reference) {
            assert!((a - b).abs() <= 1e-12, "{a} vs {b}");
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn sparse_receptor_exceeding_cell_extent_falls_back_cleanly() {
        let sys = system(vec![Vec3::ZERO, Vec3::new(2056.0, 2056.0, 2056.0)]);
        let grid = ReceptorGrid::build(&sys, "hash", "policy", 0.5).unwrap();
        let reference = brute(&sys, 0.5);
        assert_eq!(grid.values, reference);
    }
}
