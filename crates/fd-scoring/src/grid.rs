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

pub use crate::cpu_budget::{default_cpu_threads, MAX_CPU_THREADS};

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
    /// Bitmask of XS probe types populated in the grid (matches `ALL_XS_TYPES_MASK`
    /// for full grids or a ligand-specific mask for masked builds).
    pub active_type_mask: u32,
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
            && self.active_type_mask == other.active_type_mask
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

/// Bitmask covering all 19 Vina XS probe types (`0..XS_TYPE_COUNT`).
pub const ALL_XS_TYPES_MASK: u32 = (1u32 << XS_TYPE_COUNT) - 1;

/// Bitmask of valid XS probe types present in `ligand_sites`.
pub fn ligand_xs_type_mask(ligand_sites: &[XsSiteTemplate]) -> u32 {
    let mut mask = 0u32;
    for site in ligand_sites {
        if usize::from(site.xs_type_id) < XS_TYPE_COUNT {
            mask |= 1u32 << site.xs_type_id;
        }
    }
    mask
}

#[derive(Clone, Debug)]
pub struct ReceptorGrid {
    key: GridCacheKey,
    scoring_profile: ScoringProfileId,
    search_box: SearchBox,
    origin: Vec3,
    nodes: [usize; 3],
    /// Bitmask of XS probe types populated in `values`.
    populated_type_mask: u32,
    /// `[type][k][j][i]`, x fastest.
    values: Vec<f64>,
}

/// Separate FP64 grid for the weighted intermolecular repulsion of a
/// reference receptor grid. It uses the reference grid's exact lattice and
/// type mask. It does not include the box penalty.
#[derive(Clone, Debug)]
pub struct RepulsionGrid(ReceptorGrid);

impl RepulsionGrid {
    pub fn build(
        system: &MolecularSystem,
        reference: &ReceptorGrid,
        num_threads: usize,
    ) -> Result<Self, EvalError> {
        reference.check_matches(system)?;
        system.validate_repulsion_weight()?;
        let key = reference.key();
        ReceptorGrid::build_impl::<true>(
            system,
            &key.receptor_sha256,
            &key.typing_policy,
            key.spacing_angstrom,
            key.scoring_profile,
            reference.populated_type_mask,
            num_threads,
        )
        .map(Self)
    }

    pub fn evaluate_point(&self, xs_type_id: u8, pos: Vec3) -> Result<(f64, Vec3), EvalError> {
        let value = self.0.sample_impl::<false>(xs_type_id, pos)?;
        Ok((value.intermolecular, value.gradient))
    }

    pub(crate) fn check_matches(&self, reference: &ReceptorGrid) -> Result<(), EvalError> {
        if self.0.key() != reference.key() {
            return Err(EvalError::InvalidInput(
                "repulsion and reference grid identity differ",
            ));
        }
        Ok(())
    }

    /// Resident value storage, including reserved space for inactive types.
    pub fn bytes(&self) -> usize {
        self.0.values.len() * std::mem::size_of::<f64>()
    }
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
        Self::build_with_profile_and_types(
            system,
            receptor_sha256,
            typing_policy,
            spacing_angstrom,
            scoring_profile,
            ALL_XS_TYPES_MASK,
            default_cpu_threads(),
        )
    }

    /// Build only the XS probe types present in `system.ligand_sites` using
    /// `num_threads` CPU worker threads. Unpopulated probe types return an
    /// explicit error if sampled.
    pub fn build_for_ligand_types(
        system: &MolecularSystem,
        receptor_sha256: &str,
        typing_policy: &str,
        spacing_angstrom: f64,
        scoring_profile: ScoringProfileId,
        num_threads: usize,
    ) -> Result<Self, EvalError> {
        let mask = ligand_xs_type_mask(&system.ligand_sites);
        if mask == 0 {
            return Err(EvalError::InvalidInput(
                "ligand has no valid XS site types for grid build",
            ));
        }
        Self::build_with_profile_and_types(
            system,
            receptor_sha256,
            typing_policy,
            spacing_angstrom,
            scoring_profile,
            mask,
            num_threads,
        )
    }

    /// Build the exact receptor grid for the XS probe types selected in
    /// `active_type_mask`, parallelized across `num_threads` contiguous node slabs.
    pub fn build_with_profile_and_types(
        system: &MolecularSystem,
        receptor_sha256: &str,
        typing_policy: &str,
        spacing_angstrom: f64,
        scoring_profile: ScoringProfileId,
        active_type_mask: u32,
        num_threads: usize,
    ) -> Result<Self, EvalError> {
        Self::build_impl::<false>(
            system,
            receptor_sha256,
            typing_policy,
            spacing_angstrom,
            scoring_profile,
            active_type_mask,
            num_threads,
        )
    }

    fn build_impl<const REPULSION_ONLY: bool>(
        system: &MolecularSystem,
        receptor_sha256: &str,
        typing_policy: &str,
        spacing_angstrom: f64,
        scoring_profile: ScoringProfileId,
        active_type_mask: u32,
        num_threads: usize,
    ) -> Result<Self, EvalError> {
        system.validate()?;
        if scoring_profile != system.scoring_profile() {
            return Err(EvalError::InvalidInput(
                "grid and molecular system scoring profiles differ",
            ));
        }
        if active_type_mask == 0 || (active_type_mask & !ALL_XS_TYPES_MASK) != 0 {
            return Err(EvalError::InvalidInput(
                "active_type_mask must select at least one valid XS probe type",
            ));
        }
        let profile = profile_for(scoring_profile);
        let cutoff = profile.cutoff_angstrom();
        let cutoff2_pad = cutoff * cutoff + 1e-9;
        let key = Self::cache_key_for_types(
            system,
            receptor_sha256,
            typing_policy,
            spacing_angstrom,
            active_type_mask,
        )?;
        let nodes = node_counts(&system.search_box, spacing_angstrom)?;
        let node_count = nodes[0] * nodes[1] * nodes[2];
        let origin = system.search_box.min_corner();

        let mut active_type_ids = Vec::with_capacity(XS_TYPE_COUNT);
        let mut active_probes = Vec::with_capacity(XS_TYPE_COUNT);
        for type_id in 0..XS_TYPE_COUNT as u8 {
            if (active_type_mask & (1u32 << type_id)) != 0 {
                let probe = XsSiteTemplate::from_type_id_with_profile(0, type_id, scoring_profile)?;
                probe.site_at(Vec3::ZERO).validate_radius()?;
                active_type_ids.push(type_id as usize);
                active_probes.push(probe);
            }
        }
        let n_active = active_type_ids.len();
        for (_, receptor) in &system.receptor_sites {
            receptor.site_at(Vec3::ZERO).validate_radius()?;
        }

        // Gaussian and overlap terms depend only on probe radius. Feature
        // masks select the two remaining terms for each active probe.
        struct ProbeGroup {
            radius: f64,
            active_indices: u32,
            hydrophobic: u32,
            hbond: u32,
        }
        let groups: [Vec<ProbeGroup>; XS_TYPE_COUNT] = std::array::from_fn(|right_type| {
            let mut groups: Vec<ProbeGroup> = Vec::new();
            for (i, probe) in active_probes.iter().enumerate() {
                let index = groups
                    .iter()
                    .position(|g| g.radius == probe.radius_angstrom)
                    .unwrap_or_else(|| {
                        groups.push(ProbeGroup {
                            radius: probe.radius_angstrom,
                            active_indices: 0,
                            hydrophobic: 0,
                            hbond: 0,
                        });
                        groups.len() - 1
                    });
                let group = &mut groups[index];
                let (hydrophobic, hbond) = probe.pair_features(right_type);
                let bit = 1 << i;
                group.active_indices |= bit;
                if hydrophobic {
                    group.hydrophobic |= bit;
                }
                if hbond {
                    group.hbond |= bit;
                }
            }
            groups
        });

        let mut values = vec![0.0; XS_TYPE_COUNT * node_count];
        let positions: Vec<Vec3> = system.receptor_sites.iter().map(|(p, _)| *p).collect();
        let cells = match ReceptorCellList::new(&positions, conservative_cutoff(cutoff)) {
            Ok(list) => Some(list),
            Err(EvalError::NonFinite("binning extent/cutoff ratio too large")) => None,
            Err(err) => return Err(err),
        };

        struct GridEvalCtx<'a> {
            scorer: &'a VinaPairScorer,
            profile: ScoringProfileId,
            cells: &'a Option<ReceptorCellList>,
            receptor_sites: &'a [(Vec3, XsSiteTemplate)],
            groups: &'a [Vec<ProbeGroup>; XS_TYPE_COUNT],
            origin: Vec3,
            nodes: [usize; 3],
            spacing_angstrom: f64,
            cutoff: f64,
            cutoff2_pad: f64,
        }

        fn eval_range_with<const REPULSION_ONLY: bool>(
            ctx: &GridEvalCtx<'_>,
            start: usize,
            end: usize,
            add: impl FnMut(usize, usize, f64),
        ) -> Result<(), EvalError> {
            match ctx.profile {
                ScoringProfileId::Vina => {
                    eval_profile::<REPULSION_ONLY, false>(ctx, start, end, add)
                }
                ScoringProfileId::Vinardo => {
                    eval_profile::<REPULSION_ONLY, true>(ctx, start, end, add)
                }
            }
        }

        fn eval_profile<const REPULSION_ONLY: bool, const VINARDO: bool>(
            ctx: &GridEvalCtx<'_>,
            start: usize,
            end: usize,
            mut add: impl FnMut(usize, usize, f64),
        ) -> Result<(), EvalError> {
            let profile = if VINARDO {
                ScoringProfileId::Vinardo
            } else {
                ScoringProfileId::Vina
            };
            let shapes = profile_for(profile).shapes();
            let w = ctx.scorer.weights;
            let [nx, ny, _] = ctx.nodes;
            let mut near = Vec::new();
            let mut previous_cell = None;
            for (local_node, node) in (start..end).enumerate() {
                let i = node % nx;
                let tmp = node / nx;
                let j = tmp % ny;
                let k = tmp / ny;
                let point =
                    ctx.origin + Vec3::new(i as f64, j as f64, k as f64) * ctx.spacing_angstrom;
                if let Some(cells_ref) = ctx.cells {
                    if !point.is_finite() {
                        return Err(EvalError::NonFinite("probe coordinates"));
                    }
                    let cell = cells_ref.cell_of(point)?;
                    if i == 0 || previous_cell != Some(cell) {
                        cells_ref.grid_row_candidates(cell, point, &mut near);
                        previous_cell = Some(cell);
                    }
                } else if local_node == 0 {
                    near.extend(0..ctx.receptor_sites.len() as u32);
                }
                for &index in &near {
                    let (position, rec) = &ctx.receptor_sites[index as usize];
                    let diff = point - *position;
                    if diff.norm_sq() > ctx.cutoff2_pad {
                        continue;
                    }
                    let r = diff.norm();
                    if r >= ctx.cutoff {
                        continue;
                    }
                    for group in &ctx.groups[rec.xs_type_id as usize] {
                        let d = r - group.radius - rec.radius_angstrom;
                        let (radial, hydro, hbond) = if REPULSION_ONLY {
                            (crate::repulsion_terms(&shapes, d).0 * w.repulsion, 0.0, 0.0)
                        } else {
                            let terms = crate::pair_energy_terms_at_surface_distance(
                                &shapes,
                                d,
                                group.hydrophobic != 0,
                                group.hbond != 0,
                            );
                            (
                                terms.radial_weighted_sum(w),
                                terms.hydrophobic * w.hydrophobic,
                                terms.hydrogen_bond * w.hydrogen_bond,
                            )
                        };
                        let mut indices = group.active_indices;
                        while indices != 0 {
                            let index = indices.trailing_zeros();
                            let bit = 1 << index;
                            let e = if REPULSION_ONLY {
                                radial
                            } else {
                                radial
                                    + if group.hydrophobic & bit != 0 {
                                        hydro
                                    } else {
                                        0.0 * w.hydrophobic
                                    }
                                    + if group.hbond & bit != 0 {
                                        hbond
                                    } else {
                                        0.0 * w.hydrogen_bond
                                    }
                            };
                            add(index as usize, local_node, e);
                            indices &= indices - 1;
                        }
                    }
                }
            }
            Ok(())
        }

        let ctx = GridEvalCtx {
            scorer: &system.scorer,
            profile: scoring_profile,
            cells: &cells,
            receptor_sites: &system.receptor_sites,
            groups: &groups,
            origin,
            nodes,
            spacing_angstrom,
            cutoff,
            cutoff2_pad,
        };
        let eval_slab = |start: usize, end: usize| -> Result<Vec<f64>, EvalError> {
            let len = end - start;
            let mut slab = vec![0.0_f64; n_active * len];
            eval_range_with::<REPULSION_ONLY>(&ctx, start, end, |a_idx, local_node, e| {
                slab[a_idx * len + local_node] += e;
            })?;
            Ok(slab)
        };

        let threads = num_threads.clamp(1, MAX_CPU_THREADS).min(node_count.max(1));
        if threads <= 1 || node_count <= 1 {
            eval_range_with::<REPULSION_ONLY>(&ctx, 0, node_count, |a_idx, node, e| {
                let type_id = active_type_ids[a_idx];
                values[type_id * node_count + node] += e;
            })?;
        } else {
            // Bound temporary multi-thread slab memory to ~16 MiB even on large 19-type grids.
            let tile_nodes = (2_097_152usize / n_active.max(1))
                .max(1024)
                .min(node_count.max(1));
            for tile_start in (0..node_count).step_by(tile_nodes) {
                let tile_end = (tile_start + tile_nodes).min(node_count);
                let tile_len = tile_end - tile_start;
                let tile_threads = threads.min(tile_len);
                let slab_len_base = tile_len.div_ceil(tile_threads);
                let mut ranges = Vec::with_capacity(tile_threads);
                let mut s = tile_start;
                while s < tile_end {
                    let e = (s + slab_len_base).min(tile_end);
                    ranges.push((s, e));
                    s = e;
                }
                let slabs: Vec<Result<Vec<f64>, EvalError>> = std::thread::scope(|scope| {
                    let mut slots: Vec<Option<Result<Vec<f64>, EvalError>>> =
                        (0..ranges.len()).map(|_| None).collect();
                    let mut handles = Vec::with_capacity(ranges.len());
                    for (idx, &(s, e)) in ranges.iter().enumerate() {
                        match std::thread::Builder::new()
                            .spawn_scoped(scope, move || eval_slab(s, e))
                        {
                            Ok(handle) => handles.push((idx, handle)),
                            // Fall back to synchronous evaluation if OS thread creation fails.
                            Err(_) => slots[idx] = Some(eval_slab(s, e)),
                        }
                    }
                    for (idx, handle) in handles {
                        slots[idx] = Some(
                            handle
                                .join()
                                .unwrap_or(Err(EvalError::InvalidInput("grid worker panicked"))),
                        );
                    }
                    slots.into_iter().map(|s| s.unwrap()).collect()
                });
                for ((s, e), slab_res) in ranges.into_iter().zip(slabs) {
                    let slab = slab_res?;
                    let len = e - s;
                    for (a_idx, &type_id) in active_type_ids.iter().enumerate() {
                        values[type_id * node_count + s..type_id * node_count + e]
                            .copy_from_slice(&slab[a_idx * len..(a_idx + 1) * len]);
                    }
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
            populated_type_mask: active_type_mask,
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
        Self::cache_key_for_types(
            system,
            receptor_sha256,
            typing_policy,
            spacing_angstrom,
            ALL_XS_TYPES_MASK,
        )
    }

    /// The identity [`Self::build_with_profile_and_types`] would give for a
    /// non-empty XS probe-type bitmask `active_type_mask`, without computing any node.
    pub fn cache_key_for_types(
        system: &MolecularSystem,
        receptor_sha256: &str,
        typing_policy: &str,
        spacing_angstrom: f64,
        active_type_mask: u32,
    ) -> Result<GridCacheKey, EvalError> {
        system.search_box.validate()?;
        system.scorer.validate_weights()?;
        if active_type_mask == 0 || (active_type_mask & !ALL_XS_TYPES_MASK) != 0 {
            return Err(EvalError::InvalidInput(
                "active_type_mask must select at least one valid XS probe type",
            ));
        }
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
            active_type_mask,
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

    /// Bitmask of XS probe types populated in this grid.
    pub fn populated_type_mask(&self) -> u32 {
        self.populated_type_mask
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
        self.sample_impl::<true>(xs_type_id, pos)
    }

    fn sample_impl<const INCLUDE_BOX: bool>(
        &self,
        xs_type_id: u8,
        pos: Vec3,
    ) -> Result<SiteEnergy, EvalError> {
        if usize::from(xs_type_id) >= XS_TYPE_COUNT {
            return Err(EvalError::InvalidInput("unknown XS type ID"));
        }
        if (self.populated_type_mask & (1u32 << xs_type_id)) == 0 {
            return Err(EvalError::InvalidInput(
                "XS type was not populated in this receptor grid",
            ));
        }
        if !pos.is_finite() {
            return Err(EvalError::NonFinite("grid query position"));
        }
        let h = self.key.spacing_angstrom;
        let clamped = self.search_box.clamp(pos);
        let (energy, derivative) = interpolate(
            &self.values,
            self.nodes,
            xs_type_id,
            clamped - self.origin,
            h,
        );
        self.finish_sample::<INCLUDE_BOX>(pos, clamped, h, energy, derivative)
    }
}

/// On a validated, type-major grid, return energy and derivative in cell units.
pub(crate) fn interpolate(
    values: &[f64],
    nodes: [usize; 3],
    xs_type_id: u8,
    delta: Vec3,
    h: f64,
) -> (f64, [f64; 3]) {
    interpolate_lattice::<false>(
        values,
        nodes,
        xs_type_id,
        [delta.x / h, delta.y / h, delta.z / h],
    )
}

/// The 1.2.7 oracle multiplies the corner value before the basis factors.
/// Keep this distinct from the conventional grid evaluation order.
#[inline]
pub(crate) fn interpolate_lattice<const CORNER_FIRST: bool>(
    values: &[f64],
    nodes: [usize; 3],
    xs_type_id: u8,
    local: [f64; 3],
) -> (f64, [f64; 3]) {
    let mut cell = [0_usize; 3];
    let mut basis = [[0.0; 2]; 3];
    for axis in 0..3 {
        let index = (local[axis] as usize).min(nodes[axis] - 2);
        let fraction = (local[axis] - index as f64).clamp(0.0, 1.0);
        cell[axis] = index;
        basis[axis] = [1.0 - fraction, fraction];
    }
    let [nx, ny, nz] = nodes;
    let plane = nx * ny;
    let base = (usize::from(xs_type_id) * nz + cell[2]) * plane + cell[1] * nx + cell[0];
    // d b_0 / dt = -1 and d b_1 / dt = 1.
    let slope = [-1.0, 1.0];
    let mut energy = 0.0;
    let mut derivative = [0.0; 3];
    for c in 0..2 {
        for b in 0..2 {
            let row = base + c * plane + b * nx;
            let corners = &values[row..row + 2];
            for (a, &corner) in corners.iter().enumerate() {
                let (u, v, w) = (basis[0][a], basis[1][b], basis[2][c]);
                let product = |x: f64, y: f64, z: f64| {
                    if CORNER_FIRST {
                        corner * x * y * z
                    } else {
                        x * y * z * corner
                    }
                };
                energy += product(u, v, w);
                derivative[0] += product(slope[a], v, w);
                derivative[1] += product(u, slope[b], w);
                derivative[2] += product(u, v, slope[c]);
            }
        }
    }
    (energy, derivative)
}

impl ReceptorGrid {
    fn finish_sample<const INCLUDE_BOX: bool>(
        &self,
        pos: Vec3,
        clamped: Vec3,
        h: f64,
        energy: f64,
        derivative: [f64; 3],
    ) -> Result<SiteEnergy, EvalError> {
        let (box_penalty, box_gradient) = if INCLUDE_BOX {
            self.search_box.penalty(pos)
        } else {
            (0.0, Vec3::ZERO)
        };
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
        let edits: [fn(&mut GridCacheKey); 20] = [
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
            |k| k.active_type_mask ^= 1,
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

    fn brute_grids(system: &MolecularSystem, spacing: f64) -> (Vec<f64>, Vec<f64>) {
        let profile = profile_for(system.scoring_profile());
        let nodes = node_counts(&system.search_box, spacing).unwrap();
        let n = nodes[0] * nodes[1] * nodes[2];
        let origin = system.search_box.min_corner();
        let probes: Vec<_> = (0..XS_TYPE_COUNT as u8)
            .map(|t| {
                XsSiteTemplate::from_type_id_with_profile(0, t, system.scoring_profile())
                    .unwrap()
                    .site_at(Vec3::ZERO)
            })
            .collect();
        let mut values = vec![0.0; XS_TYPE_COUNT * n];
        let mut repulsion = vec![0.0; XS_TYPE_COUNT * n];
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
                            let d = r - probe.radius_angstrom - rec.radius_angstrom;
                            let overlap = (d - profile.shapes().repulsion_offset).min(0.0);
                            repulsion[t * n + node] +=
                                (overlap * overlap) * system.scorer.weights.repulsion;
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
        (values, repulsion)
    }

    fn brute(system: &MolecularSystem, spacing: f64) -> Vec<f64> {
        brute_grids(system, spacing).0
    }

    #[test]
    fn shared_radius_terms_match_individual_pairs_in_both_profiles_and_repulsion_grids() {
        let defaults = VinaWeights::default();
        let varied = VinaWeights {
            gauss1: 0.125,
            gauss2: -0.0,
            repulsion: 2.0,
            hydrophobic: -3.125,
            hydrogen_bond: 0.625,
        };
        let signed_zero = VinaWeights {
            gauss1: -0.0,
            gauss2: 0.0,
            repulsion: -0.0,
            hydrophobic: 0.0,
            hydrogen_bond: -0.0,
        };
        for (profile, weights) in [
            (ScoringProfileId::Vina, defaults),
            (ScoringProfileId::Vina, varied),
            (ScoringProfileId::Vina, signed_zero),
            (
                ScoringProfileId::Vinardo,
                profile_for(ScoringProfileId::Vinardo).weights().into(),
            ),
        ] {
            let mut sys = system(vec![]);
            sys.scorer = VinaPairScorer::for_profile(profile);
            sys.scorer.weights = weights;
            sys.ligand_sites[0] = XsSiteTemplate::from_type_id_with_profile(0, 3, profile).unwrap();
            // Exercise every receptor feature combination and shared probe radius.
            for id in 0..XS_TYPE_COUNT {
                let p = Vec3::new(id as f64 * 0.39 - 1.3, (id % 3) as f64, 0.7);
                let template =
                    XsSiteTemplate::from_type_id_with_profile(id, id as u8, profile).unwrap();
                sys.receptor_sites.push((p, template));
            }
            let (reference, overlap) = brute_grids(&sys, 0.75);
            for mask in [0x2b, ALL_XS_TYPES_MASK] {
                for threads in [1, 4] {
                    let grid = ReceptorGrid::build_with_profile_and_types(
                        &sys, "hash", "policy", 0.75, profile, mask, threads,
                    )
                    .unwrap();
                    let rep = RepulsionGrid::build(&sys, &grid, threads).unwrap();
                    let n = grid.nodes.iter().product::<usize>();
                    for (i, (&got, &rep_got)) in grid.values.iter().zip(&rep.0.values).enumerate() {
                        let active = mask & (1 << (i / n)) != 0;
                        let e = if active { reference[i] } else { 0.0 };
                        let r = if active { overlap[i] } else { 0.0 };
                        assert_eq!(
                            got.to_bits(),
                            e.to_bits(),
                            "reference {profile:?} {mask:x} {i}"
                        );
                        assert_eq!(
                            rep_got.to_bits(),
                            r.to_bits(),
                            "repulsion {profile:?} {mask:x} {i}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn invalid_weights_and_profile_mismatch_fail_before_grid_construction() {
        let mut sys = system(vec![Vec3::ZERO]);
        sys.scorer.weights.repulsion = -1.0;
        let grid = ReceptorGrid::build_for_ligand_types(
            &sys,
            "hash",
            "policy",
            0.75,
            ScoringProfileId::Vina,
            1,
        )
        .unwrap();
        assert!(matches!(
            RepulsionGrid::build(&sys, &grid, 1),
            Err(EvalError::InvalidInput(
                "steric exchange requires a finite nonnegative repulsion weight"
            ))
        ));
        assert!(matches!(
            ReceptorGrid::build_for_ligand_types(
                &sys,
                "hash",
                "policy",
                0.75,
                ScoringProfileId::Vinardo,
                1
            ),
            Err(EvalError::InvalidInput(
                "grid and molecular system scoring profiles differ"
            ))
        ));
        sys.scorer.weights.repulsion = f64::NAN;
        assert!(matches!(
            ReceptorGrid::build_for_ligand_types(
                &sys,
                "hash",
                "policy",
                0.75,
                ScoringProfileId::Vina,
                1
            ),
            Err(EvalError::NonFinite("pair weights"))
        ));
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

    #[test]
    fn parallel_and_masked_grid_match_single_thread_full_grid_bit_for_bit() {
        let sys = system(vec![
            Vec3::new(-1.2, 0.4, 0.7),
            Vec3::new(0.8, -0.9, 0.3),
            Vec3::new(2.1, 1.1, -0.5),
        ]);
        let g1 = ReceptorGrid::build_with_profile_and_types(
            &sys,
            "hash",
            "policy",
            0.5,
            sys.scoring_profile(),
            ALL_XS_TYPES_MASK,
            1,
        )
        .unwrap();
        let g4 = ReceptorGrid::build_with_profile_and_types(
            &sys,
            "hash",
            "policy",
            0.5,
            sys.scoring_profile(),
            ALL_XS_TYPES_MASK,
            4,
        )
        .unwrap();
        assert_eq!(g1.values.len(), g4.values.len());
        for (a, b) in g1.values.iter().zip(&g4.values) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        let g_lig = ReceptorGrid::build_for_ligand_types(
            &sys,
            "hash",
            "policy",
            0.5,
            sys.scoring_profile(),
            4,
        )
        .unwrap();
        assert_eq!(g_lig.populated_type_mask(), 1u32 << 3);
        assert_ne!(g_lig.key(), g1.key());
        assert_eq!(
            g_lig.key(),
            &ReceptorGrid::cache_key_for_types(&sys, "hash", "policy", 0.5, 1u32 << 3).unwrap()
        );
        let g_other = ReceptorGrid::build_with_profile_and_types(
            &sys,
            "hash",
            "policy",
            0.5,
            sys.scoring_profile(),
            1u32 << 0,
            1,
        )
        .unwrap();
        assert_ne!(g_other.key(), g_lig.key());
        let (e_full, gr_full) = g1.evaluate_point(3, Vec3::new(0.1, -0.2, 0.3)).unwrap();
        let (e_lig, gr_lig) = g_lig.evaluate_point(3, Vec3::new(0.1, -0.2, 0.3)).unwrap();
        assert_eq!(e_full.to_bits(), e_lig.to_bits());
        assert_eq!(gr_full.x.to_bits(), gr_lig.x.to_bits());
        assert_eq!(gr_full.y.to_bits(), gr_lig.y.to_bits());
        assert_eq!(gr_full.z.to_bits(), gr_lig.z.to_bits());

        // Unpopulated probe types and invalid masks must fail explicitly.
        assert!(g_lig.evaluate_point(0, Vec3::ZERO).is_err());
        assert!(ReceptorGrid::build_with_profile_and_types(
            &sys,
            "hash",
            "policy",
            0.5,
            sys.scoring_profile(),
            0,
            1,
        )
        .is_err());
        assert!(ReceptorGrid::build_with_profile_and_types(
            &sys,
            "hash",
            "policy",
            0.5,
            sys.scoring_profile(),
            ALL_XS_TYPES_MASK | (1u32 << XS_TYPE_COUNT),
            1,
        )
        .is_err());
    }
}
