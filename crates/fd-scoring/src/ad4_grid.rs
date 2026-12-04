//! CPU FP64 AutoDock 4.2 receptor grid with trilinear interpolation.
//!
//! The pair model in [`crate::ad4`] is separable in the ligand atom's charge:
//! `E = A_type(x) + q * Phi_elec(x) + |q| * Phi_desolv(x)`. A node therefore
//! stores one affinity map per probe type (vdW/H-bond/type-only desolvation,
//! weighted) plus two type-independent maps: the weighted electrostatic
//! potential per unit ligand charge and the weighted charge-desolvation
//! coefficient per unit `|q|`. Node values equal the direct sum of
//! [`Ad4Profile::evaluate`] over receptor sites up to FP64 rounding. Between
//! nodes each map is interpolated trilinearly; this is not AutoGrid parity
//! (no smoothing, no AutoGrid map files, same hard cutoff as the profile).

use crate::ad4::{Ad4AtomType, Ad4Profile, Ad4Site, Ad4Weights};
use crate::grid::ReceptorGrid;
use crate::grid_binning::{conservative_cutoff, ReceptorCellList};
use crate::SearchBox;
use fd_core::{EvalError, Vec3};

/// Interpolated value and Cartesian gradient of one site.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ad4GridEvaluation {
    pub energy: f64,
    pub gradient: Vec3,
}

#[derive(Clone, Debug)]
pub struct Ad4ReceptorGrid {
    origin: Vec3,
    spacing: f64,
    nodes: [usize; 3],
    probe_types: Vec<Ad4AtomType>,
    /// The weights and cutoff the maps were built with.
    profile: Ad4Profile,
    receptor_site_count: usize,
    receptor_fingerprint: [u64; 2],
    /// One map per entry of `probe_types`, `[k][j][i]` with x fastest.
    affinity: Vec<Vec<f64>>,
    elec: Vec<f64>,
    desolv: Vec<f64>,
}

fn canonical_f64_bits(value: f64) -> u64 {
    if value == 0.0 {
        0.0_f64.to_bits()
    } else {
        value.to_bits()
    }
}

fn ad4_type_tag(atom_type: Ad4AtomType) -> u8 {
    match atom_type {
        Ad4AtomType::H => 0,
        Ad4AtomType::HD => 1,
        Ad4AtomType::HS => 2,
        Ad4AtomType::C => 3,
        Ad4AtomType::A => 4,
        Ad4AtomType::N => 5,
        Ad4AtomType::NA => 6,
        Ad4AtomType::NS => 7,
        Ad4AtomType::OA => 8,
        Ad4AtomType::OS => 9,
        Ad4AtomType::F => 10,
        Ad4AtomType::Mg => 11,
        Ad4AtomType::P => 12,
        Ad4AtomType::SA => 13,
        Ad4AtomType::S => 14,
        Ad4AtomType::Cl => 15,
        Ad4AtomType::Ca => 16,
        Ad4AtomType::Mn => 17,
        Ad4AtomType::Fe => 18,
        Ad4AtomType::Zn => 19,
        Ad4AtomType::Br => 20,
        Ad4AtomType::I => 21,
    }
}

fn receptor_sites_fingerprint(sites: &[Ad4Site]) -> [u64; 2] {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h1 = (h1 ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
            h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(b);
            h2 = h2.rotate_left(13);
        }
    };
    feed(&(sites.len() as u64).to_le_bytes());
    for site in sites {
        feed(&canonical_f64_bits(site.position.x).to_le_bytes());
        feed(&canonical_f64_bits(site.position.y).to_le_bytes());
        feed(&canonical_f64_bits(site.position.z).to_le_bytes());
        feed(&[ad4_type_tag(site.atom_type)]);
        feed(&canonical_f64_bits(site.charge).to_le_bytes());
    }
    [h1, h2]
}

/// Upper bound on temporary `f64` values allocated across concurrent worker
/// slabs per tile (~16 MiB).
const MAX_TEMP_SLAB_VALUES: usize = 2_097_152;

/// Number of `k` planes per parallel tile whose combined temporary slab fits
/// strictly within `MAX_TEMP_SLAB_VALUES` (~16 MiB). Returns `None` when fewer
/// than two `k` planes fit (including when one plane alone exceeds 16 MiB), so
/// the caller falls back to the zero-extra-memory serial path.
fn parallel_k_tile_width(plane_nodes: usize, num_maps: usize, nz: usize) -> Option<usize> {
    let values_per_k = plane_nodes.checked_mul(num_maps)?;
    if values_per_k == 0 {
        return None;
    }
    let tile_k = (MAX_TEMP_SLAB_VALUES / values_per_k).min(nz);
    (tile_k >= 2).then_some(tile_k)
}

struct Ad4GridEvalCtx<'a> {
    receptor_sites: &'a [Ad4Site],
    cells: &'a Option<ReceptorCellList>,
    profile: &'a Ad4Profile,
    weights: Ad4Weights,
    probe_types: &'a [Ad4AtomType],
    origin: Vec3,
    nodes: [usize; 3],
    spacing_angstrom: f64,
}

fn eval_k_range_with<F>(
    ctx: &Ad4GridEvalCtx<'_>,
    k_start: usize,
    k_end: usize,
    mut write_node: F,
) -> Result<(), EvalError>
where
    F: FnMut(usize, &[f64], f64, f64),
{
    let [nx, ny, _] = ctx.nodes;
    let n_types = ctx.probe_types.len();
    let mut near = Vec::new();
    if ctx.cells.is_none() {
        near.extend(0..ctx.receptor_sites.len() as u32);
    }
    let mut aff_acc = vec![0.0_f64; n_types];
    let mut local_node = 0_usize;
    for k in k_start..k_end {
        for j in 0..ny {
            for i in 0..nx {
                let position =
                    ctx.origin + Vec3::new(i as f64, j as f64, k as f64) * ctx.spacing_angstrom;
                if let Some(cells) = ctx.cells {
                    cells.neighbors_into(position, &mut near)?;
                }
                aff_acc.fill(0.0);
                let mut elec_acc = 0.0;
                let mut desolv_acc = 0.0;
                for &index in &near {
                    let receptor = &ctx.receptor_sites[index as usize];
                    let mut neutral_desolv = 0.0;
                    for (t_idx, &atom_type) in ctx.probe_types.iter().enumerate() {
                        let site = Ad4Site {
                            position,
                            atom_type,
                            charge: 0.0,
                        };
                        let terms = ctx.profile.evaluate(&site, receptor)?.terms;
                        if t_idx == 0 {
                            neutral_desolv = terms.desolv;
                        }
                        aff_acc[t_idx] += ctx.weights.vdw * terms.vdw
                            + ctx.weights.hbond * terms.hbond
                            + ctx.weights.desolv * terms.desolv;
                    }
                    // Electrostatics and charge desolvation do not depend
                    // on the probe type; the unit-charge probe isolates them.
                    let charged = Ad4Site {
                        position,
                        atom_type: ctx.probe_types[0],
                        charge: 1.0,
                    };
                    let terms = ctx.profile.evaluate(&charged, receptor)?.terms;
                    elec_acc += ctx.weights.elec * terms.elec;
                    desolv_acc += ctx.weights.desolv * (terms.desolv - neutral_desolv);
                }
                write_node(local_node, &aff_acc, elec_acc, desolv_acc);
                local_node += 1;
            }
        }
    }
    Ok(())
}

impl Ad4ReceptorGrid {
    /// Build maps for `probe_types` (non-empty, no duplicates: both are
    /// rejected rather than silently merged) using [`crate::default_cpu_threads()`].
    /// The lattice starts at the box minimum corner and has
    /// `max(ceil(size / spacing), 1) + 1` nodes per axis, so it covers the box
    /// and may extend up to one spacing beyond it. A receptor atom exactly on a
    /// grid node is rejected with `SingularGeometry`, as in
    /// [`Ad4Profile::evaluate`].
    pub fn new(
        receptor_sites: &[Ad4Site],
        search_box: &SearchBox,
        spacing_angstrom: f64,
        profile: &Ad4Profile,
        probe_types: &[Ad4AtomType],
    ) -> Result<Self, EvalError> {
        Self::new_parallel(
            receptor_sites,
            search_box,
            spacing_angstrom,
            profile,
            probe_types,
            crate::default_cpu_threads(),
        )
    }

    /// Build AD4 receptor maps across up to `num_threads` CPU worker threads,
    /// partitioning contiguous `k` slabs under a ~16 MiB temporary slab cap.
    /// Produces bit-for-bit identical node values to single-threaded execution
    /// and propagates the first `EvalError` deterministically by lowest
    /// `(k, j, i)` order.
    pub fn new_parallel(
        receptor_sites: &[Ad4Site],
        search_box: &SearchBox,
        spacing_angstrom: f64,
        profile: &Ad4Profile,
        probe_types: &[Ad4AtomType],
        num_threads: usize,
    ) -> Result<Self, EvalError> {
        search_box.validate()?;
        if !spacing_angstrom.is_finite() || spacing_angstrom <= 0.0 {
            return Err(EvalError::InvalidInput(
                "grid spacing must be finite and positive",
            ));
        }
        if probe_types.is_empty() {
            return Err(EvalError::InvalidInput("AD4 grid needs a probe type"));
        }
        for (index, kind) in probe_types.iter().enumerate() {
            if probe_types[..index].contains(kind) {
                return Err(EvalError::InvalidInput("duplicate AD4 probe type"));
            }
        }
        for site in receptor_sites {
            if !site.position.is_finite() || !site.charge.is_finite() {
                return Err(EvalError::NonFinite("AD4 receptor site"));
            }
        }
        let n_types = probe_types.len();
        let num_maps = n_types + 2;
        let nodes = node_counts(search_box, spacing_angstrom, num_maps)?;
        let count = nodes[0] * nodes[1] * nodes[2];
        let origin = search_box.min_corner();
        let weights = profile.weights();
        let mut affinity = vec![vec![0.0; count]; n_types];
        let mut elec = vec![0.0; count];
        let mut desolv = vec![0.0; count];
        let positions: Vec<Vec3> = receptor_sites.iter().map(|s| s.position).collect();
        let cells =
            match ReceptorCellList::new(&positions, conservative_cutoff(profile.cutoff_angstrom()))
            {
                Ok(list) => Some(list),
                Err(EvalError::NonFinite("binning extent/cutoff ratio too large")) => None,
                Err(err) => return Err(err),
            };
        let ctx = Ad4GridEvalCtx {
            receptor_sites,
            cells: &cells,
            profile,
            weights,
            probe_types,
            origin,
            nodes,
            spacing_angstrom,
        };

        let threads = num_threads
            .clamp(1, crate::MAX_CPU_THREADS)
            .min(nodes[2].max(1));
        let plane_nodes = nodes[0] * nodes[1];
        let parallel_tile_k = if threads > 1 && count >= 4096 {
            parallel_k_tile_width(plane_nodes, num_maps, nodes[2])
        } else {
            None
        };
        if let Some(tile_k) = parallel_tile_k {
            let eval_slab = |k_start: usize, k_end: usize| -> Result<Vec<f64>, EvalError> {
                let slab_nodes = (k_end - k_start) * plane_nodes;
                let mut slab = vec![0.0_f64; num_maps * slab_nodes];
                eval_k_range_with(&ctx, k_start, k_end, |local_node, aff, e, d| {
                    for (t_idx, &val) in aff.iter().enumerate() {
                        slab[t_idx * slab_nodes + local_node] = val;
                    }
                    slab[n_types * slab_nodes + local_node] = e;
                    slab[(n_types + 1) * slab_nodes + local_node] = d;
                })?;
                Ok(slab)
            };

            for tile_k_start in (0..nodes[2]).step_by(tile_k) {
                let tile_k_end = (tile_k_start + tile_k).min(nodes[2]);
                let tile_k_len = tile_k_end - tile_k_start;
                let tile_threads = threads.min(tile_k_len);
                let slab_k_base = tile_k_len.div_ceil(tile_threads);
                let mut ranges = Vec::with_capacity(tile_threads);
                let mut ks = tile_k_start;
                while ks < tile_k_end {
                    let ke = (ks + slab_k_base).min(tile_k_end);
                    ranges.push((ks, ke));
                    ks = ke;
                }
                let slabs: Vec<Result<Vec<f64>, EvalError>> = std::thread::scope(|scope| {
                    let mut slots: Vec<Option<Result<Vec<f64>, EvalError>>> =
                        (0..ranges.len()).map(|_| None).collect();
                    let mut handles = Vec::with_capacity(ranges.len());
                    for (idx, &(ks, ke)) in ranges.iter().enumerate() {
                        match std::thread::Builder::new()
                            .spawn_scoped(scope, move || eval_slab(ks, ke))
                        {
                            Ok(handle) => handles.push((idx, handle)),
                            // Fall back to synchronous evaluation if OS thread creation fails.
                            Err(_) => slots[idx] = Some(eval_slab(ks, ke)),
                        }
                    }
                    for (idx, handle) in handles {
                        slots[idx] =
                            Some(handle.join().unwrap_or(Err(EvalError::InvalidInput(
                                "AD4 grid worker panicked",
                            ))));
                    }
                    slots.into_iter().map(|s| s.unwrap()).collect()
                });
                // Iterate slabs in strictly ascending k order so the lowest (k, j, i)
                // EvalError is always propagated deterministically.
                for ((ks, ke), slab_res) in ranges.into_iter().zip(slabs) {
                    let slab = slab_res?;
                    let node_start = ks * plane_nodes;
                    let node_end = ke * plane_nodes;
                    let slab_nodes = node_end - node_start;
                    for (t_idx, map) in affinity.iter_mut().enumerate() {
                        map[node_start..node_end]
                            .copy_from_slice(&slab[t_idx * slab_nodes..(t_idx + 1) * slab_nodes]);
                    }
                    elec[node_start..node_end]
                        .copy_from_slice(&slab[n_types * slab_nodes..(n_types + 1) * slab_nodes]);
                    desolv[node_start..node_end].copy_from_slice(
                        &slab[(n_types + 1) * slab_nodes..(n_types + 2) * slab_nodes],
                    );
                }
            }
        } else {
            eval_k_range_with(&ctx, 0, nodes[2], |node, aff, e, d| {
                for (map, &val) in affinity.iter_mut().zip(aff) {
                    map[node] = val;
                }
                elec[node] = e;
                desolv[node] = d;
            })?;
        }
        let finite = |values: &[f64]| values.iter().all(|v| v.is_finite());
        if !affinity.iter().all(|map| finite(map)) || !finite(&elec) || !finite(&desolv) {
            return Err(EvalError::NonFinite("AD4 grid values"));
        }
        Ok(Self {
            origin,
            spacing: spacing_angstrom,
            nodes,
            probe_types: probe_types.to_vec(),
            profile: *profile,
            receptor_site_count: receptor_sites.len(),
            receptor_fingerprint: receptor_sites_fingerprint(receptor_sites),
            affinity,
            elec,
            desolv,
        })
    }

    pub fn receptor_site_count(&self) -> usize {
        self.receptor_site_count
    }

    pub fn receptor_fingerprint(&self) -> [u64; 2] {
        self.receptor_fingerprint
    }

    /// Returns `true` only if `receptor_sites` are all finite and match the
    /// exact site slice used to build this grid.
    pub fn matches_receptor_sites(&self, receptor_sites: &[Ad4Site]) -> bool {
        if receptor_sites.len() != self.receptor_site_count {
            return false;
        }
        if receptor_sites
            .iter()
            .any(|s| !s.position.is_finite() || !s.charge.is_finite())
        {
            return false;
        }
        receptor_sites_fingerprint(receptor_sites) == self.receptor_fingerprint
    }

    pub fn spacing_angstrom(&self) -> f64 {
        self.spacing
    }

    /// Lattice node counts along x, y and z.
    pub fn nodes(&self) -> [usize; 3] {
        self.nodes
    }

    /// Profile (weights and cutoff) the maps were built with.
    pub fn profile(&self) -> &Ad4Profile {
        &self.profile
    }

    pub fn probe_types(&self) -> &[Ad4AtomType] {
        &self.probe_types
    }

    /// Inclusive `(min, max)` lattice corners that queries must lie within.
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let extent = Vec3::new(
            (self.nodes[0] - 1) as f64,
            (self.nodes[1] - 1) as f64,
            (self.nodes[2] - 1) as f64,
        ) * self.spacing;
        (self.origin, self.origin + extent)
    }

    /// Energy `A_type + q * Phi_elec + |q| * Phi_desolv` and the exact
    /// gradient of the interpolant. On a cell face the gradient is that of the
    /// upper cell, except on the upper bound where it is the last cell's.
    pub fn evaluate_site(&self, site: &Ad4Site) -> Result<Ad4GridEvaluation, EvalError> {
        if !site.position.is_finite() || !site.charge.is_finite() {
            return Err(EvalError::NonFinite("AD4 grid query"));
        }
        let Some(type_index) = self.probe_types.iter().position(|&t| t == site.atom_type) else {
            return Err(EvalError::InvalidInput(
                "AD4 atom type was not built into the grid",
            ));
        };
        let (min, max) = self.bounds();
        let p = site.position;
        if p.x < min.x || p.y < min.y || p.z < min.z || p.x > max.x || p.y > max.y || p.z > max.z {
            return Err(EvalError::OutOfDomain("AD4 grid query outside the grid"));
        }
        let local = [
            (p.x - self.origin.x) / self.spacing,
            (p.y - self.origin.y) / self.spacing,
            (p.z - self.origin.z) / self.spacing,
        ];
        let mut cell = [0_usize; 3];
        let mut fraction = [0.0; 3];
        for axis in 0..3 {
            let last_cell = (self.nodes[axis] - 2) as f64;
            let index = local[axis].floor().clamp(0.0, last_cell);
            fraction[axis] = (local[axis] - index).clamp(0.0, 1.0);
            cell[axis] = index as usize;
        }
        let q = site.charge;
        let (a, ga) = self.interpolate(&self.affinity[type_index], cell, fraction);
        let (e, ge) = self.interpolate(&self.elec, cell, fraction);
        let (d, gd) = self.interpolate(&self.desolv, cell, fraction);
        let energy = a + q * e + q.abs() * d;
        let gradient = ga + ge * q + gd * q.abs();
        if !energy.is_finite() || !gradient.is_finite() {
            return Err(EvalError::NonFinite("AD4 grid energy or gradient"));
        }
        Ok(Ad4GridEvaluation { energy, gradient })
    }

    /// Total energy of `sites` with per-site gradients.
    pub fn evaluate_sites(&self, sites: &[Ad4Site]) -> Result<(f64, Vec<Vec3>), EvalError> {
        let mut total = 0.0;
        let mut gradients = Vec::with_capacity(sites.len());
        for site in sites {
            let value = self.evaluate_site(site)?;
            total += value.energy;
            gradients.push(value.gradient);
        }
        if !total.is_finite() {
            return Err(EvalError::NonFinite("AD4 grid energy"));
        }
        Ok((total, gradients))
    }

    fn interpolate(&self, map: &[f64], cell: [usize; 3], t: [f64; 3]) -> (f64, Vec3) {
        let [nx, ny, _] = self.nodes;
        let basis = |axis: usize, side: usize| if side == 0 { 1.0 - t[axis] } else { t[axis] };
        let slope = [-1.0, 1.0];
        let mut value = 0.0;
        let mut d = [0.0; 3];
        for c in 0..2 {
            for b in 0..2 {
                for a in 0..2 {
                    let corner = map[cell[0] + a + nx * (cell[1] + b + ny * (cell[2] + c))];
                    let (u, v, w) = (basis(0, a), basis(1, b), basis(2, c));
                    value += u * v * w * corner;
                    d[0] += slope[a] * v * w * corner;
                    d[1] += u * slope[b] * w * corner;
                    d[2] += u * v * slope[c] * corner;
                }
            }
        }
        (value, Vec3::new(d[0], d[1], d[2]) * self.spacing.recip())
    }
}

fn node_counts(search_box: &SearchBox, spacing: f64, maps: usize) -> Result<[usize; 3], EvalError> {
    let too_large = EvalError::InvalidInput(
        "grid exceeds the value limit; increase spacing or reduce the search box",
    );
    let size = [search_box.size.x, search_box.size.y, search_box.size.z];
    let mut nodes = [0; 3];
    for (count, extent) in nodes.iter_mut().zip(size) {
        let cells = (extent / spacing).ceil().max(1.0);
        if cells >= ReceptorGrid::MAX_VALUES as f64 {
            return Err(too_large);
        }
        *count = cells as usize + 1;
    }
    match nodes
        .iter()
        .try_fold(maps, |total, &count| total.checked_mul(count))
    {
        Some(total) if total <= ReceptorGrid::MAX_VALUES => Ok(nodes),
        _ => Err(too_large),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn site(x: f64, y: f64, z: f64, atom_type: Ad4AtomType, charge: f64) -> Ad4Site {
        Ad4Site {
            position: Vec3::new(x, y, z),
            atom_type,
            charge,
        }
    }

    fn assert_grids_bit_identical(a: &Ad4ReceptorGrid, b: &Ad4ReceptorGrid) {
        assert_eq!(a.nodes, b.nodes);
        assert_eq!(a.probe_types, b.probe_types);
        assert_eq!(a.affinity.len(), b.affinity.len());
        for (t_idx, (ma, mb)) in a.affinity.iter().zip(&b.affinity).enumerate() {
            assert_eq!(ma.len(), mb.len(), "affinity map {t_idx} length mismatch");
            for (idx, (&va, &vb)) in ma.iter().zip(mb).enumerate() {
                assert_eq!(
                    va.to_bits(),
                    vb.to_bits(),
                    "affinity[{t_idx}][{idx}] differs: {va} vs {vb}"
                );
            }
        }
        assert_eq!(a.elec.len(), b.elec.len());
        for (idx, (&va, &vb)) in a.elec.iter().zip(&b.elec).enumerate() {
            assert_eq!(
                va.to_bits(),
                vb.to_bits(),
                "elec[{idx}] differs: {va} vs {vb}"
            );
        }
        assert_eq!(a.desolv.len(), b.desolv.len());
        for (idx, (&va, &vb)) in a.desolv.iter().zip(&b.desolv).enumerate() {
            assert_eq!(
                va.to_bits(),
                vb.to_bits(),
                "desolv[{idx}] differs: {va} vs {vb}"
            );
        }
    }

    #[test]
    fn new_parallel_matches_serial_bit_for_bit() {
        let profile = Ad4Profile::default();
        // 8.0 / 0.5 + 1 = 17 nodes per axis => 4913 >= 4096 nodes, exercising parallel slabs.
        let search_box = SearchBox::new(Vec3::ZERO, Vec3::new(8.0, 8.0, 8.0)).unwrap();
        let receptor = vec![
            site(5.13, 0.17, -0.41, Ad4AtomType::C, 0.12),
            site(-5.07, 1.11, 0.73, Ad4AtomType::HD, 0.30),
            site(0.21, -5.19, 1.07, Ad4AtomType::OA, -0.42),
            site(1.09, 5.23, -1.13, Ad4AtomType::NA, -0.25),
            site(-1.17, 0.37, 5.09, Ad4AtomType::SA, -0.08),
            site(0.53, -0.61, -5.11, Ad4AtomType::Zn, 0.80),
            site(0.37, 0.29, -0.19, Ad4AtomType::A, 0.05),
        ];
        let probe_types = [
            Ad4AtomType::C,
            Ad4AtomType::HD,
            Ad4AtomType::OA,
            Ad4AtomType::NA,
            Ad4AtomType::A,
            Ad4AtomType::Zn,
        ];

        let serial =
            Ad4ReceptorGrid::new_parallel(&receptor, &search_box, 0.5, &profile, &probe_types, 1)
                .unwrap();
        let clamped_zero =
            Ad4ReceptorGrid::new_parallel(&receptor, &search_box, 0.5, &profile, &probe_types, 0)
                .unwrap();
        let parallel =
            Ad4ReceptorGrid::new_parallel(&receptor, &search_box, 0.5, &profile, &probe_types, 4)
                .unwrap();

        assert!(serial.nodes[0] * serial.nodes[1] * serial.nodes[2] >= 4096);
        assert_grids_bit_identical(&serial, &clamped_zero);
        assert_grids_bit_identical(&serial, &parallel);

        let queries = [
            site(-3.73, 1.19, -2.41, Ad4AtomType::C, 0.15),
            site(0.13, -0.27, 0.41, Ad4AtomType::OA, -0.33),
            site(2.81, 3.17, 1.93, Ad4AtomType::HD, 0.28),
            site(-0.5, 0.0, 2.5, Ad4AtomType::NA, -0.40),
            site(3.99, -3.99, 3.99, Ad4AtomType::Zn, 0.75),
        ];
        for query in &queries {
            let e1 = serial.evaluate_site(query).unwrap();
            let e4 = parallel.evaluate_site(query).unwrap();
            assert_eq!(e1.energy.to_bits(), e4.energy.to_bits());
            assert_eq!(e1.gradient.x.to_bits(), e4.gradient.x.to_bits());
            assert_eq!(e1.gradient.y.to_bits(), e4.gradient.y.to_bits());
            assert_eq!(e1.gradient.z.to_bits(), e4.gradient.z.to_bits());
        }

        // Also verify bit-for-bit equality when the spatial cell list falls back to linear scan.
        let sparse = [
            site(0.37, 0.29, -0.19, Ad4AtomType::C, 0.25),
            site(2056.25, 2056.25, 2056.25, Ad4AtomType::OA, -0.25),
        ];
        let sparse1 = Ad4ReceptorGrid::new_parallel(
            &sparse,
            &search_box,
            0.5,
            &profile,
            &[Ad4AtomType::C],
            1,
        )
        .unwrap();
        let sparse4 = Ad4ReceptorGrid::new_parallel(
            &sparse,
            &search_box,
            0.5,
            &profile,
            &[Ad4AtomType::C],
            4,
        )
        .unwrap();
        assert_grids_bit_identical(&sparse1, &sparse4);
    }

    #[test]
    fn new_parallel_rejects_singular_geometry_and_orders_errors_deterministically() {
        let profile = Ad4Profile::default();
        // Origin is (-4, -4, -4), nodes [17, 17, 17] (4913 >= 4096), spacing 0.5.
        let search_box = SearchBox::new(Vec3::ZERO, Vec3::new(8.0, 8.0, 8.0)).unwrap();
        let types = [Ad4AtomType::C, Ad4AtomType::OA];

        // Exact coincidence on k = 13 slab: (-4 + 4*0.5, -4 + 3*0.5, -4 + 13*0.5) = (-2.0, -2.5, 2.5).
        let on_node = [site(-2.0, -2.5, 2.5, Ad4AtomType::C, 0.1)];
        assert!(matches!(
            Ad4ReceptorGrid::new_parallel(&on_node, &search_box, 0.5, &profile, &types, 1),
            Err(EvalError::SingularGeometry(_))
        ));
        assert!(matches!(
            Ad4ReceptorGrid::new_parallel(&on_node, &search_box, 0.5, &profile, &types, 4),
            Err(EvalError::SingularGeometry(_))
        ));

        // Deterministic lowest-(k, j, i) error ordering across distinct k slabs:
        // Node (i=8, j=8, k=1) is (0.0, 0.0, -3.5); node (i=8, j=8, k=14) is (0.0, 0.0, 3.0).
        // An x-offset of 1e-40 from x=0.0 is representable in f64 (distance > 0) and overflows
        // the LJ 12-6 term to NonFinite rather than SingularGeometry.
        // Case A: SingularGeometry at k = 1 vs NonFinite at k = 14.
        let singular_first = [
            site(0.0, 0.0, -3.5, Ad4AtomType::C, 0.0),
            site(1e-40, 0.0, 3.0, Ad4AtomType::C, 0.0),
        ];
        assert!(matches!(
            Ad4ReceptorGrid::new_parallel(&singular_first, &search_box, 0.5, &profile, &types, 1),
            Err(EvalError::SingularGeometry(_))
        ));
        assert!(matches!(
            Ad4ReceptorGrid::new_parallel(&singular_first, &search_box, 0.5, &profile, &types, 4),
            Err(EvalError::SingularGeometry(_))
        ));

        // Case B: NonFinite at k = 1 vs SingularGeometry at k = 14.
        let nonfinite_first = [
            site(1e-40, 0.0, -3.5, Ad4AtomType::C, 0.0),
            site(0.0, 0.0, 3.0, Ad4AtomType::C, 0.0),
        ];
        assert!(matches!(
            Ad4ReceptorGrid::new_parallel(&nonfinite_first, &search_box, 0.5, &profile, &types, 1),
            Err(EvalError::NonFinite(_))
        ));
        assert!(matches!(
            Ad4ReceptorGrid::new_parallel(&nonfinite_first, &search_box, 0.5, &profile, &types, 4),
            Err(EvalError::NonFinite(_))
        ));
    }

    #[test]
    fn wide_plane_exceeding_slab_cap_falls_back_cleanly_and_matches_serial() {
        // One k-plane exceeding ~16 MiB (e.g. [3000, 3000, 2] with 1 probe type =>
        // 27_000_000 f64/plane) or fitting only 1 plane must return None rather than
        // over-allocating a temporary slab beyond MAX_TEMP_SLAB_VALUES.
        assert_eq!(parallel_k_tile_width(3000 * 3000, 3, 2), None);
        assert_eq!(parallel_k_tile_width(500 * 500, 5, 10), None);
        let tile = parallel_k_tile_width(100 * 100, 10, 40).unwrap();
        assert_eq!(tile, 20);
        assert!(tile * (100 * 100) * 10 <= MAX_TEMP_SLAB_VALUES);

        // Live end-to-end check where one k-plane exceeds MAX_TEMP_SLAB_VALUES:
        // [300, 300, 2] with all 22 AD4 probe types (24 maps) => 2_160_000 > 2_097_152 f64/plane.
        let all_types = [
            Ad4AtomType::H,
            Ad4AtomType::HD,
            Ad4AtomType::HS,
            Ad4AtomType::C,
            Ad4AtomType::A,
            Ad4AtomType::N,
            Ad4AtomType::NA,
            Ad4AtomType::NS,
            Ad4AtomType::OA,
            Ad4AtomType::OS,
            Ad4AtomType::F,
            Ad4AtomType::Mg,
            Ad4AtomType::P,
            Ad4AtomType::SA,
            Ad4AtomType::S,
            Ad4AtomType::Cl,
            Ad4AtomType::Ca,
            Ad4AtomType::Mn,
            Ad4AtomType::Fe,
            Ad4AtomType::Zn,
            Ad4AtomType::Br,
            Ad4AtomType::I,
        ];
        let search_box = SearchBox::new(Vec3::ZERO, Vec3::new(299.0, 299.0, 1.0)).unwrap();
        let receptor = [site(0.37, 0.29, 0.19, Ad4AtomType::OA, -0.35)];
        let profile = Ad4Profile::default();
        assert_eq!(
            parallel_k_tile_width(300 * 300, all_types.len() + 2, 2),
            None
        );

        let serial =
            Ad4ReceptorGrid::new_parallel(&receptor, &search_box, 1.0, &profile, &all_types, 1)
                .unwrap();
        let fallback =
            Ad4ReceptorGrid::new_parallel(&receptor, &search_box, 1.0, &profile, &all_types, 4)
                .unwrap();
        assert_eq!(serial.nodes(), [300, 300, 2]);
        assert_eq!(fallback.nodes(), [300, 300, 2]);
        let query = site(2.25, -1.75, 0.10, Ad4AtomType::HD, 0.25);
        let e1 = serial.evaluate_site(&query).unwrap();
        let e4 = fallback.evaluate_site(&query).unwrap();
        assert_eq!(e1.energy.to_bits(), e4.energy.to_bits());
        assert_eq!(e1.gradient.x.to_bits(), e4.gradient.x.to_bits());
        assert_eq!(e1.gradient.y.to_bits(), e4.gradient.y.to_bits());
        assert_eq!(e1.gradient.z.to_bits(), e4.gradient.z.to_bits());
    }
}
