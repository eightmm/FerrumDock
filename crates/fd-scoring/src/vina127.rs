//! Experimental rigid-receptor AutoDock Vina 1.2.7 numerical reference.
//! The upstream fast energy and smooth search force are **different** lookup
//! conventions. Never expose the latter as an analytic `Objective` gradient.
use crate::{
    grid::interpolate,
    grid_binning::ReceptorCellList,
    molecular::{XsSiteTemplate, XS_TYPE_COUNT as N},
    MolecularSystem, ScoringProfileId, VinaPairScorer,
};
use fd_core::{EvalError, Pose, Vec3};
use std::sync::Arc;
pub mod frames;

pub const SPACING: f64 = 0.375;
/// Host limits shared by the CPU reference, resident search and bank replay.
/// A wider group still owns a single final merge, unlike a multi-seed batch.
pub const MAX_CHAINS_PER_SEARCH: usize = 1024;
pub const MAX_BATCH_CHAINS: usize = 4096;
const SCALE: f64 = 32.;
const END: usize = 2048;

// A one-ULP difference in the upper corner changes both the random
// initialization interval and the interpolation derivative in strict search.
fn strict_end(bounds: &crate::SearchBox) -> Vec3 {
    bounds.min_corner() + bounds.size
}

#[test]
fn upper_corner_uses_rounded_lower_plus_span() {
    let bounds =
        crate::SearchBox::new(Vec3::new(0., 0., -24.2445), Vec3::new(20.25, 20.25, 20.25)).unwrap();
    assert_ne!(bounds.max_corner().z, strict_end(&bounds).z);
    assert_eq!((strict_end(&bounds) - bounds.min_corner()).z, 20.25);
}

#[derive(Clone, Copy, Debug)]
pub enum Stage {
    Hunt,
    Save,
    Refine { slope: f64 },
    DirectScore,
    MapScore,
    RawMap,
}

#[derive(Debug, Clone, Default)]
pub struct Evaluation {
    pub inter: f64,
    pub intra: f64,
    pub penalty: f64,
    pub coords: Vec<Vec3>,
    pub atom_forces: Vec<Vec3>,
    pub search_derivative: Vec<f64>,
    scratch: frames::Scratch,
    ordered_total: Option<f64>,
}
impl Evaluation {
    pub fn total(&self) -> f64 {
        self.ordered_total
            .unwrap_or(self.inter + self.intra + self.penalty)
    }
}

#[derive(Clone)]
struct Table(Arc<[(f64, f64)]>);
impl Table {
    fn new(a: u8, b: u8, cpp: bool) -> Result<Self, EvalError> {
        let left = XsSiteTemplate::from_type_id(0, a)?.site_at(Vec3::ZERO);
        let right = XsSiteTemplate::from_type_id(1, b)?.site_at(Vec3::ZERO);
        let scorer = VinaPairScorer::for_profile(ScoringProfileId::Vina);
        let radius = |i: usize| (i as f64 / SCALE).sqrt();
        let mut v = Vec::with_capacity(END + 2);
        for i in 0..=END + 1 {
            v.push((
                scorer.energy_at_distance(ScoringProfileId::Vina, radius(i), &left, &right, cpp)?,
                0.,
            ));
        }
        for i in 1..=END {
            v[i].1 = (v[i + 1].0 - v[i - 1].0) / ((radius(i + 1) - radius(i - 1)) * radius(i));
        }
        Ok(Self(v.into()))
    }
    #[inline]
    fn sample(&self, r2: f64, smooth: bool) -> (f64, f64) {
        if r2 >= 64. {
            return (0., 0.);
        }
        let u = r2 * SCALE;
        let i = u as usize;
        let (e, g) = self.0[i];
        let (f, h) = self.0[i + 1];
        if smooth {
            let t = u - i as f64;
            (e + (f - e) * t, g + (h - g) * t)
        } else {
            ((e + f) * 0.5, 0.)
        }
    }
}
fn curl(e: f64, g: Vec3, cap: f64) -> (f64, Vec3) {
    let scale = if e > 0. && cap.is_finite() {
        cap / (cap + e)
    } else {
        1.
    };
    (e * scale, g * (scale * scale))
}
fn index(a: u8, b: u8) -> usize {
    usize::from(a.min(b)) * N + usize::from(a.max(b))
}

type MapSampler<'a> = dyn Fn(&[Vec3]) -> Result<Vec<(f64, Vec3)>, EvalError> + 'a;

struct PairRow {
    atom: usize,
    neighbors: Vec<(usize, Table)>,
}

/// Centered 0.375 Å maps. Kept distinct from analytic grid caches.
pub struct Reference<'a> {
    system: &'a MolecularSystem,
    tables: Arc<Vec<Option<Table>>>,
    pairs: Arc<[PairRow]>,
    sites: Arc<[XsSiteTemplate]>,
    ranks: Option<Arc<[usize]>>,
    cells: Arc<ReceptorCellList>,
    nodes: [usize; 3],
    values: Arc<Vec<f64>>,
    sampler: Option<Box<MapSampler<'a>>>,
    frames: Option<Arc<frames::Plan>>,
    vina_finalize: bool,
}
impl<'a> Reference<'a> {
    pub fn new(system: &'a MolecularSystem) -> Result<Self, EvalError> {
        Self::with_grid_threads(system, 1)
    }
    /// Assign disjoint node ranges, preserving receptor summation order at
    /// every node. No thread touches a CUDA handle or a sampler.
    pub fn with_grid_threads(
        system: &'a MolecularSystem,
        threads: usize,
    ) -> Result<Self, EvalError> {
        Self::build(system, threads, false)
    }
    /// CPU audit with upstream table arithmetic, atom traversal and absolute MC origins.
    pub fn with_cpp_search(system: &'a MolecularSystem, threads: usize) -> Result<Self, EvalError> {
        Self::build(system, threads, true)
    }
    fn build(system: &'a MolecularSystem, threads: usize, cpp: bool) -> Result<Self, EvalError> {
        if !(1..=64).contains(&threads) {
            return Err(EvalError::InvalidInput(
                "reference grid needs 1..64 threads",
            ));
        }
        system.validate()?;
        if system.scoring_profile() != ScoringProfileId::Vina
            || system.scorer.weights != VinaPairScorer::for_profile(ScoringProfileId::Vina).weights
        {
            return Err(EvalError::InvalidInput("reference requires stock Vina"));
        }
        let size = system.search_box.size;
        let mut nodes = [0; 3];
        let mut count = N;
        for (n, x) in nodes.iter_mut().zip([size.x, size.y, size.z]) {
            let intervals = x / SPACING;
            if !(1.0..=512.).contains(&intervals) || intervals.fract() != 0. {
                return Err(EvalError::InvalidInput("expected centered Vina lattice"));
            }
            *n = intervals as usize + 1;
            count = count
                .checked_mul(*n)
                .ok_or(EvalError::InvalidInput("reference grid overflow"))?;
        }
        if count > 32 * 1024 * 1024 {
            return Err(EvalError::InvalidInput("reference map exceeds 256 MiB"));
        }
        let mut active = [false; N];
        let mut used = [false; N];
        for a in &system.ligand_sites {
            active[a.xs_type_id as usize] = true;
        }
        let positions: Vec<_> = system
            .receptor_sites
            .iter()
            .map(|(p, a)| {
                used[a.xs_type_id as usize] = true;
                *p
            })
            .collect();
        let cells = ReceptorCellList::new(&positions, 8.000001)?;
        let mut tables: Vec<Option<Table>> = (0..N * N).map(|_| None).collect();
        let types: Vec<_> = (0..N).filter(|&i| active[i]).map(|i| i as u8).collect();
        for &a in &types {
            for b in 0..N {
                if used[b] || active[b] {
                    tables[index(a, b as u8)] = Some(Table::new(a, b as u8, cpp)?);
                }
            }
        }
        // Transpose fast samples into [receptor type][distance bin][active XS].
        // Each receptor contribution now reads a single contiguous row.
        let mut fast = vec![Vec::new(); N];
        for (b, row) in fast.iter_mut().enumerate().filter(|(b, _)| used[*b]) {
            row.resize(END * types.len(), 0.);
            for (slot, &ty) in types.iter().enumerate() {
                let table = tables[index(ty, b as u8)].as_ref().unwrap();
                for (i, bin) in row.chunks_exact_mut(types.len()).enumerate() {
                    bin[slot] = table.sample(i as f64 / SCALE, false).0;
                }
            }
        }
        let [nx, ny, nz] = nodes;
        let stride = nx * ny * nz;
        let mut values = vec![0.; count];
        let origin = system.search_box.min_corner();
        let step = if cpp {
            let range = strict_end(&system.search_box) - origin;
            let spans = [range.x, range.y, range.z];
            std::array::from_fn(|axis| 1. / ((nodes[axis] - 1) as f64 / spans[axis]))
        } else {
            [SPACING; 3]
        };
        let build = |begin: usize, mut channels: Vec<&mut [f64]>| -> Result<(), EvalError> {
            let mut near = Vec::new();
            let mut previous = None;
            let width = channels.len();
            for local in 0..channels[0].len() {
                let k = begin + local;
                let pos = origin
                    + Vec3::new(
                        (k % nx) as f64 * step[0],
                        ((k / nx) % ny) as f64 * step[1],
                        (k / (nx * ny)) as f64 * step[2],
                    );
                // Consecutive x nodes share a sorted candidate superset. Refresh
                // on every row, cell transition and worker's first partial row.
                let cell = cells.cell_of(pos)?;
                if k.is_multiple_of(nx) || previous != Some(cell) {
                    cells.grid_row_candidates(cell, pos, &mut near);
                    previous = Some(cell);
                }
                let mut sums = [0.; N];
                for &i in &near {
                    let (p, s) = &system.receptor_sites[i as usize];
                    let r2 = (*p - pos).norm_sq();
                    if r2 >= 64. {
                        continue;
                    }
                    let start = (r2 * SCALE) as usize * width;
                    let bin = &fast[s.xs_type_id as usize][start..start + width];
                    for (sum, value) in sums.iter_mut().zip(bin) {
                        *sum += value;
                    }
                }
                for (channel, sum) in channels.iter_mut().zip(sums) {
                    channel[local] = sum;
                }
            }
            Ok(())
        };
        let width = stride.div_ceil(threads);
        let mut parts: Vec<Vec<_>> = (0..stride.div_ceil(width))
            .map(|_| Vec::with_capacity(types.len()))
            .collect();
        for (ty, grid) in values.chunks_exact_mut(stride).enumerate() {
            if active[ty] {
                for (part, range) in parts.iter_mut().zip(grid.chunks_mut(width)) {
                    part.push(range);
                }
            }
        }
        std::thread::scope(|scope| -> Result<(), EvalError> {
            let mut workers = Vec::new();
            let mut parts = parts.into_iter().enumerate();
            let (_, first) = parts.next().unwrap();
            for (i, part) in parts {
                let build = &build;
                workers.push(
                    std::thread::Builder::new()
                        .spawn_scoped(scope, move || build(i * width, part))
                        .map_err(|_| {
                            EvalError::InvalidInput("reference grid worker unavailable")
                        })?,
                );
            }
            build(0, first)?;
            for w in workers {
                w.join()
                    .map_err(|_| EvalError::InvalidInput("reference grid worker failed"))??;
            }
            Ok(())
        })?;
        // Reorder only private traversal arrays, never coordinate or output identity.
        let mut sites = system.ligand_sites.clone();
        let mut indices = system.intra_pairs.clone();
        let mut frames = None;
        let mut ranks = None;
        if cpp {
            let plan = frames::Plan::new(&system.kinematics)?;
            let rank = plan.atom_ranks(system.kinematics.reference_coords().len())?;
            sites.sort_unstable_by_key(|s| rank[s.atom_index]);
            let mut slot = vec![0; rank.len()];
            for (i, s) in sites.iter().enumerate() {
                slot[s.atom_index] = i;
            }
            let remap = |i: usize| slot[system.ligand_sites[i].atom_index];
            for pair in &mut indices {
                let (a, b) = (remap(pair.0), remap(pair.1));
                *pair = (a.min(b), a.max(b));
            }
            indices.sort_unstable();
            frames = Some(Arc::new(plan));
            ranks = Some(Arc::from(rank));
        }
        let pairs = indices
            .chunk_by(|a, b| a.0 == b.0)
            .map(|row| {
                let a = &sites[row[0].0];
                PairRow {
                    atom: a.atom_index,
                    neighbors: row
                        .iter()
                        .map(|&(_, j)| {
                            let b = &sites[j];
                            (
                                b.atom_index,
                                tables[index(a.xs_type_id, b.xs_type_id)]
                                    .as_ref()
                                    .unwrap()
                                    .clone(),
                            )
                        })
                        .collect(),
                }
            })
            .collect();
        Ok(Self {
            system,
            pairs,
            tables: Arc::new(tables),
            cells: Arc::new(cells),
            nodes,
            values: Arc::new(values),
            frames,
            sites: sites.into(),
            ranks,
            vina_finalize: false,
            sampler: None,
        })
    }
    /// Opt in to global_search's retry margin and penalized docking output.
    /// Score-only, map search and standalone optimize are unaffected.
    pub fn with_vina_finalization(mut self) -> Self {
        self.vina_finalize = true;
        self
    }
    pub fn vina_finalization(&self) -> bool {
        self.vina_finalize
    }
    /// CPU-only numerical audit, separate from historical FD kinematics.
    pub fn with_cpp_order(mut self) -> Result<Self, EvalError> {
        if self.sampler.is_some() {
            return Err(EvalError::InvalidInput("C++ ordering requires CPU maps"));
        }
        self.frames = Some(Arc::new(frames::Plan::new(&self.system.kinematics)?));
        Ok(self)
    }
    /// Search-space upper endpoint in the selected arithmetic convention.
    pub fn search_end(&self) -> Vec3 {
        if self.ranks.is_some() {
            strict_end(&self.system.search_box)
        } else {
            self.system.search_box.max_corner()
        }
    }
    pub fn cpp_atom_ranks(&self) -> Option<&[usize]> {
        self.ranks.as_deref()
    }
    pub fn cpp_order(&self) -> bool {
        self.frames.is_some()
    }
    /// Diagnostic map backend. Input uses kinematics order; return one raw
    /// (energy, Cartesian derivative) per ligand site, sampled at clamped XYZ.
    /// Keep box penalty, curl, intra tables and pose projection on the host.
    pub fn with_map_sampler(
        mut self,
        sample: impl Fn(&[Vec3]) -> Result<Vec<(f64, Vec3)>, EvalError> + 'a,
    ) -> Self {
        self.sampler = Some(Box::new(sample));
        self
    }
    /// Share immutable CPU inputs, never a custom sampler or its CUDA context.
    pub fn cpu_worker(&self) -> Result<impl FnOnce() -> Self + Send + 'a, EvalError> {
        if self.sampler.is_some() {
            return Err(EvalError::InvalidInput(
                "parallel CPU chains cannot use a custom sampler",
            ));
        }
        let (system, nodes) = (self.system, self.nodes);
        let (tables, cells, values) =
            (self.tables.clone(), self.cells.clone(), self.values.clone());
        let pairs = self.pairs.clone();
        let frames = self.frames.clone();
        let (sites, ranks) = (self.sites.clone(), self.ranks.clone());
        let vina_finalize = self.vina_finalize;
        Ok(move || Self {
            vina_finalize,
            frames,
            sites,
            ranks,
            system,
            pairs,
            nodes,
            tables,
            cells,
            values,
            sampler: None,
        })
    }
    pub fn system(&self) -> &MolecularSystem {
        self.system
    }
    /// Table for the resident search ABI, indexed by the two stock XS types.
    pub fn smooth_table(&self, a: u8, b: u8) -> Option<&[(f64, f64)]> {
        if usize::from(a.max(b)) >= N {
            return None;
        }
        self.tables[index(a, b)]
            .as_ref()
            .map(|table| table.0.as_ref())
    }
    /// Explicit research arm: round only map storage. CPU validation and
    /// search see the same lattice; direct scoring and lookup tables stay FP64.
    pub fn with_f32_maps(mut self) -> Result<Self, EvalError> {
        if self.sampler.is_some() {
            return Err(EvalError::InvalidInput("cannot round custom map sampler"));
        }
        for v in Arc::make_mut(&mut self.values) {
            *v = f64::from(*v as f32);
            if !v.is_finite() {
                return Err(EvalError::NonFinite("FP32 map"));
            }
        }
        Ok(self)
    }
    pub fn map_values(&self) -> &[f64] {
        &self.values
    }
    pub fn evaluate(&self, pose: &Pose, stage: Stage) -> Result<Evaluation, EvalError> {
        let mut result = Evaluation::default();
        self.evaluate_into(pose, stage, &mut result)?;
        Ok(result)
    }
    /// Reuse an independent trial buffer. All fields are overwritten on
    /// success; a failed evaluation must not be consumed.
    pub fn evaluate_into(
        &self,
        pose: &Pose,
        stage: Stage,
        result: &mut Evaluation,
    ) -> Result<(), EvalError> {
        self.evaluate_impl(pose, stage, result, false)
    }
    /// Only for the reference optimizer. In the cpp-search chart translation
    /// is an absolute origin until the optimizer returns a public pose.
    pub fn evaluate_search_into(
        &self,
        pose: &Pose,
        stage: Stage,
        result: &mut Evaluation,
    ) -> Result<(), EvalError> {
        self.evaluate_impl(pose, stage, result, self.ranks.is_some())
    }
    fn evaluate_impl(
        &self,
        pose: &Pose,
        stage: Stage,
        result: &mut Evaluation,
        absolute: bool,
    ) -> Result<(), EvalError> {
        let sys = self.system;
        let kin = &sys.kinematics;
        let coords = &mut result.coords;
        coords.resize(kin.reference_coords().len(), Vec3::ZERO);
        // A rejected line-search trial can translate by many orders more
        // than the box width. Once a coordinate ULP approaches the axis
        // tolerance, world-frame subtraction can collapse a valid bond.
        // Evaluate translation-invariant terms in the untranslated frame;
        // never change the position seen by the maps or the wall penalty.
        let local = if let Some(plan) = &self.frames {
            plan.apply(pose, absolute, coords, &mut result.scratch)?;
            None
        } else if pose.translation.norm() * f64::EPSILON >= 1e-6 {
            let mut relative = pose.clone();
            relative.translation = Vec3::ZERO;
            let mut positions = vec![Vec3::ZERO; coords.len()];
            kin.apply_pose(&relative, &mut positions)?;
            for (world, &p) in coords.iter_mut().zip(&positions) {
                *world = p + pose.translation;
            }
            Some((relative, positions))
        } else {
            kin.apply_pose(pose, coords)?;
            None
        };
        let (internal_pose, internal_coords) = local
            .as_ref()
            .map_or((pose, coords.as_slice()), |(p, x)| (p, x.as_slice()));
        let forces = &mut result.atom_forces;
        forces.resize(coords.len(), Vec3::ZERO);
        if coords.len() != sys.ligand_sites.len() {
            forces.fill(Vec3::ZERO);
        }
        let (mut inter, mut intra, mut penalty) = (0., 0., 0.);
        let smooth = matches!(stage, Stage::Hunt | Stage::Save | Stage::Refine { .. });
        let cap = match stage {
            Stage::Hunt => 10.,
            Stage::RawMap => f64::INFINITY,
            _ => 1000.,
        };
        let slope = match stage {
            Stage::Refine { slope } => slope,
            _ => 1e6,
        };
        if !slope.is_finite() || slope <= 0. {
            return Err(EvalError::InvalidInput("invalid box slope"));
        }
        let direct = matches!(stage, Stage::Refine { .. } | Stage::DirectScore);
        let samples = if let (false, Some(sample)) = (direct, &self.sampler) {
            let data = sample(coords)?;
            if data.len() != sys.ligand_sites.len()
                || data.iter().any(|(e, g)| !e.is_finite() || !g.is_finite())
            {
                return Err(EvalError::InvalidInput("invalid reference map response"));
            }
            Some(data)
        } else {
            None
        };
        if self.cpp_order() && self.sampler.is_some() {
            return Err(EvalError::InvalidInput("incompatible map sampler"));
        }
        let mut ordered = 0.;
        let lo = sys.search_box.min_corner();
        let range = self.search_end() - lo;
        let factor = [range.x, range.y, range.z];
        let factor: [f64; 3] = std::array::from_fn(|i| (self.nodes[i] - 1) as f64 / factor[i]);
        let mut near = Vec::new();
        for (slot, site) in self.sites.iter().enumerate() {
            let atom = site.atom_index;
            let raw = coords[atom];
            if self.cpp_order() && !direct {
                let delta = raw - lo;
                let lattice = [
                    delta.x * factor[0],
                    delta.y * factor[1],
                    delta.z * factor[2],
                ];
                let (e, [x, y, z]) = crate::grid::interpolate_lattice::<true>(
                    &self.values,
                    self.nodes,
                    site.xs_type_id,
                    lattice,
                );
                let (e, v) = curl(e, Vec3::new(x, y, z), cap);
                let mut miss = 0.;
                let mut g = [v.x, v.y, v.z];
                for a in 0..3 {
                    let u = lattice[a];
                    let high = (self.nodes[a] - 1) as f64;
                    if u < 0. {
                        miss += -u * (1. / factor[a]);
                        g[a] = -slope;
                    } else if u >= high {
                        miss += (u - high) * (1. / factor[a]);
                        g[a] = slope;
                    } else {
                        g[a] *= factor[a];
                    }
                }
                inter += e;
                penalty += slope * miss;
                ordered += e + slope * miss;
                forces[atom] = Vec3::new(g[0], g[1], g[2]);
                continue;
            }
            let p = sys.search_box.clamp(raw);
            let offset = raw - p;
            let (e, g) = if let Some(data) = &samples {
                data[slot]
            } else if direct {
                self.cells.neighbors_into(p, &mut near)?;
                let mut e = 0.;
                let mut g = Vec3::ZERO;
                for &i in &near {
                    let (r, b) = &sys.receptor_sites[i as usize];
                    let d = p - *r;
                    let (v, scale) = self.tables[index(site.xs_type_id, b.xs_type_id)]
                        .as_ref()
                        .unwrap()
                        .sample(d.norm_sq(), smooth);
                    e += v;
                    g = g + d * scale;
                }
                (e, g)
            } else {
                let (e, [x, y, z]) = interpolate(
                    &self.values,
                    self.nodes,
                    site.xs_type_id,
                    p - sys.search_box.min_corner(),
                    SPACING,
                );
                (e, Vec3::new(x, y, z) * (1. / SPACING))
            };
            let (e, g) = curl(e, g, cap);
            inter += e;
            let wall = slope * (offset.x.abs() + offset.y.abs() + offset.z.abs());
            penalty += wall;
            if self.cpp_order() {
                ordered += e + wall;
            }
            // non_cache.cpp adds the slope to the clamped probe force;
            // grid.cpp instead replaces the out-of-bounds component.
            let axis = |v: f64, d: f64| {
                if d == 0. {
                    v
                } else if direct {
                    v + slope * d.signum()
                } else {
                    slope * d.signum()
                }
            };
            forces[atom] = Vec3::new(
                axis(g.x, offset.x),
                axis(g.y, offset.y),
                axis(g.z, offset.z),
            );
        }
        if !matches!(stage, Stage::RawMap) {
            for row in self.pairs.iter() {
                let origin = internal_coords[row.atom];
                let mut force = forces[row.atom];
                for &(j, ref table) in &row.neighbors {
                    let d = origin - internal_coords[j];
                    let r2 = d.norm_sq();
                    if r2 >= 64. {
                        continue;
                    }
                    let (e, scale) = table.sample(r2, smooth);
                    let (e, g) = curl(e, d * scale, cap);
                    intra += e;
                    force = force + g;
                    forces[j] = forces[j] - g;
                }
                forces[row.atom] = force;
            }
        }
        let search_derivative = &mut result.search_derivative;
        search_derivative.resize(pose.dof(), 0.);
        if smooth {
            if let Some(plan) = &self.frames {
                plan.project(coords, forces, search_derivative, &mut result.scratch);
            } else {
                kin.project_gradient(internal_pose, internal_coords, forces, search_derivative)?;
            }
        } else {
            search_derivative.fill(0.);
        }
        if !(inter + intra + penalty).is_finite()
            || !search_derivative.iter().all(|v| v.is_finite())
        {
            return Err(EvalError::NonFinite("reference evaluation"));
        }
        result.inter = inter;
        result.intra = intra;
        result.penalty = penalty;
        result.ordered_total = self.cpp_order().then_some(ordered + intra);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn separate_fast_and_smooth() {
        let t = Table::new(0, 0, false).unwrap();
        let r = 9.;
        assert_eq!(t.sample(r, false).0, t.sample(r + 0.01, false).0);
        assert_ne!(t.sample(r, true).0, t.sample(r + 0.01, true).0);
        assert_eq!(t.sample(64., true), (0., 0.));
        assert_eq!(t.sample(0., true).1, 0.);
        assert_eq!(
            curl(10., Vec3::new(4., 0., 0.), 10.),
            (5., Vec3::new(1., 0., 0.))
        );
    }
}
