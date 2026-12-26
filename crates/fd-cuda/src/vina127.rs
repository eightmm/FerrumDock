//! Experimental Vina 1.2.7 map search. One block per chain, one launch per batch.
//! The caller supplies post-initialization MT words and owns finalization.
use crate::{vina127_abi::*, CudaBuffer, CudaError, CudaEvent, CudaSession, CudaStream};
use fd_core::{Pose, UnitQuaternion, Vec3};
use fd_scoring::vina127::{Reference, Stage, MAX_BATCH_CHAINS, MAX_CHAINS_PER_SEARCH, SPACING};
use CudaError::InvalidInput as Bad;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mapping {
    Warp,
    /// One grid warp plus seven pair stripes; changes reduction order.
    Pairs,
    /// Two concurrent Armijo scales with serial first-passing selection.
    Trials,
    /// Two trial groups, each one grid warp and two pair stripes.
    Combined,
}
impl Mapping {
    /// Resolve this entry on the session owner, allowing CPU map preparation
    /// to overlap the driver's first module load. No work is launched.
    pub fn preload(self, session: &CudaSession) -> Result<(), CudaError> {
        session.context.function(self.symbol()).map(drop)
    }
    pub fn speculative(self) -> bool {
        matches!(self, Self::Trials | Self::Combined)
    }
    pub(crate) fn symbol(self) -> &'static str {
        match self {
            Self::Warp => "fd_vina127_chain_f64",
            _ => "fd_vina127_coop_f64",
        }
    }
    pub(crate) fn threads(self) -> u32 {
        match self {
            Self::Warp => 32,
            Self::Pairs => 256,
            Self::Trials => 64,
            Self::Combined => 192,
        }
    }
}
pub struct SearchResult {
    pub banks: Vec<Vec<(Pose, f64)>>,
    pub accepted: usize,
    pub extra_solves: usize,
    /// Physical evaluations, including unused speculative trials.
    pub calls: usize,
    /// Second scales evaluated in parallel. A subset is actually selected.
    pub speculative: usize,
    /// Second scales discarded because the first passed Armijo.
    pub unused: usize,
    pub kernel_ms: f32,
    pub allocated_bytes: usize,
    pub trials: Vec<Pose>,
    pub max_energy_error: f64,
    pub max_gradient_error: f64,
}
fn xyz(p: Vec3) -> V {
    [p.x, p.y, p.z]
}
/// A contiguous group of chains owned by a single ligand. Groups need not
/// share a grid, size, or step count. All use stock Vina tables.
pub struct Task<'a> {
    pub model: &'a Reference<'a>,
    pub heavy: &'a [usize],
    pub starts: &'a [(Pose, [u32; 624])],
    pub steps: usize,
}
// Only materialize touched channels and pair tables. A repeated model or
// identical receptor channel can share its immutable device slice. Never
// deduplicate based on the XS id alone.
#[derive(Default)]
struct Packed<'a> {
    tables: Vec<f64>,
    table_ids: std::collections::BTreeMap<(u8, u8), usize>,
    channels: Vec<(u8, usize, &'a [f64])>,
    values: usize,
}
impl<'a> Packed<'a> {
    fn channel(&mut self, ty: u8, grid: &'a [f64]) -> u32 {
        for &(key, base, data) in &self.channels {
            if key == ty && (std::ptr::eq(grid, data) || grid == data) {
                return base as u32;
            }
        }
        let base = self.values;
        self.channels.push((ty, base, grid));
        self.values += grid.len();
        base as u32
    }
}
fn pack<'a>(
    model: &'a Reference<'_>,
    heavy: &[usize],
    steps: usize,
    packed: &mut Packed<'a>,
) -> Result<Model, CudaError> {
    let sys = model.system();
    let k = &sys.kinematics;
    let n = k.reference_coords().len();
    let nt = k.joints().len();
    if !(1..=ATOMS).contains(&n)
        || nt > TORS
        || sys.ligand_sites.len() > n
        || sys.intra_pairs.len() > PAIRS
        || heavy.is_empty()
        || heavy.windows(2).any(|a| a[0] >= a[1])
        || heavy.iter().any(|&i| i >= n)
        || !(1..=105 * (50 + n + 10 * (6 + nt))).contains(&steps)
    {
        return Err(Bad("unsupported Vina reference chain shape"));
    }
    let mut m = Model {
        atoms: n as u32,
        tors: nt as u32,
        sites: sys.ligand_sites.len() as u32,
        pairs: sys.intra_pairs.len() as u32,
        nodes: xyz(sys.search_box.size).map(|a| (a / SPACING) as u32 + 1),
        steps: steps as u32,
        origin: xyz(sys.search_box.min_corner()),
        pivot: xyz(k.pivot_ref()),
        xyz: [[0.; 3]; ATOMS],
        heavy: heavy.iter().fold(0, |b, &i| b | (1 << i)),
        moving: [0; TORS],
        axes: [[0; 2]; TORS],
        site: [[u32::MAX, 0]; ATOMS],
        neighbors: [[0; ATOMS]; ATOMS],
        table_count: 0,
        flags: 0,
    };
    for (i, &p) in k.reference_coords().iter().enumerate() {
        m.xyz[i] = xyz(p);
    }
    for (j, a) in k.joints().iter().enumerate() {
        m.axes[j] = [a.parent_atom as u32, a.child_atom as u32];
        m.moving[j] = a.moving_atoms.iter().fold(0, |b, &i| b | (1 << i));
    }
    let size = m.nodes.iter().fold(1usize, |v, &n| v * n as usize);
    if model.map_values().len() != size * TYPES {
        return Err(Bad("Vina map length"));
    }
    let mut offsets = [None; TYPES];
    for a in &sys.ligand_sites {
        let ty = a.xs_type_id as usize;
        if a.atom_index >= n || ty >= TYPES {
            return Err(Bad("invalid Vina site"));
        }
        m.site[a.atom_index][0] = *offsets[ty].get_or_insert_with(|| {
            packed.channel(
                a.xs_type_id,
                &model.map_values()[ty * size..(ty + 1) * size],
            )
        });
    }
    for &(a, b) in &sys.intra_pairs {
        let l = sys.ligand_sites[a].atom_index;
        let r = sys.ligand_sites[b].atom_index;
        let (x, y) = (
            sys.ligand_sites[a].xs_type_id,
            sys.ligand_sites[b].xs_type_id,
        );
        let next = packed.table_ids.len();
        let t = *packed.table_ids.entry((x.min(y), x.max(y))).or_insert(next);
        for (i, j) in [(l, r), (r, l)] {
            let degree = &mut m.site[i][1];
            if *degree as usize >= ATOMS - 1 {
                return Err(Bad("Vina adjacency overflow"));
            }
            m.neighbors[*degree as usize][i] = (t * ATOMS + j) as u32;
            *degree += 1;
        }
        if t == next {
            let tab = model
                .smooth_table(x, y)
                .ok_or(Bad("missing reference pair table"))?;
            if tab.len() != TABLE / 2 {
                return Err(Bad("reference pair table length"));
            }
            packed.tables.extend(tab.iter().flat_map(|&(e, g)| [e, g]));
        }
    }
    Ok(m)
}
fn unpack(s: &State, nt: usize) -> Result<Pose, CudaError> {
    let [w, x, y, z] = s.q;
    let [a, b, c] = s.t;
    if (w * w + x * x + y * y + z * z - 1.).abs() > 1e-10 {
        return Err(Bad("invalid Vina device rotation"));
    }
    let p = Pose {
        translation: Vec3::new(a, b, c),
        orientation: UnitQuaternion::new_normalized(w, x, y, z)
            .map_err(|_| Bad("invalid Vina quaternion"))?,
        torsions: s.angles[..nt].to_vec(),
    };
    p.validate().map_err(|_| Bad("invalid resident pose"))?;
    Ok(p)
}
/// Synchronous, same owner thread. The device never dereferences host data.
/// Validation replays one first trial per chain, outside the search budget.
pub fn search(
    session: &CudaSession,
    model: &Reference<'_>,
    heavy: &[usize],
    starts: &[(Pose, [u32; 624])],
    steps: usize,
) -> Result<SearchResult, CudaError> {
    Ok(search_batch(
        session,
        &[Task {
            model,
            heavy,
            starts,
            steps,
        }],
        false,
    )?
    .remove(0))
}

/// Results retain input task order. `kernel_ms` and `allocated_bytes` are
/// shared batch metrics, never sum them over tasks. Mixed mode requires
/// `Reference::with_f32_maps()` so independent replay uses the same lattice.
pub fn search_batch(
    session: &CudaSession,
    tasks: &[Task<'_>],
    mixed: bool,
) -> Result<Vec<SearchResult>, CudaError> {
    search_batch_mapped(session, tasks, mixed, Mapping::Warp)
}
/// Explicit experimental mappings. No automatic substitution on failure.
pub fn search_batch_mapped(
    session: &CudaSession,
    tasks: &[Task<'_>],
    mixed: bool,
    mapping: Mapping,
) -> Result<Vec<SearchResult>, CudaError> {
    search_with_archive(session, tasks, mixed, mapping, ArchivePolicy::Reference)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchivePolicy {
    Reference,
    /// Non-reference experiment: only run Save on a new apparent best.
    BestOnly,
}

pub fn search_with_archive(
    session: &CudaSession,
    tasks: &[Task<'_>],
    mixed: bool,
    mapping: Mapping,
    archive: ArchivePolicy,
) -> Result<Vec<SearchResult>, CudaError> {
    let best_only = archive == ArchivePolicy::BestOnly;
    if !(1..=128).contains(&tasks.len())
        || tasks
            .iter()
            .any(|t| t.model.cpp_order() || !(1..=MAX_CHAINS_PER_SEARCH).contains(&t.starts.len()))
    {
        return Err(Bad("invalid Vina batch shape"));
    }
    let chains: usize = tasks.iter().map(|t| t.starts.len()).sum();
    // Count a shared Arc lattice once, but never conflate separately allocated maps.
    let mut seen = std::collections::BTreeSet::new();
    let values: usize = tasks
        .iter()
        .map(|t| t.model.map_values())
        .filter(|v| seen.insert((v.as_ptr(), v.len())))
        .map(<[f64]>::len)
        .sum();
    if chains > MAX_BATCH_CHAINS || values > 64 * 1024 * 1024 {
        return Err(Bad("Vina batch exceeds chain or map limit"));
    }
    let mut models = Vec::with_capacity(tasks.len());
    let mut rows = Vec::with_capacity(chains);
    let mut packed = Packed::default();
    for (index, t) in tasks.iter().enumerate() {
        let mut m = pack(t.model, t.heavy, t.steps, &mut packed)?;
        m.flags = (u32::from(mixed) * MIXED_MAPS) | (u32::from(best_only) * BEST_ONLY);
        let nt = m.tors as usize;
        models.push(m);
        for (p, words) in t.starts {
            if p.torsions.len() != nt || p.validate().is_err() || words.iter().all(|&w| w == 0) {
                return Err(Bad("invalid reference starting state"));
            }
            let mut pose = State {
                t: xyz(p.translation),
                q: p.orientation.as_array(),
                ..State::default()
            };
            pose.angles[..nt].copy_from_slice(&p.torsions);
            rows.push(Start {
                pose,
                words: *words,
                model: index as u64,
            });
        }
    }
    let Packed {
        mut tables,
        values,
        channels,
        ..
    } = packed;
    if tables.is_empty() {
        tables.resize(TABLE, 0.);
    }
    for m in &mut models {
        m.table_count = (tables.len() / TABLE) as u32;
    }
    let ctx = &session.context;
    let function = ctx.function(mapping.symbol())?;
    let stream = CudaStream::create(ctx.clone())?;
    let begin = CudaEvent::create(ctx.clone())?;
    let end = CudaEvent::create(ctx.clone())?;
    let config = CudaBuffer::alloc(ctx.clone(), models.len())?;
    let map = CudaBuffer::alloc(ctx.clone(), if mixed { 1 } else { values })?;
    let small = CudaBuffer::alloc(ctx.clone(), if mixed { values } else { 1 })?;
    let pairs = CudaBuffer::alloc(ctx.clone(), tables.len())?;
    let input = CudaBuffer::alloc(ctx.clone(), chains)?;
    let output = CudaBuffer::alloc(ctx.clone(), chains)?;
    let mut banks = vec![Bank::default(); chains];
    for (_, base, values) in channels {
        if mixed {
            let data: Vec<f32> = values.iter().map(|&v| v as f32).collect();
            if data
                .iter()
                .zip(values)
                .any(|(&x, &y)| !x.is_finite() || f64::from(x) != y)
            {
                return Err(Bad("mixed Vina search requires rounded maps"));
            }
            small.copy_from_slice_at(base, &data)?;
        } else {
            map.copy_from_slice_at(base, values)?;
        }
    }
    pairs.copy_from_slice(&tables)?;
    output.copy_from_slice(&banks)?;
    if let Err(err) = function
        .launch_vina127(
            &stream, &begin, &models, &rows, &map, &small, &pairs, &input, &output, &config,
            mapping,
        )
        .and_then(|_| end.record(&stream))
        .and_then(|_| stream.synchronize())
    {
        stream.drain();
        return Err(err);
    }
    output.copy_to_slice(&mut banks)?;
    let mut results = Vec::with_capacity(tasks.len());
    let mut banks = banks.into_iter();
    for t in tasks {
        let model = t.model;
        let nt = model.system().kinematics.joints().len();
        let mut result = SearchResult {
            banks: Vec::new(),
            accepted: 0,
            extra_solves: 0,
            calls: 0,
            speculative: 0,
            unused: 0,
            kernel_ms: begin.elapsed_ms(&end)?,
            allocated_bytes: size_of::<Model>() * models.len()
                + 4 * small.len()
                + 8 * (tables.len() + map.len())
                + chains * (size_of::<Start>() + size_of::<Bank>()),
            trials: Vec::new(),
            max_energy_error: 0.,
            max_gradient_error: 0.,
        };
        for b in banks.by_ref().take(t.starts.len()) {
            if b.status != 0
                || b.completed as usize != t.steps
                || !(1..=MODES).contains(&(b.len as usize))
                || (best_only && b.len != 1)
                || b.saves < b.len
                || b.saves > b.accepted
                || b.accepted > b.completed
                || b.unused > b.speculative
                || (!mapping.speculative() && b.speculative != 0)
                || b.calls < b.completed + b.saves
                // Each solve starts with one evaluation. Speculative line
                // searches issue full pairs through the tenth trial.
                || (mapping.speculative() && u64::from(b.calls-b.completed-b.saves)!=2*u64::from(b.speculative))
                || b.calls
                    > (b.completed + b.saves)
                        * (1 + 10
                            * ((25 + model.system().kinematics.reference_coords().len() as u32)
                                / 3))
            {
                return Err(Bad("incomplete resident Vina chain"));
            }
            let trial = unpack(&b.trial, nt)?;
            let e = model
                .evaluate(&trial, Stage::Hunt)
                .map_err(|_| Bad("invalid first Hunt probe"))?;
            let error = (e.total() - b.initial).abs();
            if !error.is_finite() || error > 1e-6 + 1e-12 * e.total().abs() {
                return Err(Bad("resident Hunt energy mismatch"));
            }
            result.max_energy_error = result.max_energy_error.max(error);
            for (&a, v) in e.search_derivative.iter().zip(b.gradient) {
                let error = (a - v).abs();
                if !error.is_finite() || error > 1e-6 + 1e-12 * a.abs() {
                    return Err(Bad("resident Hunt gradient mismatch"));
                }
                result.max_gradient_error = result.max_gradient_error.max(error);
            }
            result.trials.push(trial);
            result.accepted += b.accepted as usize;
            result.extra_solves += b.saves as usize;
            result.calls += b.calls as usize;
            result.speculative += b.speculative as usize;
            result.unused += b.unused as usize;
            let mut bank = Vec::new();
            for i in 0..b.len as usize {
                if !b.energies[i].is_finite() || (i > 0 && b.energies[i] < b.energies[i - 1]) {
                    return Err(Bad("invalid Vina bank energy"));
                }
                bank.push((unpack(&b.poses[i], nt)?, b.energies[i]));
            }
            result.banks.push(bank);
        }
        results.push(result);
    }
    Ok(results)
}
