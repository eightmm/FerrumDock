//! FD-010/FD-011 integration tests: multi-GPU pool and cross-ligand batching.
//!
//! CPU tests need no GPU. `#[ignore]` tests run live on ordinal 0 against the
//! prepared `3ptb`, `1stp` and `10gs` fixtures; serialize them with `flock`.
//! The fixture/CPU-reference helpers below are copied from
//! `examples/fd009_optimizer_bench.rs` (integration tests cannot import
//! examples).
#![allow(dead_code)]
#![cfg(all(target_os = "linux", target_pointer_width = "64"))]

use fd_cuda::cross_ligand::{
    plan_buckets, run_plan, solve_on_device, BatchMode, BatchReport, BucketSpec, LigandRequest,
};
use fd_cuda::multi_gpu::{
    AffinityExecutor, AffinityPolicy, AffinityTask, CudaDeviceWorker, DeviceExecutor,
    DeviceMemoryBudget, DeviceStatus, FailureKind, GridDemand, GridKey, MultiGpuConfig,
    MultiGpuError, MultiGpuPool, PartitionMode, TaskError,
};
use fd_cuda::GpuReceptorGrid;
use fd_cuda::{
    probe_cuda_devices, CudaLocalOptimizerVariant, CudaScoringProfile, CudaSession, FdAtomSiteF32,
    FdGridHeaderF32, FdIntraPairU32, FdLigandAtomTemplateF32, FdLocalOptAtomF32,
    LocalOptLigandDesc, LocalOptOptions, LocalOptPoseF32, LocalOptVariantParams, TorsionJointDesc,
    FD_NO_XS_TYPE,
};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f64::consts::{PI, TAU};
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Mutex};
use std::time::{Duration, Instant};

const GRID_SPACING: f64 = 0.375;
const BOX_PENALTY_STIFFNESS: f64 = 1000.0;
const VINA_CUTOFF: f64 = 8.0;
const OPT_REPEATS: usize = 3;
const PROFILES: [CudaScoringProfile; 2] = [CudaScoringProfile::Vina, CudaScoringProfile::Vinardo];

// ---------------------------------------------------------------------------
// Fixture parsing helpers (same logic as `fd005_profile.rs`).
// ---------------------------------------------------------------------------

/// `(radius_angstrom, hydrophobic, donor, acceptor)` matching `fd_scoring::XS_PROBE_PARAMETERS`.
const XS_PROBE_PARAMETERS: [(f64, bool, bool, bool); 19] = [
    (1.9, true, false, false),  // 0: C_H
    (1.9, false, false, false), // 1: C_P
    (1.8, false, false, false), // 2: N_P
    (1.8, false, true, false),  // 3: N_D
    (1.8, false, false, true),  // 4: N_A
    (1.8, false, true, true),   // 5: N_DA
    (1.7, false, false, false), // 6: O_P
    (1.7, false, true, false),  // 7: O_D
    (1.7, false, false, true),  // 8: O_A
    (1.7, false, true, true),   // 9: O_DA
    (2.0, false, false, false), // 10: S_P
    (2.1, false, false, false), // 11: P_P
    (1.5, true, false, false),  // 12: F_H
    (1.8, true, false, false),  // 13: Cl_H
    (2.0, true, false, false),  // 14: Br_H
    (2.2, true, false, false),  // 15: I_H
    (2.2, false, false, false), // 16: Si
    (2.3, false, false, false), // 17: At
    (1.2, false, true, false),  // 18: Met_D
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AdType {
    C,
    A,
    N,
    O,
    P,
    S,
    H,
    F,
    I,
    Na,
    Oa,
    Sa,
    Hd,
    Mg,
    Mn,
    Zn,
    Ca,
    Fe,
    Cl,
    Br,
    Si,
    At,
}

impl AdType {
    fn parse(s: &str) -> Self {
        match s {
            "C" => Self::C,
            "A" => Self::A,
            "N" => Self::N,
            "O" => Self::O,
            "P" => Self::P,
            "S" => Self::S,
            "H" => Self::H,
            "F" => Self::F,
            "I" => Self::I,
            "NA" => Self::Na,
            "OA" => Self::Oa,
            "SA" => Self::Sa,
            "HD" => Self::Hd,
            "Mg" => Self::Mg,
            "Mn" => Self::Mn,
            "Zn" => Self::Zn,
            "Ca" => Self::Ca,
            "Fe" => Self::Fe,
            "Cl" => Self::Cl,
            "Br" => Self::Br,
            "Si" => Self::Si,
            "At" => Self::At,
            other => panic!("unsupported AD type: {other:?}"),
        }
    }

    fn is_carbon_or_h(self) -> bool {
        matches!(self, Self::C | Self::A | Self::H | Self::Hd)
    }

    fn is_hydrogen(self) -> bool {
        matches!(self, Self::H | Self::Hd)
    }
}

fn assign_xs_type_id(ad: AdType, has_hetero: bool, has_hd: bool) -> Option<u32> {
    match ad {
        AdType::C | AdType::A => Some(if has_hetero { 1 } else { 0 }),
        AdType::N => Some(if has_hd { 3 } else { 2 }),
        AdType::Na => Some(if has_hd { 5 } else { 4 }),
        AdType::O => Some(if has_hd { 7 } else { 6 }),
        AdType::Oa => Some(if has_hd { 9 } else { 8 }),
        AdType::S | AdType::Sa => Some(10),
        AdType::P => Some(11),
        AdType::F => Some(12),
        AdType::Cl => Some(13),
        AdType::Br => Some(14),
        AdType::I => Some(15),
        AdType::Si => Some(16),
        AdType::At => Some(17),
        AdType::Mg | AdType::Mn | AdType::Zn | AdType::Ca | AdType::Fe => Some(18),
        AdType::H | AdType::Hd => None,
    }
}

#[derive(Clone, Copy, Debug)]
struct Vec3 {
    x: f64,
    y: f64,
    z: f64,
}

impl Vec3 {
    const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }

    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    fn norm_sq(self) -> f64 {
        self.dot(self)
    }

    fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        // [0, 1) with 53-bit precision
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

struct RawAtom {
    serial: u32,
    pos: Vec3,
    ad_type: AdType,
}

#[derive(Clone)]
struct BranchDef {
    parent_atom: usize,
    child_atom: usize,
    subtree_atoms: Vec<usize>,
}
fn parse_box_json(path: &Path) -> (Vec3, Vec3) {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let parse_vec = |key: &str| -> Vec3 {
        let idx = text
            .find(&format!("\"{key}\""))
            .unwrap_or_else(|| panic!("missing {key} in {}", path.display()));
        let after = &text[idx..];
        let start = after.find('[').expect("[") + 1;
        let end = after.find(']').expect("]");
        let nums: Vec<f64> = after[start..end]
            .split(',')
            .map(|s| s.trim().parse::<f64>().expect("float"))
            .collect();
        assert_eq!(nums.len(), 3, "expected 3 values for {key}");
        Vec3::new(nums[0], nums[1], nums[2])
    };
    (parse_vec("center"), parse_vec("size"))
}

fn parse_pdbqt_atom(line: &str) -> RawAtom {
    let serial: u32 = line[6..11].trim().parse().expect("atom serial");
    let x: f64 = line[30..38].trim().parse().expect("x");
    let y: f64 = line[38..46].trim().parse().expect("y");
    let z: f64 = line[46..54].trim().parse().expect("z");
    let ad = line[77..].trim();
    RawAtom {
        serial,
        pos: Vec3::new(x, y, z),
        ad_type: AdType::parse(ad),
    }
}

fn parse_fdmol_bonds(
    path: &Path,
    serial_to_index: &BTreeMap<u32, usize>,
) -> Vec<(usize, usize, bool)> {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut bonds = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if !line.starts_with("bond ") {
            continue;
        }
        let parts: Vec<&str> = line.split_ascii_whitespace().collect();
        let sa: u32 = parts[1].parse().expect("bond serial a");
        let sb: u32 = parts[2].parse().expect("bond serial b");
        let rot = parts
            .iter()
            .find_map(|p| p.strip_prefix("rotatable="))
            .map(|v| v == "true")
            .expect("rotatable flag");
        bonds.push((serial_to_index[&sa], serial_to_index[&sb], rot));
    }
    bonds
}

fn compute_xs_types(atoms: &[RawAtom], bonds: &[(usize, usize, bool)]) -> Vec<Option<u32>> {
    let mut has_hetero = vec![false; atoms.len()];
    let mut has_hd = vec![false; atoms.len()];
    for &(a, b, _) in bonds {
        has_hetero[a] |= !atoms[b].ad_type.is_carbon_or_h();
        has_hetero[b] |= !atoms[a].ad_type.is_carbon_or_h();
        has_hd[a] |= atoms[b].ad_type == AdType::Hd;
        has_hd[b] |= atoms[a].ad_type == AdType::Hd;
    }
    atoms
        .iter()
        .enumerate()
        .map(|(i, a)| assign_xs_type_id(a.ad_type, has_hetero[i], has_hd[i]))
        .collect()
}

fn parse_receptor(dir: &Path) -> (usize, Vec<(Vec3, u32)>) {
    let pdbqt = fs::read_to_string(dir.join("receptor.pdbqt")).expect("receptor.pdbqt");
    let mut atoms = Vec::new();
    let mut serial_to_index = BTreeMap::new();
    for line in pdbqt.lines() {
        if line.starts_with("ATOM") || line.starts_with("HETATM") {
            let atom = parse_pdbqt_atom(line);
            let idx = atoms.len();
            serial_to_index.insert(atom.serial, idx);
            atoms.push(atom);
        }
    }
    let bonds = parse_fdmol_bonds(&dir.join("receptor.fdmol"), &serial_to_index);
    let xs = compute_xs_types(&atoms, &bonds);
    let sites = atoms
        .iter()
        .zip(xs)
        .filter_map(|(a, t)| t.map(|id| (a.pos, id)))
        .collect();
    (atoms.len(), sites)
}

struct ParsedLigand {
    atoms: Vec<RawAtom>,
    xs_types: Vec<Option<u32>>,
    root_indices: Vec<usize>,
    branches: Vec<BranchDef>,
    intra_pairs: Vec<FdIntraPairU32>,
    heavy_atom_indices: Vec<usize>,
    templates: Vec<FdLigandAtomTemplateF32>,
}

fn ordered(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

fn reachable(
    adj: &[Vec<usize>],
    start: usize,
    allow: impl Fn(usize, usize) -> bool,
) -> BTreeSet<usize> {
    let mut seen = BTreeSet::from([start]);
    let mut stack = vec![start];
    while let Some(u) = stack.pop() {
        for &v in &adj[u] {
            if allow(u, v) && seen.insert(v) {
                stack.push(v);
            }
        }
    }
    seen
}

fn parse_ligand(dir: &Path) -> ParsedLigand {
    let pdbqt = fs::read_to_string(dir.join("ligand.pdbqt")).expect("ligand.pdbqt");
    let mut atoms = Vec::new();
    let mut serial_to_index = BTreeMap::new();
    let mut root_open = false;
    let mut root_indices = Vec::new();
    let mut open_branches: Vec<usize> = Vec::new();
    let mut branches: Vec<BranchDef> = Vec::new();

    for line in pdbqt.lines() {
        if line.starts_with("ATOM") || line.starts_with("HETATM") {
            let atom = parse_pdbqt_atom(line);
            let idx = atoms.len();
            serial_to_index.insert(atom.serial, idx);
            atoms.push(atom);
            if root_open {
                root_indices.push(idx);
            }
            for &b_idx in &open_branches {
                branches[b_idx].subtree_atoms.push(idx);
            }
            continue;
        }
        let fields: Vec<&str> = line.split_ascii_whitespace().collect();
        match fields.first().copied() {
            Some("ROOT") => root_open = true,
            Some("ENDROOT") => root_open = false,
            Some("BRANCH") => {
                let ps: u32 = fields[1].parse().expect("branch parent");
                let cs: u32 = fields[2].parse().expect("branch child");
                let parent_atom = serial_to_index[&ps];
                let child_atom = atoms.len(); // child is always the first atom inside the branch, or resolved at ENDBRANCH
                let _ = cs;
                let b_idx = branches.len();
                branches.push(BranchDef {
                    parent_atom,
                    child_atom,
                    subtree_atoms: Vec::new(),
                });
                open_branches.push(b_idx);
            }
            Some("ENDBRANCH") => {
                let cs: u32 = fields[2].parse().expect("endbranch child");
                let b_idx = open_branches.pop().expect("open branch");
                branches[b_idx].child_atom = serial_to_index[&cs];
            }
            _ => {}
        }
    }

    let bonds = parse_fdmol_bonds(&dir.join("ligand.fdmol"), &serial_to_index);
    let xs_types = compute_xs_types(&atoms, &bonds);

    let mut adj = vec![Vec::new(); atoms.len()];
    let mut rotatable_map = BTreeMap::new();
    for &(a, b, rot) in &bonds {
        adj[a].push(b);
        adj[b].push(a);
        rotatable_map.insert(ordered(a, b), rot);
    }

    // Rigid fragments (connected components without rotatable bonds)
    let mut frag = vec![usize::MAX; atoms.len()];
    let mut frag_id = 0;
    for start in 0..atoms.len() {
        if frag[start] != usize::MAX {
            continue;
        }
        for u in reachable(&adj, start, |a, b| {
            rotatable_map.get(&ordered(a, b)) != Some(&true)
        }) {
            frag[u] = frag_id;
        }
        frag_id += 1;
    }

    // 1-2, 1-3, 1-4 bonded exclusions
    let mut bonded_excl = BTreeSet::new();
    for src in 0..atoms.len() {
        let mut dist = BTreeMap::from([(src, 0u8)]);
        let mut q = VecDeque::from([(src, 0u8)]);
        while let Some((u, d)) = q.pop_front() {
            if d == 3 {
                continue;
            }
            for &v in &adj[u] {
                if let std::collections::btree_map::Entry::Vacant(e) = dist.entry(v) {
                    e.insert(d + 1);
                    q.push_back((v, d + 1));
                }
            }
        }
        for (dst, _) in dist {
            if dst > src {
                bonded_excl.insert((src, dst));
            }
        }
    }

    let mut heavy_atom_indices = Vec::new();
    let mut templates = Vec::new();
    for (idx, (atom, xs)) in atoms.iter().zip(&xs_types).enumerate() {
        assert_eq!(xs.is_none(), atom.ad_type.is_hydrogen());
        if let Some(type_id) = *xs {
            let (radius, hyd, don, acc) = XS_PROBE_PARAMETERS[type_id as usize];
            let flags = u32::from(hyd) | (u32::from(don) << 1) | (u32::from(acc) << 2);
            heavy_atom_indices.push(idx);
            templates.push(FdLigandAtomTemplateF32 {
                type_id,
                radius: radius as f32,
                flags,
                _pad: 0,
            });
        }
    }

    let branch_subtrees: Vec<BTreeSet<usize>> = branches
        .iter()
        .map(|b| b.subtree_atoms.iter().copied().collect())
        .collect();
    let is_fixed_distance = |i: usize, j: usize| -> bool {
        !branches.iter().zip(&branch_subtrees).any(|(b, sub)| {
            let mi = sub.contains(&i);
            let mj = sub.contains(&j);
            let on_axis = |k| k == b.parent_atom || k == b.child_atom;
            mi != mj && !on_axis(i) && !on_axis(j)
        })
    };

    let mut intra_pairs = Vec::new();
    for a in 0..heavy_atom_indices.len() {
        for b in (a + 1)..heavy_atom_indices.len() {
            let ia = heavy_atom_indices[a];
            let ib = heavy_atom_indices[b];
            let excluded = ia == ib
                || bonded_excl.contains(&ordered(ia, ib))
                || frag[ia] == frag[ib]
                || is_fixed_distance(ia, ib);
            if !excluded {
                intra_pairs.push(FdIntraPairU32 {
                    atom_a: a as u32,
                    atom_b: b as u32,
                });
            }
        }
    }

    ParsedLigand {
        atoms,
        xs_types,
        root_indices,
        branches,
        intra_pairs,
        heavy_atom_indices,
        templates,
    }
}

struct DistStats {
    median: f64,
    p95: f64,
    mean: f64,
    min: f64,
    max: f64,
    sum: f64,
}

fn summarize(samples: &[f64]) -> DistStats {
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let median = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    };
    let p95_idx = ((n as f64) * 0.95).ceil() as usize;
    let p95 = sorted[p95_idx.saturating_sub(1).min(n - 1)];
    let sum: f64 = sorted.iter().sum();
    DistStats {
        median,
        p95,
        mean: sum / n as f64,
        min: sorted[0],
        max: sorted[n - 1],
        sum,
    }
}

// ---------------------------------------------------------------------------
// Profile-aware FP64 CPU reference grid (mirrors `fd_vina_build_grid_f32`).
// ---------------------------------------------------------------------------

fn ramp_f64(x: f64, full: f64, zero: f64) -> f64 {
    if x <= full {
        1.0
    } else if x >= zero {
        0.0
    } else {
        (zero - x) / (zero - full)
    }
}

/// Probe radius as the decimal table literal (the device keeps FP64 probe radii).
fn probe_radius_f64(profile: CudaScoringProfile, type_id: usize) -> f64 {
    let r = profile.xs_radius(type_id as u32).expect("xs radius");
    format!("{r}").parse().expect("radius literal")
}

/// Per-type constants hoisted out of the node loop.
struct TypeTable {
    probe_radius: [f64; 19],
    site_radius: [f64; 19],
    flags: [u32; 19],
}

impl TypeTable {
    fn new(profile: CudaScoringProfile) -> Self {
        let mut t = Self {
            probe_radius: [0.0; 19],
            site_radius: [0.0; 19],
            flags: [0; 19],
        };
        for k in 0..19 {
            t.probe_radius[k] = probe_radius_f64(profile, k);
            t.site_radius[k] = f64::from(profile.xs_radius(k as u32).expect("xs radius"));
            t.flags[k] = CudaScoringProfile::xs_flags(k as u32).expect("flags");
        }
        t
    }
}

fn pair_energy_f64(
    profile: CudaScoringProfile,
    w: &fd_cuda::FdVinaWeightsF32,
    tt: &TypeTable,
    r: f64,
    probe: usize,
    site: usize,
) -> f64 {
    let (fa, fb) = (tt.flags[probe], tt.flags[site]);
    let d = r - tt.probe_radius[probe] - tt.site_radius[site];
    let hydrophobic = fa & fb & 1 != 0;
    let hbond = (fa & 2 != 0 && fb & 4 != 0) || (fb & 2 != 0 && fa & 4 != 0);
    let mut e;
    if profile == CudaScoringProfile::Vinardo {
        let x = d / 0.8;
        e = f64::from(w.gauss1) * (-x * x).exp();
        if hydrophobic {
            e += f64::from(w.hydrophobic) * ramp_f64(d, 0.0, 2.5);
        }
        if hbond {
            e += f64::from(w.hydrogen_bond) * ramp_f64(d, -0.6, 0.0);
        }
    } else {
        let x1 = d / 0.5;
        let x2 = (d - 3.0) / 2.0;
        e = f64::from(w.gauss1) * (-x1 * x1).exp() + f64::from(w.gauss2) * (-x2 * x2).exp();
        if hydrophobic {
            e += f64::from(w.hydrophobic) * ramp_f64(d, 0.5, 1.5);
        }
        if hbond {
            e += f64::from(w.hydrogen_bond) * ramp_f64(d, -0.7, 0.0);
        }
    }
    if d < 0.0 {
        e += f64::from(w.repulsion) * d * d;
    }
    e
}

fn build_cpu_grid(
    receptor_sites: &[(Vec3, u32)],
    center: Vec3,
    size: Vec3,
    profile: CudaScoringProfile,
) -> (FdGridHeaderF32, Vec<f32>) {
    let w = profile.default_weights();
    let tt = TypeTable::new(profile);
    let origin = center.sub(size.scale(0.5));
    let nx = (size.x / GRID_SPACING).ceil().max(1.0) as usize + 1;
    let ny = (size.y / GRID_SPACING).ceil().max(1.0) as usize + 1;
    let nz = (size.z / GRID_SPACING).ceil().max(1.0) as usize + 1;
    let node_count = nx * ny * nz;
    let grid_upper = Vec3::new(
        origin.x + (nx - 1) as f64 * GRID_SPACING,
        origin.y + (ny - 1) as f64 * GRID_SPACING,
        origin.z + (nz - 1) as f64 * GRID_SPACING,
    );
    let cell = VINA_CUTOFF;
    let hash_min = origin.sub(Vec3::new(cell, cell, cell));
    let hash_max = grid_upper.add(Vec3::new(cell, cell, cell));
    let cn = |lo: f64, hi: f64| ((hi - lo) / cell).ceil().max(1.0) as usize + 1;
    let (cnx, cny, cnz) = (
        cn(hash_min.x, hash_max.x),
        cn(hash_min.y, hash_max.y),
        cn(hash_min.z, hash_max.z),
    );
    let cidx = |v: f64, lo: f64, n: usize| -> usize {
        (((v - lo) / cell).floor() as isize).clamp(0, n as isize - 1) as usize
    };
    let mut cells: Vec<Vec<(Vec3, usize)>> = vec![Vec::new(); cnx * cny * cnz];
    for &(pos, type_id) in receptor_sites {
        if pos.x < hash_min.x
            || pos.x > hash_max.x
            || pos.y < hash_min.y
            || pos.y > hash_max.y
            || pos.z < hash_min.z
            || pos.z > hash_max.z
        {
            continue;
        }
        let (cx, cy, cz) = (
            cidx(pos.x, hash_min.x, cnx),
            cidx(pos.y, hash_min.y, cny),
            cidx(pos.z, hash_min.z, cnz),
        );
        cells[(cz * cny + cy) * cnx + cx].push((pos, type_id as usize));
    }
    let mut values = vec![0.0f64; 19 * node_count];
    for k in 0..nz {
        let pz = origin.z + k as f64 * GRID_SPACING;
        let cz = cidx(pz, hash_min.z, cnz);
        for j in 0..ny {
            let py = origin.y + j as f64 * GRID_SPACING;
            let cy = cidx(py, hash_min.y, cny);
            for i in 0..nx {
                let px = origin.x + i as f64 * GRID_SPACING;
                let cx = cidx(px, hash_min.x, cnx);
                let point = Vec3::new(px, py, pz);
                let node = (k * ny + j) * nx + i;
                for ncz in cz.saturating_sub(1)..=(cz + 1).min(cnz - 1) {
                    for ncy in cy.saturating_sub(1)..=(cy + 1).min(cny - 1) {
                        for ncx in cx.saturating_sub(1)..=(cx + 1).min(cnx - 1) {
                            for &(rpos, rtype) in &cells[(ncz * cny + ncy) * cnx + ncx] {
                                let r = point.sub(rpos).norm();
                                if r < VINA_CUTOFF {
                                    for ptype in 0..19 {
                                        values[ptype * node_count + node] +=
                                            pair_energy_f64(profile, &w, &tt, r, ptype, rtype);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let values_f32: Vec<f32> = values.into_iter().map(|v| v as f32).collect();
    let (ox, oy, oz) = (origin.x as f32, origin.y as f32, origin.z as f32);
    let sp = GRID_SPACING as f32;
    let max_corner = center.add(size.scale(0.5));
    let header = FdGridHeaderF32 {
        origin_x: ox,
        origin_y: oy,
        origin_z: oz,
        spacing: sp,
        nx: nx as u32,
        ny: ny as u32,
        nz: nz as u32,
        num_types: 19,
        box_min_x: ox,
        box_min_y: oy,
        box_min_z: oz,
        box_max_x: (max_corner.x as f32).min(sp.mul_add((nx - 1) as f32, ox)),
        box_max_y: (max_corner.y as f32).min(sp.mul_add((ny - 1) as f32, oy)),
        box_max_z: (max_corner.z as f32).min(sp.mul_add((nz - 1) as f32, oz)),
        penalty_stiffness: BOX_PENALTY_STIFFNESS as f32,
    };
    (header, values_f32)
}

// ---------------------------------------------------------------------------
// Fixture, ligand descriptor and seeded poses.
// ---------------------------------------------------------------------------

struct Fixture {
    id: &'static str,
    dir: PathBuf,
    receptor_pdbqt_atoms: usize,
    receptor_sites: Vec<(Vec3, u32)>,
    ligand: ParsedLigand,
    ref_coords: Vec<Vec3>,
    pivot_ref: Vec3,
    box_center: Vec3,
    box_size: Vec3,
}

fn load_fixture(root: &Path, id: &'static str) -> Fixture {
    let dir = root.join(id);
    let (box_center, box_size) = parse_box_json(&dir.join("box.json"));
    let (receptor_pdbqt_atoms, receptor_sites) = parse_receptor(&dir);
    let ligand = parse_ligand(&dir);
    let ref_coords: Vec<Vec3> = ligand.atoms.iter().map(|a| a.pos).collect();
    let pivot_ref = ligand
        .root_indices
        .iter()
        .fold(Vec3::ZERO, |acc, &i| acc.add(ref_coords[i]))
        .scale(1.0 / ligand.root_indices.len() as f64);
    Fixture {
        id,
        dir,
        receptor_pdbqt_atoms,
        receptor_sites,
        ligand,
        ref_coords,
        pivot_ref,
        box_center,
        box_size,
    }
}

fn build_ligand_desc(fx: &Fixture, profile: CudaScoringProfile) -> LocalOptLigandDesc {
    let mut atoms = Vec::new();
    for (idx, xs) in fx.ligand.xs_types.iter().enumerate() {
        let p = fx.ref_coords[idx];
        let (radius, type_id, flags) = match xs {
            Some(t) => (
                profile.xs_radius(*t).expect("radius"),
                *t,
                CudaScoringProfile::xs_flags(*t).expect("flags"),
            ),
            None => (0.0, FD_NO_XS_TYPE, 0),
        };
        atoms.push(FdLocalOptAtomF32 {
            ref_x: p.x as f32,
            ref_y: p.y as f32,
            ref_z: p.z as f32,
            radius,
            type_id,
            flags,
            _pad0: 0,
            _pad1: 0,
        });
    }
    let heavy = &fx.ligand.heavy_atom_indices;
    let desc = LocalOptLigandDesc {
        atoms,
        pivot_ref: [
            fx.pivot_ref.x as f32,
            fx.pivot_ref.y as f32,
            fx.pivot_ref.z as f32,
        ],
        joints: fx
            .ligand
            .branches
            .iter()
            .map(|b| TorsionJointDesc {
                parent_atom: b.parent_atom as u32,
                child_atom: b.child_atom as u32,
                moving_atoms: b.subtree_atoms.iter().map(|&a| a as u32).collect(),
            })
            .collect(),
        intra_pairs: fx
            .ligand
            .intra_pairs
            .iter()
            .map(|p| FdIntraPairU32 {
                atom_a: heavy[p.atom_a as usize] as u32,
                atom_b: heavy[p.atom_b as usize] as u32,
            })
            .collect(),
    };
    desc.validate().expect("ligand descriptor");
    desc
}

/// Deterministic starts: pivot uniformly inside the box shrunk by 4 A, Haar
/// (Shoemake) orientation, torsions uniform in `[-pi, pi)`.
fn generate_start_poses(fx: &Fixture, n: usize, seed: u64) -> Vec<LocalOptPoseF32> {
    let mut rng = SplitMix64::new(seed);
    let margin = 4.0;
    let mut poses = Vec::with_capacity(n);
    for _ in 0..n {
        let torsions = (0..fx.ligand.branches.len())
            .map(|_| rng.uniform(-PI, PI) as f32)
            .collect();
        let u1 = rng.next_f64();
        let u2 = rng.uniform(0.0, TAU);
        let u3 = rng.uniform(0.0, TAU);
        let (s1, s2) = ((1.0 - u1).sqrt(), u1.sqrt());
        let q = [s2 * u3.cos(), s1 * u2.sin(), s1 * u2.cos(), s2 * u3.sin()];
        let mut pick = |c: f64, s: f64| rng.uniform(c - s * 0.5 + margin, c + s * 0.5 - margin);
        let pivot = Vec3::new(
            pick(fx.box_center.x, fx.box_size.x),
            pick(fx.box_center.y, fx.box_size.y),
            pick(fx.box_center.z, fx.box_size.z),
        );
        let t = pivot.sub(fx.pivot_ref);
        poses.push(LocalOptPoseF32 {
            translation: [t.x as f32, t.y as f32, t.z as f32],
            orientation: [q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32],
            torsions,
        });
    }
    poses
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

const LIVE_IDS: [&str; 3] = ["3ptb", "1stp", "10gs"];

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes")
}

fn load(id: &'static str) -> Fixture {
    load_fixture(&fixture_root(), id)
}

/// Seeded starts for `ligand`'s torsion tree with pivots inside `box_fx`'s box.
fn poses_in_box(ligand: &Fixture, box_fx: &Fixture, n: usize, seed: u64) -> Vec<LocalOptPoseF32> {
    let mut rng = SplitMix64::new(seed);
    (0..n)
        .map(|_| {
            let torsions = (0..ligand.ligand.branches.len())
                .map(|_| rng.uniform(-PI, PI) as f32)
                .collect();
            let (u1, u2, u3) = (rng.next_f64(), rng.uniform(0.0, TAU), rng.uniform(0.0, TAU));
            let (s1, s2) = ((1.0 - u1).sqrt(), u1.sqrt());
            let q = [s2 * u3.cos(), s1 * u2.sin(), s1 * u2.cos(), s2 * u3.sin()];
            let mut pick = |c: f64, s: f64| rng.uniform(c - s * 0.5 + 4.0, c + s * 0.5 - 4.0);
            let pivot = Vec3::new(
                pick(box_fx.box_center.x, box_fx.box_size.x),
                pick(box_fx.box_center.y, box_fx.box_size.y),
                pick(box_fx.box_center.z, box_fx.box_size.z),
            );
            let t = pivot.sub(ligand.pivot_ref);
            LocalOptPoseF32 {
                translation: [t.x as f32, t.y as f32, t.z as f32],
                orientation: [q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32],
                torsions,
            }
        })
        .collect()
}

fn request(task_id: u64, ligand: &Fixture, box_fx: &Fixture, n: usize, seed: u64) -> LigandRequest {
    let profile = CudaScoringProfile::Vina;
    LigandRequest {
        task_id,
        profile,
        ligand: build_ligand_desc(ligand, profile),
        poses: poses_in_box(ligand, box_fx, n, seed),
        options: LocalOptOptions {
            max_evaluations: 128,
            ..LocalOptOptions::default()
        },
        variant: CudaLocalOptimizerVariant::Opt00Bfgs,
        params: LocalOptVariantParams::default(),
    }
}

fn sites_of(fx: &Fixture, profile: CudaScoringProfile) -> Vec<FdAtomSiteF32> {
    fx.receptor_sites
        .iter()
        .map(|(p, t)| {
            profile
                .xs_site(*t, [p.x as f32, p.y as f32, p.z as f32])
                .expect("xs site")
        })
        .collect()
}

const SPEC: BucketSpec = BucketSpec {
    max_atoms: 512,
    max_torsions: 64,
    max_intra_pairs: 1 << 16,
    max_total_poses: 256,
    max_workspace_bytes: 1 << 30,
};

#[test]
fn real_fixture_ligands_bucket_deterministically_on_cpu() {
    let fx: Vec<Fixture> = LIVE_IDS.iter().map(|id| load(id)).collect();
    let reqs = vec![
        request(100, &fx[0], &fx[0], 8, 1),
        request(101, &fx[1], &fx[0], 8, 2),
        request(102, &fx[0], &fx[0], 8, 3),
        request(103, &fx[2], &fx[0], 8, 4),
    ];
    let a = plan_buckets(&reqs, &SPEC, CudaScoringProfile::Vina, BatchMode::Packed).unwrap();
    let b = plan_buckets(&reqs, &SPEC, CudaScoringProfile::Vina, BatchMode::Packed).unwrap();
    assert_eq!(a, b);
    assert_eq!(a.len(), 1);
    assert_eq!(a[0].groups[0].requests, vec![0, 2]); // same 3ptb ligand packed
    assert_eq!(a[0].groups.len(), 3);
    let mut vinardo = reqs[1].clone();
    vinardo.profile = CudaScoringProfile::Vinardo;
    assert!(plan_buckets(
        &[vinardo],
        &SPEC,
        CudaScoringProfile::Vina,
        BatchMode::Packed
    )
    .is_err());
}

#[test]
fn simulated_pool_over_real_cache_accounting_rejects_bad_config() {
    for (devs, want_dup) in [(vec![0, 1, 1], true), (vec![0, 9], false)] {
        let err =
            MultiGpuPool::with_available_ordinals(MultiGpuConfig::new(devs, 1 << 20), &[0, 1])
                .unwrap_err();
        assert_eq!(matches!(err, MultiGpuError::DuplicateOrdinal(1)), want_dup);
    }
}

fn affinity_task(
    label: &str,
    profile: CudaScoringProfile,
    grid_bytes: u64,
    build_workspace_bytes: u64,
    execution_workspace_bytes: u64,
    payload: u64,
) -> AffinityTask<u64> {
    AffinityTask {
        demand: GridDemand {
            key: GridKey::new(label, profile),
            grid_bytes,
            build_workspace_bytes,
            execution_workspace_bytes,
        },
        payload,
    }
}

// The non-Send state checks that both the executor and its grids stay on
// their creating thread. Grid drop makes each subsequent allocation's
// phase limit independently observable.
struct SimGrid {
    key: GridKey,
    bytes: u64,
    resident: Rc<Cell<u64>>,
}

impl Drop for SimGrid {
    fn drop(&mut self) {
        self.resident.set(self.resident.get() - self.bytes);
    }
}

struct RouteSim<'a, F> {
    ordinal: i32,
    limit: u64,
    resident: Rc<Cell<u64>>,
    builds: &'a Mutex<Vec<(i32, GridKey)>>,
    on_task: F,
}

impl<F> AffinityExecutor<u64, u64> for RouteSim<'_, F>
where
    F: FnMut(usize) -> Result<(), TaskError>,
{
    type Grid = SimGrid;

    fn build_grid(&mut self, task: &AffinityTask<u64>) -> Result<SimGrid, TaskError> {
        let bytes = task.demand.grid_bytes;
        let total = self.resident.get().checked_add(bytes).unwrap();
        assert!(total <= self.limit - task.demand.build_workspace_bytes);
        self.resident.set(total);
        self.builds
            .lock()
            .unwrap()
            .push((self.ordinal, task.demand.key.clone()));
        Ok(SimGrid {
            key: task.demand.key.clone(),
            bytes,
            resident: Rc::clone(&self.resident),
        })
    }

    fn execute(
        &mut self,
        index: usize,
        task: &AffinityTask<u64>,
        grid: &SimGrid,
    ) -> Result<u64, TaskError> {
        assert_eq!(grid.key, task.demand.key);
        assert!(Rc::ptr_eq(&grid.resident, &self.resident));
        assert!(self.resident.get() <= self.limit - task.demand.execution_workspace_bytes);
        (self.on_task)(index)?;
        Ok(task.payload)
    }
}

#[test]
fn affinity_prefers_exact_residency_until_cold_work_ages() {
    let profile = CudaScoringProfile::Vina;
    let tasks = [
        affinity_task("receptor:box-a", profile, 30, 0, 0, 100),
        affinity_task("receptor:box-b", profile, 30, 0, 0, 101),
        affinity_task("receptor:box-a", profile, 30, 0, 0, 102),
        affinity_task("receptor:box-a", profile, 30, 0, 0, 103),
        affinity_task("receptor:box-a", profile, 30, 0, 0, 104),
        affinity_task("receptor:box-a", CudaScoringProfile::Vinardo, 30, 0, 0, 105),
    ];
    let pool =
        MultiGpuPool::with_available_ordinals(MultiGpuConfig::new(vec![1], 100), &[1]).unwrap();
    let order = Mutex::new(Vec::new());
    let builds = Mutex::new(Vec::new());
    let report = pool
        .run_affinity(
            &tasks,
            &[DeviceMemoryBudget {
                ordinal: 1,
                bytes: 100,
            }],
            AffinityPolicy {
                max_wait_ticks: 3,
                ..AffinityPolicy::default()
            },
            |slot| {
                Ok(RouteSim {
                    ordinal: slot.ordinal,
                    limit: 100,
                    resident: Rc::default(),
                    builds: &builds,
                    on_task: |index| {
                        order.lock().unwrap().push(index);
                        Ok(())
                    },
                })
            },
        )
        .unwrap();
    assert_eq!(order.into_inner().unwrap(), [0, 2, 3, 1, 4, 5]);
    assert_eq!(
        builds.into_inner().unwrap(),
        [0, 1, 5].map(|index| (1, tasks[index].demand.key.clone()))
    );
    assert!(report.all_succeeded());
    for (index, row) in report.records.iter().enumerate() {
        assert_eq!(row.task_index, index);
        assert_eq!(row.device, Some(1));
        assert_eq!(row.result, Ok(tasks[index].payload));
    }
}

#[test]
fn idle_devices_take_remaining_work_on_two_and_four_ordinals() {
    for count in [2, 4] {
        let ordinals: Vec<i32> = (0..count).collect();
        let budgets: Vec<_> = ordinals
            .iter()
            .map(|&ordinal| DeviceMemoryBudget {
                ordinal,
                bytes: if ordinal == 0 { 150 } else { 100 },
            })
            .collect();
        let pool = MultiGpuPool::with_available_ordinals(
            MultiGpuConfig::new(ordinals.clone(), 100),
            &ordinals,
        )
        .unwrap();
        let profile = CudaScoringProfile::Vina;
        let mut tasks = vec![affinity_task("slow", profile, 80, 40, 40, 0)];
        tasks.extend((1..=11).map(|id| affinity_task("fast", profile, 30, 0, 0, id)));
        let seen = AtomicUsize::new(0);
        let (done_tx, done_rx) = mpsc::channel();
        let done_rx = Mutex::new(done_rx);
        let builds = Mutex::new(Vec::new());
        let report = pool
            .run_affinity(&tasks, &budgets, AffinityPolicy::default(), |slot| {
                let ordinal = slot.ordinal;
                let seen = &seen;
                let done_rx = &done_rx;
                let done_tx = done_tx.clone();
                Ok(RouteSim {
                    ordinal,
                    limit: budgets[slot.index].bytes,
                    resident: Rc::default(),
                    builds: &builds,
                    on_task: move |index| {
                        if index == 0 {
                            assert_eq!(ordinal, 0);
                            done_rx
                                .lock()
                                .unwrap()
                                .recv_timeout(Duration::from_secs(30))
                                .unwrap();
                        } else {
                            assert_ne!(ordinal, 0);
                            if seen.fetch_add(1, Ordering::Relaxed) == 10 {
                                done_tx.send(()).unwrap();
                            }
                        }
                        Ok(())
                    },
                })
            })
            .unwrap();
        assert!(report.all_succeeded());
        assert_eq!(report.records.len(), 12);
        for (index, record) in report.records.iter().enumerate() {
            assert_eq!(record.task_index, index);
            assert_eq!(record.result, Ok(index as u64));
        }
        assert!(report.devices.iter().all(|device| device.completed >= 1));
    }
}

#[test]
fn affinity_reserves_workspace_and_rejects_impossible_demands() {
    let profile = CudaScoringProfile::Vina;
    let tasks = [
        affinity_task("old", profile, 40, 10, 0, 0),
        affinity_task("hot", profile, 30, 0, 0, 1),
        // Same grid is resident. Only execution workspace is extra, and
        // keeping "old" would exceed the device limit even though both grids
        // fit the independently configured cache budget.
        affinity_task("hot", profile, 30, 0, 40, 2),
        affinity_task("old", profile, 40, 10, 0, 3),
        affinity_task("cold", profile, 35, 45, 0, 4),
        affinity_task("oversize", profile, 60, 50, 0, 5),
        affinity_task("overflow", profile, 1, 0, u64::MAX, 6),
    ];
    let pool =
        MultiGpuPool::with_available_ordinals(MultiGpuConfig::new(vec![0], 100), &[0]).unwrap();
    let builds = Mutex::new(Vec::new());
    let report = pool
        .run_affinity(
            &tasks,
            &[DeviceMemoryBudget {
                ordinal: 0,
                bytes: 100,
            }],
            AffinityPolicy {
                lookahead: NonZeroUsize::new(1).unwrap(),
                max_wait_ticks: 0,
            },
            |slot| {
                Ok(RouteSim {
                    ordinal: slot.ordinal,
                    limit: 100,
                    resident: Rc::default(),
                    builds: &builds,
                    on_task: |_| Ok(()),
                })
            },
        )
        .unwrap();
    assert_eq!(
        builds.into_inner().unwrap(),
        [0, 1, 3, 4].map(|i| (0, tasks[i].demand.key.clone()))
    );
    assert!(report.records[..5].iter().all(|r| r.result.is_ok()));
    for row in &report.records[5..] {
        assert_eq!(row.device, None);
        assert_eq!(
            row.result.as_ref().unwrap_err().kind,
            FailureKind::CapacityExceeded
        );
    }
}

#[test]
fn affinity_isolates_fatal_workers_and_reports_outages() {
    let ordinals = [0, 1, 2];
    let pool = MultiGpuPool::with_available_ordinals(
        MultiGpuConfig::new(ordinals.to_vec(), 100),
        &ordinals,
    )
    .unwrap();
    let budgets = ordinals.map(|ordinal| DeviceMemoryBudget {
        ordinal,
        bytes: 100,
    });
    let tasks: Vec<_> = (0..10)
        .map(|id| affinity_task("grid", CudaScoringProfile::Vina, 40, 0, 0, id))
        .collect();
    let builds = Mutex::new(Vec::new());
    let run = |all_unavailable| {
        pool.run_affinity(&tasks, &budgets, AffinityPolicy::default(), |slot| {
            let ordinal = slot.ordinal;
            if all_unavailable || ordinal == 2 {
                return Err("ordinal unavailable".into());
            }
            Ok(RouteSim {
                ordinal,
                limit: 100,
                resident: Rc::default(),
                builds: &builds,
                on_task: move |_| {
                    if ordinal == 0 {
                        Err(TaskError::fatal("device lost"))
                    } else {
                        Ok(())
                    }
                },
            })
        })
        .unwrap()
    };
    let report = run(false);
    let first = &report.records[0];
    assert_eq!(first.device, Some(0));
    assert_eq!(
        first.result.as_ref().unwrap_err().kind,
        FailureKind::DeviceFault
    );
    assert!(report.records[1..]
        .iter()
        .all(|r| r.device == Some(1) && r.result.is_ok()));
    assert!(matches!(
        report.devices[2].status,
        DeviceStatus::InitFailed(_)
    ));

    let unavailable = run(true);
    assert!(unavailable.records.iter().all(|r| {
        r.device.is_none() && r.result.as_ref().unwrap_err().kind == FailureKind::NoHealthyDevice
    }));
}

#[test]
fn affinity_validates_budgets_and_key_sizes_before_starting_workers() {
    let pool =
        MultiGpuPool::with_available_ordinals(MultiGpuConfig::new(vec![0], 64), &[0]).unwrap();
    let builds = Mutex::new(Vec::new());
    let started = AtomicUsize::new(0);
    let make = |slot: &fd_cuda::multi_gpu::DeviceSlot| {
        started.fetch_add(1, Ordering::Relaxed);
        Ok(RouteSim {
            ordinal: slot.ordinal,
            limit: 64,
            resident: Rc::default(),
            builds: &builds,
            on_task: |_| Ok(()),
        })
    };
    let tasks = [affinity_task("grid", CudaScoringProfile::Vina, 32, 0, 0, 0)];
    for (budgets, ordinal) in [
        (vec![], 0),
        (
            vec![DeviceMemoryBudget {
                ordinal: 7,
                bytes: 64,
            }],
            7,
        ),
        (
            vec![DeviceMemoryBudget {
                ordinal: 0,
                bytes: 0,
            }],
            0,
        ),
        (
            vec![
                DeviceMemoryBudget {
                    ordinal: 0,
                    bytes: 64
                };
                2
            ],
            0,
        ),
    ] {
        assert!(matches!(
            pool.run_affinity(&tasks, &budgets, AffinityPolicy::default(), make),
            Err(MultiGpuError::InvalidDeviceBudget(actual)) if actual == ordinal
        ));
    }
    let inconsistent = [tasks[0].demand.grid_bytes, 33]
        .map(|bytes| affinity_task("grid", CudaScoringProfile::Vina, bytes, 0, 0, 0));
    assert!(matches!(
        pool.run_affinity(
            &inconsistent,
            &[DeviceMemoryBudget {
                ordinal: 0,
                bytes: 64
            }],
            AffinityPolicy::default(),
            make,
        ),
        Err(MultiGpuError::InvalidGridDemand(_))
    ));
    assert_eq!(started.load(Ordering::Relaxed), 0);
}

fn spec_bytes(fx: &Fixture) -> (FdGridHeaderF32, u64) {
    let (h, _) = build_cpu_grid(
        &fx.receptor_sites,
        fx.box_center,
        fx.box_size,
        CudaScoringProfile::Vina,
    );
    (h, CudaDeviceWorker::grid_bytes(&h).unwrap())
}

struct LiveTask {
    complex: usize,
    seed: u64,
}

struct LiveExec<'a> {
    worker: CudaDeviceWorker,
    fixtures: &'a [Fixture],
    headers: &'a [FdGridHeaderF32],
    /// Fatal fault injected at this task index.
    inject_fatal_at: Option<usize>,
}

/// (best energy, total evaluations, cache hits, misses, evictions)
type LiveOut = (f32, u64, u64, u64, u64);

impl DeviceExecutor<LiveTask, LiveOut> for LiveExec<'_> {
    fn execute(&mut self, i: usize, t: &LiveTask) -> Result<LiveOut, TaskError> {
        if self.inject_fatal_at == Some(i) {
            return Err(TaskError::fatal("injected device fault"));
        }
        let fx = &self.fixtures[t.complex];
        let profile = CudaScoringProfile::Vina;
        let key = GridKey::new(fx.id, profile);
        let (best, evals) = self
            .worker
            .with_grid(
                &key,
                self.headers[t.complex],
                &sites_of(fx, profile),
                profile.default_weights(),
                profile,
                |session, grid| evaluate_live_task(session, grid, i, fx, t.seed),
            )
            .map_err(|e| TaskError::task(e.to_string()))??;
        let s = self.worker.cache_stats();
        Ok((best, evals, s.hits, s.misses, s.evictions))
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU ordinal 0; serialize with flock"]
fn live_pool_ordinal0_cache_eviction_and_failure_isolation() {
    let devices = probe_cuda_devices().expect("probe");
    assert!(devices.iter().any(|d| d.ordinal == 0));
    let dup = MultiGpuPool::new(MultiGpuConfig::new(vec![0, 0], 1 << 30)).unwrap_err();
    assert_eq!(dup, MultiGpuError::DuplicateOrdinal(0));
    let oob = MultiGpuPool::new(MultiGpuConfig::new(vec![0, 4096], 1 << 30)).unwrap_err();
    assert!(matches!(
        oob,
        MultiGpuError::OrdinalOutOfRange { ordinal: 4096, .. }
    ));

    let fixtures: Vec<Fixture> = LIVE_IDS.iter().map(|id| load(id)).collect();
    let (headers, sizes): (Vec<_>, Vec<_>) = fixtures.iter().map(spec_bytes).unzip();
    let budget = *sizes.iter().max().unwrap();
    println!("grid bytes {sizes:?}, per-device cache budget {budget}");
    let pool = MultiGpuPool::new(MultiGpuConfig::new(vec![0], budget)).unwrap();
    let tasks: Vec<LiveTask> = [0, 0, 1, 1, 2, 2]
        .iter()
        .enumerate()
        .map(|(i, &complex)| LiveTask {
            complex,
            seed: 7 + i as u64,
        })
        .collect();

    let run = |fatal: Option<usize>| {
        let t = Instant::now();
        let r = pool.run(&tasks, |slot| {
            Ok(LiveExec {
                worker: CudaDeviceWorker::new(slot).map_err(|e| e.to_string())?,
                fixtures: &fixtures,
                headers: &headers,
                inject_fatal_at: fatal,
            })
        });
        (r, t.elapsed().as_secs_f64() * 1000.0)
    };

    let (r, wall) = run(None);
    assert!(r.all_succeeded(), "{:?}", r.records);
    let last = r.records.last().unwrap().result.as_ref().unwrap();
    println!(
        "live pool wall {wall:.1} ms; last task (best, evals, hits, misses, evictions) = {last:?}"
    );
    assert_eq!((last.2, last.3, last.4), (3, 3, 2));
    assert!(r
        .records
        .iter()
        .all(|x| x.result.as_ref().unwrap().0.is_finite()));

    // Fault injected at task 2: tasks 0,1 succeed; 2 is a fault; 3..5 are
    // explicitly failed as retired, never silently re-run elsewhere.
    let (r, _) = run(Some(2));
    assert!(r.records[0].result.is_ok() && r.records[1].result.is_ok());
    let kinds: Vec<FailureKind> = r.records[2..]
        .iter()
        .map(|x| x.result.as_ref().unwrap_err().kind)
        .collect();
    assert_eq!(kinds[0], FailureKind::DeviceFault);
    assert!(kinds[1..].iter().all(|k| *k == FailureKind::DeviceRetired));
    assert!(matches!(r.devices[0].status, DeviceStatus::Retired(_)));

    // Work-queue mode on the single device also completes everything.
    let mut cfg = MultiGpuConfig::new(vec![0], budget);
    cfg.partition = PartitionMode::WorkQueue;
    let wq = MultiGpuPool::new(cfg).unwrap();
    let r = wq.run(&tasks, |slot| {
        Ok(LiveExec {
            worker: CudaDeviceWorker::new(slot).map_err(|e| e.to_string())?,
            fixtures: &fixtures,
            headers: &headers,
            inject_fatal_at: None,
        })
    });
    assert!(r.all_succeeded());
}

fn evaluate_live_task(
    session: &CudaSession,
    grid: &GpuReceptorGrid,
    index: usize,
    fixture: &Fixture,
    seed: u64,
) -> Result<(f32, u64), TaskError> {
    let req = request(index as u64, fixture, fixture, 16, seed);
    let result = session
        .minimize_poses_grid(
            grid,
            &req.ligand,
            &req.poses,
            CudaScoringProfile::Vina.default_weights(),
            req.options,
        )
        .map_err(|error| TaskError::task(error.to_string()))?;
    let best = result
        .results
        .iter()
        .map(|pose| pose.total_energy)
        .fold(f32::INFINITY, f32::min);
    let evaluations = result
        .results
        .iter()
        .map(|pose| u64::from(pose.evaluations))
        .sum();
    Ok((best, evaluations))
}

struct LiveAffinityExec<'a> {
    session: CudaSession,
    fixtures: &'a [Fixture],
    headers: &'a [FdGridHeaderF32],
}

impl AffinityExecutor<LiveTask, (f32, u64)> for LiveAffinityExec<'_> {
    type Grid = GpuReceptorGrid;

    fn build_grid(&mut self, task: &AffinityTask<LiveTask>) -> Result<Self::Grid, TaskError> {
        let index = task.payload.complex;
        let profile = CudaScoringProfile::Vina;
        self.session
            .build_grid_on_device(
                self.headers[index],
                &sites_of(&self.fixtures[index], profile),
                profile.default_weights(),
                profile,
            )
            .map(|(grid, _)| grid)
            .map_err(|error| TaskError::task(error.to_string()))
    }

    fn execute(
        &mut self,
        index: usize,
        task: &AffinityTask<LiveTask>,
        grid: &Self::Grid,
    ) -> Result<(f32, u64), TaskError> {
        evaluate_live_task(
            &self.session,
            grid,
            index,
            &self.fixtures[task.payload.complex],
            task.payload.seed,
        )
    }
}

#[test]
#[ignore = "requires two assigned visible NVIDIA ordinals; set FD_AFFINITY_TEST_DEVICES and serialize GPU use"]
fn live_two_ordinals_affinity_matches_static() {
    let ordinals: Vec<i32> = match std::env::var("FD_AFFINITY_TEST_DEVICES") {
        Ok(raw) => {
            let parsed: Vec<i32> = raw
                .split(',')
                .map(|value| value.trim().parse().expect("valid ordinal integer"))
                .collect();
            assert_eq!(
                parsed.len(),
                2,
                "assign exactly two ordinals as ordinal,ordinal"
            );
            assert_ne!(parsed[0], parsed[1], "assign two distinct GPU ordinals");
            parsed
        }
        Err(_) => {
            let devices = match fd_cuda::probe_cuda_devices() {
                Ok(d) => d,
                Err(
                    fd_cuda::CudaError::DriverLibraryUnavailable | fd_cuda::CudaError::NoDevices,
                ) => {
                    eprintln!(
                        "skipping live_two_ordinals_affinity_matches_static: fewer than 2 usable CUDA devices"
                    );
                    return;
                }
                Err(e) => panic!("unexpected probe_cuda_devices failure: {e}"),
            };
            if devices.len() < 2 {
                eprintln!(
                    "skipping live_two_ordinals_affinity_matches_static: {} visible CUDA device(s) (< 2 required)",
                    devices.len()
                );
                return;
            }
            vec![devices[0].ordinal, devices[1].ordinal]
        }
    };
    let fixtures: Vec<_> = LIVE_IDS.iter().map(|id| load(id)).collect();
    let (headers, sizes): (Vec<_>, Vec<_>) = fixtures.iter().map(spec_bytes).unzip();
    let cache_bytes = *sizes.iter().max().unwrap();
    let pool = MultiGpuPool::new(MultiGpuConfig::new(ordinals.clone(), cache_bytes)).unwrap();
    let baseline_tasks: Vec<_> = [0, 0, 1, 2, 1, 2]
        .into_iter()
        .enumerate()
        .map(|(index, complex)| LiveTask {
            complex,
            seed: 7 + index as u64,
        })
        .collect();
    let baseline = pool.run(&baseline_tasks, |slot| {
        Ok(LiveExec {
            worker: CudaDeviceWorker::new(slot).map_err(|error| error.to_string())?,
            fixtures: &fixtures,
            headers: &headers,
            inject_fatal_at: None,
        })
    });
    assert!(baseline.all_succeeded(), "{:?}", baseline.records);
    // Conservative workspace ceiling for these fixture-sized jobs.
    let workspace = 1 << 30;
    let budgets: Vec<_> = ordinals
        .into_iter()
        .map(|ordinal| DeviceMemoryBudget {
            ordinal,
            bytes: cache_bytes + workspace,
        })
        .collect();
    let tasks: Vec<_> = baseline_tasks
        .into_iter()
        .map(|task| AffinityTask {
            demand: GridDemand {
                key: GridKey::new(fixtures[task.complex].id, CudaScoringProfile::Vina),
                grid_bytes: sizes[task.complex],
                build_workspace_bytes: workspace,
                execution_workspace_bytes: workspace,
            },
            payload: task,
        })
        .collect();
    let routed = pool
        .run_affinity(&tasks, &budgets, AffinityPolicy::default(), |slot| {
            Ok(LiveAffinityExec {
                session: CudaSession::new(slot.ordinal).map_err(|error| error.to_string())?,
                fixtures: &fixtures,
                headers: &headers,
            })
        })
        .unwrap();
    assert!(routed.all_succeeded(), "{:?}", routed.records);
    assert!(routed.devices.iter().all(|device| device.completed > 0));
    for (index, (static_row, affinity_row)) in
        baseline.records.iter().zip(&routed.records).enumerate()
    {
        assert_eq!(affinity_row.task_index, index);
        let a = static_row.result.as_ref().unwrap().0;
        let b = affinity_row.result.as_ref().unwrap().0;
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() < 1e-3,
            "{index}: {a} vs {b}"
        );
    }
}

fn same_poses(a: &BatchReport, b: &BatchReport) {
    assert_eq!(a.outcomes.len(), b.outcomes.len());
    for (x, y) in a.outcomes.iter().zip(&b.outcomes) {
        assert_eq!(x.task_id, y.task_id);
        assert_eq!(x.num_atoms, y.num_atoms);
        let (x, y) = (x.result.as_ref().unwrap(), y.result.as_ref().unwrap());
        assert_eq!(x.best_index, y.best_index);
        assert_eq!(x.total_evaluations, y.total_evaluations);
        for (p, q) in x.poses.iter().zip(&y.poses) {
            assert_eq!(p.pose, q.pose);
            assert_eq!(p.total_energy, q.total_energy);
            assert_eq!(p.evaluations, q.evaluations);
            assert_eq!(p.termination, q.termination);
        }
    }
}

#[test]
#[ignore = "requires live NVIDIA GPU ordinal 0; serialize with flock"]
fn live_cross_ligand_packed_matches_per_ligand_3ptb_1stp_10gs() {
    let session = CudaSession::new(0).expect("session");
    let info = probe_cuda_devices().unwrap().remove(0);
    println!(
        "device: {} cc{}.{}",
        info.name, info.compute_major, info.compute_minor
    );
    let profile = CudaScoringProfile::Vina;
    let weights = profile.default_weights();
    let fixtures: Vec<Fixture> = LIVE_IDS.iter().map(|id| load(id)).collect();

    for (gi, fx) in fixtures.iter().enumerate() {
        let (header, cpu_values) =
            build_cpu_grid(&fx.receptor_sites, fx.box_center, fx.box_size, profile);
        let (grid, _) = session
            .build_grid_on_device(header, &sites_of(fx, profile), weights, profile)
            .expect("grid");
        let gpu_values = grid.read_values().unwrap();
        let max_rel = gpu_values
            .iter()
            .zip(&cpu_values)
            .map(|(g, c)| (f64::from(*g) - f64::from(*c)).abs() / f64::from(*c).abs().max(1.0))
            .fold(0.0, f64::max);
        println!(
            "{}: device grid vs CPU FP64 max rel err {max_rel:.3e}",
            fx.id
        );
        // FP32 storage near repulsive cores; 3ptb Vina 2.94e-3 equals the
        // value recorded in benchmarks/fd009_manifest.json.
        assert!(max_rel < 1e-2);

        // Heterogeneous requests sharing this receptor grid; tasks 0 and 2 have
        // the same ligand and are packed into one launch.
        let (a, b, c) = (gi, (gi + 1) % 3, (gi + 2) % 3);
        let reqs = vec![
            request(1000, &fixtures[a], fx, 32, 11),
            request(1001, &fixtures[b], fx, 32, 12),
            request(1002, &fixtures[a], fx, 32, 13),
            request(1003, &fixtures[c], fx, 32, 14),
        ];
        let buckets = plan_buckets(&reqs, &SPEC, profile, BatchMode::Packed).unwrap();
        assert_eq!(buckets[0].groups.len(), 3);

        let mut best = [(f64::MAX, f64::MAX); 2]; // (wall, kernel) min per mode
        let mut last: Vec<BatchReport> = Vec::new();
        for (m, mode) in [BatchMode::Sequential, BatchMode::Packed]
            .into_iter()
            .enumerate()
        {
            solve_on_device(&session, &grid, weights, &reqs, &SPEC, mode).expect("warm-up");
            for _ in 0..OPT_REPEATS {
                let r = solve_on_device(&session, &grid, weights, &reqs, &SPEC, mode).unwrap();
                best[m].0 = best[m].0.min(r.timing.wall_ms);
                best[m].1 = best[m].1.min(r.timing.kernel_ms);
                if last.len() == m {
                    last.push(r);
                } else {
                    last[m] = r;
                }
            }
        }
        same_poses(&last[0], &last[1]);
        for (m, name) in ["sequential", "packed"].iter().enumerate() {
            let t = last[m].timing;
            println!(
                "{} grid {name:>10}: launches {} wall {:.2} ms (min {:.2}) kernel {:.2} ms (min {:.2}) setup {:.2} pack {:.3} unpack {:.3}",
                fx.id, t.launches, t.wall_ms, best[m].0, t.kernel_ms, best[m].1, t.setup_ms, t.pack_ms, t.unpack_ms
            );
        }
        assert_eq!(last[0].timing.launches, 4);
        assert_eq!(last[1].timing.launches, 3);

        // Independent per-ligand reference through the public one-shot API.
        let r0 = &reqs[0];
        let solo = session
            .minimize_poses_grid(&grid, &r0.ligand, &r0.poses, weights, r0.options)
            .unwrap();
        let packed0 = last[1].outcomes[0].result.as_ref().unwrap();
        assert_eq!(packed0.poses.len(), solo.results.len());
        for (p, s) in packed0.poses.iter().zip(&solo.results) {
            assert_eq!(p.pose, s.pose);
            assert_eq!(p.total_energy, s.total_energy);
            assert_eq!(p.termination, s.termination);
        }
        for o in &last[1].outcomes {
            let s = o.result.as_ref().unwrap();
            assert!(s.poses.iter().all(|p| p.total_energy.is_finite()));
            assert!(s
                .poses
                .iter()
                .all(|p| s.poses[s.best_index].total_energy <= p.total_energy));
        }
    }
    let _ = run_plan::<fd_cuda::cross_ligand::CudaLauncher>;
}

#[test]
fn grid_cache_separates_kernel_and_ptx_provenance() {
    use fd_cuda::multi_gpu::{GridCache, GridCachePolicy};
    let canonical = GridKey::new("receptor", CudaScoringProfile::Vina);
    let bundled_digest = fd_chem::sha256_hex(include_bytes!(
        "../../../kernels/rust-ptx/fd_cuda_kernels.ptx"
    ));
    assert_eq!(canonical.kernel_impl, "rust");
    assert_eq!(canonical.ptx_sha256, bundled_digest);
    assert_eq!(fd_cuda::grid_ptx_sha256(), bundled_digest);
    let other_kernel = GridKey::with_kernel(
        "receptor",
        CudaScoringProfile::Vina,
        "alternate",
        &bundled_digest,
    );
    let other_digest =
        GridKey::with_kernel("receptor", CudaScoringProfile::Vina, "rust", "different");
    let mut cache = GridCache::new(GridCachePolicy {
        max_grid_cache_bytes: 100,
    });
    for key in [&canonical, &other_kernel, &other_digest, &canonical] {
        cache
            .get_or_build::<MultiGpuError>(key, 1, || Ok(()))
            .unwrap();
    }
    assert_eq!((cache.stats().hits, cache.stats().misses), (1, 3));
}
