//! FD-005 Blackwell profile benchmark for Rust CUDA grid pose evaluation.
//!
//! Zero-dependency example evaluating `GridKernelMapping::ThreadPerPose` vs
//! `GridKernelMapping::WarpPerPose` via `CudaSession` across batch sizes
//! (1, 16, 64, 256, 1024, 4096, 16384) and the four prepared PDB complexes
//! (`3ptb`, `1stp`, `10gs`, `1hsg`) in `fixtures/pdb_complexes/`.
//!
//! Usage:
//!   cargo run --release -p fd-cuda --example fd005_profile --locked --offline
//!   cargo run --release -p fd-cuda --example fd005_profile --locked --offline -- --json /tmp/fd005-rust-profile.json

use fd_cuda::{
    evaluate_poses_grid_rust, probe_cuda_devices, CudaSession, FdAtomSiteF32, FdGridHeaderF32,
    FdIntraPairU32, FdLigandAtomTemplateF32, FdVec3F32, FdVinaWeightsF32, GridKernelMapping,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::env;
use std::f64::consts::{PI, TAU};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

const RUST_PTX_SOURCE: &str = "rust-bundled";
const RUST_PTX: &[u8] = include_bytes!("../../../kernels/rust-ptx/fd_cuda_kernels.ptx");
const COMPLEX_IDS: [&str; 4] = ["3ptb", "1stp", "10gs", "1hsg"];
const BATCH_SIZES: [usize; 7] = [1, 16, 64, 256, 1024, 4096, 16384];
const GRID_SPACING: f64 = 0.375;
const BOX_PENALTY_STIFFNESS: f64 = 1000.0;
const VINA_CUTOFF: f64 = 8.0;
const WARMUP_ITERS: usize = 10;
const DEFAULT_TIMED_ITERS: usize = 100;
const MIN_TIMED_ITERS: usize = 20;
const MAX_CONFIG_BUDGET_MS: f64 = 900.0;
const ACCURACY_CHECK_BATCH_SIZE: usize = 1024;

const VINA_WEIGHTS: FdVinaWeightsF32 = FdVinaWeightsF32 {
    gauss1: -0.035579,
    gauss2: -0.005156,
    repulsion: 0.840245,
    hydrophobic: -0.035069,
    hydrogen_bond: -0.587439,
    cutoff: 8.0,
};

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

#[derive(Clone, Copy)]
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

struct PreparedFixture {
    id: &'static str,
    pdbqt_atoms: usize,
    heavy_xs_atoms: usize,
    active_torsions: usize,
    intra_pairs_count: usize,
    receptor_pdbqt_atoms: usize,
    receptor_xs_sites: usize,
    grid_header: FdGridHeaderF32,
    grid_values_f32: Vec<f32>,
    grid_build_ms: f64,
    ligand_templates: Vec<FdLigandAtomTemplateF32>,
    intra_pairs: Vec<FdIntraPairU32>,
    heavy_atom_indices: Vec<usize>,
    ref_coords: Vec<Vec3>,
    pivot_ref: Vec3,
    branches: Vec<BranchDef>,
    box_center: Vec3,
    box_size: Vec3,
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

fn vina_energy_at_distance_f64(r: f64, left_type: usize, right_type: usize) -> f64 {
    if r >= VINA_CUTOFF {
        return 0.0;
    }
    let (lr, lhyd, ldon, lacc) = XS_PROBE_PARAMETERS[left_type];
    let (rr, rhyd, rdon, racc) = XS_PROBE_PARAMETERS[right_type];
    let d = r - lr - rr;
    let q = d - 3.0;
    let g1 = (-4.0 * d * d).exp();
    let g2 = (-0.25 * q * q).exp();
    let mut e = f64::from(VINA_WEIGHTS.gauss1) * g1 + f64::from(VINA_WEIGHTS.gauss2) * g2;
    if d < 0.0 {
        e += f64::from(VINA_WEIGHTS.repulsion) * d * d;
    }
    if lhyd && rhyd {
        if d <= 0.5 {
            e += f64::from(VINA_WEIGHTS.hydrophobic);
        } else if d < 1.5 {
            e += f64::from(VINA_WEIGHTS.hydrophobic) * (1.5 - d);
        }
    }
    if (ldon && racc) || (rdon && lacc) {
        if d <= -0.7 {
            e += f64::from(VINA_WEIGHTS.hydrogen_bond);
        } else if d < 0.0 {
            e += f64::from(VINA_WEIGHTS.hydrogen_bond) * (-d / 0.7);
        }
    }
    e
}

fn build_receptor_grid_f32(
    receptor_sites: &[(Vec3, u32)],
    center: Vec3,
    size: Vec3,
) -> (FdGridHeaderF32, Vec<f32>) {
    let origin = center.sub(size.scale(0.5));
    let nx = (size.x / GRID_SPACING).ceil().max(1.0) as usize + 1;
    let ny = (size.y / GRID_SPACING).ceil().max(1.0) as usize + 1;
    let nz = (size.z / GRID_SPACING).ceil().max(1.0) as usize + 1;
    let node_count = nx * ny * nz;

    // Spatial hash with 8.0 A cells covering [origin - 8.0, grid_upper + 8.0]
    let grid_upper = Vec3::new(
        origin.x + (nx - 1) as f64 * GRID_SPACING,
        origin.y + (ny - 1) as f64 * GRID_SPACING,
        origin.z + (nz - 1) as f64 * GRID_SPACING,
    );
    let cell_size = VINA_CUTOFF;
    let hash_min = origin.sub(Vec3::new(cell_size, cell_size, cell_size));
    let hash_max = grid_upper.add(Vec3::new(cell_size, cell_size, cell_size));
    let cnx = ((hash_max.x - hash_min.x) / cell_size).ceil().max(1.0) as usize + 1;
    let cny = ((hash_max.y - hash_min.y) / cell_size).ceil().max(1.0) as usize + 1;
    let cnz = ((hash_max.z - hash_min.z) / cell_size).ceil().max(1.0) as usize + 1;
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
        let cx = (((pos.x - hash_min.x) / cell_size).floor() as isize).clamp(0, cnx as isize - 1)
            as usize;
        let cy = (((pos.y - hash_min.y) / cell_size).floor() as isize).clamp(0, cny as isize - 1)
            as usize;
        let cz = (((pos.z - hash_min.z) / cell_size).floor() as isize).clamp(0, cnz as isize - 1)
            as usize;
        cells[(cz * cny + cy) * cnx + cx].push((pos, type_id as usize));
    }

    let mut values = vec![0.0f64; 19 * node_count];
    for k in 0..nz {
        let pz = origin.z + k as f64 * GRID_SPACING;
        let cz =
            (((pz - hash_min.z) / cell_size).floor() as isize).clamp(0, cnz as isize - 1) as usize;
        let cz0 = cz.saturating_sub(1);
        let cz1 = (cz + 1).min(cnz - 1);
        for j in 0..ny {
            let py = origin.y + j as f64 * GRID_SPACING;
            let cy = (((py - hash_min.y) / cell_size).floor() as isize).clamp(0, cny as isize - 1)
                as usize;
            let cy0 = cy.saturating_sub(1);
            let cy1 = (cy + 1).min(cny - 1);
            for i in 0..nx {
                let px = origin.x + i as f64 * GRID_SPACING;
                let cx = (((px - hash_min.x) / cell_size).floor() as isize)
                    .clamp(0, cnx as isize - 1) as usize;
                let cx0 = cx.saturating_sub(1);
                let cx1 = (cx + 1).min(cnx - 1);
                let point = Vec3::new(px, py, pz);
                let node = (k * ny + j) * nx + i;
                for ncz in cz0..=cz1 {
                    for ncy in cy0..=cy1 {
                        for ncx in cx0..=cx1 {
                            for &(rpos, rtype) in &cells[(ncz * cny + ncy) * cnx + ncx] {
                                let r = point.sub(rpos).norm();
                                if r < VINA_CUTOFF {
                                    for ptype in 0..19 {
                                        values[ptype * node_count + node] +=
                                            vina_energy_at_distance_f64(r, ptype, rtype);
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
    let ox = origin.x as f32;
    let oy = origin.y as f32;
    let oz = origin.z as f32;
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

fn load_fixture(root: &Path, id: &'static str) -> PreparedFixture {
    let dir = root.join(id);
    let (box_center, box_size) = parse_box_json(&dir.join("box.json"));
    let (receptor_pdbqt_atoms, receptor_sites) = parse_receptor(&dir);
    let ligand = parse_ligand(&dir);
    let t0 = Instant::now();
    let (grid_header, grid_values_f32) =
        build_receptor_grid_f32(&receptor_sites, box_center, box_size);
    let grid_build_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let ref_coords: Vec<Vec3> = ligand.atoms.iter().map(|a| a.pos).collect();
    let pivot_ref = ligand
        .root_indices
        .iter()
        .fold(Vec3::ZERO, |acc, &i| acc.add(ref_coords[i]))
        .scale(1.0 / ligand.root_indices.len() as f64);

    let _ = &ligand.xs_types;
    PreparedFixture {
        id,
        pdbqt_atoms: ligand.atoms.len(),
        heavy_xs_atoms: ligand.templates.len(),
        active_torsions: ligand.branches.len(),
        intra_pairs_count: ligand.intra_pairs.len(),
        receptor_pdbqt_atoms,
        receptor_xs_sites: receptor_sites.len(),
        grid_header,
        grid_values_f32,
        grid_build_ms,
        ligand_templates: ligand.templates,
        intra_pairs: ligand.intra_pairs,
        heavy_atom_indices: ligand.heavy_atom_indices,
        ref_coords,
        pivot_ref,
        branches: ligand.branches,
        box_center,
        box_size,
    }
}

fn rotate_around_unit_axis(v: Vec3, u: Vec3, angle: f64) -> Vec3 {
    let (s, c) = angle.sin_cos();
    v.scale(c)
        .add(u.cross(v).scale(s))
        .add(u.scale(u.dot(v) * (1.0 - c)))
}

fn generate_pose_coords(fixture: &PreparedFixture, num_poses: usize, seed: u64) -> Vec<FdVec3F32> {
    let mut rng = SplitMix64::new(seed);
    let mut coords = Vec::with_capacity(num_poses * fixture.heavy_xs_atoms);
    let mut work = vec![Vec3::ZERO; fixture.pdbqt_atoms];

    for pose_idx in 0..num_poses {
        work.copy_from_slice(&fixture.ref_coords);
        if pose_idx > 0 {
            for branch in &fixture.branches {
                let angle = rng.uniform(-PI, PI);
                let axis = work[branch.child_atom].sub(work[branch.parent_atom]);
                let len = axis.norm();
                if len > 1e-6 {
                    let u = axis.scale(1.0 / len);
                    let origin = work[branch.child_atom];
                    for &a in &branch.subtree_atoms {
                        work[a] =
                            origin.add(rotate_around_unit_axis(work[a].sub(origin), u, angle));
                    }
                }
            }
            // Uniform random rotation via Shoemake quaternion / random axis-angle
            let u1 = rng.next_f64();
            let u2 = rng.uniform(0.0, TAU);
            let u3 = rng.uniform(0.0, TAU);
            let s1 = (1.0 - u1).sqrt();
            let s2 = u1.sqrt();
            let qw = s2 * u3.cos();
            let qx = s1 * u2.sin();
            let qy = s1 * u2.cos();
            let qz = s2 * u3.sin();
            let qv = Vec3::new(qx, qy, qz);

            // Sample inside box (with ~10% poses extending up to 1.0 A past box faces to exercise penalties)
            let margin = if pose_idx % 10 == 9 { 1.0 } else { -1.5 };
            let target_pivot = Vec3::new(
                rng.uniform(
                    fixture.box_center.x - fixture.box_size.x * 0.5 - margin,
                    fixture.box_center.x + fixture.box_size.x * 0.5 + margin,
                ),
                rng.uniform(
                    fixture.box_center.y - fixture.box_size.y * 0.5 - margin,
                    fixture.box_center.y + fixture.box_size.y * 0.5 + margin,
                ),
                rng.uniform(
                    fixture.box_center.z - fixture.box_size.z * 0.5 - margin,
                    fixture.box_center.z + fixture.box_size.z * 0.5 + margin,
                ),
            );
            for pos in &mut work {
                let v = pos.sub(fixture.pivot_ref);
                let t = qv.cross(v).scale(2.0);
                let rotated = v.add(t.scale(qw)).add(qv.cross(t));
                *pos = target_pivot.add(rotated);
            }
        }
        for &atom_idx in &fixture.heavy_atom_indices {
            let p = work[atom_idx];
            coords.push(FdVec3F32 {
                x: p.x as f32,
                y: p.y as f32,
                z: p.z as f32,
                _pad: 0.0,
            });
        }
    }
    coords
}

fn reference_pair_f64(
    a: FdAtomSiteF32,
    b: FdAtomSiteF32,
    w: FdVinaWeightsF32,
) -> (f64, [f64; 3], u32) {
    let delta = [
        f64::from(a.x) - f64::from(b.x),
        f64::from(a.y) - f64::from(b.y),
        f64::from(a.z) - f64::from(b.z),
    ];
    let r = delta.iter().map(|v| v * v).sum::<f64>().sqrt();
    if r == 0.0 {
        return (0.0, [0.0; 3], 1);
    }
    if r >= f64::from(w.cutoff) {
        return (0.0, [0.0; 3], 0);
    }
    let d = r - f64::from(a.radius) - f64::from(b.radius);
    let q = d - 3.0;
    let g1 = (-4.0 * d * d).exp();
    let g2 = (-0.25 * q * q).exp();
    let mut e = f64::from(w.gauss1) * g1 + f64::from(w.gauss2) * g2;
    let mut deriv = f64::from(w.gauss1) * (-8.0 * d * g1) + f64::from(w.gauss2) * (-0.5 * q * g2);
    if d < 0.0 {
        e += f64::from(w.repulsion) * d * d;
        deriv += f64::from(w.repulsion) * 2.0 * d;
    }
    if a.flags & b.flags & 1 != 0 {
        if d <= 0.5 {
            e += f64::from(w.hydrophobic);
        } else if d < 1.5 {
            e += f64::from(w.hydrophobic) * (1.5 - d);
            deriv -= f64::from(w.hydrophobic);
        }
    }
    if (a.flags & 2 != 0 && b.flags & 4 != 0) || (a.flags & 4 != 0 && b.flags & 2 != 0) {
        if d <= -0.7 {
            e += f64::from(w.hydrogen_bond);
        } else if d < 0.0 {
            e += f64::from(w.hydrogen_bond) * (-d / 0.7);
            deriv -= f64::from(w.hydrogen_bond) / 0.7;
        }
    }
    (e, delta.map(|v| v / r * deriv), 0)
}

#[derive(Clone, Copy)]
struct AccuracySummary {
    poses_checked: usize,
    max_energy_err: f64,
    max_energy_rel_err: f64,
    max_grad_err: f64,
    max_grad_interior_err: f64,
    boundary_grad_jumps: usize,
    max_total_err: f64,
    status_mismatches: usize,
}

fn check_accuracy_against_fp64(
    fixture: &PreparedFixture,
    coords: &[FdVec3F32],
    num_poses: usize,
    gpu_result: &fd_cuda::PoseGridBatchResult,
) -> AccuracySummary {
    let h = fixture.grid_header;
    let dims = [h.nx as usize, h.ny as usize, h.nz as usize];
    let origins = [
        f64::from(h.origin_x),
        f64::from(h.origin_y),
        f64::from(h.origin_z),
    ];
    let box_min = [
        f64::from(h.box_min_x),
        f64::from(h.box_min_y),
        f64::from(h.box_min_z),
    ];
    let box_max = [
        f64::from(h.box_max_x),
        f64::from(h.box_max_y),
        f64::from(h.box_max_z),
    ];
    let spacing = f64::from(h.spacing);
    let stiffness = f64::from(h.penalty_stiffness);
    let n_atoms = fixture.heavy_xs_atoms;

    let mut max_energy_err = 0.0f64;
    let mut max_energy_rel_err = 0.0f64;
    let mut max_grad_err = 0.0f64;
    let mut max_grad_interior_err = 0.0f64;
    let mut boundary_grad_jumps = 0usize;
    let mut status_mismatches = 0usize;

    for pose in 0..num_poses {
        let mut inter = 0.0f64;
        let mut penalty = 0.0f64;
        let mut intra = 0.0f64;
        let mut status = 0u32;
        let mut pair_grad = vec![[0.0f64; 3]; n_atoms];
        let mut near_pair_kink = vec![false; n_atoms];

        for pair in &fixture.intra_pairs {
            let a = pair.atom_a as usize;
            let b = pair.atom_b as usize;
            let site = |idx: usize| {
                let c = coords[pose * n_atoms + idx];
                let tpl = fixture.ligand_templates[idx];
                FdAtomSiteF32 {
                    x: c.x,
                    y: c.y,
                    z: c.z,
                    radius: tpl.radius,
                    flags: tpl.flags,
                    _pad: 0,
                }
            };
            let sa = site(a);
            let sb = site(b);
            let dx = f64::from(sa.x) - f64::from(sb.x);
            let dy = f64::from(sa.y) - f64::from(sb.y);
            let dz = f64::from(sa.z) - f64::from(sb.z);
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            let d = r - f64::from(sa.radius) - f64::from(sb.radius);
            if (r - f64::from(VINA_WEIGHTS.cutoff)).abs() < 1e-4
                || d.abs() < 1e-4
                || (d - 0.5).abs() < 1e-4
                || (d - 1.5).abs() < 1e-4
                || (d + 0.7).abs() < 1e-4
            {
                near_pair_kink[a] = true;
                near_pair_kink[b] = true;
            }
            let (e, g, st) = reference_pair_f64(sa, sb, VINA_WEIGHTS);
            intra += e;
            status |= st;
            for (k, val) in g.into_iter().enumerate() {
                pair_grad[a][k] += val;
                pair_grad[b][k] -= val;
            }
        }

        for atom in 0..n_atoms {
            let c = coords[pose * n_atoms + atom];
            let xyz = [f64::from(c.x), f64::from(c.y), f64::from(c.z)];
            let upper =
                std::array::from_fn::<_, 3, _>(|ax| origins[ax] + spacing * (dims[ax] - 1) as f64);
            let u = std::array::from_fn::<_, 3, _>(|ax| {
                ((xyz[ax] - origins[ax]) / spacing).clamp(0.0, (dims[ax] - 1) as f64)
            });
            let cell = std::array::from_fn::<_, 3, _>(|ax| {
                if xyz[ax] >= upper[ax] || u[ax] >= (dims[ax] - 1) as f64 {
                    dims[ax] - 2
                } else {
                    u[ax].floor() as usize
                }
            });
            let t = std::array::from_fn::<_, 3, _>(|ax| u[ax] - cell[ax] as f64);

            let excess = std::array::from_fn::<_, 3, _>(|ax| {
                xyz[ax] - xyz[ax].clamp(box_min[ax], box_max[ax])
            });
            penalty += 0.5 * stiffness * excess.iter().map(|v| v * v).sum::<f64>();

            let type_id = fixture.ligand_templates[atom].type_id as usize;
            let mut e = 0.0f64;
            let mut dg = [0.0f64; 3];
            for dz in 0..2 {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let bits = [dx, dy, dz];
                        let gz = type_id * dims[2] + cell[2] + dz;
                        let gy = gz * dims[1] + cell[1] + dy;
                        let corner =
                            f64::from(fixture.grid_values_f32[gy * dims[0] + cell[0] + dx]);
                        let b = [
                            if dx == 0 { 1.0 - t[0] } else { t[0] },
                            if dy == 0 { 1.0 - t[1] } else { t[1] },
                            if dz == 0 { 1.0 - t[2] } else { t[2] },
                        ];
                        e += corner * b[0] * b[1] * b[2];
                        for ax in 0..3 {
                            if xyz[ax] >= origins[ax] && xyz[ax] <= upper[ax] {
                                dg[ax] += corner
                                    * if bits[ax] == 0 { -1.0 } else { 1.0 }
                                    * b[(ax + 1) % 3]
                                    * b[(ax + 2) % 3];
                            }
                        }
                    }
                }
            }
            inter += e;
            let g = gpu_result.atom_grads[pose * n_atoms + atom];
            let near_cell_or_box = (0..3).any(|ax| {
                (u[ax] - u[ax].round()).abs() < 1e-4
                    || (xyz[ax] - box_min[ax]).abs() < 1e-4
                    || (xyz[ax] - box_max[ax]).abs() < 1e-4
            });
            for ax in 0..3 {
                let expected = dg[ax] / spacing + stiffness * excess[ax] + pair_grad[atom][ax];
                let actual = f64::from([g.x, g.y, g.z][ax]);
                let err = (actual - expected).abs();
                max_grad_err = max_grad_err.max(err);
                if near_cell_or_box || near_pair_kink[atom] {
                    if err > 1e-3 {
                        boundary_grad_jumps += 1;
                    }
                } else {
                    max_grad_interior_err = max_grad_interior_err.max(err);
                }
            }
        }

        let out = gpu_result.outputs[pose];
        if out.status != status {
            status_mismatches += 1;
        }
        for (actual, expected) in [
            (out.inter_energy, inter),
            (out.intra_energy, intra),
            (out.box_penalty, penalty),
            (out.total_energy, inter + intra + penalty),
        ] {
            let err = (f64::from(actual) - expected).abs();
            max_energy_err = max_energy_err.max(err);
            max_energy_rel_err = max_energy_rel_err.max(err / expected.abs().max(1.0));
        }
    }

    AccuracySummary {
        poses_checked: num_poses,
        max_energy_err,
        max_energy_rel_err,
        max_grad_err,
        max_grad_interior_err,
        boundary_grad_jumps,
        max_total_err: max_energy_err.max(max_grad_err),
        status_mismatches,
    }
}

#[derive(Clone)]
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

struct BenchmarkRow {
    complex_id: &'static str,
    pdbqt_atoms: usize,
    heavy_xs_atoms: usize,
    active_torsions: usize,
    intra_pairs: usize,
    batch_size: usize,
    mapping: &'static str,
    warmup_iters: usize,
    timed_iters: usize,
    wall: DistStats,
    total_api: DistStats,
    htod: DistStats,
    kernel: DistStats,
    dtoh: DistStats,
    overhead_median_ms: f64,
    poses_per_sec_wall: f64,
    poses_per_sec_kernel: f64,
}

fn mapping_label(m: GridKernelMapping) -> &'static str {
    match m {
        GridKernelMapping::ThreadPerPose => "ThreadPerPose",
        GridKernelMapping::WarpPerPose => "WarpPerPose",
    }
}

struct ProfileManifest<'a> {
    device: &'a fd_cuda::CudaDeviceInfo,
    ptx_source: &'a str,
    session_init_ms: f64,
    fixtures: &'a [PreparedFixture],
    grid_uploads_ms: &'a [f64],
    rows: &'a [BenchmarkRow],
    accuracy: &'a [(&'static str, &'static str, AccuracySummary)],
    total_benchmark_sec: f64,
}

fn write_manifest_json(path: &Path, m: &ProfileManifest<'_>) {
    let device = m.device;
    let ptx_source = m.ptx_source;
    let session_init_ms = m.session_init_ms;
    let fixtures = m.fixtures;
    let grid_uploads_ms = m.grid_uploads_ms;
    let rows = m.rows;
    let accuracy = m.accuracy;
    let total_benchmark_sec = m.total_benchmark_sec;
    let mut s = String::new();
    s.push_str("{\n");
    s.push_str("  \"schema\": \"fd005-blackwell-profile-v1\",\n");
    s.push_str(&format!("  \"session_init_ms\": {session_init_ms:.3},\n"));
    s.push_str(&format!(
        "  \"total_benchmark_sec\": {total_benchmark_sec:.6},\n"
    ));
    s.push_str("  \"device\": {\n");
    s.push_str(&format!("    \"ordinal\": {},\n", device.ordinal));
    s.push_str(&format!("    \"name\": \"{}\",\n", device.name));
    s.push_str(&format!(
        "    \"compute_capability\": \"{}.{}\",\n",
        device.compute_major, device.compute_minor
    ));
    s.push_str(&format!(
        "    \"multiprocessor_count\": {},\n",
        device.multiprocessor_count
    ));
    s.push_str(&format!(
        "    \"total_memory_bytes\": {},\n",
        device.total_memory_bytes
    ));
    s.push_str(&format!(
        "    \"driver_version_int\": {}\n",
        device.driver_version
    ));
    s.push_str("  },\n");
    s.push_str("  \"cuda_runtime_and_precision\": {\n");
    s.push_str("    \"api\": \"CUDA Driver API (dlopen libcuda.so.1 via fd-cuda CudaSession)\",\n");
    s.push_str(&format!("    \"ptx_source\": \"{ptx_source}\",\n"));
    s.push_str("    \"ptx_target\": \"sm_75\",\n");
    s.push_str("    \"ptx_version\": \"7.0\",\n");
    s.push_str("    \"ptx_compiler\": \"cuda-oxide (LLVM NVPTX)\",\n");
    s.push_str(&format!(
        "    \"ptx_sha256\": \"{}\",\n",
        fd_chem::sha256_hex(RUST_PTX)
    ));
    s.push_str(
        "    \"precision\": \"FP32 grid/coords/accumulators/grads vs FP64 CPU reference\",\n",
    );
    s.push_str("    \"math_flags\": \"FP32 CUDA evaluation with approximate exponentials in Vina intra-pair terms\",\n");
    s.push_str(&format!("    \"grid_spacing_angstrom\": {GRID_SPACING},\n"));
    s.push_str(&format!(
        "    \"box_penalty_stiffness\": {BOX_PENALTY_STIFFNESS},\n"
    ));
    s.push_str(&format!("    \"warmup_iters\": {WARMUP_ITERS},\n"));
    s.push_str(&format!(
        "    \"default_timed_iters\": {DEFAULT_TIMED_ITERS}\n"
    ));
    s.push_str("  },\n");

    s.push_str("  \"complexes\": [\n");
    for (i, (f, upload_ms)) in fixtures.iter().zip(grid_uploads_ms).enumerate() {
        let comma = if i + 1 < fixtures.len() { "," } else { "" };
        s.push_str("    {\n");
        s.push_str(&format!("      \"id\": \"{}\",\n", f.id));
        s.push_str(&format!(
            "      \"ligand_pdbqt_atoms\": {},\n",
            f.pdbqt_atoms
        ));
        s.push_str(&format!(
            "      \"ligand_heavy_xs_atoms\": {},\n",
            f.heavy_xs_atoms
        ));
        s.push_str(&format!(
            "      \"active_torsions\": {},\n",
            f.active_torsions
        ));
        s.push_str(&format!(
            "      \"intra_pairs\": {},\n",
            f.intra_pairs_count
        ));
        s.push_str(&format!(
            "      \"receptor_pdbqt_atoms\": {},\n",
            f.receptor_pdbqt_atoms
        ));
        s.push_str(&format!(
            "      \"receptor_xs_sites\": {},\n",
            f.receptor_xs_sites
        ));
        s.push_str(&format!(
            "      \"grid_dims\": [{}, {}, {}],\n",
            f.grid_header.nx, f.grid_header.ny, f.grid_header.nz
        ));
        s.push_str(&format!(
            "      \"grid_values_f32\": {},\n",
            f.grid_values_f32.len()
        ));
        s.push_str(&format!(
            "      \"grid_bytes\": {},\n",
            f.grid_values_f32.len() * 4
        ));
        s.push_str(&format!(
            "      \"grid_build_ms\": {:.3},\n",
            f.grid_build_ms
        ));
        s.push_str(&format!("      \"grid_upload_ms\": {:.3}\n", upload_ms));
        s.push_str(&format!("    }}{comma}\n"));
    }
    s.push_str("  ],\n");

    s.push_str("  \"accuracy_checks\": [\n");
    for (i, (cid, map, acc)) in accuracy.iter().enumerate() {
        let comma = if i + 1 < accuracy.len() { "," } else { "" };
        s.push_str("    {\n");
        s.push_str(&format!("      \"complex\": \"{cid}\",\n"));
        s.push_str(&format!("      \"mapping\": \"{map}\",\n"));
        s.push_str(&format!(
            "      \"poses_checked\": {},\n",
            acc.poses_checked
        ));
        s.push_str(&format!(
            "      \"max_energy_abs_err\": {:.6e},\n",
            acc.max_energy_err
        ));
        s.push_str(&format!(
            "      \"max_energy_rel_err\": {:.6e},\n",
            acc.max_energy_rel_err
        ));
        s.push_str(&format!(
            "      \"max_grad_abs_err\": {:.6e},\n",
            acc.max_grad_err
        ));
        s.push_str(&format!(
            "      \"max_grad_interior_abs_err\": {:.6e},\n",
            acc.max_grad_interior_err
        ));
        s.push_str(&format!(
            "      \"boundary_grad_jumps\": {},\n",
            acc.boundary_grad_jumps
        ));
        s.push_str(&format!(
            "      \"max_fp64_abs_err\": {:.6e},\n",
            acc.max_total_err
        ));
        s.push_str(&format!(
            "      \"status_mismatches\": {}\n",
            acc.status_mismatches
        ));
        s.push_str(&format!("    }}{comma}\n"));
    }
    s.push_str("  ],\n");

    s.push_str("  \"benchmarks\": [\n");
    for (i, r) in rows.iter().enumerate() {
        let comma = if i + 1 < rows.len() { "," } else { "" };
        s.push_str("    {\n");
        s.push_str(&format!("      \"complex\": \"{}\",\n", r.complex_id));
        s.push_str(&format!(
            "      \"ligand_pdbqt_atoms\": {},\n",
            r.pdbqt_atoms
        ));
        s.push_str(&format!(
            "      \"ligand_heavy_xs_atoms\": {},\n",
            r.heavy_xs_atoms
        ));
        s.push_str(&format!(
            "      \"active_torsions\": {},\n",
            r.active_torsions
        ));
        s.push_str(&format!("      \"intra_pairs\": {},\n", r.intra_pairs));
        s.push_str(&format!("      \"batch_size\": {},\n", r.batch_size));
        s.push_str(&format!("      \"mapping\": \"{}\",\n", r.mapping));
        s.push_str(&format!("      \"warmup_iters\": {},\n", r.warmup_iters));
        s.push_str(&format!("      \"timed_iters\": {},\n", r.timed_iters));
        s.push_str(&format!(
            "      \"wall_median_ms\": {:.6},\n",
            r.wall.median
        ));
        s.push_str(&format!("      \"wall_p95_ms\": {:.6},\n", r.wall.p95));
        s.push_str(&format!("      \"wall_mean_ms\": {:.6},\n", r.wall.mean));
        s.push_str(&format!("      \"wall_min_ms\": {:.6},\n", r.wall.min));
        s.push_str(&format!("      \"wall_max_ms\": {:.6},\n", r.wall.max));
        s.push_str(&format!("      \"wall_total_ms\": {:.6},\n", r.wall.sum));
        s.push_str(&format!(
            "      \"api_total_median_ms\": {:.6},\n",
            r.total_api.median
        ));
        s.push_str(&format!(
            "      \"api_total_p95_ms\": {:.6},\n",
            r.total_api.p95
        ));
        s.push_str(&format!(
            "      \"htod_median_ms\": {:.6},\n",
            r.htod.median
        ));
        s.push_str(&format!("      \"htod_p95_ms\": {:.6},\n", r.htod.p95));
        s.push_str(&format!(
            "      \"kernel_median_ms\": {:.6},\n",
            r.kernel.median
        ));
        s.push_str(&format!("      \"kernel_p95_ms\": {:.6},\n", r.kernel.p95));
        s.push_str(&format!(
            "      \"dtoh_median_ms\": {:.6},\n",
            r.dtoh.median
        ));
        s.push_str(&format!("      \"dtoh_p95_ms\": {:.6},\n", r.dtoh.p95));
        s.push_str(&format!(
            "      \"host_alloc_sync_overhead_median_ms\": {:.6},\n",
            r.overhead_median_ms
        ));
        s.push_str(&format!(
            "      \"poses_per_sec_wall\": {:.2},\n",
            r.poses_per_sec_wall
        ));
        s.push_str(&format!(
            "      \"poses_per_sec_kernel\": {:.2}\n",
            r.poses_per_sec_kernel
        ));
        s.push_str(&format!("    }}{comma}\n"));
    }
    s.push_str("  ]\n");
    s.push_str("}\n");

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).expect("create parent dir");
        }
    }
    fs::write(path, s).expect("write manifest json");
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut json_out: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--json" {
            let val = args.get(i + 1).expect("--json requires a path");
            json_out = Some(PathBuf::from(val));
            i += 2;
        } else {
            panic!("unknown argument: {}", args[i]);
        }
    }

    let bench_start = Instant::now();
    let devices = probe_cuda_devices().expect("probe CUDA devices");
    let device = devices.first().expect("at least one CUDA device").clone();
    println!("=== FD-005 Blackwell GPU Profile ===");
    println!(
        "Device[{}]: {} | CC {}.{} | SMs={} | VRAM={:.2} GiB | Driver={}",
        device.ordinal,
        device.name,
        device.compute_major,
        device.compute_minor,
        device.multiprocessor_count,
        device.total_memory_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        device.driver_version
    );

    let session_t0 = Instant::now();
    let session = CudaSession::new(device.ordinal).expect("create CudaSession");
    let session_init_ms = session_t0.elapsed().as_secs_f64() * 1000.0;
    println!("CudaSession init (context + PTX JIT): {session_init_ms:.2} ms");

    let fixtures_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes");
    let mut fixtures = Vec::with_capacity(COMPLEX_IDS.len());
    let mut gpu_grids = Vec::with_capacity(COMPLEX_IDS.len());
    let mut grid_uploads_ms = Vec::with_capacity(COMPLEX_IDS.len());

    println!(
        "\n--- Prepared PDB Complexes & Persistent Receptor Grids (spacing={GRID_SPACING} A) ---"
    );
    for id in COMPLEX_IDS {
        let f = load_fixture(&fixtures_root, id);
        let up_t0 = Instant::now();
        let grid = session
            .upload_grid(f.grid_header, &f.grid_values_f32)
            .expect("upload receptor grid");
        let up_ms = up_t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "{:<4} | lig_pdbqt={:>2} heavy_xs={:>2} tor={:>2} intra_pairs={:>3} | rec_xs={:>4} | grid={}x{}x{} ({:.2} MiB) | build={:.1} ms upload={:.2} ms",
            f.id,
            f.pdbqt_atoms,
            f.heavy_xs_atoms,
            f.active_torsions,
            f.intra_pairs_count,
            f.receptor_xs_sites,
            f.grid_header.nx,
            f.grid_header.ny,
            f.grid_header.nz,
            (f.grid_values_f32.len() * 4) as f64 / (1024.0 * 1024.0),
            f.grid_build_ms,
            up_ms,
        );
        fixtures.push(f);
        gpu_grids.push(grid);
        grid_uploads_ms.push(up_ms);
    }

    println!("\n--- Identity-Pose Grid Sanity Check (GPU vs FP64 CPU Ref) ---");
    let mut ptx_source = "unknown";
    for (f, grid) in fixtures.iter().zip(&gpu_grids) {
        let id_coords = generate_pose_coords(f, 1, 0);
        for mapping in [
            GridKernelMapping::ThreadPerPose,
            GridKernelMapping::WarpPerPose,
        ] {
            let res = evaluate_poses_grid_rust(
                grid,
                &f.ligand_templates,
                &f.intra_pairs,
                VINA_WEIGHTS,
                &id_coords,
                1,
                mapping,
            )
            .expect("identity pose gpu eval");
            ptx_source = res.timing.ptx_source;
            assert_eq!(ptx_source, RUST_PTX_SOURCE);
            let acc = check_accuracy_against_fp64(f, &id_coords, 1, &res);
            assert_eq!(
                acc.status_mismatches, 0,
                "status mismatch on {} {:?}",
                f.id, mapping
            );
            assert!(
                acc.max_energy_rel_err < 1e-4,
                "energy relative error too large on {} {:?}: {}",
                f.id,
                mapping,
                acc.max_energy_rel_err
            );
            assert!(
                acc.max_grad_interior_err < 1e-3,
                "interior grad error too large on {} {:?}: {}",
                f.id,
                mapping,
                acc.max_grad_interior_err
            );
            let out = res.outputs[0];
            if mapping == GridKernelMapping::ThreadPerPose {
                println!(
                    "{:<4} | inter={:.6} intra={:.6} box={:.6} total={:.6} | max_e_err={:.3e} max_g_int={:.3e} bnd_jumps={}",
                    f.id,
                    out.inter_energy,
                    out.intra_energy,
                    out.box_penalty,
                    out.total_energy,
                    acc.max_energy_err,
                    acc.max_grad_interior_err,
                    acc.boundary_grad_jumps,
                );
            }
        }
    }

    println!("\n--- Batched Pose Throughput & Latency Profile ---");
    println!(
        "{:<4} {:>5} {:<13} {:>4} {:>8} {:>8} {:>8} {:>7} {:>7} {:>7} {:>8} {:>11} {:>12}",
        "cplx",
        "batch",
        "mapping",
        "iter",
        "wall_med",
        "wall_p95",
        "tot_wall",
        "htod",
        "kernel",
        "dtoh",
        "overhead",
        "wall_pose/s",
        "kern_pose/s"
    );

    let mut rows = Vec::new();
    let mut accuracy_rows = Vec::new();

    for (c_idx, (f, grid)) in fixtures.iter().zip(&gpu_grids).enumerate() {
        for &batch_size in &BATCH_SIZES {
            let seed = 0xFD00_5000_0000_0001u64 + (c_idx as u64) * 1000 + batch_size as u64;
            let coords = generate_pose_coords(f, batch_size, seed);

            for mapping in [
                GridKernelMapping::ThreadPerPose,
                GridKernelMapping::WarpPerPose,
            ] {
                let mut probe_ms = 0.0;
                for w in 0..WARMUP_ITERS {
                    let t0 = Instant::now();
                    let res = evaluate_poses_grid_rust(
                        grid,
                        &f.ligand_templates,
                        &f.intra_pairs,
                        VINA_WEIGHTS,
                        &coords,
                        batch_size,
                        mapping,
                    )
                    .expect("warmup eval");
                    let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
                    if w + 1 == WARMUP_ITERS {
                        probe_ms = elapsed;
                    }
                    if w == 0 && batch_size == ACCURACY_CHECK_BATCH_SIZE {
                        let acc = check_accuracy_against_fp64(f, &coords, batch_size, &res);
                        assert_eq!(
                            acc.status_mismatches, 0,
                            "status mismatch on {} {:?}",
                            f.id, mapping
                        );
                        accuracy_rows.push((f.id, mapping_label(mapping), acc));
                    }
                }

                let timed_iters = if probe_ms * (DEFAULT_TIMED_ITERS as f64) > MAX_CONFIG_BUDGET_MS
                {
                    ((MAX_CONFIG_BUDGET_MS / probe_ms).floor() as usize)
                        .clamp(MIN_TIMED_ITERS, DEFAULT_TIMED_ITERS)
                } else {
                    DEFAULT_TIMED_ITERS
                };

                let mut wall_samples = Vec::with_capacity(timed_iters);
                let mut api_total_samples = Vec::with_capacity(timed_iters);
                let mut htod_samples = Vec::with_capacity(timed_iters);
                let mut kernel_samples = Vec::with_capacity(timed_iters);
                let mut dtoh_samples = Vec::with_capacity(timed_iters);

                for _ in 0..timed_iters {
                    let t0 = Instant::now();
                    let res = evaluate_poses_grid_rust(
                        grid,
                        &f.ligand_templates,
                        &f.intra_pairs,
                        VINA_WEIGHTS,
                        &coords,
                        batch_size,
                        mapping,
                    )
                    .expect("timed eval");
                    let w_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    wall_samples.push(w_ms);
                    api_total_samples.push(res.timing.total_ms);
                    htod_samples.push(res.timing.htod_ms);
                    kernel_samples.push(res.timing.kernel_ms);
                    dtoh_samples.push(res.timing.dtoh_ms);
                }

                let wall = summarize(&wall_samples);
                let total_api = summarize(&api_total_samples);
                let htod = summarize(&htod_samples);
                let kernel = summarize(&kernel_samples);
                let dtoh = summarize(&dtoh_samples);
                let overhead_median_ms =
                    (wall.median - htod.median - kernel.median - dtoh.median).max(0.0);
                let poses_per_sec_wall = (batch_size as f64) / (wall.median * 1e-3);
                let poses_per_sec_kernel = (batch_size as f64) / (kernel.median * 1e-3);

                println!(
                    "{:<4} {:>5} {:<13} {:>4} {:>8.3} {:>8.3} {:>8.1} {:>7.3} {:>7.3} {:>7.3} {:>8.3} {:>11.0} {:>12.0}",
                    f.id,
                    batch_size,
                    mapping_label(mapping),
                    timed_iters,
                    wall.median,
                    wall.p95,
                    wall.sum,
                    htod.median,
                    kernel.median,
                    dtoh.median,
                    overhead_median_ms,
                    poses_per_sec_wall,
                    poses_per_sec_kernel,
                );

                rows.push(BenchmarkRow {
                    complex_id: f.id,
                    pdbqt_atoms: f.pdbqt_atoms,
                    heavy_xs_atoms: f.heavy_xs_atoms,
                    active_torsions: f.active_torsions,
                    intra_pairs: f.intra_pairs_count,
                    batch_size,
                    mapping: mapping_label(mapping),
                    warmup_iters: WARMUP_ITERS,
                    timed_iters,
                    wall,
                    total_api,
                    htod,
                    kernel,
                    dtoh,
                    overhead_median_ms,
                    poses_per_sec_wall,
                    poses_per_sec_kernel,
                });
            }
        }
    }

    println!(
        "\n--- FP64 Reference Accuracy Summary (1024 perturbed poses per complex & mapping) ---"
    );
    for (cid, map, acc) in &accuracy_rows {
        assert_eq!(acc.status_mismatches, 0, "status mismatch on {cid} {map}");
        assert!(
            acc.max_energy_rel_err < 1e-4,
            "energy rel err too large on {cid} {map}: {}",
            acc.max_energy_rel_err
        );
        assert!(
            acc.max_grad_interior_err < 1e-3,
            "interior grad err too large on {cid} {map}: {}",
            acc.max_grad_interior_err
        );
        println!(
            "{:<4} {:<13} | poses={} max_e_abs={:.3e} max_e_rel={:.3e} max_g_int={:.3e} max_g_all={:.3e} bnd_jumps={} status_mismatches={}",
            cid,
            map,
            acc.poses_checked,
            acc.max_energy_err,
            acc.max_energy_rel_err,
            acc.max_grad_interior_err,
            acc.max_grad_err,
            acc.boundary_grad_jumps,
            acc.status_mismatches
        );
    }

    let total_benchmark_sec = bench_start.elapsed().as_secs_f64();
    println!("\nPTX source: {ptx_source} | Total benchmark wall time: {total_benchmark_sec:.2} s");

    if let Some(path) = json_out {
        write_manifest_json(
            &path,
            &ProfileManifest {
                device: &device,
                ptx_source,
                session_init_ms,
                fixtures: &fixtures,
                grid_uploads_ms: &grid_uploads_ms,
                rows: &rows,
                accuracy: &accuracy_rows,
                total_benchmark_sec,
            },
        );
        println!("Wrote JSON manifest to {}", path.display());
    }
}
