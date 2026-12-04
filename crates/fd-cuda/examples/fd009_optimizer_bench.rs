//! FD-009 Blackwell Rust CUDA optimizer and receptor-grid benchmark.
//!
//! Zero-dependency `--release` harness over the four prepared real-PDB
//! complexes in `fixtures/pdb_complexes/` (`3ptb`, `1stp`, `1hsg`, `10gs`):
//!
//! * Part A: device receptor-grid build (`CudaSession::build_grid_on_device_rust`,
//!   0.375 A, Vina and Vinardo) vs a single-thread FP64 CPU reference build.
//! * Part B: matched-start batched local optimization (OPT-00..OPT-03) from the
//!   same seeded 64 poses, `max_evaluations = 128`.
//! * Part C: end-to-end `ferrumdock dock --backend cuda` (equal evaluation
//!   budget, calibrated equal-GPU-time budget, Vina vs Vinardo) with
//!   receptor-frame heavy-atom RMSD against `crystal_ligand_heavy.json`.
//!
//! Usage:
//!   cargo build --release -p fd-cli --bin ferrumdock -p fd-cuda --example fd009_optimizer_bench
//!   target/release/examples/fd009_optimizer_bench \
//!     --ferrumdock-bin target/release/ferrumdock --json /tmp/fd009-rust-optimizer.json
//!
//! `--compare-local-mappings --json FILE` runs only the paired warp/block
//! redocking experiment at equal requested work on the four native complexes.
//! Other options: `--fixtures DIR`, `--max-seconds N` (Part C stops launching
//! runs after this wall time, default 600), `--grid-repeats N` (default 5),
//! `--dock-seed N`, `--dock-seeds 42,43,44` (default 42,43,44),
//! `--lbfgs-history 3,5,7,11` (default 3,5,7,11), `--skip-dock`.
#![allow(dead_code)]

use fd_cuda::{
    CudaLocalOptimizerVariant, CudaScoringProfile, CudaSession, FdAtomSiteF32, FdGridHeaderF32,
    FdIntraPairU32, FdLigandAtomTemplateF32, FdLocalOptAtomF32, GpuLocalOptWorkspace,
    LocalOptLigandDesc, LocalOptOptions, LocalOptPoseF32, LocalOptTermination,
    LocalOptVariantParams, TorsionJointDesc, FD_LBFGS_MAX_HISTORY, FD_NO_XS_TYPE,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::env;
use std::f64::consts::{PI, TAU};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

const RUST_PTX_SOURCE: &str = "rust-bundled";
const RUST_PTX: &str = include_str!("../../../kernels/rust-ptx/fd_cuda_kernels.ptx");
const COMPLEX_IDS: [&str; 4] = ["3ptb", "1stp", "1hsg", "10gs"];
const GRID_SPACING: f64 = 0.375;
const BOX_PENALTY_STIFFNESS: f64 = 1000.0;
const VINA_CUTOFF: f64 = 8.0;
const NUM_POSES: usize = 64;
const POSE_SEED: u64 = 0xFD00_9000;
const LOCAL_EVALS: u32 = 128;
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

    fn element_atomic_number(self) -> u64 {
        match self {
            Self::H | Self::Hd => 1,
            Self::C | Self::A => 6,
            Self::N | Self::Na => 7,
            Self::O | Self::Oa => 8,
            Self::F => 9,
            Self::Mg => 12,
            Self::Si => 14,
            Self::P => 15,
            Self::S | Self::Sa => 16,
            Self::Cl => 17,
            Self::Ca => 20,
            Self::Mn => 25,
            Self::Fe => 26,
            Self::Zn => 30,
            Self::Br => 35,
            Self::I => 53,
            Self::At => 85,
        }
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct FdmolAtomMeta {
    formal_charge: Option<i8>,
    isotope: Option<u16>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FdmolBond {
    atom_a: usize,
    atom_b: usize,
    order_tag: u8,
    aromatic: bool,
    rotatable: bool,
}

struct FdmolGraph {
    atom_meta: BTreeMap<usize, FdmolAtomMeta>,
    bonds: Vec<FdmolBond>,
}

fn parse_fdmol_graph(path: &Path, serial_to_index: &BTreeMap<u32, usize>) -> FdmolGraph {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut atom_meta = BTreeMap::new();
    let mut bonds = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with("atom ") {
            let mut parts = line.split_ascii_whitespace();
            let _ = parts.next();
            let serial: u32 = parts.next().expect("atom serial").parse().expect("u32");
            let idx = serial_to_index[&serial];
            let mut meta = FdmolAtomMeta::default();
            for field in parts {
                if let Some((k, v)) = field.split_once('=') {
                    match k {
                        "formal_charge" => meta.formal_charge = Some(v.parse().expect("i8")),
                        "isotope" => meta.isotope = Some(v.parse().expect("u16")),
                        _ => {}
                    }
                }
            }
            atom_meta.insert(idx, meta);
            continue;
        }
        if !line.starts_with("bond ") {
            continue;
        }
        let parts: Vec<&str> = line.split_ascii_whitespace().collect();
        let sa: u32 = parts[1].parse().expect("bond serial a");
        let sb: u32 = parts[2].parse().expect("bond serial b");
        let order_tag = match parts[3] {
            "single" => 1,
            "double" => 2,
            "triple" => 3,
            "aromatic" => 4,
            other => panic!("unsupported bond order {other:?}"),
        };
        let aromatic = parts
            .iter()
            .find_map(|p| p.strip_prefix("aromatic="))
            .map(|v| v == "true")
            .expect("aromatic flag");
        let rot = parts
            .iter()
            .find_map(|p| p.strip_prefix("rotatable="))
            .map(|v| v == "true")
            .expect("rotatable flag");
        bonds.push(FdmolBond {
            atom_a: serial_to_index[&sa],
            atom_b: serial_to_index[&sb],
            order_tag,
            aromatic,
            rotatable: rot,
        });
    }
    FdmolGraph { atom_meta, bonds }
}

fn parse_fdmol_bonds(
    path: &Path,
    serial_to_index: &BTreeMap<u32, usize>,
) -> Vec<(usize, usize, bool)> {
    parse_fdmol_graph(path, serial_to_index)
        .bonds
        .into_iter()
        .map(|b| (b.atom_a, b.atom_b, b.rotatable))
        .collect()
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct GraphNodeLabel {
    element_key: u64,
    formal_charge: Option<i8>,
    isotope: Option<u16>,
    aromatic: bool,
    xs_type_id: Option<u32>,
    attached_h_count: u16,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct AutomorphismGroup {
    atom_count: usize,
    permutations: Vec<Vec<usize>>,
    exact: bool,
}

impl AutomorphismGroup {
    fn metric_name(&self) -> &'static str {
        if self.exact {
            "automorphism-exact-rmsd"
        } else {
            "automorphism-capped-rmsd"
        }
    }

    fn compute(
        labels: &[GraphNodeLabel],
        bonds: &[(usize, usize, u8)],
        max_automorphisms: usize,
    ) -> Self {
        let n = labels.len();
        assert!(n > 0 && max_automorphisms > 0);
        let mut adj: Vec<BTreeMap<usize, u8>> = vec![BTreeMap::new(); n];
        for &(a, b, tag) in bonds {
            assert!(a < n && b < n && a != b, "invalid bond endpoint");
            assert!(adj[a].insert(b, tag).is_none(), "duplicate bond");
            adj[b].insert(a, tag);
        }

        let signatures: Vec<(GraphNodeLabel, Vec<(u8, GraphNodeLabel)>)> = (0..n)
            .map(|i| {
                let mut neigh: Vec<(u8, GraphNodeLabel)> =
                    adj[i].iter().map(|(&nb, &tag)| (tag, labels[nb])).collect();
                neigh.sort();
                (labels[i], neigh)
            })
            .collect();

        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); n];
        for i in 0..n {
            for j in 0..n {
                if signatures[i] == signatures[j] {
                    buckets[i].push(j);
                }
            }
            if let Some(pos) = buckets[i].iter().position(|&x| x == i) {
                buckets[i].swap(0, pos);
            }
        }

        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| (buckets[i].len(), usize::MAX - adj[i].len(), i));

        let mut perm = vec![usize::MAX; n];
        let mut used = vec![false; n];
        let mut permutations = Vec::new();
        let mut truncated = false;

        struct Ctx<'a> {
            order: &'a [usize],
            adj: &'a [BTreeMap<usize, u8>],
            buckets: &'a [Vec<usize>],
            max_automorphisms: usize,
            perm: &'a mut [usize],
            used: &'a mut [bool],
            permutations: &'a mut Vec<Vec<usize>>,
            truncated: &'a mut bool,
        }

        fn dfs(depth: usize, ctx: &mut Ctx<'_>) {
            if *ctx.truncated {
                return;
            }
            if depth == ctx.order.len() {
                ctx.permutations.push(ctx.perm.to_vec());
                if ctx.permutations.len() >= ctx.max_automorphisms {
                    *ctx.truncated = true;
                }
                return;
            }
            let u = ctx.order[depth];
            for &v in &ctx.buckets[u] {
                if ctx.used[v] {
                    continue;
                }
                let ok = ctx.adj[u].iter().all(|(&u_nb, &tag)| {
                    let v_nb = ctx.perm[u_nb];
                    v_nb == usize::MAX || ctx.adj[v].get(&v_nb) == Some(&tag)
                });
                if !ok {
                    continue;
                }
                ctx.perm[u] = v;
                ctx.used[v] = true;
                dfs(depth + 1, ctx);
                ctx.used[v] = false;
                ctx.perm[u] = usize::MAX;
                if *ctx.truncated {
                    return;
                }
            }
        }

        let mut ctx = Ctx {
            order: &order,
            adj: &adj,
            buckets: &buckets,
            max_automorphisms,
            perm: &mut perm,
            used: &mut used,
            permutations: &mut permutations,
            truncated: &mut truncated,
        };
        dfs(0, &mut ctx);

        Self {
            atom_count: n,
            permutations,
            exact: !truncated,
        }
    }
}

struct ParsedLigand {
    atoms: Vec<RawAtom>,
    xs_types: Vec<Option<u32>>,
    root_indices: Vec<usize>,
    branches: Vec<BranchDef>,
    intra_pairs: Vec<FdIntraPairU32>,
    heavy_atom_indices: Vec<usize>,
    templates: Vec<FdLigandAtomTemplateF32>,
    automorphisms: AutomorphismGroup,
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

    let fdmol = parse_fdmol_graph(&dir.join("ligand.fdmol"), &serial_to_index);
    let bonds: Vec<(usize, usize, bool)> = fdmol
        .bonds
        .iter()
        .map(|b| (b.atom_a, b.atom_b, b.rotatable))
        .collect();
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

    // Heavy-atom graph automorphisms for symmetry-corrected RMSD.
    let mut full_to_heavy = vec![None; atoms.len()];
    for (hi, &full_idx) in heavy_atom_indices.iter().enumerate() {
        full_to_heavy[full_idx] = Some(hi);
    }
    let mut heavy_arom = vec![false; heavy_atom_indices.len()];
    let mut attached_h = vec![0u16; heavy_atom_indices.len()];
    let mut heavy_bonds = Vec::new();
    for b in &fdmol.bonds {
        match (full_to_heavy[b.atom_a], full_to_heavy[b.atom_b]) {
            (Some(ha), Some(hb)) => {
                heavy_arom[ha] |= b.aromatic;
                heavy_arom[hb] |= b.aromatic;
                let tag = (b.order_tag << 1) | u8::from(b.aromatic);
                heavy_bonds.push((ha, hb, tag));
            }
            (Some(ha), None) => attached_h[ha] += 1,
            (None, Some(hb)) => attached_h[hb] += 1,
            (None, None) => {}
        }
    }
    let heavy_labels: Vec<GraphNodeLabel> = heavy_atom_indices
        .iter()
        .enumerate()
        .map(|(hi, &full_idx)| {
            let meta = fdmol.atom_meta.get(&full_idx).copied().unwrap_or_default();
            GraphNodeLabel {
                element_key: atoms[full_idx].ad_type.element_atomic_number(),
                formal_charge: meta.formal_charge,
                isotope: meta.isotope,
                aromatic: heavy_arom[hi],
                xs_type_id: xs_types[full_idx],
                attached_h_count: attached_h[hi],
            }
        })
        .collect();
    let automorphisms = AutomorphismGroup::compute(&heavy_labels, &heavy_bonds, 1024);

    ParsedLigand {
        atoms,
        xs_types,
        root_indices,
        branches,
        intra_pairs,
        heavy_atom_indices,
        templates,
        automorphisms,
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

fn load_crystal_heavy(dir: &Path) -> Vec<[f64; 3]> {
    let text = fs::read_to_string(dir.join("crystal_ligand_heavy.json")).expect("crystal json");
    let mut coords = Vec::new();
    let mut rest = text.as_str();
    while let Some(pos) = rest.find("\"coords\"") {
        let after = &rest[pos + 8..];
        let lb = after.find('[').expect("[");
        let rb = after[lb + 1..].find(']').expect("]");
        let v: Vec<f64> = after[lb + 1..lb + 1 + rb]
            .split(',')
            .map(|s| s.trim().parse().expect("coord"))
            .collect();
        coords.push([v[0], v[1], v[2]]);
        rest = &after[lb + 1 + rb + 1..];
    }
    coords
}

// ---------------------------------------------------------------------------
// Minimal JSON writer.
// ---------------------------------------------------------------------------

enum J {
    Null,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Num(f64),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

fn obj(items: Vec<(&str, J)>) -> J {
    J::Obj(items.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}
fn s(x: &str) -> J {
    J::Str(x.to_string())
}
fn n(x: f64) -> J {
    J::Num(x)
}
fn i(x: usize) -> J {
    J::Int(x as i64)
}
fn u(x: u64) -> J {
    J::Uint(x)
}
fn stats_json(d: &DistStats) -> J {
    obj(vec![
        ("mean", n(d.mean)),
        ("median", n(d.median)),
        ("min", n(d.min)),
        ("max", n(d.max)),
        ("p95", n(d.p95)),
    ])
}

fn write_json(j: &J, level: usize, out: &mut String) {
    let pad = |l: usize| "  ".repeat(l);
    match j {
        J::Null => out.push_str("null"),
        J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        J::Int(v) => {
            let _ = write!(out, "{v}");
        }
        J::Uint(v) => {
            let _ = write!(out, "{v}");
        }
        J::Num(v) if v.is_finite() => {
            let _ = write!(out, "{v}");
        }
        J::Num(_) => out.push_str("null"),
        J::Str(v) => {
            out.push('"');
            for c in v.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    c if (c as u32) < 0x20 => {
                        let _ = write!(out, "\\u{:04x}", c as u32);
                    }
                    c => out.push(c),
                }
            }
            out.push('"');
        }
        J::Arr(items) if items.is_empty() => out.push_str("[]"),
        J::Arr(items) => {
            out.push_str("[\n");
            for (idx, item) in items.iter().enumerate() {
                out.push_str(&pad(level + 1));
                write_json(item, level + 1, out);
                out.push_str(if idx + 1 < items.len() { ",\n" } else { "\n" });
            }
            let _ = write!(out, "{}]", pad(level));
        }
        J::Obj(items) => {
            out.push_str("{\n");
            for (idx, (k, v)) in items.iter().enumerate() {
                let _ = write!(out, "{}\"{k}\": ", pad(level + 1));
                write_json(v, level + 1, out);
                out.push_str(if idx + 1 < items.len() { ",\n" } else { "\n" });
            }
            let _ = write!(out, "{}}}", pad(level));
        }
    }
}

fn profile_name(p: CudaScoringProfile) -> &'static str {
    match p {
        CudaScoringProfile::Vina => "vina",
        CudaScoringProfile::Vinardo => "vinardo",
    }
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

// ---------------------------------------------------------------------------
// Part A: GPU vs CPU FP64 grid build.
// ---------------------------------------------------------------------------

fn run_grid_part(
    session: &CudaSession,
    fx: &Fixture,
    profile: CudaScoringProfile,
    repeats: usize,
) -> (J, fd_cuda::GpuReceptorGrid, fd_cuda::PairBatchTiming) {
    let t0 = Instant::now();
    let (header, cpu_values) =
        build_cpu_grid(&fx.receptor_sites, fx.box_center, fx.box_size, profile);
    let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let sites: Vec<FdAtomSiteF32> = fx
        .receptor_sites
        .iter()
        .map(|(p, t)| {
            profile
                .xs_site(*t, [p.x as f32, p.y as f32, p.z as f32])
                .expect("xs site")
        })
        .collect();
    let weights = profile.default_weights();
    // One untimed warm-up build (module JIT, allocator, clocks).
    let _ = session
        .build_grid_on_device_rust(header, &sites, weights, profile)
        .expect("warm-up grid build");
    let (mut kernel, mut wall, mut htod, mut dtoh) = (vec![], vec![], vec![], vec![]);
    let mut last = None;
    for _ in 0..repeats {
        let t = Instant::now();
        let (grid, timing) = session
            .build_grid_on_device_rust(header, &sites, weights, profile)
            .expect("grid build");
        wall.push(t.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(timing.ptx_source, RUST_PTX_SOURCE);
        kernel.push(timing.kernel_ms);
        htod.push(timing.htod_ms);
        dtoh.push(timing.dtoh_ms);
        last = Some((grid, timing));
    }
    let (grid, timing) = last.expect("at least one repeat");
    let gpu_values = grid.read_values().expect("read grid");
    assert_eq!(gpu_values.len(), cpu_values.len());
    let (mut max_abs, mut max_rel, mut sum_abs) = (0.0f64, 0.0f64, 0.0f64);
    let mut worst_type = 0usize;
    let node_count = (header.nx * header.ny * header.nz) as usize;
    let mut max_cpu_abs = 0.0f64;
    for (idx, (g, c)) in gpu_values.iter().zip(&cpu_values).enumerate() {
        let (g, c) = (f64::from(*g), f64::from(*c));
        let e = (g - c).abs();
        sum_abs += e;
        max_cpu_abs = max_cpu_abs.max(c.abs());
        if e > max_abs {
            max_abs = e;
            worst_type = idx / node_count;
        }
        max_rel = max_rel.max(e / c.abs().max(1.0));
    }
    let k = mean(&kernel);
    let w = mean(&wall);
    let json = obj(vec![
        ("complex", s(fx.id)),
        ("profile", s(profile_name(profile))),
        ("spacing_angstrom", n(GRID_SPACING)),
        (
            "nodes",
            Obj3(header.nx as usize, header.ny as usize, header.nz as usize),
        ),
        ("grid_values", i(gpu_values.len())),
        ("receptor_pdbqt_atoms", i(fx.receptor_pdbqt_atoms)),
        ("receptor_xs_sites", i(fx.receptor_sites.len())),
        ("cpu_fp64_single_thread_ms", n(cpu_ms)),
        ("gpu_repeats", i(repeats)),
        ("gpu_kernel_ms_mean", n(k)),
        (
            "gpu_kernel_ms_min",
            n(kernel.iter().cloned().fold(f64::MAX, f64::min)),
        ),
        ("gpu_host_wall_ms_mean", n(w)),
        (
            "gpu_host_wall_ms_min",
            n(wall.iter().cloned().fold(f64::MAX, f64::min)),
        ),
        ("gpu_htod_ms_mean", n(mean(&htod))),
        ("gpu_dtoh_validation_readback_ms_mean", n(mean(&dtoh))),
        ("speedup_kernel_only", n(cpu_ms / k)),
        ("speedup_host_wall", n(cpu_ms / w)),
        ("max_abs_error_vs_cpu_fp64_f32", n(max_abs)),
        ("max_abs_error_type_id", i(worst_type)),
        ("max_rel_error_vs_max_abs_cpu_or_1", n(max_rel)),
        ("mean_abs_error", n(sum_abs / gpu_values.len() as f64)),
        ("max_abs_cpu_value", n(max_cpu_abs)),
    ]);
    (json, grid, timing)
}

#[allow(non_snake_case)]
fn Obj3(x: usize, y: usize, z: usize) -> J {
    J::Arr(vec![i(x), i(y), i(z)])
}

// ---------------------------------------------------------------------------
// Part B: matched-start local optimization.
// ---------------------------------------------------------------------------

fn variant_label(v: CudaLocalOptimizerVariant) -> &'static str {
    match v {
        CudaLocalOptimizerVariant::Opt00Bfgs => "opt00",
        CudaLocalOptimizerVariant::Opt01Lbfgs => "opt01",
        CudaLocalOptimizerVariant::Opt02CautiousLbfgs => "opt02",
        CudaLocalOptimizerVariant::Opt03Adadelta => "opt03",
    }
}

fn run_opt_part(
    fx: &Fixture,
    profile: CudaScoringProfile,
    grid: &fd_cuda::GpuReceptorGrid,
    poses: &[LocalOptPoseF32],
) -> J {
    let desc = build_ligand_desc(fx, profile);
    let mut ws =
        GpuLocalOptWorkspace::new_rust(grid, &desc, profile.default_weights(), poses.len())
            .expect("workspace");
    let params = LocalOptVariantParams::default();
    let base = LocalOptOptions {
        max_evaluations: LOCAL_EVALS,
        ..LocalOptOptions::default()
    };
    // Initial energy: one-evaluation solve returns the start state objective.
    let one = ws
        .minimize_batch_with_variant(
            grid,
            CudaLocalOptimizerVariant::Opt00Bfgs,
            poses,
            LocalOptOptions {
                max_evaluations: 1,
                ..base
            },
            params,
        )
        .expect("initial energy");
    let init_ok = one.results.iter().all(|r| r.evaluations == 1);
    let init: Vec<f64> = one
        .results
        .iter()
        .map(|r| f64::from(r.total_energy))
        .collect();
    let mut variants = Vec::new();
    let mut device = None;
    for variant in CudaLocalOptimizerVariant::ALL {
        let warm = ws
            .minimize_batch_with_variant(grid, variant, poses, base, params)
            .expect("warm-up batch");
        drop(warm);
        let (mut kernel, mut wall) = (vec![], vec![]);
        let mut first = None;
        let mut deterministic = true;
        for rep in 0..OPT_REPEATS {
            let t = Instant::now();
            let res = ws
                .minimize_batch_with_variant(grid, variant, poses, base, params)
                .expect("timed batch");
            wall.push(t.elapsed().as_secs_f64() * 1000.0);
            kernel.push(res.timing.kernel_ms);
            if rep == 0 {
                first = Some(res);
            } else if let Some(f) = &first {
                deterministic &= f
                    .results
                    .iter()
                    .zip(&res.results)
                    .all(|(a, b)| a.total_energy.to_bits() == b.total_energy.to_bits());
            }
        }
        let res = first.expect("one repeat");
        assert_eq!(res.timing.ptx_source, RUST_PTX_SOURCE);
        device.get_or_insert_with(|| res.timing.clone());
        let energies: Vec<f64> = res
            .results
            .iter()
            .map(|r| f64::from(r.total_energy))
            .collect();
        let evals: Vec<f64> = res
            .results
            .iter()
            .map(|r| f64::from(r.evaluations))
            .collect();
        let iters: Vec<f64> = res
            .results
            .iter()
            .map(|r| f64::from(r.iterations))
            .collect();
        let mut term: BTreeMap<&str, usize> = [
            "gradient-converged",
            "maximum-iterations",
            "maximum-evaluations",
            "line-search-failed",
            "numerical-failure",
            "best-state-not-converged",
        ]
        .into_iter()
        .map(|k| (k, 0))
        .collect();
        for r in &res.results {
            let label = match r.termination {
                LocalOptTermination::GradientConverged => "gradient-converged",
                LocalOptTermination::MaximumIterations => "maximum-iterations",
                LocalOptTermination::MaximumEvaluations => "maximum-evaluations",
                LocalOptTermination::LineSearchFailed => "line-search-failed",
                LocalOptTermination::NumericalFailure => "numerical-failure",
                LocalOptTermination::BestStateNotConverged => "best-state-not-converged",
            };
            *term.get_mut(label).unwrap() += 1;
        }
        let feasible = res.results.iter().filter(|r| r.is_feasible(1e-3)).count();
        let improved = res
            .results
            .iter()
            .zip(&init)
            .filter(|(r, e)| f64::from(r.total_energy) <= **e)
            .count();
        variants.push(obj(vec![
            ("optimizer", s(variant_label(variant))),
            ("kernel", s(variant.kernel_name())),
            ("final_energy", stats_json(&summarize(&energies))),
            ("mean_evaluations", n(mean(&evals))),
            ("mean_iterations", n(mean(&iters))),
            (
                "termination",
                J::Obj(
                    term.into_iter()
                        .map(|(k, v)| (k.to_string(), i(v)))
                        .collect(),
                ),
            ),
            ("feasible_within_1e-3_box", i(feasible)),
            ("final_not_worse_than_initial", i(improved)),
            ("kernel_ms_mean", n(mean(&kernel))),
            (
                "kernel_ms_min",
                n(kernel.iter().cloned().fold(f64::MAX, f64::min)),
            ),
            ("wall_ms_mean", n(mean(&wall))),
            ("timed_repeats", i(OPT_REPEATS)),
            ("bitwise_repeatable_across_repeats", J::Bool(deterministic)),
        ]));
    }
    let d = device.expect("device timing");
    obj(vec![
        ("complex", s(fx.id)),
        ("profile", s(profile_name(profile))),
        ("poses", i(poses.len())),
        ("max_evaluations", i(LOCAL_EVALS as usize)),
        ("ligand_atoms", i(fx.ligand.atoms.len())),
        ("ligand_xs_atoms", i(fx.ligand.heavy_atom_indices.len())),
        ("torsions", i(fx.ligand.branches.len())),
        ("intra_pairs", i(fx.ligand.intra_pairs.len())),
        ("device_name", s(&d.device_name)),
        ("driver_version", i(d.driver_version as usize)),
        (
            "compute_capability",
            s(&format!(
                "{}.{}",
                d.compute_capability.0, d.compute_capability.1
            )),
        ),
        ("ptx_source", s(d.ptx_source)),
        ("initial_energy", stats_json(&summarize(&init))),
        ("initial_energy_one_evaluation_check", J::Bool(init_ok)),
        ("variants", J::Arr(variants)),
    ])
}

fn run_opt01_history_ablation(
    fx: &Fixture,
    profile: CudaScoringProfile,
    grid: &fd_cuda::GpuReceptorGrid,
    poses: &[LocalOptPoseF32],
    histories: &[u32],
) -> J {
    let desc = build_ligand_desc(fx, profile);
    let mut ws =
        GpuLocalOptWorkspace::new_rust(grid, &desc, profile.default_weights(), poses.len())
            .expect("workspace");
    let base = LocalOptOptions {
        max_evaluations: LOCAL_EVALS,
        ..LocalOptOptions::default()
    };
    let one = ws
        .minimize_batch_with_variant(
            grid,
            CudaLocalOptimizerVariant::Opt00Bfgs,
            poses,
            LocalOptOptions {
                max_evaluations: 1,
                ..base
            },
            LocalOptVariantParams::default(),
        )
        .expect("initial energy");
    let init: Vec<f64> = one
        .results
        .iter()
        .map(|r| f64::from(r.total_energy))
        .collect();

    let mut rows = Vec::new();
    for &history in histories {
        let params = LocalOptVariantParams {
            lbfgs_history: history,
            ..LocalOptVariantParams::default()
        };
        let warm = ws.minimize_batch_with_variant(
            grid,
            CudaLocalOptimizerVariant::Opt01Lbfgs,
            poses,
            base,
            params,
        );
        match warm {
            Err(err) => {
                rows.push(obj(vec![
                    ("lbfgs_history", i(history as usize)),
                    ("status", s("rejected")),
                    ("supported_on_cuda", J::Bool(false)),
                    ("cuda_max_lbfgs_history", i(FD_LBFGS_MAX_HISTORY as usize)),
                    ("error", s(&err.to_string())),
                    ("final_energy", J::Null),
                    ("mean_evaluations", J::Null),
                    ("mean_iterations", J::Null),
                    ("termination", J::Null),
                    ("feasible_within_1e-3_box", J::Null),
                    ("final_not_worse_than_initial", J::Null),
                    ("kernel_ms_mean", J::Null),
                    ("kernel_ms_min", J::Null),
                    ("wall_ms_mean", J::Null),
                    ("timed_repeats", i(0)),
                    ("bitwise_repeatable_across_repeats", J::Null),
                ]));
            }
            Ok(warm_res) => {
                assert_eq!(warm_res.timing.ptx_source, RUST_PTX_SOURCE);
                drop(warm_res);
                let (mut kernel, mut wall) = (vec![], vec![]);
                let mut first = None;
                let mut deterministic = true;
                for rep in 0..OPT_REPEATS {
                    let t = Instant::now();
                    let res = ws
                        .minimize_batch_with_variant(
                            grid,
                            CudaLocalOptimizerVariant::Opt01Lbfgs,
                            poses,
                            base,
                            params,
                        )
                        .expect("timed opt01 history batch");
                    wall.push(t.elapsed().as_secs_f64() * 1000.0);
                    kernel.push(res.timing.kernel_ms);
                    if rep == 0 {
                        first = Some(res);
                    } else if let Some(f) = &first {
                        deterministic &= f
                            .results
                            .iter()
                            .zip(&res.results)
                            .all(|(a, b)| a.total_energy.to_bits() == b.total_energy.to_bits());
                    }
                }
                let res = first.expect("one repeat");
                let energies: Vec<f64> = res
                    .results
                    .iter()
                    .map(|r| f64::from(r.total_energy))
                    .collect();
                let evals: Vec<f64> = res
                    .results
                    .iter()
                    .map(|r| f64::from(r.evaluations))
                    .collect();
                let iters: Vec<f64> = res
                    .results
                    .iter()
                    .map(|r| f64::from(r.iterations))
                    .collect();
                let mut term: BTreeMap<&str, usize> = [
                    "gradient-converged",
                    "maximum-iterations",
                    "maximum-evaluations",
                    "line-search-failed",
                    "numerical-failure",
                    "best-state-not-converged",
                ]
                .into_iter()
                .map(|k| (k, 0))
                .collect();
                for r in &res.results {
                    let label = match r.termination {
                        LocalOptTermination::GradientConverged => "gradient-converged",
                        LocalOptTermination::MaximumIterations => "maximum-iterations",
                        LocalOptTermination::MaximumEvaluations => "maximum-evaluations",
                        LocalOptTermination::LineSearchFailed => "line-search-failed",
                        LocalOptTermination::NumericalFailure => "numerical-failure",
                        LocalOptTermination::BestStateNotConverged => "best-state-not-converged",
                    };
                    *term.get_mut(label).unwrap() += 1;
                }
                let feasible = res.results.iter().filter(|r| r.is_feasible(1e-3)).count();
                let improved = res
                    .results
                    .iter()
                    .zip(&init)
                    .filter(|(r, e)| f64::from(r.total_energy) <= **e)
                    .count();
                rows.push(obj(vec![
                    ("lbfgs_history", i(history as usize)),
                    ("status", s("completed")),
                    ("supported_on_cuda", J::Bool(true)),
                    ("cuda_max_lbfgs_history", i(FD_LBFGS_MAX_HISTORY as usize)),
                    ("error", J::Null),
                    ("final_energy", stats_json(&summarize(&energies))),
                    ("mean_evaluations", n(mean(&evals))),
                    ("mean_iterations", n(mean(&iters))),
                    (
                        "termination",
                        J::Obj(
                            term.into_iter()
                                .map(|(k, v)| (k.to_string(), i(v)))
                                .collect(),
                        ),
                    ),
                    ("feasible_within_1e-3_box", i(feasible)),
                    ("final_not_worse_than_initial", i(improved)),
                    ("kernel_ms_mean", n(mean(&kernel))),
                    (
                        "kernel_ms_min",
                        n(kernel.iter().cloned().fold(f64::MAX, f64::min)),
                    ),
                    ("wall_ms_mean", n(mean(&wall))),
                    ("timed_repeats", i(OPT_REPEATS)),
                    ("bitwise_repeatable_across_repeats", J::Bool(deterministic)),
                ]));
            }
        }
    }

    obj(vec![
        ("complex", s(fx.id)),
        ("profile", s(profile_name(profile))),
        ("optimizer", s("opt01")),
        ("poses", i(poses.len())),
        ("max_evaluations", i(LOCAL_EVALS as usize)),
        ("histories", J::Arr(rows)),
    ])
}

// ---------------------------------------------------------------------------
// Part C: end-to-end `ferrumdock dock`.
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct DockSpec {
    complex: &'static str,
    optimizer: &'static str,
    scoring: &'static str,
    forced_mapping: Option<&'static str>,
    exhaustiveness: u32,
    mc_steps: u32,
    local_evals: u32,
    seed: u64,
}

/// Metrics are `None` until parsed from stdout/poses; unavailable values are
/// serialized as JSON `null`, never as zero.
#[derive(Default, Clone)]
struct DockOut {
    ran: bool,
    error: String,
    best_score: Option<f64>,
    total_evaluations: Option<f64>,
    gpu_kernel_ms: Option<f64>,
    gpu_grid_kernel_ms: Option<f64>,
    grid_build_ms: Option<f64>,
    total_ms: Option<f64>,
    /// `None` when the process never started (spawn failure) or was skipped.
    wall_ms: Option<f64>,
    modes: Option<usize>,
    rmsd_top1: Option<f64>,
    rmsd_min: Option<f64>,
    rmsd_min_rank: Option<usize>,
    sym_rmsd_top1: Option<f64>,
    sym_rmsd_min: Option<f64>,
    sym_rmsd_min_rank: Option<usize>,
    automorphism_count: usize,
    automorphism_exact: bool,
    cuda_device: String,
    observed_mapping: Option<String>,
    /// `ptx=` token of the `cuda_device` line; only `rust-bundled` is accepted.
    ptx_source: Option<String>,
}

impl DockOut {
    /// A run counts as completed only when every required metric is finite.
    fn completed(&self) -> bool {
        let fin = |v: Option<f64>| v.is_some_and(f64::is_finite);
        self.ran
            && self.error.is_empty()
            && fin(self.best_score)
            && fin(self.total_evaluations)
            && fin(self.gpu_kernel_ms)
            && fin(self.total_ms)
            && fin(self.wall_ms)
            && fin(self.rmsd_top1)
            && fin(self.rmsd_min)
            && fin(self.sym_rmsd_top1)
            && fin(self.sym_rmsd_min)
            && self.ptx_source.as_deref() == Some(RUST_PTX_SOURCE)
    }

    fn missing_metrics(&self) -> String {
        let fin = |v: Option<f64>| v.is_some_and(f64::is_finite);
        [
            ("best_reported_score_kcal_mol", fin(self.best_score)),
            ("total_evaluations", fin(self.total_evaluations)),
            ("gpu_kernel_ms", fin(self.gpu_kernel_ms)),
            ("total_ms", fin(self.total_ms)),
            ("process_wall_ms", fin(self.wall_ms)),
            ("rmsd_top1", fin(self.rmsd_top1)),
            ("rmsd_min", fin(self.rmsd_min)),
            ("sym_rmsd_top1", fin(self.sym_rmsd_top1)),
            ("sym_rmsd_min", fin(self.sym_rmsd_min)),
            (
                "ptx_source",
                self.ptx_source.as_deref() == Some(RUST_PTX_SOURCE),
            ),
        ]
        .iter()
        .filter(|(_, ok)| !ok)
        .map(|(k, _)| *k)
        .collect::<Vec<_>>()
        .join(", ")
    }
}

fn variant_params_json(p: &LocalOptVariantParams) -> J {
    obj(vec![
        ("lbfgs_history", i(p.lbfgs_history as usize)),
        ("cautious_eps", n(f64::from(p.cautious_eps))),
        ("curvature_c2", n(f64::from(p.curvature_c2))),
        ("max_step", n(f64::from(p.max_step))),
        ("adadelta_rho", n(f64::from(p.adadelta_rho))),
        ("adadelta_eps", n(f64::from(p.adadelta_eps))),
        (
            "adadelta_max_step_norm",
            n(f64::from(p.adadelta_max_step_norm)),
        ),
    ])
}

/// Effective parameters `ferrumdock dock` hands to the CUDA optimizer: the
/// `fd-optim` defaults (history capped at 7), with `dock` overriding the
/// ADADELTA regularizer and step cap for opt03 only (`dock.rs`).
fn dock_effective_params(optimizer: &str) -> LocalOptVariantParams {
    let mut p = LocalOptVariantParams::default();
    if optimizer == "opt03" {
        p.adadelta_eps = 1e-3;
        p.adadelta_max_step_norm = 0.5;
    }
    p
}

fn opt_n(x: Option<f64>) -> J {
    match x {
        Some(v) if v.is_finite() => n(v),
        _ => J::Null,
    }
}

fn opt_s(x: Option<&str>) -> J {
    x.map_or(J::Null, s)
}

/// Reads the PTX provenance field from the CLI device tuple, independently of
/// the positions of the other fields.
fn parse_cuda_ptx_source(device: &str) -> Option<String> {
    let (_, inner) = device.trim().strip_suffix(')')?.rsplit_once('(')?;
    inner
        .split(',')
        .find_map(|field| field.trim().strip_prefix("ptx="))
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(str::to_string)
}

fn opt_i(x: Option<usize>) -> J {
    x.map_or(J::Null, i)
}

fn opt_fmt(x: Option<f64>, width: usize, prec: usize) -> String {
    x.map_or_else(
        || format!("{:>width$}", "n/a"),
        |v| format!("{v:>width$.prec$}"),
    )
}

fn parse_pose_models(path: &Path) -> Result<Vec<Vec<[f64; 3]>>, String> {
    let text =
        fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut models = Vec::new();
    let mut cur: Vec<[f64; 3]> = Vec::new();
    for line in text.lines() {
        if line.starts_with("MODEL") {
            cur.clear();
        } else if line.starts_with("ENDMDL") {
            models.push(std::mem::take(&mut cur));
        } else if line.starts_with("ATOM") || line.starts_with("HETATM") {
            let ad = line.split_ascii_whitespace().last().unwrap_or("");
            if ad == "H" || ad == "HD" {
                continue;
            }
            let c = |a: usize, b: usize| {
                line.get(a..b)
                    .and_then(|t| t.trim().parse::<f64>().ok())
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| format!("malformed pose coordinate in line: {line}"))
            };
            cur.push([c(30, 38)?, c(38, 46)?, c(46, 54)?]);
        }
    }
    if !cur.is_empty() {
        return Err("truncated poses.pdbqt: MODEL without ENDMDL".to_string());
    }
    Ok(models)
}

fn heavy_rmsd(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    let sum: f64 = a
        .iter()
        .zip(b)
        .map(|(p, q)| (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f64>())
        .sum();
    (sum / a.len() as f64).sqrt()
}

fn sym_heavy_rmsd(a: &[[f64; 3]], b: &[[f64; 3]], group: &AutomorphismGroup) -> f64 {
    assert_eq!(a.len(), group.atom_count);
    assert_eq!(b.len(), group.atom_count);
    let mut best_sq = f64::INFINITY;
    for perm in &group.permutations {
        let mut sum_sq = 0.0;
        for (i, &mapped) in perm.iter().enumerate() {
            let p = a[i];
            let q = b[mapped];
            sum_sq += (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2);
        }
        if sum_sq < best_sq {
            best_sq = sum_sq;
        }
    }
    (best_sq / a.len() as f64).sqrt()
}

fn run_dock(
    bin: &Path,
    fx: &Fixture,
    spec: &DockSpec,
    crystal: &[[f64; 3]],
    seq: usize,
) -> DockOut {
    let out_dir = env::temp_dir().join(format!("fd009-bench-{}-{seq}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    let started = Instant::now();
    let mut cmd = Command::new(bin);
    cmd.arg("dock")
        .args(["--receptor"])
        .arg(fx.dir.join("receptor.fdmol"))
        .arg("--ligand")
        .arg(fx.dir.join("ligand.fdmol"))
        .arg("--box-json")
        .arg(fx.dir.join("box.json"))
        .arg("--out-dir")
        .arg(&out_dir)
        .args(["--backend", "cuda", "--optimizer", spec.optimizer])
        .args(["--scoring", spec.scoring])
        .args(["--seed", &spec.seed.to_string()])
        .args(["--exhaustiveness", &spec.exhaustiveness.to_string()])
        .args(["--mc-steps", &spec.mc_steps.to_string()])
        .args(["--local-evals", &spec.local_evals.to_string()]);
    if let Some(mapping) = spec.forced_mapping {
        cmd.args(["--cuda-mapping", mapping]);
    }
    let result = cmd.output();
    let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
    let mut out = DockOut {
        wall_ms: result.is_ok().then_some(wall_ms),
        ..DockOut::default()
    };
    match result {
        Err(e) => out.error = format!("spawn failed: {e}"),
        Ok(o) if !o.status.success() => {
            out.error = format!(
                "exit {:?}: {}",
                o.status.code(),
                String::from_utf8_lossy(&o.stderr).trim()
            )
        }
        Ok(o) => {
            out.ran = true;
            let text = String::from_utf8_lossy(&o.stdout);
            for line in text.lines() {
                let Some((k, v)) = line.split_once(" = ") else {
                    continue;
                };
                let num = || {
                    v.split_whitespace()
                        .next()
                        .and_then(|t| t.parse::<f64>().ok())
                };
                match k {
                    "best_reported_score_kcal_mol" => {
                        out.best_score = num().filter(|v| v.is_finite())
                    }
                    "total_evaluations" => out.total_evaluations = num().filter(|v| v.is_finite()),
                    "gpu_kernel_ms" => out.gpu_kernel_ms = num().filter(|v| v.is_finite()),
                    "gpu_grid_kernel_ms" => {
                        out.gpu_grid_kernel_ms = num().filter(|v| v.is_finite())
                    }
                    "grid_build_ms" => out.grid_build_ms = num().filter(|v| v.is_finite()),
                    "total_ms" => out.total_ms = num().filter(|v| v.is_finite()),
                    "modes_written" => out.modes = num().filter(|v| *v >= 0.0).map(|v| v as usize),
                    "cuda_mapping" => out.observed_mapping = Some(v.to_owned()),
                    "cuda_device" => {
                        out.cuda_device = v.to_string();
                        out.ptx_source = parse_cuda_ptx_source(v);
                    }
                    _ => {}
                }
            }
            let models = parse_pose_models(&out_dir.join("poses.pdbqt"));
            if let Err(e) = &models {
                out.error = e.clone();
            }
            let models = models.unwrap_or_default();
            if out.error.is_empty()
                && !models.is_empty()
                && models.iter().all(|m| m.len() == crystal.len())
            {
                let group = &fx.ligand.automorphisms;
                out.automorphism_count = group.permutations.len();
                out.automorphism_exact = group.exact;
                let r: Vec<f64> = models.iter().map(|m| heavy_rmsd(crystal, m)).collect();
                out.rmsd_top1 = Some(r[0]).filter(|v| v.is_finite());
                let (idx, min) =
                    r.iter().enumerate().fold(
                        (0, f64::MAX),
                        |a, (k, v)| if *v < a.1 { (k, *v) } else { a },
                    );
                out.rmsd_min = Some(min).filter(|v| v.is_finite());
                out.rmsd_min_rank = Some(idx + 1);

                let sr: Vec<f64> = models
                    .iter()
                    .map(|m| sym_heavy_rmsd(crystal, m, group))
                    .collect();
                out.sym_rmsd_top1 = Some(sr[0]).filter(|v| v.is_finite());
                let (sidx, smin) =
                    sr.iter().enumerate().fold(
                        (0, f64::MAX),
                        |a, (k, v)| if *v < a.1 { (k, *v) } else { a },
                    );
                out.sym_rmsd_min = Some(smin).filter(|v| v.is_finite());
                out.sym_rmsd_min_rank = Some(sidx + 1);
            } else if out.error.is_empty() {
                out.error = "pose heavy-atom count differs from crystal ligand".to_string();
            }
        }
    }
    let _ = fs::remove_dir_all(&out_dir);
    if out.ran && out.error.is_empty() && out.ptx_source.as_deref() != Some(RUST_PTX_SOURCE) {
        out.error = format!(
            "ferrumdock binary must report ptx={RUST_PTX_SOURCE} (got {}); use the Rust CUDA build of ferrumdock from this checkout",
            out.ptx_source.as_deref().unwrap_or("none")
        );
    }
    if let Some(mapping) = spec.forced_mapping {
        let expected = format!("{mapping}-per-pose");
        if out.ran && out.error.is_empty() && out.observed_mapping.as_ref() != Some(&expected) {
            out.error = format!("expected {expected}, observed {:?}", out.observed_mapping);
        }
    }
    if out.ran && out.error.is_empty() && !out.completed() {
        out.error = format!("missing or non-finite metrics: {}", out.missing_metrics());
    }
    out
}

fn dock_json(spec: &DockSpec, o: &DockOut) -> J {
    obj(vec![
        ("complex", s(spec.complex)),
        ("optimizer", s(spec.optimizer)),
        ("scoring", s(spec.scoring)),
        ("exhaustiveness", i(spec.exhaustiveness as usize)),
        ("mc_steps", i(spec.mc_steps as usize)),
        ("local_evals", i(spec.local_evals as usize)),
        ("seed", u(spec.seed)),
        ("completed", J::Bool(o.completed())),
        (
            "error",
            if o.error.is_empty() {
                J::Null
            } else {
                s(&o.error)
            },
        ),
        ("best_reported_score_kcal_mol", opt_n(o.best_score)),
        ("rmsd_top1_angstrom", opt_n(o.rmsd_top1)),
        ("rmsd_min_over_modes_angstrom", opt_n(o.rmsd_min)),
        ("rmsd_min_mode_rank", opt_i(o.rmsd_min_rank)),
        ("sym_rmsd_top1_angstrom", opt_n(o.sym_rmsd_top1)),
        ("sym_rmsd_min_over_modes_angstrom", opt_n(o.sym_rmsd_min)),
        ("sym_rmsd_min_mode_rank", opt_i(o.sym_rmsd_min_rank)),
        (
            "automorphism_count",
            if o.automorphism_count > 0 {
                i(o.automorphism_count)
            } else {
                J::Null
            },
        ),
        (
            "automorphism_exact",
            if o.automorphism_count > 0 {
                J::Bool(o.automorphism_exact)
            } else {
                J::Null
            },
        ),
        ("modes_written", opt_i(o.modes)),
        ("total_evaluations", opt_n(o.total_evaluations)),
        ("gpu_grid_kernel_ms", opt_n(o.gpu_grid_kernel_ms)),
        ("gpu_kernel_ms", opt_n(o.gpu_kernel_ms)),
        ("grid_build_ms", opt_n(o.grid_build_ms)),
        ("total_ms", opt_n(o.total_ms)),
        ("process_wall_ms", opt_n(o.wall_ms)),
        (
            "cuda_device",
            opt_s(Some(o.cuda_device.as_str()).filter(|d| !d.is_empty())),
        ),
        ("ptx_source", opt_s(o.ptx_source.as_deref())),
    ])
}

struct DockRunner<'a> {
    bin: &'a Path,
    start: Instant,
    max_seconds: f64,
    seq: usize,
}

impl DockRunner<'_> {
    fn run(&mut self, fx: &Fixture, crystal: &[[f64; 3]], spec: &DockSpec) -> DockOut {
        if self.start.elapsed().as_secs_f64() > self.max_seconds {
            return DockOut {
                error: "skipped: --max-seconds exceeded".to_string(),
                ..DockOut::default()
            };
        }
        self.seq += 1;
        let out = run_dock(self.bin, fx, spec, crystal, self.seq);
        println!(
            "  dock {:>4} {:>5} {:>7} s={} ex={} mc={:>3} ev={} -> score {} raw1 {} sym1 {} smin {} gpu {} ms total {} ms{}",
            spec.complex, spec.optimizer, spec.scoring, spec.seed, spec.exhaustiveness, spec.mc_steps,
            spec.local_evals, opt_fmt(out.best_score, 8, 3), opt_fmt(out.rmsd_top1, 6, 2),
            opt_fmt(out.sym_rmsd_top1, 6, 2), opt_fmt(out.sym_rmsd_min, 6, 2),
            opt_fmt(out.gpu_kernel_ms, 8, 1), opt_fmt(out.total_ms, 8, 1),
            if out.error.is_empty() { String::new() } else { format!(" ERROR {}", out.error) }
        );
        out
    }
}

// ---------------------------------------------------------------------------
// Main.
// ---------------------------------------------------------------------------

fn tool_output(cmd: &str, args: &[&str]) -> String {
    Command::new(cmd)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unavailable".to_string())
}

fn ptx_header(ptx: &str) -> String {
    let mut parts = Vec::new();
    for line in ptx.lines() {
        let l = line.trim();
        if l.starts_with(".version") || l.starts_with(".target") || l.starts_with(".address_size") {
            parts.push(l);
        }
    }
    parts.join("; ")
}

fn parse_csv_u32(raw: &str, flag: &str) -> Vec<u32> {
    let vals: Vec<u32> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<u32>()
                .unwrap_or_else(|_| panic!("{flag}: invalid integer {s:?}"))
        })
        .collect();
    assert!(!vals.is_empty(), "{flag}: must not be empty");
    assert!(
        vals.iter().all(|&v| v >= 1),
        "{flag}: all values must be >= 1"
    );
    vals
}

fn parse_csv_u64(raw: &str, flag: &str) -> Vec<u64> {
    let vals: Vec<u64> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<u64>()
                .unwrap_or_else(|_| panic!("{flag}: invalid unsigned integer {s:?}"))
        })
        .collect();
    assert!(!vals.is_empty(), "{flag}: must not be empty");
    vals
}

fn agg_stats_json(vals: &[f64]) -> J {
    if vals.is_empty() {
        return J::Null;
    }
    let d = summarize(vals);
    obj(vec![
        ("mean", n(d.mean)),
        ("min", n(d.min)),
        ("max", n(d.max)),
    ])
}

#[derive(Clone)]
struct DockRunRecord {
    spec: DockSpec,
    out: DockOut,
}

fn summarize_dock_group(records: &[DockRunRecord], seeds: &[u64], group_by_scoring: bool) -> J {
    let mut keys: Vec<&'static str> = Vec::new();
    for r in records {
        let k = if group_by_scoring {
            r.spec.scoring
        } else {
            r.spec.optimizer
        };
        if !keys.contains(&k) {
            keys.push(k);
        }
    }
    let key_name = if group_by_scoring {
        "scoring"
    } else {
        "optimizer"
    };

    let mut per_seed_mean = Vec::new();
    let mut across_seeds = Vec::new();
    let mut per_complex = Vec::new();

    for &key in &keys {
        let mut seed_scores = Vec::new();
        let mut seed_raw1 = Vec::new();
        let mut seed_raw_min = Vec::new();
        let mut seed_sym1 = Vec::new();
        let mut seed_sym_min = Vec::new();
        let mut seed_evals = Vec::new();
        let mut seed_gpu_ms = Vec::new();
        let mut seed_total_ms = Vec::new();

        for &seed in seeds {
            let matching: Vec<&DockRunRecord> = records
                .iter()
                .filter(|r| {
                    let k = if group_by_scoring {
                        r.spec.scoring
                    } else {
                        r.spec.optimizer
                    };
                    r.spec.seed == seed && k == key
                })
                .collect();
            let completed: Vec<&DockRunRecord> = matching
                .iter()
                .copied()
                .filter(|r| r.out.completed())
                .collect();
            let all_ok = !matching.is_empty() && completed.len() == matching.len();
            let avg = |f: fn(&DockOut) -> Option<f64>| -> Option<f64> {
                if !all_ok {
                    return None;
                }
                let vals: Vec<f64> = completed.iter().filter_map(|r| f(&r.out)).collect();
                (vals.len() == completed.len()).then(|| mean(&vals))
            };
            let m_score = avg(|o| o.best_score);
            let m_raw1 = avg(|o| o.rmsd_top1);
            let m_raw_min = avg(|o| o.rmsd_min);
            let m_sym1 = avg(|o| o.sym_rmsd_top1);
            let m_sym_min = avg(|o| o.sym_rmsd_min);
            let m_evals = avg(|o| o.total_evaluations);
            let m_gpu = avg(|o| o.gpu_kernel_ms);
            let m_total = avg(|o| o.total_ms);

            if let (
                Some(sc),
                Some(r1),
                Some(rm),
                Some(s1),
                Some(sm),
                Some(ev),
                Some(gp),
                Some(tt),
            ) = (
                m_score, m_raw1, m_raw_min, m_sym1, m_sym_min, m_evals, m_gpu, m_total,
            ) {
                seed_scores.push(sc);
                seed_raw1.push(r1);
                seed_raw_min.push(rm);
                seed_sym1.push(s1);
                seed_sym_min.push(sm);
                seed_evals.push(ev);
                seed_gpu_ms.push(gp);
                seed_total_ms.push(tt);
            }

            per_seed_mean.push(obj(vec![
                ("seed", u(seed)),
                (key_name, s(key)),
                ("completed_complexes", i(completed.len())),
                ("expected_complexes", i(matching.len())),
                ("mean_score_kcal_mol", opt_n(m_score)),
                ("mean_raw_rmsd_top1_angstrom", opt_n(m_raw1)),
                ("mean_raw_rmsd_min_angstrom", opt_n(m_raw_min)),
                ("mean_sym_rmsd_top1_angstrom", opt_n(m_sym1)),
                ("mean_sym_rmsd_min_angstrom", opt_n(m_sym_min)),
                ("mean_total_evaluations", opt_n(m_evals)),
                ("mean_gpu_kernel_ms", opt_n(m_gpu)),
                ("mean_total_ms", opt_n(m_total)),
            ]));
        }

        across_seeds.push(obj(vec![
            (key_name, s(key)),
            ("complete_seeds", i(seed_scores.len())),
            ("requested_seeds", i(seeds.len())),
            ("score_kcal_mol", agg_stats_json(&seed_scores)),
            ("raw_rmsd_top1_angstrom", agg_stats_json(&seed_raw1)),
            ("raw_rmsd_min_angstrom", agg_stats_json(&seed_raw_min)),
            ("sym_rmsd_top1_angstrom", agg_stats_json(&seed_sym1)),
            ("sym_rmsd_min_angstrom", agg_stats_json(&seed_sym_min)),
            ("total_evaluations", agg_stats_json(&seed_evals)),
            ("gpu_kernel_ms", agg_stats_json(&seed_gpu_ms)),
            ("total_ms", agg_stats_json(&seed_total_ms)),
        ]));

        for &cid in &COMPLEX_IDS {
            let completed: Vec<&DockRunRecord> = records
                .iter()
                .filter(|r| {
                    let k = if group_by_scoring {
                        r.spec.scoring
                    } else {
                        r.spec.optimizer
                    };
                    r.spec.complex == cid && k == key && r.out.completed()
                })
                .collect();
            let get = |f: fn(&DockOut) -> Option<f64>| -> Vec<f64> {
                completed.iter().filter_map(|r| f(&r.out)).collect()
            };
            per_complex.push(obj(vec![
                ("complex", s(cid)),
                (key_name, s(key)),
                ("complete_seeds", i(completed.len())),
                ("score_kcal_mol", agg_stats_json(&get(|o| o.best_score))),
                (
                    "raw_rmsd_top1_angstrom",
                    agg_stats_json(&get(|o| o.rmsd_top1)),
                ),
                (
                    "raw_rmsd_min_angstrom",
                    agg_stats_json(&get(|o| o.rmsd_min)),
                ),
                (
                    "sym_rmsd_top1_angstrom",
                    agg_stats_json(&get(|o| o.sym_rmsd_top1)),
                ),
                (
                    "sym_rmsd_min_angstrom",
                    agg_stats_json(&get(|o| o.sym_rmsd_min)),
                ),
                (
                    "total_evaluations",
                    agg_stats_json(&get(|o| o.total_evaluations)),
                ),
                ("gpu_kernel_ms", agg_stats_json(&get(|o| o.gpu_kernel_ms))),
                ("total_ms", agg_stats_json(&get(|o| o.total_ms))),
            ]));
        }
    }

    obj(vec![
        ("per_seed_mean_over_complexes", J::Arr(per_seed_mean)),
        ("across_seeds_mean", J::Arr(across_seeds)),
        ("per_complex_across_seeds", J::Arr(per_complex)),
    ])
}

/// Record matched-budget redocks for a manual kernel-policy decision. Each
/// row carries the measured RMSD, effort and process time, including failures.
fn compare_local_mappings(
    bin: &Path,
    fixtures: &[Fixture],
    seeds: &[u64],
    max_seconds: f64,
    json_path: &str,
) -> bool {
    let mut runner = DockRunner {
        bin,
        start: Instant::now(),
        max_seconds,
        seq: 0,
    };
    let mut trials = Vec::new();
    let mut complete = true;
    for (si, &seed) in seeds.iter().enumerate() {
        for (fi, fx) in fixtures.iter().enumerate() {
            let crystal = load_crystal_heavy(&fx.dir);
            for (oi, optimizer) in ["opt00", "opt01"].into_iter().enumerate() {
                let mut mappings = ["warp", "block"];
                if (si + fi + oi) % 2 == 1 {
                    mappings.reverse();
                }
                for mapping in mappings {
                    let spec = DockSpec {
                        complex: fx.id,
                        optimizer,
                        scoring: "vina",
                        forced_mapping: Some(mapping),
                        exhaustiveness: 8,
                        mc_steps: 16,
                        local_evals: LOCAL_EVALS,
                        seed,
                    };
                    let out = runner.run(fx, &crystal, &spec);
                    complete &= out.completed();
                    trials.push(obj(vec![
                        ("requested_mapping", s(mapping)),
                        (
                            "observed_mapping",
                            out.observed_mapping.as_deref().map_or(J::Null, s),
                        ),
                        ("run", dock_json(&spec, &out)),
                    ]));
                }
            }
        }
    }
    let mut text = String::new();
    write_json(
        &obj(vec![
            ("schema", s("fd-local-mapping-comparison-v1")),
            ("complete", J::Bool(complete)),
            (
                "binary_sha256",
                s(&fd_chem::sha256_hex(
                    &fs::read(bin).expect("read CLI binary"),
                )),
            ),
            ("trials", J::Arr(trials)),
        ]),
        0,
        &mut text,
    );
    fs::write(json_path, text + "\n").expect("write mapping comparison");
    complete
}

fn main() {
    let started = Instant::now();
    let args: Vec<String> = env::args().skip(1).collect();
    let opt = |key: &str| {
        args.iter()
            .position(|a| a == key)
            .and_then(|p| args.get(p + 1).cloned())
    };
    let json_path = opt("--json");
    let fixtures = opt("--fixtures").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/pdb_complexes"
        ))
    });
    let max_seconds: f64 =
        opt("--max-seconds").map_or(600.0, |v| v.parse().expect("--max-seconds"));
    let repeats: usize = opt("--grid-repeats").map_or(5, |v| v.parse().expect("--grid-repeats"));
    let dock_seeds: Vec<u64> = if let Some(raw) = opt("--dock-seeds") {
        parse_csv_u64(&raw, "--dock-seeds")
    } else if let Some(raw) = opt("--dock-seed") {
        vec![raw.parse().expect("--dock-seed")]
    } else {
        vec![42, 43, 44]
    };
    let lbfgs_histories: Vec<u32> = opt("--lbfgs-history").map_or_else(
        || vec![3, 5, 7, 11],
        |raw| parse_csv_u32(&raw, "--lbfgs-history"),
    );
    let skip_dock = args.iter().any(|a| a == "--skip-dock");
    let bin = opt("--ferrumdock-bin")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            env::current_exe()
                .expect("current_exe")
                .parent()
                .and_then(Path::parent)
                .expect("target dir")
                .join("ferrumdock")
        });
    if cfg!(debug_assertions) {
        eprintln!("warning: debug build; timings are not meaningful, use --release");
    }

    let fixtures_loaded: Vec<Fixture> = COMPLEX_IDS
        .iter()
        .map(|id| load_fixture(&fixtures, id))
        .collect();
    if args.iter().any(|arg| arg == "--compare-local-mappings") {
        let path = json_path
            .as_deref()
            .expect("--compare-local-mappings requires --json FILE");
        if !compare_local_mappings(&bin, &fixtures_loaded, &dock_seeds, max_seconds, path) {
            std::process::exit(1);
        }
        return;
    }
    let session = CudaSession::new(0).expect("CUDA session on device 0 (live GPU required)");
    let ligand_automorphisms: Vec<J> = fixtures_loaded
        .iter()
        .map(|fx| {
            let g = &fx.ligand.automorphisms;
            obj(vec![
                ("complex", s(fx.id)),
                ("heavy_atom_count", i(g.atom_count)),
                ("automorphism_count", i(g.permutations.len())),
                ("exact", J::Bool(g.exact)),
                ("metric_name", s(g.metric_name())),
            ])
        })
        .collect();

    println!("== Part A: GPU vs CPU FP64 receptor grid (0.375 A) ==");
    let mut grid_rows = Vec::new();
    let mut grids: BTreeMap<(usize, usize), fd_cuda::GpuReceptorGrid> = BTreeMap::new();
    let mut device_timing = None;
    for (fi, fx) in fixtures_loaded.iter().enumerate() {
        for (pi, profile) in PROFILES.iter().enumerate() {
            let (row, grid, timing) = run_grid_part(&session, fx, *profile, repeats);
            if let J::Obj(items) = &row {
                let get = |k: &str| match items.iter().find(|(kk, _)| kk == k) {
                    Some((_, J::Num(v))) => *v,
                    _ => f64::NAN,
                };
                println!(
                    "  {:>4} {:>7}: cpu {:>9.1} ms | gpu kernel {:>7.3} ms wall {:>7.3} ms | speedup kernel {:>8.1}x wall {:>8.1}x | max|err| {:.3e}",
                    fx.id, profile_name(*profile), get("cpu_fp64_single_thread_ms"),
                    get("gpu_kernel_ms_mean"), get("gpu_host_wall_ms_mean"),
                    get("speedup_kernel_only"), get("speedup_host_wall"),
                    get("max_abs_error_vs_cpu_fp64_f32")
                );
            }
            grid_rows.push(row);
            grids.insert((fi, pi), grid);
            device_timing.get_or_insert(timing);
        }
    }
    let device = device_timing.expect("device timing");

    println!("== Part B: matched-start local optimization ({NUM_POSES} poses, max_evaluations={LOCAL_EVALS}) ==");
    let mut opt_rows = Vec::new();
    let mut opt01_history_rows = Vec::new();
    let opt_cases: [(usize, usize); 6] = [(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (3, 1)];
    for (fi, pi) in opt_cases {
        let fx = &fixtures_loaded[fi];
        let profile = PROFILES[pi];
        let seed = POSE_SEED ^ (fi as u64).wrapping_mul(0x9e37_79b9);
        let poses = generate_start_poses(fx, NUM_POSES, seed);
        let row = run_opt_part(fx, profile, &grids[&(fi, pi)], &poses);
        if let J::Obj(items) = &row {
            if let Some((_, J::Arr(vs))) = items.iter().find(|(k, _)| k == "variants") {
                for v in vs {
                    if let J::Obj(f) = v {
                        let g = |k: &str| f.iter().find(|(kk, _)| kk == k).map(|(_, v)| v);
                        let num = |k: &str| match g(k) {
                            Some(J::Num(x)) => *x,
                            _ => f64::NAN,
                        };
                        let med = match g("final_energy") {
                            Some(J::Obj(e)) => match e.iter().find(|(k, _)| k == "median") {
                                Some((_, J::Num(x))) => *x,
                                _ => f64::NAN,
                            },
                            _ => f64::NAN,
                        };
                        let name = match g("optimizer") {
                            Some(J::Str(x)) => x.clone(),
                            _ => String::new(),
                        };
                        println!(
                            "  {:>4} {:>7} {}: median final {:>9.3} | mean evals {:>6.1} | kernel {:>7.3} ms wall {:>7.3} ms",
                            fx.id, profile_name(profile), name, med, num("mean_evaluations"),
                            num("kernel_ms_mean"), num("wall_ms_mean")
                        );
                    }
                }
            }
        }
        opt_rows.push(row);

        let h_row =
            run_opt01_history_ablation(fx, profile, &grids[&(fi, pi)], &poses, &lbfgs_histories);
        if let J::Obj(items) = &h_row {
            if let Some((_, J::Arr(hs))) = items.iter().find(|(k, _)| k == "histories") {
                for h in hs {
                    if let J::Obj(f) = h {
                        let g = |k: &str| f.iter().find(|(kk, _)| kk == k).map(|(_, v)| v);
                        let m = match g("lbfgs_history") {
                            Some(J::Int(x)) => *x,
                            _ => 0,
                        };
                        let status = match g("status") {
                            Some(J::Str(x)) => x.as_str(),
                            _ => "",
                        };
                        if status == "completed" {
                            let med = match g("final_energy") {
                                Some(J::Obj(e)) => match e.iter().find(|(k, _)| k == "median") {
                                    Some((_, J::Num(x))) => *x,
                                    _ => f64::NAN,
                                },
                                _ => f64::NAN,
                            };
                            let evals = match g("mean_evaluations") {
                                Some(J::Num(x)) => *x,
                                _ => f64::NAN,
                            };
                            let kms = match g("kernel_ms_mean") {
                                Some(J::Num(x)) => *x,
                                _ => f64::NAN,
                            };
                            println!(
                                "  {:>4} {:>7} opt01 m={:>2}: median final {:>9.3} | mean evals {:>6.1} | kernel {:>7.3} ms",
                                fx.id, profile_name(profile), m, med, evals, kms
                            );
                        } else {
                            let err = match g("error") {
                                Some(J::Str(x)) => x.as_str(),
                                _ => "",
                            };
                            println!(
                                "  {:>4} {:>7} opt01 m={:>2}: {} ({})",
                                fx.id,
                                profile_name(profile),
                                m,
                                status,
                                err
                            );
                        }
                    }
                }
            }
        }
        opt01_history_rows.push(h_row);
    }
    drop(grids);

    let mut equal_eval = Vec::new();
    let mut equal_time = Vec::new();
    let mut scoring_rows = Vec::new();
    let mut equal_eval_recs = Vec::new();
    let mut equal_time_recs = Vec::new();
    let mut scoring_recs = Vec::new();
    let mut dock_note = "skipped (--skip-dock)".to_string();
    if !skip_dock {
        let seed_list = dock_seeds
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        dock_note = format!("ferrumdock dock --backend cuda, seeds [{seed_list}], device 0");
        assert!(
            bin.exists(),
            "ferrumdock binary not found: {} (use --ferrumdock-bin)",
            bin.display()
        );
        println!(
            "== Part C: end-to-end ferrumdock dock across seeds [{seed_list}] (cap {max_seconds:.0} s total) =="
        );
        let mut runner = DockRunner {
            bin: &bin,
            start: started,
            max_seconds,
            seq: 0,
        };
        let optimizers = ["opt00", "opt01", "opt02", "opt03"];
        for &dock_seed in &dock_seeds {
            println!("--- Part C seed {dock_seed} ---");
            for fx in &fixtures_loaded {
                let crystal = load_crystal_heavy(&fx.dir);
                let mk = |optimizer: &'static str, scoring: &'static str, mc_steps: u32| DockSpec {
                    complex: fx.id,
                    optimizer,
                    scoring,
                    forced_mapping: None,
                    exhaustiveness: 8,
                    mc_steps,
                    local_evals: LOCAL_EVALS,
                    seed: dock_seed,
                };
                println!(
                    " equal-evaluation-budget (exhaustiveness 8, mc_steps 16, local_evals 128):"
                );
                let mut base: Vec<(DockSpec, DockOut)> = Vec::new();
                for o in optimizers {
                    let spec = mk(o, "vina", 16);
                    let out = runner.run(fx, &crystal, &spec);
                    equal_eval.push(dock_json(&spec, &out));
                    equal_eval_recs.push(DockRunRecord {
                        spec: spec.clone(),
                        out: out.clone(),
                    });
                    base.push((spec, out));
                }
                println!(" calibrated equal-GPU-kernel-time (opt00 gpu_kernel_ms as target):");
                let t0 = base[0].1.gpu_kernel_ms;
                let mut cal_rows = Vec::with_capacity(4);
                let mut row0 = dock_json(&base[0].0, &base[0].1);
                if let J::Obj(items) = &mut row0 {
                    items.push(("calibration_scale_vs_opt00_kernel_time".to_string(), n(1.0)));
                    items.push(("reused_equal_eval_run".to_string(), J::Bool(true)));
                }
                cal_rows.push(row0);
                equal_time_recs.push(DockRunRecord {
                    spec: base[0].0.clone(),
                    out: base[0].1.clone(),
                });
                for (spec0, out0) in base.iter().skip(1) {
                    let scale = match (t0, out0.gpu_kernel_ms) {
                        (Some(a), Some(b)) if b > 0.0 => a / b,
                        _ => f64::NAN,
                    };
                    let mc = if scale.is_finite() && out0.completed() && base[0].1.completed() {
                        (16.0 * scale).round().clamp(1.0, 512.0) as u32
                    } else {
                        16
                    };
                    let spec = DockSpec {
                        mc_steps: mc,
                        ..spec0.clone()
                    };
                    let out = if mc == 16 {
                        out0.clone()
                    } else {
                        runner.run(fx, &crystal, &spec)
                    };
                    let mut row = dock_json(&spec, &out);
                    if let J::Obj(items) = &mut row {
                        items.push((
                            "calibration_scale_vs_opt00_kernel_time".to_string(),
                            n(scale),
                        ));
                        items.push(("reused_equal_eval_run".to_string(), J::Bool(mc == 16)));
                    }
                    cal_rows.push(row);
                    equal_time_recs.push(DockRunRecord { spec, out });
                }
                equal_time.extend(cal_rows);
                println!(" opt00 Vina vs Vinardo:");
                scoring_rows.push(dock_json(&base[0].0, &base[0].1));
                scoring_recs.push(DockRunRecord {
                    spec: base[0].0.clone(),
                    out: base[0].1.clone(),
                });
                let spec = mk("opt00", "vinardo", 16);
                let out = runner.run(fx, &crystal, &spec);
                scoring_rows.push(dock_json(&spec, &out));
                scoring_recs.push(DockRunRecord { spec, out });
            }
        }
    }

    let multi_seed_summary = obj(vec![
        ("seeds", J::Arr(dock_seeds.iter().map(|&x| u(x)).collect())),
        (
            "complexes",
            J::Arr(COMPLEX_IDS.iter().map(|c| s(c)).collect()),
        ),
        (
            "equal_eval_budget",
            summarize_dock_group(&equal_eval_recs, &dock_seeds, false),
        ),
        (
            "equal_time_calibrated",
            summarize_dock_group(&equal_time_recs, &dock_seeds, false),
        ),
        (
            "vina_vs_vinardo_opt00",
            summarize_dock_group(&scoring_recs, &dock_seeds, true),
        ),
    ]);

    let rust_ptx_header = ptx_header(RUST_PTX);
    let total_s = started.elapsed().as_secs_f64();
    let manifest = obj(vec![
        ("schema", s("fd009-optimizer-bench-v2")),
        ("task", s("FD-009")),
        (
            "environment",
            obj(vec![
                ("device_name", s(&device.device_name)),
                ("driver_version_cuda_int", i(device.driver_version as usize)),
                (
                    "compute_capability",
                    s(&format!("{}.{}", device.compute_capability.0, device.compute_capability.1)),
                ),
                ("nvidia_smi_driver", s(&tool_output("nvidia-smi", &["--query-gpu=driver_version", "--format=csv,noheader"]))),
                ("ptx_source", s(device.ptx_source)),
                ("rust_ptx_header", s(&rust_ptx_header)),
                ("rust_ptx_sha256", s(&fd_chem::sha256_hex(RUST_PTX.as_bytes()))),
                ("math", s("cuda-oxide LLVM NVPTX bundle, JIT-compiled by the CUDA driver for the target device. Build provenance in kernels/rust-ptx/manifest.json")),
                ("precision", s("FP32 pose/local-opt; FP64 accumulation in grid build (stored FP32)")),
                ("rustc", s(&tool_output("rustc", &["--version"]))),
                ("git_head", s(&tool_output("git", &["rev-parse", "--short=12", "HEAD"]))),
                ("build_profile", s(if cfg!(debug_assertions) { "debug" } else { "release" })),
            ]),
        ),
        (
            "settings",
            obj(vec![
                ("grid_spacing_angstrom", n(GRID_SPACING)),
                ("grid_repeats", i(repeats)),
                ("opt_poses_per_complex", i(NUM_POSES)),
                ("opt_pose_seed_base", s(&format!("{POSE_SEED:#x}"))),
                ("opt_max_evaluations", i(LOCAL_EVALS as usize)),
                ("opt_timed_repeats", i(OPT_REPEATS)),
                (
                    "lbfgs_history_sweep",
                    J::Arr(lbfgs_histories.iter().map(|&m| i(m as usize)).collect()),
                ),
                ("cuda_max_lbfgs_history", i(FD_LBFGS_MAX_HISTORY as usize)),
                (
                    "dock_seeds",
                    J::Arr(dock_seeds.iter().map(|&seed| u(seed)).collect()),
                ),
                ("part_b_variant_params", variant_params_json(&LocalOptVariantParams::default())),
                ("part_c_dock_variant_params", obj(vec![
                    ("opt00", variant_params_json(&dock_effective_params("opt00"))),
                    ("opt01", variant_params_json(&dock_effective_params("opt01"))),
                    ("opt02", variant_params_json(&dock_effective_params("opt02"))),
                    ("opt03", variant_params_json(&dock_effective_params("opt03"))),
                ])),
                ("variant_params_note", s("Part B applies LocalOptVariantParams::default() to every variant, so its opt03 uses adadelta_eps=1e-6 and adadelta_max_step_norm=1.0. Part C runs the ferrumdock dock CLI, which overrides opt03 to adadelta_eps=1e-3 and adadelta_max_step_norm=0.5; opt00-opt02 are identical in both parts. Part B and Part C opt03 results are therefore not the same hyper-parameter set.")),
                ("opt_options", s("LocalOptOptions::default() with max_evaluations=128; LocalOptVariantParams::default()")),
                ("dock", s(&dock_note)),
                ("rmsd", s("both raw atom-order heavy-atom RMSD and symmetry-corrected (heavy-atom graph automorphism) RMSD in the fixed receptor frame vs crystal_ligand_heavy.json")),
                ("total_wall_seconds", n(total_s)),
            ]),
        ),
        ("ligand_automorphisms", J::Arr(ligand_automorphisms)),
        ("part_a_grid_build", J::Arr(grid_rows)),
        ("part_b_matched_start_local_opt", J::Arr(opt_rows)),
        ("part_b_opt01_history_ablation", J::Arr(opt01_history_rows)),
        ("part_c_equal_eval_budget", J::Arr(equal_eval)),
        ("part_c_equal_time_calibrated", J::Arr(equal_time)),
        ("part_c_vina_vs_vinardo_opt00", J::Arr(scoring_rows)),
        ("part_c_multi_seed_summary", multi_seed_summary),
    ]);
    let mut text = String::new();
    write_json(&manifest, 0, &mut text);
    text.push('\n');
    println!("total wall: {total_s:.1} s");
    if let Some(path) = json_path {
        fs::write(&path, text).unwrap_or_else(|e| panic!("write {path}: {e}"));
        println!("manifest written: {path}");
    }
}

#[cfg(test)]
mod ptx_source_tests {
    use super::*;

    fn complete(device: &str) -> DockOut {
        DockOut {
            ran: true,
            best_score: Some(-7.0),
            total_evaluations: Some(1.0),
            gpu_kernel_ms: Some(1.0),
            total_ms: Some(1.0),
            wall_ms: Some(1.0),
            rmsd_top1: Some(1.0),
            rmsd_min: Some(1.0),
            sym_rmsd_top1: Some(1.0),
            sym_rmsd_min: Some(1.0),
            automorphism_count: 2,
            automorphism_exact: true,
            cuda_device: device.to_string(),
            ptx_source: parse_cuda_ptx_source(device),
            ..DockOut::default()
        }
    }

    #[test]
    fn only_rust_bundled_ptx_completes() {
        let dev =
            |p: &str| format!("GPU (sm_120, CC 12.0, driver 13000{p}, mapping=thread-per-pose)");
        let rust = dev(", ptx=rust-bundled");
        assert_eq!(
            parse_cuda_ptx_source(&rust).as_deref(),
            Some("rust-bundled")
        );
        assert!(complete(&rust).completed());
        for old_source in [", ptx=bundled", ", ptx=nvcc"] {
            assert!(!complete(&dev(old_source)).completed());
        }
        assert_eq!(parse_cuda_ptx_source(&dev("")), None);
        let missing = complete(&dev(""));
        assert!(!missing.completed());
        assert!(missing.missing_metrics().contains("ptx_source"));
    }

    #[test]
    fn real_pdb_ligand_automorphisms_and_sym_rmsd() {
        let root = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/pdb_complexes"
        ));
        let expected = [("3ptb", 2usize), ("1stp", 1), ("1hsg", 12), ("10gs", 4)];
        for (id, count) in expected {
            let fx = load_fixture(&root, id);
            let crystal = load_crystal_heavy(&fx.dir);
            assert_eq!(fx.ligand.heavy_atom_indices.len(), crystal.len());
            assert!(fx.ligand.automorphisms.exact, "{id}");
            assert_eq!(fx.ligand.automorphisms.permutations.len(), count, "{id}");
            let r_self = heavy_rmsd(&crystal, &crystal);
            let s_self = sym_heavy_rmsd(&crystal, &crystal, &fx.ligand.automorphisms);
            assert!(r_self < 1e-12);
            assert!(s_self < 1e-12);
            if count > 1 {
                // Non-identity automorphism has non-zero direct RMSD but 0 sym RMSD.
                let perm = &fx.ligand.automorphisms.permutations[1];
                let permuted: Vec<[f64; 3]> = perm.iter().map(|&idx| crystal[idx]).collect();
                let direct = heavy_rmsd(&crystal, &permuted);
                let sym = sym_heavy_rmsd(&crystal, &permuted, &fx.ligand.automorphisms);
                assert!(direct > 0.5, "{id}: direct={direct}");
                assert!(sym < 1e-12, "{id}: sym={sym}");
                assert!(sym <= direct);
            }
        }
    }

    #[test]
    fn csv_cli_flag_parsers_accept_sweeps() {
        assert_eq!(
            parse_csv_u32("3, 5,7,11", "--lbfgs-history"),
            vec![3, 5, 7, 11]
        );
        assert_eq!(parse_csv_u64("42,43, 44", "--dock-seeds"), vec![42, 43, 44]);
    }
}
