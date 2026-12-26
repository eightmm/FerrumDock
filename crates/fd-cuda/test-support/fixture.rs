//! Pinned prepared inputs for FD-005, FD-009 and batch tests. Keep the
//! benchmark's FP64 arithmetic and all-ROOT pivot (including hydrogens).
use fd_chem::{load_prepared_molecule, PreparedMolecule};
use fd_cuda::FdIntraPairU32;
use std::fs;
use std::path::Path;

#[derive(Clone, Copy, Debug)]
pub(super) struct Vec3 {
    pub(super) x: f64,
    pub(super) y: f64,
    pub(super) z: f64,
}

impl Vec3 {
    pub(super) const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    pub(super) fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    pub(super) fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }

    pub(super) fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    pub(super) fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    pub(super) fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    pub(super) fn norm_sq(self) -> f64 {
        self.dot(self)
    }

    pub(super) fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }
}

pub(super) struct SplitMix64 {
    pub(super) state: u64,
}

impl SplitMix64 {
    pub(super) fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub(super) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub(super) fn next_f64(&mut self) -> f64 {
        // [0, 1) with 53-bit precision
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    pub(super) fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

pub(super) fn parse_box_json(path: &Path) -> (Vec3, Vec3) {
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

fn position(atom: &fd_chem::PreparedAtom<fd_chem::RawPdbqtAtom>) -> Vec3 {
    let p = atom.raw.position_angstrom;
    Vec3::new(p.x, p.y, p.z)
}

pub(super) fn parse_receptor(dir: &Path) -> (usize, Vec<(Vec3, u32)>) {
    let mol = load_prepared_molecule(&dir.join("receptor.fdmol")).expect("prepared receptor");
    let sites = mol
        .atoms
        .iter()
        .filter_map(|a| a.xs_type.map(|t| (position(a), t as u32)))
        .collect();
    (mol.atoms.len(), sites)
}

pub(super) struct ParsedLigand {
    pub(super) mol: PreparedMolecule,
    pub(super) heavy_atom_indices: Vec<usize>,
    pub(super) intra_pairs: Vec<FdIntraPairU32>,
    pub(super) ref_coords: Vec<Vec3>,
    pub(super) pivot_ref: Vec3,
}

pub(super) fn parse_ligand(dir: &Path) -> ParsedLigand {
    let mol = load_prepared_molecule(&dir.join("ligand.fdmol")).expect("prepared ligand");
    let ref_coords: Vec<_> = mol.atoms.iter().map(position).collect();
    let root = &mol.root_atom_indices;
    let pivot_ref = root
        .iter()
        .fold(Vec3::ZERO, |acc, &i| acc.add(ref_coords[i]))
        .scale(1.0 / root.len() as f64);
    let heavy_atom_indices: Vec<_> = mol
        .atoms
        .iter()
        .enumerate()
        .filter_map(|(i, a)| {
            assert_eq!(a.xs_type.is_none(), a.element == fd_chem::Element::H);
            a.xs_type.map(|_| i)
        })
        .collect();
    let mut intra_pairs = Vec::new();
    for (a, &i) in heavy_atom_indices.iter().enumerate() {
        for (b, &j) in heavy_atom_indices.iter().enumerate().skip(a + 1) {
            if !mol.is_excluded_intra_pair(i, j) {
                intra_pairs.push(FdIntraPairU32 {
                    atom_a: a as u32,
                    atom_b: b as u32,
                });
            }
        }
    }
    ParsedLigand {
        mol,
        heavy_atom_indices,
        intra_pairs,
        ref_coords,
        pivot_ref,
    }
}
