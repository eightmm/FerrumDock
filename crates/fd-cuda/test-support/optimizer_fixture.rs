//! FP64 reference pair terms and packed local-optimizer fixtures.
use super::fixture::*;
use fd_cuda::{
    CudaScoringProfile, FdIntraPairU32, FdLocalOptAtomF32, LocalOptLigandDesc, TorsionJointDesc,
    FD_NO_XS_TYPE,
};
use fd_cuda::{FdAtomSiteF32, FdGridHeaderF32, LocalOptPoseF32};
use std::f64::consts::{PI, TAU};
use std::path::{Path, PathBuf};

pub(super) const GRID_SPACING: f64 = 0.375;
const BOX_PENALTY_STIFFNESS: f64 = 1000.0;
const VINA_CUTOFF: f64 = 8.0;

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

pub(super) struct Fixture {
    pub(super) id: &'static str,
    pub(super) dir: PathBuf,
    pub(super) receptor_pdbqt_atoms: usize,
    pub(super) receptor_sites: Vec<(Vec3, u32)>,
    pub(super) ligand: ParsedLigand,
    pub(super) box_center: Vec3,
    pub(super) box_size: Vec3,
}

pub(super) fn load_fixture(root: &Path, id: &'static str) -> Fixture {
    let dir = root.join(id);
    let (box_center, box_size) = parse_box_json(&dir.join("box.json"));
    let (receptor_pdbqt_atoms, receptor_sites) = parse_receptor(&dir);
    let ligand = parse_ligand(&dir);
    Fixture {
        id,
        dir,
        receptor_pdbqt_atoms,
        receptor_sites,
        ligand,
        box_center,
        box_size,
    }
}

pub(super) fn build_ligand_desc(fx: &Fixture, profile: CudaScoringProfile) -> LocalOptLigandDesc {
    let mut atoms = Vec::new();
    for (idx, atom) in fx.ligand.mol.atoms.iter().enumerate() {
        let p = fx.ligand.ref_coords[idx];
        let (radius, type_id, flags) = match atom.xs_type.map(|t| t as u32) {
            Some(t) => (
                profile.xs_radius(t).expect("radius"),
                t,
                CudaScoringProfile::xs_flags(t).expect("flags"),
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
            fx.ligand.pivot_ref.x as f32,
            fx.ligand.pivot_ref.y as f32,
            fx.ligand.pivot_ref.z as f32,
        ],
        joints: fx
            .ligand
            .mol
            .branches
            .iter()
            .map(|b| TorsionJointDesc {
                parent_atom: b.parent_atom_index as u32,
                child_atom: b.child_atom_index as u32,
                moving_atoms: b.subtree_atom_indices.iter().map(|&a| a as u32).collect(),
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

/// Profile-independent lattice: device header plus the FP64 origin and node
/// counts that the CPU reference values are evaluated on.
pub(super) fn grid_layout(center: Vec3, size: Vec3) -> (FdGridHeaderF32, Vec3, [usize; 3]) {
    let origin = center.sub(size.scale(0.5));
    let nx = (size.x / GRID_SPACING).ceil().max(1.0) as usize + 1;
    let ny = (size.y / GRID_SPACING).ceil().max(1.0) as usize + 1;
    let nz = (size.z / GRID_SPACING).ceil().max(1.0) as usize + 1;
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
    (header, origin, [nx, ny, nz])
}

pub(super) fn build_cpu_grid(
    receptor_sites: &[(Vec3, u32)],
    center: Vec3,
    size: Vec3,
    profile: CudaScoringProfile,
) -> (FdGridHeaderF32, Vec<f32>) {
    let w = profile.default_weights();
    let tt = TypeTable::new(profile);
    let (header, origin, [nx, ny, nz]) = grid_layout(center, size);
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
    (header, values.into_iter().map(|v| v as f32).collect())
}

/// Seeded starts for `ligand`'s torsion tree with pivots inside `box_fx`'s box.
pub(super) fn poses_in_box(
    ligand: &Fixture,
    box_fx: &Fixture,
    n: usize,
    seed: u64,
) -> Vec<LocalOptPoseF32> {
    let mut rng = SplitMix64::new(seed);
    (0..n)
        .map(|_| {
            let torsions = (0..ligand.ligand.mol.branches.len())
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
            let t = pivot.sub(ligand.ligand.pivot_ref);
            LocalOptPoseF32 {
                translation: [t.x as f32, t.y as f32, t.z as f32],
                orientation: [q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32],
                torsions,
            }
        })
        .collect()
}

pub(super) fn sites_of(fx: &Fixture, profile: CudaScoringProfile) -> Vec<FdAtomSiteF32> {
    fx.receptor_sites
        .iter()
        .map(|(p, t)| {
            profile
                .xs_site(*t, [p.x as f32, p.y as f32, p.z as f32])
                .expect("xs site")
        })
        .collect()
}
