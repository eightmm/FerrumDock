//! Offline research features (Q27/Q28). One prepared target per invocation;
//! stdin and serial validation are identical to `interaction26`: line 1 lists
//! heavy-atom serials, every following line is one pose of heavy x y z values.
//!
//! Output: 5 finite whitespace-separated columns per pose, lower is better,
//! each a saturating x/(x+k) map into [0, 1] (so a coefficient of 0.15 adds at
//! most 0.15 to a rank score):
//!
//! 1. `unsatisfied_polar_burial`  U = sum_i q_i b_i (1 - m_i);   c1 = U/(U+2)
//! 2. `desolvation_proxy`         D = D_lig + 0.5 D_rec;         c2 = D/(D+6)
//! 3. `capacity_limited_hbond_network` A = capacity-limited one-to-one H-bond
//!    assignment score;                                          c3 = 2/(A+2)
//! 4. `confidence_hotspot`        H = sum_h w_h rel_h (1 - s_h); c4 = H/(H+4)
//! 5. `water_bridge_proxy`        X = sum_i b_i (1-m_i) (1-bridge_i)
//!    c5 = X/(X+2)
//!
//! Definitions (heavy atoms only; H coordinates are never read; no reference
//! pose; waters are never added as atoms, only tested as hypothetical
//! positions):
//! - polar atom: N or O heavy atom with donor/acceptor sites in the prepared
//!   topology. Capacity: donor slots = number of DonorSite records of the atom
//!   (max 3); acceptor slots = 2 for O, 1 otherwise.
//! - burial b_i = rise(n_i, 6, 14), n_i = sum over receptor heavy atoms of
//!   fall(r, 4.0, 5.0). Charged atoms (formal charge != 0 or charged site) get
//!   q = 1.5, else 1.
//! - pair score s = window(r; 2.3, 2.7, 3.1, 3.6) * ang_L * ang_R for a
//!   donor/acceptor complementary pair (best of the two roles). ang uses the
//!   heavy-neighbor-derived axis: donor rise(cos, 0.5, 0.9), acceptor
//!   rise(cos, 0, 0.65). Undefined axis (terminal OH/NH2, no neighbors) gives
//!   the uncertainty factor UNK = 0.7 instead of 1.
//! - m_i = max(best pair score over receptor polar atoms, coordinating
//!   receptor metal within 2.5..3.0 A).
//! - c2: D_lig = sum_i q_i b_i f_i (1 - 0.75 m_i), f_i = apolar fraction of the
//!   receptor shell (fall(r,3.5,5)); D_rec = sum over receptor polar atoms of
//!   rise(n_L,1.5,4) * (apolar ligand fraction) * (1 - 0.75 s_r).
//! - c3: edges (ligand polar, receptor polar, role) sorted by score, greedily
//!   accepted while both atoms have a free slot of the needed role.
//! - c4: receptor polar sites get a probe 2.9 A along their heavy-neighbor
//!   axis (conf 1) or along the local environment direction when no axis
//!   exists (conf 0.5); w_h = clearance(2.5..3.1 vs other receptor atoms) *
//!   conf; rel = fall(nearest ligand heavy atom, 5, 7); s_h = best
//!   fall(|L - probe|, 0.4, 1.5) * ligand angular term over compatible atoms.
//! - c5: see `water_bridge`.
//!
//! UNCERTAINTY: no hydrogens, protonation/tautomers are as prepared, hotspot
//! directions for direction-less receptor sites come from the local receptor
//! environment, the assignment is a deterministic greedy matching (not
//! globally optimal), and the water test only says a water-like position is
//! geometrically allowed, not that water is present.
use fd_chem::descriptors::{build_receptor_chem_cache, build_static_chem_topology};
use fd_chem::load_prepared_molecule;
use fd_core::Vec3;
use fd_scoring::empirical::{
    ChemElement, HydrogenGeometryMode, ReceptorChemCache, StaticChemTopology,
};
use std::io::{self, BufRead};
use std::path::Path;

const UNK: f64 = 0.7;
const WATER_D: f64 = 2.9;
const RING: usize = 12;

fn smooth(x: f64) -> f64 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
fn rise(x: f64, a: f64, b: f64) -> f64 {
    smooth((x - a) / (b - a))
}
fn fall(x: f64, a: f64, b: f64) -> f64 {
    1.0 - rise(x, a, b)
}
fn window(x: f64, a: f64, b: f64, c: f64, d: f64) -> f64 {
    rise(x, a, b) * fall(x, c, d)
}
fn sat(x: f64, k: f64) -> f64 {
    let x = x.max(0.0);
    x / (x + k)
}

#[derive(Clone, Copy)]
enum Dir {
    Unknown,
    Fixed(Vec3),
}

fn ang(dir: Dir, toward: Vec3, donor: bool) -> f64 {
    match dir {
        Dir::Unknown => UNK,
        Dir::Fixed(a) if donor => rise(a.dot(toward), 0.5, 0.9),
        Dir::Fixed(a) => rise(a.dot(toward), 0.0, 0.65),
    }
}

#[derive(Clone, Copy)]
struct Site {
    atom: usize,
    pos: Vec3,
    cd: u8,
    ca: u8,
    dd: Dir,
    da: Dir,
    charged: bool,
}

fn axis(
    coords: &[Vec3],
    i: usize,
    neighbors: &[Option<usize>],
    count: u8,
) -> Result<Option<Vec3>, String> {
    let mut sum = Vec3::ZERO;
    let used = neighbors
        .get(..usize::from(count))
        .ok_or("invalid neighbor count")?;
    for n in used {
        let j = n.ok_or("missing neighbor")?;
        let v = *coords.get(i).ok_or("atom index")? - *coords.get(j).ok_or("atom index")?;
        let len = v.norm();
        if !len.is_finite() || len <= 1e-6 {
            return Ok(None);
        }
        sum = sum + v * (1.0 / len);
    }
    if count == 0 || sum.norm() < 0.2 {
        return Ok(None);
    }
    Ok(Some(sum * (1.0 / sum.norm())))
}

fn get<'a>(
    slots: &'a mut [Option<Site>],
    topo: &StaticChemTopology,
    coords: &[Vec3],
    i: usize,
) -> Result<&'a mut Site, String> {
    let atom = topo.atoms.get(i).ok_or("site atom index")?;
    let pos = coords[i];
    if !pos.is_finite() {
        return Err("nonfinite polar coordinate".into());
    }
    Ok(slots[i].get_or_insert(Site {
        atom: i,
        pos,
        cd: 0,
        ca: 0,
        dd: Dir::Unknown,
        da: Dir::Unknown,
        charged: atom.formal_charge.unwrap_or(0) != 0,
    }))
}

fn build_sites(topo: &StaticChemTopology, coords: &[Vec3]) -> Result<Vec<Site>, String> {
    if coords.len() != topo.atoms.len() {
        return Err("coordinate count mismatch".into());
    }
    let mut slots: Vec<Option<Site>> = vec![None; topo.atoms.len()];
    let polar = |i: usize| {
        topo.atoms
            .get(i)
            .map(|a| matches!(a.element, ChemElement::N | ChemElement::O))
            .unwrap_or(false)
    };
    for d in &topo.donors {
        if !polar(d.heavy_atom) {
            continue;
        }
        let dir = if d.heavy_neighbor_count >= 2 {
            axis(
                coords,
                d.heavy_atom,
                &d.heavy_neighbors,
                d.heavy_neighbor_count,
            )?
            .map_or(Dir::Unknown, Dir::Fixed)
        } else {
            Dir::Unknown
        };
        let s = get(&mut slots, topo, coords, d.heavy_atom)?;
        s.cd = (s.cd + 1).min(3);
        s.charged |= d.is_charged;
        if matches!(s.dd, Dir::Unknown) {
            s.dd = dir;
        }
    }
    for a in &topo.acceptors {
        if !polar(a.heavy_atom) {
            continue;
        }
        let dir = axis(
            coords,
            a.heavy_atom,
            &a.heavy_neighbors,
            a.heavy_neighbor_count,
        )?
        .map_or(Dir::Unknown, Dir::Fixed);
        let cap = if topo.atoms[a.heavy_atom].element == ChemElement::O {
            2
        } else {
            1
        };
        let s = get(&mut slots, topo, coords, a.heavy_atom)?;
        s.ca = cap;
        s.charged |= a.is_charged;
        s.da = dir;
    }
    Ok(slots.into_iter().flatten().collect())
}

/// Complementary pair score: `[ligand donates, ligand accepts]`.
fn pair(l: &Site, r: &Site) -> [f64; 2] {
    let delta = l.pos - r.pos;
    let d = delta.norm();
    if !d.is_finite() || d <= 1e-8 || d >= 3.6 {
        return [0.0; 2];
    }
    let u = delta * (1.0 / d);
    let radial = window(d, 2.3, 2.7, 3.1, 3.6);
    let donate = if l.cd > 0 && r.ca > 0 {
        radial * ang(l.dd, -u, true) * ang(r.da, u, false)
    } else {
        0.0
    };
    let accept = if l.ca > 0 && r.cd > 0 {
        radial * ang(l.da, -u, false) * ang(r.dd, u, true)
    } else {
        0.0
    };
    [donate, accept]
}

struct Hotspot {
    probe: Vec3,
    pos: Vec3,
    ligand_accepts: bool,
    weight: f64,
}

struct Prepared<'a> {
    rec: &'a ReceptorChemCache,
    sites: Vec<Site>,
    hotspots: Vec<Hotspot>,
    apolar: Vec<bool>,
    metals: Vec<Vec3>,
}

fn prepare(rec: &ReceptorChemCache) -> Result<Prepared<'_>, String> {
    let coords = &rec.frame.coords;
    let sites = build_sites(&rec.topology, coords)?;
    let mut hotspots = Vec::new();
    for s in &sites {
        // Environment direction away from nearby receptor heavy atoms, used
        // when the site has no neighbor-derived axis (confidence 0.5).
        let mut centroid = Vec3::ZERO;
        let mut n = 0.0;
        for &j in &rec.heavy_indices {
            if j != s.atom && (coords[j] - s.pos).norm() < 6.0 {
                centroid = centroid + coords[j];
                n += 1.0;
            }
        }
        let env = if n > 0.0 {
            let v = s.pos - centroid * (1.0 / n);
            (v.norm() > 0.3).then(|| v * (1.0 / v.norm()))
        } else {
            None
        };
        for (cap, dir, ligand_accepts) in [(s.cd, s.dd, true), (s.ca, s.da, false)] {
            if cap == 0 {
                continue;
            }
            let (dir, conf) = match dir {
                Dir::Fixed(a) => (a, 1.0),
                Dir::Unknown => match env {
                    Some(a) => (a, 0.5),
                    None => continue,
                },
            };
            let probe = s.pos + dir * WATER_D;
            let mut clear = 1.0_f64;
            for &j in &rec.heavy_indices {
                if j != s.atom {
                    clear = clear.min(rise((coords[j] - probe).norm(), 2.5, 3.1));
                }
            }
            if clear > 0.0 {
                hotspots.push(Hotspot {
                    probe,
                    pos: s.pos,
                    ligand_accepts,
                    weight: clear * conf,
                });
            }
        }
    }
    let polar_atoms: Vec<usize> = sites.iter().map(|s| s.atom).collect();
    let apolar = rec
        .topology
        .atoms
        .iter()
        .map(|a| {
            matches!(
                a.element,
                ChemElement::C
                    | ChemElement::S
                    | ChemElement::F
                    | ChemElement::Cl
                    | ChemElement::Br
                    | ChemElement::I
            ) && !polar_atoms.contains(&a.atom_index)
        })
        .collect();
    let metals = rec
        .metals
        .iter()
        .filter(|m| m.kind.is_coordinating())
        .map(|m| coords[m.atom_index])
        .collect();
    Ok(Prepared {
        rec,
        sites,
        hotspots,
        apolar,
        metals,
    })
}

/// Returns `[c1..c5]` for one pose (`coords` in prepared ligand atom order;
/// hydrogen slots are never read).
fn features(p: &Prepared, lig: &StaticChemTopology, coords: &[Vec3]) -> Result<[f64; 5], String> {
    let rc = &p.rec.frame.coords;
    let ligand = build_sites(lig, coords)?;
    let lig_heavy: Vec<usize> = lig
        .atoms
        .iter()
        .filter(|a| a.element != ChemElement::H)
        .map(|a| a.atom_index)
        .collect();
    // Burial and apolar fraction of each ligand polar atom's receptor shell.
    let mut burial = Vec::new();
    let mut apolar_frac = Vec::new();
    for l in &ligand {
        let (mut n, mut w_all, mut w_ap) = (0.0, 0.0, 0.0);
        for &j in &p.rec.heavy_indices {
            let r = (rc[j] - l.pos).norm();
            n += fall(r, 4.0, 5.0);
            let w = fall(r, 3.5, 5.0);
            w_all += w;
            if p.apolar[j] {
                w_ap += w;
            }
        }
        burial.push(rise(n, 6.0, 14.0));
        apolar_frac.push(if w_all > 0.0 { w_ap / w_all } else { 0.0 });
    }
    // edges: (ligand idx, receptor idx, role(0 donate,1 accept), score)
    let mut edges = Vec::new();
    let mut m = vec![0.0_f64; ligand.len()];
    let mut s_rec = vec![0.0_f64; p.sites.len()];
    for (i, l) in ligand.iter().enumerate() {
        for (k, r) in p.sites.iter().enumerate() {
            let sc = pair(l, r);
            for (role, &v) in sc.iter().enumerate() {
                if v > 0.0 {
                    edges.push((i, k, role, v));
                    m[i] = m[i].max(v);
                    s_rec[k] = s_rec[k].max(v);
                }
            }
        }
        if lig
            .metal_ligators
            .iter()
            .any(|site| site.atom_index == l.atom)
        {
            for &mp in &p.metals {
                m[i] = m[i].max(window((l.pos - mp).norm(), 1.6, 1.9, 2.5, 3.0));
            }
        }
    }
    let q = |l: &Site| if l.charged { 1.5 } else { 1.0 };
    // 1. buried unmatched polar.
    let u: f64 = ligand
        .iter()
        .enumerate()
        .map(|(i, l)| q(l) * burial[i] * (1.0 - m[i]))
        .sum();
    // 2. desolvation.
    let d_lig: f64 = ligand
        .iter()
        .enumerate()
        .map(|(i, l)| q(l) * burial[i] * apolar_frac[i] * (1.0 - 0.75 * m[i]))
        .sum();
    let mut d_rec = 0.0;
    for (k, r) in p.sites.iter().enumerate() {
        let (mut n, mut w_ap) = (0.0, 0.0);
        for &j in &lig_heavy {
            let w = fall((coords[j] - r.pos).norm(), 3.5, 5.0);
            n += w;
            if !matches!(lig.atoms[j].element, ChemElement::N | ChemElement::O) {
                w_ap += w;
            }
        }
        if n > 0.0 {
            d_rec += rise(n, 1.5, 4.0) * (w_ap / n) * (1.0 - 0.75 * s_rec[k]);
        }
    }
    let d = d_lig + 0.5 * d_rec;
    // 3. capacity-limited greedy one-to-one slot assignment.
    edges.sort_by(|a, b| {
        b.3.total_cmp(&a.3)
            .then(a.0.cmp(&b.0))
            .then(a.1.cmp(&b.1))
            .then(a.2.cmp(&b.2))
    });
    let mut lu = vec![[0u8; 2]; ligand.len()];
    let mut ru = vec![[0u8; 2]; p.sites.len()];
    let mut a_sum = 0.0;
    let mut assigned = std::collections::BTreeSet::new();
    for &(i, k, role, v) in &edges {
        // role 0: ligand donor + receptor acceptor; role 1: ligand acceptor + receptor donor.
        let (lcap, rcap) = if role == 0 {
            (ligand[i].cd, p.sites[k].ca)
        } else {
            (ligand[i].ca, p.sites[k].cd)
        };
        // Amphoteric pairs can match in either direction, never both at once.
        if lu[i][role] < lcap && ru[k][1 - role] < rcap && assigned.insert((i, k)) {
            lu[i][role] += 1;
            ru[k][1 - role] += 1;
            a_sum += v;
        }
    }
    // 4. receptor hotspots left unfilled by the ligand.
    let mut h = 0.0;
    for hs in &p.hotspots {
        let dmin = lig_heavy
            .iter()
            .map(|&j| (coords[j] - hs.pos).norm())
            .fold(f64::INFINITY, f64::min);
        let rel = fall(dmin, 5.0, 7.0);
        if rel == 0.0 {
            continue;
        }
        let mut s = 0.0_f64;
        for l in &ligand {
            let (cap, dir, donor) = if hs.ligand_accepts {
                (l.ca, l.da, false)
            } else {
                (l.cd, l.dd, true)
            };
            if cap == 0 {
                continue;
            }
            let v = hs.pos - l.pos;
            let len = v.norm();
            let a = if len > 1e-8 {
                ang(dir, v * (1.0 / len), donor)
            } else {
                0.0
            };
            s = s.max(fall((l.pos - hs.probe).norm(), 0.4, 1.5) * a);
        }
        h += hs.weight * rel * (1.0 - s);
    }
    // 5. water bridge proxy.
    let x = water_bridge(p, &ligand, &m, &burial, &lig_heavy, coords);
    let out = [
        sat(u, 2.0),
        sat(d, 6.0),
        2.0 / (a_sum + 2.0),
        sat(h, 4.0),
        sat(x, 2.0),
    ];
    if out.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite feature".into());
    }
    Ok(out)
}

/// X = sum_i b_i (1 - m_i) (1 - bridge_i), where bridge_i is the best
/// geometric water feasibility for ligand polar atom i and any receptor polar
/// atom 4.0..5.6 A away: the hypothetical water sits 2.9 A from both on a ring
/// (12 samples) and scores clearance(2.4..3.0 A vs all other heavy atoms) *
/// best-role angular terms of both ends. Exposed atoms (b = 0) cost nothing.
fn water_bridge(
    p: &Prepared,
    ligand: &[Site],
    m: &[f64],
    burial: &[f64],
    lig_heavy: &[usize],
    coords: &[Vec3],
) -> f64 {
    let rc = &p.rec.frame.coords;
    let best_ang = |s: &Site, toward: Vec3| {
        let mut v = 0.0_f64;
        if s.cd > 0 {
            v = v.max(ang(s.dd, toward, true));
        }
        if s.ca > 0 {
            v = v.max(ang(s.da, toward, false));
        }
        v
    };
    let mut x = 0.0;
    for (i, l) in ligand.iter().enumerate() {
        let unmatched = burial[i] * (1.0 - m[i]);
        if unmatched <= 0.0 {
            continue;
        }
        let mut bridge = 0.0_f64;
        for r in &p.sites {
            let v = r.pos - l.pos;
            let d = v.norm();
            if !(4.0..=5.6).contains(&d) {
                continue;
            }
            let a = v * (1.0 / d);
            let helper = if a.x.abs() < 0.9 {
                Vec3::new(1.0, 0.0, 0.0)
            } else {
                Vec3::new(0.0, 1.0, 0.0)
            };
            let e1 = a.cross(helper);
            let e1 = e1 * (1.0 / e1.norm());
            let e2 = a.cross(e1);
            let mid = l.pos + v * 0.5;
            let h = (WATER_D * WATER_D - d * d / 4.0).max(0.0).sqrt();
            let rec_near: Vec<Vec3> = p
                .rec
                .heavy_indices
                .iter()
                .filter(|&&j| j != r.atom && (rc[j] - mid).norm() < 6.0)
                .map(|&j| rc[j])
                .collect();
            let lig_near: Vec<Vec3> = lig_heavy
                .iter()
                .filter(|&&j| j != l.atom && (coords[j] - mid).norm() < 6.0)
                .map(|&j| coords[j])
                .collect();
            for k in 0..RING {
                let t = std::f64::consts::TAU * k as f64 / RING as f64;
                let w = mid + (e1 * t.cos() + e2 * t.sin()) * h;
                let clear = rec_near
                    .iter()
                    .chain(&lig_near)
                    .fold(1.0_f64, |c, o| c.min(rise((*o - w).norm(), 2.4, 3.0)));
                if clear <= bridge {
                    continue;
                }
                let tl = (w - l.pos) * (1.0 / WATER_D);
                let tr = (w - r.pos) * (1.0 / WATER_D);
                bridge = bridge.max(clear * best_ang(l, tl) * best_ang(r, tr));
            }
        }
        x += unmatched * (1.0 - bridge);
    }
    x
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().collect();
    if args.len() != 3 {
        return Err("usage: network27 receptor.fdmol ligand.fdmol".into());
    }
    let rec = load_prepared_molecule(Path::new(&args[1]))?;
    let lig = load_prepared_molecule(Path::new(&args[2]))?;
    let mode = HydrogenGeometryMode::Explicit;
    let cache = build_receptor_chem_cache(&rec, mode, 8.)?;
    let topology = build_static_chem_topology(&lig, mode)?;
    let prepared = prepare(&cache)?;
    let mut lines = io::stdin().lock().lines();
    let mut indices = Vec::new();
    for token in lines.next().ok_or("missing serials")??.split_whitespace() {
        let i = *lig
            .serial_to_index
            .get(&token.parse::<u32>()?)
            .ok_or("unknown serial")?;
        if topology.atoms[i].element == ChemElement::H || indices.contains(&i) {
            return Err("not a unique heavy serial".into());
        }
        indices.push(i);
    }
    if indices.is_empty() || indices.len() != topology.heavy_atom_count {
        return Err("heavy atom mismatch".into());
    }
    let mut coords = vec![Vec3::ZERO; lig.atoms.len()];
    for line in lines {
        let line = line?;
        let mut values = line.split_whitespace();
        for &i in &indices {
            let mut next = || -> Result<f64, Box<dyn std::error::Error>> {
                Ok(values.next().ok_or("short pose")?.parse()?)
            };
            coords[i] = Vec3::new(next()?, next()?, next()?);
            if !coords[i].is_finite() {
                return Err("nonfinite coordinates".into());
            }
        }
        if values.next().is_some() {
            return Err("long pose".into());
        }
        let f = features(&prepared, &topology, &coords)?;
        println!("{} {} {} {} {}", f[0], f[1], f[2], f[3], f[4]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use fd_scoring::empirical::{
        AcceptorSite, ChemAtomDescriptor, DonorSite, Hybridization, ResidueRole,
    };

    const MODE: HydrogenGeometryMode = HydrogenGeometryMode::Explicit;

    fn molecule(elements: &[ChemElement]) -> StaticChemTopology {
        let mut topo = StaticChemTopology::empty(MODE);
        for (i, &element) in elements.iter().enumerate() {
            topo.atoms.push(ChemAtomDescriptor {
                atom_index: i,
                serial: i as u32 + 1,
                element,
                xs_type: None,
                formal_charge: None,
                partial_charge: 0.0,
                hybridization: Hybridization::Sp3,
                is_aromatic: false,
                ring_size_min: None,
                is_hbond_donor: false,
                is_hbond_acceptor: false,
                is_hydrophobic: false,
                is_amide: false,
                is_conjugated: false,
                is_halogen_donor: false,
                residue_role: ResidueRole::Other,
                heavy_neighbors: [None; 4],
                heavy_neighbor_count: 0,
                metal_kind: None,
                pb_vdw_radius: 1.6,
                pb_cov_radius: 0.7,
            });
            if element != ChemElement::H {
                topo.heavy_atom_count += 1;
            }
        }
        topo
    }

    fn donor(topo: &mut StaticChemTopology, n: usize, nb: [usize; 2]) {
        topo.donors.push(DonorSite {
            heavy_atom: n,
            hydrogen_atom: None,
            heavy_neighbors: [Some(nb[0]), Some(nb[1]), None],
            heavy_neighbor_count: 2,
            is_charged: false,
            residue_role: ResidueRole::Other,
            ideal_cone_cos: 0.3333,
            virtual_is_cone: false,
            is_rotatable_donor: false,
        });
    }

    fn acceptor(topo: &mut StaticChemTopology, o: usize) {
        topo.acceptors.push(AcceptorSite {
            heavy_atom: o,
            heavy_neighbors: [None; 3],
            heavy_neighbor_count: 0,
            is_charged: false,
            residue_role: ResidueRole::Other,
        });
    }

    /// Append apolar carbons to a receptor topology and build the cache.
    fn receptor(
        mut topo: StaticChemTopology,
        mut coords: Vec<Vec3>,
        shell: &[Vec3],
    ) -> ReceptorChemCache {
        for &s in shell {
            let n = topo.atoms.len();
            let mut atom = molecule(&[ChemElement::C]).atoms[0];
            atom.atom_index = n;
            atom.serial = n as u32 + 1;
            topo.atoms.push(atom);
            topo.heavy_atom_count += 1;
            coords.push(s);
        }
        ReceptorChemCache::build(topo, &coords, MODE, 8.0).unwrap()
    }

    fn ring(center: Vec3, radius: f64, n: usize) -> Vec<Vec3> {
        (0..n)
            .map(|k| {
                let t = std::f64::consts::TAU * k as f64 / n as f64;
                center + Vec3::new(0.0, radius * t.cos(), radius * t.sin())
            })
            .collect()
    }

    fn lig_o() -> StaticChemTopology {
        let mut t = molecule(&[ChemElement::O]);
        acceptor(&mut t, 0);
        t
    }

    fn run(rec: &ReceptorChemCache, lig: &StaticChemTopology, pose: &[Vec3]) -> [f64; 5] {
        features(&prepare(rec).unwrap(), lig, pose).unwrap()
    }

    /// Receptor N donor at the origin (axis +x) bonded to two C at -x; with
    /// `twin`, a second identical donor at (0, 0.6, 0).
    fn donor_receptor(shell: &[Vec3], twin: bool) -> ReceptorChemCache {
        let mut t = molecule(&[ChemElement::N, ChemElement::C, ChemElement::C]);
        donor(&mut t, 0, [1, 2]);
        let mut c = vec![
            Vec3::ZERO,
            Vec3::new(-1.0, 1.2, 0.0),
            Vec3::new(-1.0, -1.2, 0.0),
        ];
        if twin {
            let mut t2 = molecule(&[ChemElement::N, ChemElement::C, ChemElement::C]);
            t2.atoms.iter_mut().for_each(|a| a.atom_index += 3);
            t.atoms.extend(t2.atoms);
            t.heavy_atom_count += 3;
            let first = t.donors[0];
            t.donors.push(DonorSite {
                heavy_atom: 3,
                heavy_neighbors: [Some(4), Some(5), None],
                ..first
            });
            c.extend([
                Vec3::new(0.0, 0.6, 0.0),
                Vec3::new(-1.0, 1.8, 0.0),
                Vec3::new(-1.0, -0.6, 0.0),
            ]);
        }
        receptor(t, c, shell)
    }

    #[test]
    fn buried_unmatched_polar_is_penalized_and_bounded() {
        let shell = ring(Vec3::new(2.9, 0.0, 0.0), 3.6, 16);
        let rec = donor_receptor(&shell, false);
        let lig = lig_o();
        let good = run(&rec, &lig, &[Vec3::new(2.9, 0.0, 0.0)]);
        let bad = run(&rec, &lig, &[Vec3::new(2.9, 2.0, 0.0)]);
        assert!(good[0] < bad[0], "{good:?} {bad:?}");
        assert!(bad[0] > 0.1);
        for v in good.iter().chain(&bad) {
            assert!((0.0..=1.0).contains(v));
        }
    }

    #[test]
    fn network_is_capacity_limited_and_one_to_one() {
        let one = donor_receptor(&[], false);
        let two = donor_receptor(&[], true);
        let mut lig = molecule(&[ChemElement::O, ChemElement::O]);
        acceptor(&mut lig, 0);
        acceptor(&mut lig, 1);
        let pose = [Vec3::new(2.9, 0.0, 0.0), Vec3::new(2.9, 0.6, 0.0)];
        let single = run(&one, &lig, &pose)[2];
        let double = run(&two, &lig, &pose)[2];
        // One donor slot serves only one acceptor: raw A <= 1, so c3 >= 2/3.
        assert!(single >= 2.0 / 3.0 - 1e-12, "{single}");
        assert!(double < single - 0.05, "{double} {single}");
    }

    #[test]
    fn amphoteric_pair_cannot_receive_two_rewards() {
        let mut topo = molecule(&[ChemElement::N, ChemElement::C, ChemElement::C]);
        donor(&mut topo, 0, [1, 2]);
        acceptor(&mut topo, 0);
        let points = vec![Vec3::ZERO, Vec3::new(-1., 1., 0.), Vec3::new(-1., -1., 0.)];
        let rec = receptor(topo.clone(), points.clone(), &[]);
        let pose: Vec<_> = points.iter().map(|p| Vec3::new(2.9, 0., 0.) - *p).collect();
        let both = run(&rec, &topo, &pose)[2];
        topo.donors.clear();
        assert!(both < 1.0);
        assert_eq!(both, run(&rec, &topo, &pose)[2]);
    }

    #[test]
    fn hotspot_is_filled_by_complementary_ligand_atom() {
        let rec = donor_receptor(&[], false);
        let lig = lig_o();
        let at = run(&rec, &lig, &[Vec3::new(2.9, 0.0, 0.0)])[3];
        let off = run(&rec, &lig, &[Vec3::new(2.9, 4.5, 0.0)])[3];
        assert!(at < off, "{at} {off}");
    }

    #[test]
    fn water_bridge_needs_unobstructed_geometry_without_water_atoms() {
        let far = ring(Vec3::new(6.0, 0.0, 0.0), 3.8, 12);
        let rec_open = donor_receptor(&far, false);
        let mut blocked = far.clone();
        blocked.extend(ring(Vec3::new(2.5, 0.0, 0.0), 1.47, 12));
        let rec_blocked = donor_receptor(&blocked, false);
        let lig = lig_o();
        let pose = [Vec3::new(5.0, 0.0, 0.0)];
        let open = run(&rec_open, &lig, &pose)[4];
        let shut = run(&rec_blocked, &lig, &pose)[4];
        assert!(open < shut, "{open} {shut}");
    }

    #[test]
    fn hydrogen_slots_are_ignored() {
        let rec = donor_receptor(&ring(Vec3::new(2.9, 0.0, 0.0), 3.6, 16), false);
        let mut lig = molecule(&[ChemElement::O, ChemElement::H]);
        acceptor(&mut lig, 0);
        let a = run(&rec, &lig, &[Vec3::new(2.9, 0.0, 0.0), Vec3::ZERO]);
        let b = run(
            &rec,
            &lig,
            &[
                Vec3::new(2.9, 0.0, 0.0),
                Vec3::new(f64::NAN, f64::INFINITY, 1e100),
            ],
        );
        assert_eq!(a, b);
    }
}
