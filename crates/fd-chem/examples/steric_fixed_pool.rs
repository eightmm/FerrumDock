//! Benchmark-only FP64 direct rescoring of the frozen cooperative archive.
//! Each input line carries seed, candidate ID and (serial, x, y, z) per XS
//! atom in prepared order. Only consume output after a successful exit.

use fd_chem::{build_molecular_system_with_profile, load_prepared_molecule, PreparedMolecule};
use fd_core::{MolecularKinematics, Pose, Vec3};
use fd_scoring::{
    MolecularSystem, PreparedDirectEvaluator, ScoringProfileId, SearchBox, VinaPairScorer,
};
use std::collections::BTreeSet;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn system(
    dir: &Path,
    ligand: &PreparedMolecule,
    bounds: SearchBox,
    profile: ScoringProfileId,
) -> Result<MolecularSystem> {
    let receptor = load_prepared_molecule(&dir.join("receptor.fdmol"))?;
    Ok(build_molecular_system_with_profile(
        &receptor,
        ligand,
        bounds,
        VinaPairScorer::for_profile(profile),
        profile,
    )?)
}

struct FixedPool {
    system: MolecularSystem,
    serials: Vec<u32>,
}

impl FixedPool {
    fn new(mut system: MolecularSystem, ligand: &PreparedMolecule) -> Self {
        // The archive only contains heavy atoms. XS excludes H/HD. Preserve
        // typing and intra_pairs (indexed by site), remap only coordinate slots.
        let mut serials = Vec::new();
        for (slot, site) in system.ligand_sites.iter_mut().enumerate() {
            serials.push(ligand.atoms[site.atom_index].raw.serial);
            site.atom_index = slot;
        }
        Self { system, serials }
    }

    fn score(&mut self, points: &[Vec3]) -> Result<(f64, f64)> {
        if points.len() != self.serials.len() {
            return Err("incomplete ligand pose".into());
        }
        self.system.kinematics = MolecularKinematics::new(points.to_vec(), Vec3::ZERO, vec![])?;
        let result =
            PreparedDirectEvaluator::new(&self.system)?.evaluate_pose(&Pose::identity(0))?;
        if result.atom_coords != points {
            return Err("coordinates changed during rescoring".into());
        }
        let e = result.breakdown;
        Ok((e.intermolecular, e.intramolecular))
    }
}

fn pose(line: &str, serials: &[u32]) -> Result<(u64, u64, Vec<Vec3>)> {
    let mut words = line.split_ascii_whitespace();
    let mut next = || words.next().ok_or("incomplete pose row");
    let seed = next()?.parse()?;
    let id = next()?.parse()?;
    let mut coords = Vec::with_capacity(serials.len());
    for &serial in serials {
        if next()?.parse::<u32>()? != serial {
            return Err("wrong heavy-atom serial or order".into());
        }
        coords.push(Vec3::new(
            next()?.parse()?,
            next()?.parse()?,
            next()?.parse()?,
        ));
    }
    if id == 0 || words.next().is_some() {
        return Err("invalid candidate or trailing coordinates".into());
    }
    Ok((seed, id, coords))
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let path = args.next().ok_or("expected prepared directory")?;
    let dir = Path::new(&path);
    let box_args: Vec<f64> = args
        .map(|s| s.to_string_lossy().parse())
        .collect::<std::result::Result<_, _>>()?;
    let [x, y, z, w, h, d] = box_args[..] else {
        return Err("expected box center and size".into());
    };
    let bounds = SearchBox::new(Vec3::new(x, y, z), Vec3::new(w, h, d))?;
    let ligand = load_prepared_molecule(&dir.join("ligand.fdmol"))?;
    let build = |p| system(dir, &ligand, bounds, p).map(|s| FixedPool::new(s, &ligand));
    let (mut vina, mut vinardo) = (
        build(ScoringProfileId::Vina)?,
        build(ScoringProfileId::Vinardo)?,
    );
    if vina.serials.is_empty() || vina.serials != vinardo.serials {
        return Err("inconsistent XS sites".into());
    }
    let mut seen = BTreeSet::new();
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let (seed, id, points) = pose(&line?, &vina.serials)?;
        if !seen.insert((seed, id)) || seen.len() > 500 {
            return Err("duplicate candidate or oversized target".into());
        }
        write!(out, "{seed}\t{id}")?;
        for profile in [&mut vina, &mut vinardo] {
            let start = Instant::now();
            let (inter, intra) = profile.score(&points)?;
            let nanos = start.elapsed().as_nanos();
            write!(out, "\t{inter}\t{intra}\t{nanos}")?;
        }
        writeln!(out)?;
    }
    if seen.is_empty() {
        return Err("empty target".into());
    }
    Ok(out.flush()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_heavy_coordinates_match_flexible_all_atom_reference() -> Result<()> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/10gs");
        let bounds = SearchBox::new(
            Vec3::new(10.414, 6.174, 27.5935),
            Vec3::new(20.328, 20.0, 20.0),
        )?;
        let ligand = load_prepared_molecule(&dir.join("ligand.fdmol"))?;
        for profile in [ScoringProfileId::Vina, ScoringProfileId::Vinardo] {
            let original = system(&dir, &ligand, bounds, profile)?;
            let mut p = Pose::identity(ligand.active_torsion_count);
            p.torsions[0] = 0.137;
            p.translation = Vec3::new(-0.2, 0.3, -0.1);
            let r = original.evaluate_direct(&p)?;
            let mut line = "44 58".to_owned();
            for site in &original.ligand_sites {
                let serial = ligand.atoms[site.atom_index].raw.serial;
                let v = r.atom_coords[site.atom_index];
                line.push_str(&format!(" {serial} {} {} {}", v.x, v.y, v.z));
            }
            let mut pool = FixedPool::new(original, &ligand);
            assert!(pool.serials.len() < ligand.atoms.len());
            let (seed, id, mut points) = pose(&line, &pool.serials)?;
            assert_eq!((seed, id), (44, 58));
            assert_eq!(
                pool.score(&points)?,
                (r.breakdown.intermolecular, r.breakdown.intramolecular)
            );
            pool.serials.swap(0, 1);
            assert!(pose(&line, &pool.serials).is_err());
            points[0].x = f64::NAN;
            assert!(pool.score(&points).is_err());
        }
        Ok(())
    }
}
