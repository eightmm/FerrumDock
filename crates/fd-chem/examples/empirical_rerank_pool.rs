//! Benchmark-only frozen-pose empirical feature extractor for P3/P4.
//!
//! Supports two explicit coordinate modes without fabricating fake hydrogens:
//! - `heavy-only`: accepts XS heavy-atom coordinates (e.g. PR #373 `sc05-dev`)
//!   and evaluates directional H-bonds with `HydrogenGeometryMode::DeterministicVirtual`.
//! - `all-atom`: accepts full prepared atom coordinates including explicit `HD`
//!   (e.g. PB2 `speed36`) and evaluates directional H-bonds with
//!   `HydrogenGeometryMode::Explicit`.
//!
//! Prints one deterministic TSV line per input candidate pose with base Vina /
//! Vinardo direct scores, all raw unweighted empirical interaction terms,
//! counts, validity/unsupported flags, and per-pose latency (ns).

use fd_chem::descriptors::{build_receptor_chem_cache, build_static_chem_topology};
use fd_chem::{
    build_molecular_system_with_profile, load_prepared_molecule, Element, PreparedMolecule,
};
use fd_core::{MolecularKinematics, Pose, Vec3};
use fd_scoring::empirical::{
    EmpiricalEvalScratch, EmpiricalScoringProfile, HydrogenGeometryMode, PreparedEmpiricalEvaluator,
};
use fd_scoring::{
    EnergyBreakdown, MolecularSystem, PreparedDirectEvaluator, ScoringProfileId, SearchBox,
    VinaPairScorer,
};
use std::collections::BTreeSet;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CoordMode {
    HeavyOnly,
    AllAtom,
}

impl CoordMode {
    fn hydrogen_mode(self) -> HydrogenGeometryMode {
        match self {
            Self::HeavyOnly => HydrogenGeometryMode::DeterministicVirtual,
            Self::AllAtom => HydrogenGeometryMode::Explicit,
        }
    }
}

struct BaseScorer {
    system: MolecularSystem,
    serials: Vec<u32>,
}

impl BaseScorer {
    fn new(
        dir: &Path,
        ligand: &PreparedMolecule,
        bounds: SearchBox,
        profile: ScoringProfileId,
    ) -> Result<Self> {
        let receptor = load_prepared_molecule(&dir.join("receptor.fdmol"))?;
        let mut system = build_molecular_system_with_profile(
            &receptor,
            ligand,
            bounds,
            VinaPairScorer::for_profile(profile),
            profile,
        )?;
        let mut serials = Vec::new();
        for (slot, site) in system.ligand_sites.iter_mut().enumerate() {
            serials.push(ligand.atoms[site.atom_index].raw.serial);
            site.atom_index = slot;
        }
        Ok(Self { system, serials })
    }

    fn score_xs(&mut self, xs_points: &[Vec3]) -> Result<EnergyBreakdown> {
        if xs_points.len() != self.serials.len() {
            return Err("incomplete ligand XS pose".into());
        }
        self.system.kinematics = MolecularKinematics::new(xs_points.to_vec(), Vec3::ZERO, vec![])?;
        let result =
            PreparedDirectEvaluator::new(&self.system)?.evaluate_pose(&Pose::identity(0))?;
        if result.atom_coords != xs_points {
            return Err("coordinates changed during direct scoring".into());
        }
        Ok(result.breakdown)
    }
}

fn parse_pose_line(line: &str, expected_serials: &[u32]) -> Result<(u64, u64, Vec<Vec3>)> {
    let mut words = line.split_ascii_whitespace();
    let mut next = || words.next().ok_or("incomplete pose row");
    let seed = next()?.parse()?;
    let id = next()?.parse()?;
    let mut coords = Vec::with_capacity(expected_serials.len());
    for &serial in expected_serials {
        if next()?.parse::<u32>()? != serial {
            return Err("wrong atom serial or order".into());
        }
        coords.push(Vec3::new(
            next()?.parse()?,
            next()?.parse()?,
            next()?.parse()?,
        ));
    }
    if id == 0 || words.next().is_some() {
        return Err("invalid candidate or trailing tokens".into());
    }
    Ok((seed, id, coords))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 8 && !(args.len() == 9 && args[8] == "--no-saturation") {
        return Err(
            "usage: empirical_rerank_pool <target_dir> <cx> <cy> <cz> <sx> <sy> <sz> <heavy-only|all-atom> [--no-saturation]"
                .into(),
        );
    }
    let no_sat = args.len() == 9;
    let dir = Path::new(&args[0]);
    let box_vals: Vec<f64> = args[1..7]
        .iter()
        .map(|s| s.parse())
        .collect::<std::result::Result<_, _>>()?;
    let bounds = SearchBox::new(
        Vec3::new(box_vals[0], box_vals[1], box_vals[2]),
        Vec3::new(box_vals[3], box_vals[4], box_vals[5]),
    )?;
    let coord_mode = match args[7].as_str() {
        "heavy-only" => CoordMode::HeavyOnly,
        "all-atom" => CoordMode::AllAtom,
        other => return Err(format!("unknown coord mode '{other}'").into()),
    };
    let h_mode = coord_mode.hydrogen_mode();

    let receptor = load_prepared_molecule(&dir.join("receptor.fdmol"))?;
    let ligand = load_prepared_molecule(&dir.join("ligand.fdmol"))?;

    let mut vina = BaseScorer::new(dir, &ligand, bounds, ScoringProfileId::Vina)?;
    let mut vinardo = BaseScorer::new(dir, &ligand, bounds, ScoringProfileId::Vinardo)?;
    if vina.serials.is_empty() || vina.serials != vinardo.serials {
        return Err("inconsistent XS sites".into());
    }

    let rec_cache = build_receptor_chem_cache(&receptor, h_mode, 8.0)?;
    let lig_topo = build_static_chem_topology(&ligand, h_mode)?;
    let mut profile = EmpiricalScoringProfile::rank_v1();
    if no_sat {
        profile.params.hb_use_saturation = false;
        profile.params.hydro_use_saturation = false;
    }
    let emp_eval = PreparedEmpiricalEvaluator::new(&rec_cache, &lig_topo, profile, h_mode)?;
    let mut scratch = EmpiricalEvalScratch::new(&lig_topo);

    // Map input serial order to full prepared atom indices and XS slot indices.
    let all_serials: Vec<u32> = ligand.atoms.iter().map(|a| a.raw.serial).collect();
    let expected_serials: Vec<u32> = match coord_mode {
        CoordMode::HeavyOnly => vina.serials.clone(),
        CoordMode::AllAtom => all_serials.clone(),
    };

    // Map each XS site's original prepared atom index
    let xs_atom_indices: Vec<usize> = ligand
        .atoms
        .iter()
        .enumerate()
        .filter_map(|(i, a)| a.xs_type.map(|_| i))
        .collect();
    if xs_atom_indices.len() != vina.serials.len() {
        return Err("XS index count mismatch".into());
    }
    let heavy_to_full: Vec<usize> = xs_atom_indices.clone();

    let mut full_coords: Vec<Vec3> = ligand
        .atoms
        .iter()
        .map(|a| a.raw.position_angstrom)
        .collect();
    let mut xs_coords: Vec<Vec3> = vec![Vec3::ZERO; vina.serials.len()];

    let mut seen = BTreeSet::new();
    let mut out = io::BufWriter::new(io::stdout().lock());

    writeln!(
        out,
        "seed\tcid\tvina_inter\tvina_intra\tvinardo_inter\tvinardo_intra\thbond\tpi_parallel\tpi_tshaped\tcation_pi\tionic_attract\tionic_repulse\thydrophobic_sat\ttorsion_strain\telectrostatic\tvdw\tburied_polar\thalogen_bond\thbond_count\tpi_count\tcatpi_count\tionic_count\thydro_count\ttorsion_count\thalogen_count\tvalid\tdegen_rings\tunsupported_flags\temp_ns\tlig_heavy\tlig_rot"
    )?;

    for line in io::stdin().lock().lines() {
        let (seed, id, pts) = parse_pose_line(&line?, &expected_serials)?;
        if !seen.insert((seed, id)) || seen.len() > 10_000 {
            return Err("duplicate candidate or oversized target".into());
        }
        match coord_mode {
            CoordMode::HeavyOnly => {
                xs_coords.copy_from_slice(&pts);
                // Keep non-heavy (H) slots finite; DeterministicVirtual never reads H coords.
                for (slot, &atom_idx) in heavy_to_full.iter().enumerate() {
                    full_coords[atom_idx] = pts[slot];
                }
                // Guard against stale H coordinates affecting anything unexpectedly:
                for (idx, a) in ligand.atoms.iter().enumerate() {
                    if a.element == Element::H {
                        full_coords[idx] = Vec3::ZERO;
                    }
                }
            }
            CoordMode::AllAtom => {
                full_coords.copy_from_slice(&pts);
                for (slot, &atom_idx) in xs_atom_indices.iter().enumerate() {
                    xs_coords[slot] = full_coords[atom_idx];
                }
            }
        }

        let vb = vina.score_xs(&xs_coords)?;
        let rb = vinardo.score_xs(&xs_coords)?;

        let t0 = Instant::now();
        let eb = emp_eval.evaluate_all_raw_terms(&full_coords, Some(vb), Some(rb), &mut scratch)?;
        let emp_ns = t0.elapsed().as_nanos();

        writeln!(
            out,
            "{seed}\t{id}\t{:.12}\t{:.12}\t{:.12}\t{:.12}\t{:.12}\t{:.12}\t{:.12}\t{:.12}\t{:.12}\t{:.12}\t{:.12}\t{:.12}\t{:.12}\t{:.12}\t{:.12}\t{:.12}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            eb.vina_inter,
            eb.vina_intra,
            eb.vinardo_inter,
            eb.vinardo_intra,
            eb.hbond,
            eb.pi_parallel,
            eb.pi_tshaped,
            eb.cation_pi,
            eb.ionic_attract,
            eb.ionic_repulse,
            eb.hydrophobic_sat,
            eb.torsion_strain,
            eb.electrostatic,
            eb.vdw,
            eb.buried_polar,
            eb.halogen_bond,
            eb.hbond_count,
            eb.pi_count,
            eb.cation_pi_count,
            eb.ionic_count,
            eb.hydrophobic_count,
            eb.torsion_count,
            eb.halogen_count,
            u8::from(eb.valid),
            eb.degenerate_ring_count,
            eb.unsupported_flag_count,
            emp_ns,
            lig_topo.heavy_atom_count,
            lig_topo.rotatable_bond_count,
        )?;
    }

    if seen.is_empty() {
        return Err("empty target input".into());
    }
    Ok(out.flush()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empirical_pool_evaluates_both_modes_on_10gs() -> Result<()> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/10gs");
        let rec = load_prepared_molecule(&dir.join("receptor.fdmol"))?;
        let lig = load_prepared_molecule(&dir.join("ligand.fdmol"))?;
        let coords: Vec<Vec3> = lig.atoms.iter().map(|a| a.raw.position_angstrom).collect();

        for mode in [
            HydrogenGeometryMode::Explicit,
            HydrogenGeometryMode::DeterministicVirtual,
        ] {
            let rec_cache = build_receptor_chem_cache(&rec, mode, 8.0)?;
            let lig_topo = build_static_chem_topology(&lig, mode)?;
            let eval = PreparedEmpiricalEvaluator::new(
                &rec_cache,
                &lig_topo,
                EmpiricalScoringProfile::rank_v1(),
                mode,
            )?;
            let mut scratch = EmpiricalEvalScratch::new(&lig_topo);
            let b = eval.evaluate_all_raw_terms(&coords, None, None, &mut scratch)?;
            assert!(b.valid && b.hbond.is_finite() && b.pi_parallel.is_finite());
        }
        Ok(())
    }
}
