//! Offline Q29 rigid direct Vina short re-optimization return-to-basin probe.
//!
//! One prepared receptor/ligand target per invocation:
//! `relax29 receptor.fdmol ligand.fdmol`
//!
//! Stdin format matches `crates/fd-chem/examples/interaction26.rs`:
//! - Line 1: whitespace-separated unique heavy atom serials of the ligand.
//! - Each subsequent line: `3 * N_heavy` whitespace-separated coordinates (Å)
//!   in the serial order of line 1.
//!
//! For each heavy pose, this builds a rigid (0-torsion, 6-DOF) heavy-atom XS
//! direct Vina intermolecular objective (`intra_pairs = []`, zero box penalty)
//! anchored at the pose's heavy-atom geometric centroid and runs `opt00`
//! (full BFGS + Armijo) with a strict 12-evaluation cap on the baseline pose
//! and on 12 deterministic symmetric perturbations (`±0.25 Å` along x/y/z and
//! `±5°` around x/y/z).
//!
//! Stdout emits one line per input pose with 6 finite space-separated columns:
//! `base_init_inter return_frac mean_rmsd eval_count failed_count truncated_count`

#![forbid(unsafe_code)]

use fd_chem::{
    load_prepared_molecule, Element, MoleculeRole, PreparedAtomCoordinates, PreparedMolecule,
};
use fd_core::{EvalError, MolecularKinematics, Objective, Pose, Vec3};
use fd_optim::rmsd::direct_rmsd;
use fd_optim::{minimize, BfgsOptions, OptimizationResult, OptimizeError, Termination};
use fd_scoring::{
    FixedChartObjective, MolecularSystem, PreparedDirectEvaluator, SearchBox, VinaPairScorer,
    XsSiteTemplate,
};
use std::cell::Cell;
use std::error::Error;
use std::f64::consts::PI;
use std::io::{self, BufRead};
use std::path::Path;

const MAX_EVALUATIONS_PER_SOLVE: usize = 12;
const RETURN_RMSD_THRESHOLD_A: f64 = 0.5;
const TRANS_PERTURB_A: f64 = 0.25;
const ROT_PERTURB_RAD: f64 = 5.0 * PI / 180.0;

/// 12 deterministic symmetric rigid perturbations: ±0.25 Å translation along
/// x/y/z and ±5° rotation around x/y/z about the heavy-atom centroid.
const PERTURBATIONS: [[f64; 6]; 12] = [
    [TRANS_PERTURB_A, 0.0, 0.0, 0.0, 0.0, 0.0],
    [-TRANS_PERTURB_A, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, TRANS_PERTURB_A, 0.0, 0.0, 0.0, 0.0],
    [0.0, -TRANS_PERTURB_A, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, TRANS_PERTURB_A, 0.0, 0.0, 0.0],
    [0.0, 0.0, -TRANS_PERTURB_A, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, ROT_PERTURB_RAD, 0.0, 0.0],
    [0.0, 0.0, 0.0, -ROT_PERTURB_RAD, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, ROT_PERTURB_RAD, 0.0],
    [0.0, 0.0, 0.0, 0.0, -ROT_PERTURB_RAD, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, ROT_PERTURB_RAD],
    [0.0, 0.0, 0.0, 0.0, 0.0, -ROT_PERTURB_RAD],
];

#[derive(Clone, Copy, Debug, PartialEq)]
struct RelaxRow {
    base_init_inter: f64,
    return_frac: f64,
    mean_rmsd: f64,
    eval_count: usize,
    failed_count: usize,
    truncated_count: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SolveStatus {
    Converged,
    Truncated,
    Failed,
}

struct CountedFixedChart<'a> {
    inner: FixedChartObjective<'a>,
    evaluations: Cell<usize>,
    initial_energy: Cell<Option<f64>>,
}

impl<'a> CountedFixedChart<'a> {
    fn new(inner: FixedChartObjective<'a>) -> Self {
        Self {
            inner,
            evaluations: Cell::new(0),
            initial_energy: Cell::new(None),
        }
    }
}

impl Objective for CountedFixedChart<'_> {
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
        self.evaluations.set(self.evaluations.get() + 1);
        let energy = self.inner.evaluate(point, gradient)?;
        if self.initial_energy.get().is_none() {
            self.initial_energy.set(Some(energy));
        }
        Ok(energy)
    }
}

fn opt00_options() -> BfgsOptions {
    BfgsOptions {
        max_evaluations: MAX_EVALUATIONS_PER_SOLVE,
        max_iterations: MAX_EVALUATIONS_PER_SOLVE,
        ..BfgsOptions::default()
    }
}

fn classify_termination(termination: Termination) -> SolveStatus {
    match termination {
        Termination::GradientConverged => SolveStatus::Converged,
        Termination::MaximumEvaluations | Termination::MaximumIterations => SolveStatus::Truncated,
        Termination::LineSearchFailed | Termination::BestStateNotConverged => SolveStatus::Failed,
    }
}

fn build_receptor_sites(
    rec: &PreparedMolecule,
) -> Result<Vec<(Vec3, XsSiteTemplate)>, Box<dyn Error>> {
    if rec.provenance.role != MoleculeRole::Receptor {
        return Err("first argument must be a prepared receptor".into());
    }
    let sites = rec
        .to_scoring_sites()
        .into_iter()
        .map(|(index, kind)| {
            Ok((
                rec.atoms[index].raw.position_angstrom(),
                XsSiteTemplate::from_type_id(index, kind as u8)?,
            ))
        })
        .collect::<Result<Vec<_>, EvalError>>()?;
    if sites.is_empty() {
        return Err("receptor has no XS scoring sites".into());
    }
    Ok(sites)
}

fn parse_heavy_serials(lig: &PreparedMolecule, line: &str) -> Result<Vec<usize>, Box<dyn Error>> {
    if lig.provenance.role != MoleculeRole::Ligand {
        return Err("second argument must be a prepared ligand".into());
    }
    let heavy_atom_count = lig
        .atoms
        .iter()
        .filter(|atom| atom.element != Element::H)
        .count();
    let mut indices = Vec::new();
    for token in line.split_whitespace() {
        let i = *lig
            .serial_to_index
            .get(&token.parse::<u32>()?)
            .ok_or("unknown serial")?;
        if lig.atoms[i].element == Element::H || indices.contains(&i) {
            return Err("not a unique heavy serial".into());
        }
        indices.push(i);
    }
    if indices.is_empty() || indices.len() != heavy_atom_count {
        return Err("heavy atom mismatch".into());
    }
    Ok(indices)
}

fn build_ligand_sites(
    lig: &PreparedMolecule,
    heavy_indices: &[usize],
) -> Result<Vec<XsSiteTemplate>, Box<dyn Error>> {
    let sites = heavy_indices
        .iter()
        .enumerate()
        .filter_map(|(heavy_idx, &lig_idx)| {
            lig.atoms[lig_idx]
                .xs_type
                .map(|kind| XsSiteTemplate::from_type_id(heavy_idx, kind as u8))
        })
        .collect::<Result<Vec<_>, EvalError>>()?;
    if sites.is_empty() {
        return Err("ligand has no heavy XS scoring sites".into());
    }
    Ok(sites)
}

fn parse_heavy_coords(line: &str, heavy_count: usize) -> Result<Vec<Vec3>, Box<dyn Error>> {
    let mut values = line.split_whitespace();
    let mut coords = Vec::with_capacity(heavy_count);
    for _ in 0..heavy_count {
        let mut next =
            || -> Result<f64, Box<dyn Error>> { Ok(values.next().ok_or("short pose")?.parse()?) };
        let point = Vec3::new(next()?, next()?, next()?);
        if !point.is_finite() {
            return Err("nonfinite coordinates".into());
        }
        coords.push(point);
    }
    if values.next().is_some() {
        return Err("long pose".into());
    }
    Ok(coords)
}

fn centroid(coords: &[Vec3]) -> Vec3 {
    let sum = coords.iter().copied().fold(Vec3::ZERO, |acc, v| acc + v);
    sum * (1.0 / coords.len() as f64)
}

struct SolveOutcome {
    result: Result<(OptimizationResult, Pose, Vec<Vec3>), OptimizeError>,
    evaluations: usize,
    initial_energy: Option<f64>,
    status: SolveStatus,
}

fn run_single_solve(
    evaluator: &PreparedDirectEvaluator<'_>,
    kinematics: &MolecularKinematics,
    start_pose: Pose,
    options: &BfgsOptions,
) -> Result<SolveOutcome, EvalError> {
    let fixed = FixedChartObjective::prepared_direct(evaluator, start_pose)?;
    let counted = CountedFixedChart::new(fixed);
    let opt_result = minimize(&counted, &[0.0; 6], options);
    let evaluations = counted.evaluations.get();
    let initial_energy = counted.initial_energy.get();
    match opt_result {
        Ok(res) => {
            let status = classify_termination(res.termination);
            let final_pose = counted.inner.chart().pose_at(&res.point)?;
            let mut coords = vec![Vec3::ZERO; kinematics.reference_coords().len()];
            kinematics.apply_pose(&final_pose, &mut coords)?;
            Ok(SolveOutcome {
                result: Ok((res, final_pose, coords)),
                evaluations,
                initial_energy,
                status,
            })
        }
        Err(err) => Ok(SolveOutcome {
            result: Err(err),
            evaluations,
            initial_energy,
            status: SolveStatus::Failed,
        }),
    }
}

fn evaluate_pose_relax29(
    receptor_sites: &[(Vec3, XsSiteTemplate)],
    ligand_sites: &[XsSiteTemplate],
    heavy_coords: Vec<Vec3>,
) -> Result<RelaxRow, Box<dyn Error>> {
    if heavy_coords.is_empty() {
        return Err("empty heavy pose".into());
    }
    let pivot = centroid(&heavy_coords);
    let kinematics = MolecularKinematics::new(heavy_coords, pivot, Vec::new())?;
    let search_box = SearchBox {
        center: Vec3::ZERO,
        size: Vec3::new(1.0, 1.0, 1.0),
        penalty_stiffness: 0.0,
    };
    let system = MolecularSystem {
        receptor_sites: receptor_sites.to_vec(),
        ligand_sites: ligand_sites.to_vec(),
        intra_pairs: Vec::new(),
        kinematics,
        scorer: VinaPairScorer::vina(),
        search_box,
    };
    let evaluator = PreparedDirectEvaluator::new(&system)?;
    let options = opt00_options();

    let mut eval_count = 0usize;
    let mut failed_count = 0usize;
    let mut truncated_count = 0usize;

    let base_pose = Pose::identity(0);
    let base_outcome =
        run_single_solve(&evaluator, &system.kinematics, base_pose.clone(), &options)?;
    eval_count += base_outcome.evaluations;
    match base_outcome.status {
        SolveStatus::Converged => {}
        SolveStatus::Truncated => truncated_count += 1,
        SolveStatus::Failed => failed_count += 1,
    }
    let base_init_inter = base_outcome
        .initial_energy
        .ok_or("baseline initial evaluation failed")?;
    let (_, _, base_min_coords) = base_outcome.result?;

    let mut returned_count = 0usize;
    let mut valid_rmsd_sum = 0.0_f64;
    let mut valid_rmsd_count = 0usize;
    let mut fallback_rmsd_sum = 0.0_f64;
    let mut scratch_coords = vec![Vec3::ZERO; system.kinematics.reference_coords().len()];

    for delta in &PERTURBATIONS {
        let pert_start = base_pose.retract(delta)?;
        let outcome =
            run_single_solve(&evaluator, &system.kinematics, pert_start.clone(), &options)?;
        eval_count += outcome.evaluations;
        match outcome.status {
            SolveStatus::Converged => {}
            SolveStatus::Truncated => truncated_count += 1,
            SolveStatus::Failed => failed_count += 1,
        }
        match outcome.result {
            Ok((_, _, pert_min_coords)) => {
                let rmsd = direct_rmsd(&base_min_coords, &pert_min_coords)?;
                // Keep the endpoint distance as a diagnostic, but never award
                // a return to a failed baseline or for a failed trial solve.
                if base_outcome.status != SolveStatus::Failed
                    && outcome.status != SolveStatus::Failed
                    && rmsd <= RETURN_RMSD_THRESHOLD_A
                {
                    returned_count += 1;
                }
                valid_rmsd_sum += rmsd;
                valid_rmsd_count += 1;
            }
            Err(_) => {
                system
                    .kinematics
                    .apply_pose(&pert_start, &mut scratch_coords)?;
                fallback_rmsd_sum += direct_rmsd(&base_min_coords, &scratch_coords)?;
            }
        }
    }

    let return_frac = returned_count as f64 / PERTURBATIONS.len() as f64;
    let mean_rmsd = if valid_rmsd_count > 0 {
        valid_rmsd_sum / valid_rmsd_count as f64
    } else {
        fallback_rmsd_sum / PERTURBATIONS.len() as f64
    };

    if !base_init_inter.is_finite() || !return_frac.is_finite() || !mean_rmsd.is_finite() {
        return Err("nonfinite relax29 output".into());
    }

    Ok(RelaxRow {
        base_init_inter,
        return_frac,
        mean_rmsd,
        eval_count,
        failed_count,
        truncated_count,
    })
}

fn process_reader(
    rec: &PreparedMolecule,
    lig: &PreparedMolecule,
    reader: impl BufRead,
) -> Result<Vec<RelaxRow>, Box<dyn Error>> {
    let receptor_sites = build_receptor_sites(rec)?;
    let mut lines = reader.lines();
    let serial_line = lines.next().ok_or("missing serials")??;
    let indices = parse_heavy_serials(lig, &serial_line)?;
    let ligand_sites = build_ligand_sites(lig, &indices)?;

    let mut rows = Vec::new();
    for line in lines {
        let line = line?;
        let heavy_coords = parse_heavy_coords(&line, indices.len())?;
        rows.push(evaluate_pose_relax29(
            &receptor_sites,
            &ligand_sites,
            heavy_coords,
        )?);
    }
    Ok(rows)
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().collect();
    if args.len() != 3 {
        return Err("usage: relax29 receptor.fdmol ligand.fdmol".into());
    }
    let rec = load_prepared_molecule(Path::new(&args[1]))?;
    let lig = load_prepared_molecule(Path::new(&args[2]))?;
    let rows = process_reader(&rec, &lig, io::stdin().lock())?;
    for row in rows {
        println!(
            "{} {} {} {} {} {}",
            row.base_init_inter,
            row.return_frac,
            row.mean_rmsd,
            row.eval_count,
            row.failed_count,
            row.truncated_count
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::path::PathBuf;

    fn workspace_fixture(rel: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(rel)
    }

    fn carbon(index: usize) -> XsSiteTemplate {
        XsSiteTemplate::from_type_id(index, 0).unwrap()
    }

    #[test]
    fn zero_gradient_far_from_receptor_converges_without_truncation() {
        // Two ligand atoms separated by 16 Å (radius 8 Å from centroid):
        // ±0.25 Å translations give RMSD = 0.25 <= 0.5 Å (6 returned);
        // ±5° rotations around x/y give RMSD = 8 * 2*sin(2.5°) ≈ 0.698 > 0.5 Å (4 not returned),
        // ±5° rotations around z (the bond axis) give RMSD = 0.0 <= 0.5 Å (2 returned).
        let receptor_sites = vec![(Vec3::new(0.0, 0.0, 100.0), carbon(0))];
        let ligand_sites = vec![carbon(0), carbon(1)];
        let heavy_coords = vec![Vec3::new(0.0, 0.0, -8.0), Vec3::new(0.0, 0.0, 8.0)];

        let row = evaluate_pose_relax29(&receptor_sites, &ligand_sites, heavy_coords).unwrap();
        assert_eq!(row.base_init_inter, 0.0);
        assert_eq!(row.eval_count, 13);
        assert_eq!(row.failed_count, 0);
        assert_eq!(row.truncated_count, 0);
        assert!((row.return_frac - (8.0 / 12.0)).abs() < 1e-12, "{row:?}");
        let rot_rmsd = 2.0 * 8.0 * (0.5 * ROT_PERTURB_RAD).sin();
        let expected_mean = (6.0 * TRANS_PERTURB_A + 4.0 * rot_rmsd) / 12.0;
        assert!((row.mean_rmsd - expected_mean).abs() < 1e-12, "{row:?}");
    }

    #[test]
    fn symmetric_attractive_pocket_returns_to_basin_within_cap() {
        // 6 receptor carbons at ±4.0 Å on x/y/z create a symmetric attractive
        // Vina pocket around the origin for a single carbon at the origin.
        let receptor_sites = vec![
            (Vec3::new(4.0, 0.0, 0.0), carbon(0)),
            (Vec3::new(-4.0, 0.0, 0.0), carbon(1)),
            (Vec3::new(0.0, 4.0, 0.0), carbon(2)),
            (Vec3::new(0.0, -4.0, 0.0), carbon(3)),
            (Vec3::new(0.0, 0.0, 4.0), carbon(4)),
            (Vec3::new(0.0, 0.0, -4.0), carbon(5)),
        ];
        let ligand_sites = vec![carbon(0)];
        let heavy_coords = vec![Vec3::ZERO];

        let row = evaluate_pose_relax29(&receptor_sites, &ligand_sites, heavy_coords).unwrap();
        assert!(row.base_init_inter.is_finite() && row.base_init_inter < 0.0);
        assert_eq!(row.return_frac, 1.0);
        assert!(row.mean_rmsd < 0.05, "{row:?}");
        assert!(row.eval_count >= 13 && row.eval_count <= 13 * MAX_EVALUATIONS_PER_SOLVE);
        assert_eq!(row.failed_count, 0);
    }

    #[test]
    fn failed_perturbation_counts_failure_and_keeps_full_denominator() {
        // Receptor atom at (+0.25, 0, 0) causes SingularGeometry on the +0.25x
        // perturbation while baseline at (0, 0, 0) is valid.
        let receptor_sites = vec![(Vec3::new(TRANS_PERTURB_A, 0.0, 0.0), carbon(0))];
        let ligand_sites = vec![carbon(0)];
        let heavy_coords = vec![Vec3::ZERO];

        let row = evaluate_pose_relax29(&receptor_sites, &ligand_sites, heavy_coords).unwrap();
        assert!(row.base_init_inter.is_finite());
        assert!(row.mean_rmsd.is_finite());
        assert!(row.return_frac.is_finite());
        // The +0.25x perturbation failed and cannot count as returned.
        assert!(row.failed_count >= 1, "{row:?}");
        assert!(row.return_frac <= 11.0 / 12.0 + 1e-12, "{row:?}");
        assert!(row.eval_count >= 13 && row.eval_count <= 13 * MAX_EVALUATIONS_PER_SOLVE);
    }

    #[test]
    fn real_fixture_pipeline_matches_direct_inter_and_respects_budget_and_truncation() {
        let rec = load_prepared_molecule(&workspace_fixture(
            "fixtures/pdb_complexes/3ptb/receptor.fdmol",
        ))
        .unwrap();
        let lig = load_prepared_molecule(&workspace_fixture(
            "fixtures/pdb_complexes/3ptb/ligand.fdmol",
        ))
        .unwrap();

        let heavy_atoms: Vec<(u32, Vec3)> = lig
            .atoms
            .iter()
            .filter(|a| a.element != Element::H)
            .map(|a| (a.raw.serial, a.raw.position_angstrom()))
            .collect();
        let serials_line = heavy_atoms
            .iter()
            .map(|(s, _)| s.to_string())
            .collect::<Vec<_>>()
            .join(" ");
        let pose_line = heavy_atoms
            .iter()
            .map(|(_, p)| format!("{} {} {}", p.x, p.y, p.z))
            .collect::<Vec<_>>()
            .join(" ");
        let input = format!("{serials_line}\n{pose_line}\n");

        let rows = process_reader(&rec, &lig, Cursor::new(input.as_bytes())).unwrap();
        assert_eq!(rows.len(), 1);
        let row = rows[0];
        assert!(row.base_init_inter.is_finite() && row.base_init_inter < 0.0);
        assert!((0.0..=1.0).contains(&row.return_frac));
        assert!(row.mean_rmsd.is_finite() && row.mean_rmsd >= 0.0);
        assert!(row.eval_count >= 13 && row.eval_count <= 13 * MAX_EVALUATIONS_PER_SOLVE);
        assert!(row.failed_count + row.truncated_count <= 13);
        // Under a 12-evaluation cap on a real complex, truncated solves are
        // explicitly tracked rather than assumed converged.
        assert!(
            row.truncated_count > 0,
            "expected budget truncation on 3ptb: {row:?}"
        );

        // Determinism check.
        let rows_again = process_reader(&rec, &lig, Cursor::new(input.as_bytes())).unwrap();
        assert_eq!(rows, rows_again);

        // Cross-check baseline initial inter against direct MolecularSystem evaluation.
        let receptor_sites = build_receptor_sites(&rec).unwrap();
        let indices = parse_heavy_serials(&lig, &serials_line).unwrap();
        let ligand_sites = build_ligand_sites(&lig, &indices).unwrap();
        let coords: Vec<Vec3> = heavy_atoms.iter().map(|(_, p)| *p).collect();
        let system = MolecularSystem {
            receptor_sites,
            ligand_sites,
            intra_pairs: Vec::new(),
            kinematics: MolecularKinematics::new(coords.clone(), centroid(&coords), Vec::new())
                .unwrap(),
            scorer: VinaPairScorer::vina(),
            search_box: SearchBox {
                center: Vec3::ZERO,
                size: Vec3::new(1.0, 1.0, 1.0),
                penalty_stiffness: 0.0,
            },
        };
        let direct = system.evaluate_direct(&Pose::identity(0)).unwrap();
        assert!((row.base_init_inter - direct.breakdown.intermolecular).abs() < 1e-12);
    }

    #[test]
    fn stdin_validation_rejects_bad_serials_and_poses() {
        let rec =
            load_prepared_molecule(&workspace_fixture("fixtures/mini_receptor.fdmol")).unwrap();
        let lig =
            load_prepared_molecule(&workspace_fixture("fixtures/rigid_ligand.fdmol")).unwrap();
        let heavy_serials: Vec<u32> = lig
            .atoms
            .iter()
            .filter(|a| a.element != Element::H)
            .map(|a| a.raw.serial)
            .collect();
        let serials_line = heavy_serials
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(" ");

        // Missing serials.
        assert!(process_reader(&rec, &lig, Cursor::new(b"")).is_err());
        // Unknown serial.
        assert!(process_reader(&rec, &lig, Cursor::new(b"999999\n")).is_err());
        // Duplicate serial.
        let dup = format!("{} {}\n", heavy_serials[0], heavy_serials[0]);
        assert!(process_reader(&rec, &lig, Cursor::new(dup.as_bytes())).is_err());
        // Role mismatch.
        assert!(process_reader(&lig, &rec, Cursor::new(serials_line.as_bytes())).is_err());
        // Short pose.
        let short = format!("{serials_line}\n0.0 0.0\n");
        assert!(process_reader(&rec, &lig, Cursor::new(short.as_bytes())).is_err());
        // Non-finite pose.
        let nan_pose = format!(
            "{serials_line}\n{}\n",
            vec!["NaN"; heavy_serials.len() * 3].join(" ")
        );
        assert!(process_reader(&rec, &lig, Cursor::new(nan_pose.as_bytes())).is_err());
        // Long pose.
        let long_pose = format!(
            "{serials_line}\n{}\n",
            vec!["0.0"; heavy_serials.len() * 3 + 1].join(" ")
        );
        assert!(process_reader(&rec, &lig, Cursor::new(long_pose.as_bytes())).is_err());

        // Incomplete heavy serial list.
        if heavy_serials.len() > 1 {
            let partial = format!("{}\n", heavy_serials[0]);
            assert!(process_reader(&rec, &lig, Cursor::new(partial.as_bytes())).is_err());
        }

        // Hydrogen serial must be rejected (3ptb ligand contains explicit polar hydrogens).
        let rec3 = load_prepared_molecule(&workspace_fixture(
            "fixtures/pdb_complexes/3ptb/receptor.fdmol",
        ))
        .unwrap();
        let lig3 = load_prepared_molecule(&workspace_fixture(
            "fixtures/pdb_complexes/3ptb/ligand.fdmol",
        ))
        .unwrap();
        if let Some(h_atom) = lig3.atoms.iter().find(|a| a.element == Element::H) {
            let mut serials_with_h: Vec<String> = lig3
                .atoms
                .iter()
                .filter(|a| a.element != Element::H)
                .map(|a| a.raw.serial.to_string())
                .collect();
            serials_with_h[0] = h_atom.raw.serial.to_string();
            let bad = format!("{}\n", serials_with_h.join(" "));
            assert!(process_reader(&rec3, &lig3, Cursor::new(bad.as_bytes())).is_err());
        }
    }
}
