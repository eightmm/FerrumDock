//! `ferrumdock dock` subcommand: validated CPU Monte Carlo + local
//! minimization docking wired directly to [`fd_optim::mc_search`] and
//! [`fd_optim::rmsd`], with atomic run-directory output.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::time::Instant;

use fd_chem::{build_molecular_system, load_prepared_molecule, Element};
use fd_core::{EvalError, Pose, Vec3};
use fd_optim::mc_search::{
    run_mc_search, OptimizerVariant, PoseEnergy, PoseEvaluation, PoseSearchEvaluator,
    SearchBoxBounds, SearchConfig, SearchStopReason,
};
use fd_optim::rmsd::{direct_rmsd, DEFAULT_RMSD_CUTOFF_ANGSTROM};
use fd_optim::MAX_BFGS_DIMENSION;
use fd_scoring::{
    report_score, EnergyBreakdown, EvaluationMode, MolecularSystem, ReceptorGrid, ReportingMode,
    SearchBox, TorsionAccounting, VinaPairScorer, VINA_ROTATIONAL_WEIGHT,
};

use crate::manifest::{
    check_output_dir_writable, format_manifest_json, format_scores_tsv, write_atomic_artifact,
    EffortSummary, MoleculeInputSummary, RunManifestInput, RunStatus, TimingSummaryMs,
};
use crate::writer::{format_poses_pdbqt, format_poses_sdf, OutputMetadata, PoseOutputRecord};

const DEFAULT_SPACING: f64 = 0.375;
const DEFAULT_SEED: u64 = 0;
const DEFAULT_EXHAUSTIVENESS: usize = 8;
const DEFAULT_NUM_MODES: usize = 9;
const DEFAULT_MC_STEPS: usize = 16;
const DEFAULT_LOCAL_EVALS: usize = 128;
const DEFAULT_MC_TEMP_KCAL_MOL: f64 = 1.2;
const FEASIBILITY_BOX_TOLERANCE_ANGSTROM: f64 = 1e-3;

struct DockArgs {
    receptor_path: String,
    ligand_path: String,
    out_dir: String,
    box_spec: BoxSpec,
    seed: u64,
    exhaustiveness: usize,
    num_modes: usize,
    mc_steps: usize,
    local_evals: usize,
    optimizer: OptimizerVariant,
    spacing: f64,
    overwrite: bool,
}

enum BoxSpec {
    JsonFile(String),
    Explicit { center: Vec3, size: Vec3 },
}

fn usage_err(msg: impl Into<String>) -> (u8, String) {
    (2, msg.into())
}

fn exec_err(msg: impl std::fmt::Display) -> (u8, String) {
    (1, msg.to_string())
}

/// CPU [`ReceptorGrid`] adapter for [`fd_optim::mc_search::PoseSearchEvaluator`].
///
/// `mc_search` represents `pose.translation` directly as the world-frame root
/// anchor position inside the search box, whereas [`fd_core::MolecularKinematics`]
/// defines `pose.translation` as an offset from `pivot_ref()`. Subtracting
/// `pivot_ref()` preserves gradients (`d(t - c0)/dt = I`) and outputs true
/// receptor-frame coordinates.
struct CpuGridEvaluator<'a> {
    system: &'a MolecularSystem,
    grid: &'a ReceptorGrid,
    heavy_indices: &'a [usize],
}

impl PoseSearchEvaluator for CpuGridEvaluator<'_> {
    fn active_torsions(&self) -> usize {
        self.system.kinematics.joints().len()
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        self.heavy_indices
    }

    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        let shifted = Pose {
            translation: pose.translation - self.system.kinematics.pivot_ref(),
            orientation: pose.orientation,
            torsions: pose.torsions.clone(),
        };
        let eval = self.system.evaluate_grid(self.grid, &shifted)?;
        let b = eval.breakdown;
        Ok(PoseEvaluation {
            energy: PoseEnergy {
                intermolecular: b.intermolecular,
                intramolecular: b.intramolecular,
                box_penalty: b.box_penalty,
                constraint_penalty: b.constraint_penalty,
                search_objective: b.search_objective,
            },
            atom_coords: eval.atom_coords,
            param_gradient: eval.param_gradient,
        })
    }
}

/// Entry point for `ferrumdock dock`.
pub fn run(args: &[String]) -> Result<(), (u8, String)> {
    let total_start = Instant::now();
    let cfg = parse_dock_args(args)?;

    let out_dir = Path::new(&cfg.out_dir);
    check_output_dir_writable(
        out_dir,
        &["poses.pdbqt", "poses.sdf", "scores.tsv", "manifest.json"],
        cfg.overwrite,
    )
    .map_err(|e| usage_err(e.to_string()))?;

    let receptor_bytes = fs::read(&cfg.receptor_path)
        .map_err(|e| exec_err(format!("cannot read {}: {e}", cfg.receptor_path)))?;
    let ligand_bytes = fs::read(&cfg.ligand_path)
        .map_err(|e| exec_err(format!("cannot read {}: {e}", cfg.ligand_path)))?;
    let receptor = load_prepared_molecule(Path::new(&cfg.receptor_path))
        .map_err(|e| usage_err(format!("{}: {e}", cfg.receptor_path)))?;
    let ligand = load_prepared_molecule(Path::new(&cfg.ligand_path))
        .map_err(|e| usage_err(format!("{}: {e}", cfg.ligand_path)))?;

    let (search_box, box_source) = match &cfg.box_spec {
        BoxSpec::JsonFile(path) => (load_box_json(path)?, "box-json".to_owned()),
        BoxSpec::Explicit { center, size } => (
            SearchBox::new(*center, *size).map_err(|e| usage_err(format!("invalid box: {e}")))?,
            "cli-flags".to_owned(),
        ),
    };

    let system = build_molecular_system(&receptor, &ligand, search_box, VinaPairScorer::default())
        .map_err(|e| usage_err(format!("cannot construct molecular system: {e}")))?;
    if cfg.optimizer == OptimizerVariant::Opt00Bfgs
        && (6 + ligand.active_torsion_count) > MAX_BFGS_DIMENSION
    {
        return Err(usage_err(format!(
            "ligand DOF {} exceeds opt00 full-BFGS limit {MAX_BFGS_DIMENSION}; use --optimizer opt01|opt02|opt03",
            6 + ligand.active_torsion_count
        )));
    }

    let grid_start = Instant::now();
    let grid = ReceptorGrid::build(
        &system,
        &receptor.provenance.input_sha256,
        &receptor.provenance.typing_policy,
        cfg.spacing,
    )
    .map_err(|e| exec_err(format!("grid build failed: {e}")))?;
    let grid_build_ms = grid_start.elapsed().as_secs_f64() * 1000.0;

    let heavy_indices: Vec<usize> = ligand
        .atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.element != Element::H)
        .map(|(idx, _)| idx)
        .collect();
    if heavy_indices.is_empty() {
        return Err(usage_err("ligand contains no heavy atoms"));
    }

    let mut box_bounds = SearchBoxBounds::new(search_box.center, search_box.size)
        .map_err(|e| usage_err(format!("invalid search box: {e}")))?;
    box_bounds.feasibility_tolerance_angstrom = FEASIBILITY_BOX_TOLERANCE_ANGSTROM;
    let ligand_hash = u64::from_str_radix(&ligand.provenance.input_sha256[..16], 16).unwrap_or(0);

    let mut search_cfg = SearchConfig::new(box_bounds);
    search_cfg.seed = cfg.seed;
    search_cfg.ligand_identity_hash = ligand_hash;
    search_cfg.num_chains = cfg.exhaustiveness;
    search_cfg.proposals_per_chain = cfg.mc_steps;
    search_cfg.temperature_energy = DEFAULT_MC_TEMP_KCAL_MOL;
    search_cfg.archive_capacity = cfg.num_modes.max(64);
    search_cfg.archive_rmsd_cutoff = DEFAULT_RMSD_CUTOFF_ANGSTROM;
    search_cfg.energy_window = None;
    search_cfg.num_modes = cfg.num_modes;
    search_cfg.local_opt.variant = cfg.optimizer;
    search_cfg.local_opt.max_evaluations = cfg.local_evals;
    search_cfg.local_opt.max_iterations = cfg.local_evals;
    if cfg.optimizer == OptimizerVariant::Opt03Adadelta {
        search_cfg.local_opt.adadelta_max_step_norm = 0.5;
    }

    let evaluator = CpuGridEvaluator {
        system: &system,
        grid: &grid,
        heavy_indices: &heavy_indices,
    };

    let search_start = Instant::now();
    let search = run_mc_search(&evaluator, &search_cfg)
        .map_err(|e| exec_err(format!("MC search failed: {e}")))?;
    let search_ms = search_start.elapsed().as_secs_f64() * 1000.0;

    let receptor_summary = MoleculeInputSummary::from_prepared(
        &cfg.receptor_path,
        &receptor_bytes,
        &receptor,
        system.receptor_sites.len(),
    );
    let ligand_summary = MoleculeInputSummary::from_prepared(
        &cfg.ligand_path,
        &ligand_bytes,
        &ligand,
        system.ligand_sites.len(),
    );

    let acc = &search.accounting;
    let total_local_solves = acc.init_attempts + acc.proposals_attempted;
    let failed_local_solves = acc.proposals_rejected_local_failure
        + acc.init_attempts.saturating_sub(acc.chains_initialized);
    let truncated_local_solves = acc.proposals_truncated_local;
    let converged_local_solves =
        total_local_solves.saturating_sub(truncated_local_solves + failed_local_solves);

    if search.candidates.is_empty()
        || matches!(
            search.stop_reason,
            SearchStopReason::NoFeasiblePoses | SearchStopReason::AllChainsFailedInitialization
        )
    {
        let write_start = Instant::now();
        let empty_poses: Vec<PoseOutputRecord> = Vec::new();
        let tsv = format_scores_tsv(&empty_poses, cfg.optimizer.as_str()).map_err(exec_err)?;
        let scores_art = write_atomic_artifact(out_dir, "scores.tsv", "tsv", tsv.as_bytes())
            .map_err(exec_err)?;
        let write_ms = write_start.elapsed().as_secs_f64() * 1000.0;
        let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;

        let manifest_text = format_manifest_json(&RunManifestInput {
            status: RunStatus::NoValidPose,
            exit_code: 1,
            backend: "cpu".to_owned(),
            optimizer: cfg.optimizer.as_str().to_owned(),
            seed: cfg.seed,
            spacing_angstrom: cfg.spacing,
            grid_nodes: grid.node_counts(),
            search_box,
            box_source,
            local_max_evaluations: cfg.local_evals,
            rmsd_cutoff_angstrom: DEFAULT_RMSD_CUTOFF_ANGSTROM,
            mc_temperature_kcal_mol: DEFAULT_MC_TEMP_KCAL_MOL,
            receptor: receptor_summary,
            ligand: ligand_summary,
            effort: EffortSummary {
                chains_requested: acc.chains_requested,
                chains_completed: acc.chains_initialized,
                mc_proposals_requested: cfg.exhaustiveness * cfg.mc_steps,
                mc_proposals_completed: acc.proposals_attempted,
                total_evaluations: acc.total_joint_evaluations,
                total_local_solves,
                converged_local_solves,
                truncated_local_solves,
                failed_local_solves,
                feasible_candidates_observed: 0,
                num_modes_requested: cfg.num_modes,
                num_modes_written: 0,
            },
            timing_ms: TimingSummaryMs {
                grid_build_ms,
                search_ms,
                write_ms,
                total_ms,
            },
            poses: empty_poses,
            artifacts: vec![scores_art],
            diagnostics: Some(format!(
                "no feasible pose found inside the declared search box ({:?})",
                search.stop_reason
            )),
        })
        .map_err(exec_err)?;
        write_atomic_artifact(out_dir, "manifest.json", "json", manifest_text.as_bytes())
            .map_err(exec_err)?;
        return Err(exec_err(
            "no_valid_pose: search completed with zero feasible candidates inside the search box",
        ));
    }

    let best_intra = search.candidates[0].energy.intramolecular;
    let torsion_acc = TorsionAccounting {
        vina_effective_torsions: ligand.vina_effective_torsions,
        active_torsion_count: ligand.active_torsion_count,
        reported_torsdof: ligand.reported_torsdof,
    };

    let mut pose_records = Vec::with_capacity(search.candidates.len());
    for (idx, cand) in search.candidates.iter().enumerate() {
        let breakdown = EnergyBreakdown {
            intermolecular: cand.energy.intermolecular,
            intramolecular: cand.energy.intramolecular,
            box_penalty: cand.energy.box_penalty,
            constraint_penalty: cand.energy.constraint_penalty,
            search_objective: cand.energy.search_objective,
            evaluation_mode: EvaluationMode::Grid,
        };
        let reported = report_score(
            &breakdown,
            ReportingMode::Docking {
                best_pose_intra_energy: best_intra,
            },
            torsion_acc,
            VINA_ROTATIONAL_WEIGHT,
        )
        .map_err(exec_err)?;
        let rmsd_from_best = if idx == 0 {
            0.0
        } else {
            direct_rmsd(&search.candidates[0].heavy_coords, &cand.heavy_coords).map_err(exec_err)?
        };
        pose_records.push(PoseOutputRecord {
            rank: idx + 1,
            candidate_id: cand.candidate_id as usize,
            chain_id: cand.chain_id,
            proposal_index: cand.proposal_index,
            coords: cand.atom_coords.clone(),
            score: reported,
            rmsd_from_best,
            max_box_violation: cand.max_box_violation_angstrom,
            feasible: cand.feasible,
        });
    }

    let out_meta = OutputMetadata {
        molecule_id: ligand.provenance.molecule_id.clone(),
        hydrogen_policy: ligand.provenance.hydrogen_policy,
        bond_source: ligand.provenance.bond_source,
        typing_policy: ligand.provenance.typing_policy.clone(),
        backend: "cpu".to_owned(),
        optimizer: cfg.optimizer.as_str().to_owned(),
        seed: cfg.seed,
    };

    let write_start = Instant::now();
    let pdbqt_text = format_poses_pdbqt(&ligand, &pose_records, &out_meta).map_err(exec_err)?;
    let sdf_text = format_poses_sdf(&ligand, &pose_records, &out_meta).map_err(exec_err)?;
    let tsv_text = format_scores_tsv(&pose_records, cfg.optimizer.as_str()).map_err(exec_err)?;

    let art_pdbqt = write_atomic_artifact(out_dir, "poses.pdbqt", "pdbqt", pdbqt_text.as_bytes())
        .map_err(exec_err)?;
    let art_sdf = write_atomic_artifact(out_dir, "poses.sdf", "sdf", sdf_text.as_bytes())
        .map_err(exec_err)?;
    let art_tsv = write_atomic_artifact(out_dir, "scores.tsv", "tsv", tsv_text.as_bytes())
        .map_err(exec_err)?;
    let write_ms = write_start.elapsed().as_secs_f64() * 1000.0;
    let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;

    let feasible_observed =
        total_local_solves.saturating_sub(failed_local_solves + acc.proposals_infeasible);
    let manifest_text = format_manifest_json(&RunManifestInput {
        status: RunStatus::Completed,
        exit_code: 0,
        backend: "cpu".to_owned(),
        optimizer: cfg.optimizer.as_str().to_owned(),
        seed: cfg.seed,
        spacing_angstrom: cfg.spacing,
        grid_nodes: grid.node_counts(),
        search_box,
        box_source,
        local_max_evaluations: cfg.local_evals,
        rmsd_cutoff_angstrom: DEFAULT_RMSD_CUTOFF_ANGSTROM,
        mc_temperature_kcal_mol: DEFAULT_MC_TEMP_KCAL_MOL,
        receptor: receptor_summary,
        ligand: ligand_summary,
        effort: EffortSummary {
            chains_requested: acc.chains_requested,
            chains_completed: acc.chains_initialized,
            mc_proposals_requested: cfg.exhaustiveness * cfg.mc_steps,
            mc_proposals_completed: acc.proposals_attempted,
            total_evaluations: acc.total_joint_evaluations,
            total_local_solves,
            converged_local_solves,
            truncated_local_solves,
            failed_local_solves,
            feasible_candidates_observed: feasible_observed,
            num_modes_requested: cfg.num_modes,
            num_modes_written: pose_records.len(),
        },
        timing_ms: TimingSummaryMs {
            grid_build_ms,
            search_ms,
            write_ms,
            total_ms,
        },
        poses: pose_records.clone(),
        artifacts: vec![art_pdbqt, art_sdf, art_tsv],
        diagnostics: None,
    })
    .map_err(exec_err)?;
    write_atomic_artifact(out_dir, "manifest.json", "json", manifest_text.as_bytes())
        .map_err(exec_err)?;

    println!(
        "FerrumDock CPU docking completed (experimental CPU grid baseline; not CUDA or Vina parity)"
    );
    println!("out_dir = {}", cfg.out_dir);
    println!("backend = cpu");
    println!("optimizer = {}", cfg.optimizer.as_str());
    println!("seed = {}", cfg.seed);
    println!("modes_written = {}", pose_records.len());
    println!(
        "best_reported_score_kcal_mol = {:.6}",
        pose_records[0].score.reported_score
    );
    println!("total_evaluations = {}", acc.total_joint_evaluations);
    println!("total_ms = {:.3}", total_ms);
    Ok(())
}

fn parse_dock_args(args: &[String]) -> Result<DockArgs, (u8, String)> {
    let valued = [
        "--receptor",
        "--ligand",
        "--box-json",
        "--center",
        "--size",
        "--out-dir",
        "--seed",
        "--exhaustiveness",
        "--num-modes",
        "--mc-steps",
        "--local-evals",
        "--optimizer",
        "--backend",
        "--spacing",
        "--out",
    ];
    let switches = ["--overwrite"];
    let mut values: BTreeMap<String, String> = BTreeMap::new();
    let mut flag_set: BTreeSet<String> = BTreeSet::new();

    let mut iter = args.iter();
    while let Some(key) = iter.next() {
        if values.contains_key(key) || flag_set.contains(key) {
            return Err(usage_err(format!("duplicate option '{key}'")));
        }
        if valued.contains(&key.as_str()) {
            let val = iter
                .next()
                .filter(|v| !v.starts_with("--"))
                .ok_or_else(|| usage_err(format!("missing value for '{key}'")))?;
            if key == "--out" {
                return Err(usage_err(
                    "single-file --out is not implemented; use --out-dir DIR \
                     (note: --backend cuda is also not implemented)",
                ));
            }
            values.insert(key.clone(), val.clone());
        } else if switches.contains(&key.as_str()) {
            flag_set.insert(key.clone());
        } else {
            return Err(usage_err(format!("unknown option '{key}'; use --help")));
        }
    }

    let backend = values.get("--backend").map(String::as_str).unwrap_or("cpu");
    match backend {
        "cpu" => {}
        "cuda" => {
            let reason = fd_cuda::require_backend()
                .err()
                .map_or_else(|| "CUDA backend unavailable".to_owned(), |e| e.to_string());
            return Err(usage_err(format!(
                "requested --backend cuda is not implemented ({reason}); \
                 CPU emulation is never substituted for CUDA"
            )));
        }
        other => {
            return Err(usage_err(format!(
                "unsupported --backend '{other}'; choose cpu, cuda"
            )));
        }
    }

    let receptor_path = values
        .get("--receptor")
        .cloned()
        .ok_or_else(|| usage_err("dock requires --receptor PATH"))?;
    let ligand_path = values
        .get("--ligand")
        .cloned()
        .ok_or_else(|| usage_err("dock requires --ligand PATH"))?;
    let out_dir = values
        .get("--out-dir")
        .cloned()
        .ok_or_else(|| usage_err("dock requires --out-dir PATH"))?;

    let has_box_json = values.contains_key("--box-json");
    let has_center = values.contains_key("--center");
    let has_size = values.contains_key("--size");
    let box_spec = match (has_box_json, has_center, has_size) {
        (true, false, false) => BoxSpec::JsonFile(values["--box-json"].clone()),
        (false, true, true) => BoxSpec::Explicit {
            center: parse_triple(&values["--center"], "--center")?,
            size: parse_triple(&values["--size"], "--size")?,
        },
        (true, _, _) => {
            return Err(usage_err(
                "--box-json cannot be combined with --center or --size",
            ));
        }
        _ => {
            return Err(usage_err(
                "dock requires either --box-json PATH or both --center X,Y,Z and --size X,Y,Z",
            ));
        }
    };

    let seed = match values.get("--seed") {
        Some(raw) => raw
            .parse::<u64>()
            .map_err(|_| usage_err("--seed requires an unsigned integer"))?,
        None => DEFAULT_SEED,
    };
    let exhaustiveness = parse_pos_usize(
        values.get("--exhaustiveness"),
        "--exhaustiveness",
        DEFAULT_EXHAUSTIVENESS,
    )?;
    let num_modes = parse_pos_usize(values.get("--num-modes"), "--num-modes", DEFAULT_NUM_MODES)?;
    let mc_steps = parse_pos_usize(values.get("--mc-steps"), "--mc-steps", DEFAULT_MC_STEPS)?;
    let local_evals = parse_pos_usize(
        values.get("--local-evals"),
        "--local-evals",
        DEFAULT_LOCAL_EVALS,
    )?;

    let opt_str = values
        .get("--optimizer")
        .map(String::as_str)
        .unwrap_or("opt00");
    let optimizer = match opt_str {
        "opt00" => OptimizerVariant::Opt00Bfgs,
        "opt01" => OptimizerVariant::Opt01Lbfgs,
        "opt02" => OptimizerVariant::Opt02CautiousLbfgs,
        "opt03" => OptimizerVariant::Opt03Adadelta,
        _ => {
            return Err(usage_err(format!(
                "unsupported --optimizer '{opt_str}'; choose opt00, opt01, opt02, opt03"
            )));
        }
    };

    let spacing = match values.get("--spacing") {
        Some(raw) => raw
            .parse::<f64>()
            .map_err(|_| usage_err("--spacing requires a finite positive number"))?,
        None => DEFAULT_SPACING,
    };
    if !spacing.is_finite() || spacing <= 0.0 {
        return Err(usage_err("--spacing must be finite and positive"));
    }

    Ok(DockArgs {
        receptor_path,
        ligand_path,
        out_dir,
        box_spec,
        seed,
        exhaustiveness,
        num_modes,
        mc_steps,
        local_evals,
        optimizer,
        spacing,
        overwrite: flag_set.contains("--overwrite"),
    })
}

fn parse_pos_usize(raw: Option<&String>, key: &str, default: usize) -> Result<usize, (u8, String)> {
    match raw {
        Some(text) => {
            let v = text
                .parse::<usize>()
                .map_err(|_| usage_err(format!("{key} requires a positive integer")))?;
            if v == 0 {
                return Err(usage_err(format!("{key} must be greater than zero")));
            }
            Ok(v)
        }
        None => Ok(default),
    }
}

fn parse_triple(raw: &str, key: &str) -> Result<Vec3, (u8, String)> {
    let nums: Result<Vec<f64>, _> = raw.split(',').map(str::parse::<f64>).collect();
    match nums.as_deref() {
        Ok(&[x, y, z]) if Vec3::new(x, y, z).is_finite() => Ok(Vec3::new(x, y, z)),
        _ => Err(usage_err(format!(
            "{key} requires three finite numbers as X,Y,Z"
        ))),
    }
}

fn load_box_json(path: &str) -> Result<SearchBox, (u8, String)> {
    let text =
        fs::read_to_string(path).map_err(|e| exec_err(format!("cannot read {path}: {e}")))?;
    let center = extract_json_vec3(&text, "center")
        .ok_or_else(|| usage_err(format!("{path}: missing or invalid 'center' [x,y,z] array")))?;
    let size = extract_json_vec3(&text, "size").ok_or_else(|| {
        usage_err(format!(
            "{path}: missing or invalid 'size' [sx,sy,sz] array"
        ))
    })?;
    SearchBox::new(center, size).map_err(|e| usage_err(format!("{path}: invalid search box: {e}")))
}

fn extract_json_vec3(text: &str, key: &str) -> Option<Vec3> {
    let needle = format!("\"{key}\"");
    let pos = text.find(&needle)?;
    let after_key = &text[pos + needle.len()..];
    let colon = after_key.find(':')?;
    let after_colon = after_key[colon + 1..].trim_start();
    let rest = after_colon.strip_prefix('[')?;
    let end = rest.find(']')?;
    let parts: Vec<f64> = rest[..end]
        .split(',')
        .map(|s| s.trim().parse::<f64>().ok())
        .collect::<Option<Vec<_>>>()?;
    let [x, y, z] = parts[..] else {
        return None;
    };
    let v = Vec3::new(x, y, z);
    v.is_finite().then_some(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fd_core::UnitQuaternion;
    use fd_optim::mc_search::{optimize_pose_local, LocalOptConfig};
    use std::path::PathBuf;

    fn fixture(rel: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures")
            .join(rel)
    }

    #[test]
    fn cpu_grid_evaluator_aligns_world_anchor_and_lowers_energy() {
        let receptor =
            load_prepared_molecule(&fixture("pdb_complexes/3ptb/receptor.fdmol")).unwrap();
        let ligand = load_prepared_molecule(&fixture("pdb_complexes/3ptb/ligand.fdmol")).unwrap();
        let box_path = fixture("pdb_complexes/3ptb/box.json");
        let search_box = load_box_json(box_path.to_str().unwrap()).unwrap();
        let system =
            build_molecular_system(&receptor, &ligand, search_box, VinaPairScorer::default())
                .unwrap();
        let grid = ReceptorGrid::build(
            &system,
            &receptor.provenance.input_sha256,
            &receptor.provenance.typing_policy,
            0.5,
        )
        .unwrap();
        let heavy_indices: Vec<usize> = ligand
            .atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| a.element != Element::H)
            .map(|(i, _)| i)
            .collect();
        let evaluator = CpuGridEvaluator {
            system: &system,
            grid: &grid,
            heavy_indices: &heavy_indices,
        };
        // Setting pose.translation = pivot_ref must reproduce reference coordinates.
        let crystal_world = Pose {
            translation: system.kinematics.pivot_ref(),
            orientation: UnitQuaternion::IDENTITY,
            torsions: vec![0.0],
        };
        let eval0 = evaluator.evaluate_pose(&crystal_world).unwrap();
        for (actual, atom) in eval0.atom_coords.iter().zip(&ligand.atoms) {
            assert!((*actual - atom.raw.position_angstrom).norm() < 1e-12);
        }
        let outcome =
            optimize_pose_local(&evaluator, &crystal_world, &LocalOptConfig::default(), 64)
                .unwrap();
        assert!(outcome.energy.search_objective <= eval0.energy.search_objective);
    }

    #[test]
    fn cuda_backend_and_conflicting_box_flags_are_rejected_explicitly() {
        let err = parse_dock_args(&[
            "--receptor".to_owned(),
            "r.fdmol".to_owned(),
            "--ligand".to_owned(),
            "l.fdmol".to_owned(),
            "--out-dir".to_owned(),
            "out".to_owned(),
            "--center".to_owned(),
            "0,0,0".to_owned(),
            "--size".to_owned(),
            "20,20,20".to_owned(),
            "--backend".to_owned(),
            "cuda".to_owned(),
        ])
        .err()
        .unwrap();
        assert_eq!(err.0, 2);
        assert!(err.1.contains("not implemented"));

        let conflict = parse_dock_args(&[
            "--receptor".to_owned(),
            "r.fdmol".to_owned(),
            "--ligand".to_owned(),
            "l.fdmol".to_owned(),
            "--out-dir".to_owned(),
            "out".to_owned(),
            "--box-json".to_owned(),
            "b.json".to_owned(),
            "--center".to_owned(),
            "0,0,0".to_owned(),
        ])
        .err()
        .unwrap();
        assert_eq!(conflict.0, 2);
    }
}
