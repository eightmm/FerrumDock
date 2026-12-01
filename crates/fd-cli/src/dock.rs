//! `ferrumdock dock` subcommand: validated CPU Monte Carlo + local
//! minimization docking with deterministic PRNG, receptor-frame heavy-atom RMSD
//! clustering, and atomic run-directory output.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{PI, TAU};
use std::fs;
use std::path::Path;
use std::time::Instant;

use fd_chem::{build_molecular_system, load_prepared_molecule, Element, PreparedMolecule};
use fd_core::{wrap_angle_pi, EvalError, Objective, Pose, UnitQuaternion, Vec3};
use fd_optim::{
    minimize, minimize_adadelta, minimize_cautious_lbfgs, minimize_lbfgs, AdadeltaOptions,
    BfgsOptions, CautiousLbfgsOptions, LbfgsOptions, OptimizationResult, OptimizeError,
    Termination, MAX_BFGS_DIMENSION,
};
use fd_scoring::{
    report_score, EnergyBreakdown, MolecularSystem, PoseObjective, ReceptorGrid, ReportingMode,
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
const DEFAULT_RMSD_CUTOFF_ANGSTROM: f64 = 2.0;
const DEFAULT_MC_TEMP_KCAL_MOL: f64 = 1.2;
const FEASIBILITY_BOX_TOLERANCE_ANGSTROM: f64 = 1e-3;
const ROTATION_CHART_RADIUS_LIMIT: f64 = PI - 1e-4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OptimizerVariant {
    Opt00Bfgs,
    Opt01Lbfgs,
    Opt02CautiousLbfgs,
    Opt03Adadelta,
}

impl OptimizerVariant {
    fn parse(raw: &str) -> Option<Self> {
        match raw {
            "opt00" => Some(Self::Opt00Bfgs),
            "opt01" => Some(Self::Opt01Lbfgs),
            "opt02" => Some(Self::Opt02CautiousLbfgs),
            "opt03" => Some(Self::Opt03Adadelta),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Opt00Bfgs => "opt00",
            Self::Opt01Lbfgs => "opt01",
            Self::Opt02CautiousLbfgs => "opt02",
            Self::Opt03Adadelta => "opt03",
        }
    }
}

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

    let search_start = Instant::now();
    let search = run_mc_search(&system, &grid, &ligand, &heavy_indices, &cfg)?;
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

    if search.retained.is_empty() {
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
                chains_requested: cfg.exhaustiveness,
                chains_completed: search.chains_completed,
                mc_proposals_requested: cfg.exhaustiveness * cfg.mc_steps,
                mc_proposals_completed: search.proposals_completed,
                total_evaluations: search.total_evaluations,
                total_local_solves: search.total_local_solves,
                converged_local_solves: search.converged_local_solves,
                truncated_local_solves: search.truncated_local_solves,
                failed_local_solves: search.failed_local_solves,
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
            diagnostics: Some("no feasible pose found inside the declared search box".to_owned()),
        })
        .map_err(exec_err)?;
        write_atomic_artifact(out_dir, "manifest.json", "json", manifest_text.as_bytes())
            .map_err(exec_err)?;
        return Err(exec_err(
            "no_valid_pose: search completed with zero feasible candidates inside the search box",
        ));
    }

    let best_intra = search.retained[0].breakdown.intramolecular;
    let best_heavy: Vec<Vec3> = heavy_indices
        .iter()
        .map(|&idx| search.retained[0].atom_coords[idx])
        .collect();
    let torsion_acc = TorsionAccounting {
        vina_effective_torsions: ligand.vina_effective_torsions,
        active_torsion_count: ligand.active_torsion_count,
        reported_torsdof: ligand.reported_torsdof,
    };

    let mut pose_records = Vec::with_capacity(search.retained.len());
    for (idx, cand) in search.retained.iter().enumerate() {
        let reported = report_score(
            &cand.breakdown,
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
            let cand_heavy: Vec<Vec3> =
                heavy_indices.iter().map(|&i| cand.atom_coords[i]).collect();
            heavy_atom_rmsd(&best_heavy, &cand_heavy)
        };
        pose_records.push(PoseOutputRecord {
            rank: idx + 1,
            candidate_id: cand.candidate_id,
            chain_id: cand.chain_id,
            proposal_index: cand.proposal_index,
            coords: cand.atom_coords.clone(),
            score: reported,
            rmsd_from_best,
            max_box_violation: cand.max_box_violation,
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
            chains_requested: cfg.exhaustiveness,
            chains_completed: search.chains_completed,
            mc_proposals_requested: cfg.exhaustiveness * cfg.mc_steps,
            mc_proposals_completed: search.proposals_completed,
            total_evaluations: search.total_evaluations,
            total_local_solves: search.total_local_solves,
            converged_local_solves: search.converged_local_solves,
            truncated_local_solves: search.truncated_local_solves,
            failed_local_solves: search.failed_local_solves,
            feasible_candidates_observed: search.feasible_observed,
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
    println!("total_evaluations = {}", search.total_evaluations);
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
    let optimizer = OptimizerVariant::parse(opt_str).ok_or_else(|| {
        usage_err(format!(
            "unsupported --optimizer '{opt_str}'; choose opt00, opt01, opt02, opt03"
        ))
    })?;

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

/// Fixed local chart adapter mapping Euclidean optimizer variables
/// `z = (delta_t, phi, eta)` around a base pose `(t0, Q0, theta0)` to `Pose`.
struct PoseChartObjective<'a> {
    objective: PoseObjective<'a>,
    base: &'a Pose,
}

impl<'a> PoseChartObjective<'a> {
    fn new(system: &'a MolecularSystem, grid: &'a ReceptorGrid, base: &'a Pose) -> Self {
        Self {
            objective: PoseObjective::grid(system, grid),
            base,
        }
    }

    fn pose_at(&self, z: &[f64]) -> Result<Pose, EvalError> {
        if z.len() != self.objective.dimension() {
            return Err(EvalError::Dimension {
                expected: self.objective.dimension(),
                actual: z.len(),
            });
        }
        if !z.iter().all(|v| v.is_finite()) {
            return Err(EvalError::NonFinite("chart parameters"));
        }
        let phi = Vec3::new(z[3], z[4], z[5]);
        if phi.norm() >= ROTATION_CHART_RADIUS_LIMIT {
            return Err(EvalError::NonFinite("rotation chart radius exceeded"));
        }
        let translation = self.base.translation + Vec3::new(z[0], z[1], z[2]);
        let orientation = UnitQuaternion::from_rotation_vector(phi)?.mul(self.base.orientation);
        let torsions = self
            .base
            .torsions
            .iter()
            .zip(&z[6..])
            .map(|(a, b)| wrap_angle_pi(a + b))
            .collect::<Result<Vec<_>, _>>()?;
        let pose = Pose {
            translation,
            orientation,
            torsions,
        };
        pose.validate()?;
        Ok(pose)
    }
}

impl Objective for PoseChartObjective<'_> {
    fn dimension(&self) -> usize {
        self.objective.dimension()
    }

    fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
        let pose = self.pose_at(point)?;
        let energy = self.objective.evaluate_pose(&pose, gradient)?;
        let phi = Vec3::new(point[3], point[4], point[5]);
        let g_omega = Vec3::new(gradient[3], gradient[4], gradient[5]);
        let g_phi = left_jacobian_transpose(phi, g_omega);
        if !g_phi.is_finite() {
            return Err(EvalError::NonFinite("chart rotation gradient"));
        }
        gradient[3] = g_phi.x;
        gradient[4] = g_phi.y;
        gradient[5] = g_phi.z;
        Ok(energy)
    }
}

/// Apply `J_left(phi)^T` to world-frame rotational derivative `g_omega`.
///
/// With `K*v = phi x v` and `r = ||phi||`:
/// `J_left(phi)^T = I - ((1 - cos r)/r^2) K + ((r - sin r)/r^3) K^2`.
fn left_jacobian_transpose(phi: Vec3, g: Vec3) -> Vec3 {
    let r = phi.norm();
    let (c1, c2) = if r < 1e-6 {
        let r2 = r * r;
        (0.5 - r2 / 24.0, 1.0 / 6.0 - r2 / 120.0)
    } else {
        let r2 = r * r;
        ((1.0 - r.cos()) / r2, (r - r.sin()) / (r2 * r))
    };
    let k_g = phi.cross(g);
    let k2_g = phi.cross(k_g);
    g - k_g * c1 + k2_g * c2
}

/// Deterministic SplitMix64 PRNG.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn from_seed(seed: u64, ligand_sha256: &str, chain_id: usize) -> Self {
        let hash_prefix = u64::from_str_radix(&ligand_sha256[..16], 16).unwrap_or(0);
        let init = seed
            ^ hash_prefix.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (chain_id as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        Self {
            state: init.wrapping_add(0x9e37_79b9_7f4a_7c15),
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0, 1)`.
    fn next_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Uniform float in `(0, 1)` for log-space / Metropolis comparisons.
    fn next_open(&mut self) -> f64 {
        let bits = (self.next_u64() >> 11) | 1;
        (bits as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    fn next_uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.next_unit()
    }

    fn next_unit_vec3(&mut self) -> Vec3 {
        loop {
            let z = self.next_uniform(-1.0, 1.0);
            let phi = self.next_uniform(0.0, TAU);
            let r_xy = (1.0 - z * z).max(0.0).sqrt();
            let v = Vec3::new(r_xy * phi.cos(), r_xy * phi.sin(), z);
            if v.norm() > 1e-6 {
                return v;
            }
        }
    }

    fn next_quaternion(&mut self) -> UnitQuaternion {
        let u1 = self.next_unit();
        let u2 = self.next_unit() * TAU;
        let u3 = self.next_unit() * TAU;
        let a = (1.0 - u1).sqrt();
        let b = u1.sqrt();
        UnitQuaternion::new_normalized(a * u2.sin(), a * u2.cos(), b * u3.sin(), b * u3.cos())
            .unwrap_or(UnitQuaternion::IDENTITY)
    }
}

#[derive(Clone, Debug)]
struct Candidate {
    candidate_id: usize,
    chain_id: usize,
    proposal_index: usize,
    breakdown: EnergyBreakdown,
    atom_coords: Vec<Vec3>,
    max_box_violation: f64,
    feasible: bool,
}

struct SearchSummary {
    retained: Vec<Candidate>,
    chains_completed: usize,
    proposals_completed: usize,
    total_evaluations: usize,
    total_local_solves: usize,
    converged_local_solves: usize,
    truncated_local_solves: usize,
    failed_local_solves: usize,
    feasible_observed: usize,
}

fn run_local_minimize(
    chart: &PoseChartObjective<'_>,
    variant: OptimizerVariant,
    local_evals: usize,
) -> Result<OptimizationResult, OptimizeError> {
    let zeros = vec![0.0; chart.dimension()];
    match variant {
        OptimizerVariant::Opt00Bfgs => minimize(
            chart,
            &zeros,
            &BfgsOptions {
                max_iterations: local_evals,
                max_evaluations: local_evals,
                gradient_tolerance: 1e-5,
                ..BfgsOptions::default()
            },
        ),
        OptimizerVariant::Opt01Lbfgs => minimize_lbfgs(
            chart,
            &zeros,
            &LbfgsOptions {
                max_iterations: local_evals,
                max_evaluations: local_evals,
                gradient_tolerance: 1e-5,
                ..LbfgsOptions::default()
            },
        ),
        OptimizerVariant::Opt02CautiousLbfgs => minimize_cautious_lbfgs(
            chart,
            &zeros,
            &CautiousLbfgsOptions {
                max_iterations: local_evals,
                max_evaluations: local_evals,
                gradient_tolerance: 1e-5,
                ..CautiousLbfgsOptions::default()
            },
        ),
        OptimizerVariant::Opt03Adadelta => minimize_adadelta(
            chart,
            &zeros,
            &AdadeltaOptions {
                max_iterations: local_evals,
                max_evaluations: local_evals,
                max_step_norm: 0.5,
                gradient_tolerance: 1e-4,
                ..AdadeltaOptions::default()
            },
        ),
    }
}

fn max_box_violation(search_box: &SearchBox, system: &MolecularSystem, coords: &[Vec3]) -> f64 {
    let min_c = search_box.min_corner();
    let max_c = search_box.max_corner();
    let mut max_v = 0.0_f64;
    for site in &system.ligand_sites {
        let p = coords[site.atom_index];
        let vx = (min_c.x - p.x).max(0.0).max(p.x - max_c.x);
        let vy = (min_c.y - p.y).max(0.0).max(p.y - max_c.y);
        let vz = (min_c.z - p.z).max(0.0).max(p.z - max_c.z);
        max_v = max_v.max(vx).max(vy).max(vz);
    }
    max_v
}

fn heavy_atom_rmsd(a: &[Vec3], b: &[Vec3]) -> f64 {
    let sq_sum: f64 = a.iter().zip(b).map(|(pa, pb)| (*pa - *pb).norm_sq()).sum();
    (sq_sum / (a.len() as f64)).sqrt()
}

fn random_pose_in_box(rng: &mut SplitMix64, system: &MolecularSystem, num_torsions: usize) -> Pose {
    let min_c = system.search_box.min_corner();
    let max_c = system.search_box.max_corner();
    let inset = Vec3::new(
        (system.search_box.size.x * 0.15).min(2.0),
        (system.search_box.size.y * 0.15).min(2.0),
        (system.search_box.size.z * 0.15).min(2.0),
    );
    let anchor = Vec3::new(
        rng.next_uniform(min_c.x + inset.x, max_c.x - inset.x),
        rng.next_uniform(min_c.y + inset.y, max_c.y - inset.y),
        rng.next_uniform(min_c.z + inset.z, max_c.z - inset.z),
    );
    let translation = anchor - system.kinematics.pivot_ref;
    let orientation = rng.next_quaternion();
    let torsions = (0..num_torsions)
        .map(|_| rng.next_uniform(-PI, PI))
        .collect();
    Pose {
        translation,
        orientation,
        torsions,
    }
}

fn mutate_pose(rng: &mut SplitMix64, current: &Pose) -> Pose {
    let num_torsions = current.torsions.len();
    let choice = if num_torsions == 0 {
        if rng.next_unit() < 0.5 {
            0
        } else {
            1
        }
    } else {
        let u = rng.next_unit();
        if u < 1.0 / 3.0 {
            0
        } else if u < 2.0 / 3.0 {
            1
        } else {
            2
        }
    };
    let mut next = current.clone();
    match choice {
        0 => {
            let dir = rng.next_unit_vec3();
            let radius = rng.next_unit().cbrt() * 2.0;
            next.translation = next.translation + dir * radius;
        }
        1 => {
            let axis = rng.next_unit_vec3();
            let angle = rng.next_uniform(-1.0, 1.0);
            if let Ok(q) = UnitQuaternion::from_rotation_vector(axis * angle) {
                next.orientation = q.mul(next.orientation);
            }
        }
        _ => {
            let idx = (rng.next_u64() as usize) % num_torsions;
            let delta = rng.next_uniform(-PI, PI);
            if let Ok(wrapped) = wrap_angle_pi(next.torsions[idx] + delta) {
                next.torsions[idx] = wrapped;
            }
        }
    }
    next
}

fn run_mc_search(
    system: &MolecularSystem,
    grid: &ReceptorGrid,
    ligand: &PreparedMolecule,
    heavy_indices: &[usize],
    cfg: &DockArgs,
) -> Result<SearchSummary, (u8, String)> {
    let num_torsions = ligand.active_torsion_count;
    let mut candidates = Vec::new();
    let mut next_candidate_id = 0_usize;
    let mut total_evaluations = 0_usize;
    let mut total_local_solves = 0_usize;
    let mut converged_local_solves = 0_usize;
    let mut truncated_local_solves = 0_usize;
    let mut failed_local_solves = 0_usize;
    let mut proposals_completed = 0_usize;

    for chain_id in 0..cfg.exhaustiveness {
        let mut rng = SplitMix64::from_seed(cfg.seed, &ligand.provenance.input_sha256, chain_id);
        let init_pose = random_pose_in_box(&mut rng, system, num_torsions);
        let init_chart = PoseChartObjective::new(system, grid, &init_pose);
        total_local_solves += 1;
        let (mut current_pose, mut current_energy) =
            match run_local_minimize(&init_chart, cfg.optimizer, cfg.local_evals) {
                Ok(res) => {
                    total_evaluations += res.evaluations;
                    if res.termination == Termination::LineSearchFailed {
                        failed_local_solves += 1;
                        let eval = system.evaluate_grid(grid, &init_pose).map_err(exec_err)?;
                        total_evaluations += 1;
                        (init_pose, eval.breakdown.search_objective)
                    } else {
                        if res.converged() {
                            converged_local_solves += 1;
                        } else {
                            truncated_local_solves += 1;
                        }
                        let solved_pose = init_chart.pose_at(&res.point).map_err(exec_err)?;
                        let eval = system.evaluate_grid(grid, &solved_pose).map_err(exec_err)?;
                        let viol = max_box_violation(&system.search_box, system, &eval.atom_coords);
                        let feasible = viol <= FEASIBILITY_BOX_TOLERANCE_ANGSTROM;
                        if feasible {
                            candidates.push(Candidate {
                                candidate_id: next_candidate_id,
                                chain_id,
                                proposal_index: 0,
                                breakdown: eval.breakdown,
                                atom_coords: eval.atom_coords,
                                max_box_violation: viol,
                                feasible,
                            });
                            next_candidate_id += 1;
                        }
                        (solved_pose, eval.breakdown.search_objective)
                    }
                }
                Err(_) => {
                    failed_local_solves += 1;
                    let eval = system.evaluate_grid(grid, &init_pose).map_err(exec_err)?;
                    total_evaluations += 1;
                    (init_pose, eval.breakdown.search_objective)
                }
            };

        for proposal_index in 1..=cfg.mc_steps {
            proposals_completed += 1;
            let trial_start = mutate_pose(&mut rng, &current_pose);
            let trial_chart = PoseChartObjective::new(system, grid, &trial_start);
            total_local_solves += 1;
            let Ok(res) = run_local_minimize(&trial_chart, cfg.optimizer, cfg.local_evals) else {
                failed_local_solves += 1;
                continue;
            };
            total_evaluations += res.evaluations;
            if res.termination == Termination::LineSearchFailed {
                failed_local_solves += 1;
                continue;
            }
            if res.converged() {
                converged_local_solves += 1;
            } else {
                truncated_local_solves += 1;
            }
            let Ok(trial_pose) = trial_chart.pose_at(&res.point) else {
                failed_local_solves += 1;
                continue;
            };
            let Ok(eval) = system.evaluate_grid(grid, &trial_pose) else {
                failed_local_solves += 1;
                continue;
            };
            let trial_energy = eval.breakdown.search_objective;
            let viol = max_box_violation(&system.search_box, system, &eval.atom_coords);
            let feasible = viol <= FEASIBILITY_BOX_TOLERANCE_ANGSTROM;
            if feasible {
                candidates.push(Candidate {
                    candidate_id: next_candidate_id,
                    chain_id,
                    proposal_index,
                    breakdown: eval.breakdown,
                    atom_coords: eval.atom_coords,
                    max_box_violation: viol,
                    feasible,
                });
                next_candidate_id += 1;
            }

            let delta = trial_energy - current_energy;
            let accept = if delta <= 0.0 {
                true
            } else {
                let u = rng.next_open();
                delta.is_finite() && (-delta / DEFAULT_MC_TEMP_KCAL_MOL).exp() > u
            };
            if accept {
                current_pose = trial_pose;
                current_energy = trial_energy;
            }
        }
    }

    let feasible_observed = candidates.len();
    candidates.sort_by(|a, b| {
        a.breakdown
            .search_objective
            .total_cmp(&b.breakdown.search_objective)
            .then_with(|| a.chain_id.cmp(&b.chain_id))
            .then_with(|| a.proposal_index.cmp(&b.proposal_index))
            .then_with(|| a.candidate_id.cmp(&b.candidate_id))
    });

    let mut retained: Vec<Candidate> = Vec::new();
    let mut retained_heavy: Vec<Vec<Vec3>> = Vec::new();
    for cand in candidates {
        let cand_heavy: Vec<Vec3> = heavy_indices
            .iter()
            .map(|&idx| cand.atom_coords[idx])
            .collect();
        let distinct = retained_heavy
            .iter()
            .all(|existing| heavy_atom_rmsd(existing, &cand_heavy) >= DEFAULT_RMSD_CUTOFF_ANGSTROM);
        if distinct {
            retained_heavy.push(cand_heavy);
            retained.push(cand);
            if retained.len() >= cfg.num_modes {
                break;
            }
        }
    }

    Ok(SearchSummary {
        retained,
        chains_completed: cfg.exhaustiveness,
        proposals_completed,
        total_evaluations,
        total_local_solves,
        converged_local_solves,
        truncated_local_solves,
        failed_local_solves,
        feasible_observed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn fixture(rel: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures")
            .join(rel)
    }

    #[test]
    fn pose_chart_gradient_matches_central_finite_differences() {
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
        let base = Pose {
            translation: Vec3::new(0.15, -0.25, 0.1),
            orientation: UnitQuaternion::from_rotation_vector(Vec3::new(0.4, -0.3, 0.2)).unwrap(),
            torsions: vec![0.35],
        };
        let chart = PoseChartObjective::new(&system, &grid, &base);
        let z = [0.12, -0.08, 0.05, 0.35, -0.22, 0.19, -0.27];
        let mut grad = vec![0.0; chart.dimension()];
        chart.evaluate(&z, &mut grad).unwrap();

        let h = 1e-6;
        let mut scratch = vec![0.0; chart.dimension()];
        for i in 0..chart.dimension() {
            let mut plus = z;
            let mut minus = z;
            plus[i] += h;
            minus[i] -= h;
            let e_plus = chart.evaluate(&plus, &mut scratch).unwrap();
            let e_minus = chart.evaluate(&minus, &mut scratch).unwrap();
            let fd = (e_plus - e_minus) / (2.0 * h);
            assert!(
                (grad[i] - fd).abs() < 1e-5 + 1e-4 * fd.abs().max(grad[i].abs()),
                "dim {i}: analytic {} vs fd {}",
                grad[i],
                fd
            );
        }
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
