//! Independent, fixed-budget CPU MC searches over an explicit pocket set.
use super::*;
use crate::ensemble_output::{check_destination, write_artifact, WorkLedger};
use fd_chem::{MoleculeRole, PreparedAtomCoordinates};
use fd_optim::rmsd::rmsd_is_below;

type CliResult<T> = Result<T, (u8, String)>;
const MAX_STARTS: usize = 4096;
const MAX_POCKETS: usize = 8;
const MIB: usize = 1024 * 1024;
const RNG_DOMAIN: &[u8] = b"fd-pocket-start-v1";

struct Pocket {
    id: String,
    region: SearchBox,
    starts: usize,
}

fn valid_pocket_id(id: &str) -> bool {
    id.len() <= 64
        && id
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_alphanumeric() || b == b'_')
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

enum StartAllocation {
    Equal,
    PrimaryWeighted(String),
}

impl StartAllocation {
    fn parse(value: &str) -> CliResult<Self> {
        if value == "equal" {
            return Ok(Self::Equal);
        }
        value
            .strip_prefix("primary-weighted:")
            .filter(|id| valid_pocket_id(id))
            .map(|id| Self::PrimaryWeighted(id.to_owned()))
            .ok_or_else(|| {
                usage_err("expected --pocket-start-allocation equal|primary-weighted:ID")
            })
    }

    fn name(&self) -> &'static str {
        match self {
            Self::Equal => "equal",
            Self::PrimaryWeighted(_) => "primary-weighted",
        }
    }

    fn json(&self) -> String {
        let primary = match self {
            Self::Equal => "null".into(),
            Self::PrimaryWeighted(id) => json_escape(id),
        };
        format!(
            r#"{{"policy":"{}","primary_pocket_id":{primary}}}"#,
            self.name()
        )
    }
}

fn push_pocket(pockets: &mut Vec<Pocket>, id: &str, region: SearchBox) -> CliResult<()> {
    let (lo, hi) = (region.min_corner(), region.max_corner());
    if lo.x >= hi.x || lo.y >= hi.y || lo.z >= hi.z {
        return Err(usage_err("pocket bounds collapse at this precision"));
    }
    if pockets
        .iter()
        .any(|p| p.id == id || (lo == p.region.min_corner() && hi == p.region.max_corner()))
    {
        return Err(usage_err(format!(
            "duplicate pocket ID or identical resolved box: {id}"
        )));
    }
    pockets.push(Pocket {
        id: id.to_string(),
        region,
        starts: 0,
    });
    if pockets.len() > 8 {
        return Err(usage_err("expected 2–8 pockets"));
    }
    Ok(())
}

fn parse_pockets(
    bytes: &[u8],
    starts: usize,
    allocation: &StartAllocation,
) -> CliResult<Vec<Pocket>> {
    if bytes.len() > 16 * 1024 || !bytes.is_ascii() {
        return Err(usage_err("pocket set must be ASCII, at most 16 KiB"));
    }
    let mut lines = std::str::from_utf8(bytes).expect("ASCII").lines();
    if lines.next() != Some("fd-pockets-v1") {
        return Err(usage_err("expected fd-pockets-v1 header"));
    }
    let mut pockets: Vec<Pocket> = Vec::new();
    for line in lines {
        let fields: Vec<_> = line.split_ascii_whitespace().collect();
        let ["pocket", id, center, size] = fields.as_slice() else {
            return Err(usage_err("expected pocket ID X,Y,Z SX,SY,SZ"));
        };
        if !valid_pocket_id(id) {
            return Err(usage_err(format!("invalid pocket ID {id:?}")));
        }
        let region = SearchBox::new(
            parse_triple(center, "pocket center")?,
            parse_triple(size, "pocket size")?,
        )
        .map_err(usage_box)?;
        push_pocket(&mut pockets, id, region)?;
    }
    allocate_starts(pockets, starts, allocation, 2)
}

/// Shared by manual and auto pockets: one start each, the rest by largest
/// remainder, so the total always equals `starts`.
fn allocate_starts(
    mut pockets: Vec<Pocket>,
    starts: usize,
    allocation: &StartAllocation,
    min_count: usize,
) -> CliResult<Vec<Pocket>> {
    let count = pockets.len();
    if count < min_count || !(count..=MAX_STARTS).contains(&starts) {
        return Err(usage_err(if min_count == 1 {
            format!("expected at least one start per pocket, at most {MAX_STARTS} starts")
        } else {
            format!(
                "expected 2–8 pockets and at least one start per pocket, at most {MAX_STARTS} starts"
            )
        }));
    }
    pockets.sort_by(|a, b| a.id.cmp(&b.id));
    let primary = match allocation {
        StartAllocation::Equal => None,
        StartAllocation::PrimaryWeighted(id) => Some(
            pockets
                .iter()
                .position(|p| &p.id == id)
                .ok_or_else(|| usage_err(format!("unknown primary pocket ID {id:?}")))?,
        ),
    };
    // Reserve one start each, then apportion the rest by largest remainder.
    // Canonical pocket indices resolve equal remainders in ascending ID order.
    let remaining = starts - count;
    let weight_sum = count + if primary.is_some() { 3 } else { 0 };
    let mut leftover = remaining;
    let mut remainders = Vec::with_capacity(count);
    for (i, pocket) in pockets.iter_mut().enumerate() {
        let weight = if primary == Some(i) { 4 } else { 1 };
        let numerator = remaining * weight;
        pocket.starts = 1 + numerator / weight_sum;
        leftover -= numerator / weight_sum;
        remainders.push((std::cmp::Reverse(numerator % weight_sum), i));
    }
    remainders.sort_unstable();
    for (_, i) in remainders.into_iter().take(leftover) {
        pockets[i].starts += 1;
    }
    Ok(pockets)
}

fn usage_box(e: EvalError) -> (u8, String) {
    usage_err(format!("invalid pocket box: {e}"))
}

fn seed_for(master: u64, id: &str, ordinal: usize) -> u64 {
    let mut data = RNG_DOMAIN.to_vec();
    data.extend_from_slice(&master.to_le_bytes());
    data.extend_from_slice(&(id.len() as u64).to_le_bytes());
    data.extend_from_slice(id.as_bytes());
    data.extend_from_slice(&(ordinal as u64).to_le_bytes());
    u64::from_str_radix(&sha256_hex(&data)[..16], 16).expect("SHA-256 hex")
}

struct Request {
    cfg: DockArgs,
    pockets: Vec<Pocket>,
    digest: String,
    allocation: StartAllocation,
    /// `--pocket auto`: `pockets` and `digest` are filled from the receptor
    /// snapshot by [`Request::detect`] before any artifact is reserved.
    auto: bool,
    detection: String,
}

fn input_location(path: &Path) -> CliResult<(PathBuf, &Path)> {
    let name = path
        .file_name()
        .ok_or_else(|| usage_err("expected a regular input file"))?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    Ok((parent.canonicalize().map_err(exec_err)?, Path::new(name)))
}

fn prepared_input(
    path: &str,
    role: MoleculeRole,
) -> CliResult<fd_chem::molecule::PreparedSnapshot> {
    let (root, name) = input_location(Path::new(path))?;
    fd_chem::ensemble::load_bounded_member(&root, name, role)
        .map_err(|e| usage_err(format!("{path}: {e}")))
}

impl Request {
    fn parse(args: &[String]) -> CliResult<Self> {
        if args.iter().any(|arg| arg == "--parquet-dir") {
            return Err(usage_err("--parquet-dir is unsupported for multi-pocket dock: the current dataset schema cannot represent pocket lineage"));
        }
        let opts = crate::Options::parse_with_removed(
            args,
            &[
                "--receptor",
                "--ligand",
                "--out-dir",
                "--pocket-set",
                "--pocket",
                "--pocket-start-allocation",
                "--backend",
                "--scoring",
                "--optimizer",
                "--search-strategy",
                "--rmsd-metric",
                "--exhaustiveness",
                "--mc-steps",
                "--local-evals",
                "--num-modes",
                "--rmsd-cutoff",
                "--energy-window",
                "--cpu-threads",
                "--spacing",
                "--seed",
            ],
            &[],
            &[("--cpu", "--cpu-threads")],
        )
        .map_err(|e| usage_err(format!("multi-pocket dock: {}", e.message)))?;
        let selection =
            fd_cli::cpu_runtime::PoseSelectionOptions::parse(&opts.values).map_err(usage_err)?;
        if selection.energy_window_kcal_mol.is_some() {
            return Err(usage_err("--energy-window is unsupported for multi-pocket docking: pocket grids have different search objectives"));
        }
        for (flag, allowed) in [
            ("--backend", "cpu"),
            ("--scoring", "vina"),
            ("--optimizer", "opt00"),
            ("--search-strategy", "mc"),
            ("--rmsd-metric", "symmetry"),
        ] {
            if opts.value(flag, allowed) != allowed {
                return Err(usage_err(format!(
                    "multi-pocket dock requires {flag} {allowed}"
                )));
            }
        }
        let required = |key: &str| {
            opts.values
                .get(key)
                .filter(|v| !v.is_empty())
                .ok_or_else(|| usage_err(format!("multi-pocket dock requires {key}")))
        };
        let positive = |key: &str| parse_pos_usize(Some(required(key)?), key, 1);
        let starts = positive("--exhaustiveness")?;
        let steps = positive("--mc-steps")?;
        let local = positive("--local-evals")?;
        let (proposals, search_cap) = checked_effort(starts, steps, local)?;
        usize::try_from(proposals)
            .map_err(|_| usage_err("multi-pocket proposal cap exceeds host range"))?;
        search_cap
            .checked_add(starts as u64)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| usage_err("multi-pocket ranking budget overflows"))?;
        let seed = opts
            .unsigned("--seed", DEFAULT_SEED, false)
            .map_err(|e| usage_err(e.message))?;
        let spacing = opts
            .positive_float("--spacing", DEFAULT_SPACING)
            .map_err(|e| usage_err(e.message))?;
        let modes = parse_pos_usize(
            opts.values.get("--num-modes"),
            "--num-modes",
            DEFAULT_NUM_MODES,
        )?;
        let cpu_budget = parse_cpu_thread_budget(opts.values.get("--cpu-threads"))?;
        let (receptor_path, ligand_path, out_dir) = (
            required("--receptor")?.clone(),
            required("--ligand")?.clone(),
            required("--out-dir")?.clone(),
        );
        let allocation = StartAllocation::parse(opts.value("--pocket-start-allocation", "equal"))?;
        let auto = match (opts.values.get("--pocket"), opts.values.get("--pocket-set")) {
            (Some(mode), None) if mode == "auto" => true,
            (Some(_), None) => return Err(usage_err("expected --pocket auto")),
            (Some(_), Some(_)) => {
                return Err(usage_err(
                    "--pocket and --pocket-set are mutually exclusive",
                ))
            }
            (None, _) => false,
        };
        let (pockets, digest) = if auto {
            if starts > MAX_STARTS {
                return Err(usage_err(format!("at most {MAX_STARTS} starts")));
            }
            // Placeholder until detection resolves the first proposal.
            (Vec::new(), String::new())
        } else {
            let path = required("--pocket-set")?;
            let (root, name) = input_location(Path::new(path))?;
            let bytes = fd_chem::molecule::read_snapshot_file(&root, name, 16 * 1024)
                .map_err(|e| usage_err(format!("pocket set {path}: {e}")))?;
            (
                parse_pockets(&bytes, starts, &allocation)?,
                sha256_hex(&bytes),
            )
        };
        let first = pockets.first().map_or_else(
            || SearchBox::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 1.0)),
            |p| Ok(p.region),
        );
        let first = first.map_err(usage_box)?;
        let cfg = DockArgs {
            receptor_path,
            ligand_path,
            out_dir,
            box_spec: BoxSpec::Explicit {
                center: first.center,
                size: first.size,
            },
            backend: BackendKind::Cpu,
            cuda_mapping: Default::default(),
            resident_mc: false,
            search_strategy: SearchStrategyKind::Mc,
            rmsd_metric: RmsdMetricKind::Symmetry,
            device_ordinal: 0,
            seed,
            exhaustiveness: starts,
            num_modes: modes,
            mc_steps: BudgetValue::Explicit(steps),
            local_evals: BudgetValue::Explicit(local),
            cpu_budget,
            optimizer: OptimizerVariant::Opt00Bfgs,
            auto_optimizer: false,
            scoring: ScoringKind::Vina,
            spacing,
            overwrite: false,
            opt_ins: SearchOptIns {
                pose_selection: selection,
                ..Default::default()
            },
        };
        Ok(Self {
            cfg,
            pockets,
            digest,
            allocation,
            auto,
            detection: String::new(),
        })
    }

    /// Receptor-only proposals from the already loaded prepared snapshot:
    /// profile-radius XS-typed heavy atoms in the receptor frame. Ligand and
    /// poses play no part. Fails before any artifact is reserved.
    fn detect(&mut self, receptor: &PreparedMolecule, receptor_sha256: &str) -> CliResult<()> {
        let profile = self.cfg.scoring.profile();
        let atoms = receptor
            .to_scoring_sites()
            .into_iter()
            .map(|(index, kind)| {
                Ok(fd_scoring::pocket_detection::ReceptorAtom {
                    center: receptor.atoms[index].raw.position_angstrom(),
                    radius: fd_scoring::xs_probe_radius(profile, usize::from(kind as u8))
                        .ok_or_else(|| usage_err("receptor XS type has no profile radius"))?,
                })
            })
            .collect::<CliResult<Vec<_>>>()?;
        let config = fd_scoring::pocket_detection::PocketDetectionConfig {
            max_candidates: self.cfg.exhaustiveness.min(MAX_POCKETS),
            ..Default::default()
        };
        let frame = format!("receptor-pdbqt-sha256:{receptor_sha256}");
        let outcome =
            fd_scoring::pocket_detection::detect_enclosed_cavities(&frame, &atoms, &config)
                .map_err(|e| usage_err(format!("--pocket auto: {e}")))?;
        let fd_scoring::pocket_detection::PocketDetectionOutcome::Candidates {
            candidates,
            truncated,
            ..
        } = outcome
        else {
            return Err(usage_err(
                "--pocket auto found no enclosed receptor cavity (open-surface pockets are not detected); supply --pocket-set",
            ));
        };
        if truncated > 0 {
            eprintln!(
                "warning: --pocket auto kept {} of {} enclosed cavities (limit min(starts, {MAX_POCKETS}))",
                candidates.len(),
                candidates.len() + truncated
            );
        }
        let mut pockets = Vec::with_capacity(candidates.len());
        let mut text = String::from("fd-pockets-v1\n");
        let mut rows = Vec::with_capacity(candidates.len());
        for c in &candidates {
            push_pocket(&mut pockets, &c.id, c.search_box)?;
            let b = c.search_box;
            text.push_str(&format!(
                "pocket {} {},{},{} {},{},{}\n",
                c.id, b.center.x, b.center.y, b.center.z, b.size.x, b.size.y, b.size.z
            ));
            rows.push(format!(
                r#"{{"pocket_id":{},"min":{},"max":{},"volume_angstrom3":{},"voxel_count":{}}}"#,
                json_escape(&c.id),
                vector(b.min_corner()),
                vector(b.max_corner()),
                c.volume,
                c.voxel_count
            ));
        }
        self.pockets = allocate_starts(pockets, self.cfg.exhaustiveness, &self.allocation, 1)?;
        self.digest = sha256_hex(text.as_bytes());
        self.detection = format!(
            r#""pocket_source":"auto","pocket_detection":{{"detector":"fd-scoring-enclosed-voxel-cavity","frame":{},"radii":"profile_xs_heavy_atoms","profile":{},"grid_spacing_angstrom":{},"probe_radius_angstrom":{},"min_volume_angstrom3":{},"max_candidates":{},"max_voxels":{},"max_stamp_visits":{},"atoms":{},"truncated":{truncated},"candidates":[{}]}},"#,
            json_escape(&frame),
            json_escape(&format!("{profile:?}")),
            config.grid_spacing,
            config.probe_radius,
            config.min_volume,
            config.max_candidates,
            config.max_voxels,
            config.max_stamp_visits,
            atoms.len(),
            rows.join(",")
        );
        let first = self.pockets[0].region;
        self.cfg.box_spec = BoxSpec::Explicit {
            center: first.center,
            size: first.size,
        };
        Ok(())
    }
}

fn vector(v: Vec3) -> String {
    format!("[{},{},{}]", v.x, v.y, v.z)
}

fn overlap(a: SearchBox, b: SearchBox) -> bool {
    let (lo, hi, other_lo, other_hi) = (
        a.min_corner(),
        a.max_corner(),
        b.min_corner(),
        b.max_corner(),
    );
    lo.x <= other_hi.x
        && other_lo.x <= hi.x
        && lo.y <= other_hi.y
        && other_lo.y <= hi.y
        && lo.z <= other_hi.z
        && other_lo.z <= hi.z
}

fn fit_impossible(task: &PreparedDock) -> bool {
    if task.ligand.active_torsion_count != 0 {
        return false;
    }
    let tol = task.search_cfg.search_box.feasibility_tolerance_angstrom;
    let diagonal = (task.search_box.size + Vec3::new(2. * tol, 2. * tol, 2. * tol)).norm();
    let sites = &task.system.ligand_sites;
    sites.iter().enumerate().any(|(i, a)| {
        sites[..i].iter().any(|b| {
            let pos = |idx: usize| task.ligand.atoms[idx].raw.position_angstrom;
            (pos(a.atom_index) - pos(b.atom_index)).norm() > diagonal
        })
    })
}

fn estimated_output(task: &PreparedDock) -> CliResult<usize> {
    let starts = task.cfg.exhaustiveness;
    let atoms = task.ligand.atoms.len();
    // One retained coordinate set and its heavy-atom center per start. The
    // single-chain MC archive is capped at one (pruned at four entries).
    if (starts + 16)
        .checked_mul(atoms)
        .and_then(|n| n.checked_mul(2 * size_of::<Vec3>()))
        .is_none_or(|n| n > 128 * MIB)
    {
        return Err(usage_err(
            "multi-pocket candidate coordinates exceed 128 MiB",
        ));
    }
    let ligand = &task.ligand;
    // The PDBQT writer replaces precisely 24 bytes of each original ATOM line.
    // Both trailing columns and REMARK text are reproduced verbatim per pose.
    let pose_bytes = ligand
        .atoms
        .iter()
        .map(|a| a.raw.raw_record.as_str())
        .chain(ligand.remarks.iter().map(String::as_str))
        .try_fold(0usize, |n, line| n.checked_add(line.len())?.checked_add(1))
        .and_then(|n| n.checked_add(ligand.provenance.molecule_id.len()))
        .and_then(|n| n.checked_add(ligand.provenance.typing_policy.len()))
        .and_then(|n| n.checked_add(ligand.branches.len().checked_mul(96)?))
        // Fixed headers, numeric fields, lineage (at most eight 64-byte IDs).
        .and_then(|n| n.checked_add(16 * 1024));
    let bytes = pose_bytes
        .and_then(|n| n.checked_mul(starts.min(task.cfg.num_modes)))
        .and_then(|n| n.checked_add(starts.checked_mul(32 * 1024)?))
        .and_then(|n| n.checked_add(256 * 1024))
        .filter(|n| *n <= 256 * MIB)
        .ok_or_else(|| usage_err("multi-pocket artifact reservation exceeds 256 MiB"))?;
    Ok(bytes)
}

#[derive(Default)]
struct StageWork {
    calls: usize,
    joint: usize,
    energy_only: usize,
    other: usize,
    errors: usize,
    rejected: usize,
}

impl StageWork {
    fn add(&mut self, rhs: &Self) {
        self.calls += rhs.calls;
        self.joint += rhs.joint;
        self.energy_only += rhs.energy_only;
        self.other += rhs.other;
        self.errors += rhs.errors;
        self.rejected += rhs.rejected;
    }
    fn json(&self) -> String {
        format!(
            r#"{{"local_solves":{},"joint_evaluations":{},"energy_only_evaluations":{},"other_evaluations":{},"errors":{},"rejected_local_solves":{}}}"#,
            self.calls, self.joint, self.energy_only, self.other, self.errors, self.rejected
        )
    }
}

#[derive(Default)]
struct Work {
    init: StageWork,
    mc: StageWork,
    rank: usize,
    attempted_starts: usize,
    unresolved: usize,
    indeterminate: bool,
}

impl Work {
    fn add(&mut self, rhs: &Self) {
        self.init.add(&rhs.init);
        self.mc.add(&rhs.mc);
        self.rank += rhs.rank;
        self.attempted_starts += rhs.attempted_starts;
        self.unresolved += rhs.unresolved;
        self.indeterminate |= rhs.indeterminate;
    }
    fn json(&self, starts: usize, steps: usize, joint_per_start: usize) -> String {
        let spent = self.init.joint
            + self.init.energy_only
            + self.init.other
            + self.mc.joint
            + self.mc.energy_only
            + self.mc.other;
        let free = (starts * joint_per_start)
            .checked_sub(spent)
            .and_then(|n| n.checked_sub(self.unresolved));
        let number = |v: Option<usize>| v.map_or_else(|| "null".into(), |n| n.to_string());
        format!(
            r#"{{"reserved_starts":{starts},"reserved_proposals":{},"reserved_joint_evaluations":{},"reserved_direct_rank":{starts},"initialization":{},"proposals":{},"direct_rank_evaluations":{},"unused_starts":{},"unused_proposals":{},"unused_search_evaluations":{},"unused_direct_rank":{},"unresolved_evaluations":{},"exact":{}}}"#,
            starts * steps,
            starts * joint_per_start,
            self.init.json(),
            self.mc.json(),
            self.rank,
            starts - self.attempted_starts,
            number((starts * steps).checked_sub(self.mc.calls)),
            number(free),
            number(starts.checked_sub(self.rank)),
            self.unresolved,
            !self.indeterminate
        )
    }
}

// The one-chain controller initializes until the first eligible local outcome.
// Observe the counted boundary to retain stage receipts even on evaluator errors.
struct Observed<'a, E> {
    inner: &'a E,
    initialized: Cell<bool>,
    work: RefCell<Work>,
    error: RefCell<Option<String>>,
}

impl<E: PoseSearchEvaluator> PoseSearchEvaluator for Observed<'_, E> {
    fn active_torsions(&self) -> usize {
        self.inner.active_torsions()
    }
    fn heavy_atom_indices(&self) -> &[usize] {
        self.inner.heavy_atom_indices()
    }
    fn evaluate_pose(&self, pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        self.inner.evaluate_pose(pose)
    }
    fn optimize_batch_counted(
        &self,
        starts: &[Pose],
        cfg: &LocalOptConfig,
        budgets: &[usize],
    ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
        let mut work = self.work.borrow_mut();
        let stage = if self.initialized.get() {
            &mut work.mc
        } else {
            &mut work.init
        };
        stage.calls += starts.len();
        let outcomes = self.inner.optimize_batch_counted(starts, cfg, budgets)?;
        for row in &outcomes {
            stage.joint += row.work.joint_evaluations;
            stage.energy_only += row.work.energy_only_evaluations;
            stage.other += row.work.other_evaluations;
            match &row.result {
                Ok(solve)
                    if solve.termination.is_eligible()
                        && solve.energy.is_finite()
                        && self
                            .heavy_atom_indices()
                            .iter()
                            .all(|&i| solve.atom_coords.get(i).is_some_and(|v| v.is_finite())) =>
                {
                    self.initialized.set(true)
                }
                Ok(_) => stage.rejected += 1,
                Err(e) => {
                    stage.errors += 1;
                    match e {
                        SearchError::LocalOptimizer(fd_optim::OptimizeError::NumericalFailure(
                            _,
                        ))
                        | SearchError::Evaluation(
                            EvalError::OutOfDomain(_) | EvalError::SingularGeometry(_),
                        )
                        | SearchError::LocalOptimizer(fd_optim::OptimizeError::Evaluation(
                            EvalError::OutOfDomain(_) | EvalError::SingularGeometry(_),
                        )) => stage.rejected += 1,
                        _ => {
                            self.error.borrow_mut().get_or_insert_with(|| e.to_string());
                        }
                    }
                }
            }
        }
        Ok(outcomes)
    }
}

struct Candidate {
    pocket: String,
    ordinal: usize,
    seed: u64,
    pose: PoseOutputRecord,
    heavy: Vec<Vec3>,
    inter: f64,
    intra: f64,
    contributors: BTreeSet<String>,
    encoded_violation: f64,
}

impl Candidate {
    fn energy(&self) -> f64 {
        self.inter + self.intra
    }
    fn id(&self) -> String {
        format!(
            "{}/{}/{}",
            self.pocket, self.ordinal, self.pose.candidate_id
        )
    }
}

struct Receipt {
    status: &'static str,
    error: Option<String>,
    work: Work,
    violation: Option<f64>,
    encoded_violation: Option<f64>,
    accounting: Option<SearchAccounting>,
    candidate: Option<Candidate>,
}

impl Receipt {
    fn new(status: &'static str) -> Self {
        Self {
            status,
            error: None,
            work: Work::default(),
            violation: None,
            encoded_violation: None,
            accounting: None,
            candidate: None,
        }
    }
    fn fail(&mut self, status: &'static str, reason: String) {
        self.status = status;
        self.error = Some(reason);
    }
}

/// Measure the coordinates reconstructed from the writer's exact 8.3 fields.
fn pdbqt_box_violation(
    bounds: SearchBoxBounds,
    coords: &[Vec3],
    indices: &[usize],
) -> CliResult<f64> {
    let mut max: f64 = 0.;
    for &i in indices {
        let p = coords[i];
        let encoded = |v, axis| -> CliResult<f64> {
            crate::writer::format_pdbqt_coord(v, i, axis)
                .map_err(exec_err)?
                .trim()
                .parse::<f64>()
                .map_err(exec_err)
        };
        let point = Vec3::new(encoded(p.x, "x")?, encoded(p.y, "y")?, encoded(p.z, "z")?);
        max = max.max(bounds.max_violation(&[point]));
    }
    Ok(max)
}

fn search_start<E: PoseSearchEvaluator>(
    task: &PreparedDock,
    evaluator: &E,
    direct: &CpuDirectEvaluator<'_>,
    pocket: &Pocket,
    ordinal: usize,
    joint: usize,
) -> Receipt {
    let seed = seed_for(task.cfg.seed, &pocket.id, ordinal);
    let mut config = task.search_cfg.clone();
    config.seed = seed;
    config.num_chains = 1;
    config.num_modes = 1;
    config.archive_capacity = 1;
    config.max_total_evaluations = Some(joint);
    let observed = Observed {
        inner: evaluator,
        initialized: Cell::new(false),
        work: Default::default(),
        error: Default::default(),
    };
    let result = run_mc_search_batch_counted(&observed, std::slice::from_ref(&config), None);
    let mut row = Receipt::new("no_feasible_pose");
    row.work = observed.work.into_inner();
    row.work.attempted_starts = 1;
    let search = match result {
        Ok(mut rows) => {
            let counted = rows.pop().expect("one search task");
            let w = &row.work;
            if counted.work.joint_evaluations != w.init.joint + w.mc.joint
                || counted.result.accounting.init_attempts != w.init.calls
                || counted.result.accounting.proposals_attempted != w.mc.calls
                || w.init.joint + w.mc.joint > joint
                || w.init.calls > config.max_init_retries_per_chain + 1
                || w.mc.calls > config.proposals_per_chain
                || w.init.energy_only + w.mc.energy_only + w.init.other + w.mc.other != 0
            {
                row.work.indeterminate = true;
                row.fail(
                    "receipt_error",
                    "MC stage receipts differ from controller or exceed reservation".into(),
                );
                return row;
            }
            counted.result
        }
        Err(e) => {
            row.work.unresolved = e.task_unresolved_evaluations[0];
            row.work.indeterminate = e.task_indeterminate_evaluations[0] || row.work.unresolved > 0;
            row.fail("search_error", e.error.to_string());
            return row;
        }
    };
    row.violation = search
        .best_search_pose
        .as_ref()
        .map(|p| p.max_box_violation_angstrom)
        .filter(|v| v.is_finite());
    row.accounting = Some(search.accounting);
    if let Some(error) = observed.error.into_inner() {
        row.fail("evaluator_error", error);
        return row;
    }
    if search.stop_reason == SearchStopReason::Cancelled {
        row.fail("cancelled", "MC controller cancelled".into());
        return row;
    }
    let Some(candidate) = search.candidates.first() else {
        if search.stop_reason == SearchStopReason::AllChainsFailedInitialization {
            row.status = "initialization_miss";
        }
        return row;
    };
    let result = (|| -> CliResult<()> {
        let heavy = extract_checked_heavy_coords(
            &candidate.atom_coords,
            &task.heavy_indices,
            task.ligand.atoms.len(),
        )?;
        let violation = config.search_box.max_violation(&heavy);
        row.violation = Some(violation);
        if !candidate.feasible || violation > config.search_box.feasibility_tolerance_angstrom {
            return Ok(());
        }
        let torsions = TorsionAccounting {
            vina_effective_torsions: task.ligand.vina_effective_torsions,
            active_torsion_count: task.ligand.active_torsion_count,
            reported_torsdof: task.ligand.reported_torsdof,
        };
        let poses = build_grid_pose_records(
            std::slice::from_ref(candidate),
            torsions,
            profile_for(task.cfg.scoring.profile()).rotor_weight(),
            &config.rmsd_metric,
        )?;
        if pose_geometry_summary(&task.ligand, &poses).is_none_or(|g| g.poses_valid != 1) {
            row.status = "invalid_geometry";
            return Ok(());
        }
        let encoded = match pdbqt_box_violation(
            config.search_box,
            &candidate.atom_coords,
            &task.heavy_indices,
        ) {
            Ok(v) => v,
            Err((_, e)) => {
                row.fail("pdbqt_encoding_error", e);
                return Ok(());
            }
        };
        row.encoded_violation = Some(encoded);
        if encoded > config.search_box.feasibility_tolerance_angstrom {
            row.status = "pdbqt_infeasible";
            return Ok(());
        }
        let before = direct.observed_evaluations.get();
        let evaluated = direct.evaluate_pose(&candidate.pose);
        row.work.rank = direct.observed_evaluations.get() - before;
        let energy = evaluated.map_err(exec_err)?.energy;
        if !(energy.intermolecular + energy.intramolecular).is_finite() {
            return Err(exec_err("nonfinite direct rank"));
        }
        row.candidate = Some(Candidate {
            pocket: pocket.id.clone(),
            ordinal,
            seed,
            pose: poses.into_iter().next().expect("one pose"),
            heavy,
            inter: energy.intermolecular,
            intra: energy.intramolecular,
            contributors: BTreeSet::from([pocket.id.clone()]),
            encoded_violation: encoded,
        });
        row.status = "candidate";
        Ok(())
    })();
    if let Err((_, reason)) = result {
        row.fail("ranking_error", reason);
    }
    row
}

fn cluster(
    mut candidates: Vec<Candidate>,
    metric: &RmsdMetric,
    limit: usize,
    cutoff: f64,
) -> CliResult<Vec<Candidate>> {
    candidates.sort_by(|a, b| {
        a.energy().total_cmp(&b.energy()).then_with(|| {
            (&a.pocket, a.ordinal, a.pose.candidate_id).cmp(&(
                &b.pocket,
                b.ordinal,
                b.pose.candidate_id,
            ))
        })
    });
    let mut selected: Vec<Candidate> = Vec::new();
    'candidate: for mut candidate in candidates {
        for retained in &mut selected {
            if rmsd_is_below(&retained.heavy, &candidate.heavy, metric, cutoff).map_err(exec_err)? {
                retained.contributors.insert(candidate.pocket);
                continue 'candidate;
            }
        }
        if selected.len() < limit {
            candidate.pose.rank = selected.len() + 1;
            candidate.pose.rmsd_from_best = selected
                .first()
                .map(|best| compute_rmsd(&best.heavy, &candidate.heavy, metric))
                .transpose()
                .map_err(exec_err)?
                .map_or(0., |x| x.rmsd_angstrom);
            selected.push(candidate);
        }
    }
    Ok(selected)
}

fn set_region(task: &mut PreparedDock, region: SearchBox) {
    task.cfg.box_spec = BoxSpec::Explicit {
        center: region.center,
        size: region.size,
    };
    task.search_box = region;
    task.system.search_box = region;
    task.search_cfg.search_box.center = region.center;
    task.search_cfg.search_box.size = region.size;
}

fn json_number(v: Option<f64>) -> String {
    v.filter(|v| v.is_finite())
        .map_or_else(|| "null".into(), |v| v.to_string())
}
fn json_string(v: Option<&str>) -> String {
    v.map_or_else(|| "null".into(), json_escape)
}
fn string_array<'a>(ids: impl Iterator<Item = &'a String>) -> String {
    format!(
        "[{}]",
        ids.map(|s| json_escape(s)).collect::<Vec<_>>().join(",")
    )
}

fn grid_digest(task: &PreparedDock, receptor_graph: &str) -> CliResult<String> {
    let key = format!(
        "{}|receptor_manifest={receptor_graph}|probe_mask={}",
        task.grid_identity()?,
        fd_scoring::ligand_xs_type_mask(&task.system.ligand_sites)
    );
    Ok(sha256_hex(key.as_bytes()))
}

fn plan_json(
    request: &Request,
    task: &mut PreparedDock,
    output_cap: usize,
    joint: usize,
) -> CliResult<String> {
    let mut overlaps = Vec::new();
    let mut plans = Vec::new();
    let receptor_graph = sha256_hex(&task.receptor_bytes);
    for (index, p) in request.pockets.iter().enumerate() {
        for other in &request.pockets[..index] {
            if overlap(other.region, p.region) {
                overlaps.push(format!(
                    "[{},{}]",
                    json_escape(&other.id),
                    json_escape(&p.id)
                ));
            }
        }
        set_region(task, p.region);
        let seeds = (0..p.starts)
            .map(|i| seed_for(task.cfg.seed, &p.id, i).to_string())
            .collect::<Vec<_>>()
            .join(",");
        plans.push(format!(r#"{{"pocket_id":{},"center":{},"size":{},"starts":{},"seeds":[{seeds}],"grid_sha256":{},"reserved_proposals":{},"reserved_joint_evaluations":{},"reserved_direct_rank":{}}}"#,
            json_escape(&p.id),vector(p.region.center),vector(p.region.size),p.starts,json_escape(&grid_digest(task,&receptor_graph)?),p.starts*task.resolved_mc_steps,p.starts*joint,p.starts));
    }
    let mut cpu_budget = String::new();
    write_cpu_thread_budget(&mut cpu_budget, "", task.cfg.cpu_budget);
    let selection = task.cfg.opt_ins.pose_selection;
    Ok(format!(
        concat!(
            r#"{{"schema":"fd-pocket-plan-v1","pocket_set_sha256":{},"receptor_manifest_sha256":{},"receptor_pdbqt_sha256":{},"ligand_manifest_sha256":{},"ligand_pdbqt_sha256":{},"#,
            r#"{detection}"backend":"cpu","precision":"f64","search":"mc","scoring":"vina","optimizer":"opt00","policy":"{}","start_allocation":{},"rng_domain":"fd-pocket-start-v1","master_seed":{},"starts":{},"mc_steps":{},"local_evals":{},"max_init_attempts":{},"#,
            r#""spacing_angstrom":{},"feasibility_tolerance_angstrom":{},"box_penalty_stiffness":{},"rmsd_metric":{},"rmsd_cutoff_angstrom":{},"num_modes":{},{cpu_budget}"estimated_output_bytes":{},"overlap_pairs":[{}],"pockets":[{}]}}"#
        ),
        json_escape(&request.digest),
        json_escape(&receptor_graph),
        json_escape(&task.receptor.provenance.input_sha256),
        json_escape(&sha256_hex(&task.ligand_bytes)),
        json_escape(&task.ligand.provenance.input_sha256),
        request.allocation.name(),
        request.allocation.json(),
        task.cfg.seed,
        task.cfg.exhaustiveness,
        task.resolved_mc_steps,
        task.resolved_local_evals,
        task.search_cfg.max_init_retries_per_chain + 1,
        task.cfg.spacing,
        task.search_cfg.search_box.feasibility_tolerance_angstrom,
        task.search_box.penalty_stiffness,
        json_escape(task.rmsd_info.metric_name),
        selection
            .rmsd_cutoff_angstrom
            .unwrap_or(DEFAULT_RMSD_CUTOFF_ANGSTROM),
        task.cfg.num_modes,
        output_cap,
        overlaps.join(","),
        plans.join(","),
        cpu_budget = cpu_budget,
        detection = request.detection
    ))
}

fn current_rss_bytes() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))?
        .split_ascii_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?
        .checked_mul(1024)
}

fn candidate_score(c: &Candidate) -> String {
    let score = &c.pose.score;
    format!(
        r#""candidate_id":{},"direct_inter":{},"direct_intra":{},"common_score":{},"grid_inter":{},"grid_intra":{},"grid_search_objective":{},"grid_box_penalty":{},"grid_reported_score":{}"#,
        json_escape(&c.id()),
        c.inter,
        c.intra,
        c.energy(),
        score.intermolecular,
        score.intramolecular,
        score.search_objective,
        score.box_penalty,
        score.reported_score
    )
}

struct RunOutput<'a> {
    root: &'a Path,
    ledger: WorkLedger,
    remaining: Cell<usize>,
}
impl RunOutput<'_> {
    fn charge(&self, n: usize) -> CliResult<()> {
        let left = self
            .remaining
            .get()
            .checked_sub(n)
            .ok_or_else(|| exec_err("artifact exceeds reserved multi-pocket output bytes"))?;
        self.remaining.set(left);
        Ok(())
    }
    fn append(&self, row: String) -> CliResult<()> {
        self.charge(
            row.len()
                .checked_add(1)
                .ok_or_else(|| exec_err("ledger row length overflows"))?,
        )?;
        self.ledger.append(row)
    }
    fn artifact(&self, name: &str, bytes: &[u8]) -> CliResult<String> {
        self.charge(bytes.len())?;
        write_artifact(self.root, name, bytes, None)
    }
}

fn terminal(
    ledger: &RunOutput<'_>,
    id: &str,
    row: &Receipt,
    steps: usize,
    joint: usize,
) -> CliResult<()> {
    let accounting=row.accounting.as_ref().map(|a|format!(r#"{{"initialized":{},"proposals_accepted_mc":{},"proposals_rejected_mc":{},"proposals_rejected_local":{},"infeasible_local_outcomes":{},"truncated_local_outcomes":{},"local_iterations":{}}}"#,
        a.chains_initialized,a.proposals_accepted_mc,a.proposals_rejected_mc,a.proposals_rejected_local_failure,a.proposals_infeasible,a.proposals_truncated_local,a.total_local_iterations)).unwrap_or_else(||"null".into());
    let score = row
        .candidate
        .as_ref()
        .map(|c| format!(",{}", candidate_score(c)))
        .unwrap_or_default();
    ledger.append(format!(r#"{{"event":"terminal",{id},"status":{},"error":{},"max_box_violation_angstrom":{},"pdbqt_max_box_violation_angstrom":{},"work":{},"mc_accounting":{accounting}{score}}}"#,
        json_escape(row.status),json_string(row.error.as_deref()),json_number(row.violation),json_number(row.encoded_violation),row.work.json(1,steps,joint)))
}

struct PocketResult {
    row: String,
    work: Work,
    failed: bool,
}

fn search_pocket(
    task: &PreparedDock,
    pocket: &Pocket,
    joint: usize,
    ledger: &RunOutput<'_>,
    candidates: &mut Vec<Candidate>,
) -> CliResult<PocketResult> {
    let clock = Instant::now();
    let impossible = fit_impossible(task);
    let rss_before = current_rss_bytes();
    let mut grid_error = None;
    let grid = if impossible {
        None
    } else {
        match task
            .grid_bytes()
            .and_then(|_| DockGrid::build_for_dock(task, None))
        {
            Ok(grid) => Some(grid),
            Err((_, message)) => {
                grid_error = Some(message);
                None
            }
        }
    };
    let rss_after = current_rss_bytes();
    let setup = grid
        .as_ref()
        .map(|grid| task.cpu_grid_evaluator(grid.cpu_grid().expect("CPU grid")));
    let evaluator = match setup {
        Some(Ok(eval)) => Some(eval),
        Some(Err((_, e))) => {
            grid_error = Some(e);
            None
        }
        None => None,
    };
    let direct = evaluator
        .as_ref()
        .map(|_| CpuDirectEvaluator::new(&task.system, &task.heavy_indices));
    let search_clock = Instant::now();
    let mut totals = Work::default();
    let mut statuses = BTreeMap::<&'static str, usize>::new();
    let mut failed = false;
    let mut best: Option<f64> = None;
    let mut smallest_violation: Option<f64> = None;
    for ordinal in 0..pocket.starts {
        let identity = format!(
            r#""pocket_id":{},"start_ordinal":{ordinal},"attempt":1,"seed":{}"#,
            json_escape(&pocket.id),
            seed_for(task.cfg.seed, &pocket.id, ordinal)
        );
        let row = if let (Some(eval), Some(direct)) = (&evaluator, &direct) {
            ledger.append(format!(r#"{{"event":"dispatch",{identity}}}"#))?;
            search_start(task, eval, direct, pocket, ordinal, joint)
        } else if let Some(error) = &grid_error {
            let mut row = Receipt::new("grid_error");
            row.error = Some(error.clone());
            row
        } else {
            Receipt::new("fit_impossible")
        };
        failed |= row.error.is_some() || row.work.indeterminate;
        *statuses.entry(row.status).or_default() += 1;
        totals.add(&row.work);
        if let Some(v) = row.violation {
            smallest_violation = Some(smallest_violation.map_or(v, |old| old.min(v)));
        }
        terminal(ledger, &identity, &row, task.resolved_mc_steps, joint)?;
        if let Some(c) = row.candidate {
            best = Some(best.map_or(c.energy(), |old| old.min(c.energy())));
            candidates.push(c);
        }
    }
    let status = if failed {
        "incomplete"
    } else if impossible {
        "fit_impossible"
    } else if best.is_some() {
        "success"
    } else {
        "no_feasible_pose"
    };
    let counts = statuses
        .iter()
        .map(|(s, n)| format!("{}:{n}", json_escape(s)))
        .collect::<Vec<_>>()
        .join(",");
    let nodes = grid
        .as_ref()
        .map(|g| format!("{:?}", g.nodes))
        .unwrap_or_else(|| "null".into());
    let bytes = grid
        .as_ref()
        .map(|g| g.nodes.iter().product::<usize>() * XS_TYPE_COUNT * size_of::<f64>());
    let optional = |n: Option<u64>| n.map_or_else(|| "null".into(), |n| n.to_string());
    let row = format!(
        concat!(
            r#"{{"pocket_id":{},"status":{},"outcome_counts":{{{}}},"work":{},"best_common_score":{},"minimum_retained_or_best_search_violation_angstrom":{},"#,
            r#""grids_built":{},"grid_reuses":{},"grids_released":{},"grid_nodes":{},"estimated_grid_values_bytes":{},"built_grid_values_bytes":{},"rss_before_build_bytes":{},"rss_after_build_bytes":{},"grid_build_ms":{},"search_and_ledger_ms":{},"total_ms":{}}}"#
        ),
        json_escape(&pocket.id),
        json_escape(status),
        counts,
        totals.json(pocket.starts, task.resolved_mc_steps, joint),
        json_number(best),
        json_number(smallest_violation),
        usize::from(grid.is_some()),
        if evaluator.is_some() {
            pocket.starts - 1
        } else {
            0
        },
        usize::from(grid.is_some()),
        nodes,
        optional(task.grid_bytes().ok()),
        optional(bytes.map(|n| n as u64)),
        optional(rss_before),
        optional(rss_after),
        grid.as_ref().map_or(0., |g| g.charge.build_ms),
        search_clock.elapsed().as_secs_f64() * 1000.,
        clock.elapsed().as_secs_f64() * 1000.
    );
    Ok(PocketResult {
        row,
        work: totals,
        failed,
    })
}

fn publish_pose(
    output: &RunOutput<'_>,
    ligand: &PreparedMolecule,
    c: &Candidate,
) -> CliResult<String> {
    let meta = OutputMetadata {
        molecule_id: ligand.provenance.molecule_id.clone(),
        hydrogen_policy: ligand.provenance.hydrogen_policy,
        bond_source: ligand.provenance.bond_source,
        typing_policy: ligand.provenance.typing_policy.clone(),
        backend: "cpu".into(),
        optimizer: "opt00".into(),
        seed: c.seed,
    };
    let mut pdbqt =
        format_poses_pdbqt(ligand, std::slice::from_ref(&c.pose), &meta).map_err(exec_err)?;
    let contributors = c.contributors.iter().cloned().collect::<Vec<_>>().join(",");
    let annotation=format!("REMARK FERRUMDOCK POCKET_ID={} START_ORDINAL={} POCKET_CANDIDATE={} CONTRIBUTING_POCKETS={contributors} COMMON_DIRECT_KCAL_MOL={}\n",c.pocket,c.ordinal,c.id(),c.energy());
    pdbqt.insert_str(pdbqt.find('\n').expect("MODEL line") + 1, &annotation);
    let artifact = output.artifact(&format!("pose-{:06}.pdbqt", c.pose.rank), pdbqt.as_bytes())?;
    Ok(format!(
        r#"{{"rank":{},"pocket_id":{},"contributing_pocket_ids":{},"start_ordinal":{},"seed":{},"rmsd_from_best_angstrom":{},"max_box_violation_angstrom":{},"pdbqt_max_box_violation_angstrom":{},{},"artifact":{artifact}}}"#,
        c.pose.rank,
        json_escape(&c.pocket),
        string_array(c.contributors.iter()),
        c.ordinal,
        c.seed,
        c.pose.rmsd_from_best,
        c.pose.max_box_violation,
        c.encoded_violation,
        candidate_score(c)
    ))
}

pub(super) fn requested(args: &[String]) -> bool {
    args.iter().any(|a| a == "--pocket-set" || a == "--pocket")
}

pub(super) fn run(args: &[String]) -> CliResult<()> {
    let mut request = Request::parse(args)?;
    check_destination(Path::new(&request.cfg.out_dir))?;
    let prepare_start = Instant::now();
    let receptor = prepared_input(&request.cfg.receptor_path, MoleculeRole::Receptor)?;
    if request.auto {
        let sha = receptor.molecule.provenance.input_sha256.clone();
        request.detect(&receptor.molecule, &sha)?;
    }
    let root = Path::new(&request.cfg.out_dir);
    let ligand = prepared_input(&request.cfg.ligand_path, MoleculeRole::Ligand)?;
    let mut task = PreparedDock::prepare_loaded(
        &request.cfg,
        (receptor.molecule, receptor.manifest_bytes),
        (ligand.molecule, ligand.manifest_bytes),
        request.pockets[0].region,
        PreparedBoxSource::Flags,
        prepare_start,
    )?;
    if task.ligand.provenance.bond_source != fd_chem::BondSource::AuthoritativeGraph
        || !task.rmsd_info.exact
        || task.rmsd_info.symmetry_fallback.is_some()
    {
        return Err(usage_err(
            "multi-pocket docking requires exact ligand symmetry RMSD",
        ));
    }
    let output_cap = estimated_output(&task)?;
    let (_, joint) = checked_effort(1, task.resolved_mc_steps, task.resolved_local_evals)?;
    let joint = usize::try_from(joint)
        .map_err(|_| usage_err("per-start joint evaluation cap exceeds host range"))?;
    let plan = plan_json(&request, &mut task, output_cap, joint)?;
    let ledger = RunOutput {
        root,
        ledger: WorkLedger::reserve(root)?,
        remaining: Cell::new(output_cap),
    };
    let plan_ref = ledger.artifact("plan.json", plan.as_bytes())?;
    ledger.append(format!(
        r#"{{"schema":"fd-pocket-work-v1","event":"reserved","plan":{plan_ref}}}"#
    ))?;
    let mut candidates = Vec::with_capacity(task.cfg.exhaustiveness);
    let mut rows = Vec::new();
    let mut failed = false;
    let mut totals = Work::default();
    for p in &request.pockets {
        set_region(&mut task, p.region);
        let result = search_pocket(&task, p, joint, &ledger, &mut candidates)?;
        failed |= result.failed;
        totals.add(&result.work);
        rows.push(result.row);
    }
    let mut poses = Vec::new();
    let mut output_errors = Vec::new();
    match cluster(
        candidates,
        &task.rmsd_info.metric,
        task.cfg.num_modes,
        task.search_cfg.final_clustering().rmsd_cutoff,
    ) {
        Ok(selected) => {
            for c in selected {
                match publish_pose(&ledger, &task.ligand, &c) {
                    Ok(row) => poses.push(row),
                    Err((_, e)) => output_errors.push(format!("{}: {e}", c.id())),
                }
            }
        }
        Err((_, e)) => output_errors.push(format!("clustering: {e}")),
    }
    failed |= !output_errors.is_empty();
    let status = if failed {
        "incomplete"
    } else if poses.is_empty() {
        "no_feasible_pose"
    } else {
        "success"
    };
    let selection = task.cfg.opt_ins.pose_selection;
    let selection_field = selection.rmsd_cutoff_angstrom.map_or_else(String::new, |cutoff| {
        format!(r#""pose_selection":{{"rmsd_cutoff_angstrom":{cutoff},"energy_window_kcal_mol":null,"energy_basis":"raw_direct_inter_plus_intra_kcal_mol"}},"#)
    });
    ledger.append(format!(
        r#"{{{selection_field}"event":"search_and_pose_output_finished","status":{},"artifact_errors":{}}}"#,
        json_escape(status),
        string_array(output_errors.iter())
    ))?;
    let ledger_path = root.join("work-ledger.jsonl");
    let ledger_bytes = crate::json_min::read_bounded_bytes(
        ledger_path.to_str().expect("CLI output path is UTF-8"),
        output_cap as u64,
        "multi-pocket ledger",
    )
    .map_err(exec_err)?;
    let mut cpu_budget = String::new();
    write_cpu_thread_budget(&mut cpu_budget, "", task.cfg.cpu_budget);
    let manifest = format!(
        r#"{{"schema":"fd-dock-pockets-v1","status":{},"plan":{plan_ref},{selection_field}"start_allocation":{},{cpu_budget}"ranking":"raw_direct_inter_plus_intra_kcal_mol","work_ledger":{{"path":"work-ledger.jsonl","sha256":{},"bytes":{}}},"work":{},"pockets":[{}],"poses":[{}],"artifact_errors":{}}}"#,
        json_escape(status),
        request.allocation.json(),
        json_escape(&sha256_hex(&ledger_bytes)),
        ledger_bytes.len(),
        totals.json(task.cfg.exhaustiveness, task.resolved_mc_steps, joint),
        rows.join(","),
        poses.join(","),
        string_array(output_errors.iter())
    );
    ledger.artifact("manifest.json", manifest.as_bytes())?;
    if status != "success" {
        return Err(exec_err(format!(
            "multi-pocket docking {status}; see {}",
            root.join("manifest.json").display()
        )));
    }
    println!("multi-pocket modes_written = {}", poses.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_starts_preserve_total_floor_and_canonical_ties() {
        let lines = [
            "pocket c 0,0,0 1,1,1",
            "pocket a 1,0,0 1,1,1",
            "pocket b 2,0,0 1,1,1",
        ];
        let set = format!("fd-pockets-v1\n{}", lines.join("\n"));
        let reversed = format!(
            "fd-pockets-v1\n{}",
            [lines[2], lines[1], lines[0]].join("\n")
        );
        let policy = StartAllocation::parse("primary-weighted:c").unwrap();
        let counts = |set: &str, starts| {
            parse_pockets(set.as_bytes(), starts, &policy)
                .unwrap()
                .into_iter()
                .map(|p| (p.id, p.starts))
                .collect::<Vec<_>>()
        };
        for (starts, expected) in [(3, [1, 1, 1]), (4, [1, 1, 2]), (18, [4, 3, 11])] {
            let plan = counts(&set, starts);
            assert_eq!(plan, counts(&reversed, starts));
            assert_eq!(plan, counts(&set, starts));
            assert_eq!(
                plan,
                ["a", "b", "c"]
                    .into_iter()
                    .map(String::from)
                    .zip(expected)
                    .collect::<Vec<_>>()
            );
        }
        for starts in [3, 4, 5, 6, 7, 18, 257, MAX_STARTS] {
            let plan = counts(&set, starts);
            assert!(plan.iter().all(|(_, count)| *count >= 1));
            assert_eq!(plan.iter().map(|(_, count)| *count).sum::<usize>(), starts);
        }
    }

    #[test]
    fn single_auto_pocket_takes_every_start_while_manual_still_needs_two() {
        let one = "fd-pockets-v1\npocket cavity-000 0,0,0 2,2,2\n";
        assert!(parse_pockets(one.as_bytes(), 3, &StartAllocation::Equal).is_err());
        let mut pockets = Vec::new();
        push_pocket(
            &mut pockets,
            "cavity-000",
            SearchBox::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(2.0, 2.0, 2.0)).unwrap(),
        )
        .unwrap();
        let weighted = StartAllocation::parse("primary-weighted:cavity-000").unwrap();
        for policy in [StartAllocation::Equal, weighted] {
            let pockets = allocate_starts(
                pockets
                    .iter()
                    .map(|p| Pocket {
                        id: p.id.clone(),
                        region: p.region,
                        starts: 0,
                    })
                    .collect(),
                7,
                &policy,
                1,
            )
            .unwrap();
            assert_eq!(pockets[0].starts, 7);
        }
    }

    #[test]
    fn admission_and_seed_domains_are_canonical() {
        let set = b"fd-pockets-v1\npocket z 1,0,0 2,2,2\npocket A 0,0,0 2,2,2\n";
        let plan = parse_pockets(set, 5, &StartAllocation::Equal).unwrap();
        assert_eq!(
            (plan[0].id.as_str(), plan[0].starts, plan[1].starts),
            ("A", 3, 2)
        );
        assert!(overlap(plan[0].region, plan[1].region));
        assert_ne!(seed_for(3, "A", 0), seed_for(3, "a", 0));
        assert_ne!(seed_for(3, "A", 0), seed_for(3, "A", 1));
        assert!(parse_pockets(set, 1, &StartAllocation::Equal).is_err());
        let overflow = [
            "--exhaustiveness",
            "2",
            "--mc-steps",
            "1",
            "--local-evals",
            &usize::MAX.to_string(),
        ]
        .map(String::from);
        let Err((2, message)) = Request::parse(&overflow) else {
            panic!("oversized reservation admitted");
        };
        assert!(message.contains("overflow"));
        for line in [
            "pocket z 0,0,0 2,2,2",
            "pocket A 1,0,0 2,2,2",
            "pocket /xx 0,0,0 1,1,1",
            "pocket a 0,0,0 -1,1,1",
            "pocket a nan,0,0 1,1,1",
            "pocket a 1e100,0,0 1,1,1",
            "pocket a 0,0,0 1,1,1 extra",
        ] {
            let text = format!("fd-pockets-v1\npocket z 1,0,0 2,2,2\n{line}");
            assert!(
                parse_pockets(text.as_bytes(), 2, &StartAllocation::Equal).is_err(),
                "{line}"
            );
        }
    }

    #[test]
    fn pdbqt_rounding_can_exceed_the_actual_source_box_tolerance() {
        let mut bounds =
            SearchBoxBounds::new(Vec3::new(29.49959, 0., 0.), Vec3::new(1., 1., 1.)).unwrap();
        bounds.feasibility_tolerance_angstrom =
            fd_cli::cpu_runtime::FEASIBILITY_BOX_TOLERANCE_ANGSTROM;
        let raw = [Vec3::new(30.00051, 0., 0.)];
        assert!(bounds.max_violation(&raw) < bounds.feasibility_tolerance_angstrom);
        let encoded = pdbqt_box_violation(bounds, &raw, &[0]).unwrap();
        assert!((encoded - 0.00141).abs() < 1e-12);
        assert!(encoded > bounds.feasibility_tolerance_angstrom);
        // An internally feasible narrow pocket remains eligible after encoding
        // if its nearest 8.3 coordinate satisfies the same tolerance.
        let mut narrow = bounds;
        narrow.center.x = 30.0005;
        narrow.size.x = 0.0001;
        assert!(
            pdbqt_box_violation(narrow, &raw, &[0]).unwrap()
                <= narrow.feasibility_tolerance_angstrom
        );
    }

    struct FailedEvaluator {
        unresolved: bool,
    }
    impl PoseSearchEvaluator for FailedEvaluator {
        fn active_torsions(&self) -> usize {
            0
        }
        fn heavy_atom_indices(&self) -> &[usize] {
            &[0]
        }
        fn evaluate_pose(&self, _: &Pose) -> Result<PoseEvaluation, EvalError> {
            unreachable!()
        }
        fn optimize_batch_counted(
            &self,
            starts: &[Pose],
            _: &LocalOptConfig,
            _: &[usize],
        ) -> Result<Vec<CountedLocalOptResult>, SearchError> {
            assert_eq!(starts.len(), 1);
            let error = SearchError::EvaluatorMismatch("injected evaluator failure");
            let work = LocalOptWork::joint(2);
            Ok(vec![if self.unresolved {
                CountedLocalOptResult::indeterminate(error, work)
            } else {
                CountedLocalOptResult::complete(Err(error), work)
            }])
        }
    }
    fn rigid_fixture() -> PreparedDock {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let args = [
            "--receptor",
            fixtures.join("mini_receptor.fdmol").to_str().unwrap(),
            "--ligand",
            fixtures.join("rigid_ligand.fdmol").to_str().unwrap(),
            "--center",
            "0,0,0",
            "--size",
            "10,10,10",
            "--mc-steps",
            "2",
            "--local-evals",
            "8",
            "--out-dir",
            "unused",
        ]
        .map(String::from);
        let cfg = parse_dock_args(&args).unwrap();
        PreparedDock::prepare(&cfg).unwrap()
    }

    #[test]
    fn rounded_outside_search_receipt_keeps_work_and_omits_pose() {
        let mut task = rigid_fixture();
        let region = SearchBox::new(Vec3::new(0.18959, 0., 0.), Vec3::new(12., 12., 12.)).unwrap();
        set_region(&mut task, region);
        let mut pose = Pose::identity(0);
        pose.translation = task.system.kinematics.pivot_ref() + Vec3::new(0.00051, 0., 0.);
        task.search_cfg.initial_poses = Some(vec![pose]);
        task.search_cfg.proposals_per_chain = 0;
        task.search_cfg.max_init_retries_per_chain = 0;
        task.search_cfg.local_opt.max_evaluations = 1;
        let grid = DockGrid::build_for_dock(&task, None).unwrap();
        let evaluator = task.cpu_grid_evaluator(grid.cpu_grid().unwrap()).unwrap();
        let direct = CpuDirectEvaluator::new(&task.system, &task.heavy_indices);
        let p = Pocket {
            id: "edge".into(),
            starts: 1,
            region,
        };
        let receipt = search_start(&task, &evaluator, &direct, &p, 0, 1);
        assert_eq!(receipt.status, "pdbqt_infeasible", "{:?}", receipt.error);
        assert!(receipt.violation.unwrap() < 0.001);
        assert!(receipt.encoded_violation.unwrap() > 0.001);
        assert_eq!((receipt.work.init.joint, receipt.work.rank), (1, 0));
        assert!(receipt.candidate.is_none());
    }

    #[test]
    fn interrupted_initialization_keeps_lower_bound_and_unused_quota() {
        let task = rigid_fixture();
        let p = Pocket {
            id: "A".into(),
            starts: 1,
            region: task.search_box,
        };
        let direct = CpuDirectEvaluator::new(&task.system, &task.heavy_indices);
        let joint = (1 + task.search_cfg.max_init_retries_per_chain + task.resolved_mc_steps)
            * task.resolved_local_evals;
        let row = search_start(
            &task,
            &FailedEvaluator { unresolved: true },
            &direct,
            &p,
            0,
            joint,
        );
        assert_eq!(row.status, "search_error");
        assert!(row.work.indeterminate);
        assert_eq!(
            (
                row.work.init.calls,
                row.work.init.joint,
                row.work.mc.calls,
                row.work.rank
            ),
            (1, 2, 0, 0)
        );
        assert_eq!(row.work.unresolved, task.resolved_local_evals - 2);
        assert!(row.candidate.is_none());
        let row = search_start(
            &task,
            &FailedEvaluator { unresolved: false },
            &direct,
            &p,
            0,
            joint,
        );
        assert_eq!(row.status, "evaluator_error");
        assert_eq!(
            row.work.init.calls,
            task.search_cfg.max_init_retries_per_chain + 1
        );
        assert_eq!(row.work.init.joint, 2 * row.work.init.calls);
        assert_eq!(row.work.init.errors, row.work.init.calls);
        assert_eq!((row.work.rank, row.work.unresolved), (0, 0));
        assert!(!row.work.indeterminate);
    }
}
