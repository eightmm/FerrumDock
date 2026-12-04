//! Final selection and manifest-last publication for external double ensembles.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, Write};
use std::path::{Path, PathBuf};

use fd_chem::ensemble::{EnsembleMember, LigandEnsemble, LogicalStartId, ReceptorEnsemble};
use fd_chem::{parse_manifest, sha256_hex, PreparedMolecule};
use fd_cli::cpu_runtime::{heavy_atom_indices, FEASIBILITY_BOX_TOLERANCE_ANGSTROM};
use fd_core::{ScoreDirection, Vec3};
use fd_optim::mc_search::SearchBoxBounds;
use fd_optim::rmsd::{
    compute_rmsd, rmsd_is_below, validate_pose_geometry, GeometryCheckConfig, PoseGeometryReport,
    RmsdMetric, DEFAULT_RMSD_CUTOFF_ANGSTROM,
};
use fd_scoring::{EnergyBreakdown, EvaluationMode, ReportedScore};

use crate::ensemble_policy::{AdaptiveQuotas, BroadRank, PairDecision, Stage};
use crate::manifest::json_escape;
use crate::writer::{format_poses_pdbqt, OutputMetadata, PoseOutputRecord};

const SCHEMA: &str = "fd-dock-ensemble-v1";
const WORK_LEDGER: &str = "work-ledger.jsonl";
const RANK_STAGE: &str = "matched-direct-rescore";

type OutputResult<T> = Result<T, (u8, String)>;

pub(crate) struct PairCandidate {
    pub(crate) start_ordinal: usize,
    pub(crate) receptor_index: usize,
    pub(crate) ligand_index: usize,
    pub(crate) original: PoseOutputRecord,
    pub(crate) direct: EnergyBreakdown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SearchEvaluations {
    Known(usize),
    AtLeast(usize),
}

impl SearchEvaluations {
    fn observed(self) -> usize {
        match self {
            Self::Known(n) | Self::AtLeast(n) => n,
        }
    }

    fn total(self) -> Option<usize> {
        match self {
            Self::Known(n) => Some(n),
            Self::AtLeast(_) => None,
        }
    }
}

pub(crate) struct StartRecord {
    pub(crate) stage: Stage,
    pub(crate) unsupported: bool,
    pub(crate) id: LogicalStartId,
    pub(crate) receptor_index: usize,
    pub(crate) ligand_index: usize,
    pub(crate) grid_identity: Option<String>,
    pub(crate) cuda_device_ordinal: Option<i32>,
    pub(crate) search_evaluations: SearchEvaluations,
    pub(crate) proposals: Option<usize>,
    pub(crate) direct_evaluations: usize,
    pub(crate) error: Option<String>,
}

impl StartRecord {
    pub(crate) fn bounded_pose_miss(&self) -> bool {
        if self.unsupported
            || self.grid_identity.is_none()
            || self.proposals.is_none()
            || !matches!(self.search_evaluations, SearchEvaluations::Known(n) if n > 0)
        {
            return false;
        }
        // The MC adapter reports this exact diagnostic after a successful
        // search with an initialized chain and an empty feasible archive.
        // Failed initialization can also hide evaluator errors.
        matches!(
            (self.error.as_deref(), self.direct_evaluations),
            (
                Some("no_valid_pose: NoFeasiblePoses with zero feasible candidates"),
                0
            ) | (
                Some(
                    "adaptive candidate rejected: infeasible"
                        | "adaptive candidate rejected: invalid-geometry"
                ),
                1
            )
        )
    }
}

pub(crate) struct RunProvenance {
    pub(crate) adaptive: Option<AdaptiveQuotas>,
    pub(crate) pairs: Vec<PairDecision>,
    pub(crate) backend: String,
    pub(crate) resident_mc: bool,
    pub(crate) seed: u64,
    pub(crate) spacing: f64,
    pub(crate) mc_steps: usize,
    pub(crate) local_evals: usize,
    pub(crate) starts_per_pair: usize,
    pub(crate) max_proposals: u64,
    pub(crate) max_evaluations: u64,
    pub(crate) reserved_proposals: u64,
    pub(crate) reserved_evaluations: u64,
    pub(crate) num_modes: usize,
}

fn exec_err(error: impl std::fmt::Display) -> (u8, String) {
    (1, error.to_string())
}

fn output_error(path: &Path, error: io::Error) -> (u8, String) {
    let code = if error.kind() == io::ErrorKind::AlreadyExists {
        2
    } else {
        1
    };
    (code, format!("ensemble output {}: {error}", path.display()))
}

pub(crate) fn check_destination(path: &Path) -> OutputResult<()> {
    match fs::symlink_metadata(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(output_error(path, error)),
        Ok(_) => Err((
            2,
            format!("ensemble output {} already exists; inspect its manifest or work-ledger.jsonl. Existing runs cannot be resumed", path.display()),
        )),
    }
}

/// Stage on the destination filesystem and link only the fully written file.
struct StagedFile(PathBuf);

impl StagedFile {
    fn create(root: &Path, name: &str) -> OutputResult<(Self, File)> {
        let path = root.join(name);
        let file = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|error| output_error(&path, error))?;
        Ok((Self(path), file))
    }

    fn publish(&self, dest: &Path) -> OutputResult<()> {
        fs::hard_link(&self.0, dest).map_err(|error| output_error(dest, error))?;
        sync_directory(parent_dir(dest))
    }
}

impl Drop for StagedFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn write_artifact(
    root: &Path,
    name: &str,
    bytes: &[u8],
    expected_sha256: Option<&str>,
) -> OutputResult<String> {
    let sha256 = sha256_hex(bytes);
    if expected_sha256.is_some_and(|expected| expected != sha256) {
        return Err(exec_err(format!(
            "ensemble snapshot digest mismatch for {name}"
        )));
    }
    let dest = root.join(name);
    let (staged, mut file) = StagedFile::create(root, ".artifact.tmp")?;
    let mut buffer = [0; 8192];
    let mut verify = || -> io::Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        file.rewind()?;
        for chunk in bytes.chunks(buffer.len()) {
            file.read_exact(&mut buffer[..chunk.len()])?;
            if buffer[..chunk.len()] != *chunk {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "artifact bytes differ",
                ));
            }
        }
        if file.read(&mut buffer[..1])? != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "artifact length differs",
            ));
        }
        Ok(())
    };
    verify().map_err(|error| output_error(&dest, error))?;
    staged.publish(&dest)?;
    Ok(format!(
        r#"{{"path":{},"sha256":{},"bytes":{}}}"#,
        json_escape(name),
        json_escape(&sha256),
        bytes.len()
    ))
}

struct MemberPaths {
    prepared: String,
    pdbqt: String,
}

impl MemberPaths {
    fn new(role: &str, index: usize, member: &EnsembleMember) -> OutputResult<Self> {
        let text = std::str::from_utf8(&member.manifest_bytes).map_err(exec_err)?;
        let relative = parse_manifest(text)
            .map_err(exec_err)?
            .pdbqt_path
            .ok_or_else(|| exec_err("missing prepared PDBQT path"))?;
        // Snapshot loading validates portable relative paths. Recheck before
        // using the parsed path to create new directories and files.
        if relative
            .split('/')
            .any(|part| matches!(part, "" | "." | ".."))
            || relative.contains(['\\', ':'])
            || !Path::new(&relative)
                .components()
                .all(|c| matches!(c, std::path::Component::Normal(_)))
        {
            return Err(exec_err("unsafe prepared PDBQT output path"));
        }
        let dir = format!("{role}-{:04}", index + 1);
        // The input PDBQT can itself be named molecule.fdmol, or live
        // beneath a directory of that name.
        let manifest = if relative
            .split('/')
            .next()
            .unwrap()
            .eq_ignore_ascii_case("molecule.fdmol")
        {
            "prepared.fdmol"
        } else {
            "molecule.fdmol"
        };
        Ok(Self {
            prepared: format!("{dir}/{manifest}"),
            pdbqt: format!("{dir}/{relative}"),
        })
    }

    fn create_directories(&self, root: &Path) -> OutputResult<()> {
        let mut current = root.to_path_buf();
        for part in Path::new(&self.pdbqt).parent().unwrap().components() {
            current.push(part);
            // Each member owns a fresh tree. Refuse pre-existing components
            // (including symlinks) instead of following them.
            fs::create_dir(&current).map_err(|e| output_error(&current, e))?;
            sync_directory(parent_dir(&current))?;
        }
        Ok(())
    }
}

fn write_members(
    out: &mut impl Write,
    root: &Path,
    role: &str,
    state_id: &str,
    reference_member_id: &str,
    manifest: (&[u8], &str),
    members: &[EnsembleMember],
) -> OutputResult<Vec<MemberPaths>> {
    let mut paths = Vec::with_capacity(members.len());
    let input = write_artifact(
        root,
        &format!("{role}-ensemble.fdensemble"),
        manifest.0,
        Some(manifest.1),
    )?;
    let io = |error| output_error(root, error);
    writeln!(out, r#"  "{role}_ensemble":{{"input":{input},"state_id":{},"reference_member_id":{},"members":["#,
        json_escape(state_id), json_escape(reference_member_id)).map_err(io)?;
    for (index, member) in members.iter().enumerate() {
        if member.pdbqt_sha256 != member.molecule.provenance.input_sha256 {
            return Err(exec_err(format!(
                "{role} member {:?} PDBQT digest differs from prepared molecule",
                member.member_id
            )));
        }
        let path = MemberPaths::new(role, index, member)?;
        path.create_directories(root)?;
        let prepared = write_artifact(
            root,
            &path.prepared,
            &member.manifest_bytes,
            Some(&member.manifest_sha256),
        )?;
        let pdbqt = write_artifact(
            root,
            &path.pdbqt,
            &member.pdbqt_bytes,
            Some(&member.pdbqt_sha256),
        )?;
        paths.push(path);
        if index > 0 {
            writeln!(out, ",").map_err(io)?;
        }
        write!(out, r#"    {{"member_id":{},"generator":{},"prepared_manifest":{prepared},"pdbqt":{pdbqt},"canonical_to_prepared_index":{{"#,
            json_escape(&member.member_id), json_escape(&member.generator)).map_err(io)?;
        for (i, (canonical, prepared)) in member.canonical_to_index.iter().enumerate() {
            let prefix = if i == 0 { "" } else { "," };
            write!(out, "{prefix}{}:{prepared}", json_escape(canonical)).map_err(io)?;
        }
        write!(out, "}}}}").map_err(io)?;
    }
    writeln!(out, "\n  ]}},").map_err(io)?;
    Ok(paths)
}

fn heavy_maps(ligand: &LigandEnsemble) -> OutputResult<Vec<Vec<usize>>> {
    let reference = ligand
        .members
        .iter()
        .find(|member| member.member_id == ligand.reference_member_id)
        .ok_or_else(|| exec_err("missing ligand reference member"))?;
    let by_index: BTreeMap<_, _> = reference
        .canonical_to_index
        .iter()
        .map(|(id, &index)| (index, id))
        .collect();
    let reference_heavy = heavy_atom_indices(&reference.molecule);
    if reference_heavy.is_empty() {
        return Err(exec_err("the ligand reference has no heavy atoms"));
    }
    ligand
        .members
        .iter()
        .map(|member| {
            reference_heavy
                .iter()
                .map(|index| {
                    let actual = by_index
                        .get(index)
                        .and_then(|id| member.canonical_to_index.get(*id))
                        .copied();
                    actual
                        .filter(|&actual| {
                            member
                                .molecule
                                .atoms
                                .get(actual)
                                .is_some_and(|atom| atom.element != fd_chem::Element::H)
                        })
                        .ok_or_else(|| {
                            exec_err(format!(
                                "incomplete heavy atom map for ligand member {:?}",
                                member.member_id
                            ))
                        })
                })
                .collect()
        })
        .collect()
}

impl PairCandidate {
    fn rank_energy(&self) -> f64 {
        let energy = self.direct.intermolecular + self.direct.intramolecular;
        if energy == 0.0 {
            0.0
        } else {
            energy
        }
    }

    fn source_key(&self) -> (usize, usize, usize) {
        (
            self.original.chain_id,
            self.original.proposal_index,
            self.original.candidate_id,
        )
    }

    fn score_inputs_valid(&self) -> bool {
        let d = &self.direct;
        let s = &self.original.score;
        d.evaluation_mode == EvaluationMode::Direct
            && s.evaluation_mode == EvaluationMode::Grid
            && s.direction == ScoreDirection::LowerIsBetter
            && s.conformational_divisor > 0.0
            && [
                self.rank_energy(),
                d.box_penalty,
                d.constraint_penalty,
                d.search_objective,
                s.intermolecular,
                s.intramolecular,
                s.intramolecular_reference,
                s.box_penalty,
                s.constraint_penalty,
                s.search_objective,
                s.vina_effective_torsions,
                s.rotational_weight,
                s.conformational_divisor,
                s.reported_score,
                self.original.rmsd_from_best,
                self.original.max_box_violation,
            ]
            .into_iter()
            .all(f64::is_finite)
    }
}

fn validate_ledger(
    receptors: &ReceptorEnsemble,
    ligands: &LigandEnsemble,
    run: &RunProvenance,
    starts: &[StartRecord],
    candidates: &[PairCandidate],
) -> OutputResult<Vec<usize>> {
    let mut expected = BTreeSet::new();
    let first_stage = if run.adaptive.is_some() {
        Stage::Broad
    } else {
        Stage::Equal
    };
    for r in 0..receptors.members.len() {
        for l in 0..ligands.members.len() {
            expected.extend((0..run.starts_per_pair).map(|i| (r, l, first_stage, i)));
        }
    }
    if let Some(q) = run.adaptive {
        let kept = run.pairs.iter().filter(|pair| pair.kept());
        if kept.clone().count() > q.pairs
            || run.pairs.len() != receptors.members.len() * ligands.members.len()
        {
            return Err(exec_err(
                "barrier pair decisions do not match the reservation",
            ));
        }
        for pair in kept {
            expected.extend((0..q.starts).map(|i| (pair.receptor, pair.ligand, Stage::Focused, i)));
        }
    }
    if starts.is_empty() || starts.len() != expected.len() {
        return Err(exec_err(
            "ensemble start ledger does not cover the planned pairs and starts",
        ));
    }
    for start in starts {
        if !expected.remove(&(
            start.receptor_index,
            start.ligand_index,
            start.stage,
            start.id.start_index,
        )) || receptors
            .members
            .get(start.receptor_index)
            .is_none_or(|m| m.member_id != start.id.pair_id.receptor_member_id)
            || ligands
                .members
                .get(start.ligand_index)
                .is_none_or(|m| m.member_id != start.id.pair_id.ligand_member_id)
        {
            return Err(exec_err(
                "duplicate start ID or mismatched start member indices",
            ));
        }
    }
    let mut counts = vec![0; starts.len()];
    let mut candidate_ids = BTreeSet::new();
    for candidate in candidates {
        let start = starts
            .get(candidate.start_ordinal)
            .ok_or_else(|| exec_err("candidate start ordinal is out of range"))?;
        if start.receptor_index != candidate.receptor_index
            || start.ligand_index != candidate.ligand_index
            || !candidate_ids.insert((candidate.start_ordinal, candidate.source_key()))
        {
            return Err(exec_err(
                "duplicate candidate ID or mismatched candidate member indices",
            ));
        }
        counts[candidate.start_ordinal] += 1;
    }
    if run.adaptive.is_some()
        && starts.iter().zip(&counts).any(|(start, &count)| {
            count != usize::from(start.error.is_none())
                || (count == 1 && (start.direct_evaluations != 1 || start.unsupported))
        })
    {
        return Err(exec_err(
            "adaptive terminal outcome does not match candidate evidence",
        ));
    }
    Ok(counts)
}

fn number(value: f64) -> String {
    if value.is_finite() {
        value.to_string()
    } else {
        "null".into()
    }
}

fn optional_number(value: Option<usize>) -> String {
    value.map_or_else(|| "null".into(), |value| value.to_string())
}

fn optional_text(value: Option<&str>) -> String {
    value.map_or_else(|| "null".into(), json_escape)
}

fn mode_name(mode: EvaluationMode) -> &'static str {
    match mode {
        EvaluationMode::Grid => "grid",
        EvaluationMode::Direct => "direct",
    }
}

fn original_score_json(score: &ReportedScore) -> String {
    let direction = match score.direction {
        ScoreDirection::LowerIsBetter => "lower-is-better",
        ScoreDirection::HigherIsBetter => "higher-is-better",
    };
    format!(
        concat!(
            r#"{{"intermolecular":{},"intramolecular":{},"intramolecular_reference":{},"box_penalty":{},"constraint_penalty":{},"search_objective":{},"#,
            r#""vina_effective_torsions":{},"active_torsion_count":{},"reported_torsdof":{},"rotational_weight":{},"conformational_divisor":{},"#,
            r#""reported_score":{},"direction":"{}","evaluation_mode":"{}","units":"kcal/mol"}}"#
        ),
        number(score.intermolecular),
        number(score.intramolecular),
        number(score.intramolecular_reference),
        number(score.box_penalty),
        number(score.constraint_penalty),
        number(score.search_objective),
        number(score.vina_effective_torsions),
        score.active_torsion_count,
        optional_number(score.reported_torsdof),
        number(score.rotational_weight),
        number(score.conformational_divisor),
        number(score.reported_score),
        direction,
        mode_name(score.evaluation_mode)
    )
}

fn direct_score_json(energy: &EnergyBreakdown) -> String {
    format!(
        r#"{{"intermolecular":{},"intramolecular":{},"box_penalty":{},"constraint_penalty":{},"search_objective":{},"evaluation_mode":"{}","units":"kcal/mol"}}"#,
        number(energy.intermolecular),
        number(energy.intramolecular),
        number(energy.box_penalty),
        number(energy.constraint_penalty),
        number(energy.search_objective),
        mode_name(energy.evaluation_mode)
    )
}

fn geometry_json(report: &PoseGeometryReport) -> String {
    let first = report
        .violations
        .first()
        .map(|violation| format!("{violation:?}"));
    format!(
        r#"{{"valid":{},"all_finite":{},"min_pair_distance_angstrom":{},"max_bond_deviation_angstrom":{},"violation_count":{},"first_violation":{}}}"#,
        report.valid,
        report.all_finite,
        number(report.min_heavy_distance_angstrom.unwrap_or(f64::NAN)),
        number(report.max_bond_deviation_angstrom.unwrap_or(f64::NAN)),
        report.violations.len(),
        optional_text(first.as_deref())
    )
}

fn start_identity(ordinal: usize, start: &StartRecord) -> String {
    let mut fields = format!(
        r#""start_ordinal":{ordinal},"receptor_member_id":{},"ligand_member_id":{},"seed":{},"start_index":{},"stage":"{}","attempt":1"#,
        json_escape(&start.id.pair_id.receptor_member_id),
        json_escape(&start.id.pair_id.ligand_member_id),
        start.id.seed,
        start.id.start_index,
        start.stage.name()
    );
    if let Some(device) = start.cuda_device_ordinal {
        fields.push_str(&format!(r#","cuda_device_ordinal":{device}"#));
    }
    fields
}

fn terminal_start(ordinal: usize, start: &StartRecord, count: usize) -> String {
    let status = if start.stage != Stage::Equal && start.unsupported {
        "unsupported"
    } else if start.error.is_some() {
        "failed"
    } else if count == 0 {
        "no-candidates"
    } else {
        "completed"
    };
    format!(
        concat!(
            r#"{{{},"status":"{}","grid_identity":{},"search_evaluations":{},"observed_search_evaluations":{},"#,
            r#""proposals":{},"direct_evaluations":{},"candidate_count":{},"error":{}}}"#
        ),
        start_identity(ordinal, start),
        status,
        optional_text(start.grid_identity.as_deref()),
        optional_number(start.search_evaluations.total()),
        start.search_evaluations.observed(),
        optional_number(start.proposals),
        start.direct_evaluations,
        count,
        optional_text(start.error.as_deref())
    )
}

fn write_starts(out: &mut impl Write, starts: &[StartRecord], counts: &[usize]) -> io::Result<()> {
    writeln!(out, "  \"starts\": [")?;
    for (ordinal, (start, count)) in starts.iter().zip(counts).enumerate() {
        if ordinal > 0 {
            writeln!(out, ",")?;
        }
        write!(out, "    {}", terminal_start(ordinal, start, *count))?;
    }
    writeln!(out, "\n  ],")
}

struct Basin {
    center: Vec<Vec3>,
    best_by_receptor: BTreeMap<usize, usize>,
}

fn first_matching_basin(
    basins: &[Basin],
    coords: &[Vec3],
    metric: &RmsdMetric,
) -> OutputResult<usize> {
    for (index, basin) in basins.iter().enumerate() {
        if rmsd_is_below(coords, &basin.center, metric, DEFAULT_RMSD_CUTOFF_ANGSTROM)
            .map_err(exec_err)?
        {
            return Ok(index);
        }
    }
    Ok(basins.len())
}

struct CandidateOutcome {
    status: &'static str,
    checked_box_violation: f64,
    geometry: Option<String>,
    error: Option<String>,
    selection: Option<String>,
}

impl CandidateOutcome {
    fn new(status: &'static str) -> Self {
        Self {
            status,
            checked_box_violation: f64::NAN,
            geometry: None,
            error: None,
            selection: None,
        }
    }
}

struct PosePool<'a> {
    receptor_paths: &'a [MemberPaths],
    ligand_paths: &'a [MemberPaths],
    root: &'a Path,
    backend: &'a str,
    metric: &'a RmsdMetric,
    bounds: SearchBoxBounds,
    geometry_config: GeometryCheckConfig,
    basins: Vec<Basin>,
    poses_written: usize,
    pose_limit: usize,
}

impl PairCandidate {
    fn check_geometry(
        &self,
        molecule: &PreparedMolecule,
        heavy_map: &[usize],
        bounds: SearchBoxBounds,
        geometry_config: &GeometryCheckConfig,
    ) -> (CandidateOutcome, Option<Vec<Vec3>>) {
        if !self.score_inputs_valid() {
            return (CandidateOutcome::new("invalid-score"), None);
        }
        let pose = &self.original;
        if pose.coords.len() != molecule.atoms.len() {
            return (CandidateOutcome::new("invalid-coordinate-count"), None);
        }
        let reference: Vec<_> = molecule
            .atoms
            .iter()
            .map(|a| a.raw.position_angstrom)
            .collect();
        let bonds: Vec<_> = molecule
            .bonds
            .iter()
            .map(|b| (b.atom_a, b.atom_b))
            .collect();
        // The reference is the searched conformer. As in search, the separate
        // box feasibility rule considers heavy atoms.
        let mut outcome = CandidateOutcome::new("invalid-geometry");
        match validate_pose_geometry(
            None,
            &pose.coords,
            Some(&reference),
            &bonds,
            None,
            geometry_config,
        ) {
            Ok(report) => {
                outcome.geometry = Some(geometry_json(&report));
                if !report.valid {
                    return (outcome, None);
                }
            }
            Err(reason) => {
                outcome.error = Some(reason.to_string());
                return (outcome, None);
            }
        }
        let heavy: Vec<_> = heavy_map.iter().map(|&index| pose.coords[index]).collect();
        outcome.checked_box_violation = bounds.max_violation(&heavy);
        if !pose.feasible || outcome.checked_box_violation > bounds.feasibility_tolerance_angstrom {
            outcome.status = "infeasible";
            return (outcome, None);
        }
        (outcome, Some(heavy))
    }

    pub(crate) fn validate_for_barrier(
        &self,
        molecule: &PreparedMolecule,
        heavy: &[usize],
        mut bounds: SearchBoxBounds,
    ) -> OutputResult<()> {
        bounds.feasibility_tolerance_angstrom = FEASIBILITY_BOX_TOLERANCE_ANGSTROM;
        let (outcome, coords) =
            self.check_geometry(molecule, heavy, bounds, &GeometryCheckConfig::default());
        coords.map(|_| ()).ok_or_else(|| {
            let mut message = format!("adaptive candidate rejected: {}", outcome.status);
            if let Some(error) = outcome.error {
                message.push_str(": ");
                message.push_str(&error);
            }
            exec_err(message)
        })
    }
}

impl PosePool<'_> {
    fn select(
        &mut self,
        candidate: &mut PairCandidate,
        start: &StartRecord,
        member: &EnsembleMember,
        heavy_map: &[usize],
    ) -> OutputResult<CandidateOutcome> {
        let molecule = &member.molecule;
        let (mut outcome, heavy) =
            candidate.check_geometry(molecule, heavy_map, self.bounds, &self.geometry_config);
        let Some(heavy) = heavy else {
            return Ok(outcome);
        };
        let pose = &mut candidate.original;
        let basin = first_matching_basin(&self.basins, &heavy, self.metric)?;
        let existing_rank = self
            .basins
            .get(basin)
            .and_then(|b| b.best_by_receptor.get(&candidate.receptor_index));
        if let Some(rank) = existing_rank {
            outcome.status = "redundant";
            outcome.selection = Some(format!(
                r#"{{"basin_id":{},"retained_rank":{rank}}}"#,
                basin + 1
            ));
            return Ok(outcome);
        }
        if self.poses_written == self.pose_limit {
            outcome.status = "mode-cap";
            return Ok(outcome);
        }
        let rmsd_from_best = self
            .basins
            .first()
            .map(|b| compute_rmsd(&heavy, &b.center, self.metric))
            .transpose()
            .map_err(exec_err)?
            .map_or(0.0, |measurement| measurement.rmsd_angstrom);
        let rank = self.poses_written + 1;
        let representative = basin == self.basins.len();
        pose.rank = rank;
        pose.rmsd_from_best = rmsd_from_best;
        let prep = &molecule.provenance;
        let meta = OutputMetadata {
            molecule_id: prep.molecule_id.clone(),
            hydrogen_policy: prep.hydrogen_policy,
            bond_source: prep.bond_source,
            typing_policy: prep.typing_policy.clone(),
            backend: self.backend.to_owned(),
            optimizer: "opt00".into(),
            seed: start.id.seed,
        };
        let pdbqt = match format_poses_pdbqt(molecule, std::slice::from_ref(pose), &meta) {
            Ok(pdbqt) => pdbqt,
            Err(reason) => {
                outcome.status = "invalid-pdbqt";
                outcome.error = Some(reason.to_string());
                return Ok(outcome);
            }
        };
        let artifact = write_artifact(
            self.root,
            &format!("pose-{rank:06}.pdbqt"),
            pdbqt.as_bytes(),
            None,
        )?;
        let receptor_paths = &self.receptor_paths[candidate.receptor_index];
        let ligand_paths = &self.ligand_paths[candidate.ligand_index];
        outcome.status = "retained";
        outcome.selection = Some(format!(
            concat!(
                r#"{{"basin_id":{},"rank":{rank},"basin_representative":{representative},"rmsd_from_best_angstrom":{rmsd_from_best},"#,
                r#""ligand_pose":{artifact},"matched_receptor_pdbqt":{},"matched_receptor_manifest":{},"initial_ligand_manifest":{},"initial_ligand_pdbqt":{}}}"#
            ),
            basin + 1,
            json_escape(&receptor_paths.pdbqt),
            json_escape(&receptor_paths.prepared),
            json_escape(&ligand_paths.prepared),
            json_escape(&ligand_paths.pdbqt),
            rank = rank,
            representative = representative,
            rmsd_from_best = rmsd_from_best,
            artifact = artifact
        ));
        if representative {
            self.basins.push(Basin {
                center: heavy,
                best_by_receptor: BTreeMap::new(),
            });
        }
        self.basins[basin]
            .best_by_receptor
            .insert(candidate.receptor_index, rank);
        self.poses_written = rank;
        Ok(outcome)
    }
}

fn rank_order(a: &PairCandidate, b: &PairCandidate, starts: &[StartRecord]) -> std::cmp::Ordering {
    a.rank_energy()
        .total_cmp(&b.rank_energy())
        .then_with(|| starts[a.start_ordinal].id.cmp(&starts[b.start_ordinal].id))
        .then_with(|| {
            starts[a.start_ordinal]
                .stage
                .cmp(&starts[b.start_ordinal].stage)
        })
        .then_with(|| a.source_key().cmp(&b.source_key()))
}

fn energy_sorted(mut candidates: Vec<PairCandidate>, starts: &[StartRecord]) -> Vec<PairCandidate> {
    candidates.sort_unstable_by(|a, b| rank_order(a, b, starts));
    candidates
}

// Each start has already passed the final score/geometry/box checks. Use
// canonical heavy-atom order and the output metric to compare pair leaders.
pub(crate) fn broad_ranks(
    candidates: &[PairCandidate],
    starts: &[StartRecord],
    ligands: &LigandEnsemble,
    metric: &RmsdMetric,
) -> OutputResult<BTreeMap<(usize, usize), BroadRank>> {
    let maps = heavy_maps(ligands)?;
    let mut ordered: Vec<_> = candidates.iter().collect();
    ordered.sort_unstable_by(|a, b| rank_order(a, b, starts));
    let mut ranks = BTreeMap::new();
    let mut basins = Vec::new();
    for c in ordered {
        let key = (c.receptor_index, c.ligand_index);
        if ranks.contains_key(&key) {
            continue;
        }
        let heavy = maps[c.ligand_index]
            .iter()
            .map(|&i| c.original.coords[i])
            .collect::<Vec<_>>();
        let basin = first_matching_basin(&basins, &heavy, metric)?;
        if basin == basins.len() {
            basins.push(Basin {
                center: heavy,
                best_by_receptor: BTreeMap::new(),
            });
        }
        ranks.insert(
            key,
            BroadRank {
                energy: c.rank_energy(),
                basin: basin + 1,
                ordinal: c.start_ordinal,
            },
        );
    }
    Ok(ranks)
}

fn request_identity(
    receptors: &ReceptorEnsemble,
    ligands: &LigandEnsemble,
    run: &RunProvenance,
    metric: &RmsdMetric,
) -> (String, String) {
    let execution = if run.resident_mc {
        r#","search_execution":"resident-mc","rng_policy":"pcg32-device-splitmix-v1""#
    } else {
        ""
    };
    let allocation = match run.adaptive {
        None => format!(r#""starts_per_pair":{}"#, run.starts_per_pair),
        Some(q) => format!(
            r#""ensemble_policy":"adaptive","stage1_starts":{},"stage2_starts":{},"stage2_pairs":{},"exploratory_pairs":{}"#,
            run.starts_per_pair, q.starts, q.pairs, q.exploratory
        ),
    };
    let config = format!(
        concat!(
            r#"{{"backend":{},"seed":{},"spacing_angstrom":{},"mc_steps":{},"local_evals":{},{},"#,
            r#""max_proposals":{},"max_evaluations":{},"reserved_proposals":{},"reserved_evaluations":{},"num_modes":{},"optimizer":"opt00","strategy":"mc"{}}}"#
        ),
        json_escape(&run.backend),
        run.seed,
        run.spacing,
        run.mc_steps,
        run.local_evals,
        allocation,
        run.max_proposals,
        run.max_evaluations,
        run.reserved_proposals,
        run.reserved_evaluations,
        run.num_modes,
        execution
    );
    let mut request = format!(
        "{SCHEMA}|{}|{}|{}|{config}",
        receptors.manifest_sha256,
        ligands.manifest_sha256,
        metric.metric_name()
    );
    for member in receptors.members.iter().chain(&ligands.members) {
        request.push('|');
        request.push_str(&member.manifest_sha256);
        request.push_str(&member.pdbqt_sha256);
    }
    let request_id = sha256_hex(request.as_bytes());
    (config, request_id)
}

fn pair_json(pair: &PairDecision) -> String {
    format!(
        r#"{{"receptor_member_id":{},"ligand_member_id":{},"stage1_best_rank_energy":{},"stage1_best_start_ordinal":{},"stage1_basin":{},"decision":"{}","status":{}}}"#,
        json_escape(&pair.id.receptor_member_id),
        json_escape(&pair.id.ligand_member_id),
        number(pair.rank.map_or(f64::NAN, |r| r.energy)),
        optional_number(pair.rank.map(|r| r.ordinal)),
        optional_number(pair.rank.map(|r| r.basin)),
        pair.decision.name(),
        optional_text(pair.status)
    )
}

pub(crate) struct WorkLedger {
    root: PathBuf,
    file: std::sync::Mutex<Option<File>>,
    #[cfg(test)]
    interrupt_after_focused_dispatch: bool,
}

fn parent_dir(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

fn sync_directory(path: &Path) -> OutputResult<()> {
    #[cfg(unix)]
    File::open(path)
        .and_then(|directory| directory.sync_all())
        .map_err(|e| output_error(path, e))?;
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

impl WorkLedger {
    pub(crate) fn reserve(root: &Path) -> OutputResult<Self> {
        let mut directory = DirBuilder::new();
        directory.recursive(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            directory.mode(0o700);
        }
        // `create` reserves the destination even if another process passed preflight.
        // The parent hierarchy, if absent, is shared with other output directories.
        let io = |error| output_error(root, error);
        let parent = parent_dir(root);
        let missing: Vec<_> = parent
            .ancestors()
            .take_while(|p| !p.as_os_str().is_empty() && !p.is_dir())
            .collect();
        fs::create_dir_all(parent).map_err(io)?;
        directory.create(root).map_err(io)?;
        sync_directory(parent)?;
        for created in missing {
            sync_directory(parent_dir(created))?;
        }
        let path = root.join(WORK_LEDGER);
        let file = OpenOptions::new()
            .create_new(true)
            .append(true)
            .open(&path)
            .map_err(|e| output_error(&path, e))?;
        sync_directory(root)?;
        Ok(Self {
            root: root.to_owned(),
            file: std::sync::Mutex::new(Some(file)),
            #[cfg(test)]
            interrupt_after_focused_dispatch: false,
        })
    }

    // Only newline-terminated records are committed replay evidence. No
    // subsequent dispatch is allowed until the preceding write is synced.
    fn append(&self, mut row: String) -> OutputResult<()> {
        row.push('\n');
        // A partial write or failed sync invalidates the journal for every
        // worker. Subsequent dispatches must stop before spending more work.
        let mut state = self
            .file
            .lock()
            .map_err(|_| exec_err("ensemble ledger lock poisoned"))?;
        let file = state
            .as_mut()
            .ok_or_else(|| exec_err("ensemble ledger previously failed"))?;
        if let Err(error) = file
            .write_all(row.as_bytes())
            .and_then(|()| file.sync_all())
        {
            *state = None;
            return Err(output_error(&self.root.join(WORK_LEDGER), error));
        }
        Ok(())
    }

    fn planned_rows(starts: &[StartRecord], first: usize) -> String {
        starts
            .iter()
            .enumerate()
            .map(|(i, start)| format!("{{{}}}", start_identity(first + i, start)))
            .collect::<Vec<_>>()
            .join(",")
    }

    pub(crate) fn barrier(
        &self,
        pairs: &[PairDecision],
        first: usize,
        starts: &[StartRecord],
    ) -> OutputResult<()> {
        self.append(format!(
            r#"{{"event":"barrier","pairs":[{}],"starts":[{}]}}"#,
            pairs.iter().map(pair_json).collect::<Vec<_>>().join(","),
            Self::planned_rows(starts, first)
        ))
    }

    pub(crate) fn pair_terminal(&self, pair: &PairDecision) -> OutputResult<()> {
        self.append(format!(
            r#"{{"event":"pair-terminal","pair":{}}}"#,
            pair_json(pair)
        ))
    }

    pub(crate) fn plan(
        &self,
        receptors: &ReceptorEnsemble,
        ligands: &LigandEnsemble,
        run: &RunProvenance,
        starts: &[StartRecord],
        metric: &RmsdMetric,
    ) -> OutputResult<()> {
        let (config, request_id) = request_identity(receptors, ligands, run, metric);
        let rows = Self::planned_rows(starts, 0);
        let total = starts.len() + run.adaptive.map_or(0, |q| q.pairs * q.starts);
        self.append(format!(r#"{{"schema":"fd-dock-ensemble-work-v1","event":"reservation","request_id":"{request_id}","config":{config},"per_start_reserved_proposals":{},"per_start_reserved_evaluations":{},"starts":[{}]}}"#,
            run.reserved_proposals / total as u64, run.reserved_evaluations / total as u64, rows))
    }

    pub(crate) fn dispatch(&self, ordinal: usize, start: &StartRecord) -> OutputResult<()> {
        self.append(format!(r#"{{"event":"dispatch",{},"grid_identity":{},"outcome":"unknown","search_evaluations":null,"proposals":null,"direct_evaluations":null}}"#,
            start_identity(ordinal, start), optional_text(start.grid_identity.as_deref())))?;
        #[cfg(test)]
        if self.interrupt_after_focused_dispatch && start.stage == Stage::Focused {
            return Err(exec_err("interrupted after durable focused dispatch"));
        }
        Ok(())
    }

    pub(crate) fn terminal(
        &self,
        ordinal: usize,
        start: &StartRecord,
        count: usize,
    ) -> OutputResult<()> {
        self.append(format!(
            r#"{{"event":"terminal","start":{}}}"#,
            terminal_start(ordinal, start, count)
        ))
    }
}

pub(crate) fn publish(
    ledger: &WorkLedger,
    receptors: &ReceptorEnsemble,
    ligands: &LigandEnsemble,
    run: &RunProvenance,
    starts: &[StartRecord],
    candidates: Vec<PairCandidate>,
    metric: &RmsdMetric,
) -> OutputResult<usize> {
    let root = &ledger.root;
    if !metric.is_exact() {
        return Err(exec_err(
            "ensemble clustering requires an exact RMSD metric",
        ));
    }
    if receptors.frame != ligands.frame || receptors.search_box != ligands.search_box {
        return Err(exec_err("ensemble frame or search box mismatch"));
    }
    if !run.spacing.is_finite() || run.spacing <= 0.0 {
        return Err(exec_err(
            "ensemble grid spacing must be finite and positive",
        ));
    }
    if run.num_modes == 0 {
        return Err(exec_err("ensemble pose limit must be positive"));
    }
    let search_box = receptors.search_box;
    search_box.validate().map_err(exec_err)?;
    let mut bounds = SearchBoxBounds::new(search_box.center, search_box.size).map_err(exec_err)?;
    bounds.feasibility_tolerance_angstrom = FEASIBILITY_BOX_TOLERANCE_ANGSTROM;
    let counts = validate_ledger(receptors, ligands, run, starts, &candidates)?;
    let heavy_maps = heavy_maps(ligands)?;
    if let RmsdMetric::SymmetryAware(group) = metric {
        if group.atom_count != heavy_maps[0].len() || group.permutations.is_empty() {
            return Err(exec_err(
                "ensemble symmetry metric does not match the ligand reference heavy order",
            ));
        }
    }
    let geometry_config = GeometryCheckConfig::default();
    let io = |error| output_error(root, error);
    let (manifest, file) = StagedFile::create(root, ".manifest.tmp")?;
    let mut out = BufWriter::new(file);
    let (config, request_id) = request_identity(receptors, ligands, run, metric);
    writeln!(out, "{{\n  \"schema\": \"{SCHEMA}\",\n  \"request_id\": \"{request_id}\",\n  \"work_ledger\": \"{WORK_LEDGER}\",\n  \"config\": {config},").map_err(io)?;
    writeln!(out, concat!(r#"  "frame":{},"search_box":{{"center_angstrom":[{},{},{}],"size_angstrom":[{},{},{}],"penalty_stiffness":{}}},"#,
        "\n", r#"  "rank_policy":{{"scoring_profile":"vina","stage":"{}","quantity":"direct_intermolecular_plus_intramolecular","units":"kcal/mol","direction":"lower-is-better","intra_reference":"none","includes_search_penalties":false,"includes_receptor_conformational_energy":false,"caveat":"Empirical receptor-ligand interaction plus ligand strain (raw intramolecular energy) under the Vina profile. Estimating binding free energy requires additional terms, including the omitted receptor conformational energy."}},"#,
        "\n", r#"  "clustering":{{"metric":{},"exact":true,"frame":"receptor","cutoff_angstrom":{},"assignment":"first-basin-strictly-below-cutoff","retention":"best-per-receptor-per-basin"}},"#,
        "\n", r#"  "validation":{{"bond_length_tolerance_angstrom":{},"min_interatomic_distance_angstrom":{},"heavy_box_tolerance_angstrom":{}}},"#),
        json_escape(&receptors.frame), search_box.center.x, search_box.center.y, search_box.center.z,
        search_box.size.x, search_box.size.y, search_box.size.z, search_box.penalty_stiffness, RANK_STAGE,
        json_escape(metric.metric_name()), DEFAULT_RMSD_CUTOFF_ANGSTROM, geometry_config.bond_length_tolerance,
        number(geometry_config.min_interatomic_distance.unwrap_or(f64::NAN)), bounds.feasibility_tolerance_angstrom).map_err(io)?;
    let receptor_paths = write_members(
        &mut out,
        root,
        "receptor",
        &receptors.state_id,
        &receptors.reference_member_id,
        (&receptors.manifest_bytes, &receptors.manifest_sha256),
        &receptors.members,
    )?;
    let ligand_paths = write_members(
        &mut out,
        root,
        "ligand",
        &ligands.state_id,
        &ligands.reference_member_id,
        (&ligands.manifest_bytes, &ligands.manifest_sha256),
        &ligands.members,
    )?;
    if run.adaptive.is_some() {
        let rows = run.pairs.iter().map(pair_json).collect::<Vec<_>>();
        writeln!(out, r#"  "pairs":[{}],"#, rows.join(",")).map_err(io)?;
    }
    write_starts(&mut out, starts, &counts).map_err(io)?;

    let mut pool = PosePool {
        receptor_paths: &receptor_paths,
        ligand_paths: &ligand_paths,
        root,
        backend: &run.backend,
        metric,
        bounds,
        geometry_config,
        basins: Vec::new(),
        poses_written: 0,
        pose_limit: run.num_modes,
    };
    let mut rejected = 0;
    writeln!(out, "  \"candidates\": [").map_err(io)?;
    for (row, mut candidate) in energy_sorted(candidates, starts).into_iter().enumerate() {
        let start = &starts[candidate.start_ordinal];
        let member = &ligands.members[candidate.ligand_index];
        let original_rank = candidate.original.rank;
        let original_rmsd = candidate.original.rmsd_from_best;
        let CandidateOutcome {
            status,
            geometry,
            checked_box_violation,
            error,
            selection,
        } = pool.select(
            &mut candidate,
            start,
            member,
            &heavy_maps[start.ligand_index],
        )?;
        rejected += usize::from(!matches!(status, "retained" | "redundant" | "mode-cap"));
        if row > 0 {
            writeln!(out, ",").map_err(io)?;
        }
        write!(out, concat!(
            r#"    {{"start_ordinal":{},"receptor_member_id":{},"ligand_member_id":{},"seed":{},"start_index":{},"#,
            r#""source_stage":"{}","rank_stage":"{}","source_candidate_id":{},"source_chain_id":{},"source_proposal_index":{},"source_rank":{original_rank},"#,
            r#""source_rmsd_from_best_angstrom":{},"source_feasible":{},"source_max_box_violation_angstrom":{},"checked_heavy_box_violation_angstrom":{},"#,
            r#""original_report":{},"direct":{},"rank_energy":{},"geometry":{},"status":"{status}","error":{},"selection":{}}}"#),
            candidate.start_ordinal, json_escape(&start.id.pair_id.receptor_member_id), json_escape(&start.id.pair_id.ligand_member_id),
            start.id.seed, start.id.start_index, start.stage.name(), RANK_STAGE, candidate.original.candidate_id, candidate.original.chain_id,
            candidate.original.proposal_index, number(original_rmsd), candidate.original.feasible, number(candidate.original.max_box_violation),
            number(checked_box_violation), original_score_json(&candidate.original.score), direct_score_json(&candidate.direct),
            number(candidate.rank_energy()), geometry.as_deref().unwrap_or("null"), optional_text(error.as_deref()), selection.as_deref().unwrap_or("null"),
            original_rank = original_rank, status = status).map_err(io)?;
    }

    let poses_written = pool.poses_written;
    let unsuccessful = starts.iter().filter(|start| start.error.is_some()).count();
    let unsupported_starts = starts
        .iter()
        .filter(|s| s.stage != Stage::Equal && s.unsupported)
        .count();
    let failed_starts = unsuccessful - unsupported_starts;
    let adaptive_summary = if run.adaptive.is_some() {
        format!(r#""unsupported_starts":{unsupported_starts},"#)
    } else {
        String::new()
    };
    let no_candidate_starts = starts
        .iter()
        .zip(&counts)
        .filter(|(start, count)| start.error.is_none() && **count == 0)
        .count();
    let status = if poses_written == 0 {
        "failed"
    } else if unsuccessful + no_candidate_starts + rejected > 0 {
        "partial"
    } else {
        "complete"
    };
    let actual = |known: u128, unknown: usize| {
        format!(r#"{{"known_subtotal":{known},"unknown_starts":{unknown}}}"#)
    };
    let evaluations = actual(
        starts
            .iter()
            .map(|s| s.search_evaluations.observed() as u128)
            .sum(),
        starts
            .iter()
            .filter(|s| s.search_evaluations.total().is_none())
            .count(),
    );
    let proposals = actual(
        starts
            .iter()
            .filter_map(|s| s.proposals)
            .map(|n| n as u128)
            .sum(),
        starts.iter().filter(|s| s.proposals.is_none()).count(),
    );
    let direct_evaluations: u128 = starts.iter().map(|s| s.direct_evaluations as u128).sum();
    writeln!(out, concat!("\n  ],\n",
        r#"  "actual_effort":{{"search_evaluations":{},"proposals":{},"direct_evaluations":{direct_evaluations}}},"#, "\n",
        r#"  "summary":{{"status":"{status}","starts":{},{adaptive_summary}"failed_starts":{failed_starts},"no_candidate_starts":{no_candidate_starts},"rejected_candidates":{rejected},"basins":{},"poses_written":{poses_written}}}"#, "\n}}"),
        evaluations, proposals, starts.len(), pool.basins.len(),
        direct_evaluations = direct_evaluations, status = status, failed_starts = failed_starts, adaptive_summary = adaptive_summary,
        no_candidate_starts = no_candidate_starts, rejected = rejected, poses_written = poses_written).map_err(io)?;
    out.flush()
        .and_then(|()| out.get_ref().sync_all())
        .map_err(io)?;
    manifest.publish(&root.join("manifest.json"))?;
    if rejected > 0 {
        return Err(exec_err(format!(
            "ensemble docking wrote {poses_written} poses and rejected {rejected} candidates; see {}",
            root.join("manifest.json").display()
        )));
    }
    Ok(poses_written)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json_min::{Parser, Value};
    use fd_chem::ensemble::{load_ligand_ensemble, load_receptor_ensemble, PairId};
    use fd_optim::rmsd::AutomorphismGroup;
    use fd_scoring::{report_score, ReportingMode, TorsionAccounting, VINA_ROTATIONAL_WEIGHT};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TestInputs {
        root: PathBuf,
        receptors: ReceptorEnsemble,
        ligands: LigandEnsemble,
        run: RunProvenance,
        metric: RmsdMetric,
    }

    impl TestInputs {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let root = loop {
                let candidate = std::env::temp_dir().join(format!(
                    "fd-ensemble-output-{}-{}",
                    std::process::id(),
                    NEXT.fetch_add(1, Ordering::Relaxed),
                ));
                match fs::create_dir(&candidate) {
                    Ok(()) => break candidate,
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                    Err(error) => panic!("cannot create test directory: {error}"),
                }
            };
            let receptor = include_str!("../../../fixtures/mini_receptor.pdbqt");
            let receptor_manifest = include_str!("../../../fixtures/mini_receptor.fdmol");
            let ligand = include_str!("../../../fixtures/rigid_ligand.pdbqt");
            let ligand_manifest = include_str!("../../../fixtures/rigid_ligand.fdmol");
            let receptor_variant = receptor
                .replace("   3.400  -0.780   1.220", "   1.535  -0.136   2.416")
                .replace("   3.720  -1.250   2.000", "   1.857  -0.630   3.181")
                .replace('\n', "\r\n");
            let atom_lines: Vec<_> = ligand
                .lines()
                .filter(|line| line.starts_with("ATOM"))
                .collect();
            let reversed_ligand = format!(
                "ROOT\n{}\nENDROOT\nTORSDOF 0\n",
                atom_lines
                    .iter()
                    .rev()
                    .copied()
                    .collect::<Vec<_>>()
                    .join("\n")
            );
            let header = "fdensemble-v1\nstate_id=test-state\nframe=test-frame\ncenter=0,0,0\nsize=30,30,30\n";
            let mut receptors =
                format!("{header}role=receptor\nreference=r-a\nmobile atom107\nmobile atom108\n");
            let mut ligands = format!("{header}role=ligand\nreference=l-z\n");
            for (id, pdbqt, manifest, fixture_name) in [
                ("r-a", receptor, receptor_manifest, "mini_receptor"),
                (
                    "r-b",
                    receptor_variant.as_str(),
                    receptor_manifest,
                    "mini_receptor",
                ),
                (
                    "l-a",
                    reversed_ligand.as_str(),
                    ligand_manifest,
                    "rigid_ligand",
                ),
                ("l-z", ligand, ligand_manifest, "rigid_ligand"),
            ] {
                let ensemble = if id.starts_with('r') {
                    &mut receptors
                } else {
                    &mut ligands
                };
                let old_digest = manifest
                    .lines()
                    .find_map(|line| line.strip_prefix("input_sha256 "))
                    .unwrap();
                let manifest = manifest
                    .replace(
                        &format!("pdbqt {fixture_name}.pdbqt"),
                        &format!("pdbqt {id}/nested/atom.pdbqt"),
                    )
                    .replace(old_digest, &sha256_hex(pdbqt.as_bytes()));
                fs::write(root.join(format!("{id}.fdmol")), manifest).unwrap();
                fs::create_dir_all(root.join(format!("{id}/nested"))).unwrap();
                fs::write(
                    root.join(format!("{id}/nested/atom.pdbqt")),
                    pdbqt.as_bytes(),
                )
                .unwrap();
                ensemble.push_str(&format!("member {id} {id}.fdmol synthetic\n"));
                for line in pdbqt
                    .lines()
                    .filter(|line| line.starts_with("ATOM") || line.starts_with("HETATM"))
                {
                    let serial = line[6..11].trim();
                    ensemble.push_str(&format!("atom {id} atom{serial} {serial}\n"));
                }
            }
            fs::write(root.join("r.fdensemble"), receptors).unwrap();
            fs::write(root.join("l.fdensemble"), ligands).unwrap();
            let receptors = load_receptor_ensemble(&root.join("r.fdensemble")).unwrap();
            let ligands = load_ligand_ensemble(&root.join("l.fdensemble")).unwrap();
            let metric = RmsdMetric::SymmetryAware(
                AutomorphismGroup::identity(heavy_atom_indices(&ligands.members[1].molecule).len())
                    .unwrap(),
            );
            let run = RunProvenance {
                resident_mc: false,
                adaptive: None,
                pairs: Vec::new(),
                backend: "cpu-f64".into(),
                seed: 42,
                spacing: 0.375,
                mc_steps: 4,
                local_evals: 16,
                starts_per_pair: 1,
                max_proposals: 20,
                max_evaluations: 400,
                reserved_proposals: 16,
                reserved_evaluations: 320,
                num_modes: 16,
            };
            Self {
                root,
                receptors,
                ligands,
                run,
                metric,
            }
        }

        fn cli(&self, out: &Path) -> Vec<String> {
            [
                "--receptor-ensemble",
                self.root.join("r.fdensemble").to_str().unwrap(),
                "--ligand-ensemble",
                self.root.join("l.fdensemble").to_str().unwrap(),
                "--out-dir",
                out.to_str().unwrap(),
                "--mc-steps",
                "4",
                "--local-evals",
                "16",
                "--ensemble-max-proposals",
                "16",
                "--ensemble-max-evaluations",
                "324",
                "--spacing",
                "2",
                "--cpu-threads",
                "1",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect()
        }

        fn starts(&self) -> Vec<StartRecord> {
            (0..4)
                .map(|ordinal| {
                    let receptor_index = ordinal / 2;
                    let ligand_index = ordinal % 2;
                    StartRecord {
                        cuda_device_ordinal: None,
                        stage: Stage::Equal,
                        unsupported: false,
                        id: LogicalStartId {
                            pair_id: PairId {
                                receptor_member_id: self.receptors.members[receptor_index]
                                    .member_id
                                    .clone(),
                                ligand_member_id: self.ligands.members[ligand_index]
                                    .member_id
                                    .clone(),
                            },
                            seed: 100 + ordinal as u64,
                            start_index: 0,
                        },
                        receptor_index,
                        ligand_index,
                        grid_identity: Some(format!("grid-{receptor_index}")),
                        search_evaluations: SearchEvaluations::Known(13),
                        proposals: Some(4),
                        direct_evaluations: 1,
                        error: None,
                    }
                })
                .collect()
        }

        fn candidate(
            &self,
            ordinal: usize,
            id: usize,
            original_intra_ref: f64,
            rank_energy: f64,
        ) -> PairCandidate {
            let receptor_index = ordinal / 2;
            let ligand_index = ordinal % 2;
            let coords = self.ligands.members[ligand_index]
                .molecule
                .atoms
                .iter()
                .map(|a| a.raw.position_angstrom)
                .collect();
            let direct = EnergyBreakdown {
                intermolecular: rank_energy + 1.0,
                intramolecular: -1.0,
                box_penalty: 0.0,
                constraint_penalty: 7.0,
                search_objective: rank_energy + 7.0,
                evaluation_mode: EvaluationMode::Direct,
            };
            let grid = EnergyBreakdown {
                intermolecular: -8.0,
                intramolecular: -2.0,
                box_penalty: 0.0,
                constraint_penalty: 0.0,
                search_objective: -10.0,
                evaluation_mode: EvaluationMode::Grid,
            };
            let score = report_score(
                &grid,
                ReportingMode::Docking {
                    best_pose_intra_energy: original_intra_ref,
                },
                TorsionAccounting {
                    vina_effective_torsions: 2.0,
                    active_torsion_count: 0,
                    reported_torsdof: Some(0),
                },
                VINA_ROTATIONAL_WEIGHT,
            )
            .unwrap();
            PairCandidate {
                start_ordinal: ordinal,
                receptor_index,
                ligand_index,
                direct,
                original: PoseOutputRecord {
                    rank: 1,
                    candidate_id: id,
                    chain_id: 0,
                    proposal_index: 1,
                    coords,
                    score,
                    rmsd_from_best: 0.0,
                    max_box_violation: 0.0,
                    feasible: true,
                },
            }
        }

        fn publish(
            &self,
            path: &Path,
            starts: &[StartRecord],
            candidates: Vec<PairCandidate>,
        ) -> OutputResult<usize> {
            publish(
                &WorkLedger::reserve(path)?,
                &self.receptors,
                &self.ligands,
                &self.run,
                starts,
                candidates,
                &self.metric,
            )
        }
    }

    impl Drop for TestInputs {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn manifest(path: &Path) -> Value {
        Parser::new(&fs::read_to_string(path.join("manifest.json")).unwrap())
            .parse_document()
            .unwrap()
    }

    fn field<'a>(value: &'a Value, key: &str) -> &'a Value {
        let Value::Object(fields) = value else {
            panic!("expected object for {key}")
        };
        fields
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
            .unwrap_or_else(|| panic!("missing {key}"))
    }

    fn array(value: &Value) -> &[Value] {
        let Value::Array(array) = value else {
            panic!("expected array")
        };
        array
    }

    fn text(value: &Value) -> &str {
        let Value::String(value) = value else {
            panic!("expected string")
        };
        value
    }

    fn numeric(value: &Value) -> f64 {
        let Value::Number(value) = value else {
            panic!("expected number")
        };
        *value
    }

    fn artifact(root: &Path, entry: &Value, expected: &[u8]) {
        let path = text(field(entry, "path"));
        assert!(Path::new(path).is_relative());
        let bytes = fs::read(root.join(path)).unwrap();
        assert_eq!(bytes, expected);
        assert_eq!(text(field(entry, "sha256")), sha256_hex(&bytes));
        assert_eq!(numeric(field(entry, "bytes")) as usize, bytes.len());
    }

    #[test]
    fn raw_direct_rank_uses_intramolecular_energy_and_ignores_reports_and_penalties() {
        let inputs = TestInputs::new();
        let root = inputs.root.join("rank");
        let worse = inputs.candidate(0, 1, -1.0, -5.0);
        let mut better = inputs.candidate(2, 2, -7.0, -7.0);
        better.direct.intermolecular = -3.0; // Less favorable inter than candidate 1.
        better.direct.intramolecular = -4.0;
        better.direct.constraint_penalty = 100.0;
        better.direct.search_objective = 93.0;
        assert!(worse.original.score.reported_score < better.original.score.reported_score);
        assert_eq!(
            inputs
                .publish(&root, &inputs.starts(), vec![worse, better])
                .unwrap(),
            2
        );
        let json = manifest(&root);
        let rank = field(&json, "rank_policy");
        assert!(fs::read_to_string(root.join("manifest.json"))
            .unwrap()
            .contains(r#""includes_receptor_conformational_energy":false"#));
        assert!(text(field(rank, "caveat")).contains("ligand strain"));
        let candidates = array(field(&json, "candidates"));
        let best = &candidates[0];
        assert_eq!(numeric(field(best, "source_candidate_id")), 2.0);
        assert_eq!(numeric(field(best, "rank_energy")), -7.0);
        assert_eq!(
            numeric(field(field(best, "direct"), "constraint_penalty")),
            100.0
        );
        assert_eq!(
            numeric(field(
                field(best, "original_report"),
                "intramolecular_reference"
            )),
            -7.0
        );
        assert_eq!(
            numeric(field(
                field(best, "original_report"),
                "conformational_divisor"
            )),
            1.0 + 2.0 * VINA_ROTATIONAL_WEIGHT
        );
        assert_eq!(numeric(field(field(best, "selection"), "rank")), 1.0);
    }

    #[test]
    fn pose_limit_preserves_candidate_ledger_and_publishes_only_ranked_winners() {
        let mut inputs = TestInputs::new();
        inputs.run.num_modes = 1;
        let root = inputs.root.join("limited");
        let mut starts = inputs.starts();
        for (ordinal, start) in starts.iter_mut().enumerate() {
            if ordinal % 2 == 1 {
                start.error = Some("no feasible candidate".into());
                start.direct_evaluations = 0;
            }
        }
        let candidates = vec![
            inputs.candidate(0, 1, -3.0, -3.0),
            inputs.candidate(2, 2, -7.0, -7.0),
        ];
        assert_eq!(inputs.publish(&root, &starts, candidates).unwrap(), 1);
        let result = manifest(&root);
        let rows = array(field(&result, "candidates"));
        assert_eq!(text(field(&rows[0], "status")), "retained");
        assert_eq!(text(field(&rows[1], "status")), "mode-cap");
        assert_eq!(
            numeric(field(field(&result, "summary"), "rejected_candidates")),
            0.0
        );
        assert!(root.join("pose-000001.pdbqt").exists());
        assert!(!root.join("pose-000002.pdbqt").exists());
    }

    #[test]
    fn ties_and_reordered_members_keep_one_candidate_per_receptor_in_the_same_basin() {
        let inputs = TestInputs::new();
        let make_candidates = || {
            let mut equal = inputs.candidate(1, 1, 0.0, 0.0);
            equal.direct.intermolecular = -0.0;
            equal.direct.intramolecular = -0.0;
            vec![
                inputs.candidate(3, 1, 0.0, 0.0),
                equal,
                inputs.candidate(0, 9, 0.0, 0.0),
                inputs.candidate(0, 2, 0.0, 0.0),
            ]
        };
        let a = inputs.root.join("first");
        let b = inputs.root.join("second");
        assert_eq!(
            inputs
                .publish(&a, &inputs.starts(), make_candidates())
                .unwrap(),
            2
        );
        let mut reverse = make_candidates();
        reverse.reverse();
        assert_eq!(inputs.publish(&b, &inputs.starts(), reverse).unwrap(), 2);
        assert_eq!(
            fs::read(a.join("manifest.json")).unwrap(),
            fs::read(b.join("manifest.json")).unwrap()
        );
        let json = manifest(&a);
        let candidates = array(field(&json, "candidates"));
        assert_eq!(numeric(field(&candidates[0], "source_candidate_id")), 2.0);
        assert_eq!(text(field(&candidates[1], "status")), "redundant");
        assert_eq!(text(field(&candidates[2], "status")), "redundant");
        assert_eq!(text(field(&candidates[3], "receptor_member_id")), "r-b");
        assert_eq!(
            numeric(field(field(&candidates[3], "selection"), "basin_id")),
            1.0
        );
        assert_eq!(
            numeric(field(
                field(&candidates[3], "selection"),
                "rmsd_from_best_angstrom"
            )),
            0.0
        );
        assert_eq!(numeric(field(field(&json, "summary"), "basins")), 1.0);
    }

    #[test]
    fn symmetry_check_uses_receptor_frame_and_strict_cutoff() {
        let position = |x| Vec3::new(x, 0.0, 0.0);
        let basins = [Basin {
            center: vec![position(-3.0), position(3.0)],
            best_by_receptor: BTreeMap::new(),
        }];
        let metric = RmsdMetric::SymmetryAware(AutomorphismGroup {
            atom_count: 2,
            permutations: vec![vec![0, 1], vec![1, 0]],
            exact: true,
        });
        assert_eq!(
            first_matching_basin(&basins, &[position(3.0), position(-3.0)], &metric).unwrap(),
            0
        );
        assert_eq!(
            first_matching_basin(&basins, &[position(5.0), position(-1.0)], &metric).unwrap(),
            1
        );
    }

    #[test]
    fn writes_matching_receptor_and_manifest_snapshots_without_clobber() {
        let inputs = TestInputs::new();
        let mismatched = inputs.root.join("mismatched");
        let mut candidate = inputs.candidate(0, 1, 0.0, -5.0);
        candidate.receptor_index = 1;
        assert!(inputs
            .publish(&mismatched, &inputs.starts(), vec![candidate])
            .unwrap_err()
            .1
            .contains("mismatched candidate member"));
        assert!(!mismatched.join("manifest.json").exists());
        let root = inputs.root.join("poses");
        let candidates = || {
            vec![
                inputs.candidate(0, 1, 0.0, -5.0),
                inputs.candidate(2, 2, 0.0, -7.0),
            ]
        };
        assert_eq!(
            inputs
                .publish(&root, &inputs.starts(), candidates())
                .unwrap(),
            2
        );
        let json = manifest(&root);
        let receptors = field(&json, "receptor_ensemble");
        let ligands = field(&json, "ligand_ensemble");
        artifact(
            &root,
            field(receptors, "input"),
            &inputs.receptors.manifest_bytes,
        );
        artifact(
            &root,
            field(ligands, "input"),
            &inputs.ligands.manifest_bytes,
        );
        let best = &array(field(&json, "candidates"))[0];
        let selection = field(best, "selection");
        let member = &array(field(receptors, "members"))[1];
        let snapshot = &inputs.receptors.members[1];
        assert_ne!(
            snapshot.pdbqt_bytes,
            inputs.receptors.members[0].pdbqt_bytes
        );
        for (path_key, artifact_key, bytes) in [
            ("matched_receptor_pdbqt", "pdbqt", &snapshot.pdbqt_bytes),
            (
                "matched_receptor_manifest",
                "prepared_manifest",
                &snapshot.manifest_bytes,
            ),
        ] {
            let entry = field(member, artifact_key);
            assert_eq!(text(field(selection, path_key)), text(field(entry, "path")));
            artifact(&root, entry, bytes);
        }
        for (key, expected) in [
            ("matched_receptor_manifest", &snapshot.molecule),
            (
                "initial_ligand_manifest",
                &inputs.ligands.members[0].molecule,
            ),
        ] {
            let restored =
                fd_chem::load_prepared_molecule(&root.join(text(field(selection, key)))).unwrap();
            assert_eq!(&restored, expected);
        }
        let pose = fs::read(root.join("pose-000001.pdbqt")).unwrap();
        assert!(std::str::from_utf8(&pose)
            .unwrap()
            .starts_with("MODEL    1\nREMARK VINA RESULT:"));
        artifact(&root, field(selection, "ligand_pose"), &pose);
        let published = fs::read(root.join("manifest.json")).unwrap();
        assert_eq!(
            inputs
                .publish(&root, &inputs.starts(), candidates())
                .unwrap_err()
                .0,
            2
        );
        assert_eq!(fs::read(root.join("manifest.json")).unwrap(), published);
        assert_eq!(fs::read(root.join("pose-000001.pdbqt")).unwrap(), pose);
        assert!(!root.join(".manifest.tmp").exists());
        assert!(!root.join(".artifact.tmp").exists());
        assert_eq!(check_destination(&inputs.root).unwrap_err().0, 2);
    }

    #[test]
    fn output_accepts_heavy_atom_within_search_box_tolerance() {
        let inputs = TestInputs::new();
        let root = inputs.root.join("near-boundary");
        let mut pose = inputs.candidate(0, 1, 0.0, -1.0);
        let max_x = pose
            .original
            .coords
            .iter()
            .map(|point| point.x)
            .fold(f64::NEG_INFINITY, f64::max);
        let shift = 15.0005 - max_x;
        for point in &mut pose.original.coords {
            point.x += shift;
        }
        pose.original.max_box_violation = 0.0005;
        assert_eq!(
            inputs.publish(&root, &inputs.starts(), vec![pose]).unwrap(),
            1
        );
        let json = manifest(&root);
        let row = &array(field(&json, "candidates"))[0];
        assert_eq!(text(field(row, "status")), "retained");
        assert!(
            (numeric(field(row, "checked_heavy_box_violation_angstrom")) - 0.0005).abs() < 1e-10
        );
    }

    #[test]
    fn records_invalid_poses_and_partial_starts_with_actual_and_unknown_work() {
        let inputs = TestInputs::new();
        let root = inputs.root.join("partial");
        let mut starts = inputs.starts();
        starts[3].error = Some("grid failed: \"device lost\"\nretry unavailable".into());
        starts[3].search_evaluations = SearchEvaluations::AtLeast(7);
        starts[3].proposals = None;
        starts[3].direct_evaluations = 0;
        let mut invalid = inputs.candidate(1, 1, 0.0, -90.0);
        invalid.original.coords[0].x += 1.0;
        let mut infeasible = inputs.candidate(2, 1, 0.0, -100.0);
        for coords in &mut infeasible.original.coords {
            coords.x += 20.0;
        }
        infeasible.original.feasible = false;
        let candidates = vec![inputs.candidate(0, 1, 0.0, -1.0), invalid, infeasible];
        assert_eq!(inputs.publish(&root, &starts, candidates).unwrap_err().0, 1);
        let json = manifest(&root);
        let candidates = array(field(&json, "candidates"));
        assert_eq!(text(field(&candidates[0], "status")), "infeasible");
        assert!(
            numeric(field(
                &candidates[0],
                "checked_heavy_box_violation_angstrom"
            )) > 0.0
        );
        assert_eq!(text(field(&candidates[1], "status")), "invalid-geometry");
        assert!(numeric(field(field(&candidates[1], "geometry"), "violation_count")) > 0.0);
        assert!(matches!(field(&candidates[1], "selection"), Value::Null));
        assert_eq!(
            numeric(field(field(&candidates[2], "selection"), "rank")),
            1.0
        );
        let failed = &array(field(&json, "starts"))[3];
        assert_eq!(text(field(failed, "status")), "failed");
        assert_eq!(
            text(field(failed, "error")),
            starts[3].error.as_deref().unwrap()
        );
        assert!(matches!(field(failed, "search_evaluations"), Value::Null));
        assert_eq!(numeric(field(failed, "observed_search_evaluations")), 7.0);
        let effort = field(&json, "actual_effort");
        let evaluations = field(effort, "search_evaluations");
        assert_eq!(numeric(field(evaluations, "known_subtotal")), 46.0);
        assert_eq!(numeric(field(evaluations, "unknown_starts")), 1.0);
        assert_eq!(numeric(field(effort, "direct_evaluations")), 3.0);
        assert_eq!(text(field(field(&json, "summary"), "status")), "partial");
    }

    #[test]
    fn adaptive_barrier_uses_matched_direct_pair_leaders_and_rechecks_pose_feasibility() {
        let inputs = TestInputs::new();
        let mut better = inputs.candidate(2, 2, -7.0, -7.0);
        better.direct.intermolecular = -3.0;
        better.direct.intramolecular = -4.0;
        better.direct.constraint_penalty = 100.0;
        better.direct.search_objective = 93.0;
        let worse = inputs.candidate(0, 1, -1.0, -5.0);
        assert!(worse.original.score.reported_score < better.original.score.reported_score);
        let ranks = broad_ranks(
            &[worse, better],
            &inputs.starts(),
            &inputs.ligands,
            &inputs.metric,
        )
        .unwrap();
        assert_eq!(ranks[&(1, 0)].energy, -7.0);
        assert_eq!(ranks[&(1, 0)].ordinal, 2);
        assert_eq!(ranks[&(0, 0)].energy, -5.0);
        let mut candidate = inputs.candidate(0, 1, 0.0, -100.0);
        let molecule = &inputs.ligands.members[0].molecule;
        let heavy = heavy_atom_indices(molecule);
        let bounds = SearchBoxBounds::new(Vec3::ZERO, Vec3::new(30., 30., 30.)).unwrap();
        candidate
            .validate_for_barrier(molecule, &heavy, bounds)
            .unwrap();
        for pos in &mut candidate.original.coords {
            pos.x += 50.;
        }
        assert!(candidate.original.feasible);
        assert!(candidate
            .validate_for_barrier(molecule, &heavy, bounds)
            .unwrap_err()
            .1
            .contains("infeasible"));
    }

    #[test]
    fn barrier_and_terminal_evidence_distinguish_unsupported_and_operational_failure() {
        use crate::ensemble_policy::{select_pairs, Decision};
        let inputs = TestInputs::new();
        let mut starts = inputs.starts();
        for start in &mut starts {
            start.stage = Stage::Broad;
        }
        starts[1].error = Some("unsupported reference".into());
        starts[1].unsupported = true;
        starts[2].error = Some("search failure".into());
        starts[3].error = Some("unsupported evaluator".into());
        starts[3].unsupported = true;
        let ranks = broad_ranks(
            &[inputs.candidate(0, 0, 0., -5.)],
            &starts,
            &inputs.ligands,
            &inputs.metric,
        )
        .unwrap();
        let mut pairs = select_pairs(
            &starts,
            1,
            &inputs.receptors,
            &inputs.ligands,
            &ranks,
            AdaptiveQuotas {
                starts: 1,
                pairs: 2,
                exploratory: 1,
            },
        );
        assert_eq!(
            pairs.iter().map(|p| p.decision).collect::<Vec<_>>(),
            [
                Decision::Ranked,
                Decision::Protected,
                Decision::Failed,
                Decision::Unsupported
            ]
        );
        let mut focused = inputs.starts().remove(1);
        focused.stage = Stage::Focused;
        focused.unsupported = true;
        focused.error = Some("unsupported reference".into());
        starts.push(focused);
        let mut focused_ranked = inputs.starts().remove(0);
        focused_ranked.stage = Stage::Focused;
        starts.push(focused_ranked);
        for p in &mut pairs {
            p.finish(&starts);
        }
        assert_eq!(
            pairs.iter().map(|p| p.status.unwrap()).collect::<Vec<_>>(),
            ["completed", "unsupported", "failed", "unsupported"]
        );
    }

    #[test]
    fn rankless_pairs_need_observed_scientific_misses_for_every_broad_start() {
        use crate::ensemble_policy::{select_pairs, Decision};

        let inputs = TestInputs::new();
        let mut starts = inputs.starts();
        for start in &mut starts {
            start.stage = Stage::Broad;
        }
        let failures = [
            ("CUDA search error", SearchEvaluations::AtLeast(13), false),
            (
                "no_valid_pose: AllChainsFailedInitialization with zero feasible candidates",
                SearchEvaluations::Known(13),
                false,
            ),
            (
                "no_valid_pose: NoFeasiblePoses with zero feasible candidates",
                SearchEvaluations::Known(0),
                false,
            ),
            ("unsupported evaluator", SearchEvaluations::Known(0), true),
        ];
        // The alternate state has two pairs. Each has one scientific miss
        // and one failure, so neither is eligible for the exploration seat.
        for start in &mut starts[2..] {
            start.error =
                Some("no_valid_pose: NoFeasiblePoses with zero feasible candidates".into());
            start.direct_evaluations = 0;
        }
        let mut broad: Vec<_> = starts
            .iter()
            .flat_map(|start| {
                (0..2).map(move |index| {
                    let mut id = start.id.clone();
                    id.start_index = index;
                    StartRecord {
                        id,
                        grid_identity: start.grid_identity.clone(),
                        error: start.error.clone(),
                        ..*start
                    }
                })
            })
            .collect();
        for (message, evaluations, unsupported) in failures {
            for index in [5, 7] {
                broad[index].error = Some(message.into());
                broad[index].search_evaluations = evaluations;
                broad[index].unsupported = unsupported;
            }
            let pairs = select_pairs(
                &broad,
                2,
                &inputs.receptors,
                &inputs.ligands,
                &BTreeMap::from([(
                    (0, 0),
                    BroadRank {
                        energy: -5.0,
                        basin: 1,
                        ordinal: 0,
                    },
                )]),
                AdaptiveQuotas {
                    starts: 1,
                    pairs: 2,
                    exploratory: 1,
                },
            );
            assert_eq!(pairs[0].decision, Decision::Ranked);
            assert_eq!(pairs[1].decision, Decision::Protected);
            for pair in &pairs[2..] {
                assert_eq!(
                    pair.decision,
                    if unsupported {
                        Decision::Unsupported
                    } else {
                        Decision::Failed
                    }
                );
            }
        }
    }

    #[test]
    fn frame_and_box_mismatches_reject_before_reservation() {
        let inputs = TestInputs::new();
        let path = inputs.root.join("l.fdensemble");
        let original = fs::read_to_string(&path).unwrap();
        let output = inputs.root.join("mismatch");
        for (from, to) in [
            ("frame=test-frame", "frame=other"),
            ("size=30,30,30", "size=30,31,30"),
        ] {
            fs::write(&path, original.replace(from, to)).unwrap();
            let error = crate::ensemble_dock::run_with_reservation(&inputs.cli(&output), |_| {
                panic!("frame/box mismatch reached output reservation")
            })
            .unwrap_err();
            assert_eq!(error.0, 2);
            assert!(error.1.contains("same frame and search box"));
            assert!(!output.exists());
        }
    }

    #[test]
    fn reservation_race_and_interrupted_publication_do_not_repeat_work() {
        let inputs = TestInputs::new();
        let root = inputs.root.join("race");
        let args = inputs.cli(&root);
        let journal = root.join("work-ledger.jsonl");
        let mut winner_bytes = Vec::new();

        // Interleave two validated requests at the atomic reservation, then
        // interrupt the winner at its manifest staging step.
        let loser = crate::ensemble_dock::run_with_reservation(&args, |path| {
            let winner = crate::ensemble_dock::run_with_reservation(&args, |path| {
                let ledger = WorkLedger::reserve(path)?;
                fs::write(path.join(".manifest.tmp"), "occupied").unwrap();
                Ok(ledger)
            });
            assert!(winner.unwrap_err().1.contains(".manifest.tmp"));
            winner_bytes = fs::read(&journal).unwrap();
            WorkLedger::reserve(path)
        });
        assert_eq!(loser.unwrap_err().0, 2);
        assert!(!root.join("manifest.json").exists());
        assert_eq!(fs::read(root.join(".manifest.tmp")).unwrap(), b"occupied");
        assert_eq!(crate::ensemble_dock::run(&args).unwrap_err().0, 2);
        assert_eq!(fs::read(&journal).unwrap(), winner_bytes);

        let rows: Vec<_> = std::str::from_utf8(&winner_bytes)
            .unwrap()
            .lines()
            .map(|line| Parser::new(line).parse_document().unwrap())
            .collect();
        let planned = array(field(&rows[0], "starts"));
        assert_eq!(planned.len(), 4);
        assert_eq!(
            numeric(field(&rows[0], "per_start_reserved_proposals")),
            4.0
        );
        assert_eq!(
            numeric(field(&rows[0], "per_start_reserved_evaluations")),
            81.0
        );
        assert_eq!(rows.len(), 9);
        for (plan, events) in planned.iter().zip(rows[1..].chunks_exact(2)) {
            assert_eq!(text(field(&events[0], "event")), "dispatch");
            assert_eq!(text(field(&events[1], "event")), "terminal");
            let terminal = field(&events[1], "start");
            assert!(numeric(field(terminal, "observed_search_evaluations")) > 0.0);
            for row in [&events[0], terminal] {
                assert_eq!(
                    numeric(field(row, "start_ordinal")),
                    numeric(field(plan, "start_ordinal"))
                );
                assert_eq!(
                    text(field(row, "ligand_member_id")),
                    text(field(plan, "ligand_member_id"))
                );
            }
        }
    }

    #[test]
    fn interruption_preserves_terminal_start_and_leaves_only_dispatched_work_unknown() {
        let inputs = TestInputs::new();
        let root = inputs.root.join("interrupted");
        let starts = inputs.starts();
        let ledger = WorkLedger::reserve(&root).unwrap();
        ledger
            .plan(
                &inputs.receptors,
                &inputs.ligands,
                &inputs.run,
                &starts,
                &inputs.metric,
            )
            .unwrap();
        ledger.dispatch(0, &starts[0]).unwrap();
        ledger.terminal(0, &starts[0], 1).unwrap();
        ledger.dispatch(1, &starts[1]).unwrap();
        drop(ledger);
        let journal = root.join("work-ledger.jsonl");
        let before = fs::read_to_string(&journal).unwrap();
        assert_eq!(
            crate::ensemble_dock::run(&inputs.cli(&root)).unwrap_err().0,
            2
        );
        assert_eq!(fs::read_to_string(journal).unwrap(), before);
        let rows: Vec<_> = before
            .lines()
            .map(|line| Parser::new(line).parse_document().unwrap())
            .collect();
        assert_eq!(rows.len(), 4);
        assert_eq!(array(field(&rows[0], "starts")).len(), 4);
        let completed = field(&rows[2], "start");
        assert_eq!(text(field(completed, "status")), "completed");
        assert_eq!(numeric(field(completed, "search_evaluations")), 13.0);
        assert_eq!(numeric(field(&rows[3], "start_ordinal")), 1.0);
        assert_eq!(text(field(&rows[3], "outcome")), "unknown");
        for counter in ["search_evaluations", "proposals", "direct_evaluations"] {
            assert!(matches!(field(&rows[3], counter), Value::Null));
        }
        assert!(!root.join("manifest.json").exists());
    }

    #[test]
    fn parallel_adaptive_stages_preserve_selected_pairs_poses_and_absolute_ordinals() {
        let inputs = TestInputs::new();
        let run = |threads: &str| {
            let root = inputs.root.join(format!("adaptive-{threads}"));
            let mut args = inputs.cli(&root);
            for (flag, value) in [
                ("--ensemble-max-proposals", "64"),
                ("--ensemble-max-evaluations", "1296"),
                ("--cpu-threads", threads),
            ] {
                let index = args.iter().position(|arg| arg == flag).unwrap();
                args[index + 1] = value.to_owned();
            }
            args.extend(
                [
                    "--ensemble-policy",
                    "adaptive",
                    "--ensemble-stage1-starts",
                    "2",
                    "--ensemble-stage2-starts",
                    "3",
                    "--ensemble-stage2-pairs",
                    "2",
                    "--ensemble-exploratory-pairs",
                    "1",
                ]
                .map(str::to_owned),
            );
            crate::ensemble_dock::run(&args).unwrap();
            root
        };
        let serial = run("1");
        let parallel = run("4");
        let poses = fs::read_dir(&serial)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .filter(|name| name.to_string_lossy().starts_with("pose-"))
            .collect::<Vec<_>>();
        assert!(!poses.is_empty());
        for name in poses
            .into_iter()
            .chain([std::ffi::OsString::from("manifest.json")])
        {
            assert_eq!(
                fs::read(serial.join(&name)).unwrap(),
                fs::read(parallel.join(name)).unwrap()
            );
        }
        // Worker order can interleave ledger records; the durable events
        // for each reserved start and the stage barrier must still agree.
        let sorted_events = |path: &Path| {
            let journal = fs::read_to_string(path.join(WORK_LEDGER)).unwrap();
            let mut events: Vec<_> = journal.lines().map(str::to_owned).collect();
            let barrier = events
                .iter()
                .position(|row| row.contains(r#""event":"barrier""#))
                .unwrap();
            assert!(events[..barrier]
                .iter()
                .all(|row| !row.contains(r#""stage":"stage2""#)));
            assert!(events[barrier + 1..]
                .iter()
                .all(|row| !row.contains(r#""stage":"stage1""#)));
            events.sort();
            events
        };
        assert_eq!(sorted_events(&serial), sorted_events(&parallel));
    }

    #[test]
    fn adaptive_interruption_preserves_the_barrier_and_does_not_charge_an_unknown_dispatch() {
        let inputs = TestInputs::new();
        let root = inputs.root.join("adaptive-interrupted");
        let mut args = inputs.cli(&root);
        for (flag, value) in [
            ("--ensemble-max-proposals", "24"),
            ("--ensemble-max-evaluations", "486"),
        ] {
            let index = args.iter().position(|arg| arg == flag).unwrap();
            args[index + 1] = value.to_owned();
        }
        args.extend(
            [
                "--ensemble-policy",
                "adaptive",
                "--ensemble-stage1-starts",
                "1",
                "--ensemble-stage2-starts",
                "1",
                "--ensemble-stage2-pairs",
                "2",
                "--ensemble-exploratory-pairs",
                "1",
            ]
            .map(str::to_owned),
        );
        let error = crate::ensemble_dock::run_with_reservation(&args, |path| {
            let mut ledger = WorkLedger::reserve(path)?;
            ledger.interrupt_after_focused_dispatch = true;
            Ok(ledger)
        })
        .unwrap_err();
        assert!(error
            .1
            .contains("interrupted after durable focused dispatch"));

        let journal = root.join(WORK_LEDGER);
        let before = fs::read_to_string(&journal).unwrap();
        assert!(before.ends_with('\n'));
        let rows: Vec<_> = before
            .lines()
            .map(|line| Parser::new(line).parse_document().unwrap())
            .collect();
        assert_eq!(rows.len(), 11);
        assert_eq!(text(field(&rows[0], "event")), "reservation");
        let mut known_proposals = 0.0;
        let mut known_evaluations = 0.0;
        for (ordinal, events) in rows[1..9].chunks_exact(2).enumerate() {
            assert_eq!(text(field(&events[0], "event")), "dispatch");
            assert_eq!(text(field(&events[1], "event")), "terminal");
            let terminal = field(&events[1], "start");
            for row in [&events[0], terminal] {
                assert_eq!(text(field(row, "stage")), "stage1");
                assert_eq!(numeric(field(row, "start_ordinal")), ordinal as f64);
                assert_eq!(numeric(field(row, "attempt")), 1.0);
            }
            known_proposals += numeric(field(terminal, "proposals"));
            known_evaluations += numeric(field(terminal, "search_evaluations"))
                + numeric(field(terminal, "direct_evaluations"));
        }
        assert!(known_proposals > 0.0 && known_proposals <= 16.0);
        assert!(known_evaluations > 0.0 && known_evaluations <= 324.0);
        assert_eq!(text(field(&rows[9], "event")), "barrier");
        let focused = array(field(&rows[9], "starts"));
        assert_eq!(focused.len(), 2);
        assert_eq!(numeric(field(&focused[1], "start_ordinal")), 5.0);
        let dispatch = &rows[10];
        assert_eq!(text(field(dispatch, "event")), "dispatch");
        assert_eq!(text(field(dispatch, "outcome")), "unknown");
        assert_eq!(text(field(dispatch, "stage")), "stage2");
        assert_eq!(numeric(field(dispatch, "start_ordinal")), 4.0);
        for key in ["receptor_member_id", "ligand_member_id"] {
            assert_eq!(text(field(dispatch, key)), text(field(&focused[0], key)));
        }
        for key in ["attempt", "seed"] {
            assert_eq!(
                numeric(field(dispatch, key)),
                numeric(field(&focused[0], key))
            );
        }
        for counter in ["search_evaluations", "proposals", "direct_evaluations"] {
            assert!(matches!(field(dispatch, counter), Value::Null));
        }
        let retry = crate::ensemble_dock::run(&args).unwrap_err();
        assert_eq!(retry.0, 2);
        assert!(retry.1.contains(WORK_LEDGER));
        assert_eq!(fs::read_to_string(journal).unwrap(), before);
        assert!(!root.join("manifest.json").exists());
    }

    #[test]
    fn snapshot_digest_failure_leaves_no_completion_manifest() {
        let mut inputs = TestInputs::new();
        let root = inputs.root.join("incomplete");
        inputs.receptors.members[1].pdbqt_bytes.push(b' ');
        assert!(inputs
            .publish(&root, &inputs.starts(), Vec::new())
            .unwrap_err()
            .1
            .contains("digest mismatch"));
        assert!(root.join("receptor-0001/r-a/nested/atom.pdbqt").is_file());
        assert!(!root.join("receptor-0002/r-b/nested/atom.pdbqt").exists());
        assert!(!root.join("manifest.json").exists());
        assert!(!root.join(".manifest.tmp").exists());
        assert_eq!(check_destination(&root).unwrap_err().0, 2);
    }

    #[cfg(unix)]
    #[test]
    fn existing_dangling_symlink_is_a_destination_conflict() {
        use std::os::unix::fs::symlink;
        let inputs = TestInputs::new();
        let dest = inputs.root.join("dangling");
        symlink("nonexistent-directory", &dest).unwrap();
        assert_eq!(check_destination(&dest).unwrap_err().0, 2);
    }
}
