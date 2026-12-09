//! Preview-2 extends the legacy tables with measured CPU search and S0 rescoring
//! provenance. The final positions stored by dock are replayed in atom order.
use super::export::Row;
use super::*;
use fd_chem::ferrum::PreparedFerrum;
use fd_optim::mc_search::{CandidatePose, SearchBoxBounds};
use fd_scoring::ferrum::{parameters as element_parameters, PROFILE_ID};
use fd_scoring::ferrum_pose::{FerrumPoseEvaluator, FerrumScratch};
use fd_scoring::profiles::{ScorerProfile, ScorerProfileId, ScorerSiteType};
use fd_scoring::{
    profile_for, report_score, EnergyBreakdown, ReportingMode, SearchBox, TorsionAccounting,
};
use std::collections::BTreeMap;

pub(super) const TABLE: &str = "scientific";
const TERMS: [&str; 5] = [
    "inter_lj_repulsive",
    "inter_lj_attractive",
    "inter_steric_barrier",
    "intra_lj_repulsive",
    "intra_lj_attractive",
];

pub(super) fn geometry_id(ligand: &str, frame: &str, coords: &[Vec3]) -> String {
    let mut xyz = Vec::with_capacity(coords.len() * 24);
    for v in coords {
        for n in [v.x, v.y, v.z] {
            xyz.extend(n.to_le_bytes());
        }
    }
    identity(
        "fd-preview-2/conformer",
        &[ligand.as_bytes(), frame.as_bytes(), &xyz],
    )
}

pub(super) const MAX_REPLAY_PAIRS: usize = 32_000_000;

pub(super) fn replay_pairs(receptor_atoms: usize, ligand_atoms: usize, poses: usize) -> usize {
    let intra = ligand_atoms.saturating_mul(ligand_atoms.saturating_sub(1)) / 2;
    receptor_atoms
        .saturating_mul(ligand_atoms)
        .saturating_add(intra)
        .saturating_mul(poses)
}

pub(super) fn check_capacity(
    receptor: &PreparedMolecule,
    ligand: &PreparedMolecule,
    poses: usize,
) -> Result<()> {
    // Full atom counts bound heavy counts without constructing the pair plan.
    let r = receptor.atoms.len();
    let l = ligand.atoms.len();
    let intra = l.saturating_mul(l.saturating_sub(1)) / 2;
    if l.saturating_mul(poses).saturating_mul(2) > MAX_POSE_ATOMS
        || (poses != 0 && intra > 1_000_000)
        || replay_pairs(r, l, poses) > MAX_REPLAY_PAIRS
    {
        return Err("mixed Parquet geometry or FP64 replay capacity exceeded".into());
    }
    Ok(())
}

fn parameter_id(profile_id: &str, parameters: Vec<u8>) -> String {
    identity(
        "fd-preview-2/frozen-parameter-set",
        &[profile_id.as_bytes(), &parameters],
    )
}

fn searched_pose_id(run: &str, attempt: &str, candidate: usize) -> String {
    identity(
        "fd-preview-2/searched-pose",
        &[
            run.as_bytes(),
            attempt.as_bytes(),
            &(candidate as u64).to_le_bytes(),
        ],
    )
}

fn s0_parameters() -> String {
    let mut bytes = Vec::new();
    for z in 1..=u8::MAX {
        if let Ok(p) = element_parameters(z) {
            bytes.push(z);
            for v in [p.x, p.depth, p.radius] {
                bytes.extend(v.to_le_bytes());
            }
        }
    }
    parameter_id(PROFILE_ID, bytes)
}

fn search_profile(profile: &str) -> Result<&'static ScorerProfile> {
    let profile = match profile {
        "vina" => ScorerProfileId::Vina,
        "vinardo" => ScorerProfileId::Vinardo,
        _ => return Err("mixed preview requires a classical grid search profile".into()),
    };
    Ok(profile_for(profile))
}

fn search_parameters(profile: &ScorerProfile) -> String {
    let w = profile.weights();
    let s = profile.shapes();
    let mut bytes = vec![u8::from(s.gauss2.is_some())];
    for v in [
        w.gauss1,
        w.gauss2,
        w.repulsion,
        w.hydrophobic,
        w.hydrogen_bond,
        s.gauss1.offset,
        s.gauss1.width,
        s.repulsion_offset,
        s.hydrophobic.full,
        s.hydrophobic.zero,
        s.hydrogen_bond.full,
        s.hydrogen_bond.zero,
        profile.rotor_weight(),
        profile.cutoff_angstrom(),
    ]
    .into_iter()
    .chain(s.gauss2.into_iter().flat_map(|g| [g.offset, g.width]))
    .chain(ScorerSiteType::ALL.map(|t| profile.radius_angstrom(t)))
    {
        bytes.extend(v.to_le_bytes());
    }
    parameter_id(profile.tag(), bytes)
}

fn group(
    domain: &str,
    pair: &[&[u8]],
    profile: &str,
    parameters: &str,
    reference: &[u8],
) -> String {
    let fields = [
        pair,
        &[
            profile.as_bytes(),
            parameters.as_bytes(),
            b"fp64",
            b"kcal/mol",
            b"lower-is-better",
            reference,
        ],
    ]
    .concat();
    identity(domain, &fields)
}

fn box_reference(spacing: f64, input: SearchBox, tolerance: f64) -> Vec<u8> {
    [
        spacing,
        input.center.x,
        input.center.y,
        input.center.z,
        input.size.x,
        input.size.y,
        input.size.z,
        input.penalty_stiffness,
        tolerance,
    ]
    .into_iter()
    .flat_map(f64::to_le_bytes)
    .collect()
}

fn groups(
    pair: &[&[u8]],
    profile: &ScorerProfile,
    spacing: f64,
    input: SearchBox,
) -> Result<(String, String)> {
    let tolerance = SearchBoxBounds::new(input.center, input.size)?.feasibility_tolerance_angstrom;
    Ok((
        group(
            "fd-preview-2/searched/grid/search_objective",
            pair,
            profile.tag(),
            &search_parameters(profile),
            &box_reference(spacing, input, tolerance),
        ),
        group(
            "fd-preview-2/rescored/direct/reported_score/feasible-first",
            pair,
            PROFILE_ID,
            &s0_parameters(),
            &box_reference(0.0, input, tolerance),
        ),
    ))
}

fn evaluator(
    receptor: &PreparedMolecule,
    ligand: &PreparedMolecule,
    search_box: SearchBox,
) -> Result<FerrumPoseEvaluator> {
    Ok(PreparedFerrum::new(receptor, ligand)?
        .pose_evaluator_s0(ligand)?
        .with_search_box(search_box)?)
}

fn heavy_coordinates(evaluator: &FerrumPoseEvaluator, coords: &[Vec3]) -> Vec<Vec3> {
    evaluator
        .heavy_atoms()
        .iter()
        .map(|&index| coords[index])
        .collect()
}

fn replay(
    evaluator: &FerrumPoseEvaluator,
    coords: &[Vec3],
    scratch: &mut FerrumScratch,
) -> Result<fd_scoring::ferrum_pose::FerrumPoseEvaluation> {
    let heavy = heavy_coordinates(evaluator, coords);
    Ok(evaluator.evaluate_heavy(&heavy, scratch)?)
}

fn terms(evaluated: &fd_scoring::ferrum_pose::FerrumPoseEvaluation) -> [f64; 5] {
    let v = evaluated.terms.physical;
    [
        v.inter_lj_repulsive,
        v.inter_lj_attractive,
        v.inter_steric_barrier,
        v.intra_lj_repulsive,
        v.intra_lj_attractive,
    ]
}

pub(super) fn record(
    version: &str,
    run: &RunManifestInput,
    searched: &[CandidatePose],
    run_id: &str,
    frame: &str,
    (receptor, ligand): (&Catalog<'_>, &Catalog<'_>),
    key: &TaskKey<'_>,
) -> Result<RecordBatch> {
    let p = &run.poses;
    let by_id: BTreeMap<_, _> = searched
        .iter()
        .enumerate()
        .map(|(index, c)| (c.candidate_id, (index, c)))
        .collect();
    if run.backend != "cpu"
        || run.refine_direct != "rescore"
        || run.refine_profile.as_ref().is_none_or(|r| {
            r.profile_id != PROFILE_ID
                || r.features_sha256.is_some()
                || r.parameters_sha256.is_some()
        })
        || p.len() != searched.len()
        || p.len() != by_id.len()
        || p.len() != run.direct_refine_evaluations
    {
        return Err("invalid or unsupported mixed-profile result".into());
    }
    let profile = search_profile(&run.scoring_profile)?;
    check_capacity(receptor.mol, ligand.mol, p.len())?;
    let pair = [
        receptor.conformer.as_bytes(),
        ligand.conformer.as_bytes(),
        frame.as_bytes(),
    ];
    let (search_group, final_group) = groups(&pair, profile, run.spacing_angstrom, run.search_box)?;
    let parents = p
        .iter()
        .map(|pose| {
            by_id
                .get(&(pose.candidate_id as u64))
                .copied()
                .ok_or("missing search candidate")
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let replayed = if p.is_empty() {
        Vec::new()
    } else {
        let eval = evaluator(receptor.mol, ligand.mol, run.search_box)?;
        let mut scratch = FerrumScratch::new();
        p.iter()
            .map(|pose| replay(&eval, &pose.coords, &mut scratch))
            .collect::<Result<Vec<_>>>()?
    };
    let repeated = |name, value: &str| column(name, false, StringArray::from(vec![value; p.len()]));
    let numbers = |name, values: Vec<f64>| column(name, false, Float64Array::from(values));
    let mut cols = vec![
        column(
            "candidate_id",
            false,
            UInt64Array::from_iter_values(p.iter().map(|v| v.candidate_id as u64)),
        ),
        column(
            "search_rank",
            false,
            UInt64Array::from_iter_values(parents.iter().map(|(i, _)| *i as u64 + 1)),
        ),
        repeated("search_profile_id", profile.tag()),
        repeated("search_parameters_id", &search_parameters(profile)),
        repeated("search_comparison_group_id", &search_group),
        repeated("final_profile_id", PROFILE_ID),
        repeated("final_parameters_id", &s0_parameters()),
        repeated("final_comparison_group_id", &final_group),
        column(
            "search_pose_id",
            false,
            StringArray::from_iter_values(
                p.iter()
                    .map(|v| searched_pose_id(run_id, &key.attempt, v.candidate_id)),
            ),
        ),
        repeated("search_precision", "fp64"),
        repeated("final_precision", "fp64"),
        column(
            "features_sha256",
            true,
            StringArray::from(vec![None::<&str>; p.len()]),
        ),
        column(
            "search_geometry_id",
            false,
            StringArray::from_iter_values(
                parents
                    .iter()
                    .map(|(_, v)| geometry_id(&ligand.prepared, frame, &v.atom_coords)),
            ),
        ),
        column(
            "final_geometry_id",
            false,
            StringArray::from_iter_values(
                p.iter()
                    .map(|v| geometry_id(&ligand.prepared, frame, &v.coords)),
            ),
        ),
        xyz(
            parents
                .iter()
                .flat_map(|(_, v)| v.atom_coords.iter().copied()),
            vec![3 * ligand.mol.atoms.len(); p.len()],
        )?,
        numbers(
            "search_box_penalty",
            parents.iter().map(|(_, v)| v.energy.box_penalty).collect(),
        ),
        numbers(
            "search_constraint_penalty",
            parents
                .iter()
                .map(|(_, v)| v.energy.constraint_penalty)
                .collect(),
        ),
        numbers(
            "box_penalty_stiffness",
            vec![run.search_box.penalty_stiffness; p.len()],
        ),
    ];
    for (index, name) in TERMS.iter().enumerate() {
        cols.push(numbers(
            name,
            replayed.iter().map(|v| terms(v)[index]).collect(),
        ));
    }
    if version == MIXED_SCREEN_SCHEMA {
        cols.insert(0, repeated("task_id", key.id));
    }
    super::record(version, TABLE, run_id, cols)
}

struct GridRecord {
    rank_key: (f64, usize, usize, usize),
    energy: EnergyBreakdown,
    reported_score: f64,
}

pub(super) struct Validator<'a> {
    rows: BTreeMap<usize, (RecordBatch, usize)>,
    prepared_id: &'a str,
    run_id: &'a str,
    attempt: &'a str,
    frame: &'a str,
    profile: &'static ScorerProfile,
    groups: (String, String),
    bounds: SearchBoxBounds,
    search_box: SearchBox,
    eval: Option<FerrumPoseEvaluator>,
    scratch: FerrumScratch,
    torsions: TorsionAccounting,
    search_order: BTreeMap<usize, GridRecord>,
    final_order: Option<(bool, f64, usize, usize, usize)>,
}

impl<'a> Validator<'a> {
    pub(super) fn new(
        rows: BTreeMap<usize, (RecordBatch, usize)>,
        sources: (&PreparedMolecule, &PreparedMolecule),
        task: &Row<'a>,
        prepared_id: &'a str,
        run_id: &'a str,
        frame: &'a str,
    ) -> Result<Self> {
        task.matches("backend", "cpu")?;
        task.matches("refine_direct", "rescore")?;
        if task.index("retained_count")? != rows.len()
            || task.index("refine_evaluations")? != rows.len()
        {
            return Err("mixed-profile row count or refinement effort mismatch".into());
        }
        check_capacity(sources.0, sources.1, rows.len())?;
        let receptor_id = task.text("receptor_conformer_id")?;
        let ligand_id = task.text("ligand_conformer_id")?;
        let profile = search_profile(task.text("scoring_profile")?)?;
        let spacing = task.number("grid_spacing_angstrom")?;
        if spacing <= 0.0 {
            return Err("invalid grid spacing".into());
        }
        let center = task.coords("box_center_xyz", 1)?[0];
        let size = task.coords("box_size_xyz", 1)?[0];
        let bounds = SearchBoxBounds::new(center, size)?;
        let mut search_box = SearchBox::new(center, size)?;
        let eval = if let Some((first, i)) = rows.values().next() {
            search_box.penalty_stiffness = Row(first, *i).number("box_penalty_stiffness")?;
            Some(evaluator(sources.0, sources.1, search_box)?)
        } else {
            None
        };
        let pair = [
            receptor_id.as_bytes(),
            ligand_id.as_bytes(),
            frame.as_bytes(),
        ];
        let groups = groups(&pair, profile, spacing, search_box)?;
        Ok(Self {
            rows,
            prepared_id,
            run_id,
            attempt: task.text("attempt_id")?,
            frame,
            profile,
            groups,
            bounds,
            search_box,
            eval,
            scratch: FerrumScratch::new(),
            torsions: TorsionAccounting {
                vina_effective_torsions: sources.1.vina_effective_torsions,
                active_torsion_count: sources.1.active_torsion_count,
                reported_torsdof: sources.1.reported_torsdof,
            },
            search_order: BTreeMap::new(),
            final_order: None,
        })
    }

    pub(super) fn validate(&mut self, pose: &PoseOutputRecord, flat: &Row<'_>) -> Result<()> {
        let (batch, index) = self
            .rows
            .remove(&pose.candidate_id)
            .ok_or("missing scientific candidate")?;
        let row = Row(&batch, index);
        let search_coords = row.coords("coordinates_xyz", pose.coords.len())?;
        let search_geometry = geometry_id(self.prepared_id, self.frame, &search_coords);
        let final_geometry = geometry_id(self.prepared_id, self.frame, &pose.coords);
        for (key, value) in [
            ("search_profile_id", self.profile.tag()),
            ("search_parameters_id", &search_parameters(self.profile)),
            ("search_comparison_group_id", &self.groups.0),
            ("final_profile_id", PROFILE_ID),
            ("final_parameters_id", &s0_parameters()),
            ("final_comparison_group_id", &self.groups.1),
            (
                "search_pose_id",
                &searched_pose_id(self.run_id, self.attempt, pose.candidate_id),
            ),
            ("search_precision", "fp64"),
            ("final_precision", "fp64"),
            ("search_geometry_id", &search_geometry),
            ("final_geometry_id", &final_geometry),
        ] {
            row.matches(key, value)?;
        }
        if row.array::<StringArray>("features_sha256")?.is_valid(index)
            || row.number("box_penalty_stiffness")?.to_bits()
                != self.search_box.penalty_stiffness.to_bits()
            || search_coords
                .iter()
                .zip(&pose.coords)
                .any(|(s, f)| (*s - *f).norm() > 1e-10)
        {
            return Err(
                "rescore changed geometry or declared invalid S0 features/box provenance".into(),
            );
        }
        let eval = self.eval.as_ref().ok_or("missing FP64 evaluator")?;
        let e = replay(eval, &pose.coords, &mut self.scratch)?;
        let heavy = heavy_coordinates(eval, &pose.coords);
        let violation = self.bounds.max_violation(&heavy);
        if pose.max_box_violation.to_bits() != violation.to_bits()
            || pose.feasible != (violation <= self.bounds.feasibility_tolerance_angstrom)
        {
            return Err("persisted feasibility disagrees with FP64 geometry and box".into());
        }
        let intra = e.terms.physical.intra_lj_repulsive + e.terms.physical.intra_lj_attractive;
        for (actual, expected) in [
            (pose.score.reported_score, e.energy()),
            (pose.score.intermolecular, e.energy() - intra),
            (pose.score.intramolecular, intra),
            (pose.score.search_objective, e.search_objective()),
            (pose.score.box_penalty, e.box_penalty),
            (pose.score.constraint_penalty, 0.0),
            (pose.score.intramolecular_reference, 0.0),
            (pose.score.rotational_weight, 0.0),
            (pose.score.conformational_divisor, 1.0),
            (flat.number("direct_pre_score")?, e.search_objective()),
            (flat.number("direct_post_score")?, e.search_objective()),
            (
                flat.number("direct_reported_score")?,
                pose.score.reported_score,
            ),
            (
                flat.number("direct_intermolecular")?,
                pose.score.intermolecular,
            ),
            (
                flat.number("direct_intramolecular")?,
                pose.score.intramolecular,
            ),
            (flat.number("energy_delta")?, 0.0),
            (flat.number("refinement_rmsd_delta_angstrom")?, 0.0),
        ] {
            if (actual - expected).abs() > 1e-12 * expected.abs().max(1.0) {
                return Err("persisted S0 score disagrees with independent CPU FP64 replay".into());
            }
        }
        for (name, expected) in TERMS.into_iter().zip(terms(&e)) {
            if row.number(name)?.to_bits() != expected.to_bits() {
                return Err("persisted S0 term differs from independent CPU FP64 replay".into());
            }
        }
        if pose.score.active_torsion_count != self.torsions.active_torsion_count
            || pose.score.reported_torsdof != self.torsions.reported_torsdof
            || pose.score.vina_effective_torsions.to_bits()
                != self.torsions.vina_effective_torsions.to_bits()
        {
            return Err("persisted torsion accounting disagrees with prepared ligand".into());
        }
        let grid = EnergyBreakdown {
            intermolecular: flat.number("grid_intermolecular")?,
            intramolecular: flat.number("grid_intramolecular")?,
            box_penalty: row.number("search_box_penalty")?,
            constraint_penalty: row.number("search_constraint_penalty")?,
            search_objective: flat.number("search_score")?,
            evaluation_mode: EvaluationMode::Grid,
        };
        let grid_objective = grid.search_objective;
        let search_sum =
            grid.intermolecular + grid.intramolecular + grid.box_penalty + grid.constraint_penalty;
        let grid_penalty = heavy_coordinates(eval, &search_coords)
            .into_iter()
            .map(|x| self.search_box.penalty(x).0)
            .sum::<f64>();
        if grid.constraint_penalty != 0.0
            || (grid.box_penalty - grid_penalty).abs() > 1e-12 * grid_penalty.abs().max(1.0)
            || (grid_objective - search_sum).abs() > 1e-12 * grid_objective.abs().max(1.0)
            || pose.score.evaluation_mode != EvaluationMode::Direct
        {
            return Err(
                "grid search objective, penalty or final evaluation mode is inconsistent".into(),
            );
        }
        let final_key = (
            !pose.feasible,
            pose.score.reported_score,
            pose.chain_id,
            pose.proposal_index,
            pose.candidate_id,
        );
        if self
            .final_order
            .replace(final_key)
            .is_some_and(|prior| prior >= final_key)
            || self
                .search_order
                .insert(
                    row.index("search_rank")?,
                    GridRecord {
                        rank_key: (
                            grid_objective,
                            pose.chain_id,
                            pose.proposal_index,
                            pose.candidate_id,
                        ),
                        energy: grid,
                        reported_score: flat.number("grid_reported_score")?,
                    },
                )
                .is_some()
        {
            return Err("inconsistent before or after rank".into());
        }
        Ok(())
    }

    pub(super) fn finish(&self) -> Result<()> {
        if !self.rows.is_empty()
            || !self
                .search_order
                .keys()
                .copied()
                .eq(1..=self.search_order.len())
            || self
                .search_order
                .values()
                .zip(self.search_order.values().skip(1))
                .any(|(a, b)| a.rank_key >= b.rank_key)
        {
            return Err("scientific rows do not form the declared search ranking".into());
        }
        if let Some(best) = self.search_order.get(&1) {
            for record in self.search_order.values() {
                let expected = report_score(
                    &record.energy,
                    ReportingMode::Docking {
                        best_pose_intra_energy: best.energy.intramolecular,
                    },
                    self.torsions,
                    self.profile.rotor_weight(),
                )?;
                if expected.reported_score.to_bits() != record.reported_score.to_bits() {
                    return Err(
                        "historical grid score disagrees with its reporting projection".into(),
                    );
                }
            }
        }
        Ok(())
    }
}
