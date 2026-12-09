//! Explicit CPU direct FerrumScore refinement of retained world-frame search poses.
use super::{usage_err, RefineDirectMode, SearchOptIns};
use crate::{ferrum_cmd::load_s2_evaluator, ferrum_features::load_features_file};
use fd_chem::ferrum::{FerrumFeaturePlan, PreparedFerrum, SideFeatures};
use fd_chem::PreparedMolecule;
use fd_cli::cpu_runtime::shift_pose_to_kinematics;
use fd_core::{EvalError, Pose};
use fd_optim::mc_search::{PoseEnergy, PoseEvaluation, PoseSearchEvaluator};
use fd_scoring::ferrum_pose::{FerrumPoseEvaluator, FerrumScratch};
use fd_scoring::{MolecularSystem, SearchBox};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;

#[derive(Clone)]
pub(crate) enum Request {
    S0,
    S1(String),
    S2 {
        features: String,
        parameters: String,
    },
}

impl SearchOptIns {
    pub(crate) fn enable_screen_s0_rescore(&mut self) {
        self.ferrum_refine = Some(Request::S0);
    }
}

impl Request {
    pub(super) fn parse(
        values: &BTreeMap<String, String>,
        mode: RefineDirectMode,
    ) -> Result<Option<Self>, (u8, String)> {
        let features = values.get("--ferrum-features");
        let parameters = values.get("--ferrum-s2-parameters");
        if parameters.is_some()
            && values.get("--refine-scoring").map(String::as_str) != Some("ferrum-s2")
        {
            return Err(usage_err(
                "--ferrum-s2-parameters requires --refine-scoring ferrum-s2",
            ));
        }
        let Some(profile) = values.get("--refine-scoring") else {
            return if features.is_some() {
                Err(usage_err(
                    "--ferrum-features requires --refine-scoring ferrum-s1 or ferrum-s2",
                ))
            } else {
                Ok(None)
            };
        };
        if mode == RefineDirectMode::None {
            return Err(usage_err(
                "--refine-scoring requires --refine-direct rescore or minimize",
            ));
        }
        if values.contains_key("--parquet-dir")
            && (profile != "ferrum-s0" || mode != RefineDirectMode::Rescore)
        {
            return Err(usage_err("mixed-profile --parquet-dir supports only --refine-scoring ferrum-s0 with --refine-direct rescore"));
        }
        match profile.as_str() {
            "ferrum-s0" if features.is_none() => Ok(Some(Self::S0)),
            "ferrum-s0" => Err(usage_err("ferrum-s0 does not accept --ferrum-features")),
            "ferrum-s1" => features
                .cloned()
                .map(|p| Some(Self::S1(p)))
                .ok_or_else(|| usage_err("ferrum-s1 requires --ferrum-features")),
            "ferrum-s2" => match (features, parameters) {
                (Some(features), Some(parameters)) => Ok(Some(Self::S2 {
                    features: features.clone(),
                    parameters: parameters.clone(),
                })),
                _ => Err(usage_err(
                    "ferrum-s2 requires --ferrum-features and --ferrum-s2-parameters",
                )),
            },
            _ => Err(usage_err(format!(
                "unsupported --refine-scoring '{profile}'; choose ferrum-s0, ferrum-s1, or ferrum-s2"
            ))),
        }
    }

    pub(super) fn prepare(
        &self,
        receptor: &PreparedMolecule,
        ligand: &PreparedMolecule,
        search_box: SearchBox,
    ) -> Result<Prepared, (u8, String)> {
        let prepare_physical =
            || PreparedFerrum::new(receptor, ligand).map_err(|e| usage_err(e.to_string()));
        let (model, label, features_sha256, parameters_sha256) = match self {
            Self::S0 => (
                prepare_physical()?.pose_evaluator_s0(ligand),
                "ferrum-s0",
                None,
                None,
            ),
            Self::S1(path) => {
                let ferrum = prepare_physical()?;
                let source = load_features_file(path).map_err(usage_err)?;
                let features = source
                    .resolve(&ferrum, receptor, ligand)
                    .map_err(usage_err)?;
                let plan = FerrumFeaturePlan::new(
                    &ferrum,
                    receptor,
                    ligand,
                    SideFeatures::confirmed(&features.receptor),
                    SideFeatures::confirmed(&features.ligand),
                )
                .map_err(|e| usage_err(e.to_string()))?;
                (
                    ferrum.pose_evaluator_s1(ligand, &plan),
                    "ferrum-s1",
                    Some(source.sha256),
                    None,
                )
            }
            Self::S2 {
                features,
                parameters,
            } => {
                let (model, features_hash, parameters_hash) =
                    load_s2_evaluator(receptor, ligand, features, parameters)
                        .map_err(|error| (error.code, error.message))?;
                (
                    Ok(model),
                    "ferrum-s2",
                    Some(features_hash),
                    Some(parameters_hash),
                )
            }
        };
        let model = model
            .and_then(|m| m.with_search_box(search_box))
            .map_err(|e| usage_err(e.to_string()))?;
        Ok(Prepared {
            model,
            label,
            features_sha256,
            parameters_sha256,
        })
    }
}

pub(super) struct Prepared {
    pub(super) model: FerrumPoseEvaluator,
    pub(super) label: &'static str,
    pub(super) features_sha256: Option<String>,
    pub(super) parameters_sha256: Option<String>,
}

pub(super) struct Evaluator<'a> {
    model: &'a FerrumPoseEvaluator,
    system: &'a MolecularSystem,
    scratch: RefCell<FerrumScratch>,
    pub(super) calls: Cell<usize>,
}

impl<'a> Evaluator<'a> {
    pub(super) fn new(prepared: &'a Prepared, system: &'a MolecularSystem) -> Self {
        Self {
            model: &prepared.model,
            system,
            scratch: RefCell::default(),
            calls: Cell::new(0),
        }
    }
}

impl PoseSearchEvaluator for Evaluator<'_> {
    fn active_torsions(&self) -> usize {
        self.model.kinematics().joints().len()
    }

    fn heavy_atom_indices(&self) -> &[usize] {
        self.model.heavy_atoms()
    }

    fn evaluate_pose(&self, world_pose: &Pose) -> Result<PoseEvaluation, EvalError> {
        let pose = shift_pose_to_kinematics(self.system, world_pose);
        let mut scratch = self.scratch.borrow_mut();
        self.calls.set(self.calls.get() + 1);
        let e = self.model.evaluate(&pose, &mut scratch)?;
        let t = e.terms.physical;
        let intra = t.intra_lj_repulsive + t.intra_lj_attractive;
        Ok(PoseEvaluation {
            energy: PoseEnergy {
                intermolecular: e.energy() - intra,
                intramolecular: intra,
                box_penalty: e.box_penalty,
                constraint_penalty: 0.0,
                search_objective: e.search_objective(),
            },
            atom_coords: scratch.coordinates().to_vec(),
            param_gradient: scratch.objective_gradient().to_vec(),
        })
    }
}

pub(super) fn reported(
    e: &fd_scoring::EnergyBreakdown,
    torsions: fd_scoring::TorsionAccounting,
) -> fd_scoring::ReportedScore {
    fd_scoring::ReportedScore {
        intermolecular: e.intermolecular,
        intramolecular: e.intramolecular,
        intramolecular_reference: 0.0,
        box_penalty: e.box_penalty,
        constraint_penalty: 0.0,
        search_objective: e.search_objective,
        vina_effective_torsions: torsions.vina_effective_torsions,
        active_torsion_count: torsions.active_torsion_count,
        reported_torsdof: torsions.reported_torsdof,
        rotational_weight: 0.0,
        conformational_divisor: 1.0,
        reported_score: e.intermolecular + e.intramolecular,
        direction: fd_core::ScoreDirection::LowerIsBetter,
        evaluation_mode: fd_scoring::EvaluationMode::Direct,
    }
}
