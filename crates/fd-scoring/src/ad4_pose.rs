//! Pose-dependent AutoDock 4.2 reference evaluators (WS22 A01, CPU FP64).
//!
//! [`Ad4DirectPoseEvaluator`] sums the analytic pair model of [`crate::ad4`]
//! over receptor-ligand pairs; [`Ad4GridPoseEvaluator`] interpolates an
//! [`Ad4ReceptorGrid`] instead. Both add the same ligand intramolecular pairs,
//! report a box penalty and the torsional penalty apart from the raw energy,
//! and project `dE/dx` through [`MolecularKinematics`] (exact SO(3) left
//! Jacobian away from a [`LocalChart`] origin). [`Ad4ImportedMapPoseEvaluator`]
//! samples supplied AutoGrid files. Intramolecular terms remain the analytic
//! radial reference across all three evaluators.
//!
//! Definitions. `energy() = inter + intra` (weighted, kcal/mol, pair model
//! only); `search_objective() = energy() + box_penalty`;
//! `inter_plus_torsion() = inter + n_torsions * w_tors` is the quantity
//! `score-complex --scoring ad4` reports. The torsional penalty is constant in
//! the pose and so has no gradient. The grid mode has no per-term inter
//! components: its maps are pre-weighted sums.
use crate::ad4::{Ad4AtomType, Ad4Profile, Ad4Site, Ad4Terms, Ad4Weights};
use crate::ad4_map::Ad4MapSet;
use crate::grid_binning::ReceptorCellList;
use crate::{Ad4ReceptorGrid, SearchBox};
use fd_core::{EvalError, LocalChart, MolecularKinematics, Pose, Vec3};
use std::collections::BTreeSet;

/// Largest disagreement, in angstroms, between a ligand site and the
/// kinematics reference coordinate of the same atom.
const REFERENCE_TOLERANCE_ANGSTROM: f64 = 1e-6;

/// Pose-independent ligand description shared by both evaluators.
#[derive(Clone, Debug, PartialEq)]
pub struct Ad4LigandModel {
    kinematics: MolecularKinematics,
    /// Prepared atom order, at the kinematics reference conformer.
    sites: Vec<Ad4Site>,
    intra_pairs: Vec<(usize, usize)>,
    profile: Ad4Profile,
    search_box: SearchBox,
    torsion_count: usize,
    /// Atoms that carry the box penalty: every non-hydrogen.
    box_atoms: Vec<usize>,
}

fn is_hydrogen(t: Ad4AtomType) -> bool {
    matches!(t, Ad4AtomType::H | Ad4AtomType::HD | Ad4AtomType::HS)
}

fn validate_sites(sites: &[Ad4Site]) -> Result<(), EvalError> {
    if sites.is_empty() {
        return Err(EvalError::InvalidInput("AD4 evaluator needs sites"));
    }
    for site in sites {
        if !site.position.is_finite() {
            return Err(EvalError::NonFinite("AD4 site position"));
        }
        if !site.charge.is_finite() {
            return Err(EvalError::NonFinite("AD4 partial charge"));
        }
    }
    Ok(())
}

impl Ad4LigandModel {
    /// `sites` are in the kinematics (prepared) atom order at its reference
    /// conformer. `intra_pairs` are the explicit variable-distance pairs
    /// (`a < b`, no duplicates); 1-2/1-3/1-4 and fixed-distance pairs must have
    /// been excluded by the chemistry layer. `torsion_count` is the AD4
    /// torsion count for the reported penalty.
    pub fn new(
        kinematics: MolecularKinematics,
        sites: Vec<Ad4Site>,
        intra_pairs: Vec<(usize, usize)>,
        torsion_count: usize,
        profile: Ad4Profile,
        search_box: SearchBox,
    ) -> Result<Self, EvalError> {
        validate_sites(&sites)?;
        search_box.validate()?;
        let reference = kinematics.reference_coords();
        if reference.len() != sites.len() {
            return Err(EvalError::Dimension {
                expected: reference.len(),
                actual: sites.len(),
            });
        }
        for (site, &r) in sites.iter().zip(reference) {
            let gap = (site.position - r).norm();
            if gap.is_nan() || gap > REFERENCE_TOLERANCE_ANGSTROM {
                return Err(EvalError::InvalidInput(
                    "AD4 ligand sites disagree with the kinematics reference",
                ));
            }
        }
        let mut seen = BTreeSet::new();
        for &(a, b) in &intra_pairs {
            if a >= b || b >= sites.len() || !seen.insert((a, b)) {
                return Err(EvalError::InvalidInput(
                    "invalid or duplicate AD4 intra pair",
                ));
            }
        }
        let box_atoms = (0..sites.len())
            .filter(|&i| !is_hydrogen(sites[i].atom_type))
            .collect();
        Ok(Self {
            kinematics,
            sites,
            intra_pairs,
            profile,
            search_box,
            torsion_count,
            box_atoms,
        })
    }

    pub fn kinematics(&self) -> &MolecularKinematics {
        &self.kinematics
    }
    pub fn profile(&self) -> &Ad4Profile {
        &self.profile
    }
    pub fn search_box(&self) -> &SearchBox {
        &self.search_box
    }
    pub fn dof(&self) -> usize {
        6 + self.kinematics.joints().len()
    }
    pub fn torsion_count(&self) -> usize {
        self.torsion_count
    }
}

/// Reusable buffers and outputs.
#[derive(Clone, Debug, Default)]
pub struct Ad4Scratch {
    coords: Vec<Vec3>,
    posed: Vec<Ad4Site>,
    receptor_neighbors: Vec<u32>,
    atom_gradients: Vec<Vec3>,
    box_gradients: Vec<Vec3>,
    box_param_gradient: Vec<f64>,
    energy_gradient: Vec<f64>,
    objective_gradient: Vec<f64>,
}

impl Ad4Scratch {
    pub fn new() -> Self {
        Self::default()
    }
    /// Posed ligand coordinates, prepared atom order.
    pub fn coordinates(&self) -> &[Vec3] {
        &self.coords
    }
    /// `dE/dx` of [`Ad4PoseEvaluation::energy`] per ligand atom.
    pub fn atom_gradients(&self) -> &[Vec3] {
        &self.atom_gradients
    }
    /// Derivative of the energy with respect to a [`Pose::retract`] increment
    /// at zero: `[translation, world rotation, torsions]`.
    pub fn energy_gradient(&self) -> &[f64] {
        &self.energy_gradient
    }
    /// Same layout for [`Ad4PoseEvaluation::search_objective`].
    pub fn objective_gradient(&self) -> &[f64] {
        &self.objective_gradient
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Ad4EvaluationMode {
    Direct,
    Grid,
    ImportedAutoGrid,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ad4PoseEvaluation {
    pub mode: Ad4EvaluationMode,
    /// Weighted receptor-ligand energy.
    pub inter: f64,
    /// Weighted per-term split of `inter`; `None` for grid maps, which are
    /// pre-weighted sums.
    pub inter_terms: Option<Ad4Terms>,
    /// Weighted ligand intramolecular energy and its terms.
    pub intra: f64,
    pub intra_terms: Ad4Terms,
    pub box_penalty: f64,
    pub torsion_count: usize,
    /// `torsion_count * w_tors`, not part of any gradient.
    pub torsional_penalty: f64,
}

impl Ad4PoseEvaluation {
    pub fn energy(&self) -> f64 {
        self.inter + self.intra
    }
    pub fn search_objective(&self) -> f64 {
        self.energy() + self.box_penalty
    }
    pub fn inter_plus_torsion(&self) -> f64 {
        self.inter + self.torsional_penalty
    }
}

fn weighted(t: Ad4Terms, w: Ad4Weights) -> Ad4Terms {
    Ad4Terms {
        vdw: t.vdw * w.vdw,
        hbond: t.hbond * w.hbond,
        elec: t.elec * w.elec,
        desolv: t.desolv * w.desolv,
    }
}

fn add_terms(a: &mut Ad4Terms, b: Ad4Terms) {
    a.vdw += b.vdw;
    a.hbond += b.hbond;
    a.elec += b.elec;
    a.desolv += b.desolv;
}

/// Pose, kinematics, intra pairs, box, projection; `inter` supplies the
/// receptor-ligand part from the posed sites.
fn evaluate_pose(
    model: &Ad4LigandModel,
    mode: Ad4EvaluationMode,
    pose: &Pose,
    scratch: &mut Ad4Scratch,
    inter: impl FnOnce(
        &[Ad4Site],
        &mut [Vec3],
        &mut Vec<u32>,
    ) -> Result<(f64, Option<Ad4Terms>), EvalError>,
) -> Result<Ad4PoseEvaluation, EvalError> {
    let n = model.sites.len();
    scratch.coords.resize(n, Vec3::ZERO);
    model.kinematics.apply_pose(pose, &mut scratch.coords)?;
    scratch.posed.clear();
    scratch.posed.extend(
        model
            .sites
            .iter()
            .zip(&scratch.coords)
            .map(|(s, &position)| Ad4Site { position, ..*s }),
    );
    scratch.atom_gradients.clear();
    scratch.atom_gradients.resize(n, Vec3::ZERO);
    let (inter_energy, inter_terms) = inter(
        &scratch.posed,
        &mut scratch.atom_gradients,
        &mut scratch.receptor_neighbors,
    )?;

    let weights = model.profile.weights();
    let mut intra = 0.0;
    let mut intra_terms = Ad4Terms::default();
    for &(a, b) in &model.intra_pairs {
        let pair = model
            .profile
            .evaluate(&scratch.posed[a], &scratch.posed[b])?;
        intra += pair.energy;
        add_terms(&mut intra_terms, weighted(pair.terms, weights));
        scratch.atom_gradients[a] = scratch.atom_gradients[a] + pair.gradient_left;
        scratch.atom_gradients[b] = scratch.atom_gradients[b] + pair.gradient_right;
    }

    let mut box_penalty = 0.0;
    scratch.box_gradients.clear();
    scratch.box_gradients.resize(n, Vec3::ZERO);
    for &atom in &model.box_atoms {
        let (energy, gradient) = model.search_box.penalty(scratch.coords[atom]);
        box_penalty += energy;
        scratch.box_gradients[atom] = gradient;
    }
    let torsional_penalty = model.torsion_count as f64 * weights.tors;
    let evaluation = Ad4PoseEvaluation {
        mode,
        inter: inter_energy,
        inter_terms,
        intra,
        intra_terms,
        box_penalty,
        torsion_count: model.torsion_count,
        torsional_penalty,
    };
    if !evaluation.search_objective().is_finite()
        || !torsional_penalty.is_finite()
        || scratch.atom_gradients.iter().any(|g| !g.is_finite())
        || scratch.box_gradients.iter().any(|g| !g.is_finite())
    {
        return Err(EvalError::NonFinite("AD4 pose evaluation"));
    }

    scratch.energy_gradient.resize(pose.dof(), 0.0);
    model.kinematics.project_gradient(
        pose,
        &scratch.coords,
        &scratch.atom_gradients,
        &mut scratch.energy_gradient,
    )?;
    // Projection is linear: the box part is projected on its own and added.
    scratch.box_param_gradient.resize(pose.dof(), 0.0);
    model.kinematics.project_gradient(
        pose,
        &scratch.coords,
        &scratch.box_gradients,
        &mut scratch.box_param_gradient,
    )?;
    scratch.objective_gradient.clear();
    scratch.objective_gradient.extend(
        scratch
            .energy_gradient
            .iter()
            .zip(&scratch.box_param_gradient)
            .map(|(e, b)| e + b),
    );
    Ok(evaluation)
}

fn evaluate_chart(
    chart: &LocalChart,
    z: &[f64],
    scratch: &mut Ad4Scratch,
    score_out: &mut [f64],
    objective_out: &mut [f64],
    run: impl FnOnce(&Pose, &mut Ad4Scratch) -> Result<Ad4PoseEvaluation, EvalError>,
) -> Result<Ad4PoseEvaluation, EvalError> {
    let pose = chart.pose_at(z)?;
    let evaluation = run(&pose, scratch)?;
    chart.pullback_gradient(z, &scratch.energy_gradient, score_out)?;
    chart.pullback_gradient(z, &scratch.objective_gradient, objective_out)?;
    Ok(evaluation)
}

/// Receptor-ligand pair sum over explicit receptor sites.
#[derive(Clone, Debug)]
pub struct Ad4DirectPoseEvaluator {
    model: Ad4LigandModel,
    receptor: Vec<Ad4Site>,
    receptor_cells: Option<ReceptorCellList>,
}

impl PartialEq for Ad4DirectPoseEvaluator {
    fn eq(&self, other: &Self) -> bool {
        self.model == other.model && self.receptor == other.receptor
    }
}

// For two bounded positions, subtraction and the chained hypots in AD4 pair
// geometry cannot overflow. Coincident centers are always cell-list candidates.
fn safe_to_prune(position: Vec3) -> bool {
    let bound = f64::MAX / 8.0;
    position.x.abs() <= bound && position.y.abs() <= bound && position.z.abs() <= bound
}

impl Ad4DirectPoseEvaluator {
    pub fn new(model: Ad4LigandModel, receptor: Vec<Ad4Site>) -> Result<Self, EvalError> {
        validate_sites(&receptor)?;
        let cutoff = model.profile.cutoff_angstrom();
        // Keep the binning squared cutoff finite and normal. With normalized
        // cell coordinates below 2^40, the rounding error from subtraction
        // and division is below 0.0005 cell across two points. Widen by 0.1% to
        // cover both that error and rounding in the squared-distance filter.
        let squared_cutoff_range = f64::MIN_POSITIVE.sqrt()..=f64::MAX.sqrt() / 2.0;
        let receptor_cells = if squared_cutoff_range.contains(&cutoff)
            && receptor.iter().all(|site| safe_to_prune(site.position))
        {
            let positions: Vec<_> = receptor.iter().map(|site| site.position).collect();
            ReceptorCellList::new(&positions, cutoff * 1.001).ok()
        } else {
            None
        };
        Ok(Self {
            model,
            receptor,
            receptor_cells,
        })
    }

    pub fn model(&self) -> &Ad4LigandModel {
        &self.model
    }

    pub fn evaluate(
        &self,
        pose: &Pose,
        scratch: &mut Ad4Scratch,
    ) -> Result<Ad4PoseEvaluation, EvalError> {
        let weights = self.model.profile.weights();
        evaluate_pose(
            &self.model,
            Ad4EvaluationMode::Direct,
            pose,
            scratch,
            |posed, gradients, neighbors| {
                let mut energy = 0.0;
                let mut terms = Ad4Terms::default();
                for (ligand, gradient) in posed.iter().zip(gradients) {
                    let mut accumulate = |receptor| {
                        let pair = self.model.profile.evaluate(ligand, receptor)?;
                        energy += pair.energy;
                        add_terms(&mut terms, weighted(pair.terms, weights));
                        *gradient = *gradient + pair.gradient_left;
                        Ok::<(), EvalError>(())
                    };
                    // Skipped pairs return the default positive zeros. The
                    // sums start at positive zero, so adding these values
                    // cannot change any bits, including the sign of zero.
                    if self.receptor_cells.as_ref().is_some_and(|cells| {
                        safe_to_prune(ligand.position)
                            && cells.neighbors_into(ligand.position, neighbors).is_ok()
                    }) {
                        for &index in neighbors.iter() {
                            accumulate(&self.receptor[index as usize])?;
                        }
                    } else {
                        for receptor in &self.receptor {
                            accumulate(receptor)?;
                        }
                    }
                }
                Ok((energy, Some(terms)))
            },
        )
    }

    /// Chart-coordinate gradients of the energy (`score_out`) and the search
    /// objective (`objective_out`).
    pub fn evaluate_chart(
        &self,
        chart: &LocalChart,
        z: &[f64],
        scratch: &mut Ad4Scratch,
        score_out: &mut [f64],
        objective_out: &mut [f64],
    ) -> Result<Ad4PoseEvaluation, EvalError> {
        evaluate_chart(chart, z, scratch, score_out, objective_out, |p, s| {
            self.evaluate(p, s)
        })
    }
}

/// Receptor-ligand energy from trilinear receptor maps.
#[derive(Clone, Debug)]
pub struct Ad4GridPoseEvaluator {
    model: Ad4LigandModel,
    grid: Ad4ReceptorGrid,
}

impl Ad4GridPoseEvaluator {
    /// The grid must hold a map for every ligand atom type, have been built
    /// with the model's profile (weights and cutoff) and cover its search box.
    pub fn new(model: Ad4LigandModel, grid: Ad4ReceptorGrid) -> Result<Self, EvalError> {
        if model
            .sites
            .iter()
            .any(|s| !grid.probe_types().contains(&s.atom_type))
        {
            return Err(EvalError::InvalidInput(
                "AD4 grid has no map for a ligand atom type",
            ));
        }
        if grid.profile() != &model.profile {
            return Err(EvalError::InvalidInput(
                "AD4 grid was built with a different profile than the ligand model",
            ));
        }
        validate_box_coverage(model.search_box(), grid.bounds())?;
        Ok(Self { model, grid })
    }

    pub fn model(&self) -> &Ad4LigandModel {
        &self.model
    }

    pub fn grid(&self) -> &Ad4ReceptorGrid {
        &self.grid
    }

    /// A ligand atom outside the lattice is `OutOfDomain`, never extrapolated.
    pub fn evaluate(
        &self,
        pose: &Pose,
        scratch: &mut Ad4Scratch,
    ) -> Result<Ad4PoseEvaluation, EvalError> {
        evaluate_grid_pose(
            &self.model,
            Ad4EvaluationMode::Grid,
            pose,
            scratch,
            |site| {
                let value = self.grid.evaluate_site(site)?;
                Ok((value.energy, value.gradient))
            },
        )
    }

    pub fn evaluate_chart(
        &self,
        chart: &LocalChart,
        z: &[f64],
        scratch: &mut Ad4Scratch,
        score_out: &mut [f64],
        objective_out: &mut [f64],
    ) -> Result<Ad4PoseEvaluation, EvalError> {
        evaluate_chart(chart, z, scratch, score_out, objective_out, |p, s| {
            self.evaluate(p, s)
        })
    }
}

/// Require a validated search box to fit the lattice up to FP64 corner roundoff.
pub fn validate_box_coverage(
    search_box: &SearchBox,
    (low, high): (Vec3, Vec3),
) -> Result<(), EvalError> {
    let (box_low, box_high) = (search_box.min_corner(), search_box.max_corner());
    // Bound corner construction roundoff independently on each axis. A large
    // translation on one axis must not hide an uncovered interval on another.
    let covers = low.is_finite()
        && high.is_finite()
        && [
            (low.x, high.x, box_low.x, box_high.x),
            (low.y, high.y, box_low.y, box_high.y),
            (low.z, high.z, box_low.z, box_high.z),
        ]
        .into_iter()
        .all(|(lo, hi, blo, bhi)| {
            let scale = lo.abs().max(hi.abs()).max(blo.abs()).max(bhi.abs()).max(1.);
            let slack = 4. * f64::EPSILON * scale;
            lo - blo <= slack && bhi - hi <= slack
        });
    if !covers {
        return Err(EvalError::InvalidInput(
            "AD4 grid does not cover the search box",
        ));
    }
    Ok(())
}

fn evaluate_grid_pose(
    model: &Ad4LigandModel,
    mode: Ad4EvaluationMode,
    pose: &Pose,
    scratch: &mut Ad4Scratch,
    sample: impl Fn(&Ad4Site) -> Result<(f64, Vec3), EvalError>,
) -> Result<Ad4PoseEvaluation, EvalError> {
    evaluate_pose(model, mode, pose, scratch, |posed, gradients, _| {
        let mut energy = 0.0;
        for (site, gradient) in posed.iter().zip(gradients) {
            let (e, g) = sample(site)?;
            energy += e;
            *gradient = g;
        }
        Ok((energy, None))
    })
}

/// Imported AutoGrid 4 preweighted affinity, electrostatic and desolvation
/// maps, plus the same analytic variable ligand pairs as the direct evaluator.
#[derive(Clone, Debug)]
pub struct Ad4ImportedMapPoseEvaluator {
    model: Ad4LigandModel,
    maps: Ad4MapSet,
}

impl Ad4ImportedMapPoseEvaluator {
    pub fn new(model: Ad4LigandModel, maps: Ad4MapSet) -> Result<Self, EvalError> {
        if model.sites.iter().any(|s| !maps.has_affinity(s.atom_type)) {
            return Err(EvalError::InvalidInput(
                "imported AutoGrid set lacks a ligand affinity channel",
            ));
        }
        validate_box_coverage(model.search_box(), maps.bounds())?;
        Ok(Self { model, maps })
    }

    pub fn evaluate(
        &self,
        pose: &Pose,
        scratch: &mut Ad4Scratch,
    ) -> Result<Ad4PoseEvaluation, EvalError> {
        evaluate_grid_pose(
            &self.model,
            Ad4EvaluationMode::ImportedAutoGrid,
            pose,
            scratch,
            |site| {
                let value = self
                    .maps
                    .evaluate(site.atom_type, site.charge, site.position)?;
                Ok((value.energy, value.gradient))
            },
        )
    }

    pub fn evaluate_chart(
        &self,
        chart: &LocalChart,
        z: &[f64],
        scratch: &mut Ad4Scratch,
        score_out: &mut [f64],
        objective_out: &mut [f64],
    ) -> Result<Ad4PoseEvaluation, EvalError> {
        evaluate_chart(
            chart,
            z,
            scratch,
            score_out,
            objective_out,
            |pose, scratch| self.evaluate(pose, scratch),
        )
    }
}
