//! Allocation-free LGA proposal and evaluation-branch planning.

use core::cmp::Ordering;
use core::f64::consts::PI;

use crate::population_lga::{
    self, crossover_root, crossover_torsion, score_branch, tournament, wrap_angle,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LgaGene {
    Translation,
    Rotation,
    Torsion(usize),
}

/// The order of typed requests is the proposal's draw receipt. An adapter can
/// audit these without changing either the number or the source of the draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LgaUnitDraw {
    /// Selection stream, after both tournaments.
    CrossoverGate,
    /// Value stream, only after the crossover gate succeeds.
    CrossoverRoot,
    CrossoverTorsion(usize),
    MutationGate(LgaGene),
    GaussianAngle(LgaGene, usize),
    /// Acceptance stream, after all geometry operations succeed.
    ChildLocalSearch,
    /// Initialization stream, after the seed pose has been supplied or drawn.
    SeedLocalSearch,
}

/// Each method consumes exactly one draw from the stated CPU stream.
/// Box–Muller consumes the open radial draw before the unit angular draw.
pub trait LgaDraws {
    /// Selection stream, two tournaments numbered 0 and 1.
    fn tournament_word(&mut self, parent: usize, draw: usize) -> u64;
    fn unit(&mut self, intent: LgaUnitDraw) -> f64;
    /// Value stream. Mirrors PCG64's half-bin-offset conversion to f64.
    fn gaussian_radius(&mut self, gene: LgaGene, component: usize) -> f64;
}

/// Full-precision scalar backend for the CPU rotation and Gaussian formulas.
/// The kernel adapter supplies CUDA math operations at integration.
pub trait LgaMath {
    fn sqrt(&self, x: f64) -> f64;
    fn hypot(&self, x: f64, y: f64) -> f64;
    fn ln(&self, x: f64) -> f64;
    fn cos(&self, x: f64) -> f64;
    fn sin(&self, x: f64) -> f64;
}

#[derive(Clone, Copy, Debug)]
pub struct LgaMoveConfig {
    pub tournament_size: usize,
    pub crossover_rate: f64,
    pub mutation_rate: f64,
    pub local_search_rate: f64,
    pub translation_sigma_angstrom: f64,
    pub rotation_sigma_rad: f64,
    pub torsion_sigma_rad: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct LgaRootPose {
    pub translation: [f64; 3],
    pub orientation: [f64; 4],
}

#[derive(Clone, Copy, Debug)]
pub struct LgaPoseRef<'a> {
    pub root: LgaRootPose,
    pub torsions: &'a [f64],
}

#[derive(Clone, Copy, Debug)]
pub struct LgaTrial {
    pub parents: [usize; 2],
    pub crossed: bool,
    pub root: LgaRootPose,
    pub score: population_lga::ScoreBranch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LgaTrialError {
    Config,
    Population,
    Pose,
    Geometry,
}

fn valid_rate(rate: f64) -> bool {
    (0.0..=1.0).contains(&rate)
}

impl LgaMoveConfig {
    fn valid(self) -> bool {
        self.tournament_size != 0
            && [
                self.crossover_rate,
                self.mutation_rate,
                self.local_search_rate,
            ]
            .into_iter()
            .all(valid_rate)
            && [
                self.translation_sigma_angstrom,
                self.rotation_sigma_rad,
                self.torsion_sigma_rad,
            ]
            .into_iter()
            .all(|scale| scale.is_finite() && scale >= 0.0)
    }
}

/// Explicit starts use the initialization stream even when pose generation
/// consumed no random draws. Rate zero and rate one still consume one draw.
pub fn plan_seed_score(
    rate: f64,
    draws: &mut impl LgaDraws,
) -> Result<population_lga::ScoreBranch, LgaTrialError> {
    if !valid_rate(rate) {
        return Err(LgaTrialError::Config);
    }
    Ok(score_branch(draws.unit(LgaUnitDraw::SeedLocalSearch), rate))
}

/// Plan one child in logical output-slot order from the same immutable
/// fitness-ordered population. Incoming roots have checked unit quaternions.
/// Scratch torsions may contain a prefix on failure and have no valid owner
/// until this function returns the completed trial.
pub fn plan_trial<'a>(
    population_len: usize,
    config: LgaMoveConfig,
    draws: &mut impl LgaDraws,
    math: &impl LgaMath,
    mut fitness: impl FnMut(usize, usize) -> Ordering,
    pose: impl Fn(usize) -> LgaPoseRef<'a>,
    torsions: &mut [f64],
) -> Result<LgaTrial, LgaTrialError> {
    if !config.valid() {
        return Err(LgaTrialError::Config);
    }

    let mut parent = |parent| {
        let mut ordinal = 0;
        tournament(
            population_len,
            config.tournament_size,
            || {
                let word = draws.tournament_word(parent, ordinal);
                ordinal += 1;
                word
            },
            &mut fitness,
        )
        .ok_or(LgaTrialError::Population)
    };
    let parents = [parent(0)?, parent(1)?];
    let crossed = draws.unit(LgaUnitDraw::CrossoverGate) < config.crossover_rate;
    let left = pose(parents[0]);
    if left.torsions.len() != torsions.len() {
        return Err(LgaTrialError::Pose);
    }
    let mut root = left.root;
    if crossed {
        let right = pose(parents[1]);
        if right.torsions.len() != torsions.len() {
            return Err(LgaTrialError::Pose);
        }
        let (translation, orientation) = crossover_root(
            root.translation,
            root.orientation,
            right.root.translation,
            right.root.orientation,
            draws.unit(LgaUnitDraw::CrossoverRoot),
        );
        root = LgaRootPose {
            translation,
            orientation: normalize(orientation, math)?,
        };
        for (index, ((out, &lhs), &rhs)) in torsions
            .iter_mut()
            .zip(left.torsions)
            .zip(right.torsions)
            .enumerate()
        {
            *out = crossover_torsion(lhs, rhs, draws.unit(LgaUnitDraw::CrossoverTorsion(index)))
                .ok_or(LgaTrialError::Geometry)?;
        }
    } else {
        torsions.copy_from_slice(left.torsions);
    }

    if draws.unit(LgaUnitDraw::MutationGate(LgaGene::Translation)) < config.mutation_rate {
        for (index, coordinate) in root.translation.iter_mut().enumerate() {
            *coordinate += gaussian(draws, math, LgaGene::Translation, index)
                * config.translation_sigma_angstrom;
        }
    }
    if draws.unit(LgaUnitDraw::MutationGate(LgaGene::Rotation)) < config.mutation_rate {
        let omega = core::array::from_fn(|i| {
            gaussian(draws, math, LgaGene::Rotation, i) * config.rotation_sigma_rad
        });
        root.orientation = left_rotate(root.orientation, omega, math)?;
    }
    for (index, torsion) in torsions.iter_mut().enumerate() {
        let gene = LgaGene::Torsion(index);
        if draws.unit(LgaUnitDraw::MutationGate(gene)) < config.mutation_rate {
            *torsion =
                wrap_angle(*torsion + gaussian(draws, math, gene, 0) * config.torsion_sigma_rad)
                    .ok_or(LgaTrialError::Geometry)?;
        }
    }
    if !root
        .translation
        .into_iter()
        .chain(root.orientation)
        .all(f64::is_finite)
        || !torsions.iter().all(|value| value.is_finite())
    {
        return Err(LgaTrialError::Geometry);
    }

    let score = score_branch(
        draws.unit(LgaUnitDraw::ChildLocalSearch),
        config.local_search_rate,
    );
    Ok(LgaTrial {
        parents,
        crossed,
        root,
        score,
    })
}

fn gaussian(
    draws: &mut impl LgaDraws,
    math: &impl LgaMath,
    gene: LgaGene,
    component: usize,
) -> f64 {
    let radius = draws.gaussian_radius(gene, component);
    let angle = draws.unit(LgaUnitDraw::GaussianAngle(gene, component));
    math.sqrt(-2.0 * math.ln(radius)) * math.cos(2.0 * PI * angle)
}

fn normalize(q: [f64; 4], math: &impl LgaMath) -> Result<[f64; 4], LgaTrialError> {
    let [w, x, y, z] = q;
    let scale = w.abs().max(x.abs()).max(y.abs()).max(z.abs());
    if scale == 0.0 || !q.into_iter().all(f64::is_finite) {
        return Err(LgaTrialError::Geometry);
    }
    Ok(normalize_unit(q.map(|value| value / scale), math))
}

fn normalize_unit([w, x, y, z]: [f64; 4], math: &impl LgaMath) -> [f64; 4] {
    let norm = math.sqrt(w * w + x * x + y * y + z * z);
    let q = [w, x, y, z].map(|value| value / norm + 0.0);
    let sign = if q
        .iter()
        .find(|&&value| value != 0.0)
        .is_some_and(|&v| v < 0.0)
    {
        -1.0
    } else {
        1.0
    };
    q.map(|value| value * sign + 0.0)
}

fn left_rotate(
    [w, x, y, z]: [f64; 4],
    [ox, oy, oz]: [f64; 3],
    math: &impl LgaMath,
) -> Result<[f64; 4], LgaTrialError> {
    let phi = math.hypot(math.hypot(ox, oy), oz);
    if !phi.is_finite() {
        return Err(LgaTrialError::Geometry);
    }
    let (real, scale) = if phi < 1e-8 {
        let p = phi * phi;
        (
            1.0 - p / 8.0 + p * p / 384.0,
            0.5 - p / 48.0 + p * p / 3840.0,
        )
    } else {
        (math.cos(phi / 2.0), math.sin(phi / 2.0) / phi)
    };
    let [a, b, c, d] = normalize([real, ox * scale, oy * scale, oz * scale], math)?;
    Ok(normalize_unit(
        [
            a * w - b * x - c * y - d * z,
            a * x + b * w + c * z - d * y,
            a * y - b * z + c * w + d * x,
            a * z + b * y - c * x + d * w,
        ],
        math,
    ))
}
