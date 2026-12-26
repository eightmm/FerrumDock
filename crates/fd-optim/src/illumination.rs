//! Bounded CPU research search with one objective call per candidate.
use crate::mc_search::{Pcg64, SearchBoxBounds};
use fd_core::{wrap_angle_pi, EvalError, Pose, Vec3};
use std::{collections::BTreeMap, f64::consts::PI};

#[derive(Clone, Debug, PartialEq)]
pub struct Elite {
    pub pose: Pose,
    pub energy: f64,
}

/// Sparse descriptor grid. Center is the receptor-frame root anchor
/// (reference anchor + pose translation); orientation uses the principal
/// rotation vector, and each torsion has its own periodic bin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid {
    pub bounds: SearchBoxBounds,
    pub reference_anchor: Vec3,
    pub center_bins: u16,
    pub orientation_bins: u16,
    pub torsion_bins: u16,
}

impl Grid {
    fn corners(&self) -> Result<(Vec3, Vec3), EvalError> {
        let lo = self.bounds.min_corner() - self.reference_anchor;
        let hi = self.bounds.max_corner() - self.reference_anchor;
        if !lo.is_finite()
            || !hi.is_finite()
            || !(hi - lo).is_finite()
            || lo.x >= hi.x
            || lo.y >= hi.y
            || lo.z >= hi.z
            || [self.center_bins, self.orientation_bins, self.torsion_bins].contains(&0)
            || self.bounds.validate().is_err()
        {
            return Err(EvalError::InvalidInput("invalid illumination grid"));
        }
        Ok((lo, hi))
    }

    pub fn cell(&self, pose: &Pose) -> Result<Vec<u16>, EvalError> {
        let (lo, hi) = self.corners()?;
        pose.validate()?;
        let t = pose.translation;
        if t.x < lo.x || t.x > hi.x || t.y < lo.y || t.y > hi.y || t.z < lo.z || t.z > hi.z {
            return Err(EvalError::OutOfDomain("illumination center outside grid"));
        }
        let bin = |x: f64, n: u16| ((x * f64::from(n)) as u16).min(n - 1);
        let angle_bin = |x: f64, n| bin((x + PI) / (2.0 * PI), n);
        let r = pose.orientation.to_rotation_vector();
        let mut key = vec![
            bin((t.x - lo.x) / (hi.x - lo.x), self.center_bins),
            bin((t.y - lo.y) / (hi.y - lo.y), self.center_bins),
            bin((t.z - lo.z) / (hi.z - lo.z), self.center_bins),
            angle_bin(r.x, self.orientation_bins),
            angle_bin(r.y, self.orientation_bins),
            angle_bin(r.z, self.orientation_bins),
        ];
        for &a in &pose.torsions {
            // The seam belongs to the same bin for either representation.
            let a = wrap_angle_pi(a)?;
            key.push(angle_bin(if a == PI { -PI } else { a }, self.torsion_bins));
        }
        Ok(key)
    }
}

/// One elite per occupied cell; on capacity overflow a new cell replaces
/// the worst elite only if its energy is lower. Ties retain earlier elites.
#[derive(Clone, Debug, PartialEq)]
pub struct Archive {
    grid: Grid,
    capacity: usize,
    torsions: usize,
    cells: BTreeMap<Vec<u16>, Elite>,
}

impl Archive {
    pub fn new(grid: Grid, capacity: usize, torsions: usize) -> Result<Self, EvalError> {
        grid.corners()?;
        if capacity == 0 {
            return Err(EvalError::InvalidInput("zero archive capacity"));
        }
        Ok(Self {
            grid,
            capacity,
            torsions,
            cells: BTreeMap::new(),
        })
    }

    pub fn elites(&self) -> impl ExactSizeIterator<Item = &Elite> {
        self.cells.values()
    }

    pub fn insert(&mut self, elite: Elite) -> Result<bool, EvalError> {
        if elite.pose.torsions.len() != self.torsions || !elite.energy.is_finite() {
            return Err(EvalError::InvalidInput("invalid archive elite"));
        }
        let key = self.grid.cell(&elite.pose)?;
        if let Some(old) = self.cells.get(&key) {
            if elite.energy >= old.energy {
                return Ok(false);
            }
        } else if self.cells.len() == self.capacity {
            let (worst_key, worst) = self
                .cells
                .iter()
                .max_by(|a, b| a.1.energy.total_cmp(&b.1.energy))
                .unwrap();
            if elite.energy >= worst.energy {
                return Ok(false);
            }
            let worst_key = worst_key.clone();
            self.cells.remove(&worst_key);
        }
        self.cells.insert(key, elite);
        Ok(true)
    }
}

fn index(rng: &mut Pcg64, n: usize) -> usize {
    (rng.next_u64() % n as u64) as usize
}

/// DE/rand/1/bin with three distinct donors, excluding the target slot.
/// Differences and crossover use the pose tangent chart (world-frame SO(3),
/// shortest torsion arcs). Caller supplies an immutable generation snapshot.
pub fn differential_trial(
    population: &[Elite],
    target: usize,
    factor: f64,
    crossover: f64,
    rng: &mut Pcg64,
) -> Result<Pose, EvalError> {
    if population.len() < 4
        || target >= population.len()
        || !(0.0..=2.0).contains(&factor)
        || !(0.0..=1.0).contains(&crossover)
    {
        return Err(EvalError::InvalidInput(
            "invalid differential evolution parameters",
        ));
    }
    // Sample without replacement by mapping ranks past excluded slots.
    let mut excluded = vec![target];
    let mut donors = Vec::with_capacity(3);
    for _ in 0..3 {
        let mut i = index(rng, population.len() - excluded.len());
        for &j in &excluded {
            if i >= j {
                i += 1;
            }
        }
        donors.push(i);
        excluded.push(i);
        excluded.sort_unstable();
    }
    let [a, b, c] = [donors[0], donors[1], donors[2]].map(|i| &population[i].pose);
    let difference = Pose::tangent_displacement(c, b)?;
    let mutant = a.retract(&difference.iter().map(|x| x * factor).collect::<Vec<_>>())?;
    let base = &population[target].pose;
    let mut delta = Pose::tangent_displacement(base, &mutant)?;
    let forced = index(rng, delta.len());
    for (i, d) in delta.iter_mut().enumerate() {
        if i != forced && rng.next_f64_unit() >= crossover {
            *d = 0.0;
        }
    }
    base.retract(&delta)
}

/// MAP-Elites perturbation, using uniform translation/rotation balls and
/// independent uniform periodic torsion increments.
pub fn map_trial(parent: &Pose, steps: [f64; 3], rng: &mut Pcg64) -> Result<Pose, EvalError> {
    if steps.iter().any(|x| !x.is_finite() || *x < 0.0) {
        return Err(EvalError::InvalidInput(
            "invalid illumination mutation steps",
        ));
    }
    let t = rng.uniform_ball(steps[0]);
    let r = rng.uniform_ball(steps[1]);
    let mut delta = vec![t.x, t.y, t.z, r.x, r.y, r.z];
    delta.extend(
        parent
            .torsions
            .iter()
            .map(|_| rng.uniform_range(-1.0, 1.0) * steps[2]),
    );
    parent.retract(&delta)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    MapElites,
    DifferentialEvolution,
    Combined,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub method: Method,
    pub grid: Grid,
    pub capacity: usize,
    pub evaluations: usize,
    pub seed: u64,
    pub steps: [f64; 3],
    pub differential_factor: f64,
    pub crossover: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ResultSet {
    pub best: Elite,
    pub archive: Archive,
    pub population: Vec<Elite>,
    pub evaluations: usize,
}

/// Initial poses define population width, and count toward the budget.
/// Combined search alternates archive mutations with DE trials; both compete
/// with the corresponding population member and populate the archive.
/// Each generation reads frozen parents; the final generation may be partial.
/// Trials are clamped to the root-anchor box before evaluation. The callback
/// must return the objective at exactly the supplied pose; errors abort search.
pub fn run(
    cfg: &Config,
    initial: &[Pose],
    mut evaluate: impl FnMut(&Pose) -> Result<f64, EvalError>,
) -> Result<ResultSet, EvalError> {
    let (lo, hi) = cfg.grid.corners()?;
    if initial.is_empty()
        || initial.len() > cfg.evaluations
        || (cfg.method != Method::MapElites && initial.len() < 4)
        || !(0.0..=2.0).contains(&cfg.differential_factor)
        || !(0.0..=1.0).contains(&cfg.crossover)
        || cfg.steps.iter().any(|x| !x.is_finite() || *x < 0.0)
    {
        return Err(EvalError::InvalidInput(
            "invalid illumination configuration",
        ));
    }
    let torsions = initial[0].torsions.len();
    let mut archive = Archive::new(cfg.grid, cfg.capacity, torsions)?;
    for p in initial {
        if p.torsions.len() != torsions {
            return Err(EvalError::InvalidInput("inconsistent torsion count"));
        }
        cfg.grid.cell(p)?;
    }
    let mut score = |pose: Pose| -> Result<Elite, EvalError> {
        let energy = evaluate(&pose)?;
        if !energy.is_finite() {
            return Err(EvalError::NonFinite("illumination energy"));
        }
        Ok(Elite { pose, energy })
    };
    let mut population = Vec::with_capacity(initial.len());
    for p in initial {
        let elite = score(p.clone())?;
        archive.insert(elite.clone())?;
        population.push(elite);
    }
    let mut rng = Pcg64::from_splitmix(cfg.seed, 0x494c_4c55_4d49_4e41);
    let mut evaluations = initial.len();
    let mut generation = 0usize;
    while evaluations < cfg.evaluations {
        let parents = population.clone();
        let map: Vec<_> = archive.elites().cloned().collect();
        for (target, slot) in population
            .iter_mut()
            .take(cfg.evaluations - evaluations)
            .enumerate()
        {
            let de = cfg.method == Method::DifferentialEvolution
                || (cfg.method == Method::Combined && target % 2 == generation % 2);
            let mut trial = if de {
                differential_trial(
                    &parents,
                    target,
                    cfg.differential_factor,
                    cfg.crossover,
                    &mut rng,
                )?
            } else {
                map_trial(&map[index(&mut rng, map.len())].pose, cfg.steps, &mut rng)?
            };
            let t = trial.translation;
            trial.translation = Vec3::new(
                t.x.clamp(lo.x, hi.x),
                t.y.clamp(lo.y, hi.y),
                t.z.clamp(lo.z, hi.z),
            );
            let elite = score(trial)?;
            evaluations += 1;
            archive.insert(elite.clone())?;
            if elite.energy < slot.energy {
                *slot = elite;
            }
        }
        generation += 1;
    }
    let best = archive
        .elites()
        .min_by(|a, b| a.energy.total_cmp(&b.energy))
        .unwrap()
        .clone();
    Ok(ResultSet {
        best,
        archive,
        population,
        evaluations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Config {
        Config {
            method: Method::Combined,
            grid: Grid {
                bounds: SearchBoxBounds::new(Vec3::new(10.0, 0.0, 0.0), Vec3::new(8.0, 8.0, 8.0))
                    .unwrap(),
                reference_anchor: Vec3::new(10.0, 0.0, 0.0),
                center_bins: 4,
                orientation_bins: 4,
                torsion_bins: 8,
            },
            capacity: 3,
            evaluations: 19,
            seed: 42,
            steps: [1.0, 0.5, 0.8],
            differential_factor: 0.7,
            crossover: 0.8,
        }
    }

    #[test]
    fn exact_budget_replay_and_best() {
        let initial: Vec<_> = (0..4)
            .map(|i| {
                let mut p = Pose::identity(1);
                p.translation.x = f64::from(i);
                p
            })
            .collect();
        for method in [
            Method::MapElites,
            Method::DifferentialEvolution,
            Method::Combined,
        ] {
            let cfg = Config { method, ..config() };
            let run_once = || {
                let mut count = 0;
                let mut best = f64::INFINITY;
                let result = run(&cfg, &initial, |p| {
                    count += 1;
                    let energy = (p.translation.x - 0.7).abs();
                    best = best.min(energy);
                    Ok(energy)
                })
                .unwrap();
                assert_eq!(count, cfg.evaluations);
                assert_eq!(result.evaluations, count);
                assert_eq!(best, result.best.energy);
                assert!(result.archive.elites().len() <= cfg.capacity);
                result
            };
            assert_eq!(run_once(), run_once());
        }
    }

    #[test]
    fn periodic_cells_and_invalid_inputs() {
        let cfg = config();
        let mut p = Pose::identity(1);
        p.torsions[0] = PI;
        let key = cfg.grid.cell(&p).unwrap();
        p.torsions[0] = -PI;
        assert_eq!(cfg.grid.cell(&p).unwrap(), key);
        assert!(run(&cfg, &[p.clone()], |_| panic!("invalid initial population")).is_err());
        assert!(run(&cfg, &[p.clone(), p.clone(), p.clone(), p], |_| Ok(
            f64::NAN
        ))
        .is_err());
    }
}
