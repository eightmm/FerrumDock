#![deny(unsafe_code)]

#[allow(dead_code)]
#[path = "../../../device/fd-cuda-kernels/src/population_lga.rs"]
mod population_lga;
#[path = "../../../device/fd-cuda-kernels/src/population_lga_moves.rs"]
mod population_lga_moves;

use std::f64::consts::{PI, TAU};

use fd_core::{wrap_angle_pi, Pose, UnitQuaternion, Vec3};
use fd_optim::lga::LgaConfig;
use fd_optim::mc_search::{derive_stream_rng, Pcg64, RngPhase};
use population_lga::ScoreBranch;
use population_lga_moves::{
    plan_seed_score, plan_trial, LgaDraws, LgaGene, LgaMath, LgaMoveConfig, LgaPoseRef,
    LgaRootPose, LgaTrialError, LgaUnitDraw,
};

const STREAM_DOMAIN: u64 = 0x16A0_0000_0000_0001;

struct HostMath;
impl LgaMath for HostMath {
    fn sqrt(&self, x: f64) -> f64 {
        x.sqrt()
    }
    fn hypot(&self, x: f64, y: f64) -> f64 {
        x.hypot(y)
    }
    fn ln(&self, x: f64) -> f64 {
        x.ln()
    }
    fn cos(&self, x: f64) -> f64 {
        x.cos()
    }
    fn sin(&self, x: f64) -> f64 {
        x.sin()
    }
}

#[derive(Debug, Eq, PartialEq)]
enum Draw {
    Word(usize, usize, u64),
    Unit(LgaUnitDraw, u64),
    Radius(LgaGene, usize, u64),
}

struct Streams {
    selection: Pcg64,
    value: Pcg64,
    acceptance: Pcg64,
    initialization: Pcg64,
    trace: Vec<Draw>,
}

impl Streams {
    fn fresh(seed: u64, slot: usize, generation: usize) -> Self {
        let stream =
            |phase| derive_stream_rng(seed, 0x2345 ^ STREAM_DOMAIN, slot, phase, generation, 0);
        Self {
            selection: stream(RngPhase::MoveSelection),
            value: stream(RngPhase::MoveValue),
            acceptance: stream(RngPhase::Acceptance),
            initialization: stream(RngPhase::Initialization),
            trace: Vec::new(),
        }
    }
}

impl LgaDraws for Streams {
    fn tournament_word(&mut self, parent: usize, draw: usize) -> u64 {
        let value = self.selection.next_u64();
        self.trace.push(Draw::Word(parent, draw, value));
        value
    }

    fn unit(&mut self, intent: LgaUnitDraw) -> f64 {
        let source = match intent {
            LgaUnitDraw::CrossoverGate => &mut self.selection,
            LgaUnitDraw::ChildLocalSearch => &mut self.acceptance,
            LgaUnitDraw::SeedLocalSearch => &mut self.initialization,
            _ => &mut self.value,
        };
        let value = source.next_f64_unit();
        self.trace.push(Draw::Unit(intent, value.to_bits()));
        value
    }

    fn gaussian_radius(&mut self, gene: LgaGene, component: usize) -> f64 {
        let value = self.value.next_f64_open01();
        self.trace
            .push(Draw::Radius(gene, component, value.to_bits()));
        value
    }
}

fn config(config: &LgaConfig) -> LgaMoveConfig {
    LgaMoveConfig {
        tournament_size: config.tournament_size,
        crossover_rate: config.crossover_rate,
        mutation_rate: config.mutation_rate,
        local_search_rate: config.local_search_rate,
        translation_sigma_angstrom: config.translation_sigma_angstrom,
        rotation_sigma_rad: config.rotation_sigma_rad,
        torsion_sigma_rad: config.torsion_sigma_rad,
    }
}

fn view(pose: &Pose) -> LgaPoseRef<'_> {
    LgaPoseRef {
        root: LgaRootPose {
            translation: [pose.translation.x, pose.translation.y, pose.translation.z],
            orientation: pose.orientation.as_array(),
        },
        torsions: &pose.torsions,
    }
}

/// Direct host oracle of fd-optim's private operators, using fd-core for all
/// geometry and the real phase-keyed CPU RNG for the numbered draw stream.
fn cpu_trial(
    population: &[Pose],
    cfg: &LgaConfig,
    rng: &mut Streams,
) -> ([usize; 2], bool, Pose, bool) {
    let mut pick = |parent| {
        (0..cfg.tournament_size)
            .map(|ordinal| {
                (rng.tournament_word(parent, ordinal) % population.len() as u64) as usize
            })
            .min()
            .unwrap()
    };
    let parents = [pick(0), pick(1)];
    let [left, right] = parents.map(|index| &population[index]);
    let crossed = rng.unit(LgaUnitDraw::CrossoverGate) < cfg.crossover_rate;
    let mut child = left.clone();
    if crossed {
        let t = rng.unit(LgaUnitDraw::CrossoverRoot);
        let a = left.orientation.as_array();
        let mut b = right.orientation.as_array();
        if a.iter().zip(&b).map(|(x, y)| x * y).sum::<f64>() < 0.0 {
            b = b.map(|v| -v);
        }
        let [w, x, y, z] = core::array::from_fn(|i| (1.0 - t) * a[i] + t * b[i]);
        child.orientation = UnitQuaternion::new_normalized(w, x, y, z).unwrap();
        child.translation = left.translation * (1.0 - t) + right.translation * t;
        for (index, ((out, &a), &b)) in child
            .torsions
            .iter_mut()
            .zip(&left.torsions)
            .zip(&right.torsions)
            .enumerate()
        {
            let s = rng.unit(LgaUnitDraw::CrossoverTorsion(index));
            *out = wrap_angle_pi(a + s * wrap_angle_pi(b - a).unwrap()).unwrap();
        }
    }
    let normal = |rng: &mut Streams, gene, i| {
        let a = rng.gaussian_radius(gene, i);
        let b = rng.unit(LgaUnitDraw::GaussianAngle(gene, i));
        (-2.0 * a.ln()).sqrt() * (TAU * b).cos()
    };
    let vector = |rng: &mut Streams, gene| {
        Vec3::new(
            normal(rng, gene, 0),
            normal(rng, gene, 1),
            normal(rng, gene, 2),
        )
    };
    if rng.unit(LgaUnitDraw::MutationGate(LgaGene::Translation)) < cfg.mutation_rate {
        child.translation =
            child.translation + vector(rng, LgaGene::Translation) * cfg.translation_sigma_angstrom;
    }
    if rng.unit(LgaUnitDraw::MutationGate(LgaGene::Rotation)) < cfg.mutation_rate {
        child.orientation = UnitQuaternion::from_rotation_vector(
            vector(rng, LgaGene::Rotation) * cfg.rotation_sigma_rad,
        )
        .unwrap()
        .mul(child.orientation);
    }
    for (index, value) in child.torsions.iter_mut().enumerate() {
        let gene = LgaGene::Torsion(index);
        if rng.unit(LgaUnitDraw::MutationGate(gene)) < cfg.mutation_rate {
            *value = wrap_angle_pi(*value + normal(rng, gene, 0) * cfg.torsion_sigma_rad).unwrap();
        }
    }
    let local = rng.unit(LgaUnitDraw::ChildLocalSearch) < cfg.local_search_rate;
    (parents, crossed, child, local)
}

#[test]
fn proposal_geometry_and_draw_receipts_match_cpu_streams() {
    let mut local = [0; 2];
    let mut trials = [0; 2];
    for torsion_count in [0, 4] {
        let population: Vec<_> = (0..3)
            .map(|i| {
                let x = i as f64;
                Pose {
                    translation: Vec3::new(x + 1.0, -x, x - 0.5),
                    orientation: UnitQuaternion::from_rotation_vector(Vec3::new(
                        1.0 - x,
                        -2.6 * (x - 1.0),
                        0.3,
                    ))
                    .unwrap(),
                    torsions: [PI - 0.04, -PI + 0.02, PI / 2.0, -PI / 2.0]
                        .into_iter()
                        .take(torsion_count)
                        .map(|t| if i % 2 == 0 { t } else { -t })
                        .collect(),
                }
            })
            .collect();

        for (crossover_rate, mutation_rate, scale) in [
            (0.8, 0.3, 1.0),
            (0.0, 0.0, 1.0),
            (1.0, 1.0, 1.0),
            (1.0, 1.0, 0.0),
        ] {
            for (rate_index, local_search_rate) in [0.25, 1.0].into_iter().enumerate() {
                let cfg = LgaConfig {
                    tournament_size: 4,
                    crossover_rate,
                    mutation_rate,
                    local_search_rate,
                    translation_sigma_angstrom: scale,
                    rotation_sigma_rad: 0.5 * scale,
                    torsion_sigma_rad: 0.8 * scale,
                    ..LgaConfig::default()
                };
                for seed in 0..32 {
                    let mut device = Streams::fresh(seed, 2, 7);
                    let mut cpu = Streams::fresh(seed, 2, 7);
                    let (parents, crossed, expected, use_local) =
                        cpu_trial(&population, &cfg, &mut cpu);
                    let mut torsions = vec![f64::NAN; torsion_count];
                    let proposal = plan_trial(
                        population.len(),
                        config(&cfg),
                        &mut device,
                        &HostMath,
                        |a, b| a.cmp(&b),
                        |index| view(&population[index]),
                        &mut torsions,
                    )
                    .unwrap();
                    assert_eq!(device.trace, cpu.trace);
                    assert_eq!((proposal.parents, proposal.crossed), (parents, crossed));
                    assert_eq!(proposal.root.translation, view(&expected).root.translation);
                    assert_eq!(proposal.root.orientation, expected.orientation.as_array());
                    assert_eq!(torsions, expected.torsions);
                    assert!(torsions.iter().all(|&angle| -PI < angle && angle <= PI));
                    assert_eq!(proposal.score == ScoreBranch::LocalSearch, use_local);
                    trials[rate_index] += 1;
                    local[rate_index] += usize::from(use_local);
                    if crossover_rate == 0.0 && mutation_rate == 0.0 {
                        assert_eq!(device.trace.len(), 12 + torsion_count);
                    }
                }
            }
        }
    }
    assert!(local[0] > 0 && local[0] < trials[0]);
    assert_eq!(local[1], trials[1]);
}

#[test]
fn explicit_seed_routes_on_initialization_stream_even_at_rate_endpoints() {
    for rate in [0.0, 0.25, 1.0] {
        let mut draws = Streams::fresh(23, 4, 0);
        let mut expected = draws.initialization.clone();
        let draw = expected.next_f64_unit();
        let branch = plan_seed_score(rate, &mut draws).unwrap();
        assert_eq!(
            draws.trace,
            vec![Draw::Unit(LgaUnitDraw::SeedLocalSearch, draw.to_bits())]
        );
        assert_eq!(branch == ScoreBranch::LocalSearch, draw < rate);
        assert_eq!(draws.initialization, expected);
    }
}

#[test]
fn invalid_geometry_never_draws_an_evaluation_branch() {
    let cfg = LgaConfig {
        crossover_rate: 1.0,
        ..LgaConfig::default()
    };
    let invalid = Pose {
        torsions: vec![f64::INFINITY],
        ..Pose::identity(0)
    };
    let mut buffer = [0.0];
    let mut draws = Streams::fresh(1, 0, 0);
    let result = plan_trial(
        1,
        config(&cfg),
        &mut draws,
        &HostMath,
        |a, b| a.cmp(&b),
        |_| view(&invalid),
        &mut buffer,
    );
    assert!(matches!(result, Err(LgaTrialError::Geometry)));
    assert!(matches!(
        draws.trace.last(),
        Some(Draw::Unit(LgaUnitDraw::CrossoverTorsion(0), _))
    ));
}
