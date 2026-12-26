//! Research control for a single flexible ligand and a rigid receptor.
//! Targets Linux GCC Vina 1.2.7 RNG decisions, not bitwise FP trajectories.
mod stream;
mod strips;
use super::{apply_inverse_update, dot, matrix_vector, reset_identity};
use fd_core::{EvalError, Pose, UnitQuaternion, Vec3};
use fd_scoring::vina127::{Evaluation, Reference, Stage, MAX_CHAINS_PER_SEARCH};
use std::f64::consts::PI;
use stream::Stream;

#[derive(Clone)]
pub struct Minimum {
    pub pose: Pose,
    pub eval: Evaluation,
}
#[derive(Default, Debug, PartialEq, Eq)]
pub struct Work {
    pub proposals: usize,
    pub accepted: usize,
    pub extra_solves: usize,
    pub search_calls: usize,
    pub refinement_calls: usize,
    pub score_calls: usize,
}

pub fn steps(atoms: usize, torsions: usize) -> Result<(usize, usize), EvalError> {
    if atoms == 0 || atoms > 1024 || torsions > 64 {
        return Err(EvalError::InvalidInput("unsupported reference dimensions"));
    }
    Ok((105 * (50 + atoms + 10 * (6 + torsions)), (25 + atoms) / 3))
}

// Upstream uses incremental rigid rotations, not opt00's fixed chart. Keep
// the legacy line search and initial scaling local to this reference lane.
// In the upstream chart keep the absolute origin throughout every trial.
// Convert only at public boundaries, not between accepted BFGS/MC steps.
fn search_pivot(model: &Reference<'_>) -> Vec3 {
    if model.cpp_atom_ranks().is_some() {
        Vec3::ZERO
    } else {
        model.system().kinematics.pivot_ref()
    }
}
fn solve(
    model: &Reference<'_>,
    pose: Pose,
    stage: Stage,
    limit: usize,
    calls: &mut usize,
) -> Result<Minimum, EvalError> {
    let n = pose.dof();
    *calls += 1;
    let mut eval = Evaluation::default();
    model.evaluate_search_into(&pose, stage, &mut eval)?;
    let start = Minimum { pose, eval };
    let mut storage = vec![0.; n * (n + 4)];
    let (h, rest) = storage.split_at_mut(n * n);
    let (p, rest) = rest.split_at_mut(n);
    let (hy, rest) = rest.split_at_mut(n);
    let (s, y) = rest.split_at_mut(n);
    reset_identity(h, n);
    let mut state = start.clone();
    let mut next = Minimum {
        pose: Pose::identity(n - 6),
        eval: Evaluation::default(),
    };
    for step in 0..limit {
        let g = &state.eval.search_derivative;
        if step == 0 {
            p.copy_from_slice(g);
        } else {
            matrix_vector(h, g, p, n);
        }
        for v in p.iter_mut() {
            *v = -*v;
        }
        let pg = dot(p, g);
        let mut alpha = 1.;
        let mut tries = 0;
        loop {
            for (v, d) in s.iter_mut().zip(p.iter()) {
                *v = alpha * d;
            }
            if model.cpp_order() {
                use fd_scoring::vina127::frames::angle;
                let pivot = search_pivot(model);
                next.pose.translation =
                    (pivot + state.pose.translation + Vec3::new(s[0], s[1], s[2])) - pivot;
                next.pose.orientation =
                    increment(state.pose.orientation, Vec3::new(s[3], s[4], s[5]))?;
                next.pose.torsions.clear();
                next.pose.torsions.extend(
                    state
                        .pose
                        .torsions
                        .iter()
                        .zip(&s[6..])
                        .map(|(t, d)| angle(t + angle(*d))),
                );
            } else {
                state.pose.retract_into(s, &mut next.pose)?;
            }
            *calls += 1;
            model.evaluate_search_into(&next.pose, stage, &mut next.eval)?;
            tries += 1;
            if next.eval.total() - state.eval.total() < 1e-4 * alpha * pg {
                break;
            }
            alpha *= 0.5;
            if tries == 10 {
                // Upstream returns the last trial but the halved update scale.
                for v in s.iter_mut() {
                    *v *= 0.5;
                }
                break;
            }
        }
        if step + 1 == limit || dot(g, g) < 1e-10 {
            state = next;
            break;
        }
        for ((v, a), b) in y.iter_mut().zip(&next.eval.search_derivative).zip(g) {
            *v = a - b;
        }
        let ys = if model.cpp_order() {
            alpha * dot(y, p)
        } else {
            dot(y, s)
        };
        let yy = if step == 0 { dot(y, y) } else { 0. };
        if yy > f64::EPSILON {
            for i in 0..n {
                h[i * n + i] = ys / yy;
            }
        }
        if ys >= f64::EPSILON {
            if model.cpp_order() {
                // bfgs.h updates only the upper triangle and uses p, not s.
                matrix_vector(h, y, hy, n);
                let r = 1. / ys;
                let factor = alpha * alpha * (r * r * dot(y, hy) + r);
                for i in 0..n {
                    for j in i..n {
                        let dv = alpha * r * (-hy[i] * p[j] - hy[j] * p[i]) + factor * p[i] * p[j];
                        h[i * n + j] += dv;
                        h[j * n + i] = h[i * n + j];
                    }
                }
            } else {
                apply_inverse_update(h, s, y, hy, n, ys);
            }
        }
        std::mem::swap(&mut state, &mut next);
    }
    Ok(if state.eval.total() > start.eval.total() {
        start
    } else {
        state
    })
}

/// Like Vina.optimize(), minimize against maps, then report a direct score.
pub fn optimize(model: &Reference<'_>, mut pose: Pose) -> Result<(Minimum, usize), EvalError> {
    let kin = &model.system().kinematics;
    let (_, local) = steps(kin.reference_coords().len(), kin.joints().len())?;
    if pose.torsions.len() != kin.joints().len() {
        return Err(EvalError::InvalidInput("wrong reference torsion count"));
    }
    let mut calls = 0;
    if model.cpp_atom_ranks().is_some() {
        pose.translation = kin.pivot_ref() + pose.translation;
    }
    for _ in 0..5 {
        let m = solve(model, pose, Stage::Save, local, &mut calls)?;
        pose = m.pose;
        if m.eval.penalty == 0. {
            break;
        }
    }
    let mut eval = Evaluation::default();
    model.evaluate_search_into(&pose, Stage::DirectScore, &mut eval)?;
    if model.cpp_atom_ranks().is_some() {
        pose.translation = pose.translation - kin.pivot_ref();
    }
    if eval.penalty > 0. {
        return Err(EvalError::InvalidInput("optimized pose outside box"));
    }
    Ok((Minimum { pose, eval }, calls))
}

fn retain(bank: &mut Vec<Minimum>, trial: Minimum, heavy: &[usize], cutoff: f64) {
    let closest = bank
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let d = heavy
                .iter()
                .map(|&a| (m.eval.coords[a] - trial.eval.coords[a]).norm_sq())
                .sum::<f64>();
            (i, d)
        })
        .min_by(|a, b| a.1.total_cmp(&b.1));
    if let Some((i, _)) = closest.filter(|(_, d)| *d < cutoff * cutoff * heavy.len() as f64) {
        if trial.eval.total() >= bank[i].eval.total() {
            return;
        }
        bank[i] = trial;
    } else {
        bank.push(trial);
    }
    bank.sort_by(|a, b| a.eval.total().total_cmp(&b.eval.total()));
    bank.truncate(9);
}
fn increment(q: UnitQuaternion, v: Vec3) -> Result<UnitQuaternion, EvalError> {
    let a = v.norm_sq().sqrt();
    if a <= f64::EPSILON {
        return Ok(q);
    }
    UnitQuaternion::from_unit_components(fd_scoring::vina127::frames::rotate(
        q.as_array(),
        v * (1. / a),
        a,
    ))
}
fn mutate(
    mut p: Pose,
    rng: &mut Stream,
    radius: f64,
    pivot: Option<Vec3>,
) -> Result<Pose, EvalError> {
    let choice = rng.index(2 + p.torsions.len() as u32) as usize;
    match choice {
        0 => {
            let o = pivot.unwrap_or(Vec3::ZERO);
            p.translation = (o + p.translation + rng.ball(2.)) - o;
        }
        1 if pivot.is_some() && radius > f64::EPSILON => {
            p.orientation = increment(p.orientation, rng.ball(2. / radius))?
        }
        1 if radius > f64::EPSILON => {
            p.orientation =
                UnitQuaternion::from_rotation_vector(rng.ball(2. / radius))?.mul(p.orientation)
        }
        1 => (),
        i => p.torsions[i - 2] = rng.range(-PI, PI),
    }
    Ok(p)
}

fn initial(model: &Reference<'_>, master: &mut Stream) -> Result<(Pose, Stream), EvalError> {
    let sys = model.system();
    let lo = sys.search_box.min_corner();
    let hi = sys.search_box.max_corner();
    let mut rng = Stream::new(master.index(1_000_001));
    let pose = Pose {
        translation: Vec3::new(
            rng.range(lo.x, hi.x),
            rng.range(lo.y, hi.y),
            rng.range(lo.z, hi.z),
        ) - search_pivot(model),
        orientation: rng.orientation(model.cpp_order())?,
        torsions: (0..sys.kinematics.joints().len())
            .map(|_| rng.range(-PI, PI))
            .collect(),
    };
    Ok((pose, rng))
}

/// Initial poses and next-word aligned MT snapshots, in serial chain order.
pub fn resident_starts(
    model: &Reference<'_>,
    seed: u64,
    chains: usize,
) -> Result<Vec<(Pose, [u32; 624])>, EvalError> {
    if model.cpp_order()
        || !(1..=MAX_CHAINS_PER_SEARCH).contains(&chains)
        || !(1..=i32::MAX as u64).contains(&seed)
    {
        return Err(EvalError::InvalidInput("invalid Vina stream specification"));
    }
    let mut master = Stream::new(seed as u32);
    (0..chains)
        .map(|_| {
            let (p, r) = initial(model, &mut master)?;
            Ok((p, r.checkpoint()))
        })
        .collect()
}

/// `None` uses the full size heuristic. Explicit shortened runs are probes only.
pub fn search(
    model: &Reference<'_>,
    heavy: &[usize],
    seed: u64,
    chains: usize,
    probe_steps: Option<usize>,
) -> Result<(Vec<Minimum>, Work), EvalError> {
    search_observed(model, heavy, seed, chains, probe_steps, |_, _, _, _, _| {})
}

/// Trace a bounded prefix per chain without changing work or RNG state.
/// Pose translations are relative to the kinematic pivot.
pub fn search_observed(
    model: &Reference<'_>,
    heavy: &[usize],
    seed: u64,
    chains: usize,
    probe_steps: Option<usize>,
    observe: impl FnMut(&str, usize, usize, &Pose, f64),
) -> Result<(Vec<Minimum>, Work), EvalError> {
    search_inner(model, heavy, seed, chains, probe_steps, 1, observe)
}

/// Independent CPU chains. Allocate starts and merge results in serial order,
/// irrespective of worker completion order. Never shares CUDA sampler handles.
pub fn search_parallel(
    model: &Reference<'_>,
    heavy: &[usize],
    seed: u64,
    chains: usize,
    probe_steps: Option<usize>,
    workers: usize,
) -> Result<(Vec<Minimum>, Work), EvalError> {
    if !(1..=64).contains(&workers) {
        return Err(EvalError::InvalidInput("Vina search needs 1..64 workers"));
    }
    search_inner(
        model,
        heavy,
        seed,
        chains,
        probe_steps,
        workers,
        |_, _, _, _, _| {},
    )
}
fn search_inner(
    model: &Reference<'_>,
    heavy: &[usize],
    seed: u64,
    chains: usize,
    probe_steps: Option<usize>,
    workers: usize,
    mut observe: impl FnMut(&str, usize, usize, &Pose, f64),
) -> Result<(Vec<Minimum>, Work), EvalError> {
    let sys = model.system();
    let kin = &sys.kinematics;
    let xyz = kin.reference_coords();
    let nt = kin.joints().len();
    let (global, local) = steps(xyz.len(), nt)?;
    if !(1..=MAX_CHAINS_PER_SEARCH).contains(&chains)
        || heavy.is_empty()
        || heavy.iter().any(|&i| i >= xyz.len())
        || heavy.windows(2).any(|w| w[0] >= w[1])
        || probe_steps.is_some_and(|p| p == 0 || p > global)
    {
        return Err(EvalError::InvalidInput("invalid Vina reference search"));
    }
    let mut ordered;
    let heavy = if let Some(rank) = model.cpp_atom_ranks() {
        ordered = heavy.to_vec();
        ordered.sort_unstable_by_key(|&i| rank[i]);
        &ordered[..]
    } else {
        heavy
    };
    let mut output = Vec::new();
    let mut work = Work::default();
    let mut merge = |(bank, w): (Vec<Minimum>, Work)| {
        for m in bank {
            retain(&mut output, m, heavy, 2.);
        }
        work.search_calls += w.search_calls;
        work.proposals += w.proposals;
        work.accepted += w.accepted;
        work.extra_solves += w.extra_solves;
    };
    if !(1..=i32::MAX as u64).contains(&seed) {
        return Err(EvalError::InvalidInput(
            "reference requires a positive signed 32-bit seed",
        ));
    }
    let mut master = Stream::new(seed as u32);
    let limits = (probe_steps.unwrap_or(global), local);
    if workers == 1 {
        for chain in 0..chains {
            merge(run_chain(
                model,
                heavy,
                initial(model, &mut master)?,
                limits,
                |label, calls, p, e| {
                    if model.cpp_atom_ranks().is_some() {
                        let mut relative = p.clone();
                        relative.translation = relative.translation - kin.pivot_ref();
                        observe(label, chain, calls, &relative, e);
                    } else {
                        observe(label, chain, calls, p, e)
                    }
                },
            )?);
        }
    } else {
        std::thread::scope(|scope| -> Result<(), EvalError> {
            let mut handles = Vec::new();
            for first in (0..chains).step_by(chains.div_ceil(workers)) {
                let cpu = model.cpu_worker()?;
                let starts = (first..chains.min(first + chains.div_ceil(workers)))
                    .map(|_| initial(model, &mut master))
                    .collect::<Result<Vec<_>, _>>()?;
                handles.push(
                    std::thread::Builder::new()
                        .spawn_scoped(scope, move || {
                            let worker = cpu();
                            starts
                                .into_iter()
                                .map(|s| run_chain(&worker, heavy, s, limits, |_, _, _, _| {}))
                                .collect::<Result<Vec<_>, _>>()
                        })
                        .map_err(|_| EvalError::InvalidInput("CPU chain worker unavailable"))?,
                );
            }
            for handle in handles {
                for result in handle
                    .join()
                    .map_err(|_| EvalError::InvalidInput("CPU chain worker failed"))??
                {
                    merge(result);
                }
            }
            Ok(())
        })?;
    }
    finish(model, heavy, output, work)
}
fn run_chain(
    model: &Reference<'_>,
    heavy: &[usize],
    (mut state, mut rng): (Pose, Stream),
    (global, local): (usize, usize),
    mut emit: impl FnMut(&str, usize, &Pose, f64),
) -> Result<(Vec<Minimum>, Work), EvalError> {
    let kin = &model.system().kinematics;
    let xyz = kin.reference_coords();
    let pivot = kin.pivot_ref();
    let mut work = Work::default();
    let radius = |positions: &[Vec3], origin: Vec3| {
        (heavy
            .iter()
            .map(|&i| (positions[i] - origin).norm_sq())
            .sum::<f64>()
            / heavy.len() as f64)
            .sqrt()
    };
    let mut bank: Vec<Minimum> = Vec::new();
    let mut incumbent = f64::INFINITY;
    let mut gr = radius(xyz, pivot);
    let pivot = search_pivot(model);
    emit("init", 0, &state, 0.);
    for step in 0..global {
        let trial = mutate(
            state.clone(),
            &mut rng,
            gr,
            model.cpp_order().then_some(pivot),
        )?;
        if step < 16 {
            emit(
                "trial",
                work.search_calls,
                &trial,
                if step == 0 { 0. } else { incumbent },
            );
        }
        work.proposals += 1;
        let mut m = solve(model, trial, Stage::Hunt, local, &mut work.search_calls)?;
        let e = m.eval.total();
        gr = radius(&m.eval.coords, pivot + m.pose.translation);
        if step < 16 {
            emit("hunt", work.search_calls, &m.pose, e);
        }
        if e >= incumbent && rng.unit() >= ((incumbent - e) / 1.2).exp() {
            continue;
        }
        work.accepted += 1;
        let save = bank.len() < 9 || e < bank[0].eval.total();
        if save {
            work.extra_solves += 1;
            m = solve(model, m.pose, Stage::Save, local, &mut work.search_calls)?;
            if step < 16 {
                emit("save", work.search_calls, &m.pose, m.eval.total());
            }
            gr = radius(&m.eval.coords, pivot + m.pose.translation);
        }
        state = m.pose.clone();
        incumbent = m.eval.total();
        if save {
            retain(&mut bank, m, heavy, 1.);
        }
    }
    Ok((bank, work))
}

/// Merge device archives in chain order. Independently replay saved poses
/// against the CPU Save objective before direct refinement. These validation
/// calls are outside the search budget (one per archive row).
pub fn finish_resident(
    model: &Reference<'_>,
    heavy: &[usize],
    banks: &[Vec<(Pose, f64)>],
    work: Work,
) -> Result<(Vec<Minimum>, Work), EvalError> {
    let atoms = model.system().kinematics.reference_coords().len();
    if model.cpp_atom_ranks().is_some()
        || heavy.is_empty()
        || heavy.iter().any(|&i| i >= atoms)
        || heavy.windows(2).any(|w| w[0] >= w[1])
        || !(1..=MAX_CHAINS_PER_SEARCH).contains(&banks.len())
    {
        return Err(EvalError::InvalidInput("invalid resident archive"));
    }
    let mut output = Vec::new();
    for bank in banks {
        if !(1..=9).contains(&bank.len()) || bank.windows(2).any(|w| w[0].1 > w[1].1) {
            return Err(EvalError::InvalidInput("invalid resident bank"));
        }
        for (pose, energy) in bank {
            let eval = model.evaluate(pose, Stage::Save)?;
            if !energy.is_finite() || (eval.total() - energy).abs() > 1e-6 + 1e-12 * energy.abs() {
                return Err(EvalError::InvalidInput("resident archive replay mismatch"));
            }
            retain(
                &mut output,
                Minimum {
                    pose: pose.clone(),
                    eval,
                },
                heavy,
                2.,
            );
        }
    }
    finish(model, heavy, output, work)
}
// non_cache::within is a retry criterion only, not a waiver of wall energy.
fn within(coords: &[Vec3], heavy: &[usize], lo: Vec3, hi: Vec3) -> bool {
    let inside = |v: f64, a: f64, b: f64| v >= a - 0.0001 && v <= b + 0.0001;
    heavy.iter().all(|&i| {
        let p = coords[i];
        inside(p.x, lo.x, hi.x) && inside(p.y, lo.y, hi.y) && inside(p.z, lo.z, hi.z)
    })
}
fn finish(
    model: &Reference<'_>,
    heavy: &[usize],
    mut output: Vec<Minimum>,
    mut work: Work,
) -> Result<(Vec<Minimum>, Work), EvalError> {
    let k = &model.system().kinematics;
    let (_, local) = steps(k.reference_coords().len(), k.joints().len())?;
    for m in &mut output {
        for slope in [1e2, 1e4, 1e6, 1e8, 1e10] {
            *m = solve(
                model,
                m.pose.clone(),
                Stage::Refine { slope },
                local,
                &mut work.refinement_calls,
            )?;
            let bounds = model.system().search_box;
            let stop = if model.vina_finalization() {
                within(
                    &m.eval.coords,
                    heavy,
                    bounds.min_corner(),
                    bounds.max_corner(),
                )
            } else {
                m.eval.penalty == 0.
            };
            if stop {
                break;
            }
        }
        // Restore the 1e6 slope for every pose, even after exhausting retries.
        model.evaluate_search_into(&m.pose, Stage::DirectScore, &mut m.eval)?;
        if model.cpp_atom_ranks().is_some() {
            m.pose.translation = m.pose.translation - k.pivot_ref();
        }
        work.score_calls += 1;
    }
    output.sort_by(|a, b| a.eval.total().total_cmp(&b.eval.total()));
    Ok((output, work))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retry_margin_is_per_heavy_axis_and_inclusive() {
        let lo = Vec3::ZERO;
        let hi = Vec3::new(1., 1., 1.);
        let points = [
            Vec3::new(-0.0001, 1.0001, -0.0001),
            Vec3::new(0., 0., 1.0001_f64.next_up()),
        ];
        assert!(within(&points, &[0], lo, hi));
        assert!(!within(&points, &[0, 1], lo, hi));
    }
    #[test]
    fn size_and_moves() {
        assert_eq!(steps(20, 4).unwrap(), (17850, 15));
        assert!(steps(1025, 1).is_err());
        let mut rng = Stream::new(42);
        let mut counts = [0; 6];
        for _ in 0..6000 {
            let p = mutate(Pose::identity(4), &mut rng, 5., None).unwrap();
            assert!(p.translation.norm() <= 2.);
            assert!(p.orientation.to_rotation_vector().norm() <= 0.40000001);
            let i = if p.translation != Vec3::ZERO {
                0
            } else if p.orientation != UnitQuaternion::IDENTITY {
                1
            } else {
                2 + p.torsions.iter().position(|&t| t != 0.).unwrap()
            };
            counts[i] += 1;
        }
        assert!(counts.iter().all(|&n| (850..1150).contains(&n)));
    }
}
