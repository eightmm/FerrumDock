//! Domain-keyed Monte Carlo moves matching the host S0 search controller.

use core::f64::consts::{PI, TAU};

use crate::population_rng::PopulationRng;
use crate::population_rng::{
    PHASE_ACCEPTANCE, PHASE_INITIALIZATION, PHASE_MOVE_SELECTION, PHASE_MOVE_VALUE,
};

#[derive(Clone, Copy)]
pub(crate) struct McIdentity {
    pub(crate) seed: u64,
    pub(crate) ligand_identity_hash: u64,
    pub(crate) chain: u64,
}

impl McIdentity {
    fn rng(self, phase: u64, step: u64, retry: u64) -> PopulationRng {
        PopulationRng::derive(
            self.seed,
            self.ligand_identity_hash,
            self.chain,
            phase,
            step,
            retry,
        )
    }
}

#[derive(Clone, Copy)]
pub(crate) struct McPose {
    /// World position of the ligand pivot in angstroms.
    pub(crate) translation: [f64; 3],
    /// Canonical unit quaternion in [w, x, y, z] order.
    pub(crate) rotation: [f64; 4],
}

#[derive(Clone, Copy)]
pub(crate) struct McMoves {
    pub(crate) translation_step: f64,
    pub(crate) rotation_step: f64,
    pub(crate) torsion_step: f64,
    /// Relative weights for translation, rotation, and torsion, respectively.
    pub(crate) probabilities: [f64; 3],
}

/// Sample a start in the validated receptor-frame box for one initialization retry.
pub(crate) fn initial_pose(
    identity: McIdentity,
    retry: u64,
    min: [f64; 3],
    max: [f64; 3],
    torsions: &mut [f64],
) -> McPose {
    let mut rng = identity.rng(PHASE_INITIALIZATION, 0, retry);
    let translation = [
        uniform_range(&mut rng, min[0], max[0]),
        uniform_range(&mut rng, min[1], max[1]),
        uniform_range(&mut rng, min[2], max[2]),
    ];
    let u1 = rng.next_f64_unit();
    let u2 = TAU * rng.next_f64_unit();
    let u3 = TAU * rng.next_f64_unit();
    let r1 = math::sqrt(1.0 - u1);
    let r2 = math::sqrt(u1);
    let rotation = normalize([
        r2 * math::cos(u3),
        r1 * math::sin(u2),
        r1 * math::cos(u2),
        r2 * math::sin(u3),
    ]);
    for theta in torsions {
        *theta = uniform_range(&mut rng, -PI, PI);
    }
    McPose {
        translation,
        rotation,
    }
}

/// Mutate a copy of the current pose with the independently keyed move streams.
/// The caller supplies validated move settings and the trial's torsion slice.
pub(crate) fn propose(
    identity: McIdentity,
    step: u64,
    mut pose: McPose,
    torsions: &mut [f64],
    moves: McMoves,
) -> McPose {
    let [p_translation, p_rotation, p_torsion] = moves.probabilities;
    let p_torsion = if torsions.is_empty() { 0.0 } else { p_torsion };
    let selection = identity.rng(PHASE_MOVE_SELECTION, step, 0).next_f64_unit()
        * (p_translation + p_rotation + p_torsion);
    let mut rng = identity.rng(PHASE_MOVE_VALUE, step, 0);
    if selection < p_translation {
        let axis = unit_sphere(&mut rng);
        let radius = moves.translation_step * math::cbrt(rng.next_f64_unit());
        for (coord, direction) in pose.translation.iter_mut().zip(axis) {
            *coord += direction * radius;
        }
    } else if selection < p_translation + p_rotation {
        let axis = unit_sphere(&mut rng);
        let angle = uniform_range(&mut rng, -moves.rotation_step, moves.rotation_step);
        let [x, y, z] = axis.map(|coord| coord * angle);
        let phi = math::hypot(math::hypot(x, y), z);
        let (w, s) = if phi < 1e-8 {
            let p = phi * phi;
            (
                1.0 - p / 8.0 + p * p / 384.0,
                0.5 - p / 48.0 + p * p / 3840.0,
            )
        } else {
            (math::cos(phi / 2.0), math::sin(phi / 2.0) / phi)
        };
        let [a, b, c, d] = normalize([w, x * s, y * s, z * s]);
        let [w, x, y, z] = pose.rotation;
        pose.rotation = unit_from([
            a * w - b * x - c * y - d * z,
            a * x + b * w + c * z - d * y,
            a * y - b * z + c * w + d * x,
            a * z + b * y - c * x + d * w,
        ]);
    } else if !torsions.is_empty() {
        let idx = (rng.next_u64() % torsions.len() as u64) as usize;
        let delta = uniform_range(&mut rng, -moves.torsion_step, moves.torsion_step);
        torsions[idx] = wrap_angle_pi(torsions[idx] + delta);
    }
    pose
}

/// Decide with the host's log-space threshold for a finite objective difference.
pub(crate) fn metropolis(
    identity: McIdentity,
    step: u64,
    delta_energy: f64,
    temperature: f64,
) -> bool {
    if delta_energy <= 0.0 {
        return true;
    }
    if temperature == 0.0 {
        return false;
    }
    const SCALE: f64 = 1.0 / ((1_u64 << 53) as f64);
    let draw = identity.rng(PHASE_ACCEPTANCE, step, 0).next_u64();
    let u = (((draw >> 11) as f64) + 0.5) * SCALE;
    math::ln(u) < -delta_energy / temperature
}

fn uniform_range(rng: &mut PopulationRng, low: f64, high: f64) -> f64 {
    low + (high - low) * rng.next_f64_unit()
}

fn unit_sphere(rng: &mut PopulationRng) -> [f64; 3] {
    loop {
        let x = 2.0 * rng.next_f64_unit() - 1.0;
        let y = 2.0 * rng.next_f64_unit() - 1.0;
        let s = x * x + y * y;
        if s > 0.0 && s < 1.0 {
            let factor = 2.0 * math::sqrt(1.0 - s);
            return [x * factor, y * factor, 1.0 - 2.0 * s];
        }
    }
}

/// Normalize and canonicalize finite, nonzero quaternion components.
/// Validate external solver output before calling. Zero or nonfinite input
/// produces a nonfinite result.
pub(crate) fn normalize(q: [f64; 4]) -> [f64; 4] {
    let [w, x, y, z] = q;
    let scale = w.abs().max(x.abs()).max(y.abs()).max(z.abs());
    unit_from(q.map(|value| value / scale))
}

/// Wrap a finite torsion to the host chart's `(-pi, pi]` interval before packing.
pub(crate) fn wrap_angle_pi(angle: f64) -> f64 {
    let remainder = math::rem(angle, TAU);
    if remainder <= -PI {
        remainder + TAU
    } else if remainder > PI {
        remainder - TAU
    } else {
        remainder
    }
}

fn unit_from([w, x, y, z]: [f64; 4]) -> [f64; 4] {
    let norm = math::sqrt(w * w + x * x + y * y + z * z);
    let q = [w / norm, x / norm, y / norm, z / norm];
    let sign = if q.iter().find(|&&v| v != 0.0).is_some_and(|v| *v < 0.0) {
        -1.0
    } else {
        1.0
    };
    q.map(|component| component * sign + 0.0)
}

#[cfg(not(test))]
pub(crate) mod math {
    pub(super) use cuda_device::float::sqrt_rn_f64 as sqrt;

    // The PTX builder links CUDA's FP64 libdevice functions.
    unsafe extern "C" {
        fn __nv_cos(x: f64) -> f64;
        fn __nv_sin(x: f64) -> f64;
        fn __nv_cbrt(x: f64) -> f64;
        fn __nv_log(x: f64) -> f64;
        fn __nv_hypot(x: f64, y: f64) -> f64;
        fn __nv_fmod(x: f64, y: f64) -> f64;
    }

    pub(crate) fn cos(x: f64) -> f64 {
        unsafe { __nv_cos(x) }
    }

    pub(crate) fn sin(x: f64) -> f64 {
        unsafe { __nv_sin(x) }
    }

    pub(super) fn cbrt(x: f64) -> f64 {
        unsafe { __nv_cbrt(x) }
    }

    pub(super) fn ln(x: f64) -> f64 {
        unsafe { __nv_log(x) }
    }

    pub(crate) fn hypot(x: f64, y: f64) -> f64 {
        unsafe { __nv_hypot(x, y) }
    }

    pub(super) fn rem(x: f64, y: f64) -> f64 {
        unsafe { __nv_fmod(x, y) }
    }
}

#[cfg(test)]
pub(crate) mod math {
    pub(super) fn rem(x: f64, y: f64) -> f64 {
        x % y
    }

    pub(super) fn sqrt(x: f64) -> f64 {
        x.sqrt()
    }

    pub(crate) fn cos(x: f64) -> f64 {
        x.cos()
    }

    pub(crate) fn sin(x: f64) -> f64 {
        x.sin()
    }

    pub(super) fn cbrt(x: f64) -> f64 {
        x.cbrt()
    }

    pub(super) fn ln(x: f64) -> f64 {
        x.ln()
    }

    pub(crate) fn hypot(x: f64, y: f64) -> f64 {
        x.hypot(y)
    }
}
