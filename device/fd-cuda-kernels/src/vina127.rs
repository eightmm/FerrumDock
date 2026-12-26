//! One block per independent chain. Warp zero owns MC, BFGS and the archive.
//! Optional helper warps evaluate disjoint pair stripes or a second Armijo
//! trial. All block decisions use a uniform command, including failure exits.
use crate::vina127_abi::*;
use core::f64::consts::{PI, TAU};
use cuda_device::{float, kernel, shared::SharedArray, thread, warp};
unsafe extern "C" {
    fn __nv_cos(x: f64) -> f64;
    fn __nv_sin(x: f64) -> f64;
    fn __nv_fmod(x: f64, y: f64) -> f64;
}
const FULL: u32 = u32::MAX;
const D: usize = 6 + TORS;
#[inline(always)]
fn lane() -> usize {
    warp::lane_id() as usize
}
#[inline(always)]
fn sync() {
    warp::sync_mask(FULL)
}
#[inline(always)]
fn get(x: f64, i: usize) -> f64 {
    warp::shuffle_f64_sync(FULL, x, i as u32)
}
#[inline(always)]
fn sum(mut x: f64) -> f64 {
    let mut k = 16;
    while k > 0 {
        x += warp::shuffle_down_f64_sync(FULL, x, k);
        k >>= 1;
    }
    get(x, 0)
}
fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn mul(a: V, b: f64) -> V {
    [a[0] * b, a[1] * b, a[2] * b]
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm(a: V) -> f64 {
    float::sqrt_rn_f64(dot(a, a))
}
fn quat(axis: V, angle: f64) -> [f64; 4] {
    let h = angle * 0.5;
    let v = mul(axis, unsafe { __nv_sin(h) });
    [unsafe { __nv_cos(h) }, v[0], v[1], v[2]]
}
fn rotate(q: [f64; 4], v: V) -> V {
    let a = [q[1], q[2], q[3]];
    let t = mul(cross(a, v), 2.);
    add(add(v, mul(t, q[0])), cross(a, t))
}
fn increment(q: &mut [f64; 4], w: V) {
    let a = norm(w);
    if a == 0. {
        return;
    }
    let [u, i, j, k] = quat(mul(w, 1. / a), a);
    let [v, x, y, z] = *q;
    let r = [
        u * v - i * x - j * y - k * z,
        u * x + i * v + j * z - k * y,
        u * y - i * z + j * v + k * x,
        u * z + i * y - j * x + k * v,
    ];
    let f = 1. / float::sqrt_rn_f64(r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]);
    *q = [r[0] * f, r[1] * f, r[2] * f, r[3] * f];
}
// Lanes 6..6+nt carry one angle each. The root is replicated. Never take a
// mutable reference to a bank from more than one lane.
#[derive(Clone, Copy)]
struct Pose {
    t: V,
    q: [f64; 4],
    angle: f64,
}
impl Pose {
    fn unpack(p: &State) -> Self {
        let i = lane();
        Self {
            t: p.t,
            q: p.q,
            angle: if (6..D).contains(&i) {
                p.angles[i - 6]
            } else {
                0.
            },
        }
    }
    fn pack(self, n: usize) -> State {
        let mut p = State {
            t: self.t,
            q: self.q,
            angles: [0.; TORS],
        };
        for j in 0..n {
            p.angles[j] = get(self.angle, 6 + j);
        }
        p
    }
    fn retract(mut self, step: f64) -> Self {
        self.t = add(self.t, [get(step, 0), get(step, 1), get(step, 2)]);
        increment(&mut self.q, [get(step, 3), get(step, 4), get(step, 5)]);
        if lane() >= 6 {
            let a = self.angle + step;
            let a = if a.abs() > TAU {
                unsafe { __nv_fmod(a, TAU) }
            } else {
                a
            };
            self.angle = if a <= -PI {
                a + TAU
            } else if a > PI {
                a - TAU
            } else {
                a
            };
        }
        self
    }
}
// Shared vectors are published by one owner per atom, followed by sync().
// Coordinates are relative to the rigid pivot; never subtract huge translations.
static mut XYZ: SharedArray<f64, { 3 * ATOMS }> = SharedArray::UNINIT;
static mut FORCE: SharedArray<f64, { 3 * ATOMS }> = SharedArray::UNINIT;
// Separate symbols let the single-warp entry omit the second trial entirely.
static mut ALT_XYZ: SharedArray<f64, { 3 * ATOMS }> = SharedArray::UNINIT;
static mut ALT_FORCE: SharedArray<f64, { 3 * ATOMS }> = SharedArray::UNINIT;
// Publish only warp-zero decisions. The second fence prevents a fast producer
// from overwriting the word while a different warp is still reading it.
#[inline(always)]
fn command<const TEAM: bool>(v: u32) -> u32 {
    static mut CMD: SharedArray<u32, 1> = SharedArray::UNINIT;
    if !TEAM {
        return v;
    }
    if thread::threadIdx_x() == 0 {
        unsafe {
            CMD[0] = v;
        }
    }
    thread::sync_threads();
    let r = unsafe { CMD[0] };
    thread::sync_threads();
    r
}
#[inline(always)]
fn coord(base: usize, k: usize) -> f64 {
    unsafe { if base == 0 { XYZ[k] } else { ALT_XYZ[k] } }
}
#[inline(always)]
fn component(base: usize, k: usize) -> f64 {
    unsafe { if base == 0 { FORCE[k] } else { ALT_FORCE[k] } }
}
#[inline(always)]
fn xyz_at(base: usize, i: usize) -> V {
    [
        coord(base, 3 * i),
        coord(base, 3 * i + 1),
        coord(base, 3 * i + 2),
    ]
}
#[inline(always)]
fn xyz(i: usize) -> V {
    xyz_at(0, i)
}
#[inline(always)]
fn force(base: usize, i: usize) -> V {
    [
        component(base, 3 * i),
        component(base, 3 * i + 1),
        component(base, 3 * i + 2),
    ]
}
#[inline(always)]
fn publish_force(base: usize, i: usize, f: V) {
    for k in 0..3 {
        unsafe {
            if base == 0 {
                FORCE[3 * i + k] = f[k];
            } else {
                ALT_FORCE[3 * i + k] = f[k];
            }
        }
    }
}
#[inline(always)]
fn axis(m: &Model, j: usize, base: usize) -> (V, V) {
    let [a, b] = m.axes[j];
    let o = xyz_at(base, a as usize);
    let v = sub(xyz_at(base, b as usize), o);
    (o, mul(v, 1. / norm(v)))
}
// The atom-to-joint walk does not depend on the trial.
// Reverse the bit numbering so ctz visits descendants before ancestors.
static mut PATHS: SharedArray<u32, ATOMS> = SharedArray::UNINIT;
fn prepare_geometry(m: &Model) {
    let l = lane();
    let mut i = l;
    while i < m.atoms as usize {
        let mut bits = 0u32;
        for j in 0..m.tors as usize {
            if m.moving[j] & (1 << i) != 0 {
                bits |= 1 << (TORS - 1 - j);
            }
        }
        unsafe {
            PATHS[i] = bits;
        }
        i += 32;
    }
    sync();
}
#[inline(always)]
fn geometry(m: &Model, p: Pose, base: usize) {
    // Apply descendant rotations first in their reference frames. Each joint
    // computes its quaternion once; every atom lane reads the same transform.
    static mut ROT: SharedArray<f64, { 4 * TORS }> = SharedArray::UNINIT;
    static mut ALT_ROT: SharedArray<f64, { 4 * TORS }> = SharedArray::UNINIT;
    let l = lane();
    let nt = m.tors as usize;
    sync();
    if l >= 6 && l < 6 + nt {
        let j = l - 6;
        let [a, b] = m.axes[j];
        let v = sub(m.xyz[b as usize], m.xyz[a as usize]);
        let q = quat(mul(v, 1. / norm(v)), p.angle);
        for k in 0..4 {
            unsafe {
                if base == 0 {
                    ROT[4 * j + k] = q[k];
                } else {
                    ALT_ROT[4 * j + k] = q[k];
                }
            }
        }
    }
    sync();
    let mut i = l;
    while i < m.atoms as usize {
        let mut v = sub(m.xyz[i], m.pivot);
        let mut bits = unsafe { PATHS[i] };
        while bits != 0 {
            let j = TORS - 1 - bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let o = sub(m.xyz[m.axes[j][0] as usize], m.pivot);
            let k = 4 * j;
            let q = unsafe {
                if base == 0 {
                    [ROT[k], ROT[k + 1], ROT[k + 2], ROT[k + 3]]
                } else {
                    [ALT_ROT[k], ALT_ROT[k + 1], ALT_ROT[k + 2], ALT_ROT[k + 3]]
                }
            };
            v = add(o, rotate(q, sub(v, o)));
        }
        let v = rotate(p.q, v);
        for a in 0..3 {
            unsafe {
                if base == 0 {
                    XYZ[3 * i + a] = v[a];
                } else {
                    ALT_XYZ[3 * i + a] = v[a];
                }
            }
        }
        i += 32;
    }
    sync();
}
fn curl(e: f64, g: V, cap: f64) -> (f64, V) {
    let f = if e > 0. { cap / (cap + e) } else { 1. };
    (e * f, mul(g, f * f))
}
struct Search<'a> {
    m: &'a Model,
    map: *const f64,
    small: *const f32,
    tables: &'a [f64],
}
impl Search<'_> {
    #[inline(always)]
    fn voxel(&self, i: usize) -> f64 {
        // The driver validates the packed span for every model before launch.
        let idx = i;
        unsafe {
            if self.m.flags & MIXED_MAPS == 0 {
                *self.map.add(idx)
            } else {
                *self.small.add(idx) as f64
            }
        }
    }
    fn site(&self, p: V, ty: usize, cap: f64) -> (f64, f64, V) {
        let m = self.m;
        let nx = m.nodes[0] as usize;
        let plane = nx * m.nodes[1] as usize;
        let mut offset = [0.; 3];
        let mut b = [[0.; 2]; 3];
        let mut cell = [0; 3];
        for a in 0..3 {
            let hi = m.origin[a] + (m.nodes[a] - 1) as f64 * 0.375;
            let v = p[a].max(m.origin[a]).min(hi);
            offset[a] = p[a] - v;
            let u = (v - m.origin[a]) / 0.375;
            cell[a] = (u as usize).min(m.nodes[a] as usize - 2);
            let t = (u - cell[a] as f64).max(0.).min(1.);
            b[a] = [1. - t, t];
        }
        let base = ty + cell[2] * plane + cell[1] * nx + cell[0];
        let mut e = 0.;
        let mut f = [0.; 3];
        let slope = [-1., 1.];
        for k in 0..2 {
            for j in 0..2 {
                for l in 0..2 {
                    let c = self.voxel(base + k * plane + j * nx + l);
                    let u = b[0][l];
                    let v = b[1][j];
                    let w = b[2][k];
                    e += u * v * w * c;
                    f[0] += slope[l] * v * w * c;
                    f[1] += u * slope[j] * w * c;
                    f[2] += u * v * slope[k] * c;
                }
            }
        }
        let (e, mut f) = curl(e, mul(f, 1. / 0.375), cap);
        for a in 0..3 {
            if offset[a] != 0. {
                f[a] = if offset[a] < 0. { -1e6 } else { 1e6 };
            }
        }
        (
            e,
            1e6 * (offset[0].abs() + offset[1].abs() + offset[2].abs()),
            f,
        )
    }
    #[inline(always)]
    fn evaluate<const WIDTH: u32>(
        &self,
        p: Pose,
        cap: f64,
        base: usize,
        active: bool,
    ) -> (f64, f64) {
        let m = self.m;
        let combined = WIDTH == 192;
        let striped = combined || WIDTH == 256;
        let helpers = if combined { 2 } else { 7 };
        let group = base / ATOMS;
        let scratch = group * 2 * 4 * ATOMS;
        let w = if striped {
            thread::threadIdx_x() as usize / 32 - group * 3
        } else {
            0
        };
        if active && w == 0 {
            geometry(m, p, base);
        }
        if striped {
            thread::sync_threads();
        }
        static mut PART: SharedArray<f64, { 7 * 4 * ATOMS }> = SharedArray::UNINIT;
        let root = add(m.pivot, p.t);
        let mut inter = 0.;
        let mut intra = 0.;
        let mut wall = 0.;
        let l = lane();
        let mut i = l;
        // Each endpoint gathers its own force. Count energy only at the lower
        // index. All warps, including idle ones, reach both striped barriers.
        while active && i < m.atoms as usize {
            let x = xyz_at(base, i);
            let [ty, count] = m.site[i];
            let mut f = [0.; 3];
            if w == 0 && ty != u32::MAX {
                let (e, w, g) = self.site(add(root, x), ty as usize, cap);
                inter += e;
                wall += w;
                f = g;
            }
            // One grid warp and disjoint neighbor stripes per active trial.
            let mut j = if striped {
                if w == 0 { ATOMS } else { w - 1 }
            } else {
                0
            };
            let mut ei = 0.;
            let stride = if striped { helpers } else { 1 };
            let mut accumulate = |pair: usize| {
                let other = pair % ATOMS;
                let d = sub(x, xyz_at(base, other));
                let u = 32. * dot(d, d);
                if u < 2048. {
                    let k = pair / ATOMS * TABLE + 2 * u as usize;
                    let t = u - u as usize as f64;
                    let v = self.tables[k];
                    let scale = self.tables[k + 1];
                    let (e, g) = curl(
                        v + (self.tables[k + 2] - v) * t,
                        mul(d, scale + (self.tables[k + 3] - scale) * t),
                        cap,
                    );
                    if i < other {
                        if striped {
                            ei += e;
                        } else {
                            intra += e;
                        }
                    }
                    f = add(f, g);
                }
            };
            while j + stride < count as usize {
                let a = m.neighbors[j][i] as usize;
                let b = m.neighbors[j + stride][i] as usize;
                accumulate(a);
                accumulate(b);
                j += 2 * stride;
            }
            if j < count as usize {
                accumulate(m.neighbors[j][i] as usize);
            }
            if w == 0 {
                publish_force(base, i, f);
            } else {
                let k = scratch + (w - 1) * 4 * ATOMS + i;
                unsafe {
                    PART[k] = ei;
                    PART[k + ATOMS] = f[0];
                    PART[k + 2 * ATOMS] = f[1];
                    PART[k + 3 * ATOMS] = f[2];
                }
            }
            i += 32;
        }
        if striped {
            thread::sync_threads();
            if !active || w != 0 {
                return (0., 0.);
            }
            let mut i = l;
            while i < m.atoms as usize {
                let mut f = force(base, i);
                for w in 0..helpers {
                    let k = scratch + w * 4 * ATOMS + i;
                    unsafe {
                        intra += PART[k];
                        f = add(
                            f,
                            [PART[k + ATOMS], PART[k + 2 * ATOMS], PART[k + 3 * ATOMS]],
                        );
                    }
                }
                publish_force(base, i, f);
                i += 32;
            }
        }
        sync();
        // One component per BFGS lane, preserving the atom reduction order.
        let mut g = 0.;
        if l < 6 {
            // Index shared memory directly, not a dynamically indexed local vector.
            let a = (l + 1) % 3;
            let b = (l + 2) % 3;
            for i in 0..m.atoms as usize {
                let k = 3 * i;
                g += if l < 3 {
                    component(base, k + l)
                } else {
                    coord(base, k + a) * component(base, k + b)
                        - coord(base, k + b) * component(base, k + a)
                };
            }
        } else if l < 6 + m.tors as usize {
            let j = l - 6;
            let (o, d) = axis(m, j, base);
            let mut r = [0.; 3];
            let mut bits = m.moving[j];
            while bits != 0 {
                let i = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                r = add(r, cross(sub(xyz_at(base, i), o), force(base, i)));
            }
            g = dot(d, r);
        }
        (sum(inter) + sum(intra) + sum(wall), g)
    }
    #[inline(always)]
    fn solve<const TEAM: bool, const WIDTH: u32>(
        &self,
        s: &mut Pose,
        cap: f64,
        out: *mut Bank,
        calls: &mut u32,
    ) -> f64 {
        let leader = !TEAM || thread::threadIdx_x() < 32;
        let combined = WIDTH == 192;
        let parallel = combined || WIDTH == 64;
        let second_start = if combined { 96 } else { 32 };
        let second = parallel && thread::threadIdx_x() >= second_start;
        static mut SECOND: SharedArray<f64, 64> = SharedArray::UNINIT;
        static mut ANSWER: SharedArray<f64, 33> = SharedArray::UNINIT;
        let mut done = false;
        // Column-major, one inverse-Hessian row and tangent component per lane.
        static mut H: SharedArray<f64, { D * D }> = SharedArray::UNINIT;
        let n = 6 + self.m.tors as usize;
        let l = lane();
        let start = *s;
        if leader && l < n {
            for j in 0..n {
                unsafe {
                    H[j * D + l] = if l == j { 1. } else { 0. };
                }
            }
        }
        let mut g = 0.;
        let mut current = 0.;
        let mut initial = 0.;
        let mut step = 0;
        let mut tries = 0;
        let mut trial = start;
        let mut p = 0.;
        let mut pg = 0.;
        let mut alpha = 1.;
        loop {
            let mut other = trial;
            if leader && parallel && !done && tries > 0 {
                other = s.retract(0.5 * alpha * p);
                unsafe {
                    if l == 0 {
                        for k in 0..3 {
                            SECOND[k] = other.t[k];
                        }
                        for k in 0..4 {
                            SECOND[k + 3] = other.q[k];
                        }
                    }
                    SECOND[8 + l] = other.angle;
                }
            }
            let cmd = command::<TEAM>(if done {
                0
            } else if parallel && tries > 0 {
                2
            } else {
                1
            });
            if cmd == 0 {
                break;
            }
            let base = if second { ATOMS } else { 0 };
            if second && cmd == 1 && !combined {
                continue;
            }
            if second && cmd == 2 {
                unsafe {
                    for k in 0..3 {
                        trial.t[k] = SECOND[k];
                    }
                    for k in 0..4 {
                        trial.q[k] = SECOND[k + 3];
                    }
                    trial.angle = SECOND[8 + l];
                }
            }
            let (mut e, mut next) = self.evaluate::<WIDTH>(trial, cap, base, !second || cmd == 2);
            if cmd == 2 {
                if second && thread::threadIdx_x() < second_start + 32 {
                    unsafe {
                        if l == 0 {
                            ANSWER[32] = e;
                        }
                        ANSWER[l] = next;
                    }
                }
                thread::sync_threads();
            }
            if !leader {
                continue;
            }
            if !e.is_finite() || !warp::all_sync(FULL, next.is_finite()) {
                current = f64::NAN;
                done = true;
                continue;
            }
            if cmd == 2 {
                // Consume the second trial only after the first one fails.
                // All ten scales retain their serial position and both calls count.
                let e2 = unsafe { ANSWER[32] };
                let g2 = unsafe { ANSWER[l] };
                if !e2.is_finite() || !warp::all_sync(FULL, g2.is_finite()) {
                    current = f64::NAN;
                    done = true;
                    continue;
                }
                *calls += 1;
                if l == 0 {
                    unsafe {
                        (*out).speculative += 1;
                    }
                }
                if e - current < 1e-4 * alpha * pg {
                    if l == 0 {
                        unsafe {
                            (*out).unused += 1;
                        }
                    }
                } else {
                    e = e2;
                    next = g2;
                    trial = other;
                    alpha *= 0.5;
                    tries += 1;
                    let mut i = l;
                    while i < self.m.atoms as usize {
                        let x = xyz_at(ATOMS, i);
                        for k in 0..3 {
                            unsafe {
                                XYZ[3 * i + k] = x[k];
                            }
                        }
                        i += 32;
                    }
                    sync();
                }
            }
            if *calls == 0 {
                let pose = trial.pack(n - 6);
                if l == 0 {
                    unsafe {
                        (*out).trial = pose;
                        (*out).initial = e;
                    }
                }
                if l < n {
                    unsafe {
                        (*out).gradient[l] = next;
                    }
                }
            }
            *calls += 1;
            if tries == 0 {
                initial = e;
            } else {
                let pass = e - current < 1e-4 * alpha * pg;
                if !pass {
                    alpha *= 0.5;
                }
                if pass || tries == 10 {
                    if step + 1 == (25 + self.m.atoms) / 3 || sum(g * g) < 1e-10 {
                        *s = trial;
                        current = e;
                        done = true;
                        continue;
                    }
                    p *= alpha;
                    let y = next - g;
                    let ys = sum(y * p);
                    if step == 0 {
                        let yy = sum(y * y);
                        if yy > f64::EPSILON && l < n {
                            unsafe {
                                H[l * D + l] = ys / yy;
                            }
                        }
                    }
                    let mut direction = 0.;
                    if ys >= f64::EPSILON {
                        let mut hy = 0.;
                        for j in 0..n {
                            let v = get(y, j);
                            if l < n {
                                hy += unsafe { H[j * D + l] } * v;
                            }
                        }
                        let coeff = (1. + sum(y * hy) / ys) / ys;
                        for j in 0..n {
                            let pj = get(p, j);
                            let hj = get(hy, j);
                            let gj = get(next, j);
                            if l < n {
                                unsafe {
                                    let k = j * D + l;
                                    let entry = H[k] + (coeff * p * pj - (hy * pj + p * hj) / ys);
                                    H[k] = entry;
                                    direction -= entry * gj;
                                }
                            }
                        }
                    } else {
                        for j in 0..n {
                            let v = get(next, j);
                            if l < n {
                                direction -= unsafe { H[j * D + l] } * v;
                            }
                        }
                    }
                    p = direction;
                    step += 1;
                    tries = 0;
                }
            }
            if tries == 0 {
                *s = trial;
                current = e;
                g = next;
                if step == 0 {
                    p = -g;
                }
                pg = sum(p * g);
                alpha = 1.;
            }
            trial = s.retract(alpha * p);
            tries += 1;
        }
        if leader && current > initial {
            *s = start;
            geometry(self.m, *s, 0);
            return initial;
        }
        current
    }
}
// One stream per chain, owned by lane zero after cooperative loading.
static mut WORDS: SharedArray<u32, 624> = SharedArray::UNINIT;
struct Rng {
    i: usize,
}
impl Rng {
    fn draw(&mut self) -> u32 {
        let i = self.i;
        self.i = (i + 1) % 624;
        let z = unsafe { (WORDS[i] & 0x80000000) | (WORDS[self.i] & 0x7fffffff) };
        let mut v = unsafe { WORDS[(i + 397) % 624] } ^ (z >> 1);
        if z & 1 != 0 {
            v ^= 0x9908b0df;
        }
        unsafe {
            WORDS[i] = v;
        }
        v ^= v >> 11;
        v ^= (v << 7) & 0x9d2c5680;
        v ^= (v << 15) & 0xefc60000;
        v ^ (v >> 18)
    }
    fn unit(&mut self) -> f64 {
        self.draw() as f64 / 4294967296.
    }
    fn mutate(&mut self, s: &mut Pose, n: u32, r: f64) -> bool {
        let mut j = 0;
        let mut v = [0.; 3];
        if lane() == 0 {
            let width = (1u64 << 32) / (n + 2) as u64;
            j = u32::MAX;
            for _ in 0..1024 {
                let a = self.draw() as u64 / width;
                if a < (n + 2) as u64 {
                    j = a as u32;
                    break;
                }
            }
            if j >= 2 {
                v[0] = self.unit() * TAU - PI;
            } else if j == 0 || r > f64::EPSILON {
                for _ in 0..1024 {
                    v = [
                        2. * self.unit() - 1.,
                        2. * self.unit() - 1.,
                        2. * self.unit() - 1.,
                    ];
                    if dot(v, v) < 1. {
                        break;
                    }
                }
                if dot(v, v) >= 1. {
                    j = u32::MAX;
                }
            }
        }
        let j = warp::shuffle_sync(FULL, j, 0);
        if j == u32::MAX {
            return false;
        }
        let v = [get(v[0], 0), get(v[1], 0), get(v[2], 0)];
        if j == 0 {
            s.t = add(s.t, mul(v, 2.));
        } else if j == 1 {
            if r > f64::EPSILON {
                increment(&mut s.q, mul(v, 2. / r));
            }
        } else if lane() == j as usize + 4 {
            s.angle = v[0];
        }
        true
    }
}
#[inline(always)]
fn distance(m: &Model, t: V, initial: bool, cached: Option<&[V; ATOMS / 32]>) -> f64 {
    let mut d = 0.;
    let mut i = lane();
    while i < m.atoms as usize {
        if m.heavy & (1 << i) != 0 {
            let mut v = if initial {
                sub(m.xyz[i], m.pivot)
            } else {
                xyz(i)
            };
            if let Some(row) = cached {
                v = sub(add(v, t), row[i / 32]);
            }
            d += dot(v, v);
        }
        i += 32;
    }
    sum(d) / m.heavy.count_ones() as f64
}
// Physical slots never move. Only the small energy-sorted slot list moves.
struct Archive {
    // A lane only ever reads atoms it wrote. Keep cold archive coordinates
    // private so they do not reserve 13.5 KiB of shared memory per block.
    coords: [[V; ATOMS / 32]; MODES],
    order: [usize; MODES],
    len: usize,
}
impl Archive {
    fn offer(&mut self, m: &Model, out: *mut Bank, s: Pose, e: f64) {
        if m.flags & BEST_ONLY != 0 {
            // No per-chain clustering. Save can worsen an apparent Hunt
            // improvement, so compare again before publishing the winner.
            let pose = s.pack(m.tors as usize);
            if lane() == 0 && (self.len == 0 || e < unsafe { (*out).energies[0] }) {
                unsafe {
                    (*out).poses[0] = pose;
                    (*out).energies[0] = e;
                    (*out).len = 1;
                }
            }
            self.len = 1;
            sync();
            return;
        }
        let mut best = 1.;
        let mut idx = self.len;
        for i in 0..self.len {
            let slot = self.order[i];
            let t = unsafe { (*out).poses[i].t };
            let d = distance(m, sub(s.t, t), false, Some(&self.coords[slot]));
            if d < best {
                idx = i;
                best = d;
            }
        }
        if idx < self.len && e >= unsafe { (*out).energies[idx] } {
            return;
        }
        if idx == MODES {
            if e >= unsafe { (*out).energies[MODES - 1] } {
                return;
            }
            idx -= 1;
        }
        let previous = idx;
        let slot = if idx == self.len {
            self.len += 1;
            idx
        } else {
            self.order[idx]
        };
        sync();
        let mut i = lane();
        while i < m.atoms as usize {
            self.coords[slot][i / 32] = xyz(i);
            i += 32;
        }
        let pose = s.pack(m.tors as usize);
        while idx > 0 && e < unsafe { (*out).energies[idx - 1] } {
            self.order[idx] = self.order[idx - 1];
            idx -= 1;
        }
        sync();
        if lane() == 0 {
            unsafe {
                let b = &mut *out;
                let mut i = previous;
                while i > idx {
                    b.poses[i] = b.poses[i - 1];
                    b.energies[i] = b.energies[i - 1];
                    i -= 1;
                }
                b.poses[idx] = pose;
                b.energies[idx] = e;
                b.len = self.len as u32;
            }
        }
        self.order[idx] = slot;
        sync();
    }
}
#[kernel]
pub unsafe fn fd_vina127_chain_f64(
    models: *const Model,
    map: *const f64,
    small: *const f32,
    tables: *const f64,
    starts: *const Start,
    banks: *mut Bank,
    count: u32,
) {
    if thread::blockDim_x() == 32 {
        unsafe {
            run::<false, 32>(models, map, small, tables, starts, banks, count);
        }
    }
}
#[kernel]
pub unsafe fn fd_vina127_coop_f64(
    models: *const Model,
    map: *const f64,
    small: *const f32,
    tables: *const f64,
    starts: *const Start,
    banks: *mut Bank,
    count: u32,
) {
    unsafe {
        match thread::blockDim_x() {
            64 => run::<true, 64>(models, map, small, tables, starts, banks, count),
            192 => run::<true, 192>(models, map, small, tables, starts, banks, count),
            256 => run::<true, 256>(models, map, small, tables, starts, banks, count),
            _ => (),
        }
    }
}
#[inline(always)]
unsafe fn run<const TEAM: bool, const WIDTH: u32>(
    models: *const Model,
    map: *const f64,
    small: *const f32,
    tables: *const f64,
    starts: *const Start,
    banks: *mut Bank,
    count: u32,
) {
    let chain = thread::blockIdx_x() as usize;
    if chain >= count as usize {
        return;
    }
    // The checked driver uploads model and start descriptors and validates
    // every slice and model selector; no input aliases an output bank.
    let start = unsafe { &*starts.add(chain) };
    let m = unsafe { &*models.add(start.model as usize) };
    let out = unsafe { banks.add(chain) };
    if m.atoms == 0
        || m.atoms as usize > ATOMS
        || m.sites > m.atoms
        || m.tors as usize > TORS
        || m.pairs as usize > PAIRS
        || m.heavy == 0
    {
        return;
    }
    let search = Search {
        m,
        map,
        small,
        tables: unsafe { core::slice::from_raw_parts(tables, m.table_count as usize * TABLE) },
    };
    let leader = !TEAM || thread::threadIdx_x() < 32;
    let mut i = thread::threadIdx_x() as usize;
    while i < 624 {
        unsafe {
            WORDS[i] = start.words[i];
        }
        i += WIDTH as usize;
    }
    if leader {
        prepare_geometry(m);
    }
    if TEAM {
        thread::sync_threads();
    }
    let mut rng = Rng { i: 0 };
    let mut state = Pose::unpack(&start.pose);
    let mut incumbent = f64::INFINITY;
    let mut r = float::sqrt_rn_f64(distance(m, [0.; 3], true, None));
    let mut calls = 0;
    let mut accepted = 0;
    let mut saves = 0;
    let mut archive = Archive {
        coords: [[[0.; 3]; ATOMS / 32]; MODES],
        order: [0; MODES],
        len: 0,
    };
    for _ in 0..m.steps {
        let mut s = state;
        let valid = leader && rng.mutate(&mut s, m.tors, r);
        if command::<TEAM>(valid as u32) == 0 {
            return;
        }
        let mut cap = 10.;
        loop {
            let e = search.solve::<TEAM, WIDTH>(&mut s, cap, out, &mut calls);
            let mut action = 0;
            if leader && e.is_finite() {
                r = float::sqrt_rn_f64(distance(m, [0.; 3], false, None));
                action = 1;
                if cap == 10. {
                    let reject = lane() == 0
                        && e >= incumbent
                        && rng.unit() >= crate::exp_neg_f64((incumbent - e) / 1.2);
                    if warp::any_sync(FULL, reject) {
                        action = 2;
                    } else {
                        accepted += 1;
                        let capacity = if m.flags & BEST_ONLY != 0 { 1 } else { MODES };
                        if archive.len < capacity || e < unsafe { (*out).energies[0] } {
                            saves += 1;
                            action = 3;
                        }
                    }
                } else {
                    archive.offer(m, out, s, e);
                }
                if action == 1 {
                    state = s;
                    incumbent = e;
                }
            }
            let action = command::<TEAM>(action);
            if action == 0 {
                return;
            }
            if action == 3 {
                cap = 1000.;
                continue;
            }
            break;
        }
    }
    if thread::threadIdx_x() == 0 {
        unsafe {
            (*out).calls = calls;
            (*out).accepted = accepted;
            (*out).saves = saves;
            (*out).completed = m.steps;
            (*out).status = 0;
        }
    }
}
