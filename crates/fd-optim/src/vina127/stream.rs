//! Simulation-only Vina 1.2.7 / Boost.Random 1.82 stream for the Linux GCC
//! reference. Not a general-purpose RNG. See THIRD_PARTY_NOTICES (BSL-1.0).
use super::strips::{EXP, NORMAL};
use fd_core::{EvalError, UnitQuaternion, Vec3};

pub(super) struct Stream {
    words: [u32; 624],
    cursor: usize,
}

impl Stream {
    pub(super) fn new(seed: u32) -> Self {
        let mut words = [0; 624];
        words[0] = seed;
        for i in 1..624 {
            let x = words[i - 1];
            words[i] = (x ^ (x >> 30))
                .wrapping_mul(1812433253)
                .wrapping_add(i as u32);
        }
        Self { words, cursor: 0 }
    }

    pub(super) fn checkpoint(&self) -> [u32; 624] {
        let mut words = self.words;
        words.rotate_left(self.cursor);
        words
    }

    fn draw(&mut self) -> u32 {
        let i = self.cursor;
        self.cursor = (i + 1) % 624;
        let splice = (self.words[i] & 0x80000000) | (self.words[self.cursor] & 0x7fffffff);
        let mut v = self.words[(i + 397) % 624] ^ (splice >> 1);
        if splice & 1 != 0 {
            v ^= 0x9908b0df;
        }
        self.words[i] = v;
        v ^= v >> 11;
        v ^= (v << 7) & 0x9d2c5680;
        v ^= (v << 15) & 0xefc60000;
        v ^ (v >> 18)
    }

    pub(super) fn index(&mut self, count: u32) -> u32 {
        debug_assert!(count > 1);
        let width = (1_u64 << 32) / u64::from(count);
        loop {
            let slot = u64::from(self.draw()) / width;
            if slot < u64::from(count) {
                return slot as u32;
            }
        }
    }
    pub(super) fn unit(&mut self) -> f64 {
        f64::from(self.draw()) / 4294967296.0
    }
    pub(super) fn range(&mut self, low: f64, high: f64) -> f64 {
        self.unit() * (high - low) + low
    }
    pub(super) fn ball(&mut self, radius: f64) -> Vec3 {
        loop {
            let p = Vec3::new(
                self.range(-1., 1.),
                self.range(-1., 1.),
                self.range(-1., 1.),
            );
            if p.norm_sq() < 1. {
                return p * radius;
            }
        }
    }

    // Boost's 8-bit bucket is the low byte of the first word. The next
    // word contributes the *high* 29 bits of the 53-bit fraction.
    fn strip(&mut self) -> (usize, f64) {
        let a = self.draw();
        let b = self.draw();
        let mantissa = (u64::from(b & 0x1fffffff) << 24) | u64::from(a >> 8);
        ((a & 255) as usize, mantissa as f64 / 9007199254740992.)
    }
    fn exponential(&mut self) -> f64 {
        let mut offset = 0.;
        loop {
            let (i, u) = self.strip();
            let x = EXP[i] * u;
            if x < EXP[i + 1] {
                return x + offset;
            }
            if i == 0 {
                offset += EXP[1];
                continue;
            }
            if self.range((-EXP[i]).exp(), (-EXP[i + 1]).exp()) < (-x).exp() {
                return x + offset;
            }
        }
    }
    fn normal(&mut self) -> f64 {
        let density = |x: f64| (-0.5 * x * x).exp();
        loop {
            let (bucket, u) = self.strip();
            let sign = if bucket & 1 == 0 { -1. } else { 1. };
            let i = bucket >> 1;
            let x = NORMAL[i] * u;
            if x < NORMAL[i + 1] {
                return sign * x;
            }
            if i == 0 {
                loop {
                    let extra = self.exponential() / NORMAL[1];
                    if 2. * self.exponential() > extra * extra {
                        return sign * (NORMAL[1] + extra);
                    }
                }
            }
            if self.range(density(NORMAL[i]), density(NORMAL[i + 1])) < density(x) {
                return sign * x;
            }
        }
    }
    pub(super) fn orientation(&mut self, cpp: bool) -> Result<UnitQuaternion, EvalError> {
        // Vina constructs qt(w,x,y,z) from four calls in one argument list.
        // The pinned Linux GCC build evaluates those calls right to left.
        let [z, y, x, w] = std::array::from_fn(|_| self.normal());
        if cpp {
            let q = [w, x, y, z];
            let max = q.into_iter().map(f64::abs).fold(0., f64::max);
            let length = max
                * q.map(|v| v * (1. / max))
                    .iter()
                    .map(|v| v * v)
                    .sum::<f64>()
                    .sqrt();
            return UnitQuaternion::from_unit_components(q.map(|v| v / length));
        }
        UnitQuaternion::new_normalized(w, x, y, z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn boost182_normal_tail_and_stream_position() {
        // Independent boost::mt19937(42) and boost::normal_distribution<double>.
        let mut r = Stream::new(42);
        let mut sum = 0.;
        let mut peak = 0_f64;
        for _ in 0..100_000 {
            let x = r.normal();
            sum += x;
            peak = peak.max(x);
        }
        assert_eq!(r.draw(), 158448850);
        assert!((peak - 4.21456998728269).abs() < 1e-14);
        assert!((sum - 273.8160785294422).abs() < 1e-10);
    }
    #[test]
    fn mt_and_gcc_vina_start() {
        let mut raw = Stream::new(5489);
        assert_eq!(raw.draw(), 3499211612);
        for _ in 1..9999 {
            raw.draw();
        }
        assert_eq!(raw.draw(), 4123659995);
        let mut master = Stream::new(42);
        let mut r = Stream::new(master.index(1000001));
        let pos = Vec3::new(
            r.range(-11.9805, 8.2695),
            r.range(4.241, 24.491),
            r.range(6.623, 26.873),
        );
        assert!(
            (pos - Vec3::new(-11.202393728070426, 22.089_595_454_997_85, 21.8837607296668)).norm()
                < 1e-13
        );
        let expected = [
            0.26927146605987495,
            0.2924896336074131,
            0.7637662156972256,
            0.508531080227852,
        ];
        for (v, e) in r
            .orientation(false)
            .unwrap()
            .as_array()
            .into_iter()
            .zip(expected)
        {
            assert!((v - e).abs() < 1e-14);
        }
        assert!(
            (r.range(-std::f64::consts::PI, std::f64::consts::PI) - 2.761226195125757).abs()
                < 1e-14
        );
        assert_eq!(r.index(3), 0);
        assert!(
            (pos + r.ball(2.)
                - Vec3::new(-12.531_075_638_480_95, 21.73253163068695, 22.63107231059298))
            .norm()
                < 1e-13
        );
    }
}
