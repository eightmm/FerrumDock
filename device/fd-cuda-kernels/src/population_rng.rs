//! PCG-XSL-RR-128/64 for resident population search, matching the CPU stream.

// Match fd_optim::mc_search::RngPhase.
pub(crate) const PHASE_INITIALIZATION: u64 = 1;
pub(crate) const PHASE_MOVE_SELECTION: u64 = 2;
pub(crate) const PHASE_MOVE_VALUE: u64 = 3;
pub(crate) const PHASE_ACCEPTANCE: u64 = 4;

pub(crate) struct PopulationRng {
    state_lo: u64,
    state_hi: u64,
    increment_lo: u64,
    increment_hi: u64,
}

impl PopulationRng {
    const MULTIPLIER_LO: u64 = 0x4385_df64_9fcc_f645;
    const MULTIPLIER_HI: u64 = 0x2360_ed05_1fc6_5da4;

    /// Match the CPU strategy's stream coordinates. The slot and proposal
    /// identify population work independently of CUDA launch order. The retry
    /// coordinate follows the strategy (for example CSA's child ordinal).
    #[inline(always)]
    pub(crate) fn derive(
        master_seed: u64,
        ligand_identity_hash: u64,
        slot_id: u64,
        phase: u64,
        proposal_index: u64,
        retry_index: u64,
    ) -> Self {
        let mut mixer = master_seed;
        mixer = splitmix_next(&mut mixer) ^ ligand_identity_hash;
        mixer = splitmix_next(&mut mixer) ^ slot_id;
        mixer = splitmix_next(&mut mixer) ^ phase;
        mixer = splitmix_next(&mut mixer) ^ proposal_index;
        mixer = splitmix_next(&mut mixer) ^ retry_index;

        let seed_lo = splitmix_next(&mut mixer);
        let seed_hi = splitmix_next(&mut mixer);
        let stream_lo = splitmix_next(&mut mixer);
        let stream_hi = splitmix_next(&mut mixer);
        let increment_lo = (stream_lo << 1) | 1;
        let increment_hi = (stream_hi << 1) | (stream_lo >> 63);

        // PCG's first seeding step advances zero to the increment.
        let (state_lo, carry) = increment_lo.overflowing_add(seed_lo);
        let state_hi = increment_hi
            .wrapping_add(seed_hi)
            .wrapping_add(carry as u64);
        let mut rng = Self {
            state_lo,
            state_hi,
            increment_lo,
            increment_hi,
        };
        rng.advance();
        rng
    }

    #[inline(always)]
    fn advance(&mut self) {
        let product_lo = self.state_lo.wrapping_mul(Self::MULTIPLIER_LO);
        // Cross products contribute only to the high limb modulo 2^128.
        let product_hi = mul_hi(self.state_lo, Self::MULTIPLIER_LO)
            .wrapping_add(self.state_hi.wrapping_mul(Self::MULTIPLIER_LO))
            .wrapping_add(self.state_lo.wrapping_mul(Self::MULTIPLIER_HI));
        let (state_lo, carry) = product_lo.overflowing_add(self.increment_lo);
        self.state_lo = state_lo;
        self.state_hi = product_hi
            .wrapping_add(self.increment_hi)
            .wrapping_add(carry as u64);
    }

    #[inline(always)]
    pub(crate) fn next_u64(&mut self) -> u64 {
        let xorshifted = self.state_hi ^ self.state_lo;
        let rotation = (self.state_hi >> 58) as u32;
        self.advance();
        xorshifted.rotate_right(rotation)
    }

    /// Uniform FP64 draw in `[0, 1)` using the upper 53 bits.
    #[inline(always)]
    pub(crate) fn next_f64_unit(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1_u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }
}

/// High 64 bits of a full-width product, assembled from 32-bit partial products.
#[inline(always)]
fn mul_hi(left: u64, right: u64) -> u64 {
    let left_lo = left as u32 as u64;
    let left_hi = left >> 32;
    let right_lo = right as u32 as u64;
    let right_hi = right >> 32;

    let low_product = left_lo * right_lo;
    let cross = left_hi * right_lo + (low_product >> 32);
    let middle = left_lo * right_hi + (cross as u32 as u64);
    left_hi * right_hi + (cross >> 32) + (middle >> 32)
}

#[inline(always)]
fn splitmix_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut mixed = *state;
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    mixed ^ (mixed >> 31)
}
