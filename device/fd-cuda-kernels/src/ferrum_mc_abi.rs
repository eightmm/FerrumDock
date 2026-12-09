//! Direct S0 Monte Carlo search and ordered bank launch contract.

pub const INIT_ATTEMPTS: usize = 5;
pub const SEARCH_THREADS: u32 = 128;
pub const NO_ROW: u64 = u64::MAX;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Settings {
    pub seed: u64,
    pub ligand_identity_hash: u64,
    pub chains: u32,
    pub steps: u32,
    pub modes: u32,
    pub receptor: u32,
    pub atoms: u32,
    pub heavy: u32,
    pub torsions: u32,
    /// Existing packed opt00 auxiliary stride, in f32 elements.
    pub hessian: u32,
    pub pivot: [f64; 3],
    pub low: [f64; 3],
    pub high: [f64; 3],
    pub temperature: f64,
    pub translation_step: f64,
    pub rotation_step: f64,
    pub torsion_step: f64,
    pub probabilities: [f64; 3],
    pub feasibility_tolerance: f64,
    pub stiffness: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Receipt {
    /// Zero for a successful computation or an unused slot. Nonzero invalidates the task.
    pub error: u32,
    pub attempted: u32,
    pub eligible: u32,
    pub feasible: u32,
    /// Includes the first eligible initialization.
    pub accepted: u32,
    /// Raw opt00 termination including INVALID_INITIAL.
    pub termination: u32,
    pub iterations: u32,
    pub evaluations: u32,
    pub line_search_steps: u32,
    pub replay_evaluations: u32,
    pub gradient_norm: f32,
    pub _pad: u32,
    /// Exact fd_core displacement from the reference pivot used for FP64 replay.
    pub translation: [f64; 3],
    pub rotation: [f64; 4],
    pub terms: [f64; 5],
    pub penalty: f64,
    pub objective: f64,
    pub violation: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BankReceipt {
    pub status: u32,
    pub length: u32,
    pub best: u64,
}

const _: () = {
    assert!(core::mem::size_of::<Settings>() == 192);
    assert!(core::mem::size_of::<Receipt>() == 168);
    assert!(core::mem::size_of::<BankReceipt>() == 16);
};

/// All offsets and arena lengths are measured in u64 words.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub rows: usize,
    pub emitted_torsions: usize,
    pub emitted_coords: usize,
    pub search_words: usize,
    pub bank_words: usize,
    pub chain_words: usize,
    pub receptor: usize,
    pub ligand: usize,
    pub coords: usize,
    pub gradients: usize,
    pub vectors: usize,
    pub hessian: usize,
    pub base_angles: usize,
    pub out_angles: usize,
    pub frames: usize,
    pub world: usize,
    pub emissions: usize,
    pub pool: usize,
    pub ranked: usize,
    pub output: usize,
    pub pool_count: usize,
    pub ranked_count: usize,
    pub output_count: usize,
}

fn reserve(words: &mut usize, count: usize, bytes: usize) -> Option<usize> {
    let start = *words;
    let size = count.checked_mul(bytes)?.checked_add(7)? / 8;
    *words = start.checked_add(size)?;
    Some(start)
}

impl Settings {
    pub fn layout(&self) -> Option<Layout> {
        let nt = self.torsions as usize;
        let na = self.atoms as usize;
        let nr = self.receptor as usize;
        let nh = self.heavy as usize;
        let chains = self.chains as usize;
        let modes = self.modes as usize;
        let dim = nt.checked_add(6)?;
        if chains == 0
            || modes == 0
            || nr == 0
            || nh == 0
            || nh > na
            || dim > u32::MAX as usize
            || (self.hessian as usize) < dim.checked_mul(dim)?
        {
            return None;
        }
        let rows = (self.steps as usize)
            .checked_add(INIT_ATTEMPTS)?
            .checked_mul(chains)?;
        let max_bytes = isize::MAX as usize;
        let emitted_torsions = rows.checked_mul(nt)?;
        let emitted_coords = rows.checked_mul(nh)?;
        if emitted_torsions > max_bytes / 8
            || emitted_coords > max_bytes / 24
            || rows > max_bytes / core::mem::size_of::<Receipt>()
        {
            return None;
        }
        let mut chain_words = 0;
        let receptor = reserve(&mut chain_words, nr, 24)?;
        let ligand = reserve(&mut chain_words, nh, 24)?;
        let coords = reserve(&mut chain_words, na, 16)?;
        let gradients = reserve(&mut chain_words, na, 16)?;
        let vectors = reserve(&mut chain_words, dim.checked_mul(8)?, 4)?;
        let hessian = reserve(&mut chain_words, self.hessian as usize, 4)?;
        let base_angles = reserve(&mut chain_words, nt, 4)?;
        let out_angles = reserve(&mut chain_words, nt, 4)?;
        let frames = reserve(&mut chain_words, nt.checked_add(1)?, 104)?;
        let world = reserve(&mut chain_words, na, 24)?;
        let search_words = chain_words.checked_mul(chains)?;

        let capacity = modes.max(64);
        let pool_count = capacity
            .checked_mul(4)?
            .max(chains)
            .checked_add(chains)?
            .min(rows);
        let ranked_count = pool_count.min(capacity);
        let output_count = pool_count.min(modes);
        let mut bank_words = 0;
        let emissions = reserve(&mut bank_words, rows, 16)?;
        let pool = reserve(&mut bank_words, pool_count, 16)?;
        let ranked = reserve(&mut bank_words, ranked_count, 16)?;
        let output = reserve(&mut bank_words, output_count, 16)?;
        if search_words > max_bytes / 8 || bank_words > max_bytes / 8 {
            return None;
        }
        Some(Layout {
            rows,
            emitted_torsions,
            emitted_coords,
            search_words,
            bank_words,
            chain_words,
            receptor,
            ligand,
            coords,
            gradients,
            vectors,
            hessian,
            base_angles,
            out_angles,
            frames,
            world,
            emissions,
            pool,
            ranked,
            output,
            pool_count,
            ranked_count,
            output_count,
        })
    }
}
