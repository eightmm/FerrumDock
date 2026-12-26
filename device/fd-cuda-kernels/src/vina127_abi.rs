//! Warp reference search ABI. All indices are retained atom indices.
//! Angstroms, radians, relative translation, wxyz. No implicit padding.
pub const ATOMS: usize = 64;
pub const TORS: usize = 16;
pub const MODES: usize = 9;
pub const MIXED_MAPS: u32 = 1;
pub const BEST_ONLY: u32 = 2;
pub const TABLE: usize = 2 * 2050;
pub const TYPES: usize = 19;
pub const PAIRS: usize = ATOMS * (ATOMS - 1) / 2;
pub type V = [f64; 3];
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Model {
    pub atoms: u32,
    pub tors: u32,
    pub sites: u32,
    pub pairs: u32,
    pub nodes: [u32; 3],
    pub steps: u32,
    pub origin: V,
    pub pivot: V,
    pub xyz: [V; ATOMS],
    pub heavy: u64,
    pub moving: [u64; TORS],
    pub axes: [[u32; 2]; TORS],
    // Absolute channel offset or u32::MAX for omitted sites, adjacency degree. Neighbors by
    // ordinal then atom, packed as table * ATOMS + other endpoint.
    pub site: [[u32; 2]; ATOMS],
    pub neighbors: [[u32; ATOMS]; ATOMS],
    pub table_count: u32,
    // Bit 0 preserves the original map selector. Bit 1 opts out of
    // reference archive semantics: keep one best Save minimum per chain.
    pub flags: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct State {
    pub t: V,
    pub q: [f64; 4],
    pub angles: [f64; TORS],
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Start {
    pub pose: State,
    pub words: [u32; 624],
    pub model: u64,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Bank {
    pub poses: [State; MODES],
    pub energies: [f64; MODES],
    pub len: u32,
    pub calls: u32,
    pub accepted: u32,
    pub saves: u32,
    pub completed: u32,
    pub status: u32,
    // Physical calls include all speculative second trials, even unused ones.
    pub speculative: u32,
    pub unused: u32,
    // First mutated pose, initial Hunt objective and tangent derivatives.
    pub trial: State,
    pub initial: f64,
    pub gradient: [f64; TORS + 6],
}
const _: () = {
    assert!(
        core::mem::size_of::<Model>()
            == 32 + 48 + 24 * ATOMS + 8 + 16 * TORS + 8 * ATOMS + 4 * ATOMS * ATOMS + 8
    );
    assert!(core::mem::size_of::<State>() == 8 * (7 + TORS));
    assert!(core::mem::size_of::<Start>() == 8 * (7 + TORS) + 4 * 624 + 8);
    assert!(core::mem::size_of::<Bank>() == 8 * ((8 + TORS) * MODES + 4 + 2 * (7 + TORS)));
};
