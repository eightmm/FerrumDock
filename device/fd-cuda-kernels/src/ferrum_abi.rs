//! Layout shared by the host and the isolated device crate for FerrumScore S0.
/// S0 solver receipt for an unevaluable base chart.
pub const INVALID_INITIAL: u32 = 6;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Site {
    pub position: [f32; 3],
    pub x: f32,
    pub depth: f32,
    pub radius: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Neighbor {
    pub atom: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AtomResult {
    /// Inter repulsive LJ, attractive LJ, barrier, intra repulsive and attractive LJ.
    pub terms: [f32; 5],
    /// dE/dx for this ligand heavy atom, in kcal/mol/angstrom.
    pub gradient: [f32; 3],
    pub status: u32,
}

const _: () = {
    assert!(core::mem::size_of::<Site>() == 24);
    assert!(core::mem::size_of::<Neighbor>() == 8);
    assert!(core::mem::size_of::<AtomResult>() == 36);
    assert!(core::mem::offset_of!(AtomResult, gradient) == 20);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PoseConfig {
    pub receptor_count: u32,
    pub atoms: u32,
    pub low: [f32; 3],
    pub high: [f32; 3],
    pub stiffness: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PoseRow {
    pub physical: AtomResult,
    pub penalty: f32,
    pub box_gradient: [f32; 3],
}

const _: () = {
    assert!(core::mem::size_of::<PoseConfig>() == 36);
    assert!(core::mem::offset_of!(PoseConfig, low) == 8);
    assert!(core::mem::offset_of!(PoseConfig, high) == 20);
    assert!(core::mem::offset_of!(PoseConfig, stiffness) == 32);
    assert!(core::mem::size_of::<PoseRow>() == 52);
    assert!(core::mem::offset_of!(PoseRow, penalty) == 36);
    assert!(core::mem::offset_of!(PoseRow, box_gradient) == 40);
};
