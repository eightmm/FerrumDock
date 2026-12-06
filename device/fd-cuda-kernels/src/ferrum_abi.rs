//! Layout shared by the host and the isolated device crate for FerrumScore S0.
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
