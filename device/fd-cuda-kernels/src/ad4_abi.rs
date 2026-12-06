//! Shared layout for the analytic radial AutoDock 4.2 direct scorer.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Site {
    pub position: [f32; 3],
    pub charge: f32,
    pub rii: f32,
    pub depth: f32,
    pub volume: f32,
    pub solpar: f32,
    pub donor: u32,
    pub acceptor_min: f32,
    pub acceptor_depth: f32,
}
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Params {
    pub receptor_count: u32,
    pub cutoff: f32,
    pub weights: [f32; 4],
}
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AtomResult {
    /// Unweighted inter and variable intra vdW, hydrogen bond, electrostatic, desolvation.
    pub inter: [f32; 4],
    pub intra: [f32; 4],
    pub gradient: [f32; 3],
    pub status: u32,
}
const _: () = {
    assert!(core::mem::size_of::<Site>() == 44);
    assert!(core::mem::size_of::<Params>() == 24);
    assert!(core::mem::size_of::<AtomResult>() == 48);
};
