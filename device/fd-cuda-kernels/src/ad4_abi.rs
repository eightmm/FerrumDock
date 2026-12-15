//! Shared layout for the analytic radial AutoDock 4.2 direct scorer.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Site<T = f32> {
    pub position: [T; 3],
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

/// Channel-major lattice. Positions are relative to the box minimum.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GridParams {
    pub pair: Params,
    pub nodes: [u32; 3],
    pub types: u32,
    pub spacing: f32,
}
const _: () = assert!(core::mem::size_of::<GridParams>() == 44);

/// Native map construction keeps lattice geometry in FP64 through cutoff classification.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BuildGridParams {
    pub pair: Params,
    pub nodes: [u32; 3],
    pub types: u32,
    pub spacing: f64,
    pub cutoff: f64,
}

const _: () = {
    assert!(core::mem::size_of::<Site<f64>>() == 56);
    assert!(core::mem::offset_of!(Site<f64>, charge) == 24);
    assert!(core::mem::size_of::<BuildGridParams>() == 56);
    assert!(core::mem::offset_of!(BuildGridParams, spacing) == 40);
    assert!(core::mem::offset_of!(BuildGridParams, cutoff) == 48);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GridAtom {
    pub site: Site,
    pub channel: u32,
    pub heavy: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PoseGrid {
    pub grid: GridParams,
    pub origin: [f32; 3],
    pub lattice_max: [f32; 3],
    pub box_min: [f32; 3],
    pub box_max: [f32; 3],
    pub stiffness: f32,
}

const _: () = {
    assert!(core::mem::size_of::<GridAtom>() == 52);
    assert!(core::mem::size_of::<PoseGrid>() == 96);
};
