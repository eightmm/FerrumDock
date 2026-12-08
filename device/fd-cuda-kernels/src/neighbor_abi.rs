//! Directed adjacency record for explicit variable-distance molecular pairs.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Neighbor {
    pub atom: u32,
    pub scale: f32,
}

const _: () = assert!(core::mem::size_of::<Neighbor>() == 8);
