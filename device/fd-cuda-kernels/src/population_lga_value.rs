//! Scoring of admitted LGA offspring without a gradient or local optimization.

use core::{mem, slice};

use cuda_device::{kernel, thread};

use crate::abi::{
    FD_NO_XS_TYPE, FD_PAIR_NONFINITE, FD_PAIR_OK, FD_PROFILE_VINA, FD_PROFILE_VINARDO,
    FdGridHeaderF32, FdIntraPairU32, FdLocalOptAtomF32, FdVec3F32, FdVinaWeightsF32,
};
use crate::local_opt::{atom_eval, pair_eval_profile};

/// Wire values for the LGA prepare, score and settle stages.
pub(crate) const FD_LGA_LOCAL_KIND: u8 = 0;
pub(crate) const FD_LGA_VALUE_KIND: u8 = 1;

pub(crate) const FD_LGA_VALUE_INVALID_ADMISSION: u32 = 3;
pub(crate) const FD_LGA_VALUE_INVALID_INPUT: u32 = 4;
pub(crate) const FD_LGA_VALUE_PREOBJECTIVE_REFUSAL: u32 = 5;

/// Terminal value-only result. Success and numerical failures reuse FD_PAIR
/// statuses. Only a validly admitted attempt reports one evaluation.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LgaValueReceiptF32 {
    pub inter_energy: f32,
    pub intra_energy: f32,
    pub box_penalty: f32,
    pub total_energy: f32,
    pub evaluations: u32,
    pub status: u32,
}

const _: () = {
    assert!(mem::size_of::<LgaValueReceiptF32>() == 24);
    assert!(mem::align_of::<LgaValueReceiptF32>() == 4);
    assert!(mem::offset_of!(LgaValueReceiptF32, evaluations) == 16);
    assert!(mem::offset_of!(LgaValueReceiptF32, status) == 20);
};

impl LgaValueReceiptF32 {
    fn failure(status: u32, evaluations: u32) -> Self {
        Self {
            status,
            evaluations,
            ..Self::default()
        }
    }
}

/// Score the supplied receptor-frame coordinates using the homogeneous
/// OPT-00 grid objective. The result contains no feasibility decision.
///
/// # Safety
/// Launch a 1D grid with one thread per row. The host has validated the
/// profile, owning grid, weights, atom/pair order, buffer spans and contexts.
/// `header` and `weights` are one record each. `atoms` and `pairs` contain
/// `num_atoms` and `num_pairs` entries. When `num_pairs == 0` no pair pointer
/// is accessed. `coordinates` covers `num_poses * num_atoms` records and
/// `kinds`, `evaluation_caps`, `geometry_ready`, and `receipts` each cover
/// `num_poses` rows. Keep all allocations live and order producers and
/// consumers on the owner stream or with explicit events. Receipts are
/// writable and disjoint from every input.
///
/// A zero cap or local kind leaves the output untouched. For an admitted
/// value row, the writer must set cap to one and set `geometry_ready` to one
/// only after writing every coordinate. Zero readiness reports a terminal
/// geometry rejection for the attempted evaluation without reading coordinates.
/// Settlement uses the original row route and checks the receipt before
/// making the result eligible for population retention.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fd_vina_population_lga_value_thread_f32(
    grid: *const f32,
    header: *const FdGridHeaderF32,
    atoms: *const FdLocalOptAtomF32,
    pairs: *const FdIntraPairU32,
    weights: *const FdVinaWeightsF32,
    coordinates: *const FdVec3F32,
    kinds: *const u8,
    evaluation_caps: *const u32,
    geometry_ready: *const u32,
    receipts: *mut LgaValueReceiptF32,
    num_atoms: u32,
    num_pairs: u32,
    num_poses: u32,
    profile_id: u32,
) {
    let row = thread::index_1d().get();
    if row >= num_poses as usize {
        return;
    }
    unsafe {
        write_admitted_value(
            row,
            kinds,
            evaluation_caps,
            geometry_ready,
            receipts,
            || {
                num_atoms != 0
                    && num_poses.checked_mul(num_atoms).is_some()
                    && matches!(profile_id, FD_PROFILE_VINA | FD_PROFILE_VINARDO)
            },
            || {
                let atom_count = num_atoms as usize;
                let coords = slice::from_raw_parts(coordinates.add(row * atom_count), atom_count);
                let pairs = if num_pairs == 0 {
                    &[]
                } else {
                    slice::from_raw_parts(pairs, num_pairs as usize)
                };
                score_materialized_value(
                    grid,
                    *header,
                    slice::from_raw_parts(atoms, atom_count),
                    pairs,
                    *weights,
                    coords,
                    profile_id,
                )
            },
        );
    }
}

/// Score admitted value rows in the shared S0 controller frame without writing gradients.
///
/// # Safety
/// The host validates the receptor, ligand, CSR, heavy-atom map and score config
/// using S0 preparation. `coordinates` contains num_poses rows of num_atoms
/// full-geometry sites. All row routing arrays cover num_poses entries. Keep
/// allocations live on the owner stream through completion and settlement.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fd_ferrum_s0_population_lga_value_f32(
    receptor: *const crate::ferrum_abi::Site,
    ligand: *const crate::ferrum_abi::Site,
    heavy: *const u32,
    offsets: *const u32,
    neighbors: *const crate::ferrum_abi::Neighbor,
    config: *const crate::ferrum_abi::PoseConfig,
    coordinates: *const FdVec3F32,
    kinds: *const u8,
    evaluation_caps: *const u32,
    geometry_ready: *const u32,
    receipts: *mut LgaValueReceiptF32,
    num_atoms: u32,
    num_poses: u32,
) {
    let row = thread::index_1d().get();
    if row >= num_poses as usize {
        return;
    }
    unsafe {
        write_admitted_value(
            row,
            kinds,
            evaluation_caps,
            geometry_ready,
            receipts,
            || num_atoms != 0 && num_poses.checked_mul(num_atoms).is_some(),
            || {
                let scorer = crate::ferrum::ScalarScorer {
                    receptor,
                    ligand,
                    heavy,
                    offsets,
                    neighbors,
                    config: *config,
                };
                let coords = coordinates.add(row * num_atoms as usize);
                match scorer.evaluate::<false>(coords, core::ptr::null_mut(), num_atoms as usize) {
                    Ok((inter, intra, penalty)) => {
                        let total = inter + intra + penalty;
                        if total.is_finite() {
                            LgaValueReceiptF32 {
                                inter_energy: inter,
                                intra_energy: intra,
                                box_penalty: penalty,
                                total_energy: total,
                                evaluations: 1,
                                status: FD_PAIR_OK,
                            }
                        } else {
                            LgaValueReceiptF32::failure(FD_PAIR_NONFINITE, 1)
                        }
                    }
                    Err(status) => LgaValueReceiptF32::failure(status, 1),
                }
            },
        );
    }
}

#[inline(always)]
unsafe fn write_admitted_value(
    row: usize,
    kinds: *const u8,
    evaluation_caps: *const u32,
    geometry_ready: *const u32,
    receipts: *mut LgaValueReceiptF32,
    valid: impl FnOnce() -> bool,
    score: impl FnOnce() -> LgaValueReceiptF32,
) {
    let cap = unsafe { *evaluation_caps.add(row) };
    if cap == 0 {
        return;
    }
    let kind = unsafe { *kinds.add(row) };
    if kind == FD_LGA_LOCAL_KIND {
        return;
    }
    let result = if kind != FD_LGA_VALUE_KIND || cap != 1 {
        LgaValueReceiptF32::failure(FD_LGA_VALUE_INVALID_ADMISSION, 0)
    } else if !valid() {
        LgaValueReceiptF32::failure(FD_LGA_VALUE_PREOBJECTIVE_REFUSAL, 0)
    } else {
        match unsafe { *geometry_ready.add(row) } {
            0 => LgaValueReceiptF32::failure(FD_PAIR_NONFINITE, 1),
            1 => score(),
            _ => LgaValueReceiptF32::failure(FD_LGA_VALUE_PREOBJECTIVE_REFUSAL, 0),
        }
    };
    unsafe { receipts.add(row).write(result) };
}

#[inline(always)]
unsafe fn score_materialized_value(
    grid: *const f32,
    header: FdGridHeaderF32,
    atoms: &[FdLocalOptAtomF32],
    pairs: &[FdIntraPairU32],
    weights: FdVinaWeightsF32,
    coords: &[FdVec3F32],
    profile_id: u32,
) -> LgaValueReceiptF32 {
    let mut inter = 0.0_f32;
    let mut box_penalty = 0.0_f32;
    for (&atom, &coord) in atoms.iter().zip(coords) {
        if !coord.x.is_finite() || !coord.y.is_finite() || !coord.z.is_finite() {
            return LgaValueReceiptF32::failure(FD_PAIR_NONFINITE, 1);
        }
        if atom.type_id == FD_NO_XS_TYPE {
            continue;
        }
        if atom.type_id >= header.num_types {
            return LgaValueReceiptF32::failure(FD_LGA_VALUE_INVALID_INPUT, 1);
        }
        let (e, p, _, _) = unsafe { atom_eval::<false>(grid, header, atom, coord) };
        if !e.is_finite() || !p.is_finite() {
            return LgaValueReceiptF32::failure(FD_PAIR_NONFINITE, 1);
        }
        inter += e;
        box_penalty += p;
    }

    let mut intra = 0.0_f32;
    for pair in pairs {
        let a = pair.atom_a as usize;
        let b = pair.atom_b as usize;
        if a >= atoms.len() || b >= atoms.len() {
            return LgaValueReceiptF32::failure(FD_LGA_VALUE_INVALID_INPUT, 1);
        }
        let pair = pair_eval_profile::<false>(
            atoms[a], atoms[b], coords[a], coords[b], weights, profile_id,
        );
        if pair.status != FD_PAIR_OK {
            return LgaValueReceiptF32::failure(pair.status, 1);
        }
        if !pair.energy.is_finite() {
            return LgaValueReceiptF32::failure(FD_PAIR_NONFINITE, 1);
        }
        intra += pair.energy;
    }

    let total = inter + intra + box_penalty;
    if !inter.is_finite() || !intra.is_finite() || !box_penalty.is_finite() || !total.is_finite() {
        return LgaValueReceiptF32::failure(FD_PAIR_NONFINITE, 1);
    }
    LgaValueReceiptF32 {
        inter_energy: inter,
        intra_energy: intra,
        box_penalty,
        total_energy: total,
        evaluations: 1,
        status: FD_PAIR_OK,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::{FD_ACCEPTOR, FD_DONOR, FD_HYDROPHOBIC, FD_PAIR_SINGULAR};

    const GRID: [f32; 8] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    const HEADER: FdGridHeaderF32 = FdGridHeaderF32 {
        origin_x: 0.0,
        origin_y: 0.0,
        origin_z: 0.0,
        spacing: 1.0,
        nx: 2,
        ny: 2,
        nz: 2,
        num_types: 1,
        box_min_x: 0.0,
        box_min_y: 0.0,
        box_min_z: 0.0,
        box_max_x: 1.0,
        box_max_y: 1.0,
        box_max_z: 1.0,
        penalty_stiffness: 2.0,
    };
    const WEIGHTS: FdVinaWeightsF32 = FdVinaWeightsF32 {
        gauss1: -0.035579,
        gauss2: -0.005156,
        repulsion: 0.840245,
        hydrophobic: -0.035069,
        hydrogen_bond: -0.587439,
        cutoff: 8.0,
    };
    const PAIRS: [FdIntraPairU32; 1] = [FdIntraPairU32 {
        atom_a: 0,
        atom_b: 1,
    }];

    fn point(x: f32, y: f32, z: f32) -> FdVec3F32 {
        FdVec3F32 { x, y, z, _pad: 0.0 }
    }

    fn atoms() -> [FdLocalOptAtomF32; 3] {
        [
            FdLocalOptAtomF32 {
                radius: 1.7,
                flags: FD_DONOR | FD_HYDROPHOBIC,
                ..FdLocalOptAtomF32::default()
            },
            FdLocalOptAtomF32 {
                radius: 1.7,
                flags: FD_ACCEPTOR | FD_HYDROPHOBIC,
                ..FdLocalOptAtomF32::default()
            },
            FdLocalOptAtomF32 {
                type_id: FD_NO_XS_TYPE,
                ..FdLocalOptAtomF32::default()
            },
        ]
    }

    #[test]
    fn value_components_match_joint_terms_without_gradients() {
        let atoms = atoms();
        let coords = [
            point(0.25, 0.5, 0.75),
            point(1.5, 0.25, -0.5),
            point(9.0, 9.0, 9.0),
        ];
        let first = unsafe { atom_eval::<true>(GRID.as_ptr(), HEADER, atoms[0], coords[0]) };
        let second = unsafe { atom_eval::<true>(GRID.as_ptr(), HEADER, atoms[1], coords[1]) };
        let without_gradient =
            unsafe { atom_eval::<false>(GRID.as_ptr(), HEADER, atoms[1], coords[1]) };
        assert_eq!(without_gradient.0.to_bits(), second.0.to_bits());
        assert_eq!(without_gradient.1.to_bits(), second.1.to_bits());
        assert_eq!(without_gradient.3, FdVec3F32::default());
        assert_ne!(second.3, FdVec3F32::default());
        for profile in [FD_PROFILE_VINA, FD_PROFILE_VINARDO] {
            let joint_pair = pair_eval_profile::<true>(
                atoms[0], atoms[1], coords[0], coords[1], WEIGHTS, profile,
            );
            let value_pair = pair_eval_profile::<false>(
                atoms[0], atoms[1], coords[0], coords[1], WEIGHTS, profile,
            );
            assert_eq!(value_pair.status, joint_pair.status);
            assert_eq!(value_pair.energy.to_bits(), joint_pair.energy.to_bits());
            assert_eq!(
                [value_pair.grad_x, value_pair.grad_y, value_pair.grad_z],
                [0.0; 3]
            );
            let got = unsafe {
                score_materialized_value(
                    GRID.as_ptr(),
                    HEADER,
                    &atoms,
                    &PAIRS,
                    WEIGHTS,
                    &coords,
                    profile,
                )
            };
            let inter = first.0 + second.0;
            let penalty = first.1 + second.1;
            let total = inter + joint_pair.energy + penalty;
            assert_eq!((got.status, got.evaluations), (FD_PAIR_OK, 1));
            assert_eq!(got.inter_energy, 5.75);
            assert_eq!(got.box_penalty, 0.5);
            assert_eq!(got.intra_energy.to_bits(), joint_pair.energy.to_bits());
            assert_eq!(got.total_energy.to_bits(), total.to_bits());
        }
    }

    #[test]
    fn value_cutoff_and_numerical_failures_keep_exact_work() {
        let atoms = atoms();
        let origin = point(0.0, 0.0, 0.0);
        let inside = f32::from_bits(WEIGHTS.cutoff.to_bits() - 1);
        let outside = f32::from_bits(WEIGHTS.cutoff.to_bits() + 1);
        for profile in [FD_PROFILE_VINA, FD_PROFILE_VINARDO] {
            let score = |right| unsafe {
                score_materialized_value(
                    GRID.as_ptr(),
                    HEADER,
                    &atoms,
                    &PAIRS,
                    WEIGHTS,
                    &[origin, right, origin],
                    profile,
                )
            };
            let at_cutoff = score(point(WEIGHTS.cutoff, 0.0, 0.0));
            assert_eq!((at_cutoff.status, at_cutoff.evaluations), (FD_PAIR_OK, 1));
            assert_eq!(at_cutoff.intra_energy.to_bits(), 0.0_f32.to_bits());
            assert_ne!(score(point(inside, 0.0, 0.0)).intra_energy, 0.0);
            assert_eq!(score(point(outside, 0.0, 0.0)).intra_energy, 0.0);
            assert_eq!(
                score(origin),
                LgaValueReceiptF32::failure(FD_PAIR_SINGULAR, 1)
            );
            assert_eq!(
                score(point(f32::NAN, 0.0, 0.0)),
                LgaValueReceiptF32::failure(FD_PAIR_NONFINITE, 1)
            );
        }
    }
}
