//! Shape and known buffer sizes for one resident CSA task.

use std::mem::size_of;

use crate::{heterogeneous::Span, CudaError, FdVec3F32, FdVec4F32, GpuLocalOptWorkspace};

#[derive(Clone, Copy, Debug)]
pub(super) struct CsaResidentShape {
    pub(super) atoms: usize,
    pub(super) heavy_atoms: usize,
    pub(super) torsions: usize,
    pub(super) moving_atoms: usize,
    pub(super) intra_pairs: usize,
    pub(super) bank_size: usize,
    pub(super) seeds_per_round: usize,
    pub(super) children_per_seed: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct CsaResidentLayout {
    /// Pose and rank rows in the resident arrays. Used flags cover only the bank.
    pub(super) bank_poses: Span,
    pub(super) best_pose: Span,
    pub(super) bank_torsions: Span,
    pub(super) best_torsions: Span,
    /// Solver input and output rows, also indexing each round's ranks and work slots.
    pub(super) round_poses: Span,
    pub(super) round_torsions: Span,
    /// Selected bank slot indices for one round.
    pub(super) round_parents: Span,
    /// One mutable task state, including the shared work counters and flags.
    pub(super) task_state: Span,
    /// FP64 scalar elements in the accepted heavy-atom coordinate array.
    pub(super) bank_xyz: Span,
    pub(super) round_xyz: Span,
    /// Bytes for the solver, extra poses and accepted XYZ.
    /// The runtime must include its concrete rank, work, flag, parent and
    /// task-state buffers in the final byte admission before allocating.
    pub(super) known_device_bytes: u64,
}

impl CsaResidentLayout {
    /// `max_launch_rows` is the row capacity of the selected device and
    /// mapping. The byte check here rejects shapes already too large based on
    /// known storage. Passing it does not admit a device allocation.
    pub(super) fn checked(
        shape: CsaResidentShape,
        max_launch_rows: u32,
        max_device_bytes: u64,
    ) -> Result<Self, CudaError> {
        Self::checked_for_solver(shape, max_launch_rows, max_device_bytes, |rows| {
            GpuLocalOptWorkspace::estimate_workspace_device_bytes(
                rows,
                shape.atoms,
                shape.torsions,
                shape.moving_atoms,
                shape.intra_pairs,
            )
            .ok_or(BYTE_OVERFLOW)
        })
    }

    pub(super) fn checked_for_solver(
        shape: CsaResidentShape,
        max_launch_rows: u32,
        max_device_bytes: u64,
        solver_bytes: impl FnOnce(usize) -> Result<u64, CudaError>,
    ) -> Result<Self, CudaError> {
        if shape.heavy_atoms == 0
            || shape.heavy_atoms > shape.atoms
            || shape.bank_size == 0
            || shape.seeds_per_round == 0
            || shape.children_per_seed == 0
        {
            return Err(CudaError::InvalidInput("invalid resident CSA shape"));
        }
        let bank = index_count(shape.bank_size)?;
        let atoms = index_count(shape.atoms)?;
        let torsions = index_count(shape.torsions)?;
        index_count(shape.moving_atoms)?;
        index_count(shape.intra_pairs)?;
        let parents = index_count(shape.bank_size.min(shape.seeds_per_round))?;
        let children = index_count(shape.children_per_seed)?;
        let round = bank.max(parents.checked_mul(children).ok_or(INDEX_OVERFLOW)?);
        if round > max_launch_rows {
            return Err(CudaError::LaunchLimit(
                "resident CSA round exceeds CUDA launch row limit",
            ));
        }

        // The homogeneous local optimizer uses a u32 chart dimension and
        // requires the atom workspace to fit in u32.
        6u32.checked_add(torsions).ok_or(INDEX_OVERFLOW)?;
        round.checked_mul(atoms).ok_or(INDEX_OVERFLOW)?;

        let (bank_poses, best_pose) = adjacent_spans(bank, 1, 1)?;
        let (bank_torsions, best_torsions) = adjacent_spans(bank, 1, torsions)?;
        let round_torsions = round.checked_mul(torsions).ok_or(INDEX_OVERFLOW)?;
        let xyz_stride = index_count(shape.heavy_atoms)?
            .checked_mul(3)
            .ok_or(INDEX_OVERFLOW)?;
        let (bank_xyz, round_xyz) = adjacent_spans(bank, round, xyz_stride)?;

        let solver_bytes = solver_bytes(round as usize)?;
        let poses = best_pose.offset + best_pose.count;
        let pose_torsions = best_torsions.offset + best_torsions.count;
        let xyz = round_xyz.offset + round_xyz.count;
        let known_device_bytes = [
            bytes::<FdVec3F32>(poses)?,
            bytes::<FdVec4F32>(poses)?,
            bytes::<f32>(pose_torsions.max(1))?,
            bytes::<f64>(xyz)?,
        ]
        .into_iter()
        .try_fold(solver_bytes, |sum, bytes| {
            sum.checked_add(bytes).ok_or(BYTE_OVERFLOW)
        })?;
        if known_device_bytes > max_device_bytes {
            return Err(CudaError::InvalidInput(
                "resident CSA known workspace exceeds device byte limit",
            ));
        }

        Ok(Self {
            bank_poses,
            best_pose,
            bank_torsions,
            best_torsions,
            round_poses: Span {
                offset: 0,
                count: round,
            },
            round_torsions: Span {
                offset: 0,
                count: round_torsions,
            },
            round_parents: Span {
                offset: 0,
                count: parents,
            },
            task_state: Span {
                offset: 0,
                count: 1,
            },
            bank_xyz,
            round_xyz,
            known_device_bytes,
        })
    }
}

const INDEX_OVERFLOW: CudaError = CudaError::InvalidInput("resident CSA index exceeds u32");
const BYTE_OVERFLOW: CudaError = CudaError::InvalidInput("resident CSA byte count overflow");

fn index_count(count: usize) -> Result<u32, CudaError> {
    u32::try_from(count).map_err(|_| INDEX_OVERFLOW)
}

fn adjacent_spans(first: u32, second: u32, stride: u32) -> Result<(Span, Span), CudaError> {
    let first = first.checked_mul(stride).ok_or(INDEX_OVERFLOW)?;
    let second = second.checked_mul(stride).ok_or(INDEX_OVERFLOW)?;
    first.checked_add(second).ok_or(INDEX_OVERFLOW)?;
    Ok((
        Span {
            offset: 0,
            count: first,
        },
        Span {
            offset: first,
            count: second,
        },
    ))
}

fn bytes<T>(count: u32) -> Result<u64, CudaError> {
    u64::from(count)
        .checked_mul(size_of::<T>() as u64)
        .ok_or(BYTE_OVERFLOW)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape() -> CsaResidentShape {
        CsaResidentShape {
            atoms: 7,
            heavy_atoms: 5,
            torsions: 2,
            moving_atoms: 6,
            intra_pairs: 3,
            bank_size: 4,
            seeds_per_round: 2,
            children_per_seed: 3,
        }
    }

    #[test]
    fn bounds_round_rows_and_keeps_best_outside_the_bank() {
        let layout = CsaResidentLayout::checked(shape(), 6, u64::MAX).unwrap();
        let span = |offset, count| Span { offset, count };
        assert_eq!(layout.bank_poses, span(0, 4));
        assert_eq!(layout.best_pose, span(4, 1));
        assert_eq!(layout.bank_torsions, span(0, 8));
        assert_eq!(layout.best_torsions, span(8, 2));
        assert_eq!(layout.round_poses, span(0, 6));
        assert_eq!(layout.round_torsions, span(0, 12));
        assert_eq!(layout.round_parents, span(0, 2));
        assert_eq!(layout.task_state, span(0, 1));
        assert_eq!(layout.bank_xyz, span(0, 60));
        assert_eq!(layout.round_xyz, span(60, 90));
        assert!(matches!(
            CsaResidentLayout::checked(shape(), 5, u64::MAX),
            Err(CudaError::LaunchLimit(_))
        ));

        let mut init_wider = shape();
        init_wider.children_per_seed = 1;
        assert_eq!(
            CsaResidentLayout::checked(init_wider, 4, u64::MAX)
                .unwrap()
                .round_poses
                .count,
            4
        );

        let mut seeds_exceed_bank = shape();
        seeds_exceed_bank.seeds_per_round = usize::MAX;
        let layout = CsaResidentLayout::checked(seeds_exceed_bank, 12, u64::MAX).unwrap();
        assert_eq!(layout.round_parents.count, 4);
        assert_eq!(layout.round_poses.count, 12);
    }

    #[test]
    fn checks_known_bytes_and_preserves_empty_torsion_spans() {
        let rigid = CsaResidentShape {
            torsions: 0,
            moving_atoms: 0,
            intra_pairs: 0,
            ..shape()
        };
        let solver = GpuLocalOptWorkspace::estimate_workspace_device_bytes(6, 7, 0, 0, 0).unwrap();
        let extra = 5 * (size_of::<FdVec3F32>() + size_of::<FdVec4F32>())
            + size_of::<f32>()
            + 150 * size_of::<f64>();
        let limit = solver + extra as u64;
        let layout = CsaResidentLayout::checked(rigid, 6, limit).unwrap();
        assert_eq!(layout.known_device_bytes, limit);
        assert_eq!(layout.bank_torsions.count, 0);
        assert_eq!(layout.best_torsions.count, 0);
        assert_eq!(layout.round_torsions.count, 0);
        assert!(CsaResidentLayout::checked(rigid, 6, limit - 1).is_err());
        assert!(CsaResidentLayout::checked(rigid, 6, 0).is_err());
    }

    #[test]
    fn rejects_invalid_shapes_and_overflowing_indices() {
        let u32_max = u32::MAX as usize;
        let invalid = [
            CsaResidentShape {
                atoms: 0,
                ..shape()
            },
            CsaResidentShape {
                heavy_atoms: 0,
                ..shape()
            },
            CsaResidentShape {
                heavy_atoms: 8,
                ..shape()
            },
            CsaResidentShape {
                bank_size: 0,
                ..shape()
            },
            CsaResidentShape {
                seeds_per_round: 0,
                ..shape()
            },
            CsaResidentShape {
                children_per_seed: 0,
                ..shape()
            },
            CsaResidentShape {
                children_per_seed: u32_max,
                ..shape()
            },
            CsaResidentShape {
                atoms: u32_max,
                ..shape()
            },
            CsaResidentShape {
                torsions: u32_max,
                ..shape()
            },
            CsaResidentShape {
                torsions: u32_max / 5,
                ..shape()
            },
            CsaResidentShape {
                atoms: u32_max / 6,
                heavy_atoms: u32_max / 6,
                ..shape()
            },
            CsaResidentShape {
                atoms: 150_000_000,
                heavy_atoms: 150_000_000,
                ..shape()
            },
        ];
        for shape in invalid {
            assert!(
                CsaResidentLayout::checked(shape, u32::MAX, u64::MAX).is_err(),
                "accepted invalid shape {shape:?}"
            );
        }
    }

    #[test]
    fn propagates_solver_byte_overflow_after_shape_checks() {
        // This leaves both resident pose torsion rows within u32. The solver's
        // square auxiliary buffer still exceeds the representable byte count.
        let oversized_solver = CsaResidentShape {
            atoms: 1,
            heavy_atoms: 1,
            torsions: u32::MAX as usize / 2,
            moving_atoms: 0,
            intra_pairs: 0,
            bank_size: 1,
            seeds_per_round: 1,
            children_per_seed: 1,
        };
        assert_eq!(
            CsaResidentLayout::checked(oversized_solver, 1, u64::MAX),
            Err(BYTE_OVERFLOW)
        );
    }
}
