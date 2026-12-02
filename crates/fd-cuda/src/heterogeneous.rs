//! Checked host packing for the future multi-ligand CUDA launch.
//!
//! This is an experimental host contract, not an active CUDA kernel ABI.
//! Atom/joint/pair indexes remain ligand-local; flat array spans and chain
//! owners are explicit. The current single-ligand backend is unchanged.

use std::collections::BTreeSet;
use std::mem::size_of;

use crate::{
    CudaError, CudaScoringProfile, FdIntraPairU32, FdLocalOptAtomF32, FdTorsionJointU32,
    GpuLocalOptWorkspace, LocalOptLigandDesc, FD_NO_XS_TYPE,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub offset: u32,
    pub count: u32,
}

fn invalid(message: &'static str) -> CudaError {
    CudaError::InvalidInput(message)
}

fn span(offset: usize, count: usize) -> Result<Span, CudaError> {
    let offset = u32::try_from(offset).map_err(|_| invalid("batch offset exceeds u32"))?;
    let count = u32::try_from(count).map_err(|_| invalid("batch length exceeds u32"))?;
    offset
        .checked_add(count)
        .ok_or_else(|| invalid("batch span exceeds u32"))?;
    Ok(Span { offset, count })
}

fn add(a: u64, b: u64) -> Result<u64, CudaError> {
    a.checked_add(b)
        .ok_or_else(|| invalid("batch allocation size overflow"))
}

fn bytes<T>(count: usize) -> Result<u64, CudaError> {
    (count as u64)
        .checked_mul(size_of::<T>() as u64)
        .ok_or_else(|| invalid("batch allocation size overflow"))
}

#[derive(Clone, Copy, Debug)]
pub struct LigandTask<'a> {
    pub task_id: u64,
    pub ligand: &'a LocalOptLigandDesc,
    pub chains: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LigandRange {
    pub atoms: Span,
    pub joints: Span,
    pub pairs: Span,
    pub moving_atoms: Span,
    pub chains: Span,
    pub pivot_ref: [f32; 3],
    pub dof: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChainOwner {
    pub ligand_index: u32,
    pub local_chain: u32,
}

#[derive(Debug)]
pub struct PackedLigands {
    pub profile: CudaScoringProfile,
    pub task_ids: Vec<u64>,
    pub ranges: Vec<LigandRange>,
    pub atoms: Vec<FdLocalOptAtomF32>,
    pub joints: Vec<FdTorsionJointU32>,
    pub moving_atoms: Vec<u32>,
    pub pairs: Vec<FdIntraPairU32>,
    pub chain_owners: Vec<ChainOwner>,
    /// Sum of existing per-ligand workspace reservations plus metadata.
    /// Excludes receptor grid, module, allocator overhead and future kernel
    /// scratch. This is a planning estimate, not an exact future allocation.
    pub estimated_device_bytes: u64,
}

#[derive(Clone, Copy)]
struct Counts {
    atoms: usize,
    joints: usize,
    moving: usize,
    pairs: usize,
    chains: usize,
}

fn extend_count(total: &mut usize, count: usize) -> Result<Span, CudaError> {
    let range = span(*total, count)?;
    *total = total
        .checked_add(count)
        .ok_or_else(|| invalid("batch count overflow"))?;
    Ok(range)
}

/// Pack only validated compatible ligands for one selected receptor grid and
/// profile. Grid identity, optimizer configuration, device capacity and
/// execution ownership are caller responsibilities; they cannot be inferred
/// from these atom buffers. No scientific effort is reduced to fit a budget.
pub fn pack(
    tasks: &[LigandTask<'_>],
    profile: CudaScoringProfile,
    estimated_budget_bytes: u64,
) -> Result<PackedLigands, CudaError> {
    if tasks.is_empty() || estimated_budget_bytes == 0 {
        return Err(invalid("nonempty tasks and positive budget required"));
    }
    span(0, tasks.len())?;
    let mut ids = BTreeSet::new();
    let mut counts = Counts {
        atoms: 0,
        joints: 0,
        moving: 0,
        pairs: 0,
        chains: 0,
    };
    let mut ranges = Vec::new();
    let mut estimated = 0_u64;
    // Check shape, IDs and byte arithmetic before constructing large arrays.
    for task in tasks {
        if !ids.insert(task.task_id) || task.chains == 0 {
            return Err(invalid("duplicate task ID or zero chains"));
        }
        let ligand = task.ligand;
        ligand.validate()?;
        for atom in &ligand.atoms {
            if atom.type_id != FD_NO_XS_TYPE
                && (profile.xs_radius(atom.type_id) != Some(atom.radius)
                    || CudaScoringProfile::xs_flags(atom.type_id) != Some(atom.flags))
            {
                return Err(invalid("ligand parameters mismatch batch scoring profile"));
            }
        }
        let moving = ligand.joints.iter().try_fold(0_usize, |sum, joint| {
            sum.checked_add(joint.moving_atoms.len())
                .ok_or_else(|| invalid("moving atom count overflow"))
        })?;
        let range = LigandRange {
            atoms: extend_count(&mut counts.atoms, ligand.atoms.len())?,
            joints: extend_count(&mut counts.joints, ligand.joints.len())?,
            pairs: extend_count(&mut counts.pairs, ligand.intra_pairs.len())?,
            moving_atoms: extend_count(&mut counts.moving, moving)?,
            chains: extend_count(&mut counts.chains, task.chains as usize)?,
            pivot_ref: ligand.pivot_ref,
            dof: u32::try_from(6 + ligand.joints.len())
                .map_err(|_| invalid("ligand DOF exceeds u32"))?,
        };
        let workspace = GpuLocalOptWorkspace::estimate_workspace_device_bytes(
            task.chains as usize,
            ligand.atoms.len(),
            ligand.joints.len(),
            moving,
            ligand.intra_pairs.len(),
        )
        .ok_or_else(|| invalid("ligand workspace size overflow"))?;
        estimated = add(estimated, workspace)?;
        estimated = add(estimated, bytes::<LigandRange>(1)?)?;
        estimated = add(estimated, bytes::<ChainOwner>(task.chains as usize)?)?;
        if estimated > estimated_budget_bytes {
            return Err(invalid("batch exceeds estimated device budget"));
        }
        ranges.push(range);
    }

    let mut packed = PackedLigands {
        profile,
        task_ids: tasks.iter().map(|task| task.task_id).collect(),
        ranges,
        atoms: Vec::new(),
        joints: Vec::new(),
        moving_atoms: Vec::new(),
        pairs: Vec::new(),
        chain_owners: Vec::new(),
        estimated_device_bytes: estimated,
    };
    // Fallible reservations: an invalid/oversized batch never reaches CUDA.
    packed
        .atoms
        .try_reserve_exact(counts.atoms)
        .map_err(|_| invalid("cannot reserve batch atoms"))?;
    packed
        .joints
        .try_reserve_exact(counts.joints)
        .map_err(|_| invalid("cannot reserve batch joints"))?;
    packed
        .moving_atoms
        .try_reserve_exact(counts.moving)
        .map_err(|_| invalid("cannot reserve moving atoms"))?;
    packed
        .pairs
        .try_reserve_exact(counts.pairs)
        .map_err(|_| invalid("cannot reserve batch pairs"))?;
    packed
        .chain_owners
        .try_reserve_exact(counts.chains)
        .map_err(|_| invalid("cannot reserve chain owners"))?;
    for (ligand_index, task) in tasks.iter().enumerate() {
        let ligand = task.ligand;
        packed.atoms.extend_from_slice(&ligand.atoms);
        packed.pairs.extend_from_slice(&ligand.intra_pairs);
        for joint in &ligand.joints {
            // moving_offset is global; values and axis indexes are local
            // to the owning ligand. Never rebase twice in a future kernel.
            let moving = span(packed.moving_atoms.len(), joint.moving_atoms.len())?;
            packed.joints.push(FdTorsionJointU32 {
                parent_atom: joint.parent_atom,
                child_atom: joint.child_atom,
                moving_offset: moving.offset,
                moving_len: moving.count,
            });
            packed.moving_atoms.extend_from_slice(&joint.moving_atoms);
        }
        packed
            .chain_owners
            .extend((0..task.chains).map(|local_chain| ChainOwner {
                ligand_index: ligand_index as u32,
                local_chain,
            }));
    }
    Ok(packed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ligand(n: usize) -> LocalOptLigandDesc {
        LocalOptLigandDesc {
            atoms: (0..n)
                .map(|i| FdLocalOptAtomF32 {
                    ref_x: i as f32,
                    ref_y: 0.0,
                    ref_z: 0.0,
                    radius: CudaScoringProfile::Vina.xs_radius(0).unwrap(),
                    type_id: 0,
                    flags: CudaScoringProfile::xs_flags(0).unwrap(),
                    _pad0: 0,
                    _pad1: 0,
                })
                .collect(),
            pivot_ref: [0.0; 3],
            joints: Vec::new(),
            intra_pairs: Vec::new(),
        }
    }

    #[test]
    fn independent_ligand_ranges_and_chain_identity() {
        let a = ligand(2);
        let b = ligand(3);
        let tasks = [
            LigandTask {
                task_id: 42,
                ligand: &a,
                chains: 2,
            },
            LigandTask {
                task_id: 17,
                ligand: &b,
                chains: 3,
            },
        ];
        let packed = pack(&tasks, CudaScoringProfile::Vina, 1 << 30).unwrap();
        assert_eq!(packed.task_ids, vec![42, 17]);
        assert_eq!(
            packed.ranges[1].atoms,
            Span {
                offset: 2,
                count: 3
            }
        );
        assert_eq!(
            packed.ranges[1].chains,
            Span {
                offset: 2,
                count: 3
            }
        );
        assert_eq!(packed.chain_owners.len(), 5);
        assert_eq!(
            packed.chain_owners[4],
            ChainOwner {
                ligand_index: 1,
                local_chain: 2
            }
        );
        assert_eq!(packed.atoms.len(), 5);
        assert!(pack(&tasks, CudaScoringProfile::Vina, 1).is_err());
        assert!(pack(&[tasks[0], tasks[0]], CudaScoringProfile::Vina, 1 << 30).is_err());
    }

    #[test]
    fn rejects_mismatched_profile_and_offset_overflow() {
        let mut a = ligand(2);
        a.atoms[0].radius = 99.0;
        assert!(pack(
            &[LigandTask {
                task_id: 1,
                ligand: &a,
                chains: 1
            }],
            CudaScoringProfile::Vina,
            1 << 30
        )
        .is_err());
        assert!(span(u32::MAX as usize, 1).is_err());
    }
}
