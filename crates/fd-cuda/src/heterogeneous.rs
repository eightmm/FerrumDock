//! Checked host packing for multi-ligand CUDA launches.
//!
//! Atom indexes remain ligand-local. Array spans, joint moving-atom offsets
//! and pose ownership are explicit.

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

/// Device ABI for one explicit start in a ragged thread-per-pose BFGS launch.
/// Offsets are element counts in their respective arrays.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FdRaggedLocalOptPoseU32 {
    pub atom_offset: u32,
    pub num_atoms: u32,
    pub joint_offset: u32,
    pub num_torsions: u32,
    pub pair_offset: u32,
    pub num_pairs: u32,
    pub torsion_offset: u32,
    pub coord_offset: u32,
    pub vec_offset: u32,
    pub aux_offset: u32,
    pub config_index: u32,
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
    /// Device reservation for the packing path. Excludes the receptor grid,
    /// module and allocator overhead. The public planner sums existing
    /// per-ligand workspace estimates and metadata.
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

struct PackingPlan {
    ranges: Vec<LigandRange>,
    counts: Counts,
    estimated: u64,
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
    let plan = plan_packing(tasks, profile, Some(estimated_budget_bytes))?;
    pack_planned(tasks, profile, plan)
}

fn plan_packing(
    tasks: &[LigandTask<'_>],
    profile: CudaScoringProfile,
    estimated_budget_bytes: Option<u64>,
) -> Result<PackingPlan, CudaError> {
    if tasks.is_empty() || estimated_budget_bytes == Some(0) {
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
        if let Some(budget) = estimated_budget_bytes {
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
            if estimated > budget {
                return Err(invalid("batch exceeds estimated device budget"));
            }
        }
        ranges.push(range);
    }
    Ok(PackingPlan {
        ranges,
        counts,
        estimated,
    })
}

fn pack_planned(
    tasks: &[LigandTask<'_>],
    profile: CudaScoringProfile,
    plan: PackingPlan,
) -> Result<PackedLigands, CudaError> {
    let PackingPlan {
        ranges,
        counts,
        estimated,
    } = plan;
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
            // to the owning ligand.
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

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
pub(crate) struct RaggedPacking {
    pub ligands: PackedLigands,
    pub poses: Vec<FdRaggedLocalOptPoseU32>,
    pub scratch: RaggedScratch,
}

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
#[derive(Default)]
pub(crate) struct RaggedScratch {
    pub torsions: usize,
    pub coords: usize,
    pub vecs: usize,
    pub aux: usize,
}

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
impl RaggedScratch {
    fn extend(
        &mut self,
        range: &LigandRange,
        config_index: u32,
        reserve_lbfgs: bool,
    ) -> Result<impl Iterator<Item = FdRaggedLocalOptPoseU32>, CudaError> {
        let dim = range.dof as usize;
        let overflow = || invalid("ragged local opt workspace size overflow");
        let vec_stride = dim.checked_mul(8).ok_or_else(overflow)?;
        // BFGS uses a dense Hessian. The kernel's homogeneous aux stride also
        // allows an L-BFGS ring, but the ragged entry always passes pose zero.
        let aux_stride = if reserve_lbfgs {
            crate::local_opt::local_opt_aux_stride(dim)
        } else {
            dim.checked_mul(dim)
        }
        .ok_or_else(overflow)?;
        let count = range.chains.count;
        let reserve = |total: &mut usize, stride| {
            extend_count(
                total,
                (count as usize).checked_mul(stride).ok_or_else(overflow)?,
            )
        };
        let torsions = reserve(&mut self.torsions, range.joints.count as usize)?;
        let coords = reserve(&mut self.coords, range.atoms.count as usize)?;
        let vecs = reserve(&mut self.vecs, vec_stride)?;
        let aux = reserve(&mut self.aux, aux_stride)?;
        let LigandRange {
            atoms,
            joints,
            pairs,
            ..
        } = *range;
        // Each full range end was checked above before computing narrower
        // per-pose spans. The nonzero pose count also bounds each stride.
        Ok((0..count).map(move |local| FdRaggedLocalOptPoseU32 {
            atom_offset: atoms.offset,
            num_atoms: atoms.count,
            joint_offset: joints.offset,
            num_torsions: joints.count,
            pair_offset: pairs.offset,
            num_pairs: pairs.count,
            torsion_offset: torsions.offset + local * joints.count,
            coord_offset: coords.offset + local * atoms.count,
            vec_offset: vecs.offset + local * vec_stride as u32,
            aux_offset: aux.offset + local * aux_stride as u32,
            config_index,
        }))
    }

    fn device_bytes(&self, plan: &PackingPlan) -> Result<u64, CudaError> {
        use crate::{
            FdLocalOptConfigF32, FdLocalOptSummaryF32, FdVec3F32, FdVec4F32, FdVinaWeightsF32,
        };

        let counts = plan.counts;
        let trans_bytes = bytes::<FdVec3F32>(counts.chains)?;
        let quat_bytes = bytes::<FdVec4F32>(counts.chains)?;
        let torsion_bytes = bytes::<f32>(self.torsions.max(1))?;
        let coord_bytes = bytes::<FdVec3F32>(self.coords)?;
        [
            bytes::<FdLocalOptAtomF32>(counts.atoms)?,
            bytes::<FdTorsionJointU32>(counts.joints.max(1))?,
            bytes::<u32>(counts.moving.max(1))?,
            bytes::<FdIntraPairU32>(counts.pairs.max(1))?,
            bytes::<FdVinaWeightsF32>(1)?,
            bytes::<FdLocalOptConfigF32>(plan.ranges.len())?,
            add(trans_bytes, trans_bytes)?,
            add(quat_bytes, quat_bytes)?,
            add(torsion_bytes, torsion_bytes)?,
            bytes::<FdLocalOptSummaryF32>(counts.chains)?,
            add(coord_bytes, coord_bytes)?,
            bytes::<f32>(self.vecs)?,
            bytes::<f32>(self.aux)?,
            bytes::<FdRaggedLocalOptPoseU32>(counts.chains)?,
        ]
        .into_iter()
        .try_fold(0, add)
    }
}

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
pub(crate) fn pack_ragged(
    tasks: &[LigandTask<'_>],
    profile: CudaScoringProfile,
    budget: u64,
) -> Result<RaggedPacking, CudaError> {
    pack_ragged_with_history(tasks, profile, budget, false)
}

/// Resident opt01 uses the same descriptors with room for the full L-BFGS
/// history for each chain, including small systems where it exceeds dim².
#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
pub(crate) fn pack_ragged_with_history(
    tasks: &[LigandTask<'_>],
    profile: CudaScoringProfile,
    budget: u64,
    reserve_lbfgs: bool,
) -> Result<RaggedPacking, CudaError> {
    let mut plan = plan_packing(tasks, profile, None)?;
    let mut scratch = RaggedScratch::default();
    let groups = plan
        .ranges
        .iter()
        .enumerate()
        .map(|(index, range)| scratch.extend(range, index as u32, reserve_lbfgs))
        .collect::<Result<Vec<_>, _>>()?;
    let device_bytes = scratch.device_bytes(&plan)?;
    if device_bytes > budget {
        return Err(invalid(
            "ragged local opt batch exceeds device workspace budget",
        ));
    }
    let mut poses = Vec::new();
    poses
        .try_reserve_exact(plan.counts.chains)
        .map_err(|_| invalid("cannot reserve ragged pose descriptors"))?;
    poses.extend(groups.into_iter().flatten());
    plan.estimated = device_bytes;
    Ok(RaggedPacking {
        ligands: pack_planned(tasks, profile, plan)?,
        poses,
        scratch,
    })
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

    #[test]
    fn ragged_descriptor_matches_the_device_abi() {
        use std::mem::{align_of, offset_of};

        type Pose = FdRaggedLocalOptPoseU32;
        assert_eq!(size_of::<Pose>(), 44);
        assert_eq!(align_of::<Pose>(), 4);
        assert_eq!(
            [
                offset_of!(Pose, atom_offset),
                offset_of!(Pose, num_atoms),
                offset_of!(Pose, joint_offset),
                offset_of!(Pose, num_torsions),
                offset_of!(Pose, pair_offset),
                offset_of!(Pose, num_pairs),
                offset_of!(Pose, torsion_offset),
                offset_of!(Pose, coord_offset),
                offset_of!(Pose, vec_offset),
                offset_of!(Pose, aux_offset),
                offset_of!(Pose, config_index),
            ],
            std::array::from_fn(|index| index * size_of::<u32>())
        );
    }

    #[test]
    fn ragged_layout_packs_mixed_sizes_at_the_exact_byte_cap() {
        use crate::TorsionJointDesc;

        let joint = |parent_atom, child_atom, moving_atoms| TorsionJointDesc {
            parent_atom,
            child_atom,
            moving_atoms,
        };
        let mut a = ligand(3);
        a.joints.push(joint(0, 1, vec![2]));
        a.intra_pairs.push(FdIntraPairU32 {
            atom_a: 0,
            atom_b: 2,
        });
        let b = ligand(2);
        let mut c = ligand(4);
        c.joints = vec![joint(0, 1, vec![2, 3]), joint(1, 2, vec![3])];
        c.intra_pairs.push(FdIntraPairU32 {
            atom_a: 0,
            atom_b: 3,
        });
        let tasks = [
            LigandTask {
                task_id: 42,
                ligand: &a,
                chains: 2,
            },
            LigandTask {
                task_id: 17,
                ligand: &b,
                chains: 1,
            },
            LigandTask {
                task_id: 99,
                ligand: &c,
                chains: 2,
            },
        ];
        let packed = pack_ragged(&tasks, CudaScoringProfile::Vina, 4132).unwrap();
        assert!(pack_ragged(&tasks, CudaScoringProfile::Vina, 4131).is_err());
        assert_eq!(packed.ligands.estimated_device_bytes, 4132);
        assert_eq!(packed.ligands.task_ids, [42, 17, 99]);
        assert_eq!(packed.ligands.moving_atoms, [2, 2, 3, 3]);
        assert_eq!(packed.ligands.joints[2].moving_offset, 3);
        assert_eq!(packed.ligands.joints[2].parent_atom, 1);
        assert_eq!(packed.ligands.pairs[1].atom_b, 3);
        let records: Vec<_> = packed
            .poses
            .iter()
            .map(|p| {
                [
                    p.atom_offset,
                    p.num_atoms,
                    p.joint_offset,
                    p.num_torsions,
                    p.pair_offset,
                    p.num_pairs,
                    p.torsion_offset,
                    p.coord_offset,
                    p.vec_offset,
                    p.aux_offset,
                    p.config_index,
                ]
            })
            .collect();
        assert_eq!(
            records,
            [
                [0, 3, 0, 1, 0, 1, 0, 0, 0, 0, 0],
                [0, 3, 0, 1, 0, 1, 1, 3, 56, 49, 0],
                [3, 2, 1, 0, 1, 0, 2, 6, 112, 98, 1],
                [5, 4, 1, 2, 1, 1, 2, 8, 160, 134, 2],
                [5, 4, 1, 2, 1, 1, 4, 12, 224, 198, 2],
            ]
        );
        let scratch = packed.scratch;
        assert_eq!(
            [scratch.torsions, scratch.coords, scratch.vecs, scratch.aux],
            [6, 16, 288, 262]
        );
    }

    #[test]
    fn ragged_layout_rejects_aggregate_span_overflow_before_reserving_poses() {
        let rigid = ligand(1);
        // Each ligand fits u32 vector indexes independently. Together they
        // exceed the end of that index space by at most one pose per ligand.
        let chains = u32::MAX / (2 * 8 * 6) + 1;
        let tasks = [
            LigandTask {
                task_id: 1,
                ligand: &rigid,
                chains,
            },
            LigandTask {
                task_id: 2,
                ligand: &rigid,
                chains,
            },
        ];
        assert!(matches!(
            pack_ragged(&tasks, CudaScoringProfile::Vina, u64::MAX),
            Err(CudaError::InvalidInput("batch span exceeds u32"))
        ));
    }
}
