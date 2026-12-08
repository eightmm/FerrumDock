//! Fixed-pose FerrumScore S0 CUDA energy components and ligand gradients.
use crate::atom_rows::local_position;
use crate::{CudaError, CudaSession};
use fd_core::Vec3;
use fd_scoring::ferrum::{FerrumAtom, IntraPair, IntraScale, PhysicalEvaluation, PhysicalTerms};
use fd_scoring::molecular::SearchBox;

#[path = "../../../device/fd-cuda-kernels/src/ferrum_abi.rs"]
pub(crate) mod abi;
use abi::{Neighbor, Site};

fn pack_site(atom: &FerrumAtom, position: [f32; 3]) -> Result<Site, CudaError> {
    let params = fd_scoring::ferrum::parameters(atom.atomic_number)
        .map_err(|_| CudaError::InvalidInput("unsupported FerrumScore element"))?;
    Ok(Site {
        position,
        x: params.x as f32,
        depth: params.depth as f32,
        radius: params.radius as f32,
    })
}

fn adjacency(count: usize, pairs: &[IntraPair]) -> Result<(Vec<u32>, Vec<Neighbor>), CudaError> {
    crate::atom_rows::adjacency(
        count,
        pairs.iter().map(|p| {
            (
                p.a,
                p.b,
                match p.scale {
                    IntraScale::OneFour => 0.5,
                    IntraScale::Nonbonded => 1.0,
                },
            )
        }),
    )
}

/// Evaluate the fixed S0 physical model in FP32. Each ligand heavy atom owns
/// its gradient. The host adds the five device-computed components in FP64.
pub fn evaluate_s0(
    session: &CudaSession,
    receptor: &[FerrumAtom],
    ligand: &[FerrumAtom],
    pairs: &[IntraPair],
) -> Result<PhysicalEvaluation, CudaError> {
    let (receptor, ligand) =
        crate::atom_rows::pack_molecules(receptor, ligand, |s| s.position, pack_site)?;
    let (offsets, edges) = adjacency(ligand.len(), pairs)?;
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        let rows = crate::driver::evaluate_atom_rows(
            session,
            &receptor,
            &ligand,
            &offsets,
            &edges,
            receptor.len() as u32,
        )?;
        let mut terms = PhysicalTerms::default();
        let mut gradients = Vec::with_capacity(rows.len());
        for row in rows {
            if row.status != 0 || !row.terms.iter().chain(&row.gradient).all(|v| v.is_finite()) {
                return Err(CudaError::InvalidInput(
                    "singular or nonfinite FerrumScore device result",
                ));
            }
            add_terms(&mut terms, row.terms);
            let [x, y, z] = row.gradient.map(f64::from);
            gradients.push(fd_core::Vec3::new(x, y, z));
        }
        Ok(PhysicalEvaluation {
            terms,
            ligand_gradients: gradients,
        })
    }
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    {
        let _ = (session, receptor, offsets, edges);
        Err(CudaError::DriverLibraryUnavailable)
    }
}

fn add_terms(terms: &mut PhysicalTerms, row: [f32; 5]) {
    let [ir, ia, b, lr, la] = row.map(f64::from);
    terms.inter_lj_repulsive += ir;
    terms.inter_lj_attractive += ia;
    terms.inter_steric_barrier += b;
    terms.intra_lj_repulsive += lr;
    terms.intra_lj_attractive += la;
}

/// Pose-major heavy-atom world coordinates for a single ligand topology.
/// Template atom order defines the CSR and the Cartesian gradient order.
#[derive(Clone, Copy, Debug)]
pub struct S0PoseBatch<'a> {
    pub receptor: &'a [FerrumAtom],
    pub ligand: &'a [FerrumAtom],
    pub pairs: &'a [IntraPair],
    pub coordinates: &'a [Vec3],
    pub pose_count: usize,
    pub search_box: Option<SearchBox>,
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct S0PoseValue {
    pub terms: PhysicalTerms,
    pub box_penalty: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct S0PoseGradient {
    pub value: S0PoseValue,
    pub ligand_gradients: Vec<Vec3>,
    pub box_gradients: Vec<Vec3>,
}

pub(crate) struct PackedBatch {
    pub(crate) receptor: Vec<Site>,
    pub(crate) ligand: Vec<Site>,
    pub(crate) offsets: Vec<u32>,
    pub(crate) edges: Vec<Neighbor>,
    pub(crate) config: abi::PoseConfig,
}

fn pack_batch(batch: &S0PoseBatch<'_>) -> Result<PackedBatch, CudaError> {
    pack_batch_translated(batch, Vec3::ZERO)
}

// The optimizer scores reference geometry around its local pivot and carries
// only translation relative to the FP64 base pose on device.
fn pack_batch_translated(
    batch: &S0PoseBatch<'_>,
    base_translation: Vec3,
) -> Result<PackedBatch, CudaError> {
    let rows = batch.coordinates.len();
    if rows == 0
        || rows > u32::MAX as usize
        || batch.receptor.is_empty()
        || batch.receptor.len() > u32::MAX as usize
        || batch.ligand.len().checked_mul(batch.pose_count) != Some(rows)
    {
        return Err(CudaError::InvalidInput(
            "invalid FerrumScore pose dimensions",
        ));
    }
    let origin = batch.coordinates[0];
    let world_origin = origin + base_translation;
    let (receptor, config) = pack_frame(
        batch.receptor,
        batch.ligand.len(),
        batch.search_box,
        world_origin,
    )?;
    let (offsets, edges) = adjacency(batch.ligand.len(), batch.pairs)?;
    let template = batch
        .ligand
        .iter()
        .map(|a| {
            if !a.position.is_finite() {
                return Err(CudaError::InvalidInput("nonfinite ligand template"));
            }
            pack_site(a, [0.0; 3])
        })
        .collect::<Result<Vec<_>, _>>()?;
    let ligand = template
        .iter()
        .cycle()
        .zip(batch.coordinates)
        .map(|(site, &position)| {
            Ok(Site {
                position: local_position(position, origin)?,
                ..*site
            })
        })
        .collect::<Result<_, CudaError>>()?;
    Ok(PackedBatch {
        receptor,
        ligand,
        offsets,
        edges,
        config,
    })
}

pub(crate) fn pack_frame(
    receptor: &[FerrumAtom],
    ligand_count: usize,
    search_box: Option<SearchBox>,
    world_origin: Vec3,
) -> Result<(Vec<Site>, abi::PoseConfig), CudaError> {
    let mut config = abi::PoseConfig {
        receptor_count: receptor.len() as u32,
        atoms: ligand_count as u32,
        ..Default::default()
    };
    if let Some(bounds) = search_box {
        bounds
            .validate()
            .map_err(|_| CudaError::InvalidInput("invalid FerrumScore box"))?;
        config.low = local_position(bounds.min_corner(), world_origin)?;
        config.high = local_position(bounds.max_corner(), world_origin)?;
        config.stiffness = bounds.penalty_stiffness as f32;
        if (0..3).any(|k| config.low[k] >= config.high[k])
            || !config.stiffness.is_finite()
            || (bounds.penalty_stiffness > 0.0 && config.stiffness == 0.0)
        {
            return Err(CudaError::InvalidInput("box exceeds local FP32 range"));
        }
    }
    let receptor = receptor
        .iter()
        .map(|a| pack_site(a, local_position(a.position, world_origin)?))
        .collect::<Result<_, _>>()?;
    Ok((receptor, config))
}

fn evaluate_rows(
    session: &CudaSession,
    batch: &S0PoseBatch<'_>,
    gradients: bool,
) -> Result<Vec<abi::PoseRow>, CudaError> {
    let PackedBatch {
        receptor,
        ligand,
        offsets,
        edges,
        config,
    } = pack_batch(batch)?;
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        crate::driver::ferrum_pose_rows(
            session, &receptor, &ligand, &offsets, &edges, config, gradients,
        )
    }
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    {
        let _ = (session, receptor, ligand, offsets, edges, config, gradients);
        Err(CudaError::DriverLibraryUnavailable)
    }
}

fn pose_value(rows: &[abi::PoseRow]) -> Result<S0PoseValue, CudaError> {
    let mut value = S0PoseValue::default();
    for row in rows {
        if row.physical.status != 0
            || !row.penalty.is_finite()
            || !row.physical.terms.iter().all(|x| x.is_finite())
        {
            return Err(CudaError::InvalidInput(
                "singular or nonfinite FerrumScore pose result",
            ));
        }
        add_terms(&mut value.terms, row.physical.terms);
        value.box_penalty += f64::from(row.penalty);
    }
    Ok(value)
}

/// Evaluate energies and separate box penalties in pose order.
pub fn evaluate_s0_pose_values(
    session: &CudaSession,
    batch: &S0PoseBatch<'_>,
) -> Result<Vec<S0PoseValue>, CudaError> {
    evaluate_rows(session, batch, false)?
        .chunks_exact(batch.ligand.len())
        .map(pose_value)
        .collect()
}

/// Evaluate energies and independent physical and box Cartesian derivatives.
pub fn evaluate_s0_pose_gradients(
    session: &CudaSession,
    batch: &S0PoseBatch<'_>,
) -> Result<Vec<S0PoseGradient>, CudaError> {
    let rows = evaluate_rows(session, batch, true)?;
    rows.chunks_exact(batch.ligand.len())
        .map(|pose| {
            let value = pose_value(pose)?;
            let mut ligand_gradients = Vec::with_capacity(pose.len());
            let mut box_gradients = Vec::with_capacity(pose.len());
            for row in pose {
                let vector = |xyz: [f32; 3]| {
                    let [x, y, z] = xyz.map(f64::from);
                    let v = Vec3::new(x, y, z);
                    if v.is_finite() {
                        Ok(v)
                    } else {
                        Err(CudaError::InvalidInput(
                            "nonfinite FerrumScore pose gradient",
                        ))
                    }
                };
                ligand_gradients.push(vector(row.physical.gradient)?);
                box_gradients.push(vector(row.box_gradient)?);
            }
            Ok(S0PoseGradient {
                value,
                ligand_gradients,
                box_gradients,
            })
        })
        .collect()
}

/// Direct S0 at one fixed chart, with a prepared-heavy to full-geometry map.
#[derive(Clone, Copy, Debug)]
pub struct S0Opt00Request<'a> {
    pub receptor: &'a [FerrumAtom],
    pub ligand: &'a [FerrumAtom],
    pub heavy_atoms: &'a [usize],
    pub pairs: &'a [IntraPair],
    pub kinematics: &'a fd_core::MolecularKinematics,
    pub pose: &'a fd_core::Pose,
    pub search_box: Option<SearchBox>,
    pub options: crate::LocalOptOptions,
}

/// Same prepared system and search budget for every independent base pose.
#[derive(Clone, Copy, Debug)]
pub struct S0Opt00BatchRequest<'a> {
    pub receptor: &'a [FerrumAtom],
    pub ligand: &'a [FerrumAtom],
    pub heavy_atoms: &'a [usize],
    pub pairs: &'a [IntraPair],
    pub kinematics: &'a fd_core::MolecularKinematics,
    pub poses: &'a [fd_core::Pose],
    pub search_box: Option<SearchBox>,
    pub options: crate::LocalOptOptions,
}

#[derive(Clone, Debug)]
pub struct S0Opt00Result {
    pub pose: fd_core::Pose,
    pub value: Option<S0PoseValue>,
    pub termination: crate::LocalOptTermination,
    pub iterations: u32,
    pub evaluations: u32,
    pub line_search_steps: u32,
    pub replay_evaluations: u32,
    pub gradient_norm: f32,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub(crate) struct PopulationFrame {
    pub(crate) packed: PackedOpt,
    pub(crate) starts: Vec<crate::LocalOptPoseF32>,
    pub(crate) translation_origin: Vec3,
    world_origin: Vec3,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
impl PopulationFrame {
    pub(crate) fn new(
        batch: &S0Opt00BatchRequest<'_>,
        local_opt: crate::LocalOptOptions,
    ) -> Result<Self, CudaError> {
        const INVALID: CudaError =
            CudaError::InvalidInput("invalid S0 population cohort or optimizer options");
        let first = batch.poses.first().ok_or(INVALID)?;
        if batch.options != local_opt {
            return Err(INVALID);
        }
        let packed = pack_opt(&S0Opt00Request {
            receptor: batch.receptor,
            ligand: batch.ligand,
            pairs: batch.pairs,
            heavy_atoms: batch.heavy_atoms,
            kinematics: batch.kinematics,
            pose: first,
            search_box: batch.search_box,
            options: local_opt,
        })?;
        let world_origin =
            batch.kinematics.reference_coords()[batch.heavy_atoms[0]] + first.translation;
        let starts = batch
            .poses
            .iter()
            .map(|pose| {
                pose.validate().map_err(|_| INVALID)?;
                let translation =
                    crate::atom_rows::local_position(pose.translation, first.translation)?;
                let (q, torsions) = pack_base(pose)?;
                Ok(crate::LocalOptPoseF32 {
                    translation,
                    orientation: [q.w, q.x, q.y, q.z],
                    torsions,
                })
            })
            .collect::<Result<Vec<_>, CudaError>>()?;
        Ok(Self {
            packed,
            starts,
            translation_origin: first.translation,
            world_origin,
        })
    }

    pub(crate) fn translate_bounds(&self, min: &mut [f64; 3], max: &mut [f64; 3]) {
        let origin = self.world_origin;
        for (axis, offset) in [origin.x, origin.y, origin.z].into_iter().enumerate() {
            min[axis] -= offset;
            max[axis] -= offset;
        }
    }
}

pub(crate) struct PackedOpt {
    pub(crate) batch: PackedBatch,
    pub(crate) heavy: Vec<u32>,
    pub(crate) atoms: Vec<crate::FdLocalOptAtomF32>,
    pub(crate) joints: Vec<crate::FdTorsionJointU32>,
    pub(crate) moving: Vec<u32>,
    pub(crate) config: crate::FdLocalOptConfigF32,
    pub(crate) translation: crate::FdVec3F32,
    pub(crate) orientation: crate::FdVec4F32,
    pub(crate) torsions: Vec<f32>,
    pub(crate) vectors: usize,
    pub(crate) hessian: usize,
}

fn opt_workspace(nt: usize) -> Result<(usize, usize), CudaError> {
    let dim = u32::try_from(nt)
        .map_err(|_| CudaError::InvalidInput("S0 torsion count exceeds u32"))?
        .checked_add(6)
        .ok_or(CudaError::InvalidInput("S0 dimension overflow"))? as usize;
    let vectors = dim
        .checked_mul(8)
        .ok_or(CudaError::InvalidInput("S0 vector span overflow"))?;
    let hessian = crate::local_opt::local_opt_aux_stride(dim)
        .filter(|&n| n <= isize::MAX as usize / 4)
        .ok_or(CudaError::InvalidInput("S0 Hessian span overflow"))?;
    Ok((vectors, hessian))
}

pub(crate) fn pack_opt(r: &S0Opt00Request<'_>) -> Result<PackedOpt, CudaError> {
    let invalid = CudaError::InvalidInput("invalid S0 optimization dimensions");
    let count =
        |n| u32::try_from(n).map_err(|_| CudaError::InvalidInput("S0 dimension exceeds u32"));
    r.options.validate()?;
    // At most one search per iteration slot. A failed search consumes the
    // last slot because it immediately terminates the solve.
    r.options
        .max_iterations
        .min(r.options.max_evaluations - 1)
        .checked_mul(r.options.max_line_search_steps)
        .ok_or(CudaError::InvalidInput("line-search receipt exceeds u32"))?;
    r.pose
        .validate()
        .map_err(|_| CudaError::InvalidInput("invalid S0 base pose"))?;
    let reference = r.kinematics.reference_coords();
    count(reference.len())?;
    let nt = r.kinematics.joints().len();
    let (vectors, hessian) = opt_workspace(nt)?;
    if r.pose.torsions.len() != nt || r.ligand.is_empty() || r.ligand.len() != r.heavy_atoms.len() {
        return Err(invalid);
    }
    let mut seen = vec![false; reference.len()];
    let mut heavy = Vec::with_capacity(r.ligand.len());
    let mut coordinates = Vec::with_capacity(r.ligand.len());
    for (&i, site) in r.heavy_atoms.iter().zip(r.ligand) {
        if i >= seen.len()
            || seen[i]
            || !site.position.is_finite()
            || (reference[i] - site.position).norm() > 1e-6
        {
            return Err(CudaError::InvalidInput(
                "invalid S0 heavy atom reference mapping",
            ));
        }
        seen[i] = true;
        heavy.push(count(i)?);
        coordinates.push(reference[i]);
    }
    let origin = coordinates[0];
    let batch = pack_batch_translated(
        &S0PoseBatch {
            receptor: r.receptor,
            ligand: r.ligand,
            pairs: r.pairs,
            coordinates: &coordinates,
            pose_count: 1,
            search_box: r.search_box,
        },
        r.pose.translation,
    )?;
    let atoms = reference
        .iter()
        .map(|&p| {
            let [ref_x, ref_y, ref_z] = local_position(p, origin)?;
            Ok(crate::FdLocalOptAtomF32 {
                ref_x,
                ref_y,
                ref_z,
                ..Default::default()
            })
        })
        .collect::<Result<_, CudaError>>()?;
    let mut moving = Vec::new();
    let mut joints = Vec::with_capacity(nt);
    for j in r.kinematics.joints() {
        let moving_offset = count(moving.len())?;
        let moving_len = count(j.moving_atoms.len())?;
        moving_offset
            .checked_add(moving_len)
            .ok_or(CudaError::InvalidInput("S0 moving span overflow"))?;
        moving.extend(j.moving_atoms.iter().map(|&i| i as u32));
        joints.push(crate::FdTorsionJointU32 {
            parent_atom: count(j.parent_atom)?,
            child_atom: count(j.child_atom)?,
            moving_offset,
            moving_len,
        });
    }
    let config = crate::local_opt::chart_config(
        local_position(r.kinematics.pivot_ref(), origin)?,
        r.options,
    );
    let translation = crate::FdVec3F32::default();
    let (orientation, torsions) = pack_base(r.pose)?;
    Ok(PackedOpt {
        batch,
        heavy,
        atoms,
        joints,
        moving,
        config,
        translation,
        orientation,
        torsions,
        vectors,
        hessian,
    })
}

pub(crate) fn pack_base(pose: &fd_core::Pose) -> Result<(crate::FdVec4F32, Vec<f32>), CudaError> {
    let q = pose.orientation;
    let orientation = crate::FdVec4F32 {
        w: q.w() as f32,
        x: q.x() as f32,
        y: q.y() as f32,
        z: q.z() as f32,
    };
    let torsions = pose
        .torsions
        .iter()
        .map(|&a| {
            fd_core::wrap_angle_pi(a)
                .map(|angle| angle as f32)
                .map_err(|_| CudaError::InvalidInput("invalid S0 base torsion"))
        })
        .collect::<Result<_, _>>()?;
    Ok((orientation, torsions))
}

/// Run scalar BFGS/Armijo on device and replay the emitted pose once when
/// the initial evaluation succeeded. Chart-rejected trials count as search
/// attempts and consume no scorer calls.
pub fn minimize_s0_opt00(
    session: &CudaSession,
    r: &S0Opt00Request<'_>,
) -> Result<S0Opt00Result, CudaError> {
    let packed = pack_opt(r)?;
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        let (summary, t, q, torsions) = crate::driver::ferrum_opt00(session, &packed)?;
        finish_solve(session, r, summary, t, q, torsions)
    }
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    {
        let _ = (session, packed);
        Err(CudaError::DriverLibraryUnavailable)
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn finish_solve(
    session: &CudaSession,
    r: &S0Opt00Request<'_>,
    summary: crate::FdLocalOptSummaryF32,
    t: crate::FdVec3F32,
    q: crate::FdVec4F32,
    torsions: Vec<f32>,
) -> Result<S0Opt00Result, CudaError> {
    let invalid = summary.status == abi::INVALID_INITIAL;
    let termination = if invalid {
        crate::LocalOptTermination::NumericalFailure
    } else {
        crate::LocalOptTermination::from_status(summary.status)?
    };
    let pose = fd_core::Pose {
        translation: r.pose.translation + Vec3::new(t.x.into(), t.y.into(), t.z.into()),
        orientation: fd_core::UnitQuaternion::new_normalized(
            q.w.into(),
            q.x.into(),
            q.y.into(),
            q.z.into(),
        )
        .map_err(|_| CudaError::InvalidInput("invalid emitted S0 quaternion"))?,
        torsions: torsions.into_iter().map(f64::from).collect(),
    };
    pose.validate()
        .map_err(|_| CudaError::InvalidInput("invalid emitted S0 pose"))?;
    let value = if invalid {
        None
    } else {
        let mut all = vec![Vec3::ZERO; r.kinematics.reference_coords().len()];
        r.kinematics
            .apply_pose(&pose, &mut all)
            .map_err(|_| CudaError::InvalidInput("invalid S0 replay geometry"))?;
        let coordinates: Vec<_> = r.heavy_atoms.iter().map(|&i| all[i]).collect();
        Some(
            evaluate_s0_pose_values(
                session,
                &S0PoseBatch {
                    receptor: r.receptor,
                    ligand: r.ligand,
                    pairs: r.pairs,
                    coordinates: &coordinates,
                    pose_count: 1,
                    search_box: r.search_box,
                },
            )?[0],
        )
    };
    Ok(S0Opt00Result {
        pose,
        value,
        termination,
        iterations: summary.iterations,
        evaluations: summary.evaluations,
        line_search_steps: summary.line_search_steps,
        replay_evaluations: u32::from(value.is_some()),
        gradient_norm: summary.gradient_norm,
    })
}

/// Minimize an ordered cohort with one CUDA solver launch and replay each valid emitted pose.
pub fn minimize_s0_opt00_batch(
    session: &CudaSession,
    batch: &S0Opt00BatchRequest<'_>,
) -> Result<Vec<S0Opt00Result>, CudaError> {
    let first = batch
        .poses
        .first()
        .ok_or(CudaError::InvalidInput("empty S0 optimizer cohort"))?;
    let request = S0Opt00Request {
        receptor: batch.receptor,
        ligand: batch.ligand,
        heavy_atoms: batch.heavy_atoms,
        pairs: batch.pairs,
        kinematics: batch.kinematics,
        pose: first,
        search_box: batch.search_box,
        options: batch.options,
    };
    let packed = pack_opt(&request)?;
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        let results = crate::driver::ferrum_opt00_batch(session, &packed, batch)?;
        results
            .into_iter()
            .zip(batch.poses)
            .map(|((summary, t, q, angles), pose)| {
                finish_solve(
                    session,
                    &S0Opt00Request { pose, ..request },
                    summary,
                    t,
                    q,
                    angles,
                )
            })
            .collect()
    }
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    {
        let _ = (session, packed);
        Err(CudaError::DriverLibraryUnavailable)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn opt00_packs_wrapped_base_torsions() {
        let reference = vec![
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(2.0, 1.0, 0.0),
        ];
        let joint = fd_core::TorsionJoint {
            parent_atom: 0,
            child_atom: 1,
            moving_atoms: vec![1, 2],
        };
        let mol = fd_core::MolecularKinematics::new(reference, Vec3::ZERO, vec![joint]).unwrap();
        let sites = [FerrumAtom {
            atomic_number: 6,
            position: Vec3::ZERO,
        }];
        let mut pose = fd_core::Pose::identity(1);
        pose.torsions[0] = 100_000_000.5;
        let request = S0Opt00Request {
            receptor: &sites,
            ligand: &sites,
            heavy_atoms: &[0],
            pairs: &[],
            kinematics: &mol,
            pose: &pose,
            search_box: None,
            options: Default::default(),
        };
        let expected = fd_core::LocalChart::new(pose.clone())
            .unwrap()
            .pose_at(&[0.0; 7])
            .unwrap();
        assert_eq!(
            pack_opt(&request).unwrap().torsions[0],
            expected.torsions[0] as f32
        );
    }

    #[test]
    fn opt00_packing_checks_mapping_and_receipt_capacity() {
        assert!(opt_workspace(u32::MAX as usize - 6).is_err());
        assert!(opt_workspace(u32::MAX as usize).is_err());
        let atom = FerrumAtom {
            atomic_number: 6,
            position: Vec3::ZERO,
        };
        let mol = fd_core::MolecularKinematics::new(vec![Vec3::ZERO], Vec3::ZERO, vec![]).unwrap();
        let pose = fd_core::Pose::identity(0);
        let sites = [atom];
        let options = crate::LocalOptOptions {
            max_iterations: 2,
            max_evaluations: 3,
            max_line_search_steps: u32::MAX / 2,
            ..Default::default()
        };
        let request = S0Opt00Request {
            receptor: &sites,
            ligand: &sites,
            heavy_atoms: &[0],
            pairs: &[],
            kinematics: &mol,
            pose: &pose,
            search_box: None,
            options,
        };
        let packed = pack_opt(&request).unwrap();
        assert_eq!(packed.vectors, 48);
        assert_eq!(packed.heavy, [0]);
        assert!(pack_opt(&S0Opt00Request {
            options: crate::LocalOptOptions {
                max_line_search_steps: u32::MAX / 2 + 1,
                ..options
            },
            ..request
        })
        .is_err());
        for malformed in [
            S0Opt00Request {
                heavy_atoms: &[1],
                ..request
            },
            S0Opt00Request {
                ligand: &[atom, atom],
                heavy_atoms: &[0, 0],
                ..request
            },
            S0Opt00Request {
                heavy_atoms: &[],
                ..request
            },
        ] {
            assert!(pack_opt(&malformed).is_err());
        }
    }

    #[test]
    fn pose_packing_preserves_a_common_frame_and_rejects_bad_spans_and_boxes() {
        let point = Vec3::new(2.0, -1.0, 4.0);
        let atom = FerrumAtom {
            atomic_number: 6,
            position: point,
        };
        let sites = [atom];
        let coordinates = [point, point + Vec3::new(2.5, -1.0, 0.5)];
        let bounds = SearchBox::new(point, Vec3::new(4.0, 6.0, 8.0)).unwrap();
        let batch = S0PoseBatch {
            receptor: &sites,
            ligand: &sites,
            pairs: &[],
            coordinates: &coordinates,
            pose_count: 2,
            search_box: Some(bounds),
        };
        let packed = pack_batch(&batch).unwrap();
        assert_eq!(packed.offsets, [0, 0]);
        assert!(packed.edges.is_empty());
        let shift = Vec3::new(1e9, -1e9, 2e9);
        let moved = [FerrumAtom {
            position: point + shift,
            ..atom
        }];
        let translated = pack_batch(&S0PoseBatch {
            receptor: &moved,
            ligand: &moved,
            coordinates: &coordinates.map(|p| p + shift),
            search_box: Some(SearchBox {
                center: bounds.center + shift,
                ..bounds
            }),
            ..batch
        })
        .unwrap();
        assert_eq!(packed.config.low, translated.config.low);
        assert_eq!(packed.config.high, translated.config.high);
        assert_eq!(packed.receptor[0].position, translated.receptor[0].position);
        assert_eq!(packed.ligand[1].position, translated.ligand[1].position);
        for invalid in [
            S0PoseBatch {
                coordinates: &[],
                ..batch
            },
            S0PoseBatch {
                pose_count: 0,
                ..batch
            },
            S0PoseBatch {
                pose_count: usize::MAX,
                ligand: &[atom, atom],
                ..batch
            },
            S0PoseBatch {
                coordinates: &[point, Vec3::new(f64::MAX, 0.0, 0.0)],
                ..batch
            },
            S0PoseBatch {
                receptor: &[],
                ..batch
            },
            S0PoseBatch {
                ligand: &[FerrumAtom {
                    atomic_number: 0,
                    ..atom
                }],
                ..batch
            },
            S0PoseBatch {
                search_box: Some(SearchBox {
                    center: Vec3::new(1e10, 0.0, 0.0),
                    ..bounds
                }),
                ..batch
            },
            S0PoseBatch {
                search_box: Some(SearchBox {
                    penalty_stiffness: f64::MAX,
                    ..bounds
                }),
                ..batch
            },
        ] {
            assert!(pack_batch(&invalid).is_err());
        }
    }

    #[test]
    fn csr_retains_both_endpoints_and_one_four_scaling() {
        let p = IntraPair {
            a: 2,
            b: 0,
            scale: IntraScale::OneFour,
        };
        let (offsets, edges) = adjacency(3, &[p]).unwrap();
        assert_eq!(offsets, [0, 1, 1, 2]);
        assert_eq!((edges[0].atom, edges[1].atom), (2, 0));
        assert!(edges.iter().all(|n| n.scale == 0.5));
        assert!(adjacency(3, &[p, IntraPair { a: 0, b: 2, ..p }]).is_err());
        assert!(adjacency(2, &[p]).is_err());
    }
}
