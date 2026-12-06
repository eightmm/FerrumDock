//! Bounded-memory FP32 direct molecular scoring on unchanged, pose-major coordinates.

use crate::{
    CudaError, CudaScoringProfile, CudaSession, FdAtomSiteF32, FdIntraPairU32,
    FdLigandAtomTemplateF32, FdPoseEnergyGradOutF32, FdVec3F32,
};
/// Bounds, penalty and array lengths for direct fixed-pose scoring. All
/// positions are in angstroms and stiffness is in kcal/mol/angstrom^2.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct FdDirectConfig {
    pub low: [f32; 3],
    pub high: [f32; 3],
    pub stiffness: f32,
    pub receptors: u32,
    pub atoms: u32,
    pub pairs: u32,
    pub profile: u32,
}
const _: () = {
    assert!(core::mem::size_of::<FdDirectConfig>() == 44);
    assert!(core::mem::align_of::<FdDirectConfig>() == 4);
    assert!(core::mem::offset_of!(FdDirectConfig, low) == 0);
    assert!(core::mem::offset_of!(FdDirectConfig, high) == 12);
    assert!(core::mem::offset_of!(FdDirectConfig, stiffness) == 24);
    assert!(core::mem::offset_of!(FdDirectConfig, receptors) == 28);
    assert!(core::mem::offset_of!(FdDirectConfig, atoms) == 32);
    assert!(core::mem::offset_of!(FdDirectConfig, pairs) == 36);
    assert!(core::mem::offset_of!(FdDirectConfig, profile) == 40);
};

/// Receptor sites must carry the radii and donor/acceptor flags of `profile`.
/// Ligand atoms and intramolecular pairs refer to the prepared scoring-site order.
pub struct DirectPoseBatch<'a> {
    pub profile: CudaScoringProfile,
    pub receptor: &'a [FdAtomSiteF32],
    pub atoms: &'a [FdLigandAtomTemplateF32],
    pub pairs: &'a [FdIntraPairU32],
    pub coords: &'a [FdVec3F32],
    pub poses: usize,
    pub box_min: [f32; 3],
    pub box_max: [f32; 3],
    pub penalty_stiffness: f32,
}

impl DirectPoseBatch<'_> {
    fn config(&self) -> Result<FdDirectConfig, CudaError> {
        crate::grid::validate_batch(
            self.atoms,
            self.pairs,
            self.profile.default_weights(),
            self.coords,
            self.poses,
        )?;
        if self.receptor.is_empty()
            || self.receptor.len() > u32::MAX as usize
            || self.receptor.iter().any(|site| {
                ![site.x, site.y, site.z, site.radius]
                    .iter()
                    .all(|x| x.is_finite())
                    || site.radius <= 0.0
                    || site.flags & !7 != 0
                    || site._pad != 0
            })
            || self.atoms.iter().any(|atom| {
                self.profile.xs_radius(atom.type_id) != Some(atom.radius)
                    || CudaScoringProfile::xs_flags(atom.type_id) != Some(atom.flags)
            })
        {
            return Err(CudaError::InvalidInput(
                "invalid direct scoring sites or profile",
            ));
        }
        if !self.penalty_stiffness.is_finite()
            || self.penalty_stiffness < 0.0
            || self
                .box_min
                .iter()
                .zip(self.box_max)
                .any(|(&low, high)| !low.is_finite() || !high.is_finite() || low >= high)
        {
            return Err(CudaError::InvalidInput("invalid direct scoring box"));
        }
        Ok(FdDirectConfig {
            low: self.box_min,
            high: self.box_max,
            stiffness: self.penalty_stiffness,
            receptors: self.receptor.len() as u32,
            atoms: self.atoms.len() as u32,
            pairs: self.pairs.len() as u32,
            profile: self.profile as u32,
        })
    }
}

/// Evaluate all receptor–ligand and declared variable intra pairs on device.
/// Box penalties are calculated on device in the same unmodified coordinate frame.
/// Singular pairs set the corresponding pose status. Nonfinite output fails the batch.
pub fn score_direct_poses(
    session: &CudaSession,
    batch: &DirectPoseBatch<'_>,
) -> Result<Vec<FdPoseEnergyGradOutF32>, CudaError> {
    let config = batch.config()?;
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        use crate::{CudaBuffer, CudaStream};
        let context = &session.context;
        let stream = CudaStream::create(context.clone())?;
        let function = context.function("fd_direct_pose_energy_f32")?;
        let receptor = CudaBuffer::from_slice(context, batch.receptor)?;
        let atoms = CudaBuffer::from_slice(context, batch.atoms)?;
        let pairs = CudaBuffer::from_slice(context, batch.pairs)?;
        let coords = CudaBuffer::from_slice(context, batch.coords)?;
        let weights = CudaBuffer::from_slice(context, &[batch.profile.default_weights()])?;
        let params = CudaBuffer::from_slice(context, &[config])?;
        let output = CudaBuffer::alloc(context.clone(), batch.poses)?;
        function.launch_direct(
            &stream, &receptor, &atoms, &pairs, &coords, &weights, &params, &output, config,
        )?;
        stream.synchronize()?;
        let mut values = vec![FdPoseEnergyGradOutF32::default(); batch.poses];
        output.copy_to_slice(&mut values)?;
        if values.iter().any(|v| {
            v.status > 1
                || ![
                    v.inter_energy,
                    v.intra_energy,
                    v.box_penalty,
                    v.total_energy,
                ]
                .iter()
                .all(|e| e.is_finite())
        }) {
            return Err(CudaError::InvalidInput("nonfinite direct pose energy"));
        }
        Ok(values)
    }
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    {
        let _ = (config, session);
        Err(CudaError::DriverLibraryUnavailable)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_batch_rejects_invalid_spans_profiles_and_boxes_before_upload() {
        let profile = CudaScoringProfile::Vinardo;
        let receptor = [profile.xs_site(0, [1.0, 2.0, 3.0]).unwrap()];
        let atoms = [FdLigandAtomTemplateF32 {
            type_id: 0,
            radius: profile.xs_radius(0).unwrap(),
            flags: 1,
            _pad: 0,
        }];
        let coords = [FdVec3F32::default(); 2];
        let mut batch = DirectPoseBatch {
            profile,
            receptor: &receptor,
            atoms: &atoms,
            coords: &coords,
            pairs: &[],
            poses: 2,
            box_min: [-2.0; 3],
            box_max: [2.0; 3],
            penalty_stiffness: 10.0,
        };
        let config = batch.config().unwrap();
        assert_eq!(
            (config.receptors, config.atoms, config.pairs, config.profile),
            (1, 1, 0, 1)
        );
        batch.poses = 1;
        assert!(batch.config().is_err());
        batch.poses = 2;
        batch.profile = CudaScoringProfile::Vina;
        assert!(batch.config().is_err());
        batch.profile = profile;
        batch.box_max[2] = batch.box_min[2];
        assert!(batch.config().is_err());
    }
}
