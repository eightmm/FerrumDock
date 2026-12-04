//! Bounded device-side CSA bank replacement and greedy LGA archive selection.
use crate::{CudaError, GpuReceptorGrid, PairBatchTiming};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum DiversityMode {
    CsaBank = 0,
    OrderedArchive = 1,
}

#[derive(Clone, Copy, Debug)]
pub struct DiversityPlan {
    pub mode: DiversityMode,
    pub atoms: u32,
    pub initial: u32,
    pub capacity: u32,
    pub cutoff: f64,
}

impl DiversityPlan {
    pub(crate) fn validate(self, poses: usize, coords: usize) -> Result<u32, CudaError> {
        if self.atoms == 0
            || self.capacity == 0
            || self.initial > self.capacity
            || self.capacity > u32::MAX - 2
            || poses > (u32::MAX - 2) as usize
            || poses <= self.initial as usize
            || self.capacity as usize > poses
            || !self.cutoff.is_finite()
            || self.cutoff < 0.0
            || (self.mode == DiversityMode::CsaBank && self.cutoff == 0.0)
            || (self.mode == DiversityMode::OrderedArchive && self.initial != 0)
            || poses
                .checked_mul(self.atoms as usize)
                .and_then(|n| n.checked_mul(3))
                != Some(coords)
        {
            return Err(CudaError::InvalidInput(
                "invalid population diversity shape or cutoff",
            ));
        }
        Ok(poses as u32)
    }
}

/// Device allocations for coordinates, ranks, slots, distances and decisions.
/// Includes one decision per pose, an upper bound for batches with an initial bank.
pub fn workspace_bytes(poses: usize, atoms: usize, capacity: usize) -> Option<u64> {
    let p = u64::try_from(poses).ok()?;
    let a = u64::try_from(atoms).ok()?;
    p.checked_mul(a)?
        .checked_mul(24)?
        .checked_add(p.checked_mul(8)?)?
        .checked_add(u64::try_from(capacity).ok()?.checked_mul(12)?)
}

impl GpuReceptorGrid {
    /// Receptor-frame heavy atom coordinates occupy contiguous XYZ triples in
    /// pose order. A lower rank denotes a better objective/tie-break key.
    /// Each offered pose receives its written bank slot or None for rejection.
    pub fn select_population(
        &self,
        plan: DiversityPlan,
        xyz: &[f64],
        ranks: &[u32],
    ) -> Result<(Vec<Option<usize>>, PairBatchTiming), CudaError> {
        let count = plan.validate(ranks.len(), xyz.len())?;
        if !xyz.iter().all(|x| x.is_finite()) {
            return Err(CudaError::InvalidInput("nonfinite population coordinates"));
        }
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            use crate::{CudaBuffer, CudaEvent, CudaStream};
            use std::time::Instant;
            let start = Instant::now();
            let ctx = self.context();
            let function = ctx.function("fd_population_diversity_f64")?;
            let stream = CudaStream::create(ctx.clone())?;
            let coords = CudaBuffer::alloc(ctx.clone(), xyz.len())?;
            let scores = CudaBuffer::alloc(ctx.clone(), ranks.len())?;
            let slots = CudaBuffer::alloc(ctx.clone(), plan.capacity as usize)?;
            let distances = CudaBuffer::alloc(ctx.clone(), plan.capacity as usize)?;
            let decisions = CudaBuffer::alloc(ctx.clone(), (count - plan.initial) as usize)?;
            let begin = CudaEvent::create(ctx.clone())?;
            let end = CudaEvent::create(ctx.clone())?;
            let upload = Instant::now();
            coords.copy_from_slice(xyz)?;
            scores.copy_from_slice(ranks)?;
            let htod_ms = upload.elapsed().as_secs_f64() * 1000.0;
            begin.record(&stream)?;
            function.launch_population_diversity(
                &stream, &coords, &scores, &slots, &distances, &decisions, plan,
            )?;
            end.record(&stream)?;
            stream.synchronize()?;
            let kernel_ms = f64::from(begin.elapsed_ms(&end)?);
            let mut output = vec![u32::MAX; decisions.len()];
            let download = Instant::now();
            decisions.copy_to_slice(&mut output)?;
            let dtoh_ms = download.elapsed().as_secs_f64() * 1000.0;
            let updates = output
                .into_iter()
                .map(|slot| match slot {
                    u32::MAX => Ok(None),
                    n if n < plan.capacity => Ok(Some(n as usize)),
                    _ => Err(CudaError::InvalidInput(
                        "invalid device diversity decision or nonfinite RMSD",
                    )),
                })
                .collect::<Result<Vec<_>, _>>()?;
            let device = self.info();
            Ok((
                updates,
                PairBatchTiming {
                    htod_ms,
                    kernel_ms,
                    dtoh_ms,
                    total_ms: start.elapsed().as_secs_f64() * 1000.0,
                    device_name: device.name.clone(),
                    driver_version: device.driver_version,
                    compute_capability: (device.compute_major, device.compute_minor),
                    ptx_source: crate::RUST_PTX_SOURCE,
                },
            ))
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        {
            let _ = count;
            Err(CudaError::DriverLibraryUnavailable)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_layout_and_limits() {
        let mut plan = DiversityPlan {
            mode: DiversityMode::CsaBank,
            atoms: 2,
            initial: 2,
            capacity: 3,
            cutoff: 1.0,
        };
        assert_eq!(plan.validate(4, 24).unwrap(), 4);
        assert_eq!(workspace_bytes(4, 2, 3), Some(260));
        assert!(plan.validate(4, 23).is_err());
        assert!(plan.validate(2, 12).is_err());
        plan.mode = DiversityMode::OrderedArchive;
        assert!(plan.validate(4, 24).is_err());
        assert!(workspace_bytes(usize::MAX, usize::MAX, 1).is_none());
    }
}

#[cfg(all(test, target_os = "linux", target_pointer_width = "64"))]
mod device_tests {
    use super::*;
    use crate::{CudaSession, FdGridHeaderF32};
    #[test]
    #[ignore = "requires one visible NVIDIA device"]
    fn ordered_bank_and_archive_updates_match_reference_boundaries() {
        let session = CudaSession::new(0).unwrap();
        let header = FdGridHeaderF32 {
            spacing: 1.0,
            nx: 2,
            ny: 2,
            nz: 2,
            num_types: 19,
            box_max_x: 1.0,
            box_max_y: 1.0,
            box_max_z: 1.0,
            ..FdGridHeaderF32::default()
        };
        let grid = session.upload_grid(header, &[0.0; 8 * 19]).unwrap();
        // Tie between the two incumbents at x=1 must select the first slot.
        // The following offer sees the replaced member. At the cutoff a pose
        // is distinct and competes for the worst incumbent instead.
        let xs = [0.0, 2.0, 1.0, 1.125, 4.0, 6.0];
        let coords: Vec<_> = xs.into_iter().flat_map(|x| [x, 0.0, 0.0]).collect();
        let ranks = [2, 3, 1, 2, 0, 4];
        let mut plan = DiversityPlan {
            mode: DiversityMode::CsaBank,
            atoms: 1,
            initial: 2,
            capacity: 2,
            cutoff: 1.25,
        };
        let (updates, _) = grid.select_population(plan, &coords, &ranks).unwrap();
        assert_eq!(updates, [Some(0), None, Some(1), None]);
        plan.mode = DiversityMode::OrderedArchive;
        plan.initial = 0;
        plan.capacity = 3;
        plan.cutoff = 1.0;
        assert_eq!(
            grid.select_population(plan, &coords, &ranks).unwrap().0,
            [Some(0), Some(1), Some(2), None, None, None]
        );
    }
}
