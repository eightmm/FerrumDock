//! Bounded device-side CSA bank replacement and greedy LGA archive selection.
use crate::{CudaError, GpuReceptorGrid, PairBatchTiming};

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub(crate) mod resident_abi;

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub(crate) mod lga;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub use lga::{
    estimate_resident_lga_device_bytes, run_resident_lga, ResidentLgaAccounting,
    ResidentLgaCandidate, ResidentLgaFailure, ResidentLgaOptions, ResidentLgaResult,
    ResidentLgaSearch, ResidentLgaStop, ResidentLgaTiming, ResidentLgaWork,
};

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
mod resident_csa;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
mod resident_layout;

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub use resident_csa::{
    run_resident_csa, ResidentCsaAccounting, ResidentCsaCandidate, ResidentCsaFailure,
    ResidentCsaOptions, ResidentCsaParentSelection, ResidentCsaResult, ResidentCsaSearch,
    ResidentCsaStop, ResidentCsaTiming, ResidentCsaWork,
};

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

/// Device allocations for resident coordinates, row indices, ranks, bank slots, distances and decisions.
/// Includes one decision per pose, an upper bound for batches with an initial bank.
pub fn workspace_bytes(poses: usize, atoms: usize, capacity: usize) -> Option<u64> {
    let p = u64::try_from(poses).ok()?;
    let a = u64::try_from(atoms).ok()?;
    p.checked_mul(a)?
        .checked_mul(24)?
        .checked_add(p.checked_mul(12)?)?
        .checked_add(u64::try_from(capacity).ok()?.checked_mul(12)?)
}

/// Nominal host reservation for packed input, resident bit keys, row maps,
/// ordered ranks and transfer ranges on a 64-bit host.
pub fn host_workspace_bytes(poses: usize, atoms: usize) -> Option<u64> {
    let poses = u64::try_from(poses).ok()?;
    let stride_bytes = u64::try_from(atoms).ok()?.checked_mul(24)?;
    // One in-flight lookup key in addition to input and retained coordinate rows.
    poses
        .checked_mul(2)?
        .checked_add(1)?
        .checked_mul(stride_bytes)?
        .checked_add(poses.checked_mul(256)?)
}

// One immutable XYZ row per distinct coordinate sequence in the latest round.
// Exact bit keys guard against reusing a candidate ID across tasks or seeds.
#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
#[derive(Default)]
struct CoordinateRows {
    slots: std::collections::HashMap<Vec<u64>, u32>,
}

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
#[derive(Debug, PartialEq)]
struct Upload {
    source: usize,
    dest: usize,
    count: usize,
}

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
impl CoordinateRows {
    fn arrange(&mut self, xyz: &[f64], stride: usize, capacity: usize) -> (Vec<u32>, Vec<Upload>) {
        let mut keep = vec![false; capacity];
        let mut key = Vec::with_capacity(stride);
        let mut order = Vec::with_capacity(xyz.len() / stride);
        for row in xyz.chunks_exact(stride) {
            key.clear();
            key.extend(row.iter().map(|x| x.to_bits()));
            let selected = self.slots.get(&key).copied().unwrap_or(u32::MAX);
            if selected != u32::MAX {
                keep[selected as usize] = true;
            }
            order.push(selected);
        }
        self.slots.retain(|_, slot| keep[*slot as usize]);
        let mut free = keep.iter().enumerate().filter(|(_, used)| !**used);
        let mut uploads: Vec<Upload> = Vec::new();
        for (i, (slot, row)) in order.iter_mut().zip(xyz.chunks_exact(stride)).enumerate() {
            if *slot != u32::MAX {
                continue;
            }
            key.clear();
            key.extend(row.iter().map(|x| x.to_bits()));
            if let Some(&same) = self.slots.get(&key) {
                *slot = same;
                continue;
            }
            // At most one slot per input row. Caller verifies pose count <= capacity.
            let (dest, _) = free.next().expect("enough resident coordinate slots");
            *slot = dest as u32;
            self.slots.insert(std::mem::take(&mut key), *slot);
            if let Some(last) = uploads.last_mut() {
                if last.source + last.count == i && last.dest + last.count == dest {
                    last.count += 1;
                    continue;
                }
            }
            uploads.push(Upload {
                source: i,
                dest,
                count: 1,
            });
        }
        (order, uploads)
    }
}

/// Thread-owned coordinate bank and scratch buffers shared by diversity selections.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub struct GpuPopulationWorkspace {
    owner: std::sync::Arc<crate::CudaContext>,
    atoms: u32,
    rows: CoordinateRows,
    function: crate::CudaFunction,
    stream: crate::CudaStream,
    begin: crate::CudaEvent,
    end: crate::CudaEvent,
    coords: crate::CudaBuffer<f64>,
    order: crate::CudaBuffer<u32>,
    ranks: crate::CudaBuffer<u32>,
    slots: crate::CudaBuffer<u32>,
    distances: crate::CudaBuffer<f64>,
    decisions: crate::CudaBuffer<u32>,
}

#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
pub struct GpuPopulationWorkspace {
    _private: (),
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
impl GpuPopulationWorkspace {
    fn new(
        ctx: &std::sync::Arc<crate::CudaContext>,
        plan: DiversityPlan,
        poses: usize,
        coords: usize,
    ) -> Result<Self, CudaError> {
        use crate::{CudaBuffer, CudaEvent, CudaStream};
        Ok(Self {
            owner: ctx.clone(),
            atoms: plan.atoms,
            rows: CoordinateRows::default(),
            function: ctx.function("fd_population_diversity_f64")?,
            stream: CudaStream::create(ctx.clone())?,
            begin: CudaEvent::create(ctx.clone())?,
            end: CudaEvent::create(ctx.clone())?,
            coords: CudaBuffer::alloc(ctx.clone(), coords)?,
            order: CudaBuffer::alloc(ctx.clone(), poses)?,
            ranks: CudaBuffer::alloc(ctx.clone(), poses)?,
            slots: CudaBuffer::alloc(ctx.clone(), plan.capacity as usize)?,
            distances: CudaBuffer::alloc(ctx.clone(), plan.capacity as usize)?,
            decisions: CudaBuffer::alloc(ctx.clone(), poses)?,
        })
    }

    fn select(
        &mut self,
        plan: DiversityPlan,
        count: u32,
        xyz: &[f64],
        ranks: &[u32],
        device: &crate::CudaDeviceInfo,
        start: std::time::Instant,
    ) -> Result<(Vec<Option<usize>>, PairBatchTiming), CudaError> {
        use std::time::Instant;
        let stride = plan.atoms as usize * 3;
        let (order, uploads) = self.rows.arrange(xyz, stride, self.order.len());
        let upload = Instant::now();
        for chunk in uploads {
            let begin = chunk.source * stride;
            self.coords.copy_from_slice_at(
                chunk.dest * stride,
                &xyz[begin..begin + chunk.count * stride],
            )?;
        }
        self.order.copy_from_slice(&order)?;
        self.ranks.copy_from_slice(ranks)?;
        let htod_ms = upload.elapsed().as_secs_f64() * 1000.0;
        self.begin.record(&self.stream)?;
        self.function.launch_population_diversity(
            &self.stream,
            &self.coords,
            &self.order,
            &self.ranks,
            &self.slots,
            &self.distances,
            &self.decisions,
            plan,
            count,
        )?;
        self.end.record(&self.stream)?;
        self.stream.synchronize()?;
        let kernel_ms = f64::from(self.begin.elapsed_ms(&self.end)?);
        let mut output = vec![u32::MAX; (count - plan.initial) as usize];
        let download = Instant::now();
        self.decisions.copy_to_slice(&mut output)?;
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
}

impl GpuReceptorGrid {
    /// Evaluate a single bank update without retaining allocations.
    pub fn select_population(
        &self,
        plan: DiversityPlan,
        xyz: &[f64],
        ranks: &[u32],
    ) -> Result<(Vec<Option<usize>>, PairBatchTiming), CudaError> {
        self.select_population_cached(&mut None, plan, xyz, ranks)
    }

    /// Preserve exact receptor-frame heavy atom coordinates across successive CSA/LGA rounds.
    /// Input order and rank still govern all update decisions. Discard the workspace on an
    /// execution failure so stale or incompletely transferred state is never reused.
    pub fn select_population_cached(
        &self,
        workspace: &mut Option<GpuPopulationWorkspace>,
        plan: DiversityPlan,
        xyz: &[f64],
        ranks: &[u32],
    ) -> Result<(Vec<Option<usize>>, PairBatchTiming), CudaError> {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            GpuPopulationWorkspace::select_cached(
                workspace,
                self.context(),
                self.info(),
                plan,
                xyz,
                ranks,
            )
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        {
            let _ = (plan.validate(ranks.len(), xyz.len())?, workspace);
            if !xyz.iter().all(|x| x.is_finite()) {
                return Err(CudaError::InvalidInput("nonfinite population coordinates"));
            }
            Err(CudaError::DriverLibraryUnavailable)
        }
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
impl crate::CudaSession {
    /// Apply native diversity decisions to receptor-frame coordinates from a direct scorer.
    /// CSA processes rows in offer order and prefers lower rank labels. OrderedArchive
    /// ignores rank labels and requires rows sorted by objective with ties ordered by the caller.
    pub fn select_population_cached(
        &self,
        workspace: &mut Option<GpuPopulationWorkspace>,
        plan: DiversityPlan,
        xyz: &[f64],
        ranks: &[u32],
    ) -> Result<(Vec<Option<usize>>, PairBatchTiming), CudaError> {
        GpuPopulationWorkspace::select_cached(
            workspace,
            &self.context,
            self.device_info(),
            plan,
            xyz,
            ranks,
        )
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
impl GpuPopulationWorkspace {
    fn select_cached(
        workspace: &mut Option<Self>,
        context: &std::sync::Arc<crate::CudaContext>,
        device: &crate::CudaDeviceInfo,
        plan: DiversityPlan,
        xyz: &[f64],
        ranks: &[u32],
    ) -> Result<(Vec<Option<usize>>, PairBatchTiming), CudaError> {
        let count = plan.validate(ranks.len(), xyz.len())?;
        if !xyz.iter().all(|x| x.is_finite()) {
            return Err(CudaError::InvalidInput("nonfinite population coordinates"));
        }
        let start = std::time::Instant::now();
        if workspace.as_ref().is_none_or(|w| {
            !std::sync::Arc::ptr_eq(&w.owner, context)
                || w.atoms != plan.atoms
                || w.order.len() < ranks.len()
                || w.slots.len() < plan.capacity as usize
        }) {
            // Release the old allocation before growth, within the scheduler's reservation.
            *workspace = None;
            *workspace = Some(GpuPopulationWorkspace::new(
                context,
                plan,
                ranks.len(),
                xyz.len(),
            )?);
        }
        let result = workspace
            .as_mut()
            .expect("created above")
            .select(plan, count, xyz, ranks, device, start);
        if result.is_err() {
            *workspace = None;
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retained_rows_reorder_and_evict_without_reuploading_unchanged_coordinates() {
        let mut rows = CoordinateRows::default();
        let (map, first) = rows.arrange(&[1., 2., 3., 4., 5., 6.], 2, 3);
        assert_eq!(map, [0, 1, 2]);
        assert_eq!(
            first,
            [Upload {
                source: 0,
                dest: 0,
                count: 3
            }]
        );
        let (map, second) = rows.arrange(&[5., 6., 7., 8., 1., 2.], 2, 3);
        assert_eq!(map, [2, 1, 0]);
        assert_eq!(
            second,
            [Upload {
                source: 1,
                dest: 1,
                count: 1
            }]
        );
        let (map, third) = rows.arrange(&[7., 8., 7., 8.], 2, 3);
        assert_eq!(map, [1, 1]);
        assert!(third.is_empty());
        let (map, last) = rows.arrange(&[0., 0., -0., 0., -0., 0.], 2, 3);
        assert_eq!(map, [0, 1, 1]);
        assert_eq!(
            last,
            [Upload {
                source: 0,
                dest: 0,
                count: 2
            }]
        );
        assert_eq!(rows.slots.len(), 2);
    }

    #[test]
    fn transfer_ranges_reconstruct_exact_bits_across_changing_rounds() {
        // Exercise aliases, a short tail and evictions from noncontiguous physical slots.
        let mut cache = CoordinateRows::default();
        let mut physical = [u64::MAX; 7 * 3];
        let mut state = 42_u64;
        for round in 0..64 {
            let mut xyz = Vec::new();
            for _ in 0..1 + round % 7 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let n = ((state >> 32) % 10) as f64;
                xyz.extend([n, -n, if n < 5. { 0. } else { -0. }]);
            }
            let (order, updates) = cache.arrange(&xyz, 3, 7);
            for chunk in updates {
                let span = &xyz[chunk.source * 3..(chunk.source + chunk.count) * 3];
                for (dest, src) in physical[chunk.dest * 3..].iter_mut().zip(span) {
                    *dest = src.to_bits();
                }
            }
            for (logical, row) in order.iter().zip(xyz.as_chunks::<3>().0) {
                let start = *logical as usize * 3;
                assert!(physical[start..start + 3]
                    .iter()
                    .zip(row)
                    .all(|(a, b)| *a == b.to_bits()));
            }
        }
    }

    #[test]
    fn bundled_population_kernel_uses_the_resident_row_abi() {
        let formals = crate::RUST_BUNDLED_PTX
            .split_once(".visible .entry fd_population_diversity_f64(")
            .unwrap()
            .1
            .split_once(')')
            .unwrap()
            .0;
        let mut parameters = formals.lines().map(str::trim).filter(|s| !s.is_empty());
        for prefix in [".param .u64 .ptr "; 6]
            .into_iter()
            .chain([".param .u32 "; 5])
            .chain([".param .f64 ", ".param .u32 "])
        {
            assert!(parameters
                .next()
                .is_some_and(|line| line.starts_with(prefix)));
        }
        assert!(parameters.next().is_none());
    }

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
        assert_eq!(workspace_bytes(4, 2, 3), Some(276));
        assert_eq!(host_workspace_bytes(4, 2), Some(1456));
        assert!(host_workspace_bytes(usize::MAX, usize::MAX).is_none());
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
        let mut workspace = None;
        let (updates, _) = grid
            .select_population_cached(&mut workspace, plan, &coords, &ranks)
            .unwrap();
        assert_eq!(updates, [Some(0), None, Some(1), None]);
        // Start from the survivors in their new bank order. Two offers are
        // resident at non-identity physical offsets, and the last offer is new.
        let next: Vec<_> = [1.0, 4.0, 2.0, 6.25]
            .into_iter()
            .flat_map(|x| [x, 0.0, 0.0])
            .collect();
        let next_ranks = [1, 0, 2, 3];
        let (reference, _) = grid.select_population(plan, &next, &next_ranks).unwrap();
        assert_eq!(
            grid.select_population_cached(&mut workspace, plan, &next, &next_ranks)
                .unwrap()
                .0,
            reference
        );
        plan.mode = DiversityMode::OrderedArchive;
        plan.initial = 0;
        plan.capacity = 3;
        plan.cutoff = 1.0;
        assert_eq!(
            grid.select_population(plan, &coords, &ranks).unwrap().0,
            [Some(0), Some(1), Some(2), None, None, None]
        );
        // The session entry point reuses one workspace across both modes.
        let mut direct = None;
        let mut plan = DiversityPlan {
            mode: DiversityMode::CsaBank,
            atoms: 1,
            initial: 0,
            capacity: 2,
            cutoff: 0.5,
        };
        let mut select = |plan, xs: [f64; 3], ranks: [u32; 3]| {
            let xyz: Vec<_> = xs.into_iter().flat_map(|x| [x, 0.0, 0.0]).collect();
            session
                .select_population_cached(&mut direct, plan, &xyz, &ranks)
                .unwrap()
                .0
        };
        assert_eq!(
            select(plan, [2.0, 2.25, 6.0], [2, 1, 0]),
            [Some(0), Some(0), Some(1)]
        );
        plan.mode = DiversityMode::OrderedArchive;
        assert_eq!(
            select(plan, [6.0, 2.25, 2.0], [0, 1, 2]),
            [Some(0), Some(1), None]
        );
    }
}
