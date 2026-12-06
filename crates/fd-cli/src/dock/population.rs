//! Bridge the population search references to native direct-RMSD decisions.
use super::*;
use fd_cuda::population::{DiversityMode, DiversityPlan};
use fd_optim::mc_search::{PopulationDiversity, PopulationMode};

pub(crate) fn validate_device_diversity(
    enabled: bool,
    backend: BackendKind,
    strategy: SearchStrategyKind,
    metric: RmsdMetricKind,
) -> Result<bool, (u8, String)> {
    if enabled
        && (backend != BackendKind::Cuda
            || strategy == SearchStrategyKind::Mc
            || metric != RmsdMetricKind::Direct)
    {
        return Err(usage_err("--device-diversity requires --backend cuda, --search-strategy lga or csa, and --rmsd-metric direct"));
    }
    Ok(enabled)
}

impl PopulationDiversity for GpuGridEvaluator<'_> {
    fn select(
        &self,
        mode: PopulationMode,
        poses: &[&CandidatePose],
        initial: usize,
        capacity: usize,
        cutoff: f64,
    ) -> Result<Vec<Option<usize>>, SearchError> {
        let invalid = || SearchError::InvalidConfig("invalid population diversity dimensions");
        let atoms = self.heavy_indices.len();
        let coord_len = poses
            .len()
            .checked_mul(atoms)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(invalid)?;
        let size = |n: usize| u32::try_from(n).map_err(|_| invalid());
        let plan = DiversityPlan {
            mode: match mode {
                PopulationMode::CsaBank => DiversityMode::CsaBank,
                PopulationMode::OrderedArchive => DiversityMode::OrderedArchive,
            },
            initial: size(initial)?,
            capacity: size(capacity)?,
            atoms: size(atoms)?,
            cutoff,
        };
        let mut coords = Vec::with_capacity(coord_len);
        for pose in poses {
            if pose.heavy_coords.len() != atoms || !pose.energy.is_finite() {
                return Err(invalid());
            }
            for atom in &pose.heavy_coords {
                coords.extend([atom.x, atom.y, atom.z]);
            }
        }
        let mut ranks = vec![0; poses.len()];
        if mode == PopulationMode::CsaBank {
            let compare = |a: usize, b: usize| {
                (poses[a].sort_energy() + 0.0)
                    .total_cmp(&(poses[b].sort_energy() + 0.0))
                    .then_with(|| poses[a].tie_break_key().cmp(&poses[b].tie_break_key()))
            };
            let mut ordered: Vec<_> = (0..poses.len()).collect();
            ordered.sort_by(|&a, &b| compare(a, b));
            for pair in ordered.windows(2) {
                ranks[pair[1]] = ranks[pair[0]] + u32::from(compare(pair[0], pair[1]).is_lt());
            }
        }
        let (updates, timing) = self
            .gpu_grid
            .select_population_cached(
                &mut self.population_workspace.borrow_mut(),
                plan,
                &coords,
                &ranks,
            )
            .map_err(|error| {
                let message = error.to_string();
                *self.last_error.borrow_mut() = Some(message.clone());
                *self.fatal_cuda_error.borrow_mut() = Some(message);
                SearchError::Evaluation(EvalError::InvalidInput(
                    "CUDA population diversity execution failed",
                ))
            })?;
        self.record_cuda_timing(&timing);
        Ok(updates)
    }
}
