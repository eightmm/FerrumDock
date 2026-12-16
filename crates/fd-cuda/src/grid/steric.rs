//! Opt-in, fixed-coordinate Vina scoring on paired device lattices.

use super::*;

/// Immutable grids computed in one context from the same header, sites and
/// cutoff. The second grid contains only weighted intermolecular repulsion.
pub struct GpuStericGrid {
    hard: GpuReceptorGrid,
    repulsion: GpuReceptorGrid,
}

impl GpuStericGrid {
    /// Device payload for both persistent lattices and their headers. Excludes
    /// driver overhead, build scratch and the per-call pose batch.
    pub fn resident_bytes(header: FdGridHeaderF32) -> Result<usize, CudaError> {
        let len = validate_header(0, header)?;
        if len > MAX_GRID_VALUES {
            return Err(CudaError::InvalidInput(
                "steric grid exceeds the value limit",
            ));
        }
        len.checked_mul(size_of::<f32>())
            .and_then(|n| n.checked_add(size_of::<FdGridHeaderF32>()))
            .and_then(|n| n.checked_mul(2))
            .ok_or(CudaError::InvalidInput("steric grid byte size overflow"))
    }

    /// Build the hard and repulsion lattices, in that order. Each timing
    /// covers one build. No lattice is duplicated for individual walkers.
    pub fn build(
        session: &crate::CudaSession,
        header: FdGridHeaderF32,
        sites: &[FdAtomSiteF32],
    ) -> Result<(Self, [PairBatchTiming; 2]), CudaError> {
        Self::resident_bytes(header)?;
        let profile = CudaScoringProfile::Vina;
        let weights = profile.default_weights();
        let repulsion_only = FdVinaWeightsF32 {
            repulsion: weights.repulsion,
            cutoff: weights.cutoff,
            ..FdVinaWeightsF32::default()
        };
        let (hard, reference_time) = session.build_box_clamped_vina_grid(header, sites)?;
        let (repulsion, correction_time) = session.build_grid_with_projection(
            header,
            sites,
            repulsion_only,
            profile,
            GridProjection::SearchBox,
        )?;
        Ok((Self { hard, repulsion }, [reference_time, correction_time]))
    }

    /// The original unscaled grid, for independent hard-reference checks.
    pub fn reference(&self) -> &GpuReceptorGrid {
        &self.hard
    }

    /// Process-local identity of the paired correction grid.
    pub fn repulsion_grid_id(&self) -> u64 {
        self.repulsion.grid_id()
    }

    pub(crate) fn checked_repulsion(&self) -> Result<&GpuReceptorGrid, CudaError> {
        if self.hard.grid_header() != self.repulsion.grid_header()
            || self.hard.projection != self.repulsion.projection
        {
            return Err(CudaError::InvalidInput("steric grid lattice mismatch"));
        }
        Ok(&self.repulsion)
    }

    /// Evaluate one v1 scale per pose, in input order. A mixed or softened
    /// batch adds one f32 per pose on the device. An all-hard batch uses the
    /// original kernel. The output gradients are Cartesian derivatives.
    pub fn evaluate(
        &self,
        atoms: &[FdLigandAtomTemplateF32],
        pairs: &[FdIntraPairU32],
        coords: &[FdVec3F32],
        lambdas: &[f32],
    ) -> Result<PoseGridBatchResult, CudaError> {
        let weights = CudaScoringProfile::Vina.default_weights();
        validate_batch(atoms, pairs, weights, coords, lambdas.len())?;
        validate_steric_batch(
            self.hard.grid_header(),
            self.hard.projection,
            atoms,
            coords,
            lambdas,
        )?;
        let correction = lambdas
            .iter()
            .any(|&v| v != 1.0)
            .then_some((self.checked_repulsion()?, lambdas));
        evaluate_on_device(
            &self.hard,
            atoms,
            pairs,
            weights,
            coords,
            lambdas.len(),
            GridKernelMapping::ThreadPerPose,
            true,
            correction,
        )
    }
}

fn validate_steric_batch(
    h: FdGridHeaderF32,
    projection: GridProjection,
    atoms: &[FdLigandAtomTemplateF32],
    coords: &[FdVec3F32],
    lambdas: &[f32],
) -> Result<(), CudaError> {
    if lambdas.iter().any(|&v| ![1.0, 0.8, 0.6, 0.4].contains(&v)) {
        return Err(CudaError::InvalidInput("unsupported v1 steric lambda"));
    }
    if atoms.iter().any(|a| {
        CudaScoringProfile::Vina.xs_radius(a.type_id) != Some(a.radius)
            || CudaScoringProfile::xs_flags(a.type_id) != Some(a.flags)
    }) {
        return Err(CudaError::InvalidInput("steric grid needs Vina atom types"));
    }
    if projection == GridProjection::SearchBox {
        return Ok(());
    }
    // CPU grids clamp at the search box. Legacy CUDA grids clamp at the
    // lattice endpoints, which may include a partial extra cell. Reject
    // only inputs for which these two projections differ.
    for (axis, origin, nodes, lo, hi) in [
        (0, h.origin_x, h.nx, h.box_min_x, h.box_max_x),
        (1, h.origin_y, h.ny, h.box_min_y, h.box_max_y),
        (2, h.origin_z, h.nz, h.box_min_z, h.box_max_z),
    ] {
        let end = h.spacing.mul_add((nodes - 1) as f32, origin);
        if (lo != origin || hi != end)
            && coords.iter().any(|p| {
                let x = [p.x, p.y, p.z][axis];
                (lo != origin && x < lo) || (hi != end && x > hi)
            })
        {
            return Err(CudaError::InvalidInput(
                "steric pose crosses a search box face inside the lattice",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests;
