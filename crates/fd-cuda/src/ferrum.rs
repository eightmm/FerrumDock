//! Fixed-pose FerrumScore S0 CUDA energy components and ligand gradients.
use crate::{CudaError, CudaSession};
use fd_scoring::ferrum::{FerrumAtom, IntraPair, IntraScale, PhysicalEvaluation, PhysicalTerms};
use std::collections::HashSet;

#[path = "../../../device/fd-cuda-kernels/src/ferrum_abi.rs"]
pub(crate) mod abi;
use abi::{Neighbor, Site};

fn sites(atoms: &[FerrumAtom]) -> Result<Vec<Site>, CudaError> {
    if atoms.is_empty() || u32::try_from(atoms.len()).is_err() {
        return Err(CudaError::InvalidInput(
            "invalid FerrumScore heavy atom count",
        ));
    }
    atoms
        .iter()
        .map(|atom| {
            let params = fd_scoring::ferrum::parameters(atom.atomic_number)
                .map_err(|_| CudaError::InvalidInput("unsupported FerrumScore element"))?;
            let p = atom.position;
            let position = [p.x as f32, p.y as f32, p.z as f32];
            if !position.iter().all(|x| x.is_finite()) {
                return Err(CudaError::InvalidInput(
                    "nonfinite FerrumScore coordinate in FP32",
                ));
            }
            Ok(Site {
                position,
                x: params.x as f32,
                depth: params.depth as f32,
                radius: params.radius as f32,
            })
        })
        .collect()
}

fn adjacency(count: usize, pairs: &[IntraPair]) -> Result<(Vec<u32>, Vec<Neighbor>), CudaError> {
    let edge_count = pairs
        .len()
        .checked_mul(2)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or(CudaError::InvalidInput("too many FerrumScore intra pairs"))?;
    let mut offsets = vec![0u32; count + 1];
    let mut seen = HashSet::with_capacity(pairs.len());
    for p in pairs {
        if p.a >= count || p.b >= count || p.a == p.b || !seen.insert((p.a.min(p.b), p.a.max(p.b)))
        {
            return Err(CudaError::InvalidInput(
                "invalid or duplicate FerrumScore intra pair",
            ));
        }
        offsets[p.a + 1] += 1;
        offsets[p.b + 1] += 1;
    }
    for i in 0..count {
        offsets[i + 1] += offsets[i];
    }
    let mut next = offsets[..count].to_vec();
    let mut edges = vec![Neighbor::default(); edge_count as usize];
    for p in pairs {
        let scale = match p.scale {
            IntraScale::OneFour => 0.5,
            IntraScale::Nonbonded => 1.0,
        };
        for (i, j) in [(p.a, p.b), (p.b, p.a)] {
            edges[next[i] as usize] = Neighbor {
                atom: j as u32,
                scale,
            };
            next[i] += 1;
        }
    }
    Ok((offsets, edges))
}

/// Evaluate the fixed S0 physical model in FP32. Each ligand heavy atom owns
/// its gradient. The host adds the five device-computed components in FP64.
pub fn evaluate_s0(
    session: &CudaSession,
    receptor: &[FerrumAtom],
    ligand: &[FerrumAtom],
    pairs: &[IntraPair],
) -> Result<PhysicalEvaluation, CudaError> {
    let receptor = sites(receptor)?;
    let ligand = sites(ligand)?;
    let (offsets, edges) = adjacency(ligand.len(), pairs)?;
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        use crate::{CudaBuffer, CudaStream};
        let ctx = &session.context;
        let stream = CudaStream::create(ctx.clone())?;
        let function = ctx.function("fd_ferrum_s0_atoms_f32")?;
        let rec = CudaBuffer::from_slice(ctx, &receptor)?;
        let lig = CudaBuffer::from_slice(ctx, &ligand)?;
        let starts = CudaBuffer::from_slice(ctx, &offsets)?;
        let neighbors = CudaBuffer::from_slice(ctx, &edges)?;
        let count = CudaBuffer::from_slice(ctx, &[receptor.len() as u32])?;
        let output = CudaBuffer::alloc(ctx.clone(), ligand.len())?;
        function.launch_ferrum_s0(&stream, &rec, &lig, &starts, &neighbors, &count, &output)?;
        stream.synchronize()?;
        let mut rows = vec![abi::AtomResult::default(); ligand.len()];
        output.copy_to_slice(&mut rows)?;
        let mut terms = PhysicalTerms::default();
        let mut gradients = Vec::with_capacity(rows.len());
        for row in rows {
            if row.status != 0 || !row.terms.iter().chain(&row.gradient).all(|v| v.is_finite()) {
                return Err(CudaError::InvalidInput(
                    "singular or nonfinite FerrumScore device result",
                ));
            }
            let [ir, ia, b, lr, la] = row.terms.map(f64::from);
            terms.inter_lj_repulsive += ir;
            terms.inter_lj_attractive += ia;
            terms.inter_steric_barrier += b;
            terms.intra_lj_repulsive += lr;
            terms.intra_lj_attractive += la;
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

#[cfg(test)]
mod tests {
    use super::*;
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
