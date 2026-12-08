use super::{neighbor_abi::Neighbor, CudaError};
use fd_core::Vec3;
use std::collections::HashSet;

/// Put both molecules in the same ligand-local frame *before* rounding to FP32.
/// This keeps small separations at the binding site independent of the world origin.
pub(crate) fn pack_molecules<T, U>(
    receptor: &[T],
    ligand: &[T],
    position: impl Fn(&T) -> Vec3,
    pack_site: impl Fn(&T, [f32; 3]) -> Result<U, CudaError>,
) -> Result<(Vec<U>, Vec<U>), CudaError> {
    for sites in [receptor, ligand] {
        if sites.is_empty() || u32::try_from(sites.len()).is_err() {
            return Err(CudaError::InvalidInput("invalid molecular site count"));
        }
    }
    let origin = position(&ligand[0]);
    let pack = |sites: &[T]| {
        sites
            .iter()
            .map(|site| {
                let xyz = local_position(position(site), origin)?;
                pack_site(site, xyz)
            })
            .collect::<Result<Vec<U>, _>>()
    };
    Ok((pack(receptor)?, pack(ligand)?))
}

pub(crate) fn local_position(position: Vec3, origin: Vec3) -> Result<[f32; 3], CudaError> {
    let d = position - origin;
    let xyz = [d.x as f32, d.y as f32, d.z as f32];
    if !xyz.iter().all(|v| v.is_finite()) {
        return Err(CudaError::InvalidInput(
            "molecular coordinate exceeds finite local FP32 range",
        ));
    }
    Ok(xyz)
}

/// Build two directed neighbor lists from each unique undirected input edge.
pub(crate) fn adjacency<I>(count: usize, pairs: I) -> Result<(Vec<u32>, Vec<Neighbor>), CudaError>
where
    I: ExactSizeIterator<Item = (usize, usize, f32)> + Clone,
{
    let edge_count = pairs
        .len()
        .checked_mul(2)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or(CudaError::InvalidInput("too many variable intra pairs"))?;
    let mut offsets = vec![0u32; count + 1];
    let mut seen = HashSet::with_capacity(pairs.len());
    for (a, b, _) in pairs.clone() {
        if a >= count || b >= count || a == b || !seen.insert((a.min(b), a.max(b))) {
            return Err(CudaError::InvalidInput(
                "invalid or duplicate variable intra pair",
            ));
        }
        offsets[a + 1] += 1;
        offsets[b + 1] += 1;
    }
    for i in 0..count {
        offsets[i + 1] += offsets[i];
    }
    let mut next = offsets[..count].to_vec();
    let mut edges = vec![Neighbor::default(); edge_count as usize];
    for (a, b, scale) in pairs {
        for (i, j) in [(a, b), (b, a)] {
            edges[next[i] as usize] = Neighbor {
                atom: j as u32,
                scale,
            };
            next[i] += 1;
        }
    }
    Ok((offsets, edges))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn molecular_packing_preserves_separations_after_large_translation() {
        let pack = |receptor: &[Vec3], ligand: &[Vec3]| {
            pack_molecules(receptor, ligand, |p| *p, |_, xyz| Ok(xyz))
        };
        let receptor = [Vec3::new(1.0, 1.5, -3.0)];
        let ligand = [Vec3::new(4.5, 1.0, -2.5), Vec3::new(2.0, -1.25, 0.5)];
        let expected = pack(&receptor, &ligand).unwrap();
        assert_eq!(expected.0, [[-3.5, 0.5, -0.5]]);
        assert_eq!(expected.1, [[0.0; 3], [-2.5, -2.25, 3.0]]);
        let shift = Vec3::new(1e9, -1e9, 5e8);
        let moved = pack(&receptor.map(|p| p + shift), &ligand.map(|p| p + shift)).unwrap();
        assert_eq!(moved, expected);
        assert!(pack(&[], &ligand).is_err());
        assert!(pack(&receptor, &[]).is_err());
        for value in [f64::NAN, f64::INFINITY, f64::MAX] {
            let invalid = [Vec3::new(value, 0.0, 0.0)];
            assert!(pack(&invalid, &ligand).is_err());
            assert!(pack(&receptor, &invalid).is_err());
        }
    }
}
