use super::{ferrum::abi::Neighbor, CudaError};
use std::collections::HashSet;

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
