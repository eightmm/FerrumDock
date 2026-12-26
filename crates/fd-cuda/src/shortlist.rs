//! Synchronous research shortlist selection on the session's owner thread.
use crate::{CudaBuffer, CudaError, CudaSession, CudaStream};

pub(crate) const MAX_CANDIDATES: usize = 4096;
pub(crate) const MAX_KEEP: usize = 256;

fn validate(energies: &[f32], cells: &[u32], keep: usize) -> Result<usize, CudaError> {
    if energies.len() != cells.len()
        || energies.len() > MAX_CANDIDATES
        || keep > MAX_KEEP
        || energies.iter().any(|e| !e.is_finite())
    {
        return Err(CudaError::InvalidInput("invalid shortlist inputs"));
    }
    Ok(keep.min(energies.len()))
}

impl CudaSession {
    /// Select up to `keep` distinct cells, ordered by their lowest finite
    /// energy, with ties resolved by original candidate index. All u32 cell
    /// IDs are valid. Empty inputs and zero keep produce an empty shortlist.
    /// The returned indices refer to the original input slices.
    pub fn shortlist(
        &self,
        energies: &[f32],
        cells: &[u32],
        keep: usize,
    ) -> Result<Vec<u32>, CudaError> {
        let keep = validate(energies, cells, keep)?;
        if keep == 0 {
            return Ok(Vec::new());
        }
        let ctx = &self.context;
        let function = ctx.function("fd_shortlist_f32")?;
        let stream = CudaStream::create(ctx.clone())?;
        let energies_dev = CudaBuffer::from_slice(ctx, energies)?;
        let cells_dev = CudaBuffer::from_slice(ctx, cells)?;
        let output = CudaBuffer::alloc(ctx.clone(), keep)?;
        if let Err(err) = function
            .launch_shortlist(&stream, &energies_dev, &cells_dev, &output)
            .and_then(|_| stream.synchronize())
        {
            stream.drain();
            return Err(err);
        }
        let mut indices = vec![u32::MAX; keep];
        output.copy_to_slice(&mut indices)?;
        decode(indices, energies, cells)
    }
}

fn decode(mut indices: Vec<u32>, energies: &[f32], cells: &[u32]) -> Result<Vec<u32>, CudaError> {
    let mut seen = std::collections::HashSet::new();
    let mut previous: Option<u32> = None;
    let mut end = indices.len();
    for (slot, &index) in indices.iter().enumerate() {
        if index == u32::MAX {
            end = end.min(slot);
            continue;
        }
        let i = index as usize;
        if slot >= end
            || i >= energies.len()
            || !seen.insert(cells[i])
            || previous.is_some_and(|p| {
                energies[p as usize] > energies[i]
                    || (energies[p as usize] == energies[i] && p >= index)
            })
        {
            return Err(CudaError::InvalidInput("invalid device shortlist output"));
        }
        previous = Some(index);
    }
    indices.truncate(end);
    Ok(indices)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_bounds_and_finite_energies() {
        assert_eq!(validate(&[], &[], 256), Ok(0));
        assert_eq!(validate(&[1.0], &[0], 256), Ok(1));
        assert_eq!(validate(&[0.0; 4096], &[0; 4096], 256), Ok(256));
        assert!(validate(&[0.0; 4097], &[0; 4097], 1).is_err());
        assert!(validate(&[1.0], &[0], 257).is_err());
        assert!(validate(&[1.0], &[], 1).is_err());
        for energy in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(validate(&[energy], &[0], 1).is_err());
        }
    }

    #[test]
    #[ignore = "requires live CUDA"]
    fn live_shortlist_matches_sorted_cell_minima() {
        let session = CudaSession::new(0).unwrap();
        for (n, modulus) in [(1, 1), (131, 7), (4096, 4096), (4096, 1)] {
            let energies: Vec<_> = (0..n).map(|i| ((i * 17) % 39) as f32 - 20.).collect();
            let cells: Vec<_> = (0..n).map(|i| u32::MAX - (i % modulus) as u32).collect();
            let mut expected: Vec<_> = (0..n as u32).collect();
            expected.sort_by(|&a, &b| energies[a as usize].total_cmp(&energies[b as usize]));
            let mut seen = std::collections::HashSet::new();
            expected.retain(|&i| seen.insert(cells[i as usize]));
            expected.truncate(MAX_KEEP);
            assert_eq!(
                session.shortlist(&energies, &cells, MAX_KEEP).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn decodes_distinct_sorted_indices_and_padding() {
        let energies = [3.0, -2.0, -2.0, 4.0];
        let cells = [7, 7, u32::MAX, 9];
        assert_eq!(
            decode(vec![1, 2, 3, u32::MAX], &energies, &cells),
            Ok(vec![1, 2, 3])
        );
        for bad in [vec![4], vec![2, 1], vec![1, 0], vec![1, u32::MAX, 3]] {
            assert!(decode(bad, &energies, &cells).is_err());
        }
    }
}
