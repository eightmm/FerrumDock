//! Cycle membership of declared SDF bonds. An edge is in a cycle exactly
//! when deleting it does not disconnect its endpoints.
use super::SdfRecord;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SdfRingTopology {
    pub components: usize,
    /// Number of independent cycles (E - V + C).
    pub cycle_rank: usize,
    /// In the original SDF bond order, including bonds to explicit H.
    pub bond_in_ring: Vec<bool>,
}

impl SdfRecord {
    /// Classify every bond, including fused/bridged rings and disconnected
    /// components. This topological calculation makes no aromaticity or
    /// rotatability assignment. Source records and coordinates stay intact.
    pub fn ring_topology(&self) -> Result<SdfRingTopology, &'static str> {
        let n = self.atoms.len();
        if self
            .atoms
            .iter()
            .enumerate()
            .any(|(i, a)| a.number != i + 1)
        {
            return Err("SDF atom numbering must be contiguous in source order");
        }
        let mut adjacent = vec![Vec::new(); n];
        for (e, bond) in self.bonds.iter().enumerate() {
            if bond.first == 0
                || bond.second == 0
                || bond.first > n
                || bond.second > n
                || bond.first == bond.second
            {
                return Err("invalid SDF bond endpoints");
            }
            let (a, b) = (bond.first - 1, bond.second - 1);
            adjacent[a].push((b, e));
            adjacent[b].push((a, e));
        }
        Ok(classify(&adjacent, self.bonds.len()))
    }
}

pub(crate) fn classify(adjacent: &[Vec<(usize, usize)>], edges: usize) -> SdfRingTopology {
    let n = adjacent.len();
    let mut discovery = vec![0; n];
    let mut low = vec![0; n];
    let mut parent_edge = vec![None; n];
    let mut in_ring = vec![true; edges];
    let mut components = 0;
    let mut visited = 0;
    // (vertex, next neighbor). An explicit stack handles long polymers without
    // depending on the process call-stack limit.
    let mut stack = Vec::new();
    for root in 0..n {
        if discovery[root] != 0 {
            continue;
        }
        components += 1;
        visited += 1;
        discovery[root] = visited;
        low[root] = visited;
        stack.push((root, 0));
        while let Some((u, next)) = stack.last_mut() {
            let u = *u;
            if let Some(&(v, edge)) = adjacent[u].get(*next) {
                *next += 1;
                if parent_edge[u] == Some(edge) {
                    continue;
                }
                if discovery[v] == 0 {
                    visited += 1;
                    discovery[v] = visited;
                    low[v] = visited;
                    parent_edge[v] = Some(edge);
                    stack.push((v, 0));
                } else {
                    low[u] = low[u].min(discovery[v]);
                }
            } else {
                stack.pop();
                if let (Some(&(parent, _)), Some(edge)) = (stack.last(), parent_edge[u]) {
                    if low[u] > discovery[parent] {
                        in_ring[edge] = false;
                    }
                    low[parent] = low[parent].min(low[u]);
                }
            }
        }
    }
    SdfRingTopology {
        components,
        cycle_rank: edges - (n - components),
        bond_in_ring: in_ring,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_and_connected_rings_exocyclic_bonds_and_isolated_ion() {
        // Two triangles share edge 0-2. A bridge connects another triangle;
        // the final branch and isolated ion each belong to no cycle.
        let edges = [
            (0, 1),
            (1, 2),
            (2, 0),
            (2, 3),
            (3, 0),
            (3, 4),
            (4, 5),
            (5, 6),
            (6, 4),
            (4, 7),
        ];
        let mut adjacency = vec![vec![]; 9];
        for (i, (a, b)) in edges.into_iter().enumerate() {
            adjacency[a].push((b, i));
            adjacency[b].push((a, i));
        }
        let result = classify(&adjacency, edges.len());
        assert_eq!(result.components, 2);
        assert_eq!(result.cycle_rank, 3);
        assert_eq!(
            result.bond_in_ring,
            [true, true, true, true, true, false, true, true, true, false]
        );
        for row in &mut adjacency {
            row.reverse();
        }
        assert_eq!(classify(&adjacency, edges.len()), result);
    }

    #[test]
    fn long_acyclic_input_uses_bounded_heap_stack() {
        let mut adjacency = vec![vec![]; 100_000];
        for i in 1..adjacency.len() {
            adjacency[i].push((i - 1, i - 1));
            adjacency[i - 1].push((i, i - 1));
        }
        let result = classify(&adjacency, adjacency.len() - 1);
        assert_eq!(result.components, 1);
        assert_eq!(result.cycle_rank, 0);
        assert!(result.bond_in_ring.iter().all(|&ring| !ring));
    }
}
