use super::{Error, Graph};
use crate::gateway::DeclaredBondOrder as Order;

/// Constitutional classes omit tetrahedral and alkene configuration. Tied
/// classes therefore do not establish that stereo-bearing arms are equivalent.
pub(super) fn reject_unresolved_stereo(graph: &Graph, classes: &[usize]) -> Result<(), Error> {
    let stereo = graph.stereo();
    if stereo.tetrahedral_centers.is_empty() && stereo.double_bonds.is_empty() {
        return Ok(());
    }
    let mut decorated = vec![false; classes.len()];
    for site in &stereo.tetrahedral_centers {
        decorated[site.center_atom] = true;
    }
    for bond in &stereo.double_bonds {
        decorated[bond.atom_a] = true;
        decorated[bond.atom_b] = true;
    }

    let may_differ = |center: usize, a: usize, b: usize| {
        if classes[a] != classes[b] {
            return true;
        }
        // The transposition of equal terminal atoms (including H and its
        // isotopes) fixes the rest of the graph, regardless of remote stereo.
        if graph.adj[a].len() == 1 && graph.adj[b].len() == 1 {
            return false;
        }
        // Stop at the attachment point: configuration on an unrelated arm
        // cannot make these substituents inequivalent. A ring may rejoin.
        [a, b].into_iter().any(|start| {
            graph
                .hops(start, Some(center), None, false)
                .iter()
                .zip(&decorated)
                .any(|(&distance, &marked)| distance != usize::MAX && marked)
        })
    };
    for (center, edges) in graph.adj.iter().enumerate() {
        if edges.len() == 4
            && !decorated[center]
            && edges
                .iter()
                .enumerate()
                .all(|(k, &(a, _))| edges[..k].iter().all(|&(b, _)| may_differ(center, a, b)))
        {
            return Err(Error::Input(
                "unresolved tetrahedral substituent stereochemistry",
            ));
        }
    }
    for edge in graph.bonds().iter().filter(|e| e.order == Order::Double) {
        if stereo.double_bonds.iter().any(|s| {
            (s.atom_a == edge.a && s.atom_b == edge.b) || (s.atom_a == edge.b && s.atom_b == edge.a)
        }) {
            continue;
        }
        let side = |center: usize, partner: usize| {
            let mut arms = graph.adj[center].iter().filter(|e| e.0 != partner);
            match (arms.next(), arms.next(), arms.next()) {
                (Some(&(a, _)), Some(&(b, _)), None) => may_differ(center, a, b),
                _ => false,
            }
        };
        if side(edge.a, edge.b) && side(edge.b, edge.a) {
            return Err(Error::Input(
                "unresolved alkene substituent stereochemistry",
            ));
        }
    }
    Ok(())
}
