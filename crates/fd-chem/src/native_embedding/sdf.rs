use super::{graph::symbol, Atom, Error, Graph, Origin, MAX_DG_ATOMS};
use crate::gateway::{
    self, BondStereo, DeclaredBondOrder as Order, Dimensionality, Isotope, Radical,
};
use crate::stereo::ChiralParity;
use fd_core::Vec3;

/// Read exactly one declared 2D connection table. Version and dimensionality
/// are taken from the CTfile headers. Only unambiguous absolute wedges and
/// geometrically specified alkene depictions enter the embedding graph.
pub fn parse_sdf_2d(input: &[u8]) -> Result<Graph, Error> {
    if input.len() > 256 * 1024 {
        return Err(Error::Input("embedding SDF exceeds 256 KiB"));
    }
    let version = input
        .split(|&b| b == b'\n')
        .nth(3)
        .and_then(|line| line.get(33..39))
        .map(<[u8]>::trim_ascii);
    let doc = match version {
        Some(b"V2000") => gateway::parse_sdf_v2000(input),
        Some(b"V3000") => gateway::parse_sdf_v3000(input),
        _ => return Err(Error::Input("expected SDF version in counts line")),
    }
    .map_err(Error::Sdf)?;
    let [record] = doc.records.as_slice() else {
        return Err(Error::Input("expected one SDF record"));
    };
    if record.dimensionality != Dimensionality::Declared2d
        || record.atoms.iter().any(|a| a.position.z != 0.0)
    {
        return Err(Error::Input(
            "expected declared 2D SDF with zero z coordinates",
        ));
    }
    if record.atoms.len() > MAX_DG_ATOMS {
        return Err(Error::AtomLimit);
    }
    let mut g = Graph::new();
    for a in &record.atoms {
        if a.radical != Radical::Absent || a.stereo_parity > 2 || a.declared_valence != 0 {
            return Err(Error::Input(
                "unsupported SDF radical, atom parity or valence override",
            ));
        }
        g.add_atom(Atom {
            element: symbol(&a.symbol)?,
            isotope: match a.isotope {
                Isotope::Default => None,
                Isotope::MassNumber(m) => Some(m),
                Isotope::MassDifference(_) => {
                    return Err(Error::Input("relative isotope mass unsupported"))
                }
            },
            formal_charge: a.formal_charge,
            aromatic: false,
            origin: Origin::Source(a.number - 1),
        })?;
    }
    let mut wedges = vec![None; g.atoms.len()];
    for e in &record.bonds {
        let (a, b) = (e.first - 1, e.second - 1);
        g.connect(a, b, e.order)?;
        if e.order == Order::Aromatic {
            g.atoms[a].aromatic = true;
            g.atoms[b].aromatic = true;
        }
        match e.stereo {
            BondStereo::None => {}
            BondStereo::Up | BondStereo::Down => {
                if !record.chiral_flag || wedges[a].is_some() {
                    return Err(Error::Input(
                        "relative or multiply wedged SDF center unsupported",
                    ));
                }
                wedges[a] = Some((
                    b,
                    if e.stereo == BondStereo::Up {
                        1.0
                    } else {
                        -1.0
                    },
                ));
            }
            _ => return Err(Error::Input("ambiguous SDF bond stereo")),
        }
    }
    g.expand(&vec![None; record.atoms.len()])?;
    for (i, wedge) in wedges.into_iter().enumerate() {
        let atom_parity = record.atoms[i].stereo_parity;
        let Some((tip, z)) = wedge else {
            if atom_parity != 0 {
                return Err(Error::Input("2D atom parity requires an absolute wedge"));
            }
            continue;
        };
        let mut frame: Vec<_> = g.adj[i].iter().map(|e| e.0).collect();
        // CTfile atom parity uses increasing atom numbers, with H last.
        frame.sort_unstable_by_key(|&j| (g.atoms[j].element == "H", j));
        if frame.len() != 4 {
            return Err(Error::Input("wedge on non-tetrahedral atom"));
        }
        let mut vectors = [Vec3::ZERO; 4];
        let mut generated = None;
        for (k, &j) in frame.iter().enumerate() {
            if let Some(a) = record.atoms.get(j) {
                let d = a.position - record.atoms[i].position;
                let unit = d
                    .try_normalize(1e-10)
                    .map_err(|_| Error::Input("degenerate SDF wedge depiction"))?;
                vectors[k] = Vec3::new(unit.x, unit.y, if j == tip { z } else { 0.0 });
            } else {
                generated = Some(k);
            }
        }
        if let Some(k) = generated {
            vectors[k] = -vectors.iter().copied().fold(Vec3::ZERO, |a, b| a + b);
        }
        let [a, b, c, d] = vectors;
        let volume = (a - d).dot((b - d).cross(c - d));
        if !volume.is_finite() || volume.abs() < 1e-6 {
            return Err(Error::Input("degenerate SDF wedge"));
        }
        if atom_parity != 0 && (atom_parity == 2) != (volume > 0.0) {
            return Err(Error::Input("atom parity disagrees with SDF wedge"));
        }
        g.tetra(
            i,
            frame,
            if volume > 0.0 {
                ChiralParity::Ccw
            } else {
                ChiralParity::Cw
            },
        )?;
    }
    let classes = g.classes();
    for edge in g
        .bonds
        .clone()
        .into_iter()
        .filter(|e| e.order == Order::Double)
    {
        let (a, b) = (edge.a, edge.b);
        let Some([left, right]) = g.alkene_substituents(a, b, &classes) else {
            continue;
        };
        let axis = record.atoms[b].position - record.atoms[a].position;
        let side = |center: usize, other: usize, first: usize| -> Result<bool, Error> {
            let mut reference = None;
            for &(j, _) in &g.adj[center] {
                if j == other || j >= record.atoms.len() {
                    continue;
                }
                let dir = record.atoms[j].position - record.atoms[center].position;
                let cross = axis.cross(dir).z;
                if !cross.is_finite() || cross.abs() < 1e-8 {
                    return Err(Error::Input("degenerate SDF alkene depiction"));
                }
                let positive = (cross > 0.0) == (j == first);
                if reference.replace(positive).is_some_and(|v| v != positive) {
                    return Err(Error::Input("contradictory SDF alkene depiction"));
                }
            }
            reference.ok_or(Error::Input("missing SDF alkene reference"))
        };
        g.alkene(a, b, left, right, side(a, b, left)? != side(b, a, right)?);
    }
    g.finish()?;
    Ok(g)
}
