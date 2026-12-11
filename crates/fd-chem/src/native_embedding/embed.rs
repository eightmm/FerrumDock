use super::{
    aligned_rmsd, distance_bounds, metric, DistanceBounds, EmbeddingSource, Error, Graph, Origin,
    PROFILE_ID,
};
use crate::gateway::{AtomId, AtomOrigin};
use crate::native_ligand::{
    ChargeProvenance, HydrogenProvenance, NativeAtom, NativeAtomId, NativeLigandOptions,
    NativeProfile,
};
use crate::stereo::{BondStereo, ChiralParity};
use crate::PreparedMolecule;
use fd_core::Vec3;

#[derive(Clone, Copy, Debug)]
pub struct EmbedOptions {
    pub seed: u64,
    /// First logical candidate ID, independent of batch width and retention.
    pub first_member: u64,
    pub requested: usize,
    pub max_attempts: usize,
    pub rmsd_cutoff: f64,
}
impl Default for EmbedOptions {
    fn default() -> Self {
        Self {
            seed: 0,
            first_member: 0,
            requested: 1,
            max_attempts: 8,
            rmsd_cutoff: 0.35,
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct Conformer {
    source_state_id: String,
    pub member_id: u64,
    pub member_seed: u64,
    pub coordinates: Vec<Vec3>,
    pub refinement_steps: usize,
}
/// Seed of logical candidate `member_id` under run seed `seed`; the same rule
/// [`embed`] applies, so a stored label can be checked against its run.
pub fn derive_member_seed(seed: u64, member_id: u64) -> u64 {
    metric::mix(seed ^ metric::mix(member_id))
}

fn explicit_atom_ids(graph: &Graph) -> Vec<NativeAtomId> {
    let mut ordinals = vec![0u8; graph.topology.atoms.len()];
    graph
        .atoms()
        .iter()
        .map(|atom| match atom.origin {
            Origin::Source(i) => NativeAtomId::Source(graph.topology.atoms[i].id),
            Origin::AddedHydrogen { parent } => {
                ordinals[parent] += 1;
                NativeAtomId::GeneratedHydrogen {
                    parent: graph.topology.atoms[parent].id,
                    ordinal: ordinals[parent],
                }
            }
        })
        .collect()
}

/// Re-derive a persisted Vina member from its own explicit-atom coordinates
/// through the same preparation path as [`Conformer::prepared_molecule`].
/// Equality with `stored` proves every derived field (typing, torsion tree,
/// charges, ledgers, provenance) is what the preparation policy produces. The
/// member label is copied, not attested.
pub fn rederive_member(
    graph: &Graph,
    stored: &EmbeddedPreparedMember,
) -> Result<EmbeddedPreparedMember, Error> {
    let ids = explicit_atom_ids(graph);
    let mut at: std::collections::BTreeMap<NativeAtomId, Vec3> = Default::default();
    for h in &stored.hydrogens {
        at.insert(h.atom, h.position_angstrom);
    }
    for a in &stored.molecule.atoms {
        at.entry(a.raw.id).or_insert(a.raw.position_angstrom);
    }
    let coordinates = ids
        .iter()
        .map(|id| at.get(id).copied())
        .collect::<Option<Vec<_>>>()
        .ok_or(Error::Input("stored member lacks a graph atom coordinate"))?;
    Conformer {
        source_state_id: graph.source().state_id().to_owned(),
        member_id: stored.member_id,
        member_seed: stored.member_seed,
        coordinates,
        refinement_steps: 0,
    }
    .prepared_molecule(graph, NativeProfile::Vina)
}

impl Conformer {
    pub fn source_state_id(&self) -> &str {
        &self.source_state_id
    }

    /// Bind this member to its source and check the current coordinates, including
    /// stereo, before applying native hydrogen, charge, torsion and typing policies.
    pub fn prepare(
        &self,
        graph: &Graph,
        profile: crate::native_ligand::NativeProfile,
    ) -> Result<crate::native_ligand::NativeConformerPreparation, Error> {
        if self.source_state_id != graph.source().state_id() {
            return Err(Error::Input("conformer and graph source identities differ"));
        }
        if self.coordinates.len() != graph.atoms().len() {
            return Err(Error::Geometry("conformer and explicit atom counts differ"));
        }
        let bounds = distance_bounds(graph)?;
        if !valid(&self.coordinates, graph, &bounds, &restraints(graph)) {
            return Err(Error::Geometry(
                "conformer violates source geometry or stereochemistry",
            ));
        }
        crate::native_ligand::prepare_embedded(
            &graph.topology,
            graph.perception(),
            &self.coordinates,
            profile,
        )
        .map_err(Error::chemistry)
    }
}
/// `PreparationProvenance::schema_version` of embedded SMILES members; distinct from the
/// SDF `native-sdf-graph-v1` so persisted `input_sha256` is unambiguously a raw SMILES digest.
pub const EMBEDDED_SMILES_SCHEMA: &str = "native-smiles-graph-v1";

/// One embedded SMILES member prepared for Vina, with the histories the retained
/// [`PreparedMolecule`] alone cannot carry.
///
/// `member_id` and `member_seed` are copied from the caller-supplied [`Conformer`];
/// they label the member but do not attest that the seed was executed.
/// `stereo_atom_ids[i]` names explicit-H atom `i`, the index space of the
/// authoritative `graph.stereo()`.
#[derive(Clone, Debug, PartialEq)]
pub struct EmbeddedPreparedMember {
    pub molecule: PreparedMolecule<NativeAtom>,
    pub hydrogens: Vec<HydrogenProvenance>,
    pub charges: ChargeProvenance,
    pub stereo_atom_ids: Vec<NativeAtomId>,
    pub member_id: u64,
    pub member_seed: u64,
}

impl Conformer {
    /// Prepare this member once for [`NativeProfile::Vina`] and adapt it directly into
    /// [`PreparedMolecule<NativeAtom>`] without PDBQT. Only SMILES-sourced graphs are
    /// admitted; `input_sha256` is the raw SMILES digest (not a `.smi` row digest),
    /// `molecule_id` the source state ID and `schema_version`
    /// [`EMBEDDED_SMILES_SCHEMA`]. `graph` remains the owner of `stereo()`.
    pub fn prepared_molecule(
        &self,
        graph: &Graph,
        profile: NativeProfile,
    ) -> Result<EmbeddedPreparedMember, Error> {
        if profile != NativeProfile::Vina {
            return Err(Error::Input(
                "embedded PreparedMolecule adapter admits NativeProfile::Vina only",
            ));
        }
        let EmbeddingSource::Smiles { text, state } = graph.source() else {
            return Err(Error::Input(
                "embedded PreparedMolecule adapter admits SMILES sources only",
            ));
        };
        if state.provenance.source_sha256 != crate::sha256_hex(text.as_bytes())
            || state
                .atoms
                .iter()
                .any(|a| !matches!(a.origin, AtomOrigin::Smiles { .. }))
        {
            return Err(Error::Input("SMILES source state disagrees with its text"));
        }
        let preparation = self.prepare(graph, profile)?;
        let stereo_atom_ids = explicit_atom_ids(graph);
        let molecule = crate::native_ligand::prepared::adapt_parts(
            crate::native_ligand::prepared::LigandParts {
                molecule_id: &state.state_id,
                source_sha256: &state.provenance.source_sha256,
                source_tag: format!(
                    "smiles-dg profile={PROFILE_ID} member_id={} member_seed={}",
                    self.member_id, self.member_seed
                ),
                schema_version: EMBEDDED_SMILES_SCHEMA,
                source_atom_ids: state.atoms.iter().map(|a| a.id).collect::<Vec<AtomId>>(),
                stereo: graph.stereo(),
                stereo_atom_ids: &stereo_atom_ids,
                hydrogens: &preparation.hydrogens,
                charges: &preparation.charges,
                prepared: &preparation.prepared,
                options: NativeLigandOptions {
                    profile,
                    hydrogen_addition: crate::native_ligand::HydrogenAddition::CompleteValence,
                },
                hydrogen_geometry_policy: PROFILE_ID,
                torsion_policy: crate::native_ligand::TORSION_POLICY,
            },
        )
        .map_err(|e| Error::Chemistry(e.to_string()))?;
        Ok(EmbeddedPreparedMember {
            molecule,
            hydrogens: preparation.hydrogens,
            charges: preparation.charges,
            stereo_atom_ids,
            member_id: self.member_id,
            member_seed: self.member_seed,
        })
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rejections {
    pub metric: usize,
    pub geometry: usize,
    pub duplicate: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Ensemble {
    pub conformers: Vec<Conformer>,
    pub attempted: usize,
    pub rejected: Rejections,
    pub shortfall: usize,
}

#[derive(Clone, Copy)]
struct Volume {
    atoms: [usize; 4],
    // 0 = planar, +/-1 = minimum signed tetrahedral determinant.
    sign: f64,
}

impl Volume {
    fn evaluate(self, p: &[Vec3]) -> (f64, [Vec3; 4]) {
        let [a, b, c, d] = self.atoms.map(|i| p[i]);
        let (a, b, c) = (a - d, b - d, c - d);
        let (ga, gb, gc) = (b.cross(c), c.cross(a), a.cross(b));
        (a.dot(ga), [ga, gb, gc, -(ga + gb + gc)])
    }
}

fn restraints(g: &Graph) -> Vec<Volume> {
    let mut terms = Vec::new();
    let mut plane = |atoms| terms.push(Volume { atoms, sign: 0.0 });
    for (i, edges) in g.adj.iter().enumerate() {
        if g.trigonal(i) {
            plane([edges[0].0, edges[1].0, edges[2].0, i]);
        }
    }
    for (edge, e) in g.bonds.iter().enumerate() {
        if !g.planar_link(edge) {
            continue;
        }
        for &(i, _) in &g.adj[e.a] {
            for &(j, _) in &g.adj[e.b] {
                if i != e.b && j != e.a && i != j {
                    plane([i, e.a, e.b, j]);
                }
            }
        }
    }
    // Each connected declared aromatic system shares one plane, including
    // fused rings. Local planes alone allow a long ring to warp gradually.
    let mut seen = vec![false; g.atoms.len()];
    for (i, atom) in g.atoms.iter().enumerate() {
        if !atom.aromatic || seen[i] {
            continue;
        }
        let neighbors: Vec<_> = g.adj[i]
            .iter()
            .filter(|e| e.1 == crate::gateway::DeclaredBondOrder::Aromatic)
            .map(|e| e.0)
            .collect();
        for (j, d) in g.hops(i, None, None, true).into_iter().enumerate() {
            if d == usize::MAX {
                continue;
            }
            seen[j] = true;
            if j != i && j != neighbors[0] && j != neighbors[1] {
                plane([j, neighbors[0], neighbors[1], i]);
            }
        }
    }
    for c in &g.stereo.tetrahedral_centers {
        let frame = &c.neighbors;
        terms.push(Volume {
            atoms: [frame[0], frame[1], frame[2], frame[3]],
            sign: if c.parity == ChiralParity::Ccw {
                1.0
            } else {
                -1.0
            },
        });
    }
    terms
}

fn objective(p: &[Vec3], b: &DistanceBounds, terms: &[Volume], grad: &mut [Vec3]) -> f64 {
    grad.fill(Vec3::ZERO);
    let mut sum = 0.0;
    for i in 0..b.n {
        for j in 0..i {
            let k = i * b.n + j;
            let delta = p[i] - p[j];
            let d = delta.norm_sq().sqrt();
            if !d.is_finite() || d < 1e-12 {
                return f64::INFINITY;
            }
            // Optimize slightly inside each interval so that the acceptance pass
            // can check the original bounds without loosening them.
            let inset = 0.008_f64.min(0.25 * (b.upper[k] - b.lower[k]));
            let err = d - d.clamp(b.lower[k] + inset, b.upper[k] - inset);
            sum += 0.5 * err * err;
            let v = delta * (err / d);
            grad[i] = grad[i] + v;
            grad[j] = grad[j] - v;
        }
    }
    for &term in terms {
        let (v, jac) = term.evaluate(p);
        let err = if term.sign == 0.0 {
            v
        } else {
            term.sign * (term.sign * v - 1.0).min(0.0)
        };
        let weight = 0.2;
        sum += 0.5 * weight * err * err;
        for (&i, j) in term.atoms.iter().zip(jac) {
            grad[i] = grad[i] + j * (weight * err);
        }
    }
    sum
}

fn valid(p: &[Vec3], g: &Graph, b: &DistanceBounds, terms: &[Volume]) -> bool {
    if p.iter().any(|v| !v.is_finite()) {
        return false;
    }
    for i in 0..p.len() {
        for j in 0..i {
            let d = (p[i] - p[j]).norm_sq().sqrt();
            let k = i * b.n + j;
            if d < b.lower[k] || d > b.upper[k] {
                return false;
            }
        }
    }
    for &term in terms {
        let [a, b, c, d] = term.atoms.map(|i| p[i]);
        let normal = (b - d).cross(c - d);
        let det = (a - d).dot(normal);
        if term.sign == 0.0 {
            if normal.norm_sq() < 1e-10 || det.abs() > 0.04 * normal.norm() {
                return false;
            }
        } else if term.sign * det < 0.5 {
            return false;
        }
    }
    g.stereo.double_bonds.iter().all(|s| {
        let axis = p[s.atom_b] - p[s.atom_a];
        let l = axis.cross(p[s.ref_a.unwrap()] - p[s.atom_a]);
        let r = axis.cross(p[s.ref_b.unwrap()] - p[s.atom_b]);
        let scale = l.norm() * r.norm();
        scale > 1e-10
            && l.dot(r)
                * (if s.stereo == BondStereo::Trans {
                    -1.0
                } else {
                    1.0
                })
                >= 0.97 * scale
    })
}

fn refine(p: &mut Vec<Vec3>, g: &Graph, b: &DistanceBounds, terms: &[Volume]) -> Option<usize> {
    let signs: i32 = terms
        .iter()
        .filter(|t| t.sign != 0.0)
        .map(|&t| {
            if t.sign * t.evaluate(p).0 < 0.0 {
                -1
            } else {
                1
            }
        })
        .sum();
    if signs < 0 {
        for v in p.iter_mut() {
            v.z = -v.z;
        }
    }
    let mut grad = vec![Vec3::ZERO; p.len()];
    let mut next_grad = grad.clone();
    let mut trial = p.clone();
    let mut score = objective(p, b, terms, &mut grad);
    let mut step = 0.2_f64;
    for iter in 0..=1200 {
        if iter % 4 == 0 && valid(p, g, b, terms) {
            return Some(iter);
        }
        if iter == 1200 || !score.is_finite() {
            break;
        }
        let g2 = grad.iter().map(|v| v.norm_sq()).sum::<f64>();
        if g2 < 1e-22 {
            break;
        }
        let mut accepted = None;
        for _ in 0..16 {
            for ((out, &x), &dx) in trial.iter_mut().zip(p.iter()).zip(&grad) {
                *out = x - dx * step;
            }
            let value = objective(&trial, b, terms, &mut next_grad);
            if value <= score - 0.0001 * step * g2 {
                accepted = Some(value);
                break;
            }
            step *= 0.5;
        }
        score = accepted?;
        let curvature: f64 = grad
            .iter()
            .zip(&next_grad)
            .map(|(&v, &w)| v.dot(v - w))
            .sum();
        if curvature > 0.0 {
            step = (step * g2 / curvature).clamp(1e-6, 5.0);
        } else {
            step = (2.0 * step).min(5.0);
        }
        std::mem::swap(p, &mut trial);
        std::mem::swap(&mut grad, &mut next_grad);
    }
    None
}

/// Generate at most 64 logical candidates, retaining validated members in
/// ascending ID order. Heavy-atom RMSD uses fixed atom correspondence.
pub fn embed(g: &Graph, options: EmbedOptions) -> Result<Ensemble, Error> {
    if options.requested == 0
        || options.requested > 64
        || options.max_attempts > 64
        || !options.rmsd_cutoff.is_finite()
        || options.rmsd_cutoff <= 0.0
        || options
            .first_member
            .checked_add(options.max_attempts.saturating_sub(1) as u64)
            .is_none()
    {
        return Err(Error::Input(
            "invalid embedding budget, member range or RMSD cutoff",
        ));
    }
    let bounds = distance_bounds(g)?;
    let terms = restraints(g);
    let mut result = Ensemble {
        conformers: vec![],
        attempted: 0,
        rejected: Rejections::default(),
        shortfall: options.requested,
    };
    let mut retained: Vec<Vec<Vec3>> = Vec::new();
    for k in 0..options.max_attempts {
        let member_id = options.first_member + k as u64;
        let member_seed = derive_member_seed(options.seed, member_id);
        result.attempted += 1;
        let Ok(mut coords) = metric::initial(&bounds, member_seed) else {
            result.rejected.metric += 1;
            continue;
        };
        let Some(refinement_steps) = refine(&mut coords, g, &bounds, &terms) else {
            result.rejected.geometry += 1;
            continue;
        };
        let mut heavy: Vec<_> = coords
            .iter()
            .zip(&g.atoms)
            .filter(|(_, a)| a.element != "H")
            .map(|(&p, _)| p)
            .collect();
        if heavy.is_empty() {
            heavy.clone_from(&coords);
        }
        let mut duplicate = false;
        for prior in &retained {
            if aligned_rmsd(&heavy, prior)? < options.rmsd_cutoff {
                duplicate = true;
                break;
            }
        }
        if duplicate {
            result.rejected.duplicate += 1;
            continue;
        }
        retained.push(heavy);
        result.conformers.push(Conformer {
            source_state_id: g.source().state_id().to_owned(),
            member_id,
            member_seed,
            coordinates: coords,
            refinement_steps,
        });
        result.shortfall -= 1;
        if result.shortfall == 0 {
            break;
        }
    }
    if result.conformers.is_empty() {
        return Err(Error::NoConformers {
            attempted: result.attempted,
            rejected: result.rejected,
        });
    }
    Ok(result)
}
