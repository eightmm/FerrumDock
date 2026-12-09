//! Strict charged-terminus standard protein preparation. All indices on bonds
//! and hydrogen mappings refer to the retained atom array. Source IDs are the
//! gateway's original one-based ordinals, including atoms outside a selection.
#![forbid(unsafe_code)]

mod profiles;
mod source;
mod templates;

use crate::ferrum::SideFeatures;
use crate::gateway::{
    AltlocPolicy, AtomId, ChainPolicy, ChemicalState, PdbDialect, PdbModelSelection,
};
use crate::{
    assign_xs_types, sha256_hex, AdAtomType, Bond, BondOrder, BondSource, Element, HydrogenPolicy,
    XsAtomType,
};
use fd_core::Vec3;
use fd_scoring::ad4::Ad4Site;
use fd_scoring::ferrum::FerrumAtom;
use fd_scoring::{ScoringProfileId, XsSiteTemplate};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

pub const TEMPLATE_VERSION: &str = "ff14sb-ambertools22.5-native-receptor-v1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(String);
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
type Result<T> = std::result::Result<T, Error>;
fn invalid(s: &str) -> Error {
    Error(s.to_owned())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ResidueId {
    pub chain: char,
    pub number: i32,
    pub insertion: Option<char>,
}

#[derive(Debug, Clone)]
pub struct ReceptorOptions {
    pub model: PdbModelSelection,
    pub chains: ChainPolicy,
    pub altloc: AltlocPolicy,
    pub hydrogens: HydrogenPolicy,
    pub xs_profile: ScoringProfileId,
    /// Explicit variants for HIS, ASP, GLU and LYS, keyed by source identity.
    pub residue_states: BTreeMap<ResidueId, String>,
    /// Same-asymmetric-unit SG pairs additional to PDB SSBOND/CONECT.
    pub disulfides: BTreeSet<(ResidueId, ResidueId)>,
}

#[derive(Debug, Clone)]
pub struct NativeAtom {
    pub residue: usize,
    pub name: &'static str,
    pub source_id: Option<AtomId>,
    pub element: Element,
    pub position: Vec3,
    pub formal_charge: i8,
    pub partial_charge: f64,
    pub ad_type: AdAtomType,
    pub xs_type: Option<XsAtomType>,
}

#[derive(Debug, Clone)]
pub struct NativeResidue {
    pub id: ResidueId,
    pub source_name: String,
    pub state: String,
    pub template: String,
    pub segment: usize,
    /// Exact source namespaces, absent when the corresponding mmCIF columns were absent.
    pub auth: Option<(String, i32)>,
    pub label: Option<(String, i32)>,
    pub formal_charge: i8,
}

#[derive(Debug, Clone)]
pub struct HydrogenMapping {
    pub name: &'static str,
    pub source_id: Option<AtomId>,
    pub position: Vec3,
    pub parent: usize,
    pub retained: Option<usize>,
    pub transferred_charge: f64,
}

pub struct NativeReceptorPreparation {
    source: ChemicalState,
    options: ReceptorOptions,
    atoms: Vec<NativeAtom>,
    bonds: Vec<Bond>,
    residues: Vec<NativeResidue>,
    hydrogens: Vec<HydrogenMapping>,
    chain_charges: BTreeMap<char, i32>,
    scoring: profiles::Profiles,
    digest: String,
}

impl NativeReceptorPreparation {
    /// Selected input before template application, including policy decisions and lineage.
    pub fn source(&self) -> &ChemicalState {
        &self.source
    }
    pub fn options(&self) -> &ReceptorOptions {
        &self.options
    }
    pub fn atoms(&self) -> &[NativeAtom] {
        &self.atoms
    }
    pub fn bonds(&self) -> &[Bond] {
        &self.bonds
    }
    pub fn residues(&self) -> &[NativeResidue] {
        &self.residues
    }
    pub fn hydrogens(&self) -> &[HydrogenMapping] {
        &self.hydrogens
    }
    pub fn chain_charges(&self) -> &BTreeMap<char, i32> {
        &self.chain_charges
    }
    pub fn digest(&self) -> &str {
        &self.digest
    }
    pub fn xs_sites(&self) -> &[(Vec3, XsSiteTemplate)] {
        &self.scoring.xs
    }
    pub fn ad4_sites(&self) -> &[Ad4Site] {
        &self.scoring.ad4
    }
    pub fn ferrum_atoms(&self) -> &[FerrumAtom] {
        &self.scoring.ferrum
    }
    /// Indices into the retained array, in Ferrum heavy-row order.
    pub fn ferrum_indices(&self) -> &[usize] {
        &self.scoring.indices
    }
    /// FerrumScore S1 feature status. Each category remains unknown pending
    /// validation against the pinned EFF receptor feature typing.
    pub fn ferrum_features(&self) -> &SideFeatures {
        &self.scoring.features
    }
}

fn link(a: usize, b: usize, order: BondOrder) -> Bond {
    Bond {
        atom_a: a.min(b),
        atom_b: a.max(b),
        order,
        aromatic: order == BondOrder::Aromatic,
        rotatable: false,
    }
}

#[derive(Default)]
struct Graph {
    atoms: Vec<NativeAtom>,
    bonds: Vec<Bond>,
    residues: Vec<NativeResidue>,
    hydrogens: Vec<HydrogenMapping>,
    indices: Vec<BTreeMap<&'static str, usize>>,
}

fn resolve_state<'a>(
    r: &source::Residue<'a>,
    options: &'a ReceptorOptions,
    ss: bool,
) -> Result<&'a str> {
    if let Some(v) = options.residue_states.get(&r.id) {
        if !matches!(
            (r.source_name, v.as_str()),
            ("HIS", "HID" | "HIE" | "HIP") | ("ASP", "ASH") | ("GLU", "GLH") | ("LYS", "LYN")
        ) {
            return Err(invalid("inconsistent declared residue state"));
        }
        if ss {
            return Err(invalid("disulfide requires cysteine"));
        }
        return Ok(v);
    }
    match (r.source_name, ss) {
        ("CYS" | "CYX", true) => Ok("CYX"),
        (_, true) | ("CYX", false) => Err(invalid("inconsistent disulfide state")),
        ("HIS", false) => Err(invalid("HIS requires a declared HID/HIE/HIP state")),
        (v, false) if v.len() == 3 && templates::TEMPLATES.contains_key(v) => Ok(v),
        _ => Err(Error(format!("unsupported residue {}", r.source_name))),
    }
}

fn residue_coordinates(
    r: &source::Residue,
    state: &str,
    n_term: bool,
    key: &str,
    t: &templates::Template,
    prev_c: Option<Vec3>,
) -> Result<BTreeMap<&'static str, Vec3>> {
    let mut coords = BTreeMap::new();
    for (&name, a) in &r.atoms {
        let site = t
            .get(name)
            .ok_or_else(|| Error(format!("unexpected atom {key}:{name}")))?;
        if a.element.known().map(String::as_str) != Some(site.element.symbol()) {
            return Err(Error(format!("element mismatch {key}:{name}")));
        }
        if a.formal_charge
            .known()
            .is_some_and(|&q| q != templates::formal_charge(state, name, n_term))
        {
            return Err(Error(format!("inconsistent formal charge {key}:{name}")));
        }
        coords.insert(site.name, a.position);
    }
    for s in t.values().filter(|s| s.element != Element::H) {
        if !coords.contains_key(s.name) {
            return Err(Error(format!("missing heavy atom {key}:{}", s.name)));
        }
    }
    // Heavy stereocenters with three named heavy arms must match the L template.
    for s in t
        .values()
        .filter(|s| s.element == Element::C && s.neighbors.len() == 4)
    {
        let arms: Vec<_> = s
            .neighbors
            .iter()
            .copied()
            .filter(|n| t[n].element != Element::H)
            .collect();
        if let [a, b, c] = arms[..] {
            let volume = |x: Vec3, y: Vec3, z: Vec3| x.cross(y).dot(z);
            let ideal = volume(
                t[a].position - s.position,
                t[b].position - s.position,
                t[c].position - s.position,
            );
            let center = coords[s.name];
            if ideal * volume(coords[a] - center, coords[b] - center, coords[c] - center) <= 1e-6 {
                return Err(Error(format!(
                    "invalid heavy stereocenter {key}:{}",
                    s.name
                )));
            }
        }
    }
    if let Some(c) = prev_c {
        let dist = (coords["N"] - c).norm();
        if !(1.05..=1.65).contains(&dist) {
            return Err(invalid("discontinuous peptide C-N geometry"));
        }
    }
    // Evaluate every missing H against the same supplied frame.
    let mut generated = Vec::new();
    for h in t
        .values()
        .filter(|s| s.element == Element::H && !coords.contains_key(s.name))
    {
        generated.push((h.name, templates::place_h(t, h, &coords, prev_c)?));
    }
    coords.extend(generated);
    for h in t.values().filter(|s| s.element == Element::H) {
        let p = &t[h.neighbors[0]];
        let direction = (coords[h.name] - coords[p.name])
            .try_normalize(1e-7)
            .map_err(|e| Error(e.to_string()))?;
        let ideal = (h.position - p.position)
            .try_normalize(1e-7)
            .map_err(|e| Error(e.to_string()))?;
        for &neighbor in p.neighbors.iter().filter(|n| **n != h.name) {
            let other = (coords[neighbor] - coords[p.name])
                .try_normalize(1e-7)
                .map_err(|e| Error(e.to_string()))?;
            let reference = (t[neighbor].position - p.position)
                .try_normalize(1e-7)
                .map_err(|e| Error(e.to_string()))?;
            if (direction.dot(other) - ideal.dot(reference)).abs() > 0.5 {
                return Err(Error(format!(
                    "inconsistent hydrogen angle {key}:{}-{}-{neighbor}",
                    h.name, p.name
                )));
            }
        }
        if p.name == "N" && prev_c.is_some_and(|c| direction.dot(c - coords["N"]) >= 0.) {
            return Err(invalid("backbone amide H points toward preceding carbon"));
        }
    }
    for s in t.values() {
        for &n in &s.neighbors {
            let expected = (s.position - t[n].position).norm();
            let actual = (coords[s.name] - coords[n]).norm();
            if !actual.is_finite() || (actual - expected).abs() > 0.45 {
                return Err(Error(format!(
                    "invalid bonded geometry {key}:{}-{n}",
                    s.name
                )));
            }
        }
    }

    Ok(coords)
}

impl Graph {
    fn add_residue(
        &mut self,
        r: &source::Residue,
        state: &str,
        n_term: bool,
        c_term: bool,
        hydrogen_policy: HydrogenPolicy,
    ) -> Result<()> {
        if n_term && c_term {
            return Err(invalid(
                "no ff14SB doubly terminal free amino acid template",
            ));
        }
        let prefix = if n_term {
            "N"
        } else if c_term {
            "C"
        } else {
            ""
        };
        let key = format!("{prefix}{state}");
        let t = templates::TEMPLATES
            .get(key.as_str())
            .ok_or_else(|| Error(format!("no charge template for {key}")))?;
        let prev_c = (!n_term).then(|| self.indices.last().unwrap()["C"]);
        let coords = residue_coordinates(
            r,
            state,
            n_term,
            &key,
            t,
            prev_c.map(|i| self.atoms[i].position),
        )?;
        let mut order: Vec<_> = t.values().collect();
        order.sort_by_key(|s| r.atoms.get(s.name).map_or(usize::MAX, |a| a.id.0));
        let mut indices = BTreeMap::new();
        let start = self.atoms.len();
        for s in order {
            let ad = s.ad_type(state, t);
            if ad == AdAtomType::H && hydrogen_policy == HydrogenPolicy::UnitedNonpolarPolarRetained
            {
                continue;
            }
            indices.insert(s.name, self.atoms.len());
            self.atoms.push(NativeAtom {
                residue: self.residues.len(),
                name: s.name,
                source_id: r.atoms.get(s.name).map(|a| a.id),
                element: s.element,
                position: coords[s.name],
                formal_charge: templates::formal_charge(state, s.name, n_term),
                partial_charge: s.charge,
                ad_type: ad,
                xs_type: None,
            });
        }
        for s in t.values() {
            if s.element == Element::H {
                let parent = indices[s.neighbors[0]];
                let retained = indices.get(s.name).copied();
                let transfer = if retained.is_none() { s.charge } else { 0.0 };
                self.atoms[parent].partial_charge += transfer;
                self.hydrogens.push(HydrogenMapping {
                    name: s.name,
                    source_id: r.atoms.get(s.name).map(|a| a.id),
                    position: coords[s.name],
                    parent,
                    retained,
                    transferred_charge: transfer,
                });
            }
            if let Some(&i) = indices.get(s.name) {
                for n in &s.neighbors {
                    if let Some(&j) = indices.get(n) {
                        if i < j {
                            self.bonds
                                .push(link(i, j, templates::bond_order(state, s, &t[n])));
                        }
                    }
                }
            }
        }
        if let Some(c) = prev_c {
            self.bonds.push(link(c, indices["N"], BondOrder::Single));
        }
        let expected = match state {
            "ASP" | "GLU" => -1,
            "LYS" | "HIP" | "ARG" => 1,
            _ => 0,
        } + i8::from(n_term)
            - i8::from(c_term);
        let rows = &self.atoms[start..];
        if rows.iter().map(|a| i32::from(a.formal_charge)).sum::<i32>() != i32::from(expected)
            || (rows.iter().map(|a| a.partial_charge).sum::<f64>() - f64::from(expected)).abs()
                > 1e-6
        {
            return Err(Error(format!("residue charge mismatch {key}")));
        }
        self.indices.push(indices);
        self.residues.push(NativeResidue {
            id: r.id,
            source_name: r.source_name.to_owned(),
            state: state.to_owned(),
            template: key,
            segment: r.segment,
            auth: r.namespaces.auth.clone(),
            label: r.namespaces.label.clone(),
            formal_charge: expected,
        });
        Ok(())
    }
}

/// Build a rigid standard protein using charged peptide termini and the
/// selected source residue states. No source heavy atom can be created.
pub fn prepare_receptor(
    bytes: &[u8],
    dialect: PdbDialect,
    options: &ReceptorOptions,
) -> Result<NativeReceptorPreparation> {
    let source::Source {
        state,
        ter,
        names,
        links,
    } = source::read(bytes, dialect, options)?;
    let residues = source::group(&state, &ter, names)?;
    let ids: BTreeMap<_, _> = residues
        .iter()
        .enumerate()
        .map(|(i, r)| (r.id, i))
        .collect();
    if options
        .residue_states
        .keys()
        .any(|id| !ids.contains_key(id))
    {
        return Err(invalid("residue state outside selection"));
    }
    let mut linked = BTreeSet::new();
    for &(a, b) in &links {
        if !ids.contains_key(&a) || !ids.contains_key(&b) || !linked.insert(a) || !linked.insert(b)
        {
            return Err(invalid("missing or multiply linked disulfide partner"));
        }
    }
    let mut g = Graph::default();
    for (i, r) in residues.iter().enumerate() {
        let name = resolve_state(r, options, linked.contains(&r.id))?;
        g.add_residue(
            r,
            name,
            i == 0 || residues[i - 1].segment != r.segment,
            residues
                .get(i + 1)
                .is_none_or(|next| next.segment != r.segment),
            options.hydrogens,
        )?;
    }
    for (a, b) in links {
        let (a, b) = (g.indices[ids[&a]]["SG"], g.indices[ids[&b]]["SG"]);
        if !(1.7..=2.35).contains(&(g.atoms[a].position - g.atoms[b].position).norm()) {
            return Err(invalid("discontinuous declared disulfide"));
        }
        g.bonds.push(link(a, b, BondOrder::Single));
    }
    let free_cys_sg: Vec<usize> = g
        .residues
        .iter()
        .enumerate()
        .filter(|(_, r)| r.state == "CYS")
        .filter_map(|(i, _)| g.indices[i].get("SG").copied())
        .collect();
    for (idx, &a) in free_cys_sg.iter().enumerate() {
        for &b in &free_cys_sg[idx + 1..] {
            if (g.atoms[a].position - g.atoms[b].position).norm() <= 2.60 {
                return Err(invalid(
                    "undeclared close CYS SG-SG contact; declare disulfide explicitly",
                ));
            }
        }
    }
    // Check CONECT in source IDs even for source H merged into a carbon.
    let mut declared = BTreeSet::new();
    let mut record_edge = |a: Option<AtomId>, b: Option<AtomId>| {
        if let (Some(a), Some(b)) = (a, b) {
            declared.insert((a.min(b), a.max(b)));
        }
    };
    for b in &g.bonds {
        record_edge(g.atoms[b.atom_a].source_id, g.atoms[b.atom_b].source_id);
    }
    for h in &g.hydrogens {
        record_edge(h.source_id, g.atoms[h.parent].source_id);
    }
    if state
        .bonds
        .iter()
        .any(|b| !declared.contains(&(b.first, b.second)))
    {
        return Err(invalid("CONECT conflicts with residue/polymer graph"));
    }
    let types: Vec<_> = g.atoms.iter().map(|a| a.ad_type).collect();
    let xs = assign_xs_types(
        &types,
        &g.bonds,
        BondSource::AuthoritativeGraph,
        options.hydrogens,
    )
    .map_err(|e| Error(e.to_string()))?;
    for (a, x) in g.atoms.iter_mut().zip(xs) {
        a.xs_type = x;
    }
    let scoring = profiles::prepare(&g, options.xs_profile)?;
    let mut chain_charges = BTreeMap::new();
    for r in &g.residues {
        *chain_charges.entry(r.id.chain).or_default() += i32::from(r.formal_charge);
    }
    let mut partial = BTreeMap::<_, f64>::new();
    for a in &g.atoms {
        *partial.entry(g.residues[a.residue].id.chain).or_default() += a.partial_charge;
    }
    if partial
        .iter()
        .any(|(c, q)| (q - f64::from(chain_charges[c])).abs() > 1e-5)
    {
        return Err(invalid("chain charge mismatch"));
    }
    let digest = profiles::digest(&state, &g, options);
    Ok(NativeReceptorPreparation {
        source: state,
        options: options.clone(),
        atoms: g.atoms,
        bonds: g.bonds,
        residues: g.residues,
        hydrogens: g.hydrogens,
        chain_charges,
        scoring,
        digest,
    })
}
