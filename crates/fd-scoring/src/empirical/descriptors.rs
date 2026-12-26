//! Static topology vs dynamic coordinate-frame chemistry descriptors.
//!
//! `StaticChemTopology` holds immutable graph-derived chemical roles (built
//! once from an authoritative prepared molecule). `DynamicChemFrame` holds
//! coordinate-dependent unit vectors, ring planes, and charge-group centers,
//! updated in-place whenever ligand coordinates change. `ReceptorChemCache`
//! freezes a receptor's static topology, dynamic frame, and `ReceptorCellList`
//! for reuse across all poses and ligands.

use crate::custom::QuinticSwitch;
use crate::grid_binning::ReceptorCellList;
use crate::profiles::ScorerSiteType;
use fd_core::{EvalError, Vec3};

pub const CHEM_DESC_SCHEMA: &str = "fd-chem-desc-v1";

/// Coarse element enum mirroring `fd_chem::Element` without circular deps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ChemElement {
    H,
    C,
    N,
    O,
    P,
    S,
    F,
    Cl,
    Br,
    I,
    Si,
    At,
    Metal,
    Other,
}

/// Element-family classification for inorganic metal ions (`R3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MetalKind {
    /// Catalytic/structural transition divalent metals (Zn, Fe, Co, Ni, Cu, Mn).
    TransitionDivalent {
        is_zinc: bool,
    },
    Mg,
    Ca,
    Cd,
    Mo,
    /// Weakly coordinating monovalent counterions (Na, K) — excluded from coordination reward.
    MonovalentWeak,
}

impl MetalKind {
    /// Whether this metal participates in the first-shell coordination term.
    pub const fn is_coordinating(self) -> bool {
        !matches!(self, Self::MonovalentWeak)
    }

    /// Maximum typical coordination number used to compute open vacancy `v_m`.
    pub const fn cn_max(self) -> f64 {
        match self {
            Self::TransitionDivalent { is_zinc: true } => 5.0,
            Self::TransitionDivalent { is_zinc: false } | Self::Mg | Self::Cd | Self::Mo => 6.0,
            Self::Ca => 7.5,
            Self::MonovalentWeak => 0.0,
        }
    }

    /// Published CSD/PDB first-shell radial window `(start, lo, hi, end, hsab_weight)`
    /// for a coordinating ligand atom element (`O`, `N`, or `S`).
    pub const fn window_for_element(self, el: ChemElement) -> Option<(f64, f64, f64, f64, f64)> {
        match (self, el) {
            (Self::TransitionDivalent { .. }, ChemElement::O | ChemElement::N) => {
                Some((1.65, 1.90, 2.35, 3.00, 1.0))
            }
            (Self::TransitionDivalent { .. }, ChemElement::S) => {
                Some((1.90, 2.15, 2.60, 3.20, 1.0))
            }
            (Self::Mg, ChemElement::O) => Some((1.70, 1.95, 2.35, 2.95, 1.0)),
            (Self::Mg, ChemElement::N) => Some((1.70, 1.95, 2.35, 2.95, 0.4)),
            (Self::Ca, ChemElement::O) => Some((1.95, 2.20, 2.65, 3.25, 1.0)),
            (Self::Ca, ChemElement::N) => Some((1.95, 2.20, 2.65, 3.25, 0.3)),
            (Self::Cd, ChemElement::O | ChemElement::N) => Some((1.90, 2.15, 2.60, 3.25, 1.0)),
            (Self::Cd, ChemElement::S) => Some((2.15, 2.40, 2.85, 3.45, 1.0)),
            (Self::Mo, ChemElement::O | ChemElement::N) => Some((1.75, 2.00, 2.45, 3.10, 1.0)),
            (Self::Mo, ChemElement::S) => Some((2.00, 2.25, 2.70, 3.30, 1.0)),
            _ => None,
        }
    }
}

/// Receptor inorganic metal site with precomputed coordination vacancy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetalSite {
    pub atom_index: usize,
    pub kind: MetalKind,
    /// Receptor N/O/S coordination count within first shell.
    pub cn_prot: f64,
    /// Norm `||sum w_k * u(M - L_k)||` over receptor coordinating atoms.
    pub open_face_norm: f64,
    /// Precomputed open coordination vacancy in `[0.0, 2.0]` (`0.0` if symmetrically enclosed or Na/K).
    pub vacancy: f64,
}

/// Ligand atom eligible to coordinate a receptor metal site (`R3`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetalLigatorSite {
    pub atom_index: usize,
    pub element: ChemElement,
    /// Graded ligator strength (`1.0 / 0.85 / 0.55 / 0.40 / 0.20`).
    pub weight: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Hybridization {
    Sp,
    Sp2,
    Sp3,
    Aromatic,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResidueRole {
    Backbone,
    Sidechain,
    Ligand,
    Other,
}

/// Strategy for donor hydrogen direction vectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HydrogenGeometryMode {
    /// Use explicit retained polar hydrogen (`HD`) coordinates directly.
    Explicit,
    /// Derive deterministic virtual donor axes or rotation-cone axes purely
    /// from bonded heavy-atom neighbors when candidate archives omit `HD`.
    DeterministicVirtual,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ChargeSource {
    DeclaredPdbqtPartial,
    DeclaredFormal,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HybridizationSource {
    AuthoritativeGraphDerived,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnsupportedChemFlag {
    MetalAtom,
    MissingBondGraph,
    UnknownElement,
    MissingPartialCharge,
    MissingFormalCharge,
    DegenerateRing,
    MissingExplicitHydrogen,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DescriptorProvenance {
    pub schema_version: &'static str,
    pub charge_source: ChargeSource,
    pub hybridization_source: HybridizationSource,
    pub hydrogen_mode: HydrogenGeometryMode,
    pub metal_atom_count: usize,
    pub unsupported_flags: Vec<UnsupportedChemFlag>,
    pub notes: Vec<String>,
}

impl Default for DescriptorProvenance {
    fn default() -> Self {
        Self {
            schema_version: CHEM_DESC_SCHEMA,
            charge_source: ChargeSource::None,
            hybridization_source: HybridizationSource::Unknown,
            hydrogen_mode: HydrogenGeometryMode::Explicit,
            metal_atom_count: 0,
            unsupported_flags: Vec::new(),
            notes: Vec::new(),
        }
    }
}

/// Immutable per-atom descriptor indexed in prepared atom order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChemAtomDescriptor {
    pub atom_index: usize,
    pub serial: u32,
    pub element: ChemElement,
    pub xs_type: Option<ScorerSiteType>,
    pub formal_charge: Option<i8>,
    pub partial_charge: f64,
    pub hybridization: Hybridization,
    pub is_aromatic: bool,
    pub ring_size_min: Option<u8>,
    pub is_hbond_donor: bool,
    pub is_hbond_acceptor: bool,
    pub is_hydrophobic: bool,
    pub is_amide: bool,
    pub is_conjugated: bool,
    pub is_halogen_donor: bool,
    pub residue_role: ResidueRole,
    pub heavy_neighbors: [Option<usize>; 4],
    pub heavy_neighbor_count: u8,
    /// Specific metal ion family when `element == ChemElement::Metal`.
    pub metal_kind: Option<MetalKind>,
    /// Exact RDKit vdW radius (Å) matching PoseBusters 0.6.5 non-metal checks.
    pub pb_vdw_radius: f64,
    /// Exact RDKit covalent radius (Å) matching PoseBusters 0.6.5 inorganic-metal checks.
    pub pb_cov_radius: f64,
}

/// Hydrogen-bond donor site. Each explicit `HD` creates its own `DonorSite`
/// when explicit hydrogens exist; otherwise one heavy-atom site is emitted
/// with `hydrogen_atom: None`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DonorSite {
    pub heavy_atom: usize,
    pub hydrogen_atom: Option<usize>,
    pub heavy_neighbors: [Option<usize>; 3],
    pub heavy_neighbor_count: u8,
    pub is_charged: bool,
    pub residue_role: ResidueRole,
    /// Ideal cosine of `angle(avg_heavy_bond_in_vec, D->A)` for virtual cone
    /// donors (e.g. `~0.3333` for tetrahedral `-OH`, `1.0` for planar `-NH`).
    pub ideal_cone_cos: f64,
    /// `true` for rotatable terminal sp3 donors (`-OH`, `-NH2`, `-NH3+`) when
    /// evaluated in `DeterministicVirtual` mode.
    pub virtual_is_cone: bool,
    /// `true` for rotatable terminal donors (`-OH`, `-SH`, `-NH2`, `-NH3+`)
    /// whose prep-time hydrogen orientation is rotationally free (`R4`).
    pub is_rotatable_donor: bool,
}

/// Hydrogen-bond acceptor site.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcceptorSite {
    pub heavy_atom: usize,
    pub heavy_neighbors: [Option<usize>; 3],
    pub heavy_neighbor_count: u8,
    pub is_charged: bool,
    pub residue_role: ResidueRole,
}

/// Simple 5- or 6-membered aromatic cycle with fused-system normalization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AromaticRing {
    pub atoms: [usize; 6],
    pub len: u8,
    /// Downweights rings in fused polycycles to avoid double counting.
    pub fused_weight: f64,
}

impl AromaticRing {
    pub fn slice(&self) -> &[usize] {
        &self.atoms[..usize::from(self.len)]
    }
}

/// Localized or delocalized formal-charge center (e.g. carboxylate,
/// guanidinium, amidinium, protonated amine, phosphate/sulfonate).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChargeGroup {
    pub members: [usize; 4],
    pub len: u8,
    pub formal_charge: f64,
    pub is_delocalized: bool,
    pub residue_role: ResidueRole,
}

impl ChargeGroup {
    pub fn slice(&self) -> &[usize] {
        &self.members[..usize::from(self.len)]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TorsionClass {
    Sp2Sp2,
    Sp2Sp3,
    Sp3Sp3,
    Amide,
    Biaryl,
    Conjugated,
    HeteroatomLinked,
    Other,
}

/// Periodic proper torsion term `E = weight * sum k_n * (1 + cos(n * phi - delta_n))`.
/// Uses `fd_scoring::bonded::periodic_torsion` with `v = 2 * k_n`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TorsionTermSpec {
    pub atoms: [usize; 4],
    pub class: TorsionClass,
    pub in_ring: bool,
    pub rotatable: bool,
    /// `(periodicity n, half-amplitude k_n, phase delta_n in radians)`.
    pub terms: [(u32, f64, f64); 3],
    pub term_count: u8,
    /// Normalization weight `1 / (|A| * |D|)` averaging over all heavy `(a, d)`
    /// neighbor pairs around the central rotatable bond (permutation-invariant).
    pub weight: f64,
}

impl TorsionTermSpec {
    pub fn active_terms(&self) -> &[(u32, f64, f64)] {
        &self.terms[..usize::from(self.term_count)]
    }
}

/// Immutable molecule topology & chemical descriptors.
#[derive(Clone, Debug)]
pub struct StaticChemTopology {
    pub atoms: Vec<ChemAtomDescriptor>,
    pub donors: Vec<DonorSite>,
    pub acceptors: Vec<AcceptorSite>,
    pub rings: Vec<AromaticRing>,
    pub charge_groups: Vec<ChargeGroup>,
    pub hydrophobes: Vec<usize>,
    /// `(carbon_atom_index, halogen_atom_index)` pairs for Cl/Br/I sigma-holes.
    pub halogen_donors: Vec<(usize, usize)>,
    pub torsions: Vec<TorsionTermSpec>,
    /// Metal ions present in this molecule (receptor coordination vacancies
    /// are resolved in `ReceptorChemCache::build`).
    pub metals: Vec<MetalSite>,
    /// Ligand atoms eligible to coordinate receptor metals (`R3`).
    pub metal_ligators: Vec<MetalLigatorSite>,
    pub heavy_atom_count: usize,
    pub rotatable_bond_count: usize,
    pub provenance: DescriptorProvenance,
}

impl StaticChemTopology {
    pub fn empty(hydrogen_mode: HydrogenGeometryMode) -> Self {
        Self {
            atoms: Vec::new(),
            donors: Vec::new(),
            acceptors: Vec::new(),
            rings: Vec::new(),
            charge_groups: Vec::new(),
            hydrophobes: Vec::new(),
            halogen_donors: Vec::new(),
            torsions: Vec::new(),
            metals: Vec::new(),
            metal_ligators: Vec::new(),
            heavy_atom_count: 0,
            rotatable_bond_count: 0,
            provenance: DescriptorProvenance {
                hydrogen_mode,
                ..DescriptorProvenance::default()
            },
        }
    }
}

/// Coordinate-dependent descriptor arrays updated in place without heap
/// allocation during pose evaluation.
#[derive(Clone, Debug)]
pub struct DynamicChemFrame {
    pub coords: Vec<Vec3>,
    pub donor_origins: Vec<Vec3>,
    /// Unit vector along D->H (explicit) or away from heavy neighbors (virtual).
    pub donor_dirs: Vec<Vec3>,
    pub donor_dir_valid: Vec<bool>,
    pub donor_is_cone: Vec<bool>,
    /// Unit acceptor lone-pair bisector pointing away from heavy neighbors.
    pub acceptor_dirs: Vec<Vec3>,
    pub acceptor_dir_valid: Vec<bool>,
    pub ring_centers: Vec<Vec3>,
    pub ring_normals: Vec<Vec3>,
    pub ring_valid: Vec<bool>,
    pub charge_centers: Vec<Vec3>,
    pub degenerate_ring_count: usize,
}

impl DynamicChemFrame {
    pub fn allocate_for(topo: &StaticChemTopology) -> Self {
        Self {
            coords: vec![Vec3::ZERO; topo.atoms.len()],
            donor_origins: vec![Vec3::ZERO; topo.donors.len()],
            donor_dirs: vec![Vec3::ZERO; topo.donors.len()],
            donor_dir_valid: vec![false; topo.donors.len()],
            donor_is_cone: vec![false; topo.donors.len()],
            acceptor_dirs: vec![Vec3::ZERO; topo.acceptors.len()],
            acceptor_dir_valid: vec![false; topo.acceptors.len()],
            ring_centers: vec![Vec3::ZERO; topo.rings.len()],
            ring_normals: vec![Vec3::ZERO; topo.rings.len()],
            ring_valid: vec![false; topo.rings.len()],
            charge_centers: vec![Vec3::ZERO; topo.charge_groups.len()],
            degenerate_ring_count: 0,
        }
    }

    /// Recompute all coordinate-dependent vectors in place from `coords`.
    /// `coords.len()` must equal `topo.atoms.len()`.
    pub fn update_from_coords(
        &mut self,
        topo: &StaticChemTopology,
        coords: &[Vec3],
        mode: HydrogenGeometryMode,
    ) -> Result<(), EvalError> {
        if coords.len() != topo.atoms.len() {
            return Err(EvalError::InvalidInput(
                "coordinate count does not match chemical topology atom count",
            ));
        }
        if coords.iter().any(|p| !p.is_finite()) {
            return Err(EvalError::NonFinite("chemical descriptor coordinates"));
        }
        if self.coords.len() != topo.atoms.len() {
            *self = Self::allocate_for(topo);
        }
        self.coords.copy_from_slice(coords);
        self.degenerate_ring_count = 0;

        // Donors
        for (i, d) in topo.donors.iter().enumerate() {
            let p_d = coords[d.heavy_atom];
            let mut origin = p_d;
            let mut dir = Vec3::ZERO;
            let mut valid = false;
            let mut is_cone = false;

            if mode == HydrogenGeometryMode::Explicit {
                if let Some(h_idx) = d.hydrogen_atom {
                    let p_h = coords[h_idx];
                    let v = p_h - p_d;
                    let len = v.norm();
                    if len.is_finite() && (0.4..=1.8).contains(&len) {
                        origin = p_h;
                        dir = v * (1.0 / len);
                        valid = true;
                        is_cone = false;
                    }
                }
            } else {
                // DeterministicVirtual: build average unit heavy-bond vector into donor D
                // (pointing away from heavy neighbors toward the H hemisphere).
                let (v, ok) =
                    away_from_neighbors(p_d, &d.heavy_neighbors, d.heavy_neighbor_count, coords);
                if ok {
                    origin = p_d;
                    dir = v;
                    valid = true;
                    is_cone = d.virtual_is_cone;
                }
            }
            self.donor_origins[i] = origin;
            self.donor_dirs[i] = dir;
            self.donor_dir_valid[i] = valid;
            self.donor_is_cone[i] = is_cone;
        }

        // Acceptors
        for (i, a) in topo.acceptors.iter().enumerate() {
            let p_a = coords[a.heavy_atom];
            let (dir, valid) =
                away_from_neighbors(p_a, &a.heavy_neighbors, a.heavy_neighbor_count, coords);
            self.acceptor_dirs[i] = dir;
            self.acceptor_dir_valid[i] = valid;
        }

        // Aromatic rings (center and unit area normal; centered before cross
        // product to avoid large-coordinate cancellation).
        for (i, ring) in topo.rings.iter().enumerate() {
            let idxs = ring.slice();
            let inv_m = 1.0 / idxs.len() as f64;
            let mut center = Vec3::ZERO;
            for &idx in idxs {
                center = center + coords[idx];
            }
            center = center * inv_m;
            let mut area = Vec3::ZERO;
            for k in 0..idxs.len() {
                let q0 = coords[idxs[k]] - center;
                let q1 = coords[idxs[(k + 1) % idxs.len()]] - center;
                area = area + q0.cross(q1);
            }
            let len = area.norm();
            if len.is_finite() && len > 1e-6 {
                self.ring_centers[i] = center;
                self.ring_normals[i] = area * (1.0 / len);
                self.ring_valid[i] = true;
            } else {
                self.ring_centers[i] = center;
                self.ring_normals[i] = Vec3::ZERO;
                self.ring_valid[i] = false;
                self.degenerate_ring_count += 1;
            }
        }

        // Charge groups
        for (i, cg) in topo.charge_groups.iter().enumerate() {
            let idxs = cg.slice();
            let mut sum = Vec3::ZERO;
            for &idx in idxs {
                sum = sum + coords[idx];
            }
            self.charge_centers[i] = sum * (1.0 / idxs.len() as f64);
        }

        Ok(())
    }
}

/// Average unit vector pointing from each bonded heavy neighbor toward `center`.
/// Returns `(Vec3::ZERO, false)` if there are no neighbors or the sum cancels.
pub(crate) fn away_from_neighbors(
    center: Vec3,
    neighbors: &[Option<usize>; 3],
    count: u8,
    coords: &[Vec3],
) -> (Vec3, bool) {
    let mut sum = Vec3::ZERO;
    let mut used = 0usize;
    for &opt in neighbors.iter().take(usize::from(count)) {
        if let Some(nbr) = opt {
            let v = center - coords[nbr];
            let len = v.norm();
            if len.is_finite() && len > 1e-6 {
                sum = sum + v * (1.0 / len);
                used += 1;
            }
        }
    }
    if used == 0 {
        return (Vec3::ZERO, false);
    }
    let norm = sum.norm();
    if norm.is_finite() && norm > 0.1 {
        (sum * (1.0 / norm), true)
    } else {
        (Vec3::ZERO, false)
    }
}

/// Immutable receptor chemical cache reused across poses and ligands.
#[derive(Clone, Debug)]
pub struct ReceptorChemCache {
    pub topology: StaticChemTopology,
    pub frame: DynamicChemFrame,
    pub atom_cells: ReceptorCellList,
    pub donor_cells: ReceptorCellList,
    pub acceptor_cells: ReceptorCellList,
    pub hydrophobe_cells: ReceptorCellList,
    pub heavy_indices: Vec<usize>,
    pub heavy_cells: ReceptorCellList,
    /// Receptor metal sites with precomputed `cn_prot`, `open_face_norm`, and `vacancy`.
    pub metals: Vec<MetalSite>,
}

impl ReceptorChemCache {
    /// Selected cache payload, including spare capacity. Not allocator overhead or RSS.
    pub fn payload_bytes(&self) -> Option<u64> {
        fn slab<T>(v: &Vec<T>) -> Option<u64> {
            u64::try_from(v.capacity().checked_mul(size_of::<T>())?).ok()
        }
        let t = &self.topology;
        let f = &self.frame;
        let slabs = [
            slab(&t.atoms),
            slab(&t.donors),
            slab(&t.acceptors),
            slab(&t.rings),
            slab(&t.charge_groups),
            slab(&t.hydrophobes),
            slab(&t.halogen_donors),
            slab(&t.torsions),
            slab(&t.metals),
            slab(&t.metal_ligators),
            slab(&t.provenance.unsupported_flags),
            slab(&t.provenance.notes),
            slab(&f.coords),
            slab(&f.donor_origins),
            slab(&f.donor_dirs),
            slab(&f.donor_dir_valid),
            slab(&f.donor_is_cone),
            slab(&f.acceptor_dirs),
            slab(&f.acceptor_dir_valid),
            slab(&f.ring_centers),
            slab(&f.ring_normals),
            slab(&f.ring_valid),
            slab(&f.charge_centers),
            slab(&self.heavy_indices),
            slab(&self.metals),
            self.atom_cells.payload_bytes(),
            self.donor_cells.payload_bytes(),
            self.acceptor_cells.payload_bytes(),
            self.hydrophobe_cells.payload_bytes(),
            self.heavy_cells.payload_bytes(),
        ];
        slabs
            .into_iter()
            .chain(
                t.provenance
                    .notes
                    .iter()
                    .map(|s| u64::try_from(s.capacity()).ok()),
            )
            .try_fold(size_of::<Self>() as u64, |total, bytes| {
                total.checked_add(bytes?)
            })
    }

    pub fn build(
        topology: StaticChemTopology,
        coords: &[Vec3],
        mode: HydrogenGeometryMode,
        cell_cutoff: f64,
    ) -> Result<Self, EvalError> {
        let mut frame = DynamicChemFrame::allocate_for(&topology);
        frame.update_from_coords(&topology, coords, mode)?;
        let atom_cells = ReceptorCellList::new(&frame.coords, cell_cutoff)?;
        let donor_pos: Vec<Vec3> = frame.donor_origins.clone();
        let acceptor_pos: Vec<Vec3> = topology
            .acceptors
            .iter()
            .map(|a| frame.coords[a.heavy_atom])
            .collect();
        let hydro_pos: Vec<Vec3> = topology
            .hydrophobes
            .iter()
            .map(|&i| frame.coords[i])
            .collect();
        let heavy_indices: Vec<usize> = topology
            .atoms
            .iter()
            .filter(|a| a.element != ChemElement::H)
            .map(|a| a.atom_index)
            .collect();
        let heavy_pos: Vec<Vec3> = heavy_indices.iter().map(|&i| frame.coords[i]).collect();

        let donor_cells = ReceptorCellList::new(&donor_pos, cell_cutoff)?;
        let acceptor_cells = ReceptorCellList::new(&acceptor_pos, cell_cutoff)?;
        let hydrophobe_cells = ReceptorCellList::new(&hydro_pos, cell_cutoff)?;
        let heavy_cells = ReceptorCellList::new(&heavy_pos, cell_cutoff)?;

        // Precompute receptor metal coordination vacancies (R3).
        let mut metals = Vec::with_capacity(topology.metals.len());
        let mut hits = Vec::new();
        for &m in &topology.metals {
            if !m.kind.is_coordinating() {
                metals.push(MetalSite {
                    cn_prot: 0.0,
                    open_face_norm: 0.0,
                    vacancy: 0.0,
                    ..m
                });
                continue;
            }
            let pm = frame.coords[m.atom_index];
            let mut cn_prot = 0.0;
            let mut open_vec = Vec3::ZERO;
            let _ = heavy_cells.neighbors_into(pm, &mut hits);
            for &hi in &hits {
                let ri = heavy_indices[hi as usize];
                if ri == m.atom_index {
                    continue;
                }
                let el = topology.atoms[ri].element;
                if !matches!(el, ChemElement::N | ChemElement::O | ChemElement::S) {
                    continue;
                }
                let Some((r_start, _r_lo, r_hi, r_end, _)) = m.kind.window_for_element(el) else {
                    continue;
                };
                let delta = pm - frame.coords[ri];
                let r2 = delta.norm_sq();
                if r2 < r_start * r_start || r2 >= r_end * r_end {
                    continue;
                }
                let r = r2.sqrt();
                let (w, _) = QuinticSwitch::new(r_hi, r_end)
                    .expect("validated metal window bounds")
                    .value_and_derivative(r);
                if w > 0.0 {
                    cn_prot += w;
                    open_vec = open_vec + delta * (w / r);
                }
            }
            let open_face_norm = open_vec.norm();
            let is_zn = matches!(m.kind, MetalKind::TransitionDivalent { is_zinc: true });
            let enclosed = ((is_zn && cn_prot >= 3.8) || cn_prot >= 5.8) && open_face_norm < 0.35;
            let vacancy = if enclosed {
                0.0
            } else {
                (m.kind.cn_max() - cn_prot).clamp(0.0, 2.0)
            };
            metals.push(MetalSite {
                atom_index: m.atom_index,
                kind: m.kind,
                cn_prot,
                open_face_norm,
                vacancy,
            });
        }

        Ok(Self {
            topology,
            frame,
            atom_cells,
            donor_cells,
            acceptor_cells,
            hydrophobe_cells,
            heavy_indices,
            heavy_cells,
            metals,
        })
    }
}
