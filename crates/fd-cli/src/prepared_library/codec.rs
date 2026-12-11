//! Exact binary encoding of one embedded Vina member.
//!
//! Little-endian, length-prefixed, floats as raw IEEE-754 bits (`-0.0` and
//! NaN payloads survive). Enum tags are positions in the explicit tables below,
//! so an unknown tag or a variant missing from a table is an error, never a
//! silent default. Every count is checked against the bytes that remain before
//! anything is allocated.

use fd_chem::document::PdbqtBranch;
use fd_chem::gateway::{AtomId, Isotope};
use fd_chem::manifest::PreparationProvenance;
use fd_chem::native_embedding::EmbeddedPreparedMember;
use fd_chem::native_ligand::{
    ChargeProvenance, HydrogenProvenance, NativeAtom, NativeAtomId, PartialChargeModel,
};
use fd_chem::stereo::{
    BondStereo, ChemicalEquivalenceClass, ChiralParity, DoubleBondStereo, RemovedHydrogenMapping,
    StereoMetadata, TetrahedralCenter,
};
use fd_chem::{
    Bond, BondOrder, BondSource, Element, HydrogenPolicy, MoleculeRole, PreparedAtom,
    PreparedMolecule, XsAtomType,
};
use fd_core::Vec3;
use std::collections::BTreeMap;

pub(super) type Result<T> = std::result::Result<T, String>;

/// One verified member: the authoritative prepared molecule with its
/// chemical-graph/source-state identities and H/charge ledgers plus the
/// explicit-H stereo metadata, which [`EmbeddedPreparedMember`] does not carry.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct StoredMember {
    pub member: EmbeddedPreparedMember,
    pub stereo: StereoMetadata,
}

/// Raw v1 persisted member fields decoded from shard bytes before SMILES graph
/// admission and [`fd_chem::native_embedding::rederive_member`] reconstruction.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct DecodedMember {
    pub member_id: u64,
    pub member_seed: u64,
    pub molecule: PreparedMolecule<NativeAtom>,
    pub hydrogens: Vec<HydrogenProvenance>,
    pub charges: ChargeProvenance,
    pub stereo_atom_ids: Vec<NativeAtomId>,
    pub stereo: StereoMetadata,
}

const ELEMENTS: [Element; 17] = [
    Element::H,
    Element::C,
    Element::N,
    Element::O,
    Element::P,
    Element::S,
    Element::F,
    Element::I,
    Element::Mg,
    Element::Mn,
    Element::Zn,
    Element::Ca,
    Element::Fe,
    Element::Cl,
    Element::Br,
    Element::Si,
    Element::At,
];
const ROLES: [MoleculeRole; 2] = [MoleculeRole::Receptor, MoleculeRole::Ligand];
const H_POLICIES: [HydrogenPolicy; 3] = [
    HydrogenPolicy::ExplicitAll,
    HydrogenPolicy::UnitedNonpolarPolarRetained,
    HydrogenPolicy::Unknown,
];
const BOND_SOURCES: [BondSource; 2] = [BondSource::AuthoritativeGraph, BondSource::Unknown];
const BOND_ORDERS: [BondOrder; 4] = [
    BondOrder::Single,
    BondOrder::Double,
    BondOrder::Triple,
    BondOrder::Aromatic,
];
const CHARGE_MODELS: [PartialChargeModel; 2] = [
    PartialChargeModel::RdkitGasteiger12V1,
    PartialChargeModel::ApproximateSigmaV1,
];
const PARITIES: [ChiralParity; 3] = [
    ChiralParity::Cw,
    ChiralParity::Ccw,
    ChiralParity::Unspecified,
];
const BOND_STEREOS: [BondStereo; 6] = [
    BondStereo::E,
    BondStereo::Z,
    BondStereo::Cis,
    BondStereo::Trans,
    BondStereo::None,
    BondStereo::Unspecified,
];

pub(super) struct Writer(pub Vec<u8>);

impl Writer {
    pub fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    pub fn bool(&mut self, v: bool) {
        self.u8(u8::from(v));
    }
    pub fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn i32(&mut self, v: i32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn usize(&mut self, v: usize) {
        self.u64(v as u64);
    }
    pub fn f64(&mut self, v: f64) {
        self.u64(v.to_bits());
    }
    pub fn len(&mut self, n: usize) -> Result<()> {
        self.u32(u32::try_from(n).map_err(|_| "collection exceeds u32 length".to_string())?);
        Ok(())
    }
    pub fn str(&mut self, v: &str) -> Result<()> {
        self.len(v.len())?;
        self.0.extend_from_slice(v.as_bytes());
        Ok(())
    }
    fn opt<T>(&mut self, v: Option<T>, put: impl FnOnce(&mut Self, T)) {
        match v {
            Some(v) => {
                self.u8(1);
                put(self, v);
            }
            None => self.u8(0),
        }
    }
    fn opt_str(&mut self, v: &Option<String>) -> Result<()> {
        match v {
            Some(s) => {
                self.u8(1);
                self.str(s)
            }
            None => {
                self.u8(0);
                Ok(())
            }
        }
    }
    fn vec3(&mut self, v: Vec3) {
        self.f64(v.x);
        self.f64(v.y);
        self.f64(v.z);
    }
    fn usizes(&mut self, v: &[usize]) -> Result<()> {
        self.len(v.len())?;
        v.iter().for_each(|x| self.usize(*x));
        Ok(())
    }
}

pub(super) struct Reader<'a> {
    buf: &'a [u8],
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf }
    }
    pub fn remaining(&self) -> usize {
        self.buf.len()
    }
    pub fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.buf.len() {
            return Err("truncated entry".into());
        }
        let (head, tail) = self.buf.split_at(n);
        self.buf = tail;
        Ok(head)
    }
    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut out = [0u8; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }
    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    pub fn bool(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err("non-canonical bool".into()),
        }
    }
    pub fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.array()?))
    }
    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    pub fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.array()?))
    }
    pub fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    pub fn usize(&mut self) -> Result<usize> {
        usize::try_from(self.u64()?).map_err(|_| "value exceeds usize".to_string())
    }
    pub fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }
    /// Element count, rejected unless `count * min_elem` bytes could remain.
    pub fn count(&mut self, min_elem: usize) -> Result<usize> {
        let n = self.u32()? as usize;
        if n.checked_mul(min_elem.max(1))
            .is_none_or(|b| b > self.buf.len())
        {
            return Err("collection length exceeds the entry".into());
        }
        Ok(n)
    }
    pub fn str(&mut self) -> Result<String> {
        let n = self.count(1)?;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| "invalid UTF-8".to_string())
    }
    fn opt<T>(&mut self, get: impl FnOnce(&mut Self) -> Result<T>) -> Result<Option<T>> {
        match self.u8()? {
            0 => Ok(None),
            1 => get(self).map(Some),
            _ => Err("non-canonical option tag".into()),
        }
    }
    fn opt_str(&mut self) -> Result<Option<String>> {
        self.opt(Self::str)
    }
    fn vec3(&mut self) -> Result<Vec3> {
        Ok(Vec3 {
            x: self.f64()?,
            y: self.f64()?,
            z: self.f64()?,
        })
    }
    fn usizes(&mut self) -> Result<Vec<usize>> {
        let n = self.count(8)?;
        (0..n).map(|_| self.usize()).collect()
    }
}

fn tag<T: PartialEq + Copy>(table: &[T], v: T, what: &str) -> Result<u8> {
    table
        .iter()
        .position(|x| *x == v)
        .map(|p| p as u8)
        .ok_or_else(|| format!("{what} has no stored tag"))
}

fn untag<T: Copy>(table: &[T], t: u8, what: &str) -> Result<T> {
    table
        .get(usize::from(t))
        .copied()
        .ok_or_else(|| format!("unknown {what} tag {t}"))
}

fn put_atom_id(w: &mut Writer, id: NativeAtomId) {
    match id {
        NativeAtomId::Source(a) => {
            w.u8(0);
            w.usize(a.0);
        }
        NativeAtomId::GeneratedHydrogen { parent, ordinal } => {
            w.u8(1);
            w.usize(parent.0);
            w.u8(ordinal);
        }
    }
}

fn get_atom_id(r: &mut Reader) -> Result<NativeAtomId> {
    match r.u8()? {
        0 => Ok(NativeAtomId::Source(AtomId(r.usize()?))),
        1 => Ok(NativeAtomId::GeneratedHydrogen {
            parent: AtomId(r.usize()?),
            ordinal: r.u8()?,
        }),
        t => Err(format!("unknown atom id tag {t}")),
    }
}

fn put_isotope(w: &mut Writer, v: Isotope) {
    match v {
        Isotope::Default => w.u8(0),
        Isotope::MassNumber(m) => {
            w.u8(1);
            w.u16(m);
        }
        Isotope::MassDifference(d) => {
            w.u8(2);
            w.u8(d as u8);
        }
    }
}

fn get_isotope(r: &mut Reader) -> Result<Isotope> {
    match r.u8()? {
        0 => Ok(Isotope::Default),
        1 => Ok(Isotope::MassNumber(r.u16()?)),
        2 => Ok(Isotope::MassDifference(r.u8()? as i8)),
        t => Err(format!("unknown isotope tag {t}")),
    }
}

fn put_element(w: &mut Writer, e: Element) -> Result<()> {
    w.u8(tag(&ELEMENTS, e, "element")?);
    Ok(())
}

fn get_element(r: &mut Reader) -> Result<Element> {
    untag(&ELEMENTS, r.u8()?, "element")
}

fn put_provenance(w: &mut Writer, p: &PreparationProvenance) -> Result<()> {
    w.str(&p.schema_version)?;
    w.str(&p.molecule_id)?;
    w.u8(tag(&ROLES, p.role, "role")?);
    for s in [
        &p.coordinate_unit,
        &p.charge_unit,
        &p.preparation_tool,
        &p.preparation_version,
        &p.preparation_options,
        &p.typing_policy,
    ] {
        w.str(s)?;
    }
    w.u8(tag(&H_POLICIES, p.hydrogen_policy, "hydrogen policy")?);
    w.u8(tag(&BOND_SOURCES, p.bond_source, "bond source")?);
    w.str(&p.input_sha256)
}

fn get_provenance(r: &mut Reader) -> Result<PreparationProvenance> {
    Ok(PreparationProvenance {
        schema_version: r.str()?,
        molecule_id: r.str()?,
        role: untag(&ROLES, r.u8()?, "role")?,
        coordinate_unit: r.str()?,
        charge_unit: r.str()?,
        preparation_tool: r.str()?,
        preparation_version: r.str()?,
        preparation_options: r.str()?,
        typing_policy: r.str()?,
        hydrogen_policy: untag(&H_POLICIES, r.u8()?, "hydrogen policy")?,
        bond_source: untag(&BOND_SOURCES, r.u8()?, "bond source")?,
        input_sha256: r.str()?,
    })
}

fn put_molecule(w: &mut Writer, m: &PreparedMolecule<NativeAtom>) -> Result<()> {
    put_provenance(w, &m.provenance)?;
    w.len(m.atoms.len())?;
    for a in &m.atoms {
        let raw = &a.raw;
        put_atom_id(w, raw.id);
        put_element(w, raw.element)?;
        w.vec3(raw.position_angstrom);
        w.u8(raw.formal_charge as u8);
        put_isotope(w, raw.isotope);
        w.f64(raw.partial_charge_e);
        w.usize(raw.rigid_fragment);
        put_element(w, a.element)?;
        w.opt(a.formal_charge, |w, v| w.u8(v as u8));
        w.opt(a.isotope, Writer::u16);
        w.opt(a.retained_parent_serial, Writer::u32);
        match a.xs_type {
            Some(x) => {
                w.u8(1);
                w.u8(tag(XsAtomType::ALL, x, "XS type")?);
            }
            None => w.u8(0),
        }
        w.usize(a.rigid_fragment);
    }
    w.len(m.serial_to_index.len())?;
    for (s, i) in &m.serial_to_index {
        w.u32(*s);
        w.usize(*i);
    }
    w.len(m.remarks.len())?;
    for s in &m.remarks {
        w.str(s)?;
    }
    w.len(m.bonds.len())?;
    for b in &m.bonds {
        w.usize(b.atom_a);
        w.usize(b.atom_b);
        w.u8(tag(&BOND_ORDERS, b.order, "bond order")?);
        w.bool(b.aromatic);
        w.bool(b.rotatable);
    }
    w.len(m.branches.len())?;
    for b in &m.branches {
        w.u32(b.parent_serial);
        w.u32(b.child_serial);
        w.usize(b.parent_atom_index);
        w.usize(b.child_atom_index);
        w.opt(b.parent_branch, Writer::usize);
        w.usizes(&b.subtree_atom_indices)?;
    }
    w.usizes(&m.root_atom_indices)?;
    w.usize(m.active_torsion_count);
    w.opt(m.reported_torsdof, Writer::usize);
    w.f64(m.vina_effective_torsions);
    w.len(m.bonded_exclusions.len())?;
    for ((i, j), d) in &m.bonded_exclusions {
        w.usize(*i);
        w.usize(*j);
        w.u8(*d);
    }
    Ok(())
}

fn get_molecule(r: &mut Reader) -> Result<PreparedMolecule<NativeAtom>> {
    let provenance = get_provenance(r)?;
    let n = r.count(40)?;
    let mut atoms = Vec::with_capacity(n);
    for _ in 0..n {
        let raw = NativeAtom {
            id: get_atom_id(r)?,
            element: get_element(r)?,
            position_angstrom: r.vec3()?,
            formal_charge: r.u8()? as i8,
            isotope: get_isotope(r)?,
            partial_charge_e: r.f64()?,
            rigid_fragment: r.usize()?,
        };
        atoms.push(PreparedAtom {
            raw,
            element: get_element(r)?,
            formal_charge: r.opt(|r| Ok(r.u8()? as i8))?,
            isotope: r.opt(Reader::u16)?,
            retained_parent_serial: r.opt(Reader::u32)?,
            xs_type: r.opt(|r| untag(XsAtomType::ALL, r.u8()?, "XS type"))?,
            rigid_fragment: r.usize()?,
        });
    }
    let n = r.count(12)?;
    let mut serial_to_index = BTreeMap::new();
    for _ in 0..n {
        if serial_to_index.insert(r.u32()?, r.usize()?).is_some() {
            return Err("duplicate serial".into());
        }
    }
    let n = r.count(4)?;
    let remarks = (0..n).map(|_| r.str()).collect::<Result<Vec<_>>>()?;
    let n = r.count(19)?;
    let mut bonds = Vec::with_capacity(n);
    for _ in 0..n {
        bonds.push(Bond {
            atom_a: r.usize()?,
            atom_b: r.usize()?,
            order: untag(&BOND_ORDERS, r.u8()?, "bond order")?,
            aromatic: r.bool()?,
            rotatable: r.bool()?,
        });
    }
    let n = r.count(33)?;
    let mut branches = Vec::with_capacity(n);
    for _ in 0..n {
        branches.push(PdbqtBranch {
            parent_serial: r.u32()?,
            child_serial: r.u32()?,
            parent_atom_index: r.usize()?,
            child_atom_index: r.usize()?,
            parent_branch: r.opt(Reader::usize)?,
            subtree_atom_indices: r.usizes()?,
        });
    }
    let root_atom_indices = r.usizes()?;
    let active_torsion_count = r.usize()?;
    let reported_torsdof = r.opt(Reader::usize)?;
    let vina_effective_torsions = r.f64()?;
    let n = r.count(17)?;
    let mut bonded_exclusions = BTreeMap::new();
    for _ in 0..n {
        if bonded_exclusions
            .insert((r.usize()?, r.usize()?), r.u8()?)
            .is_some()
        {
            return Err("duplicate exclusion pair".into());
        }
    }
    Ok(PreparedMolecule {
        provenance,
        atoms,
        serial_to_index,
        remarks,
        bonds,
        branches,
        root_atom_indices,
        active_torsion_count,
        reported_torsdof,
        vina_effective_torsions,
        bonded_exclusions,
    })
}

fn put_stereo(w: &mut Writer, s: &StereoMetadata) -> Result<()> {
    w.usize(s.atom_count);
    w.len(s.isotopes.len())?;
    s.isotopes.iter().for_each(|v| w.opt(*v, Writer::u16));
    w.len(s.formal_charges.len())?;
    s.formal_charges
        .iter()
        .for_each(|v| w.opt(*v, |w, c| w.u8(c as u8)));
    w.len(s.aromatic_atoms.len())?;
    s.aromatic_atoms.iter().for_each(|v| w.bool(*v));
    w.opt_str(&s.protonation_state_tag)?;
    w.opt_str(&s.tautomer_id)?;
    w.opt_str(&s.conformer_id)?;
    w.len(s.removed_hydrogens.len())?;
    for h in &s.removed_hydrogens {
        w.usize(h.parent_atom);
        w.usize(h.removed_count);
        w.len(h.original_serials.len())?;
        h.original_serials.iter().for_each(|v| w.u32(*v));
    }
    w.len(s.tetrahedral_centers.len())?;
    for c in &s.tetrahedral_centers {
        w.usize(c.center_atom);
        w.usizes(&c.neighbors)?;
        w.u8(tag(&PARITIES, c.parity, "parity")?);
        w.bool(c.implicit_hydrogen);
    }
    w.len(s.double_bonds.len())?;
    for d in &s.double_bonds {
        w.usize(d.atom_a);
        w.usize(d.atom_b);
        w.opt(d.ref_a, Writer::usize);
        w.opt(d.ref_b, Writer::usize);
        w.u8(tag(&BOND_STEREOS, d.stereo, "bond stereo")?);
    }
    w.len(s.equivalence_classes.len())?;
    for c in &s.equivalence_classes {
        w.u32(c.class_id);
        w.usizes(&c.atom_indices)?;
    }
    Ok(())
}

fn get_stereo(r: &mut Reader) -> Result<StereoMetadata> {
    let atom_count = r.usize()?;
    let n = r.count(1)?;
    let isotopes = (0..n)
        .map(|_| r.opt(Reader::u16))
        .collect::<Result<Vec<_>>>()?;
    let n = r.count(1)?;
    let formal_charges = (0..n)
        .map(|_| r.opt(|r| Ok(r.u8()? as i8)))
        .collect::<Result<Vec<_>>>()?;
    let n = r.count(1)?;
    let aromatic_atoms = (0..n).map(|_| r.bool()).collect::<Result<Vec<_>>>()?;
    let protonation_state_tag = r.opt_str()?;
    let tautomer_id = r.opt_str()?;
    let conformer_id = r.opt_str()?;
    let n = r.count(20)?;
    let mut removed_hydrogens = Vec::with_capacity(n);
    for _ in 0..n {
        let parent_atom = r.usize()?;
        let removed_count = r.usize()?;
        let k = r.count(4)?;
        removed_hydrogens.push(RemovedHydrogenMapping {
            parent_atom,
            removed_count,
            original_serials: (0..k).map(|_| r.u32()).collect::<Result<Vec<_>>>()?,
        });
    }
    let n = r.count(14)?;
    let mut tetrahedral_centers = Vec::with_capacity(n);
    for _ in 0..n {
        tetrahedral_centers.push(TetrahedralCenter {
            center_atom: r.usize()?,
            neighbors: r.usizes()?,
            parity: untag(&PARITIES, r.u8()?, "parity")?,
            implicit_hydrogen: r.bool()?,
        });
    }
    let n = r.count(19)?;
    let mut double_bonds = Vec::with_capacity(n);
    for _ in 0..n {
        double_bonds.push(DoubleBondStereo {
            atom_a: r.usize()?,
            atom_b: r.usize()?,
            ref_a: r.opt(Reader::usize)?,
            ref_b: r.opt(Reader::usize)?,
            stereo: untag(&BOND_STEREOS, r.u8()?, "bond stereo")?,
        });
    }
    let n = r.count(8)?;
    let mut equivalence_classes = Vec::with_capacity(n);
    for _ in 0..n {
        equivalence_classes.push(ChemicalEquivalenceClass {
            class_id: r.u32()?,
            atom_indices: r.usizes()?,
        });
    }
    Ok(StereoMetadata {
        atom_count,
        isotopes,
        formal_charges,
        aromatic_atoms,
        protonation_state_tag,
        tautomer_id,
        conformer_id,
        removed_hydrogens,
        tetrahedral_centers,
        double_bonds,
        equivalence_classes,
    })
}

pub(super) fn put_member(w: &mut Writer, m: &StoredMember) -> Result<()> {
    let e = &m.member;
    w.u64(e.member_id);
    w.u64(e.member_seed);
    put_molecule(w, &e.molecule)?;
    w.len(e.hydrogens.len())?;
    for h in &e.hydrogens {
        put_atom_id(w, h.atom);
        w.usize(h.parent.0);
        w.vec3(h.position_angstrom);
        put_isotope(w, h.isotope);
        w.opt(h.prepared_index, Writer::usize);
        w.f64(h.transferred_charge_e);
    }
    w.u8(tag(&CHARGE_MODELS, e.charges.model, "charge model")?);
    w.i32(e.charges.formal_total_e);
    w.f64(e.charges.partial_total_e);
    w.u32(e.charges.iterations);
    w.len(e.charges.unmerged_charges_e.len())?;
    for (id, q) in &e.charges.unmerged_charges_e {
        put_atom_id(w, *id);
        w.f64(*q);
    }
    w.len(e.stereo_atom_ids.len())?;
    e.stereo_atom_ids.iter().for_each(|id| put_atom_id(w, *id));
    put_stereo(w, &m.stereo)
}

pub(super) fn get_member(r: &mut Reader) -> Result<DecodedMember> {
    let member_id = r.u64()?;
    let member_seed = r.u64()?;
    let molecule = get_molecule(r)?;
    let n = r.count(42)?;
    let mut hydrogens = Vec::with_capacity(n);
    for _ in 0..n {
        hydrogens.push(HydrogenProvenance {
            atom: get_atom_id(r)?,
            parent: AtomId(r.usize()?),
            position_angstrom: r.vec3()?,
            isotope: get_isotope(r)?,
            prepared_index: r.opt(Reader::usize)?,
            transferred_charge_e: r.f64()?,
        });
    }
    let model = untag(&CHARGE_MODELS, r.u8()?, "charge model")?;
    let formal_total_e = r.i32()?;
    let partial_total_e = r.f64()?;
    let iterations = r.u32()?;
    let n = r.count(10)?;
    let mut unmerged = Vec::with_capacity(n);
    for _ in 0..n {
        unmerged.push((get_atom_id(r)?, r.f64()?));
    }
    let n = r.count(9)?;
    let stereo_atom_ids = (0..n).map(|_| get_atom_id(r)).collect::<Result<Vec<_>>>()?;
    let stereo = get_stereo(r)?;
    Ok(DecodedMember {
        member_id,
        member_seed,
        molecule,
        hydrogens,
        charges: ChargeProvenance {
            model,
            formal_total_e,
            partial_total_e,
            iterations,
            unmerged_charges_e: unmerged,
        },
        stereo_atom_ids,
        stereo,
    })
}
