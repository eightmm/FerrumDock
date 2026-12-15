//! Offline fixed-backbone same-state receptor members. Only coordinates are
//! generated. The caller writes changed fields and reopens the ensemble.
mod library;
mod residues;

use crate::ensemble;
use crate::molecule::{load_prepared_snapshot, PreparedSnapshot, SnapshotLimits};
use crate::{MoleculeRole, PrepareError, PreparedMolecule};
use fd_core::Vec3;
use fd_scoring::{AtomSite, SearchBox, VinaPairScorer, VinaWeights};
pub use library::{rotamer_modes, ATTRIBUTION, LIBRARY_ID, LIBRARY_LICENSE, LIBRARY_SHA256SUMS};
use residues::Residue;
use std::collections::BTreeSet;
use std::f64::consts::{PI, TAU};
use std::path::Path;

const TRIALS: usize = 128;
const MEMBERS: usize = 8;
// At most two packing passes per proposal (before and after PDBQT encoding).
const MAX_PAIRS_PER_PASS: usize = 500_000;
const MAX_MOBILE_ATOMS: usize = 512;

#[derive(Debug, PartialEq)]
pub struct Generation {
    pub pair_visits: usize,
    pub pair_visit_limit: usize,
    pub selected: Vec<String>,
    pub skipped: Vec<(String, String)>,
    pub trials: Vec<Trial>,
    /// The input member is always first.
    pub members: Vec<Member>,
}
#[derive(Debug, PartialEq)]
pub struct Trial {
    pub ordinal: usize,
    pub residue: String,
    pub proposal: String,
    pub outcome: String,
    pub packing_score: Option<f64>,
}
#[derive(Debug, PartialEq)]
pub struct Member {
    pub ordinal: usize,
    /// Before PDBQT rounding, in prepared input order.
    pub positions: Vec<Vec3>,
    /// Absolute chi in radians, in selection order and then proximal to distal.
    pub chis: Vec<Vec<f64>>,
    pub packing_score: f64,
}

/// Prepare Vina/Vinardo sidechain strain pairs for the supplied XS receptor sites.
/// Mobile and returned pair offsets use site order. Each site's atom_index maps
/// it to the original prepared atom and its full-graph covalent exclusions.
pub fn sidechain_strain_pairs(
    receptor: &PreparedMolecule,
    sites: &[fd_scoring::profiles::TypedSite],
    mobile_sites: &[usize],
) -> Result<Vec<(usize, usize)>, fd_core::EvalError> {
    use fd_core::EvalError;
    if receptor.provenance.role != MoleculeRole::Receptor
        || receptor.provenance.bond_source != crate::BondSource::AuthoritativeGraph
    {
        return Err(EvalError::InvalidInput(
            "sidechain strain requires a prepared receptor bond graph",
        ));
    }
    let mut mapped = BTreeSet::new();
    for site in sites {
        let xs = receptor
            .atoms
            .get(site.atom_index)
            .and_then(|atom| atom.xs_type);
        if xs.map(|ty| ty.scorer_site_type()) != Some(site.site_type)
            || !mapped.insert(site.atom_index)
        {
            return Err(EvalError::InvalidInput("invalid sidechain XS site mapping"));
        }
    }
    let mut mobile = vec![false; sites.len()];
    for &index in mobile_sites {
        let flag = mobile.get_mut(index).ok_or(EvalError::InvalidInput(
            "mobile sidechain site out of bounds",
        ))?;
        if *flag {
            return Err(EvalError::InvalidInput("duplicate mobile sidechain site"));
        }
        *flag = true;
    }
    let mut pairs = Vec::new();
    for &i in mobile_sites {
        let a = sites[i].atom_index;
        for (j, site) in sites.iter().enumerate() {
            let b = site.atom_index;
            if !mobile[j]
                && !receptor
                    .bonded_exclusions
                    .contains_key(&(a.min(b), a.max(b)))
            {
                pairs.push((i, j));
            }
        }
    }
    Ok(pairs)
}

/// Single-chi residues joint refinement can move.
const JOINT_RESIDUES: [&str; 4] = ["SER", "CYS", "THR", "VAL"];

/// An exact mobile CYS/SER/THR/VAL side chain. Motion is the shared SC-0
/// CA-CB rotation applied to the complete prepared graph, hydrogens included.
pub struct SingleChiGroup {
    residue: Residue,
    label: String,
    /// Prepared atom count and topology digest the indices belong to.
    atoms: usize,
    topology: String,
}
impl SingleChiGroup {
    /// Raw PDB residue label (name, chain, number, insertion code).
    pub fn label(&self) -> &str {
        &self.label
    }
    pub fn residue_name(&self) -> &str {
        &self.residue.name
    }
    /// Prepared indices of the N, CA, CB and gamma atoms defining chi.
    pub fn chi_atoms(&self) -> [usize; 4] {
        self.residue.chis[0].quad
    }
    /// Every atom the CA-CB rotation moves (heavy and hydrogen), ascending.
    pub fn moving_atoms(&self) -> &[usize] {
        &self.residue.chis[0].moving
    }
    fn check_coordinates(&self, xyz: &[Vec3]) -> Result<(), String> {
        if xyz.len() != self.atoms {
            return Err(format!(
                "coordinates have {} atoms but this group is bound to {}",
                xyz.len(),
                self.atoms
            ));
        }
        if xyz.iter().any(|p| !p.is_finite()) {
            return Err("coordinates are not finite".into());
        }
        Ok(())
    }
    pub fn chi(&self, xyz: &[Vec3]) -> Result<f64, String> {
        self.check_coordinates(xyz)?;
        self.residue.chis[0].value(xyz)
    }
    /// Rotate the moving atoms of `xyz` so chi equals `target` radians.
    pub fn rotate(&self, xyz: &mut [Vec3], target: f64) -> Result<(), String> {
        self.check_coordinates(xyz)?;
        self.residue.chis[0].rotate(xyz, target)
    }
    /// Metal-contact and covalent bond/angle checks for the rotated `xyz`.
    pub fn verify(&self, mol: &PreparedMolecule, xyz: &[Vec3]) -> Result<(), String> {
        residues::validate_graph(mol)?;
        if mol.atoms.len() != self.atoms || residues::topology_digest(mol) != self.topology {
            return Err("molecule does not match the receptor this group was built from".into());
        }
        self.check_coordinates(xyz)?;
        residues::verify(mol, xyz, &self.residue)
    }
}

/// Eligible groups for explicitly declared mobile atoms (prepared indices), in
/// chain/number/insertion order. The declaration must equal the atoms moved by
/// each residue's CA-CB cut; ambiguous, incomplete, cross-linked, metal-near or
/// unsupported residues are rejected.
pub fn single_chi_groups(
    mol: &PreparedMolecule,
    declared: &BTreeSet<usize>,
) -> Result<Vec<SingleChiGroup>, String> {
    if let Some(&index) = declared.iter().find(|&&i| i >= mol.atoms.len()) {
        return Err(format!(
            "declared atom index {index} is outside the {} prepared atoms",
            mol.atoms.len()
        ));
    }
    residues::validate_graph(mol)?;
    let xyz: Vec<_> = mol.atoms.iter().map(|a| a.raw.position_angstrom).collect();
    let topology = residues::topology_digest(mol);
    Ok(residues::declared(mol, &xyz, declared, &JOINT_RESIDUES)?
        .into_iter()
        .map(|residue| SingleChiGroup {
            label: ensemble::residue_label(&mol.atoms[residue.members[0]].raw.raw_record)
                .to_owned(),
            residue,
            atoms: mol.atoms.len(),
            topology: topology.clone(),
        })
        .collect())
}

pub fn load_sidechain_receptor(path: &Path) -> Result<PreparedSnapshot, PrepareError> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let root = parent.canonicalize().map_err(|error| PrepareError::Io {
        path: parent.display().to_string(),
        error,
    })?;
    let file = path
        .file_name()
        .ok_or_else(|| PrepareError::UnsafePdbqtPath(path.display().to_string()))?;
    let limits = SnapshotLimits {
        atoms: ensemble::MAX_RECEPTOR_ATOMS_PER_MEMBER,
        branches: 0,
        manifest_bytes: ensemble::MAX_MEMBER_MANIFEST_BYTES,
        pdbqt_bytes: ensemble::MAX_MEMBER_PDBQT_BYTES,
        total_bytes: ensemble::MAX_ENSEMBLE_SNAPSHOT_BYTES,
        exclusions: ensemble::MAX_ENSEMBLE_BONDED_EXCLUSIONS,
        remark_count: ensemble::MAX_MEMBER_REMARKS,
        remark_bytes: ensemble::MAX_MEMBER_REMARK_BYTES,
    };
    let snapshot = load_prepared_snapshot(&root, Path::new(file), &limits)?;
    if snapshot.molecule.provenance.role != MoleculeRole::Receptor {
        return Err(PrepareError::RoleMismatch {
            expected: MoleculeRole::Receptor,
        });
    }
    Ok(snapshot)
}

fn wrap(angle: f64) -> f64 {
    (angle + PI).rem_euclid(TAU) - PI
}

struct SplitMix64(u64);
impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1.0 / (1_u64 << 53) as f64)
    }
    fn index(&mut self, count: usize) -> usize {
        let bound = count as u64;
        loop {
            let x = self.next();
            if x >= bound.wrapping_neg() % bound {
                return (x % bound) as usize;
            }
        }
    }
}

/// Sweep only the x interval containing potential 1 Å clashes. The initial
/// receptor is immutable, so rejected residues stay available as fixed atoms.
struct InputClashes {
    by_x: Vec<usize>,
    visits: usize,
}
impl InputClashes {
    fn new(mol: &PreparedMolecule, xyz: &[Vec3]) -> Self {
        let mut by_x: Vec<_> = mol
            .atoms
            .iter()
            .enumerate()
            .filter_map(|(i, a)| a.xs_type.map(|_| i))
            .collect();
        by_x.sort_by(|&i, &j| xyz[i].x.total_cmp(&xyz[j].x).then(i.cmp(&j)));
        Self { by_x, visits: 0 }
    }
    fn first(
        &mut self,
        mol: &PreparedMolecule,
        xyz: &[Vec3],
        moving: &[usize],
    ) -> Result<Option<String>, String> {
        for &i in moving.iter().filter(|&&i| mol.atoms[i].xs_type.is_some()) {
            let start = self.by_x.partition_point(|&j| xyz[j].x < xyz[i].x - 1.);
            for &j in self.by_x[start..]
                .iter()
                .take_while(|&&j| xyz[j].x <= xyz[i].x + 1.)
            {
                if self.visits == MAX_PAIRS_PER_PASS {
                    return Err("SC-0 source clash inspection limit exceeded".into());
                }
                self.visits += 1;
                if i != j
                    && !mol.bonded_exclusions.contains_key(&(i.min(j), i.max(j)))
                    && heavy_clash((xyz[i] - xyz[j]).norm_sq())
                {
                    return Ok(Some(format!(
                        "input-heavy-atom-clash {} {}",
                        mol.atoms[i].raw.serial, mol.atoms[j].raw.serial
                    )));
                }
            }
        }
        Ok(None)
    }
}
fn heavy_clash(distance_squared: f64) -> bool {
    distance_squared < 1.0
}

struct Packing {
    visits: usize,
    sites: Vec<Option<AtomSite>>,
    pairs: Vec<(usize, usize)>,
    scorer: VinaPairScorer,
}
impl Packing {
    fn new(mol: &PreparedMolecule, moving: &[usize]) -> Result<Self, String> {
        let sites: Vec<_> = mol
            .atoms
            .iter()
            .map(|a| {
                a.xs_type
                    .map(|xs| xs.to_explicit_site(a.raw.position_angstrom))
                    .transpose()
            })
            .collect::<Result<_, _>>()
            .map_err(|e| e.to_string())?;
        let mobile: BTreeSet<_> = moving
            .iter()
            .copied()
            .filter(|&i| sites[i].is_some())
            .collect();
        let heavy: Vec<_> = sites
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.as_ref().map(|_| i))
            .collect();
        if mobile
            .len()
            .checked_mul(heavy.len())
            .is_none_or(|n| n > MAX_PAIRS_PER_PASS)
        {
            return Err("SC-0 packing pair visit limit exceeded".into());
        }
        let mut pairs = Vec::new();
        for &i in &mobile {
            for &j in &heavy {
                if i == j
                    || (j < i && mobile.contains(&j))
                    || mol.bonded_exclusions.contains_key(&(i.min(j), i.max(j)))
                {
                    continue;
                }
                pairs.push((i, j));
            }
        }
        let mut scorer = VinaPairScorer::vina();
        scorer.weights = VinaWeights {
            repulsion: scorer.weights.repulsion,
            gauss1: 0.,
            gauss2: 0.,
            hydrophobic: 0.,
            hydrogen_bond: 0.,
        };
        Ok(Self {
            visits: 0,
            sites,
            pairs,
            scorer,
        })
    }
    fn score(&mut self, xyz: &[Vec3], mol: &PreparedMolecule) -> Result<f64, String> {
        let mut energy = 0.;
        for &(i, j) in &self.pairs {
            self.visits += 1;
            let d2 = (xyz[i] - xyz[j]).norm_sq();
            if heavy_clash(d2) {
                return Err(format!(
                    "heavy-atom-clash {} {}",
                    mol.atoms[i].raw.serial, mol.atoms[j].raw.serial
                ));
            }
            let a = self.sites[i].as_ref().unwrap();
            let b = self.sites[j].as_ref().unwrap();
            // Default Vina repulsion is zero at nonnegative surface distance.
            if d2 >= (a.radius_angstrom + b.radius_angstrom).powi(2) {
                continue;
            }
            energy += self
                .scorer
                .evaluate_energy_at_distance(d2.sqrt(), a, b)
                .map_err(|e| e.to_string())?;
        }
        Ok(energy)
    }
}

fn project(original: &[Vec3], xyz: &[Vec3], moving: &[usize]) -> Result<Vec<Vec3>, String> {
    let mut result = xyz.to_vec();
    let encode = |x: f64| {
        let field = format!("{x:8.3}");
        if field.len() != 8 || !x.is_finite() {
            return Err("PDBQT-coordinate-field-overflow".to_string());
        }
        let decoded: f64 = field
            .trim()
            .parse()
            .map_err(|_| "invalid-coordinate-encoding".to_string())?;
        if (decoded - x).abs() > 0.00050000001 {
            return Err("PDBQT-rounding-error".into());
        }
        Ok(decoded)
    };
    for &i in moving {
        if xyz[i] != original[i] {
            let p = xyz[i];
            result[i] = Vec3::new(encode(p.x)?, encode(p.y)?, encode(p.z)?);
        }
    }
    Ok(result)
}

fn set_rotamer(
    r: &Residue,
    source: &[Vec3],
    xyz: &mut [Vec3],
    target: &[f64],
) -> Result<(), String> {
    for &i in &r.chis[0].moving {
        xyz[i] = source[i];
    }
    if target != r.original {
        for (chi, &angle) in r.chis.iter().zip(target) {
            chi.rotate(xyz, angle)?;
        }
    }
    Ok(())
}

fn diverse(chis: &[Vec<f64>], other: &[Vec<f64>]) -> bool {
    chis.iter()
        .flatten()
        .zip(other.iter().flatten())
        .any(|(a, b)| wrap(a - b).abs() >= 15_f64.to_radians())
}

struct Candidate {
    ordinal: usize,
    chis: Vec<Vec<f64>>,
    score: f64,
    coords: Vec<Vec3>,
    encoded: Vec<Vec3>,
}

pub fn generate(
    mol: &PreparedMolecule,
    center: Vec3,
    size: Vec3,
    seed: u64,
) -> Result<Generation, String> {
    if mol.provenance.role != MoleculeRole::Receptor
        || mol.atoms.is_empty()
        || mol.atoms.len() > ensemble::MAX_RECEPTOR_ATOMS_PER_MEMBER
    {
        return Err("SC-0 requires a bounded prepared receptor".into());
    }
    residues::validate_indices(mol)?;
    let region = SearchBox::new(center, size).map_err(|e| e.to_string())?;
    let library = library::load()?;
    let original: Vec<_> = mol.atoms.iter().map(|a| a.raw.position_angstrom).collect();
    let metals = residues::metals(mol);
    // Each residue is tested once at selection. The same per-pass limit also
    // bounds every later per-residue raw/encoded metal test.
    if mol
        .atoms
        .len()
        .checked_mul(metals.len())
        .is_none_or(|n| n > MAX_PAIRS_PER_PASS)
    {
        return Err("SC-0 metal proximity pair visit limit exceeded".into());
    }
    let (eligible, mut skipped) = residues::eligible(mol, &original, &region, &metals);
    let mut selected = Vec::new();
    let mut baseline = InputClashes::new(mol, &original);
    for r in eligible {
        if selected.len() == 8 {
            skipped.push((r.id, "selection-cap".into()));
        } else if let Some(reason) = baseline.first(mol, &original, &r.chis[0].moving)? {
            skipped.push((r.id, reason));
        } else {
            selected.push(r);
        }
    }
    let moving: Vec<_> = selected
        .iter()
        .flat_map(|r| r.chis[0].moving.iter().copied())
        .collect();
    if moving.len() > MAX_MOBILE_ATOMS {
        return Err("SC-0 retained mobile coordinate limit exceeded".into());
    }
    let mut packing = Packing::new(mol, &moving)?;
    packing.visits = baseline.visits;
    let score = packing
        .score(&original, mol)
        .map_err(|why| format!("input member: {why}"))?;
    let original_chis: Vec<_> = selected.iter().map(|r| r.original.clone()).collect();
    let map = mol
        .atoms
        .iter()
        .enumerate()
        .map(|(i, a)| (format!("a{}", a.raw.serial), i))
        .collect();
    let mobile_ids: Vec<_> = moving
        .iter()
        .map(|&i| format!("a{}", mol.atoms[i].raw.serial))
        .collect();
    let mobile = mobile_ids.iter().map(String::as_str).collect();
    let check = ensemble::receptor_geometry_check(mol, &map, &mobile);
    let geometry = |xyz: &[Vec3]| check(xyz).map_err(|e| e.to_string());
    geometry(&original)?;
    let mut generation = Generation {
        pair_visits: packing.visits,
        pair_visit_limit: MAX_PAIRS_PER_PASS * (2 + 2 * TRIALS),
        selected: selected.iter().map(|r| r.id.clone()).collect(),
        skipped,
        trials: Vec::new(),
        members: vec![Member {
            ordinal: 0,
            positions: original.clone(),
            chis: original_chis.clone(),
            packing_score: score,
        }],
    };
    if selected.is_empty() {
        return Ok(generation);
    }
    let mut rng = SplitMix64(seed);
    let mut current = original.clone();
    let mut assignment = original_chis;
    let mut current_score = score;
    let mut candidates = Vec::new();
    for ordinal in 1..=TRIALS {
        let index = rng.index(selected.len());
        let residue = &selected[index];
        let (label, target) = if rng.index(8) == 0 {
            ("input", &residue.original)
        } else {
            let rows = &library[residue.name.as_str()];
            let mut weight = rng.uniform() * rows.iter().map(|r| r.frequency).sum::<f64>();
            let row = rows
                .iter()
                .find(|r| {
                    weight -= r.frequency;
                    weight < 0.
                })
                .unwrap_or_else(|| rows.last().unwrap());
            (row.name, &row.chis)
        };
        let mut trial = Trial {
            ordinal,
            residue: residue.id.clone(),
            proposal: label.to_string(),
            outcome: String::new(),
            packing_score: None,
        };
        if assignment[index] == *target {
            trial.outcome = "no-op".into();
            trial.packing_score = Some(current_score);
        } else {
            let mut xyz = current.clone();
            let result = (|| {
                set_rotamer(residue, &original, &mut xyz, target)?;
                if let Some(why) =
                    residues::metal_contact(mol, &xyz, &residue.chis[0].moving, &metals)
                {
                    return Err(why);
                }
                let score = packing.score(&xyz, mol)?;
                geometry(&xyz)?;
                let encoded = project(&original, &xyz, &moving)?;
                if let Some(why) =
                    residues::metal_contact(mol, &encoded, &residue.chis[0].moving, &metals)
                {
                    return Err(format!("rounded-{why}"));
                }
                packing
                    .score(&encoded, mol)
                    .map_err(|why| format!("rounded-{why}"))?;
                geometry(&encoded).map_err(|why| format!("rounded-{why}"))?;
                Ok((score, encoded))
            })();
            match result {
                Err(why) => trial.outcome = why,
                Ok((score, encoded)) => {
                    trial.packing_score = Some(score);
                    let mut chis = assignment.clone();
                    chis[index] = target.clone();
                    candidates.push(Candidate {
                        ordinal,
                        chis: chis.clone(),
                        score,
                        coords: moving.iter().map(|&i| xyz[i]).collect(),
                        encoded: moving.iter().map(|&i| encoded[i]).collect(),
                    });
                    if score <= current_score || rng.uniform().ln() < -(score - current_score) / 1.2
                    {
                        trial.outcome = "accepted".into();
                        current = xyz;
                        current_score = score;
                        assignment = chis;
                    } else {
                        trial.outcome = "metropolis-rejected".into();
                    }
                }
            }
        }
        generation.trials.push(trial);
    }
    candidates.sort_by(|a, b| a.score.total_cmp(&b.score).then(a.ordinal.cmp(&b.ordinal)));
    let mut retained = vec![moving.iter().map(|&i| original[i]).collect::<Vec<_>>()];
    for c in candidates {
        if generation.members.len() >= MEMBERS {
            break;
        }
        if !generation.members.iter().all(|m| diverse(&c.chis, &m.chis))
            || retained.contains(&c.encoded)
        {
            continue;
        }
        let mut positions = original.clone();
        for (&i, p) in moving.iter().zip(c.coords) {
            positions[i] = p;
        }
        retained.push(c.encoded);
        generation.members.push(Member {
            ordinal: c.ordinal,
            positions,
            chis: c.chis,
            packing_score: c.score,
        });
    }
    generation.pair_visits = packing.visits;
    Ok(generation)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod joint_tests {
    use super::*;

    const MINI: &str = include_str!("../../../fixtures/mini_receptor.pdbqt");
    const MANIFEST: &str = include_str!("../../../fixtures/mini_receptor.fdmol");

    fn mini(pdbqt: &str) -> PreparedMolecule {
        let manifest: Vec<_> = MANIFEST
            .lines()
            .filter(|l| !l.starts_with("input_sha256 "))
            .collect();
        crate::prepare_molecule(&(manifest.join("\n") + "\n"), pdbqt).unwrap()
    }

    #[test]
    fn single_chi_groups_rejects_out_of_range_declared_indices() {
        let mol = mini(MINI);
        let declared: BTreeSet<usize> = [mol.atoms.len()].into();
        let error = single_chi_groups(&mol, &declared).err().unwrap();
        assert!(error.contains("outside"), "{error}");
    }

    #[test]
    fn group_calls_reject_short_slices_and_non_finite_targets_without_mutation() {
        let mol = mini(MINI);
        let declared: BTreeSet<usize> = [107, 108].map(|s| mol.serial_to_index[&s]).into();
        let group = &single_chi_groups(&mol, &declared).unwrap()[0];
        let xyz: Vec<_> = mol.atoms.iter().map(|a| a.raw.position_angstrom).collect();
        let last_moving = *group.moving_atoms().last().unwrap();
        let short = &xyz[..last_moving];
        assert!(group.chi_atoms().iter().all(|&i| i < short.len()));
        assert!(group.chi(&xyz[..1]).is_err());
        let mut copy = short.to_vec();
        assert!(group.rotate(&mut copy, 0.5).is_err());
        assert_eq!(copy, short);
        assert!(group.verify(&mol, short).is_err());
        let mut full = xyz.clone();
        for target in [f64::NAN, f64::INFINITY] {
            assert!(group.rotate(&mut full, target).is_err());
            assert_eq!(full, xyz);
        }
        group.verify(&mol, &xyz).unwrap();
    }

    #[test]
    fn malformed_receptors_are_rejected_without_panicking() {
        let mol = mini(MINI);
        let declared: BTreeSet<usize> = [107, 108].map(|s| mol.serial_to_index[&s]).into();
        let group = &single_chi_groups(&mol, &declared).unwrap()[0];
        let xyz: Vec<_> = mol.atoms.iter().map(|a| a.raw.position_angstrom).collect();
        group.verify(&mol, &xyz).unwrap();
        let zn = mol.serial_to_index[&200];

        // Non-finite coordinates, a NaN metal included, never pass.
        let mut bad = xyz.clone();
        bad[zn] = Vec3::new(f64::NAN, 0.0, 0.0);
        assert!(group.verify(&mol, &bad).is_err());
        assert!(group.chi(&bad).is_err());
        let mut copy = bad.clone();
        assert!(group.rotate(&mut copy, 0.1).is_err());
        let mut nan_metal = mol.clone();
        nan_metal.atoms[zn].raw.position_angstrom = Vec3::new(f64::NAN, 0.0, 0.0);
        assert!(single_chi_groups(&nan_metal, &declared).is_err());

        // Overflowed squared distances do not decide contact; huge but finite
        // coordinates far from the moving atoms are not a contact.
        let og = mol.serial_to_index[&107];
        let mut far = xyz.clone();
        far[zn] = Vec3::new(1e200, 0.0, 0.0);
        let reason = group.verify(&mol, &far);
        assert!(reason.is_ok(), "{reason:?}");

        // A metal element without the metal XS type would skip the check.
        let mut untyped = mol.clone();
        untyped.atoms[zn].xs_type = None;
        assert!(single_chi_groups(&untyped, &declared)
            .err()
            .unwrap()
            .contains("lacks the metal XS type"));
        assert!(group.verify(&untyped, &xyz).is_err());

        // Public graph fields: endpoints, serial map and fixed-column records.
        let mut endpoint = mol.clone();
        endpoint.bonds[0].atom_b = endpoint.atoms.len();
        assert!(single_chi_groups(&endpoint, &declared).is_err());
        assert!(group.verify(&endpoint, &xyz).is_err());
        let mut serial = mol.clone();
        serial.serial_to_index.insert(107, og + 1);
        assert!(single_chi_groups(&serial, &declared).is_err());
        assert!(group.verify(&serial, &xyz).is_err());
        let mut short = mol.clone();
        short.atoms[og].raw.raw_record.truncate(20);
        assert!(single_chi_groups(&short, &declared).is_err());
        assert!(group.verify(&short, &xyz).is_err());
        let mut wide = mol.clone();
        wide.atoms[og].raw.raw_record.replace_range(17..20, "é");
        assert!(single_chi_groups(&wide, &declared).is_err());

        // Only role, graph source or mobility changed on the working fixture.
        let mut ligand = mol.clone();
        ligand.provenance.role = crate::MoleculeRole::Ligand;
        assert!(single_chi_groups(&ligand, &declared)
            .err()
            .unwrap()
            .contains("requires a receptor"));
        assert!(group.verify(&ligand, &xyz).is_err());
        let mut unknown = mol.clone();
        unknown.provenance.bond_source = crate::BondSource::Unknown;
        assert!(single_chi_groups(&unknown, &declared)
            .err()
            .unwrap()
            .contains("authoritative"));
        assert!(group.verify(&unknown, &xyz).is_err());
        let mut rotatable = mol.clone();
        rotatable.bonds[0].rotatable = true;
        assert!(single_chi_groups(&rotatable, &declared)
            .err()
            .unwrap()
            .contains("rigid"));
        assert!(group.verify(&rotatable, &xyz).is_err());
        let mut torsions = mol.clone();
        torsions.active_torsion_count = 1;
        assert!(single_chi_groups(&torsions, &declared).is_err());
        assert!(group.verify(&torsions, &xyz).is_err());
        let mut torsdof = mol.clone();
        torsdof.reported_torsdof = Some(2);
        assert!(single_chi_groups(&torsdof, &declared).is_err());
        let mut branched = mol.clone();
        branched.branches.push(crate::PdbqtBranch {
            parent_serial: 101,
            child_serial: 102,
            parent_atom_index: 0,
            child_atom_index: 1,
            parent_branch: None,
            subtree_atom_indices: vec![1],
        });
        assert!(single_chi_groups(&branched, &declared).is_err());
        assert!(group.verify(&branched, &xyz).is_err());

        // Same atom count, different topology: another member cannot reuse the group.
        let mut other = mol.clone();
        other.atoms[og].raw.raw_record.replace_range(12..16, " XX ");
        assert_eq!(other.atoms.len(), mol.atoms.len());
        assert!(group
            .verify(&other, &xyz)
            .unwrap_err()
            .contains("does not match"));
        // The same topology with other coordinates is the same rigid member.
        let mut moved = mol.clone();
        moved.atoms[og].raw.position_angstrom = xyz[og] + Vec3::new(0.0, 0.0, 0.01);
        let moved_xyz: Vec<_> = moved
            .atoms
            .iter()
            .map(|a| a.raw.position_angstrom)
            .collect();
        group.verify(&moved, &moved_xyz).unwrap();
    }

    #[test]
    fn verify_rejects_a_rotation_that_reaches_a_metal() {
        let mol = mini(MINI);
        let declared: BTreeSet<usize> = [107, 108].map(|s| mol.serial_to_index[&s]).into();
        let group = &single_chi_groups(&mol, &declared).unwrap()[0];
        let mut xyz: Vec<_> = mol.atoms.iter().map(|a| a.raw.position_angstrom).collect();
        let (og, zn) = (mol.serial_to_index[&107], mol.serial_to_index[&200]);
        assert_eq!(group.moving_atoms(), [og, og + 1]);
        let before = xyz[og];
        group.verify(&mol, &xyz).unwrap();
        // Put a zinc just beyond where the half-turned OG lands: farther than
        // 3 Å from the input OG (eligible) but within 3 Å of the rotated OG.
        let chi = group.chi(&xyz).unwrap();
        group.rotate(&mut xyz, chi + PI).unwrap();
        let landed = xyz[og];
        let outward = (landed - before).try_normalize(1e-9).unwrap();
        let metal = landed + outward * 0.4;
        assert!((metal - before).norm() > 3.0 && (metal - landed).norm() < 3.0);
        let old = format!("{:8.3}{:8.3}{:8.3}", 9.9, 1.5, 0.0);
        let moved = MINI.replace(
            &old,
            &format!("{:8.3}{:8.3}{:8.3}", metal.x, metal.y, metal.z),
        );
        assert_ne!(moved, MINI);
        let mol = mini(&moved);
        let group = &single_chi_groups(&mol, &declared).unwrap()[0];
        let mut xyz: Vec<_> = mol.atoms.iter().map(|a| a.raw.position_angstrom).collect();
        assert_eq!(zn, mol.serial_to_index[&200]);
        group.verify(&mol, &xyz).unwrap();
        group.rotate(&mut xyz, chi + PI).unwrap();
        let reason = group.verify(&mol, &xyz).unwrap_err();
        assert!(
            reason.starts_with("metal-proximity atom=107 metal=200"),
            "{reason}"
        );
    }
}
