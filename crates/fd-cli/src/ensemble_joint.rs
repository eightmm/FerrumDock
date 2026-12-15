//! Opt-in CPU FP64 joint ligand + single-chi side-chain refinement (#192 E3).
//!
//! Runs after the rigid discrete-member search. The rigid ensemble output is
//! never altered: each refined candidate is reported in `joint-refinement.json`
//! with its pre/post objective breakdown, work spent and checks. A candidate
//! that fails any check keeps its rigid result and is reported as rejected.

use std::cell::Cell;
use std::collections::BTreeSet;
use std::fmt::Write as _;

use fd_chem::ensemble::{EnsembleMember, LigandEnsemble, ReceptorEnsemble};
use fd_chem::sidechains::{
    rotamer_modes, sidechain_strain_pairs, single_chi_groups, SingleChiGroup,
};
use fd_chem::{build_molecular_system_with_profile, MoleculeRole, PreparedMolecule};
use fd_core::{EvalError, MolecularKinematics, Objective, Pose, UnitQuaternion, Vec3};
use fd_optim::conformer::kabsch_align;
use fd_optim::{minimize, BfgsOptions};
use fd_scoring::profiles::TypedSite;
use fd_scoring::sidechain::{
    JointLigandSite, JointSidechainChart, JointSidechainEvaluation, JointSidechainGroup,
    JointSidechainGroupsInput, JointSidechainInput, JointSidechainOracle, JointSidechainTerms,
    RotamerMode,
};
use fd_scoring::{ScoringProfileId, SearchBox, VinaPairScorer};

use crate::dock::{exec_err, usage_err};
use crate::ensemble_output::PairCandidate;
use crate::manifest::json_escape;

type CliResult<T> = Result<T, (u8, String)>;

/// Candidates refined per run, ranked by rigid direct energy.
const MAX_CANDIDATES: usize = 4;
/// Objective calls (energy + gradient) allowed per refined candidate.
const MAX_EVALUATIONS: usize = 256;
/// Thermal energy for the rotamer prior in kcal/mol (298 K scale).
const KT: f64 = 0.596;
/// Å. Candidate coordinates must be reproduced by the recovered pose.
const POSE_RECOVERY_TOLERANCE: f64 = 1e-4;
/// Å. Internal geometry and fixed receptor atoms must not move.
const GEOMETRY_TOLERANCE: f64 = 1e-6;
const ENERGY_SLACK: f64 = 1e-9;
/// Mobile single-chi residues the joint oracle can couple.
const MAX_GROUPS: usize = 2;
pub(crate) const ARTIFACT: &str = "joint-refinement.json";

/// One mobile single-chi residue. Site offsets index [`Setup::sites`].
struct Group {
    /// Exact residue eligibility and chi motion shared with SC-0.
    motion: SingleChiGroup,
    /// Heavy moving atoms that have an XS site (the oracle's mobile set).
    mobile: Vec<usize>,
    strain: Vec<(usize, usize)>,
    path: Vec<usize>,
    modes: Vec<RotamerMode>,
}

/// Everything the oracle borrows for one receptor member and ligand member.
/// `groups` follow chain/number/insertion order and fix the chi order everywhere.
struct Setup {
    groups: Vec<Group>,
    /// Prepared receptor coordinates the chi motion starts from.
    source: Vec<Vec3>,
    sites: Vec<TypedSite>,
    bonds: Vec<(usize, usize)>,
    kinematics: MolecularKinematics,
    ligand_sites: Vec<JointLigandSite>,
    intra: Vec<(usize, usize)>,
    search_box: SearchBox,
}

impl Setup {
    fn new(
        receptor: &EnsembleMember,
        ligand: &EnsembleMember,
        mobile_ids: &BTreeSet<String>,
        search_box: SearchBox,
    ) -> Result<Self, String> {
        let mol = &receptor.molecule;
        if mobile_ids.is_empty() {
            return Err("the receptor ensemble declares no mobile side-chain atoms".into());
        }
        let mut mobile_atoms = BTreeSet::new();
        for id in mobile_ids {
            mobile_atoms.insert(
                *receptor
                    .canonical_to_index
                    .get(id)
                    .ok_or_else(|| format!("mobile atom {id} is missing from the member map"))?,
            );
        }
        let motions = single_chi_groups(mol, &mobile_atoms)?;
        if motions.len() > MAX_GROUPS {
            return Err(format!(
                "joint refinement supports at most {MAX_GROUPS} mobile side chains, found {}",
                motions.len()
            ));
        }
        let all_sites = mol.to_scoring_sites();
        let mut offset = vec![None; mol.atoms.len()];
        let mut sites = Vec::with_capacity(all_sites.len());
        for (k, &(atom, xs)) in all_sites.iter().enumerate() {
            offset[atom] = Some(k);
            sites.push(TypedSite {
                atom_index: atom,
                site_type: xs.scorer_site_type(),
                position: mol.atoms[atom].raw.position_angstrom,
            });
        }
        let moved: BTreeSet<usize> = motions
            .iter()
            .flat_map(|m| m.moving_atoms().iter().copied())
            .collect();
        let mobile: Vec<usize> = sites
            .iter()
            .enumerate()
            .filter(|(_, s)| moved.contains(&s.atom_index))
            .map(|(k, _)| k)
            .collect();
        let bonds: Vec<(usize, usize)> = mol
            .bonds
            .iter()
            .filter_map(|b| Some((offset[b.atom_a]?, offset[b.atom_b]?)))
            .collect();
        // One call over the union keeps cross-residue partners out of every
        // group's strain list; the oracle scores those pairs itself.
        let strain = sidechain_strain_pairs(mol, &sites, &mobile).map_err(|e| e.to_string())?;
        let mut groups = Vec::with_capacity(motions.len());
        for motion in motions {
            let residue = motion.residue_name();
            let modes = rotamer_modes(residue)?;
            if modes.iter().any(|m| m.center_radians.len() != 1) {
                return Err(format!("{residue} rotamer table is not single-chi"));
            }
            let site = |atom: usize| {
                offset[atom].ok_or_else(|| format!("{residue} chi atom has no XS site"))
            };
            let path = motion
                .chi_atoms()
                .into_iter()
                .map(site)
                .collect::<Result<Vec<_>, _>>()?;
            let group_mobile: Vec<usize> = mobile
                .iter()
                .copied()
                .filter(|&k| motion.moving_atoms().contains(&sites[k].atom_index))
                .collect();
            if group_mobile.is_empty() {
                return Err(format!("{residue} has no mobile atom with an XS site"));
            }
            groups.push(Group {
                strain: strain
                    .iter()
                    .copied()
                    .filter(|(i, _)| group_mobile.contains(i))
                    .collect(),
                mobile: group_mobile,
                path,
                modes,
                motion,
            });
        }

        let profile = ScoringProfileId::Vina;
        let system = build_molecular_system_with_profile(
            mol,
            &ligand.molecule,
            search_box,
            VinaPairScorer::for_profile(profile),
            profile,
        )
        .map_err(|e| e.to_string())?;
        let ligand_sites = ligand
            .molecule
            .to_scoring_sites()
            .into_iter()
            .map(|(atom_index, xs)| JointLigandSite {
                atom_index,
                site_type: xs.scorer_site_type(),
            })
            .collect();
        Ok(Self {
            groups,
            source: mol.atoms.iter().map(|a| a.raw.position_angstrom).collect(),
            sites,
            bonds,
            kinematics: system.kinematics,
            ligand_sites,
            intra: system.intra_pairs,
            search_box,
        })
    }

    /// Build the oracle for one group, or for two with chi order `groups`,
    /// and run `f` on it. The group views must outlive the oracle.
    fn with_oracle<R>(
        &self,
        f: impl FnOnce(&JointSidechainOracle<'_>) -> Result<R, String>,
    ) -> Result<R, String> {
        let views: Vec<JointSidechainGroup<'_>> = self
            .groups
            .iter()
            .map(|g| JointSidechainGroup {
                mobile_atoms: &g.mobile,
                strain_pairs: &g.strain,
                chi_path: &g.path,
                modes: &g.modes,
            })
            .collect();
        let oracle = match self.groups.as_slice() {
            [g] => JointSidechainOracle::new(
                "vina",
                JointSidechainInput {
                    receptor: &self.sites,
                    mobile_atoms: &g.mobile,
                    strain_pairs: &g.strain,
                    receptor_bonds: &self.bonds,
                    chi_path: &g.path,
                    ligand_kinematics: &self.kinematics,
                    ligand_sites: &self.ligand_sites,
                    ligand_intra_pairs: &self.intra,
                    search_box: Some(self.search_box),
                },
                &g.modes,
                KT,
            ),
            _ => JointSidechainOracle::new_groups(
                "vina",
                JointSidechainGroupsInput {
                    receptor: &self.sites,
                    receptor_bonds: &self.bonds,
                    groups: &views,
                    ligand_kinematics: &self.kinematics,
                    ligand_sites: &self.ligand_sites,
                    ligand_intra_pairs: &self.intra,
                    search_box: Some(self.search_box),
                },
                KT,
            ),
        }
        .map_err(|e| e.to_string())?;
        f(&oracle)
    }
}

/// Fail before any output allocation when the request cannot be refined.
pub(crate) fn validate(receptors: &ReceptorEnsemble, ligands: &LigandEnsemble) -> CliResult<()> {
    let ligand = ligands
        .members
        .first()
        .ok_or_else(|| usage_err("--ensemble-joint-refine requires a ligand member"))?;
    for member in &receptors.members {
        if member.molecule.provenance.role != MoleculeRole::Receptor {
            return Err(usage_err(
                "--ensemble-joint-refine requires receptor members",
            ));
        }
        Setup::new(
            member,
            ligand,
            &receptors.mobile_atom_ids,
            receptors.search_box,
        )
        .and_then(|setup| setup.with_oracle(|_| Ok(())))
        .map_err(|e| {
            usage_err(format!(
                "--ensemble-joint-refine rejects receptor member {:?}: {e}",
                member.member_id
            ))
        })?;
    }
    Ok(())
}

fn dihedral(a: Vec3, p: Vec3, c: Vec3, d: Vec3) -> Result<f64, String> {
    let axis = (c - p).try_normalize(1e-9).map_err(|e| e.to_string())?;
    let radial = |v: Vec3| (v - axis * axis.dot(v)).try_normalize(1e-9);
    let left = radial(a - p).map_err(|e| e.to_string())?;
    let right = radial(d - c).map_err(|e| e.to_string())?;
    Ok(axis.dot(left.cross(right)).atan2(left.dot(right)))
}

fn quaternion(r: [[f64; 3]; 3]) -> Result<UnitQuaternion, String> {
    let trace = r[0][0] + r[1][1] + r[2][2];
    let (w, x, y, z) = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        (
            0.25 * s,
            (r[2][1] - r[1][2]) / s,
            (r[0][2] - r[2][0]) / s,
            (r[1][0] - r[0][1]) / s,
        )
    } else if r[0][0] >= r[1][1] && r[0][0] >= r[2][2] {
        let s = (1.0 + r[0][0] - r[1][1] - r[2][2]).sqrt() * 2.0;
        (
            (r[2][1] - r[1][2]) / s,
            0.25 * s,
            (r[0][1] + r[1][0]) / s,
            (r[0][2] + r[2][0]) / s,
        )
    } else if r[1][1] >= r[2][2] {
        let s = (1.0 + r[1][1] - r[0][0] - r[2][2]).sqrt() * 2.0;
        (
            (r[0][2] - r[2][0]) / s,
            (r[0][1] + r[1][0]) / s,
            0.25 * s,
            (r[1][2] + r[2][1]) / s,
        )
    } else {
        let s = (1.0 + r[2][2] - r[0][0] - r[1][1]).sqrt() * 2.0;
        (
            (r[1][0] - r[0][1]) / s,
            (r[0][2] + r[2][0]) / s,
            (r[1][2] + r[2][1]) / s,
            0.25 * s,
        )
    };
    UnitQuaternion::new_normalized(w, x, y, z).map_err(|e| e.to_string())
}

/// Recover the ligand pose that reproduces `target` from the member's torsion
/// tree. Fails closed unless the pose reproduces every atom.
fn recover_pose(
    kin: &MolecularKinematics,
    ligand: &EnsembleMember,
    target: &[Vec3],
) -> Result<Pose, String> {
    let reference = kin.reference_coords();
    if target.len() != reference.len() || !target.iter().all(|p| p.is_finite()) {
        return Err("candidate coordinates do not match the ligand atom count".into());
    }
    let mut neighbors = vec![Vec::new(); reference.len()];
    for b in &ligand.molecule.bonds {
        neighbors[b.atom_a].push(b.atom_b);
        neighbors[b.atom_b].push(b.atom_a);
    }
    let mut torsions = Vec::with_capacity(kin.joints().len());
    for joint in kin.joints() {
        let (p, c) = (joint.parent_atom, joint.child_atom);
        let a = neighbors[p].iter().copied().find(|&n| n != c);
        let d = neighbors[c]
            .iter()
            .copied()
            .find(|n| *n != p && joint.moving_atoms.contains(n));
        torsions.push(match (a, d) {
            (Some(a), Some(d)) => fd_core::wrap_angle_pi(
                dihedral(target[a], target[p], target[c], target[d])?
                    - dihedral(reference[a], reference[p], reference[c], reference[d])?,
            )
            .map_err(|e| e.to_string())?,
            // Rotation about an axis with one side empty is absorbed by SE(3).
            _ => 0.0,
        });
    }
    let mut pose = Pose {
        translation: Vec3::ZERO,
        orientation: UnitQuaternion::IDENTITY,
        torsions,
    };
    let mut internal = vec![Vec3::ZERO; reference.len()];
    kin.apply_pose(&pose, &mut internal)
        .map_err(|e| e.to_string())?;
    let alignment = kabsch_align(target, &internal).map_err(|e| e.to_string())?;
    let centroid = |v: &[Vec3]| v.iter().fold(Vec3::ZERO, |s, p| s + *p) * (1.0 / v.len() as f64);
    let (ca, cb) = (centroid(target), centroid(&internal));
    let r = alignment.rotation;
    let rotate = |v: Vec3| {
        Vec3::new(
            r[0][0] * v.x + r[0][1] * v.y + r[0][2] * v.z,
            r[1][0] * v.x + r[1][1] * v.y + r[1][2] * v.z,
            r[2][0] * v.x + r[2][1] * v.y + r[2][2] * v.z,
        )
    };
    let pivot = kin.pivot_ref();
    pose.orientation = quaternion(r)?;
    pose.translation = rotate(pivot - cb) + ca - pivot;
    let mut rebuilt = vec![Vec3::ZERO; reference.len()];
    kin.apply_pose(&pose, &mut rebuilt)
        .map_err(|e| e.to_string())?;
    let worst = rebuilt
        .iter()
        .zip(target)
        .map(|(a, b)| (*a - *b).norm())
        .fold(0.0, f64::max);
    if worst.is_nan() || worst > POSE_RECOVERY_TOLERANCE {
        return Err(format!(
            "recovered pose misses candidate coordinates by {worst:.3e} Å"
        ));
    }
    Ok(pose)
}

fn number(value: f64) -> String {
    if value.is_finite() {
        format!("{value:?}")
    } else {
        "null".into()
    }
}

fn terms_json(t: &JointSidechainTerms) -> String {
    format!(
        r#"{{"ligand_fixed_inter":{},"ligand_mobile_inter":{},"ligand_intra":{},"ligand_box_penalty":{},"sidechain_strain":{},"sidechain_rotamer_prior":{},"total":{}}}"#,
        number(t.ligand_fixed_inter),
        number(t.ligand_mobile_inter),
        number(t.ligand_intra),
        number(t.ligand_box_penalty),
        number(t.sidechain_strain),
        number(t.sidechain_rotamer_prior),
        number(t.total),
    )
}

fn coords_json(points: impl Iterator<Item = Vec3>) -> String {
    let rows: Vec<_> = points
        .map(|p| format!("[{},{},{}]", number(p.x), number(p.y), number(p.z)))
        .collect();
    format!("[{}]", rows.join(","))
}

/// Ligand bond lengths and 1-3 distances, and the handedness of every atom
/// with three or more neighbors, must match the pre-refinement geometry.
fn check_ligand(
    ligand: &EnsembleMember,
    before: &[Vec3],
    after: &[Vec3],
) -> Result<(), &'static str> {
    if !after.iter().all(|p| p.is_finite()) {
        return Err("non-finite ligand coordinates");
    }
    let mut neighbors = vec![Vec::new(); before.len()];
    for b in &ligand.molecule.bonds {
        neighbors[b.atom_a].push(b.atom_b);
        neighbors[b.atom_b].push(b.atom_a);
    }
    let moved = |i: usize, j: usize| {
        ((before[i] - before[j]).norm() - (after[i] - after[j]).norm()).abs() > GEOMETRY_TOLERANCE
    };
    let volume = |x: &[Vec3], c: usize, n: &[usize]| {
        (x[n[0]] - x[c]).dot((x[n[1]] - x[c]).cross(x[n[2]] - x[c]))
    };
    for (c, n) in neighbors.iter().enumerate() {
        if n.iter().any(|&i| moved(c, i)) {
            return Err("ligand bond length changed");
        }
        for (k, &i) in n.iter().enumerate() {
            if n[k + 1..].iter().any(|&j| moved(i, j)) {
                return Err("ligand bond angle changed");
            }
        }
        if n.len() >= 3 {
            let (v0, v1) = (volume(before, c, n), volume(after, c, n));
            if v0 * v1 < 0.0 && v0.abs().max(v1.abs()) > 1e-3 {
                return Err("ligand stereocenter parity changed");
            }
        }
    }
    Ok(())
}

/// Full receptor coordinates from exactly the decoded chis, moved by the
/// shared SC-0 rotation. Heavy coordinates must match the oracle's, every fixed
/// atom and covalent distance must be preserved, and the metal and bond/angle
/// checks must pass before the result is accepted.
fn receptor_after(
    setup: &Setup,
    mol: &PreparedMolecule,
    evaluation: &JointSidechainEvaluation,
    chis: &[f64],
) -> Result<Vec<Vec3>, String> {
    if chis.len() != setup.groups.len() {
        return Err(format!(
            "expected {} chi angles but decoded {}",
            setup.groups.len(),
            chis.len()
        ));
    }
    if chis.iter().any(|chi| {
        !chi.is_finite() || !(-std::f64::consts::PI..=std::f64::consts::PI).contains(chi)
    }) {
        return Err("chi outside the periodic interval".into());
    }
    let mut after = setup.source.clone();
    for (group, &chi) in setup.groups.iter().zip(chis) {
        group.motion.rotate(&mut after, chi)?;
    }
    let scored = &evaluation.receptor_coords;
    if scored.len() != setup.sites.len() || !scored.iter().all(|p| p.is_finite()) {
        return Err("invalid receptor coordinates".into());
    }
    let moved: BTreeSet<usize> = setup
        .groups
        .iter()
        .flat_map(|g| g.motion.moving_atoms().iter().copied())
        .collect();
    for (site, &now) in setup.sites.iter().zip(scored) {
        // A fixed scored site must equal its input exactly; only a moving
        // site may differ from the rebuilt coordinate by roundoff.
        if !moved.contains(&site.atom_index) {
            if (site.position - now).norm() > 0.0 {
                return Err("fixed receptor atom moved".into());
            }
        } else if (after[site.atom_index] - now).norm() > GEOMETRY_TOLERANCE {
            return Err("scored receptor coordinates differ from the chi rotation".into());
        }
    }
    if (0..after.len()).any(|i| !moved.contains(&i) && after[i] != setup.source[i]) {
        return Err("fixed receptor atom moved".into());
    }
    let mut neighbors = vec![Vec::new(); after.len()];
    for b in &mol.bonds {
        neighbors[b.atom_a].push(b.atom_b);
        neighbors[b.atom_b].push(b.atom_a);
    }
    let changed = |i: usize, j: usize| {
        ((setup.source[i] - setup.source[j]).norm() - (after[i] - after[j]).norm()).abs()
            > GEOMETRY_TOLERANCE
    };
    for (c, n) in neighbors.iter().enumerate() {
        if n.iter().any(|&i| changed(c, i)) {
            return Err("receptor bond length changed".into());
        }
        for (k, &i) in n.iter().enumerate() {
            if n[k + 1..].iter().any(|&j| changed(i, j)) {
                return Err("receptor bond angle changed".into());
            }
        }
    }
    for group in &setup.groups {
        group.motion.verify(mol, &after)?;
    }
    Ok(after)
}

struct Outcome {
    json: String,
    refined: bool,
    work: Work,
}

/// Objective work attempted for one candidate. Counted before each call, so
/// failed evaluations and rejected candidates keep the work they spent.
#[derive(Clone, Copy, Default)]
struct Work {
    optimizer: usize,
    oracle: usize,
}

struct Counted<'a, O> {
    inner: &'a O,
    calls: &'a Cell<usize>,
}

impl<O: Objective> Objective for Counted<'_, O> {
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    fn evaluate(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64, EvalError> {
        self.calls.set(self.calls.get() + 1);
        self.inner.evaluate(point, gradient)
    }
}

fn refine_one(
    setup: &Setup,
    receptor: &EnsembleMember,
    oracle: &JointSidechainOracle<'_>,
    ligand: &EnsembleMember,
    candidate: &PairCandidate,
    work: &mut Work,
) -> Result<String, String> {
    let target = &candidate.original.coords;
    let pose = recover_pose(&setup.kinematics, ligand, target)?;
    let chis = oracle.reference_chis().to_vec();
    work.oracle += 1;
    let pre = oracle.evaluate(&pose, &chis).map_err(|e| e.to_string())?;
    let chart =
        JointSidechainChart::new(oracle, pose.clone(), chis.clone()).map_err(|e| e.to_string())?;
    let x0 = vec![0.0; chart.dimension()];
    let options = BfgsOptions {
        max_evaluations: MAX_EVALUATIONS,
        max_iterations: MAX_EVALUATIONS,
        ..Default::default()
    };
    let calls = Cell::new(0);
    let counted = Counted {
        inner: &chart,
        calls: &calls,
    };
    let result = minimize(&counted, &x0, &options);
    work.optimizer = calls.get();
    let result = result.map_err(|e| e.to_string())?;
    let (pose_after, chis_after) = chart.decode(&result.point).map_err(|e| e.to_string())?;
    work.oracle += 1;
    let post = oracle
        .evaluate(&pose_after, &chis_after)
        .map_err(|e| e.to_string())?;
    check_ligand(ligand, &pre.ligand_coords, &post.ligand_coords)?;
    let receptor_xyz = receptor_after(setup, &receptor.molecule, &post, &chis_after)?;
    let (pre_e, post_e) = (&pre.energy, &post.energy);
    if post_e.total > pre_e.total + ENERGY_SLACK {
        return Err(format!(
            "joint objective rose from {} to {}",
            number(pre_e.total),
            number(post_e.total)
        ));
    }
    if post_e.ligand_box_penalty > pre_e.ligand_box_penalty + ENERGY_SLACK {
        return Err("refinement increased the search-box penalty".into());
    }
    let rigid = candidate.direct.intermolecular + candidate.direct.intramolecular;
    // `sidechain_groups` lists every group in chi order.
    let group_json = |k: usize| {
        let moving = setup.groups[k].motion.moving_atoms();
        let indices: Vec<_> = moving.iter().map(usize::to_string).collect();
        let coords = coords_json(moving.iter().map(|&i| receptor_xyz[i]));
        (indices.join(","), coords)
    };
    // Legacy fields keep the XS-only projection of the first group; the
    // grouped arrays carry every moving atom, including hydrogens.
    let xs_atoms: Vec<usize> = setup.groups[0]
        .mobile
        .iter()
        .map(|&k| setup.sites[k].atom_index)
        .collect();
    let first_indices = xs_atoms
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let first_coords = coords_json(xs_atoms.iter().map(|&i| receptor_xyz[i]));
    let groups_json: Vec<_> = (0..setup.groups.len())
        .map(|k| {
            let (indices, _) = group_json(k);
            format!(
                r#"{{"residue_label":{},"residue":{},"chi_before_radians":{},"chi_after_radians":{},"mobile_prepared_atom_indices":[{}]}}"#,
                json_escape(setup.groups[k].motion.label()),
                json_escape(setup.groups[k].motion.residue_name()),
                number(chis[k]),
                number(chis_after[k]),
                indices
            )
        })
        .collect();
    // Parallel to `sidechain_groups`; kept flat to stay within the report
    // parser's nesting limit.
    let group_coords: Vec<_> = (0..setup.groups.len()).map(|k| group_json(k).1).collect();
    let json = format!(
        concat!(
            r#""residue":{},"chi_before_radians":{},"chi_after_radians":{},"#,
            r#""pre":{},"post":{},"#,
            r#""rigid_direct_energy":{},"pre_pairwise_minus_rigid_direct":{},"#,
            r#""termination":"{:?}","optimizer_evaluations":{},"oracle_evaluations":{},"optimizer_iterations":{},"#,
            r#""mobile_prepared_atom_indices":[{}],"mobile_coords_angstrom":{},"#,
            r#""sidechain_groups":[{}],"sidechain_group_coords_angstrom":[{}],"#,
            r#""ligand_coords_angstrom":{}"#
        ),
        json_escape(setup.groups[0].motion.residue_name()),
        number(chis[0]),
        number(chis_after[0]),
        terms_json(pre_e),
        terms_json(post_e),
        number(rigid),
        number(pre_e.ligand_fixed_inter + pre_e.ligand_mobile_inter + pre_e.ligand_intra - rigid),
        result.termination,
        work.optimizer,
        work.oracle,
        result.iterations,
        first_indices,
        first_coords,
        groups_json.join(","),
        group_coords.join(","),
        coords_json(post.ligand_coords.iter().copied()),
    );
    Ok(json)
}

/// Refine the best rigid candidates and return the report artifact bytes.
pub(crate) fn run(
    receptors: &ReceptorEnsemble,
    ligands: &LigandEnsemble,
    candidates: &[PairCandidate],
    limit: usize,
) -> CliResult<String> {
    let rank = |c: &PairCandidate| c.direct.intermolecular + c.direct.intramolecular;
    let mut order: Vec<usize> = (0..candidates.len())
        .filter(|&i| candidates[i].original.feasible)
        .collect();
    order.sort_by(|&a, &b| {
        rank(&candidates[a]).total_cmp(&rank(&candidates[b])).then(
            candidates[a]
                .start_ordinal
                .cmp(&candidates[b].start_ordinal),
        )
    });
    order.truncate(limit.min(MAX_CANDIDATES));
    let mut rows = Vec::new();
    let mut group_counts = BTreeSet::new();
    for &index in &order {
        let candidate = &candidates[index];
        let receptor = &receptors.members[candidate.receptor_index];
        let ligand = &ligands.members[candidate.ligand_index];
        let mut work = Work::default();
        let outcome = Setup::new(
            receptor,
            ligand,
            &receptors.mobile_atom_ids,
            receptors.search_box,
        )
        .and_then(|setup| {
            group_counts.insert(setup.groups.len());
            setup.with_oracle(|oracle| {
                refine_one(&setup, receptor, oracle, ligand, candidate, &mut work)
            })
        });
        let head = format!(
            r#"{{"start_ordinal":{},"receptor_member_id":{},"ligand_member_id":{},"#,
            candidate.start_ordinal,
            json_escape(&receptor.member_id),
            json_escape(&ligand.member_id)
        );
        rows.push(finish_row(&head, outcome, work));
    }
    render_report(&rows, &group_counts)
}

/// Row for one candidate; a rejection keeps the work it actually spent.
fn finish_row(head: &str, outcome: Result<String, String>, work: Work) -> Outcome {
    match outcome {
        Ok(body) => Outcome {
            json: format!(r#"{head}"status":"refined",{body}}}"#),
            refined: true,
            work,
        },
        Err(reason) => Outcome {
            json: format!(
                r#"{head}"status":"rejected","reason":{},"optimizer_evaluations":{},"oracle_evaluations":{},"fallback":"rigid-result-retained"}}"#,
                json_escape(&reason),
                work.optimizer,
                work.oracle
            ),
            refined: false,
            work,
        },
    }
}

/// Report totals are the sums over every candidate row, rejected included.
fn render_report(rows: &[Outcome], groups: &BTreeSet<usize>) -> CliResult<String> {
    let spent: usize = rows.iter().map(|o| o.work.optimizer).sum();
    let oracle_spent: usize = rows.iter().map(|o| o.work.oracle).sum();
    let refined = rows.iter().filter(|o| o.refined).count();
    // The label follows the groups actually set up, never a default.
    let scope = match groups.iter().copied().collect::<Vec<_>>().as_slice() {
        [] => "ligand SE(3)+torsions with receptor side-chain motion; no side-chain group was set up (no feasible rigid candidate or every setup was rejected); the rigid ensemble output is unchanged",
        [1] => "ligand SE(3)+torsions and one single-chi receptor side chain; mobile-mobile pair energy is constant for one chi and omitted; the rigid ensemble output is unchanged",
        [2] => "ligand SE(3)+torsions and two independent single-chi receptor side chains; same-side-chain mobile-mobile pair energy is constant and omitted, cross-side-chain pairs outside three bonds are scored as strain; the rigid ensemble output is unchanged",
        _ => "ligand SE(3)+torsions and one or two single-chi receptor side chains, varying by receptor member; the rigid ensemble output is unchanged",
    };
    let mut text = String::new();
    write!(
        text,
        concat!(
            r#"{{"schema":"fd-ensemble-joint-refinement-v1","backend":"cpu","precision":"fp64","#,
            r#""scoring_profile":"vina","optimizer":"opt00-bfgs-armijo","kt_kcal_per_mol":{},"#,
            r#""scope":{},"#,
            r#""max_candidates":{},"max_evaluations_per_candidate":{},"#,
            r#""candidates_considered":{},"refined":{},"rejected":{},"optimizer_evaluations":{},"oracle_evaluations":{},"#,
            r#""candidates":[{}]}}"#,
            "\n"
        ),
        number(KT),
        json_escape(scope),
        MAX_CANDIDATES,
        MAX_EVALUATIONS,
        rows.len(),
        refined,
        rows.len() - refined,
        spent,
        oracle_spent,
        rows.iter().map(|o| o.json.as_str()).collect::<Vec<_>>().join(",")
    )
    .map_err(exec_err)?;
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fails on the first call: the initial BFGS evaluation propagates (line-search trials are absorbed).
    struct FailsFirst<'a>(&'a Cell<usize>);

    impl Objective for FailsFirst<'_> {
        fn dimension(&self) -> usize {
            1
        }

        fn evaluate(&self, p: &[f64], g: &mut [f64]) -> Result<f64, EvalError> {
            if self.0.get() == 1 {
                return Err(EvalError::NonFinite("test objective"));
            }
            g[0] = 2.0 * (p[0] - 3.0);
            Ok((p[0] - 3.0).powi(2))
        }
    }

    fn mini_setup() -> (Setup, EnsembleMember) {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let member = |name: &str| {
            let manifest = root.join(format!("{name}.fdmol"));
            let molecule = fd_chem::load_prepared_molecule(&manifest).unwrap();
            EnsembleMember {
                member_id: name.to_owned(),
                pdbqt_sha256: molecule.provenance.input_sha256.clone(),
                molecule,
                canonical_to_index: Default::default(),
                manifest_sha256: String::new(),
                manifest_bytes: Vec::new(),
                pdbqt_bytes: Vec::new(),
                generator: "fixture".to_owned(),
            }
        };
        let mut receptor = member("mini_receptor");
        let mobile: BTreeSet<String> = ["og", "hg"].map(str::to_owned).into();
        for (id, serial) in [("og", 107), ("hg", 108)] {
            let index = receptor.molecule.serial_to_index[&serial];
            receptor.canonical_to_index.insert(id.to_owned(), index);
        }
        let ligand = member("rigid_ligand");
        let search_box =
            SearchBox::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(24.0, 24.0, 24.0)).unwrap();
        let setup = Setup::new(&receptor, &ligand, &mobile, search_box).unwrap();
        (setup, receptor)
    }

    #[test]
    fn receptor_after_is_exact_for_fixed_sites_and_tolerant_for_moving_ones() {
        let (setup, receptor) = mini_setup();
        let moved: BTreeSet<usize> = setup
            .groups
            .iter()
            .flat_map(|g| g.motion.moving_atoms().iter().copied())
            .collect();
        let chis: Vec<f64> = setup
            .groups
            .iter()
            .map(|g| {
                let chi = g.motion.chi(&setup.source).unwrap();
                if chi > 0.0 {
                    chi - 0.5
                } else {
                    chi + 0.5
                }
            })
            .collect();
        let mut rebuilt = setup.source.clone();
        for (group, &chi) in setup.groups.iter().zip(&chis) {
            group.motion.rotate(&mut rebuilt, chi).unwrap();
        }
        let evaluation = |scored: Vec<Vec3>| JointSidechainEvaluation {
            energy: Default::default(),
            d_energy_d_ligand_pose: Vec::new(),
            d_energy_d_chi: Vec::new(),
            ligand_coords: Vec::new(),
            receptor_coords: scored,
        };
        let scored: Vec<Vec3> = setup.sites.iter().map(|s| rebuilt[s.atom_index]).collect();
        let call = |scored: Vec<Vec3>| {
            receptor_after(&setup, &receptor.molecule, &evaluation(scored), &chis)
        };
        call(scored.clone()).unwrap();

        let nudge = Vec3::new(5e-7, 0.0, 0.0);
        assert!(nudge.norm() < GEOMETRY_TOLERANCE);
        let fixed = setup
            .sites
            .iter()
            .position(|s| !moved.contains(&s.atom_index))
            .unwrap();
        let mut bad = scored.clone();
        bad[fixed] = bad[fixed] + nudge;
        assert_eq!(call(bad).unwrap_err(), "fixed receptor atom moved");

        let moving = setup
            .sites
            .iter()
            .position(|s| moved.contains(&s.atom_index))
            .unwrap();
        let mut near = scored;
        near[moving] = near[moving] + nudge;
        call(near).unwrap();

        let wrong_count = receptor_after(&setup, &receptor.molecule, &evaluation(Vec::new()), &[]);
        assert!(wrong_count.unwrap_err().contains("chi angles"));
        let out_of_range = receptor_after(
            &setup,
            &receptor.molecule,
            &evaluation(Vec::new()),
            &vec![f64::NAN; setup.groups.len()],
        );
        assert_eq!(
            out_of_range.unwrap_err(),
            "chi outside the periodic interval"
        );
    }

    #[test]
    fn rejected_rows_and_totals_keep_attempted_work() {
        // Real counted Objective error: the first invocation fails.
        let calls = Cell::new(0);
        let stub = FailsFirst(&calls);
        let counted = Counted {
            inner: &stub,
            calls: &calls,
        };
        let err = minimize(&counted, &[0.0], &BfgsOptions::default()).unwrap_err();
        let attempted = Work {
            optimizer: calls.get(),
            oracle: 1,
        };
        assert_eq!((attempted.optimizer, attempted.oracle), (1, 1));
        let spent = finish_row("{\"k\":1,", Err(err.to_string()), attempted);
        let setup_failure = finish_row("{\"k\":2,", Err("setup".into()), Work::default());
        let done = Work {
            optimizer: 7,
            oracle: 2,
        };
        let refined = finish_row("{\"k\":3,", Ok("\"x\":0".into()), done);
        assert!(spent
            .json
            .contains(r#""optimizer_evaluations":1,"oracle_evaluations":1,"#));
        assert!(setup_failure
            .json
            .contains(r#""optimizer_evaluations":0,"oracle_evaluations":0,"#));
        let report = render_report(&[spent, setup_failure, refined], &BTreeSet::from([1])).unwrap();
        assert!(report.contains(r#""candidates_considered":3,"refined":1,"rejected":2,"optimizer_evaluations":8,"oracle_evaluations":3,"#));
        assert!(report.contains(&format!(
            r#""max_evaluations_per_candidate":{MAX_EVALUATIONS},"#
        )));
    }
}
