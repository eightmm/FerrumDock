//! Bridge validated prepared chemistry to the CPU AutoDock 4.2 pose evaluators
//! of [`fd_scoring::ad4_pose`] (WS22 A01).
//!
//! Every prepared atom (hydrogens included, in prepared order) becomes an AD4
//! site with its declared AD4 type and partial charge; an unknown type or a
//! non-finite charge or coordinate is an error, never a zero substitution.
//! Ligand intramolecular pairs are the variable-distance pairs left after
//! [`PreparedMolecule::is_excluded_intra_pair`]: 1-2, 1-3 and 1-4 pairs, pairs
//! in one rigid fragment and fixed-distance pairs are excluded. (AutoDock 4 has
//! an `include_1_4_interactions` option that is off by default; this port has no
//! 1-4 switch, and that default has not been checked against upstream.)
use crate::{sha256_hex, MoleculeRole, PreparedMolecule};
use fd_core::EvalError;
use fd_scoring::ad4::{Ad4AtomType, Ad4Profile, Ad4Site};
use fd_scoring::ad4_pose::{Ad4DirectPoseEvaluator, Ad4GridPoseEvaluator, Ad4LigandModel};
use fd_scoring::{Ad4ReceptorGrid, SearchBox};

/// SHA-256 over the whole prepared molecule (its derived `Debug` rendering):
/// provenance, atoms with types, charges and coordinates, the graph, torsion
/// branches and exclusions. For equality within a build, not a file format.
fn identity(molecule: &PreparedMolecule) -> String {
    sha256_hex(format!("ad4-molecule-identity-v1\n{molecule:#?}").as_bytes())
}

// Historical charge markers remain part of the prepared-input contract.
pub(crate) const CHARGE_DOMAIN_PREFIX: &str = "REMARK FerrumDock charge-domain";
/// Explicit Vina-only charge domain for bonded metal cofactors (for example
/// B12 Co in 7XRL) whose partial charges are unassigned placeholders. Never
/// permitted in AD4.
pub(crate) const COFACTOR_UNASSIGNED_DOMAIN: &str = "cofactor-unassigned-v1";
const COFACTOR_UNASSIGNED_OPTION: &str = "charge-domain=cofactor-unassigned-v1";
/// Explicit Vina-only charge domain for receptor selenium (`Se`, e.g. MSE),
/// matching AutoDock Vina 1.2.7 `S_P` typing without element aliasing. Never
/// permitted in AD4.
pub(crate) const VINA_SE_DOMAIN: &str = "vina-se-v1";
const VINA_SE_OPTION: &str = "charge-domain=vina-se-v1";
/// Explicit opt-in experimental Vina-only charge domain for bonded receptor
/// `Mo` cofactors using the spherical `Met_D` approximation. `Mo` is NOT in
/// AutoDock Vina 1.2.7 upstream and carries no Mo coordination or
/// electrostatics model. Never permitted in AD4.
pub(crate) const EXPERIMENTAL_MO_METD_DOMAIN: &str = "experimental-mo-metd-v1";
const EXPERIMENTAL_MO_METD_OPTION: &str = "charge-domain=experimental-mo-metd-v1";
const GASTEIGER_DOMAIN: &str = "rdkit-gasteiger12-v1";
const APPROXIMATE_DOMAIN: &str = "approximate-sigma-v1";
const APPROXIMATE_AD4_ERROR: &str =
    "AD4 scoring does not support approximate-sigma-v1 ligand charges";
const PREPARATION_TOOL: &str = "ferrumdock-native";
/// Polymer Gasteiger-Marsili charges plus explicit source formal charges on
/// bond-free fixed ions. Not an AD4 charge model.
const FIXED_ION_CHARGE_DOMAIN: &str = "native-gasteiger12-fixed-formal-ion-v1";
const FIXED_ION_OPTION_TOKEN: &str = "fixed-ions=zn-pdb-hetatm-v1";
const FIXED_DIVALENT_ION_OPTION_TOKEN: &str = "fixed-ions=divalent-pdb-hetatm-v1";

/// Polymer Gasteiger-Marsili charges plus an approximate, symmetry-seeded
/// Gasteiger charge set on retained sulfate dianions. Not an AD4 charge model.
const SULFATE_CHARGE_DOMAIN: &str = "native-gasteiger12-sulfate-approx-v1";
const SULFATE_OPTION_TOKEN: &str = "retain-sulfate=so4-ccd-v1";

const DMS_CHARGE_DOMAIN: &str = "native-gasteiger12-dms-approx-v1";
const DMS_OPTION_TOKEN: &str = "retain-dms=dms-ccd-v1";
const PEG_OPTION_TOKEN: &str = "retain-peg=peg-ccd-v1";
const MODELED_GOL_OH_OPTION_TOKEN: &str = "solvent-hydrogens=observed-with-modeled-gol-oh-v1";

fn has_full_domain_provenance(
    remarks: &[String],
    preparation_options: &str,
    domain: &str,
    option_token: &str,
) -> bool {
    let remark = format!("{CHARGE_DOMAIN_PREFIX} {domain}");
    remarks.iter().any(|line| line == &remark)
        && preparation_options
            .split_whitespace()
            .any(|token| token == option_token)
}

/// True only when both the PDBQT remark and fdmol `preparation_options` carry
/// the explicit `cofactor-unassigned-v1` provenance marker.
pub(crate) fn has_full_cofactor_unassigned_provenance(
    remarks: &[String],
    preparation_options: &str,
) -> bool {
    has_full_domain_provenance(
        remarks,
        preparation_options,
        COFACTOR_UNASSIGNED_DOMAIN,
        COFACTOR_UNASSIGNED_OPTION,
    )
}

/// True only when both the PDBQT remark and fdmol `preparation_options` carry
/// the explicit `vina-se-v1` provenance marker.
pub(crate) fn has_full_vina_se_provenance(remarks: &[String], preparation_options: &str) -> bool {
    has_full_domain_provenance(remarks, preparation_options, VINA_SE_DOMAIN, VINA_SE_OPTION)
}

/// True only when both the PDBQT remark and fdmol `preparation_options` carry
/// the explicit `experimental-mo-metd-v1` provenance marker.
pub(crate) fn has_full_experimental_mo_provenance(
    remarks: &[String],
    preparation_options: &str,
) -> bool {
    has_full_domain_provenance(
        remarks,
        preparation_options,
        EXPERIMENTAL_MO_METD_DOMAIN,
        EXPERIMENTAL_MO_METD_OPTION,
    )
}

/// Require a validated charge domain for native ligand and receptor artifacts
/// used by AD4. Native charge-domain protection relies on explicitly sourced
/// native metadata (`REMARK FerrumDock charge-domain ...` or
/// `preparation_tool == "ferrumdock-native"` provenance); unannotated external
/// preparations retain their existing type and charge validation.
pub fn validate_prepared_charge_domain(molecule: &PreparedMolecule) -> Result<(), EvalError> {
    if molecule.provenance.role == MoleculeRole::Receptor {
        // A marker alone still excludes the artifact if the producer was relabelled.
        let marked = |domain: &str| {
            molecule
                .remarks
                .contains(&format!("{CHARGE_DOMAIN_PREFIX} {domain}"))
        };
        let option = |name: &str| {
            molecule.provenance.preparation_tool == PREPARATION_TOOL
                && molecule
                    .provenance
                    .preparation_options
                    .split_whitespace()
                    .any(|token| token == name)
        };
        if marked("sf4-unassigned-v1")
            || molecule
                .provenance
                .preparation_options
                .split_whitespace()
                .any(|token| token == "charge-domain=sf4-unassigned-v1")
        {
            return Err(EvalError::InvalidInput(
                "AD4 cannot use unassigned SF4 charges (sf4-unassigned-v1)",
            ));
        }
        if marked(COFACTOR_UNASSIGNED_DOMAIN)
            || molecule
                .provenance
                .preparation_options
                .split_whitespace()
                .any(|token| token == COFACTOR_UNASSIGNED_OPTION)
        {
            return Err(EvalError::InvalidInput(
                "AD4 cannot use unassigned cofactor charges (cofactor-unassigned-v1)",
            ));
        }
        if marked(VINA_SE_DOMAIN)
            || molecule
                .provenance
                .preparation_options
                .split_whitespace()
                .any(|token| token == VINA_SE_OPTION)
        {
            return Err(EvalError::InvalidInput(
                "AD4 cannot use Vina-only selenium charges (vina-se-v1)",
            ));
        }
        if marked(EXPERIMENTAL_MO_METD_DOMAIN)
            || molecule
                .provenance
                .preparation_options
                .split_whitespace()
                .any(|token| token == EXPERIMENTAL_MO_METD_OPTION)
        {
            return Err(EvalError::InvalidInput(
                "AD4 cannot use experimental Vina-only Mo Met_D approximation (experimental-mo-metd-v1)",
            ));
        }
        if marked(FIXED_ION_CHARGE_DOMAIN)
            || option(FIXED_ION_OPTION_TOKEN)
            || option(FIXED_DIVALENT_ION_OPTION_TOKEN)
        {
            return Err(EvalError::InvalidInput(
                "AD4 scoring does not support native fixed-ion receptors (explicit formal-charge ions)",
            ));
        }
        if marked(SULFATE_CHARGE_DOMAIN) || option(SULFATE_OPTION_TOKEN) {
            return Err(EvalError::InvalidInput(
                "AD4 scoring does not support native fixed-sulfate receptors (approximate sulfate charge domain)",
            ));
        }
        if marked(DMS_CHARGE_DOMAIN) || option(DMS_OPTION_TOKEN) {
            return Err(EvalError::InvalidInput(
                "AD4 scoring does not support native fixed-DMS receptors (approximate DMS charge domain)",
            ));
        }
        if option(PEG_OPTION_TOKEN) {
            return Err(EvalError::InvalidInput(
                "AD4 scoring does not support native fixed-PEG receptors (generic Gasteiger charges, unqualified for AD4)",
            ));
        }
        if option(MODELED_GOL_OH_OPTION_TOKEN) {
            return Err(EvalError::InvalidInput(
                "AD4 scoring does not support native receptors with a modelled GOL hydroxyl hydrogen",
            ));
        }
        return Ok(());
    }
    if molecule.provenance.role != MoleculeRole::Ligand {
        return Ok(());
    }
    let mut markers = molecule
        .remarks
        .iter()
        .filter_map(|line| line.strip_prefix(CHARGE_DOMAIN_PREFIX));
    let domain = markers.next();
    if markers.next().is_some() {
        return Err(EvalError::InvalidInput(
            "duplicate native ligand charge-domain marker",
        ));
    }
    match domain {
        Some(value) if value.strip_prefix(' ') == Some(GASTEIGER_DOMAIN) => Ok(()),
        Some(value) if value.strip_prefix(' ') == Some(APPROXIMATE_DOMAIN) => {
            Err(EvalError::InvalidInput(APPROXIMATE_AD4_ERROR))
        }
        Some(_) => Err(EvalError::InvalidInput(
            "invalid native ligand charge-domain marker",
        )),
        None if molecule.provenance.schema_version == crate::manifest::SCHEMA_VERSION
            && molecule.provenance.preparation_tool == PREPARATION_TOOL =>
        {
            Err(EvalError::InvalidInput(
                "missing native ligand charge-domain marker; re-prepare the ligand",
            ))
        }
        None => Ok(()),
    }
}

fn sites(molecule: &PreparedMolecule) -> Result<Vec<Ad4Site>, EvalError> {
    validate_prepared_charge_domain(molecule)?;
    if molecule.atoms.is_empty() {
        return Err(EvalError::InvalidInput("AD4 molecule has no atoms"));
    }
    molecule
        .atoms
        .iter()
        .map(|atom| {
            let atom_type = atom.raw.raw_ad_type.parse::<Ad4AtomType>()?;
            if !atom.raw.partial_charge.is_finite() {
                return Err(EvalError::NonFinite("AD4 partial charge"));
            }
            if !atom.raw.position_angstrom.is_finite() {
                return Err(EvalError::NonFinite("AD4 atom coordinates"));
            }
            Ok(Ad4Site {
                position: atom.raw.position_angstrom,
                atom_type,
                charge: atom.raw.partial_charge,
            })
        })
        .collect()
}

fn derived_identity(
    receptor_sites: &[Ad4Site],
    ligand_sites: &[Ad4Site],
    intra_pairs: &[(usize, usize)],
    torsion_count: usize,
) -> String {
    let mut text = format!(
        "ad4-derived-v1\nrec {} lig {} intra {} tors {}\n",
        receptor_sites.len(),
        ligand_sites.len(),
        intra_pairs.len(),
        torsion_count,
    );
    for site in receptor_sites {
        text.push_str(&format!(
            "r {} {} {} {:?} {}\n",
            site.position.x.to_bits(),
            site.position.y.to_bits(),
            site.position.z.to_bits(),
            site.atom_type,
            site.charge.to_bits(),
        ));
    }
    for site in ligand_sites {
        text.push_str(&format!(
            "l {} {} {} {:?} {}\n",
            site.position.x.to_bits(),
            site.position.y.to_bits(),
            site.position.z.to_bits(),
            site.atom_type,
            site.charge.to_bits(),
        ));
    }
    for &(a, b) in intra_pairs {
        text.push_str(&format!("p {a} {b}\n"));
    }
    sha256_hex(text.as_bytes())
}

/// Variable-distance prepared atom pairs and reported AD4 torsion count.
pub fn ligand_topology(ligand: &PreparedMolecule) -> (Vec<(usize, usize)>, usize) {
    let mut intra_pairs = Vec::new();
    for a in 0..ligand.atoms.len() {
        for b in a + 1..ligand.atoms.len() {
            if !ligand.is_excluded_intra_pair(a, b) {
                intra_pairs.push((a, b));
            }
        }
    }
    let torsion_count = ligand
        .reported_torsdof
        .unwrap_or(ligand.active_torsion_count);
    (intra_pairs, torsion_count)
}

/// Build a ligand-only model when imported receptor maps supply the complete
/// intermolecular potential. No receptor atoms or substitute charges are needed.
pub fn map_ligand_model(
    ligand: &PreparedMolecule,
    search_box: SearchBox,
) -> Result<Ad4LigandModel, EvalError> {
    if ligand.provenance.role != MoleculeRole::Ligand {
        return Err(EvalError::InvalidInput(
            "imported AD4 maps require a ligand",
        ));
    }
    let (pairs, torsions) = ligand_topology(ligand);
    Ad4LigandModel::new(
        ligand
            .to_kinematics()
            .map_err(|_| EvalError::InvalidInput("AD4 ligand kinematics unavailable"))?,
        sites(ligand)?,
        pairs,
        torsions,
        Ad4Profile::default(),
        search_box,
    )
}

/// Immutable AD4 preparation of one receptor and one ligand.
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedAd4 {
    pub receptor_sites: Vec<Ad4Site>,
    /// Prepared atom order.
    pub ligand_sites: Vec<Ad4Site>,
    /// Variable-distance ligand pairs `(a, b)` with `a < b`.
    pub intra_pairs: Vec<(usize, usize)>,
    /// `reported_torsdof`, else the active torsion count.
    pub torsion_count: usize,
    receptor_digest: String,
    ligand_digest: String,
    derived_digest: String,
}

impl PreparedAd4 {
    pub fn new(receptor: &PreparedMolecule, ligand: &PreparedMolecule) -> Result<Self, EvalError> {
        if receptor.provenance.role != MoleculeRole::Receptor
            || ligand.provenance.role != MoleculeRole::Ligand
        {
            return Err(EvalError::InvalidInput(
                "AD4 requires a receptor and a ligand",
            ));
        }
        let receptor_sites = sites(receptor)?;
        let ligand_sites = sites(ligand)?;
        let (intra_pairs, torsion_count) = ligand_topology(ligand);
        let derived_digest =
            derived_identity(&receptor_sites, &ligand_sites, &intra_pairs, torsion_count);
        Ok(Self {
            receptor_sites,
            ligand_sites,
            intra_pairs,
            torsion_count,
            receptor_digest: identity(receptor),
            ligand_digest: identity(ligand),
            derived_digest,
        })
    }

    fn verify_derived_state(&self) -> Result<(), EvalError> {
        let current = derived_identity(
            &self.receptor_sites,
            &self.ligand_sites,
            &self.intra_pairs,
            self.torsion_count,
        );
        if current != self.derived_digest {
            return Err(EvalError::InvalidInput(
                "AD4 derived state was altered after preparation",
            ));
        }
        Ok(())
    }

    /// Digest of the receptor state the sites came from.
    pub fn receptor_identity(&self) -> &str {
        &self.receptor_digest
    }

    /// Digest of the ligand state the sites, pairs and torsion count came from.
    pub fn ligand_identity(&self) -> &str {
        &self.ligand_digest
    }

    /// The ligand passed here must be the prepared one: its kinematics, bonds
    /// and charges are checked through the complete-state digest.
    pub fn ligand_model(
        &self,
        ligand: &PreparedMolecule,
        profile: Ad4Profile,
        search_box: SearchBox,
    ) -> Result<Ad4LigandModel, EvalError> {
        self.verify_derived_state()?;
        if identity(ligand) != self.ligand_digest {
            return Err(EvalError::InvalidInput(
                "AD4 ligand differs from the prepared ligand state",
            ));
        }
        let kinematics = ligand
            .to_kinematics()
            .map_err(|_| EvalError::InvalidInput("AD4 ligand kinematics unavailable"))?;
        Ad4LigandModel::new(
            kinematics,
            self.ligand_sites.clone(),
            self.intra_pairs.clone(),
            self.torsion_count,
            profile,
            search_box,
        )
    }

    pub fn direct_evaluator(
        &self,
        ligand: &PreparedMolecule,
        profile: Ad4Profile,
        search_box: SearchBox,
    ) -> Result<Ad4DirectPoseEvaluator, EvalError> {
        self.verify_derived_state()?;
        Ad4DirectPoseEvaluator::new(
            self.ligand_model(ligand, profile, search_box)?,
            self.receptor_sites.clone(),
        )
    }

    /// The grid fixes the profile; it must have been built from these
    /// receptor sites for the ligand's types over `search_box`.
    pub fn grid_evaluator(
        &self,
        ligand: &PreparedMolecule,
        grid: Ad4ReceptorGrid,
        search_box: SearchBox,
    ) -> Result<Ad4GridPoseEvaluator, EvalError> {
        self.verify_derived_state()?;
        if !grid.matches_receptor_sites(&self.receptor_sites) {
            return Err(EvalError::InvalidInput(
                "AD4 receptor grid does not match prepared receptor sites",
            ));
        }
        let profile = *grid.profile();
        Ad4GridPoseEvaluator::new(self.ligand_model(ligand, profile, search_box)?, grid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prepare_molecule;
    use fd_core::{Pose, Vec3};
    use fd_scoring::ad4_pose::Ad4Scratch;

    const LIGAND: (&str, &str) = (
        include_str!("../../../fixtures/two_torsion_ligand.fdmol"),
        include_str!("../../../fixtures/two_torsion_ligand.pdbqt"),
    );
    const RECEPTOR: (&str, &str) = (
        include_str!("../../../fixtures/mini_receptor.fdmol"),
        include_str!("../../../fixtures/mini_receptor.pdbqt"),
    );

    fn unhashed(manifest: &str) -> String {
        manifest
            .lines()
            .filter(|l| !l.starts_with("input_sha256 "))
            .collect::<Vec<_>>()
            .join("\n")
            + "\n"
    }

    fn ligand() -> PreparedMolecule {
        prepare_molecule(LIGAND.0, LIGAND.1).unwrap()
    }

    fn receptor() -> PreparedMolecule {
        prepare_molecule(RECEPTOR.0, RECEPTOR.1).unwrap()
    }

    fn search_box() -> SearchBox {
        SearchBox::new(Vec3::new(1.5, 1.0, 3.6), Vec3::new(14.0, 14.0, 14.0)).unwrap()
    }

    #[test]
    fn sites_and_exclusions_follow_the_prepared_graph() {
        let prepared = PreparedAd4::new(&receptor(), &ligand()).unwrap();
        assert_eq!(prepared.receptor_sites.len(), 12);
        assert_eq!(prepared.ligand_sites.len(), 5);
        // C1-C2-C3-O1-HO1: 1-2, 1-3 and 1-4 pairs and the two rigid-fragment
        // pairs are excluded; only C1..HO1 (four bonds apart) remains.
        assert_eq!(prepared.intra_pairs, vec![(0, 4)]);
        assert_eq!(prepared.torsion_count, 1);
        assert_eq!(prepared.ligand_sites[4].atom_type, Ad4AtomType::HD);
    }

    #[test]
    fn unknown_types_and_wrong_roles_are_rejected() {
        let lig = ligand();
        let rec = receptor();
        assert!(PreparedAd4::new(&lig, &rec).is_err(), "swapped roles");
        // A label outside the AD4 table is rejected by the PDBQT layer; a
        // covalent-map pseudoatom, if that layer accepts it, has no pair parameters here.
        let rejected = |label: &str| {
            prepare_molecule(
                &unhashed(LIGAND.0),
                &LIGAND.1.replace("-0.390 OA", &format!("-0.390 {label}")),
            )
        };
        assert!(rejected("Se").is_err());
        if let Ok(pseudo) = rejected("G0") {
            assert_eq!(
                PreparedAd4::new(&rec, &pseudo).unwrap_err(),
                EvalError::InvalidInput("unsupported AD4 atom type")
            );
        }
    }

    #[test]
    fn evaluators_require_the_prepared_ligand_state() {
        let (rec, lig) = (receptor(), ligand());
        let prepared = PreparedAd4::new(&rec, &lig).unwrap();
        let profile = Ad4Profile::default();
        prepared
            .direct_evaluator(&lig, profile, search_box())
            .unwrap();
        // The same atoms with the torsions frozen are a different ligand.
        let mut lines: Vec<&str> = LIGAND
            .1
            .lines()
            .filter(|l| {
                !l.starts_with("BRANCH") && !l.starts_with("ENDBRANCH") && !l.starts_with("ENDROOT")
            })
            .collect();
        let last = lines.len() - 1;
        lines[last] = "ENDROOT\nTORSDOF 0";
        let frozen = prepare_molecule(
            &unhashed(LIGAND.0).replace("rotatable=true", "rotatable=false"),
            &(lines.join("\n") + "\n"),
        )
        .unwrap();
        assert!(prepared
            .direct_evaluator(&frozen, profile, search_box())
            .is_err());
        assert!(PreparedAd4::new(&rec, &frozen).unwrap().intra_pairs != prepared.intra_pairs);
    }

    #[test]
    fn prepared_evaluators_agree_between_direct_and_grid_modes() {
        let (rec, lig) = (receptor(), ligand());
        let prepared = PreparedAd4::new(&rec, &lig).unwrap();
        let profile = Ad4Profile::default();
        let direct = prepared
            .direct_evaluator(&lig, profile, search_box())
            .unwrap();
        let mut types: Vec<Ad4AtomType> = Vec::new();
        for site in &prepared.ligand_sites {
            if !types.contains(&site.atom_type) {
                types.push(site.atom_type);
            }
        }
        let grid = Ad4ReceptorGrid::new(
            &prepared.receptor_sites,
            &search_box(),
            0.25,
            &profile,
            &types,
        )
        .unwrap();
        let on_grid = prepared.grid_evaluator(&lig, grid, search_box()).unwrap();
        let mut pose = Pose::identity(2);
        pose.translation = Vec3::new(0.3, -0.2, 5.2);
        let mut scratch = Ad4Scratch::new();
        let d = direct.evaluate(&pose, &mut scratch).unwrap();
        let g = on_grid.evaluate(&pose, &mut scratch).unwrap();
        assert_eq!(d.intra, g.intra);
        assert!(d.inter_terms.is_some() && g.inter_terms.is_none());
        assert!(
            (d.inter - g.inter).abs() < 0.05 * (1.0 + d.inter.abs()),
            "{d:?} {g:?}"
        );
        assert_eq!(d.torsional_penalty, 0.2983);
    }

    #[test]
    fn post_construction_mutations_and_wrong_receptor_grid_are_rejected() {
        let (rec, lig) = (receptor(), ligand());
        let prepared = PreparedAd4::new(&rec, &lig).unwrap();
        let profile = Ad4Profile::default();
        let box_spec = search_box();

        let mut types = Vec::new();
        for site in &prepared.ligand_sites {
            if !types.contains(&site.atom_type) {
                types.push(site.atom_type);
            }
        }
        let matching_grid =
            Ad4ReceptorGrid::new(&prepared.receptor_sites, &box_spec, 0.5, &profile, &types)
                .unwrap();

        // 1. Mutating ligand_sites charge or atom_type fails closed.
        let mut mutated_lig_charge = prepared.clone();
        mutated_lig_charge.ligand_sites[0].charge += 0.25;
        assert!(mutated_lig_charge
            .ligand_model(&lig, profile, box_spec)
            .is_err());
        assert!(mutated_lig_charge
            .direct_evaluator(&lig, profile, box_spec)
            .is_err());
        assert!(mutated_lig_charge
            .grid_evaluator(&lig, matching_grid.clone(), box_spec)
            .is_err());

        // 2. Clearing intra_pairs or altering torsion_count fails closed.
        let mut mutated_pairs = prepared.clone();
        mutated_pairs.intra_pairs.clear();
        assert!(mutated_pairs
            .direct_evaluator(&lig, profile, box_spec)
            .is_err());
        assert!(mutated_pairs
            .grid_evaluator(&lig, matching_grid.clone(), box_spec)
            .is_err());

        let mut mutated_tors = prepared.clone();
        mutated_tors.torsion_count += 1;
        assert!(mutated_tors
            .direct_evaluator(&lig, profile, box_spec)
            .is_err());

        // 3. Mutating receptor_sites fails closed in direct and grid evaluators.
        let mut mutated_rec = prepared.clone();
        mutated_rec.receptor_sites[0].charge += 0.1;
        assert!(mutated_rec
            .direct_evaluator(&lig, profile, box_spec)
            .is_err());
        assert!(mutated_rec
            .grid_evaluator(&lig, matching_grid, box_spec)
            .is_err());

        // 4. A grid built for another receptor (same box, profile and probe types) is rejected.
        let mut other_rec_sites = prepared.receptor_sites.clone();
        other_rec_sites[0].position.x += 0.125;
        let other_grid =
            Ad4ReceptorGrid::new(&other_rec_sites, &box_spec, 0.5, &profile, &types).unwrap();
        assert!(!other_grid.matches_receptor_sites(&prepared.receptor_sites));
        assert!(prepared.grid_evaluator(&lig, other_grid, box_spec).is_err());
    }

    #[test]
    fn retired_preparer_charge_guards_apply_to_stored_pairs() {
        let mut rec = receptor();
        for domain in [SULFATE_CHARGE_DOMAIN, DMS_CHARGE_DOMAIN] {
            rec.remarks = vec![format!("{CHARGE_DOMAIN_PREFIX} {domain}")];
            assert!(validate_prepared_charge_domain(&rec).is_err());
        }
        rec.remarks.clear();
        rec.provenance.preparation_tool = PREPARATION_TOOL.into();
        for token in [
            FIXED_ION_OPTION_TOKEN,
            FIXED_DIVALENT_ION_OPTION_TOKEN,
            SULFATE_OPTION_TOKEN,
            DMS_OPTION_TOKEN,
            PEG_OPTION_TOKEN,
            MODELED_GOL_OH_OPTION_TOKEN,
        ] {
            rec.provenance.preparation_options = format!("other {token}");
            assert!(validate_prepared_charge_domain(&rec).is_err(), "{token}");
        }
        let mut lig = ligand();
        lig.provenance.preparation_tool = PREPARATION_TOOL.into();
        lig.remarks.clear();
        assert!(validate_prepared_charge_domain(&lig).is_err());
        let valid = format!("{CHARGE_DOMAIN_PREFIX} {GASTEIGER_DOMAIN}");
        lig.remarks.push(valid.clone());
        validate_prepared_charge_domain(&lig).unwrap();
        lig.remarks.push(valid);
        assert!(validate_prepared_charge_domain(&lig).is_err());
    }

    #[test]
    fn external_sf4_requires_rejection_by_either_marker() {
        let mut rec = receptor();
        rec.provenance.preparation_options = "fdprep-v2 charge-domain=sf4-unassigned-v1".into();
        assert!(PreparedAd4::new(&rec, &ligand()).is_err());
        let marked = format!("{CHARGE_DOMAIN_PREFIX} sf4-unassigned-v1\n{}", RECEPTOR.1);
        let rec = prepare_molecule(&unhashed(RECEPTOR.0), &marked).unwrap();
        assert!(PreparedAd4::new(&rec, &ligand()).is_err());
    }

    #[test]
    fn cofactor_unassigned_requires_rejection_by_either_marker() {
        let expected = EvalError::InvalidInput(
            "AD4 cannot use unassigned cofactor charges (cofactor-unassigned-v1)",
        );
        let mut rec = receptor();
        rec.provenance.preparation_options = format!("fdprep-v2 {COFACTOR_UNASSIGNED_OPTION}");
        assert_eq!(validate_prepared_charge_domain(&rec), Err(expected.clone()));
        assert_eq!(
            PreparedAd4::new(&rec, &ligand()).unwrap_err(),
            expected.clone()
        );

        let marked = format!(
            "{CHARGE_DOMAIN_PREFIX} {COFACTOR_UNASSIGNED_DOMAIN}\n{}",
            RECEPTOR.1
        );
        let rec = prepare_molecule(&unhashed(RECEPTOR.0), &marked).unwrap();
        assert_eq!(validate_prepared_charge_domain(&rec), Err(expected.clone()));
        assert_eq!(PreparedAd4::new(&rec, &ligand()).unwrap_err(), expected);
    }

    #[test]
    fn vina_se_and_experimental_mo_require_rejection_by_either_marker() {
        for (domain, option, msg) in [
            (
                VINA_SE_DOMAIN,
                VINA_SE_OPTION,
                "AD4 cannot use Vina-only selenium charges (vina-se-v1)",
            ),
            (
                EXPERIMENTAL_MO_METD_DOMAIN,
                EXPERIMENTAL_MO_METD_OPTION,
                "AD4 cannot use experimental Vina-only Mo Met_D approximation (experimental-mo-metd-v1)",
            ),
        ] {
            let expected = EvalError::InvalidInput(msg);
            let mut rec = receptor();
            rec.provenance.preparation_options = format!("fdprep-v2 {option}");
            assert_eq!(validate_prepared_charge_domain(&rec), Err(expected.clone()));
            assert_eq!(
                PreparedAd4::new(&rec, &ligand()).unwrap_err(),
                expected.clone()
            );

            let marked = format!("{CHARGE_DOMAIN_PREFIX} {domain}\n{}", RECEPTOR.1);
            let rec = prepare_molecule(&unhashed(RECEPTOR.0), &marked).unwrap();
            assert_eq!(validate_prepared_charge_domain(&rec), Err(expected.clone()));
            assert_eq!(PreparedAd4::new(&rec, &ligand()).unwrap_err(), expected);
        }
    }

    #[test]
    fn native_fixed_ion_receptor_charge_domain_marker_alone_is_rejected() {
        let lig = ligand();
        let plain_rec = receptor();
        validate_prepared_charge_domain(&plain_rec).unwrap();

        let marked_pdbqt = format!(
            "REMARK FerrumDock charge-domain {}\n{}",
            FIXED_ION_CHARGE_DOMAIN, RECEPTOR.1
        );
        let marked_only = prepare_molecule(&unhashed(RECEPTOR.0), &marked_pdbqt).unwrap();
        assert_ne!(marked_only.provenance.preparation_tool, PREPARATION_TOOL);
        assert_eq!(
            validate_prepared_charge_domain(&marked_only),
            Err(EvalError::InvalidInput(
                "AD4 scoring does not support native fixed-ion receptors (explicit formal-charge ions)"
            ))
        );
        assert_eq!(
            PreparedAd4::new(&marked_only, &lig).unwrap_err(),
            EvalError::InvalidInput(
                "AD4 scoring does not support native fixed-ion receptors (explicit formal-charge ions)"
            )
        );
    }
}
