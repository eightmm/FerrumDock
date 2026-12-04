//! WS23 F01: the prepared Ferrum feature plan and its pose evaluators, on the
//! synthetic prepared fixtures.
#![forbid(unsafe_code)]

use fd_chem::ferrum::{
    FeaturePlanError, FeatureSet, FerrumFeaturePlan, PreparedFerrum, SideFeatures,
};
use fd_chem::{prepare_molecule, PreparedMolecule};
use fd_core::{EvalError, Pose, Vec3};
use fd_scoring::ferrum::{evaluate_s1, FerrumAtom};
use fd_scoring::ferrum_interactions::{ChargeGroup, HbondSite};
use fd_scoring::ferrum_pose::FerrumScratch;

const LIGAND: (&str, &str) = (
    include_str!("../../../fixtures/two_torsion_ligand.fdmol"),
    include_str!("../../../fixtures/two_torsion_ligand.pdbqt"),
);
const RIGID: (&str, &str) = (
    include_str!("../../../fixtures/rigid_ligand.fdmol"),
    include_str!("../../../fixtures/rigid_ligand.pdbqt"),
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

/// The mini receptor without its zinc (metals are rejected by S0/S1).
fn receptor_without_metal() -> PreparedMolecule {
    let pdbqt: String = RECEPTOR
        .1
        .lines()
        .filter(|l| !l.starts_with("HETATM"))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    prepare_molecule(&unhashed(RECEPTOR.0), &pdbqt).unwrap()
}

fn ligand() -> PreparedMolecule {
    prepare_molecule(LIGAND.0, LIGAND.1).unwrap()
}

fn site(atom: usize, neighbors: &[usize], target_cosine: f64) -> HbondSite {
    HbondSite {
        atom,
        neighbors: neighbors.to_vec(),
        target_cosine,
    }
}

/// Receptor rows: N0 CA1 C2 O3 CB4 OG5 CG6 CE1_7 NE2_8. Ligand rows: C1_0 C2_1
/// C3_2 O1_3 (the hydroxyl hydrogen is not a row).
fn receptor_side() -> SideFeatures {
    SideFeatures {
        hydrophobes: FeatureSet::Confirmed(vec![4, 1]),
        charge_groups: FeatureSet::Confirmed(vec![]),
        hbond_donors: FeatureSet::Confirmed(vec![site(5, &[4], 1.0 / 3.0), site(0, &[1], 0.5)]),
        hbond_acceptors: FeatureSet::Confirmed(vec![site(3, &[2], 0.5), site(5, &[4], 1.0 / 3.0)]),
    }
}

fn ligand_side() -> SideFeatures {
    SideFeatures {
        hydrophobes: FeatureSet::Confirmed(vec![0]),
        charge_groups: FeatureSet::Confirmed(vec![]),
        hbond_donors: FeatureSet::Confirmed(vec![site(3, &[2], 1.0 / 3.0)]),
        hbond_acceptors: FeatureSet::Confirmed(vec![site(3, &[2], 1.0 / 3.0)]),
    }
}

struct Setup {
    receptor: PreparedMolecule,
    ligand: PreparedMolecule,
    prepared: PreparedFerrum,
}

fn setup() -> Setup {
    let receptor = receptor_without_metal();
    let ligand = ligand();
    let prepared = PreparedFerrum::new(&receptor, &ligand).unwrap();
    Setup {
        receptor,
        ligand,
        prepared,
    }
}

impl Setup {
    fn plan(
        &self,
        rec: SideFeatures,
        lig: SideFeatures,
    ) -> Result<FerrumFeaturePlan, FeaturePlanError> {
        FerrumFeaturePlan::new(&self.prepared, &self.receptor, &self.ligand, rec, lig)
    }
}

#[test]
fn heavy_rows_follow_the_prepared_graph() {
    let s = setup();
    assert_eq!(
        s.prepared.receptor_atom_indices,
        vec![0, 2, 3, 4, 5, 6, 8, 9, 10]
    );
    assert_eq!(s.prepared.ligand_atom_indices, vec![0, 1, 2, 3]);
    // A metal is rejected, not silently dropped.
    let with_zinc = prepare_molecule(RECEPTOR.0, RECEPTOR.1).unwrap();
    assert!(PreparedFerrum::new(&with_zinc, &s.ligand).is_err());
}

#[test]
fn plan_is_canonical_bound_and_distinguishes_unknown_from_absent() {
    let s = setup();
    let plan = s.plan(receptor_side(), ligand_side()).unwrap();
    assert!(plan.is_complete() && plan.receptor_graph_verified());
    assert_eq!(plan.id().len(), 64);
    // Canonical order: declaration order does not change identity.
    let mut shuffled = receptor_side();
    shuffled.hydrophobes = FeatureSet::Confirmed(vec![1, 4]);
    shuffled.hbond_donors =
        FeatureSet::Confirmed(vec![site(0, &[1], 0.5), site(5, &[4], 1.0 / 3.0)]);
    assert_eq!(s.plan(shuffled, ligand_side()).unwrap().id(), plan.id());
    // Changing a declaration changes it.
    let mut changed = ligand_side();
    changed.hydrophobes = FeatureSet::Confirmed(vec![]);
    assert_ne!(s.plan(receptor_side(), changed).unwrap().id(), plan.id());

    // Unknown is not absence: it builds, reports itself and refuses S1.
    let mut unknown = ligand_side();
    unknown.charge_groups = FeatureSet::Unknown;
    assert_eq!(unknown.unknown_categories(), vec!["charge_groups"]);
    let partial = s.plan(receptor_side(), unknown).unwrap();
    assert!(!partial.is_complete());
    assert_ne!(partial.id(), plan.id());
    assert_eq!(
        partial.interaction_features().unwrap_err(),
        FeaturePlanError::Unknown {
            side: "ligand",
            category: "charge_groups"
        }
    );
    assert!(s.prepared.pose_evaluator_s1(&s.ligand, &partial).is_err());
    let all_unknown = s
        .plan(SideFeatures::unknown(), SideFeatures::unknown())
        .unwrap();
    assert!(!all_unknown.is_complete());
    // S0 needs no features at all.
    s.prepared.pose_evaluator_s0(&s.ligand).unwrap();
}

#[test]
fn graph_bounds_and_index_violations_are_rejected() {
    let s = setup();
    let invalid = |rec: SideFeatures, lig: SideFeatures| {
        matches!(s.plan(rec, lig), Err(FeaturePlanError::Invalid(_)))
    };
    // A cone neighbor that is not covalently bonded to the site (C1 -- O1).
    let mut lig = ligand_side();
    lig.hbond_donors = FeatureSet::Confirmed(vec![site(3, &[0], 0.5)]);
    assert!(invalid(receptor_side(), lig));
    let mut rec = receptor_side();
    rec.hbond_acceptors = FeatureSet::Confirmed(vec![site(3, &[4], 0.5)]);
    assert!(
        invalid(rec, ligand_side()),
        "receptor O to CB is not a bond"
    );
    // Row out of range on each side.
    let mut lig = ligand_side();
    lig.hydrophobes = FeatureSet::Confirmed(vec![4]);
    assert!(invalid(receptor_side(), lig));
    let mut rec = receptor_side();
    rec.hbond_donors = FeatureSet::Confirmed(vec![site(9, &[1], 0.5)]);
    assert!(invalid(rec, ligand_side()));
    // Too many cone neighbors, empty neighbor list.
    let mut rec = receptor_side();
    rec.hbond_donors = FeatureSet::Confirmed(vec![site(1, &[0, 2, 3, 4, 5], 0.5)]);
    assert!(invalid(rec, ligand_side()));
    let mut rec = receptor_side();
    rec.hbond_donors = FeatureSet::Confirmed(vec![site(0, &[], 0.5)]);
    assert!(invalid(rec, ligand_side()));
    // A charge group spanning disconnected parts (N0 and the CG6 side chain).
    let mut rec = receptor_side();
    rec.charge_groups = FeatureSet::Confirmed(vec![ChargeGroup {
        members: vec![(0, 0.5), (6, 0.5)],
        charge: 1,
    }]);
    assert!(invalid(rec, ligand_side()));
    // The scorer's own checks: duplicate hydrophobe, weights not summing to 1,
    // cone target outside [-1, 1].
    let mut lig = ligand_side();
    lig.hydrophobes = FeatureSet::Confirmed(vec![0, 0]);
    assert!(matches!(
        s.plan(receptor_side(), lig),
        Err(FeaturePlanError::Eval(EvalError::InvalidInput(_)))
    ));
    let mut lig = ligand_side();
    lig.charge_groups = FeatureSet::Confirmed(vec![ChargeGroup {
        members: vec![(1, 0.4), (2, 0.4)],
        charge: -1,
    }]);
    assert!(matches!(
        s.plan(receptor_side(), lig),
        Err(FeaturePlanError::Eval(_))
    ));
    let mut lig = ligand_side();
    lig.hbond_acceptors = FeatureSet::Confirmed(vec![site(3, &[2], 1.5)]);
    assert!(matches!(
        s.plan(receptor_side(), lig),
        Err(FeaturePlanError::Eval(_))
    ));
}

#[test]
fn plan_and_evaluator_reject_a_different_molecule() {
    let s = setup();
    let plan = s.plan(receptor_side(), ligand_side()).unwrap();
    let rigid = prepare_molecule(RIGID.0, RIGID.1).unwrap();
    // A plan is bound to its heavy-atom map.
    let other = PreparedFerrum::new(&s.receptor, &rigid).unwrap();
    assert!(other.pose_evaluator_s1(&rigid, &plan).is_err());
    // The ligand handed to the evaluator must be the one the plan was built from.
    assert!(s.prepared.pose_evaluator_s0(&rigid).is_err());
    assert!(s.prepared.pose_evaluator_s1(&rigid, &plan).is_err());
}

#[test]
fn pose_evaluator_matches_the_one_shot_s1_and_its_chart_gradient() {
    let s = setup();
    let plan = s.plan(receptor_side(), ligand_side()).unwrap();
    let evaluator = s.prepared.pose_evaluator_s1(&s.ligand, &plan).unwrap();
    assert_eq!(evaluator.dof(), 8);
    // Lift the ligand 3.6 A off the receptor fragment; the reference conformer
    // would overlap it exactly.
    let mut pose = Pose::identity(2);
    pose.translation = Vec3::new(0.2, -0.1, 3.6);
    let mut scratch = FerrumScratch::new();
    let e = evaluator.evaluate(&pose, &mut scratch).unwrap();
    assert!(e.terms.hydrophobic < 0.0, "{:?}", e.terms);
    assert!(e.terms.physical.inter_lj_attractive < 0.0);

    let (rec_features, lig_features) = plan.interaction_features().unwrap();
    let shifted: Vec<FerrumAtom> = s
        .prepared
        .ligand
        .iter()
        .map(|a| FerrumAtom {
            position: a.position + pose.translation,
            ..*a
        })
        .collect();
    let reference = evaluate_s1(
        &s.prepared.receptor,
        &shifted,
        &s.prepared.intra_pairs,
        &rec_features,
        &lig_features,
    )
    .unwrap();
    assert_eq!(e.terms, reference.terms);
    for (row, g) in reference.ligand_gradients.iter().enumerate() {
        assert_eq!(scratch.heavy_gradients()[row], *g);
    }
    assert_eq!(scratch.atom_gradients()[4], Vec3::ZERO, "hydroxyl hydrogen");

    // Twist the two torsions and compare the projected gradient to finite
    // differences, including both torsion components.
    pose.torsions = vec![0.4, -0.7];
    let twisted = evaluator.evaluate(&pose, &mut scratch).unwrap();
    let analytic = scratch.energy_gradient().to_vec();
    let h = 1e-6;
    let mut probe = FerrumScratch::new();
    for (k, a) in analytic.iter().enumerate() {
        let mut value = |delta: f64| {
            let mut step = vec![0.0; 8];
            step[k] = delta;
            evaluator
                .evaluate(&pose.retract(&step).unwrap(), &mut probe)
                .unwrap()
                .energy()
        };
        let numeric = (value(h) - value(-h)) / (2.0 * h);
        assert!(
            (a - numeric).abs() < 1e-6 * (1.0 + a.abs().max(numeric.abs())),
            "dof {k}: {a} vs {numeric}"
        );
    }
    assert!(
        analytic[6].abs() + analytic[7].abs() > 1e-6,
        "torsions carry gradient"
    );

    // S0 is the same evaluator without interactions.
    let s0 = s.prepared.pose_evaluator_s0(&s.ligand).unwrap();
    let mut s0_scratch = FerrumScratch::new();
    let e0 = s0.evaluate(&pose, &mut s0_scratch).unwrap();
    assert_eq!(e0.terms.physical, twisted.terms.physical);
    assert_eq!(e0.terms.interaction_total(), 0.0);
}

/// The two-torsion ligand with its rotatable bonds frozen: same atom records,
/// serials, coordinates and heavy rows, but no branches.
fn rigid_two_torsion_ligand() -> PreparedMolecule {
    let mut lines: Vec<&str> = LIGAND
        .1
        .lines()
        .filter(|l| {
            !l.starts_with("BRANCH") && !l.starts_with("ENDBRANCH") && !l.starts_with("ENDROOT")
        })
        .collect();
    let last = lines.len() - 1;
    lines[last] = "ENDROOT\nTORSDOF 0";
    let pdbqt = lines.join("\n") + "\n";
    let manifest = unhashed(LIGAND.0).replace("rotatable=true", "rotatable=false");
    prepare_molecule(&manifest, &pdbqt).unwrap()
}

fn altered_ligand(from: &str, to: &str) -> PreparedMolecule {
    let (manifest, pdbqt) = (unhashed(LIGAND.0), LIGAND.1);
    let (manifest, pdbqt) = if manifest.contains(from) {
        (manifest.replacen(from, to, 1), pdbqt.to_string())
    } else {
        (manifest, pdbqt.replacen(from, to, 1))
    };
    prepare_molecule(&manifest, &pdbqt).unwrap()
}

#[test]
fn rigid_and_flexible_preparations_of_one_ligand_are_not_interchangeable() {
    let flexible = setup();
    let rigid = rigid_two_torsion_ligand();
    assert_eq!(rigid.atoms.len(), flexible.ligand.atoms.len());
    let rigid_prepared = PreparedFerrum::new(&flexible.receptor, &rigid).unwrap();
    // Same heavy rows, but the flexible ligand has variable intra pairs.
    assert_eq!(
        rigid_prepared.ligand_atom_indices,
        flexible.prepared.ligand_atom_indices
    );
    assert_ne!(rigid_prepared.intra_pairs, flexible.prepared.intra_pairs);
    // Mixing the two, in either direction, is rejected for S0 and S1.
    assert!(rigid_prepared.pose_evaluator_s0(&flexible.ligand).is_err());
    assert!(flexible.prepared.pose_evaluator_s0(&rigid).is_err());
    let plan = flexible.plan(receptor_side(), ligand_side()).unwrap();
    assert!(flexible.prepared.pose_evaluator_s1(&rigid, &plan).is_err());
    assert!(rigid_prepared
        .pose_evaluator_s1(&flexible.ligand, &plan)
        .is_err());
    // The matching pairs still work.
    flexible
        .prepared
        .pose_evaluator_s0(&flexible.ligand)
        .unwrap();
    rigid_prepared.pose_evaluator_s0(&rigid).unwrap();
}

#[test]
fn plan_requires_the_exact_prepared_molecules_and_their_chemical_state() {
    let s = setup();
    let build = |receptor: &PreparedMolecule, ligand: &PreparedMolecule| {
        FerrumFeaturePlan::new(
            &s.prepared,
            receptor,
            ligand,
            receptor_side(),
            ligand_side(),
        )
    };
    build(&s.receptor, &s.ligand).unwrap();
    // prepared(A) + graph(B): other molecules, including a frozen torsion tree.
    let rigid = prepare_molecule(RIGID.0, RIGID.1).unwrap();
    assert!(matches!(
        build(&s.receptor, &rigid),
        Err(FeaturePlanError::Invalid(_))
    ));
    assert!(matches!(
        build(&s.receptor, &rigid_two_torsion_ligand()),
        Err(FeaturePlanError::Invalid(_))
    ));
    assert!(matches!(
        build(&s.ligand, &s.ligand),
        Err(FeaturePlanError::Invalid(_))
    ));
    // Same heavy elements and rows, different chemical state.
    for (what, from, to) in [
        ("bond order", "bond 40 7 single", "bond 40 7 double"),
        ("partial charge", "-0.390", "-0.290"),
        (
            "formal charge",
            "bond 40 7 single",
            "atom 40 formal_charge=1\nbond 40 7 single",
        ),
    ] {
        assert!(
            unhashed(LIGAND.0).contains(from) || LIGAND.1.contains(from),
            "{what}"
        );
        let altered = altered_ligand(from, to);
        assert_eq!(altered.atoms.len(), s.ligand.atoms.len(), "{what}");
        assert!(
            matches!(
                build(&s.receptor, &altered),
                Err(FeaturePlanError::Invalid(_))
            ),
            "{what} accepted by the plan"
        );
        assert!(
            s.prepared.pose_evaluator_s0(&altered).is_err(),
            "{what} accepted by S0"
        );
    }
    // Hydrogen state: dropping the hydroxyl hydrogen keeps every heavy row.
    let pdbqt: String = LIGAND
        .1
        .lines()
        .filter(|l| !l.contains(" HO1 "))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    let manifest: String = unhashed(LIGAND.0)
        .lines()
        .filter(|l| !l.starts_with("bond 3 25"))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    let without_h = prepare_molecule(&manifest, &pdbqt).unwrap();
    assert_eq!(
        PreparedFerrum::new(&s.receptor, &without_h)
            .unwrap()
            .ligand_atom_indices,
        s.prepared.ligand_atom_indices
    );
    assert!(matches!(
        build(&s.receptor, &without_h),
        Err(FeaturePlanError::Invalid(_))
    ));
    // The binding id follows the molecule state: a plan for another state of
    // the same heavy atoms has a different id.
    let other = PreparedFerrum::new(&s.receptor, &without_h).unwrap();
    let other_plan = FerrumFeaturePlan::new(
        &other,
        &s.receptor,
        &without_h,
        receptor_side(),
        ligand_side(),
    )
    .unwrap();
    assert_ne!(
        other_plan.id(),
        s.plan(receptor_side(), ligand_side()).unwrap().id()
    );
    assert!(s
        .prepared
        .pose_evaluator_s1(&s.ligand, &other_plan)
        .is_err());
}

#[test]
fn every_charge_group_pair_must_be_within_the_bond_radius() {
    let s = setup();
    let third = 1.0 / 3.0;
    // CA(1)-O(3) and CA(1)-OG(5) are two bonds apart, but O(3)-OG(5) is four.
    let mut rec = receptor_side();
    rec.charge_groups = FeatureSet::Confirmed(vec![ChargeGroup {
        members: vec![(1, third), (3, third), (5, third)],
        charge: 1,
    }]);
    assert!(matches!(
        s.plan(rec, ligand_side()),
        Err(FeaturePlanError::Invalid(m)) if m.contains("not all bonded")
    ));
    // A group whose every pair is close is accepted (C2 O3 and CA1: 1, 1, 2 bonds).
    let mut rec = receptor_side();
    rec.charge_groups = FeatureSet::Confirmed(vec![ChargeGroup {
        members: vec![(1, third), (2, third), (3, third)],
        charge: 1,
    }]);
    s.plan(rec, ligand_side()).unwrap();
}

#[test]
fn mutating_prepared_derived_arrays_fails_closed() {
    let s = setup();
    let plan = s.plan(receptor_side(), ligand_side()).unwrap();

    let mut mutated_lig = s.prepared.clone();
    mutated_lig.ligand[0].atomic_number = 8;
    assert!(mutated_lig.pose_evaluator_s0(&s.ligand).is_err());
    assert!(mutated_lig.pose_evaluator_s1(&s.ligand, &plan).is_err());
    assert!(mutated_lig.evaluate().is_err());
    assert!(FerrumFeaturePlan::new(
        &mutated_lig,
        &s.receptor,
        &s.ligand,
        receptor_side(),
        ligand_side(),
    )
    .is_err());

    let mut mutated_rec = s.prepared.clone();
    mutated_rec.receptor[0].atomic_number = 8;
    assert!(mutated_rec.pose_evaluator_s0(&s.ligand).is_err());

    let mut mutated_pairs = s.prepared.clone();
    mutated_pairs.intra_pairs.clear();
    assert!(mutated_pairs.pose_evaluator_s0(&s.ligand).is_err());
}
