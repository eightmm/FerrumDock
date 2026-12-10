use fd_chem::gateway::{parse_pdb_raw_records, AtomId, AtomRecordKind, PdbDialect, ResidueKey};
use fd_chem::native_rotamers::{
    pack, pack_with_chain_order, BackboneAngles, Exclusion, PackedEnsemble, PackingConfig, Pocket,
    PocketRegion, PocketSelection, Receptor, ReceptorAtom, ReceptorBond, RotamerBin, RotamerError,
    RotamerPrior, RotamerTable,
};
use fd_chem::{load_prepared_molecule, BondOrder, Element};
use fd_core::{wrap_angle_pi, Vec3};
use fd_scoring::SearchBox;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_3, PI, TAU};
use std::path::Path;

type Point = (f64, f64, f64);

#[derive(Clone, Default)]
struct Fixture {
    atoms: Vec<ReceptorAtom>,
    bonds: Vec<ReceptorBond>,
}

fn residue(chain: char, residue_seq: i32) -> ResidueKey {
    ResidueKey {
        model: None,
        chain,
        residue_seq,
        insertion_code: None,
    }
}

impl Fixture {
    fn atom(&mut self, residue: ResidueKey, residue_name: &str, name: &str, xyz: Point) -> AtomId {
        let id = AtomId(self.atoms.len() * 3 + 1);
        self.atoms.push(ReceptorAtom {
            id,
            residue,
            residue_name: residue_name.to_owned(),
            name: name.to_owned(),
            element: match name.as_bytes()[0] {
                b'N' => Element::N,
                b'O' => Element::O,
                b'H' => Element::H,
                b'S' => Element::S,
                _ => Element::C,
            },
            position: Vec3::new(xyz.0, xyz.1, xyz.2),
            formal_charge: None,
            kind: AtomRecordKind::Atom,
        });
        id
    }

    fn id(&self, residue: ResidueKey, name: &str) -> AtomId {
        self.atoms
            .iter()
            .find(|a| a.residue == residue && a.name == name)
            .unwrap()
            .id
    }

    fn join(&mut self, a: AtomId, b: AtomId) {
        self.bonds.push(ReceptorBond {
            atoms: [a, b],
            order: BondOrder::Single,
            aromatic: false,
        });
    }

    fn edges(&mut self, residue: ResidueKey, pairs: &[(&str, &str)]) {
        for &(a, b) in pairs {
            self.join(self.id(residue, a), self.id(residue, b));
        }
    }

    fn backbone(&mut self, key: ResidueKey, name: &str, x: f64, mirror: f64, peptide: bool) {
        let transform = |(a, b, c): Point| (x + mirror * a, mirror * b, c);
        for (label, p) in [
            ("N", (1.35, 0.0, -0.45)),
            ("CA", (0.0, 0.0, 0.0)),
            ("C", (-0.60, 1.25, -0.45)),
            ("O", (-1.60, 1.40, -0.55)),
        ] {
            self.atom(key, name, label, transform(p));
        }
        self.edges(key, &[("N", "CA"), ("CA", "C"), ("C", "O")]);
        if peptide {
            let previous = residue(key.chain, key.residue_seq - 1);
            let next = residue(key.chain, key.residue_seq + 1);
            let c = self.atom(previous, "GLY", "C", transform((1.55, -1.15, -1.0)));
            let n = self.atom(next, "ALA", "N", transform((-0.01, 2.05, -1.35)));
            self.join(c, self.id(key, "N"));
            self.join(self.id(key, "C"), n);
        }
    }

    fn serine(&mut self, key: ResidueKey, x: f64, mirror: f64, peptide: bool) {
        self.backbone(key, "SER", x, mirror, peptide);
        self.atom(key, "SER", "CB", (x, 0.0, 1.50));
        self.atom(key, "SER", "OG", (x + mirror * 1.30, 0.0, 2.10));
        self.edges(key, &[("CA", "CB"), ("CB", "OG")]);
    }

    fn receptor(&self) -> Receptor {
        Receptor::new(self.atoms.clone(), &self.bonds, "synthetic-protein-v1").unwrap()
    }
}

fn sphere(center: Vec3, radius_angstrom: f64, cap: usize) -> PocketSelection {
    PocketSelection {
        region: PocketRegion::Sphere {
            center,
            radius_angstrom,
        },
        frame_id: "receptor-input-frame".into(),
        max_mobile_residues: cap,
    }
}

fn sorted_coords(ensemble: &PackedEnsemble, member: usize) -> BTreeMap<AtomId, Vec3> {
    ensemble
        .atom_ids
        .iter()
        .copied()
        .zip(ensemble.members[member].coordinates.iter().copied())
        .collect()
}

fn assert_exact(a: Vec3, b: Vec3) {
    assert_eq!(
        [a.x.to_bits(), a.y.to_bits(), a.z.to_bits()],
        [b.x.to_bits(), b.y.to_bits(), b.z.to_bits()]
    );
}

fn signed_volume(center: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f64 {
    (a - center).dot((b - center).cross(c - center))
}

fn oracle_chi([a, b, c, d]: [Vec3; 4]) -> f64 {
    let ab = b - a;
    let bc = c - b;
    let cd = d - c;
    let first = ab.cross(bc);
    let last = bc.cross(cd);
    (first.cross(last).dot(bc) / bc.norm()).atan2(first.dot(last))
}

#[test]
fn four_chis_preserve_anchored_atoms_hydrogens_and_local_geometry() {
    let mut fixture = Fixture::default();
    let key = residue('A', 2);
    fixture.backbone(key, "LYS", 0.0, 1.0, true);
    for (name, p) in [
        ("CB", (0.0, 0.0, 1.50)),
        ("CG", (1.18, 0.36, 2.18)),
        ("CD", (1.14, 1.80, 2.67)),
        ("CE", (0.22, 2.14, 3.80)),
        ("NZ", (0.76, 3.32, 4.44)),
        ("HZ1", (1.25, 3.91, 3.85)),
        ("HB2", (-0.83, 0.40, 1.85)),
        ("HB3", (0.04, -1.03, 1.79)),
    ] {
        fixture.atom(key, "LYS", name, p);
    }
    fixture.edges(
        key,
        &[
            ("CA", "CB"),
            ("CB", "CG"),
            ("CG", "CD"),
            ("CD", "CE"),
            ("CE", "NZ"),
            ("NZ", "HZ1"),
            ("CB", "HB2"),
            ("CB", "HB3"),
        ],
    );
    let receptor = fixture.receptor();
    let pocket = Pocket::select(&receptor, sphere(Vec3::ZERO, 4.0, 16)).unwrap();
    let [chart] = pocket.mobile_residues() else {
        panic!("expected one chart");
    };
    assert_eq!(chart.axes.len(), 4);
    assert_eq!(
        chart.axes[0].dihedral_atoms,
        ["N", "CA", "CB", "CG"].map(|name| fixture.id(key, name))
    );
    assert_eq!(
        chart.axes[3].dihedral_atoms,
        ["CG", "CD", "CE", "NZ"].map(|name| fixture.id(key, name))
    );
    assert!(chart
        .axes
        .iter()
        .all(|axis| axis.moving_atoms.contains(&fixture.id(key, "HZ1"))));
    assert!(!chart.axes[1].moving_atoms.contains(&fixture.id(key, "HB2")));
    assert!(chart.axes.windows(2).all(|axes| axes[1]
        .moving_atoms
        .iter()
        .all(|id| axes[0].moving_atoms.contains(id))));

    let targets = vec![vec![PI, 1.61, -2.31, 0.28]];
    let positions = pocket.coordinates_for(&targets).unwrap();
    let wrapped = pocket
        .coordinates_for(&[vec![-PI, 1.61 + TAU, -2.31 - TAU, 0.28 + 2.0 * TAU]])
        .unwrap();
    let index: BTreeMap<_, _> = receptor
        .atom_ids()
        .enumerate()
        .map(|(i, id)| (id, i))
        .collect();
    let old = |id| fixture.atoms[index[&id]].position;
    let new = |id| positions[index[&id]];
    for (atom, (&position, &wrapped)) in fixture.atoms.iter().zip(positions.iter().zip(&wrapped)) {
        assert!((position - wrapped).norm() < 1e-12);
        if !chart.axes[0].moving_atoms.contains(&atom.id) {
            assert_exact(atom.position, position);
        }
    }
    assert!((new(fixture.id(key, "HZ1")) - old(fixture.id(key, "HZ1"))).norm() > 0.5);
    for (axis, &angle) in chart.axes.iter().zip(&targets[0]) {
        assert!(
            wrap_angle_pi(oracle_chi(axis.dihedral_atoms.map(new)) - angle)
                .unwrap()
                .abs()
                < 1e-12
        );
    }
    for bond in &fixture.bonds {
        let [a, b] = bond.atoms;
        assert!(((old(a) - old(b)).norm() - (new(a) - new(b)).norm()).abs() < 1e-12);
    }
    for atom in &fixture.atoms {
        let adjacent: Vec<_> = fixture
            .bonds
            .iter()
            .filter_map(|bond| {
                let [a, b] = bond.atoms;
                if a == atom.id {
                    Some(b)
                } else if b == atom.id {
                    Some(a)
                } else {
                    None
                }
            })
            .collect();
        let cosine = |coordinates: &dyn Fn(AtomId) -> Vec3, a, b| {
            let a = coordinates(a) - coordinates(atom.id);
            let b = coordinates(b) - coordinates(atom.id);
            a.dot(b) / (a.norm() * b.norm())
        };
        for (j, &a) in adjacent.iter().enumerate() {
            for &b in &adjacent[..j] {
                assert!((cosine(&old, a, b) - cosine(&new, a, b)).abs() < 1e-12);
            }
        }
    }
    for (center, arms) in [("CA", ["N", "C", "CB"]), ("CB", ["CA", "CG", "HB2"])] {
        let center = fixture.id(key, center);
        let [a, b, c] = arms.map(|name| fixture.id(key, name));
        let original = signed_volume(old(center), old(a), old(b), old(c));
        let transformed = signed_volume(new(center), new(a), new(b), new(c));
        assert!(original.abs() > 0.1);
        assert!((original - transformed).abs() < 1e-12);
    }
}

#[test]
fn pocket_geometry_cap_and_explicit_exclusion_reasons() {
    let mut fixture = Fixture::default();
    fixture.serine(residue('A', 2), 0.0, 1.0, true);
    fixture.serine(residue('B', 2), 4.2, -1.0, true);
    fixture.serine(residue('C', 2), 12.0, 1.0, false);
    for (chain, name, x) in [
        ('D', "GLY", 6.0),
        ('E', "ALA", 7.0),
        ('F', "PRO", 8.0),
        ('G', "CYX", 9.0),
        ('H', "LYS", 10.0),
        ('I', "CYS", 11.0),
    ] {
        let key = residue(chain, 2);
        fixture.backbone(key, name, x, 1.0, true);
        if name == "LYS" {
            fixture.atom(key, name, "CB", (x, 0.0, 1.50));
            fixture.edges(key, &[("CA", "CB")]);
        }
    }
    let sg = fixture.atom(residue('I', 2), "CYS", "SG", (11.1, 0.0, 1.0));
    let partner = fixture.atom(residue('S', 2), "CYS", "SG", (11.1, 1.8, 1.0));
    fixture.join(sg, partner);
    fixture.serine(residue('Z', 2), 90.0, 1.0, true);

    let receptor = fixture.receptor();
    let region = PocketRegion::Box(
        SearchBox::new(Vec3::new(6.0, 0.0, 0.0), Vec3::new(16.0, 8.0, 8.0)).unwrap(),
    );
    let pocket = Pocket::select(
        &receptor,
        PocketSelection {
            region,
            ..sphere(Vec3::ZERO, 1.0, 1)
        },
    )
    .unwrap();
    assert_eq!(pocket.mobile_residues()[0].residue, residue('B', 2));
    let reasons: BTreeMap<_, _> = pocket
        .excluded_residues()
        .iter()
        .map(|excluded| (excluded.residue, excluded.reason))
        .collect();
    for (chain, reason) in [
        ('A', Exclusion::MobileResidueCap),
        ('C', Exclusion::UnknownBackboneAngles),
        ('D', Exclusion::Glycine),
        ('E', Exclusion::Alanine),
        ('F', Exclusion::CyclicProline),
        ('G', Exclusion::Disulfide),
        ('H', Exclusion::MissingHeavyAtoms),
        ('I', Exclusion::Disulfide),
    ] {
        assert_eq!(reasons[&residue(chain, 2)], reason);
    }
    assert!(!reasons.contains_key(&residue('Z', 2)));
    let remote = Pocket::select(&receptor, sphere(Vec3::new(90.0, 0.0, 0.0), 0.4, 16)).unwrap();
    assert_eq!(remote.mobile_residues()[0].residue, residue('Z', 2));
}

#[test]
fn custom_priors_wrap_validate_and_are_order_independent() {
    let bin = |phi, chi, probability| RotamerBin {
        residue_name: "SER".into(),
        backbone_center: Some(BackboneAngles { phi, psi: 0.0 }),
        rotamers: vec![RotamerPrior {
            chi: vec![chi],
            probability,
        }],
    };
    let left = bin(PI - 0.1, -PI, 1.0);
    let right = bin(0.0, 0.7, 1.0);
    let table = RotamerTable::new("periodic", vec![left.clone(), right.clone()]).unwrap();
    let reordered = RotamerTable::new("periodic", vec![right, left]).unwrap();
    assert_eq!(table.sha256(), reordered.sha256());
    let query = BackboneAngles {
        phi: -PI + 0.05 + TAU,
        psi: 0.0,
    };
    assert_eq!(table.query("SER", query).unwrap().unwrap()[0].chi, vec![PI]);
    assert!(table.query("LYS", query).unwrap().is_none());
    assert!(table
        .query(
            "SER",
            BackboneAngles {
                phi: f64::NAN,
                psi: 0.0
            }
        )
        .is_err());
    for invalid in [
        vec![bin(PI, 0.5, 1.0), bin(-PI, 0.7, 1.0)],
        vec![bin(0.0, PI + 0.1, 1.0)],
        vec![bin(0.0, 0.0, 0.5)],
        vec![bin(0.0, 0.0, f64::NAN)],
    ] {
        assert!(matches!(
            RotamerTable::new("invalid", invalid),
            Err(RotamerError::InvalidTable(_))
        ));
    }
    let mut duplicate = bin(0.0, PI, 0.5);
    duplicate.rotamers.push(RotamerPrior {
        chi: vec![-PI],
        probability: 0.5,
    });
    assert!(RotamerTable::new("duplicate", vec![duplicate]).is_err());
    let heuristic = RotamerTable::heuristic();
    let lys = heuristic.query("LYS", query).unwrap().unwrap();
    assert_eq!(lys.len(), 81);
    assert!((lys.iter().map(|r| r.probability).sum::<f64>() - 1.0).abs() < 1e-12);
}

fn coupled_fixture() -> Fixture {
    let mut fixture = Fixture::default();
    fixture.serine(residue('A', 2), 0.0, 1.0, true);
    fixture.serine(residue('B', 2), 4.2, -1.0, true);
    fixture
}

/// Flat all-pairs oracle for the two serines. Only OG moves and all
/// same-residue distances other than OG--O are within three bonds.
fn serine_overlap_oracle(fixture: &Fixture, member: &BTreeMap<AtomId, Vec3>) -> [f64; 3] {
    let mut totals = [0.0_f64; 3];
    let radius = |element| match element {
        Element::C => 1.70,
        Element::N => 1.55,
        Element::O => 1.52,
        _ => panic!("unexpected test element"),
    };
    for (i, first) in fixture.atoms.iter().enumerate() {
        let mut near = BTreeSet::from([first.id]);
        for _ in 0..3 {
            let one_more: Vec<_> = fixture
                .bonds
                .iter()
                .flat_map(|bond| {
                    let [a, b] = bond.atoms;
                    [(a, b), (b, a)]
                        .into_iter()
                        .filter_map(|(a, b)| near.contains(&a).then_some(b))
                })
                .collect();
            near.extend(one_more);
        }
        for second in &fixture.atoms[..i] {
            let moving = usize::from(first.name == "OG") + usize::from(second.name == "OG");
            if moving == 0 || near.contains(&second.id) {
                continue;
            }
            let distance = (member[&first.id] - member[&second.id]).norm();
            let overlap = (radius(first.element) + radius(second.element) - distance).max(0.0);
            totals[moving - 1] += overlap * overlap;
            totals[2] = totals[2].max(overlap);
        }
    }
    totals
}

#[test]
fn coupled_packing_relaxes_mobile_mobile_clashes_and_replays_across_orderings() {
    let fixture = coupled_fixture();
    let pocket_spec = sphere(Vec3::new(2.1, 0.0, 1.5), 3.1, 16);
    let receptor = fixture.receptor();
    let pocket = Pocket::select(&receptor, pocket_spec.clone()).unwrap();
    assert_eq!(pocket.mobile_residues().len(), 2);
    let table = RotamerTable::heuristic();
    let config = PackingConfig {
        seed: 391,
        requested_members: 8,
        prior_scale: Some(0.03),
        max_overlap_angstrom: 1.25,
        ..PackingConfig::default()
    };
    let result = pack(&pocket, &table, &config).unwrap();
    assert_eq!(
        result,
        pack_with_chain_order(&pocket, &table, &config, &[3, 1, 0, 2]).unwrap()
    );
    assert_eq!(
        result.counts.proposals_attempted,
        result.counts.proposal_budget
    );
    assert!(result.counts.accepted_moves > 0);
    assert!(result.counts.clash_filtered_proposals > 0);
    assert_eq!(
        result.counts.proposals_attempted,
        result.counts.clash_filtered_proposals
            + result.counts.duplicate_proposals
            + result.counts.diversity_pruned
            + result.counts.capacity_pruned
            + result.members.len()
            - 1
    );
    let reference = &result.members[0];
    assert_eq!(reference.id, "reference");
    assert!(reference.origin.is_none());
    assert!(reference.steric.mobile_mobile > 2.0);
    assert!((reference.statistical_penalty.unwrap().0 - 2.0 * 3.0_f64.ln()).abs() < 1e-12);
    assert!(result.members.len() > 2);
    let best = &result.members[1];
    assert!(best.steric.mobile_mobile < 1e-12, "{:?}", best.steric);
    assert!(best.steric.total() < reference.steric.total());
    assert!(
        best.chi.iter().zip(&reference.chi).all(|(a, b)| a != b),
        "{:?}",
        best.chi
    );
    assert!(result.members[1..]
        .iter()
        .all(|member| member.steric.max_overlap_angstrom <= config.max_overlap_angstrom));

    let original: Vec<_> = fixture.atoms.iter().map(|atom| atom.position).collect();
    let mobile: BTreeSet<_> = result
        .mobile_residues
        .iter()
        .flat_map(|r| r.axes[0].moving_atoms.iter().copied())
        .collect();
    for (i, member) in result.members.iter().enumerate() {
        let [mobile_fixed, mobile_mobile, max_overlap] =
            serine_overlap_oracle(&fixture, &sorted_coords(&result, i));
        assert!((member.steric.mobile_fixed - mobile_fixed).abs() < 1e-12);
        assert!((member.steric.mobile_mobile - mobile_mobile).abs() < 1e-12);
        assert!((member.steric.max_overlap_angstrom - max_overlap).abs() < 1e-12);
        for ((&id, &position), &old) in result
            .atom_ids
            .iter()
            .zip(&member.coordinates)
            .zip(&original)
        {
            if !mobile.contains(&id) || member.id == "reference" {
                assert_exact(old, position);
            }
        }
    }
    let hashes: BTreeSet<_> = result.members.iter().map(|m| &m.structure_sha256).collect();
    assert_eq!(hashes.len(), result.members.len());
    assert!(result
        .members
        .iter()
        .all(|member| member.policy_sha256 == reference.policy_sha256));
    let mut permuted = fixture.clone();
    permuted.atoms.rotate_left(5);
    permuted.atoms.reverse();
    permuted.bonds.reverse();
    for bond in &mut permuted.bonds {
        bond.atoms.reverse();
    }
    let permuted_receptor = permuted.receptor();
    let permuted_pocket = Pocket::select(&permuted_receptor, pocket_spec).unwrap();
    let replay = pack(&permuted_pocket, &table, &config).unwrap();
    assert_eq!(result.counts, replay.counts);
    assert_eq!(result.mobile_residues, replay.mobile_residues);
    for (i, (left, right)) in result.members.iter().zip(&replay.members).enumerate() {
        assert_eq!(sorted_coords(&result, i), sorted_coords(&replay, i));
        assert_eq!(left.provenance_sha256, right.provenance_sha256);
        assert_eq!(left.steric, right.steric);
    }
}

#[test]
fn undeclared_ligand_records_are_rejected_and_metal_contact_stays_fixed() {
    let mut fixture = coupled_fixture();
    let spec = sphere(Vec3::new(2.1, 0.0, 1.5), 3.1, 16);
    let ligand = fixture.atom(residue('L', 1), "LIG", "C1", (2.0, 0.0, 1.5));
    fixture.atoms.last_mut().unwrap().kind = AtomRecordKind::Hetatm;
    assert!(matches!(
        Receptor::new(fixture.atoms.clone(), &fixture.bonds, "unfiltered-complex"),
        Err(RotamerError::InvalidInput("unsupported receptor component"))
    ));
    fixture.atoms.retain(|atom| atom.id != ligand);
    let metal = fixture.atom(residue('M', 1), "ZN", "ZN", (-1.0, 0.0, 1.5));
    let metal_atom = fixture.atoms.last_mut().unwrap();
    metal_atom.kind = AtomRecordKind::Hetatm;
    metal_atom.element = Element::Zn;
    let receptor = fixture.receptor();
    let pocket = Pocket::select(&receptor, spec).unwrap();
    assert_eq!(pocket.mobile_residues().len(), 1);
    assert_eq!(pocket.mobile_residues()[0].residue, residue('B', 2));
    assert!(pocket.excluded_residues().iter().any(|row| {
        row.residue == residue('A', 2) && row.reason == Exclusion::CovalentOrMetalContext
    }));
    let result = pack(
        &pocket,
        &RotamerTable::heuristic(),
        &PackingConfig::default(),
    )
    .unwrap();
    for i in 0..result.members.len() {
        assert_exact(sorted_coords(&result, i)[&metal], Vec3::new(-1.0, 0.0, 1.5));
    }
}

#[test]
fn diversity_shortfall_reference_and_provenance_invalidation() {
    let fixture = coupled_fixture();
    let receptor = fixture.receptor();
    let spec = sphere(Vec3::new(2.1, 0.0, 1.5), 3.1, 16);
    let pocket = Pocket::select(&receptor, spec.clone()).unwrap();
    let config = PackingConfig {
        seed: 391,
        requested_members: 32,
        min_heavy_rmsd_angstrom: 20.0,
        max_overlap_angstrom: 4.0,
        ..PackingConfig::default()
    };
    let table = RotamerTable::heuristic();
    let result = pack(&pocket, &table, &config).unwrap();
    assert_eq!(result.members.len(), 1);
    assert_eq!(result.counts.shortfall, 31);
    assert!(result.counts.diversity_pruned > 0);
    assert!(result.counts.duplicate_proposals > 0);
    assert!(result.members[0].statistical_penalty.is_none());

    let mut variant = spec.clone();
    variant.frame_id = "another-frame".into();
    let frame = pack(
        &Pocket::select(&receptor, variant).unwrap(),
        &table,
        &config,
    )
    .unwrap();
    let variant = sphere(Vec3::new(2.1, 0.0, 1.5), 3.2, 16);
    let region = pack(
        &Pocket::select(&receptor, variant).unwrap(),
        &table,
        &config,
    )
    .unwrap();
    let seed = pack(
        &pocket,
        &table,
        &PackingConfig {
            seed: 392,
            ..config.clone()
        },
    )
    .unwrap();
    let modified =
        Receptor::new(fixture.atoms.clone(), &fixture.bonds, "other-preparation").unwrap();
    let state = pack(&Pocket::select(&modified, spec).unwrap(), &table, &config).unwrap();
    for other in [&frame, &region, &seed] {
        assert_eq!(
            result.members[0].structure_sha256,
            other.members[0].structure_sha256
        );
        assert_ne!(
            result.members[0].policy_sha256,
            other.members[0].policy_sha256
        );
        assert_ne!(
            result.members[0].provenance_sha256,
            other.members[0].provenance_sha256
        );
    }
    assert_ne!(
        result.members[0].structure_sha256,
        state.members[0].structure_sha256
    );
    assert_ne!(
        result.members[0].policy_sha256,
        state.members[0].policy_sha256
    );

    let missing = RotamerTable::new(
        "val-only",
        vec![RotamerBin {
            residue_name: "VAL".into(),
            backbone_center: None,
            rotamers: vec![RotamerPrior {
                chi: vec![FRAC_PI_3],
                probability: 1.0,
            }],
        }],
    )
    .unwrap();
    let missing = pack(&pocket, &missing, &config).unwrap();
    assert_eq!(missing.counts.proposals_attempted, 0);
    assert_eq!(missing.counts.shortfall, 31);
    assert!(missing.mobile_residues.is_empty());
    assert_eq!(
        missing
            .excluded_residues
            .iter()
            .filter(|r| r.reason == Exclusion::MissingRotamerPrior)
            .count(),
        2
    );
}

#[test]
fn malformed_and_unbounded_inputs_are_rejected() {
    let fixture = coupled_fixture();
    let mut invalid = fixture.clone();
    invalid.atoms[0].position.x = f64::INFINITY;
    assert!(Receptor::new(invalid.atoms, &invalid.bonds, "invalid").is_err());
    let mut invalid = fixture.clone();
    invalid.atoms[0].id = invalid.atoms[1].id;
    assert!(Receptor::new(invalid.atoms, &invalid.bonds, "invalid").is_err());
    let mut invalid = fixture.clone();
    invalid.bonds[0].atoms[1] = AtomId(usize::MAX);
    assert!(Receptor::new(invalid.atoms, &invalid.bonds, "invalid").is_err());
    let mut invalid = fixture.clone();
    invalid.bonds.push(invalid.bonds[0]);
    assert!(Receptor::new(invalid.atoms, &invalid.bonds, "invalid").is_err());
    let receptor = fixture.receptor();
    for spec in [
        sphere(Vec3::ZERO, 1.0, 0),
        sphere(Vec3::ZERO, 1.0, 17),
        sphere(Vec3::ZERO, -1.0, 1),
        sphere(Vec3::ZERO, f64::INFINITY, 1),
    ] {
        assert!(matches!(
            Pocket::select(&receptor, spec),
            Err(RotamerError::InvalidPolicy(_))
        ));
    }
    let pocket = Pocket::select(&receptor, sphere(Vec3::ZERO, 5.0, 16)).unwrap();
    assert!(pocket
        .coordinates_for(&[vec![f64::NAN], vec![FRAC_PI_2]])
        .is_err());
    assert!(pocket.coordinates_for(&[vec![1.0]]).is_err());
    let table = RotamerTable::heuristic();
    for config in [
        PackingConfig {
            proposals_per_chain: usize::MAX,
            ..PackingConfig::default()
        },
        PackingConfig {
            requested_members: 33,
            ..PackingConfig::default()
        },
        PackingConfig {
            prior_scale: Some(f64::NAN),
            ..PackingConfig::default()
        },
        PackingConfig {
            temperature: 0.0,
            ..PackingConfig::default()
        },
    ] {
        assert!(matches!(
            pack(&pocket, &table, &config),
            Err(RotamerError::InvalidPolicy(_))
        ));
    }
    assert!(
        pack_with_chain_order(&pocket, &table, &PackingConfig::default(), &[0, 1, 1, 3]).is_err()
    );
}

#[test]
fn gateway_rows_require_declared_graph_and_prepared_receptor_packs_in_its_frame() {
    let fixture = coupled_fixture();
    let mut pdb = String::new();
    let index: BTreeMap<_, _> = fixture
        .atoms
        .iter()
        .enumerate()
        .map(|(i, a)| (a.id, AtomId(i + 1)))
        .collect();
    for atom in &fixture.atoms {
        use std::fmt::Write;
        writeln!(
            pdb,
            "ATOM  {:>5} {:^4} {:>3} {}{:>4}    {:>8.3}{:>8.3}{:>8.3}{:>6.2}{:>6.2}          {:>2}",
            index[&atom.id].0,
            atom.name,
            atom.residue_name,
            atom.residue.chain,
            atom.residue.residue_seq,
            atom.position.x,
            atom.position.y,
            atom.position.z,
            1.0,
            0.0,
            atom.element.symbol()
        )
        .unwrap();
    }
    let records = parse_pdb_raw_records(pdb.as_bytes(), PdbDialect::Pdb).unwrap();
    let declared: Vec<_> = fixture
        .bonds
        .iter()
        .map(|bond| ReceptorBond {
            atoms: bond.atoms.map(|id| index[&id]),
            ..*bond
        })
        .collect();
    let parsed = Receptor::from_gateway(&records.atoms, &declared, &records.source_sha256).unwrap();
    let pocket = Pocket::select(&parsed, sphere(Vec3::new(2.1, 0.0, 1.5), 3.1, 16)).unwrap();
    assert_eq!(pocket.mobile_residues().len(), 2);
    let unbonded = Receptor::from_gateway(&records.atoms, &[], &records.source_sha256).unwrap();
    assert!(
        Pocket::select(&unbonded, sphere(Vec3::new(2.1, 0.0, 1.5), 3.1, 16))
            .unwrap()
            .mobile_residues()
            .is_empty()
    );
    let mut unresolved = records.atoms.clone();
    unresolved[0].info.altloc = Some('A');
    assert!(Receptor::from_gateway(&unresolved, &declared, &records.source_sha256).is_err());

    let fixture_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    let ligand = load_prepared_molecule(&fixture_root.join("rigid_ligand.fdmol")).unwrap();
    assert!(Receptor::from_prepared(&ligand).is_err());
    let molecule =
        load_prepared_molecule(&fixture_root.join("pdb_complexes/3ptb/receptor.fdmol")).unwrap();
    let receptor = Receptor::from_prepared(&molecule).unwrap();
    // This sphere is centered on a residue in the supplied receptor frame.
    let spec = sphere(Vec3::new(-8.084, 8.707, 19.112), 6.0, 4);
    let pocket = Pocket::select(&receptor, spec).unwrap();
    assert!(
        !pocket.mobile_residues().is_empty(),
        "{:?}",
        pocket.excluded_residues()
    );
    let result = pack(
        &pocket,
        &RotamerTable::heuristic(),
        &PackingConfig {
            chains: 2,
            proposals_per_chain: 36,
            requested_members: 4,
            ..PackingConfig::default()
        },
    )
    .unwrap();
    assert!(result.members.len() > 1, "{:?}", result.counts);
    for ((atom, &id), &position) in molecule
        .atoms
        .iter()
        .zip(&result.atom_ids)
        .zip(&result.members[0].coordinates)
    {
        assert_eq!(id.0, atom.raw.serial as usize);
        assert_exact(atom.raw.position_angstrom, position);
    }
}
