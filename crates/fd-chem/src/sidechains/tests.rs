#![cfg(test)]
use super::*;

fn fixture(id: &str) -> PreparedMolecule {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/pdb_complexes")
        .join(id)
        .join("receptor.fdmol");
    load_sidechain_receptor(&path).unwrap().molecule
}

#[test]
fn pinned_receptors_generate_alternates() {
    for (id, center) in [
        ("3ptb", Vec3::new(-1.8555, 14.366, 16.748)),
        ("1stp", Vec3::new(11.4195, 2.371, -11.3725)),
    ] {
        let mol = fixture(id);
        let g = generate(&mol, center, Vec3::new(20., 20., 20.), 42)
            .unwrap_or_else(|why| panic!("{id}: {why}"));
        assert_eq!(g.selected.len(), 8);
        assert_eq!(g.trials.len(), 128);
        assert!(
            g.members.len() > 1 && g.members.len() <= 8,
            "{id}: {:?}",
            g.trials
        );
        assert!(g.pair_visits > 0 && g.pair_visits <= g.pair_visit_limit);
    }
}

const MINI: &str = include_str!("../../../../fixtures/mini_receptor.pdbqt");
const MANIFEST: &str = include_str!("../../../../fixtures/mini_receptor.fdmol");
fn mini(pdbqt: &str, extra_bond: &str) -> PreparedMolecule {
    let mut manifest = MANIFEST
        .lines()
        .filter(|l| !l.starts_with("input_sha256 "))
        .collect::<Vec<_>>()
        .join("\n");
    manifest.push('\n');
    manifest.push_str(extra_bond);
    crate::prepare_molecule(&manifest, pdbqt).unwrap()
}
#[test]
fn prepared_serine_excludes_one_four_strain_and_scores_allowed_one_five_pair() {
    use fd_scoring::profiles::TypedSite;
    use fd_scoring::sidechain::{RotamerMode, SidechainInput, SidechainOracle};
    let mol = mini(MINI, "");
    // OG, N, CA, CB, C, O in site order; input also contains hydrogens.
    let sites = [107, 101, 103, 106, 104, 105].map(|serial| {
        let atom_index = mol.serial_to_index[&serial];
        let atom = &mol.atoms[atom_index];
        TypedSite {
            atom_index,
            site_type: atom.xs_type.unwrap().scorer_site_type(),
            position: atom.raw.position_angstrom,
        }
    });
    let bonds = [(1, 2), (2, 3), (3, 0), (2, 4), (4, 5)];
    for sites_len in [5, 6] {
        let sites = &sites[..sites_len];
        let pairs = sidechain_strain_pairs(&mol, sites, &[0]).unwrap();
        assert_eq!(
            pairs.as_slice(),
            if sites_len == 5 {
                &[][..]
            } else {
                &[(0, 5)][..]
            }
        );
        for profile in ["vina", "vinardo"] {
            let oracle = SidechainOracle::new(
                profile,
                SidechainInput {
                    receptor: sites,
                    mobile_atoms: &[0],
                    strain_pairs: &pairs,
                    bonds: &bonds[..sites_len - 1],
                    chi_path: &[1, 2, 3, 0],
                    environment: &[],
                },
                &[RotamerMode {
                    frequency: 1.0,
                    center_radians: vec![0.1],
                }],
                0.596,
            )
            .unwrap();
            let chi = 0.54;
            let step = 1e-6;
            let row = oracle.evaluate(&[chi]).unwrap();
            let strain = |chi| oracle.evaluate(&[chi]).unwrap().energy.strain;
            let derivative = (strain(chi + step) - strain(chi - step)) / (2.0 * step);
            if sites_len == 5 {
                assert_eq!(
                    (row.energy.strain, row.d_energy_d_chi[0].strain, derivative),
                    (0.0, 0.0, 0.0)
                );
            } else {
                assert!(
                    row.energy.strain.abs() > 1e-8 && row.d_energy_d_chi[0].strain.abs() > 1e-8
                );
                assert!((derivative - row.d_energy_d_chi[0].strain).abs() < 3e-8);
            }
            assert!(row.energy.rotamer_prior > 0.0);
        }
    }
    for invalid in [&[0, 0][..], &[sites.len()][..]] {
        assert!(sidechain_strain_pairs(&mol, &sites, invalid).is_err());
    }
    let mut duplicated = sites;
    duplicated[1] = duplicated[0];
    assert!(sidechain_strain_pairs(&mol, &duplicated, &[0]).is_err());
}

fn box_size() -> Vec3 {
    Vec3::new(6., 6., 6.)
}

#[test]
fn serine_graph_hydrogen_geometry_and_replay() {
    let mol = mini(MINI, "");
    let center = Vec3::new(3., 0., 1.);
    let g = generate(&mol, center, box_size(), 15).unwrap();
    assert_eq!(g, generate(&mol, center, box_size(), 15).unwrap());
    assert_eq!(g.selected.len(), 1);
    assert!(g
        .skipped
        .iter()
        .any(|(_, r)| r.starts_with("missing-heavy-atom")));
    assert_eq!(g.trials.len(), 128);
    assert!(g.trials.iter().any(|t| t.outcome == "no-op"));
    assert!(g.members.len() >= 3);
    let p = &g.members[0].positions;
    let map = |serial| mol.serial_to_index[&serial];
    for m in &g.members[1..] {
        let q = &m.positions;
        for (&serial, &idx) in &mol.serial_to_index {
            assert_eq!(p[idx] != q[idx], matches!(serial, 107 | 108));
        }
        for b in &mol.bonds {
            let (a, c) = (b.atom_a, b.atom_b);
            assert!(((p[a] - p[c]).norm() - (q[a] - q[c]).norm()).abs() < 1e-12);
            for k in mol.bonds.iter().filter_map(|other| {
                if other.atom_a == c {
                    Some(other.atom_b)
                } else if other.atom_b == c {
                    Some(other.atom_a)
                } else {
                    None
                }
            }) {
                let dot = |xyz: &[Vec3]| (xyz[a] - xyz[c]).dot(xyz[k] - xyz[c]);
                assert!((dot(p) - dot(q)).abs() < 1e-10);
            }
        }
        let sense = |xyz: &[Vec3]| {
            let c = xyz[map(103)];
            (xyz[map(101)] - c).dot((xyz[map(104)] - c).cross(xyz[map(106)] - c))
        };
        assert_eq!(sense(p).signum(), sense(q).signum());
        let a = p[map(101)] - p[map(103)];
        let b = p[map(106)] - p[map(103)];
        let c = q[map(107)] - q[map(106)];
        let left = a.cross(b);
        let right = c.cross(b);
        let angle = b
            .try_normalize(1e-9)
            .unwrap()
            .dot(left.cross(right))
            .atan2(left.dot(right));
        assert!(wrap(angle - m.chis[0][0]).abs() < 1e-12);
    }
    let changed = MINI
        .lines()
        .filter(|l| l.starts_with("ATOM") || l.starts_with("HETATM"))
        .rev()
        .collect::<Vec<_>>()
        .join("\n");
    let reordered = generate(&mini(&changed, ""), center, box_size(), 15).unwrap();
    assert_eq!(reordered.selected, g.selected);
    for (left, right) in g.members.iter().zip(reordered.members) {
        for (a, b) in left.positions.iter().zip(right.positions.iter().rev()) {
            assert!((*a - *b).norm() < 1e-10);
        }
    }
    assert!(diverse(
        &[vec![179_f64.to_radians()]],
        &[vec![150_f64.to_radians()]]
    ));
    assert!(!diverse(
        &[vec![179_f64.to_radians()]],
        &[vec![(-179_f64).to_radians()]]
    ));
}

#[test]
fn excludes_unsupported_contexts_and_identifies_metal_and_atom() {
    let center = Vec3::new(3., 0., 1.);
    for (text, extra, why) in [
        (MINI.replace("SER A", "PRO A"), "", "cyclic-proline"),
        (
            MINI.replacen(" OG  SER", " OX  SER", 1),
            "",
            "missing-heavy-atom OG",
        ),
        (
            MINI.replacen(" OG  SER", " OG ASER", 1),
            "",
            "ambiguous-residue-record",
        ),
        (
            MINI.to_string(),
            "bond 107 120 single aromatic=false rotatable=false",
            "cross-residue-bond 107 120",
        ),
        (
            MINI.replace("   9.900   1.500   0.000", "   6.400  -0.780   1.220"),
            "",
            "metal-proximity atom=107 metal=200",
        ),
    ] {
        let mol = mini(&text, extra);
        let xyz: Vec<_> = mol.atoms.iter().map(|a| a.raw.position_angstrom).collect();
        let (selected, skipped) = residues::eligible(
            &mol,
            &xyz,
            &SearchBox::new(center, box_size()).unwrap(),
            &residues::metals(&mol),
        );
        assert!(selected.is_empty(), "{why}");
        assert!(
            skipped.iter().any(|(_, reason)| reason == why),
            "{why}: {skipped:?}"
        );
    }
    // A free cysteine can rotate, but a graph-declared disulfide fixes its sulfur.
    let cysteine = MINI
        .replace("SER A", "CYS A")
        .replace(" OG  CYS", " SG  CYS")
        .replace("-0.380 OA", "-0.380 SA")
        .replace(" CG  HIS", " SG  CYS")
        .replace("0.090 A", "0.090 SA");
    let mol = mini(
        &cysteine,
        "bond 107 120 single aromatic=false rotatable=false",
    );
    let xyz: Vec<_> = mol.atoms.iter().map(|a| a.raw.position_angstrom).collect();
    let (_, skipped) = residues::eligible(
        &mol,
        &xyz,
        &SearchBox::new(center, box_size()).unwrap(),
        &[],
    );
    assert!(skipped.iter().any(|(_, r)| r == "disulfide-cys 107 120"));
}

#[test]
fn checks_metal_and_hard_clashes_on_the_exact_serialization() {
    let mol = mini(MINI, "");
    let original: Vec<_> = mol.atoms.iter().map(|a| a.raw.position_angstrom).collect();
    let i = mol.serial_to_index[&107];
    let m = mol.serial_to_index[&200];
    let mut xyz = original.clone();
    xyz[i] = xyz[m] + Vec3::new(3.0004, 0., 0.);
    assert_eq!(residues::metal_contact(&mol, &xyz, &[i], &[m]), None);
    let rounded = project(&original, &xyz, &[i]).unwrap();
    assert!(residues::metal_contact(&mol, &rounded, &[i], &[m]).is_some());
    let mut packing = Packing::new(&mol, &[i]).unwrap();
    let fixed = mol.serial_to_index[&120];
    // A PDBQT rounding cell intersects the interior of a unit sphere.
    xyz[i] = xyz[fixed] + Vec3::new(-0.79949, 0.60049, 0.02549);
    assert!(packing.score(&xyz, &mol).is_ok());
    assert!(packing
        .score(&project(&original, &xyz, &[i]).unwrap(), &mol)
        .is_err());
    for &(a, b) in &packing.pairs {
        assert!(mol.atoms[a].xs_type.is_some() && mol.atoms[b].xs_type.is_some());
        assert!(!mol.bonded_exclusions.contains_key(&(a.min(b), a.max(b))));
    }
}

#[test]
fn coupled_walk_records_metal_rejection_after_pdbqt_projection() {
    // SER:p places OG at 3.000295 Å from this Zn; encoding gives 2.999994 Å.
    let pdbqt = MINI.replace("   9.900   1.500   0.000", "  -1.349  -2.400   1.040");
    let g = generate(&mini(&pdbqt, ""), Vec3::new(3., 0., 1.), box_size(), 15).unwrap();
    assert_eq!(g.selected.len(), 1);
    let proposals: Vec<_> = g.trials.iter().filter(|t| t.proposal == "p").collect();
    assert!(!proposals.is_empty());
    assert!(proposals.iter().all(
        |t| t.outcome == "rounded-metal-proximity atom=107 metal=200" && t.packing_score.is_none()
    ));
    assert!(g
        .members
        .iter()
        .all(|m| wrap(m.chis[0][0] - 66_f64.to_radians()).abs() > 1e-9));
}

#[test]
fn source_mobile_only_errors_keep_the_input_as_a_rigid_member() {
    let mixed = MINI
        .lines()
        .map(|line| {
            if line.starts_with("ATOM    107") || line.starts_with("ATOM    108") {
                line.replace("SER A   1", "SER A0001")
            } else {
                line.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    let stretched = MINI
        .replace("   3.400", "   3.900")
        .replace("   3.720", "   4.220");
    // Rotate the OG/HG arm onto the CA–CB line but retain a normal CB–OG length.
    let collinear = MINI
        .replace("   3.400  -0.780   1.220", "   2.464  -1.468   2.356")
        .replace("   3.720  -1.250   2.000", "   2.784  -1.938   3.136");
    let clash = MINI
        .replace("   9.900   1.500   0.000", "   3.650  -0.780   1.220")
        .replace("0.000 Zn", "0.000 Cl");
    for (pdbqt, reason) in [
        (&mixed, "ambiguous-residue-identity"),
        (&stretched, "input-mobile-bond-length 106 107"),
        (&collinear, "input-mobile-bond-angle"),
        (&clash, "input-heavy-atom-clash 107 200"),
    ] {
        let mol = mini(pdbqt, "");
        let g = generate(&mol, Vec3::new(3., 0., 1.), box_size(), 5).unwrap();
        assert!(
            g.selected.is_empty() && g.trials.is_empty(),
            "{reason}: {:?}",
            g.selected
        );
        assert!(
            g.skipped.iter().any(|(_, why)| why.starts_with(reason)),
            "{reason}: {:?}",
            g.skipped
        );
        assert_eq!(g.members.len(), 1);
        assert_eq!(
            g.members[0].positions,
            mol.atoms
                .iter()
                .map(|a| a.raw.position_angstrom)
                .collect::<Vec<_>>()
        );
        if reason.starts_with("input-heavy-atom-clash") {
            assert!(g.pair_visits > 0);
        }
    }
}

#[test]
fn skipped_source_geometry_leaves_all_eight_slots_available() {
    // Nine disconnected serines at equal box distance. Only residue 1 has a
    // stretched bond. The last residue must still receive the eighth slot.
    let mut pdbqt = String::new();
    let mut bonds = String::new();
    for copy in 0..9 {
        for line in MINI.lines().filter(|s| s.contains("SER A")) {
            let atom = crate::parse_atom_record(line).unwrap();
            let mut row = line.to_owned();
            row.replace_range(6..11, &format!("{:5}", atom.serial + copy * 100));
            row.replace_range(22..26, &format!("{:4}", copy + 1));
            row.replace_range(
                38..46,
                &format!("{:8.3}", atom.position_angstrom.y + 10. * f64::from(copy)),
            );
            if copy == 0 && matches!(atom.serial, 107 | 108) {
                row.replace_range(30..38, &format!("{:8.3}", atom.position_angstrom.x + 0.5));
            }
            pdbqt.push_str(&row);
            pdbqt.push('\n');
        }
        for line in MANIFEST.lines().filter(|s| s.starts_with("bond 10")) {
            let fields: Vec<_> = line.split_ascii_whitespace().collect();
            let a: u32 = fields[1].parse().unwrap();
            let b: u32 = fields[2].parse().unwrap();
            bonds.push_str(&format!(
                "bond {} {} {}\n",
                a + copy * 100,
                b + copy * 100,
                fields[3..].join(" ")
            ));
        }
    }
    let header = MANIFEST
        .lines()
        .filter(|s| !s.starts_with("input_sha256 ") && !s.starts_with("bond "))
        .collect::<Vec<_>>()
        .join("\n");
    let mol = crate::prepare_molecule(&format!("{header}\n{bonds}"), &pdbqt).unwrap();
    let g = generate(&mol, Vec3::new(3., 40., 1.), Vec3::new(12., 100., 12.), 42).unwrap();
    assert_eq!(g.selected.len(), 8);
    assert!(g.selected.iter().any(|s| s == "41/9/20/SER"));
    assert!(g
        .skipped
        .iter()
        .any(|(id, why)| id == "41/1/20/SER" && why.starts_with("input-mobile-bond-length")));
    for member in &g.members {
        assert_eq!(member.positions[..8], g.members[0].positions[..8]);
    }
}

/// Hand-built molecules reach `generate` through public fields; each must be
/// an error, not an out-of-bounds index or an indeterminate metal contact.
#[test]
fn generate_rejects_malformed_graphs_without_panicking() {
    let base = mini(MINI, "");
    let center = Vec3::new(3., 0., 1.);
    let og = base.serial_to_index[&107];
    let zn = base.serial_to_index[&200];
    let run = |mol: &PreparedMolecule| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            generate(mol, center, box_size(), 15)
        }))
    };
    // Positive control: the valid input still generates.
    assert!(run(&base).unwrap().is_ok());

    let mut cases: Vec<(&str, PreparedMolecule)> = Vec::new();
    let mut endpoint = base.clone();
    endpoint.bonds[0].atom_b = endpoint.atoms.len();
    cases.push(("bond endpoint", endpoint));
    let mut serial = base.clone();
    serial.serial_to_index.insert(107, og + 1);
    cases.push(("serial map", serial));
    let mut short = base.clone();
    short.atoms[og].raw.raw_record.truncate(20);
    cases.push(("short record", short));
    // A two-byte character occupying bytes 19 and 20 straddles the byte-20 slice end.
    let mut wide = base.clone();
    wide.atoms[og].raw.raw_record.replace_range(19..20, "é");
    assert!(!wide.atoms[og].raw.raw_record.is_char_boundary(20));
    cases.push(("utf-8 straddling byte 20", wide));
    let mut untyped_zn = base.clone();
    untyped_zn.atoms[zn].xs_type = None;
    cases.push(("untyped nearby metal", untyped_zn));
    let mut no_xs = base.clone();
    no_xs.atoms[og].xs_type = None;
    cases.push(("heavy atom without XS type", no_xs));
    let mut xs_h = base.clone();
    xs_h.atoms[og + 1].xs_type = Some(crate::XsAtomType::CH);
    cases.push(("hydrogen with an XS type", xs_h));
    let mut wrong_element = base.clone();
    wrong_element.atoms[og].element = crate::Element::N;
    cases.push(("element disagrees with AD type", wrong_element));
    let mut nan_h = base.clone();
    nan_h.atoms[og + 1].raw.position_angstrom = Vec3::new(f64::NAN, 0., 0.);
    cases.push(("non-finite hydrogen", nan_h));
    let mut duplicate = base.clone();
    let edge = duplicate.bonds[0];
    duplicate.bonds.push(crate::Bond {
        atom_a: edge.atom_b,
        atom_b: edge.atom_a,
        ..edge
    });
    cases.push(("duplicate undirected edge", duplicate));
    let mut self_edge = base.clone();
    self_edge.bonds[0].atom_b = self_edge.bonds[0].atom_a;
    cases.push(("self edge", self_edge));
    let mut unknown_source = base.clone();
    unknown_source.provenance.bond_source = crate::BondSource::Unknown;
    cases.push(("unknown connectivity", unknown_source));
    let mut unknown_h = base.clone();
    unknown_h.provenance.hydrogen_policy = crate::HydrogenPolicy::Unknown;
    cases.push(("unknown hydrogen policy", unknown_h));
    let mut flexible = base.clone();
    flexible.bonds[0].rotatable = true;
    cases.push(("flexible receptor", flexible));
    let mut nan_metal = base.clone();
    nan_metal.atoms[zn].raw.position_angstrom = Vec3::new(f64::NAN, 0., 0.);
    cases.push(("non-finite metal", nan_metal));
    let mut nan_fixed = base.clone();
    nan_fixed.atoms[0].raw.position_angstrom = Vec3::new(0., f64::INFINITY, 0.);
    cases.push(("non-finite fixed atom", nan_fixed));

    for (name, mol) in &cases {
        let outcome = run(mol).unwrap_or_else(|_| panic!("{name}: generate panicked"));
        assert!(outcome.is_err(), "{name}: accepted");
    }
}

/// A side chain whose squared distance overflows is far away, not absent.
#[test]
fn very_large_finite_distance_is_outside_not_an_empty_side_chain() {
    let mol = mini(MINI, "");
    let region = SearchBox::new(Vec3::new(3., 0., 1.), box_size()).unwrap();
    let metals = residues::metals(&mol);
    let mut xyz: Vec<_> = mol.atoms.iter().map(|a| a.raw.position_angstrom).collect();
    for serial in [106u32, 107] {
        xyz[mol.serial_to_index[&serial]] = Vec3::new(1e200, 0., 0.);
    }
    let (_, skipped) = residues::eligible(&mol, &xyz, &region, &metals);
    let reason = skipped
        .iter()
        .find(|(id, _)| id.ends_with("/SER"))
        .map(|(_, r)| r.as_str())
        .expect("the displaced serine is skipped");
    assert_eq!(reason, "outside-6-angstrom");
}
