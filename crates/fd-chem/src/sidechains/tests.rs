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
