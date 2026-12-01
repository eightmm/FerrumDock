//! Integrity of the prepared RCSB complexes in `fixtures/pdb_complexes`.
//! These checks cover import, typing, provenance and reference-file
//! consistency; they do not compare FerrumDock scores with Vina.

#![forbid(unsafe_code)]

use fd_chem::{load_prepared_molecule, sha256_hex, Element, MoleculeRole, PreparedMolecule};
use fd_core::{Pose, Vec3};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

/// ID, receptor atoms, ligand atoms, ligand heavy atoms, active torsions.
const COMPLEXES: [(&str, usize, usize, usize, usize); 4] = [
    ("10gs", 3972, 39, 33, 16),
    ("3ptb", 2010, 12, 9, 1),
    ("1stp", 2224, 19, 16, 6),
    ("1hsg", 1842, 49, 45, 14),
];

/// Just enough JSON for the committed files; string escapes are not needed.
#[derive(Debug)]
enum Json {
    Number(f64),
    Text(String),
    List(Vec<Json>),
    Map(BTreeMap<String, Json>),
}

impl Json {
    fn parse(text: &str) -> Self {
        let mut rest = text;
        let value = Self::value(&mut rest);
        assert!(rest.trim().is_empty(), "trailing JSON: {rest}");
        value
    }

    fn eat(rest: &mut &str, token: char) -> bool {
        let trimmed = rest.trim_start();
        match trimmed.strip_prefix(token) {
            Some(tail) => {
                *rest = tail;
                true
            }
            None => false,
        }
    }

    fn string(rest: &mut &str) -> String {
        assert!(Self::eat(rest, '"'), "expected string at {rest:.40}");
        let (value, tail) = rest.split_once('"').expect("unterminated string");
        assert!(!value.contains('\\'), "unsupported escape in {value}");
        *rest = tail;
        value.to_owned()
    }

    fn value(rest: &mut &str) -> Self {
        if Self::eat(rest, '{') {
            let mut map = BTreeMap::new();
            while !Self::eat(rest, '}') {
                let key = Self::string(rest);
                assert!(Self::eat(rest, ':'));
                assert!(map.insert(key, Self::value(rest)).is_none());
                Self::eat(rest, ',');
            }
            Self::Map(map)
        } else if Self::eat(rest, '[') {
            let mut list = Vec::new();
            while !Self::eat(rest, ']') {
                list.push(Self::value(rest));
                Self::eat(rest, ',');
            }
            Self::List(list)
        } else if rest.trim_start().starts_with('"') {
            Self::Text(Self::string(rest))
        } else {
            *rest = rest.trim_start();
            let end = rest
                .find(|c: char| !(c.is_ascii_digit() || "+-.eE".contains(c)))
                .unwrap_or(rest.len());
            let (number, tail) = rest.split_at(end);
            *rest = tail;
            Self::Number(number.parse().expect("number"))
        }
    }

    fn get(&self, key: &str) -> &Json {
        match self {
            Self::Map(map) => map.get(key).unwrap_or_else(|| panic!("missing {key}")),
            other => panic!("not an object: {other:?}"),
        }
    }

    fn list(&self) -> &[Json] {
        match self {
            Self::List(list) => list,
            other => panic!("not a list: {other:?}"),
        }
    }

    fn number(&self) -> f64 {
        match self {
            Self::Number(value) if value.is_finite() => *value,
            other => panic!("not a finite number: {other:?}"),
        }
    }

    fn text(&self) -> &str {
        match self {
            Self::Text(value) => value,
            other => panic!("not a string: {other:?}"),
        }
    }

    fn numbers(&self) -> Vec<f64> {
        self.list().iter().map(Json::number).collect()
    }
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes")
}

fn json(relative: &str) -> Json {
    Json::parse(&fs::read_to_string(root().join(relative)).expect(relative))
}

fn load(id: &str, file: &str, role: MoleculeRole, atoms: usize) -> PreparedMolecule {
    let path = root().join(id).join(file);
    let molecule =
        load_prepared_molecule(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    assert_eq!(molecule.provenance.role, role);
    assert_eq!(molecule.atoms.len(), atoms, "{id}/{file}");
    assert_eq!(molecule.serial_to_index.len(), atoms);
    for (index, atom) in molecule.atoms.iter().enumerate() {
        // Both writers number atoms 1..=N in file order.
        assert_eq!(atom.raw.serial as usize, index + 1);
        assert_eq!(molecule.serial_to_index[&atom.raw.serial], index);
        assert!(atom.raw.position_angstrom.is_finite());
        assert!(atom.raw.partial_charge.is_finite());
        let hydrogen = atom.element == Element::H;
        assert_eq!(atom.xs_type.is_none(), hydrogen);
        assert_eq!(atom.retained_parent_serial.is_some(), hydrogen);
    }
    molecule
}

#[test]
fn receptors_and_ligands_load_with_expected_topology() {
    for (id, receptor_atoms, ligand_atoms, heavy, torsions) in COMPLEXES {
        let receptor = load(id, "receptor.fdmol", MoleculeRole::Receptor, receptor_atoms);
        assert_eq!(receptor.active_torsion_count, 0);
        assert_eq!(receptor.reported_torsdof, None);
        // Receptors have no pose kinematics by contract.
        assert!(receptor.to_kinematics().is_err());

        let ligand = load(id, "ligand.fdmol", MoleculeRole::Ligand, ligand_atoms);
        assert_eq!(ligand.active_torsion_count, torsions, "{id}");
        assert_eq!(ligand.reported_torsdof, Some(torsions), "{id}");
        assert_eq!(ligand.to_scoring_sites().len(), heavy, "{id}");
        let kinematics = ligand.to_kinematics().expect(id);
        assert_eq!(kinematics.joints().len(), torsions);
        let mut moved = vec![Vec3::ZERO; ligand_atoms];
        kinematics
            .apply_pose(&Pose::identity(torsions), &mut moved)
            .expect(id);
        for (position, atom) in moved.iter().zip(&ligand.atoms) {
            assert!((*position - atom.raw.position_angstrom).norm() < 1e-12);
        }
    }
}

#[test]
fn retained_chains_and_calcium_are_present() {
    for (id, receptor_atoms, ..) in COMPLEXES {
        let receptor = load(id, "receptor.fdmol", MoleculeRole::Receptor, receptor_atoms);
        // Fixed PDB column 22 is the chain identifier.
        let mut chains: Vec<u8> = receptor
            .atoms
            .iter()
            .map(|atom| atom.raw.raw_record.as_bytes()[21])
            .collect();
        chains.sort_unstable();
        chains.dedup();
        let expected: &[u8] = if id == "3ptb" { b"A" } else { b"AB" };
        assert_eq!(chains, expected, "{id}");
        let calcium = receptor
            .atoms
            .iter()
            .filter(|atom| atom.element == Element::Ca)
            .count();
        assert_eq!(calcium, usize::from(id == "3ptb"), "{id}");
    }
}

#[test]
fn manifest_hashes_match_committed_bytes() {
    let manifest = json("manifest.json");
    for (id, receptor_atoms, ligand_atoms, _, torsions) in COMPLEXES {
        let entry = manifest.get("complexes").get(id);
        assert_eq!(entry.get("raw_pdb_sha256").text().len(), 64);
        assert_eq!(
            entry.get("receptor").get("pdbqt_atoms").number(),
            receptor_atoms as f64
        );
        let ligand = entry.get("ligand");
        assert_eq!(ligand.get("pdbqt_atoms").number(), ligand_atoms as f64);
        assert_eq!(ligand.get("active_torsions").number(), torsions as f64);
        let Json::Map(files) = entry.get("files") else {
            panic!("files must be an object");
        };
        let mut present: Vec<String> = fs::read_dir(root().join(id))
            .expect(id)
            .map(|file| file.expect(id).file_name().into_string().expect("UTF-8"))
            .collect();
        present.sort();
        assert!(files.keys().eq(present.iter()), "{id}: {present:?}");
        for (name, record) in files {
            let bytes = fs::read(root().join(id).join(name)).expect(name);
            assert_eq!(
                sha256_hex(&bytes),
                record.get("sha256").text(),
                "{id}/{name}"
            );
        }
        for role in ["receptor", "ligand"] {
            // The loader only verifies a hash that is declared, so require it.
            let text =
                fs::read_to_string(root().join(id).join(format!("{role}.fdmol"))).expect("fdmol");
            let expected = files[&format!("{role}.pdbqt")].get("sha256").text();
            assert!(
                text.lines()
                    .any(|line| line == format!("input_sha256 {expected}")),
                "{id}/{role}"
            );
        }
    }
}

#[test]
fn crystal_coordinates_and_box_agree_with_the_ligand() {
    for (id, _, ligand_atoms, heavy_count, _) in COMPLEXES {
        let ligand = load(id, "ligand.fdmol", MoleculeRole::Ligand, ligand_atoms);
        let crystal = json(&format!("{id}/crystal_ligand_heavy.json"));
        let crystal = crystal.list();
        assert_eq!(crystal.len(), heavy_count);
        let heavy: Vec<_> = ligand
            .atoms
            .iter()
            .filter(|atom| atom.element != Element::H)
            .collect();
        assert_eq!(heavy.len(), heavy_count);
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        let mut names = Vec::new();
        for (record, atom) in crystal.iter().zip(heavy) {
            assert_eq!(record.get("serial").number(), f64::from(atom.raw.serial));
            assert_eq!(record.get("element").text(), atom.element.symbol());
            names.push(record.get("atom_name").text());
            let coords = record.get("coords").numbers();
            let position = atom.raw.position_angstrom;
            assert_eq!(coords, [position.x, position.y, position.z], "{id}");
            for axis in 0..3 {
                low[axis] = low[axis].min(coords[axis]);
                high[axis] = high[axis].max(coords[axis]);
            }
        }
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), heavy_count, "{id}: duplicate atom names");

        let bounds = json(&format!("{id}/box.json"));
        assert_eq!(bounds.get("pdb_id").text(), id.to_uppercase());
        assert_eq!(bounds.get("padding_angstrom").number(), 8.0);
        assert_eq!(bounds.get("min_size_angstrom").number(), 20.0);
        let center = bounds.get("center").numbers();
        let size = bounds.get("size").numbers();
        assert_eq!((center.len(), size.len()), (3, 3));
        for axis in 0..3 {
            // Values are stored rounded to four decimals.
            assert!((center[axis] - (low[axis] + high[axis]) / 2.0).abs() < 1e-4);
            assert!((size[axis] - (high[axis] - low[axis] + 8.0).max(20.0)).abs() < 1e-4);
        }
    }
}

#[test]
fn vina_references_are_well_formed() {
    let columns = [
        "total",
        "lig_inter",
        "flex_inter",
        "other_inter",
        "flex_intra",
        "lig_intra",
        "torsions",
        "lig_intra_best_pose",
    ];
    // Pinned `score_only` totals guard against silent regeneration drift.
    let totals = [-6.672, -5.806, -7.372, -10.95];
    for ((id, ..), total) in COMPLEXES.into_iter().zip(totals) {
        let reference = json(&format!("{id}/vina_reference.json"));
        assert_eq!(reference.get("pdb_id").text(), id.to_uppercase());
        assert_eq!(reference.get("vina_version").text(), "1.2.7");
        assert_eq!(reference.get("sf_name").text(), "vina");
        assert_eq!(reference.get("seed").number(), 0.0);
        let labels: Vec<_> = reference
            .get("columns")
            .list()
            .iter()
            .map(Json::text)
            .collect();
        assert_eq!(labels, columns);
        let score = reference.get("score_only").numbers();
        let optimized = reference.get("local_optimize").numbers();
        assert_eq!((score.len(), optimized.len()), (8, 8));
        assert_eq!(reference.get("total").number(), score[0]);
        assert!((score[0] - total).abs() < 1e-9, "{id}");
    }
}
