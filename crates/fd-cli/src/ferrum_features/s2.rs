//! Strict file adapters for the experimental, externally parameterized S2 scorer.
use super::*;
use fd_chem::ferrum::{FerrumFeaturePlan, SideFeatures};
use fd_chem::{BondOrder, BondSource, Element};
use fd_scoring::ferrum_pose::FerrumPoseEvaluator;
use fd_scoring::ferrum_s2::{Face, Halogen, S2Parameters, S2Side, Well};
use std::collections::BTreeMap;

pub(crate) const SCHEMA: &str = "fd-ferrum-features-v2";
const PARAMETERS_SCHEMA: &str = "fd-ferrum-s2-parameters-v1";

fn document(path: &str, schema: &str) -> Result<(Fields, String), String> {
    let bytes = read_bounded_bytes(path, MAX_FILE_BYTES, schema)?;
    let text = std::str::from_utf8(&bytes).map_err(|_| format!("{path}: invalid UTF-8"))?;
    let mut root = into_object(Parser::new(text).parse_document()?, "document")?;
    if take_string(&mut root, "schema")? != schema {
        return Err(format!("{path}: expected schema {schema}"));
    }
    nonempty(&mut root, "source")?;
    Ok((root, sha256_hex(&bytes)))
}
fn nonempty(fields: &mut Fields, key: &str) -> Result<(), String> {
    if take_string(fields, key)?.trim().is_empty() {
        Err(format!("empty {key}"))
    } else {
        Ok(())
    }
}
fn well(fields: &mut Fields) -> Result<Well, String> {
    Ok(Well {
        preferred_angstrom: take_number(fields, "preferred_angstrom")?,
        half_width_angstrom: take_number(fields, "half_width_angstrom")?,
    })
}
fn face(root: &mut Fields, key: &str) -> Result<Face, String> {
    let mut f = into_object(take(root, key)?, key)?;
    let p = Face {
        well: well(&mut f)?,
        offset_limit_angstrom: take_number(&mut f, "offset_limit_angstrom")?,
    };
    reject_unknown(&f, key)?;
    Ok(p)
}
fn halogen(root: &mut Fields, key: &str) -> Result<Halogen, String> {
    let mut f = into_object(take(root, key)?, key)?;
    let p = Halogen {
        well: well(&mut f)?,
        depth_kcal_mol: take_number(&mut f, "depth_kcal_mol")?,
        donor_half_width_deg: take_number(&mut f, "donor_half_width_deg")?,
        acceptor_half_width_deg: take_number(&mut f, "acceptor_half_width_deg")?,
    };
    reject_unknown(&f, key)?;
    Ok(p)
}
fn parameters(path: &str) -> Result<(S2Parameters, String), String> {
    let (mut root, sha) = document(path, PARAMETERS_SCHEMA)?;
    nonempty(&mut root, "rights")?;
    let p = S2Parameters {
        ring_plane_rms_limit_angstrom: take_number(&mut root, "ring_plane_rms_limit_angstrom")?,
        parallel: face(&mut root, "parallel")?,
        edge: face(&mut root, "edge")?,
        cation: face(&mut root, "cation")?,
        pi_depth_kcal_mol: take_number(&mut root, "pi_depth_kcal_mol")?,
        cation_depth_kcal_mol: take_number(&mut root, "cation_depth_kcal_mol")?,
        ring_full_double_area_angstrom2: take_number(&mut root, "ring_full_double_area_angstrom2")?,
        donor_full_length_angstrom: take_number(&mut root, "donor_full_length_angstrom")?,
        halogens: [
            halogen(&mut root, "Cl")?,
            halogen(&mut root, "Br")?,
            halogen(&mut root, "I")?,
        ],
    };
    reject_unknown(&root, PARAMETERS_SCHEMA)?;
    p.validate().map_err(|e| e.to_string())?;
    Ok((p, sha))
}

fn items(value: Value, key: &str) -> Result<Vec<Value>, String> {
    match value {
        Value::Array(v) if v.len() <= MAX_ENTRIES => Ok(v),
        _ => Err(format!("invalid {key} array")),
    }
}

fn side(
    value: Value,
    mol: &PreparedMolecule,
    indices: &[usize],
    name: &str,
) -> Result<S2Side, String> {
    if mol.provenance.bond_source != BondSource::AuthoritativeGraph {
        return Err(format!("{name}: S2 requires authoritative covalent graph"));
    }
    let mut f = into_object(value, name)?;
    if take_string(&mut f, "input_sha256")? != mol.provenance.input_sha256 {
        return Err(format!("{name}: S2 feature input_sha256 mismatch"));
    }
    if take_string(&mut f, "prepared_sha256")? != fd_chem::ferrum::molecule_identity(mol) {
        return Err(format!("{name}: S2 feature prepared_sha256 mismatch"));
    }
    let row = |v| heavy_index(mol, indices, serial_of(v, name)?, name);
    let bond_key = |a: usize, b: usize| (a.min(b), a.max(b));
    let bonds: BTreeMap<_, _> = mol
        .bonds
        .iter()
        .map(|b| (bond_key(b.atom_a, b.atom_b), b))
        .collect();
    let mut ring_systems = Vec::new();
    for system in array(&mut f, "ring_systems", name)? {
        let mut rings = Vec::new();
        for cycle in items(system, "ring system")? {
            let ring: Vec<_> = items(cycle, "cycle")?
                .into_iter()
                .map(row)
                .collect::<Result<_, _>>()?;
            for (&a, &b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
                if !bonds
                    .get(&bond_key(indices[a], indices[b]))
                    .is_some_and(|b| b.aromatic && !b.rotatable)
                {
                    return Err(format!(
                        "{name}: ring cycle requires aromatic fixed bonds including closure"
                    ));
                }
            }
            rings.push(ring);
        }
        ring_systems.push(rings);
    }
    let mut halogen_donors = Vec::new();
    for pair in array(&mut f, "halogen_donors", name)? {
        let mut pair = into_object(pair, "halogen donor")?;
        let c = row(take(&mut pair, "carbon")?)?;
        let x = row(take(&mut pair, "halogen")?)?;
        reject_unknown(&pair, "halogen donor")?;
        if !bonds.contains_key(&bond_key(indices[c], indices[x])) {
            return Err(format!("{name}: declared halogen donor has no C-X bond"));
        }
        halogen_donors.push((c, x));
    }
    // A free or multiply bonded halogen is outside this profile even when the
    // file omits the atom or no acceptor is in range.
    for &index in indices {
        let x = &mol.atoms[index];
        if matches!(
            x.element,
            Element::F | Element::Cl | Element::Br | Element::I
        ) {
            let mut attached = mol
                .bonds
                .iter()
                .filter(|b| b.atom_a == index || b.atom_b == index);
            let valid = attached.next().is_some_and(|b| {
                let other = if b.atom_a == index {
                    b.atom_b
                } else {
                    b.atom_a
                };
                b.order == BondOrder::Single
                    && !b.aromatic
                    && mol.atoms[other].element == Element::C
            });
            if !valid || attached.next().is_some() || x.formal_charge.is_some_and(|q| q != 0) {
                return Err(format!(
                    "{name}: unsupported free, charged or non-C-bound halogen"
                ));
            }
        }
    }
    let s1 = resolve_side(&parse_side(Value::Object(f), name)?, mol, indices, name)?;
    for g in &s1.charge_groups {
        let known_charge: Option<i32> = g
            .members
            .iter()
            .map(|&(row, _)| mol.atoms[indices[row]].formal_charge.map(i32::from))
            .sum();
        if known_charge.is_some_and(|q| q != i32::from(g.charge)) {
            return Err(format!(
                "{name}: charge group contradicts prepared formal charges"
            ));
        }
    }
    for a in &s1.hbond.acceptors {
        if mol.atoms[indices[a.atom]]
            .formal_charge
            .is_some_and(|q| q > 0)
        {
            return Err(format!("{name}: positively charged S2 acceptor"));
        }
        if !matches!(
            mol.atoms[indices[a.atom]].element,
            Element::N | Element::O | Element::S
        ) {
            return Err(format!("{name}: unsupported S2 acceptor element"));
        }
    }
    Ok(S2Side {
        s1,
        ring_systems,
        halogen_donors,
    })
}

pub(crate) fn load(
    receptor: &PreparedMolecule,
    ligand: &PreparedMolecule,
    features_path: &str,
    parameters_path: &str,
) -> Result<(FerrumPoseEvaluator, String, String), String> {
    let (p, param_sha) = parameters(parameters_path)?;
    let (mut f, feature_sha) = document(features_path, SCHEMA)?;
    let prepared = PreparedFerrum::new(receptor, ligand).map_err(|e| e.to_string())?;
    let mut r = side(
        take(&mut f, "receptor")?,
        receptor,
        &prepared.receptor_atom_indices,
        "receptor",
    )?;
    let mut l = side(
        take(&mut f, "ligand")?,
        ligand,
        &prepared.ligand_atom_indices,
        "ligand",
    )?;
    reject_unknown(&f, "features")?;
    let canonical = FerrumFeaturePlan::new(
        &prepared,
        receptor,
        ligand,
        SideFeatures::confirmed(&r.s1),
        SideFeatures::confirmed(&l.s1),
    )
    .map_err(|e| e.to_string())?;
    (r.s1, l.s1) = canonical
        .interaction_features()
        .map_err(|e| e.to_string())?;
    let evaluator = FerrumPoseEvaluator::new_s2(
        &prepared.receptor,
        &prepared.ligand,
        &prepared.ligand_atom_indices,
        &prepared.intra_pairs,
        ligand.to_kinematics().map_err(|e| e.to_string())?,
        (&r, &l),
        p,
    )
    .map_err(|e| e.to_string())?;
    Ok((evaluator, feature_sha, param_sha))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn undeclared_free_halide_rejects_before_contact_enumeration() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/pdb_complexes/1stp/ligand.fdmol");
        let mut mol = fd_chem::load_prepared_molecule(&path).unwrap();
        let indices: Vec<_> = (0..mol.atoms.len())
            .filter(|&i| mol.atoms[i].element != Element::H)
            .collect();
        // Synthetic free chloride made only in this in-memory topology.
        let x = indices[0];
        mol.atoms[x].element = Element::Cl;
        mol.atoms[x].formal_charge = Some(-1);
        mol.bonds.retain(|b| b.atom_a != x && b.atom_b != x);
        let json = format!(
            r#"{{"input_sha256":"{}","prepared_sha256":"{}","ring_systems":[],"halogen_donors":[],"hydrophobes":[],"charge_groups":[],"hbond_donors":[],"hbond_acceptors":[]}}"#,
            mol.provenance.input_sha256,
            fd_chem::ferrum::molecule_identity(&mol)
        );
        assert!(side(
            Parser::new(&json).parse_document().unwrap(),
            &mol,
            &indices,
            "ligand"
        )
        .unwrap_err()
        .contains("unsupported free"));
    }
    #[test]
    fn declared_chemistry_and_input_binding_reject_contradictions() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/pdb_complexes/1stp/ligand.fdmol");
        let mut mol = fd_chem::load_prepared_molecule(&path).unwrap();
        let indices: Vec<_> = (0..mol.atoms.len())
            .filter(|&i| mol.atoms[i].element != Element::H)
            .collect();
        let atom = *mol.serial_to_index.get(&14).unwrap();
        let declaration = |m: &PreparedMolecule, groups: &str, acceptors: &str| {
            format!(
                r#"{{"input_sha256":"{}","prepared_sha256":"{}","ring_systems":[],"halogen_donors":[],"hydrophobes":[],"charge_groups":{},"hbond_donors":[],"hbond_acceptors":{}}}"#,
                m.provenance.input_sha256,
                fd_chem::ferrum::molecule_identity(m),
                groups,
                acceptors
            )
        };
        let resolved = |m: &PreparedMolecule, text: &str| {
            side(
                Parser::new(text).parse_document().unwrap(),
                m,
                &indices,
                "ligand",
            )
        };
        for charge in [0, -1] {
            mol.atoms[atom].formal_charge = Some(charge);
            let text = declaration(
                &mol,
                r#"[{"charge":1,"members":[{"serial":14,"weight":1}]}]"#,
                "[]",
            );
            assert!(resolved(&mol, &text)
                .unwrap_err()
                .contains("formal charges"));
        }
        mol.atoms[atom].formal_charge = Some(1);
        let text = declaration(
            &mol,
            "[]",
            r#"[{"serial":14,"neighbors":[11],"target_cosine":1}]"#,
        );
        assert!(resolved(&mol, &text)
            .unwrap_err()
            .contains("positively charged"));
        let original = declaration(&mol, "[]", "[]");
        mol.bonds[0].rotatable = !mol.bonds[0].rotatable;
        assert!(resolved(&mol, &original)
            .unwrap_err()
            .contains("prepared_sha256"));
    }
}
