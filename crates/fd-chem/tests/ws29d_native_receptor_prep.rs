#![forbid(unsafe_code)]
use fd_chem::gateway::{AltlocPolicy, ChainPolicy, PdbDialect, PdbModelSelection};
use fd_chem::native_receptor::{
    prepare_receptor, NativeReceptorPreparation, ReceptorOptions, ResidueId, TEMPLATE_VERSION,
};
use fd_chem::{AdAtomType, Element, HydrogenPolicy, XsAtomType};
use fd_core::{MolecularKinematics, Pose, Vec3};
use fd_scoring::{
    MolecularSystem, ReceptorGrid, ScoringProfileId, SearchBox, VinaPairScorer, XsSiteTemplate,
};
use std::collections::{BTreeMap, BTreeSet};

// Synthetic AmberTools 22.5 LEaP peptides, with a rigid transform of chain B,
// author insertion 2A, and two explicit hydrogens amid missing hydrogens.
const PDB: &str = r#"SSBOND   1 CYS A    1    CYS B    1
ATOM      1  N   CYX A   1       3.326   1.548  -0.000  1.00  0.00           N
ATOM      2  H2  CYX A   1       2.823   1.500  -0.875  1.00  0.00           H
ATOM      3  CA  CYX A   1       3.970   2.846  -0.000  1.00  0.00           C
ATOM      4  CB  CYX A   1       3.577   3.654   1.232  1.00  0.00           C
ATOM      5  HB2 CYX A   1       2.497   3.801   1.241  1.00  0.00           H
ATOM      6  SG  CYX A   1       4.310   5.304   1.366  1.00  0.00           S
ATOM      7  C   CYX A   1       5.486   2.705  -0.000  1.00  0.00           C
ATOM      8  O   CYX A   1       6.009   1.593  -0.000  1.00  0.00           O
ATOM      9  N   HID A   2       6.191   3.839  -0.000  1.00  0.00           N
ATOM     10  CA  HID A   2       7.640   3.839  -0.000  1.00  0.00           C
ATOM     11  CB  HID A   2       8.189   3.127  -1.232  1.00  0.00           C
ATOM     12  CG  HID A   2       9.696   3.076  -1.321  1.00  0.00           C
ATOM     13  ND1 HID A   2      10.350   2.463  -2.383  1.00  0.00           N
ATOM     14  CE1 HID A   2      11.650   2.579  -2.183  1.00  0.00           C
ATOM     15  NE2 HID A   2      11.852   3.226  -1.062  1.00  0.00           N
ATOM     16  CD2 HID A   2      10.662   3.554  -0.492  1.00  0.00           C
ATOM     17  C   HID A   2       8.188   5.259  -0.000  1.00  0.00           C
ATOM     18  O   HID A   2       7.425   6.222   0.000  1.00  0.00           O
ATOM     19  N   HIE A   2A      9.517   5.386  -0.000  1.00  0.00           N
ATOM     20  CA  HIE A   2A     10.161   6.684   0.000  1.00  0.00           C
ATOM     21  CB  HIE A   2A      9.768   7.492   1.232  1.00  0.00           C
ATOM     22  CG  HIE A   2A     10.392   8.865   1.321  1.00  0.00           C
ATOM     23  ND1 HIE A   2A     10.134   9.724   2.383  1.00  0.00           N
ATOM     24  CE1 HIE A   2A     10.815  10.836   2.183  1.00  0.00           C
ATOM     25  NE2 HIE A   2A     11.485  10.730   1.062  1.00  0.00           N
ATOM     26  CD2 HIE A   2A     11.250   9.517   0.492  1.00  0.00           C
ATOM     27  C   HIE A   2A     11.677   6.544  -0.000  1.00  0.00           C
ATOM     28  O   HIE A   2A     12.200   5.432  -0.000  1.00  0.00           O
ATOM     29  N   HIP A   3      12.382   7.677  -0.000  1.00  0.00           N
ATOM     30  CA  HIP A   3      13.831   7.677  -0.000  1.00  0.00           C
ATOM     31  CB  HIP A   3      14.380   6.966  -1.232  1.00  0.00           C
ATOM     32  CG  HIP A   3      15.887   6.914  -1.321  1.00  0.00           C
ATOM     33  ND1 HIP A   3      16.541   6.301  -2.383  1.00  0.00           N
ATOM     34  CE1 HIP A   3      17.841   6.417  -2.183  1.00  0.00           C
ATOM     35  NE2 HIP A   3      18.043   7.064  -1.062  1.00  0.00           N
ATOM     36  CD2 HIP A   3      16.853   7.393  -0.492  1.00  0.00           C
ATOM     37  C   HIP A   3      14.379   9.097  -0.000  1.00  0.00           C
ATOM     38  O   HIP A   3      13.616  10.060   0.000  1.00  0.00           O
ATOM     39  N   GLY A   4      15.708   9.225  -0.000  1.00  0.00           N
ATOM     40  CA  GLY A   4      16.352  10.523   0.000  1.00  0.00           C
ATOM     41  C   GLY A   4      17.866  10.364  -0.000  1.00  0.00           C
ATOM     42  O   GLY A   4      18.375   9.246  -0.000  1.00  0.00           O
ATOM     43  OXT GLY A   4      18.597  11.352  -0.000  1.00  0.00           O
TER
ATOM     44  N   CYX B   1       5.294   9.060   2.040  1.00  0.00           N
ATOM     45  CA  CYX B   1       4.650   7.762   2.040  1.00  0.00           C
ATOM     46  CB  CYX B   1       5.043   6.954   3.272  1.00  0.00           C
ATOM     47  SG  CYX B   1       4.310   5.304   3.406  1.00  0.00           S
ATOM     48  C   CYX B   1       3.134   7.903   2.040  1.00  0.00           C
ATOM     49  O   CYX B   1       2.611   9.015   2.040  1.00  0.00           O
ATOM     50  N   ALA B   2       2.429   6.769   2.040  1.00  0.00           N
ATOM     51  CA  ALA B   2       0.980   6.769   2.040  1.00  0.00           C
ATOM     52  CB  ALA B   2       0.431   7.481   0.808  1.00  0.00           C
ATOM     53  C   ALA B   2       0.432   5.349   2.040  1.00  0.00           C
ATOM     54  O   ALA B   2       1.195   4.386   2.040  1.00  0.00           O
ATOM     55  OXT ALA B   2      -0.780   5.149   2.040  1.00  0.00           O
TER
END
"#;

fn options() -> ReceptorOptions {
    ReceptorOptions {
        model: PdbModelSelection::NoModelRecords,
        chains: ChainPolicy::All,
        altloc: AltlocPolicy::RequireNone,
        hydrogens: HydrogenPolicy::UnitedNonpolarPolarRetained,
        xs_profile: ScoringProfileId::Vina,
        residue_states: BTreeMap::new(),
        disulfides: BTreeSet::new(),
    }
}
fn pdb(text: &str, o: &ReceptorOptions) -> NativeReceptorPreparation {
    prepare_receptor(text.as_bytes(), PdbDialect::Pdb, o).unwrap()
}
fn id(chain: char, number: i32, insertion: Option<char>) -> ResidueId {
    ResidueId {
        chain,
        number,
        insertion,
    }
}
fn named(r: &NativeReceptorPreparation, residue: usize, name: &str) -> usize {
    r.atoms()
        .iter()
        .position(|a| a.residue == residue && a.name == name)
        .unwrap()
}
fn same_bits(a: Vec3, b: Vec3) {
    assert_eq!(
        [a.x.to_bits(), a.y.to_bits(), a.z.to_bits()],
        [b.x.to_bits(), b.y.to_bits(), b.z.to_bits()]
    );
}

#[test]
fn pinned_meeko_graph_and_ad_types() {
    let r = pdb(PDB, &options());
    assert_eq!(
        r.residues()
            .iter()
            .map(|r| r.template.as_str())
            .collect::<Vec<_>>(),
        ["NCYX", "HID", "HIE", "HIP", "CGLY", "NCYX", "CALA"]
    );
    assert_eq!(r.chain_charges(), &BTreeMap::from([('A', 1), ('B', 0)]));
    let names: Vec<_> = r
        .atoms()
        .iter()
        .map(|a| {
            let k = r.residues()[a.residue].id;
            format!(
                "{}:{}{}:{}",
                k.chain,
                k.number,
                k.insertion.into_iter().collect::<String>(),
                a.name
            )
        })
        .collect();
    let mut rows: Vec<_> = r
        .atoms()
        .iter()
        .zip(&names)
        .map(|(a, n)| format!("atom {n} {}", a.ad_type))
        .collect();
    for b in r.bonds() {
        let (a, bn) = (&names[b.atom_a], &names[b.atom_b]);
        rows.push(format!(
            "bond {} {} {}",
            a.min(bn),
            a.max(bn),
            format!("{:?}", b.order).to_ascii_uppercase()
        ));
    }
    rows.sort();
    // Independent digest of the named atom/type and bond/order rows from
    // Meeko 0.8.0 Polymer and RDKit 2026.9.3 on this fixture.
    assert_eq!(rows.len(), 138);
    assert_eq!(
        fd_chem::sha256_hex((rows.join("\n") + "\n").as_bytes()),
        "f477fd13eee8d68d2bad2f318daa10454ae5ac5e5e5d1fe5ab773e6cef657ad0"
    );
    for (res, name, q) in [
        (0, "N", 1),
        (3, "NE2", 1),
        (4, "OXT", -1),
        (5, "N", 1),
        (6, "OXT", -1),
    ] {
        assert_eq!(r.atoms()[named(&r, res, name)].formal_charge, q);
    }
    assert_eq!(r.atoms()[named(&r, 1, "ND1")].xs_type, Some(XsAtomType::ND));
    assert_eq!(r.atoms()[named(&r, 2, "ND1")].xs_type, Some(XsAtomType::NA));
    assert_eq!(r.atoms()[named(&r, 3, "NE2")].xs_type, Some(XsAtomType::ND));
    assert_eq!(r.ad4_sites().len(), r.atoms().len());
    assert_eq!(r.ferrum_indices().len(), 53);
    assert_eq!(r.ferrum_atoms().len(), 53);
    assert_eq!(
        r.ferrum_features().unknown_categories(),
        [
            "hydrophobes",
            "charge_groups",
            "hbond_donors",
            "hbond_acceptors",
        ]
    );
    for a in r.atoms().iter().filter(|a| a.element != Element::H) {
        same_bits(
            a.position,
            r.source().atom(a.source_id.unwrap()).unwrap().position,
        );
    }
}

#[test]
fn hydrogen_parent_geometry_and_charge_conservation() {
    let united = pdb(PDB, &options());
    let all = pdb(
        PDB,
        &ReceptorOptions {
            hydrogens: HydrogenPolicy::ExplicitAll,
            ..options()
        },
    );
    assert_ne!(united.digest(), all.digest());
    assert_eq!(united.digest(), pdb(PDB, &options()).digest());
    let mut transfer = vec![0.; united.atoms().len()];
    for h in united.hydrogens() {
        let p = &united.atoms()[h.parent];
        let a = &all.atoms()[named(&all, p.residue, h.name)];
        same_bits(h.position, a.position);
        assert_eq!(a.source_id, h.source_id);
        let length = (h.position - p.position).norm();
        assert!((0.90..1.15).contains(&length));
        if p.element == Element::C {
            assert!(h.retained.is_none());
            assert_eq!(h.transferred_charge, a.partial_charge);
            transfer[h.parent] += h.transferred_charge;
        } else {
            assert_eq!(united.atoms()[h.retained.unwrap()].name, h.name);
            assert_eq!(h.transferred_charge, 0.);
        }
    }
    for (i, a) in united.atoms().iter().enumerate() {
        let before = all.atoms()[named(&all, a.residue, a.name)].partial_charge;
        assert!((before + transfer[i] - a.partial_charge).abs() < 1e-12);
    }
    let h1 = all.atoms()[named(&all, 0, "H1")].position;
    let h2 = all.atoms()[named(&all, 0, "H2")].position;
    let n = all.atoms()[named(&all, 0, "N")].position;
    let cosine = (h1 - n).dot(h2 - n) / ((h1 - n).norm() * (h2 - n).norm());
    assert!((cosine + 1. / 3.).abs() < 0.05);
    assert!((all.atoms()[named(&all, 6, "OXT")].partial_charge + 0.8055).abs() < 1e-12);
}

fn cif() -> String {
    let cols="group_PDB id type_symbol label_atom_id label_comp_id label_asym_id label_seq_id auth_asym_id auth_seq_id pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z occupancy";
    let mut text = "data_native\nloop_\n".to_string();
    for c in cols.split(' ') {
        text += &format!("_atom_site.{c}\n");
    }
    let mut prev = "";
    let mut label = 0;
    for l in PDB.lines().filter(|l| l.starts_with("ATOM")) {
        if Some(&l[21..22]) != prev.get(..1) {
            label = 0;
        }
        if prev != &l[21..27] {
            label += 1;
            prev = &l[21..27];
        }
        let ins = l[26..27].trim();
        text += &format!(
            "ATOM {} {} {} {} label{} {} {} {} {} {} {} {} 1.00\n",
            l[6..11].trim(),
            l[76..78].trim(),
            l[12..16].trim(),
            l[17..20].trim(),
            &l[21..22],
            label,
            &l[21..22],
            l[22..26].trim(),
            if ins.is_empty() { "?" } else { ins },
            l[30..38].trim(),
            l[38..46].trim(),
            l[46..54].trim()
        );
    }
    text
}

#[test]
fn mmcif_namespaces_insertions_and_exact_frame() {
    let options = ReceptorOptions {
        disulfides: BTreeSet::from([(id('A', 1, None), id('B', 1, None))]),
        ..options()
    };
    let text = cif().replacen("3.326 ", "3.326000000123 ", 1);
    let r = prepare_receptor(text.as_bytes(), PdbDialect::Mmcif, &options).unwrap();
    assert_eq!(r.residues()[2].auth, Some(("A".into(), 2)));
    assert_eq!(r.residues()[2].label, Some(("labelA".into(), 3)));
    assert_eq!(r.residues()[2].id.insertion, Some('A'));
    assert_eq!(
        r.atoms()[named(&r, 0, "N")].position.x.to_bits(),
        3.326000000123_f64.to_bits()
    );
    let hidden = text.replace(
        "data_native",
        "data_native _struct_conn.conn_type_id disulf",
    );
    assert!(prepare_receptor(hidden.as_bytes(), PdbDialect::Mmcif, &options).is_err());
    let p = pdb(PDB, &options);
    assert_eq!(p.bonds(), r.bonds());
    for (a, b) in p.atoms().iter().zip(r.atoms()) {
        assert_eq!(
            (a.name, a.ad_type, a.xs_type),
            (b.name, b.ad_type, b.xs_type)
        );
    }
    assert!(prepare_receptor(
        text.replace("labelA 3 A 2", "labelA 5 A 2").as_bytes(),
        PdbDialect::Mmcif,
        &options
    )
    .is_err());
    assert!(prepare_receptor(
        (text + "\n_struct_conn.conn_type_id disulf\n").as_bytes(),
        PdbDialect::Mmcif,
        &options
    )
    .is_err());
}

#[test]
fn grid_node_and_off_node_derivatives() {
    let r = pdb(PDB, &options());
    let center = Vec3::new(8., 6., 4.);
    let system = MolecularSystem {
        receptor_sites: r.xs_sites().to_vec(),
        ligand_sites: vec![XsSiteTemplate::from_type_id(0, XsAtomType::OA as u8).unwrap()],
        intra_pairs: vec![],
        kinematics: MolecularKinematics::new(vec![center], center, vec![]).unwrap(),
        scorer: VinaPairScorer::default(),
        search_box: SearchBox::new(center, Vec3::new(2., 2., 2.)).unwrap(),
    };
    system.validate().unwrap();
    let grid = ReceptorGrid::build_for_ligand_types(
        &system,
        r.digest(),
        TEMPLATE_VERSION,
        0.25,
        ScoringProfileId::Vina,
        1,
    )
    .unwrap();
    let node = Pose::identity(0);
    let energy = |p: &Pose, use_grid| {
        if use_grid {
            system.evaluate_grid(&grid, p).unwrap()
        } else {
            system.evaluate_direct(p).unwrap()
        }
    };
    assert!(
        (energy(&node, true).breakdown.intermolecular
            - energy(&node, false).breakdown.intermolecular)
            .abs()
            < 1e-10
    );
    for use_grid in [false, true] {
        let mut p = Pose::identity(0);
        p.translation = Vec3::new(0.11, 0.12, 0.09);
        let g = energy(&p, use_grid).param_gradient;
        for (i, axis) in [
            Vec3::new(1., 0., 0.),
            Vec3::new(0., 1., 0.),
            Vec3::new(0., 0., 1.),
        ]
        .into_iter()
        .enumerate()
        {
            let delta = axis * 1e-5;
            let mut plus = p.clone();
            plus.translation = plus.translation + delta;
            let mut minus = p.clone();
            minus.translation = minus.translation - delta;
            let fd = (energy(&plus, use_grid).breakdown.intermolecular
                - energy(&minus, use_grid).breakdown.intermolecular)
                / 2e-5;
            assert!((fd - g[i]).abs() < 1e-6, "{fd} vs {}", g[i]);
        }
    }
}

fn reject(input: &str, needle: &str) {
    let error = prepare_receptor(input.as_bytes(), PdbDialect::Pdb, &options())
        .err()
        .expect("unexpectedly prepared");
    assert!(
        error.to_string().contains(needle),
        "{error} (wanted {needle})"
    );
}

#[test]
fn refuses_surprising_chemistry_or_labels() {
    let atom = PDB.lines().find(|l| l.starts_with("ATOM      4")).unwrap();
    reject(&PDB.replace(atom, ""), "missing heavy atom");
    reject(
        &PDB.replace(
            PDB.lines().find(|l| l.starts_with("ATOM      7")).unwrap(),
            "",
        ),
        "missing heavy atom",
    );
    reject(
        &PDB.replace(
            atom,
            &format!("{atom}\n{}", atom.replacen("    4", "  100", 1)),
        ),
        "duplicate atom",
    );
    reject(&PDB.replacen(" CYX A", "ACYX A", 1), "alternate locations");
    reject(&PDB.replace("HIE A", "MSE A"), "unsupported residue");
    reject(&PDB.replacen("ATOM  ", "HETATM", 1), "HETATM");
    reject(
        &PDB.replace(
            "END\n",
            "HETATM  100 ZN    ZN Z 101       1.000   2.000   3.000  1.00 10.00          Zn\nEND\n",
        ),
        "HETATM",
    );
    reject(
        &PDB.replacen("TER\n", "TER      56      GLY B   4\n", 1),
        "TER label",
    );
    reject(
        &PDB.replacen(atom, &atom.replace("           C", "          Zn"), 1),
        "element mismatch",
    );
    reject(&PDB.replacen("  1.00", "  1.20", 1), "occupancy");
    reject(&PDB.replacen("  1.00", "  xxxx", 1), "occupancy");
    reject(&PDB.replace("HIP A   3", "HIP A   6"), "numbering gap");
    reject(&PDB.replace("HIE A   2A", "HIE A   2C"), "numbering gap");
    reject(&PDB.replace("SG  CYX", "SX  CYX"), "unexpected atom");
    reject(
        &PDB.replace("SSBOND   1 CYS A    1    CYS B    1\n", ""),
        "disulfide state",
    );
    reject(
        &PDB.replace("SSBOND   1 CYS A    1    CYS B    1\n", "")
            .replace("CYX", "CYS"),
        "undeclared close CYS SG-SG contact",
    );
    reject(
        &PDB.replace("END\n", "CONECT    1   54\nEND\n"),
        "CONECT conflicts",
    );
    reject(&PDB.replacen("   6.191", "  15.191", 1), "stereocenter");
    reject(&PDB.replacen(" CYX A", " HIS A", 1), "inconsistent residue");
    reject(&PDB.replace("HID A", "HIS A"), "requires a declared");
}

#[test]
fn explicit_selection_and_cache_invalidation() {
    let base = pdb(PDB, &options());
    let body = PDB.strip_suffix("END\n").unwrap();
    let models = format!("MODEL        1\n{body}ENDMDL\nMODEL        2\n{body}ENDMDL\nEND\n");
    reject(&models, "ModelSelectionRequired");
    let selected = pdb(
        &models,
        &ReceptorOptions {
            model: PdbModelSelection::Model(2),
            ..options()
        },
    );
    assert_eq!(selected.atoms().len(), base.atoms().len());
    assert_ne!(selected.digest(), base.digest());
    let a = PDB.lines().find(|l| l.starts_with("ATOM      4")).unwrap();
    let alt = PDB.replace(
        a,
        &format!(
            "{}\n{}",
            a.replace(" CYX", "ACYX"),
            a.replace(" CYX", "BCYX").replacen("    4", "  100", 1)
        ),
    );
    let r = pdb(
        &alt,
        &ReceptorOptions {
            altloc: AltlocPolicy::Select('A'),
            ..options()
        },
    );
    assert_eq!(r.atoms().len(), base.atoms().len());
    let his = PDB.replace("HID A", "HIS A");
    let explicit = pdb(
        &his,
        &ReceptorOptions {
            residue_states: BTreeMap::from([(id('A', 2, None), "HIE".into())]),
            ..options()
        },
    );
    assert_eq!(
        explicit.atoms()[named(&explicit, 1, "ND1")].ad_type,
        AdAtomType::NA
    );
    assert_ne!(
        base.digest(),
        pdb(&PDB.replacen("   3.326", "   3.327", 1), &options()).digest()
    );
    assert_ne!(
        base.digest(),
        pdb(
            PDB,
            &ReceptorOptions {
                xs_profile: ScoringProfileId::Vinardo,
                ..options()
            }
        )
        .digest()
    );
    assert!(prepare_receptor(
        PDB.as_bytes(),
        PdbDialect::Pdb,
        &ReceptorOptions {
            chains: ChainPolicy::Only(BTreeSet::from(['A'])),
            ..options()
        }
    )
    .is_err());
}

// Exercise every library row through the public parser and polymer builder.
// The independently pinned graph and charge checks above use fixed coordinates.
#[test]
fn standard_residue_and_terminal_template_matrix() {
    let mut table = BTreeMap::<&str, Vec<(&str, &str, Vec3)>>::new();
    let mut key = "";
    for line in include_str!("../src/native_receptor/ff14sb.txt").lines() {
        if line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') {
            key = line.trim_matches(['[', ']']);
            continue;
        }
        let f: Vec<_> = line.split_whitespace().collect();
        if f[1] != "H" {
            table.entry(key).or_default().push((
                f[0],
                f[1],
                Vec3::new(
                    f[4].parse().unwrap(),
                    f[5].parse().unwrap(),
                    f[6].parse().unwrap(),
                ),
            ));
        }
    }
    assert_eq!(table.len(), 72);
    let mut charges = BTreeSet::new();
    const STATES:&str="ALA ARG ASH ASN ASP CYS CYX GLH GLN GLU GLY HID HIE HIP ILE LEU LYN LYS MET PHE PRO SER THR TRP TYR VAL";
    for state in STATES.split_whitespace() {
        for slot in 0..3 {
            let mut states = ["ALA"; 3];
            states[slot] = state;
            let keys = [
                format!("N{}", states[0]),
                states[1].into(),
                format!("C{}", states[2]),
            ];
            if !table.contains_key(keys[slot].as_str()) {
                continue;
            }
            let mut peptide = Vec::new();
            let mut previous_c = Vec3::ZERO;
            let mut sg = Vec3::ZERO;
            for (j, (key, &res)) in keys.iter().zip(&states).enumerate() {
                let sites = &table[key.as_str()];
                let origin = sites.iter().find(|(n, _, _)| *n == "N").unwrap().2;
                let offset = previous_c + Vec3::new(1.33, 0., 0.) - origin;
                for &(name, element, x) in sites {
                    let v = x + offset;
                    if name == "C" {
                        previous_c = v;
                    }
                    if name == "SG" {
                        sg = v;
                    }
                    peptide.push((j + 1, res, name, element, v));
                }
            }
            let mut input = String::new();
            let mut serial = 0;
            let mut o = options();
            let chains = if state == "CYX" {
                o.disulfides.insert((
                    id('A', slot as i32 + 1, None),
                    id('B', slot as i32 + 1, None),
                ));
                "AB"
            } else {
                "A"
            };
            for chain in chains.chars() {
                for &(seq, res, name, element, v) in &peptide {
                    let v = if chain == 'A' {
                        v
                    } else {
                        Vec3::new(2. * sg.x - v.x, 2. * sg.y - v.y, v.z + 2.04)
                    };
                    serial += 1;
                    input+=&format!("ATOM  {serial:5} {name:4} {res:3} {chain}{seq:4}    {:8.3}{:8.3}{:8.3}  1.00  0.00          {element:>2}\n",v.x,v.y,v.z);
                }
            }
            for h in [
                HydrogenPolicy::ExplicitAll,
                HydrogenPolicy::UnitedNonpolarPolarRetained,
            ] {
                o.hydrogens = h;
                let r = pdb(&input, &o);
                assert_eq!(r.residues()[slot].template, keys[slot]);
                if h == HydrogenPolicy::ExplicitAll {
                    for a in r.atoms().iter().filter(|a| a.residue == slot) {
                        charges.insert(format!(
                            "{}/{}/{}",
                            keys[slot],
                            a.name,
                            (1e6 * a.partial_charge).round() as i64
                        ));
                    }
                }
            }
        }
    }
    // Sorted template/name/charge rows (units of 1e-6 e) independently
    // obtained from OpenMM 8.6.0 amber14/protein.ff14SB.xml.
    assert_eq!(charges.len(), 1226);
    let rows = charges.into_iter().collect::<Vec<_>>().join("\n") + "\n";
    assert_eq!(
        fd_chem::sha256_hex(rows.as_bytes()),
        "602b819ca3da26322ca89337d61f9fe7cb8b8b8b9a34fb805c196a0e5b7a6524"
    );
}

#[test]
fn explicit_chain_break_and_conect_disulfide() {
    let a = PDB
        .replace("SSBOND   1 CYS A    1    CYS B    1\n", "")
        .replace("END\n", "CONECT    6   47\nEND\n");
    assert_eq!(pdb(&a, &options()).bonds(), pdb(PDB, &options()).bonds());
    // Reuse chain A after TER and skip from residue 4 to 11. Preserve two
    // separately charged termini despite the shared author chain.
    let same_chain = a
        .replace("CYX B   1", "CYX A  11")
        .replace("ALA B   2", "ALA A  12");
    let r = pdb(&same_chain, &options());
    assert_eq!(r.residues()[4].segment, 0);
    assert_eq!(r.residues()[5].segment, 1);
    assert_eq!(r.chain_charges(), &BTreeMap::from([('A', 1)]));
    reject(&same_chain.replacen("TER\n", "", 1), "numbering gap");
}
