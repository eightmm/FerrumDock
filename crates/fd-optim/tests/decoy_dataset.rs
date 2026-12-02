//! Decoy dataset builder (P2 #24): binning, shortfalls, determinism, writers.

use fd_core::Vec3;
use fd_optim::decoy_dataset::{
    build_decoys, clear_publish_lock, coords_sha256, find_coordinate_collisions, sha256_hex,
    write_dataset, BinShortfall, DatasetConfig, DatasetError, DecoyCandidate, DecoyInput,
    EnergyBin, LigandTopology, RmsdBin, RunProvenance, StratifyBy, DECOY_SCHEMA, JSONL_FILE,
    MANIFEST_FILE, PUBLISH_LOCK_FILE, SDF_FILE,
};
use fd_optim::mc_search::{CandidatePose, LocalTermination, PoseEnergy};
use fd_optim::rmsd::{AutomorphismGroup, GraphNodeLabel, RmsdMetric};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

static DIR_N: AtomicU32 = AtomicU32::new(0);
struct TempDir(PathBuf);
impl TempDir {
    fn new() -> Self {
        let n = DIR_N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("fd-decoy-test-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        Self(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// -------------------------------------------------------------- fixtures

// Multiples of 0.25 so uniform shifts give exactly representable RMSDs.
fn ref_coords() -> Vec<Vec3> {
    vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.5, 0.0, 0.0),
        Vec3::new(2.25, 1.25, 0.0),
        Vec3::new(2.25, -1.25, 0.0),
    ]
}

fn provenance(complex: &str) -> RunProvenance {
    RunProvenance {
        complex_id: complex.into(),
        scorer_profile: "vina-vina-bb64e5e2".into(),
        strategy: "mc-chains@1".into(),
        backend: "cpu".into(),
        search_seed: 42,
        request_digest: sha256_hex(b"request"),
        kernel_digest: Some(sha256_hex(b"ptx")),
        input_digests: vec![
            ("receptor".into(), sha256_hex(b"rec")),
            ("ligand".into(), sha256_hex(b"lig")),
        ],
    }
}

fn input(complex: &str) -> DecoyInput {
    DecoyInput {
        reference_atom_coords: ref_coords(),
        heavy_indices: vec![0, 1, 2, 3],
        topology: LigandTopology {
            elements: ["C", "C", "O", "N"].map(String::from).to_vec(),
            bonds: vec![(0, 1, 1), (1, 2, 1), (1, 3, 2)],
            formal_charges: vec![0, 0, -1, 1],
            isotopes: vec![0, 13, 0, 15],
        },
        provenance: provenance(complex),
    }
}

fn shifted(dx: f64, dy: f64) -> Vec<Vec3> {
    ref_coords()
        .into_iter()
        .map(|c| Vec3::new(c.x + dx, c.y + dy, c.z))
        .collect()
}

fn cand(id: u64, dx: f64, energy: f64) -> DecoyCandidate {
    DecoyCandidate {
        candidate_id: id,
        chain_id: 0,
        proposal_index: id as usize,
        atom_coords: shifted(dx, 0.0),
        intermolecular: energy - 0.5,
        intramolecular: 0.5,
        search_objective: energy,
        feasible: true,
    }
}

fn rmsd_cfg(bins: &[(f64, f64)], per_bin: usize) -> DatasetConfig {
    DatasetConfig {
        per_bin,
        stratify: StratifyBy::Rmsd(bins.iter().map(|&(lo, hi)| RmsdBin { lo, hi }).collect()),
        min_pairwise_rmsd: 0.0,
        require_feasible: true,
        rmsd_metric: RmsdMetric::DirectAtomOrder,
        seed: 1,
    }
}

fn energy_cfg(bins: &[(f64, f64)], per_bin: usize) -> DatasetConfig {
    DatasetConfig {
        stratify: StratifyBy::Energy(
            bins.iter()
                .map(|&(lo, hi)| EnergyBin {
                    lo_kcal: lo,
                    hi_kcal: hi,
                })
                .collect(),
        ),
        ..rmsd_cfg(&[(0.0, 1.0)], per_bin)
    }
}

fn ids(b: &fd_optim::decoy_dataset::DecoyBuild) -> Vec<u64> {
    b.decoys.iter().map(|d| d.record.candidate_id).collect()
}

// ------------------------------------------------------------------ hash

#[test]
fn sha256_known_vectors_and_coords_hash_properties() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(&[b'a'; 56]),
        "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"
    );
    assert_eq!(
        sha256_hex(&[b'a'; 64]),
        "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"
    );
    let a = ref_coords();
    assert_eq!(coords_sha256(&a), coords_sha256(&a.clone()));
    let mut b = a.clone();
    b[0].x = f64::from_bits(b[0].x.to_bits() ^ 1);
    assert_ne!(
        coords_sha256(&a),
        coords_sha256(&b),
        "one ulp changes the hash"
    );
    let mut c = a.clone();
    c[0].x = -0.0;
    assert_eq!(coords_sha256(&a), coords_sha256(&c), "-0.0 canonicalized");
    assert_ne!(coords_sha256(&a[..3]), coords_sha256(&a));
}

// ------------------------------------------------------- 1. RMSD binning

fn rmsd_bins_assignment_boundary() {
    let cands: Vec<_> = [0.0, 0.75, 1.0, 1.5, 2.0, 5.0]
        .iter()
        .enumerate()
        .map(|(i, &dx)| cand(i as u64 + 1, dx, -5.0 + i as f64))
        .collect();
    let b = build_decoys(
        &input("c1"),
        &cands,
        &rmsd_cfg(&[(0.0, 1.0), (1.0, 2.0), (2.0, f64::INFINITY)], 10),
    )
    .unwrap();
    let bin_of = |id: u64| {
        b.decoys
            .iter()
            .find(|d| d.record.candidate_id == id)
            .unwrap()
            .record
            .bin_index
    };
    assert_eq!([1, 2, 3, 4, 5, 6].map(bin_of), [0, 0, 1, 1, 2, 2]);
    for d in &b.decoys {
        let dx = cands[d.record.candidate_id as usize - 1].atom_coords[0].x;
        assert_eq!(d.record.rmsd_to_reference, dx, "exact shift RMSD");
        assert_eq!(d.record.rmsd_metric, "direct-atom-order-rmsd");
        assert!(d.record.rmsd_exact);
    }
    assert!(b.shortfalls.iter().all(|s| s.found == s.eligible));
    assert_eq!(b.unbinned, 0);
}

fn candidates_outside_every_bin_are_counted_not_forced_in() {
    let cands = [cand(1, 0.5, -1.0), cand(2, 1.5, -2.0), cand(3, 2.5, -3.0)];
    let b = build_decoys(&input("c"), &cands, &rmsd_cfg(&[(0.0, 1.0), (2.0, 3.0)], 5)).unwrap();
    assert_eq!(ids(&b).len(), 2);
    assert_eq!(b.unbinned, 1);
    assert!(!ids(&b).contains(&2));
}

fn invalid_bins_and_config_are_rejected() {
    let bad: Vec<Vec<(f64, f64)>> = vec![
        vec![],
        vec![(1.0, 2.0), (0.0, 1.0)],
        vec![(0.0, 2.0), (1.0, 3.0)],
        vec![(-1.0, 1.0)],
        vec![(1.0, 1.0)],
        vec![(2.0, 1.0)],
        vec![(0.0, f64::NAN)],
        vec![(f64::NAN, 1.0)],
        vec![(f64::INFINITY, f64::INFINITY)],
    ];
    for bins in bad {
        for cfg in [rmsd_cfg(&bins, 1), energy_cfg(&bins, 1)] {
            assert!(
                matches!(
                    build_decoys(&input("c"), &[], &cfg),
                    Err(DatasetError::InvalidBins(_))
                ),
                "{bins:?}"
            );
        }
    }
    assert!(build_decoys(&input("c"), &[], &rmsd_cfg(&[(0.0, 1.0)], 0)).is_err());
    let mut c = rmsd_cfg(&[(0.0, 1.0)], 1);
    c.min_pairwise_rmsd = f64::NAN;
    assert!(build_decoys(&input("c"), &[], &c).is_err());
    c.min_pairwise_rmsd = -1.0;
    assert!(build_decoys(&input("c"), &[], &c).is_err());
    // Touching bins are fine.
    assert!(build_decoys(&input("c"), &[], &rmsd_cfg(&[(0.0, 1.0), (1.0, 2.0)], 1)).is_ok());
}

// ------------------------------------------------------ 2. energy binning

fn energy_bins_relative_to_best() {
    let mut cands = vec![
        cand(1, 0.0, -10.0),
        cand(2, 0.5, -9.5),
        cand(3, 1.0, -8.0),
        cand(4, 1.5, -5.0),
    ];
    // A better but infeasible pose must not shift the reference energy.
    let mut infeasible = cand(5, 2.0, -20.0);
    infeasible.feasible = false;
    cands.push(infeasible);
    let b = build_decoys(
        &input("c"),
        &cands,
        &energy_cfg(&[(0.0, 1.0), (1.0, 3.0), (3.0, f64::INFINITY)], 10),
    )
    .unwrap();
    let get = |id| {
        b.decoys
            .iter()
            .find(|d| d.record.candidate_id == id)
            .unwrap()
    };
    assert_eq!(get(1).record.relative_energy_kcal, 0.0);
    assert_eq!(get(2).record.relative_energy_kcal, 0.5);
    assert_eq!(get(3).record.relative_energy_kcal, 2.0);
    assert_eq!(get(4).record.relative_energy_kcal, 5.0);
    assert_eq!([1, 2, 3, 4].map(|i| get(i).record.bin_index), [0, 0, 1, 2]);
    assert_eq!(b.excluded_infeasible, 1);
    assert!(!ids(&b).contains(&5));
    assert_eq!(get(3).record.search_objective, -8.0);
    assert_eq!(get(3).record.intramolecular, 0.5);
}

// ---------------------------------------------------------- 3. shortfalls

fn shortfall_reported_not_padded() {
    let cands = [cand(1, 0.25, -3.0), cand(2, 0.5, -2.0)];
    let b = build_decoys(&input("c"), &cands, &rmsd_cfg(&[(0.0, 1.0), (1.0, 2.0)], 3)).unwrap();
    assert_eq!(
        b.shortfalls,
        vec![
            BinShortfall {
                bin_index: 0,
                requested: 3,
                found: 2,
                eligible: 2
            },
            BinShortfall {
                bin_index: 1,
                requested: 3,
                found: 0,
                eligible: 0
            },
        ]
    );
    let mut got = ids(&b);
    got.sort();
    assert_eq!(got, vec![1, 2], "only real candidates, each once");
    // Every output coordinate list is exactly an input candidate's.
    for d in &b.decoys {
        assert_eq!(
            d.atom_coords,
            cands[d.record.candidate_id as usize - 1].atom_coords
        );
    }
}

fn no_candidates_reports_every_bin_short() {
    let b = build_decoys(&input("c"), &[], &rmsd_cfg(&[(0.0, 1.0), (1.0, 2.0)], 2)).unwrap();
    assert!(b.decoys.is_empty());
    assert_eq!(b.shortfalls.len(), 2);
    assert!(b
        .shortfalls
        .iter()
        .all(|s| s.found == 0 && s.requested == 2));
}

// --------------------------------------------------- 4. pairwise spacing

fn min_pairwise_rmsd_enforced_within_bin() {
    let cands: Vec<_> = (0..6)
        .map(|i| cand(i + 1, i as f64 * 0.1, -1.0 - i as f64))
        .collect();
    for seed in 0..8 {
        let mut cfg = rmsd_cfg(&[(0.0, 1.0)], 6);
        cfg.min_pairwise_rmsd = 0.25;
        cfg.seed = seed;
        let b = build_decoys(&input("c"), &cands, &cfg).unwrap();
        for (i, a) in b.decoys.iter().enumerate() {
            for c in &b.decoys[i + 1..] {
                let d = (a.atom_coords[0].x - c.atom_coords[0].x).abs();
                assert!(d >= 0.25 - 1e-12, "seed {seed}: pair at {d}");
            }
        }
        let s = &b.shortfalls[0];
        assert_eq!(s.eligible, 6);
        assert!(
            s.found < 6 && s.found >= 2,
            "seed {seed}: found {}",
            s.found
        );
        assert_eq!(s.found, b.decoys.len());
    }
}

// ------------------------------------------------------ 5. symmetry-aware

fn symmetric_ligand_uses_automorphism_rmsd() {
    let swapped = {
        let mut c = ref_coords();
        c.swap(2, 3);
        c
    };
    let cands = [DecoyCandidate {
        atom_coords: swapped,
        ..cand(1, 0.0, -4.0)
    }];
    let bins = [(0.0, 0.5), (0.5, f64::INFINITY)];

    let direct = build_decoys(&input("c"), &cands, &rmsd_cfg(&bins, 1)).unwrap();
    assert_eq!(direct.decoys[0].record.bin_index, 1);
    assert!(direct.decoys[0].record.rmsd_to_reference > 0.5);

    let label = GraphNodeLabel {
        element_key: 6,
        formal_charge: None,
        isotope: None,
        aromatic: false,
        xs_type_id: None,
    };
    let group =
        AutomorphismGroup::compute(&[label; 4], &[(0, 1, 1), (1, 2, 1), (1, 3, 1)], 100).unwrap();
    assert!(group.permutations.len() >= 2);
    let mut cfg = rmsd_cfg(&bins, 1);
    cfg.rmsd_metric = RmsdMetric::SymmetryAware(group);
    let sym = build_decoys(&input("c"), &cands, &cfg).unwrap();
    assert_eq!(sym.decoys[0].record.bin_index, 0);
    assert!(sym.decoys[0].record.rmsd_to_reference < 1e-12);
    assert_eq!(sym.decoys[0].record.rmsd_metric, "automorphism-exact-rmsd");
}

// ------------------------------------------------------- 6. determinism

fn deterministic_same_seed_and_seed_changes_selection() {
    let cands: Vec<_> = (0..30)
        .map(|i| cand(i + 1, i as f64 * 0.03, -1.0 - i as f64 * 0.1))
        .collect();
    let run = |seed: u64| {
        let mut cfg = rmsd_cfg(&[(0.0, 1.0)], 5);
        cfg.seed = seed;
        build_decoys(&input("c"), &cands, &cfg).unwrap()
    };
    assert_eq!(run(7), run(7));
    assert_ne!(ids(&run(7)), ids(&run(8)));
    // Candidate input order does not matter.
    let mut rev = cands.clone();
    rev.reverse();
    let mut cfg = rmsd_cfg(&[(0.0, 1.0)], 5);
    cfg.seed = 7;
    assert_eq!(build_decoys(&input("c"), &rev, &cfg).unwrap(), run(7));
}

// ----------------------------------------------- minimal JSON / SDF readers

#[derive(Debug, Clone, PartialEq)]
enum J {
    Str(String),
    Num(String),
    Bool(bool),
    Null,
    Obj(Vec<(String, J)>),
}

fn parse_json(s: &str) -> J {
    fn ws(b: &[u8], i: &mut usize) {
        while *i < b.len() && b[*i].is_ascii_whitespace() {
            *i += 1;
        }
    }
    fn string(b: &[u8], i: &mut usize) -> String {
        assert_eq!(b[*i], b'"');
        *i += 1;
        let mut out = String::new();
        loop {
            match b[*i] {
                b'"' => {
                    *i += 1;
                    return out;
                }
                b'\\' => {
                    *i += 1;
                    match b[*i] {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'u' => {
                            let h = std::str::from_utf8(&b[*i + 1..*i + 5]).unwrap();
                            out.push(char::from_u32(u32::from_str_radix(h, 16).unwrap()).unwrap());
                            *i += 4;
                        }
                        c => panic!("bad escape {c}"),
                    }
                    *i += 1;
                }
                _ => {
                    let rest = std::str::from_utf8(&b[*i..]).unwrap();
                    let ch = rest.chars().next().unwrap();
                    out.push(ch);
                    *i += ch.len_utf8();
                }
            }
        }
    }
    fn value(b: &[u8], i: &mut usize) -> J {
        ws(b, i);
        match b[*i] {
            b'"' => J::Str(string(b, i)),
            b'{' => {
                *i += 1;
                let mut fields = Vec::new();
                loop {
                    ws(b, i);
                    if b[*i] == b'}' {
                        *i += 1;
                        return J::Obj(fields);
                    }
                    if b[*i] == b',' {
                        *i += 1;
                        ws(b, i);
                    }
                    let k = string(b, i);
                    ws(b, i);
                    assert_eq!(b[*i], b':');
                    *i += 1;
                    fields.push((k, value(b, i)));
                }
            }
            b't' => {
                *i += 4;
                J::Bool(true)
            }
            b'f' => {
                *i += 5;
                J::Bool(false)
            }
            b'n' => {
                *i += 4;
                J::Null
            }
            _ => {
                let st = *i;
                while *i < b.len() && !matches!(b[*i], b',' | b'}' | b' ' | b'\n') {
                    *i += 1;
                }
                let t = std::str::from_utf8(&b[st..*i]).unwrap().to_string();
                t.parse::<f64>().expect("valid JSON number");
                J::Num(t)
            }
        }
    }
    let b = s.as_bytes();
    let mut i = 0;
    let v = value(b, &mut i);
    ws(b, &mut i);
    assert_eq!(i, b.len(), "trailing JSON text");
    v
}

fn get<'a>(o: &'a J, key: &str) -> &'a J {
    let J::Obj(f) = o else {
        panic!("not an object")
    };
    &f.iter()
        .find(|(k, _)| k == key)
        .unwrap_or_else(|| panic!("missing key {key}"))
        .1
}
fn as_str(j: &J) -> &str {
    match j {
        J::Str(s) | J::Num(s) => s,
        other => panic!("{other:?}"),
    }
}

struct SdfBlock {
    title: String,
    atoms: Vec<(f64, f64, f64, String, u8)>,
    bonds: Vec<(usize, usize, u8)>,
    props: Vec<String>,
    tags: Vec<(String, String)>,
}

fn parse_sdf(text: &str) -> Vec<SdfBlock> {
    text.split("$$$$\n")
        .filter(|b| !b.trim().is_empty())
        .map(|block| {
            let lines: Vec<&str> = block.lines().collect();
            let counts = lines[3];
            let na: usize = counts[0..3].trim().parse().unwrap();
            let nb: usize = counts[3..6].trim().parse().unwrap();
            assert!(counts.ends_with("V2000"));
            let atoms = lines[4..4 + na]
                .iter()
                .map(|l| {
                    (
                        l[0..10].trim().parse().unwrap(),
                        l[10..20].trim().parse().unwrap(),
                        l[20..30].trim().parse().unwrap(),
                        l[31..34].trim().to_string(),
                        l[36..39].trim().parse().unwrap(),
                    )
                })
                .collect();
            let bonds = lines[4 + na..4 + na + nb]
                .iter()
                .map(|l| {
                    (
                        l[0..3].trim().parse::<usize>().unwrap() - 1,
                        l[3..6].trim().parse::<usize>().unwrap() - 1,
                        l[6..9].trim().parse().unwrap(),
                    )
                })
                .collect();
            let prop_start = 4 + na + nb;
            let end_rel = lines[prop_start..]
                .iter()
                .position(|&l| l == "M  END")
                .expect("M  END");
            let end_idx = prop_start + end_rel;
            let props = lines[prop_start..end_idx]
                .iter()
                .map(|s| s.to_string())
                .collect();
            let mut tags = Vec::new();
            let mut i = end_idx + 1;
            while i < lines.len() {
                if let Some(name) = lines[i]
                    .strip_prefix("> <")
                    .and_then(|s| s.strip_suffix('>'))
                {
                    tags.push((name.to_string(), lines[i + 1].to_string()));
                    i += 2;
                } else {
                    i += 1;
                }
            }
            SdfBlock {
                title: lines[0].to_string(),
                atoms,
                bonds,
                props,
                tags,
            }
        })
        .collect()
}

fn tag<'a>(b: &'a SdfBlock, name: &str) -> &'a str {
    &b.tags
        .iter()
        .find(|(k, _)| k == name)
        .unwrap_or_else(|| panic!("missing tag {name}"))
        .1
}

fn sample_build() -> (DecoyInput, fd_optim::decoy_dataset::DecoyBuild) {
    let inp = input("1abc");
    let cands: Vec<_> = (0..8)
        .map(|i| cand(i + 1, i as f64 * 0.3, -2.0 - i as f64 * 0.37))
        .collect();
    let b = build_decoys(
        &inp,
        &cands,
        &rmsd_cfg(&[(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)], 2),
    )
    .unwrap();
    assert!(b.decoys.len() >= 4);
    (inp, b)
}

fn jsonl_roundtrip_matches_sdf_and_manifest() {
    let (inp, b) = sample_build();
    let t = TempDir::new();
    let m = write_dataset(&t.0, &inp, &b, false).unwrap();
    assert_eq!(m.record_count, b.decoys.len());

    let jsonl = std::fs::read_to_string(t.0.join(JSONL_FILE)).unwrap();
    let sdf = std::fs::read_to_string(t.0.join(SDF_FILE)).unwrap();
    let rows: Vec<J> = jsonl.lines().map(parse_json).collect();
    let blocks = parse_sdf(&sdf);
    assert_eq!(rows.len(), b.decoys.len());
    assert_eq!(blocks.len(), b.decoys.len());

    for ((row, blk), d) in rows.iter().zip(&blocks).zip(&b.decoys) {
        assert_eq!(as_str(get(row, "schema")), DECOY_SCHEMA);
        assert_eq!(as_str(get(row, "decoy_id")), d.record.decoy_id);
        assert_eq!(blk.title, d.record.decoy_id);
        assert_eq!(tag(blk, "decoy_id"), d.record.decoy_id);
        // Floats round-trip exactly through both formats.
        for (key, want) in [
            ("search_objective", d.record.search_objective),
            ("rmsd_to_reference", d.record.rmsd_to_reference),
            ("relative_energy_kcal", d.record.relative_energy_kcal),
            ("intermolecular", d.record.intermolecular),
        ] {
            assert_eq!(as_str(get(row, key)).parse::<f64>().unwrap(), want, "{key}");
            assert_eq!(tag(blk, key).parse::<f64>().unwrap(), want, "sdf {key}");
        }
        assert_eq!(
            as_str(get(row, "bin_index")),
            d.record.bin_index.to_string()
        );
        assert_eq!(tag(blk, "bin_index"), d.record.bin_index.to_string());
        // SDF keeps 4 decimals; the hash covers the exact coordinates.
        assert_eq!(blk.atoms.len(), d.atom_coords.len());
        for (a, c) in blk.atoms.iter().zip(&d.atom_coords) {
            assert!(
                (a.0 - c.x).abs() <= 5.1e-5
                    && (a.1 - c.y).abs() <= 5.1e-5
                    && (a.2 - c.z).abs() <= 5.1e-5
            );
        }
        assert_eq!(
            as_str(get(row, "coords_sha256")),
            coords_sha256(&d.atom_coords)
        );
        assert_eq!(tag(blk, "coords_sha256"), coords_sha256(&d.atom_coords));
        // Atom order and topology are the input's, unchanged, including atom charge codes & M CHG / M ISO.
        let elems: Vec<&str> = blk.atoms.iter().map(|a| a.3.as_str()).collect();
        let chg_codes: Vec<u8> = blk.atoms.iter().map(|a| a.4).collect();
        assert_eq!(elems, ["C", "C", "O", "N"]);
        assert_eq!(chg_codes, [0, 0, 5, 3]);
        assert_eq!(blk.bonds, inp.topology.bonds);
        assert!(blk.props.iter().any(|l| l == "M  CHG  2   3  -1   4   1"));
        assert!(blk.props.iter().any(|l| l == "M  ISO  2   2  13   4  15"));
    }

    // Manifest hashes and sizes match the files on disk.
    let manifest = std::fs::read_to_string(t.0.join(MANIFEST_FILE)).unwrap();
    let mj = parse_json_with_arrays(&manifest);
    assert!(mj.contains("\"record_count\": "));
    for f in &m.files {
        let bytes = std::fs::read(t.0.join(&f.name)).unwrap();
        assert_eq!(f.bytes as usize, bytes.len());
        assert_eq!(f.sha256, sha256_hex(&bytes));
        assert!(manifest.contains(&f.sha256) && manifest.contains(&f.name));
    }
    assert!(manifest.contains(&format!("\"record_count\": {}", b.decoys.len())));
    // No temp files left behind.
    let names: Vec<String> = std::fs::read_dir(&t.0)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names.len(), 3, "{names:?}");
}

/// The manifest contains arrays, which the mini parser does not model; only
/// check that it is balanced, quoted JSON text.
fn parse_json_with_arrays(s: &str) -> &str {
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for ch in s.chars() {
        if in_str {
            match (esc, ch) {
                (true, _) => esc = false,
                (false, '\\') => esc = true,
                (false, '"') => in_str = false,
                _ => {}
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' | '[' => depth += 1,
            '}' | ']' => depth -= 1,
            _ => {}
        }
        assert!(depth >= 0);
    }
    assert!(!in_str && depth == 0, "unbalanced manifest JSON");
    s
}

// ---------------------------------------------------- 7. provenance

fn provenance_complete_in_jsonl_sdf_and_manifest() {
    let (inp, b) = sample_build();
    let t = TempDir::new();
    write_dataset(&t.0, &inp, &b, false).unwrap();
    let jsonl = std::fs::read_to_string(t.0.join(JSONL_FILE)).unwrap();
    let blocks = parse_sdf(&std::fs::read_to_string(t.0.join(SDF_FILE)).unwrap());
    let p = &inp.provenance;
    for (line, blk) in jsonl.lines().zip(&blocks) {
        let row = parse_json(line);
        assert_eq!(as_str(get(&row, "complex_id")), p.complex_id);
        assert_eq!(as_str(get(&row, "scorer_profile")), p.scorer_profile);
        assert_eq!(as_str(get(&row, "strategy")), "mc-chains@1");
        assert_eq!(as_str(get(&row, "backend")), "cpu");
        assert_eq!(as_str(get(&row, "search_seed")), "42");
        assert_eq!(as_str(get(&row, "request_digest")), p.request_digest);
        assert_eq!(
            as_str(get(&row, "kernel_digest")),
            p.kernel_digest.clone().unwrap()
        );
        let J::Obj(inputs) = get(&row, "input_digests") else {
            panic!()
        };
        assert_eq!(inputs.len(), 2);
        for k in [
            "scorer_profile",
            "strategy",
            "request_digest",
            "kernel_digest",
            "complex_id",
        ] {
            assert!(!tag(blk, k).is_empty(), "sdf tag {k}");
        }
    }
    let manifest = std::fs::read_to_string(t.0.join(MANIFEST_FILE)).unwrap();
    for needle in [
        &p.request_digest,
        &p.scorer_profile,
        &p.strategy,
        &p.complex_id,
    ] {
        assert!(manifest.contains(needle.as_str()));
    }
}

fn kernel_digest_none_is_null_and_invalid_provenance_is_rejected() {
    let mut inp = input("c");
    inp.provenance.kernel_digest = None;
    let b = build_decoys(&inp, &[cand(1, 0.0, -1.0)], &rmsd_cfg(&[(0.0, 1.0)], 1)).unwrap();
    let t = TempDir::new();
    write_dataset(&t.0, &inp, &b, false).unwrap();
    let row = parse_json(
        std::fs::read_to_string(t.0.join(JSONL_FILE))
            .unwrap()
            .lines()
            .next()
            .unwrap(),
    );
    assert_eq!(get(&row, "kernel_digest"), &J::Null);

    type ProvEdit = Box<dyn Fn(&mut RunProvenance)>;
    let edits: Vec<ProvEdit> = vec![
        Box::new(|p| p.request_digest = "abc".into()),
        Box::new(|p| p.request_digest = "G".repeat(64)),
        Box::new(|p| p.request_digest = sha256_hex(b"x").to_uppercase()),
        Box::new(|p| p.kernel_digest = Some("zz".into())),
        Box::new(|p| p.complex_id = "a\nb".into()),
        Box::new(|p| p.complex_id = String::new()),
        Box::new(|p| p.strategy = String::new()),
        Box::new(|p| p.scorer_profile = "x\ty".into()),
        Box::new(|p| p.input_digests = vec![("r".into(), "short".into())]),
    ];
    for (i, e) in edits.iter().enumerate() {
        let mut inp = input("c");
        e(&mut inp.provenance);
        assert!(
            matches!(
                build_decoys(&inp, &[], &rmsd_cfg(&[(0.0, 1.0)], 1)),
                Err(DatasetError::InvalidField(_))
            ),
            "edit {i}"
        );
    }
}

fn json_strings_are_escaped() {
    let mut inp = input("a\"b\\c é");
    inp.provenance.strategy = "s\"q".into();
    let b = build_decoys(&inp, &[cand(1, 0.0, -1.0)], &rmsd_cfg(&[(0.0, 1.0)], 1)).unwrap();
    let t = TempDir::new();
    write_dataset(&t.0, &inp, &b, false).unwrap();
    let line = std::fs::read_to_string(t.0.join(JSONL_FILE)).unwrap();
    assert_eq!(line.lines().count(), 1);
    let row = parse_json(line.lines().next().unwrap());
    assert_eq!(as_str(get(&row, "complex_id")), "a\"b\\c é");
    assert_eq!(as_str(get(&row, "strategy")), "s\"q");
}

// ---------------------------------------------- 8. validity / exclusion

fn infeasible_excluded_when_required_and_kept_otherwise() {
    let mut bad = cand(2, 0.5, -3.0);
    bad.feasible = false;
    let cands = [cand(1, 0.25, -2.0), bad];
    let bins = [(0.0, 1.0)];
    let strict = build_decoys(&input("c"), &cands, &rmsd_cfg(&bins, 5)).unwrap();
    assert_eq!(ids(&strict), vec![1]);
    assert_eq!(strict.excluded_infeasible, 1);
    let mut lax = rmsd_cfg(&bins, 5);
    lax.require_feasible = false;
    let both = build_decoys(&input("c"), &cands, &lax).unwrap();
    assert_eq!(both.decoys.len(), 2);
    assert!(both.decoys.iter().any(|d| !d.record.feasible));
    assert_eq!(both.excluded_infeasible, 0);
}

fn reference_atom_count_mismatch_and_bad_inputs_are_errors() {
    let mut short = cand(1, 0.0, -1.0);
    short.atom_coords.pop();
    assert!(matches!(
        build_decoys(&input("c"), &[short], &rmsd_cfg(&[(0.0, 1.0)], 1)),
        Err(DatasetError::AtomCountMismatch {
            candidate_id: 1,
            expected: 4,
            actual: 3
        })
    ));
    let mut nan = cand(1, 0.0, -1.0);
    nan.atom_coords[1].y = f64::NAN;
    assert!(matches!(
        build_decoys(&input("c"), &[nan], &rmsd_cfg(&[(0.0, 1.0)], 1)),
        Err(DatasetError::NonFinite {
            candidate_id: Some(1),
            ..
        })
    ));
    let mut e = cand(1, 0.0, -1.0);
    e.search_objective = f64::INFINITY;
    assert!(matches!(
        build_decoys(&input("c"), &[e], &rmsd_cfg(&[(0.0, 1.0)], 1)),
        Err(DatasetError::NonFinite { .. })
    ));
    assert!(matches!(
        build_decoys(
            &input("c"),
            &[cand(1, 0.0, -1.0), cand(1, 0.5, -2.0)],
            &rmsd_cfg(&[(0.0, 1.0)], 1)
        ),
        Err(DatasetError::DuplicateCandidateId(1))
    ));
    let mut huge = cand(1, 0.0, -1.0);
    huge.atom_coords[0].x = 1.0e4;
    assert!(build_decoys(&input("c"), &[huge], &rmsd_cfg(&[(0.0, 1.0)], 1)).is_err());

    type InputEdit = Box<dyn Fn(&mut DecoyInput)>;
    let edits: Vec<InputEdit> = vec![
        Box::new(|i| i.heavy_indices = vec![]),
        Box::new(|i| i.heavy_indices = vec![0, 9]),
        Box::new(|i| i.heavy_indices = vec![0, 0]),
        Box::new(|i| i.topology.elements.pop().map(drop).unwrap_or(())),
        Box::new(|i| i.topology.elements[0] = "Carbon".into()),
        Box::new(|i| i.topology.elements[0] = "1".into()),
        Box::new(|i| i.topology.elements[0] = "Xx".into()),
        Box::new(|i| i.topology.elements[0] = "A".into()),
        Box::new(|i| i.topology.formal_charges.pop().map(drop).unwrap_or(())),
        Box::new(|i| i.topology.formal_charges[0] = 16),
        Box::new(|i| i.topology.formal_charges[0] = -16),
        Box::new(|i| i.topology.isotopes.pop().map(drop).unwrap_or(())),
        Box::new(|i| i.topology.isotopes[0] = 1000),
        Box::new(|i| i.topology.bonds.push((0, 0, 1))),
        Box::new(|i| i.topology.bonds.push((0, 9, 1))),
        Box::new(|i| i.topology.bonds.push((0, 2, 4))),
        Box::new(|i| i.reference_atom_coords.clear()),
        Box::new(|i| i.reference_atom_coords[0].x = f64::NAN),
    ];
    for (n, e) in edits.iter().enumerate() {
        let mut inp = input("c");
        e(&mut inp);
        assert!(
            build_decoys(&inp, &[], &rmsd_cfg(&[(0.0, 1.0)], 1)).is_err(),
            "edit {n}"
        );
    }
}

// ------------------------------------------------- 9. leakage / duplicates

fn coordinate_collisions_across_complexes_are_detected() {
    let bins = [(0.0, 1.0)];
    let a = build_decoys(
        &input("A"),
        &[cand(1, 0.25, -1.0), cand(2, 0.5, -2.0)],
        &rmsd_cfg(&bins, 5),
    )
    .unwrap();
    let b = build_decoys(&input("B"), &[cand(1, 0.75, -1.0)], &rmsd_cfg(&bins, 5)).unwrap();
    let mut all: Vec<_> = a
        .decoys
        .iter()
        .chain(&b.decoys)
        .map(|d| d.record.clone())
        .collect();
    assert!(find_coordinate_collisions(&all).is_empty());
    // Same coordinates under another complex id is a leak.
    let c = build_decoys(&input("C"), &[cand(9, 0.25, -1.0)], &rmsd_cfg(&bins, 5)).unwrap();
    all.push(c.decoys[0].record.clone());
    let col = find_coordinate_collisions(&all);
    assert_eq!(col.len(), 1);
    assert_eq!(col[0].1, vec!["A".to_string(), "C".to_string()]);
}

fn identical_coordinates_within_a_build_keep_the_lowest_id() {
    let cands = [cand(7, 0.5, -1.0), cand(3, 0.5, -2.0), cand(5, 0.25, -3.0)];
    let b = build_decoys(&input("c"), &cands, &rmsd_cfg(&[(0.0, 1.0)], 5)).unwrap();
    assert_eq!(b.duplicate_coordinates_dropped, 1);
    let mut got = ids(&b);
    got.sort();
    assert_eq!(got, vec![3, 5]);
}

// ---------------------------------------------------------- write rules

fn write_refuses_existing_manifest_unless_overwrite_and_invalidates_first() {
    let (inp, b) = sample_build();
    let t = TempDir::new();
    write_dataset(&t.0, &inp, &b, false).unwrap();
    let first = std::fs::read_to_string(t.0.join(MANIFEST_FILE)).unwrap();
    assert!(matches!(
        write_dataset(&t.0, &inp, &b, false),
        Err(DatasetError::AlreadyExists)
    ));
    assert_eq!(
        std::fs::read_to_string(t.0.join(MANIFEST_FILE)).unwrap(),
        first,
        "refusal changes nothing"
    );

    let fewer = fd_optim::decoy_dataset::DecoyBuild {
        decoys: b.decoys[..2].to_vec(),
        ..b.clone()
    };
    let m = write_dataset(&t.0, &inp, &fewer, true).unwrap();
    assert_eq!(m.record_count, 2);
    let second = std::fs::read_to_string(t.0.join(MANIFEST_FILE)).unwrap();
    assert_ne!(first, second);
    assert_eq!(
        std::fs::read_to_string(t.0.join(JSONL_FILE))
            .unwrap()
            .lines()
            .count(),
        2
    );
    for f in &m.files {
        assert_eq!(
            f.sha256,
            sha256_hex(&std::fs::read(t.0.join(&f.name)).unwrap())
        );
    }
}

fn write_rejects_decoys_that_do_not_match_their_hash_or_input() {
    let (inp, b) = sample_build();
    let t = TempDir::new();
    let mut tampered = b.clone();
    tampered.decoys[0].atom_coords[0].x += 0.5;
    assert!(write_dataset(&t.0, &inp, &tampered, false).is_err());
    let mut other = b.clone();
    other.decoys[0].record.provenance.backend = "cuda".into();
    assert!(write_dataset(&t.0, &inp, &other, false).is_err());
    assert!(
        !t.0.join(MANIFEST_FILE).exists(),
        "no manifest for a refused write"
    );
}

fn concurrent_write_dataset_is_exclusive_and_consistent() {
    let (inp, b) = sample_build();
    let t = std::sync::Arc::new(TempDir::new());
    let handles: Vec<_> = (0..6)
        .map(|_| {
            let (t, inp, b) = (t.clone(), inp.clone(), b.clone());
            std::thread::spawn(move || write_dataset(&t.0, &inp, &b, false))
        })
        .collect();
    let mut successes = 0usize;
    let mut blocked = 0usize;
    for h in handles {
        match h.join().unwrap() {
            Ok(_) => successes += 1,
            Err(DatasetError::AlreadyExists | DatasetError::PublishLocked) => blocked += 1,
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    }
    assert_eq!(successes, 1);
    assert_eq!(blocked, 5);
    let mut entries: Vec<_> = std::fs::read_dir(&t.0)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    entries.sort();
    assert_eq!(entries, vec![JSONL_FILE, SDF_FILE, MANIFEST_FILE]);

    // Lock contention fails closed regardless of overwrite until explicitly cleared.
    let t_locked = TempDir::new();
    std::fs::create_dir_all(&t_locked.0).unwrap();
    std::fs::write(t_locked.0.join(PUBLISH_LOCK_FILE), b"99999999\n").unwrap();
    assert!(matches!(
        write_dataset(&t_locked.0, &inp, &b, false),
        Err(DatasetError::PublishLocked)
    ));
    assert!(matches!(
        write_dataset(&t_locked.0, &inp, &b, true),
        Err(DatasetError::PublishLocked)
    ));
    assert!(clear_publish_lock(&t_locked.0).unwrap());
    assert!(!clear_publish_lock(&t_locked.0).unwrap());
    let m = write_dataset(&t_locked.0, &inp, &b, false).unwrap();
    assert_eq!(m.record_count, b.decoys.len());
    assert!(!t_locked.0.join(PUBLISH_LOCK_FILE).exists());
}

fn empty_build_writes_valid_empty_files_and_shortfalls_in_manifest() {
    let inp = input("c");
    let b = build_decoys(&inp, &[], &rmsd_cfg(&[(0.0, 1.0), (1.0, 2.0)], 2)).unwrap();
    let t = TempDir::new();
    let m = write_dataset(&t.0, &inp, &b, false).unwrap();
    assert_eq!(m.record_count, 0);
    assert_eq!(std::fs::read(t.0.join(JSONL_FILE)).unwrap().len(), 0);
    let manifest = std::fs::read_to_string(t.0.join(MANIFEST_FILE)).unwrap();
    parse_json_with_arrays(&manifest);
    assert!(manifest.contains("\"requested\": 2, \"found\": 0"));
}

fn from_candidate_pose_carries_energies_and_coordinates() {
    let pose = CandidatePose {
        candidate_id: 11,
        chain_id: 2,
        proposal_index: 5,
        pose: fd_core::Pose::identity(0),
        energy: PoseEnergy {
            intermolecular: -7.0,
            intramolecular: 0.25,
            search_objective: -6.5,
            ..PoseEnergy::default()
        },
        heavy_coords: ref_coords(),
        atom_coords: shifted(0.5, 0.0),
        local_termination: LocalTermination::GradientConverged,
        local_truncated: false,
        local_evaluations: 3,
        local_iterations: 2,
        max_box_violation_angstrom: 0.0,
        feasible: true,
    };
    let c = DecoyCandidate::from(&pose);
    assert_eq!((c.candidate_id, c.chain_id, c.proposal_index), (11, 2, 5));
    assert_eq!(
        (c.intermolecular, c.intramolecular, c.search_objective),
        (-7.0, 0.25, -6.5)
    );
    assert_eq!(c.atom_coords, pose.atom_coords);
    let b = build_decoys(&input("c"), &[c], &rmsd_cfg(&[(0.0, 1.0)], 1)).unwrap();
    assert_eq!(b.decoys[0].record.rmsd_to_reference, 0.5);
}

#[test]
fn binning_boundaries_and_shortfalls() {
    rmsd_bins_assignment_boundary();
    candidates_outside_every_bin_are_counted_not_forced_in();
    invalid_bins_and_config_are_rejected();
    energy_bins_relative_to_best();
    shortfall_reported_not_padded();
    no_candidates_reports_every_bin_short();
}

#[test]
fn selection_diversity_symmetry_and_determinism() {
    min_pairwise_rmsd_enforced_within_bin();
    symmetric_ligand_uses_automorphism_rmsd();
    deterministic_same_seed_and_seed_changes_selection();
}

#[test]
fn jsonl_sdf_roundtrip_and_provenance() {
    jsonl_roundtrip_matches_sdf_and_manifest();
    provenance_complete_in_jsonl_sdf_and_manifest();
    kernel_digest_none_is_null_and_invalid_provenance_is_rejected();
    json_strings_are_escaped();
}

#[test]
fn input_validation_and_infeasible_handling() {
    infeasible_excluded_when_required_and_kept_otherwise();
    reference_atom_count_mismatch_and_bad_inputs_are_errors();
}

#[test]
fn coordinate_collision_detection() {
    coordinate_collisions_across_complexes_are_detected();
    identical_coordinates_within_a_build_keep_the_lowest_id();
}

#[test]
fn write_overwrite_and_hash_verification() {
    write_refuses_existing_manifest_unless_overwrite_and_invalidates_first();
    write_rejects_decoys_that_do_not_match_their_hash_or_input();
    concurrent_write_dataset_is_exclusive_and_consistent();
}

#[test]
fn empty_build_and_candidate_pose_conversion() {
    empty_build_writes_valid_empty_files_and_shortfalls_in_manifest();
    from_candidate_pose_carries_energies_and_coordinates();
}
