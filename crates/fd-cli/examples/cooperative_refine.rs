//! CH42 CPU-only replay of selected hard poses from one prepared fixture.
//! stdin: world anchor xyz, quaternion wxyz, torsions (radians), one row per pose.
//! stdout: initial objective, observed joint calls including input replay, disposition,
//! final objective, initial and final retained coordinates in prepared order.
use fd_chem::{build_molecular_system_with_profile, load_prepared_molecule, Element};
use fd_cli::cpu_runtime::CpuDirectEvaluator;
use fd_core::{Pose, UnitQuaternion, Vec3};
use fd_optim::mc_search::{optimize_pose_local_counted, LocalOptConfig, PoseSearchEvaluator};
use fd_optim::rmsd::{validate_pose_geometry, GeometryCheckConfig};
use fd_scoring::{ScoringProfileId, SearchBox, VinaPairScorer};
use std::{
    fs,
    io::{self, BufRead},
    path::PathBuf,
};

type AnyResult<T> = Result<T, Box<dyn std::error::Error>>;
#[path = "common/fixture_json.rs"]
mod fixture_json;

fn parse(line: &str, n: usize) -> AnyResult<Pose> {
    let x = line
        .split_whitespace()
        .map(str::parse::<f64>)
        .collect::<Result<Vec<_>, _>>()?;
    if x.len() != 7 + n || !x.iter().all(|x| x.is_finite()) {
        return Err("invalid pose fields".into());
    }
    let p = Pose {
        translation: Vec3::new(x[0], x[1], x[2]),
        orientation: UnitQuaternion::from_unit_components(x[3..7].try_into()?)?,
        torsions: x[7..].to_vec(),
    };
    p.validate()?;
    Ok(p)
}

fn main() -> AnyResult<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() != 1 {
        return Err("usage: cooperative_refine FIXTURE < world-poses".into());
    }
    let dir = PathBuf::from(&args[0]);
    let rec = load_prepared_molecule(&dir.join("receptor.fdmol"))?;
    let lig = load_prepared_molecule(&dir.join("ligand.fdmol"))?;
    let text = fs::read_to_string(dir.join("box.json"))?;
    let bounds = SearchBox::new(
        fixture_json::json_vec3(&text, "center")?,
        fixture_json::json_vec3(&text, "size")?,
    )?;
    let profile = ScoringProfileId::Vina;
    let system = build_molecular_system_with_profile(
        &rec,
        &lig,
        bounds,
        VinaPairScorer::for_profile(profile),
        profile,
    )?;
    let heavy: Vec<_> = lig
        .atoms
        .iter()
        .enumerate()
        .filter_map(|(i, a)| (a.element != Element::H).then_some(i))
        .collect();
    let reference: Vec<_> = lig.atoms.iter().map(|a| a.raw.position_angstrom).collect();
    let bonds: Vec<_> = lig.bonds.iter().map(|b| (b.atom_a, b.atom_b)).collect();
    let check = GeometryCheckConfig {
        min_interatomic_distance: Some(0.5),
        bond_length_tolerance: 1e-4,
        box_feasibility_tolerance: 1e-3,
    };
    let valid = |p: &Pose, x: &[Vec3]| {
        validate_pose_geometry(
            Some(p),
            x,
            Some(&reference),
            &bonds,
            Some((bounds.center, bounds.size)),
            &check,
        )
        .is_ok_and(|g| g.valid)
    };
    let eval = CpuDirectEvaluator::new(&system, &heavy);
    let cfg = LocalOptConfig {
        max_iterations: 32,
        max_evaluations: 32,
        ..Default::default()
    };
    for line in io::stdin().lock().lines() {
        let pose = parse(&line?, eval.active_torsions())?;
        let before = eval.observed_evaluations.get();
        let start = eval.evaluate_pose(&pose)?;
        if !valid(&pose, &start.atom_coords) {
            return Err("input geometry mismatch".into());
        }
        let result = optimize_pose_local_counted(&eval, &pose, &cfg, 32);
        let calls = eval.observed_evaluations.get() - before;
        if result.is_indeterminate()
            || result.work.other_evaluations != 0
            || result.work.energy_only_evaluations != 0
            || calls != 1 + result.work.joint_evaluations
            || !(2..=33).contains(&calls)
        {
            return Err("invalid refinement work".into());
        }
        let initial = start.energy.search_objective;
        let (status, energy, coords) = match &result.result {
            Ok(r) if r.energy.search_objective < initial && valid(&r.pose, &r.atom_coords) => {
                ("improved", r.energy.search_objective, &r.atom_coords)
            }
            Ok(_) => ("kept", initial, &start.atom_coords),
            Err(_) => ("failed", initial, &start.atom_coords),
        };
        print!("{initial} {calls} {status} {energy}");
        for v in start.atom_coords.iter().chain(coords) {
            print!(" {} {} {}", v.x, v.y, v.z);
        }
        println!();
    }
    Ok(())
}

#[test]
fn world_pose_rejects_bad_dimensions_nonfinite_and_nonunit() {
    let line = "1 2 3 1 0 0 0 0.25";
    assert_eq!(parse(line, 1).unwrap().torsions, [0.25]);
    assert!(parse(line, 2).is_err());
    assert!(parse("1 2 3 2 0 0 0", 0).is_err());
    assert!(parse("NaN 2 3 1 0 0 0", 0).is_err());
}
