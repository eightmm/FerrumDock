//! Score fixed Cartesian candidates with the same prepared chemistry. No search or RMSD input.
#![forbid(unsafe_code)]
use fd_chem::descriptors::{build_receptor_chem_cache, build_static_chem_topology};
use fd_chem::{build_molecular_system_with_profile, load_prepared_molecule, PreparedMolecule};
use fd_core::Vec3;
use fd_scoring::empirical::{
    EmpiricalEvalScratch, EmpiricalScoringProfile, HydrogenGeometryMode, PreparedEmpiricalEvaluator,
};
use fd_scoring::{
    GridEvalScratch, PreparedDirectEvaluator, ScoringProfileId, SearchBox, VinaPairScorer,
};
use std::io::{self, BufRead, Write};
use std::path::Path;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn coordinates(line: &str, ligand: &PreparedMolecule) -> Result<Vec<Vec3>> {
    let mut fields = line.split_ascii_whitespace();
    let mut xyz = vec![None; ligand.atoms.len()];
    for _ in 0..xyz.len() {
        let serial = fields.next().ok_or("missing serial")?.parse::<u32>()?;
        let index = *ligand
            .serial_to_index
            .get(&serial)
            .ok_or("unknown serial")?;
        let mut component =
            || -> Result<f64> { Ok(fields.next().ok_or("short coordinate")?.parse()?) };
        let v = Vec3::new(component()?, component()?, component()?);
        if !v.is_finite() || xyz[index].replace(v).is_some() {
            return Err("nonfinite coordinate or duplicate serial".into());
        }
    }
    if fields.next().is_some() {
        return Err("extra coordinate fields".into());
    }
    xyz.into_iter()
        .collect::<Option<_>>()
        .ok_or_else(|| "missing coordinate".into())
}
fn run(
    receptor: &PreparedMolecule,
    ligand: &PreparedMolecule,
    input: impl BufRead,
    mut output: impl Write,
) -> Result<()> {
    // Cartesian screen candidates are in the target receptor frame, not
    // necessarily the frame of the original prepared ligand.
    if receptor.atoms.is_empty() {
        return Err("empty receptor".into());
    }
    let center = receptor
        .atoms
        .iter()
        .fold(Vec3::new(0., 0., 0.), |sum, atom| {
            sum + atom.raw.position_angstrom
        })
        * (1. / receptor.atoms.len() as f64);
    // The box must not contribute to the direct score. Reject outside candidates.
    let bounds = SearchBox::new(center, Vec3::new(256., 256., 256.))?;
    let build = |p| {
        build_molecular_system_with_profile(
            receptor,
            ligand,
            bounds,
            VinaPairScorer::for_profile(p),
            p,
        )
    };
    let v = build(ScoringProfileId::Vina)?;
    let d = build(ScoringProfileId::Vinardo)?;
    let vina = PreparedDirectEvaluator::new(&v)?;
    let vinardo = PreparedDirectEvaluator::new(&d)?;
    let profile = EmpiricalScoringProfile::core_v1();
    let mode = HydrogenGeometryMode::Explicit;
    let cache = build_receptor_chem_cache(receptor, mode, profile.params.cutoff)?;
    let topology = build_static_chem_topology(ligand, mode)?;
    let evaluator = PreparedEmpiricalEvaluator::new(&cache, &topology, profile, mode)?;
    let mut scratch = GridEvalScratch::new();
    let mut empirical = EmpiricalEvalScratch::new(&topology);
    for (id, line) in input.lines().enumerate() {
        let coords = coordinates(&line?, ligand)?;
        let a = vina
            .evaluate_cartesian_with_scratch(&coords, &mut scratch)?
            .breakdown;
        let b = vinardo
            .evaluate_cartesian_with_scratch(&coords, &mut scratch)?
            .breakdown;
        let g = evaluator.evaluate_energy(&coords, Some(a), &mut empirical)?;
        let scores = [
            a.intermolecular,
            a.intramolecular,
            b.intermolecular,
            b.intramolecular,
            g.empirical_total,
        ];
        if !g.valid
            || a.box_penalty != 0.
            || b.box_penalty != 0.
            || !scores.iter().all(|x| x.is_finite())
        {
            return Err("invalid fixed candidate".into());
        }
        write!(output, "{id}")?;
        for score in scores {
            write!(output, "\t{score}")?;
        }
        writeln!(output)?;
    }
    Ok(())
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [r, l] = args.as_slice() else {
        return Err("usage: pose_panel receptor.fdmol ligand.fdmol < coordinates".into());
    };
    run(
        &load_prepared_molecule(Path::new(r))?,
        &load_prepared_molecule(Path::new(l))?,
        io::stdin().lock(),
        io::stdout().lock(),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn serial_order_and_repeated_evaluation() -> Result<()> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes/3ptb");
        let r = load_prepared_molecule(&dir.join("receptor.fdmol"))?;
        let l = load_prepared_molecule(&dir.join("ligand.fdmol"))?;
        let row = |shift: f64| {
            l.atoms
                .iter()
                .rev()
                .map(|a| {
                    let p = a.raw.position_angstrom;
                    format!("{} {} {} {}", a.raw.serial, p.x + shift, p.y, p.z)
                })
                .collect::<Vec<_>>()
                .join(" ")
        };
        let s = row(0.);
        let input = format!("{s}\n{}\n{s}\n", row(3.));
        let mut out = Vec::new();
        run(&r, &l, input.as_bytes(), &mut out)?;
        let text = String::from_utf8(out)?;
        let lines: Vec<_> = text
            .lines()
            .map(|s| s.split_once('\t').unwrap().1)
            .collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0], lines[2]);
        assert_ne!(lines[0], lines[1]);
        // Prepared coordinates may come from a distant source receptor.
        // Only the supplied Cartesian poses belong to the scoring frame.
        let mut remote = l.clone();
        for atom in &mut remote.atoms {
            atom.raw.position_angstrom.x += 400.;
        }
        let mut replay = Vec::new();
        run(&r, &remote, input.as_bytes(), &mut replay)?;
        assert_eq!(text.as_bytes(), replay);
        let xyz = coordinates(&s, &l)?;
        assert_eq!(xyz, l.to_kinematics()?.reference_coords());
        for bad in [
            format!("{s} 0"),
            format!("0 1 2 3 {s}"),
            format!(
                "{} {s}",
                s.split_whitespace().take(4).collect::<Vec<_>>().join(" ")
            ),
            format!("{} NaN 2 3", l.atoms[0].raw.serial),
        ] {
            assert!(coordinates(&bad, &l).is_err());
        }
        Ok(())
    }
}
