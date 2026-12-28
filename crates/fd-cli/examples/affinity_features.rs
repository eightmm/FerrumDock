//! Fixed-pose CPU benchmark features for one prepared complex.
//! cargo run -p fd-cli --locked --offline --example affinity_features -- receptor.fdmol ligand.fdmol
//! Vina and Vinardo use score-only reporting. G1 uses the uncorrected direct
//! Vina components and the sparse empirical-core-v1 terms for a dimensionless key.

#![forbid(unsafe_code)]

use fd_chem::descriptors::{build_receptor_chem_cache, build_static_chem_topology};
use fd_chem::{build_molecular_system_with_profile, load_prepared_molecule, PreparedMolecule};
use fd_core::{Pose, Vec3};
use fd_scoring::empirical::{
    EmpiricalEvalScratch, EmpiricalScoringProfile, HydrogenGeometryMode, PreparedEmpiricalEvaluator,
};
use fd_scoring::{
    profile_for, report_score, MolecularEvaluation, ReportedScore, ReportingMode, ScoringProfileId,
    SearchBox, TorsionAccounting, VinaPairScorer,
};
use std::io::{self, Write};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn native_system(
    receptor: &PreparedMolecule,
    ligand: &PreparedMolecule,
    profile: ScoringProfileId,
) -> Result<fd_scoring::MolecularSystem> {
    // A padded cube around the native ligand works in any receptor frame.
    let center = ligand
        .atoms
        .first()
        .ok_or("empty ligand")?
        .raw
        .position_angstrom;
    let radius = ligand
        .atoms
        .iter()
        .map(|atom| (atom.raw.position_angstrom - center).norm())
        .fold(0.0, f64::max);
    let side = 2.0 * (radius + 10.0);
    let bounds = SearchBox::new(center, Vec3::new(side, side, side))?;
    let system = build_molecular_system_with_profile(
        receptor,
        ligand,
        bounds,
        VinaPairScorer::for_profile(profile),
        profile,
    )?;
    Ok(system)
}

fn direct(
    receptor: &PreparedMolecule,
    ligand: &PreparedMolecule,
    profile: ScoringProfileId,
) -> Result<MolecularEvaluation> {
    let system = native_system(receptor, ligand, profile)?;
    let evaluation = system.evaluate_direct(&Pose::identity(ligand.active_torsion_count))?;
    if evaluation.breakdown.box_penalty != 0.0 {
        return Err("native pose incurred a box penalty".into());
    }
    Ok(evaluation)
}

fn score_only(
    evaluation: &MolecularEvaluation,
    ligand: &PreparedMolecule,
    profile: ScoringProfileId,
) -> Result<ReportedScore> {
    Ok(report_score(
        &evaluation.breakdown,
        ReportingMode::ScoreOnly,
        TorsionAccounting {
            vina_effective_torsions: ligand.vina_effective_torsions,
            active_torsion_count: ligand.active_torsion_count,
            reported_torsdof: ligand.reported_torsdof,
        },
        profile_for(profile).rotor_weight(),
    )?)
}

fn write_features(
    receptor: &PreparedMolecule,
    ligand: &PreparedMolecule,
    out: &mut impl Write,
) -> Result<()> {
    let vina = direct(receptor, ligand, ScoringProfileId::Vina)?;
    let vinardo = direct(receptor, ligand, ScoringProfileId::Vinardo)?;
    let v = score_only(&vina, ligand, ScoringProfileId::Vina)?;
    let d = score_only(&vinardo, ligand, ScoringProfileId::Vinardo)?;

    let profile = EmpiricalScoringProfile::core_v1();
    let mode = HydrogenGeometryMode::Explicit;
    let cache = build_receptor_chem_cache(receptor, mode, profile.params.cutoff)?;
    let topology = build_static_chem_topology(ligand, mode)?;
    let evaluator = PreparedEmpiricalEvaluator::new(&cache, &topology, profile, mode)?;
    let g1 = evaluator.evaluate_energy(
        &vina.atom_coords,
        Some(vina.breakdown),
        &mut EmpiricalEvalScratch::new(&topology),
    )?;
    let features = [
        ("vina_inter", v.intermolecular),
        ("vina_intra", v.intramolecular),
        ("vina_reported", v.reported_score),
        ("vina_effective_torsions", v.vina_effective_torsions),
        ("vinardo_inter", d.intermolecular),
        ("vinardo_intra", d.intramolecular),
        ("vinardo_reported", d.reported_score),
        ("g1_ionic_attract", g1.ionic_attract),
        ("g1_ionic_repulse", g1.ionic_repulse),
        ("g1_hydrophobic_sat", g1.hydrophobic_sat),
        ("g1_halogen_bond", g1.halogen_bond),
        ("g1_key", g1.empirical_total),
    ];
    if !g1.valid || features.iter().any(|(_, value)| !value.is_finite()) {
        return Err("invalid or non-finite fixed-pose features".into());
    }

    writeln!(out, "g1_profile = {}", evaluator.profile.profile_id)?;
    writeln!(out, "g1_unit = {}", evaluator.profile.score_unit.label())?;
    writeln!(
        out,
        "receptor_unsupported_flags = {:?}",
        cache.topology.provenance.unsupported_flags
    )?;
    writeln!(
        out,
        "ligand_unsupported_flags = {:?}",
        topology.provenance.unsupported_flags
    )?;
    writeln!(out, "degenerate_ring_count = {}", g1.degenerate_ring_count)?;
    for (name, value) in features {
        writeln!(out, "{name} = {value}")?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let (receptor, ligand, competition) = match args.as_slice() {
        [r, l] => (r, l, false),
        [r, l, flag] if flag == "--vina-competition" => (r, l, true),
        _ => {
            return Err(
                "usage: affinity_features RECEPTOR.fdmol LIGAND.fdmol [--vina-competition]".into(),
            )
        }
    };
    let receptor = load_prepared_molecule(Path::new(receptor))?;
    let ligand = load_prepared_molecule(Path::new(ligand))?;
    if competition {
        let profile = ScoringProfileId::Vina;
        let system = native_system(&receptor, &ligand, profile)?;
        let mut e = system.evaluate_direct(&Pose::identity(ligand.active_torsion_count))?;
        if e.breakdown.box_penalty != 0. {
            return Err("native box penalty".into());
        }
        let base = score_only(&e, &ligand, profile)?;
        let decomposition = fd_scoring::oracle::compare_system_decomposition(
            &system,
            &Pose::identity(ligand.active_torsion_count),
        )?;
        let c = fd_scoring::hbond_competition::evaluate(&system, &e.atom_coords)?;
        e.breakdown.intermolecular += c.correction;
        e.breakdown.search_objective += c.correction;
        let adjusted = score_only(&e, &ligand, profile)?;
        println!(
            "{} {} {} {} {} {} {}",
            base.reported_score,
            adjusted.reported_score,
            base.conformational_divisor,
            c.contacts,
            c.pair_sum,
            c.excess,
            c.correction
        );
        for (name, terms, total, oracle) in [
            (
                "inter",
                decomposition.inter_raw_terms,
                base.intermolecular,
                decomposition.inter_oracle_total,
            ),
            (
                "intra",
                decomposition.intra_raw_terms,
                base.intramolecular,
                decomposition.intra_oracle_total,
            ),
        ] {
            println!(
                "{name} {total} {oracle} {} {} {} {} {}",
                terms.gauss1, terms.gauss2, terms.repulsion, terms.hydrophobic, terms.hydrogen_bond
            );
        }
        println!("rotors {}", ligand.vina_effective_torsions);
        return Ok(());
    }
    write_features(&receptor, &ligand, &mut io::stdout().lock())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn fixture(name: &str) -> Result<(PreparedMolecule, PreparedMolecule)> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/pdb_complexes")
            .join(name);
        Ok((
            load_prepared_molecule(&dir.join("receptor.fdmol"))?,
            load_prepared_molecule(&dir.join("ligand.fdmol"))?,
        ))
    }

    #[test]
    fn competition_cartesian_derivative_and_metal_exclusion() -> Result<()> {
        use fd_scoring::{hbond_competition::evaluate, XsSiteTemplate as Site};
        let (r, l) = fixture("3ptb")?;
        let mut s = native_system(&r, &l, ScoringProfileId::Vina)?;
        s.intra_pairs.clear();
        s.ligand_sites = vec![Site::from_type_id(0, 8)?, Site::from_type_id(1, 8)?];
        s.receptor_sites = vec![
            (Vec3::ZERO, Site::from_type_id(0, 3)?),
            (Vec3::new(3.1, 3.2, 0.), Site::from_type_id(1, 3)?),
        ];
        let mut coords = s.kinematics.reference_coords().to_vec();
        coords[0] = Vec3::new(3.1, 0., 0.);
        coords[1] = Vec3::new(-3., 0., 0.);
        let value = evaluate(&s, &coords)?;
        assert_eq!(value.contacts, 3);
        assert!(value.correction > 0.);
        for i in 0..2 {
            for axis in [
                Vec3::new(1., 0., 0.),
                Vec3::new(0., 1., 0.),
                Vec3::new(0., 0., 1.),
            ] {
                let mut shifted = coords.clone();
                let h = 1e-6;
                shifted[i] = coords[i] + axis * h;
                let plus = evaluate(&s, &shifted)?.correction;
                shifted[i] = coords[i] - axis * h;
                let minus = evaluate(&s, &shifted)?.correction;
                assert!(((plus - minus) / (2. * h) - value.gradient[i].dot(axis)).abs() < 1e-8);
            }
        }
        s.receptor_sites[0].1 = Site::from_type_id(0, 18)?;
        coords[0] = Vec3::new(2.5, 0., 0.);
        coords[1] = Vec3::new(-2.5, 0., 0.);
        let metal = evaluate(&s, &coords)?;
        assert_eq!(metal.contacts, 1);
        assert_eq!(metal.correction, 0.);
        Ok(())
    }

    #[test]
    fn identity_preserves_all_native_coordinates_and_score_only_cancels_intra() -> Result<()> {
        for name in ["3ptb", "10gs"] {
            let (receptor, ligand) = fixture(name)?;
            for profile in [ScoringProfileId::Vina, ScoringProfileId::Vinardo] {
                let evaluation = direct(&receptor, &ligand, profile)?;
                assert_eq!(evaluation.atom_coords.len(), ligand.atoms.len());
                for (coord, atom) in evaluation.atom_coords.iter().zip(&ligand.atoms) {
                    assert!((*coord - atom.raw.position_angstrom).norm() < 1e-12);
                }
                let score = score_only(&evaluation, &ligand, profile)?;
                assert_ne!(score.intramolecular, 0.0);
                assert_eq!(score.intramolecular_reference, score.intramolecular);
                assert_eq!(
                    score.vina_effective_torsions,
                    ligand.vina_effective_torsions
                );
                assert!(
                    (score.reported_score * score.conformational_divisor - score.intermolecular)
                        .abs()
                        < 1e-12
                );
            }
        }
        Ok(())
    }

    #[test]
    fn exports_finite_named_features_and_fixed_core_keys() -> Result<()> {
        for (name, n_eff, key) in [
            ("3ptb", 1.0, -6.667092898774124),
            ("10gs", 14.5, -15.38387425484761),
        ] {
            let (receptor, ligand) = fixture(name)?;
            let mut out = Vec::new();
            write_features(&receptor, &ligand, &mut out)?;
            let text = String::from_utf8(out)?;
            let fields: BTreeMap<_, _> = text
                .lines()
                .map(|line| line.split_once(" = ").unwrap())
                .collect();
            assert_eq!(fields.len(), text.lines().count());
            assert_eq!(fields["g1_profile"], "empirical-core-v1");
            assert_eq!(fields["g1_unit"], "empirical-units");
            assert_eq!(
                fields["receptor_unsupported_flags"].contains("MetalAtom"),
                name == "3ptb"
            );
            assert!(fields["ligand_unsupported_flags"].contains("MissingFormalCharge"));
            for feature in [
                "vina_inter",
                "vina_intra",
                "vina_reported",
                "vina_effective_torsions",
                "vinardo_inter",
                "vinardo_intra",
                "vinardo_reported",
                "g1_ionic_attract",
                "g1_ionic_repulse",
                "g1_hydrophobic_sat",
                "g1_halogen_bond",
                "g1_key",
            ] {
                assert!(fields[feature].parse::<f64>()?.is_finite());
            }
            assert_eq!(fields["vina_effective_torsions"].parse::<f64>()?, n_eff);
            assert!((fields["g1_key"].parse::<f64>()? - key).abs() < 1e-10);
        }
        Ok(())
    }
}
