//! Explicit CPU direct FerrumScore S0 CLI; does not use Vina reporting.
use crate::{load_molecule, CliError};
use fd_chem::ferrum::PreparedFerrum;
use fd_scoring::ferrum::PROFILE_ID;

pub(crate) fn score(receptor: &str, ligand: &str) -> Result<(), CliError> {
    let receptor = load_molecule(receptor)?;
    let ligand = load_molecule(ligand)?;
    let prepared = PreparedFerrum::new(&receptor, &ligand)
        .map_err(|e| CliError::usage(e.to_string()))?;
    let evaluated = prepared.evaluate().map_err(CliError::execution)?;
    let t = evaluated.terms;
    println!("FerrumScore S0 — experimental physical score, not binding affinity");
    println!("scoring = ferrum-s0");
    println!("profile_id = {PROFILE_ID}");
    println!("evaluation_mode = direct");
    println!("pose = identity");
    println!("energy_unit = kcal/mol");
    println!("score_direction = lower_is_better");
    println!("receptor_heavy_atoms = {}", prepared.receptor.len());
    println!("ligand_heavy_atoms = {}", prepared.ligand.len());
    println!("intramolecular_pairs = {}", prepared.intra_pairs.len());
    println!("inter_lj_repulsive = {:.12}", t.inter_lj_repulsive);
    println!("inter_lj_attractive = {:.12}", t.inter_lj_attractive);
    println!("inter_steric_barrier = {:.12}", t.inter_steric_barrier);
    println!("intra_lj_repulsive = {:.12}", t.intra_lj_repulsive);
    println!("intra_lj_attractive = {:.12}", t.intra_lj_attractive);
    println!("ferrum_physical_score = {:.12}", t.total());
    Ok(())
}
