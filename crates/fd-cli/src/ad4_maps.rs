//! Read an explicitly selected AutoGrid receptor prefix. Only channels
//! required by the prepared ligand (plus e and d) enter the potential.
use crate::CliError;
use fd_chem::{ad4::map_ligand_model, sha256_hex, MoleculeRole, PreparedMolecule};
use fd_core::{Pose, Vec3};
use fd_scoring::ad4::Ad4AtomType;
use fd_scoring::ad4_map::{Ad4GridMap, Ad4MapSet};
use fd_scoring::ad4_pose::{Ad4ImportedMapPoseEvaluator, Ad4Scratch};
use fd_scoring::SearchBox;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;

const MAX_FILE_BYTES: usize = 128 * 1024 * 1024;
const MAX_TOTAL_NODES: usize = 32 * 1024 * 1024;

pub(super) fn score(
    prefix: &str,
    ligand: &PreparedMolecule,
    center: Option<Vec3>,
    size: Option<Vec3>,
) -> Result<(), CliError> {
    if prefix.is_empty() || ligand.provenance.role != MoleculeRole::Ligand {
        return Err(CliError::usage(
            "provide an AutoGrid filename prefix and a prepared ligand",
        ));
    }
    let mut used_nodes = 0;
    let mut hashes = BTreeMap::new();
    let mut source = None;
    let mut read_map = |channel: &str| -> Result<Ad4GridMap, CliError> {
        let name = format!("{prefix}.{channel}.map");
        if !std::fs::metadata(&name)
            .map_err(|e| CliError::execution(format!("{name}: {e}")))?
            .is_file()
        {
            return Err(CliError::usage(format!("{name}: expected a regular file")));
        }
        let f = File::open(&name).map_err(|e| CliError::execution(format!("{name}: {e}")))?;
        if !f.metadata().map_err(CliError::execution)?.is_file() {
            return Err(CliError::usage(format!(
                "{name}: expected a regular AutoGrid map file"
            )));
        }
        let mut bytes = Vec::new();
        f.take(MAX_FILE_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(CliError::execution)?;
        if bytes.len() > MAX_FILE_BYTES {
            return Err(CliError::usage(format!(
                "{name}: exceeds AutoGrid file size limit"
            )));
        }
        let map =
            Ad4GridMap::parse_ascii(std::str::from_utf8(&bytes).map_err(CliError::execution)?)
                .map_err(|e| CliError::usage(format!("{name}: {e}")))?;
        let meta = map.metadata();
        match &source {
            Some(previous) if previous != meta => {
                return Err(CliError::usage(format!(
                    "{name}: AutoGrid source or lattice metadata differs across channels"
                )));
            }
            None => source = Some(meta.clone()),
            _ => (),
        }
        used_nodes += map
            .metadata()
            .nelements
            .iter()
            .map(|&n| n + 1)
            .product::<usize>();
        if used_nodes > MAX_TOTAL_NODES {
            return Err(CliError::usage("AutoGrid set exceeds total node limit"));
        }
        hashes.insert(channel.to_owned(), sha256_hex(&bytes));
        Ok(map)
    };
    let mut channels = BTreeMap::new();
    for atom in &ligand.atoms {
        let label = atom.raw.raw_ad_type.as_str();
        let kind: Ad4AtomType = label.parse().map_err(CliError::execution)?;
        channels.insert(format!("{kind:?}"), kind);
    }
    let mut affinity = Vec::new();
    for (label, kind) in channels {
        affinity.push((kind, read_map(&label)?));
    }
    let maps =
        Ad4MapSet::new(affinity, read_map("e")?, read_map("d")?).map_err(CliError::execution)?;
    let meta = maps.metadata();
    let macromolecule = meta.macromolecule.clone();
    let spacing = meta.spacing;
    let [nx, ny, nz] = meta.nelements;
    let search = SearchBox::new(
        center.unwrap_or(meta.center),
        size.unwrap_or(Vec3::new(nx as f64, ny as f64, nz as f64) * spacing),
    )
    .map_err(CliError::execution)?;
    let evaluator = Ad4ImportedMapPoseEvaluator::new(
        map_ligand_model(ligand, search).map_err(CliError::execution)?,
        maps,
    )
    .map_err(CliError::execution)?;
    let result = evaluator
        .evaluate(
            &Pose::identity(ligand.active_torsion_count),
            &mut Ad4Scratch::new(),
        )
        .map_err(CliError::execution)?;
    println!("scoring = ad4\nevaluation_mode = imported-autogrid4\nbackend = cpu\npose = identity\nenergy_unit = kcal/mol");
    println!("map_macromolecule = {macromolecule}\ngrid_spacing_angstrom = {spacing}\ngrid_nodes = {},{},{}",nx+1,ny+1,nz+1);
    for (channel, sha) in hashes {
        println!("map_sha256[{channel}] = {sha}");
    }
    println!("ligand_pdbqt_sha256 = {}", ligand.provenance.input_sha256);
    println!("intermolecular_ad4_kcal_mol = {:.12}", result.inter);
    println!("intramolecular_ad4_kcal_mol = {:.12}", result.intra);
    println!("box_penalty_kcal_mol = {:.12}", result.box_penalty);
    println!(
        "search_objective_kcal_mol = {:.12}",
        result.search_objective()
    );
    println!(
        "torsdof_used = {}\ntorsional_entropy_kcal_mol = {:.12}",
        result.torsion_count, result.torsional_penalty
    );
    println!(
        "ad4_inter_plus_tors_kcal_mol = {:.12}\nscore_direction = lower-is-better",
        result.inter_plus_torsion()
    );
    Ok(())
}
