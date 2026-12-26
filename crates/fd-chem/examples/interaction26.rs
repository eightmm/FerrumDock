//! Offline rank-only features. One prepared target per invocation. Each input
//! line is heavy coordinates in the serial order specified by the first line.
use fd_chem::descriptors::{build_receptor_chem_cache, build_static_chem_topology};
use fd_chem::load_prepared_molecule;
use fd_core::Vec3;
use fd_scoring::empirical::{metal26::metal_keys, ChemElement, HydrogenGeometryMode};
use std::io::{self, BufRead};
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().collect();
    if args.len() != 3 {
        return Err("usage: interaction26 receptor.fdmol ligand.fdmol".into());
    }
    let rec = load_prepared_molecule(Path::new(&args[1]))?;
    let lig = load_prepared_molecule(Path::new(&args[2]))?;
    let mode = HydrogenGeometryMode::Explicit;
    let cache = build_receptor_chem_cache(&rec, mode, 8.)?;
    let topology = build_static_chem_topology(&lig, mode)?;
    let mut lines = io::stdin().lock().lines();
    let mut indices = Vec::new();
    for token in lines.next().ok_or("missing serials")??.split_whitespace() {
        let i = *lig
            .serial_to_index
            .get(&token.parse::<u32>()?)
            .ok_or("unknown serial")?;
        if topology.atoms[i].element == ChemElement::H || indices.contains(&i) {
            return Err("not a unique heavy serial".into());
        }
        indices.push(i);
    }
    if indices.is_empty() || indices.len() != topology.heavy_atom_count {
        return Err("heavy atom mismatch".into());
    }
    let mut coords = vec![Vec3::ZERO; lig.atoms.len()];
    for line in lines {
        let line = line?;
        let mut values = line.split_whitespace();
        for &i in &indices {
            let mut next = || -> Result<f64, Box<dyn std::error::Error>> {
                Ok(values.next().ok_or("short pose")?.parse()?)
            };
            coords[i] = Vec3::new(next()?, next()?, next()?);
            if !coords[i].is_finite() {
                return Err("nonfinite coordinates".into());
            }
        }
        if values.next().is_some() {
            return Err("long pose".into());
        }
        let metal = metal_keys(&cache, &topology, &coords)?;
        for value in metal {
            print!("{value} ");
        }
        let [polar, anchor] =
            fd_scoring::empirical::polar26::polar_features(&cache, &topology, &coords)?;
        let coverage =
            fd_scoring::empirical::coverage26::coverage_factor(&cache, &topology, &coords)?;
        println!("{polar} {anchor} {coverage}");
    }
    Ok(())
}
