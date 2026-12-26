//! Q29 offline rigid stencil. Run with receptor.fdmol ligand.fdmol.
//! Stdin starts with all heavy ligand serials, then one line of xyz triples
//! per pose in that serial order. Output is one headerless row per pose:
//! inter, mean_delta, max_delta, fraction_delta_le_0.5, mean_translation_curvature,
//! mean_rotation_curvature, then the six axial curvatures Tx Ty Tz Rx Ry Rz.
//! Energies are kcal/mol. Curvatures are centered second differences per Å²
//! or rad², including any crossings of the Vina cutoff or term kinks.

use fd_chem::{load_prepared_molecule, Element, MoleculeRole, PreparedMolecule, XsAtomType};
use fd_core::{UnitQuaternion, Vec3};
use fd_scoring::{grid_binning::ReceptorCellList, AtomSite, VinaPairScorer};
use std::error::Error;
use std::io::{self, BufRead, Write};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const TRANSLATION: f64 = 0.25;
const ROTATION: f64 = 5.0_f64.to_radians();
const AXES: [Vec3; 3] = [
    Vec3::new(1., 0., 0.),
    Vec3::new(0., 1., 0.),
    Vec3::new(0., 0., 1.),
];

struct DirectInter {
    receptor: Vec<AtomSite>,
    cells: ReceptorCellList,
    ligand: Vec<XsAtomType>,
    scorer: VinaPairScorer,
    neighbors: Vec<u32>,
}

impl DirectInter {
    fn new(rec: &PreparedMolecule, lig: &PreparedMolecule) -> Result<Self> {
        if rec.provenance.role != MoleculeRole::Receptor
            || lig.provenance.role != MoleculeRole::Ligand
        {
            return Err("expected a receptor followed by a ligand".into());
        }
        // Keep the validated prepared graphs intact. Only their heavy XS sites
        // enter the scorer, in prepared order on both sides.
        let receptor = rec
            .to_scoring_sites()
            .into_iter()
            .map(|(i, xs)| xs.to_explicit_site(rec.atoms[i].raw.position_angstrom))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let ligand: Vec<_> = lig
            .to_scoring_sites()
            .into_iter()
            .map(|(_, xs)| xs)
            .collect();
        if receptor.is_empty() || ligand.is_empty() {
            return Err("both molecules need heavy XS sites".into());
        }
        let positions: Vec<_> = receptor.iter().map(|site| site.position).collect();
        // Include roundoff at the boundary of the squared-distance filter.
        // The pair reference applies the actual hard cutoff using hypot.
        let cutoff = VinaPairScorer::CUTOFF_ANGSTROM * (1.0 + 1e-12);
        let cells = ReceptorCellList::new(&positions, cutoff)?;
        Ok(Self {
            receptor,
            cells,
            ligand,
            scorer: VinaPairScorer::vina(),
            neighbors: Vec::new(),
        })
    }

    fn energy(&mut self, coords: &[Vec3]) -> Result<f64> {
        if coords.len() != self.ligand.len() {
            return Err("heavy atom mismatch".into());
        }
        let mut inter = 0.0;
        for (&xs, &position) in self.ligand.iter().zip(coords) {
            let site = xs.to_explicit_site(position)?;
            self.cells.neighbors_into(position, &mut self.neighbors)?;
            let mut atom_energy = 0.0;
            for &i in &self.neighbors {
                atom_energy += self
                    .scorer
                    .evaluate(&site, &self.receptor[i as usize])?
                    .energy;
            }
            inter += atom_energy;
        }
        Ok(inter)
    }
}

fn heavy_order(lig: &PreparedMolecule, header: &str) -> Result<Vec<usize>> {
    // Map original atom indices to compact heavy slots, never allocating a
    // coordinate slot for a hydrogen.
    let mut slots = vec![None; lig.atoms.len()];
    let mut count = 0;
    for (i, atom) in lig.atoms.iter().enumerate() {
        if atom.element != Element::H {
            slots[i] = Some(count);
            count += 1;
        }
    }
    let mut order = Vec::new();
    for token in header.split_whitespace() {
        let index = *lig
            .serial_to_index
            .get(&token.parse::<u32>()?)
            .ok_or("unknown serial")?;
        order.push(slots[index].take().ok_or("not a unique heavy serial")?);
    }
    if order.is_empty() || order.len() != count {
        return Err("heavy atom mismatch".into());
    }
    Ok(order)
}

fn parse_pose(line: &str, order: &[usize]) -> Result<Vec<Vec3>> {
    let mut values = line.split_whitespace();
    let mut coords = vec![Vec3::ZERO; order.len()];
    for &slot in order {
        let mut next = || -> Result<f64> { Ok(values.next().ok_or("short pose")?.parse()?) };
        let position = Vec3::new(next()?, next()?, next()?);
        if !position.is_finite() {
            return Err("nonfinite coordinates".into());
        }
        coords[slot] = position;
    }
    if values.next().is_some() {
        return Err("long pose".into());
    }
    Ok(coords)
}

fn stencil(coords: &[Vec3], mut energy: impl FnMut(&[Vec3]) -> Result<f64>) -> Result<[f64; 12]> {
    let baseline = energy(coords)?;
    let center = coords.iter().fold(Vec3::ZERO, |sum, &p| sum + p) * (1.0 / coords.len() as f64);
    let mut moved = coords.to_vec();
    let mut curvature = [0.0; 6];
    let mut sum = 0.0;
    let mut max = f64::NEG_INFINITY;
    let mut within = 0;
    for (i, value) in curvature.iter_mut().enumerate() {
        let axis = AXES[i % 3];
        let step = if i < 3 { TRANSLATION } else { ROTATION };
        let mut pair_sum = 0.0;
        for sign in [-1.0, 1.0] {
            let delta = axis * (sign * step);
            if i < 3 {
                for (out, &p) in moved.iter_mut().zip(coords) {
                    *out = p + delta;
                }
            } else {
                let rotation = UnitQuaternion::from_rotation_vector(delta)?;
                for (out, &p) in moved.iter_mut().zip(coords) {
                    *out = center + rotation.rotate_vec(p - center);
                }
            }
            let rise = energy(&moved)? - baseline;
            pair_sum += rise;
            sum += rise;
            max = max.max(rise);
            within += usize::from(rise <= 0.5);
        }
        *value = pair_sum / (step * step);
    }
    let mut row = [0.0; 12];
    row[0] = baseline;
    row[1] = sum / 12.0;
    row[2] = max;
    row[3] = within as f64 / 12.0;
    row[4] = curvature[..3].iter().sum::<f64>() / 3.0;
    row[5] = curvature[3..].iter().sum::<f64>() / 3.0;
    row[6..].copy_from_slice(&curvature);
    if !row.iter().all(|x| x.is_finite()) {
        return Err("nonfinite stencil result".into());
    }
    Ok(row)
}

fn run(
    rec: &PreparedMolecule,
    lig: &PreparedMolecule,
    input: impl BufRead,
    mut output: impl Write,
) -> Result<()> {
    let mut direct = DirectInter::new(rec, lig)?;
    let mut lines = input.lines();
    let order = heavy_order(lig, &lines.next().ok_or("missing serials")??)?;
    for line in lines {
        let coords = parse_pose(&line?, &order)?;
        let row = stencil(&coords, |points| direct.energy(points))?;
        write!(output, "{}", row[0])?;
        for value in &row[1..] {
            write!(output, " {value}")?;
        }
        writeln!(output)?;
    }
    output.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().collect();
    if args.len() != 3 {
        return Err("usage: basin29 receptor.fdmol ligand.fdmol".into());
    }
    let rec = load_prepared_molecule(Path::new(&args[1]))?;
    let lig = load_prepared_molecule(Path::new(&args[2]))?;
    run(&rec, &lig, io::stdin().lock(), io::stdout().lock())
}

#[cfg(test)]
mod tests {
    use super::*;
    use fd_chem::build_molecular_system;
    use fd_core::Pose;
    use fd_scoring::SearchBox;

    fn fixtures() -> (PreparedMolecule, PreparedMolecule) {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        (
            load_prepared_molecule(&root.join("mini_receptor.fdmol")).unwrap(),
            load_prepared_molecule(&root.join("rigid_ligand.fdmol")).unwrap(),
        )
    }

    const HEADER: &str = "10 12 15 18 24 27 29";
    const POSE: &str = "0 0 4 1.5 0 4 2.11 1.06 4 2.17 -1.17 4 3.85 -1.22 4 4.42 0.5 4 6.19 0.54 4";

    #[test]
    fn rigid_geometry_and_signed_second_differences() {
        let center = Vec3::new(10., -3., 7.);
        let offset = Vec3::new(1., 2., 3.);
        let coords = [center + offset, center - offset];
        let mut samples = Vec::new();
        let row = stencil(&coords, |points| {
            samples.push(points.to_vec());
            Ok(samples.len() as f64 - 4.5)
        })
        .unwrap();
        assert_eq!(samples.len(), 13);
        assert_eq!(samples[0], coords);
        for (i, points) in samples[1..].iter().enumerate() {
            let axis = AXES[(i / 2) % 3];
            let sign = if i % 2 == 0 { -1. } else { 1. };
            for (&actual, &original) in points.iter().zip(&coords) {
                let expected = if i < 6 {
                    original + axis * (sign * 0.25)
                } else {
                    let v = original - center;
                    let (sin, cos) = (sign * 5.0_f64.to_radians()).sin_cos();
                    center + v * cos + axis.cross(v) * sin + axis * (axis.dot(v) * (1. - cos))
                };
                assert!((actual - expected).norm() < 1e-12);
            }
        }
        assert_eq!(&row[..4], &[-3.5, 6.5, 12., 0.]);
        for (i, &value) in row[6..].iter().enumerate() {
            let step = if i < 3 { 0.25 } else { 5.0_f64.to_radians() };
            assert_eq!(value, (4 * i + 3) as f64 / step.powi(2));
        }
        assert_eq!(row[4], row[6..9].iter().sum::<f64>() / 3.);
        assert_eq!(row[5], row[9..].iter().sum::<f64>() / 3.);
    }

    #[test]
    fn width_includes_downhill_and_threshold() {
        let mut calls = 0;
        let row = stencil(&[Vec3::ZERO], |_| {
            calls += 1;
            Ok(match calls {
                1 => 0.,
                2 => -2.,
                3 => 0.5,
                _ => 0.51,
            })
        })
        .unwrap();
        assert_eq!(row[3], 2. / 12.);
        assert_eq!(row[6], -1.5 / 0.25_f64.powi(2));
        let downhill = stencil(&[Vec3::ZERO], |p| Ok(-p[0].norm_sq())).unwrap();
        assert_eq!(downhill[3], 1.);
        assert_eq!(&downhill[6..], &[-2., -2., -2., 0., 0., 0.]);
    }

    #[test]
    fn baseline_matches_direct_and_hydrogen_positions_are_irrelevant() {
        let (mut rec, mut lig) = fixtures();
        let system = build_molecular_system(
            &rec,
            &lig,
            SearchBox::new(Vec3::ZERO, Vec3::new(40., 40., 40.)).unwrap(),
            VinaPairScorer::vina(),
        )
        .unwrap();
        let mut pose = Pose::identity(0);
        pose.translation = Vec3::new(0., 0., 4.);
        let reference = system
            .evaluate_direct(&pose)
            .unwrap()
            .breakdown
            .intermolecular;
        let input = format!("{HEADER}\n{POSE}\n{POSE}\n");
        let mut original = Vec::new();
        run(&rec, &lig, input.as_bytes(), &mut original).unwrap();
        let lines: Vec<_> = std::str::from_utf8(&original).unwrap().lines().collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0], lines[1]);
        let row: Vec<f64> = lines[0]
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        assert_eq!(row.len(), 12);
        assert!((row[0] - reference).abs() < 1e-12);

        for atom in rec.atoms.iter_mut().chain(&mut lig.atoms) {
            if atom.element == Element::H {
                assert!(atom.xs_type.is_none());
                atom.raw.position_angstrom = Vec3::ZERO;
            }
        }
        let reversed = "29 27 24 18 15 12 10\n6.19 0.54 4 4.42 0.5 4 3.85 -1.22 4 2.17 -1.17 4 2.11 1.06 4 1.5 0 4 0 0 4\n";
        let mut reordered = Vec::new();
        run(&rec, &lig, reversed.as_bytes(), &mut reordered).unwrap();
        assert_eq!(reordered, format!("{}\n", lines[0]).as_bytes());
    }

    #[test]
    fn rejects_invalid_identity_and_coordinates() {
        let (rec, lig) = fixtures();
        assert!(DirectInter::new(&lig, &rec).is_err());
        for header in [
            "",
            "10 12 15 18 24 27",
            "10 12 15 18 24 27 10",
            "10 12 15 18 24 27 21",
            "10 12 15 18 24 27 999",
            "bad",
        ] {
            assert!(heavy_order(&lig, header).is_err());
        }
        for line in [
            "".to_owned(),
            "1 2 3".to_owned(),
            format!("{POSE} 1"),
            POSE.replace("2.11", "NaN"),
            POSE.replace("2.11", "inf"),
            POSE.replace("2.11", "bad"),
            POSE.replace("0 0 4", "0 0 0"),
        ] {
            let input = format!("{HEADER}\n{line}\n");
            let mut output = Vec::new();
            assert!(run(&rec, &lig, input.as_bytes(), &mut output).is_err());
            assert!(output.is_empty());
        }
    }
}
