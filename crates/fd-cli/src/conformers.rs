//! Native deterministic torsion sampling from one authoritative prepared ligand.
use crate::dock::PreparedDock;
use crate::{CliError, Options};
use fd_chem::ensemble::{
    check_ligand_conformer, load_ligand_ensemble, EnsembleMember, MAX_ENSEMBLE_MEMBERS,
    MAX_ENSEMBLE_SNAPSHOT_BYTES,
};
use fd_chem::sha256_hex;
use fd_cli::cpu_runtime::heavy_atom_indices;
use fd_core::{Pose, Vec3};
use fd_optim::mc_search::Pcg64;
use fd_optim::rmsd::{validate_pose_geometry, GeometryCheckConfig, RmsdMetric};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

mod alignment;

pub(super) const HELP: &str =
    "ferrumdock conformers --ligand-ensemble PATH --out-dir DIR [--count N] [--seed N]\n\
     Sample isolated torsions from a single validated fdensemble-v1 ligand member.\n\
     Writes ligand.fdensemble for ensemble docking. The input geometry counts as member one.\n\
     Defaults: 8 requested members, seed 1. A rigid ligand produces one member.\n";

const MIN_RMSD_ANGSTROM: f64 = 0.5;
const ATTEMPTS_PER_MEMBER: usize = 8;

fn cli_error((code, message): (u8, String)) -> CliError {
    CliError { code, message }
}

// Manifest key spelling is already validated. Update only the two fields that
// depend on where the output was written and which coordinates it contains.
fn member_manifest(reference: &str, file_name: &str, pdbqt: &[u8]) -> String {
    let mut out = String::new();
    for line in reference.lines() {
        match line.split_ascii_whitespace().next() {
            Some("pdbqt" | "input_sha256") => (),
            _ => {
                writeln!(out, "{line}").unwrap();
            }
        }
    }
    writeln!(out, "pdbqt {file_name}\ninput_sha256 {}", sha256_hex(pdbqt)).unwrap();
    out
}

fn write_coordinates(template: &str, coords: &[Vec3]) -> Result<(Vec<u8>, Vec<Vec3>), CliError> {
    let mut bytes = String::with_capacity(template.len());
    let mut rounded = Vec::with_capacity(coords.len());
    for line in template.lines() {
        if line.starts_with("ATOM") || line.starts_with("HETATM") {
            let index = rounded.len();
            let position = coords
                .get(index)
                .ok_or_else(|| CliError::execution("extra template atom"))?;
            let new_line = crate::writer::format_pdbqt_atom_line(line, *position, index)
                .map_err(CliError::execution)?;
            let atom = fd_chem::parse_atom_record(&new_line).map_err(CliError::execution)?;
            rounded.push(atom.position_angstrom);
            writeln!(bytes, "{new_line}").unwrap();
        } else {
            writeln!(bytes, "{line}").unwrap();
        }
    }
    if rounded.len() != coords.len() {
        return Err(CliError::execution(
            "atom count differs from coordinate template",
        ));
    }
    Ok((bytes.into_bytes(), rounded))
}

// Only a freshly created directory is used. The manifest is the final commit
// marker. Remove individual owned files on failure, preserving unrelated files.
struct Output {
    dir: PathBuf,
    files: Vec<PathBuf>,
    committed: bool,
}

impl Output {
    fn new(path: &Path) -> Result<Self, CliError> {
        fs::create_dir(path)
            .map_err(|e| CliError::execution(format!("{}: {e}", path.display())))?;
        Ok(Self {
            dir: path.to_owned(),
            files: Vec::new(),
            committed: false,
        })
    }
    fn add(&mut self, name: &str, bytes: &[u8]) -> Result<(), CliError> {
        crate::ensemble_output::write_artifact(&self.dir, name, bytes, None).map_err(cli_error)?;
        self.files.push(self.dir.join(name));
        Ok(())
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        if !self.committed {
            for path in self.files.iter().rev() {
                let _ = fs::remove_file(path);
            }
            let _ = fs::remove_dir(&self.dir);
        }
    }
}

fn append_member(
    out: &mut Output,
    manifest: &mut String,
    reference: &EnsembleMember,
    id: &str,
    generator: &str,
    bytes: &[u8],
) -> Result<(), CliError> {
    let pdbqt_name = format!("{id}.pdbqt");
    let fdmol_name = format!("{id}.fdmol");
    let original = std::str::from_utf8(&reference.manifest_bytes).map_err(CliError::execution)?;
    let fdmol = member_manifest(original, &pdbqt_name, bytes);
    out.add(&pdbqt_name, bytes)?;
    out.add(&fdmol_name, fdmol.as_bytes())?;
    writeln!(manifest, "member {id} {fdmol_name} {generator}").unwrap();
    for (atom, &i) in &reference.canonical_to_index {
        writeln!(
            manifest,
            "atom {id} {atom} {}",
            reference.molecule.atoms[i].raw.serial
        )
        .unwrap();
    }
    Ok(())
}

pub(super) fn run(args: &[String]) -> Result<(), CliError> {
    let opts = Options::parse(
        args,
        &["--ligand-ensemble", "--out-dir", "--seed", "--count"],
        &[],
    )?;
    let required = |name: &str| {
        opts.values
            .get(name)
            .map(Path::new)
            .ok_or_else(|| CliError::usage(format!("conformers requires {name}")))
    };
    let path = required("--ligand-ensemble")?;
    let out_dir = required("--out-dir")?;
    let seed = opts.unsigned("--seed", 1, false)?;
    let count = opts.unsigned("--count", 8, true)?;
    if count > MAX_ENSEMBLE_MEMBERS as u64 {
        return Err(CliError::usage(format!(
            "--count may not exceed {MAX_ENSEMBLE_MEMBERS}"
        )));
    }
    let count = count as usize;
    let ensemble = load_ligand_ensemble(path).map_err(CliError::execution)?;
    let [reference] = ensemble.members.as_slice() else {
        return Err(CliError::usage(
            "conformers requires exactly one reference ligand member",
        ));
    };
    let ligand = &reference.molecule;
    let kin = ligand.to_kinematics().map_err(CliError::execution)?;
    let heavy = heavy_atom_indices(ligand);
    let metric = PreparedDock::ensemble_rmsd_metric(ligand).map_err(cli_error)?;
    let RmsdMetric::SymmetryAware(group) = metric else {
        return Err(CliError::execution(
            "exact ligand automorphisms are required",
        ));
    };
    let bonds: Vec<_> = ligand.bonds.iter().map(|b| (b.atom_a, b.atom_b)).collect();
    let config = GeometryCheckConfig::default();
    let geometry_ok = |coords: &[Vec3]| -> Result<bool, CliError> {
        Ok(
            validate_pose_geometry(None, coords, None, &bonds, None, &config)
                .map_err(CliError::execution)?
                .valid,
        )
    };
    let original = kin.reference_coords();
    if !geometry_ok(original)? {
        return Err(CliError::usage(
            "reference ligand failed the nonbonded-distance check",
        ));
    }
    let heavy_coords = |coords: &[Vec3]| heavy.iter().map(|&i| coords[i]).collect::<Vec<_>>();
    let mut kept = vec![heavy_coords(original)];
    let budget = if kin.joints().is_empty() {
        0
    } else {
        (count - 1) * ATTEMPTS_PER_MEMBER
    };
    let c = ensemble.search_box.center;
    let s = ensemble.search_box.size;
    let mut manifest = format!("fdensemble-v1\nrole=ligand\nstate_id={}\nframe={}\nreference={}\ncenter={},{},{}\nsize={},{},{}\n",
        ensemble.state_id, ensemble.frame, reference.member_id, c.x,c.y,c.z,s.x,s.y,s.z);
    // These comments travel with the snapshots even when no non-reference
    // member survives. Candidate IDs encode the logical attempt, including skips.
    writeln!(manifest, "# torsion-uniform-v1 seed={seed} requested={count} attempt_limit={budget} aligned_rmsd_angstrom={MIN_RMSD_ANGSTROM}\n# source_ensemble_sha256={} source_reference={} source_manifest_sha256={}",
        ensemble.manifest_sha256, reference.member_id, reference.manifest_sha256).unwrap();
    let template = std::str::from_utf8(&reference.pdbqt_bytes).map_err(CliError::execution)?;
    let mut out = Output::new(out_dir)?;
    append_member(
        &mut out,
        &mut manifest,
        reference,
        &reference.member_id,
        &reference.generator,
        &reference.pdbqt_bytes,
    )?;
    let mut attempts = 0;
    let mut invalid = 0;
    let mut duplicates = 0;
    let mut pose = Pose::identity(kin.joints().len());
    let mut coords = original.to_vec();
    // Guard retained input bytes separately from the bounded coordinate arrays.
    let snapshot_bound = reference.manifest_bytes.len() + reference.pdbqt_bytes.len() + 128;
    for attempt in 1..=budget {
        if kept.len() == count {
            break;
        }
        attempts = attempt;
        let mut rng = Pcg64::from_splitmix(seed, attempt as u64);
        for angle in &mut pose.torsions {
            *angle = (rng.next_f64_unit() - 0.5) * std::f64::consts::TAU;
        }
        kin.apply_pose(&pose, &mut coords)
            .map_err(CliError::execution)?;
        let (bytes, rounded) = write_coordinates(template, &coords)?;
        if !geometry_ok(&rounded)? || check_ligand_conformer(reference, &rounded).is_err() {
            invalid += 1;
            continue;
        }
        let candidate = heavy_coords(&rounded);
        if kept.iter().any(|prior| {
            group
                .permutations
                .iter()
                .any(|p| alignment::proper_rmsd(prior, &candidate, p) < MIN_RMSD_ANGSTROM)
        }) {
            duplicates += 1;
            continue;
        }
        if (kept.len() + 1) * snapshot_bound + manifest.len() > MAX_ENSEMBLE_SNAPSHOT_BYTES {
            return Err(CliError::execution(
                "generated members exceed ensemble snapshot limit",
            ));
        }
        let prefix = if reference.member_id.starts_with("candidate-") {
            "sample"
        } else {
            "candidate"
        };
        let id = format!("{prefix}-{attempt:03}");
        append_member(
            &mut out,
            &mut manifest,
            reference,
            &id,
            &format!("torsion-uniform-v1-{seed}-{attempt}"),
            &bytes,
        )?;
        kept.push(candidate);
    }
    writeln!(manifest, "# attempts={attempts} rejected_geometry={invalid} rejected_duplicate={duplicates} retained={} shortfall={}",
        kept.len(), count - kept.len()).unwrap();
    out.add(".validation.fdensemble", manifest.as_bytes())?;
    load_ligand_ensemble(&out.dir.join(".validation.fdensemble")).map_err(CliError::execution)?;
    fs::hard_link(
        out.dir.join(".validation.fdensemble"),
        out.dir.join("ligand.fdensemble"),
    )
    .map_err(CliError::execution)?;
    out.files.push(out.dir.join("ligand.fdensemble"));
    fs::remove_file(out.dir.join(".validation.fdensemble")).map_err(CliError::execution)?;
    fs::File::open(&out.dir)
        .and_then(|f| f.sync_all())
        .map_err(CliError::execution)?;
    out.committed = true;
    println!(
        "{}: {} of {count} conformers, {attempts} sampled, {} shortfall",
        out_dir.join("ligand.fdensemble").display(),
        kept.len(),
        count - kept.len()
    );
    Ok(())
}
