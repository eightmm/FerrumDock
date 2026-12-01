#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use fd_chem::{
    load_prepared_molecule, parse_atom_record, AdAtomType, BondSource, HydrogenPolicy,
    MoleculeRole, PrepareError, XsAtomType,
};
use fd_core::Vec3;
use fd_optim::{minimize, BfgsOptions};
use fd_scoring::{AtomSite, Quadratic, VinaPairScorer};

const HELP: &str = "FerrumDock 0.1.0 — numerical reference bootstrap

USAGE:
  ferrumdock status
  ferrumdock atom-types
  ferrumdock inspect-pdbqt PATH
  ferrumdock inspect-prepared PATH
  ferrumdock plan [--backend cpu|cuda] [--scoring vina]
                  [--optimizer bfgs|lbfgs|adadelta] [--seed N]
                  [--chains N] [--max-evaluations N]
  ferrumdock score-pair --distance ANGSTROM [--radius-a ANGSTROM]
                        [--radius-b ANGSTROM] [--hydrophobic] [--hbond]
  ferrumdock score-pair --distance ANGSTROM --xs-a TYPE --xs-b TYPE
  ferrumdock demo [--max-iterations N]
  ferrumdock dock ...

status      Show implemented capabilities; does not probe CUDA hardware.
atom-types  List raw AD labels and explicit Vina XS parameters separately.
inspect-pdbqt  Inspect atom records only; does not validate molecular topology.
inspect-prepared  Import a .fdmol manifest with its PDBQT: validate the declared
            graph, torsion tree and provenance, and report assigned Vina XS types.
plan        Validate and print a proposed docking configuration; never executes it.
score-pair  Evaluate five analytic Vina pair terms on two explicitly typed sites.
demo        Minimize a synthetic quadratic with CPU BFGS + Armijo.
dock        Reserved: exits with an error until real molecular docking is implemented.

This build cannot dock molecules or execute CUDA. SE(3)-torsion kinematics,
molecular scoring and grids are not implemented.
Prepared import requires externally declared chemistry; nothing is perceived.
inspect-pdbqt reads atom records only and does not infer connectivity or XS types.
Pair scoring and the synthetic demo do not establish Vina/GNINA compatibility.
See docs/cli-handoff.md for the next implementation task.
";

#[derive(Debug)]
struct CliError {
    message: String,
    code: u8,
}

impl CliError {
    fn usage(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code: 2,
        }
    }

    fn execution(error: impl std::fmt::Display) -> Self {
        Self {
            message: error.to_string(),
            code: 1,
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match dispatch(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {}", error.message);
            ExitCode::from(error.code)
        }
    }
}

fn dispatch(args: &[String]) -> Result<(), CliError> {
    let Some((command, rest)) = args.split_first() else {
        print!("{HELP}");
        return Ok(());
    };
    if (matches!(command.as_str(), "--help" | "-h" | "help") && rest.is_empty())
        || (rest.len() == 1 && matches!(rest[0].as_str(), "--help" | "-h"))
    {
        print!("{HELP}");
        return Ok(());
    }
    match command.as_str() {
        "--version" if rest.is_empty() => {
            println!(
                "ferrumdock {} (reference bootstrap)",
                env!("CARGO_PKG_VERSION")
            );
            Ok(())
        }
        "status" => status(rest),
        "atom-types" => atom_types(rest),
        "inspect-pdbqt" => inspect_pdbqt(rest),
        "inspect-prepared" => inspect_prepared(rest),
        "plan" => plan(rest),
        "score-pair" => score_pair(rest),
        "demo" => demo(rest),
        "dock" => Err(CliError::usage(
            "molecular docking is not implemented. No input was read and no output was written. \
             Use `ferrumdock plan` for a design-only configuration; \
             see docs/implementation-plan.md for implementation steps.",
        )),
        _ => Err(CliError::usage(format!(
            "unknown command '{command}'; use --help"
        ))),
    }
}

fn status(args: &[String]) -> Result<(), CliError> {
    Options::parse(args, &[], &[])?;
    let cuda = fd_cuda::status();
    println!("FerrumDock: numerical reference bootstrap");
    println!("CPU analytic Vina pair terms + Cartesian derivatives: available");
    println!("CPU generic BFGS + Armijo and synthetic demonstration: available");
    println!("PDBQT atom-record inspection / explicit AD and XS type registry: available");
    println!("Prepared-molecule import (.fdmol + PDBQT, declared chemistry only): available");
    println!("Contextual AD4 -> Vina XS typing from a declared graph: available");
    println!("SE(3)-torsion kinematics: not implemented");
    println!("Molecular scoring / grids: not implemented");
    println!("Full empirical scoring / global search / molecular docking: not implemented");
    println!(
        "CUDA implementation: {}",
        if cuda.implemented {
            "available"
        } else {
            "not implemented"
        }
    );
    println!("CUDA hardware probed: {}", cuda.hardware_probed);
    println!("L-BFGS / ADADELTA / model rescoring / multi-GPU: planned, not implemented");
    println!("Vina/GNINA parity and speedup: not established");
    Ok(())
}

fn atom_types(args: &[String]) -> Result<(), CliError> {
    Options::parse(args, &[], &[])?;
    println!("Raw prepared-PDBQT AD labels (case-sensitive; no automatic XS conversion):");
    for kind in AdAtomType::ALL {
        println!(
            "{}\telement={}\tcategory={:?}",
            kind.code(),
            kind.element(),
            kind.category()
        );
    }
    println!("\nExplicit Vina XS reference types:");
    println!("type\tradius_angstrom\thydrophobic\tdonor\tacceptor");
    for kind in XsAtomType::ALL {
        println!(
            "{}\t{:.1}\t{}\t{}\t{}",
            kind.code(),
            kind.radius_angstrom(),
            kind.hydrophobic(),
            kind.donor(),
            kind.acceptor()
        );
    }
    println!("\nAD-to-XS assignment requires validated connectivity and a typing policy.");
    println!("These radii are Vina XS parameters, not AD4 or universal element radii.");
    Ok(())
}

fn inspect_pdbqt(args: &[String]) -> Result<(), CliError> {
    if args.len() != 1 || args[0].starts_with('-') {
        return Err(CliError::usage("inspect-pdbqt requires one PATH"));
    }
    let path = &args[0];
    let text = fs::read_to_string(path)
        .map_err(|error| CliError::execution(format!("cannot read {path}: {error}")))?;
    let mut serials = BTreeSet::new();
    let mut counts = BTreeMap::<String, usize>::new();
    let mut atom_count = 0_usize;
    let mut skipped = 0_usize;
    let mut charge_sum = 0.0_f64;
    for (index, line) in text.lines().enumerate() {
        if line.starts_with("MODEL") || line.starts_with("ENDMDL") {
            return Err(CliError::usage(format!("{path}:{}: MODEL/ENDMDL containers are not supported by this atom-record inspector", index + 1)));
        }
        if line.starts_with("ATOM") || line.starts_with("HETATM") {
            let record = parse_atom_record(line)
                .map_err(|error| CliError::usage(format!("{path}:{}: {error}", index + 1)))?;
            if !serials.insert(record.serial) {
                return Err(CliError::usage(format!(
                    "{path}:{}: duplicate atom serial {}",
                    index + 1,
                    record.serial
                )));
            }
            atom_count += 1;
            *counts.entry(record.raw_ad_type).or_default() += 1;
            charge_sum += record.partial_charge;
            if !charge_sum.is_finite() {
                return Err(CliError::usage(format!(
                    "{path}:{}: partial charge sum is non-finite",
                    index + 1
                )));
            }
        } else if !line.trim().is_empty() {
            skipped += 1;
        }
    }
    if atom_count == 0 {
        return Err(CliError::usage(format!("{path}: no ATOM/HETATM records")));
    }
    println!("PDBQT atom-record inspection — not a molecular importer");
    println!("atom_records = {atom_count}");
    println!("unique_serials = {}", serials.len());
    println!("partial_charge_sum_e = {charge_sum:.8}");
    for (kind, count) in counts {
        println!("raw_ad_type.{kind} = {count}");
    }
    println!("non_atom_records_not_validated = {skipped}");
    println!(
        "Connectivity, ROOT/BRANCH/TORSDOF, protonation and XS assignment were not validated."
    );
    println!("Partial charge sum does not determine formal charge or correct preparation.");
    Ok(())
}

fn inspect_prepared(args: &[String]) -> Result<(), CliError> {
    if args.len() != 1 || args[0].starts_with('-') {
        return Err(CliError::usage(
            "inspect-prepared requires one .fdmol manifest PATH",
        ));
    }
    let path = &args[0];
    // Everything is validated before the first line of output.
    let molecule = load_prepared_molecule(Path::new(path)).map_err(|error| {
        let message = format!("{path}: {error}");
        if matches!(error, PrepareError::Io { .. }) {
            CliError::execution(message)
        } else {
            CliError::usage(message)
        }
    })?;
    let round_trip =
        molecule.serial_to_index.len() == molecule.atoms.len()
            && molecule.atoms.iter().enumerate().all(|(index, atom)| {
                molecule.serial_to_index.get(&atom.raw.serial) == Some(&index)
            });
    if !round_trip {
        return Err(CliError::execution(format!(
            "{path}: atom serial round-trip failed"
        )));
    }
    let provenance = &molecule.provenance;
    println!("Prepared-molecule inspection — declared chemistry, not a docking result");
    println!("molecule_id = {}", provenance.molecule_id);
    println!(
        "role = {}",
        match provenance.role {
            MoleculeRole::Receptor => "receptor",
            MoleculeRole::Ligand => "ligand",
        }
    );
    println!("schema_version = {}", provenance.schema_version);
    println!("input_sha256 = {}", provenance.input_sha256);
    println!("preparation_tool = {}", provenance.preparation_tool);
    println!("preparation_version = {}", provenance.preparation_version);
    println!("preparation_options = {}", provenance.preparation_options);
    println!("typing_policy = {}", provenance.typing_policy);
    println!(
        "hydrogen_policy = {}",
        match provenance.hydrogen_policy {
            HydrogenPolicy::ExplicitAll => "explicit-all",
            HydrogenPolicy::UnitedNonpolarPolarRetained => "united-nonpolar-polar-retained",
            HydrogenPolicy::Unknown => "unknown",
        }
    );
    println!(
        "bond_source = {}",
        match provenance.bond_source {
            BondSource::AuthoritativeGraph => "authoritative-graph",
            BondSource::Unknown => "unknown",
        }
    );
    println!("atom_count = {}", molecule.atoms.len());
    println!("bond_count = {}", molecule.bonds.len());
    println!("serial_round_trip = ok");
    println!("active_torsion_count = {}", molecule.active_torsion_count);
    match molecule.reported_torsdof {
        Some(torsdof) => println!("reported_torsdof = {torsdof}"),
        None => println!("reported_torsdof = not_applicable"),
    }
    println!(
        "vina_effective_torsions = {:.1}",
        molecule.vina_effective_torsions
    );
    println!(
        "bonded_exclusion_pairs_1_2_to_1_4 = {}",
        molecule.bonded_exclusions.len()
    );
    println!("\nindex\tserial\tad_type\txs_type\trigid_fragment");
    for (index, atom) in molecule.atoms.iter().enumerate() {
        println!(
            "{index}\t{}\t{}\t{}\t{}",
            atom.raw.serial,
            atom.raw.ad_type,
            atom.xs_type.map_or("none", XsAtomType::code),
            atom.rigid_fragment
        );
    }
    println!("\nValence, protonation and graph completeness are the preparer's declarations.");
    println!("Molecular docking and CUDA remain unimplemented; no energy was computed.");
    Ok(())
}

fn plan(args: &[String]) -> Result<(), CliError> {
    let options = Options::parse(
        args,
        &[
            "--backend",
            "--scoring",
            "--optimizer",
            "--seed",
            "--chains",
            "--max-evaluations",
        ],
        &[],
    )?;
    let backend = options.choice("--backend", "cuda", &["cpu", "cuda"])?;
    let scoring = options.choice("--scoring", "vina", &["vina"])?;
    let optimizer = options.choice("--optimizer", "bfgs", &["bfgs", "lbfgs", "adadelta"])?;
    let seed = options.unsigned("--seed", 42, false)?;
    let chains = options.unsigned("--chains", 64, true)?;
    let evaluations = options.unsigned("--max-evaluations", 256, true)?;
    println!("FerrumDock proposed docking configuration");
    println!("mode = design-only (no docking, allocation, or file I/O)");
    println!("executable = false");
    println!("backend = {backend}");
    println!("scoring = {scoring}");
    println!("optimizer = {optimizer}");
    println!("seed = {seed}");
    println!("chains = {chains}");
    println!("max_joint_evaluations_per_local_solve = {evaluations}");
    println!("These are proposed parameters, not calibrated performance defaults.");
    println!("All docking combinations remain unimplemented; only CPU numerical references run.");
    println!("Next: docs/cli-handoff.md and docs/implementation-plan.md");
    Ok(())
}

fn score_pair(args: &[String]) -> Result<(), CliError> {
    let options = Options::parse(
        args,
        &["--distance", "--radius-a", "--radius-b", "--xs-a", "--xs-b"],
        &["--hydrophobic", "--hbond"],
    )?;
    if !options.values.contains_key("--distance") {
        return Err(CliError::usage("score-pair requires --distance ANGSTROM"));
    }
    let distance = options.positive_float("--distance", 4.0)?;
    let (left, right, mode) = match (options.values.get("--xs-a"), options.values.get("--xs-b")) {
        (Some(a), Some(b)) => {
            if options.values.contains_key("--radius-a")
                || options.values.contains_key("--radius-b")
                || !options.switches.is_empty()
            {
                return Err(CliError::usage(
                    "explicit XS types cannot be combined with radius or feature overrides",
                ));
            }
            let a: XsAtomType = a
                .parse()
                .map_err(|error| CliError::usage(format!("invalid --xs-a: {error}")))?;
            let b: XsAtomType = b
                .parse()
                .map_err(|error| CliError::usage(format!("invalid --xs-b: {error}")))?;
            (
                a.to_explicit_site(Vec3::ZERO)
                    .map_err(CliError::execution)?,
                b.to_explicit_site(Vec3::new(distance, 0.0, 0.0))
                    .map_err(CliError::execution)?,
                format!("explicit XS types {a}, {b}; no chemical type inference"),
            )
        }
        (None, None) => {
            let hydrophobic = options.switches.contains("--hydrophobic");
            let hbond = options.switches.contains("--hbond");
            (
                AtomSite {
                    position: Vec3::ZERO,
                    radius_angstrom: options.positive_float("--radius-a", 1.9)?,
                    hydrophobic,
                    donor: hbond,
                    acceptor: false,
                },
                AtomSite {
                    position: Vec3::new(distance, 0.0, 0.0),
                    radius_angstrom: options.positive_float("--radius-b", 1.9)?,
                    hydrophobic,
                    donor: false,
                    acceptor: hbond,
                },
                "manual radii/features; no chemical type inference".to_owned(),
            )
        }
        _ => return Err(CliError::usage("provide both --xs-a and --xs-b")),
    };
    let value = VinaPairScorer::default()
        .evaluate(&left, &right)
        .map_err(CliError::execution)?;
    println!("Analytic Vina pair reference — not a docking or affinity result");
    println!("typing_mode = {mode}");
    println!("distance_angstrom = {distance:.8}");
    println!("radius_a_angstrom = {:.8}", left.radius_angstrom);
    println!("radius_b_angstrom = {:.8}", right.radius_angstrom);
    println!("energy_kcal_per_mol = {:.12}", value.energy);
    println!("dE_dr_kcal_per_mol_angstrom = {:.12}", value.d_energy_dr);
    println!("gradient_left = {:?}", value.gradient_left);
    println!("gradient_right = {:?}", value.gradient_right);
    println!("unweighted_terms = {:?}", value.terms);
    println!("Gradients are derivatives, not forces. Features/radii were supplied, not chemically inferred.");
    Ok(())
}

fn demo(args: &[String]) -> Result<(), CliError> {
    let options = Options::parse(args, &["--max-iterations"], &[])?;
    let iterations = options.unsigned("--max-iterations", 200, true)?;
    let max_iterations = usize::try_from(iterations)
        .map_err(|_| CliError::usage("--max-iterations does not fit this platform"))?;
    let objective =
        Quadratic::new(vec![1.0, -2.0, 0.5], vec![1.0, 4.0, 10.0]).map_err(CliError::execution)?;
    let settings = BfgsOptions {
        max_iterations,
        ..BfgsOptions::default()
    };
    let result = minimize(&objective, &[-3.0, 4.0, 2.0], &settings).map_err(CliError::execution)?;
    println!("Synthetic CPU quadratic demonstration — no molecular input, no CUDA");
    println!("target = [1.0, -2.0, 0.5]");
    println!("point = {:?}", result.point);
    println!("energy = {:.12e}", result.energy);
    println!("gradient_norm = {:.12e}", result.gradient_norm);
    println!("iterations = {}", result.iterations);
    println!("joint_energy_gradient_evaluations = {}", result.evaluations);
    println!("termination = {:?}", result.termination);
    if result.gradient_norm > settings.gradient_tolerance {
        return Err(CliError::execution(
            "demo stopped before gradient convergence; inspect termination and budgets",
        ));
    }
    Ok(())
}

#[derive(Default)]
struct Options {
    values: BTreeMap<String, String>,
    switches: BTreeSet<String>,
}

impl Options {
    fn parse(args: &[String], valued: &[&str], switches: &[&str]) -> Result<Self, CliError> {
        let mut result = Self::default();
        let mut items = args.iter();
        while let Some(key) = items.next() {
            if result.values.contains_key(key) || result.switches.contains(key) {
                return Err(CliError::usage(format!("duplicate option '{key}'")));
            }
            if valued.contains(&key.as_str()) {
                let value = items
                    .next()
                    .filter(|value| !value.starts_with("--"))
                    .ok_or_else(|| CliError::usage(format!("missing value for '{key}'")))?;
                result.values.insert(key.clone(), value.clone());
            } else if switches.contains(&key.as_str()) {
                result.switches.insert(key.clone());
            } else {
                return Err(CliError::usage(format!(
                    "unknown option '{key}'; use --help"
                )));
            }
        }
        Ok(result)
    }

    fn value<'a>(&'a self, key: &str, default: &'a str) -> &'a str {
        self.values.get(key).map(String::as_str).unwrap_or(default)
    }

    fn choice<'a>(
        &'a self,
        key: &str,
        default: &'a str,
        allowed: &[&str],
    ) -> Result<&'a str, CliError> {
        let value = self.value(key, default);
        if allowed.contains(&value) {
            Ok(value)
        } else {
            Err(CliError::usage(format!(
                "unsupported {key} '{value}'; choose {}",
                allowed.join(", ")
            )))
        }
    }

    fn unsigned(&self, key: &str, default: u64, positive: bool) -> Result<u64, CliError> {
        let value = match self.values.get(key) {
            Some(raw) => raw
                .parse::<u64>()
                .map_err(|_| CliError::usage(format!("{key} requires an unsigned integer")))?,
            None => default,
        };
        if positive && value == 0 {
            return Err(CliError::usage(format!("{key} must be greater than zero")));
        }
        Ok(value)
    }

    fn positive_float(&self, key: &str, default: f64) -> Result<f64, CliError> {
        let value = match self.values.get(key) {
            Some(raw) => raw
                .parse::<f64>()
                .map_err(|_| CliError::usage(format!("{key} requires a number")))?,
            None => default,
        };
        if !value.is_finite() || value <= 0.0 {
            return Err(CliError::usage(format!(
                "{key} must be finite and positive"
            )));
        }
        Ok(value)
    }
}
