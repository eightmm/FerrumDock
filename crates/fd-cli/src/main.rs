#![forbid(unsafe_code)]

mod dock;
mod ensemble_dock;
mod ensemble_output;
mod ferrum_cmd;
mod ferrum_features;
mod inspect_input;
mod json_min;
mod manifest;
mod prepare_input;
mod rescore_cmd;
mod restraints_json;
mod screen;
mod writer;

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use fd_chem::{
    build_molecular_system_with_profile, load_prepared_molecule, parse_atom_record, AdAtomType,
    BondSource, HydrogenPolicy, MoleculeRole, PrepareError, PreparedMolecule, XsAtomType,
};
use fd_core::{Pose, Vec3};
use fd_optim::{minimize, BfgsOptions};
use fd_scoring::ad4::{Ad4AtomType, Ad4Profile, Ad4Site, Ad4Terms};
use fd_scoring::{
    default_cpu_threads, profile_for, report_score, Ad4ReceptorGrid, AtomSite, Quadratic,
    ReceptorGrid, ReportingMode, ScoringProfileId, SearchBox, TorsionAccounting, VinaPairScorer,
};

const DEFAULT_GRID_SPACING: f64 = 0.375;
/// Margin on each side of the ligand for the default search box.
const DEFAULT_BOX_MARGIN: f64 = 4.0;

const HELP: &str = "FerrumDock 0.1.0 — experimental empirical docking CLI

USAGE:
  ferrumdock status
  ferrumdock atom-types
  ferrumdock inspect-pdbqt PATH
  ferrumdock inspect-prepared PATH
  ferrumdock inspect-input PATH [--format pdb|pdbqt|sdf|mmcif|xyz] [--policy strict|auto]
                        [--model N] [--chains A,B] [--json]
  ferrumdock score-complex --receptor PATH --ligand PATH [--mode direct|grid]
                        [--scoring vina|vinardo|ad4|ferrum-s0|ferrum-s1]
                        [--ferrum-features PATH]
                        [--spacing ANGSTROM] [--center X,Y,Z] [--size X,Y,Z]
  ferrumdock plan [--backend cpu|cuda] [--scoring vina|vinardo]
                  [--optimizer opt00|opt01|opt02|opt03|bfgs|lbfgs|adadelta]
                  [--seed N] [--chains N] [--max-evaluations N]
  ferrumdock score-pair --distance ANGSTROM [--radius-a ANGSTROM]
                        [--radius-b ANGSTROM] [--hydrophobic] [--hbond]
  ferrumdock score-pair --distance ANGSTROM --xs-a TYPE --xs-b TYPE
  ferrumdock score-pair --ad4 --ad4-a TYPE --ad4-b TYPE --distance ANGSTROM
                        [--charge-a Q] [--charge-b Q]
  ferrumdock prepare-input --input PATH --role receptor|ligand
                        --adapter-exe PATH --adapter-version VER --out-dir DIR
                        [--adapter-arg ARG]... [--timeout-secs N] [--json]
  ferrumdock rescore --run-dir DIR --adapter-exe PATH --model-name NAME
                        --out-json PATH [--adapter-arg ARG]...
  ferrumdock demo [--max-iterations N]
  ferrumdock dock --receptor PATH --ligand PATH
                  (--box-json PATH | --center X,Y,Z --size X,Y,Z) --out-dir PATH
                  [--seed N] [--seeds S1,S2,...] [--num-seeds N]
                  [--exhaustiveness N] [--num-modes N]
                  [--mc-steps N|auto] [--local-evals N|auto] [--cpu-threads N | --cpu N]
                  [--search-strategy mc|lga|csa] [--rmsd-metric direct|symmetry] [--device-diversity]
                  [--optimizer opt00|opt01|opt02|opt03] [--backend cpu|cuda]
                  [--cuda-mapping auto|thread|warp|block] [--resident-mc]
                  [--scoring vina|vinardo] [--device-ordinal N] [--spacing ANGSTROM]
                  [--refine-direct none|rescore|minimize] [--refine-top-k N]
                  [--restraints-json PATH] [--init-sampler random|halton]
                  [--precondition none|diagonal] [--overwrite]
  ferrumdock dock --receptor-ensemble PATH --ligand-ensemble PATH --out-dir DIR
                  --mc-steps N --local-evals N
                  --ensemble-max-proposals N --ensemble-max-evaluations N
                  [--ensemble-starts N] [--backend cpu|cuda] [--device-ordinal N | --devices LIST]
                  [--ensemble-workers N] [--resident-mc]
                  [--spacing ANGSTROM] [--num-modes N] [--seed N] [--cpu-threads N | --cpu N]
  ferrumdock screen --manifest PATH --out-dir DIR [--backend cpu|cuda] [--resident-mc] [--ragged-mc]
                  [--cuda-mapping auto|thread|warp|block]
                  [--search-strategy mc|lga|csa] [--rmsd-metric direct|symmetry] [--device-diversity]
                  [--optimizer opt00|opt01|opt02|opt03] [--scoring vina|vinardo]
                  [--seed N] [--exhaustiveness N] [--num-modes N]
                  [--mc-steps N|auto] [--local-evals N|auto] [--cpu-threads N | --cpu N]
                  [--spacing ANGSTROM] [--refine-direct none|rescore|minimize]
                  [--refine-top-k N]
                  [--device-ordinal N | --device-ordinals N[,N...]]
                  [--devices N[,N...]] [--device-schedule static|dynamic]
                  [--max-inflight N] [--grid-cache-entries N] [--prep-prefetch] [--output-worker]
                  [--host-budget-mib N] [--device-budget-mib N] [--overwrite]

status      Show implemented capabilities; does not probe CUDA hardware.
atom-types  List raw AD labels and explicit Vina XS parameters separately.
inspect-pdbqt  Inspect atom records only; does not validate molecular topology.
inspect-prepared  Import a .fdmol manifest with its PDBQT: validate the declared
            graph, torsion tree and provenance, and report assigned Vina XS types.
score-complex  Score the identity pose (input coordinates) of a prepared receptor
            and ligand (.fdmol paths) under vina, vinardo, ad4, ferrum-s0 or ferrum-s1. Default mode is
            direct. --spacing applies to grid mode only (default 0.375). Default
            box: centered on the ligand scoring-atom bounding box, with 4 angstrom
            margin on each side. Box penalty stiffness is 1000 kcal/(mol angstrom^2)
            (Vina/Vinardo; AD4 grid rejects out-of-grid queries). Direct mode
            rejects any evaluated pair of coincident atom centers. AD4 reports
            intermolecular + torsional entropy only and is not available in
            dock/screen. ferrum-s0 is an experimental CPU direct physical
            reference (no grid or box options, not a Vina-style score) and is
            likewise not available in dock/screen. ferrum-s1 adds hydrophobic,
            heavy-atom H-bond cone and screened formal-charge terms and requires
            --ferrum-features PATH (fd-ferrum-features-v1): every feature is declared by
            PDBQT serial, none is perceived, and pi stacking, cation-pi, halogen, metal
            and torsion-strain terms are not included.
plan        Validate and print a proposed docking configuration (design-only dry run;
            never executes docking — use dock or screen to run).
score-pair  Evaluate five analytic Vina pair terms on two explicitly typed sites.
            With --ad4, evaluate the AutoDock 4.2 empirical pair terms (vdw, hbond,
            elec, desolv) for two explicit AD4 types; --ad4 cannot be combined with
            --xs-*, --radius-*, --hydrophobic or --hbond. [--charge-a Q --charge-b Q]
            are partial charges in e and default to 0.0 e; they affect electrostatics
            and charge-dependent desolvation, and both applied values are printed
            (charges_e). Pair reference only: AD4 is not available in dock/screen and
            no GPU path exists.
demo        Minimize a synthetic quadratic with CPU BFGS + Armijo.
inspect-input  Inspect a raw PDB/PDBQT/SDF (V2000/V3000)/mmCIF/XYZ file through the chemistry gateway: detect or
            validate the format, report records, chains, models, altlocs, hetero
            residues and connectivity, and apply a preparation policy. Nothing is
            prepared: unresolved choices are reported and exit non-zero. --policy
            strict (default) requires every choice explicit; auto only logs
            unambiguous defaults. xyz input skips preparation policy (reported as
            inspected-only). No adapter runs; no adapter cache key is computed.
prepare-input  Run an external preparation adapter
            (`<exe> <args...> <input> <output dir>`, no shell) on a raw input and accept
            its output only if it is a valid fdmol-v1 manifest + PDBQT of the requested
            role, with the same non-hydrogen element sequence as the raw input (PDB,
            mmCIF, SDF or XYZ; multi-model, altloc or multi-record inputs are rejected).
            The validated molecule.fdmol and PDBQT are written to --out-dir (never
            overwritten; symbolic links refused; a failed run leaves nothing behind),
            while the content-addressed cache key and provenance are printed to stdout
            as text or JSON (--json). No chemistry is prepared or invented by FerrumDock.
rescore     Run an external fd-rescore-batch-v1 adapter on the retained poses of a
            completed dock --run-dir (poses.pdbqt, scores.tsv, manifest.json) and write
            --out-json. External scores stay separate from the empirical score and are
            never added to it. poses.pdbqt and scores.tsv must match the sha256 digests
            and byte counts recorded inside manifest.json (manifest.json itself is not
            digest-checked). The adapter runs synchronously and
            bounded (300 s timeout, 16 MiB stdout; it is killed beyond either). The request is passed as a
            private temporary file on stdin. Kill terminates only the direct child
            process, so adapters must not spawn detached grandchildren that hold
            inherited stdio handles. No trained model is bundled.
dock        Run single-complex global + local docking on prepared .fdmol inputs into --out-dir
            (CPU or CUDA, opt00..opt03, --scoring vina|vinardo). CUDA uses bundled Rust PTX
            to build the receptor grid on the device and requires a CUDA driver and GPU.
            --search-strategy mc|lga|csa selects global search (default mc).
            --rmsd-metric direct|symmetry selects
            heavy-atom RMSD for clustering and rmsd_from_best (default direct).
            --cuda-mapping auto|thread|warp|block requires CUDA and selects the host-controlled
            local-optimization mapping (default auto). Warp and block mappings require opt00 or opt01.
            --resident-mc uses warp-per-chain mapping and requires CUDA, --search-strategy mc,
            optimizer opt00 or opt01, and --cuda-mapping auto or warp. --refine-direct
            none|rescore|minimize (default none) optionally re-evaluates or minimizes
            the retained poses with the direct pair sum and reports it beside the grid score.
            --refine-top-k N selects up to N diverse poses for rescore or minimize;
            it requires --refine-direct rescore or minimize. CPU-only opt-ins (exit 2 with
            --backend cuda): --restraints-json PATH adds fd-restraints-v1 flat-bottom
            distance restraints to the search objective only (never to reported scores or
            refinement); --precondition diagonal solves local optimizations in geometry-scaled
            coordinates (opt00|opt01 only). --init-sampler halton uses a deterministic scrambled
            Halton cohort with one initialization attempt on CPU or CUDA --resident-mc.
            Defaults are unchanged: no restraints, random starts, no preconditioning.
            Double-ensemble docking uses prepared fdensemble-v1 manifests and their shared
            box. It uses Vina scoring and opt00 with one MC chain per logical
            start (default one start per member pair). Explicit positive proposal and
            local evaluation counts and request-wide caps are required. --num-modes
            caps the written poses. --ensemble-workers runs independent CPU starts against
            one shared receptor grid within the --cpu-threads (alias --cpu) budget.
            --devices partitions whole receptor groups across CUDA devices.
            --resident-mc runs CUDA MC for the explicit conformer starts of each pair.
            It packs starts of the same ligand and uses device RNG for proposals.
screen      Prepared-input batch docking from a JSON task manifest into
            --out-dir/tasks/<task_id>/ plus batch_summary.tsv and batch_manifest.json.
            Receptor grids are cached by receptor, box, spacing, scoring, backend, and CUDA grid PTX.
            CUDA kernel mapping and --resident-mc use the same options as dock.
            --ragged-mc runs host MC across mixed ligand layouts on one cached grid,
            with CUDA thread-per-pose BFGS (opt00) for each initialization and proposal.
            Combine the flags for ragged device-resident MC (opt00 or opt01) with one warp per chain.
            Supports --search-strategy mc|lga|csa and --rmsd-metric direct|symmetry.
            Both dock and screen accept --device-diversity for CUDA CSA or LGA with direct
            RMSD. The GPU selects CSA bank replacements or prunes the LGA candidate archive.
            --device-ordinals (alias --devices) validates a device list with the multi-GPU
            pool rules (non-empty, non-negative, unique, mutually exclusive with
            --device-ordinal). One ordinal runs on that device; 2+ ordinals start one
            thread-owned CUDA session per visible ordinal. --device-schedule static (default)
            partitions estimated work. With dynamic, idle devices claim bounded task windows.
            Both modes report in manifest order. An invisible ordinal is an exit-1 error.
            --prep-prefetch overlaps one CPU prepared-input worker with docking;
            --output-worker overlaps CPU artifact writing with subsequent searches;
            resource budgets are nominal scheduler accounting, not RSS/VRAM guarantees.
            --refine-direct none|rescore|minimize and --refine-top-k N apply the same CPU
            direct-pair refinement as dock to every completed task (--refine-top-k requires
            --refine-direct rescore or minimize).
            Exit 0 only if every task completed; exit 1 when any task failed (the batch
            files are still written); exit 2 for usage errors before any task runs.

Prepared import requires externally declared chemistry; nothing is perceived.
inspect-pdbqt reads atom records only and does not infer connectivity or XS types.
dock and screen use analytic Vina/Vinardo-form pair terms (not upstream spline tables) and
do not claim full Vina/GNINA parity or measured multi-GPU scaling (multi-device screen is
unverified on physical multi-GPU hardware); external AI rescoring is an adapter contract
only (no model weights are shipped).
See docs/release-checklist.md for the verified support matrix.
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
        "inspect-input" => {
            inspect_input::run(rest).map_err(|(code, message)| CliError { code, message })
        }
        "prepare-input" => {
            prepare_input::run(rest).map_err(|(code, message)| CliError { code, message })
        }
        "rescore" => rescore_cmd::run(rest).map_err(|(code, message)| CliError { code, message }),
        "screen" => screen::run(rest).map_err(|(code, message)| CliError { code, message }),
        "score-complex" => score_complex(rest),
        "plan" => plan(rest),
        "score-pair" => score_pair(rest),
        "demo" => demo(rest),
        "dock" => dock::run(rest).map_err(|(code, message)| CliError { code, message }),
        _ => Err(CliError::usage(format!(
            "unknown command '{command}'; use --help"
        ))),
    }
}

fn status(args: &[String]) -> Result<(), CliError> {
    Options::parse(args, &[], &[])?;
    let cuda = fd_cuda::status();
    println!("FerrumDock: experimental empirical docking CLI");
    println!("CPU analytic Vina pair terms + Cartesian derivatives: available");
    println!("CPU generic BFGS / L-BFGS / cautious L-BFGS / ADADELTA: available");
    println!("PDBQT atom-record inspection / explicit AD and XS type registry: available");
    println!("Prepared-molecule import (.fdmol + PDBQT, declared chemistry only): available");
    println!("Contextual AD4 -> Vina XS typing from a declared graph: available");
    println!("SE(3)-torsion kinematics and LocalChart: available");
    println!("Molecular scoring / grids: available");
    println!("CPU grid MC + local molecular docking (opt00..opt03): available");
    println!(
        "CUDA grid build + batched opt00..opt03 (--backend cuda --optimizer opt00|opt01|opt02|opt03): {} ({})",
        if cuda.implemented {
            "available"
        } else {
            "unavailable"
        },
        if cuda.implemented {
            "uses bundled Rust PTX and requires a CUDA driver and GPU"
        } else {
            cuda.reason
        }
    );
    println!(
        "CUDA local mapping (--cuda-mapping auto|thread|warp|block): warp and block support opt00 and opt01"
    );
    println!("Vinardo scoring profile (--scoring vinardo): available");
    println!(
        "FerrumScore S0 (score-complex --scoring ferrum-s0): experimental CPU direct reference"
    );
    println!(
        "FerrumScore S1 partial (score-complex --scoring ferrum-s1 --ferrum-features PATH): experimental CPU direct reference; declared features only, no pi/halogen/metal/torsion terms"
    );
    println!("Raw input gateway inspection (inspect-input): available");
    println!("Receptor-cached streaming screening CLI (screen): available");
    println!(
        "Input gateway formats (inspect-input): PDB, PDBQT, SDF V2000/V3000, mmCIF atom_site, XYZ"
    );
    println!("External preparation adapter runner (prepare-input): available (no bundled adapter)");
    println!("External rescoring subprocess contract (rescore / fd-rescore-batch-v1): available (no bundled ML weights)");
    println!("Direct-sum pose refinement (dock/screen --refine-direct none|rescore|minimize [--refine-top-k N]): available");
    println!("Opt-in CPU dock search features (--restraints-json, --init-sampler halton, --precondition diagonal): available (CPU only; defaults unchanged)");
    println!("Search strategies (--search-strategy mc|lga|csa) and symmetry RMSD (--rmsd-metric symmetry): available");
    println!("CUDA screen --ragged-mc: shared-grid mixed ligands with host opt00 or resident opt00/opt01");
    println!("CUDA --device-diversity: direct-RMSD CSA bank and LGA archive decisions; host-controlled reproduction and rounds");
    println!("CPU dock/screen evaluators reuse validated systems and receptor grids (prepared evaluators): available");
    println!("AutoDock 4.2 pair scoring (score-pair --ad4): available (CPU pair reference only)");
    println!(
        "Device list validation and multi-device shard runtime (screen --device-ordinals/--devices): available (one thread-owned CUDA session per ordinal; live 2+ GPU execution unverified)"
    );
    println!(
        "Screen scheduler options (--prep-prefetch, --output-worker, --host-budget-mib, --device-budget-mib): available (CPU worker threads; nominal budgets, no measured speedup)"
    );
    println!(
        "CUDA backend build status: implemented={}, reason=\"{}\"",
        cuda.implemented, cuda.reason
    );
    println!("CUDA hardware probed by status: {}", cuda.hardware_probed);
    println!(
        "Live 2+ GPU hardware scaling (unverified), upstream Vina spline tables, AD4 GPU grids/docking, trained ML rescoring weights, project license (D-015): not implemented / open"
    );
    println!(
        "Open gaps: physical 2+ GPU hardware validation and measured scaling; upstream Vina spline tables; AD4 in dock/screen or on GPU; trained external ML model weights; project license (D-015)"
    );
    println!(
        "Analytic pair potential (not upstream spline tables); full Vina/GNINA parity not claimed"
    );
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
    let molecule = load_molecule(path)?;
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
    println!("Prepared chemistry validated; no docking energy was computed by inspect-prepared.");
    Ok(())
}

fn load_molecule(path: &str) -> Result<PreparedMolecule, CliError> {
    load_prepared_molecule(Path::new(path)).map_err(|error| {
        let message = format!("{path}: {error}");
        if matches!(error, PrepareError::Io { .. }) {
            CliError::execution(message)
        } else {
            CliError::usage(message)
        }
    })
}

fn score_complex(args: &[String]) -> Result<(), CliError> {
    let options = Options::parse(
        args,
        &[
            "--receptor",
            "--ligand",
            "--mode",
            "--scoring",
            "--spacing",
            "--center",
            "--size",
            "--ferrum-features",
        ],
        &[],
    )?;
    let path = |key: &str| {
        options
            .values
            .get(key)
            .ok_or_else(|| CliError::usage(format!("score-complex requires {key} PATH")))
    };
    let (receptor_path, ligand_path) = (path("--receptor")?, path("--ligand")?);
    let mode = options.choice("--mode", "direct", &["direct", "grid"])?;
    let scoring = options.choice(
        "--scoring",
        "vina",
        &["vina", "vinardo", "ad4", "ferrum-s0", "ferrum-s1"],
    )?;
    let features = options.values.get("--ferrum-features");
    if features.is_some() && scoring != "ferrum-s1" {
        return Err(CliError::usage(
            "--ferrum-features applies only to --scoring ferrum-s1",
        ));
    }
    if scoring == "ferrum-s1" {
        if mode != "direct"
            || ["--spacing", "--center", "--size"]
                .iter()
                .any(|key| options.values.contains_key(*key))
        {
            return Err(CliError::usage(
                "ferrum-s1 supports direct physical scoring only, without grid or box options",
            ));
        }
        let features = features.ok_or_else(|| {
            CliError::usage(
                "ferrum-s1 requires --ferrum-features PATH (declared fd-ferrum-features-v1; no features are perceived)",
            )
        })?;
        let receptor = load_molecule(receptor_path)?;
        let ligand = load_molecule(ligand_path)?;
        return ferrum_cmd::score_s1(&receptor, &ligand, features);
    }
    if scoring == "ferrum-s0" {
        if mode != "direct"
            || ["--spacing", "--center", "--size"]
                .iter()
                .any(|key| options.values.contains_key(*key))
        {
            return Err(CliError::usage(
                "ferrum-s0 supports direct physical scoring only, without grid or box options",
            ));
        }
        let receptor = load_molecule(receptor_path)?;
        let ligand = load_molecule(ligand_path)?;
        return ferrum_cmd::score(&receptor, &ligand);
    }
    if mode == "direct" && options.values.contains_key("--spacing") {
        return Err(CliError::usage("--spacing applies only to --mode grid"));
    }
    let spacing = options.positive_float("--spacing", DEFAULT_GRID_SPACING)?;
    let center = options.triple("--center")?;
    let size = options.triple("--size")?;

    let receptor = load_molecule(receptor_path)?;
    let ligand = load_molecule(ligand_path)?;
    if scoring == "ad4" {
        return score_complex_ad4(&receptor, &ligand, mode, spacing, center, size);
    }
    let profile = if scoring == "vinardo" {
        ScoringProfileId::Vinardo
    } else {
        ScoringProfileId::Vina
    };
    let (low, high) = ligand
        .to_scoring_sites()
        .iter()
        .map(|&(index, _)| ligand.atoms[index].raw.position_angstrom)
        .fold(
            (
                Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
                Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
            ),
            |(low, high), p| {
                (
                    Vec3::new(low.x.min(p.x), low.y.min(p.y), low.z.min(p.z)),
                    Vec3::new(high.x.max(p.x), high.y.max(p.y), high.z.max(p.z)),
                )
            },
        );
    let margin = 2.0 * DEFAULT_BOX_MARGIN;
    let search_box = SearchBox::new(
        center.unwrap_or_else(|| (low + high) * 0.5),
        size.unwrap_or_else(|| high - low + Vec3::new(margin, margin, margin)),
    )
    .map_err(|error| CliError::usage(format!("invalid search box: {error}")))?;
    let system = build_molecular_system_with_profile(
        &receptor,
        &ligand,
        search_box,
        VinaPairScorer::for_profile(profile),
        profile,
    )
    .map_err(|error| CliError::usage(error.to_string()))?;
    let pose = Pose::identity(ligand.active_torsion_count);
    let mut grid_nodes = None;
    let evaluation = if mode == "grid" {
        let grid = ReceptorGrid::build_with_profile(
            &system,
            &receptor.provenance.input_sha256,
            &receptor.provenance.typing_policy,
            spacing,
            profile,
        )
        .map_err(CliError::execution)?;
        grid_nodes = Some(grid.node_counts());
        system.evaluate_grid(&grid, &pose)
    } else {
        system.evaluate_direct(&pose)
    }
    .map_err(CliError::execution)?;
    let breakdown = evaluation.breakdown;
    let score = report_score(
        &breakdown,
        ReportingMode::ScoreOnly,
        TorsionAccounting {
            vina_effective_torsions: ligand.vina_effective_torsions,
            active_torsion_count: ligand.active_torsion_count,
            reported_torsdof: ligand.reported_torsdof,
        },
        profile_for(profile).rotor_weight(),
    )
    .map_err(CliError::execution)?;

    println!("CPU molecular scoring reference — not docking or an established Vina affinity");
    println!("scoring = {scoring}");
    println!("evaluation_mode = {mode}");
    println!("pose = identity");
    println!("energy_unit = kcal/mol");
    let c = search_box.center;
    let s = search_box.size;
    println!("box_center_angstrom = {},{},{}", c.x, c.y, c.z);
    println!("box_size_angstrom = {},{},{}", s.x, s.y, s.z);
    println!("box_penalty_stiffness = {}", search_box.penalty_stiffness);
    if let Some([x, y, z]) = grid_nodes {
        println!("grid_spacing_angstrom = {spacing}");
        println!("grid_nodes = {x},{y},{z}");
    }
    println!("receptor_xs_sites = {}", system.receptor_sites.len());
    println!("ligand_xs_sites = {}", system.ligand_sites.len());
    println!("intramolecular_pairs = {}", system.intra_pairs.len());
    println!("intermolecular = {:.12}", breakdown.intermolecular);
    println!("intramolecular = {:.12}", breakdown.intramolecular);
    println!("box_penalty = {:.12}", breakdown.box_penalty);
    println!("constraint_penalty = {:.12}", breakdown.constraint_penalty);
    println!("search_objective = {:.12}", breakdown.search_objective);
    println!("reporting_mode = ScoreOnly");
    println!(
        "intramolecular_reference = {:.12}",
        score.intramolecular_reference
    );
    println!(
        "vina_effective_torsions = {:.1}",
        score.vina_effective_torsions
    );
    println!("active_torsion_count = {}", score.active_torsion_count);
    match score.reported_torsdof {
        Some(torsdof) => println!("reported_torsdof = {torsdof}"),
        None => println!("reported_torsdof = not_applicable"),
    }
    println!(
        "conformational_divisor = {:.12}",
        score.conformational_divisor
    );
    println!("reported_score = {:.12}", score.reported_score);
    println!("score_direction = lower-is-better");
    println!("Analytic pairs, not upstream spline tables; upstream parity has not been checked.");
    println!("No pose was searched or optimized. CUDA is not used.");
    Ok(())
}

fn extract_ad4_sites(molecule: &PreparedMolecule, role: &str) -> Result<Vec<Ad4Site>, CliError> {
    let mut sites = Vec::with_capacity(molecule.atoms.len());
    for atom in &molecule.atoms {
        let atom_type = atom
            .raw
            .raw_ad_type
            .parse::<Ad4AtomType>()
            .map_err(|error| {
                CliError::usage(format!(
                    "{role} atom serial {} has unsupported AD4 type '{}': {error}",
                    atom.raw.serial, atom.raw.raw_ad_type
                ))
            })?;
        if !atom.raw.partial_charge.is_finite() {
            return Err(CliError::usage(format!(
                "{role} atom serial {} has non-finite partial charge",
                atom.raw.serial
            )));
        }
        if !atom.raw.position_angstrom.is_finite() {
            return Err(CliError::usage(format!(
                "{role} atom serial {} has non-finite coordinates",
                atom.raw.serial
            )));
        }
        sites.push(Ad4Site {
            position: atom.raw.position_angstrom,
            atom_type,
            charge: atom.raw.partial_charge,
        });
    }
    if sites.is_empty() {
        return Err(CliError::usage(format!("{role} has no AD4 atom sites")));
    }
    Ok(sites)
}

fn score_complex_ad4(
    receptor: &PreparedMolecule,
    ligand: &PreparedMolecule,
    mode: &str,
    spacing: f64,
    center: Option<Vec3>,
    size: Option<Vec3>,
) -> Result<(), CliError> {
    if receptor.provenance.role != MoleculeRole::Receptor {
        return Err(CliError::usage("expected a receptor .fdmol for --receptor"));
    }
    if ligand.provenance.role != MoleculeRole::Ligand {
        return Err(CliError::usage("expected a ligand .fdmol for --ligand"));
    }
    let receptor_sites = extract_ad4_sites(receptor, "receptor")?;
    let ligand_sites = extract_ad4_sites(ligand, "ligand")?;
    let (low, high) = ligand_sites.iter().map(|site| site.position).fold(
        (
            Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
            Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
        ),
        |(low, high), p| {
            (
                Vec3::new(low.x.min(p.x), low.y.min(p.y), low.z.min(p.z)),
                Vec3::new(high.x.max(p.x), high.y.max(p.y), high.z.max(p.z)),
            )
        },
    );
    let margin = 2.0 * DEFAULT_BOX_MARGIN;
    let search_box = SearchBox::new(
        center.unwrap_or_else(|| (low + high) * 0.5),
        size.unwrap_or_else(|| high - low + Vec3::new(margin, margin, margin)),
    )
    .map_err(|error| CliError::usage(format!("invalid search box: {error}")))?;

    let profile = Ad4Profile::default();
    let weights = profile.weights();
    let mut grid_nodes = None;
    let mut direct_terms: Option<(Ad4Terms, Ad4Terms)> = None;
    let intermolecular = if mode == "grid" {
        let mut probe_types = Vec::new();
        for site in &ligand_sites {
            if !probe_types.contains(&site.atom_type) {
                probe_types.push(site.atom_type);
            }
        }
        let grid = Ad4ReceptorGrid::new_parallel(
            &receptor_sites,
            &search_box,
            spacing,
            &profile,
            &probe_types,
            default_cpu_threads(),
        )
        .map_err(CliError::execution)?;
        grid_nodes = Some(grid.nodes());
        let (total, _gradients) = grid
            .evaluate_sites(&ligand_sites)
            .map_err(CliError::execution)?;
        total
    } else {
        let mut unweighted = Ad4Terms::default();
        let mut weighted = Ad4Terms::default();
        let mut total = 0.0_f64;
        for lig in &ligand_sites {
            for rec in &receptor_sites {
                let eval = profile.evaluate(lig, rec).map_err(CliError::execution)?;
                unweighted.vdw += eval.terms.vdw;
                unweighted.hbond += eval.terms.hbond;
                unweighted.elec += eval.terms.elec;
                unweighted.desolv += eval.terms.desolv;
                weighted.vdw += eval.terms.vdw * weights.vdw;
                weighted.hbond += eval.terms.hbond * weights.hbond;
                weighted.elec += eval.terms.elec * weights.elec;
                weighted.desolv += eval.terms.desolv * weights.desolv;
                total += eval.energy;
            }
        }
        let all_finite = [
            unweighted.vdw,
            unweighted.hbond,
            unweighted.elec,
            unweighted.desolv,
            weighted.vdw,
            weighted.hbond,
            weighted.elec,
            weighted.desolv,
            total,
        ]
        .into_iter()
        .all(f64::is_finite);
        if !all_finite {
            return Err(CliError::execution("non-finite AD4 intermolecular energy"));
        }
        direct_terms = Some((unweighted, weighted));
        total
    };

    let torsdof_used = ligand
        .reported_torsdof
        .unwrap_or(ligand.active_torsion_count);
    let reported = profile
        .report_score(intermolecular, torsdof_used)
        .map_err(CliError::execution)?;

    println!(
        "CPU AutoDock 4.2 molecular scoring reference — not docking or full AutoDock 4.2 parity"
    );
    println!("scoring = ad4");
    println!("evaluation_mode = {mode}");
    println!("pose = identity");
    println!("energy_unit = kcal/mol");
    let c = search_box.center;
    let s = search_box.size;
    println!("box_center_angstrom = {},{},{}", c.x, c.y, c.z);
    println!("box_size_angstrom = {},{},{}", s.x, s.y, s.z);
    if let Some([x, y, z]) = grid_nodes {
        println!("grid_spacing_angstrom = {spacing}");
        println!("grid_nodes = {x},{y},{z}");
    }
    println!("receptor_ad4_sites = {}", receptor_sites.len());
    println!("ligand_ad4_sites = {}", ligand_sites.len());
    if let Some((unweighted, weighted)) = direct_terms {
        println!("unweighted_vdw = {:.12}", unweighted.vdw);
        println!("unweighted_hbond = {:.12}", unweighted.hbond);
        println!("unweighted_elec = {:.12}", unweighted.elec);
        println!("unweighted_desolv = {:.12}", unweighted.desolv);
        println!("vdw = {:.12}", weighted.vdw);
        println!("hbond = {:.12}", weighted.hbond);
        println!("elec = {:.12}", weighted.elec);
        println!("desolv = {:.12}", weighted.desolv);
    }
    println!("intermolecular_ad4_kcal_mol = {:.12}", intermolecular);
    println!("torsdof_used = {torsdof_used}");
    println!(
        "torsional_entropy_kcal_mol = {:.12}",
        reported.torsional_penalty
    );
    println!(
        "ad4_inter_plus_tors_kcal_mol = {:.12}",
        reported.reported_score
    );
    println!("score_direction = lower-is-better");
    println!("Caveat: intermolecular pair sum plus torsional entropy only; intramolecular/unbound corrections and AutoGrid smoothing are not applied.");
    println!("No pose was searched or optimized. AD4 is not available in dock/screen and CUDA is not used.");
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
    let scoring = options.choice("--scoring", "vina", &["vina", "vinardo"])?;
    let optimizer = options.choice(
        "--optimizer",
        "opt00",
        &[
            "opt00", "opt01", "opt02", "opt03", "bfgs", "lbfgs", "adadelta",
        ],
    )?;
    let canonical_optimizer = match optimizer {
        "bfgs" => "opt00",
        "lbfgs" => "opt01",
        "adadelta" => "opt03",
        other => other,
    };
    let seed = options.unsigned("--seed", 42, false)?;
    let chains = options.unsigned("--chains", 64, true)?;
    let evaluations = options.unsigned("--max-evaluations", 256, true)?;
    println!("FerrumDock proposed docking configuration");
    println!("mode = design-only (no docking, allocation, or file I/O)");
    println!("executable = false");
    println!("backend = {backend}");
    if backend == "cuda" {
        println!("cuda_kernels = {}", dock::CUDA_KERNELS);
        println!("ptx_source = {}", dock::CUDA_PTX_SOURCE);
    }
    println!("scoring = {scoring}");
    if canonical_optimizer == optimizer {
        println!("optimizer = {optimizer}");
    } else {
        println!("optimizer = {optimizer} (legacy alias for {canonical_optimizer})");
    }
    println!("seed = {seed}");
    println!("chains = {chains}");
    println!("max_joint_evaluations_per_local_solve = {evaluations}");
    println!("These are proposed parameters, not calibrated performance defaults.");
    println!(
        "Design-only dry run: no docking ran. Execute docking with `ferrumdock dock` or `ferrumdock screen`."
    );
    println!("Next: docs/cli-handoff.md and docs/implementation-plan.md");
    Ok(())
}

fn score_pair(args: &[String]) -> Result<(), CliError> {
    let options = Options::parse(
        args,
        &[
            "--distance",
            "--radius-a",
            "--radius-b",
            "--xs-a",
            "--xs-b",
            "--ad4-a",
            "--ad4-b",
            "--charge-a",
            "--charge-b",
        ],
        &["--hydrophobic", "--hbond", "--ad4"],
    )?;
    if !options.values.contains_key("--distance") {
        return Err(CliError::usage("score-pair requires --distance ANGSTROM"));
    }
    if options.switches.contains("--ad4") {
        return score_pair_ad4(&options);
    }
    for key in ["--ad4-a", "--ad4-b", "--charge-a", "--charge-b"] {
        if options.values.contains_key(key) {
            return Err(CliError::usage(format!("{key} requires --ad4")));
        }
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

fn score_pair_ad4(options: &Options) -> Result<(), CliError> {
    for key in ["--xs-a", "--xs-b", "--radius-a", "--radius-b"] {
        if options.values.contains_key(key) {
            return Err(CliError::usage(format!(
                "--ad4 cannot be combined with {key}"
            )));
        }
    }
    for key in ["--hydrophobic", "--hbond"] {
        if options.switches.contains(key) {
            return Err(CliError::usage(format!(
                "--ad4 cannot be combined with {key}"
            )));
        }
    }
    let distance = options.positive_float("--distance", 4.0)?;
    let atom_type = |key: &str| -> Result<Ad4AtomType, CliError> {
        let raw = options
            .values
            .get(key)
            .ok_or_else(|| CliError::usage(format!("--ad4 requires {key} TYPE")))?;
        raw.parse::<Ad4AtomType>()
            .map_err(|error| CliError::usage(format!("invalid {key} '{raw}': {error}")))
    };
    let (type_a, type_b) = (atom_type("--ad4-a")?, atom_type("--ad4-b")?);
    let charge = |key: &str| -> Result<f64, CliError> {
        match options.values.get(key) {
            None => Ok(0.0),
            Some(raw) => raw
                .parse::<f64>()
                .ok()
                .filter(|value| value.is_finite())
                .ok_or_else(|| CliError::usage(format!("{key} requires a finite number"))),
        }
    };
    let (charge_a, charge_b) = (charge("--charge-a")?, charge("--charge-b")?);
    let left = Ad4Site {
        position: Vec3::ZERO,
        atom_type: type_a,
        charge: charge_a,
    };
    let right = Ad4Site {
        position: Vec3::new(distance, 0.0, 0.0),
        atom_type: type_b,
        charge: charge_b,
    };
    let profile = Ad4Profile::default();
    let value = profile
        .evaluate(&left, &right)
        .map_err(CliError::execution)?;
    println!("AutoDock 4.2 empirical pair reference — not a docking or affinity result");
    println!("typing_mode = explicit AD4 types {type_a:?}, {type_b:?}; no chemical type inference");
    println!("distance_angstrom = {distance:.8}");
    println!("charge_a_e = {charge_a}");
    println!("charge_b_e = {charge_b}");
    println!("charges_e = ({charge_a}, {charge_b})");
    println!("cutoff_angstrom = {:.8}", profile.cutoff_angstrom());
    println!("weights = {:?}", profile.weights());
    println!("unweighted_vdw = {:.12}", value.terms.vdw);
    println!("unweighted_hbond = {:.12}", value.terms.hbond);
    println!("unweighted_elec = {:.12}", value.terms.elec);
    println!("unweighted_desolv = {:.12}", value.terms.desolv);
    let weights = profile.weights();
    println!("vdw = {:.12}", value.terms.vdw * weights.vdw);
    println!("hbond = {:.12}", value.terms.hbond * weights.hbond);
    println!("elec = {:.12}", value.terms.elec * weights.elec);
    println!("desolv = {:.12}", value.terms.desolv * weights.desolv);
    println!("total = {:.12}", value.energy);
    println!("dE_dr_kcal_per_mol_angstrom = {:.12}", value.d_energy_dr);
    println!("gradient_left = {:?}", value.gradient_left);
    println!("gradient_right = {:?}", value.gradient_right);
    println!("gradient_norm = {:.12}", value.gradient_left.norm());
    println!("Pair terms only: no torsional penalty, intramolecular reference or docking. Gradients are derivatives, not forces.");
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

    /// Three comma-separated finite numbers, if the option was given.
    fn triple(&self, key: &str) -> Result<Option<Vec3>, CliError> {
        let Some(raw) = self.values.get(key) else {
            return Ok(None);
        };
        let numbers: Result<Vec<f64>, _> = raw.split(',').map(str::parse::<f64>).collect();
        match numbers.as_deref() {
            Ok(&[x, y, z]) if Vec3::new(x, y, z).is_finite() => Ok(Some(Vec3::new(x, y, z))),
            _ => Err(CliError::usage(format!(
                "{key} requires three finite numbers as X,Y,Z"
            ))),
        }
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
