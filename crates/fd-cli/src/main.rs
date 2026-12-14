#![forbid(unsafe_code)]

mod ad4_maps;
mod conformers;
mod dock;
mod doctor;
mod ensemble_dock;
mod ensemble_joint;
mod ensemble_output;
mod ensemble_policy;
mod ferrum_cmd;
mod ferrum_features;
mod inspect_input;
mod json_min;
mod manifest;
mod minimize_cmd;
mod native_prep_cache;
mod native_prepare;
mod native_receptor_prepare;
mod prepare_input;
mod prepared_library;
mod receptor_sidechains;
mod restraints_json;
mod result_dataset;
mod screen;
mod writer;

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use fd_chem::{
    build_molecular_system_with_profile, load_prepared_molecule, parse_atom_record, AdAtomType,
    BondSource, HydrogenPolicy, MoleculeRole, PrepareError, PreparedAtomCoordinates,
    PreparedMolecule, XsAtomType,
};
use fd_cli::capability::{self, Backend, ObjectiveMode, Operation, Profile};
use fd_cli::cuda_runtime::{build_cuda_grid, score_grid_poses};
use fd_core::{Pose, Vec3};
use fd_optim::{minimize, BfgsOptions};
use fd_scoring::ad4::{Ad4AtomType, Ad4Profile, Ad4Site, Ad4Terms};
use fd_scoring::{
    default_cpu_threads, profile_for, report_score, Ad4ReceptorGrid, AtomSite, EnergyBreakdown,
    EvaluationMode, MolecularSystem, Quadratic, ReceptorGrid, ReportingMode, ScoringProfileId,
    SearchBox, TorsionAccounting, VinaPairScorer,
};

const DEFAULT_GRID_SPACING: f64 = 0.375;
/// Margin on each side of the ligand for the default search box.
const DEFAULT_BOX_MARGIN: f64 = 4.0;

const GENERAL_USAGE: &str = "FerrumDock 0.1.0 — experimental empirical docking CLI

USAGE:
  ferrumdock status [--json]
  ferrumdock doctor [--json] [--backend cpu|cuda] [--device-ordinal N] [--smoke]
  ferrumdock inspect-results DATASET_DIR
  ferrumdock validate-results DATASET_DIR
  ferrumdock export DATASET_DIR --out NEW_PATH [--top-k N]
  ferrumdock atom-types
  ferrumdock inspect-pdbqt PATH
  ferrumdock inspect-prepared PATH [--ferrum-identity]
  ferrumdock prepare-ligand-native (--sdf PATH [--sdf-version v2000|v3000] [--2d] | --smiles TEXT) --out-dir DIR [--seed N] [--scoring vina|vinardo|ad4] [--hydrogens keep|complete] [--observed-v2000-carbon-stereo] [--observed-v2000-phosphorus-stereo] [--cache-dir DIR] [--overwrite]
  ferrumdock prepare-receptor-native (--pdb PATH | --mmcif PATH) --out-dir DIR [--chains IDs] [--model N] [--altloc CHAR] [--drop-hetero | --allow-fixed-zinc | --allow-fixed-divalent-ions] [--his-state hie|hid|hip] [--termini charged|neutral-n] [--disulfides declared|infer] [--omit-incomplete-outside-box BOX_JSON] [--retain-edo-gol] [--retain-sulfate] [--retain-dms] [--model-gol-oh] [--retain-peg] [--scoring vina|vinardo|ad4] [--cache-dir DIR] [--overwrite]
  ferrumdock prepared-library build --smiles-file PATH --out DIR [--seed N] [--rows-per-shard N] [--shard-bytes N] [--prepare-workers N] | inspect DIR [--row ORDINAL] | verify DIR
  ferrumdock prepare-complex-native (--pdb PATH | --mmcif PATH) (--sdf PATH | --smiles TEXT) --out-dir DIR [receptor/ligand options] [--scoring vina|vinardo|ad4] [--cache-dir DIR] [--overwrite] [--json]
  ferrumdock inspect-input PATH [--format pdb|pdbqt|sdf|mmcif|xyz] [--policy strict|auto]
                        [--model N] [--chains A,B] [--json]
  ferrumdock score-complex --receptor PATH --ligand PATH [--mode direct|grid]
                        [--scoring vina|vinardo|ad4|ferrum-s0|ferrum-s1|ferrum-s2]
                        [--backend cpu|cuda] [--device-ordinal N] [--ferrum-features PATH] [--ferrum-s2-parameters PATH]
                        [--spacing ANGSTROM] [--center X,Y,Z] [--size X,Y,Z]
  ferrumdock score-complex --native --receptor GLYCINE.pdb --ligand LIGAND.sdf
                        [--scoring vina|vinardo] [--center X,Y,Z] [--size X,Y,Z]
  ferrumdock score-complex --ad4-maps PREFIX --ligand PATH
  ferrumdock minimize --receptor PATH --ligand PATH --out-dir DIR
  ferrumdock plan [--backend cpu|cuda] [--scoring vina|vinardo]
                  [--seed N] [--chains N] [--max-evaluations N]
  ferrumdock score-pair --distance ANGSTROM [--radius-a ANGSTROM]
                        [--radius-b ANGSTROM] [--hydrophobic] [--hbond]
  ferrumdock score-pair --distance ANGSTROM --xs-a TYPE --xs-b TYPE
  ferrumdock score-pair --ad4 --ad4-a TYPE --ad4-b TYPE --distance ANGSTROM
                        [--charge-a Q] [--charge-b Q]
  ferrumdock prepare-input --input PATH --role receptor|ligand
                        --adapter-exe PATH --adapter-version VER --out-dir DIR
                        [--adapter-arg ARG]... [--timeout-secs N] [--json]
  ferrumdock conformers --ligand-ensemble PATH --out-dir DIR [--count N] [--seed N]
  ferrumdock receptor-sidechains --receptor PATH --state-id ID --frame ID
                        --center X,Y,Z --size X,Y,Z --seed N --out-dir NEW
  ferrumdock demo [--max-iterations N]
";

const MINIMIZE_USAGE: &str = "  ferrumdock minimize --receptor PATH --ligand PATH --out-dir DIR
                        [--mode direct|grid] [--scoring vina|vinardo|ad4|ferrum-s0|ferrum-s1|ferrum-s2] [--backend cpu|cuda]
                        [--ferrum-features PATH] [--ferrum-s2-parameters PATH] [--device-ordinal N] [--optimizer opt00|opt01|opt02|opt03] [--local-evals N]
                        [--spacing ANGSTROM] [--box-json PATH | --center X,Y,Z --size X,Y,Z]
";

const DOCK_USAGE: &str = "  ferrumdock dock --receptor PATH --ligand PATH
                  (--box-json PATH | --center X,Y,Z --size X,Y,Z) --out-dir PATH
                  [--backend cpu|cuda] [--scoring vina|vinardo]
                  [--seed N] [--num-seeds N] [--seeds S1,S2,...]
                  [--parquet-dir NEW_DIR [--result-schema preview|v1]]
                  [--exhaustiveness N] [--num-modes N]
                  [--mc-steps N|auto] [--local-evals N|auto] [--cpu-threads N]
                  [--search-strategy mc|lga|csa] [--rmsd-metric direct|symmetry]
                  [--resident-csa | --resident-lga]
                  [--policy-preset legacy@1|resident-wide@1]
                  [--device-ordinal N] [--spacing ANGSTROM]
                  [--refine-direct none|rescore|minimize] [--refine-top-k N]
                  [--refine-scoring ferrum-s0|ferrum-s1|ferrum-s2] [--ferrum-features PATH]
                  [--ferrum-s2-parameters PATH]
                  [--restraints-json PATH] [--init-sampler random|halton] [--overwrite]
                  [--search-evaluation-budget N]
                  (search budget is for single-pair, single-seed CPU Vina or Vinardo MC only.
                   N is a positive search-only quota of at least --exhaustiveness)
  ferrumdock dock --scoring ad4 [--backend cpu|cuda] --receptor PATH --ligand PATH (--box-json PATH | --center X,Y,Z --size X,Y,Z) --out-dir NEW_DIR [--reference-ligand PATH]
                  (single-seed grid MC with opt00; no multi-seed, pocket-set, ensemble, resident or lga/csa)
  ferrumdock dock --backend cuda --scoring ferrum-s0 --receptor PATH --ligand PATH
                  (--box-json PATH | --center X,Y,Z --size X,Y,Z) --out-dir PATH
                  [--seed N] [--device-ordinal N]
                  [--exhaustiveness N] [--mc-steps N|auto] [--local-evals N|auto] [--num-modes N]
  ferrumdock dock --receptor PATH --ligand PATH (--pocket-set PATH | --pocket auto) --out-dir NEW_DIR
                  --exhaustiveness TOTAL_STARTS --mc-steps N --local-evals N
                  [--pocket-start-allocation equal|primary-weighted:ID]
                  [--seed N] [--num-modes N] [--spacing ANGSTROM] [--cpu-threads N]
  ferrumdock dock --receptor-ensemble PATH --ligand-ensemble PATH --out-dir DIR
                  --mc-steps N --local-evals N
                  --ensemble-max-proposals N --ensemble-max-evaluations N
                  [--ensemble-policy equal|adaptive] [--ensemble-starts N]
                  [--ensemble-stage1-starts N --ensemble-stage2-starts N
                   --ensemble-stage2-pairs N --ensemble-exploratory-pairs N]
                  [--backend cpu|cuda] [--device-ordinal N | --devices LIST]
                  [--spacing ANGSTROM] [--num-modes N] [--seed N] [--cpu-threads N]
                  [--ensemble-joint-refine]
";

const SCREEN_USAGE: &str = "  ferrumdock screen --manifest PATH --out-dir DIR [--backend cpu|cuda]
                  [--preset|--policy-preset legacy@1|resident-wide@1]
                  [--scoring vina|vinardo] [--search-strategy mc|lga|csa]
                  [--rmsd-metric direct|symmetry] [--seed N] [--exhaustiveness N] [--num-modes N]
                  [--mc-steps N|auto] [--local-evals N|auto] [--cpu-threads N]
                  [--spacing ANGSTROM] [--refine-direct none|rescore|minimize] [--refine-top-k N]
                  [--device-ordinal N | --devices N[,N...]]
                  [--host-budget-mib N] [--device-budget-mib N] [--profile-stages]
                  [--shard-index N --shard-count N] [--resume | --overwrite]
                  [--parquet-dir NEW_DIR [--result-schema preview|v1]] [--refine-scoring ferrum-s0]
  ferrumdock screen --merge-shards ROOT[,ROOT...] --out-dir DIR
";

const DOCK_DESCRIPTION: &str =
    "Dock prepared receptor and ligand inputs on the CPU (default) or CUDA.
Search defaults to Monte Carlo with random starts and DOF-scaled effort. The
runtime chooses the local solver and CUDA kernel mapping. Each run records its
optimizer and execution path in manifest.json. CUDA requires a driver and GPU.
--refine-direct optionally scores or minimizes retained poses with the declared
CPU direct objective after search. With --refine-direct rescore or minimize,
prepared-complex dock accepts --refine-scoring ferrum-s0, ferrum-s1, or ferrum-s2.
S1 requires --ferrum-features (fd-ferrum-features-v1). S2 requires
--ferrum-features (fd-ferrum-features-v2) and --ferrum-s2-parameters.
Ferrum refinement uses CPU FP64 and ranks by its physical energy.
--result-schema v1 writes canonical fd-result-v1 (--refine-direct none or
rescore, Vina/Vinardo; single seed, or CPU multi-seed with one task per seed
and per-seed ranks); the default preview schema is unchanged.
Multi-seed v1 requires --search-strategy mc and excludes --refine-top-k,
--restraints-json and search preconditioning.
--parquet-dir supports mixed-profile results for single-seed CPU grid search
with Ferrum S0 rescore, without --refine-top-k or --restraints-json.
--refine-top-k limits refinement to that many diverse poses.
--search-evaluation-budget N caps counted search work for one prepared pair.
It requires --backend cpu, --search-strategy mc, one seed and Vina or Vinardo.
N must be positive and at least --exhaustiveness. Direct refinement is counted
separately and is outside N. Dock rejects the flag with several incompatible
options. These include --parquet-dir, --pocket-set, ensemble inputs, resident
search, --refine-scoring, --policy-preset, --restraints-json and
--init-sampler halton. Search preconditioning is also incompatible. This list
is not exhaustive. Screen does not accept the flag.
--restraints-json adds CPU search restraints. --init-sampler halton uses a
seeded Halton cohort with one initialization attempt per start.
--resident-csa runs the native CUDA bank and local solver on 64-bit Linux.
Use --backend cuda --search-strategy csa --init-sampler halton with direct
RMSD. This path uses opt00. Each seed has its own bank and shares the grid.
--resident-lga runs CUDA LGA on 64-bit Linux using opt00 and direct RMSD.
Use --backend cuda --search-strategy lga --init-sampler halton. Each seed
has its own population and archive. The seeds share the receptor grid.
Double-ensemble docking uses the shared manifest box, Vina scoring, and one
chain per start. Independent CPU starts share a receptor grid and the available
CPU thread budget. CUDA --devices assigns whole receptor groups to devices.
Supply explicit MC and local budgets and the two request-wide caps.
Equal allocation uses --ensemble-starts. Adaptive allocation requires all
four stage quotas and selects which pairs advance after the broad stage.
Ensemble --backend selects grid search. Matched direct ranking runs on CPU.
--ensemble-joint-refine (CPU only, default off) refines the best rigid poses with
a bounded FP64 BFGS over the ligand and one mobile single-chi SER, CYS, THR or
VAL side chain. It writes joint-refinement.json and leaves the rigid output
unchanged; failed checks keep the rigid result.
";

const SCREEN_DESCRIPTION: &str =
    "Dock tasks from a prepared-input JSON manifest. Tasks reuse compatible receptor
grids. CUDA groups compatible tasks within the available workspace.
Single-device host-controlled CUDA MC with the default local solver
automatically packs an eligible mixed subset when that lowers the planned group
count. Per-task
manifests record the actual execution path. In the host budget, screen charges
selected resident vector capacities (input, prepared atoms, scoring sites and
geometry) plus estimated workspace and staging. Deferred and prefetched inputs,
other allocations, and process RSS fall outside that accounting.
--profile-stages adds summed intervals to batch_manifest.json for resident MC
candidate reconstruction and selection, grid pose records, artifact formatting
and publication (including hashes), run manifests, and output handoff. Fields
appear for measured stages only. Handoff intervals can overlap. Single-device
and CPU runs also report peak managed host charges in bytes.
Find per-task outputs under tasks/<task_id>/ and batch results in
batch_summary.tsv and batch_manifest.json. On Linux, use --resume to start a
journaled run or recover a matching run. --merge-shards combines completed
journaled shards in manifest order. On Linux, --parquet-dir writes a bounded
CPU result preview to a separate new directory. Use --refine-direct rescore
--refine-scoring ferrum-s0 for mixed-profile preview-2 with the full archive.
Parquet preview is available for fresh, unsharded runs.
--result-schema requires --parquet-dir; preview is the default. On Linux, v1
writes canonical fd-result-v1 for unsharded CPU Vina or Vinardo independent MC
(--search-strategy mc). It requires an explicit --refine-direct rescore and
accepts neither --refine-scoring nor --refine-top-k. With --parquet-dir,
--resume requires --result-schema v1; preview needs a fresh run. CUDA, shards,
--refine-direct none or minimize and non-MC search are unsupported with v1.
Canonical screen datasets cannot be exported. Exit 0 means all tasks completed,
exit 1 indicates an execution failure and exit 2 indicates a usage error.
";

const COMMAND_DESCRIPTIONS: &str = "status      Show implemented capabilities; does not probe CUDA hardware.
doctor      Inspect visible device capabilities. CPU-only skips the driver; --smoke checks one CUDA pair.
export      Write stored results from DATASET_DIR to a new file. --top-k N must be positive.
            Preview datasets export .sdf, .pdbqt or .tsv. Canonical fd-result-v1 datasets
            from dock --result-schema v1 export .tsv only. That path covers one chunk of
            dock tasks and writes the primary ranked results of each task. --top-k applies
            to each task separately. Canonical datasets have no SDF, PDBQT or screen export.
atom-types  List raw AD labels and explicit Vina XS parameters separately.
inspect-pdbqt  Inspect atom records only; does not validate molecular topology.
inspect-prepared  Import a .fdmol manifest with its PDBQT: validate the declared
            graph, torsion tree and provenance, and report assigned Vina XS types.
prepare-ligand-native  Prepare a SMILES or SDF ligand and write PDBQT, .fdmol and preparation.json.
prepared-library  Experimental: build, lazily reopen and verify a bounded native prepared SMILES library snapshot.
prepare-complex-native  Prepare a native receptor and ligand together (optional --cache-dir content-addressed reuse).
prepare-receptor-native  Prepare a PDB or mmCIF protein receptor with native Gasteiger charges and write PDBQT, .fdmol and preparation.json.
score-complex  Score the identity pose (input coordinates) of a prepared receptor
            and ligand (.fdmol paths) under vina, vinardo, ad4, ferrum-s0, ferrum-s1 or ferrum-s2. Default mode is
            direct. --spacing applies to grid mode only (default 0.375). Default
            box: centered on the ligand scoring-atom bounding box, with 4 angstrom
            margin on each side. Box penalty stiffness is 1000 kcal/(mol angstrom^2)
            (Vina/Vinardo; AD4 grid rejects out-of-grid queries). Direct mode
            rejects any evaluated pair of coincident atom centers. AD4 reports
            intermolecular + torsional entropy only and is not available in
            dock/screen. Direct CUDA supports AD4 and experimental FerrumScore
            S0. FerrumScore S2 runs on CPU with --ferrum-features PATH (v2) and --ferrum-s2-parameters PATH.
            S2 score-complex writes JSON by default or --format tsv. FerrumScore direct scoring accepts no grid or box options. ferrum-s1 adds hydrophobic,
            heavy-atom H-bond cone and screened formal-charge terms and requires
            --ferrum-features PATH (fd-ferrum-features-v1): every feature is declared by
            PDBQT serial, none is perceived, and pi stacking, cation-pi, halogen, metal
            and torsion-strain terms are not included.
            --native opts into prototype CPU direct vina/vinardo scoring for an
            explicit-H zwitterionic glycine PDB and a neutral acyclic 3D SDF with
            explicit H, C/O/H elements, and single bonds (alcohol/ether oxygens).
minimize    Minimize the input pose without searching. Default objective is direct
            and default optimizer/budget is opt00 with 128 local evaluations.
            Uses the same default box and grid spacing as score-complex.
            Writes poses.pdbqt, poses.sdf and manifest.json to a new run directory.
            See ferrumdock minimize --help for options.
plan        Validate and print a proposed docking configuration (design-only dry run;
            never executes docking — use dock or screen to run).
score-pair  Evaluate five analytic Vina pair terms on two explicitly typed sites.
            With --ad4, evaluate the AutoDock 4.2 empirical pair terms (vdw, hbond,
            elec, desolv) for two explicit AD4 types; --ad4 cannot be combined with
            --xs-*, --radius-*, --hydrophobic or --hbond. [--charge-a Q --charge-b Q]
            are partial charges in e and default to 0.0 e; they affect electrostatics
            and charge-dependent desolvation, and both applied values are printed
            (charges_e). score-pair uses the CPU. For a prepared molecular pose
            use score-complex --scoring ad4.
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
receptor-sidechains  Generate fixed-backbone members from a prepared receptor.
            See ferrumdock receptor-sidechains --help.
dock        Search a prepared complex or conformer ensemble. See ferrumdock dock --help.
screen      Dock a manifest of prepared tasks. See ferrumdock screen --help.

Prepared import requires externally declared chemistry; nothing is perceived.
inspect-pdbqt reads atom records only and does not infer connectivity or XS types.
dock and screen use analytic Vina/Vinardo-form pair terms (not upstream spline tables) and
do not claim full Vina/GNINA parity. Historical two-GPU static-shard validation of
screen --devices was recorded on 2026-12-10. Its limited paired results cover
one prepared Vina resident-MC workload, with two paired 32-task repeats on one node each of
2x RTX 5070 Ti and 2x RTX 4070 Ti SUPER. Broader workloads, other GPU types, sustained and
dynamic-schedule throughput and four-GPU scaling remain unqualified.
A separate single-GPU CR-06 cooperative optimizer check on RTX 4070 Ti SUPER failed and
is unresolved. Help and status do not probe hardware. External AI rescoring is out of scope;
classical direct rescoring and refinement remain available.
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

fn print_help(command: Option<&str>) {
    use Operation::*;
    let operations: &[Operation] = match command {
        Some("conformers") => {
            print!("{}", conformers::HELP);
            return;
        }
        Some("receptor-sidechains") => {
            print!("{}", receptor_sidechains::HELP);
            return;
        }
        Some("prepare-ligand-native") => {
            print!("{}", native_prepare::HELP);
            return;
        }
        Some("prepared-library") => {
            print!("{}", prepared_library::HELP);
            return;
        }
        Some("prepare-complex-native") => {
            print!("{}", native_prepare::COMPLEX_HELP);
            return;
        }
        Some("prepare-receptor-native") => {
            print!("{}", native_receptor_prepare::HELP);
            return;
        }
        Some("doctor") => {
            println!("ferrumdock doctor [--json] [--backend cpu|cuda] [--device-ordinal N] [--smoke]\nInspect visible CUDA devices without creating a context. --backend cpu skips discovery. --smoke runs a single pair on the selected visible ordinal (default 0).");
            return;
        }
        Some("dock") => {
            print!("{DOCK_USAGE}\n{DOCK_DESCRIPTION}");
            &[Dock, Ensemble]
        }
        Some("screen") => {
            print!("{SCREEN_USAGE}\n{SCREEN_DESCRIPTION}");
            &[Screen]
        }
        Some("score-complex") => {
            print!("{GENERAL_USAGE}\n{COMMAND_DESCRIPTIONS}");
            &[Score]
        }
        Some("minimize") => {
            print!("{MINIMIZE_USAGE}\nMinimize the supplied prepared pose. Defaults are CPU direct mode, opt00 and 128 local evaluations.\nExperimental CUDA AD4 requires --mode grid, opt00 and an explicit --local-evals cap.\n");
            &[Minimize]
        }
        _ => {
            print!("{GENERAL_USAGE}{DOCK_USAGE}{SCREEN_USAGE}\n{COMMAND_DESCRIPTIONS}");
            &[Score, Minimize, Dock, Screen, Ensemble, ResearchApi]
        }
    };
    println!("\nPrepared operation capabilities (operation, backend, objective, profiles)");
    for line in capability::descriptions(operations) {
        println!("{line}");
    }
}

fn dispatch(args: &[String]) -> Result<(), CliError> {
    let Some((command, rest)) = args.split_first() else {
        print_help(None);
        return Ok(());
    };
    if matches!(command.as_str(), "--help" | "-h" | "help") && rest.is_empty() {
        print_help(None);
        return Ok(());
    }
    if rest.len() == 1 {
        if matches!(rest[0].as_str(), "--help" | "-h") {
            print_help(Some(command));
            return Ok(());
        }
        if command == "help"
            && matches!(
                rest[0].as_str(),
                "dock" | "screen" | "score-complex" | "minimize" | "doctor" | "receptor-sidechains"
            )
        {
            print_help(Some(&rest[0]));
            return Ok(());
        }
    }
    match command.as_str() {
        "--version" if rest.is_empty() => {
            println!(
                "ferrumdock {} (reference bootstrap)",
                env!("CARGO_PKG_VERSION")
            );
            print_package_identity();
            Ok(())
        }
        "conformers" => conformers::run(rest),
        "prepare-ligand-native" => native_prepare::run(rest),
        "prepare-receptor-native" => native_receptor_prepare::run(rest),
        "prepare-complex-native" => native_prepare::run_complex(rest),
        "prepared-library" => prepared_library::run(rest),
        "receptor-sidechains" => receptor_sidechains::run(rest),
        "status" => status(rest),
        "doctor" => doctor::run(rest),
        "inspect-results" => {
            let [path] = rest else {
                return Err(CliError::usage("inspect-results requires DATASET_DIR"));
            };
            let summary = result_dataset::inspect(Path::new(path)).map_err(CliError::execution)?;
            println!("{summary}");
            Ok(())
        }
        "validate-results" => {
            let [path] = rest else {
                return Err(CliError::usage("validate-results requires DATASET_DIR"));
            };
            let count = result_dataset::validate(Path::new(path)).map_err(CliError::execution)?;
            println!("validated_poses = {count}");
            Ok(())
        }
        "export" => {
            let (root, flags) = rest
                .split_first()
                .ok_or_else(|| CliError::usage("export requires a dataset and --out path"))?;
            let opt = Options::parse(flags, &["--out", "--top-k"], &[])?;
            let out = opt
                .values
                .get("--out")
                .ok_or_else(|| CliError::usage("export requires --out path"))?;
            let top = usize::try_from(opt.unsigned("--top-k", u64::MAX, true)?)
                .map_err(CliError::execution)?;
            result_dataset::export(Path::new(root), Path::new(out), top)
                .map_err(CliError::execution)
        }
        "atom-types" => atom_types(rest),
        "inspect-pdbqt" => inspect_pdbqt(rest),
        "inspect-prepared" => inspect_prepared(rest),
        "inspect-input" => {
            inspect_input::run(rest).map_err(|(code, message)| CliError { code, message })
        }
        "prepare-input" => {
            prepare_input::run(rest).map_err(|(code, message)| CliError { code, message })
        }
        "screen" => screen::run(rest).map_err(|(code, message)| CliError { code, message }),
        "score-complex" => score_complex(rest),
        "minimize" => minimize_cmd::run(rest),
        "plan" => plan(rest),
        "score-pair" => score_pair(rest),
        "demo" => demo(rest),
        "dock" => dock::run(rest).map_err(|(code, message)| CliError { code, message }),
        _ => Err(CliError::usage(format!(
            "unknown command '{command}'; use --help"
        ))),
    }
}

fn print_package_identity() {
    if let (Some(revision), Some(dirty)) = (
        option_env!("FD_BUILD_REVISION"),
        option_env!("FD_PACKAGE_DIRTY"),
    ) {
        println!("build_revision = {revision}\nbuild_dirty = {dirty}");
    }
}

fn status(args: &[String]) -> Result<(), CliError> {
    let options = Options::parse(args, &[], &["--json"])?;
    if options.switches.contains("--json") {
        println!("{}", capability::to_json());
        return Ok(());
    }
    let cuda = fd_cuda::status();
    println!("FerrumDock: experimental empirical docking CLI");
    if option_env!("FD_PACKAGE_DIRTY").is_some() {
        println!("version = {}", env!("CARGO_PKG_VERSION"));
        print_package_identity();
    }
    println!("CPU analytic Vina pair terms + Cartesian derivatives: available");
    println!("CPU generic BFGS / L-BFGS / cautious L-BFGS / ADADELTA: available");
    println!("PDBQT atom-record inspection / explicit AD and XS type registry: available");
    println!("Prepared-molecule import (.fdmol + PDBQT, declared chemistry only): available");
    println!("Contextual AD4 -> Vina XS typing from a declared graph: available");
    println!("SE(3)-torsion kinematics and LocalChart: available");
    println!("Molecular scoring / grids: available");
    println!("CPU grid MC + local molecular docking (opt00..opt03): available");
    #[cfg(target_os = "linux")]
    println!("Single-seed dock Parquet: preview-1 and CPU Vina/Vinardo search with --refine-direct rescore --refine-scoring ferrum-s0 (preview-2)");
    #[cfg(target_os = "linux")]
    println!("Multi-task screen Parquet preview (screen --parquet-dir): available");
    #[cfg(target_os = "linux")]
    println!("Canonical fd-result-v1 TSV export (export DATASET_DIR --out NEW.tsv [--top-k N]): available for one chunk of dock tasks with primary ranked results per task (N is positive and applies per task). Canonical datasets have no SDF, PDBQT or screen export");
    #[cfg(target_os = "linux")]
    println!("Canonical fd-result-v1 dock (dock --parquet-dir NEW_DIR --result-schema v1): available for single-seed Vina/Vinardo dock and CPU multi-seed independent MC (--seeds or --num-seeds), with --refine-direct none|rescore. Multi-seed excludes --refine-top-k, --restraints-json and search preconditioning. Preview remains the default");
    #[cfg(target_os = "linux")]
    println!("Canonical fd-result-v1 screen (screen --parquet-dir NEW_DIR --result-schema v1): available for unsharded CPU Vina/Vinardo independent MC (--search-strategy mc) with explicit --refine-direct rescore, without --refine-scoring or --refine-top-k. With --parquet-dir, --resume requires v1. Preview remains the default and needs a fresh run");
    println!("CPU Independent MC search budget (dock --search-evaluation-budget N): available for a single-pair, single-seed CPU Vina/Vinardo MC dock. N is a positive search-only quota of at least --exhaustiveness. Direct refinement is counted separately. Not combined with --parquet-dir");
    println!(
        "CUDA grid build and batched local solvers (--backend cuda): {} ({})",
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
    println!("CUDA local kernel mapping: selected internally and recorded per run");
    println!("Vinardo scoring profile (--scoring vinardo): available");
    println!(
        "FerrumScore S0 (score-complex --scoring ferrum-s0): experimental CPU direct reference and CUDA direct evaluator"
    );
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    println!(
        "Resident CUDA FerrumScore S0 MC (dock --backend cuda --scoring ferrum-s0 --resident-mc): experimental direct docking"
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
    println!("Native ligand preparation (prepare-ligand-native): SMILES and SDF to PDBQT and .fdmol; preparation report schema ferrumdock-native-ligand-preparation-v1");
    println!("Native receptor preparation (prepare-receptor-native): PDB and mmCIF standard protein with Gasteiger-Marsili charges to PDBQT and .fdmol; preparation report schema ferrumdock-native-receptor-preparation-v1");
    println!("Native complex preparation (prepare-complex-native): one PDB or mmCIF protein receptor and one SDF or SMILES ligand to separate PDBQT and .fdmol files. Report schema ferrumdock-native-complex-preparation-v1");
    println!("Native preparation coverage: only supported chemistry is accepted and other input is rejected. These prepared inputs are separate from the restricted raw score-complex --native prototype");
    println!("Native receptor retention options (prepare-receptor-native and prepare-complex-native, off by default): --allow-fixed-zinc or --allow-fixed-divalent-ions, --retain-edo-gol, --retain-sulfate, --retain-dms, --model-gol-oh and --retain-peg. PDB input with vina or vinardo scoring only, and not with --drop-hetero");
    println!("Native V2000 observed stereo (prepare-ligand-native and prepare-complex-native, off by default): 3D V2000 SDF only. --observed-v2000-carbon-stereo covers coordinate-confirmed neutral carbon parity. --observed-v2000-phosphorus-stereo covers neutral all-oxygen P(V) parity and also requires explicit hydrogens, --hydrogens keep and vina or vinardo scoring");
    println!("Native preparation cache (--cache-dir DIR on all three native preparation commands, off by default): verified content-addressed reuse of each prepared molecule");
    println!("Native preparation prototype (score-complex --native): restricted explicit-H GLY PDB and 3D SDF, CPU direct Vina/Vinardo");
    println!("Native prepared receptor side-chain members (receptor-sidechains): experimental CPU generation");
    println!("Direct-sum pose refinement (dock/screen --refine-direct none|rescore|minimize [--refine-top-k N]): available");
    println!("Dock initialization: random or seeded Halton (CPU and CUDA MC); CPU search supports distance restraints and diagonal preconditioning");
    println!("Search strategies (--search-strategy mc|lga|csa) and symmetry RMSD (--rmsd-metric symmetry): available");
    println!("CUDA screen: shared-grid batching for compatible mixed ligands");
    println!("CUDA screen grouping: single-device host-controlled MC with the default local solver automatically packs an eligible mixed subset when the planned group count falls");
    println!("CUDA population diversity: direct-RMSD CSA bank and LGA archive decisions with host-controlled rounds");
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    println!("Resident CUDA CSA (dock --resident-csa): experimental Vina/Vinardo opt00 with seeded Halton starts and direct RMSD");
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    println!("Resident CUDA LGA (dock --resident-lga): experimental Vina/Vinardo opt00 with seeded Halton starts and direct RMSD");
    println!("CPU dock/screen evaluators reuse validated systems and receptor grids (prepared evaluators): available");
    println!("AutoDock 4.2 pair scoring (score-pair --ad4): available (CPU pair reference only)");
    println!("CUDA AD4 analytic grids and opt00 grid minimization (minimize --backend cuda --mode grid --scoring ad4): experimental");
    println!(
        "Device list validation and multi-device shard runtime (screen --devices): available (one thread-owned CUDA session per ordinal; historical two-GPU static-shard validation recorded; hardware not probed)"
    );
    println!(
        "Screen scheduler: bounded prepared-input and output workers with nominal memory budgets"
    );
    println!("CPU FP64 fixed-atom opt00 conformer minimization and sample-relative GeometryModel energies (minimize_geometry_fixed, relative_energy): library-only");
    println!("CPU FP64 joint two-sidechain oracle (JointSidechainOracle new_groups): library-only. The dock --ensemble-joint-refine CLI stays CPU one-sidechain and counts attempted optimizer and oracle evaluations on rejected rows");
    println!("Automatic pocket proposal (dock --pocket auto): opt-in CPU Vina for 1 to 8 bounded enclosed receptor cavities with explicit MC start allocation");
    println!("CPU reference steric-cooperative-v1 search (run_steric_cooperative): library-only 16-slot soft-to-hard bank promotion within the bank cap");
    println!(
        "CUDA backend build status: implemented={}, reason=\"{}\"",
        cuda.implemented, cuda.reason
    );
    for line in capability::descriptions(&[
        Operation::Score,
        Operation::Minimize,
        Operation::Dock,
        Operation::Screen,
        Operation::Ensemble,
        Operation::ResearchApi,
    ]) {
        println!("{line}");
    }
    println!("CUDA hardware probed by status: {}", cuda.hardware_probed);
    println!("Project license (D-015): {}", env!("CARGO_PKG_LICENSE"));
    println!(
        "Open gaps: sustained/dynamic and four-GPU runtime qualification; upstream Vina spline tables; AD4 screening and multi-seed or resident AD4 docking; FerrumScore S1/S2 CUDA and S0 screening; release qualification (FD-013), plus CUDA-resident cooperative policy and two-sidechain CLI, and full PB2 cohort qualification of native preparation"
    );
    #[cfg(target_os = "linux")]
    println!("Canonical fd-result-v1 gaps: CUDA screen and CUDA multi-seed dock; LGA/CSA multi-seed dock and non-MC screen; sharded screen; screen --refine-direct none|minimize, --refine-top-k and --refine-scoring; minimize and Ferrum refinement; ensemble, score and minimize result adapters; multi-chunk datasets; SDF, PDBQT and screen export; default-schema cutover. Supported paths stay limited: dock with --refine-direct none has no final geometry check, and screen resume recovery is tested only at named journal checkpoints");
    println!(
        "Unresolved historical check: CR-06 1hsg batch=16 aggregate mean-energy gate failed in a recorded run on RTX 4070 Ti SUPER at 3ff0aa7 and remains unresolved on that device"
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
    let path = match args {
        [path] if !path.starts_with('-') => path,
        [path, flag] if !path.starts_with('-') && flag == "--ferrum-identity" => {
            let molecule = load_molecule(path)?;
            println!("{}", fd_chem::ferrum::molecule_identity(&molecule));
            return Ok(());
        }
        _ => return Err(CliError::usage(
            "inspect-prepared requires one .fdmol manifest PATH and optionally --ferrum-identity",
        )),
    };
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
    let mut options = Options::parse(
        args,
        &[
            "--receptor",
            "--ad4-maps",
            "--ligand",
            "--mode",
            "--backend",
            "--device-ordinal",
            "--scoring",
            "--spacing",
            "--center",
            "--size",
            "--ferrum-features",
            "--ferrum-s2-parameters",
            "--format",
        ],
        &["--native"],
    )?;
    if options.values.contains_key("--ad4-maps") {
        options
            .values
            .entry("--scoring".to_string())
            .or_insert_with(|| "ad4".to_string());
        options
            .values
            .entry("--mode".to_string())
            .or_insert_with(|| "grid".to_string());
    }
    let path = |key: &str| {
        options
            .values
            .get(key)
            .ok_or_else(|| CliError::usage(format!("score-complex requires {key} PATH")))
    };
    let ligand_path = path("--ligand")?;
    let mode = options.choice("--mode", "direct", &["direct", "grid"])?;
    let scoring = options.choice(
        "--scoring",
        "vina",
        &[
            "vina",
            "vinardo",
            "ad4",
            "ferrum-s0",
            "ferrum-s1",
            "ferrum-s2",
        ],
    )?;
    let native = options.switches.contains("--native");
    if native
        && (!matches!(scoring, "vina" | "vinardo")
            || mode != "direct"
            || options.value("--backend", "cpu") != "cpu"
            || options.values.contains_key("--ad4-maps"))
    {
        return Err(CliError::usage(
            "--native requires CPU direct vina or vinardo scoring",
        ));
    }
    let profile: Profile = scoring.parse().map_err(CliError::usage)?;
    let (resolved, ordinal) = resolve_pose_operation(&options, Operation::Score, profile)?;
    let features = options.values.get("--ferrum-features");
    if features.is_some() && !matches!(scoring, "ferrum-s1" | "ferrum-s2") {
        return Err(CliError::usage(
            "--ferrum-features applies only to --scoring ferrum-s1 or ferrum-s2",
        ));
    }
    if scoring != "ferrum-s2"
        && ["--format", "--ferrum-s2-parameters"]
            .iter()
            .any(|k| options.values.contains_key(*k))
    {
        return Err(CliError::usage(
            "--format and --ferrum-s2-parameters apply only to ferrum-s2",
        ));
    }
    if let Some(prefix) = options.values.get("--ad4-maps") {
        if scoring != "ad4" || mode != "grid" || resolved.request.backend != Backend::Cpu {
            return Err(CliError::usage("--ad4-maps requires CPU grid AD4 scoring"));
        }
        if ["--spacing", "--receptor"]
            .iter()
            .any(|k| options.values.contains_key(*k))
        {
            return Err(CliError::usage(
                "--ad4-maps supplies the receptor potential and its fixed grid spacing",
            ));
        }
        return ad4_maps::score(
            prefix,
            &load_molecule(ligand_path)?,
            options.triple("--center")?,
            options.triple("--size")?,
        );
    }
    let receptor_path = path("--receptor")?;
    if scoring == "ferrum-s2" {
        if ["--center", "--size", "--spacing"]
            .iter()
            .any(|k| options.values.contains_key(*k))
        {
            return Err(CliError::usage(
                "ferrum-s2 direct scoring accepts no box or grid options",
            ));
        }
        let features = path("--ferrum-features")?;
        let parameters = path("--ferrum-s2-parameters")?;
        let format = options.choice("--format", "json", &["json", "tsv"])?;
        return ferrum_cmd::score_s2(
            &load_molecule(receptor_path)?,
            &load_molecule(ligand_path)?,
            features,
            parameters,
            format,
        );
    }
    if scoring == "ferrum-s1" {
        if ["--spacing", "--center", "--size"]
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
        if ["--spacing", "--center", "--size"]
            .iter()
            .any(|key| options.values.contains_key(*key))
        {
            return Err(CliError::usage(
                "ferrum-s0 supports direct physical scoring only, without grid or box options",
            ));
        }
        let receptor = load_molecule(receptor_path)?;
        let ligand = load_molecule(ligand_path)?;
        return ferrum_cmd::score(
            &receptor,
            &ligand,
            (resolved.request.backend == Backend::Cuda).then_some(ordinal),
        );
    }
    if mode == "direct" && options.values.contains_key("--spacing") {
        return Err(CliError::usage("--spacing applies only to --mode grid"));
    }
    let spacing = options.positive_float("--spacing", DEFAULT_GRID_SPACING)?;
    let center = options.triple("--center")?;
    let size = options.triple("--size")?;

    let geometry = ScoreGeometry {
        spacing,
        center,
        size,
    };
    if native {
        let (receptor, ligand) = prepare_input::load_native_score_pair(receptor_path, ligand_path)
            .map_err(|(code, message)| CliError { code, message })?;
        return score_analytic(&receptor, &ligand, resolved, ordinal, geometry, true);
    }
    let receptor = load_molecule(receptor_path)?;
    let ligand = load_molecule(ligand_path)?;
    if scoring == "ad4" {
        return score_complex_ad4(
            &receptor,
            &ligand,
            mode,
            spacing,
            center,
            size,
            (resolved.request.backend == Backend::Cuda).then_some(ordinal),
        );
    }
    score_analytic(&receptor, &ligand, resolved, ordinal, geometry, false)
}

struct ScoreGeometry {
    spacing: f64,
    center: Option<Vec3>,
    size: Option<Vec3>,
}

fn score_analytic(
    receptor: &PreparedMolecule<impl PreparedAtomCoordinates>,
    ligand: &PreparedMolecule<impl PreparedAtomCoordinates>,
    resolved: capability::Resolved,
    ordinal: i32,
    geometry: ScoreGeometry,
    native: bool,
) -> Result<(), CliError> {
    let scoring = resolved.request.profile.label();
    let mode = resolved.request.mode.label();
    let profile = resolved
        .request
        .profile
        .analytic()
        .expect("scoring mode is analytic");
    let ScoreGeometry {
        spacing,
        center,
        size,
    } = geometry;
    let system = build_pose_system(receptor, ligand, profile, center, size)?;
    let search_box = system.search_box;
    let pose = Pose::identity(ligand.active_torsion_count);
    let mut grid_nodes = None;
    let breakdown = match (resolved.request.backend, resolved.request.mode) {
        (Backend::Cpu, ObjectiveMode::Direct) => {
            system
                .evaluate_direct(&pose)
                .map_err(CliError::execution)?
                .breakdown
        }
        (Backend::Cpu, ObjectiveMode::Grid) => {
            let grid = build_cpu_pose_grid(&system, receptor, spacing)?;
            grid_nodes = Some(grid.node_counts());
            system
                .evaluate_grid(&grid, &pose)
                .map_err(CliError::execution)?
                .breakdown
        }
        (Backend::Cuda, ObjectiveMode::Grid) => {
            let session = fd_cuda::CudaSession::new(ordinal).map_err(CliError::execution)?;
            let (grid, nodes, _) = build_cuda_grid(&session, &system, spacing, profile)
                .map_err(|(code, message)| CliError { code, message })?;
            grid_nodes = Some(nodes);
            cuda_pose_breakdown(&system, &grid, &pose)?
        }
        (Backend::Cuda, ObjectiveMode::Direct) => {
            let session = fd_cuda::CudaSession::new(ordinal).map_err(CliError::execution)?;
            let values = fd_cli::cuda_runtime::score_direct_poses(
                &session,
                &system,
                std::slice::from_ref(&pose),
            )
            .map_err(|(code, message)| CliError { code, message })?;
            cuda_energy_breakdown(&values, EvaluationMode::Direct)?
        }
    };
    let score = report_score(
        &breakdown,
        ReportingMode::ScoreOnly,
        torsion_accounting(ligand),
        profile_for(profile).rotor_weight(),
    )
    .map_err(CliError::execution)?;

    if resolved.request.backend == Backend::Cuda {
        println!("CUDA fixed-pose {mode} scoring");
        println!("backend = cuda");
        println!("precision = fp32");
        println!("device_ordinal = {ordinal}");
        println!("ptx_source = {}", dock::CUDA_PTX_SOURCE);
        println!("ptx_sha256 = {}", fd_cuda::grid_ptx_sha256());
        println!(
            "kernel_mapping = {}",
            if mode == "grid" {
                "thread-per-pose"
            } else {
                "block-per-pose"
            }
        );
        println!("energy_only_evaluations = 1");
        println!("local_optimizer_evaluations = 0");
        println!("local_optimizer_iterations = 0");
    } else {
        println!("CPU molecular scoring reference — not docking or an established Vina affinity");
    }
    if native {
        println!("preparation = {}", receptor.provenance.preparation_version);
        println!(
            "receptor_preparation_policy = {}",
            receptor.provenance.preparation_options
        );
        println!(
            "ligand_torsion_policy = {}",
            ligand.provenance.preparation_options
        );
        println!(
            "receptor_source_sha256 = {}",
            receptor.provenance.input_sha256
        );
        println!("ligand_source_sha256 = {}", ligand.provenance.input_sha256);
        println!("partial_charges = unavailable");
    }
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
    if resolved.request.backend == Backend::Cuda {
        println!("No pose was searched or optimized.");
    } else {
        println!("No pose was searched or optimized. CUDA is not used.");
    }
    Ok(())
}

fn resolve_pose_operation(
    options: &Options,
    operation: Operation,
    profile: Profile,
) -> Result<(capability::Resolved, i32), CliError> {
    let backend = options
        .choice("--backend", "cpu", &["cpu", "cuda"])?
        .parse()
        .map_err(CliError::usage)?;
    let mode = options
        .choice("--mode", "direct", &["direct", "grid"])?
        .parse()
        .map_err(CliError::usage)?;
    let resolved = capability::resolve(capability::Request {
        operation,
        mode,
        backend,
        profile,
    })
    .map_err(|error| CliError::usage(error.to_string()))?;
    let ordinal = match options.values.get("--device-ordinal") {
        None => 0,
        Some(raw) if backend == Backend::Cuda => raw
            .parse::<i32>()
            .ok()
            .filter(|&ordinal| ordinal >= 0)
            .ok_or_else(|| CliError::usage("--device-ordinal requires a non-negative integer"))?,
        Some(_) => {
            return Err(CliError::usage(
                "--device-ordinal applies only to --backend cuda",
            ))
        }
    };
    Ok((resolved, ordinal))
}

fn build_pose_system(
    receptor: &PreparedMolecule<impl PreparedAtomCoordinates>,
    ligand: &PreparedMolecule<impl PreparedAtomCoordinates>,
    profile: ScoringProfileId,
    center: Option<Vec3>,
    size: Option<Vec3>,
) -> Result<MolecularSystem, CliError> {
    let search_box = ligand_search_box(ligand, center, size)?;
    build_molecular_system_with_profile(
        receptor,
        ligand,
        search_box,
        VinaPairScorer::for_profile(profile),
        profile,
    )
    .map_err(|error| CliError::usage(error.to_string()))
}

fn ligand_search_box(
    ligand: &PreparedMolecule<impl PreparedAtomCoordinates>,
    center: Option<Vec3>,
    size: Option<Vec3>,
) -> Result<SearchBox, CliError> {
    let (low, high) = ligand
        .to_scoring_sites()
        .iter()
        .map(|&(index, _)| ligand.atoms[index].raw.position_angstrom())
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
    SearchBox::new(
        center.unwrap_or_else(|| (low + high) * 0.5),
        size.unwrap_or_else(|| high - low + Vec3::new(margin, margin, margin)),
    )
    .map_err(|error| CliError::usage(format!("invalid search box: {error}")))
}

fn build_cpu_pose_grid(
    system: &MolecularSystem,
    receptor: &PreparedMolecule<impl PreparedAtomCoordinates>,
    spacing: f64,
) -> Result<ReceptorGrid, CliError> {
    ReceptorGrid::build_with_profile(
        system,
        &receptor.provenance.input_sha256,
        &receptor.provenance.typing_policy,
        spacing,
        system.scoring_profile(),
    )
    .map_err(CliError::execution)
}

fn torsion_accounting(
    ligand: &PreparedMolecule<impl PreparedAtomCoordinates>,
) -> TorsionAccounting {
    TorsionAccounting {
        vina_effective_torsions: ligand.vina_effective_torsions,
        active_torsion_count: ligand.active_torsion_count,
        reported_torsdof: ligand.reported_torsdof,
    }
}

fn cuda_pose_breakdown(
    system: &MolecularSystem,
    grid: &fd_cuda::GpuReceptorGrid,
    pose: &Pose,
) -> Result<EnergyBreakdown, CliError> {
    let batch = score_grid_poses(system, grid, std::slice::from_ref(pose))
        .map_err(|(code, message)| CliError { code, message })?;
    cuda_energy_breakdown(&batch.outputs, EvaluationMode::Grid)
}

fn cuda_energy_breakdown(
    outputs: &[fd_cuda::FdPoseEnergyGradOutF32],
    evaluation_mode: EvaluationMode,
) -> Result<EnergyBreakdown, CliError> {
    let [energy] = outputs else {
        return Err(CliError::execution("CUDA pose result count mismatch"));
    };
    if energy.status != 0 {
        return Err(CliError::execution(
            "CUDA fixed-pose evaluation encountered a singular pair",
        ));
    }
    Ok(EnergyBreakdown {
        intermolecular: f64::from(energy.inter_energy),
        intramolecular: f64::from(energy.intra_energy),
        box_penalty: f64::from(energy.box_penalty),
        constraint_penalty: 0.0,
        search_objective: f64::from(energy.total_energy),
        evaluation_mode,
    })
}

fn extract_ad4_sites(molecule: &PreparedMolecule, role: &str) -> Result<Vec<Ad4Site>, CliError> {
    fd_chem::ad4::validate_prepared_charge_domain(molecule)
        .map_err(|error| CliError::usage(format!("{role}: {error}")))?;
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
    cuda_ordinal: Option<i32>,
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
    let mut gpu_intra = None;
    let intermolecular = if let Some(ordinal) = cuda_ordinal {
        let session = fd_cuda::CudaSession::new(ordinal).map_err(CliError::execution)?;
        let (intra_pairs, _) = fd_chem::ad4::ligand_topology(ligand);
        let evaluated = fd_cuda::ad4::evaluate_direct(
            &session,
            &receptor_sites,
            &ligand_sites,
            &intra_pairs,
            &profile,
        )
        .map_err(CliError::execution)?;
        let weighted = |t: Ad4Terms| Ad4Terms {
            vdw: t.vdw * weights.vdw,
            hbond: t.hbond * weights.hbond,
            elec: t.elec * weights.elec,
            desolv: t.desolv * weights.desolv,
        };
        let sum = |t: Ad4Terms| t.vdw + t.hbond + t.elec + t.desolv;
        let inter = weighted(evaluated.inter);
        direct_terms = Some((evaluated.inter, inter));
        gpu_intra = Some((sum(weighted(evaluated.intra)), intra_pairs.len()));
        sum(inter)
    } else if mode == "grid" {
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

    if let Some(ordinal) = cuda_ordinal {
        println!("CUDA analytic radial AD4 direct scoring");
        println!("backend = cuda");
        println!("device_ordinal = {ordinal}");
        println!("precision = fp32 (fp64 host component sums)");
        println!("ptx_source = {}", dock::CUDA_PTX_SOURCE);
        println!("ptx_sha256 = {}", fd_cuda::grid_ptx_sha256());
        println!("joint_evaluations = 1");
        println!("local_optimizer_evaluations = 0");
    } else {
        println!("CPU AutoDock 4.2 molecular scoring reference — not docking or full AutoDock 4.2 parity");
    }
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
    if let Some((intra, pairs)) = gpu_intra {
        println!("intramolecular_pairs = {pairs}");
        println!("intramolecular_ad4_kcal_mol = {intra:.12}");
        println!("The reported AD4 score uses the intermolecular sum plus torsional entropy.");
        return Ok(());
    }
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
    capability::resolve(capability::Request {
        operation: Operation::Dock,
        mode: ObjectiveMode::Grid,
        backend: backend.parse().map_err(CliError::usage)?,
        profile: scoring.parse().map_err(CliError::usage)?,
    })
    .map_err(|error| CliError::usage(error.to_string()))?;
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
    if !options.values.contains_key("--optimizer") {
        println!("optimizer = auto (resolved during ligand preparation)");
    } else if canonical_optimizer == optimizer {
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

fn unknown_option(key: &str, removed: &[(&str, &str)]) -> String {
    let message = format!("unknown option '{key}'; use --help");
    match removed.iter().find(|(old, _)| *old == key) {
        Some((_, replacement)) => format!("{message}\nHint: use {replacement} instead."),
        None => message,
    }
}

#[derive(Default)]
struct Options {
    values: BTreeMap<String, String>,
    switches: BTreeSet<String>,
}

impl Options {
    fn parse(args: &[String], valued: &[&str], switches: &[&str]) -> Result<Self, CliError> {
        Self::parse_with_removed(args, valued, switches, &[])
    }

    fn parse_with_removed(
        args: &[String],
        valued: &[&str],
        switches: &[&str],
        removed: &[(&str, &str)],
    ) -> Result<Self, CliError> {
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
                return Err(CliError::usage(unknown_option(key, removed)));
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
