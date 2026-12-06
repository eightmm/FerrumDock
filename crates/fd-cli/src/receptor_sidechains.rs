//! Publish rigid same-state receptor members through the existing ensemble format.
use crate::manifest::json_escape;
use crate::writer::format_pdbqt_atom_line;
use crate::{CliError, Options};
use fd_chem::ensemble::{
    load_receptor_ensemble, MAX_ENSEMBLE_ATOM_RECORDS, MAX_ENSEMBLE_BONDED_EXCLUSIONS,
    MAX_ENSEMBLE_MANIFEST_BYTES, MAX_ENSEMBLE_REMARKS, MAX_ENSEMBLE_REMARK_BYTES,
    MAX_ENSEMBLE_SNAPSHOT_BYTES, MAX_MEMBER_MANIFEST_BYTES,
};
use fd_chem::molecule::PreparedSnapshot;
use fd_chem::sidechains::{
    generate, load_sidechain_receptor, Generation, Member, ATTRIBUTION, LIBRARY_ID,
    LIBRARY_LICENSE, LIBRARY_SHA256SUMS,
};
use fd_chem::{parse_atom_record, sha256_hex, PreparedMolecule};
use fd_core::Vec3;
use fd_scoring::SearchBox;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};

pub(super) const HELP: &str =
    "ferrumdock receptor-sidechains --receptor PATH --state-id ID --frame ID
                            --center X,Y,Z --size X,Y,Z --seed N --out-dir NEW
Generate rigid side-chain members from one prepared receptor (.fdmol) with an
authoritative bond graph and resolved alternate locations. The box uses
angstrom coordinates and full edge lengths.
The CPU generator retains the input and up to seven distinct alternatives.
Writes receptor.fdensemble and generation.json in a new directory. Use
receptor.fdensemble with a prepared ligand ensemble in the same frame and box.
";

const GENERATOR: &str = "sc0-coupled-rotamer-v1";
const SCHEMA: &str = "fd-receptor-sidechains-v1";
const MANIFEST: &str = "receptor.fdensemble";
const STAGED_MANIFEST: &str = ".validation.fdensemble";
const MAX_MEMBERS: usize = 8;
const MAX_RESIDUES: usize = 8;
const MAX_TRIALS: usize = 128;
const COMPONENT_ROUNDING_ANGSTROM: f64 = 0.0005 + 1e-9;

pub(super) fn run(args: &[String]) -> Result<(), CliError> {
    let opts = Options::parse(
        args,
        &[
            "--receptor",
            "--state-id",
            "--frame",
            "--center",
            "--size",
            "--seed",
            "--out-dir",
        ],
        &[],
    )?;
    let required = |name: &str| {
        opts.values
            .get(name)
            .map(String::as_str)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| CliError::usage(format!("receptor-sidechains requires {name}")))
    };
    let input = Path::new(required("--receptor")?);
    let out_dir = Path::new(required("--out-dir")?);
    let state = ensemble_id(required("--state-id")?, "--state-id")?;
    let frame = ensemble_id(required("--frame")?, "--frame")?;
    required("--seed")?;
    let seed = opts.unsigned("--seed", 0, false)?;
    let triple = |flag| {
        required(flag)?;
        opts.triple(flag)?
            .ok_or_else(|| CliError::usage(format!("missing {flag}")))
    };
    let search_box = SearchBox::new(triple("--center")?, triple("--size")?)
        .map_err(|e| CliError::usage(format!("invalid --center or --size: {e}")))?;
    let low = search_box.min_corner();
    let high = search_box.max_corner();
    if low.x >= high.x || low.y >= high.y || low.z >= high.z {
        return Err(CliError::usage(
            "--center and --size collapse a box edge at f64 precision",
        ));
    }
    let mut output = Output::reserve(out_dir)?;
    let source = load_sidechain_receptor(input).map_err(CliError::execution)?;
    if let Some(atom) = source
        .molecule
        .atoms
        .iter()
        .find(|atom| atom.raw.raw_record.as_bytes()[16] != b' ')
    {
        return Err(CliError::execution(format!(
            "receptor atom {} has an unresolved alternate location; prepare a single location before generating an ensemble",
            atom.raw.serial
        )));
    }
    let gen = generate(&source.molecule, search_box.center, search_box.size, seed)
        .map_err(CliError::execution)?;

    let reference = gen
        .members
        .first()
        .filter(|member| member.ordinal == 0)
        .ok_or_else(|| CliError::execution("generator did not return the input member first"))?;
    let num_members = gen.members.len();
    if num_members > MAX_MEMBERS
        || gen.selected.len() > MAX_RESIDUES
        || gen.trials.len() > MAX_TRIALS
    {
        return Err(CliError::execution(
            "side-chain generator exceeded its work or member limits",
        ));
    }
    if reference.positions.len() != source.molecule.atoms.len()
        || reference
            .positions
            .iter()
            .zip(&source.molecule.atoms)
            .any(|(&pos, atom)| pos != atom.raw.position_angstrom)
    {
        return Err(CliError::execution(
            "side-chain generator changed the input member",
        ));
    }

    let pdbqt_text = std::str::from_utf8(&source.pdbqt_bytes).map_err(CliError::execution)?;
    let sidecar_text = std::str::from_utf8(&source.manifest_bytes).map_err(CliError::execution)?;
    let c = search_box.center;
    let s = search_box.size;
    let mut manifest = format!(
        "fdensemble-v1\nrole=receptor\nstate_id={state}\nreference=input\nframe={frame}\ncenter={},{},{}\nsize={},{},{}\n",
        c.x, c.y, c.z, s.x, s.y, s.z,
    );
    let mut seen = BTreeSet::new();
    let mut expected = BTreeMap::new();
    let mut mobile = BTreeSet::new();
    let mut members = Vec::with_capacity(num_members);
    let mut duplicates = Vec::new();
    let mut omitted = Vec::new();
    let mut prefix_limit = None;
    let mut budget = EnsembleBudget::new(&source.molecule, manifest.len());
    for member in &gen.members {
        let ordinal = member.ordinal;
        if let Some(limit) = prefix_limit {
            omitted.push((ordinal, limit));
            continue;
        }
        let id = if ordinal == 0 {
            "input".to_owned()
        } else {
            format!("trial-{ordinal:03}")
        };
        let (pdbqt, moved) =
            serialize_coordinates(pdbqt_text, &source.molecule, &member.positions)?;
        let pdbqt_digest = sha256_hex(pdbqt.as_bytes());
        if !seen.insert(pdbqt_digest.clone()) {
            duplicates.push(ordinal);
            continue;
        }
        let mut pdbqt_name = format!("{id}.pdbqt");
        let sidecar_name = format!("{id}.fdmol");
        let mut sidecar = rewrite_sidecar(sidecar_text, &pdbqt_name, &pdbqt_digest);
        if sidecar.len() > MAX_MEMBER_MANIFEST_BYTES {
            // An input at the byte limit can still fit with a shorter filename.
            pdbqt_name = members.len().to_string();
            sidecar = rewrite_sidecar(sidecar_text, &pdbqt_name, &pdbqt_digest);
        }
        let mut rows = format!("member {id} {sidecar_name} {GENERATOR}\n");
        for atom in &source.molecule.atoms {
            let serial = atom.raw.serial;
            writeln!(rows, "atom {id} a{serial} {serial}").unwrap();
        }
        let new_mobile_bytes: usize = moved
            .iter()
            .filter(|serial| !mobile.contains(*serial))
            .map(|serial| format!("mobile a{serial}\n").len())
            .sum();
        if let Err(limit) = budget.admit(pdbqt.len(), sidecar.len(), rows.len() + new_mobile_bytes)
        {
            if ordinal == 0 {
                return Err(CliError::execution(format!(
                    "input member exceeds the ensemble capacity ({limit})"
                )));
            }
            omitted.push((ordinal, limit));
            prefix_limit = Some(limit);
            continue;
        }
        let sidecar_digest = sha256_hex(sidecar.as_bytes());
        output.add(&sidecar_name, sidecar.as_bytes())?;
        output.add(&pdbqt_name, pdbqt.as_bytes())?;
        let prepared = artifact_json(&sidecar_name, &sidecar_digest, sidecar.len());
        let coords = artifact_json(&pdbqt_name, &pdbqt_digest, pdbqt.len());
        expected.insert(id.clone(), (sidecar_digest, pdbqt_digest));
        manifest.push_str(&rows);
        mobile.extend(moved);
        members.push(member_json(&id, member, &prepared, &coords)?);
    }
    for serial in &mobile {
        writeln!(manifest, "mobile a{serial}").unwrap();
    }
    output.add(STAGED_MANIFEST, manifest.as_bytes())?;
    let loaded =
        load_receptor_ensemble(&out_dir.join(STAGED_MANIFEST)).map_err(CliError::execution)?;
    if loaded.members.len() != members.len()
        || loaded.mobile_atom_ids.len() != mobile.len()
        || mobile
            .iter()
            .any(|serial| !loaded.mobile_atom_ids.contains(&format!("a{serial}")))
        || loaded.manifest_bytes != manifest.as_bytes()
        || loaded.members.iter().any(|member| {
            expected
                .get(&member.member_id)
                .is_none_or(|(prepared, pdbqt)| {
                    member.manifest_sha256 != *prepared || member.pdbqt_sha256 != *pdbqt
                })
        })
    {
        return Err(CliError::execution(
            "validated ensemble differs from the generated metadata or snapshots",
        ));
    }
    let retained = loaded.members.len();
    let ensemble_digest = &loaded.manifest_sha256;
    let generation = generation_json(
        &source,
        &gen,
        state,
        frame,
        search_box,
        seed,
        ensemble_digest,
        &mobile,
        &members,
        &duplicates,
        &omitted,
    )?;
    output.add("generation.json", generation.as_bytes())?;
    output.commit()?;
    println!(
        "{}: {retained} of {MAX_MEMBERS} members, {} proposals, {} member shortfall, {} residue shortfall",
        out_dir.join(MANIFEST).display(),
        gen.trials.len(),
        MAX_MEMBERS - retained,
        MAX_RESIDUES - gen.selected.len(),
    );
    Ok(())
}

fn ensemble_id<'a>(id: &'a str, flag: &str) -> Result<&'a str, CliError> {
    if id.len() <= 64
        && id
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_alphanumeric() || b == b'_')
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        Ok(id)
    } else {
        Err(CliError::usage(format!(
            "{flag} requires an fdensemble-v1 identifier"
        )))
    }
}

struct EnsembleBudget {
    members: usize,
    manifest_bytes: usize,
    snapshot_bytes: usize,
    counts: [(&'static str, usize, usize); 4],
}

impl EnsembleBudget {
    fn new(receptor: &PreparedMolecule, manifest_bytes: usize) -> Self {
        Self {
            members: 0,
            manifest_bytes,
            snapshot_bytes: 0,
            counts: [
                (
                    "ensemble-atom-count",
                    receptor.atoms.len(),
                    MAX_ENSEMBLE_ATOM_RECORDS,
                ),
                (
                    "ensemble-exclusion-count",
                    receptor.bonded_exclusions.len(),
                    MAX_ENSEMBLE_BONDED_EXCLUSIONS,
                ),
                (
                    "ensemble-remark-count",
                    receptor.remarks.len(),
                    MAX_ENSEMBLE_REMARKS,
                ),
                (
                    "ensemble-remark-bytes",
                    receptor.remarks.iter().map(String::len).sum(),
                    MAX_ENSEMBLE_REMARK_BYTES,
                ),
            ],
        }
    }

    fn admit(
        &mut self,
        pdbqt_bytes: usize,
        sidecar_bytes: usize,
        new_manifest_bytes: usize,
    ) -> Result<(), &'static str> {
        let members = self.members + 1;
        for (name, per_member, limit) in self.counts {
            if members.checked_mul(per_member).is_none_or(|n| n > limit) {
                return Err(name);
            }
        }
        if sidecar_bytes > MAX_MEMBER_MANIFEST_BYTES {
            return Err("member-fdmol-bytes");
        }
        let manifest_bytes = self
            .manifest_bytes
            .checked_add(new_manifest_bytes)
            .filter(|&n| n <= MAX_ENSEMBLE_MANIFEST_BYTES)
            .ok_or("ensemble-manifest-bytes")?;
        let snapshot_bytes = self
            .snapshot_bytes
            .checked_add(pdbqt_bytes)
            .and_then(|n| n.checked_add(sidecar_bytes))
            .filter(|&n| n <= MAX_ENSEMBLE_SNAPSHOT_BYTES - manifest_bytes)
            .ok_or("ensemble-snapshot-bytes")?;
        self.members = members;
        self.manifest_bytes = manifest_bytes;
        self.snapshot_bytes = snapshot_bytes;
        Ok(())
    }
}

fn serialize_coordinates(
    template: &str,
    receptor: &PreparedMolecule,
    targets: &[Vec3],
) -> Result<(String, Vec<u32>), CliError> {
    if targets.len() != receptor.atoms.len() {
        return Err(CliError::execution(
            "target coordinates do not match the prepared atom count",
        ));
    }
    let mut out = String::with_capacity(template.len());
    let mut moved = Vec::new();
    let mut index = 0;
    for raw in template.split_inclusive('\n') {
        if !raw.starts_with("ATOM") && !raw.starts_with("HETATM") {
            out.push_str(raw);
            continue;
        }
        let atom = receptor
            .atoms
            .get(index)
            .ok_or_else(|| CliError::execution("extra receptor template atom"))?;
        let source = &atom.raw.raw_record;
        let suffix = raw
            .strip_prefix(source)
            .filter(|suffix| matches!(*suffix, "" | "\n" | "\r\n"))
            .ok_or_else(|| {
                CliError::execution("prepared atom order differs from the PDBQT template")
            })?;
        let target = targets[index];
        let original = atom.raw.position_angstrom;
        if !target.is_finite() {
            return Err(CliError::execution(format!(
                "non-finite coordinate at prepared atom {}",
                atom.raw.serial
            )));
        }
        if original == target {
            out.push_str(raw);
        } else {
            let line =
                format_pdbqt_atom_line(source, target, index).map_err(CliError::execution)?;
            let decoded = parse_atom_record(&line).map_err(CliError::execution)?;
            let rounded = decoded.position_angstrom;
            let delta = rounded - target;
            if [delta.x, delta.y, delta.z]
                .iter()
                .any(|x| x.abs() > COMPONENT_ROUNDING_ANGSTROM)
            {
                return Err(CliError::execution(format!(
                    "PDBQT rounding bound exceeded at prepared atom {}",
                    atom.raw.serial
                )));
            }
            if rounded == original {
                out.push_str(raw);
            } else {
                out.push_str(&source[..30]);
                for (axis, unchanged) in [
                    rounded.x == original.x,
                    rounded.y == original.y,
                    rounded.z == original.z,
                ]
                .into_iter()
                .enumerate()
                {
                    let start = 30 + 8 * axis;
                    let fields = if unchanged { source } else { &line };
                    out.push_str(&fields[start..start + 8]);
                }
                out.push_str(&source[54..]);
                out.push_str(suffix);
                moved.push(atom.raw.serial);
            }
        }
        index += 1;
    }
    if index != targets.len() {
        return Err(CliError::execution("truncated receptor template"));
    }
    Ok((out, moved))
}

// Preserve unrelated lines and the original line endings.
fn rewrite_sidecar(source: &str, pdbqt: &str, digest: &str) -> String {
    let mut out = String::with_capacity(source.len());
    for raw in source.split_inclusive('\n') {
        let trimmed = raw.trim();
        let key = trimmed.split_ascii_whitespace().next();
        let replacement = match key {
            Some("pdbqt") => Some(pdbqt),
            Some("input_sha256") => Some(digest),
            _ => None,
        };
        if let Some(value) = replacement {
            let old_value = trimmed.split_once(' ').unwrap().1.trim();
            if key == Some("pdbqt") && value.len() > old_value.len() {
                // A padded input path directive may already reach the reader's
                // line limit. Compact only the directive whose value changes.
                let ending = if raw.ends_with("\r\n") {
                    "\r\n"
                } else if raw.ends_with('\n') {
                    "\n"
                } else {
                    ""
                };
                write!(out, "pdbqt {value}{ending}").unwrap();
                continue;
            }
            let start = raw.find(trimmed).unwrap() + trimmed.len() - old_value.len();
            out.push_str(&raw[..start]);
            out.push_str(value);
            out.push_str(&raw[start + old_value.len()..]);
        } else {
            out.push_str(raw);
        }
    }
    out
}

fn artifact_json(name: &str, digest: &str, bytes: usize) -> String {
    format!(
        r#"{{"path":{},"sha256":"{digest}","bytes":{bytes}}}"#,
        json_escape(name)
    )
}

fn member_json(
    id: &str,
    member: &Member,
    prepared: &str,
    coords: &str,
) -> Result<String, CliError> {
    if !member.packing_score.is_finite() || member.chis.iter().flatten().any(|chi| !chi.is_finite())
    {
        return Err(CliError::execution(
            "invalid side-chain packing score or chi",
        ));
    }
    Ok(format!(
        r#"{{"member_id":{},"proposal_ordinal":{},"chi_radians":{:?},"packing_score":{},"prepared":{prepared},"pdbqt":{coords}}}"#,
        json_escape(id),
        member.ordinal,
        member.chis,
        member.packing_score,
    ))
}

#[allow(clippy::too_many_arguments)]
fn generation_json(
    source: &PreparedSnapshot,
    gen: &Generation,
    state: &str,
    frame: &str,
    search_box: SearchBox,
    seed: u64,
    ensemble_digest: &str,
    mobile: &BTreeSet<u32>,
    members: &[String],
    duplicates: &[usize],
    omitted: &[(usize, &str)],
) -> Result<String, CliError> {
    let selected = gen
        .selected
        .iter()
        .map(|id| json_escape(id))
        .collect::<Vec<_>>();
    let skipped = gen
        .skipped
        .iter()
        .map(|(id, reason)| {
            format!(
                r#"{{"residue":{},"reason":{}}}"#,
                json_escape(id),
                json_escape(reason)
            )
        })
        .collect::<Vec<_>>();
    let mut outcomes = BTreeMap::new();
    let trials = gen.trials.iter().map(|trial| {
        *outcomes.entry(&trial.outcome).or_insert(0usize) += 1;
        if trial.packing_score.is_some_and(|score| !score.is_finite()) {
            return Err(CliError::execution("invalid trial packing score"));
        }
        let score = trial.packing_score.map_or_else(|| "null".into(), |value| value.to_string());
        Ok(format!(
            r#"{{"ordinal":{},"residue":{},"proposal":{},"outcome":{},"packing_score":{score}}}"#,
            trial.ordinal, json_escape(&trial.residue), json_escape(&trial.proposal), json_escape(&trial.outcome),
        ))
    }).collect::<Result<Vec<_>, CliError>>()?;
    let outcomes = outcomes
        .into_iter()
        .map(|(outcome, count)| format!("{}:{count}", json_escape(outcome)))
        .collect::<Vec<_>>();
    let mobile = mobile
        .iter()
        .map(|serial| format!(r#"{{"canonical_id":"a{serial}","serial":{serial}}}"#))
        .collect::<Vec<_>>();
    let omissions = omitted
        .iter()
        .map(|(ordinal, limit)| {
            format!(
                r#"{{"proposal_ordinal":{ordinal},"limit":{}}}"#,
                json_escape(limit)
            )
        })
        .collect::<Vec<_>>();
    let c = search_box.center;
    let s = search_box.size;
    Ok(format!(
        r#"{{
  "schema_version":"{SCHEMA}",
  "generator":"{GENERATOR}",
  "state_id":{},
  "frame":{},
  "box_angstrom":{{"center":[{},{},{}],"size":[{},{},{}]}},
  "seed":{seed},
  "seed_policy":"splitmix64-sc0-v1",
  "chi_policy":"absolute pre-rounding angles ordered by selected residue and proximal-to-distal chi",
  "library":{{"id":{},"license":{},"attribution":{},"sha256sums":{}}},
  "source":{{"prepared_id":{},"fdmol_sha256":"{}","pdbqt_sha256":"{}"}},
  "selection":{{"policy":"closest side-chain heavy atom to closed box","radius_angstrom":6.0,"limit":{MAX_RESIDUES},"shortfall":{},"selected":[{}],"skipped":[{}]}},
  "packing":{{"criterion":"weighted XS/Vina repulsion, graph exclusions at bond distances 1 through 3","heavy_atom_clash_cutoff_angstrom":1.0,"metal_cutoff_angstrom":3.0,"score_coordinates":"pre-rounding","score_unit":"kcal/mol","metropolis_scale_kcal_per_mol":1.2,"input_rotamer_probability":0.125,"diversity_threshold_degrees":15}},
  "work":{{"proposal_limit":{MAX_TRIALS},"proposals_used":{},"pair_visits":{},"pair_visit_limit":{},"trial_outcomes":{{{}}},"trials":[{}]}},
  "serialization":{{"policy":"PDBQT 8.3, unchanged atom and sidecar fields preserved except moved XYZ and file/digest references","component_rounding_bound_angstrom":0.0005,"geometry_validated":"decoded PDBQT coordinates","duplicates_dropped":{duplicates:?}}},
  "mobile_atoms":[{}],
  "capacity_omissions":[{}],
  "members_requested":{MAX_MEMBERS},
  "members_retained":{},
  "member_shortfall":{},
  "members":[{}],
  "ensemble":{{"path":"{MANIFEST}","sha256":"{ensemble_digest}"}}
}}
"#,
        json_escape(state),
        json_escape(frame),
        c.x,
        c.y,
        c.z,
        s.x,
        s.y,
        s.z,
        json_escape(LIBRARY_ID),
        json_escape(LIBRARY_LICENSE),
        json_escape(ATTRIBUTION),
        json_escape(LIBRARY_SHA256SUMS),
        json_escape(&source.molecule.provenance.molecule_id),
        sha256_hex(&source.manifest_bytes),
        source.molecule.provenance.input_sha256,
        MAX_RESIDUES - selected.len(),
        selected.join(","),
        skipped.join(","),
        trials.len(),
        gen.pair_visits,
        gen.pair_visit_limit,
        outcomes.join(","),
        trials.join(","),
        mobile.join(","),
        omissions.join(","),
        members.len(),
        MAX_MEMBERS - members.len(),
        members.join(","),
    ))
}

// The last, no-clobber link is the completion marker for the reserved directory.
struct Output {
    root: PathBuf,
    files: Vec<PathBuf>,
    committed: bool,
}

impl Output {
    fn reserve(path: &Path) -> Result<Self, CliError> {
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(path).map_err(|err| {
            let message = format!("--out-dir {}: {err}", path.display());
            if err.kind() == io::ErrorKind::AlreadyExists {
                CliError::usage(message)
            } else {
                CliError::execution(message)
            }
        })?;
        Ok(Self {
            root: path.to_owned(),
            files: Vec::new(),
            committed: false,
        })
    }

    fn add(&mut self, name: &str, bytes: &[u8]) -> Result<(), CliError> {
        let path = self.root.join(name);
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
            .map_err(|err| CliError::execution(format!("{}: {err}", path.display())))?;
        self.files.push(path);
        file.write_all(bytes)
            .and_then(|()| file.sync_all())
            .map_err(CliError::execution)
    }

    fn commit(mut self) -> Result<(), CliError> {
        let staged = self.root.join(STAGED_MANIFEST);
        let dest = self.root.join(MANIFEST);
        fs::hard_link(&staged, &dest).map_err(CliError::execution)?;
        self.files.push(dest);
        fs::remove_file(staged).map_err(CliError::execution)?;
        #[cfg(unix)]
        fs::File::open(&self.root)
            .and_then(|directory| directory.sync_all())
            .map_err(CliError::execution)?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        if !self.committed {
            for file in self.files.iter().rev() {
                let _ = fs::remove_file(file);
            }
            let _ = fs::remove_dir(&self.root);
        }
    }
}
