use super::*;
use crate::gateway::{
    apply_preparation_policy, parse_mmcif_atom_sites, parse_pdb_raw_records, AtomOrigin,
    AtomRecordKind, ComponentPolicy, CoordinatePolicy, DisulfidePolicy, FormalChargePolicy,
    HeteroPolicy, PdbAtomInfo, PdbRecords, PreparationMode, PreparationPolicy, ProtonationPolicy,
    StateAtom,
};

#[derive(Default)]
pub(super) struct Namespaces {
    pub auth: Option<(String, i32)>,
    pub label: Option<(String, i32)>,
}

pub(super) struct Residue<'a> {
    pub id: ResidueId,
    pub source_name: &'a str,
    pub segment: usize,
    pub atoms: BTreeMap<&'a str, &'a StateAtom>,
    pub namespaces: Namespaces,
}

pub(super) fn info(atom: &StateAtom) -> &PdbAtomInfo {
    let AtomOrigin::Pdb(info) = &atom.origin else {
        unreachable!("PDB gateway state")
    };
    info
}

impl From<&PdbAtomInfo> for ResidueId {
    fn from(a: &PdbAtomInfo) -> Self {
        Self {
            chain: a.chain,
            number: a.residue_seq,
            insertion: a.insertion_code,
        }
    }
}

pub(super) struct Source {
    pub state: ChemicalState,
    pub ter: Vec<usize>,
    pub names: BTreeMap<usize, Namespaces>,
    pub links: BTreeSet<(ResidueId, ResidueId)>,
}

// The gateway exposes a single resolved chain/seq pair. Read the two original
// namespaces only on its one-atom-per-line atom_site subset. Reject unhandled
// categories (especially struct_conn) before their declarations can be lost.
fn cif_names(bytes: &[u8], records: &PdbRecords) -> Result<BTreeMap<usize, Namespaces>> {
    let text = std::str::from_utf8(bytes).map_err(|_| invalid("invalid mmCIF encoding"))?;
    let mut columns = Vec::new();
    let mut lines = BTreeMap::new();
    let mut atoms = records.atoms.iter().peekable();
    for (offset, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        if atoms.peek().is_some_and(|a| a.line == offset + 1) {
            let values: Vec<_> = line.split_ascii_whitespace().collect();
            if values.len() != columns.len()
                || values.iter().any(|v| v.contains(['\'', '"', '#', ';']))
            {
                return Err(invalid(
                    "native mmCIF requires one unquoted atom_site row per line",
                ));
            }
            let get = |key: &str| columns.iter().position(|c| c == key).map(|i| values[i]);
            let pair = |prefix: &str| -> Result<Option<(String, i32)>> {
                match (
                    get(&format!("{prefix}_asym_id")),
                    get(&format!("{prefix}_seq_id")),
                ) {
                    (None, None) => Ok(None),
                    (Some(c), Some(n)) if c.bytes().all(|v| v.is_ascii_alphanumeric()) => {
                        Ok(Some((
                            c.to_owned(),
                            n.parse()
                                .map_err(|_| invalid("invalid mmCIF residue number"))?,
                        )))
                    }
                    _ => Err(invalid("incomplete mmCIF chain/residue namespace")),
                }
            };
            for (a, b) in [
                ("auth_atom_id", "label_atom_id"),
                ("auth_comp_id", "label_comp_id"),
            ] {
                if let (Some(x), Some(y)) = (get(a), get(b)) {
                    if x != y {
                        return Err(invalid("differing mmCIF atom or component names"));
                    }
                }
            }
            let atom = atoms.next().unwrap();
            lines.insert(
                atom.ordinal,
                Namespaces {
                    auth: pair("auth")?,
                    label: pair("label")?,
                },
            );
        } else if let Some(tag) = lower.strip_prefix("_atom_site.") {
            if tag.split_whitespace().count() != 1 {
                return Err(invalid("native mmCIF requires one atom_site tag per line"));
            }
            columns.push(tag.to_owned());
        } else if lower != "loop_"
            && !(lower.starts_with("data_") && line.split_whitespace().count() == 1)
        {
            return Err(invalid(
                "native mmCIF supports only the atom_site coordinate loop",
            ));
        }
    }
    if lines.len() != records.atoms.len() {
        return Err(invalid("ambiguous mmCIF atom_site row mapping"));
    }
    Ok(lines)
}

fn ssbond(line: &str) -> Result<(ResidueId, ResidueId)> {
    if !line.is_ascii() || line.len() < 35 {
        return Err(invalid("truncated SSBOND"));
    }
    let sym = |i| line.get(i..line.len().min(i + 6)).unwrap_or("").trim();
    if !matches!(sym(59), "" | "1555") || sym(59) != sym(66) {
        return Err(invalid("unsupported SSBOND symmetry"));
    }
    let site = |i| -> Result<ResidueId> {
        if !matches!(&line[i..i + 3], "CYS" | "CYX") {
            return Err(invalid("SSBOND requires cysteine"));
        }
        Ok(ResidueId {
            chain: char::from(line.as_bytes()[i + 4]),
            number: line[i + 6..i + 10]
                .trim()
                .parse()
                .map_err(|_| invalid("invalid SSBOND residue"))?,
            insertion: line
                .as_bytes()
                .get(i + 10)
                .copied()
                .filter(|c| *c != b' ')
                .map(char::from),
        })
    };
    Ok((site(11)?, site(25)?))
}

// TER is positional when bare. If a writer supplies its residue fields,
// they must identify the immediately preceding atom's residue.
fn validate_ter(bytes: &[u8], records: &PdbRecords) -> Result<()> {
    let mut ends = records.ter_lines.iter().copied().peekable();
    if ends.peek().is_none() {
        return Ok(());
    }
    for (i, raw) in bytes.split(|&b| b == b'\n').enumerate() {
        if ends.peek() != Some(&(i + 1)) {
            continue;
        }
        ends.next();
        let text = std::str::from_utf8(raw)
            .map_err(|_| invalid("invalid TER encoding"))?
            .trim_end();
        let before = records.atoms.partition_point(|a| a.line < i + 1);
        let previous = before
            .checked_sub(1)
            .ok_or_else(|| invalid("TER before first residue"))?;
        if text == "TER" {
            continue;
        }
        let p = &records.atoms[previous].info;
        if !text.is_ascii()
            || text.len() < 26
            || text[6..11].trim().parse::<i64>().is_err()
            || text[17..20].trim() != p.residue_name
            || char::from(text.as_bytes()[21]) != p.chain
            || text[22..26].trim().parse::<i32>() != Ok(p.residue_seq)
            || text.get(26..).unwrap_or("").trim()
                != p.insertion_code.map(String::from).unwrap_or_default()
        {
            return Err(invalid("TER label disagrees with preceding residue"));
        }
    }
    Ok(())
}

pub(super) fn read(bytes: &[u8], dialect: PdbDialect, options: &ReceptorOptions) -> Result<Source> {
    let records = match dialect {
        PdbDialect::Pdb => parse_pdb_raw_records(bytes, dialect),
        PdbDialect::Mmcif => parse_mmcif_atom_sites(bytes),
        _ => return Err(invalid("native receptor requires PDB or qualified mmCIF")),
    }
    .map_err(|e| Error(e.to_string()))?;
    validate_ter(bytes, &records)?;
    let names = if dialect == PdbDialect::Mmcif {
        cif_names(bytes, &records)?
    } else {
        BTreeMap::new()
    };
    if options.chains == ChainPolicy::Unspecified
        || options.altloc == AltlocPolicy::Unspecified
        || options.hydrogens == HydrogenPolicy::Unknown
    {
        return Err(invalid(
            "explicit chain, altloc and hydrogen policies required",
        ));
    }
    let raw = ChemicalState::from_pdb_records(&records, options.model)
        .map_err(|e| Error(e.to_string()))?;
    let mut chains = BTreeSet::new();
    let mut chain = None;
    for a in &raw.atoms {
        let i = info(a);
        if chain != Some(i.chain) {
            if !chains.insert(i.chain) {
                return Err(invalid("interleaved chain blocks"));
            }
            chain = Some(i.chain);
        }
        if i.kind != AtomRecordKind::Atom {
            return Err(Error(format!("unsupported HETATM {}", i.residue_name)));
        }
        if i.serial <= 0
            || !i.occupancy.is_some_and(|v| v > 0. && v <= 1.)
            || !i.chain.is_ascii_alphanumeric() && i.chain != ' '
            || i.altloc.is_some_and(|c| !c.is_ascii_alphanumeric())
            || i.insertion_code.is_some_and(|c| !c.is_ascii_uppercase())
            || !i.segment.is_empty()
        {
            return Err(Error(format!(
                "unsupported atom label, segment or occupancy on line {}",
                a.source_line
            )));
        }
    }
    let policy = PreparationPolicy {
        mode: PreparationMode::Strict,
        policy_id: "native-receptor-selection-v1".to_owned(),
        coordinates: CoordinatePolicy::Require3d,
        chains: options.chains.clone(),
        altloc: options.altloc,
        disulfides: DisulfidePolicy::DeclaredOnly,
        hetero: HeteroPolicy::KeepAll,
        protonation: ProtonationPolicy::RetainSupplied,
        formal_charges: FormalChargePolicy::RetainSupplied,
        components: ComponentPolicy::Unspecified,
    };
    let state = apply_preparation_policy(&raw, &policy).map_err(|e| Error(e.to_string()))?;
    if state.lineage.as_ref().is_some_and(|l| l.removed_bonds != 0) {
        return Err(invalid("selection removes declared covalent bonds"));
    }
    let mut pairs: Vec<_> = options.disulfides.iter().copied().collect();
    for decl in &state.declarations {
        if decl.name != "SSBOND" {
            return Err(Error(format!(
                "unsupported chemistry declaration {}",
                decl.name
            )));
        }
        pairs.push(ssbond(&decl.text)?);
    }
    let by_id: BTreeMap<_, _> = state.atoms.iter().map(|a| (a.id, info(a))).collect();
    for b in &state.bonds {
        let (a, b) = (by_id[&b.first], by_id[&b.second]);
        if a.name == "SG" && b.name == "SG" {
            pairs.push((a.into(), b.into()));
        }
    }
    let mut links = BTreeSet::new();
    for (a, b) in pairs {
        if a == b {
            return Err(invalid("disulfide links identical residues"));
        }
        links.insert((a.min(b), a.max(b)));
    }
    Ok(Source {
        state,
        ter: records.ter_lines,
        names,
        links,
    })
}

pub(super) fn group<'a>(
    state: &'a ChemicalState,
    ter: &[usize],
    mut names: BTreeMap<usize, Namespaces>,
) -> Result<Vec<Residue<'a>>> {
    let mut residues: Vec<Residue> = Vec::new();
    let mut seen = BTreeSet::new();
    let mut label_ids = BTreeSet::new();
    let mut label_chains = BTreeSet::new();
    let mut last_line = 0;
    for a in &state.atoms {
        let i = info(a);
        let id = ResidueId::from(i);
        let t = ter.partition_point(|&line| line < a.source_line);
        let after_ter = t > 0 && ter[t - 1] > last_line;
        last_line = a.source_line;
        let ns = names.remove(&a.id.0).unwrap_or_default();
        if residues.last().is_none_or(|r| r.id != id || after_ter) {
            if !seen.insert(id) {
                return Err(invalid("split or repeated residue identity"));
            }
            let mut segment = 0;
            if let Some(prev) = residues.last() {
                let label_changed = prev.namespaces.label.as_ref().map(|(c, _)| c)
                    != ns.label.as_ref().map(|(c, _)| c);
                let new_segment = after_ter || prev.id.chain != id.chain || label_changed;
                segment = prev.segment + usize::from(new_segment);
                if !new_segment {
                    let next_number =
                        prev.id.number.checked_add(1) == Some(id.number) && id.insertion.is_none();
                    let next_insert = id.number == prev.id.number
                        && id.insertion.is_some_and(|v| {
                            v as u32 == prev.id.insertion.map_or('A' as u32, |c| c as u32 + 1)
                        });
                    if !next_number && !next_insert {
                        return Err(Error(format!("residue numbering gap before {id:?}")));
                    }
                    if let (Some((c, n)), Some((d, m))) = (&prev.namespaces.label, &ns.label) {
                        if c != d || n.checked_add(1) != Some(*m) {
                            return Err(invalid("mmCIF label polymer discontinuity"));
                        }
                    }
                }
            }
            if let Some(label) = &ns.label {
                if residues.last().is_none_or(|r| r.segment != segment)
                    && !label_chains.insert(label.0.clone())
                {
                    return Err(invalid("interleaved or remapped mmCIF label chain"));
                }
                if !label_ids.insert(label.clone()) {
                    return Err(invalid("duplicate mmCIF label residue"));
                }
            }
            residues.push(Residue {
                id,
                source_name: &i.residue_name,
                segment,
                atoms: BTreeMap::new(),
                namespaces: Namespaces {
                    auth: ns.auth.clone(),
                    label: ns.label.clone(),
                },
            });
        }
        let r = residues.last_mut().unwrap();
        if r.source_name != i.residue_name
            || r.namespaces.auth != ns.auth
            || r.namespaces.label != ns.label
            || r.atoms.insert(&i.name, a).is_some()
        {
            return Err(Error(format!(
                "inconsistent residue or duplicate atom {id:?} {}",
                i.name
            )));
        }
    }
    Ok(residues)
}
