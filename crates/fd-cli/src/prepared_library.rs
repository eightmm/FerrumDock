//! Prepared-only ligand library (`fd-prepared-library-v2`).
//!
//! Preparation happens outside FerrumDock. `build` reads a UTF-8 list of
//! `.fdmol` paths, loads each through the `fd_chem` prepared loader and packs
//! the exact `.fdmol` and PDBQT bytes, in list order, into one self-contained
//! directory. Nothing is published unless every row validates.
//!
//! Layout: `prepared-library.pack` (magic, then per row the fdmol bytes
//! followed by the PDBQT bytes) and `prepared-library.manifest` (written last):
//!
//! ```text
//! fd-prepared-library-v2
//! rows N
//! pack_bytes B
//! rows_sha256 H        (sha256 of all `row` lines, each with its newline)
//! row ORDINAL OFFSET FDMOL_LEN PDBQT_LEN FDMOL_SHA256 PDBQT_SHA256 PATH
//! end
//! ```

use crate::result_dataset::screen::{random_id, Staging};
use crate::{CliError, Options};
use fd_chem::molecule::{open_snapshot_file, read_snapshot_file};
use fd_chem::{ensemble, sha256_hex, MoleculeRole, PreparedMolecule};
use fd_optim::cache::{sha256, Digest256};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};

pub(super) const HELP: &str = concat!(
    "ferrumdock prepared-library build --fdmol-list PATH --out DIR\n",
    "ferrumdock prepared-library inspect DIR [--row ORDINAL]\n",
    "ferrumdock prepared-library verify DIR\n",
    "Packs externally prepared ligands (.fdmol + PDBQT) into a self-contained, ordered, hash-checked directory.\n",
    "--fdmol-list: one relative printable ASCII .fdmol path per line (LF or CRLF), resolved against the list's\n",
    "directory; no blank lines, absolute paths, '..' or duplicates. Every row must load as a prepared ligand\n",
    "or build fails and publishes nothing. DIR must not exist and is published atomically, never overwritten.\n",
    "Limits: 16 MiB list, 100000 rows, 4096-byte lines, 16 MiB fdmol, 8 MiB PDBQT, 1024 atoms and 64 branches per row, 2 GiB pack.\n",
    "inspect reads the manifest (--row also validates that row); verify re-validates every row.\n",
    "Use screen --ligand-library DIR with zero-based ligand_row task entries.\n",
);

const MANIFEST_NAME: &str = "prepared-library.manifest";
const PACK_NAME: &str = "prepared-library.pack";
const MANIFEST_MAGIC: &str = "fd-prepared-library-v2";
const PACK_MAGIC: &[u8; 8] = b"FDPLPAK2";
const MAX_ROWS: usize = 100_000;
const MAX_LIST_BYTES: u64 = 16 * 1024 * 1024;
const MAX_LINE_BYTES: usize = 4096;
const MAX_FDMOL_BYTES: u64 = ensemble::MAX_MEMBER_MANIFEST_BYTES as u64;
const MAX_PDBQT_BYTES: u64 = ensemble::MAX_MEMBER_PDBQT_BYTES as u64;
const MAX_PACK_BYTES: u64 = 2 << 30;
const MAX_MANIFEST_BYTES: u64 = 64 * 1024 * 1024;

fn exec(e: impl std::fmt::Display) -> CliError {
    CliError::execution(e)
}

struct Row {
    ordinal: usize,
    offset: u64,
    fdmol_len: u64,
    pdbqt_len: u64,
    fdmol_sha: Digest256,
    pdbqt_sha: Digest256,
    path: String,
}

impl Row {
    fn write_line(&self, out: &mut String) {
        let _ = writeln!(
            out,
            "row {} {} {} {} {} {} {}",
            self.ordinal,
            self.offset,
            self.fdmol_len,
            self.pdbqt_len,
            self.fdmol_sha,
            self.pdbqt_sha,
            self.path
        );
    }
}

struct Manifest {
    pack_bytes: u64,
    rows_sha: String,
    rows: Vec<Row>,
}

fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn safe_relative(p: &str) -> bool {
    p.bytes().all(|b| b.is_ascii_graphic() || b == b' ')
        && !p.contains(['\\', ':'])
        && p.split('/').all(|part| !matches!(part, "" | "." | ".."))
}

fn parse_list(bytes: &[u8]) -> Result<Vec<String>, String> {
    let text = std::str::from_utf8(bytes).map_err(|_| "list is not UTF-8")?;
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for (i, raw) in text.split_inclusive('\n').enumerate() {
        let line = raw
            .strip_suffix("\r\n")
            .or_else(|| raw.strip_suffix('\n'))
            .unwrap_or(raw);
        let n = i + 1;
        if line.len() > MAX_LINE_BYTES {
            return Err(format!("list line {n} exceeds {MAX_LINE_BYTES} bytes"));
        }
        if !safe_relative(line) || !line.ends_with(".fdmol") {
            return Err(format!("list line {n}: not a plain relative path"));
        }
        if !seen.insert(line) {
            return Err(format!("list line {n}: duplicate path"));
        }
        if out.len() == MAX_ROWS {
            return Err(format!("list exceeds {MAX_ROWS} rows"));
        }
        out.push(line.to_owned());
    }
    if out.is_empty() {
        return Err("list is empty".into());
    }
    Ok(out)
}

fn checked_destination(out: &Path) -> Result<(PathBuf, PathBuf), CliError> {
    if out.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(CliError::usage("--out must not contain '..'"));
    }
    let name = out
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.starts_with(".fd-stage-"))
        .ok_or_else(|| CliError::usage("--out must end in a plain directory name"))?;
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let parent = fs::canonicalize(parent)
        .map_err(|e| exec(format!("output parent {}: {e}", parent.display())))?;
    let dest = parent.join(name);
    match fs::symlink_metadata(&dest) {
        Ok(_) => Err(exec(format!(
            "{} already exists; a prepared library is never overwritten",
            dest.display()
        ))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok((parent, dest)),
        Err(e) => Err(exec(format!("{}: {e}", dest.display()))),
    }
}

fn write_manifest(rows: Vec<Row>, pack_bytes: u64) -> String {
    let mut s = format!(
        "{MANIFEST_MAGIC}\nrows {}\npack_bytes {pack_bytes}\n",
        rows.len()
    );
    // Reserve the fixed-width digest field and hash the exact serialized rows.
    s.push_str("rows_sha256 ");
    let field = s.len();
    s.push_str(&"0".repeat(64));
    s.push('\n');
    let start = s.len();
    for row in rows {
        row.write_line(&mut s);
    }
    let hash = sha256_hex(&s.as_bytes()[start..]);
    s.replace_range(field..field + 64, &hash);
    s.push_str("end\n");
    s
}

fn build(list: &Path, out: &Path) -> Result<(PathBuf, Manifest), CliError> {
    let (parent, dest) = checked_destination(out)?;
    let base = list
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .canonicalize()
        .map_err(exec)?;
    let name = list.file_name().ok_or_else(|| exec("expected list file"))?;
    let list_bytes =
        read_snapshot_file(&base, Path::new(name), MAX_LIST_BYTES as usize).map_err(exec)?;
    let paths = parse_list(&list_bytes).map_err(exec)?;
    let stage = Staging::new(&parent, &random_id().map_err(exec)?).map_err(exec)?;
    let pack = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(stage.path.join(PACK_NAME))
        .map_err(exec)?;
    let mut pack = std::io::BufWriter::with_capacity(256 * 1024, pack);
    pack.write_all(PACK_MAGIC).map_err(exec)?;
    let mut offset = PACK_MAGIC.len() as u64;
    let mut rows = Vec::with_capacity(paths.len());
    for (ordinal, path) in paths.into_iter().enumerate() {
        let member = ensemble::load_bounded_member(&base, Path::new(&path), MoleculeRole::Ligand)
            .map_err(|e| exec(format!("row {ordinal} ({path}): {e}")))?;
        let (fdmol, pdbqt) = (member.manifest_bytes, member.pdbqt_bytes);
        let end = offset + fdmol.len() as u64 + pdbqt.len() as u64;
        if end > MAX_PACK_BYTES {
            return Err(exec(format!("pack would exceed {MAX_PACK_BYTES} bytes")));
        }
        pack.write_all(&fdmol).map_err(exec)?;
        pack.write_all(&pdbqt).map_err(exec)?;
        rows.push(Row {
            ordinal,
            offset,
            fdmol_len: fdmol.len() as u64,
            pdbqt_len: pdbqt.len() as u64,
            fdmol_sha: sha256(&fdmol),
            pdbqt_sha: sha256(&pdbqt),
            path,
        });
        offset = end;
    }
    pack.flush().map_err(exec)?;
    pack.get_ref().sync_all().map_err(exec)?;
    drop(pack);
    let text = write_manifest(rows, offset);
    let manifest = parse_library_manifest(&text).map_err(exec)?;
    let mut m = File::create(stage.path.join(MANIFEST_NAME)).map_err(exec)?;
    m.write_all(text.as_bytes()).map_err(exec)?;
    m.sync_all().map_err(exec)?;
    drop(m);
    stage
        .publish(&dest)
        .map_err(|e| exec(format!("cannot publish {}: {e}", dest.display())))?;
    Ok((dest, manifest))
}

fn parse_library_manifest(text: &str) -> Result<Manifest, String> {
    let mut lines = text.split_inclusive('\n');
    let mut next = |what: &str| {
        lines
            .next()
            .and_then(|l| l.strip_suffix('\n'))
            .ok_or_else(|| format!("manifest truncated before {what}"))
    };
    let magic = next("version")?;
    if magic != MANIFEST_MAGIC {
        return Err(format!("unsupported prepared-library version {magic:?}"));
    }
    let num = |l: &str, key: &str| -> Result<u64, String> {
        l.strip_prefix(key)
            .and_then(|v| v.strip_prefix(' '))
            .filter(|v| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()))
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| format!("bad manifest field {key}"))
    };
    let count = num(next("rows")?, "rows")?;
    let pack_bytes = num(next("pack_bytes")?, "pack_bytes")?;
    if count == 0 || count > MAX_ROWS as u64 || pack_bytes > MAX_PACK_BYTES {
        return Err("manifest row or byte count out of bounds".into());
    }
    let rows_sha = next("rows_sha256")?
        .strip_prefix("rows_sha256 ")
        .filter(|h| is_hex64(h))
        .ok_or("bad rows_sha256")?
        .to_owned();
    let mut rows = Vec::with_capacity(count as usize);
    let mut paths = BTreeSet::new();
    let mut expect = PACK_MAGIC.len() as u64;
    for ordinal in 0..count as usize {
        let l = next("row")?;
        let mut fields = l.splitn(8, ' ');
        let [Some(tag), Some(o), Some(off), Some(fl), Some(pl), Some(fh), Some(ph), Some(path)] =
            std::array::from_fn(|_| fields.next())
        else {
            return Err(format!("row {ordinal}: malformed"));
        };
        let n = |s: &str| {
            (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
                .then(|| s.parse::<u64>().ok())
                .flatten()
                .ok_or_else(|| format!("row {ordinal}: bad number"))
        };
        let row = Row {
            ordinal,
            offset: n(off)?,
            fdmol_len: n(fl)?,
            pdbqt_len: n(pl)?,
            fdmol_sha: Digest256::from_hex(fh)
                .ok_or_else(|| format!("row {ordinal}: invalid fdmol digest"))?,
            pdbqt_sha: Digest256::from_hex(ph)
                .ok_or_else(|| format!("row {ordinal}: invalid pdbqt digest"))?,
            path: path.to_owned(),
        };
        if tag != "row"
            || n(o)? != ordinal as u64
            || path.len() > MAX_LINE_BYTES
            || !safe_relative(path)
            || !path.ends_with(".fdmol")
            || !paths.insert(path)
            || row.fdmol_len == 0
            || row.pdbqt_len == 0
            || row.offset != expect
            || row.fdmol_len > MAX_FDMOL_BYTES
            || row.pdbqt_len > MAX_PDBQT_BYTES
        {
            return Err(format!("row {ordinal}: invalid or out of order"));
        }
        expect = row
            .offset
            .checked_add(row.fdmol_len + row.pdbqt_len)
            .ok_or("offset overflow")?;
        rows.push(row);
    }
    if next("end")? != "end" || lines.next().is_some() {
        return Err("manifest has trailing data or no end marker".into());
    }
    if expect != pack_bytes {
        return Err("rows do not cover pack_bytes".into());
    }
    // Four header lines and the terminator were validated above. Avoid a
    // second copy of the full manifest body when verifying its digest.
    let body = text
        .splitn(5, '\n')
        .nth(4)
        .and_then(|s| s.strip_suffix("end\n"))
        .ok_or("missing row body")?;
    if sha256_hex(body.as_bytes()) != rows_sha {
        return Err("rows_sha256 mismatch".into());
    }
    Ok(Manifest {
        pack_bytes,
        rows_sha,
        rows,
    })
}

pub(crate) struct Library {
    root: PathBuf,
    manifest: Manifest,
    #[cfg(target_os = "linux")]
    pack: File,
    #[cfg(not(target_os = "linux"))]
    pack: std::sync::Mutex<File>,
}

#[derive(Clone)]
pub(crate) struct PackedRow(std::sync::Arc<Library>, usize);

impl PackedRow {
    pub(crate) fn label(&self) -> String {
        format!("{}#row={}", self.0.root.join(PACK_NAME).display(), self.1)
    }

    /// Bytes one read of this row holds, from the validated manifest.
    pub(crate) fn byte_len(&self) -> Option<u64> {
        let row = self.0.manifest.rows.get(self.1)?;
        row.fdmol_len.checked_add(row.pdbqt_len)
    }

    pub(crate) fn verified_identity(&self) -> Result<String, String> {
        self.0.read_row(self.1)?;
        Ok(format!("{}:{}", self.0.manifest.rows_sha, self.label()))
    }

    pub(crate) fn load(&self) -> Result<(PreparedMolecule, Vec<u8>), String> {
        let (ligand, manifest, _) = self.load_with_pdbqt()?;
        Ok((ligand, manifest))
    }

    pub(crate) fn load_with_pdbqt(&self) -> Result<(PreparedMolecule, Vec<u8>, Vec<u8>), String> {
        let (manifest, pdbqt) = self.0.read_row(self.1)?;
        let snapshot = ensemble::packed_ligand_snapshot(manifest, pdbqt)
            .map_err(|e| format!("{}: {e}", self.label()))?;
        Ok((
            snapshot.molecule,
            snapshot.manifest_bytes,
            snapshot.pdbqt_bytes,
        ))
    }
}

impl Library {
    pub(crate) fn row(self: &std::sync::Arc<Self>, ordinal: usize) -> Result<PackedRow, String> {
        if ordinal >= self.manifest.rows.len() {
            return Err(format!("library row {ordinal} out of range"));
        }
        Ok(PackedRow(self.clone(), ordinal))
    }

    pub(crate) fn open(root: &Path) -> Result<Self, String> {
        let root = root.canonicalize().map_err(|e| e.to_string())?;
        let bytes =
            read_snapshot_file(&root, Path::new(MANIFEST_NAME), MAX_MANIFEST_BYTES as usize)
                .map_err(|e| e.to_string())?;
        let text = std::str::from_utf8(&bytes).map_err(|_| "manifest is not UTF-8")?;
        let manifest = parse_library_manifest(text)?;
        let mut pack =
            open_snapshot_file(&root, Path::new(PACK_NAME)).map_err(|e| format!("pack: {e}"))?;
        let meta = pack.metadata().map_err(|e| format!("pack: {e}"))?;
        if !meta.is_file() || meta.len() != manifest.pack_bytes {
            return Err("pack length does not match manifest".into());
        }
        let mut magic = [0u8; 8];
        pack.read_exact(&mut magic)
            .map_err(|e| format!("pack: {e}"))?;
        if &magic != PACK_MAGIC {
            return Err("unsupported pack magic".into());
        }
        Ok(Self {
            root,
            manifest,
            #[cfg(target_os = "linux")]
            pack,
            #[cfg(not(target_os = "linux"))]
            pack: std::sync::Mutex::new(pack),
        })
    }

    /// Read the contiguous pair directly into its two final buffers. The
    /// positional read lets concurrent workers share the open file without
    /// a cursor lock. Short reads can end inside either payload.
    #[cfg(target_os = "linux")]
    fn read_pair(
        &self,
        mut offset: u64,
        fdmol: &mut [u8],
        pdbqt: &mut [u8],
    ) -> std::io::Result<()> {
        use std::io::{ErrorKind, IoSliceMut};

        let mut pair = [IoSliceMut::new(fdmol), IoSliceMut::new(pdbqt)];
        let mut remaining = &mut pair[..];
        while !remaining.is_empty() {
            match rustix::io::preadv(&self.pack, remaining, offset) {
                Ok(0) => return Err(ErrorKind::UnexpectedEof.into()),
                Ok(n) => {
                    IoSliceMut::advance_slices(&mut remaining, n);
                    offset = offset.checked_add(n as u64).ok_or(ErrorKind::InvalidData)?;
                }
                Err(rustix::io::Errno::INTR) => continue,
                Err(e) => return Err(e.into()),
            }
        }
        Ok(())
    }

    #[cfg(not(target_os = "linux"))]
    fn read_pair(&self, offset: u64, fdmol: &mut [u8], pdbqt: &mut [u8]) -> std::io::Result<()> {
        use std::io::{Seek, SeekFrom};

        let mut pack = self
            .pack
            .lock()
            .map_err(|_| std::io::Error::other("pack cursor poisoned"))?;
        pack.seek(SeekFrom::Start(offset))?;
        pack.read_exact(fdmol)?;
        pack.read_exact(pdbqt)
    }

    fn read_row(&self, ordinal: usize) -> Result<(Vec<u8>, Vec<u8>), String> {
        let row = self
            .manifest
            .rows
            .get(ordinal)
            .ok_or_else(|| format!("row {ordinal} out of range"))?;
        let mut fdmol = vec![0u8; row.fdmol_len as usize];
        let mut pdbqt = vec![0u8; row.pdbqt_len as usize];
        self.read_pair(row.offset, &mut fdmol, &mut pdbqt)
            .map_err(|e| format!("row {ordinal}: pack read: {e}"))?;
        if sha256(&fdmol) != row.fdmol_sha || sha256(&pdbqt) != row.pdbqt_sha {
            return Err(format!("row {ordinal}: hash mismatch"));
        }
        Ok((fdmol, pdbqt))
    }

    fn check_row(&self, ordinal: usize) -> Result<PreparedMolecule, String> {
        let (fdmol, pdbqt) = self.read_row(ordinal)?;
        ensemble::packed_ligand(fdmol, pdbqt).map_err(|e| format!("row {ordinal}: {e}"))
    }
}

fn summary(root: &Path, m: &Manifest) -> String {
    format!(
        "prepared_library = {}\nschema = {MANIFEST_MAGIC}\nrows = {}\npack_bytes = {}\nrows_sha256 = {}\n",
        root.display(),
        m.rows.len(),
        m.pack_bytes,
        m.rows_sha
    )
}

pub(crate) fn run(args: &[String]) -> Result<(), CliError> {
    let usage = || CliError::usage("usage: prepared-library build|inspect|verify (see --help)");
    let (sub, rest) = args.split_first().ok_or_else(usage)?;
    match sub.as_str() {
        "build" => {
            let opt = Options::parse(rest, &["--fdmol-list", "--out"], &[])?;
            let need = |k: &str| {
                opt.values
                    .get(k)
                    .ok_or_else(|| CliError::usage(format!("prepared-library build requires {k}")))
            };
            let (dest, m) = build(Path::new(need("--fdmol-list")?), Path::new(need("--out")?))?;
            print!("{}", summary(&dest, &m));
            Ok(())
        }
        "inspect" => {
            let (root, flags) = rest.split_first().ok_or_else(usage)?;
            let opt = Options::parse(flags, &["--row"], &[])?;
            let lib = Library::open(Path::new(root)).map_err(exec)?;
            print!("{}", summary(&lib.root, &lib.manifest));
            if opt.values.contains_key("--row") {
                let ordinal = opt.unsigned("--row", 0, false)? as usize;
                let mol = lib.check_row(ordinal).map_err(exec)?;
                let r = &lib.manifest.rows[ordinal];
                println!(
                    "row = {ordinal}\npath = {}\nfdmol_sha256 = {}\npdbqt_sha256 = {}\nmolecule_id = {}\natoms = {}\ntorsions = {}",
                    r.path,
                    r.fdmol_sha,
                    r.pdbqt_sha,
                    mol.provenance.molecule_id,
                    mol.atoms.len(),
                    mol.active_torsion_count
                );
            }
            Ok(())
        }
        "verify" => {
            let [root] = rest else {
                return Err(usage());
            };
            let lib = Library::open(Path::new(root)).map_err(exec)?;
            for i in 0..lib.manifest.rows.len() {
                lib.check_row(i).map_err(exec)?;
            }
            print!("{}", summary(&lib.root, &lib.manifest));
            println!("verified_rows = {}", lib.manifest.rows.len());
            Ok(())
        }
        _ => Err(usage()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scratch::Scratch;
    use std::sync::Arc;

    fn library() -> (Scratch, Arc<Library>) {
        let scratch = Scratch::new("fd-pack-reader");
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pdb_complexes");
        let mut list = String::new();
        for name in ["3ptb", "1stp", "1hsg", "10gs"] {
            let dir = scratch.0.join(name);
            fs::create_dir(&dir).unwrap();
            for file in ["ligand.fdmol", "ligand.pdbqt"] {
                fs::copy(fixtures.join(name).join(file), dir.join(file)).unwrap();
            }
            writeln!(list, "{name}/ligand.fdmol").unwrap();
        }
        let path = scratch.0.join("list");
        fs::write(&path, list).unwrap();
        let (root, _) = build(&path, &scratch.0.join("library")).unwrap();
        let library = Arc::new(Library::open(&root).unwrap());
        (scratch, library)
    }

    #[test]
    fn packed_loads_preserve_payloads_and_row_identity() {
        let (scratch, library) = library();
        for ordinal in [3, 0, 2, 1, 3] {
            let row = library.row(ordinal).unwrap();
            let entry = &library.manifest.rows[ordinal];
            let source = scratch.0.join(&entry.path);
            let (ligand, manifest) = row.load().unwrap();
            let (retained, with_manifest, pdbqt) = row.load_with_pdbqt().unwrap();
            assert_eq!(
                ligand.provenance.molecule_id,
                retained.provenance.molecule_id
            );
            assert_eq!(manifest, fs::read(&source).unwrap());
            assert_eq!(manifest, with_manifest);
            assert_eq!(pdbqt, fs::read(source.with_extension("pdbqt")).unwrap());
            assert_eq!(row.byte_len(), Some((manifest.len() + pdbqt.len()) as u64));
            assert_eq!(
                row.verified_identity().unwrap(),
                format!(
                    "{}:{}#row={ordinal}",
                    library.manifest.rows_sha,
                    library.root.join(PACK_NAME).display()
                )
            );
        }
    }

    #[test]
    fn packed_snapshot_returns_the_original_allocations() {
        let (_scratch, library) = library();
        let (manifest, pdbqt) = library.read_row(0).unwrap();
        let pointers = (manifest.as_ptr(), pdbqt.as_ptr());
        let snapshot = ensemble::packed_ligand_snapshot(manifest, pdbqt).unwrap();
        assert_eq!(
            pointers,
            (
                snapshot.manifest_bytes.as_ptr(),
                snapshot.pdbqt_bytes.as_ptr()
            )
        );
    }

    #[test]
    fn packed_reads_recheck_both_payloads_after_open() {
        let (_scratch, library) = library();
        let row = library.row(1).unwrap();
        let entry = &library.manifest.rows[1];
        let path = library.root.join(PACK_NAME);
        let original = fs::read(&path).unwrap();
        row.verified_identity().unwrap();
        for offset in [entry.offset, entry.offset + entry.fdmol_len] {
            let mut changed = original.clone();
            changed[offset as usize] ^= 1;
            fs::write(&path, changed).unwrap();
            assert_eq!(row.verified_identity().unwrap_err(), "row 1: hash mismatch");
            assert_eq!(row.load().err().unwrap(), "row 1: hash mismatch");
            fs::write(&path, &original[..offset as usize + 1]).unwrap();
            assert!(row
                .verified_identity()
                .unwrap_err()
                .starts_with("row 1: pack read:"));
            assert!(row
                .load_with_pdbqt()
                .err()
                .unwrap()
                .starts_with("row 1: pack read:"));
            library.row(0).unwrap().verified_identity().unwrap();
        }
    }
}
