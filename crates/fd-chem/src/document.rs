//! Whole-file prepared-PDBQT parsing: record containers, atom identity and the
//! declared torsion tree. These parsers establish no covalent chemistry; see
//! [`crate::molecule`] for graph validation.

use crate::{parse_atom_record, ParseError, RawPdbqtAtom};
use std::collections::BTreeMap;

/// A rigid receptor document. `atoms` keeps exact input order.
#[derive(Clone, Debug, PartialEq)]
pub struct RawPdbqtReceptor {
    pub atoms: Vec<RawPdbqtAtom>,
    /// PDBQT serial to index in `atoms`.
    pub serial_to_index: BTreeMap<u32, usize>,
    /// Complete `REMARK` lines, verbatim apart from the line terminator.
    pub remarks: Vec<String>,
}

/// One declared `BRANCH`. Branches are stored in input order, so a parent branch
/// always precedes its children.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PdbqtBranch {
    pub parent_serial: u32,
    pub child_serial: u32,
    pub parent_atom_index: usize,
    pub child_atom_index: usize,
    /// Index of the enclosing branch; `None` when attached to `ROOT`.
    pub parent_branch: Option<usize>,
    /// Every atom declared inside this block, including nested branches, in
    /// input order. It includes the child atom and excludes the parent atom.
    pub subtree_atom_indices: Vec<usize>,
}

/// A ligand document with its declared (not yet chemically validated) tree.
#[derive(Clone, Debug, PartialEq)]
pub struct RawPdbqtLigand {
    pub atoms: Vec<RawPdbqtAtom>,
    pub serial_to_index: BTreeMap<u32, usize>,
    pub remarks: Vec<String>,
    /// Indices of atoms declared directly in `ROOT`.
    pub root_atom_indices: Vec<usize>,
    pub branches: Vec<PdbqtBranch>,
    /// The `TORSDOF` value; it need not equal `branches.len()`.
    pub torsdof: usize,
}

/// Structural reason a whole document was rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DocumentError {
    /// A record that this profile does not accept in this document role.
    UnsupportedRecord(String),
    /// Wrong number or syntax of fields on a structural record.
    MalformedRecord(&'static str),
    DuplicateSerial(u32),
    AtomOutsideBlock,
    MissingRoot,
    DuplicateRoot,
    UnmatchedEndRoot,
    UnclosedRoot,
    EmptyRoot,
    BranchOutsideTree,
    /// The `BRANCH` parent is not an earlier atom of the enclosing block.
    UnknownBranchParent(u32),
    /// The `BRANCH` child is not an atom declared directly in its own block.
    UnknownBranchChild(u32),
    UnmatchedEndBranch,
    MismatchedEndBranch {
        expected: (u32, u32),
        found: (u32, u32),
    },
    UnclosedBranch {
        parent_serial: u32,
        child_serial: u32,
    },
    MissingTorsdof,
    DuplicateTorsdof,
    InvalidTorsdof(String),
    RecordAfterTorsdof,
    NoAtoms,
}

impl std::fmt::Display for DocumentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedRecord(record) => write!(f, "unsupported PDBQT record {record:?}"),
            Self::MalformedRecord(record) => write!(f, "malformed {record} record"),
            Self::DuplicateSerial(serial) => write!(f, "duplicate atom serial {serial}"),
            Self::AtomOutsideBlock => f.write_str("ligand atom outside ROOT/BRANCH blocks"),
            Self::MissingRoot => f.write_str("missing ROOT block"),
            Self::DuplicateRoot => f.write_str("duplicate or nested ROOT"),
            Self::UnmatchedEndRoot => f.write_str("ENDROOT without an open ROOT"),
            Self::UnclosedRoot => f.write_str("unclosed ROOT block"),
            Self::EmptyRoot => f.write_str("ROOT block contains no atoms"),
            Self::BranchOutsideTree => f.write_str("BRANCH is only allowed after ENDROOT"),
            Self::UnknownBranchParent(serial) => write!(
                f,
                "BRANCH parent serial {serial} is not an earlier atom of the enclosing block"
            ),
            Self::UnknownBranchChild(serial) => write!(
                f,
                "BRANCH child serial {serial} is not an atom declared directly in its block"
            ),
            Self::UnmatchedEndBranch => f.write_str("ENDBRANCH without an open BRANCH"),
            Self::MismatchedEndBranch { expected, found } => write!(
                f,
                "ENDBRANCH {} {} does not match open BRANCH {} {}",
                found.0, found.1, expected.0, expected.1
            ),
            Self::UnclosedBranch {
                parent_serial,
                child_serial,
            } => write!(f, "unclosed BRANCH {parent_serial} {child_serial}"),
            Self::MissingTorsdof => f.write_str("missing TORSDOF"),
            Self::DuplicateTorsdof => f.write_str("duplicate TORSDOF"),
            Self::InvalidTorsdof(value) => write!(f, "invalid TORSDOF value {value:?}"),
            Self::RecordAfterTorsdof => {
                f.write_str("only REMARK and blank lines may follow TORSDOF")
            }
            Self::NoAtoms => f.write_str("document contains no ATOM/HETATM records"),
        }
    }
}

fn at(line: usize, error: DocumentError) -> ParseError {
    ParseError::Document { line, error }
}

fn check_text(line_number: usize, line: &str) -> Result<(), ParseError> {
    let error = if !line.is_ascii() {
        ParseError::NonAscii
    } else if line.bytes().any(|byte| byte.is_ascii_control()) {
        ParseError::ControlCharacter
    } else {
        return Ok(());
    };
    Err(ParseError::Line {
        line: line_number,
        error: Box::new(error),
    })
}

fn is_atom_line(line: &str) -> bool {
    line.starts_with("ATOM") || line.starts_with("HETATM")
}

#[derive(Default)]
struct AtomTable {
    atoms: Vec<RawPdbqtAtom>,
    serial_to_index: BTreeMap<u32, usize>,
}

impl AtomTable {
    fn push(&mut self, line_number: usize, line: &str) -> Result<usize, ParseError> {
        let atom = parse_atom_record(line).map_err(|error| ParseError::Line {
            line: line_number,
            error: Box::new(error),
        })?;
        let index = self.atoms.len();
        if self.serial_to_index.insert(atom.serial, index).is_some() {
            return Err(at(line_number, DocumentError::DuplicateSerial(atom.serial)));
        }
        self.atoms.push(atom);
        Ok(index)
    }
}

/// Parse a rigid receptor: `ATOM`, `HETATM`, `TER`, `REMARK` and blank lines.
/// Every other record, including models and flexible residues, is rejected.
pub fn parse_receptor_pdbqt(text: &str) -> Result<RawPdbqtReceptor, ParseError> {
    let mut table = AtomTable::default();
    let mut remarks = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let number = index + 1;
        check_text(number, line)?;
        if is_atom_line(line) {
            table.push(number, line)?;
            continue;
        }
        match line.split_ascii_whitespace().next() {
            None | Some("TER") => {}
            Some("REMARK") => remarks.push(line.to_owned()),
            Some(other) => {
                return Err(at(
                    number,
                    DocumentError::UnsupportedRecord(other.to_owned()),
                ))
            }
        }
    }
    if table.atoms.is_empty() {
        return Err(at(0, DocumentError::NoAtoms));
    }
    Ok(RawPdbqtReceptor {
        atoms: table.atoms,
        serial_to_index: table.serial_to_index,
        remarks,
    })
}

enum RootState {
    NotSeen,
    Open,
    Closed,
}

struct OpenBranch {
    branch: usize,
    direct_atoms: Vec<usize>,
}

fn serial_pair(
    line: usize,
    fields: &[&str],
    record: &'static str,
) -> Result<(u32, u32), ParseError> {
    let parse = |text: &str| {
        // `u32::from_str` also accepts a leading '+', which is not a serial.
        text.bytes()
            .all(|byte| byte.is_ascii_digit())
            .then(|| text.parse::<u32>().ok())
            .flatten()
    };
    match fields {
        [_, parent, child] => parse(parent).zip(parse(child)),
        _ => None,
    }
    .ok_or_else(|| at(line, DocumentError::MalformedRecord(record)))
}

/// Parse one ligand with `ROOT`/`ENDROOT`, nested `BRANCH`/`ENDBRANCH` and one
/// `TORSDOF`. `REMARK` lines are retained verbatim; `TER`, models, flexible
/// residues and all other records are rejected. Whether branch edges are
/// covalent and acyclic requires the separate authoritative graph.
pub fn parse_ligand_pdbqt(text: &str) -> Result<RawPdbqtLigand, ParseError> {
    let mut table = AtomTable::default();
    let mut remarks = Vec::new();
    let mut root = RootState::NotSeen;
    let mut root_atoms = Vec::new();
    let mut branches: Vec<PdbqtBranch> = Vec::new();
    let mut open: Vec<OpenBranch> = Vec::new();
    let mut torsdof = None;
    let mut last_line = 0;

    for (index, line) in text.lines().enumerate() {
        let number = index + 1;
        last_line = number;
        check_text(number, line)?;
        let fields: Vec<&str> = line.split_ascii_whitespace().collect();
        let Some(&keyword) = fields.first() else {
            continue;
        };
        if keyword == "REMARK" {
            remarks.push(line.to_owned());
            continue;
        }
        if torsdof.is_some() {
            let error = if keyword == "TORSDOF" {
                DocumentError::DuplicateTorsdof
            } else {
                DocumentError::RecordAfterTorsdof
            };
            return Err(at(number, error));
        }
        if is_atom_line(line) {
            if !matches!(root, RootState::Open) && open.is_empty() {
                return Err(at(number, DocumentError::AtomOutsideBlock));
            }
            let atom = table.push(number, line)?;
            match open.last_mut() {
                Some(block) => block.direct_atoms.push(atom),
                None => root_atoms.push(atom),
            }
            for block in &open {
                branches[block.branch].subtree_atom_indices.push(atom);
            }
            continue;
        }
        match keyword {
            "ROOT" | "ENDROOT" if fields.len() != 1 => {
                return Err(at(number, DocumentError::MalformedRecord("ROOT/ENDROOT")));
            }
            "ROOT" => {
                if !matches!(root, RootState::NotSeen) {
                    return Err(at(number, DocumentError::DuplicateRoot));
                }
                root = RootState::Open;
            }
            "ENDROOT" => {
                if !matches!(root, RootState::Open) {
                    return Err(at(number, DocumentError::UnmatchedEndRoot));
                }
                if root_atoms.is_empty() {
                    return Err(at(number, DocumentError::EmptyRoot));
                }
                root = RootState::Closed;
            }
            "BRANCH" => {
                if !matches!(root, RootState::Closed) {
                    return Err(at(number, DocumentError::BranchOutsideTree));
                }
                let (parent_serial, child_serial) = serial_pair(number, &fields, "BRANCH")?;
                let enclosing = open.last();
                let siblings = enclosing.map_or(&root_atoms, |block| &block.direct_atoms);
                let parent_atom_index = table
                    .serial_to_index
                    .get(&parent_serial)
                    .copied()
                    .filter(|atom| siblings.binary_search(atom).is_ok())
                    .ok_or_else(|| at(number, DocumentError::UnknownBranchParent(parent_serial)))?;
                if table.serial_to_index.contains_key(&child_serial) {
                    return Err(at(number, DocumentError::UnknownBranchChild(child_serial)));
                }
                let parent_branch = enclosing.map(|block| block.branch);
                open.push(OpenBranch {
                    branch: branches.len(),
                    direct_atoms: Vec::new(),
                });
                branches.push(PdbqtBranch {
                    parent_serial,
                    child_serial,
                    parent_atom_index,
                    // Resolved when the matching ENDBRANCH is read.
                    child_atom_index: 0,
                    parent_branch,
                    subtree_atom_indices: Vec::new(),
                });
            }
            "ENDBRANCH" => {
                let found = serial_pair(number, &fields, "ENDBRANCH")?;
                let block = open
                    .pop()
                    .ok_or_else(|| at(number, DocumentError::UnmatchedEndBranch))?;
                let branch = &mut branches[block.branch];
                let expected = (branch.parent_serial, branch.child_serial);
                if found != expected {
                    return Err(at(
                        number,
                        DocumentError::MismatchedEndBranch { expected, found },
                    ));
                }
                branch.child_atom_index = table
                    .serial_to_index
                    .get(&branch.child_serial)
                    .copied()
                    .filter(|atom| block.direct_atoms.binary_search(atom).is_ok())
                    .ok_or_else(|| at(number, DocumentError::UnknownBranchChild(expected.1)))?;
            }
            "TORSDOF" => {
                if matches!(root, RootState::NotSeen) {
                    return Err(at(number, DocumentError::MissingRoot));
                }
                if matches!(root, RootState::Open) {
                    return Err(at(number, DocumentError::UnclosedRoot));
                }
                if let Some(block) = open.last() {
                    let branch = &branches[block.branch];
                    return Err(at(
                        number,
                        DocumentError::UnclosedBranch {
                            parent_serial: branch.parent_serial,
                            child_serial: branch.child_serial,
                        },
                    ));
                }
                let [_, value] = fields[..] else {
                    return Err(at(number, DocumentError::MalformedRecord("TORSDOF")));
                };
                let parsed = value
                    .bytes()
                    .all(|byte| byte.is_ascii_digit())
                    .then(|| value.parse::<usize>().ok())
                    .flatten()
                    .ok_or_else(|| at(number, DocumentError::InvalidTorsdof(value.to_owned())))?;
                torsdof = Some(parsed);
            }
            other => {
                return Err(at(
                    number,
                    DocumentError::UnsupportedRecord(other.to_owned()),
                ))
            }
        }
    }

    match root {
        RootState::NotSeen => return Err(at(last_line, DocumentError::MissingRoot)),
        RootState::Open => return Err(at(last_line, DocumentError::UnclosedRoot)),
        RootState::Closed => {}
    }
    if let Some(block) = open.last() {
        let branch = &branches[block.branch];
        return Err(at(
            last_line,
            DocumentError::UnclosedBranch {
                parent_serial: branch.parent_serial,
                child_serial: branch.child_serial,
            },
        ));
    }
    let torsdof = torsdof.ok_or_else(|| at(last_line, DocumentError::MissingTorsdof))?;
    Ok(RawPdbqtLigand {
        atoms: table.atoms,
        serial_to_index: table.serial_to_index,
        remarks,
        root_atom_indices: root_atoms,
        branches,
        torsdof,
    })
}
