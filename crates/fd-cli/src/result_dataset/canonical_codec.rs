//! Canonical `fd-result-v1` Arrow codec. Self-contained on purpose (only
//! `fd_core::result_schema`, Arrow and Parquet), so the tests can include this
//! file and write datasets independently of the validator under test.
//!
//! The physical schema is *derived* from `fd_core::result_schema::table`; no
//! column list or identity formula is duplicated here. Rows travel as a typed
//! value tree ([`V`]) that is built and read recursively against the registry
//! `Field`, so nesting, nullability and type are checked in one place.
//!
//! The dock and screen publishers share row constructors and writer helpers.
use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BinaryArray, BooleanArray, Float64Array, Int32Array, ListArray, RecordBatch,
    StringArray, StructArray, UInt64Array,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType as Arrow, Field as ArrowField, Fields, Schema};
use fd_core::result_schema::{
    self as rs, AtomIdentity, AttemptRecord, AttemptStatus, Availability, BondIdentity,
    ConformerRef, CoordinateStage, DataType, EvaluationMode, EvaluationRecord, Field, FileMetadata,
    GeometryAssociation, MoleculeIdentity, MoleculeRef, Operation, PoseParent, PoseRecord,
    PoseRole, Precision, RankScope, RankScopeKind, ScoreComponent, ScoreStage, TableKind,
    TaskRecord, TaskStatus, TiePolicy, TorsionIdentity,
};

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn fail<T>(message: impl Into<String>) -> Result<T> {
    Err(message.into().into())
}

// ------------------------------------------------------------- value tree

/// One cell of a registry-typed row.
#[derive(Clone, Debug)]
pub enum V {
    Null,
    Utf8(String),
    UInt64(u64),
    Int32(i32),
    Float64(f64),
    Bool(bool),
    Binary(Vec<u8>),
    List(Vec<V>),
    Struct(Vec<V>),
}

impl V {
    pub fn s(v: &str) -> V {
        V::Utf8(v.to_owned())
    }
    pub fn os(v: Option<&str>) -> V {
        v.map_or(V::Null, V::s)
    }
    pub fn ou(v: Option<u64>) -> V {
        v.map_or(V::Null, V::UInt64)
    }
    pub fn oi(v: Option<i32>) -> V {
        v.map_or(V::Null, V::Int32)
    }
    pub fn of(v: Option<f64>) -> V {
        v.map_or(V::Null, V::Float64)
    }
    fn strings(v: &[String]) -> V {
        V::List(v.iter().map(|s| V::s(s)).collect())
    }
}

/// Ordered consumer of a decoded row or struct.
pub struct Cells(std::vec::IntoIter<V>);

impl Cells {
    fn new(values: Vec<V>) -> Self {
        Self(values.into_iter())
    }
    fn take(&mut self) -> Result<V> {
        self.0.next().ok_or_else(|| "row has too few cells".into())
    }
    fn finish(mut self) -> Result<()> {
        if self.0.next().is_some() {
            return fail("row has too many cells");
        }
        Ok(())
    }
    pub fn str(&mut self) -> Result<String> {
        match self.take()? {
            V::Utf8(s) => Ok(s),
            _ => fail("expected a non-null string"),
        }
    }
    pub fn opt_str(&mut self) -> Result<Option<String>> {
        match self.take()? {
            V::Null => Ok(None),
            V::Utf8(s) => Ok(Some(s)),
            _ => fail("expected a string"),
        }
    }
    pub fn u64(&mut self) -> Result<u64> {
        match self.take()? {
            V::UInt64(n) => Ok(n),
            _ => fail("expected a non-null uint64"),
        }
    }
    pub fn opt_u64(&mut self) -> Result<Option<u64>> {
        match self.take()? {
            V::Null => Ok(None),
            V::UInt64(n) => Ok(Some(n)),
            _ => fail("expected a uint64"),
        }
    }
    pub fn opt_i32(&mut self) -> Result<Option<i32>> {
        match self.take()? {
            V::Null => Ok(None),
            V::Int32(n) => Ok(Some(n)),
            _ => fail("expected an int32"),
        }
    }
    pub fn opt_f64(&mut self) -> Result<Option<f64>> {
        match self.take()? {
            V::Null => Ok(None),
            V::Float64(n) => Ok(Some(n)),
            _ => fail("expected a float64"),
        }
    }
    pub fn bool(&mut self) -> Result<bool> {
        match self.take()? {
            V::Bool(b) => Ok(b),
            _ => fail("expected a non-null boolean"),
        }
    }
    pub fn opt_bool(&mut self) -> Result<Option<bool>> {
        match self.take()? {
            V::Null => Ok(None),
            V::Bool(b) => Ok(Some(b)),
            _ => fail("expected a boolean"),
        }
    }
    pub fn opt_bytes(&mut self) -> Result<Option<Vec<u8>>> {
        match self.take()? {
            V::Null => Ok(None),
            V::Binary(b) => Ok(Some(b)),
            _ => fail("expected binary"),
        }
    }
    pub fn list(&mut self) -> Result<Vec<V>> {
        match self.take()? {
            V::List(items) => Ok(items),
            _ => fail("expected a non-null list"),
        }
    }
    pub fn opt_list(&mut self) -> Result<Option<Vec<V>>> {
        match self.take()? {
            V::Null => Ok(None),
            V::List(items) => Ok(Some(items)),
            _ => fail("expected a list"),
        }
    }
}

fn structs(items: Vec<V>) -> Result<Vec<Cells>> {
    items
        .into_iter()
        .map(|v| match v {
            V::Struct(cells) => Ok(Cells::new(cells)),
            _ => fail("expected a struct item"),
        })
        .collect()
}

// ----------------------------------------------------- registry -> Arrow

fn arrow_type(t: &DataType) -> Arrow {
    match t {
        DataType::Utf8 => Arrow::Utf8,
        DataType::UInt64 => Arrow::UInt64,
        DataType::Int32 => Arrow::Int32,
        DataType::Float64 => Arrow::Float64,
        DataType::Boolean => Arrow::Boolean,
        DataType::Binary => Arrow::Binary,
        DataType::List(item) => Arrow::List(Arc::new(arrow_field(item))),
        DataType::Struct(fields) => Arrow::Struct(fields.iter().map(arrow_field).collect()),
    }
}

fn arrow_field(f: &Field) -> ArrowField {
    ArrowField::new(f.name, arrow_type(&f.data_type), f.nullable)
}

/// The exact physical schema of one table (without file metadata).
pub fn schema(kind: TableKind) -> Schema {
    Schema::new(
        rs::table(kind)
            .fields
            .iter()
            .map(arrow_field)
            .collect::<Vec<_>>(),
    )
}

/// Persisted key/value metadata of one file, straight from the registry.
pub fn metadata(kind: TableKind, run_id: &str, chunk_id: &str) -> Result<HashMap<String, String>> {
    Ok(FileMetadata::current(kind, run_id, chunk_id)?
        .to_pairs()
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect())
}

/// Reject a file whose Arrow schema or metadata is not exactly the registry's
/// for `kind`, `run_id` and `chunk_id`.
pub fn check_file_schema(
    kind: TableKind,
    actual: &Schema,
    run_id: &str,
    chunk_id: &str,
) -> Result<()> {
    if actual.fields() != schema(kind).fields() {
        return fail(format!(
            "{} physical schema differs from fd-result-v1",
            kind.as_str()
        ));
    }
    let pairs: Vec<(String, String)> = actual
        .metadata()
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let meta = FileMetadata::from_pairs(&pairs)?;
    if meta.table != kind
        || meta.run_id != run_id
        || meta.chunk_id != chunk_id
        || meta.schema_minor != rs::SCHEMA_MINOR
        || meta.schema_fingerprint != rs::schema_fingerprint(kind)
    {
        return fail(format!(
            "{} metadata differs from the manifest or registry",
            kind.as_str()
        ));
    }
    Ok(())
}

// ------------------------------------------------------ values -> arrays

fn null_check(f: &Field, vals: &[V]) -> Result<Option<arrow_buffer::NullBuffer>> {
    let nulls: Vec<bool> = vals.iter().map(|v| !matches!(v, V::Null)).collect();
    if !f.nullable && nulls.iter().any(|valid| !valid) {
        return fail(format!("null in required field {}", f.name));
    }
    Ok(nulls
        .iter()
        .any(|valid| !valid)
        .then(|| arrow_buffer::NullBuffer::from(nulls)))
}

macro_rules! scalar {
    ($f:expr, $vals:expr, $variant:ident, $array:ty) => {{
        let mut out = Vec::with_capacity($vals.len());
        for v in $vals {
            out.push(match v {
                V::Null => None,
                V::$variant(x) => Some(x.clone()),
                _ => return fail(format!("wrong value type for field {}", $f.name)),
            });
        }
        null_check($f, $vals)?;
        Arc::new(<$array>::from(out)) as ArrayRef
    }};
}

/// Build the array of one registry field from its values.
pub fn build(f: &Field, vals: &[V]) -> Result<ArrayRef> {
    Ok(match f.data_type {
        DataType::Utf8 => scalar!(f, vals, Utf8, StringArray),
        DataType::UInt64 => scalar!(f, vals, UInt64, UInt64Array),
        DataType::Int32 => scalar!(f, vals, Int32, Int32Array),
        DataType::Float64 => scalar!(f, vals, Float64, Float64Array),
        DataType::Boolean => scalar!(f, vals, Bool, BooleanArray),
        DataType::Binary => {
            let mut out: Vec<Option<Vec<u8>>> = Vec::with_capacity(vals.len());
            for v in vals {
                out.push(match v {
                    V::Null => None,
                    V::Binary(b) => Some(b.clone()),
                    _ => return fail(format!("wrong value type for field {}", f.name)),
                });
            }
            null_check(f, vals)?;
            Arc::new(BinaryArray::from_iter(out)) as ArrayRef
        }
        DataType::List(item) => {
            let validity = null_check(f, vals)?;
            let mut lengths = Vec::with_capacity(vals.len());
            let mut flat = Vec::new();
            for v in vals {
                match v {
                    V::Null => lengths.push(0),
                    V::List(items) => {
                        lengths.push(items.len());
                        flat.extend(items.iter().cloned());
                    }
                    _ => return fail(format!("wrong value type for field {}", f.name)),
                }
            }
            if flat.len() > i32::MAX as usize {
                return fail("list offsets exceed the Arrow limit");
            }
            let child = build(item, &flat)?;
            Arc::new(ListArray::try_new(
                Arc::new(arrow_field(item)),
                OffsetBuffer::from_lengths(lengths),
                child,
                validity,
            )?)
        }
        DataType::Struct(fields) => {
            if vals.iter().any(|v| matches!(v, V::Null)) {
                return fail(format!("null struct in field {}", f.name));
            }
            let mut columns: Vec<Vec<V>> = vec![Vec::with_capacity(vals.len()); fields.len()];
            for v in vals {
                let V::Struct(cells) = v else {
                    return fail(format!("wrong value type for field {}", f.name));
                };
                if cells.len() != fields.len() {
                    return fail(format!("struct {} has the wrong field count", f.name));
                }
                for (column, cell) in columns.iter_mut().zip(cells) {
                    column.push(cell.clone());
                }
            }
            let arrays = fields
                .iter()
                .zip(&columns)
                .map(|(field, column)| build(field, column))
                .collect::<Result<Vec<_>>>()?;
            let arrow_fields: Fields = fields.iter().map(arrow_field).collect();
            Arc::new(StructArray::try_new(arrow_fields, arrays, None)?)
        }
    })
}

/// Encode rows (one `Vec<V>` per row, registry column order) as one batch.
pub fn encode(
    kind: TableKind,
    rows: &[Vec<V>],
    metadata: HashMap<String, String>,
) -> Result<RecordBatch> {
    let table = rs::table(kind);
    let mut arrays = Vec::with_capacity(table.fields.len());
    for (i, f) in table.fields.iter().enumerate() {
        let mut column = Vec::with_capacity(rows.len());
        for row in rows {
            column.push(row.get(i).ok_or("row has too few cells")?.clone());
        }
        if rows.iter().any(|r| r.len() != table.fields.len()) {
            return fail("row has the wrong cell count");
        }
        arrays.push(build(f, &column)?);
    }
    Ok(RecordBatch::try_new_with_options(
        Arc::new(schema(kind).with_metadata(metadata)),
        arrays,
        &arrow_array::RecordBatchOptions::new().with_row_count(Some(rows.len())),
    )?)
}

// ------------------------------------------------------ arrays -> values

fn downcast<'a, T: 'static>(a: &'a dyn Array, f: &Field) -> Result<&'a T> {
    a.as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| format!("column {} has the wrong physical type", f.name).into())
}

/// Move nested cells once, without duplicating list and string allocations.
fn rows_from_columns(n: usize, columns: Vec<Vec<V>>) -> Result<Vec<Vec<V>>> {
    let mut rows: Vec<_> = (0..n).map(|_| Vec::with_capacity(columns.len())).collect();
    for column in columns {
        if column.len() != n {
            return fail("unexpected column length");
        }
        for (row, value) in rows.iter_mut().zip(column) {
            row.push(value);
        }
    }
    Ok(rows)
}

/// Read the values of one registry field.
pub fn read(f: &Field, a: &dyn Array) -> Result<Vec<V>> {
    let n = a.len();
    let required = |a: &dyn Array| -> Result<()> {
        if !f.nullable && a.null_count() != 0 {
            return fail(format!("null in required field {}", f.name));
        }
        Ok(())
    };
    required(a)?;
    macro_rules! prim {
        ($array:ty, $variant:ident, $get:expr) => {{
            let x = downcast::<$array>(a, f)?;
            (0..n)
                .map(|i| {
                    if x.is_null(i) {
                        V::Null
                    } else {
                        V::$variant($get(x, i))
                    }
                })
                .collect()
        }};
    }
    Ok(match f.data_type {
        DataType::Utf8 => prim!(StringArray, Utf8, |x: &StringArray, i| x
            .value(i)
            .to_owned()),
        DataType::UInt64 => prim!(UInt64Array, UInt64, |x: &UInt64Array, i| x.value(i)),
        DataType::Int32 => prim!(Int32Array, Int32, |x: &Int32Array, i| x.value(i)),
        DataType::Float64 => prim!(Float64Array, Float64, |x: &Float64Array, i| x.value(i)),
        DataType::Boolean => prim!(BooleanArray, Bool, |x: &BooleanArray, i| x.value(i)),
        DataType::Binary => prim!(BinaryArray, Binary, |x: &BinaryArray, i| x
            .value(i)
            .to_vec()),
        DataType::List(item) => {
            let x = downcast::<ListArray>(a, f)?;
            let mut children = read(item, x.values().as_ref())?;
            let offsets = x.value_offsets();
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                if x.is_null(i) {
                    out.push(V::Null);
                    continue;
                }
                let (start, end) = (
                    usize::try_from(offsets[i])?,
                    usize::try_from(offsets[i + 1])?,
                );
                // Arrow list ranges are disjoint. Use absolute offsets even
                // for slices and null parents with nonempty child spans.
                let range = children
                    .get_mut(start..end)
                    .ok_or("list offsets exceed values")?;
                out.push(V::List(
                    range
                        .iter_mut()
                        .map(|v| std::mem::replace(v, V::Null))
                        .collect(),
                ));
            }
            out
        }
        DataType::Struct(fields) => {
            let x = downcast::<StructArray>(a, f)?;
            if x.num_columns() != fields.len() || x.null_count() != 0 {
                return fail(format!("struct {} has the wrong shape", f.name));
            }
            let columns = fields
                .iter()
                .zip(x.columns())
                .map(|(field, column)| read(field, column.as_ref()))
                .collect::<Result<Vec<_>>>()?;
            rows_from_columns(n, columns)?
                .into_iter()
                .map(V::Struct)
                .collect()
        }
    })
}

/// Decode a batch into rows (registry column order).
pub fn decode(kind: TableKind, batch: &RecordBatch) -> Result<Vec<Vec<V>>> {
    let table = rs::table(kind);
    if batch.num_columns() != table.fields.len() {
        return fail("unexpected column count");
    }
    let columns = table
        .fields
        .iter()
        .zip(batch.columns())
        .map(|(f, a)| read(f, a.as_ref()))
        .collect::<Result<Vec<_>>>()?;
    rows_from_columns(batch.num_rows(), columns)
}

// --------------------------------------------------------------- row types

#[cfg_attr(test, derive(Clone))]
pub struct MoleculeRow {
    pub identity: MoleculeIdentity,
    pub molecule_id: String,
    pub source_sha256: String,
    pub mapping_policy: String,
    pub stereo_authority: Option<String>,
}

impl MoleculeRow {
    /// A row whose `molecule_id` is the canonical content identity.
    pub fn new(
        identity: MoleculeIdentity,
        source_sha256: &str,
        mapping_policy: &str,
    ) -> Result<Self> {
        Ok(Self {
            molecule_id: rs::molecule_id(&identity)?,
            identity,
            source_sha256: source_sha256.to_owned(),
            mapping_policy: mapping_policy.to_owned(),
            stereo_authority: None,
        })
    }

    pub fn cells(&self, chunk: &str) -> Vec<V> {
        let m = &self.identity;
        let atoms = m
            .atoms
            .iter()
            .enumerate()
            .map(|(i, a)| {
                V::Struct(vec![
                    V::UInt64(i as u64),
                    V::s(&a.element),
                    V::os(a.atom_name.as_deref()),
                    V::ou(a.serial),
                    V::oi(a.formal_charge),
                    V::of(a.partial_charge),
                    V::s(&a.raw_type),
                    V::oi(a.isotope),
                    V::s(&a.h_state),
                ])
            })
            .collect();
        vec![
            V::s(chunk),
            V::s(&self.molecule_id),
            V::s(&m.role),
            V::s(&m.prepared_schema),
            V::s(&m.chemical_state_id),
            V::s(&self.source_sha256),
            V::s(&self.mapping_policy),
            V::UInt64(m.atoms.len() as u64),
            V::List(atoms),
            m.bonds.as_ref().map_or(V::Null, |bonds| {
                V::List(
                    bonds
                        .iter()
                        .map(|b| {
                            V::Struct(vec![
                                V::UInt64(b.atom_a),
                                V::UInt64(b.atom_b),
                                V::s(&b.order),
                                V::os(b.stereo.as_deref()),
                            ])
                        })
                        .collect(),
                )
            }),
            V::s(&m.bond_source),
            m.torsions.as_ref().map_or(V::Null, |torsions| {
                V::List(
                    torsions
                        .iter()
                        .map(|t| {
                            V::Struct(vec![
                                V::UInt64(t.parent_atom),
                                V::UInt64(t.child_atom),
                                V::List(t.moving_atoms.iter().map(|a| V::UInt64(*a)).collect()),
                            ])
                        })
                        .collect(),
                )
            }),
            V::s(&m.hydrogen_policy),
            V::os(self.stereo_authority.as_deref()),
            V::oi(m.net_charge),
        ]
    }

    fn from_cells(row: Vec<V>, chunk: &str) -> Result<Self> {
        let mut c = Cells::new(row);
        expect_chunk(&mut c, chunk)?;
        let molecule_id = c.str()?;
        let role = c.str()?;
        let prepared_schema = c.str()?;
        let chemical_state_id = c.str()?;
        let source_sha256 = c.str()?;
        let mapping_policy = c.str()?;
        let atom_count = c.u64()?;
        let mut atoms = Vec::new();
        for (i, mut a) in structs(c.list()?)?.into_iter().enumerate() {
            if a.u64()? != i as u64 {
                return fail("atom_index must equal the atom position");
            }
            atoms.push(AtomIdentity {
                element: a.str()?,
                atom_name: a.opt_str()?,
                serial: a.opt_u64()?,
                formal_charge: a.opt_i32()?,
                partial_charge: a.opt_f64()?,
                raw_type: a.str()?,
                isotope: a.opt_i32()?,
                h_state: a.str()?,
            });
            a.finish()?;
        }
        if atom_count != atoms.len() as u64 {
            return fail("molecule atom_count differs from its atom list");
        }
        let bonds = c
            .opt_list()?
            .map(|list| {
                structs(list)?
                    .into_iter()
                    .map(|mut b| {
                        let bond = BondIdentity {
                            atom_a: b.u64()?,
                            atom_b: b.u64()?,
                            order: b.str()?,
                            stereo: b.opt_str()?,
                        };
                        b.finish()?;
                        Ok(bond)
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?;
        let bond_source = c.str()?;
        let torsions = c
            .opt_list()?
            .map(|list| {
                structs(list)?
                    .into_iter()
                    .map(|mut t| {
                        let torsion = TorsionIdentity {
                            parent_atom: t.u64()?,
                            child_atom: t.u64()?,
                            moving_atoms: t
                                .list()?
                                .into_iter()
                                .map(|v| match v {
                                    V::UInt64(n) => Ok(n),
                                    _ => fail("moving atom must be uint64"),
                                })
                                .collect::<Result<_>>()?,
                        };
                        t.finish()?;
                        Ok(torsion)
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?;
        let hydrogen_policy = c.str()?;
        let stereo_authority = c.opt_str()?;
        let net_charge = c.opt_i32()?;
        c.finish()?;
        Ok(Self {
            identity: MoleculeIdentity {
                role,
                prepared_schema,
                chemical_state_id,
                net_charge,
                hydrogen_policy,
                bond_source,
                atoms,
                bonds,
                torsions,
            },
            molecule_id,
            source_sha256,
            mapping_policy,
            stereo_authority,
        })
    }
}

#[cfg_attr(test, derive(Clone))]
pub struct ConformerRow {
    pub conformer_id: String,
    pub molecule_id: String,
    pub frame_id: String,
    pub atom_count: u64,
    pub coordinates_xyz: Vec<f64>,
    pub source_digest: String,
    pub member_id: Option<String>,
    pub generator_id: Option<String>,
    pub parent_conformer_id: Option<String>,
    pub template_payload: Option<Vec<u8>>,
}

impl ConformerRow {
    /// A row whose `conformer_id` is the canonical content identity.
    pub fn new(
        molecule_id: &str,
        frame_id: &str,
        coordinates_xyz: Vec<f64>,
        source_digest: &str,
    ) -> Result<Self> {
        let atom_count = (coordinates_xyz.len() / 3) as u64;
        Ok(Self {
            conformer_id: rs::conformer_id(molecule_id, frame_id, atom_count, &coordinates_xyz)?,
            molecule_id: molecule_id.to_owned(),
            frame_id: frame_id.to_owned(),
            atom_count,
            coordinates_xyz,
            source_digest: source_digest.to_owned(),
            member_id: None,
            generator_id: None,
            parent_conformer_id: None,
            template_payload: None,
        })
    }

    pub fn cells(&self, chunk: &str) -> Vec<V> {
        vec![
            V::s(chunk),
            V::s(&self.conformer_id),
            V::s(&self.molecule_id),
            V::s(&self.frame_id),
            V::UInt64(self.atom_count),
            V::List(
                self.coordinates_xyz
                    .iter()
                    .map(|x| V::Float64(*x))
                    .collect(),
            ),
            V::s(&self.source_digest),
            V::os(self.member_id.as_deref()),
            V::os(self.generator_id.as_deref()),
            V::os(self.parent_conformer_id.as_deref()),
            self.template_payload.clone().map_or(V::Null, V::Binary),
        ]
    }

    fn from_cells(row: Vec<V>, chunk: &str) -> Result<Self> {
        let mut c = Cells::new(row);
        expect_chunk(&mut c, chunk)?;
        let out = Self {
            conformer_id: c.str()?,
            molecule_id: c.str()?,
            frame_id: c.str()?,
            atom_count: c.u64()?,
            coordinates_xyz: floats(c.list()?)?,
            source_digest: c.str()?,
            member_id: c.opt_str()?,
            generator_id: c.opt_str()?,
            parent_conformer_id: c.opt_str()?,
            template_payload: c.opt_bytes()?,
        };
        c.finish()?;
        Ok(out)
    }
}

fn floats(list: Vec<V>) -> Result<Vec<f64>> {
    list.into_iter()
        .map(|v| match v {
            V::Float64(x) => Ok(x),
            _ => fail("coordinate must be a non-null float64"),
        })
        .collect()
}

fn expect_chunk(c: &mut Cells, chunk: &str) -> Result<()> {
    if c.str()? != chunk {
        return fail("row chunk_id differs from the manifest chunk");
    }
    Ok(())
}

#[cfg_attr(test, derive(Clone))]
pub struct TaskRow {
    pub record: TaskRecord,
    pub error_message: Option<String>,
    pub input_ligand_ref: Option<String>,
    pub input_receptor_refs: Vec<String>,
}

impl TaskRow {
    pub fn new(record: TaskRecord) -> Self {
        Self {
            record,
            error_message: None,
            input_ligand_ref: None,
            input_receptor_refs: Vec::new(),
        }
    }

    pub fn cells(&self, chunk: &str) -> Vec<V> {
        let t = &self.record;
        let attempts = t
            .attempts
            .iter()
            .map(|a| {
                V::Struct(vec![
                    V::s(&a.attempt_id),
                    V::UInt64(a.retry_ordinal),
                    V::s(a.status.as_str()),
                    V::ou(a.spent_evaluations),
                    V::os(a.execution_identity_id.as_deref()),
                ])
            })
            .collect();
        let scopes = t
            .rank_scopes
            .iter()
            .map(|s| {
                V::Struct(vec![
                    V::s(&s.scope_id),
                    V::s(s.kind.as_str()),
                    V::s(&s.comparison_group_id),
                    V::s(s.final_stage.as_str()),
                    V::s(rs::score_direction_label(s.direction)),
                    V::s(s.tie_policy.as_str()),
                    V::Bool(s.primary),
                ])
            })
            .collect();
        vec![
            V::s(chunk),
            V::s(&t.run_id),
            V::s(&t.task_id),
            V::UInt64(t.logical_ordinal),
            V::s(t.operation.as_str()),
            V::s(&t.request_digest),
            V::os(t.execution_identity_id.as_deref()),
            V::s(t.status.as_str()),
            V::os(t.error_code.as_deref()),
            V::os(self.error_message.as_deref()),
            V::UInt64(t.requested_modes),
            V::UInt64(t.retained_count),
            V::ou(t.work_evaluations),
            V::List(attempts),
            V::List(scopes),
            V::os(self.input_ligand_ref.as_deref()),
            V::strings(&self.input_receptor_refs),
        ]
    }

    fn from_cells(row: Vec<V>, chunk: &str) -> Result<Self> {
        let mut c = Cells::new(row);
        expect_chunk(&mut c, chunk)?;
        let run_id = c.str()?;
        let task_id = c.str()?;
        let logical_ordinal = c.u64()?;
        let operation = Operation::parse(&c.str()?)?;
        let request_digest = c.str()?;
        let execution_identity_id = c.opt_str()?;
        let status = TaskStatus::parse(&c.str()?)?;
        let error_code = c.opt_str()?;
        let error_message = c.opt_str()?;
        let requested_modes = c.u64()?;
        let retained_count = c.u64()?;
        let work_evaluations = c.opt_u64()?;
        let mut attempts = Vec::new();
        for mut a in structs(c.list()?)? {
            attempts.push(AttemptRecord {
                attempt_id: a.str()?,
                retry_ordinal: a.u64()?,
                status: AttemptStatus::parse(&a.str()?)?,
                spent_evaluations: a.opt_u64()?,
                execution_identity_id: a.opt_str()?,
            });
            a.finish()?;
        }
        let mut rank_scopes = Vec::new();
        for mut s in structs(c.list()?)? {
            rank_scopes.push(RankScope {
                scope_id: s.str()?,
                kind: RankScopeKind::parse(&s.str()?)?,
                comparison_group_id: s.str()?,
                final_stage: ScoreStage::parse(&s.str()?)?,
                direction: rs::parse_score_direction(&s.str()?)?,
                tie_policy: TiePolicy::parse(&s.str()?)?,
                primary: s.bool()?,
            });
            s.finish()?;
        }
        let input_ligand_ref = c.opt_str()?;
        let input_receptor_refs = c
            .list()?
            .into_iter()
            .map(|v| match v {
                V::Utf8(s) => Ok(s),
                _ => fail("receptor ref must be a string"),
            })
            .collect::<Result<_>>()?;
        c.finish()?;
        Ok(Self {
            record: TaskRecord {
                task_id,
                run_id,
                logical_ordinal,
                operation,
                request_digest,
                execution_identity_id,
                status,
                error_code,
                requested_modes,
                retained_count,
                work_evaluations,
                attempts,
                rank_scopes,
            },
            error_message,
            input_ligand_ref,
            input_receptor_refs,
        })
    }
}

#[cfg_attr(test, derive(Clone))]
pub struct PoseRow {
    pub record: PoseRecord,
    /// Flat copy of the primary scope's comparison group (null when unranked).
    pub comparison_group_id: Option<String>,
}

impl PoseRow {
    pub fn cells(&self, chunk: &str) -> Vec<V> {
        let p = &self.record;
        let flat = p.flat_projection();
        let evaluations = p
            .evaluations
            .iter()
            .map(|e| {
                let components = e
                    .components
                    .iter()
                    .map(|c| {
                        V::Struct(vec![
                            V::s(&c.term_id),
                            V::of(c.value),
                            V::s(&c.unit),
                            V::s(c.availability.as_str()),
                            V::os(c.reason.as_deref()),
                        ])
                    })
                    .collect();
                V::Struct(vec![
                    V::s(e.stage.as_str()),
                    V::os(e.geometry_id.as_deref()),
                    V::s(e.geometry_association.as_str()),
                    V::s(&e.profile_id),
                    V::s(&e.profile_version),
                    V::s(&e.parameter_digest),
                    V::s(e.evaluation_mode.as_str()),
                    V::s(e.precision.as_str()),
                    V::s(rs::score_direction_label(e.direction)),
                    V::s(&e.unit),
                    V::s(&e.reference_convention),
                    V::os(e.reference_id.as_deref()),
                    V::of(e.rank_score),
                    V::of(e.reported_score),
                    V::of(e.search_objective),
                    V::List(components),
                ])
            })
            .collect();
        vec![
            V::s(chunk),
            V::s(&p.pose_id),
            V::s(&p.task_id),
            V::s(&p.attempt_id),
            V::UInt64(p.candidate_id),
            V::os(p.parent.as_ref().map(|x| x.pose_id.as_str())),
            p.parent.as_ref().map_or(V::Null, |x| V::Bool(x.persisted)),
            V::s(p.role.as_str()),
            V::s(p.stage.as_str()),
            V::s(&p.ligand_conformer_id),
            V::s(&p.receptor_conformer_id),
            V::s(&p.frame_id),
            V::UInt64(p.atom_count),
            V::List(p.coordinates_xyz.iter().map(|x| V::Float64(*x)).collect()),
            V::ou(p.rank),
            V::os(p.rank_scope_id.as_deref()),
            V::ou(p.source_rank),
            V::List(evaluations),
            V::ou(p.designated_evaluation.map(|i| i as u64)),
            V::of(flat.as_ref().and_then(|f| f.rank_score)),
            V::of(flat.as_ref().and_then(|f| f.reported_score)),
            V::of(flat.as_ref().and_then(|f| f.search_objective)),
            V::os(
                flat.as_ref()
                    .map(|f| rs::score_direction_label(f.direction)),
            ),
            V::os(flat.as_ref().map(|f| f.unit.as_str())),
            V::os(flat.as_ref().map(|f| f.profile_id.as_str())),
            V::os(self.comparison_group_id.as_deref()),
            V::Bool(p.valid),
            V::s(&p.validity_status),
        ]
    }

    fn from_cells(row: Vec<V>, chunk: &str) -> Result<Self> {
        let mut c = Cells::new(row);
        expect_chunk(&mut c, chunk)?;
        let pose_id = c.str()?;
        let task_id = c.str()?;
        let attempt_id = c.str()?;
        let candidate_id = c.u64()?;
        let parent_id = c.opt_str()?;
        let parent_persisted = c.opt_bool()?;
        let parent = match (parent_id, parent_persisted) {
            (Some(pose_id), Some(persisted)) => Some(PoseParent { pose_id, persisted }),
            (None, None) => None,
            _ => return fail("parent_pose_id and parent_persisted must be null together"),
        };
        let role = PoseRole::parse(&c.str()?)?;
        let stage = CoordinateStage::parse(&c.str()?)?;
        let ligand_conformer_id = c.str()?;
        let receptor_conformer_id = c.str()?;
        let frame_id = c.str()?;
        let atom_count = c.u64()?;
        let coordinates_xyz = floats(c.list()?)?;
        let rank = c.opt_u64()?;
        let rank_scope_id = c.opt_str()?;
        let source_rank = c.opt_u64()?;
        let mut evaluations = Vec::new();
        for mut e in structs(c.list()?)? {
            let stage = ScoreStage::parse(&e.str()?)?;
            let geometry_id = e.opt_str()?;
            let geometry_association = GeometryAssociation::parse(&e.str()?)?;
            let profile_id = e.str()?;
            let profile_version = e.str()?;
            let parameter_digest = e.str()?;
            let evaluation_mode = EvaluationMode::parse(&e.str()?)?;
            let precision = Precision::parse(&e.str()?)?;
            let direction = rs::parse_score_direction(&e.str()?)?;
            let unit = e.str()?;
            let reference_convention = e.str()?;
            let reference_id = e.opt_str()?;
            let rank_score = e.opt_f64()?;
            let reported_score = e.opt_f64()?;
            let search_objective = e.opt_f64()?;
            let mut components = Vec::new();
            for mut k in structs(e.list()?)? {
                let term_id = k.str()?;
                let value = k.opt_f64()?;
                let unit = k.str()?;
                let availability = Availability::parse(&k.str()?)?;
                let reason = k.opt_str()?;
                k.finish()?;
                components.push(ScoreComponent {
                    term_id,
                    unit,
                    availability,
                    value,
                    reason,
                });
            }
            e.finish()?;
            evaluations.push(EvaluationRecord {
                stage,
                geometry_association,
                geometry_id,
                profile_id,
                profile_version,
                parameter_digest,
                evaluation_mode,
                precision,
                direction,
                unit,
                reference_convention,
                reference_id,
                rank_score,
                reported_score,
                search_objective,
                components,
            });
        }
        let designated_evaluation = c
            .opt_u64()?
            .map(usize::try_from)
            .transpose()
            .map_err(|_| "designated_evaluation overflows")?;
        let flat_rank = c.opt_f64()?;
        let flat_reported = c.opt_f64()?;
        let flat_objective = c.opt_f64()?;
        let flat_direction = c.opt_str()?;
        let flat_unit = c.opt_str()?;
        let flat_profile = c.opt_str()?;
        let comparison_group_id = c.opt_str()?;
        let valid = c.bool()?;
        let validity_status = c.str()?;
        c.finish()?;
        let record = PoseRecord {
            pose_id,
            task_id,
            attempt_id,
            candidate_id,
            parent,
            role,
            stage,
            ligand_conformer_id,
            receptor_conformer_id,
            frame_id,
            atom_count,
            coordinates_xyz,
            rank,
            rank_scope_id,
            source_rank,
            evaluations,
            designated_evaluation,
            valid,
            validity_status,
        };
        // Reject non-finite / inconsistent evaluations before projecting.
        record.validate()?;
        let flat = match (flat_direction, flat_unit, flat_profile) {
            (Some(direction), Some(unit), Some(profile_id)) => Some(rs::FlatScore {
                rank_score: flat_rank,
                reported_score: flat_reported,
                search_objective: flat_objective,
                direction: rs::parse_score_direction(&direction)?,
                unit,
                profile_id,
            }),
            (None, None, None)
                if flat_rank.is_none() && flat_reported.is_none() && flat_objective.is_none() =>
            {
                None
            }
            _ => return fail("flat score columns are partially populated"),
        };
        record.check_flat_projection(flat.as_ref())?;
        Ok(Self {
            record,
            comparison_group_id,
        })
    }
}

// ----------------------------------------------------------------- chunk

/// One decoded chunk with all four tables.
#[derive(Default)]
#[cfg_attr(test, derive(Clone))]
pub struct Chunk {
    pub molecules: Vec<MoleculeRow>,
    pub conformers: Vec<ConformerRow>,
    pub tasks: Vec<TaskRow>,
    pub poses: Vec<PoseRow>,
}

pub const MAX_MOLECULES: usize = 8192;
pub const MAX_CONFORMERS: usize = 16384;
pub const MAX_TASKS: usize = 4096;
pub const MAX_POSES: usize = 32768;

/// Largest accepted row count of one table.
pub fn row_cap(kind: TableKind) -> usize {
    match kind {
        TableKind::Molecules => MAX_MOLECULES,
        TableKind::Conformers => MAX_CONFORMERS,
        TableKind::Tasks => MAX_TASKS,
        TableKind::Poses => MAX_POSES,
    }
}

impl Chunk {
    /// Typed row count of one table, available without converting any cells.
    pub fn row_count(&self, kind: TableKind) -> usize {
        match kind {
            TableKind::Molecules => self.molecules.len(),
            TableKind::Conformers => self.conformers.len(),
            TableKind::Tasks => self.tasks.len(),
            TableKind::Poses => self.poses.len(),
        }
    }

    /// Encode one table; cells exist for at most `BATCH_ROWS` rows at a time.
    pub fn table_batches(
        &self,
        kind: TableKind,
        run_id: &str,
        chunk: &str,
    ) -> Result<Vec<RecordBatch>> {
        match kind {
            TableKind::Molecules => {
                encode_batches(kind, &self.molecules, run_id, chunk, |r| r.cells(chunk))
            }
            TableKind::Conformers => {
                encode_batches(kind, &self.conformers, run_id, chunk, |r| r.cells(chunk))
            }
            TableKind::Tasks => {
                encode_batches(kind, &self.tasks, run_id, chunk, |r| r.cells(chunk))
            }
            TableKind::Poses => {
                encode_batches(kind, &self.poses, run_id, chunk, |r| r.cells(chunk))
            }
        }
    }

    /// Whole-table conversion, kept for test fixtures that need raw cells.
    #[cfg(test)]
    pub fn table_rows(&self, kind: TableKind, chunk: &str) -> Vec<Vec<V>> {
        match kind {
            TableKind::Molecules => self.molecules.iter().map(|r| r.cells(chunk)).collect(),
            TableKind::Conformers => self.conformers.iter().map(|r| r.cells(chunk)).collect(),
            TableKind::Tasks => self.tasks.iter().map(|r| r.cells(chunk)).collect(),
            TableKind::Poses => self.poses.iter().map(|r| r.cells(chunk)).collect(),
        }
    }

    /// Append the rows of one decoded batch.
    pub fn push_batch(&mut self, kind: TableKind, batch: &RecordBatch, chunk: &str) -> Result<()> {
        for row in decode(kind, batch)? {
            match kind {
                TableKind::Molecules => self.molecules.push(MoleculeRow::from_cells(row, chunk)?),
                TableKind::Conformers => {
                    self.conformers.push(ConformerRow::from_cells(row, chunk)?)
                }
                TableKind::Tasks => self.tasks.push(TaskRow::from_cells(row, chunk)?),
                TableKind::Poses => self.poses.push(PoseRow::from_cells(row, chunk)?),
            }
        }
        Ok(())
    }

    /// Identity recomputation, foreign keys and every `result_schema`
    /// invariant (ranks, attempts, terminal tasks, scores).
    pub fn validate(&self, run_id: &str) -> Result<()> {
        for m in &self.molecules {
            if rs::molecule_id(&m.identity)? != m.molecule_id {
                return fail("molecule_id does not match its canonical content identity");
            }
            if m.source_sha256.is_empty() || m.mapping_policy.is_empty() {
                return fail("molecule source digest and mapping policy are required");
            }
        }
        let mut conformer_ids = std::collections::BTreeSet::new();
        for c in &self.conformers {
            if rs::conformer_id(
                &c.molecule_id,
                &c.frame_id,
                c.atom_count,
                &c.coordinates_xyz,
            )? != c.conformer_id
            {
                return fail("conformer_id does not match its canonical content identity");
            }
            conformer_ids.insert(c.conformer_id.as_str());
        }
        for c in &self.conformers {
            if c.parent_conformer_id
                .as_deref()
                .is_some_and(|p| p == c.conformer_id || !conformer_ids.contains(p))
            {
                return fail("conformer parent is missing from the chunk or is itself");
            }
        }
        let scopes: BTreeMap<(&str, &str), &str> = self
            .tasks
            .iter()
            .flat_map(|t| {
                t.record.rank_scopes.iter().map(|s| {
                    (
                        (t.record.task_id.as_str(), s.scope_id.as_str()),
                        s.comparison_group_id.as_str(),
                    )
                })
            })
            .collect();
        for t in &self.tasks {
            if t.record.run_id != run_id {
                return fail("task run_id differs from the manifest run");
            }
            if t.error_message.as_deref() == Some("") {
                return fail("an empty error_message is not a message");
            }
        }
        let chunk = rs::ChunkRows {
            molecules: self
                .molecules
                .iter()
                .map(|m| MoleculeRef {
                    molecule_id: m.molecule_id.clone(),
                    chemical_state_id: m.identity.chemical_state_id.clone(),
                    atom_count: m.identity.atoms.len() as u64,
                })
                .collect(),
            conformers: self
                .conformers
                .iter()
                .map(|c| ConformerRef {
                    conformer_id: c.conformer_id.clone(),
                    molecule_id: c.molecule_id.clone(),
                    frame_id: c.frame_id.clone(),
                    atom_count: c.atom_count,
                })
                .collect(),
            tasks: self.tasks.iter().map(|t| t.record.clone()).collect(),
            poses: self.poses.iter().map(|p| p.record.clone()).collect(),
        };
        rs::validate_chunk(&chunk)?;
        for p in &self.poses {
            if let (Some(scope), Some(group)) =
                (p.record.rank_scope_id.as_deref(), &p.comparison_group_id)
            {
                if scopes.get(&(p.record.task_id.as_str(), scope)) != Some(&group.as_str()) {
                    return fail("pose comparison_group_id differs from its rank scope");
                }
            }
        }
        Ok(())
    }
}

/// Parquet writer settings accepted by the physical-profile preflight.
pub fn writer_properties() -> Result<parquet::file::properties::WriterProperties> {
    use parquet::basic::{Compression, Encoding, ZstdLevel};
    use parquet::file::properties::{WriterProperties, WriterVersion};
    Ok(WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(3)?))
        .set_dictionary_enabled(false)
        .set_encoding(Encoding::PLAIN)
        .set_writer_version(WriterVersion::PARQUET_1_0)
        .set_max_row_group_row_count(Some(1024))
        .build())
}

const BATCH_ROWS: usize = 256;

/// Encode typed rows in `BATCH_ROWS` batches, converting each slice to cells
/// only while it is encoded (an empty table still gets one schema-correct
/// empty batch).
fn encode_batches<T>(
    kind: TableKind,
    items: &[T],
    run_id: &str,
    chunk: &str,
    cells: impl Fn(&T) -> Vec<V>,
) -> Result<Vec<RecordBatch>> {
    let md = metadata(kind, run_id, chunk)?;
    if items.is_empty() {
        return Ok(vec![encode(kind, &[], md)?]);
    }
    items
        .chunks(BATCH_ROWS)
        .map(|part| {
            let rows: Vec<Vec<V>> = part.iter().map(&cells).collect();
            encode(kind, &rows, md.clone())
        })
        .collect()
}

/// Encode already converted rows with the same batching (test helper).
#[cfg(test)]
pub fn table_batches(
    kind: TableKind,
    rows: &[Vec<V>],
    run_id: &str,
    chunk: &str,
) -> Result<Vec<RecordBatch>> {
    encode_batches(kind, rows, run_id, chunk, Vec::clone)
}

/// Valid sample chunk shared by the in-crate and integration tests.
#[cfg(test)]
pub mod fixture {
    use super::*;

    pub const RUN: &str = "run-0";
    pub const FRAME: &str = "frame-0";

    fn atom(element: &str) -> AtomIdentity {
        AtomIdentity {
            element: element.into(),
            atom_name: None,
            serial: None,
            formal_charge: Some(0),
            partial_charge: Some(0.0),
            raw_type: element.into(),
            isotope: None,
            h_state: "explicit".into(),
        }
    }

    fn molecule(role: &str, elements: &[&str], bonds: Vec<BondIdentity>) -> MoleculeRow {
        MoleculeRow::new(
            MoleculeIdentity {
                role: role.into(),
                prepared_schema: "fdmol-v1".into(),
                chemical_state_id: format!("{role}-state"),
                net_charge: Some(0),
                hydrogen_policy: "explicit".into(),
                bond_source: "input".into(),
                atoms: elements.iter().map(|e| atom(e)).collect(),
                bonds: Some(bonds),
                torsions: Some(vec![]),
            },
            &"0".repeat(64),
            "atom-order",
        )
        .unwrap()
    }

    pub fn evaluation(pose_id: &str, score: f64) -> EvaluationRecord {
        EvaluationRecord {
            stage: ScoreStage::Final,
            geometry_association: GeometryAssociation::SameStored,
            geometry_id: Some(pose_id.into()),
            profile_id: "vina".into(),
            profile_version: "1".into(),
            parameter_digest: "sha256:params".into(),
            evaluation_mode: EvaluationMode::Direct,
            precision: Precision::Fp64,
            direction: fd_core::ScoreDirection::LowerIsBetter,
            unit: "kcal/mol".into(),
            reference_convention: "none".into(),
            reference_id: None,
            rank_score: Some(score),
            reported_score: Some(score),
            search_objective: None,
            components: vec![],
        }
    }

    pub fn task(id: &str, ordinal: u64, status: TaskStatus, attempt: AttemptStatus) -> TaskRow {
        let retained = u64::from(status == TaskStatus::Completed) * 2;
        TaskRow::new(TaskRecord {
            task_id: id.into(),
            run_id: RUN.into(),
            logical_ordinal: ordinal,
            operation: Operation::Dock,
            request_digest: "sha256:request".into(),
            execution_identity_id: None,
            status,
            error_code: (status == TaskStatus::ExecutionFailed).then(|| "kernel_failed".into()),
            requested_modes: 2,
            retained_count: retained,
            work_evaluations: Some(100),
            attempts: vec![AttemptRecord {
                attempt_id: rs::attempt_id(id, 0),
                retry_ordinal: 0,
                status: attempt,
                spent_evaluations: Some(100),
                execution_identity_id: None,
            }],
            rank_scopes: vec![],
        })
    }

    pub fn pose(chunk: &Chunk, task: &str, candidate: u64, rank: u64, score: f64) -> PoseRow {
        let ligand = &chunk.conformers[1];
        let attempt = rs::attempt_id(task, 0);
        let pose_id = rs::pose_id(RUN, task, &attempt, candidate, CoordinateStage::Final).unwrap();
        let evaluation = evaluation(&pose_id, score);
        let group = rs::comparison_group_id(&evaluation, "ligand-state", FRAME).unwrap();
        PoseRow {
            record: PoseRecord {
                pose_id,
                task_id: task.into(),
                attempt_id: attempt,
                candidate_id: candidate,
                parent: None,
                role: PoseRole::Final,
                stage: CoordinateStage::Final,
                ligand_conformer_id: ligand.conformer_id.clone(),
                receptor_conformer_id: chunk.conformers[0].conformer_id.clone(),
                frame_id: FRAME.into(),
                atom_count: 2,
                coordinates_xyz: vec![0.0, -0.0, 1.0 + candidate as f64, 1.5, 0.25, 2.0],
                rank: Some(rank),
                rank_scope_id: Some(format!("{task}/final")),
                source_rank: None,
                evaluations: vec![evaluation],
                designated_evaluation: Some(0),
                valid: true,
                validity_status: "ok".into(),
            },
            comparison_group_id: Some(group),
        }
    }

    /// `task-0` completed with two ranked poses, `task-1` failed on its only
    /// attempt, `task-2` finished without a valid pose. The last two have no
    /// pose rows.
    pub fn chunk() -> Chunk {
        let mut chunk = Chunk::default();
        chunk.molecules.push(molecule("receptor", &["C"], vec![]));
        chunk.molecules.push(molecule(
            "ligand",
            &["C", "O"],
            vec![BondIdentity {
                atom_a: 0,
                atom_b: 1,
                order: "single".into(),
                stereo: None,
            }],
        ));
        let receptor = chunk.molecules[0].molecule_id.clone();
        let ligand = chunk.molecules[1].molecule_id.clone();
        let digest = "1".repeat(64);
        chunk
            .conformers
            .push(ConformerRow::new(&receptor, FRAME, vec![5.0, 5.0, 5.0], &digest).unwrap());
        chunk.conformers.push(
            ConformerRow::new(&ligand, FRAME, vec![0.0, 0.0, 0.0, 1.5, 0.0, 0.0], &digest).unwrap(),
        );
        let mut done = task("task-0", 0, TaskStatus::Completed, AttemptStatus::Succeeded);
        let poses = vec![
            pose(&chunk, "task-0", 0, 1, -7.0),
            pose(&chunk, "task-0", 1, 2, -6.5),
        ];
        done.record.rank_scopes.push(RankScope {
            scope_id: "task-0/final".into(),
            kind: RankScopeKind::TaskFinal,
            comparison_group_id: poses[0].comparison_group_id.clone().unwrap(),
            final_stage: ScoreStage::Final,
            direction: fd_core::ScoreDirection::LowerIsBetter,
            tie_policy: TiePolicy::StableOrdinal,
            primary: true,
        });
        chunk.tasks.push(done);
        chunk.tasks.push(task(
            "task-1",
            1,
            TaskStatus::ExecutionFailed,
            AttemptStatus::Failed,
        ));
        chunk.tasks.push(task(
            "task-2",
            2,
            TaskStatus::NoValidPose,
            AttemptStatus::Succeeded,
        ));
        chunk.poses = poses;
        chunk
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sliced_lists_use_absolute_offsets_and_validate_required_children() {
        let field = rs::table(TableKind::Poses)
            .fields
            .iter()
            .find(|f| f.name == "coordinates_xyz")
            .unwrap();
        let array = ListArray::from_iter_primitive::<arrow_array::types::Float64Type, _, _>([
            Some(vec![Some(4.0), Some(5.0)]),
            Some(vec![]),
            Some(vec![Some(-0.0)]),
        ]);
        let decoded = read(field, &array.slice(1, 2)).unwrap();
        assert!(matches!(&decoded[0], V::List(v) if v.is_empty()));
        assert!(
            matches!(&decoded[1], V::List(v) if matches!(v.as_slice(), [V::Float64(x)] if x.to_bits() == (-0.0f64).to_bits()))
        );
        let invalid = ListArray::from_iter_primitive::<arrow_array::types::Float64Type, _, _>([
            Some(vec![None]),
        ]);
        assert!(read(field, &invalid).is_err());
        assert!(rows_from_columns(1, vec![vec![]]).is_err());
    }

    #[test]
    fn fixture_is_valid_and_round_trips_through_arrow() {
        let chunk = fixture::chunk();
        chunk.validate(fixture::RUN).unwrap();
        let mut back = Chunk::default();
        for kind in TableKind::ALL {
            let rows = chunk.table_rows(*kind, "000000");
            assert!(rows.len() <= row_cap(*kind));
            for batch in table_batches(*kind, &rows, fixture::RUN, "000000").unwrap() {
                check_file_schema(*kind, batch.schema().as_ref(), fixture::RUN, "000000").unwrap();
                back.push_batch(*kind, &batch, "000000").unwrap();
            }
        }
        back.validate(fixture::RUN).unwrap();
        let (a, b) = (&chunk.poses[0].record, &back.poses[0].record);
        assert_eq!(a, b);
        // Signed zero is stored exactly.
        assert_eq!(b.coordinates_xyz[1].to_bits(), (-0.0f64).to_bits());
        assert_eq!(back.tasks.len(), 3);
    }

    fn padded(kind: TableKind, n: usize) -> Chunk {
        let base = fixture::chunk();
        let mut chunk = Chunk::default();
        for i in 0..n {
            match kind {
                TableKind::Molecules => chunk.molecules.push(base.molecules[i % 2].clone()),
                TableKind::Conformers => chunk.conformers.push(base.conformers[i % 2].clone()),
                TableKind::Tasks => chunk.tasks.push(base.tasks[i % 3].clone()),
                TableKind::Poses => chunk.poses.push(base.poses[i % 2].clone()),
            }
        }
        chunk
    }

    #[test]
    fn batched_encoding_matches_whole_table_encoding_for_every_kind() {
        for kind in TableKind::ALL {
            for n in [0usize, 1, 256, 257, 513] {
                let chunk = padded(*kind, n);
                assert_eq!(chunk.row_count(*kind), n);
                let rows = chunk.table_rows(*kind, "000000");
                let expected = table_batches(*kind, &rows, fixture::RUN, "000000").unwrap();
                let got = chunk.table_batches(*kind, fixture::RUN, "000000").unwrap();
                let sizes: Vec<_> = got.iter().map(RecordBatch::num_rows).collect();
                let want: Vec<_> = (0..n.div_ceil(BATCH_ROWS).max(1))
                    .map(|i| (n - i * BATCH_ROWS).min(BATCH_ROWS))
                    .collect();
                assert_eq!(sizes, want, "{kind:?} {n}");
                assert_eq!(got, expected, "{kind:?} {n}");
                let md = metadata(*kind, fixture::RUN, "000000").unwrap();
                for batch in &got {
                    assert_eq!(batch.schema().metadata(), &md);
                    check_file_schema(*kind, batch.schema().as_ref(), fixture::RUN, "000000")
                        .unwrap();
                }
            }
        }
    }
}
