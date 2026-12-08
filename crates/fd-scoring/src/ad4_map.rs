//! Strict importer and trilinear sampler for AutoGrid 4 ASCII `.map` files.
//!
//! Values are used as written (AutoGrid already applies its weights and
//! smoothing); this module neither recomputes nor validates them physically.
//! Gradients are exact derivatives of the trilinear interpolant inside the
//! containing cell; on an interior cell face the upper cell is used, except on
//! the upper box boundary where the last cell is used (matching `ad4_grid`).

use crate::ad4::Ad4AtomType;
use fd_core::{EvalError, Vec3};
use std::collections::BTreeMap;

/// Upper bound on nodes per map (127^3 is a typical large AutoGrid box).
pub const MAX_MAP_NODES: usize = 4_194_304;

#[derive(Clone, Debug, PartialEq)]
pub struct Ad4MapMetadata {
    pub grid_parameter_file: String,
    pub grid_data_file: String,
    pub macromolecule: String,
    pub spacing: f64,
    /// Grid intervals per axis (even); nodes per axis are `n + 1`.
    pub nelements: [usize; 3],
    pub center: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ad4MapEvaluation {
    pub energy: f64,
    pub gradient: Vec3,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Ad4GridMap {
    metadata: Ad4MapMetadata,
    min: Vec3,
    /// `x` fastest, then `y`, then `z`.
    values: Vec<f64>,
    digest: u64,
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn header_value<'a>(line: Option<&'a str>, key: &'static str) -> Result<Vec<&'a str>, EvalError> {
    let line = line.ok_or(EvalError::InvalidInput("truncated AutoGrid map header"))?;
    let mut fields = line.split_whitespace();
    if fields.next() != Some(key) {
        return Err(EvalError::InvalidInput(
            "unexpected AutoGrid map header keyword",
        ));
    }
    Ok(fields.collect())
}

fn one<'a>(fields: &[&'a str]) -> Result<&'a str, EvalError> {
    match fields {
        [value] => Ok(value),
        _ => Err(EvalError::InvalidInput(
            "malformed AutoGrid map header value",
        )),
    }
}

fn parse_f64(text: &str) -> Result<f64, EvalError> {
    let value: f64 = text
        .parse()
        .map_err(|_| EvalError::InvalidInput("unparsable AutoGrid map number"))?;
    if !value.is_finite() {
        return Err(EvalError::NonFinite("AutoGrid map number"));
    }
    Ok(value)
}

impl Ad4GridMap {
    /// Parse the six header keywords in AutoGrid order (`#` lines and blank
    /// lines in the header are skipped) followed by exactly
    /// `(nx+1)(ny+1)(nz+1)` finite values.
    pub fn parse_ascii(text: &str) -> Result<Self, EvalError> {
        let mut lines = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'));
        let gpf = header_value(lines.next(), "GRID_PARAMETER_FILE")?;
        let gdf = header_value(lines.next(), "GRID_DATA_FILE")?;
        let mac = header_value(lines.next(), "MACROMOLECULE")?;
        let spacing = parse_f64(one(&header_value(lines.next(), "SPACING")?)?)?;
        let ne = header_value(lines.next(), "NELEMENTS")?;
        let center = header_value(lines.next(), "CENTER")?;
        if spacing <= 0.0 {
            return Err(EvalError::InvalidInput("AutoGrid spacing must be positive"));
        }
        let [nx, ny, nz] = ne.as_slice() else {
            return Err(EvalError::InvalidInput("NELEMENTS needs three integers"));
        };
        let mut nelements = [0usize; 3];
        for (slot, text) in nelements.iter_mut().zip([nx, ny, nz]) {
            *slot = text
                .parse()
                .map_err(|_| EvalError::InvalidInput("invalid NELEMENTS integer"))?;
            if *slot == 0 || *slot % 2 != 0 {
                return Err(EvalError::InvalidInput(
                    "NELEMENTS must be positive and even",
                ));
            }
        }
        let [cx, cy, cz] = center.as_slice() else {
            return Err(EvalError::InvalidInput("CENTER needs three numbers"));
        };
        let center = Vec3::new(parse_f64(cx)?, parse_f64(cy)?, parse_f64(cz)?);
        let nodes = nelements
            .iter()
            .try_fold(1usize, |acc, &n| acc.checked_mul(n + 1))
            .filter(|&n| n <= MAX_MAP_NODES)
            .ok_or(EvalError::InvalidInput("AutoGrid map exceeds node limit"))?;
        let min = Vec3::new(
            Self::face_coord(center.x, nelements[0], spacing, 0),
            Self::face_coord(center.y, nelements[1], spacing, 0),
            Self::face_coord(center.z, nelements[2], spacing, 0),
        );
        let max = Vec3::new(
            Self::face_coord(center.x, nelements[0], spacing, nelements[0]),
            Self::face_coord(center.y, nelements[1], spacing, nelements[1]),
            Self::face_coord(center.z, nelements[2], spacing, nelements[2]),
        );
        if !min.is_finite() || !max.is_finite() {
            return Err(EvalError::NonFinite("AutoGrid map bounds"));
        }
        let mut values = Vec::with_capacity(nodes);
        for line in lines {
            for token in line.split_whitespace() {
                if values.len() == nodes {
                    return Err(EvalError::InvalidInput("too many AutoGrid map values"));
                }
                values.push(parse_f64(token)?);
            }
        }
        if values.len() != nodes {
            return Err(EvalError::Dimension {
                expected: nodes,
                actual: values.len(),
            });
        }
        Ok(Self {
            metadata: Ad4MapMetadata {
                grid_parameter_file: one(&gpf)?.to_owned(),
                grid_data_file: one(&gdf)?.to_owned(),
                macromolecule: one(&mac)?.to_owned(),
                spacing,
                nelements,
                center,
            },
            min,
            values,
            digest: fnv1a(text.as_bytes()),
        })
    }

    pub fn metadata(&self) -> &Ad4MapMetadata {
        &self.metadata
    }

    /// Validated map samples, in x-fastest lattice order.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// FNV-1a 64-bit digest of the raw input text (cache identity, not security).
    pub fn digest(&self) -> u64 {
        self.digest
    }

    pub fn min_corner(&self) -> Vec3 {
        self.min
    }

    #[inline]
    fn face_coord(cen: f64, nelements: usize, spacing: f64, k: usize) -> f64 {
        cen + (k as f64 - (nelements as f64) * 0.5) * spacing
    }

    #[inline]
    fn axis_face(&self, axis: usize, k: usize) -> f64 {
        let cen = [
            self.metadata.center.x,
            self.metadata.center.y,
            self.metadata.center.z,
        ][axis];
        Self::face_coord(cen, self.metadata.nelements[axis], self.metadata.spacing, k)
    }

    pub fn max_corner(&self) -> Vec3 {
        let n = self.metadata.nelements;
        Vec3::new(
            self.axis_face(0, n[0]),
            self.axis_face(1, n[1]),
            self.axis_face(2, n[2]),
        )
    }

    /// Positions outside the closed map box are `OutOfDomain`.
    pub fn sample(&self, pos: Vec3) -> Result<Ad4MapEvaluation, EvalError> {
        if !pos.is_finite() {
            return Err(EvalError::NonFinite("AutoGrid map sample position"));
        }
        let min = self.min_corner();
        let max = self.max_corner();
        if pos.x < min.x
            || pos.x > max.x
            || pos.y < min.y
            || pos.y > max.y
            || pos.z < min.z
            || pos.z > max.z
        {
            return Err(EvalError::OutOfDomain("position outside AutoGrid map"));
        }
        let s = self.metadata.spacing;
        let n = self.metadata.nelements;
        let pos_arr = [pos.x, pos.y, pos.z];
        let min_arr = [min.x, min.y, min.z];
        let mut cell = [0usize; 3];
        let mut frac = [0.0; 3];
        for a in 0..3 {
            let t = ((pos_arr[a] - min_arr[a]) / s).clamp(0.0, n[a] as f64);
            let mut i = (t.floor() as usize).min(n[a] - 1);
            while i + 1 < n[a] && pos_arr[a] >= self.axis_face(a, i + 1) {
                i += 1;
            }
            while i > 0 && pos_arr[a] < self.axis_face(a, i) {
                i -= 1;
            }
            cell[a] = i;
            frac[a] = ((pos_arr[a] - self.axis_face(a, i)) / s).clamp(0.0, 1.0);
        }
        let (sx, sy) = (n[0] + 1, n[1] + 1);
        let at = |dx: usize, dy: usize, dz: usize| {
            self.values[(cell[0] + dx) + sx * ((cell[1] + dy) + sy * (cell[2] + dz))]
        };
        let [fx, fy, fz] = frac;
        let lerp = |a: f64, b: f64, f: f64| a + (b - a) * f;
        // Collapse x, then y, keeping the pieces needed for each derivative.
        let mut cx = [[0.0; 2]; 2];
        let mut dcx = [[0.0; 2]; 2];
        for dz in 0..2 {
            for dy in 0..2 {
                let (a, b) = (at(0, dy, dz), at(1, dy, dz));
                cx[dy][dz] = lerp(a, b, fx);
                dcx[dy][dz] = b - a;
            }
        }
        let cy = [lerp(cx[0][0], cx[1][0], fy), lerp(cx[0][1], cx[1][1], fy)];
        let energy = lerp(cy[0], cy[1], fz);
        let dx = lerp(
            lerp(dcx[0][0], dcx[1][0], fy),
            lerp(dcx[0][1], dcx[1][1], fy),
            fz,
        );
        let dy = lerp(cx[1][0] - cx[0][0], cx[1][1] - cx[0][1], fz);
        let dz = cy[1] - cy[0];
        let gradient = Vec3::new(dx / s, dy / s, dz / s);
        if !energy.is_finite() || !gradient.is_finite() {
            return Err(EvalError::NonFinite("AutoGrid interpolation result"));
        }
        Ok(Ad4MapEvaluation { energy, gradient })
    }

    fn same_lattice(&self, other: &Self) -> bool {
        let (a, b) = (&self.metadata, &other.metadata);
        a.macromolecule == b.macromolecule
            && a.spacing == b.spacing
            && a.nelements == b.nelements
            && a.center == b.center
    }
}

/// Ordering wrapper so atom types can key a `BTreeMap` (`Ad4AtomType` itself
/// is not `Ord`). Order follows declaration order of the enum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ad4TypeKey(pub Ad4AtomType);

impl Ord for Ad4TypeKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (self.0 as u8).cmp(&(other.0 as u8))
    }
}

impl PartialOrd for Ad4TypeKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Typed affinity maps plus electrostatic (`e`) and desolvation (`d`) maps
/// on one identical lattice. Energy is `A_type + q * e + |q| * d`.
#[derive(Clone, Debug)]
pub struct Ad4MapSet {
    affinity: BTreeMap<Ad4TypeKey, Ad4GridMap>,
    elec: Ad4GridMap,
    desolv: Ad4GridMap,
}

impl Ad4MapSet {
    pub fn new(
        affinity: Vec<(Ad4AtomType, Ad4GridMap)>,
        elec: Ad4GridMap,
        desolv: Ad4GridMap,
    ) -> Result<Self, EvalError> {
        if affinity.is_empty() {
            return Err(EvalError::InvalidInput("map set needs an affinity map"));
        }
        if !elec.same_lattice(&desolv) {
            return Err(EvalError::InvalidInput("AutoGrid map metadata mismatch"));
        }
        let mut map = BTreeMap::new();
        for (kind, grid) in affinity {
            if !grid.same_lattice(&elec) {
                return Err(EvalError::InvalidInput("AutoGrid map metadata mismatch"));
            }
            if map.insert(Ad4TypeKey(kind), grid).is_some() {
                return Err(EvalError::InvalidInput(
                    "duplicate AutoGrid affinity map type",
                ));
            }
        }
        Ok(Self {
            affinity: map,
            elec,
            desolv,
        })
    }

    /// Metadata common to all validated channels.
    pub fn metadata(&self) -> &Ad4MapMetadata {
        self.elec.metadata()
    }

    pub fn bounds(&self) -> (Vec3, Vec3) {
        (self.elec.min_corner(), self.elec.max_corner())
    }

    /// Validated affinity channels followed separately by signed-charge and absolute-charge maps.
    pub fn affinity_maps(&self) -> impl Iterator<Item = (Ad4AtomType, &Ad4GridMap)> {
        self.affinity.iter().map(|(k, map)| (k.0, map))
    }

    pub fn charge_maps(&self) -> [&Ad4GridMap; 2] {
        [&self.elec, &self.desolv]
    }

    pub fn has_affinity(&self, atom_type: Ad4AtomType) -> bool {
        self.affinity.contains_key(&Ad4TypeKey(atom_type))
    }

    pub fn evaluate(
        &self,
        atom_type: Ad4AtomType,
        charge: f64,
        pos: Vec3,
    ) -> Result<Ad4MapEvaluation, EvalError> {
        if !charge.is_finite() {
            return Err(EvalError::NonFinite("ligand charge"));
        }
        let a = self
            .affinity
            .get(&Ad4TypeKey(atom_type))
            .ok_or(EvalError::InvalidInput("no AutoGrid map for atom type"))?
            .sample(pos)?;
        let e = self.elec.sample(pos)?;
        let d = self.desolv.sample(pos)?;
        let abs = charge.abs();
        let energy = a.energy + charge * e.energy + abs * d.energy;
        let gradient = a.gradient + e.gradient * charge + d.gradient * abs;
        if !energy.is_finite() || !gradient.is_finite() {
            return Err(EvalError::NonFinite("charge-weighted AutoGrid result"));
        }
        Ok(Ad4MapEvaluation { energy, gradient })
    }
}
