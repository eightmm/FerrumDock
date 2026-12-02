//! CPU FP64 AutoDock 4.2 receptor grid with trilinear interpolation.
//!
//! The pair model in [`crate::ad4`] is separable in the ligand atom's charge:
//! `E = A_type(x) + q * Phi_elec(x) + |q| * Phi_desolv(x)`. A node therefore
//! stores one affinity map per probe type (vdW/H-bond/type-only desolvation,
//! weighted) plus two type-independent maps: the weighted electrostatic
//! potential per unit ligand charge and the weighted charge-desolvation
//! coefficient per unit `|q|`. Node values equal the direct sum of
//! [`Ad4Profile::evaluate`] over receptor sites up to FP64 rounding. Between
//! nodes each map is interpolated trilinearly; this is not AutoGrid parity
//! (no smoothing, no AutoGrid map files, same hard cutoff as the profile).

use crate::ad4::{Ad4AtomType, Ad4Profile, Ad4Site};
use crate::grid::ReceptorGrid;
use crate::grid_binning::{conservative_cutoff, ReceptorCellList};
use crate::SearchBox;
use fd_core::{EvalError, Vec3};

/// Interpolated value and Cartesian gradient of one site.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ad4GridEvaluation {
    pub energy: f64,
    pub gradient: Vec3,
}

#[derive(Clone, Debug)]
pub struct Ad4ReceptorGrid {
    origin: Vec3,
    spacing: f64,
    nodes: [usize; 3],
    probe_types: Vec<Ad4AtomType>,
    /// One map per entry of `probe_types`, `[k][j][i]` with x fastest.
    affinity: Vec<Vec<f64>>,
    elec: Vec<f64>,
    desolv: Vec<f64>,
}

impl Ad4ReceptorGrid {
    /// Build maps for `probe_types` (non-empty, no duplicates: both are
    /// rejected rather than silently merged). The lattice starts at the box
    /// minimum corner and has `max(ceil(size / spacing), 1) + 1` nodes per
    /// axis, so it covers the box and may extend up to one spacing beyond it.
    /// A receptor atom exactly on a grid node is rejected with
    /// `SingularGeometry`, as in [`Ad4Profile::evaluate`].
    pub fn new(
        receptor_sites: &[Ad4Site],
        search_box: &SearchBox,
        spacing_angstrom: f64,
        profile: &Ad4Profile,
        probe_types: &[Ad4AtomType],
    ) -> Result<Self, EvalError> {
        search_box.validate()?;
        if !spacing_angstrom.is_finite() || spacing_angstrom <= 0.0 {
            return Err(EvalError::InvalidInput(
                "grid spacing must be finite and positive",
            ));
        }
        if probe_types.is_empty() {
            return Err(EvalError::InvalidInput("AD4 grid needs a probe type"));
        }
        for (index, kind) in probe_types.iter().enumerate() {
            if probe_types[..index].contains(kind) {
                return Err(EvalError::InvalidInput("duplicate AD4 probe type"));
            }
        }
        for site in receptor_sites {
            if !site.position.is_finite() || !site.charge.is_finite() {
                return Err(EvalError::NonFinite("AD4 receptor site"));
            }
        }
        let nodes = node_counts(search_box, spacing_angstrom, probe_types.len() + 2)?;
        let count = nodes[0] * nodes[1] * nodes[2];
        let origin = search_box.min_corner();
        let weights = profile.weights();
        let mut affinity = vec![vec![0.0; count]; probe_types.len()];
        let mut elec = vec![0.0; count];
        let mut desolv = vec![0.0; count];
        let positions: Vec<Vec3> = receptor_sites.iter().map(|s| s.position).collect();
        let cells =
            match ReceptorCellList::new(&positions, conservative_cutoff(profile.cutoff_angstrom()))
            {
                Ok(list) => Some(list),
                Err(EvalError::NonFinite("binning extent/cutoff ratio too large")) => None,
                Err(err) => return Err(err),
            };
        let mut near = Vec::new();
        let mut node = 0;
        for k in 0..nodes[2] {
            for j in 0..nodes[1] {
                for i in 0..nodes[0] {
                    let position =
                        origin + Vec3::new(i as f64, j as f64, k as f64) * spacing_angstrom;
                    if let Some(cells) = &cells {
                        cells.neighbors_into(position, &mut near)?;
                    } else {
                        near.clear();
                        near.extend(0..positions.len() as u32);
                    }
                    for &index in &near {
                        let receptor = &receptor_sites[index as usize];
                        let mut neutral_desolv = 0.0;
                        for (index, (map, &atom_type)) in
                            affinity.iter_mut().zip(probe_types).enumerate()
                        {
                            let site = Ad4Site {
                                position,
                                atom_type,
                                charge: 0.0,
                            };
                            let terms = profile.evaluate(&site, receptor)?.terms;
                            if index == 0 {
                                neutral_desolv = terms.desolv;
                            }
                            map[node] += weights.vdw * terms.vdw
                                + weights.hbond * terms.hbond
                                + weights.desolv * terms.desolv;
                        }
                        // Electrostatics and charge desolvation do not depend
                        // on the probe type; the unit-charge probe isolates them.
                        let charged = Ad4Site {
                            position,
                            atom_type: probe_types[0],
                            charge: 1.0,
                        };
                        let terms = profile.evaluate(&charged, receptor)?.terms;
                        elec[node] += weights.elec * terms.elec;
                        desolv[node] += weights.desolv * (terms.desolv - neutral_desolv);
                    }
                    node += 1;
                }
            }
        }
        let finite = |values: &[f64]| values.iter().all(|v| v.is_finite());
        if !affinity.iter().all(|map| finite(map)) || !finite(&elec) || !finite(&desolv) {
            return Err(EvalError::NonFinite("AD4 grid values"));
        }
        Ok(Self {
            origin,
            spacing: spacing_angstrom,
            nodes,
            probe_types: probe_types.to_vec(),
            affinity,
            elec,
            desolv,
        })
    }

    pub fn spacing_angstrom(&self) -> f64 {
        self.spacing
    }

    /// Lattice node counts along x, y and z.
    pub fn nodes(&self) -> [usize; 3] {
        self.nodes
    }

    pub fn probe_types(&self) -> &[Ad4AtomType] {
        &self.probe_types
    }

    /// Inclusive `(min, max)` lattice corners that queries must lie within.
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let extent = Vec3::new(
            (self.nodes[0] - 1) as f64,
            (self.nodes[1] - 1) as f64,
            (self.nodes[2] - 1) as f64,
        ) * self.spacing;
        (self.origin, self.origin + extent)
    }

    /// Energy `A_type + q * Phi_elec + |q| * Phi_desolv` and the exact
    /// gradient of the interpolant. On a cell face the gradient is that of the
    /// upper cell, except on the upper bound where it is the last cell's.
    pub fn evaluate_site(&self, site: &Ad4Site) -> Result<Ad4GridEvaluation, EvalError> {
        if !site.position.is_finite() || !site.charge.is_finite() {
            return Err(EvalError::NonFinite("AD4 grid query"));
        }
        let Some(type_index) = self.probe_types.iter().position(|&t| t == site.atom_type) else {
            return Err(EvalError::InvalidInput(
                "AD4 atom type was not built into the grid",
            ));
        };
        let (min, max) = self.bounds();
        let p = site.position;
        if p.x < min.x || p.y < min.y || p.z < min.z || p.x > max.x || p.y > max.y || p.z > max.z {
            return Err(EvalError::OutOfDomain("AD4 grid query outside the grid"));
        }
        let local = [
            (p.x - self.origin.x) / self.spacing,
            (p.y - self.origin.y) / self.spacing,
            (p.z - self.origin.z) / self.spacing,
        ];
        let mut cell = [0_usize; 3];
        let mut fraction = [0.0; 3];
        for axis in 0..3 {
            let last_cell = (self.nodes[axis] - 2) as f64;
            let index = local[axis].floor().clamp(0.0, last_cell);
            fraction[axis] = (local[axis] - index).clamp(0.0, 1.0);
            cell[axis] = index as usize;
        }
        let q = site.charge;
        let (a, ga) = self.interpolate(&self.affinity[type_index], cell, fraction);
        let (e, ge) = self.interpolate(&self.elec, cell, fraction);
        let (d, gd) = self.interpolate(&self.desolv, cell, fraction);
        let energy = a + q * e + q.abs() * d;
        let gradient = ga + ge * q + gd * q.abs();
        if !energy.is_finite() || !gradient.is_finite() {
            return Err(EvalError::NonFinite("AD4 grid energy or gradient"));
        }
        Ok(Ad4GridEvaluation { energy, gradient })
    }

    /// Total energy of `sites` with per-site gradients.
    pub fn evaluate_sites(&self, sites: &[Ad4Site]) -> Result<(f64, Vec<Vec3>), EvalError> {
        let mut total = 0.0;
        let mut gradients = Vec::with_capacity(sites.len());
        for site in sites {
            let value = self.evaluate_site(site)?;
            total += value.energy;
            gradients.push(value.gradient);
        }
        if !total.is_finite() {
            return Err(EvalError::NonFinite("AD4 grid energy"));
        }
        Ok((total, gradients))
    }

    fn interpolate(&self, map: &[f64], cell: [usize; 3], t: [f64; 3]) -> (f64, Vec3) {
        let [nx, ny, _] = self.nodes;
        let basis = |axis: usize, side: usize| if side == 0 { 1.0 - t[axis] } else { t[axis] };
        let slope = [-1.0, 1.0];
        let mut value = 0.0;
        let mut d = [0.0; 3];
        for c in 0..2 {
            for b in 0..2 {
                for a in 0..2 {
                    let corner = map[cell[0] + a + nx * (cell[1] + b + ny * (cell[2] + c))];
                    let (u, v, w) = (basis(0, a), basis(1, b), basis(2, c));
                    value += u * v * w * corner;
                    d[0] += slope[a] * v * w * corner;
                    d[1] += u * slope[b] * w * corner;
                    d[2] += u * v * slope[c] * corner;
                }
            }
        }
        (value, Vec3::new(d[0], d[1], d[2]) * self.spacing.recip())
    }
}

fn node_counts(search_box: &SearchBox, spacing: f64, maps: usize) -> Result<[usize; 3], EvalError> {
    let too_large = EvalError::InvalidInput(
        "grid exceeds the value limit; increase spacing or reduce the search box",
    );
    let size = [search_box.size.x, search_box.size.y, search_box.size.z];
    let mut nodes = [0; 3];
    for (count, extent) in nodes.iter_mut().zip(size) {
        let cells = (extent / spacing).ceil().max(1.0);
        if cells >= ReceptorGrid::MAX_VALUES as f64 {
            return Err(too_large);
        }
        *count = cells as usize + 1;
    }
    match nodes
        .iter()
        .try_fold(maps, |total, &count| total.checked_mul(count))
    {
        Some(total) if total <= ReceptorGrid::MAX_VALUES => Ok(nodes),
        _ => Err(too_large),
    }
}
