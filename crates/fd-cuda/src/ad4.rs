//! Fixed-coordinate analytic radial AD4 evaluation with declared partial charges.
use crate::{CudaError, CudaSession};
use fd_core::Vec3;
use fd_scoring::ad4::{Ad4Profile, Ad4Site, Ad4Terms};

#[path = "../../../device/fd-cuda-kernels/src/ad4_abi.rs"]
pub(crate) mod abi;

/// Each set of unweighted terms uses the order and units of the FP64 AD4 reference.
/// Gradients include weighted inter and intra interactions on each supplied ligand site.
pub struct DirectEvaluation {
    pub inter: Ad4Terms,
    pub intra: Ad4Terms,
    pub gradients: Vec<Vec3>,
}

fn pack_site<T>(s: &Ad4Site, position: [T; 3]) -> Result<abi::Site<T>, CudaError> {
    let p = s.atom_type.parameters();
    let q = s.charge as f32;
    if !q.is_finite() {
        return Err(CudaError::InvalidInput(
            "AD4 charge exceeds finite FP32 range",
        ));
    }
    let (min, depth) = p.acceptor.unwrap_or((0.0, 0.0));
    Ok(abi::Site {
        position,
        charge: q,
        rii: p.rii as f32,
        depth: p.epsii as f32,
        volume: p.volume as f32,
        solpar: p.solpar as f32,
        donor: u32::from(p.donor),
        acceptor_min: min as f32,
        acceptor_depth: depth as f32,
    })
}

/// Compute weighted Cartesian derivatives and all four inter/intra terms. Inputs
/// include declared hydrogens; the chemistry layer supplies the variable pairs.
pub fn evaluate_direct(
    session: &CudaSession,
    receptor: &[Ad4Site],
    ligand: &[Ad4Site],
    pairs: &[(usize, usize)],
    profile: &Ad4Profile,
) -> Result<DirectEvaluation, CudaError> {
    let (rec, lig) = crate::atom_rows::pack_molecules(receptor, ligand, |s| s.position, pack_site)?;
    let (offsets, edges) =
        crate::atom_rows::adjacency(lig.len(), pairs.iter().map(|&(a, b)| (a, b, 1.0)))?;
    let params = parameters(profile, rec.len() as u32)?;
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        let rows =
            crate::driver::evaluate_atom_rows(session, &rec, &lig, &offsets, &edges, params)?;
        let mut inter = Ad4Terms::default();
        let mut intra = Ad4Terms::default();
        let mut gradients = Vec::with_capacity(rows.len());
        for row in rows {
            if row.status != 0
                || !row
                    .inter
                    .iter()
                    .chain(&row.intra)
                    .chain(&row.gradient)
                    .all(|v| v.is_finite())
            {
                return Err(CudaError::InvalidInput(
                    "singular or nonfinite AD4 device result",
                ));
            }
            for (sum, values) in [(&mut inter, row.inter), (&mut intra, row.intra)] {
                let [vdw, hbond, elec, desolv] = values.map(f64::from);
                sum.vdw += vdw;
                sum.hbond += hbond;
                sum.elec += elec;
                sum.desolv += desolv;
            }
            let [x, y, z] = row.gradient.map(f64::from);
            gradients.push(Vec3::new(x, y, z));
        }
        Ok(DirectEvaluation {
            inter,
            intra,
            gradients,
        })
    }
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    {
        let _ = (session, offsets, edges, params);
        Err(CudaError::DriverLibraryUnavailable)
    }
}

fn parameters(profile: &Ad4Profile, receptor_count: u32) -> Result<abi::Params, CudaError> {
    let w = profile.weights();
    let params = abi::Params {
        receptor_count,
        cutoff: profile.cutoff_angstrom() as f32,
        weights: [w.vdw as f32, w.hbond as f32, w.elec as f32, w.desolv as f32],
    };
    if !params.cutoff.is_finite()
        || params.cutoff <= 0.0
        || !params.weights.iter().all(|v| v.is_finite())
    {
        return Err(CudaError::InvalidInput(
            "AD4 profile exceeds finite FP32 range",
        ));
    }
    Ok(params)
}

/// Distinct identities for analytic radial and externally generated maps.
#[derive(Debug, Clone, PartialEq)]
pub enum GridSource {
    NativeAnalytic,
    ImportedAutoGrid { channel_digests: Vec<u64> },
}

/// Validated FP32 channels in affinity-type order, followed by e and d.
pub struct Grid {
    source: GridSource,
    types: Vec<fd_scoring::ad4::Ad4AtomType>,
    cfg: abi::GridParams,
    spacing: f64,
    origin: Vec3,
    max: Vec3,
    profile: Ad4Profile,
    values: Vec<f32>,
}

impl Grid {
    pub fn source(&self) -> &GridSource {
        &self.source
    }
    pub fn values(&self) -> &[f32] {
        &self.values
    }
}

/// Generate native analytic AD4 maps, channel-major with x fastest. Channels
/// follow the supplied probe types, then signed-charge and absolute-charge maps.
pub fn build_analytic_grid(
    session: &CudaSession,
    receptor: &[Ad4Site],
    types: &[fd_scoring::ad4::Ad4AtomType],
    search_box: &fd_scoring::SearchBox,
    spacing: f64,
    profile: &Ad4Profile,
) -> Result<Grid, CudaError> {
    search_box
        .validate()
        .map_err(|_| CudaError::InvalidInput("invalid AD4 box"))?;
    if receptor.is_empty()
        || receptor.len() > u32::MAX as usize
        || types.is_empty()
        || types
            .iter()
            .enumerate()
            .any(|(i, t)| types[..i].contains(t))
        || !(spacing as f32).is_finite()
        || spacing as f32 <= 0.
    {
        return Err(CudaError::InvalidInput("invalid AD4 grid inputs"));
    }
    let size = search_box.size;
    let mut nodes = [0; 3];
    let mut count = types.len() + 2;
    for (n, extent) in nodes.iter_mut().zip([size.x, size.y, size.z]) {
        let cells = (extent / spacing).ceil().max(1.);
        if cells >= fd_scoring::ReceptorGrid::MAX_VALUES as f64 {
            return Err(CudaError::InvalidInput("AD4 grid exceeds value limit"));
        }
        *n = cells as u32 + 1;
        count = count
            .checked_mul(*n as usize)
            .filter(|&c| c <= fd_scoring::ReceptorGrid::MAX_VALUES)
            .ok_or(CudaError::InvalidInput("AD4 grid exceeds value limit"))?;
    }
    let origin = search_box.min_corner();
    let rec = receptor
        .iter()
        .map(|s| {
            let local = s.position - origin;
            let xyz = [local.x, local.y, local.z];
            if !xyz.iter().all(|v| v.is_finite()) {
                return Err(CudaError::InvalidInput("nonfinite AD4 grid coordinate"));
            }
            pack_site(s, xyz)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let probes = types
        .iter()
        .map(|&atom_type| {
            pack_site(
                &Ad4Site {
                    atom_type,
                    position: Vec3::ZERO,
                    charge: 0.,
                },
                [0.0_f32; 3],
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let cfg = abi::GridParams {
        pair: parameters(profile, receptor.len() as u32)?,
        nodes,
        types: types.len() as u32,
        spacing: spacing as f32,
    };
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        let build_cfg = abi::BuildGridParams {
            pair: cfg.pair,
            nodes,
            types: cfg.types,
            spacing,
            cutoff: profile.cutoff_angstrom(),
        };
        let values =
            crate::driver::build_ad4_grid(session, &rec, &probes, build_cfg, count as u32)?;
        let extent = nodes.map(|n| f64::from(n - 1) * spacing);
        let max = origin + Vec3::new(extent[0], extent[1], extent[2]);
        Ok(Grid {
            source: GridSource::NativeAnalytic,
            types: types.to_vec(),
            cfg,
            spacing,
            origin,
            max,
            profile: *profile,
            values,
        })
    }
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    {
        let _ = (session, rec, probes, cfg, count);
        Err(CudaError::DriverLibraryUnavailable)
    }
}

/// Pack an externally generated and validated map set, retaining each input
/// digest in the same order as the FP32 channels. The profile governs intra terms.
pub fn import_autogrid(
    maps: &fd_scoring::ad4_map::Ad4MapSet,
    profile: &Ad4Profile,
) -> Result<Grid, CudaError> {
    let md = maps.metadata();
    let nodes = md.nelements.map(|n| n + 1);
    let types: Vec<_> = maps.affinity_maps().map(|(t, _)| t).collect();
    let count = nodes
        .iter()
        .try_fold(types.len() + 2, |n, &axis| n.checked_mul(axis))
        .filter(|&n| n <= fd_scoring::ReceptorGrid::MAX_VALUES)
        .ok_or(CudaError::InvalidInput(
            "AutoGrid set exceeds device value limit",
        ))?;
    let spacing = md.spacing as f32;
    if !spacing.is_finite() || spacing <= 0. {
        return Err(CudaError::InvalidInput("invalid AutoGrid FP32 spacing"));
    }
    let mut values = Vec::with_capacity(count);
    let mut channel_digests = Vec::with_capacity(types.len() + 2);
    for map in maps
        .affinity_maps()
        .map(|(_, m)| m)
        .chain(maps.charge_maps())
    {
        channel_digests.push(map.digest());
        values.extend(map.values().iter().map(|&v| v as f32));
    }
    if count != values.len() || values.iter().any(|v| !v.is_finite()) {
        return Err(CudaError::InvalidInput("invalid AutoGrid FP32 value span"));
    }
    let (origin, max) = maps.bounds();
    Ok(Grid {
        source: GridSource::ImportedAutoGrid { channel_digests },
        spacing: md.spacing,
        cfg: abi::GridParams {
            nodes: nodes.map(|n| n as u32),
            types: types.len() as u32,
            spacing,
            pair: parameters(profile, 0)?,
        },
        types,
        origin,
        max,
        profile: *profile,
        values,
    })
}

pub struct GridOptRequest<'a> {
    pub grid: &'a Grid,
    pub ligand: &'a [Ad4Site],
    /// Unique variable-distance pairs in prepared ligand atom order.
    pub pairs: &'a [(usize, usize)],
    pub kinematics: &'a fd_core::MolecularKinematics,
    pub pose: &'a fd_core::Pose,
    pub search_box: &'a fd_scoring::SearchBox,
    pub torsion_count: usize,
    pub options: crate::LocalOptOptions,
}

pub struct GridOptResult {
    pub pose: fd_core::Pose,
    pub summary: crate::FdLocalOptSummaryF32,
    pub termination: crate::LocalOptTermination,
    /// Reported separately from the minimized inter + intra + box objective.
    pub torsional_penalty: f64,
}

pub(crate) struct PackedGridOpt {
    pub ligand: Vec<abi::GridAtom>,
    pub offsets: Vec<u32>,
    pub edges: Vec<crate::neighbor_abi::Neighbor>,
    pub score: abi::PoseGrid,
    pub chart: crate::local_opt::ChartGeometry,
    pub quat: crate::FdVec4F32,
    pub torsions: Vec<f32>,
    pub torsional_penalty: f64,
    pub vectors: usize,
    pub hessian: usize,
}

fn pack_grid_opt(r: &GridOptRequest<'_>) -> Result<PackedGridOpt, CudaError> {
    use crate::atom_rows::local_position;
    use fd_scoring::ad4::Ad4AtomType::{H, HD, HS};
    let torsional_penalty = r.torsion_count as f64 * r.grid.profile.weights().tors;
    if !torsional_penalty.is_finite() {
        return Err(CudaError::InvalidInput("nonfinite AD4 torsional penalty"));
    }
    r.options.validate()?;
    r.options
        .max_iterations
        .min(r.options.max_evaluations - 1)
        .checked_mul(r.options.max_line_search_steps)
        .ok_or(CudaError::InvalidInput(
            "AD4 line search receipt exceeds u32",
        ))?;
    r.search_box
        .validate()
        .map_err(|_| CudaError::InvalidInput("invalid AD4 search box"))?;
    r.pose
        .validate()
        .map_err(|_| CudaError::InvalidInput("invalid AD4 base pose"))?;
    let refs = r.kinematics.reference_coords();
    if r.ligand.is_empty()
        || r.ligand.len() != refs.len()
        || r.pose.torsions.len() != r.kinematics.joints().len()
    {
        return Err(CudaError::InvalidInput(
            "invalid AD4 optimization dimensions",
        ));
    }
    let bmin = r.search_box.min_corner();
    let bmax = r.search_box.max_corner();
    let grid = r.grid;
    fd_scoring::ad4_pose::validate_box_coverage(r.search_box, (grid.origin, grid.max))
        .map_err(|_| CudaError::InvalidInput("AD4 lattice does not cover search box"))?;
    let reference_origin = refs[0];
    let base_origin = reference_origin + r.pose.translation;
    let mut ligand = Vec::with_capacity(refs.len());
    for (site, &p) in r.ligand.iter().zip(refs) {
        let gap = (site.position - p).norm();
        if !gap.is_finite() || gap > 1e-6 {
            return Err(CudaError::InvalidInput(
                "AD4 ligand reference coordinate mismatch",
            ));
        }
        let channel =
            grid.types
                .iter()
                .position(|&t| t == site.atom_type)
                .ok_or(CudaError::InvalidInput("missing AD4 affinity channel"))? as u32;
        ligand.push(abi::GridAtom {
            site: pack_site(site, [0.; 3])?,
            channel,
            heavy: u32::from(!matches!(site.atom_type, H | HD | HS)),
        });
    }
    let (offsets, edges) =
        crate::atom_rows::adjacency(ligand.len(), r.pairs.iter().map(|&(a, b)| (a, b, 1.)))?;
    let chart = crate::local_opt::pack_chart(r.kinematics, reference_origin, r.options)?;
    let (quat, torsions) = crate::local_opt::pack_base(r.pose)?;
    let (vectors, hessian) = crate::local_opt::opt_workspace(torsions.len())?;
    let stiffness = r.search_box.penalty_stiffness as f32;
    if !stiffness.is_finite() {
        return Err(CudaError::InvalidInput("AD4 box stiffness exceeds FP32"));
    }
    let score = abi::PoseGrid {
        grid: grid.cfg,
        origin: local_position(grid.origin, base_origin)?,
        lattice_max: local_position(grid.max, base_origin)?,
        box_min: local_position(bmin, base_origin)?,
        box_max: local_position(bmax, base_origin)?,
        stiffness,
    };
    if (0..3).any(|axis| score.lattice_max[axis] <= score.origin[axis]) {
        return Err(CudaError::InvalidInput(
            "AD4 lattice collapses in the FP32 pose frame",
        ));
    }
    Ok(PackedGridOpt {
        ligand,
        offsets,
        edges,
        score,
        chart,
        quat,
        torsions,
        vectors,
        hessian,
        torsional_penalty,
    })
}

fn validate_accepted_summary(
    s: crate::FdLocalOptSummaryF32,
    options: crate::LocalOptOptions,
) -> Result<crate::LocalOptTermination, CudaError> {
    use crate::LocalOptTermination::*;
    let termination = s.validate_bfgs(options)?;
    if termination == NumericalFailure {
        return Err(CudaError::InvalidInput(
            "undefined or nonfinite AD4 grid optimization",
        ));
    }
    // The first joint evaluation is the base. Every accepted iteration needs
    // another evaluation and every trial evaluation consumes a line-search step.
    let converged = s.gradient_norm <= options.gradient_tolerance;
    let valid_reason = match termination {
        GradientConverged => converged,
        MaximumIterations => !converged && s.iterations == options.max_iterations,
        MaximumEvaluations => {
            !converged
                && s.iterations < options.max_iterations
                && s.evaluations == options.max_evaluations
        }
        LineSearchFailed => {
            !converged
                && s.iterations < options.max_iterations
                && s.evaluations < options.max_evaluations
                && s.line_search_steps > s.iterations
        }
        _ => false,
    };
    if !valid_reason
        || s.evaluations == 0
        || s.iterations >= s.evaluations
        || s.evaluations - 1 > s.line_search_steps
        || s.gradient_norm < 0.
        || s.max_box_violation < 0.
        || s.box_penalty < 0.
    {
        return Err(CudaError::InvalidInput("inconsistent AD4 BFGS receipt"));
    }
    Ok(termination)
}

/// Minimize in the fixed chart on CUDA. The output carries the accepted
/// device objective and its work counts. Undefined initial poses fail explicitly.
pub fn minimize_grid_opt00(
    session: &CudaSession,
    r: &GridOptRequest<'_>,
) -> Result<GridOptResult, CudaError> {
    let p = pack_grid_opt(r)?;
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        let (summary, t, q, angles) = crate::driver::ad4_grid_opt00(session, &r.grid.values, &p)?;
        let termination = validate_accepted_summary(summary, r.options)?;
        let pose = fd_core::Pose {
            translation: r.pose.translation + Vec3::new(t.x.into(), t.y.into(), t.z.into()),
            orientation: fd_core::UnitQuaternion::new_normalized(
                q.w.into(),
                q.x.into(),
                q.y.into(),
                q.z.into(),
            )
            .map_err(|_| CudaError::InvalidInput("invalid emitted AD4 quaternion"))?,
            torsions: angles.into_iter().map(f64::from).collect(),
        };
        pose.validate()
            .map_err(|_| CudaError::InvalidInput("invalid emitted AD4 pose"))?;
        Ok(GridOptResult {
            pose,
            summary,
            termination,
            torsional_penalty: p.torsional_penalty,
        })
    }
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    {
        let _ = (session, p);
        Err(CudaError::DriverLibraryUnavailable)
    }
}

pub struct GridPoseEvaluation {
    pub inter: f64,
    pub intra: f64,
    pub box_penalty: f64,
    pub torsional_penalty: f64,
    /// Derivatives of inter + intra + box penalty in prepared atom order.
    pub atom_gradients: Option<Vec<Vec3>>,
}

/// Check the Cartesian closed bounds before normalizing: division may round an
/// interior coordinate to an endpoint, or a true upper face past the last node.
fn fixed_lattice_position(grid: &Grid, position: Vec3) -> Result<[f64; 3], CudaError> {
    let mut local = [0.; 3];
    for (axis, (p, low, high)) in [
        (position.x, grid.origin.x, grid.max.x),
        (position.y, grid.origin.y, grid.max.y),
        (position.z, grid.origin.z, grid.max.z),
    ]
    .into_iter()
    .enumerate()
    {
        if !p.is_finite() || p < low || p > high {
            return Err(CudaError::InvalidInput("AD4 pose outside lattice"));
        }
        let last = f64::from(grid.cfg.nodes[axis] - 1);
        local[axis] = if p == high {
            last
        } else {
            ((p - low) / grid.spacing).clamp(0., last)
        };
    }
    Ok(local)
}

/// Score a fixed pose on device, optionally requesting Cartesian derivatives.
pub fn evaluate_grid_pose(
    session: &CudaSession,
    r: &GridOptRequest<'_>,
    joint: bool,
) -> Result<GridPoseEvaluation, CudaError> {
    evaluate_grid_pose_impl(session, r, joint, false)
}

/// Score a fixed pose against native analytic maps using precise lattice coordinates.
pub fn evaluate_native_grid_pose(
    session: &CudaSession,
    r: &GridOptRequest<'_>,
    joint: bool,
) -> Result<GridPoseEvaluation, CudaError> {
    if r.grid.source != GridSource::NativeAnalytic {
        return Err(CudaError::InvalidInput("native analytic AD4 grid required"));
    }
    evaluate_grid_pose_impl(session, r, joint, true)
}

fn evaluate_grid_pose_impl(
    session: &CudaSession,
    r: &GridOptRequest<'_>,
    joint: bool,
    precise_lookup: bool,
) -> Result<GridPoseEvaluation, CudaError> {
    let packed = pack_grid_opt(r)?;
    let mut coords = vec![Vec3::ZERO; r.ligand.len()];
    // Keep the potentially large base translation in FP64 and apply it to the
    // grid frame (already packed) rather than to every coordinate.
    let mut local_pose = r.pose.clone();
    local_pose.translation = Vec3::ZERO;
    r.kinematics
        .apply_pose(&local_pose, &mut coords)
        .map_err(|_| CudaError::InvalidInput("invalid AD4 pose geometry"))?;
    let origin = r.kinematics.reference_coords()[0];
    let lookup = if precise_lookup {
        Some(
            coords
                .iter()
                .map(|&p| fixed_lattice_position(r.grid, p + r.pose.translation))
                .collect::<Result<Vec<_>, _>>()?,
        )
    } else {
        None
    };
    let coords = coords
        .iter()
        .map(|&p| {
            let [x, y, z] = crate::atom_rows::local_position(p, origin)?;
            Ok(crate::FdVec3F32 { x, y, z, _pad: 0. })
        })
        .collect::<Result<Vec<_>, CudaError>>()?;
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        let (values, gradients) = crate::driver::ad4_grid_pose(
            session,
            &r.grid.values,
            &packed,
            &coords,
            lookup.as_deref(),
            joint,
        )?;
        if !values.iter().all(|v| v.is_finite())
            || gradients
                .iter()
                .any(|g| !(g.x.is_finite() && g.y.is_finite() && g.z.is_finite()))
        {
            return Err(CudaError::InvalidInput(
                "outside lattice, singular, or nonfinite AD4 grid pose",
            ));
        }
        let [inter, intra, box_penalty] = values.map(f64::from);
        Ok(GridPoseEvaluation {
            inter,
            intra,
            box_penalty,
            torsional_penalty: packed.torsional_penalty,
            atom_gradients: joint.then(|| {
                gradients
                    .into_iter()
                    .map(|g| Vec3::new(g.x.into(), g.y.into(), g.z.into()))
                    .collect()
            }),
        })
    }
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    {
        let _ = (session, packed, coords, lookup, joint);
        Err(CudaError::DriverLibraryUnavailable)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fd_core::{MolecularKinematics, Pose};
    use fd_scoring::{
        ad4::Ad4AtomType,
        ad4_map::{Ad4GridMap, Ad4MapSet},
        SearchBox,
    };

    fn maps(sample: f64) -> Ad4MapSet {
        let map = |value: f64| {
            let mut input = String::from("GRID_PARAMETER_FILE receptor.gpf\nGRID_DATA_FILE receptor.maps.fld\nMACROMOLECULE receptor.pdbqt\nSPACING 1\nNELEMENTS 2 2 2\nCENTER 0 0 0\n");
            for _ in 0..27 {
                input.push_str(&format!("{value}\n"));
            }
            Ad4GridMap::parse_ascii(&input).unwrap()
        };
        Ad4MapSet::new(vec![(Ad4AtomType::C, map(sample))], map(2.), map(3.)).unwrap()
    }

    #[test]
    fn fixed_lattice_coordinates_preserve_sub_fp32_offsets_and_closed_bounds() {
        let grid = import_autogrid(&maps(1.), &Ad4Profile::default()).unwrap();
        let x = 0.25 + 1e-9;
        let within = fixed_lattice_position(&grid, Vec3::new(x, -1., 1.)).unwrap();
        assert_eq!(within, [1. + x, 0., 2.]);
        assert_ne!(within[0], f64::from(within[0] as f32));
        for outside in [(-1.0_f64).next_down(), 1.0_f64.next_up(), f64::NAN] {
            assert!(fixed_lattice_position(&grid, Vec3::new(outside, 0., 0.)).is_err());
        }
    }

    #[test]
    fn imported_channels_keep_digests_order_and_reject_fp32_overflow() {
        let maps = maps(1.);
        let grid = import_autogrid(&maps, &Ad4Profile::default()).unwrap();
        let digests = maps
            .affinity_maps()
            .map(|(_, m)| m)
            .chain(maps.charge_maps())
            .map(Ad4GridMap::digest)
            .collect();
        assert_eq!(
            grid.source(),
            &GridSource::ImportedAutoGrid {
                channel_digests: digests
            }
        );
        assert_eq!(grid.values().len(), 81);
        for (i, channel) in grid.values().as_chunks::<27>().0.iter().enumerate() {
            assert!(channel.iter().all(|&v| v == (i + 1) as f32));
        }
        assert!(import_autogrid(&self::maps(1e100), &Ad4Profile::default()).is_err());
    }

    #[test]
    fn rejects_inconsistent_ad4_bfgs_receipts() {
        let options = crate::LocalOptOptions {
            max_evaluations: 4,
            max_iterations: 3,
            max_line_search_steps: 2,
            ..Default::default()
        };
        let base = crate::FdLocalOptSummaryF32 {
            evaluations: 1,
            ..Default::default()
        };
        assert!(validate_accepted_summary(base, options).is_ok());
        let max = crate::FdLocalOptSummaryF32 {
            status: 2,
            evaluations: 4,
            iterations: 2,
            line_search_steps: 3,
            gradient_norm: 1.,
            ..base
        };
        assert!(validate_accepted_summary(max, options).is_ok());
        for broken in [
            crate::FdLocalOptSummaryF32 {
                evaluations: 0,
                ..base
            },
            crate::FdLocalOptSummaryF32 {
                iterations: 1,
                ..base
            },
            crate::FdLocalOptSummaryF32 {
                evaluations: 5,
                ..max
            },
            crate::FdLocalOptSummaryF32 {
                iterations: 4,
                ..max
            },
            crate::FdLocalOptSummaryF32 {
                line_search_steps: 7,
                ..max
            },
            crate::FdLocalOptSummaryF32 {
                line_search_steps: 2,
                ..max
            },
            crate::FdLocalOptSummaryF32 {
                total_energy: f32::NAN,
                ..base
            },
            crate::FdLocalOptSummaryF32 {
                gradient_norm: -1.,
                ..base
            },
            crate::FdLocalOptSummaryF32 { status: 5, ..base },
            crate::FdLocalOptSummaryF32 { status: 2, ..base },
        ] {
            assert!(validate_accepted_summary(broken, options).is_err());
        }
    }

    #[test]
    fn lattice_covers_its_source_box_after_decimal_corner_roundoff() {
        let bbox = SearchBox::new(Vec3::new(-15.6, 0., 0.), Vec3::new(8., 1., 1.)).unwrap();
        let origin = bbox.min_corner();
        let high = origin + Vec3::new(16. * 0.5, 2. * 0.5, 2. * 0.5);
        assert!(high.x < bbox.max_corner().x);
        fd_scoring::ad4_pose::validate_box_coverage(&bbox, (origin, high)).unwrap();
        let mut grid = import_autogrid(&maps(1.), &Ad4Profile::default()).unwrap();
        grid.cfg.nodes = [17, 3, 3];
        grid.cfg.spacing = 0.5;
        grid.values.resize(17 * 3 * 3 * 3, 0.);
        grid.origin = origin;
        grid.max = high;
        let ligand = [Ad4Site {
            position: bbox.center,
            atom_type: Ad4AtomType::C,
            charge: 0.,
        }];
        let kin = MolecularKinematics::new(vec![bbox.center], bbox.center, vec![]).unwrap();
        let pose = Pose::identity(0);
        let req = GridOptRequest {
            grid: &grid,
            ligand: &ligand,
            pairs: &[],
            kinematics: &kin,
            pose: &pose,
            search_box: &bbox,
            torsion_count: 0,
            options: Default::default(),
        };
        assert!(pack_grid_opt(&req).is_ok());
    }

    #[test]
    fn large_translation_does_not_hide_uncovered_lattice_or_penalty_overflow() {
        let center = Vec3::new(1e9, 0., 0.);
        let bbox = SearchBox::new(center, Vec3::new(2., 2., 2.)).unwrap();
        let low = bbox.min_corner();
        let high = bbox.max_corner();
        for clipped in [Vec3::new(0.5, 0., 0.), Vec3::new(0., 0.5, 0.)] {
            assert!(
                fd_scoring::ad4_pose::validate_box_coverage(&bbox, (low, high - clipped)).is_err()
            );
        }
        let mut weights = Ad4Profile::default().weights();
        weights.tors = 1e308;
        let profile = Ad4Profile::new(weights, 8.).unwrap();
        let grid = import_autogrid(&maps(1.), &profile).unwrap();
        let zero = Vec3::ZERO;
        let pose = Pose::identity(0);
        let ligand = [Ad4Site {
            position: zero,
            atom_type: Ad4AtomType::C,
            charge: 0.,
        }];
        let kin = MolecularKinematics::new(vec![zero], zero, vec![]).unwrap();
        let bbox = SearchBox::new(zero, Vec3::new(2., 2., 2.)).unwrap();
        let req = GridOptRequest {
            grid: &grid,
            ligand: &ligand,
            pairs: &[],
            kinematics: &kin,
            pose: &pose,
            search_box: &bbox,
            torsion_count: 2,
            options: Default::default(),
        };
        assert!(matches!(
            pack_grid_opt(&req),
            Err(CudaError::InvalidInput("nonfinite AD4 torsional penalty"))
        ));
    }

    #[test]
    fn invalid_ad4_topology_or_map_coverage_fails_before_launch() {
        let grid = import_autogrid(&maps(1.), &Ad4Profile::default()).unwrap();
        let ligand = [Ad4Site {
            position: Vec3::ZERO,
            atom_type: Ad4AtomType::C,
            charge: 0.,
        }];
        let kin = MolecularKinematics::new(vec![Vec3::ZERO], Vec3::ZERO, vec![]).unwrap();
        let bbox = SearchBox::new(Vec3::ZERO, Vec3::new(2., 2., 2.)).unwrap();
        let pose = Pose::identity(0);
        let req = GridOptRequest {
            grid: &grid,
            ligand: &ligand,
            pairs: &[],
            kinematics: &kin,
            pose: &pose,
            search_box: &bbox,
            torsion_count: 0,
            options: Default::default(),
        };
        assert!(pack_grid_opt(&req).is_ok());
        assert!(pack_grid_opt(&GridOptRequest {
            pairs: &[(0, 1)],
            ..req
        })
        .is_err());
        let wider = SearchBox::new(Vec3::ZERO, Vec3::new(2., 2., 2.01)).unwrap();
        assert!(pack_grid_opt(&GridOptRequest {
            search_box: &wider,
            ..req
        })
        .is_err());
        let ligand = [Ad4Site {
            atom_type: Ad4AtomType::N,
            ..ligand[0]
        }];
        assert!(pack_grid_opt(&GridOptRequest {
            ligand: &ligand,
            ..req
        })
        .is_err());
    }
}
