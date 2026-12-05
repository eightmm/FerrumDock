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

fn pack(sites: &[Ad4Site]) -> Result<Vec<abi::Site>, CudaError> {
    if sites.is_empty() || u32::try_from(sites.len()).is_err() {
        return Err(CudaError::InvalidInput("invalid AD4 site count"));
    }
    sites
        .iter()
        .map(|s| {
            let p = s.atom_type.parameters();
            let q = s.charge as f32;
            let coords = s.position;
            let position = [coords.x as f32, coords.y as f32, coords.z as f32];
            if !position.iter().all(|v| v.is_finite()) || !q.is_finite() {
                return Err(CudaError::InvalidInput(
                    "AD4 site exceeds finite FP32 range",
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
        })
        .collect()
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
    let rec = pack(receptor)?;
    let lig = pack(ligand)?;
    let (offsets, edges) =
        crate::atom_rows::adjacency(lig.len(), pairs.iter().map(|&(a, b)| (a, b, 1.0)))?;
    let w = profile.weights();
    let params = abi::Params {
        receptor_count: rec.len() as u32,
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
