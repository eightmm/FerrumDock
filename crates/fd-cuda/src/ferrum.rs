//! Fixed-pose FerrumScore S0 CUDA energy components and ligand gradients.
use crate::atom_rows::local_position;
use crate::{CudaError, CudaSession};
use fd_core::Vec3;
use fd_scoring::ferrum::{FerrumAtom, IntraPair, IntraScale, PhysicalEvaluation, PhysicalTerms};
use fd_scoring::molecular::SearchBox;

#[path = "../../../device/fd-cuda-kernels/src/ferrum_abi.rs"]
pub(crate) mod abi;
use abi::{Neighbor, Site};

fn pack_site(atom: &FerrumAtom, position: [f32; 3]) -> Result<Site, CudaError> {
    let params = fd_scoring::ferrum::parameters(atom.atomic_number)
        .map_err(|_| CudaError::InvalidInput("unsupported FerrumScore element"))?;
    Ok(Site {
        position,
        x: params.x as f32,
        depth: params.depth as f32,
        radius: params.radius as f32,
    })
}

fn adjacency(count: usize, pairs: &[IntraPair]) -> Result<(Vec<u32>, Vec<Neighbor>), CudaError> {
    crate::atom_rows::adjacency(
        count,
        pairs.iter().map(|p| {
            (
                p.a,
                p.b,
                match p.scale {
                    IntraScale::OneFour => 0.5,
                    IntraScale::Nonbonded => 1.0,
                },
            )
        }),
    )
}

/// Evaluate the fixed S0 physical model in FP32. Each ligand heavy atom owns
/// its gradient. The host adds the five device-computed components in FP64.
pub fn evaluate_s0(
    session: &CudaSession,
    receptor: &[FerrumAtom],
    ligand: &[FerrumAtom],
    pairs: &[IntraPair],
) -> Result<PhysicalEvaluation, CudaError> {
    let (receptor, ligand) =
        crate::atom_rows::pack_molecules(receptor, ligand, |s| s.position, pack_site)?;
    let (offsets, edges) = adjacency(ligand.len(), pairs)?;
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        let rows = crate::driver::evaluate_atom_rows(
            session,
            &receptor,
            &ligand,
            &offsets,
            &edges,
            receptor.len() as u32,
        )?;
        let mut terms = PhysicalTerms::default();
        let mut gradients = Vec::with_capacity(rows.len());
        for row in rows {
            if row.status != 0 || !row.terms.iter().chain(&row.gradient).all(|v| v.is_finite()) {
                return Err(CudaError::InvalidInput(
                    "singular or nonfinite FerrumScore device result",
                ));
            }
            add_terms(&mut terms, row.terms);
            let [x, y, z] = row.gradient.map(f64::from);
            gradients.push(fd_core::Vec3::new(x, y, z));
        }
        Ok(PhysicalEvaluation {
            terms,
            ligand_gradients: gradients,
        })
    }
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    {
        let _ = (session, receptor, offsets, edges);
        Err(CudaError::DriverLibraryUnavailable)
    }
}

fn add_terms(terms: &mut PhysicalTerms, row: [f32; 5]) {
    let [ir, ia, b, lr, la] = row.map(f64::from);
    terms.inter_lj_repulsive += ir;
    terms.inter_lj_attractive += ia;
    terms.inter_steric_barrier += b;
    terms.intra_lj_repulsive += lr;
    terms.intra_lj_attractive += la;
}

/// Pose-major heavy-atom world coordinates for a single ligand topology.
/// Template atom order defines the CSR and the Cartesian gradient order.
#[derive(Clone, Copy, Debug)]
pub struct S0PoseBatch<'a> {
    pub receptor: &'a [FerrumAtom],
    pub ligand: &'a [FerrumAtom],
    pub pairs: &'a [IntraPair],
    pub coordinates: &'a [Vec3],
    pub pose_count: usize,
    pub search_box: Option<SearchBox>,
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct S0PoseValue {
    pub terms: PhysicalTerms,
    pub box_penalty: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct S0PoseGradient {
    pub value: S0PoseValue,
    pub ligand_gradients: Vec<Vec3>,
    pub box_gradients: Vec<Vec3>,
}

struct PackedBatch {
    receptor: Vec<Site>,
    ligand: Vec<Site>,
    offsets: Vec<u32>,
    edges: Vec<Neighbor>,
    config: abi::PoseConfig,
}

fn pack_batch(batch: &S0PoseBatch<'_>) -> Result<PackedBatch, CudaError> {
    let rows = batch.coordinates.len();
    if rows == 0
        || rows > u32::MAX as usize
        || batch.receptor.is_empty()
        || batch.receptor.len() > u32::MAX as usize
        || batch.ligand.len().checked_mul(batch.pose_count) != Some(rows)
    {
        return Err(CudaError::InvalidInput(
            "invalid FerrumScore pose dimensions",
        ));
    }
    let origin = batch.coordinates[0];
    let mut config = abi::PoseConfig {
        receptor_count: batch.receptor.len() as u32,
        atoms: batch.ligand.len() as u32,
        ..Default::default()
    };
    if let Some(bounds) = batch.search_box {
        bounds
            .validate()
            .map_err(|_| CudaError::InvalidInput("invalid FerrumScore box"))?;
        config.low = local_position(bounds.min_corner(), origin)?;
        config.high = local_position(bounds.max_corner(), origin)?;
        config.stiffness = bounds.penalty_stiffness as f32;
        if (0..3).any(|k| config.low[k] >= config.high[k])
            || !config.stiffness.is_finite()
            || (bounds.penalty_stiffness > 0.0 && config.stiffness == 0.0)
        {
            return Err(CudaError::InvalidInput("box exceeds local FP32 range"));
        }
    }
    let (offsets, edges) = adjacency(batch.ligand.len(), batch.pairs)?;
    let receptor = batch
        .receptor
        .iter()
        .map(|a| pack_site(a, local_position(a.position, origin)?))
        .collect::<Result<_, _>>()?;
    let template = batch
        .ligand
        .iter()
        .map(|a| {
            if !a.position.is_finite() {
                return Err(CudaError::InvalidInput("nonfinite ligand template"));
            }
            pack_site(a, [0.0; 3])
        })
        .collect::<Result<Vec<_>, _>>()?;
    let ligand = template
        .iter()
        .cycle()
        .zip(batch.coordinates)
        .map(|(site, &position)| {
            Ok(Site {
                position: local_position(position, origin)?,
                ..*site
            })
        })
        .collect::<Result<_, CudaError>>()?;
    Ok(PackedBatch {
        receptor,
        ligand,
        offsets,
        edges,
        config,
    })
}

fn evaluate_rows(
    session: &CudaSession,
    batch: &S0PoseBatch<'_>,
    gradients: bool,
) -> Result<Vec<abi::PoseRow>, CudaError> {
    let PackedBatch {
        receptor,
        ligand,
        offsets,
        edges,
        config,
    } = pack_batch(batch)?;
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        crate::driver::ferrum_pose_rows(
            session, &receptor, &ligand, &offsets, &edges, config, gradients,
        )
    }
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    {
        let _ = (session, receptor, ligand, offsets, edges, config, gradients);
        Err(CudaError::DriverLibraryUnavailable)
    }
}

fn pose_value(rows: &[abi::PoseRow]) -> Result<S0PoseValue, CudaError> {
    let mut value = S0PoseValue::default();
    for row in rows {
        if row.physical.status != 0
            || !row.penalty.is_finite()
            || !row.physical.terms.iter().all(|x| x.is_finite())
        {
            return Err(CudaError::InvalidInput(
                "singular or nonfinite FerrumScore pose result",
            ));
        }
        add_terms(&mut value.terms, row.physical.terms);
        value.box_penalty += f64::from(row.penalty);
    }
    Ok(value)
}

/// Evaluate energies and separate box penalties in pose order.
pub fn evaluate_s0_pose_values(
    session: &CudaSession,
    batch: &S0PoseBatch<'_>,
) -> Result<Vec<S0PoseValue>, CudaError> {
    evaluate_rows(session, batch, false)?
        .chunks_exact(batch.ligand.len())
        .map(pose_value)
        .collect()
}

/// Evaluate energies and independent physical and box Cartesian derivatives.
pub fn evaluate_s0_pose_gradients(
    session: &CudaSession,
    batch: &S0PoseBatch<'_>,
) -> Result<Vec<S0PoseGradient>, CudaError> {
    let rows = evaluate_rows(session, batch, true)?;
    rows.chunks_exact(batch.ligand.len())
        .map(|pose| {
            let value = pose_value(pose)?;
            let mut ligand_gradients = Vec::with_capacity(pose.len());
            let mut box_gradients = Vec::with_capacity(pose.len());
            for row in pose {
                let vector = |xyz: [f32; 3]| {
                    let [x, y, z] = xyz.map(f64::from);
                    let v = Vec3::new(x, y, z);
                    if v.is_finite() {
                        Ok(v)
                    } else {
                        Err(CudaError::InvalidInput(
                            "nonfinite FerrumScore pose gradient",
                        ))
                    }
                };
                ligand_gradients.push(vector(row.physical.gradient)?);
                box_gradients.push(vector(row.box_gradient)?);
            }
            Ok(S0PoseGradient {
                value,
                ligand_gradients,
                box_gradients,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pose_packing_preserves_a_common_frame_and_rejects_bad_spans_and_boxes() {
        let point = Vec3::new(2.0, -1.0, 4.0);
        let atom = FerrumAtom {
            atomic_number: 6,
            position: point,
        };
        let sites = [atom];
        let coordinates = [point, point + Vec3::new(2.5, -1.0, 0.5)];
        let bounds = SearchBox::new(point, Vec3::new(4.0, 6.0, 8.0)).unwrap();
        let batch = S0PoseBatch {
            receptor: &sites,
            ligand: &sites,
            pairs: &[],
            coordinates: &coordinates,
            pose_count: 2,
            search_box: Some(bounds),
        };
        let packed = pack_batch(&batch).unwrap();
        assert_eq!(packed.offsets, [0, 0]);
        assert!(packed.edges.is_empty());
        let shift = Vec3::new(1e9, -1e9, 2e9);
        let moved = [FerrumAtom {
            position: point + shift,
            ..atom
        }];
        let translated = pack_batch(&S0PoseBatch {
            receptor: &moved,
            ligand: &moved,
            coordinates: &coordinates.map(|p| p + shift),
            search_box: Some(SearchBox {
                center: bounds.center + shift,
                ..bounds
            }),
            ..batch
        })
        .unwrap();
        assert_eq!(packed.config.low, translated.config.low);
        assert_eq!(packed.config.high, translated.config.high);
        assert_eq!(packed.receptor[0].position, translated.receptor[0].position);
        assert_eq!(packed.ligand[1].position, translated.ligand[1].position);
        for invalid in [
            S0PoseBatch {
                coordinates: &[],
                ..batch
            },
            S0PoseBatch {
                pose_count: 0,
                ..batch
            },
            S0PoseBatch {
                pose_count: usize::MAX,
                ligand: &[atom, atom],
                ..batch
            },
            S0PoseBatch {
                coordinates: &[point, Vec3::new(f64::MAX, 0.0, 0.0)],
                ..batch
            },
            S0PoseBatch {
                receptor: &[],
                ..batch
            },
            S0PoseBatch {
                ligand: &[FerrumAtom {
                    atomic_number: 0,
                    ..atom
                }],
                ..batch
            },
            S0PoseBatch {
                search_box: Some(SearchBox {
                    center: Vec3::new(1e10, 0.0, 0.0),
                    ..bounds
                }),
                ..batch
            },
            S0PoseBatch {
                search_box: Some(SearchBox {
                    penalty_stiffness: f64::MAX,
                    ..bounds
                }),
                ..batch
            },
        ] {
            assert!(pack_batch(&invalid).is_err());
        }
    }

    #[test]
    fn csr_retains_both_endpoints_and_one_four_scaling() {
        let p = IntraPair {
            a: 2,
            b: 0,
            scale: IntraScale::OneFour,
        };
        let (offsets, edges) = adjacency(3, &[p]).unwrap();
        assert_eq!(offsets, [0, 1, 1, 2]);
        assert_eq!((edges[0].atom, edges[1].atom), (2, 0));
        assert!(edges.iter().all(|n| n.scale == 0.5));
        assert!(adjacency(3, &[p, IntraPair { a: 0, b: 2, ..p }]).is_err());
        assert!(adjacency(2, &[p]).is_err());
    }
}
