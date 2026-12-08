use super::*;

const S0_SIZE: CudaError = CudaError::InvalidInput("S0 population workspace span overflow");

pub(crate) struct S0PopulationWorkspace {
    pub(crate) stream: CudaStream,
    function: CudaFunction,
    rows: u32,
    rec: CudaBuffer<crate::ferrum::abi::Site>,
    lig: CudaBuffer<crate::ferrum::abi::Site>,
    heavy: CudaBuffer<u32>,
    offsets: CudaBuffer<u32>,
    neighbors: CudaBuffer<crate::ferrum::abi::Neighbor>,
    score: CudaBuffer<crate::ferrum::abi::PoseConfig>,
    pub(crate) atoms: CudaBuffer<crate::FdLocalOptAtomF32>,
    pub(crate) joints: CudaBuffer<crate::FdTorsionJointU32>,
    pub(crate) moving_atoms: CudaBuffer<u32>,
    config: CudaBuffer<crate::FdLocalOptConfigF32>,
    dimensions: CudaBuffer<u32>,
    pub(crate) in_trans: CudaBuffer<crate::FdVec3F32>,
    pub(crate) in_quat: CudaBuffer<crate::FdVec4F32>,
    pub(crate) in_torsions: CudaBuffer<f32>,
    pub(crate) out_trans: CudaBuffer<crate::FdVec3F32>,
    pub(crate) out_quat: CudaBuffer<crate::FdVec4F32>,
    pub(crate) out_torsions: CudaBuffer<f32>,
    pub(crate) out_summary: CudaBuffer<crate::FdLocalOptSummaryF32>,
    pub(crate) work_coords: CudaBuffer<crate::FdVec3F32>,
    grads: CudaBuffer<crate::FdVec3F32>,
    vectors: CudaBuffer<f32>,
    hessian: CudaBuffer<f32>,
}

impl S0PopulationWorkspace {
    pub(crate) fn bytes(p: &crate::ferrum::PackedOpt, rows: usize) -> Result<u64, CudaError> {
        if rows == 0 || u32::try_from(rows).is_err() {
            return Err(S0_SIZE);
        }
        let angles = rows.checked_mul(p.joints.len()).ok_or(S0_SIZE)?;
        let atoms = rows.checked_mul(p.atoms.len()).ok_or(S0_SIZE)?;
        let vectors = rows.checked_mul(p.vectors).ok_or(S0_SIZE)?;
        let hessian = rows.checked_mul(p.hessian).ok_or(S0_SIZE)?;
        let spans = [
            (
                p.batch.receptor.len(),
                mem::size_of::<crate::ferrum::abi::Site>(),
            ),
            (
                p.batch.ligand.len(),
                mem::size_of::<crate::ferrum::abi::Site>(),
            ),
            (p.heavy.len(), mem::size_of::<u32>()),
            (p.batch.offsets.len(), mem::size_of::<u32>()),
            (
                p.batch.edges.len(),
                mem::size_of::<crate::ferrum::abi::Neighbor>(),
            ),
            (1usize, mem::size_of::<crate::ferrum::abi::PoseConfig>()),
            (p.atoms.len(), mem::size_of::<crate::FdLocalOptAtomF32>()),
            (p.joints.len(), mem::size_of::<crate::FdTorsionJointU32>()),
            (p.moving.len(), mem::size_of::<u32>()),
            (1usize, mem::size_of::<crate::FdLocalOptConfigF32>()),
            (3usize, mem::size_of::<u32>()),
            (rows, mem::size_of::<crate::FdVec3F32>()),
            (rows, mem::size_of::<crate::FdVec4F32>()),
            (angles, mem::size_of::<f32>()),
            (rows, mem::size_of::<crate::FdVec3F32>()),
            (rows, mem::size_of::<crate::FdVec4F32>()),
            (angles, mem::size_of::<f32>()),
            (rows, mem::size_of::<crate::FdLocalOptSummaryF32>()),
            (atoms, mem::size_of::<crate::FdVec3F32>()),
            (atoms, mem::size_of::<crate::FdVec3F32>()),
            (vectors, mem::size_of::<f32>()),
            (hessian, mem::size_of::<f32>()),
        ];
        spans
            .into_iter()
            .try_fold(0u64, |total, (elements, stride)| {
                let bytes = elements
                    .max(1)
                    .checked_mul(stride)
                    .filter(|&n| n <= isize::MAX as usize)
                    .ok_or(S0_SIZE)?;
                total.checked_add(bytes as u64).ok_or(S0_SIZE)
            })
    }
    pub(crate) fn new(
        ctx: &Arc<CudaContext>,
        p: &crate::ferrum::PackedOpt,
        rows: usize,
    ) -> Result<Self, CudaError> {
        Self::bytes(p, rows)?;
        let angles = rows * p.joints.len();
        let atoms = rows * p.atoms.len();
        let vectors = rows * p.vectors;
        let hessian = rows * p.hessian;
        Ok(Self {
            stream: CudaStream::create(ctx.clone())?,
            function: ctx.function("fd_ferrum_s0_population_solve_f32")?,
            rows: rows as u32,
            rec: CudaBuffer::from_slice(ctx, &p.batch.receptor)?,
            lig: CudaBuffer::from_slice(ctx, &p.batch.ligand)?,
            heavy: CudaBuffer::from_slice(ctx, &p.heavy)?,
            offsets: CudaBuffer::from_slice(ctx, &p.batch.offsets)?,
            neighbors: CudaBuffer::from_slice(ctx, &p.batch.edges)?,
            score: CudaBuffer::from_slice(ctx, &[p.batch.config])?,
            atoms: CudaBuffer::from_slice(ctx, &p.atoms)?,
            joints: CudaBuffer::from_slice(ctx, &p.joints)?,
            moving_atoms: CudaBuffer::from_slice(ctx, &p.moving)?,
            config: CudaBuffer::from_slice(ctx, &[p.config])?,
            dimensions: CudaBuffer::from_slice(
                ctx,
                &[
                    p.atoms.len() as u32,
                    p.joints.len() as u32,
                    u32::try_from(p.hessian).map_err(|_| S0_SIZE)?,
                ],
            )?,
            in_trans: CudaBuffer::alloc(ctx.clone(), rows.max(1))?,
            in_quat: CudaBuffer::alloc(ctx.clone(), rows.max(1))?,
            in_torsions: CudaBuffer::alloc(ctx.clone(), angles.max(1))?,
            out_trans: CudaBuffer::alloc(ctx.clone(), rows.max(1))?,
            out_quat: CudaBuffer::alloc(ctx.clone(), rows.max(1))?,
            out_torsions: CudaBuffer::alloc(ctx.clone(), angles.max(1))?,
            out_summary: CudaBuffer::alloc(ctx.clone(), rows.max(1))?,
            work_coords: CudaBuffer::alloc(ctx.clone(), atoms.max(1))?,
            grads: CudaBuffer::alloc(ctx.clone(), atoms.max(1))?,
            vectors: CudaBuffer::alloc(ctx.clone(), vectors.max(1))?,
            hessian: CudaBuffer::alloc(ctx.clone(), hessian.max(1))?,
        })
    }
    pub(crate) fn score_values(
        &self,
        function: &CudaFunction,
        kinds: &CudaBuffer<u8>,
        caps: &CudaBuffer<u32>,
        ready: &CudaBuffer<u32>,
        receipts: &CudaBuffer<LgaValueReceiptF32>,
    ) -> Result<(), CudaError> {
        let mut rows = self.rows;
        let mut atoms = u32::try_from(self.atoms.len()).map_err(|_| S0_SIZE)?;
        let span = |length: usize| u32::try_from(length).map_err(|_| S0_SIZE);
        let buffers = [
            self.rec.checked_kernel_argument(span(self.rec.len())?)?,
            self.lig.checked_kernel_argument(span(self.lig.len())?)?,
            self.heavy
                .checked_kernel_argument(span(self.heavy.len())?)?,
            self.offsets
                .checked_kernel_argument(span(self.offsets.len())?)?,
            self.neighbors
                .checked_kernel_argument(span(self.neighbors.len())?)?,
            self.score.checked_kernel_argument(1)?,
            self.work_coords
                .checked_kernel_argument(rows.checked_mul(atoms).ok_or(S0_SIZE)?)?,
            kinds.checked_kernel_argument(rows)?,
            caps.checked_kernel_argument(rows)?,
            ready.checked_kernel_argument(rows)?,
            receipts.checked_kernel_argument(rows)?,
        ];
        let mut args = [std::ptr::null_mut(); 13];
        args[11] = (&mut atoms as *mut u32).cast();
        args[12] = (&mut rows as *mut u32).cast();
        if function.name != "fd_ferrum_s0_population_lga_value_f32" {
            return Err(CudaError::InvalidInput("wrong S0 LGA value entry"));
        }
        function.launch_checked_population::<11, true>(
            &self.stream,
            buffers,
            [10],
            &mut args,
            (rows.div_ceil(32), 32),
            "cuLaunchKernel(direct S0 LGA value)",
        )
    }
    pub(crate) fn solve(&self, caps: &CudaBuffer<u32>) -> Result<(), CudaError> {
        if caps.len() < self.rows as usize {
            return Err(S0_SIZE);
        }
        self.function.launch_counted(
            &self.stream,
            [
                self.rec.kernel_argument(),
                self.lig.kernel_argument(),
                self.heavy.kernel_argument(),
                self.offsets.kernel_argument(),
                self.neighbors.kernel_argument(),
                self.score.kernel_argument(),
                self.atoms.kernel_argument(),
                self.joints.kernel_argument(),
                self.moving_atoms.kernel_argument(),
                self.config.kernel_argument(),
                self.in_trans.kernel_argument(),
                self.in_quat.kernel_argument(),
                self.in_torsions.kernel_argument(),
                self.out_trans.kernel_argument(),
                self.out_quat.kernel_argument(),
                self.out_torsions.kernel_argument(),
                self.out_summary.kernel_argument(),
                self.work_coords.kernel_argument(),
                self.grads.kernel_argument(),
                self.vectors.kernel_argument(),
                self.hessian.kernel_argument(),
                self.dimensions.kernel_argument(),
                caps.kernel_argument(),
            ],
            self.rows,
            32,
            32,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ferrum::{pack_opt, S0Opt00Request};
    use fd_core::{MolecularKinematics, Pose, Vec3};
    use fd_scoring::{
        ferrum::{evaluate_s0, FerrumAtom, IntraPair, IntraScale},
        SearchBox,
    };

    #[test]
    #[ignore = "requires live NVIDIA GPU and bundled Rust PTX"]
    fn live_s0_lga_value_receipts_match_fp64_and_route_status() {
        let session = crate::CudaSession::new(0).unwrap();
        let ctx = &session.context;
        let origin = Vec3::new(1e9, -1e9, 5e8);
        let position = |x| origin + Vec3::new(x, 0.0, 0.0);
        let site = |x| FerrumAtom {
            atomic_number: 6,
            position: position(x),
        };
        let receptor = [site(4.0)];
        let ligand = [site(0.0), site(-3.0)];
        let pairs = [IntraPair {
            a: 0,
            b: 1,
            scale: IntraScale::OneFour,
        }];
        let search_box = SearchBox::new(origin, Vec3::new(2.0, 4.0, 4.0)).unwrap();
        let kinematics =
            MolecularKinematics::new(vec![position(-3.0), position(0.0)], origin, vec![]).unwrap();
        let pose = Pose::identity(0);
        let p = pack_opt(&S0Opt00Request {
            receptor: &receptor,
            ligand: &ligand,
            heavy_atoms: &[1, 0],
            pairs: &pairs,
            kinematics: &kinematics,
            pose: &pose,
            search_box: Some(search_box),
            options: Default::default(),
        })
        .unwrap();
        let kinds = [1u8, 0, 1, 1, 2, 1, 1, 1, 1];
        let caps = [0, 1, 1, 1, 1, 2, 1, 1, 1];
        let ready = [1, 1, 1, 1, 1, 1, 0, 2, 1];
        let mut coords = vec![crate::FdVec3F32::default(); kinds.len() * 2];
        for row in coords.chunks_exact_mut(2) {
            row[0].x = -3.0;
        }
        coords[3 * 2 + 1].x = 4.0;
        coords[8 * 2 + 1].x = f32::NAN;
        let ws = S0PopulationWorkspace::new(ctx, &p, kinds.len()).unwrap();
        ws.work_coords.copy_from_slice(&coords).unwrap();
        let sentinel = LgaValueReceiptF32 {
            status: u32::MAX,
            ..Default::default()
        };
        let mut observed = [sentinel; 9];
        let receipts = CudaBuffer::from_slice(ctx, &observed).unwrap();
        let kinds = CudaBuffer::from_slice(ctx, &kinds).unwrap();
        let caps = CudaBuffer::from_slice(ctx, &caps).unwrap();
        let ready = CudaBuffer::from_slice(ctx, &ready).unwrap();
        ws.score_values(
            &ctx.function("fd_ferrum_s0_population_lga_value_f32")
                .unwrap(),
            &kinds,
            &caps,
            &ready,
            &receipts,
        )
        .unwrap();
        ws.stream.synchronize().unwrap();
        receipts.copy_to_slice(&mut observed).unwrap();
        assert_eq!(observed[0], sentinel);
        assert_eq!(observed[1], sentinel);
        let v = observed[2];
        assert_eq!((v.status, v.evaluations), (0, 1));
        let e = evaluate_s0(&receptor, &ligand, &pairs).unwrap().terms;
        let inter = e.inter_lj_attractive + e.inter_lj_repulsive + e.inter_steric_barrier;
        let intra = e.intra_lj_attractive + e.intra_lj_repulsive;
        let penalty = ligand
            .iter()
            .map(|a| search_box.penalty(a.position).0)
            .sum::<f64>();
        for (actual, expected) in [
            (v.inter_energy, inter),
            (v.intra_energy, intra),
            (v.box_penalty, penalty),
            (v.total_energy, inter + intra + penalty),
        ] {
            assert!((f64::from(actual) - expected).abs() <= 5e-5 + 3e-5 * expected.abs());
        }
        for (row, expected) in
            observed[3..]
                .iter()
                .zip([(1, 1), (3, 0), (3, 0), (2, 1), (5, 0), (2, 1)])
        {
            assert_eq!((row.status, row.evaluations), expected);
        }
    }
}
