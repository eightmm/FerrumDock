//! Opt-in private host archive trace. Coordinates use the selector's heavy-atom order.

use super::{resident_pose_geometry, ResidentTask, Vec3};
use super::{CandidatePose, DiversePoseCandidate, PreparedDock, SearchConfig};
use fd_cuda::{FdMcChainStateF32, McChainSnapshot};
use std::io::{self, Write};

pub(super) const FLAG: &str = "--audit-resident-mc-candidates";
pub(super) const WORK_FLAG: &str = "--audit-resident-mc-work";
pub(super) const EVERY_STEP_FLAG: &str = "--audit-resident-mc-every-step";
pub(super) const FINAL_BANK_FLAG: &str = "--audit-resident-mc-admit-final-current";
const PREFIX: &str = "FD_RESIDENT_MC_AUDIT\t";

pub(super) fn header(prepared: &PreparedDock) -> Result<(), String> {
    let serials: Vec<_> = prepared
        .heavy_indices
        .iter()
        .map(|&i| prepared.ligand.atoms[i].raw.serial)
        .collect();
    writeln!(
        io::stderr().lock(),
        "{PREFIX}{{\"kind\":\"header\",\"version\":1,\"heavy_serials\":{serials:?}}}"
    )
    .map_err(write_error)
}

pub(super) fn write_ingress(mut out: impl Write, candidates: &[CandidatePose]) -> io::Result<()> {
    for c in candidates {
        write!(out, "{PREFIX}{{\"kind\":\"candidate\",\"id\":{},\"chain_id\":{},\"proposal_index\":{},\"objective\":{:?},\"heavy_coords\":[",
            c.candidate_id, c.chain_id, c.proposal_index, c.sort_energy())?;
        finish_coords(&mut out, &c.heavy_coords)?;
    }
    out.flush()
}

pub(super) fn finish_coords(out: &mut impl Write, coords: &[Vec3]) -> io::Result<()> {
    for (index, point) in coords.iter().enumerate() {
        if index > 0 {
            out.write_all(b",")?;
        }
        write!(out, "[{:?},{:?},{:?}]", point.x, point.y, point.z)?;
    }
    writeln!(out, "]}}")
}

// Observation reads two successive device states. It never updates the archive's
// candidate IDs, previous accept counters, best keys, or selected poses.
fn changed_states(st: &FdMcChainStateF32, previous: Option<&FdMcChainStateF32>) -> (bool, bool) {
    let current = st.initialized == 1
        && previous.is_none_or(|p| st.proposals_accepted_mc > p.proposals_accepted_mc);
    let best = st.has_best != 0
        && previous.is_none_or(|p| {
            p.has_best == 0
                || (st.best_step, st.best_total_energy.to_bits())
                    != (p.best_step, p.best_total_energy.to_bits())
        });
    (current, best)
}

pub(super) fn observe(
    task: ResidentTask<'_>,
    step: usize,
    chains: &[McChainSnapshot],
    previous: Option<&[McChainSnapshot]>,
    tolerance: f32,
) -> Result<(), String> {
    if chains.len() != task.config.num_chains || previous.is_some_and(|p| p.len() != chains.len()) {
        return Err("fine observation requires one complete resident task".to_owned());
    }
    let mut out = io::BufWriter::new(io::stderr().lock());
    for (chain_id, snapshot) in chains.iter().enumerate() {
        let st = &snapshot.state;
        let (current, best) = changed_states(st, previous.map(|p| &p[chain_id].state));
        for (record, role, proposal, objective, raw) in [
            (
                current && st.cur_max_box_violation <= tolerance,
                "current",
                st.proposal_index,
                st.cur_total_energy,
                &snapshot.cur_pose,
            ),
            (
                best && st.best_feasible != 0,
                "best",
                st.best_step,
                st.best_total_energy,
                &snapshot.best_pose,
            ),
        ] {
            if !record {
                continue;
            }
            let (_, _, coords) = resident_pose_geometry(task.prepared, raw)
                .ok_or_else(|| "invalid fine observation geometry".to_owned())?;
            if !objective.is_finite() {
                return Err("nonfinite fine observation objective".to_owned());
            }
            if task.config.search_box.max_violation(&coords)
                > task.config.search_box.feasibility_tolerance_angstrom
            {
                continue;
            }
            write!(out, "{PREFIX}{{\"kind\":\"observation\",\"step\":{step},\"role\":\"{role}\",\"chain_id\":{chain_id},\"proposal_index\":{proposal},\"objective\":{:?},\"heavy_coords\":[", f64::from(objective))
                .map_err(write_error)?;
            finish_coords(&mut out, &coords).map_err(write_error)?;
        }
    }
    writeln!(
        out,
        "{PREFIX}{{\"kind\":\"observed_step\",\"step\":{step}}}"
    )
    .map_err(write_error)?;
    out.flush().map_err(write_error)
}

pub(super) fn ingress(candidates: &[CandidatePose]) -> Result<(), String> {
    write_ingress(io::BufWriter::new(io::stderr().lock()), candidates).map_err(write_error)
}

fn ids(candidates: &[CandidatePose]) -> Vec<u64> {
    candidates.iter().map(|c| c.candidate_id).collect()
}

pub(super) fn chunk(steps: usize, kept: &[CandidatePose]) -> Result<(), String> {
    writeln!(
        io::stderr().lock(),
        "{PREFIX}{{\"kind\":\"chunk\",\"steps\":{steps},\"kept_ids\":{:?}}}",
        ids(kept)
    )
    .map_err(write_error)
}

pub(super) fn finish(config: &SearchConfig, kept: &[CandidatePose]) -> Result<(), String> {
    let selection = config.final_clustering();
    let window = selection
        .energy_window
        .map_or_else(|| "null".to_owned(), |v| v.to_string());
    writeln!(io::stderr().lock(), "{PREFIX}{{\"kind\":\"final\",\"kept_ids\":{:?},\"cutoff\":{:?},\"capacity\":{},\"energy_window\":{window},\"max_modes\":{}}}",
        ids(kept), selection.rmsd_cutoff, config.archive_capacity, config.num_modes)
        .map_err(write_error)
}

pub(super) fn final_bank(
    first_id: u64,
    added: usize,
    kept: &[CandidatePose],
) -> Result<(), String> {
    let ranked_ids = ids(kept);
    let admitted: Vec<bool> = ranked_ids.iter().map(|&id| id >= first_id).collect();
    writeln!(io::stderr().lock(), "FD_RESIDENT_MC_FINAL_BANK\t{{\"added_candidates\":{added},\"first_admitted_id\":{first_id},\"ranked_candidate_ids\":{ranked_ids:?},\"ranked_admitted\":{admitted:?}}}").map_err(write_error)
}

/// Hash the actual FP32 bits in a fixed order, including signed zeros. The
/// trace is a replay diagnostic, not a portable pose format.
fn state_digest(row: &McChainSnapshot, bytes: &mut Vec<u8>) -> String {
    let s = &row.state;
    bytes.clear();
    for x in [
        s.cur_total_energy,
        s.cur_inter_energy,
        s.cur_intra_energy,
        s.cur_box_penalty,
        s.cur_max_box_violation,
        s.cur_grad_norm,
        s.best_total_energy,
        s.best_inter_energy,
        s.best_intra_energy,
        s.best_box_penalty,
        s.best_max_box_violation,
    ] {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    for pose in [&row.cur_pose, &row.best_pose] {
        bytes.extend_from_slice(&(pose.torsions.len() as u64).to_le_bytes());
        for x in pose
            .translation
            .iter()
            .chain(&pose.orientation)
            .chain(&pose.torsions)
        {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
    }
    fd_chem::sha256_hex(bytes)
}

/// Consume the synchronized snapshot before the normal archive decision.
/// No extra launch, state query, per-step observation or candidate admission.
pub(super) fn write_work(
    out: impl Write,
    seed: u64,
    round: usize,
    steps: usize,
    rows: &[McChainSnapshot],
) -> io::Result<()> {
    let mut out = io::BufWriter::new(out);
    let mut bytes = Vec::new();
    for (chain, row) in rows.iter().enumerate() {
        let s = &row.state;
        let digest = state_digest(row, &mut bytes);
        writeln!(
            out,
            concat!(
                "FD_RESIDENT_MC_WORK\t{{\"version\":1,\"seed\":{},\"round\":{},",
                "\"steps\":{},\"chain\":{},\"rng_state\":\"{:016x}\",\"rng_inc\":\"{:016x}\",",
                "\"initialized\":{},\"has_best\":{},\"best_feasible\":{},\"best_step\":{},",
                "\"proposal_index\":{},\"attempted\":{},\"accepted\":{},\"rejected_mc\":{},",
                "\"failed_local\":{},\"truncated_local\":{},\"infeasible\":{},",
                "\"remaining\":{},\"evaluations\":{},\"iterations\":{},\"exhausted\":{},",
                "\"pose_energy_sha256\":\"{}\"}}"
            ),
            seed,
            round,
            steps,
            chain,
            s.rng_state,
            s.rng_inc,
            s.initialized,
            s.has_best,
            s.best_feasible,
            s.best_step,
            s.proposal_index,
            s.proposals_attempted,
            s.proposals_accepted_mc,
            s.proposals_rejected_mc,
            s.proposals_rejected_local,
            s.proposals_truncated_local,
            s.proposals_infeasible,
            s.remaining_evals,
            s.total_evaluations,
            s.total_iterations,
            s.budget_exhausted,
            digest,
        )?;
    }
    out.flush()
}

fn write_error(source: io::Error) -> String {
    format!("could not write resident MC candidate audit to stderr: {source}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resident_work_preserves_rng_bits_pose_order_and_flush_errors() {
        let pose = |x: f32| fd_cuda::LocalOptPoseF32 {
            translation: [x, x + 1., x + 2.],
            orientation: [0., 0., 0., 1.],
            torsions: vec![x + 3.],
        };
        let rows = [McChainSnapshot {
            state: FdMcChainStateF32 {
                rng_state: u64::MAX,
                rng_inc: 3,
                cur_total_energy: 1.,
                cur_inter_energy: 2.,
                cur_intra_energy: 3.,
                cur_box_penalty: 4.,
                cur_max_box_violation: 5.,
                cur_grad_norm: 6.,
                best_total_energy: 7.,
                best_inter_energy: 8.,
                best_intra_energy: 9.,
                best_box_penalty: 10.,
                best_max_box_violation: 11.,
                proposals_attempted: 17,
                proposals_accepted_mc: 5,
                proposals_rejected_mc: 10,
                proposals_rejected_local: 2,
                ..Default::default()
            },
            cur_pose: pose(12.),
            best_pose: pose(16.),
        }];
        let mut bytes = Vec::new();
        write_work(&mut bytes, 44, 2, 32, &rows).unwrap();
        let text = String::from_utf8(bytes).unwrap();
        assert!(text.contains(r#""rng_state":"ffffffffffffffff","rng_inc":"0000000000000003""#));
        assert!(text.contains(r#""attempted":17,"accepted":5,"rejected_mc":10,"failed_local":2"#));
        // Little-endian 11 floats, followed by two (u64 length, 8 floats) pairs.
        assert!(text.contains("b9eabaae20de67dd5810f16ab439b945ee02d8beadd93f46cac0ff1da72dde56"));
        assert_eq!(
            write_work(&mut [0u8; 1][..], 44, 2, 32, &rows)
                .unwrap_err()
                .kind(),
            io::ErrorKind::WriteZero
        );
    }

    #[test]
    fn fine_observation_emits_init_accept_and_changed_best_only() {
        let init = FdMcChainStateF32 {
            initialized: 1,
            has_best: 1,
            best_total_energy: -1.,
            ..Default::default()
        };
        assert_eq!(changed_states(&init, None), (true, true));
        assert_eq!(changed_states(&init, Some(&init)), (false, false));
        let mut st = init;
        st.proposals_accepted_mc += 1;
        assert_eq!(changed_states(&st, Some(&init)), (true, false));
        st = init;
        st.best_step = 3;
        st.best_total_energy = -2.;
        assert_eq!(changed_states(&st, Some(&init)), (false, true));
        st.initialized = 2;
        st.has_best = 0;
        assert_eq!(changed_states(&st, None), (false, false));
    }
    #[test]
    fn candidate_audit_write_failure_preserves_io_cause() {
        let message = write_error(io::Error::new(
            io::ErrorKind::BrokenPipe,
            "trace reader closed",
        ));
        assert!(message.contains("stderr"));
        assert!(message.contains("trace reader closed"));
    }
}
