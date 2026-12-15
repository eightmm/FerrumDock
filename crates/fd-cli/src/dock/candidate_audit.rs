//! Opt-in private host archive trace. Coordinates use the selector's heavy-atom order.

use super::{resident_pose_geometry, ResidentTask, Vec3};
use super::{CandidatePose, DiversePoseCandidate, PreparedDock, SearchConfig};
use fd_cuda::{FdMcChainStateF32, McChainSnapshot};
use std::io::{self, Write};

pub(super) const FLAG: &str = "--audit-resident-mc-candidates";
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

fn finish_coords(out: &mut impl Write, coords: &[Vec3]) -> io::Result<()> {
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

fn write_error(source: io::Error) -> String {
    format!("could not write resident MC candidate audit to stderr: {source}")
}

#[cfg(test)]
mod tests {
    use super::*;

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
