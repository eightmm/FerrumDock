//! Opt-in private host archive trace. Coordinates use the selector's heavy-atom order.

use super::{CandidatePose, DiversePoseCandidate, PreparedDock, SearchConfig};
use std::io::{self, Write};

pub(super) const FLAG: &str = "--audit-resident-mc-candidates";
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
        for (index, point) in c.heavy_coords.iter().enumerate() {
            if index > 0 {
                out.write_all(b",")?;
            }
            write!(out, "[{:?},{:?},{:?}]", point.x, point.y, point.z)?;
        }
        writeln!(out, "]}}")?;
    }
    out.flush()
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
    let window = config
        .energy_window
        .map_or_else(|| "null".to_owned(), |v| v.to_string());
    writeln!(io::stderr().lock(), "{PREFIX}{{\"kind\":\"final\",\"kept_ids\":{:?},\"cutoff\":{:?},\"capacity\":{},\"energy_window\":{window},\"max_modes\":{}}}",
        ids(kept), config.archive_rmsd_cutoff, config.archive_capacity, config.num_modes)
        .map_err(write_error)
}

fn write_error(source: io::Error) -> String {
    format!("could not write resident MC candidate audit to stderr: {source}")
}

#[cfg(test)]
mod tests {
    use super::*;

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
