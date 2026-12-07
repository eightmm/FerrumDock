use super::*;
use crate::population_lga_update::order_population;
use std::vec;
use std::vec::Vec;

const POP: u32 = 4;
const ARCHIVE: u32 = 3;
const PAYLOADS: u32 = 2 * POP + ARCHIVE + 1;
const POLICY: LgaUpdateConfig = LgaUpdateConfig {
    archive_capacity: ARCHIVE,
    payload_capacity: PAYLOADS,
    heavy_atom_count: 1,
    torsion_count: 1,
    energy_window_enabled: 0,
    reserved: 0,
    rmsd_cutoff: 0.5,
    energy_window: 0.0,
};

fn cohort(generation: u64, admitted: u32) -> Cohort {
    Cohort {
        task_id: 41,
        attempt_id: 5,
        batch_id: generation + 1,
        generation,
        admitted,
        population_capacity: POP,
        elite_count: 1,
    }
}

fn point(x: f32) -> FdVec3F32 {
    FdVec3F32 {
        x,
        y: 0.0,
        z: 0.0,
        _pad: 0.0,
    }
}

fn rotation(w: f32) -> FdVec4F32 {
    FdVec4F32 {
        w,
        x: 0.0,
        y: 0.0,
        z: 0.0,
    }
}

fn child(slot: u32, row: u32, objective: f64, eligible: u32) -> LgaUpdateChild {
    LgaUpdateChild {
        objective,
        payload_row: row,
        chain_id: slot,
        kind: row % 2,
        eligible,
    }
}

fn details(row: LgaUpdateChild) -> LgaAcceptedDetails {
    LgaAcceptedDetails {
        summary: FdLocalOptSummaryF32 {
            inter_energy: row.objective as f32,
            total_energy: row.objective as f32,
            iterations: if row.kind == 0 { 4 } else { 0 },
            evaluations: if row.kind == 0 { 3 } else { 1 },
            ..FdLocalOptSummaryF32::default()
        },
        box_violation: if row.eligible == 2 { 2.0 } else { 0.0 },
        kind: row.kind,
        reserved: 0,
    }
}

#[test]
fn attestation_and_classification_bind_the_exact_logical_cohort() {
    let ready = LgaUpdateAttestation {
        task_id: 41,
        attempt_id: 5,
        batch_id: 2,
        generation: 1,
        admitted: 3,
        ready: 1,
        ..LgaUpdateAttestation::default()
    };
    assert!(ready.attests(cohort(1, 3)));
    assert!(!ready.attests(cohort(1, 2)));
    assert!(!ready.attests(cohort(0, 3)));
    assert!(!LgaUpdateAttestation { status: 1, ..ready }.attests(cohort(1, 3)));
    assert!(
        !LgaUpdateAttestation {
            attempt_id: 4,
            ..ready
        }
        .attests(cohort(1, 3))
    );
    assert!(!LgaUpdateAttestation { ready: 2, ..ready }.attests(cohort(1, 3)));
    assert_eq!(child(2, 1, -5.0, 2).classification(1, 2), Ok(Some(false)));
    assert_eq!(child(2, 1, -5.0, 1).classification(1, 2), Ok(Some(true)));
    assert_eq!(child(2, 1, f64::NAN, 0).classification(1, 2), Ok(None));
    assert_eq!(
        child(2, 1, f64::NAN, 1).classification(1, 2),
        Err(FD_LGA_UPDATE_INVALID_ROW)
    );
    assert_eq!(
        child(3, 1, -5.0, 2).classification(1, 2),
        Err(FD_LGA_UPDATE_INVALID_ROW)
    );
    assert_eq!(
        child(2, 0, -5.0, 2).classification(1, 2),
        Err(FD_LGA_UPDATE_INVALID_ROW)
    );
}

struct Resident {
    trans: [FdVec3F32; PAYLOADS as usize],
    quat: [FdVec4F32; PAYLOADS as usize],
    torsions: [f32; PAYLOADS as usize],
    heavy: [FdVec3F32; PAYLOADS as usize],
    details: [LgaAcceptedDetails; PAYLOADS as usize],
    parents: Vec<LgaCandidate>,
    archive: Vec<LgaCandidateRef>,
    receipt: LgaUpdateReceipt,
}

impl Resident {
    fn new() -> Self {
        Self {
            trans: [FdVec3F32::default(); PAYLOADS as usize],
            quat: [FdVec4F32::default(); PAYLOADS as usize],
            torsions: [0.0; PAYLOADS as usize],
            heavy: [FdVec3F32::default(); PAYLOADS as usize],
            details: [LgaAcceptedDetails::default(); PAYLOADS as usize],
            parents: Vec::new(),
            archive: Vec::new(),
            receipt: LgaUpdateReceipt::default(),
        }
    }

    fn payload(&self, row: u32) -> [u64; 5] {
        let i = row as usize;
        [
            u64::from(self.trans[i].x.to_bits()),
            u64::from(self.quat[i].w.to_bits()),
            u64::from(self.torsions[i].to_bits()),
            u64::from(self.heavy[i].x.to_bits()),
            self.details[i].box_violation.to_bits(),
        ]
    }

    fn run(&mut self, generation: u64, rows: &[LgaUpdateChild]) -> Result<LgaUpdateReceipt, u32> {
        let layout = ScratchLayout::new(POP as usize, ARCHIVE as usize, PAYLOADS as usize).unwrap();
        assert_eq!(
            layout.words,
            lga_update_scratch_words(POP, ARCHIVE, PAYLOADS).unwrap()
        );
        let mut words = vec![u64::MAX; layout.words];
        let (mut scratch, live) = unsafe {
            UpdateScratch::new(
                words.as_mut_ptr(),
                layout,
                POP as usize,
                ARCHIVE as usize,
                PAYLOADS as usize,
            )
        };
        order_population(&mut self.parents).unwrap();
        let old_payloads: Vec<_> = self
            .parents
            .iter()
            .map(|p| p.scored.row)
            .chain(self.archive.iter().map(|a| a.payload.0))
            .chain((self.receipt.best.candidate_id != 0).then_some(self.receipt.best.payload.0))
            .map(|row| (row, self.payload(row)))
            .collect();
        let trans: Vec<_> = rows
            .iter()
            .enumerate()
            .map(|(i, _)| point((generation * 4 + i as u64) as f32))
            .collect();
        let quat = vec![rotation(1.0); rows.len()];
        let torsions: Vec<_> = rows
            .iter()
            .enumerate()
            .map(|(i, _)| i as f32 * 0.25)
            .collect();
        let heavy: Vec<_> = rows
            .iter()
            .enumerate()
            .map(|(i, _)| point(i as f32 * 0.5))
            .collect();
        let details: Vec<_> = rows.iter().copied().map(details).collect();
        let replay = ReplayPayloads {
            trans: trans.as_ptr(),
            quat: quat.as_ptr(),
            torsions: torsions.as_ptr(),
            heavy: heavy.as_ptr(),
            details: details.as_ptr(),
        };
        let resident = ResidentPayloads {
            trans: self.trans.as_mut_ptr(),
            quat: self.quat.as_mut_ptr(),
            torsions: self.torsions.as_mut_ptr(),
            heavy: self.heavy.as_mut_ptr(),
            details: self.details.as_mut_ptr(),
        };
        let mut pool = PayloadPool::new(live, &self.parents, &self.archive, self.receipt.best)?;
        let elites = self.parents.len().min(1);
        let next = apply_cohort(
            POLICY,
            cohort(generation, rows.len() as u32),
            &self.parents,
            &self.archive,
            self.receipt,
            &mut scratch,
            |i| unsafe {
                pool.receive(
                    i as u32,
                    (elites + i) as u32,
                    rows[i],
                    &replay,
                    &resident,
                    POLICY,
                )
            },
            |a, b| unsafe { resident.direct_rmsd(a, b, 1) },
        );
        for (row, payload) in old_payloads {
            assert_eq!(
                self.payload(row),
                payload,
                "previously live payload {row} overwritten"
            );
        }
        let next = next?;
        for rank in scratch.next[..next.population_len as usize]
            .iter()
            .chain(&scratch.archive[..next.archive_len as usize])
            .chain(next.best.rank().as_ref())
        {
            let payload = rank.scored.row as usize;
            assert_eq!(
                f64::from(self.details[payload].summary.total_energy),
                rank.scored.objective
            );
            assert_eq!(
                self.details[payload].box_violation > 0.0,
                !rank.scored.feasible
            );
            if rank.generation as u64 == generation {
                let replay_row = rank.slot - elites;
                assert_eq!(self.trans[payload], trans[replay_row]);
                assert_eq!(self.quat[payload], quat[replay_row]);
                assert_eq!(self.torsions[payload], torsions[replay_row]);
                assert_eq!(self.heavy[payload], heavy[replay_row]);
                assert_eq!(self.details[payload], details[replay_row]);
            }
        }
        self.parents = scratch.next[..next.population_len as usize].to_vec();
        self.archive = scratch.archive[..next.archive_len as usize]
            .iter()
            .copied()
            .map(LgaCandidateRef::from_rank)
            .collect();
        self.receipt = next;
        Ok(next)
    }
}

#[test]
fn seed_and_device_generation_recycle_bounded_payloads_with_exact_provenance() {
    let mut state = Resident::new();
    let seeds = [
        child(0, 0, 0.0, 1),
        child(1, 1, -8.0, 2),
        child(2, 2, 4.0, 0),
    ];
    let receipt = state.run(0, &seeds).unwrap();
    assert_eq!(receipt.next_candidate_id, 3);
    assert_eq!(
        (
            receipt.population_len,
            receipt.archive_len,
            receipt.scored,
            receipt.feasible
        ),
        (1, 1, 2, 1)
    );
    assert_eq!(receipt.best.candidate_id, 2);
    assert_eq!(receipt.best.feasible, 0);
    assert_eq!(receipt.best.payload, LgaPayloadRef(1));

    let children = [child(1, 0, 2.0, 0), child(2, 1, 1.0, 1)];
    let receipt = state.run(1, &children).unwrap();
    assert_eq!(receipt.population_len, 3);
    assert_eq!(state.parents[1].scored.row, state.parents[0].scored.row);
    assert_eq!(state.parents[1].id, state.parents[0].id);
    assert_eq!(receipt.next_candidate_id, 4);
    assert_eq!(receipt.best.payload, LgaPayloadRef(1));

    // The entire run has many more distinct scored poses than the fixed pool.
    // Different slots become live through the archive, best, and parent paths.
    for generation in 2..1026 {
        let e = -(generation as f64);
        let attempts = [
            child(1, 0, e, 1),
            child(2, 1, e - 1.0, 1),
            child(3, 2, e - 2.0, 2),
        ];
        let outcome = state.run(generation, &attempts).unwrap();
        assert_eq!(
            (outcome.population_len, outcome.admitted, outcome.feasible),
            (4, 3, 2)
        );
        assert_eq!(outcome.best.objective, (-8.0_f64).min(e - 2.0));
        assert_eq!(outcome.best.feasible, 0);
        assert!(outcome.archive_len <= ARCHIVE);
    }
    assert_eq!(state.receipt.next_candidate_id, 4 + 1024 * 3);
}

#[test]
fn malformed_replay_leaves_committed_metadata_and_noop_preserves_payload_owners() {
    let mut state = Resident::new();
    let seeded = state
        .run(0, &[child(0, 0, 2.0, 1), child(1, 1, -1.0, 2)])
        .unwrap();
    let saved_population = state.parents.clone();
    let saved_archive = state.archive.clone();
    assert_eq!(
        state.run(1, &[child(1, 0, 0.0, 1), child(3, 1, -2.0, 1)]),
        Err(FD_LGA_UPDATE_INVALID_ROW),
    );
    assert_eq!(state.parents, saved_population);
    assert_eq!(state.archive, saved_archive);
    assert_eq!(state.receipt, seeded);
    let failed = seeded
        .sticky_failure(FD_LGA_UPDATE_INVALID_ROW)
        .sticky_failure(FD_LGA_UPDATE_UNSETTLED_WORK);
    assert_eq!(
        (failed.ready, failed.status, failed.best),
        (0, FD_LGA_UPDATE_INVALID_ROW, seeded.best)
    );

    let advanced = seeded.advance_without_batch(cohort(1, 0));
    assert_eq!(
        (
            advanced.generation,
            advanced.admitted,
            advanced.scored,
            advanced.feasible
        ),
        (1, 0, 0, 0)
    );
    assert_eq!(
        (advanced.batch_id, advanced.best, advanced.next_candidate_id),
        (seeded.batch_id, seeded.best, seeded.next_candidate_id)
    );
}

#[test]
fn cohort_certificate_matches_each_reference_offer_and_rollback() {
    let policy = LgaArchivePolicy {
        rmsd_cutoff: 1.0,
        energy_window: Some(2.0),
    };
    let empty = LgaCandidate::default();
    let (mut archive, mut scratch) = ([empty; 3], [empty; 4]);
    let (mut baseline, mut temp) = (archive, scratch);
    let mut fast = LgaSearchRecords::new(&mut archive, &mut scratch, 0, None, policy).unwrap();
    let mut reference = LgaSearchRecords::new(&mut baseline, &mut temp, 0, None, policy).unwrap();
    let mut certificate = 0;
    // Equal objectives and exact RMSD/window boundaries, then a new best
    // shrinks the archive. Appends before the next prune lack a certificate.
    let energies = [0., 0., 2., 1., 1., -2., -1., -1., -1.5];
    let positions = [0_f64, 1., 2., 3., 4., 0.5, 8., 9., 10.];
    for (i, objective) in energies.into_iter().enumerate() {
        let candidate = LgaCandidate {
            scored: LgaScoredRow {
                row: i as u32,
                objective,
                feasible: true,
            },
            slot: i,
            generation: 0,
            id: i as u64 + 1,
        };
        let distance = |a: u32, b: u32| {
            (a != 8 && b != 8).then(|| (positions[a as usize] - positions[b as usize]).abs())
        };
        let before = (fast.archive().to_vec(), fast.best(), certificate);
        let (mut calls, mut reference_calls) = (0, 0);
        let got = fast.observe_with_certificate(candidate, &mut certificate, |a, b| {
            calls += 1;
            distance(a, b)
        });
        let expected = reference.observe(candidate, |a, b| {
            reference_calls += 1;
            distance(a, b)
        });
        assert_eq!(got, expected);
        assert_eq!(fast.archive(), reference.archive());
        assert_eq!(fast.best(), reference.best());
        if i == 4 {
            assert_eq!(calls, 0);
            assert_eq!(reference_calls, 3);
        }
        if i == 5 {
            assert_eq!(fast.archive().len(), 1);
        }
        if i == 8 {
            assert_eq!(got, Err(LgaUpdateError::Distance));
            assert_eq!(fast.archive(), before.0);
            assert_eq!(fast.best(), before.1);
            assert_eq!(certificate, before.2);
        }
    }
}
