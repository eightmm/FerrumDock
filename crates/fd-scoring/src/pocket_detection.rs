//! Deterministic receptor-only detection of fully enclosed empty cavities.
//!
//! Probe-expanded atom spheres are stamped on a bounded voxel grid; free voxels
//! (probe-center positions) reachable from the grid border are exterior, and the
//! remaining 6-connected free components are enclosed cavity proposals. Each
//! proposal is reported as an existing [`SearchBox`] for later routing into the
//! existing explicit-pocket allocation.
//!
//! Limits: only *closed* cavities are found (no open-surface clefts), the
//! voxel grid is anchored to the input atoms so results are translation
//! covariant but only approximately rotation invariant, and `volume` is the
//! voxel-center sample count times voxel volume, an approximation of the
//! continuous probe-center volume that can over- or underestimate it (and is
//! not the ligand-accessible volume). Proposals are not ranked by druggability.
//!
//! Bounds: the grid is capped by `max_voxels`, and the total per-atom stamp
//! visits (bounding-box cells examined, which `max_voxels` alone does not
//! bound) by `max_stamp_visits`; both fail with distinct errors before work is
//! done. Coordinates are limited to `MAX_ABS_COORD` and spacing to
//! `[MIN_GRID_SPACING, MAX_GRID_SPACING]` so voxel positions and volumes stay
//! representable in `f64`; sphere/voxel tests use finite `f64` arithmetic, so
//! cells whose centers lie within rounding of a sphere surface are not
//! guaranteed to classify identically across translations.

use crate::SearchBox;
use fd_core::Vec3;

pub const MIN_GRID_SPACING: f64 = 0.25;
pub const MAX_PROBE_RADIUS: f64 = 3.0;
pub const MAX_ATOM_RADIUS: f64 = 4.0;
pub const MAX_GRID_SPACING: f64 = 10.0;
pub const MAX_ABS_COORD: f64 = 1.0e6;
pub const MAX_STAMP_VISITS_LIMIT: usize = 1_000_000_000;
pub const MAX_VOXELS_LIMIT: usize = 16_000_000;
pub const MAX_CANDIDATES_LIMIT: usize = 64;
pub const MAX_FRAME_ID_BYTES: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReceptorAtom {
    /// Angstroms, in the caller's receptor frame.
    pub center: Vec3,
    /// Van der Waals radius in angstroms.
    pub radius: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PocketDetectionConfig {
    pub grid_spacing: f64,
    pub probe_radius: f64,
    /// Minimum probe-center volume in cubic angstroms to report a cavity.
    pub min_volume: f64,
    pub max_candidates: usize,
    pub max_voxels: usize,
    /// Ceiling on total per-atom stamp cell visits.
    pub max_stamp_visits: usize,
}

impl Default for PocketDetectionConfig {
    fn default() -> Self {
        Self {
            grid_spacing: 1.0,
            probe_radius: 1.4,
            min_volume: 8.0,
            max_candidates: 8,
            max_voxels: 4_000_000,
            max_stamp_visits: 200_000_000,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PocketCandidate {
    /// `"cavity-{ordinal:03}"` (fd-pockets-v1 compatible); ordinal follows
    /// candidate order. The receptor frame is carried by the outcome.
    pub id: String,
    /// Axis-aligned bounds of the cavity voxels (default penalty stiffness).
    pub search_box: SearchBox,
    pub volume: f64,
    pub voxel_count: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmptyReason {
    NoEnclosedFreeSpace,
    AllBelowMinVolume,
}

#[derive(Clone, Debug, PartialEq)]
pub enum PocketDetectionOutcome {
    /// Ordered by volume descending, ties by lowest voxel scan index.
    Candidates {
        frame_id: String,
        candidates: Vec<PocketCandidate>,
        /// Qualifying cavities dropped by `max_candidates`.
        truncated: usize,
    },
    Empty {
        frame_id: String,
        reason: EmptyReason,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PocketDetectionError {
    InvalidFrameId,
    NoAtoms,
    InvalidAtom { index: usize },
    InvalidConfig(&'static str),
    GridTooLarge,
    StampBudgetExceeded,
}

impl std::fmt::Display for PocketDetectionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidFrameId => f.write_str("frame id must be 1..=128 printable ASCII bytes"),
            Self::NoAtoms => f.write_str("receptor has no atoms"),
            Self::InvalidAtom { index } => {
                write!(
                    f,
                    "receptor atom {index} has non-finite coordinates or invalid radius"
                )
            }
            Self::InvalidConfig(m) => write!(f, "invalid pocket detection config: {m}"),
            Self::GridTooLarge => {
                f.write_str("voxel grid exceeds max_voxels or is unrepresentable")
            }
            Self::StampBudgetExceeded => f.write_str("atom stamping exceeds max_stamp_visits"),
        }
    }
}

impl std::error::Error for PocketDetectionError {}

fn validate(
    frame_id: &str,
    atoms: &[ReceptorAtom],
    c: &PocketDetectionConfig,
) -> Result<(), PocketDetectionError> {
    if frame_id.is_empty()
        || frame_id.len() > MAX_FRAME_ID_BYTES
        || !frame_id.bytes().all(|b| (0x21..=0x7e).contains(&b))
    {
        return Err(PocketDetectionError::InvalidFrameId);
    }
    let cfg = |m| Err(PocketDetectionError::InvalidConfig(m));
    if !(c.grid_spacing.is_finite()
        && (MIN_GRID_SPACING..=MAX_GRID_SPACING).contains(&c.grid_spacing))
    {
        return cfg("grid_spacing must be in [0.25, 10]");
    }
    if !(c.probe_radius.is_finite() && c.probe_radius > 0.0 && c.probe_radius <= MAX_PROBE_RADIUS) {
        return cfg("probe_radius must be in (0, 3]");
    }
    if !(c.min_volume.is_finite() && c.min_volume >= 0.0) {
        return cfg("min_volume must be finite and non-negative");
    }
    if c.max_candidates == 0 || c.max_candidates > MAX_CANDIDATES_LIMIT {
        return cfg("max_candidates must be in 1..=64");
    }
    if c.max_voxels == 0 || c.max_voxels > MAX_VOXELS_LIMIT {
        return cfg("max_voxels must be in 1..=16000000");
    }
    if c.max_stamp_visits == 0 || c.max_stamp_visits > MAX_STAMP_VISITS_LIMIT {
        return cfg("max_stamp_visits must be in 1..=1000000000");
    }
    if atoms.is_empty() {
        return Err(PocketDetectionError::NoAtoms);
    }
    for (index, a) in atoms.iter().enumerate() {
        let in_range = [a.center.x, a.center.y, a.center.z]
            .iter()
            .all(|v| v.is_finite() && v.abs() <= MAX_ABS_COORD);
        let radius_ok = a.radius.is_finite() && a.radius > 0.0 && a.radius <= MAX_ATOM_RADIUS;
        if !in_range || !radius_ok {
            return Err(PocketDetectionError::InvalidAtom { index });
        }
    }
    Ok(())
}

/// Detect enclosed empty cavities in `atoms`, expressed in the input frame
/// identified by `frame_id`.
pub fn detect_enclosed_cavities(
    frame_id: &str,
    atoms: &[ReceptorAtom],
    config: &PocketDetectionConfig,
) -> Result<PocketDetectionOutcome, PocketDetectionError> {
    validate(frame_id, atoms, config)?;
    let h = config.grid_spacing;
    let probe = config.probe_radius;

    // Border voxels lie at least one spacing outside every expanded sphere.
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for a in atoms {
        let e = a.radius + probe;
        for (k, v) in [a.center.x, a.center.y, a.center.z].into_iter().enumerate() {
            lo[k] = lo[k].min(v - e);
            hi[k] = hi[k].max(v + e);
        }
    }
    let mut dims = [0usize; 3];
    let mut total = 1usize;
    for k in 0..3 {
        lo[k] -= h;
        hi[k] += h;
        let n = ((hi[k] - lo[k]) / h).ceil() + 1.0;
        if !(hi[k] - lo[k]).is_finite() || !n.is_finite() || n > config.max_voxels as f64 {
            return Err(PocketDetectionError::GridTooLarge);
        }
        dims[k] = n as usize;
        total = total
            .checked_mul(dims[k])
            .filter(|t| *t <= config.max_voxels)
            .ok_or(PocketDetectionError::GridTooLarge)?;
    }
    let (nx, ny) = (dims[0], dims[1]);
    let idx = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;

    // 0 free, 1 blocked, 2 visited.
    let range_of = |a: &ReceptorAtom| {
        let r = a.radius + probe;
        let c = [a.center.x, a.center.y, a.center.z];
        let mut range = [(0usize, 0usize); 3];
        for k in 0..3 {
            let s = (((c[k] - r - lo[k]) / h) - 0.5).floor().max(0.0) as usize;
            let e = ((((c[k] + r - lo[k]) / h) - 0.5).ceil().max(0.0) as usize).min(dims[k] - 1);
            range[k] = (s.min(dims[k] - 1), e);
        }
        range
    };
    let mut visits = 0usize;
    for a in atoms {
        let range = range_of(a);
        let cells = range.iter().try_fold(1usize, |acc, (s, e)| {
            acc.checked_mul(e.saturating_sub(*s) + 1)
        });
        visits = cells
            .and_then(|c| visits.checked_add(c))
            .filter(|v| *v <= config.max_stamp_visits)
            .ok_or(PocketDetectionError::StampBudgetExceeded)?;
    }

    let mut state = vec![0u8; total];
    for a in atoms {
        let r = a.radius + probe;
        let c = [a.center.x, a.center.y, a.center.z];
        let range = range_of(a);
        for k in range[2].0..=range[2].1 {
            let dz = lo[2] + (k as f64 + 0.5) * h - c[2];
            for j in range[1].0..=range[1].1 {
                let dy = lo[1] + (j as f64 + 0.5) * h - c[1];
                for i in range[0].0..=range[0].1 {
                    let dx = lo[0] + (i as f64 + 0.5) * h - c[0];
                    if dx * dx + dy * dy + dz * dz < r * r {
                        state[idx(i, j, k)] = 1;
                    }
                }
            }
        }
    }

    let mut stack: Vec<usize> = Vec::new();
    let mut flood = |state: &mut Vec<u8>, start: usize| -> (usize, [usize; 3], [usize; 3]) {
        let (mut count, mut mn, mut mx) = (0usize, [usize::MAX; 3], [0usize; 3]);
        if state[start] != 0 {
            return (0, mn, mx);
        }
        state[start] = 2;
        stack.push(start);
        while let Some(p) = stack.pop() {
            let (i, j, k) = (p % nx, (p / nx) % ny, p / (nx * ny));
            count += 1;
            for (a, v) in [i, j, k].into_iter().enumerate() {
                mn[a] = mn[a].min(v);
                mx[a] = mx[a].max(v);
            }
            let mut push = |q: usize| {
                if state[q] == 0 {
                    state[q] = 2;
                    stack.push(q);
                }
            };
            if i > 0 {
                push(p - 1);
            }
            if i + 1 < nx {
                push(p + 1);
            }
            if j > 0 {
                push(p - nx);
            }
            if j + 1 < ny {
                push(p + nx);
            }
            if k > 0 {
                push(p - nx * ny);
            }
            if p + nx * ny < total {
                push(p + nx * ny);
            }
        }
        (count, mn, mx)
    };

    // Every free border cell is exterior; occupied cells are never visited.
    for p in 0..total {
        let (i, j, k) = (p % nx, (p / nx) % ny, p / (nx * ny));
        if i == 0 || j == 0 || k == 0 || i + 1 == nx || j + 1 == ny || k + 1 == dims[2] {
            flood(&mut state, p);
        }
    }

    let voxel_volume = h * h * h;
    let mut found: Vec<(usize, usize, [usize; 3], [usize; 3])> = Vec::new();
    let mut qualifying = 0usize;
    let mut any_enclosed = false;
    for p in 0..total {
        if state[p] != 0 {
            continue;
        }
        let (count, mn, mx) = flood(&mut state, p);
        any_enclosed = true;
        if count as f64 * voxel_volume >= config.min_volume {
            qualifying += 1;
            // Keep only the top `max_candidates` (volume desc, scan index asc).
            let pos = found.partition_point(|f| f.0 >= count);
            if pos < config.max_candidates {
                found.insert(pos, (count, p, mn, mx));
                found.truncate(config.max_candidates);
            }
        }
    }
    let frame_id = frame_id.to_owned();
    if found.is_empty() {
        return Ok(PocketDetectionOutcome::Empty {
            frame_id,
            reason: if any_enclosed {
                EmptyReason::AllBelowMinVolume
            } else {
                EmptyReason::NoEnclosedFreeSpace
            },
        });
    }
    let truncated = qualifying - found.len();

    let mut candidates = Vec::with_capacity(found.len());
    for (n, (count, _, mn, mx)) in found.into_iter().enumerate() {
        let corner = |m: [usize; 3], off: f64| {
            Vec3::new(
                lo[0] + (m[0] as f64 + off) * h,
                lo[1] + (m[1] as f64 + off) * h,
                lo[2] + (m[2] as f64 + off) * h,
            )
        };
        let (bmin, bmax) = (corner(mn, 0.0), corner(mx, 1.0));
        let search_box = SearchBox::new((bmin + bmax) * 0.5, bmax - bmin)
            .map_err(|_| PocketDetectionError::GridTooLarge)?;
        candidates.push(PocketCandidate {
            id: format!("cavity-{n:03}"),
            search_box,
            volume: count as f64 * voxel_volume,
            voxel_count: count,
        });
    }
    Ok(PocketDetectionOutcome::Candidates {
        frame_id,
        candidates,
        truncated,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Atoms on a lattice with the given offset forming a hollow cube shell.
    fn shell(side: i32, spacing: f64, offset: Vec3) -> Vec<ReceptorAtom> {
        let mut v = Vec::new();
        for x in 0..=side {
            for y in 0..=side {
                for z in 0..=side {
                    let edge = |a: i32| a == 0 || a == side;
                    if edge(x) || edge(y) || edge(z) {
                        v.push(ReceptorAtom {
                            center: Vec3::new(
                                offset.x + x as f64 * spacing,
                                offset.y + y as f64 * spacing,
                                offset.z + z as f64 * spacing,
                            ),
                            radius: 1.7,
                        });
                    }
                }
            }
        }
        v
    }

    fn cfg() -> PocketDetectionConfig {
        PocketDetectionConfig {
            grid_spacing: 0.5,
            probe_radius: 1.0,
            min_volume: 1.0,
            ..Default::default()
        }
    }

    fn cands(o: PocketDetectionOutcome) -> Vec<PocketCandidate> {
        match o {
            PocketDetectionOutcome::Candidates { candidates, .. } => candidates,
            other => panic!("expected candidates, got {other:?}"),
        }
    }

    #[test]
    fn closed_shell_has_one_cavity_inside_shell() {
        let atoms = shell(4, 2.0, Vec3::ZERO);
        let c = cands(detect_enclosed_cavities("rec", &atoms, &cfg()).unwrap());
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].id, "cavity-000");
        assert!(c[0].volume > 1.0);
        let b = c[0].search_box;
        assert!((b.center.x - 4.0).abs() < 0.6);
        assert!(b.size.x < 8.0 && b.size.x > 0.0);
    }

    #[test]
    fn open_or_solid_input_is_empty() {
        let single = [ReceptorAtom {
            center: Vec3::ZERO,
            radius: 1.7,
        }];
        assert_eq!(
            detect_enclosed_cavities("rec", &single, &cfg()).unwrap(),
            PocketDetectionOutcome::Empty {
                frame_id: "rec".into(),
                reason: EmptyReason::NoEnclosedFreeSpace
            }
        );
        // One face removed: the cavity is open to the exterior.
        let mut open = shell(4, 2.0, Vec3::ZERO);
        open.retain(|a| {
            !(a.center.z == 8.0
                && a.center.x > 0.0
                && a.center.x < 8.0
                && a.center.y > 0.0
                && a.center.y < 8.0)
        });
        let r = detect_enclosed_cavities("rec", &open, &cfg()).unwrap();
        assert!(matches!(r, PocketDetectionOutcome::Empty { .. }), "{r:?}");
    }

    #[test]
    fn min_volume_filters_and_reports_reason() {
        let mut c = cfg();
        c.min_volume = 1.0e6;
        let r = detect_enclosed_cavities("rec", &shell(4, 2.0, Vec3::ZERO), &c).unwrap();
        assert!(matches!(
            r,
            PocketDetectionOutcome::Empty {
                reason: EmptyReason::AllBelowMinVolume,
                ..
            }
        ));
    }

    #[test]
    fn translation_preserves_shape_and_shifts_bounds() {
        let t = Vec3::new(12.0, -7.5, 30.0);
        let a = cands(detect_enclosed_cavities("rec", &shell(4, 2.0, Vec3::ZERO), &cfg()).unwrap());
        let b = cands(detect_enclosed_cavities("rec", &shell(4, 2.0, t), &cfg()).unwrap());
        assert_eq!(
            (a[0].voxel_count, a[0].volume),
            (b[0].voxel_count, b[0].volume)
        );
        assert!((b[0].search_box.center.x - a[0].search_box.center.x - t.x).abs() < 1e-9);
        assert!((b[0].search_box.center.y - a[0].search_box.center.y - t.y).abs() < 1e-9);
        assert!((b[0].search_box.size.z - a[0].search_box.size.z).abs() < 1e-9);
    }

    #[test]
    fn ties_are_ordered_by_scan_index_and_repeatable() {
        let mut atoms = shell(4, 2.0, Vec3::ZERO);
        atoms.extend(shell(4, 2.0, Vec3::new(30.0, 0.0, 0.0)));
        let a = cands(detect_enclosed_cavities("rec", &atoms, &cfg()).unwrap());
        let b = cands(detect_enclosed_cavities("rec", &atoms, &cfg()).unwrap());
        assert_eq!(a, b);
        assert_eq!(a.len(), 2);
        assert_eq!(a[0].voxel_count, a[1].voxel_count);
        assert!(a[0].search_box.center.x < a[1].search_box.center.x);
        assert_eq!(a[1].id, "cavity-001");
        let mut capped = cfg();
        capped.max_candidates = 1;
        match detect_enclosed_cavities("rec", &atoms, &capped).unwrap() {
            PocketDetectionOutcome::Candidates {
                candidates,
                truncated,
                ..
            } => {
                assert_eq!((candidates.len(), truncated), (1, 1));
                assert_eq!(candidates[0], a[0]);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn invalid_inputs_and_budgets_are_rejected() {
        let ok = shell(2, 2.0, Vec3::ZERO);
        let e = |id: &str, atoms: &[ReceptorAtom], c: &PocketDetectionConfig| {
            detect_enclosed_cavities(id, atoms, c).unwrap_err()
        };
        assert_eq!(e("", &ok, &cfg()), PocketDetectionError::InvalidFrameId);
        assert_eq!(e("a b", &ok, &cfg()), PocketDetectionError::InvalidFrameId);
        assert_eq!(e("r", &[], &cfg()), PocketDetectionError::NoAtoms);
        for bad in [
            ReceptorAtom {
                center: Vec3::new(f64::NAN, 0.0, 0.0),
                radius: 1.7,
            },
            ReceptorAtom {
                center: Vec3::ZERO,
                radius: 0.0,
            },
            ReceptorAtom {
                center: Vec3::ZERO,
                radius: f64::INFINITY,
            },
            ReceptorAtom {
                center: Vec3::ZERO,
                radius: 99.0,
            },
        ] {
            assert_eq!(
                e("r", &[bad], &cfg()),
                PocketDetectionError::InvalidAtom { index: 0 }
            );
        }
        let mutators: [fn(&mut PocketDetectionConfig); 12] = [
            |c| c.grid_spacing = 0.01,
            |c| c.grid_spacing = f64::NAN,
            |c| c.probe_radius = 0.0,
            |c| c.probe_radius = 50.0,
            |c| c.min_volume = -1.0,
            |c| c.max_candidates = 0,
            |c| c.max_candidates = 1000,
            |c| c.max_voxels = 0,
            |c| c.max_voxels = usize::MAX,
            |c| c.grid_spacing = 1.0e200,
            |c| c.max_stamp_visits = 0,
            |c| c.max_stamp_visits = usize::MAX,
        ];
        for f in mutators {
            let mut c = cfg();
            f(&mut c);
            assert!(matches!(
                e("r", &ok, &c),
                PocketDetectionError::InvalidConfig(_)
            ));
        }
    }

    #[test]
    fn extreme_coordinates_are_rejected_as_invalid_atoms() {
        let a = [ReceptorAtom {
            center: Vec3::new(1.0e300, 0.0, 0.0),
            radius: 1.7,
        }];
        assert_eq!(
            detect_enclosed_cavities("r", &a, &cfg()).unwrap_err(),
            PocketDetectionError::InvalidAtom { index: 0 }
        );
    }

    #[test]
    fn stamp_budget_is_enforced_distinctly() {
        let atoms = shell(4, 2.0, Vec3::ZERO);
        let mut c = cfg();
        c.max_stamp_visits = 10;
        assert_eq!(
            detect_enclosed_cavities("r", &atoms, &c).unwrap_err(),
            PocketDetectionError::StampBudgetExceeded
        );
        // Many coincident atoms fit max_voxels but repeat stamps.
        let many = vec![atoms[0]; 5000];
        c.max_stamp_visits = 50_000;
        assert_eq!(
            detect_enclosed_cavities("r", &many, &c).unwrap_err(),
            PocketDetectionError::StampBudgetExceeded
        );
    }

    #[test]
    fn truncation_keeps_largest_in_stable_order() {
        let mut atoms = shell(4, 2.0, Vec3::ZERO);
        atoms.extend(shell(6, 2.0, Vec3::new(30.0, 0.0, 0.0)));
        atoms.extend(shell(4, 2.0, Vec3::new(70.0, 0.0, 0.0)));
        let full = cands(detect_enclosed_cavities("r", &atoms, &cfg()).unwrap());
        assert_eq!(full.len(), 3);
        assert!(full[0].voxel_count > full[1].voxel_count);
        assert_eq!(full[1].voxel_count, full[2].voxel_count);
        assert!(full[1].search_box.center.x < full[2].search_box.center.x);
        let mut c = cfg();
        c.max_candidates = 2;
        match detect_enclosed_cavities("r", &atoms, &c).unwrap() {
            PocketDetectionOutcome::Candidates {
                candidates,
                truncated,
                ..
            } => {
                assert_eq!(truncated, 1);
                assert_eq!(candidates, full[..2].to_vec());
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn ids_fit_pocket_validator_and_frame_is_in_outcome() {
        let frame = "r".repeat(MAX_FRAME_ID_BYTES);
        match detect_enclosed_cavities(&frame, &shell(4, 2.0, Vec3::ZERO), &cfg()).unwrap() {
            PocketDetectionOutcome::Candidates {
                frame_id,
                candidates,
                ..
            } => {
                assert_eq!(frame_id, frame);
                assert!(candidates
                    .iter()
                    .all(|c| c.id.len() <= 64 && c.id.is_ascii()));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn oversized_extent_fails_before_allocation() {
        let far = [
            ReceptorAtom {
                center: Vec3::ZERO,
                radius: 1.7,
            },
            ReceptorAtom {
                center: Vec3::new(1.0e5, 0.0, 0.0),
                radius: 1.7,
            },
        ];
        assert_eq!(
            detect_enclosed_cavities("r", &far, &cfg()).unwrap_err(),
            PocketDetectionError::GridTooLarge
        );
        let mut tiny = cfg();
        tiny.max_voxels = 100;
        assert_eq!(
            detect_enclosed_cavities("r", &shell(4, 2.0, Vec3::ZERO), &tiny).unwrap_err(),
            PocketDetectionError::GridTooLarge
        );
    }
}
