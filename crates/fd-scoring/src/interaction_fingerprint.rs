//! Deterministic, bounded CPU FP64 receptor–ligand heavy-atom geometric contact
//! fingerprint in one caller-declared receptor Cartesian frame.
//!
//! Coordinates and cutoffs are measured in angstroms. Every input coordinate
//! and cross-side Euclidean separation `(receptor - ligand).norm()` must be
//! finite in FP64. Only geometric proximity (`distance_angstrom <= cutoff_angstrom`)
//! between supplied heavy atoms is reported: this module performs no
//! hydrogen-bond, hydrophobic, charge, aromatic or other chemical-interaction
//! inference, and does not alter any scoring profile or default.

use fd_core::{EvalError, Vec3};
use std::borrow::Cow;

/// Quarter of `f64::MAX`: when every Cartesian component satisfies
/// `|c| <= NON_OVERFLOW_COORD_BOUND`, `2 * sqrt(3) * |c| < f64::MAX`, so no
/// cross-side Euclidean separation `(rec - lig).norm()` can overflow `f64`.
const NON_OVERFLOW_COORD_BOUND: f64 = f64::MAX * 0.25;

/// Checked per-side input, cross-side pair, and output-retention caps enforced
/// without silent truncation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContactBudget {
    /// Maximum heavy-atom sites accepted on either side (`receptor.len()` and
    /// `ligand.len()`), checked before coordinate validation or canonicalization
    /// cloning/sorting even when the opposite side is empty.
    pub max_sites_per_side: usize,
    /// Maximum cross-side heavy-atom pairs (`receptor.len() * ligand.len()`).
    pub max_candidate_pairs: usize,
    /// Maximum retained contacts satisfying `distance_angstrom <= cutoff_angstrom`.
    pub max_retained_contacts: usize,
}

impl ContactBudget {
    pub const fn new(
        max_sites_per_side: usize,
        max_candidate_pairs: usize,
        max_retained_contacts: usize,
    ) -> Self {
        Self {
            max_sites_per_side,
            max_candidate_pairs,
            max_retained_contacts,
        }
    }
}

/// Heavy-atom position in the declared receptor Cartesian frame (angstroms)
/// paired with a caller-supplied stable atom identity (such as a prepared-atom
/// index or serial), unique within its side (`receptor` or `ligand`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeavyAtomSite {
    pub atom_id: usize,
    pub position: Vec3,
}

impl HeavyAtomSite {
    pub const fn new(atom_id: usize, position: Vec3) -> Self {
        Self { atom_id, position }
    }
}

/// Receptor–ligand heavy-atom geometric contact satisfying
/// `distance_angstrom <= cutoff_angstrom`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeavyAtomContact {
    pub receptor_atom_id: usize,
    pub ligand_atom_id: usize,
    pub distance_angstrom: f64,
}

/// Deterministic heavy-atom geometric contact fingerprint in one receptor frame.
///
/// Retained contacts are ordered strictly ascending by
/// `(receptor_atom_id, ligand_atom_id)` with canonical `+0.0` zero distance.
#[derive(Clone, Debug, PartialEq)]
pub struct ContactFingerprint {
    candidate_pairs: usize,
    contacts: Vec<HeavyAtomContact>,
}

impl ContactFingerprint {
    /// Cross-side heavy-atom pairs evaluated (`receptor.len() * ligand.len()`).
    pub const fn candidate_pairs(&self) -> usize {
        self.candidate_pairs
    }

    /// Canonical contacts ordered strictly ascending by
    /// `(receptor_atom_id, ligand_atom_id)`.
    pub fn contacts(&self) -> &[HeavyAtomContact] {
        &self.contacts
    }

    pub fn len(&self) -> usize {
        self.contacts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.contacts.is_empty()
    }
}

/// Compute the deterministic heavy-atom geometric contact fingerprint under an
/// explicit [`ContactBudget`].
///
/// Both `receptor` and `ligand` positions must already lie in the same declared
/// receptor Cartesian frame (angstroms) with finite coordinates and finite FP64
/// cross-side separations. `cutoff_angstrom` must be finite and strictly
/// positive, and is applied as an inclusive bound
/// (`distance_angstrom <= cutoff_angstrom`). Exceeding `budget` fails closed
/// with [`EvalError::InvalidInput`] rather than truncating output.
pub fn contact_fingerprint(
    receptor: &[HeavyAtomSite],
    ligand: &[HeavyAtomSite],
    cutoff_angstrom: f64,
    budget: ContactBudget,
) -> Result<ContactFingerprint, EvalError> {
    let cutoff_angstrom = validate_contact_cutoff(cutoff_angstrom)?;
    checked_per_side_sites(receptor.len(), ligand.len(), budget.max_sites_per_side)?;
    let candidate_pairs =
        checked_candidate_pairs(receptor.len(), ligand.len(), budget.max_candidate_pairs)?;

    let (rec_sorted, rec_extreme) =
        validate_coordinates(receptor, "receptor heavy-atom coordinates")?;
    let (lig_sorted, lig_extreme) = validate_coordinates(ligand, "ligand heavy-atom coordinates")?;

    let receptor = canonicalize_unique_sites(
        receptor,
        rec_sorted,
        "duplicate receptor heavy-atom identity",
    )?;
    let ligand =
        canonicalize_unique_sites(ligand, lig_sorted, "duplicate ligand heavy-atom identity")?;

    if receptor.is_empty() || ligand.is_empty() {
        return Ok(ContactFingerprint {
            candidate_pairs: 0,
            contacts: Vec::new(),
        });
    }

    let has_extreme_coord = rec_extreme || lig_extreme;
    let mut contacts = Vec::new();
    let mut retained_budget_exceeded = false;

    for &rec in receptor.as_ref() {
        for &lig in ligand.as_ref() {
            let distance = (rec.position - lig.position).norm();
            if !distance.is_finite() {
                return Err(EvalError::NonFinite("contact pair distance"));
            }
            if distance <= cutoff_angstrom {
                if contacts.len() == budget.max_retained_contacts {
                    if !has_extreme_coord {
                        return Err(EvalError::InvalidInput("retained contact budget exceeded"));
                    }
                    retained_budget_exceeded = true;
                } else if !retained_budget_exceeded {
                    contacts.push(HeavyAtomContact {
                        receptor_atom_id: rec.atom_id,
                        ligand_atom_id: lig.atom_id,
                        distance_angstrom: distance + 0.0,
                    });
                }
            }
        }
    }

    if retained_budget_exceeded {
        return Err(EvalError::InvalidInput("retained contact budget exceeded"));
    }

    Ok(ContactFingerprint {
        candidate_pairs,
        contacts,
    })
}

fn validate_contact_cutoff(cutoff_angstrom: f64) -> Result<f64, EvalError> {
    if !cutoff_angstrom.is_finite() {
        return Err(EvalError::NonFinite("contact cutoff"));
    }
    if cutoff_angstrom <= 0.0 {
        return Err(EvalError::InvalidInput("contact cutoff must be positive"));
    }
    Ok(cutoff_angstrom + 0.0)
}

fn checked_per_side_sites(
    receptor_len: usize,
    ligand_len: usize,
    max_sites_per_side: usize,
) -> Result<(), EvalError> {
    if receptor_len > max_sites_per_side || ligand_len > max_sites_per_side {
        return Err(EvalError::InvalidInput(
            "contact per-side site budget exceeded",
        ));
    }
    Ok(())
}

fn checked_candidate_pairs(
    receptor_len: usize,
    ligand_len: usize,
    max_candidate_pairs: usize,
) -> Result<usize, EvalError> {
    let pairs = receptor_len
        .checked_mul(ligand_len)
        .ok_or(EvalError::InvalidInput(
            "contact candidate pair budget exceeded",
        ))?;
    if pairs > max_candidate_pairs {
        return Err(EvalError::InvalidInput(
            "contact candidate pair budget exceeded",
        ));
    }
    Ok(pairs)
}

fn validate_coordinates(
    sites: &[HeavyAtomSite],
    nonfinite_label: &'static str,
) -> Result<(bool, bool), EvalError> {
    let mut strictly_sorted = true;
    let mut has_extreme_coord = false;
    for (idx, site) in sites.iter().enumerate() {
        let p = site.position;
        if !p.is_finite() {
            return Err(EvalError::NonFinite(nonfinite_label));
        }
        if p.x.abs() > NON_OVERFLOW_COORD_BOUND
            || p.y.abs() > NON_OVERFLOW_COORD_BOUND
            || p.z.abs() > NON_OVERFLOW_COORD_BOUND
        {
            has_extreme_coord = true;
        }
        if idx > 0 && sites[idx - 1].atom_id >= site.atom_id {
            strictly_sorted = false;
        }
    }
    Ok((strictly_sorted, has_extreme_coord))
}

fn canonicalize_unique_sites<'a>(
    sites: &'a [HeavyAtomSite],
    strictly_sorted: bool,
    duplicate_id_message: &'static str,
) -> Result<Cow<'a, [HeavyAtomSite]>, EvalError> {
    if strictly_sorted {
        return Ok(Cow::Borrowed(sites));
    }
    let mut ordered = sites.to_vec();
    ordered.sort_unstable_by_key(|s| s.atom_id);
    if ordered.windows(2).any(|w| w[0].atom_id == w[1].atom_id) {
        return Err(EvalError::InvalidInput(duplicate_id_message));
    }
    Ok(Cow::Owned(ordered))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fd_core::UnitQuaternion;

    fn site(atom_id: usize, x: f64, y: f64, z: f64) -> HeavyAtomSite {
        HeavyAtomSite::new(atom_id, Vec3::new(x, y, z))
    }

    #[test]
    fn inclusive_cutoff_retains_exact_boundary_and_preserves_rigid_frame_geometry() {
        let receptor = [site(10, -0.0, 0.0, -0.0), site(20, 1.0, 2.0, 3.0)];
        let cutoff = 5.0;
        let just_outside = 5.0 * (1.0 + f64::EPSILON);
        let ligand = [
            site(1, 0.0, -0.0, 0.0),         // r == 0.0 (coincident, canonical +0.0)
            site(2, 5.0, 0.0, 0.0),          // r == 5.0 (axis-aligned exact boundary)
            site(3, just_outside, 0.0, 0.0), // r > 5.0 by 1 ULP -> excluded
            site(4, 4.0, 6.0, 3.0),          // r == 5.0 from site 20 (3-4-5 exact boundary)
        ];
        let budget = ContactBudget::new(4, 16, 16);

        let fp = contact_fingerprint(&receptor, &ligand, cutoff, budget).unwrap();
        assert_eq!(fp.candidate_pairs(), 8);
        assert_eq!(fp.len(), 4);
        assert!(!fp.is_empty());
        assert_eq!(
            fp.contacts(),
            &[
                HeavyAtomContact {
                    receptor_atom_id: 10,
                    ligand_atom_id: 1,
                    distance_angstrom: 0.0,
                },
                HeavyAtomContact {
                    receptor_atom_id: 10,
                    ligand_atom_id: 2,
                    distance_angstrom: 5.0,
                },
                HeavyAtomContact {
                    receptor_atom_id: 20,
                    ligand_atom_id: 1,
                    distance_angstrom: (1.0_f64.powi(2) + 2.0_f64.powi(2) + 3.0_f64.powi(2)).sqrt(),
                },
                HeavyAtomContact {
                    receptor_atom_id: 20,
                    ligand_atom_id: 4,
                    distance_angstrom: 5.0,
                },
            ]
        );
        assert_eq!(
            fp.contacts()[0].distance_angstrom.to_bits(),
            0.0_f64.to_bits()
        );

        // Rigid SE(3) motion of the shared receptor frame preserves interior pair membership
        // and distances up to FP64 rounding.
        let rot = UnitQuaternion::from_rotation_vector(Vec3::new(0.4, -0.7, 0.5)).unwrap();
        let shift = Vec3::new(-12.5, 7.25, 3.75);
        let moved_rec: Vec<HeavyAtomSite> = receptor
            .iter()
            .map(|s| HeavyAtomSite::new(s.atom_id, rot.rotate_vec(s.position) + shift))
            .collect();
        let interior_lig = [site(1, 0.0, 0.0, 0.0), site(5, 2.0, 2.5, 3.0)];
        let moved_lig: Vec<HeavyAtomSite> = interior_lig
            .iter()
            .map(|s| HeavyAtomSite::new(s.atom_id, rot.rotate_vec(s.position) + shift))
            .collect();
        let base_interior = contact_fingerprint(&receptor, &interior_lig, 4.0, budget).unwrap();
        let moved_interior = contact_fingerprint(&moved_rec, &moved_lig, 4.0, budget).unwrap();
        assert_eq!(base_interior.len(), moved_interior.len());
        for (a, b) in base_interior
            .contacts()
            .iter()
            .zip(moved_interior.contacts())
        {
            assert_eq!(
                (a.receptor_atom_id, a.ligand_atom_id),
                (b.receptor_atom_id, b.ligand_atom_id)
            );
            assert!((a.distance_angstrom - b.distance_angstrom).abs() < 1e-12);
        }
    }

    #[test]
    fn canonical_pair_order_is_invariant_to_input_permutation() {
        // Non-contiguous caller-supplied IDs, including shared numeric ID `7` across sides.
        let receptor_a = [
            site(42, 0.0, 0.0, 0.0),
            site(7, 2.0, 0.0, 0.0),
            site(105, 0.0, 2.0, 0.0),
        ];
        let ligand_a = [
            site(19, 1.0, 0.5, 0.0),
            site(3, 0.5, 1.0, 0.0),
            site(7, 2.0, 2.0, 0.0),
        ];
        let receptor_b = [receptor_a[2], receptor_a[0], receptor_a[1]];
        let ligand_b = [ligand_a[1], ligand_a[2], ligand_a[0]];
        let budget = ContactBudget::new(4, 16, 16);

        let fp_a = contact_fingerprint(&receptor_a, &ligand_a, 2.25, budget).unwrap();
        let fp_b = contact_fingerprint(&receptor_b, &ligand_b, 2.25, budget).unwrap();
        assert_eq!(fp_a, fp_b);

        let keys: Vec<(usize, usize)> = fp_a
            .contacts()
            .iter()
            .map(|c| (c.receptor_atom_id, c.ligand_atom_id))
            .collect();
        assert_eq!(
            keys,
            vec![
                (7, 3),
                (7, 7),
                (7, 19),
                (42, 3),
                (42, 19),
                (105, 3),
                (105, 7),
                (105, 19),
            ]
        );
        for window in keys.windows(2) {
            assert!(window[0] < window[1]);
        }
    }

    #[test]
    fn rejects_invalid_cutoff_nonfinite_geometry_overflowed_distance_and_duplicate_ids() {
        let rec = [site(0, 0.0, 0.0, 0.0)];
        let lig = [site(0, 1.0, 0.0, 0.0)];
        let budget = ContactBudget::new(4, 16, 16);

        for nonfinite_cutoff in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                contact_fingerprint(&rec, &lig, nonfinite_cutoff, budget),
                Err(EvalError::NonFinite("contact cutoff"))
            );
        }
        for bad_cutoff in [0.0, -0.0, -1e-12, -4.5] {
            assert_eq!(
                contact_fingerprint(&rec, &lig, bad_cutoff, budget),
                Err(EvalError::InvalidInput("contact cutoff must be positive"))
            );
        }

        for bad_coord in [
            Vec3::new(f64::NAN, 0.0, 0.0),
            Vec3::new(0.0, f64::INFINITY, 0.0),
            Vec3::new(0.0, 0.0, f64::NEG_INFINITY),
        ] {
            assert_eq!(
                contact_fingerprint(&[HeavyAtomSite::new(0, bad_coord)], &lig, 4.0, budget),
                Err(EvalError::NonFinite("receptor heavy-atom coordinates"))
            );
            assert_eq!(
                contact_fingerprint(&rec, &[HeavyAtomSite::new(0, bad_coord)], 4.0, budget),
                Err(EvalError::NonFinite("ligand heavy-atom coordinates"))
            );
            // Empty opposite side still preflights coordinate finiteness.
            assert_eq!(
                contact_fingerprint(&[], &[HeavyAtomSite::new(0, bad_coord)], 4.0, budget),
                Err(EvalError::NonFinite("ligand heavy-atom coordinates"))
            );
        }

        // Finite coordinates whose cross-side separation overflows f64::MAX fail explicitly,
        // even when an earlier canonical pair already exceeded `max_retained_contacts`.
        assert_eq!(
            contact_fingerprint(
                &[site(1, 1e308, 0.0, 0.0)],
                &[site(1, -1e308, 0.0, 0.0)],
                4.0,
                budget,
            ),
            Err(EvalError::NonFinite("contact pair distance"))
        );
        assert_eq!(
            contact_fingerprint(
                &[site(1, 0.0, 0.0, 0.0), site(2, 1.1e308, 1.1e308, 1.1e308)],
                &[site(1, 0.0, 0.0, 0.0)],
                4.0,
                ContactBudget::new(2, 16, 0),
            ),
            Err(EvalError::NonFinite("contact pair distance"))
        );

        // Duplicate per-side atom identities (adjacent, non-adjacent, and with empty opposite side).
        assert_eq!(
            contact_fingerprint(
                &[
                    site(9, 0.0, 0.0, 0.0),
                    site(3, 1.0, 0.0, 0.0),
                    site(9, 2.0, 0.0, 0.0),
                ],
                &lig,
                4.0,
                budget,
            ),
            Err(EvalError::InvalidInput(
                "duplicate receptor heavy-atom identity"
            ))
        );
        assert_eq!(
            contact_fingerprint(
                &rec,
                &[site(2, 0.0, 0.0, 0.0), site(2, 1.0, 0.0, 0.0)],
                4.0,
                budget,
            ),
            Err(EvalError::InvalidInput(
                "duplicate ligand heavy-atom identity"
            ))
        );
        assert_eq!(
            contact_fingerprint(
                &[site(5, 0.0, 0.0, 0.0), site(5, 1.0, 0.0, 0.0)],
                &[],
                4.0,
                budget,
            ),
            Err(EvalError::InvalidInput(
                "duplicate receptor heavy-atom identity"
            ))
        );
    }

    #[test]
    fn distinguishes_empty_results_and_enforces_work_and_output_caps() {
        assert_eq!(
            checked_candidate_pairs(usize::MAX, 2, usize::MAX),
            Err(EvalError::InvalidInput(
                "contact candidate pair budget exceeded"
            ))
        );

        let rec = [
            site(0, 0.0, 0.0, 0.0),
            site(1, 1.0, 0.0, 0.0),
            site(2, 2.0, 0.0, 0.0),
        ];
        let lig = [site(0, 0.5, 0.0, 0.0), site(1, 10.0, 0.0, 0.0)];

        // Empty receptor or ligand within per-side cap returns explicit zero-pair empty fingerprint.
        for (r, l) in [(&[][..], &lig[..]), (&rec[..], &[][..])] {
            let empty_side = contact_fingerprint(r, l, 3.0, ContactBudget::new(3, 0, 0)).unwrap();
            assert!(empty_side.is_empty());
            assert_eq!(empty_side.len(), 0);
            assert_eq!(empty_side.candidate_pairs(), 0);
            assert!(empty_side.contacts().is_empty());
        }
        let both_empty = contact_fingerprint(&[], &[], 3.0, ContactBudget::new(0, 0, 0)).unwrap();
        assert!(both_empty.is_empty());
        assert_eq!(both_empty.candidate_pairs(), 0);

        // Non-empty sides with zero contacts within cutoff retain candidate_pairs == R * L
        // and succeed even under a zero retained-contact cap.
        let no_contacts =
            contact_fingerprint(&rec, &[lig[1]], 3.0, ContactBudget::new(3, 3, 0)).unwrap();
        assert!(no_contacts.is_empty());
        assert_eq!(no_contacts.len(), 0);
        assert_eq!(no_contacts.candidate_pairs(), 3);

        // Candidate pair cap: 3 * 2 == 6 passes at 6 and fails closed at 5.
        assert!(contact_fingerprint(&rec, &lig, 3.0, ContactBudget::new(3, 6, 3)).is_ok());
        assert_eq!(
            contact_fingerprint(&rec, &lig, 3.0, ContactBudget::new(3, 5, 3)),
            Err(EvalError::InvalidInput(
                "contact candidate pair budget exceeded"
            ))
        );

        // Retained contact cap: ligand[0] contacts all 3 receptor atoms within 3.0 A.
        let exact_cap = contact_fingerprint(&rec, &lig, 3.0, ContactBudget::new(3, 6, 3)).unwrap();
        assert_eq!(exact_cap.len(), 3);
        assert_eq!(
            contact_fingerprint(&rec, &lig, 3.0, ContactBudget::new(3, 6, 2)),
            Err(EvalError::InvalidInput("retained contact budget exceeded"))
        );
        assert_eq!(
            contact_fingerprint(&rec, &lig, 3.0, ContactBudget::new(3, 6, 0)),
            Err(EvalError::InvalidInput("retained contact budget exceeded"))
        );
    }

    #[test]
    fn enforces_per_side_site_cap_before_validation_or_cloning_with_empty_opposite_side() {
        let exact_unsorted = [
            site(40, 4.0, 0.0, 0.0),
            site(10, 1.0, 0.0, 0.0),
            site(30, 3.0, 0.0, 0.0),
            site(20, 2.0, 0.0, 0.0),
        ];
        let oversized_unsorted = [
            site(40, 4.0, 0.0, 0.0),
            site(10, 1.0, 0.0, 0.0),
            site(50, 5.0, 0.0, 0.0),
            site(20, 2.0, 0.0, 0.0),
            site(30, 3.0, 0.0, 0.0),
        ];

        // Exact per-side bound (len == 4) with empty opposite side succeeds with zero pairs.
        for (r, l) in [
            (&[][..], &exact_unsorted[..]),
            (&exact_unsorted[..], &[][..]),
        ] {
            let fp = contact_fingerprint(r, l, 3.0, ContactBudget::new(4, 0, 0)).unwrap();
            assert!(fp.is_empty());
            assert_eq!(fp.len(), 0);
            assert_eq!(fp.candidate_pairs(), 0);
            assert!(fp.contacts().is_empty());
        }

        // Within-cap (len == 4) empty-opposite-side calls still enforce coordinate and unique-ID checks.
        let exact_unsorted_dup = [
            site(40, 4.0, 0.0, 0.0),
            site(10, 1.0, 0.0, 0.0),
            site(40, 3.0, 0.0, 0.0),
            site(20, 2.0, 0.0, 0.0),
        ];
        assert_eq!(
            contact_fingerprint(&[], &exact_unsorted_dup, 3.0, ContactBudget::new(4, 0, 0)),
            Err(EvalError::InvalidInput(
                "duplicate ligand heavy-atom identity"
            ))
        );
        assert_eq!(
            contact_fingerprint(&exact_unsorted_dup, &[], 3.0, ContactBudget::new(4, 0, 0)),
            Err(EvalError::InvalidInput(
                "duplicate receptor heavy-atom identity"
            ))
        );
        let exact_unsorted_nan = [
            site(40, 4.0, 0.0, 0.0),
            site(10, 1.0, 0.0, 0.0),
            site(30, f64::NAN, 0.0, 0.0),
            site(20, 2.0, 0.0, 0.0),
        ];
        assert_eq!(
            contact_fingerprint(&[], &exact_unsorted_nan, 3.0, ContactBudget::new(4, 0, 0)),
            Err(EvalError::NonFinite("ligand heavy-atom coordinates"))
        );

        // Oversized (len == 5 > 4) unsorted side with empty opposite side fails closed even when
        // candidate-pair and retained-contact caps are large.
        for budget in [ContactBudget::new(4, 0, 0), ContactBudget::new(4, 64, 64)] {
            assert_eq!(
                contact_fingerprint(&[], &oversized_unsorted, 3.0, budget),
                Err(EvalError::InvalidInput(
                    "contact per-side site budget exceeded"
                ))
            );
            assert_eq!(
                contact_fingerprint(&oversized_unsorted, &[], 3.0, budget),
                Err(EvalError::InvalidInput(
                    "contact per-side site budget exceeded"
                ))
            );
        }

        // Exact zero per-side bound rejects a single site when the opposite side is empty.
        assert_eq!(
            contact_fingerprint(
                &[],
                &[site(1, 0.0, 0.0, 0.0)],
                3.0,
                ContactBudget::new(0, 0, 0)
            ),
            Err(EvalError::InvalidInput(
                "contact per-side site budget exceeded"
            ))
        );
        assert_eq!(
            contact_fingerprint(
                &[site(1, 0.0, 0.0, 0.0)],
                &[],
                3.0,
                ContactBudget::new(0, 0, 0)
            ),
            Err(EvalError::InvalidInput(
                "contact per-side site budget exceeded"
            ))
        );

        // Per-side cap is checked before scanning coordinates or cloning/sorting duplicates,
        // and applies even when R * L fits inside `max_candidate_pairs`.
        let oversized_unsorted_invalid = [
            site(40, f64::NAN, 0.0, 0.0),
            site(10, 1.0, 0.0, 0.0),
            site(40, f64::INFINITY, 0.0, 0.0),
            site(20, 2.0, 0.0, 0.0),
            site(30, 3.0, 0.0, 0.0),
        ];
        assert_eq!(
            contact_fingerprint(
                &[],
                &oversized_unsorted_invalid,
                3.0,
                ContactBudget::new(4, 64, 64),
            ),
            Err(EvalError::InvalidInput(
                "contact per-side site budget exceeded"
            ))
        );
        assert_eq!(
            contact_fingerprint(
                &oversized_unsorted_invalid,
                &[site(1, 0.0, 0.0, 0.0)],
                3.0,
                ContactBudget::new(4, 64, 64),
            ),
            Err(EvalError::InvalidInput(
                "contact per-side site budget exceeded"
            ))
        );
    }
}
