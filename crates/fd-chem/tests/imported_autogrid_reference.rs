//! Optional upstream fixture. The expected intermolecular energies are from
//! classic AutoDock 4.2.6 epdb with the same pose and map bytes (see docs).
#[path = "support/imported_autogrid.rs"]
mod fixture;
#[test]
#[ignore = "set FD_AD4_1IEP_SOLUTION to the pinned Vina basic_docking/solution directory"]
fn imported_1iep_matches_autodock426_epdb() {
    let (ligand, maps) = fixture::load();
    for (offset, expected) in fixture::epdb_references() {
        let actual: f64 = ligand
            .atoms
            .iter()
            .map(|atom| {
                maps.evaluate(
                    atom.raw_ad_type.parse().unwrap(),
                    atom.partial_charge,
                    atom.position_angstrom + offset,
                )
                .unwrap()
                .energy
            })
            .sum();
        eprintln!("offset={offset:?} FerrumDock={actual:.8} AutoDock4={expected:.4}");
        // epdb prints four decimal places. The independent implementation's
        // map storage and floating-point summation also affect rounding.
        assert!((actual - expected).abs() < 1e-4, "{actual} vs {expected}");
    }
}
