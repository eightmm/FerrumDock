use fd_core::{UnitQuaternion, Vec3};
use fd_optim::alignment::*;
fn v(x: f64, y: f64, z: f64) -> Vec3 {
    Vec3::new(x, y, z)
}

fn reference() -> Vec<Vec3> {
    let (dx, dy) = (
        1.53 * 34f64.to_radians().cos(),
        1.53 * 34f64.to_radians().sin(),
    );
    let mut atoms: Vec<Vec3> = (0..6)
        .map(|i| v(i as f64 * dx, if i % 2 == 1 { dy } else { 0.0 }, 0.0))
        .collect();
    atoms.push(v(2.0 * dx, -0.55, 1.35)); // S on C2
    let b = v(34f64.to_radians().cos(), -34f64.to_radians().sin(), 0.0);
    let r0 = atoms[5] + b * 1.5;
    let radius = 1.5 / (2.0 * 36f64.to_radians().sin());
    let center = r0 + b * radius;
    let (e1, e2) = (-b, v(0.0, 0.0, 1.0));
    for k in 0..5 {
        let t = 2.0 * std::f64::consts::PI * k as f64 / 5.0;
        atoms.push(center + (e1 * t.cos() + e2 * t.sin()) * radius);
    }
    atoms
}

fn rotate(points: &[Vec3], axis: Vec3, angle: f64) -> Vec<Vec3> {
    let q = UnitQuaternion::from_rotation_vector(axis * angle).unwrap();
    points.iter().map(|p| q.rotate_vec(*p)).collect()
}

fn det(r: &[[f64; 3]; 3]) -> f64 {
    r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
}

#[test]
fn kabsch_removes_proper_rotation_and_translation_only() {
    let a = reference();
    let moved: Vec<Vec3> = rotate(&a, v(0.3, -0.5, 0.8), 2.1)
        .iter()
        .map(|p| *p + v(4.0, -7.0, 1.0))
        .collect();
    let alignment = kabsch_align(&a, &moved).unwrap();
    assert!(alignment.rmsd < 1e-10, "{}", alignment.rmsd);
    assert!(
        (det(&alignment.rotation) - 1.0).abs() < 1e-12,
        "proper rotation"
    );
    for i in 0..3 {
        for j in 0..3 {
            let dot: f64 = (0..3)
                .map(|k| alignment.rotation[k][i] * alignment.rotation[k][j])
                .sum();
            assert!(
                (dot - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12,
                "orthonormal"
            );
        }
    }
    // A mirror image of a chiral molecule is NOT superposed onto it.
    let mirrored: Vec<Vec3> = a.iter().map(|p| v(p.x, p.y, -p.z)).collect();
    let chiral = kabsch_align(&a, &mirrored).unwrap();
    assert!(
        chiral.rmsd > 0.2,
        "reflection must not be removed: {}",
        chiral.rmsd
    );
    assert!(
        (det(&chiral.rotation) - 1.0).abs() < 1e-12,
        "still a proper rotation"
    );
    // Flat sets: their mirror image is a rotation, so the RMSD is zero.
    let flat_set: Vec<Vec3> = a[..6].to_vec();
    let flat_mirror: Vec<Vec3> = flat_set.iter().map(|p| v(p.x, -p.y, p.z)).collect();
    assert!(aligned_rmsd(&flat_set, &flat_mirror).unwrap() < 1e-10);
    // Identical input and a known displacement.
    assert!(aligned_rmsd(&a, &a).unwrap() < 1e-12);
    let line = [v(0.0, 0.0, 0.0), v(2.0, 0.0, 0.0)];
    let shifted = [v(0.0, 1.0, 0.0), v(2.0, 1.0, 0.0)];
    assert!(
        aligned_rmsd(&line, &shifted).unwrap() < 1e-12,
        "translation is removed"
    );
    let stretched = [v(0.0, 0.0, 0.0), v(3.0, 0.0, 0.0)];
    assert!((aligned_rmsd(&line, &stretched).unwrap() - 0.5).abs() < 1e-12);
}

#[test]
fn symmetry_takes_the_best_automorphism_and_validates_permutations() {
    // A symmetric three-atom set: swapping atoms 1 and 2 is an automorphism.
    let a = [v(0.0, 0.0, 0.0), v(1.0, 0.0, 0.0), v(-1.0, 0.0, 0.0)];
    let b = [v(0.0, 0.0, 0.0), v(-1.0, 0.0, 0.0), v(1.0, 0.0, 0.0)];
    let c = [v(0.0, 0.0, 0.0), v(1.0, 0.0, 0.0), v(-1.0, 0.1, 0.0)];
    let identity = vec![vec![0, 1, 2]];
    let swap = vec![vec![0, 1, 2], vec![0, 2, 1]];
    assert!(symmetry_aligned_rmsd(&a, &a, &identity).unwrap() < 1e-12);
    assert!(symmetry_aligned_rmsd(&a, &b, &swap).unwrap() < 1e-12);
    // Without the swap the end atoms exchange, and a rotation by pi does it too:
    // use a bent set so only the permutation can map it.
    let bent_a = [v(0.0, 0.0, 0.0), v(1.0, 0.5, 0.0), v(-1.0, 0.5, 0.0)];
    let bent_b = [v(0.0, 0.0, 0.0), v(-1.0, 0.5, 0.0), v(1.0, 0.5, 0.0)];
    assert!(
        aligned_rmsd(&bent_a, &bent_b).unwrap() < 1e-10,
        "a mirror in the plane is a rotation"
    );
    assert!(symmetry_aligned_rmsd(&a, &c, &swap).unwrap() > 0.0);
    assert!(symmetry_aligned_rmsd(&a, &b, &[]).is_err());
    assert!(
        symmetry_aligned_rmsd(&a, &b, &[vec![0, 1, 1]]).is_err(),
        "not a bijection"
    );
    assert!(
        symmetry_aligned_rmsd(&a, &b, &[vec![0, 1]]).is_err(),
        "wrong length"
    );
    assert!(aligned_rmsd(&a, &b[..2]).is_err());
    assert!(aligned_rmsd(&[], &[]).is_err());
    let mut nan = a;
    nan[1].x = f64::NAN;
    assert!(aligned_rmsd(&a, &nan).is_err());
}
