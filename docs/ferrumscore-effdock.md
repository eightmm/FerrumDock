# FerrumScore — first EFF-Dock-derived physical reference

This implementation increment follows [WS09 #28](https://github.com/eightmm/FerrumDock/pull/28).
The default Vina/Vinardo and AD4 paths are unchanged. FerrumScore is an
experimental pose objective, not a calibrated binding-affinity predictor.

## Pinned source

Independently implement formulas and scientific constants from EFF-Dock
[bc77b3c1](https://github.com/eightmm/EFF-Dock/tree/bc77b3c126b1d383263bf5e5037ab99e0a3dbf87):
[EFF-FF 2.2.0 parameter data](https://github.com/eightmm/EFF-Dock/blob/bc77b3c126b1d383263bf5e5037ab99e0a3dbf87/src/effdock/guidance/parameters/effff_v2.json),
[physical formulas](https://github.com/eightmm/EFF-Dock/blob/bc77b3c126b1d383263bf5e5037ab99e0a3dbf87/src/effdock/guidance/physical.py),
[interaction 1.6.0 parameter data](https://github.com/eightmm/EFF-Dock/blob/bc77b3c126b1d383263bf5e5037ab99e0a3dbf87/src/effdock/guidance/parameters/interaction_v1.json).
EFF-Dock is Apache-2.0; this is an independent Rust implementation of the
published formulas/constants, not a copy of the Python implementation.
UFF reference: Rappe et al., JACS 1992, DOI 10.1021/ja00051a040.
Radius provenance: Bondi/Mantina/RDKit as frozen by EFF-FF.
FerrumDock's own license decision remains separate (D-015).

## S0: CPU direct score-complex route

- Heavy-atom soft-core UFF-style LJ: rho=sqrt(r^2+0.75^2);
  x_ij=sqrt(x_i*x_j), D_ij=sqrt(D_i*D_j), q=(x_ij/rho)^6.
  E_rep=D_ij*q^2, E_att=-2*D_ij*q, times the existing quintic
  switching function over 6–8 A. All terms have analytic Cartesian gradients.
- Intermolecular steric barrier: s=0.8*(R_i+R_j); p=0.1*softplus((s-r)/0.1).
  E=10*p^2*S(r;s,s+0.5). No barrier is added to intraligand pairs.
- Intraligand pair membership comes from authoritative prepared graph and
  torsion topology: exclude 1-2/1-3 and fixed-distance pairs; variable 1-4
  scale 0.5, other variable pairs scale 1.0. This is a pose-dependent
  objective, not the full EFF-FF bonded/strain energy. No hidden crystal target.
- Supported ordinary heavy elements only. Metals, unknown elements and
  exact coincident evaluated centers fail closed. The current fd-chem
  importer still validates its existing fdmol-v1 format and Vina typing
  contract; the new score uses element identities, not XS radii or categories.
- The returned physical terms and ligand gradients are in supplied heavy
  atom order; PreparedFerrum keeps the inverse prepared-atom index mapping.
  The score is lower-is-better, in source energy units (kcal/mol), not free
  energy, and is not passed through Vina's score reporting/rotor correction.

Status at this revision: the library and chemistry APIs (`fd_chem::ferrum`,
`fd_scoring::ferrum`, `fd_scoring::ferrum_interactions`) and the CPU direct
CLI route `score-complex --scoring ferrum-s0` (`crates/fd-cli/src/ferrum_cmd.rs`,
covered by `crates/fd-cli/tests/ferrum_score.rs`) are implemented. The route is
direct-only and rejects `--mode grid`, `--spacing`, `--center` and `--size`
with exit code 2. `dock`, `screen` and CUDA do not accept it.

Usage:
```sh
ferrumdock score-complex --receptor fixtures/pdb_complexes/1stp/receptor.fdmol \
  --ligand fixtures/pdb_complexes/1stp/ligand.fdmol --scoring ferrum-s0
```
Grid/box options are rejected for this profile; dock, screen and CUDA do not
yet accept it. The 3ptb prepared receptor retains calcium and is outside
this initial subset.

## Partial S1 CPU interaction building blocks

The independent feature-input library reference implements EFF hydrophobic
ligand-site soft-OR saturation (0.25, 3.5–4.5 A, delta=1e-7) and screened
formal-charge group centers (332.06371/78.5, kappa=0.127, softcore=0.75,
squared-distance switch 8–10 A). Member weights are normalized, positive,
and disjoint; signs are explicitly supplied +/-1. Analytic gradients are
distributed to the ligand group atoms. This is not partial-charge electrostatics.
Hydrophobic and charge lists must be supplied by a validated chemical
feature producer; an empty list explicitly declares absence. No automatic
XS feature substitution. Do not advertise S1 as a supported molecular CLI
profile until feature provenance and complete term coverage are ready.

## Remaining implementation sequence

1. EFF heavy-neighbor donor/acceptor cones, geometry quality and donor-site
   saturation, including chain-rule gradient through ligand neighbors.
   Use the pinned interaction parameters, not radial H-bonds alone.
2. Ring centers/normals, fused-site pi stacking and cation-pi saturation,
   then halogen sigma-hole directionality. Metal/water and special receptor
   obstacles require explicit supported chemistry; do not infer attraction.
3. Periodic torsion strain with graph-context parameters, no crystal leakage.
   Fixed bond/angle constraints are already preserved by the torsion chart.
4. Validated feature export and immutable atom mapping; independent EFF
   fixtures for per-term values and gradients (including full Cartesian and
   projected SE(3)/torsion derivatives). Compare fixed pose pools first.
5. Integrate direct local minimization and search through WS03, then measured
   CUDA Rust port. Saturating/group terms are not naive additive scalar grids.
   Calibrate MC temperature, box penalties and relative term weights before
   docking; compare matched-quality/time on held-out complexes and ablations.

Tests added: analytical UFF minimum, cutoff/steric behavior, finite difference,
rigid transformation, intra 1-4 scaling, rejection cases, hydrophobic
saturation, screened charge signs/gradient and a real prepared CLI fixture.
They require execution on Rust CI; no GPU or docking-quality claim.
