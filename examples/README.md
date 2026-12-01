# Bootstrap examples

`atom-records.pdbqt` contains synthetic, independently authored fixed-column
records. Its noncontiguous serials, hydrogens, case-sensitive chlorine label and
partial charges exercise the atom-record inspector. It is **not a chemically
prepared molecule**, has no authoritative connectivity, and must not be used as
a docking input or scientific benchmark.

From the repository root:

```bash
cargo run -p fd-cli -- atom-types
cargo run -p fd-cli -- inspect-pdbqt examples/atom-records.pdbqt
cargo run -p fd-cli -- score-pair --distance 3.4 --xs-a N_D --xs-b O_A
cargo run -p fd-cli -- demo
```

The explicit XS pair command obtains the Vina reference radii and interaction
flags from the registry. You are supplying the already-assigned types. It does
not convert raw AD labels into XS types and does not compute a molecular affinity.

For controlled numerical experiments, manual radii/features remain available:

```bash
cargo run -p fd-cli -- score-pair --distance 3.4 --radius-a 1.8 --radius-b 1.7 --hbond
```

Manual feature/radius overrides cannot be combined with explicit XS types. This
prevents a nominal type from silently using different parameters.
