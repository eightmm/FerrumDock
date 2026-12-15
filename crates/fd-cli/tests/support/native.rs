//! Empty-environment CLI launcher and scratch paths shared by the native
//! preparation suites, included as a private `#[path]` module.

use std::process::{Command, Output};

#[path = "../../../test-support/scratch.rs"]
mod scratch;
pub use scratch::Scratch;

pub fn bin(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrumdock"))
        .env_clear()
        .args(args)
        .output()
        .unwrap()
}

impl Scratch {
    pub fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_owned()
    }
}

pub fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[track_caller]
pub fn assert_ok(output: &Output) {
    assert!(output.status.success(), "{}", stderr(output));
}

pub const MINI_RECEPTOR_PDB: &str = "\
ATOM      1  N   ALA A   1      -1.500   0.000   0.000  1.00 10.00           N
ATOM      2  CA  ALA A   1       0.000   1.400   0.000  1.00 10.00           C
ATOM      3  C   ALA A   1       1.500   0.000   0.000  1.00 10.00           C
ATOM      4  O   ALA A   1       1.500  -1.200   0.000  1.00 10.00           O
ATOM      5  CB  ALA A   1       0.000   2.900   0.000  1.00 10.00           C
ATOM      6  N   SER A   2       2.830   0.000   0.000  1.00 10.00           N
ATOM      7  CA  SER A   2       4.330   1.400   0.000  1.00 10.00           C
ATOM      8  C   SER A   2       5.830   0.000   0.000  1.00 10.00           C
ATOM      9  O   SER A   2       5.830  -1.200   0.000  1.00 10.00           O
ATOM     10  CB  SER A   2       4.330   2.900   0.000  1.00 10.00           C
ATOM     11  OG  SER A   2       4.330   4.300   0.000  1.00 10.00           O
ATOM     12  OXT SER A   2       6.930   0.600   0.000  1.00 10.00           O
TER
END
";

/// GOL 202 with seven observed hydrogens (HO3 absent), PEG 401 and a fixed zinc,
/// mutually clear of each other and of the mini protein.
pub const GOL_NO_HO3: &str = "\
HETATM   40 C1   GOL A 202       2.000  -7.000   0.500  1.00 20.00           C
HETATM   41 O1   GOL A 202       1.300  -5.800   0.800  1.00 20.00           O
HETATM   42 C2   GOL A 202       3.520  -7.000   0.500  1.00 20.00           C
HETATM   43 O2   GOL A 202       4.000  -8.000   1.300  1.00 20.00           O
HETATM   44 C3   GOL A 202       4.280  -5.700   0.500  1.00 20.00           C
HETATM   45 O3   GOL A 202       5.400  -5.100  -0.100  1.00 20.00           O
HETATM   46 H11  GOL A 202       1.683  -7.312  -0.495  1.00 20.00           H
HETATM   47 H12  GOL A 202       1.683  -7.743   1.232  1.00 20.00           H
HETATM   48 HO1  GOL A 202       1.882  -5.199   1.270  1.00 20.00           H
HETATM   49 H2   GOL A 202       3.775  -7.233  -0.534  1.00 20.00           H
HETATM   50 HO2  GOL A 202       3.689  -8.848   0.974  1.00 20.00           H
HETATM   51 H31  GOL A 202       4.523  -5.595   1.557  1.00 20.00           H
HETATM   52 H32  GOL A 202       3.493  -4.993   0.237  1.00 20.00           H
";

pub const PEG_HEAVY: &str = "\
HETATM  120 O1   PEG A 401     -12.000  -9.000   0.500  1.00 20.00           O
HETATM  121 C1   PEG A 401     -10.570  -9.000   0.500  1.00 20.00           C
HETATM  122 C2   PEG A 401     -10.050  -7.572   0.500  1.00 20.00           C
HETATM  123 O2   PEG A 401     -10.422  -6.928   1.722  1.00 20.00           O
HETATM  124 C3   PEG A 401      -9.958  -5.577   1.778  1.00 20.00           C
HETATM  125 C4   PEG A 401     -10.488  -4.911   3.038  1.00 20.00           C
HETATM  126 O4   PEG A 401     -11.913  -4.818   2.966  1.00 20.00           O
";
