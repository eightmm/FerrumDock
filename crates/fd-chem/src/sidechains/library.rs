//! Absolute central values, in radians after parsing. The reported frequencies
//! omit rare/outlier states. Sampling normalizes within each residue.
use std::collections::{BTreeMap, BTreeSet};

pub const LIBRARY_ID: &str = "richardson-top8000@7b0c33dd2885380f44c49ede639d84d5e87abad9";
pub const LIBRARY_LICENSE: &str = "CC-BY-4.0";
pub const ATTRIBUTION: &str = "Richardson Lab, Duke University; copyright 2016–2026 David C. Richardson, Jane S. Richardson and contributors. Hintze BJ, Lewis SM, Richardson JS, Richardson DC (2016), MolProbity's ultimate rotamer-library distributions for model validation, Proteins 84(9), 1177–1189. DOI 10.1002/prot.25039.";
macro_rules! data {
    ($file:expr) => {
        include_str!(concat!(
            "../../data/rotamers/richardson-top8000-7b0c33dd/",
            $file
        ))
    };
}
pub const LIBRARY_SHA256SUMS: &str = data!("SHA256SUMS");
macro_rules! tables {
    ($($name:literal: $n:literal),+) => {
        &[$(($name, $n, data!(concat!($name,".csv")))),+]
    };
}
const TABLES: &[(&str, usize, &str)] = tables!("ARG":4,"ASN":2,"ASP":2,"CYS":1,"GLN":3,"GLU":3,"HIS":2,"ILE":2,"LEU":2,"LYS":4,"MET":3,"PHE":2,"PRO":3,"SER":1,"THR":1,"TRP":2,"TYR":2,"VAL":1);

#[derive(Debug)]
pub(super) struct Rotamer<'a> {
    pub name: &'a str,
    pub frequency: f64,
    pub chis: Vec<f64>,
}

fn parse<'a>(name: &str, n: usize, csv: &'a str) -> Result<Vec<Rotamer<'a>>, String> {
    let error = || format!("invalid embedded {name} rotamer table");
    let mut lines = csv.lines();
    let header: Vec<_> = lines.next().ok_or_else(error)?.split(',').collect();
    if header.get(..4) != Some(&["res_type", "rotamer", "n", "frequency%"])
        || header.len() < 4 + 2 * n
        || header.len() % 2 != 0
        || header.iter().collect::<BTreeSet<_>>().len() != header.len()
    {
        return Err(error());
    }
    for (i, columns) in header[4..].as_chunks::<2>().0.iter().enumerate() {
        let stem = columns[0].strip_suffix("_mean").ok_or_else(error)?;
        if columns[1].strip_suffix("_esd") != Some(stem)
            || (i < n && stem != format!("chi{}", i + 1))
            || (i >= n && (stem.starts_with("chi") || stem.split('_').count() != 3))
        {
            return Err(error());
        }
    }
    let mut names = BTreeSet::new();
    let mut rows = Vec::new();
    for row in lines {
        let fields: Vec<_> = row.split(',').collect();
        if fields.len() != header.len()
            || fields[0] != name
            || fields[1].is_empty()
            || !names.insert(fields[1])
            || !fields[2].parse::<u32>().is_ok_and(|count| count > 0)
        {
            return Err(error());
        }
        let frequency = fields[3].parse::<f64>().map_err(|_| error())?;
        if !(frequency > 0. && frequency <= 100.) {
            return Err(error());
        }
        let mut chis = Vec::new();
        for (i, fields) in fields[4..].as_chunks::<2>().0.iter().enumerate() {
            let mean = fields[0].parse::<f64>().map_err(|_| error())?;
            let esd = fields[1].parse::<f64>().map_err(|_| error())?;
            if !mean.is_finite() || !esd.is_finite() || esd < 0. {
                return Err(error());
            }
            if i < n {
                chis.push(super::wrap(mean.to_radians()));
            }
        }
        rows.push(Rotamer {
            name: fields[1],
            frequency,
            chis,
        });
    }
    let sum: f64 = rows.iter().map(|r| r.frequency).sum();
    // Allow the printed two-decimal frequencies' accumulated rounding error.
    if rows.is_empty() || sum > 100. + 0.005 * rows.len() as f64 {
        return Err(error());
    }
    Ok(rows)
}

pub(super) fn load() -> Result<BTreeMap<&'static str, Vec<Rotamer<'static>>>, String> {
    TABLES
        .iter()
        .map(|&(name, n, src)| Ok((name, parse(name, n, src)?)))
        .collect()
}

/// Frequency-weighted absolute chi centers from the pinned Top8000 table for
/// one residue, in the named-atom convention used by the SC-0 generator.
///
/// Residues with C2-symmetric terminal groups (`ASP` chi2, `GLU` chi3,
/// `PHE` chi2, `TYR` chi2) have folded mod-180° centers in Top8000, so each
/// row is expanded into two half-weight modes (`center` and `wrap(center + π)`)
/// to preserve exact π-periodicity under named-atom coordinates.
pub fn rotamer_modes(residue: &str) -> Result<Vec<fd_scoring::sidechain::RotamerMode>, String> {
    let &(name, count, csv) = TABLES
        .iter()
        .find(|&&(name, _, _)| name == residue)
        .ok_or_else(|| format!("no embedded rotamer table for {residue}"))?;
    let symmetric_terminal = matches!(residue, "ASP" | "GLU" | "PHE" | "TYR");
    let rows = parse(name, count, csv)?;
    let mut modes = Vec::with_capacity(if symmetric_terminal {
        rows.len() * 2
    } else {
        rows.len()
    });
    for row in rows {
        if symmetric_terminal {
            let mut flipped = row.chis.clone();
            if let Some(last) = flipped.last_mut() {
                *last = super::wrap(*last + std::f64::consts::PI);
            }
            modes.push(fd_scoring::sidechain::RotamerMode {
                frequency: 0.5 * row.frequency,
                center_radians: row.chis,
            });
            modes.push(fd_scoring::sidechain::RotamerMode {
                frequency: 0.5 * row.frequency,
                center_radians: flipped,
            });
        } else {
            modes.push(fd_scoring::sidechain::RotamerMode {
                frequency: row.frequency,
                center_radians: row.chis,
            });
        }
    }
    Ok(modes)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn embedded_digests_and_schema() {
        assert_eq!(
            crate::sha256_hex(LIBRARY_SHA256SUMS.as_bytes()),
            "c28ca14ed8656a574e9c4d98a64df7a61ce8ff99e88a39a218840f0479a35482"
        );
        let mut files: BTreeMap<_, _> = TABLES
            .iter()
            .map(|&(name, _, src)| (format!("{name}.csv"), src))
            .collect();
        files.insert("LICENSE".into(), data!("LICENSE"));
        files.insert("UPSTREAM_README.md".into(), data!("UPSTREAM_README.md"));
        for row in LIBRARY_SHA256SUMS.lines() {
            let (hash, name) = row.split_once("  ").unwrap();
            assert_eq!(
                crate::sha256_hex(files.remove(name).unwrap().as_bytes()),
                hash
            );
        }
        assert!(files.is_empty());
        let library = load().unwrap();
        assert_eq!(library.len(), 18);
        assert_eq!(library["SER"][0].chis.len(), 1);
        assert!((library["SER"][0].chis[0].to_degrees() - 66.).abs() < 1e-12);
        let modes = rotamer_modes("SER").unwrap();
        assert_eq!(modes.len(), 3);
        assert_eq!(modes[0].frequency, 48.44);
        assert_eq!(modes[0].center_radians, library["SER"][0].chis);
        assert!(rotamer_modes("UNK").is_err());
        let head = "res_type,rotamer,n,frequency%,chi1_mean,chi1_esd";
        for bad in [
            "SER,p,1,0,1,1",
            "SER,p,1,NaN,4,1",
            "SER,p,0,2,1,1",
            "SER,p,1,2,inf,1",
            "THR,p,1,2,4,1",
            "SER,p,1,2,4,-1",
            "SER,p,1,2,4",
        ] {
            assert!(parse("SER", 1, &format!("{head}\n{bad}")).is_err());
        }
    }

    #[test]
    fn symmetric_terminal_chis_preserve_pi_periodicity() {
        const KAPPA: f64 = 8.0;
        const KT: f64 = 0.596;
        for residue in ["ASP", "GLU", "PHE", "TYR"] {
            let modes = rotamer_modes(residue).unwrap();
            let sum: f64 = modes.iter().map(|m| m.frequency).sum();
            assert!(sum > 0.0);
            let n = modes[0].center_radians.len();
            let eval_prior = |chis: &[f64]| -> (f64, Vec<f64>) {
                let mut p = 0.0_f64;
                let mut grad = vec![0.0_f64; n];
                for m in &modes {
                    let mut lk = 0.0_f64;
                    let mut slope = vec![0.0_f64; n];
                    for (k, (&a, &c)) in chis.iter().zip(&m.center_radians).enumerate() {
                        let (s, co) = (a - c).sin_cos();
                        lk += KAPPA * (co - 1.0);
                        slope[k] = KAPPA * s;
                    }
                    let w = (m.frequency / sum) * lk.exp();
                    p += w;
                    for (g, sl) in grad.iter_mut().zip(slope) {
                        *g += w * sl;
                    }
                }
                (-KT * p.ln(), grad.into_iter().map(|g| KT * g / p).collect())
            };
            let mut a = vec![-1.05_f64; n];
            let mut b = a.clone();
            b[n - 1] += std::f64::consts::PI;
            let (ea, ga) = eval_prior(&a);
            let (eb, gb) = eval_prior(&b);
            assert!((ea - eb).abs() < 1e-13, "{residue}: {ea} vs {eb}");
            for (x, y) in ga.iter().zip(&gb) {
                assert!((x - y).abs() < 1e-13, "{residue}: {x} vs {y}");
            }
            a[0] = 0.72;
            b = a.clone();
            b[n - 1] += std::f64::consts::PI;
            let (ea2, _) = eval_prior(&a);
            let (eb2, _) = eval_prior(&b);
            assert!((ea2 - eb2).abs() < 1e-13, "{residue}: {ea2} vs {eb2}");
        }
    }
}
