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
    for (i, columns) in header[4..].chunks_exact(2).enumerate() {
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
        for (i, fields) in fields[4..].chunks_exact(2).enumerate() {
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
}
