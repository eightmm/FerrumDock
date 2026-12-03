//! `--ferrum-features` reader for `score-complex --scoring ferrum-s1`.
//!
//! FerrumDock perceives no donors, acceptors, charge groups or hydrophobes, and
//! the pinned EFF feature typing (RDKit SMARTS and residue tables) is not
//! reproduced. The caller therefore declares every feature in an
//! `fd-ferrum-features-v1` file, by PDBQT atom serial of the prepared inputs,
//! and every list must be present: an empty list asserts absence, a missing key
//! is an error, so unknown is never read as absent.
//!
//! ```json
//! {"schema": "fd-ferrum-features-v1",
//!  "receptor": {"hydrophobes": [12], "charge_groups": [
//!                  {"charge": -1, "members": [{"serial": 40, "weight": 0.5},
//!                                             {"serial": 41, "weight": 0.5}]}],
//!               "hbond_donors": [{"serial": 7, "neighbors": [6, 8], "target_cosine": 1.0}],
//!               "hbond_acceptors": []},
//!  "ligand": {"hydrophobes": [], "charge_groups": [], "hbond_donors": [],
//!             "hbond_acceptors": []}}
//! ```

use std::fs;

use fd_chem::ferrum::PreparedFerrum;
use fd_chem::{sha256_hex, PreparedMolecule};
use fd_scoring::ferrum_interactions::{ChargeGroup, HbondFeatures, HbondSite, InteractionFeatures};

use crate::json_min::{
    into_object, reject_unknown, take, take_number, take_serial, take_string, Fields, Parser, Value,
};

pub(crate) const FEATURES_SCHEMA: &str = "fd-ferrum-features-v1";
const MAX_FILE_BYTES: u64 = 4 << 20;
const MAX_ENTRIES: usize = 1 << 16;

#[derive(Debug, Default, PartialEq)]
struct RawSide {
    hydrophobes: Vec<u32>,
    charge_groups: Vec<(i8, Vec<(u32, f64)>)>,
    donors: Vec<RawSite>,
    acceptors: Vec<RawSite>,
}

#[derive(Debug, PartialEq)]
struct RawSite {
    serial: u32,
    neighbors: Vec<u32>,
    target_cosine: f64,
}

#[derive(Debug, PartialEq)]
pub(crate) struct FeaturesFile {
    receptor: RawSide,
    ligand: RawSide,
    /// SHA-256 of the exact file bytes.
    pub(crate) sha256: String,
}

/// Resolved features in heavy-atom indices plus counts for reporting.
pub(crate) struct ResolvedFeatures {
    pub(crate) receptor: InteractionFeatures,
    pub(crate) ligand: InteractionFeatures,
}

pub(crate) fn load_features_file(path: &str) -> Result<FeaturesFile, String> {
    let meta = fs::metadata(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    if meta.len() > MAX_FILE_BYTES {
        return Err(format!(
            "{path}: features file exceeds {MAX_FILE_BYTES} bytes"
        ));
    }
    let bytes = fs::read(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let text = std::str::from_utf8(&bytes).map_err(|_| format!("{path}: not valid UTF-8"))?;
    parse(text, sha256_hex(&bytes)).map_err(|e| format!("{path}: {e}"))
}

fn parse(text: &str, sha256: String) -> Result<FeaturesFile, String> {
    let mut root = into_object(Parser::new(text).parse_document()?, "document")?;
    let schema = take_string(&mut root, "schema")?;
    if schema != FEATURES_SCHEMA {
        return Err(format!(
            "unsupported schema '{schema}'; expected '{FEATURES_SCHEMA}'"
        ));
    }
    let receptor = parse_side(take(&mut root, "receptor")?, "receptor")?;
    let ligand = parse_side(take(&mut root, "ligand")?, "ligand")?;
    reject_unknown(&root, "document")?;
    Ok(FeaturesFile {
        receptor,
        ligand,
        sha256,
    })
}

fn array(fields: &mut Fields, key: &str, side: &str) -> Result<Vec<Value>, String> {
    match take(fields, key).map_err(|e| format!("{side}: {e}"))? {
        Value::Array(items) if items.len() <= MAX_ENTRIES => Ok(items),
        Value::Array(_) => Err(format!("{side}.{key}: more than {MAX_ENTRIES} entries")),
        _ => Err(format!("{side}.{key} must be an array")),
    }
}

fn serial_of(value: Value, what: &str) -> Result<u32, String> {
    match value {
        Value::Number(x) => crate::json_min::to_serial(x, what),
        _ => Err(format!("{what} must be a non-negative integer")),
    }
}

fn parse_side(value: Value, side: &str) -> Result<RawSide, String> {
    let mut fields = into_object(value, side)?;
    let hydrophobes = array(&mut fields, "hydrophobes", side)?
        .into_iter()
        .map(|v| serial_of(v, &format!("{side}.hydrophobes entry")))
        .collect::<Result<_, _>>()?;
    let mut charge_groups = Vec::new();
    for group in array(&mut fields, "charge_groups", side)? {
        let mut g = into_object(group, "charge group")?;
        let charge = take_number(&mut g, "charge")?;
        if charge != 1.0 && charge != -1.0 {
            return Err(format!("{side}: charge group 'charge' must be -1 or 1"));
        }
        let members = match take(&mut g, "members")? {
            Value::Array(items) => items,
            _ => return Err(format!("{side}: charge group 'members' must be an array")),
        };
        let mut parsed = Vec::new();
        for member in members {
            let mut m = into_object(member, "charge group member")?;
            let serial = take_serial(&mut m, "serial")?;
            let weight = take_number(&mut m, "weight")?;
            reject_unknown(&m, "charge group member")?;
            parsed.push((serial, weight));
        }
        reject_unknown(&g, "charge group")?;
        charge_groups.push((charge as i8, parsed));
    }
    let mut sites = |key: &str| -> Result<Vec<RawSite>, String> {
        array(&mut fields, key, side)?
            .into_iter()
            .map(|site| {
                let mut s = into_object(site, "H-bond site")?;
                let serial = take_serial(&mut s, "serial")?;
                let target_cosine = take_number(&mut s, "target_cosine")?;
                let neighbors = match take(&mut s, "neighbors")? {
                    Value::Array(items) => items
                        .into_iter()
                        .map(|v| serial_of(v, "neighbor"))
                        .collect::<Result<_, _>>()?,
                    _ => return Err("'neighbors' must be an array".to_owned()),
                };
                reject_unknown(&s, "H-bond site")?;
                Ok(RawSite {
                    serial,
                    neighbors,
                    target_cosine,
                })
            })
            .collect()
    };
    let donors = sites("hbond_donors")?;
    let acceptors = sites("hbond_acceptors")?;
    reject_unknown(&fields, side)?;
    Ok(RawSide {
        hydrophobes,
        charge_groups,
        donors,
        acceptors,
    })
}

fn heavy_index(
    molecule: &PreparedMolecule,
    heavy_atoms: &[usize],
    serial: u32,
    side: &str,
) -> Result<usize, String> {
    let atom = *molecule
        .serial_to_index
        .get(&serial)
        .ok_or_else(|| format!("{side}: serial {serial} is not in the {side}"))?;
    heavy_atoms
        .binary_search(&atom)
        .map_err(|_| format!("{side}: serial {serial} is a hydrogen, not a heavy atom"))
}

fn resolve_side(
    raw: &RawSide,
    molecule: &PreparedMolecule,
    heavy_atoms: &[usize],
    side: &str,
) -> Result<InteractionFeatures, String> {
    let index = |serial: u32| heavy_index(molecule, heavy_atoms, serial, side);
    let site = |s: &RawSite| -> Result<HbondSite, String> {
        Ok(HbondSite {
            atom: index(s.serial)?,
            neighbors: s
                .neighbors
                .iter()
                .map(|&n| index(n))
                .collect::<Result<_, _>>()?,
            target_cosine: s.target_cosine,
        })
    };
    Ok(InteractionFeatures {
        hydrophobes: raw
            .hydrophobes
            .iter()
            .map(|&s| index(s))
            .collect::<Result<_, _>>()?,
        charge_groups: raw
            .charge_groups
            .iter()
            .map(|(charge, members)| {
                Ok(ChargeGroup {
                    members: members
                        .iter()
                        .map(|&(serial, weight)| Ok((index(serial)?, weight)))
                        .collect::<Result<_, String>>()?,
                    charge: *charge,
                })
            })
            .collect::<Result<_, String>>()?,
        hbond: HbondFeatures {
            donors: raw.donors.iter().map(site).collect::<Result<_, _>>()?,
            acceptors: raw.acceptors.iter().map(site).collect::<Result<_, _>>()?,
        },
    })
}

impl FeaturesFile {
    pub(crate) fn resolve(
        &self,
        prepared: &PreparedFerrum,
        receptor: &PreparedMolecule,
        ligand: &PreparedMolecule,
    ) -> Result<ResolvedFeatures, String> {
        Ok(ResolvedFeatures {
            receptor: resolve_side(
                &self.receptor,
                receptor,
                &prepared.receptor_atom_indices,
                "receptor",
            )?,
            ligand: resolve_side(
                &self.ligand,
                ligand,
                &prepared.ligand_atom_indices,
                "ligand",
            )?,
        })
    }

    pub(crate) fn counts(&self) -> [usize; 8] {
        let side = |s: &RawSide| {
            [
                s.hydrophobes.len(),
                s.charge_groups.len(),
                s.donors.len(),
                s.acceptors.len(),
            ]
        };
        let (r, l) = (side(&self.receptor), side(&self.ligand));
        [r[0], r[1], r[2], r[3], l[0], l[1], l[2], l[3]]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EMPTY_SIDE: &str =
        r#"{"hydrophobes":[],"charge_groups":[],"hbond_donors":[],"hbond_acceptors":[]}"#;

    fn doc(receptor: &str, ligand: &str) -> String {
        format!(r#"{{"schema":"fd-ferrum-features-v1","receptor":{receptor},"ligand":{ligand}}}"#)
    }

    #[test]
    fn explicit_empty_sides_parse_and_every_key_is_required() {
        let ok = parse(&doc(EMPTY_SIDE, EMPTY_SIDE), String::new()).unwrap();
        assert_eq!(ok.counts(), [0; 8]);
        for key in [
            "hydrophobes",
            "charge_groups",
            "hbond_donors",
            "hbond_acceptors",
        ] {
            let partial = EMPTY_SIDE.replace(&format!("\"{key}\":[]"), "\"x\":[]");
            let err = parse(&doc(&partial, EMPTY_SIDE), String::new()).unwrap_err();
            assert!(err.contains(key), "{key}: {err}");
        }
    }

    #[test]
    fn rejects_unknown_keys_bad_charges_and_malformed_sites() {
        let with = |extra: &str| EMPTY_SIDE.replace("[]}", &format!("[]{extra}}}"));
        assert!(
            parse(&doc(&with(r#","extra":1"#), EMPTY_SIDE), String::new())
                .unwrap_err()
                .contains("unknown key")
        );
        let bad_charge = EMPTY_SIDE.replace(
            r#""charge_groups":[]"#,
            r#""charge_groups":[{"charge":2,"members":[]}]"#,
        );
        assert!(parse(&doc(&bad_charge, EMPTY_SIDE), String::new())
            .unwrap_err()
            .contains("-1 or 1"));
        let bad_site = EMPTY_SIDE.replace(
            r#""hbond_donors":[]"#,
            r#""hbond_donors":[{"serial":1,"neighbors":[2]}]"#,
        );
        assert!(parse(&doc(EMPTY_SIDE, &bad_site), String::new())
            .unwrap_err()
            .contains("target_cosine"));
        let wrong_schema = doc(EMPTY_SIDE, EMPTY_SIDE).replace("v1", "v9");
        assert!(parse(&wrong_schema, String::new())
            .unwrap_err()
            .contains("unsupported schema"));
    }
}
