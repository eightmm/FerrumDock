//! Local frames and connectivity from the pinned residue library.
use super::{invalid, Error, Result};
use crate::{AdAtomType, BondOrder, Element};
use fd_core::Vec3;
use std::{collections::BTreeMap, sync::LazyLock};

pub(super) const DATA: &str = include_str!("ff14sb.txt");

pub(super) struct Site {
    pub name: &'static str,
    pub element: Element,
    pub class: &'static str,
    pub charge: f64,
    pub position: Vec3,
    pub neighbors: Vec<&'static str>,
}

pub(super) type Template = BTreeMap<&'static str, Site>;
pub(super) static TEMPLATES: LazyLock<BTreeMap<&str, Template>> = LazyLock::new(|| {
    let mut templates = BTreeMap::new();
    let mut key = "";
    for row in DATA.lines().filter(|s| !s.starts_with('#')) {
        if let Some(header) = row.strip_prefix('[') {
            key = header.strip_suffix(']').unwrap();
            continue;
        }
        let mut fields = row.split_ascii_whitespace();
        let name = fields.next().unwrap();
        let element = match fields.next().unwrap() {
            "C" => Element::C,
            "H" => Element::H,
            "N" => Element::N,
            "O" => Element::O,
            "S" => Element::S,
            _ => unreachable!("bundled residue library element"),
        };
        let class = fields.next().unwrap();
        let mut number = || fields.next().unwrap().parse::<f64>().unwrap();
        let site = Site {
            name,
            element,
            class,
            charge: number(),
            position: Vec3::new(number(), number(), number()),
            neighbors: fields.collect(),
        };
        templates
            .entry(key)
            .or_insert_with(Template::new)
            .insert(name, site);
    }
    templates
});

impl Site {
    pub fn aromatic(&self, state: &str) -> bool {
        matches!(state, "HID" | "HIE" | "HIP" | "TRP" | "TYR" | "PHE")
            && matches!(self.element, Element::C | Element::N)
            && !matches!(self.name, "N" | "CA" | "CB" | "C")
    }

    pub fn ad_type(&self, state: &str, template: &Template) -> AdAtomType {
        match self.element {
            Element::C if self.aromatic(state) => AdAtomType::A,
            Element::C => AdAtomType::C,
            Element::O => AdAtomType::OA,
            Element::N if self.class == "NB" || (state == "LYN" && self.name == "NZ") => {
                AdAtomType::NA
            }
            Element::N => AdAtomType::N,
            Element::S => AdAtomType::SA,
            Element::H if template[self.neighbors[0]].element == Element::C => AdAtomType::H,
            Element::H => AdAtomType::HD,
            _ => unreachable!("standard-protein library"),
        }
    }
}

// One explicit Lewis resonance form for carboxylates and guanidinium.
pub(super) fn bond_order(state: &str, a: &Site, b: &Site) -> BondOrder {
    if a.aromatic(state) && b.aromatic(state) {
        return BondOrder::Aromatic;
    }
    let pair = (a.name.min(b.name), a.name.max(b.name));
    if matches!(
        pair,
        ("C", "O") | ("CG", "OD1") | ("CD", "OE1") | ("CZ", "NH1")
    ) {
        BondOrder::Double
    } else {
        BondOrder::Single
    }
}

pub(super) fn formal_charge(state: &str, name: &str, n_term: bool) -> i8 {
    match (state, name) {
        (_, "N") if n_term => 1,
        ("ARG", "NH1") | ("HIP", "NE2") | ("LYS", "NZ") => 1,
        (_, "OXT") | ("ASP", "OD2") | ("GLU", "OE2") => -1,
        _ => 0,
    }
}

fn unit(v: Vec3) -> Result<Vec3> {
    v.try_normalize(1e-7)
        .map_err(|e| Error(format!("degenerate local hydrogen frame: {e}")))
}

fn frame(u: Vec3, v: Vec3) -> Result<[Vec3; 3]> {
    let x = unit(u)?;
    let z = unit(x.cross(unit(v)?))?;
    Ok([x, z.cross(x), z])
}

/// Align a named site's local frame without fitting or moving heavy atoms.
/// Use the preceding peptide C for backbone amide H, and a supplied sibling H
/// to fix the phase of partially hydrogenated methyl/ammonium groups.
pub(super) fn place_h(
    template: &Template,
    h: &Site,
    coords: &BTreeMap<&str, Vec3>,
    prev_c: Option<Vec3>,
) -> Result<Vec3> {
    let parent = &template[h.neighbors[0]];
    let center = coords[parent.name];
    let ideal = h.position - parent.position;
    let heavy: Vec<_> = parent
        .neighbors
        .iter()
        .copied()
        .filter(|n| template[n].element != Element::H)
        .collect();
    let first = heavy[0];
    if parent.name == "N" {
        if let Some(c) = prev_c {
            return Ok(
                center - unit(unit(c - center)? + unit(coords["CA"] - center)?)? * ideal.norm()
            );
        }
    }
    if heavy.len() == 3 {
        let mut sum = Vec3::ZERO;
        for n in heavy {
            sum = sum + unit(coords[n] - center)?;
        }
        return Ok(center - unit(sum)? * ideal.norm());
    }
    let second = heavy
        .get(1)
        .copied()
        .or_else(|| {
            parent
                .neighbors
                .iter()
                .copied()
                .find(|n| *n != first && coords.contains_key(n))
        })
        .or_else(|| {
            template[first]
                .neighbors
                .iter()
                .copied()
                .find(|n| *n != parent.name && template[n].element != Element::H)
        })
        .ok_or_else(|| invalid("missing local hydrogen frame"))?;
    let from = frame(
        template[first].position - parent.position,
        template[second].position - parent.position,
    )?;
    let to = frame(coords[first] - center, coords[second] - center)?;
    Ok(center
        + to[0] * ideal.dot(from[0])
        + to[1] * ideal.dot(from[1])
        + to[2] * ideal.dot(from[2]))
}
