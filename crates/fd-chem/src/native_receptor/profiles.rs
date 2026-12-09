use super::*;
use fd_scoring::ferrum_interactions::{ChargeGroup, HbondSite, InteractionFeatures};

pub(super) struct Profiles {
    pub xs: Vec<(Vec3, XsSiteTemplate)>,
    pub ad4: Vec<Ad4Site>,
    pub ferrum: Vec<FerrumAtom>,
    pub indices: Vec<usize>,
    pub features: SideFeatures,
}

pub(super) fn prepare(g: &Graph, profile: ScoringProfileId) -> Result<Profiles> {
    let mut xs = Vec::new();
    let mut ad4 = Vec::new();
    let mut indices = Vec::new();
    let mut ferrum = Vec::new();
    let mut rows = vec![None; g.atoms.len()];
    for (i, a) in g.atoms.iter().enumerate() {
        let atom_type = a
            .ad_type
            .code()
            .parse()
            .map_err(|e: fd_core::EvalError| Error(e.to_string()))?;
        ad4.push(Ad4Site {
            position: a.position,
            atom_type,
            charge: a.partial_charge,
        });
        if let Some(x) = a.xs_type {
            let site = XsSiteTemplate::from_type_id_with_profile(i, x as u8, profile)
                .map_err(|e| Error(e.to_string()))?;
            xs.push((a.position, site));
            let atomic_number = match a.element {
                Element::C => 6,
                Element::N => 7,
                Element::O => 8,
                Element::S => 16,
                _ => return Err(invalid("unsupported native Ferrum element")),
            };
            rows[i] = Some(ferrum.len());
            indices.push(i);
            ferrum.push(FerrumAtom {
                atomic_number,
                position: a.position,
            });
        }
    }
    let mut neighbors = vec![Vec::new(); indices.len()];
    let mut donated = vec![false; indices.len()];
    for b in &g.bonds {
        for (a, n) in [(b.atom_a, b.atom_b), (b.atom_b, b.atom_a)] {
            if let Some(row) = rows[a] {
                if let Some(j) = rows[n] {
                    neighbors[row].push(j);
                }
                donated[row] |= g.atoms[n].ad_type == AdAtomType::HD;
            }
        }
    }
    let mut features = InteractionFeatures::default();
    for (row, &i) in indices.iter().enumerate() {
        let a = &g.atoms[i];
        let r = &g.residues[a.residue];
        let n = &neighbors[row];
        if a.element == Element::C && n.iter().all(|&j| g.atoms[indices[j]].element == Element::C) {
            features.hydrophobes.push(row);
        }
        // Ferrum's heavy-neighbor cones have their own chemistry. Neutral
        // acid hydroxyl O is a donor only; thioether S is an acceptor.
        let acceptor = matches!(a.ad_type, AdAtomType::NA | AdAtomType::OA | AdAtomType::SA)
            && !matches!((r.state.as_str(), a.name), ("ASH", "OD2") | ("GLH", "OE2"));
        let acceptor = acceptor && (a.element != Element::S || r.state == "MET");
        if !acceptor && !donated[row] {
            continue;
        }
        let t = &templates::TEMPLATES[r.template.as_str()][a.name];
        let tetra = matches!(t.class, "OH" | "N3" | "S" | "SH");
        let target_cosine = match (tetra, n.len()) {
            (true, 1) => 1. / 3.,
            (true, 2) => 1. / 3f64.sqrt(),
            (false, 1) => 0.5,
            (_, 2 | 3) => 1.,
            _ => return Err(invalid("unsupported directional-site heavy coordination")),
        };
        let site = HbondSite {
            atom: row,
            neighbors: n.clone(),
            target_cosine,
        };
        if acceptor {
            features.hbond.acceptors.push(site.clone());
        }
        if donated[row] {
            features.hbond.donors.push(site);
        }
    }
    for (r, atoms) in g.residues.iter().zip(&g.indices) {
        let mut charge = |names: &[&str], q| {
            let members = names
                .iter()
                .map(|n| (rows[atoms[n]].unwrap(), 1. / names.len() as f64))
                .collect();
            features
                .charge_groups
                .push(ChargeGroup { members, charge: q });
        };
        if g.atoms[atoms["N"]].formal_charge == 1 {
            charge(&["N"], 1);
        }
        if atoms.contains_key("OXT") {
            charge(&["O", "OXT"], -1);
        }
        match r.state.as_str() {
            "ARG" => charge(&["NE", "NH1", "NH2"], 1),
            "LYS" => charge(&["NZ"], 1),
            "HIP" => charge(&["ND1", "NE2"], 1),
            "ASP" => charge(&["OD1", "OD2"], -1),
            "GLU" => charge(&["OE1", "OE2"], -1),
            _ => {}
        }
    }
    Ok(Profiles {
        xs,
        ad4,
        ferrum,
        indices,
        features: SideFeatures::confirmed(&features),
    })
}

/// The gateway key commits the exact source bytes, model, dialect and all
/// gateway policy choices. Length-prefix the extra fields and encode coordinate
/// bits explicitly so local geometry changes also invalidate a cached result.
pub(super) fn digest(state: &ChemicalState, g: &Graph, options: &ReceptorOptions) -> String {
    let mut bytes = Vec::new();
    let mut field = |b: &[u8]| {
        bytes.extend_from_slice(&(b.len() as u64).to_le_bytes());
        bytes.extend_from_slice(b);
    };
    field(TEMPLATE_VERSION.as_bytes());
    static TABLE_HASH: std::sync::LazyLock<String> =
        std::sync::LazyLock::new(|| sha256_hex(templates::DATA.as_bytes()));
    for s in [
        TABLE_HASH.as_str(),
        crate::TYPING_POLICY,
        fd_scoring::ferrum::S1_PROFILE_ID,
        &state.state_id,
    ] {
        field(s.as_bytes());
    }
    field(match options.hydrogens {
        HydrogenPolicy::ExplicitAll => b"explicit",
        _ => b"united",
    });
    field(match options.xs_profile {
        ScoringProfileId::Vina => b"vina",
        ScoringProfileId::Vinardo => b"vinardo",
    });
    let residue_bytes = |id: ResidueId| {
        let mut encoded = [0; 6];
        encoded[0] = id.chain as u8;
        encoded[1..5].copy_from_slice(&id.number.to_le_bytes());
        encoded[5] = id.insertion.map_or(0, |c| c as u8);
        encoded
    };
    field(&(options.residue_states.len() as u64).to_le_bytes());
    for (id, variant) in &options.residue_states {
        field(&residue_bytes(*id));
        field(variant.as_bytes());
    }
    field(&(options.disulfides.len() as u64).to_le_bytes());
    for (a, b) in &options.disulfides {
        field(&residue_bytes(*a));
        field(&residue_bytes(*b));
    }
    for r in &g.residues {
        field(r.template.as_bytes());
    }
    for a in &g.atoms {
        field(a.name.as_bytes());
        for v in [a.position.x, a.position.y, a.position.z, a.partial_charge] {
            field(&v.to_bits().to_le_bytes());
        }
        field(a.ad_type.code().as_bytes());
    }
    for b in &g.bonds {
        field(&(b.atom_a as u64).to_le_bytes());
        field(&(b.atom_b as u64).to_le_bytes());
        field(match b.order {
            BondOrder::Single => b"1",
            BondOrder::Double => b"2",
            BondOrder::Aromatic => b"a",
            BondOrder::Triple => b"3",
        });
    }
    sha256_hex(&bytes)
}
