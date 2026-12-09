use super::*;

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
            indices.push(i);
            ferrum.push(FerrumAtom {
                atomic_number,
                position: a.position,
            });
        }
    }
    Ok(Profiles {
        xs,
        ad4,
        ferrum,
        indices,
        features: SideFeatures::unknown(),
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
        fd_scoring::ferrum::PROFILE_ID,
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
