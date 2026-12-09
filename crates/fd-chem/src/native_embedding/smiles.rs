use super::{Atom, Error, Graph, Origin, MAX_DG_ATOMS};
use crate::gateway::DeclaredBondOrder as Order;
use crate::stereo::ChiralParity;
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Link {
    order: Order,
    direction: i8,
}

struct AtomToken {
    atom: Atom,
    hydrogens: Option<usize>,
    parity: Option<ChiralParity>,
}

fn consume(bytes: &mut &[u8], token: u8) -> bool {
    if bytes.first() == Some(&token) {
        *bytes = &bytes[1..];
        true
    } else {
        false
    }
}

fn number(bytes: &mut &[u8]) -> Result<Option<u16>, Error> {
    let mut value: Option<u16> = None;
    while let Some(&b @ b'0'..=b'9') = bytes.first() {
        value = Some(
            value
                .unwrap_or(0)
                .checked_mul(10)
                .and_then(|v| v.checked_add((b - b'0') as u16))
                .ok_or(Error::Input("numeric atom field overflow"))?,
        );
        *bytes = &bytes[1..];
    }
    Ok(value)
}

fn atom(bytes: &mut &[u8], index: usize) -> Result<AtomToken, Error> {
    let bracket = consume(bytes, b'[');
    let isotope = if bracket { number(bytes)? } else { None };
    if isotope == Some(0) {
        return Err(Error::Input("invalid isotope"));
    }
    let (&first, rest) = bytes.split_first().ok_or(Error::Input("missing atom"))?;
    *bytes = rest;
    let aromatic = first.is_ascii_lowercase();
    let element = match first {
        b'C' if consume(bytes, b'l') => "Cl",
        b'B' if consume(bytes, b'r') => "Br",
        b'H' if bracket => "H",
        b'B' => "B",
        b'C' | b'c' => "C",
        b'N' | b'n' => "N",
        b'O' | b'o' => "O",
        b'F' => "F",
        b'P' => "P",
        b'S' | b's' => "S",
        b'I' => "I",
        _ => return Err(Error::Input("unsupported SMILES atom or token")),
    };
    let mut formal_charge = 0;
    let mut parity = None;
    let mut hydrogens = None;
    if bracket {
        if consume(bytes, b'@') {
            parity = Some(if consume(bytes, b'@') {
                ChiralParity::Cw
            } else {
                ChiralParity::Ccw
            });
        }
        hydrogens = Some(if consume(bytes, b'H') {
            match bytes.first() {
                Some(&b @ b'0'..=b'9') => {
                    *bytes = &bytes[1..];
                    (b - b'0') as usize
                }
                _ => 1,
            }
        } else {
            0
        });
        if let Some(&sign @ (b'+' | b'-')) = bytes.first() {
            *bytes = &bytes[1..];
            let magnitude = if consume(bytes, sign) {
                2
            } else {
                number(bytes)?.unwrap_or(1)
            };
            if magnitude != 1 {
                return Err(Error::Input("unsupported formal charge magnitude"));
            }
            formal_charge = if sign == b'+' { 1 } else { -1 };
        }
        if !consume(bytes, b']') {
            return Err(Error::Input("unclosed or unsupported bracket expression"));
        }
    }
    Ok(AtomToken {
        atom: Atom {
            element,
            aromatic,
            formal_charge,
            isotope,
            origin: Origin::Source(index),
        },
        hydrogens,
        parity,
    })
}

struct Parser {
    graph: Graph,
    // A closure's reference slot is fixed at its digit, including at its opening.
    visits: Vec<Vec<(usize, usize)>>,
    directions: Vec<(usize, usize, i8)>,
    counts: Vec<Option<usize>>,
    parities: Vec<Option<ChiralParity>>,
}

impl Parser {
    fn connect(
        &mut self,
        a: usize,
        b: usize,
        link: Option<Link>,
        slots: [usize; 2],
    ) -> Result<(), Error> {
        let link = link.unwrap_or(Link {
            order: if self.graph.atoms[a].aromatic && self.graph.atoms[b].aromatic {
                Order::Aromatic
            } else {
                Order::Single
            },
            direction: 0,
        });
        self.graph.connect(a, b, link.order)?;
        self.visits[a].push((slots[0], b));
        self.visits[b].push((slots[1], a));
        if link.direction != 0 {
            self.directions.push((a, b, link.direction));
        }
        Ok(())
    }
    fn finish(mut self) -> Result<Graph, Error> {
        self.graph.expand(&self.counts)?;
        for (i, &parity) in self.parities.iter().enumerate() {
            let Some(parity) = parity else { continue };
            self.visits[i].sort_unstable();
            let mut frame: Vec<_> = self.visits[i].iter().map(|e| e.1).collect();
            if self.counts[i] == Some(1) {
                let h = self.graph.adj[i].last().unwrap().0;
                frame.insert(if i == 0 { 0 } else { 1 }, h);
            }
            self.graph.tetra(i, frame, parity)?;
        }
        let classes = self.graph.classes();
        let mut used = vec![false; self.directions.len()];
        for edge in self
            .graph
            .bonds
            .clone()
            .into_iter()
            .filter(|e| e.order == Order::Double)
        {
            if self
                .graph
                .alkene_substituents(edge.a, edge.b, &classes)
                .is_none()
            {
                continue;
            }
            let mut side = |i| -> Result<Option<(usize, i8)>, Error> {
                let mut result = None;
                for (k, &(a, b, sign)) in self.directions.iter().enumerate() {
                    let mark = if i == a {
                        (b, sign)
                    } else if i == b {
                        (a, -sign)
                    } else {
                        continue;
                    };
                    if let Some((_, first)) = result {
                        if first == mark.1 {
                            return Err(Error::Input("conflicting alkene directions"));
                        }
                    } else {
                        result = Some(mark);
                    }
                    used[k] = true;
                }
                Ok(result)
            };
            match (side(edge.a)?, side(edge.b)?) {
                (Some((left, l)), Some((right, r))) => {
                    self.graph.alkene(edge.a, edge.b, left, right, l != r)
                }
                (None, None) => {}
                _ => return Err(Error::Input("incomplete alkene direction")),
            }
        }
        if used.contains(&false) {
            return Err(Error::Input("direction without double bond"));
        }
        self.graph.finish()?;
        Ok(self.graph)
    }
}

/// Parse one connected SMILES. Partial directional labels and unresolved
/// stereogenic alkenes or tetrahedral carbons are rejected.
pub fn parse_smiles(input: &str) -> Result<Graph, Error> {
    if input.len() > 64 * MAX_DG_ATOMS || !input.is_ascii() {
        return Err(Error::Input("oversized or non-ASCII SMILES"));
    }
    let mut p = Parser {
        graph: Graph::new(),
        visits: vec![],
        directions: vec![],
        counts: vec![],
        parities: vec![],
    };
    let mut bytes = input.as_bytes();
    let mut current = None;
    let mut branches = Vec::new();
    let mut rings: BTreeMap<u8, (usize, Option<Link>, usize)> = BTreeMap::new();
    let mut pending = None;
    let mut branch_start = false;
    while let Some(&token) = bytes.first() {
        let at = input.len() - bytes.len();
        match token {
            b'(' => {
                if pending.is_some() || branch_start {
                    return Err(Error::Input("misplaced branch"));
                }
                branches.push(current.ok_or(Error::Input("branch missing parent"))?);
                branch_start = true;
            }
            b')' => {
                if pending.is_some() || branch_start {
                    return Err(Error::Input("empty or incomplete branch"));
                }
                current = Some(
                    branches
                        .pop()
                        .ok_or(Error::Input("unmatched branch close"))?,
                );
            }
            b'-' | b'=' | b'#' | b':' | b'/' | b'\\' => {
                if current.is_none() || pending.is_some() {
                    return Err(Error::Input("misplaced bond"));
                }
                pending = Some(Link {
                    order: match token {
                        b'=' => Order::Double,
                        b'#' => Order::Triple,
                        b':' => Order::Aromatic,
                        _ => Order::Single,
                    },
                    direction: match token {
                        b'/' => 1,
                        b'\\' => -1,
                        _ => 0,
                    },
                });
            }
            b'0'..=b'9' | b'%' => {
                if branch_start {
                    return Err(Error::Input("branch must start with atom"));
                }
                let b = current.ok_or(Error::Input("ring missing endpoint"))?;
                let digit = if token == b'%' {
                    if bytes.len() < 3 || !bytes[1..3].iter().all(u8::is_ascii_digit) {
                        return Err(Error::Input("expected two ring digits"));
                    }
                    let digit = 10 * (bytes[1] - b'0') + bytes[2] - b'0';
                    bytes = &bytes[2..];
                    digit
                } else {
                    token - b'0'
                };
                if let Some((a, opening, slot)) = rings.remove(&digit) {
                    let closing = pending.take().map(|l: Link| Link {
                        direction: -l.direction,
                        ..l
                    });
                    if opening.is_some() && closing.is_some() && opening != closing {
                        return Err(Error::Input("conflicting closure bonds"));
                    }
                    p.connect(a, b, opening.or(closing), [slot, at])?;
                } else {
                    rings.insert(digit, (b, pending.take(), at));
                }
            }
            _ => {
                let t = atom(&mut bytes, p.graph.atoms.len())?;
                let b = p.graph.add_atom(t.atom)?;
                p.counts.push(t.hydrogens);
                p.parities.push(t.parity);
                p.visits.push(vec![]);
                if let Some(a) = current {
                    p.connect(a, b, pending.take(), [at, at])?;
                }
                current = Some(b);
                branch_start = false;
                continue;
            }
        }
        bytes = &bytes[1..];
    }
    if !branches.is_empty() || !rings.is_empty() || pending.is_some() {
        return Err(Error::Input("incomplete SMILES"));
    }
    p.finish()
}
