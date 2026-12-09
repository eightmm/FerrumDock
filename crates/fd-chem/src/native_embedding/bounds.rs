use super::{Error, Graph, MAX_DG_ATOMS};
use crate::gateway::DeclaredBondOrder as Order;
use crate::stereo::BondStereo;

/// Symmetric pair-distance intervals in angstroms, including a zero diagonal.
#[derive(Clone, Debug)]
pub struct DistanceBounds {
    pub(super) n: usize,
    pub(super) lower: Vec<f64>,
    pub(super) upper: Vec<f64>,
}

impl DistanceBounds {
    pub fn new(n: usize, diameter: f64) -> Result<Self, Error> {
        if n == 0 || n > MAX_DG_ATOMS || !diameter.is_finite() || diameter <= 0.0 {
            return Err(Error::Bounds("invalid distance matrix size or diameter"));
        }
        let mut upper = vec![diameter; n * n];
        for i in 0..n {
            upper[i * n + i] = 0.0;
        }
        Ok(Self {
            n,
            lower: vec![0.0; n * n],
            upper,
        })
    }
    pub fn interval(&self, i: usize, j: usize) -> Option<(f64, f64)> {
        if i >= self.n || j >= self.n {
            return None;
        }
        let k = i * self.n + j;
        Some((self.lower[k], self.upper[k]))
    }
    pub fn constrain(&mut self, i: usize, j: usize, lo: f64, hi: f64) -> Result<(), Error> {
        let (a, b) = self
            .interval(i, j)
            .ok_or(Error::Bounds("pair index out of range"))?;
        if !lo.is_finite() || !hi.is_finite() || lo < 0.0 || lo.max(a) > hi.min(b) {
            return Err(Error::Bounds("empty or nonfinite distance interval"));
        }
        for k in [i * self.n + j, j * self.n + i] {
            self.lower[k] = a.max(lo);
            self.upper[k] = b.min(hi);
        }
        Ok(())
    }
    /// Close upper bounds by shortest paths. Propagate each original lower
    /// bound L(a,b) to i,j as L(a,b) - U(a,i) - U(b,j). Two max-plus
    /// products compute this exact reverse-triangle closure in cubic time.
    pub fn smooth(mut self) -> Result<Self, Error> {
        let n = self.n;
        for k in 0..n {
            for i in 0..n {
                for j in 0..i {
                    let upper = self.upper[i * n + k] + self.upper[k * n + j];
                    if !upper.is_finite() {
                        return Err(Error::Bounds("triangle upper bound overflow"));
                    }
                    let v = upper.min(self.upper[i * n + j]);
                    self.upper[i * n + j] = v;
                    self.upper[j * n + i] = v;
                }
            }
        }
        let mut partial = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                partial[i * n + j] = (0..n)
                    .map(|a| self.lower[a * n + j] - self.upper[i * n + a])
                    .fold(0.0, f64::max);
            }
        }
        for i in 0..n {
            for j in 0..=i {
                let lo = (0..n)
                    .map(|b| partial[i * n + b] - self.upper[b * n + j])
                    .fold(0.0, f64::max);
                if lo > self.upper[i * n + j] {
                    return Err(Error::Bounds("triangle closure gives inconsistent bounds"));
                }
                self.lower[i * n + j] = lo;
                self.lower[j * n + i] = lo;
            }
        }
        Ok(self)
    }
}

fn radii(element: &str) -> (f64, f64) {
    match element {
        "H" => (0.31, 1.20),
        "B" => (0.84, 1.92),
        "C" => (0.76, 1.70),
        "N" => (0.71, 1.55),
        "O" => (0.66, 1.52),
        "F" => (0.57, 1.47),
        "P" => (1.07, 1.80),
        "S" => (1.05, 1.80),
        "Cl" => (1.02, 1.75),
        "Br" => (1.20, 1.85),
        "I" => (1.39, 1.98),
        _ => unreachable!("validated element"),
    }
}

fn length(g: &Graph, a: usize, b: usize, order: Order) -> f64 {
    let (ea, eb) = (g.atoms[a].element, g.atoms[b].element);
    let radii = radii(ea).0 + radii(eb).0;
    match order {
        Order::Single if ea == "H" && eb == "H" => 0.74,
        Order::Single => radii,
        Order::Aromatic => radii - 0.12,
        Order::Double => radii - 0.18,
        Order::Triple => radii - 0.31,
    }
}

impl Graph {
    fn unsaturated(&self, i: usize) -> bool {
        self.adj[i].iter().any(|e| e.1 != Order::Single)
    }
    fn amide(&self, a: usize, b: usize) -> bool {
        self.atoms[a].element == "N"
            && self.atoms[b].element == "C"
            && self.adj[b]
                .iter()
                .any(|&(j, o)| o == Order::Double && self.atoms[j].element == "O")
    }
    pub(super) fn planar_link(&self, a: usize, b: usize, o: Order) -> bool {
        let alkene_end = |i: usize| {
            self.atoms[i].element == "C"
                && self.adj[i]
                    .iter()
                    .any(|&(j, order)| order == Order::Double && self.atoms[j].element == "C")
        };
        matches!(o, Order::Aromatic | Order::Double)
            || self.amide(a, b)
            || self.amide(b, a)
            || (o == Order::Single && alkene_end(a) && alkene_end(b))
    }
    pub(super) fn trigonal(&self, i: usize) -> bool {
        self.adj[i].len() == 3
            && (self.unsaturated(i)
                || self.atoms[i].element == "B"
                || (self.atoms[i].element == "C" && self.atoms[i].formal_charge == 1)
                || self.adj[i].iter().any(|e| self.amide(i, e.0)))
    }
    fn angle(&self, i: usize) -> f64 {
        if self.adj[i].iter().any(|e| e.1 == Order::Triple)
            || self.adj[i].iter().filter(|e| e.1 == Order::Double).count() == 2
        {
            180.0
        } else if self.trigonal(i) || self.atoms[i].aromatic {
            120.0
        } else {
            match self.atoms[i].element {
                "O" => 104.5,
                "S" => 96.0,
                "N" => 107.0,
                _ => 109.47,
            }
        }
    }
}

/// Build and smooth the experimental DG geometry profile. Nonbonded floors
/// apply to graph distances of three or more. Small-ring internal angles use
/// the shortest alternate path around the angle vertex.
pub fn distance_bounds(g: &Graph) -> Result<DistanceBounds, Error> {
    let n = g.atoms.len();
    let diameter = 4.0 * n as f64;
    let mut bounds = DistanceBounds::new(n, diameter)?;
    let hops: Vec<_> = (0..n).map(|i| g.hops(i, None, None, false)).collect();
    for (i, row) in hops.iter().enumerate() {
        for (j, &h) in row[..i].iter().enumerate() {
            if h >= 3 {
                let scale = if h == 3 { 0.70 } else { 0.83 };
                let floor = scale * (radii(g.atoms[i].element).1 + radii(g.atoms[j].element).1);
                bounds.constrain(i, j, floor, diameter)?;
            }
        }
    }
    for e in &g.bonds {
        let r = length(g, e.a, e.b, e.order);
        bounds.constrain(e.a, e.b, r - 0.018, r + 0.018)?;
    }
    // Angles are keyed by (end, vertex, end) for reuse in the 1–4 geometry.
    let mut angles = std::collections::BTreeMap::new();
    for (i, edges) in g.adj.iter().enumerate() {
        for (idx, &(j, oj)) in edges.iter().enumerate() {
            let around = g.hops(j, Some(i), None, false);
            for &(k, ok) in &edges[..idx] {
                let base = g.angle(i);
                let theta = match around[k] {
                    1 => 60.0,
                    2 => 90.0,
                    3 => 108.0,
                    _ => base,
                };
                let (r, s) = (length(g, i, j, oj), length(g, i, k, ok));
                let end_distance = |deg: f64| {
                    (r * r + s * s - 2.0 * r * s * deg.to_radians().cos())
                        .max(0.0)
                        .sqrt()
                };
                if hops[j][k] == 2 {
                    // Exocyclic substituents on compressed rings need more angular freedom.
                    let slack = if base < 115.0 { 8.0 } else { 4.0 };
                    bounds.constrain(
                        j,
                        k,
                        (end_distance(theta - slack) - 0.035).max(0.0),
                        end_distance((theta + slack).min(180.0)) + 0.035,
                    )?;
                }
                angles.insert((j, i, k), theta.to_radians());
                angles.insert((k, i, j), theta.to_radians());
            }
        }
    }
    for e in &g.bonds {
        let (a, b) = (e.a, e.b);
        let stereo = g
            .stereo
            .double_bonds
            .iter()
            .find(|d| d.atom_a == a && d.atom_b == b);
        let refs = if let Some(s) = stereo {
            Some((
                s.ref_a.unwrap(),
                s.ref_b.unwrap(),
                s.stereo == BondStereo::Trans,
            ))
        } else if e.order == Order::Aromatic {
            g.ring_refs(a, b, true)
                .map(|(left, right, _)| (left, right, false))
        } else {
            None
        };
        let ring = g.hops(a, None, Some((a, b)), false)[b] != usize::MAX;
        for &(i, oi) in &g.adj[a] {
            for &(j, oj) in &g.adj[b] {
                if i == b || j == a || hops[i][j] != 3 {
                    continue;
                }
                let (u, v) = (angles[&(i, a, b)], angles[&(a, b, j)]);
                let (l, r) = (length(g, i, a, oi), length(g, b, j, oj));
                // Project onto the central bond axis; phi=0 places substituents cis.
                let axial = length(g, a, b, e.order) - l * u.cos() - r * v.cos();
                let (p, q) = (l * u.sin(), r * v.sin());
                let d = |cos_phi: f64| {
                    (axial * axial + p * p + q * q - 2.0 * p * q * cos_phi)
                        .max(0.0)
                        .sqrt()
                };
                let (low_cos, high_cos) = if let Some((left, right, opposite)) = refs {
                    let trans = opposite ^ (left != i) ^ (right != j);
                    if trans {
                        (-1.0, -0.97)
                    } else {
                        (0.97, 1.0)
                    }
                } else if !ring
                    && e.order == Order::Single
                    && !g.unsaturated(a)
                    && !g.unsaturated(b)
                {
                    (-1.0, 0.85) // allow staggered minima, exclude close syn-eclipsed contacts
                } else {
                    (-1.0, 1.0)
                };
                let slack = if e.order == Order::Aromatic {
                    0.10
                } else {
                    0.28
                };
                bounds.constrain(i, j, (d(high_cos) - slack).max(0.0), d(low_cos) + slack)?;
            }
        }
    }
    bounds.smooth()
}
