//! First-order forward differentiation of local feature coordinates. Rigid
//! receptor scalars have an empty derivative. Each entry is a full Cartesian
//! gradient with respect to one participating ligand atom.
use fd_core::Vec3;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Scalar {
    pub value: f64,
    pub gradient: BTreeMap<usize, Vec3>,
}

impl Scalar {
    pub fn constant(value: f64) -> Self {
        Self {
            value,
            gradient: BTreeMap::new(),
        }
    }

    fn linear(&self, rhs: &Self, value: f64, a: f64, b: f64) -> Self {
        let mut out = self.map(value, a);
        if b != 0.0 {
            for (&atom, &d) in &rhs.gradient {
                let entry = out.gradient.entry(atom).or_default();
                *entry = *entry + d * b;
            }
        }
        out
    }

    pub fn map(&self, value: f64, derivative: f64) -> Self {
        let mut out = Self::constant(value);
        if derivative != 0.0 {
            out.gradient
                .extend(self.gradient.iter().map(|(&i, &d)| (i, d * derivative)));
        }
        out
    }

    pub fn add(&self, rhs: &Self) -> Self {
        self.linear(rhs, self.value + rhs.value, 1., 1.)
    }
    pub fn sub(&self, rhs: &Self) -> Self {
        self.linear(rhs, self.value - rhs.value, 1., -1.)
    }
    pub fn mul(&self, rhs: &Self) -> Self {
        self.linear(rhs, self.value * rhs.value, rhs.value, self.value)
    }
    pub fn scale(&self, k: f64) -> Self {
        self.map(self.value * k, k)
    }
    pub fn complement(&self) -> Self {
        self.map(1. - self.value, -1.)
    }
    pub fn union(&self, next: &Self) -> Self {
        self.linear(
            next,
            self.value + (1. - self.value) * next.value,
            1. - next.value,
            1. - self.value,
        )
    }
}

pub(super) type Vector = [Scalar; 3];

pub(super) fn point(p: Vec3, atom: Option<usize>) -> Vector {
    let axes = [
        Vec3::new(1., 0., 0.),
        Vec3::new(0., 1., 0.),
        Vec3::new(0., 0., 1.),
    ];
    std::array::from_fn(|i| {
        let mut v = Scalar::constant([p.x, p.y, p.z][i]);
        if let Some(index) = atom {
            v.gradient.insert(index, axes[i]);
        }
        v
    })
}
pub(super) fn sub(a: &Vector, b: &Vector) -> Vector {
    std::array::from_fn(|i| a[i].sub(&b[i]))
}
pub(super) fn add(a: &Vector, b: &Vector) -> Vector {
    std::array::from_fn(|i| a[i].add(&b[i]))
}
pub(super) fn dot(a: &Vector, b: &Vector) -> Scalar {
    a[0].mul(&b[0]).add(&a[1].mul(&b[1])).add(&a[2].mul(&b[2]))
}
pub(super) fn cross(a: &Vector, b: &Vector) -> Vector {
    std::array::from_fn(|i| {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        a[j].mul(&b[k]).sub(&a[k].mul(&b[j]))
    })
}
pub(super) fn norm(a: &Vector) -> Scalar {
    let length = a[0].value.hypot(a[1].value).hypot(a[2].value);
    if length == 0. {
        return Scalar::constant(0.);
    }
    let mut magnitude = Scalar::constant(0.);
    for v in a {
        magnitude = magnitude.add(&v.scale(v.value / length));
    }
    magnitude.value = length;
    magnitude
}
pub(super) fn unit(a: &Vector, length: &Scalar) -> Vector {
    if length.value == 0. {
        return point(Vec3::ZERO, None);
    }
    std::array::from_fn(|i| {
        let u = a[i].value / length.value;
        a[i].linear(length, u, 1. / length.value, -u / length.value)
    })
}
