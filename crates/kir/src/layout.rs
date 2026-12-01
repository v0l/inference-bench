use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Nest {
    Leaf(u64),
    Tuple(Vec<Nest>),
}

impl Nest {
    fn flatten(&self, out: &mut Vec<u64>) {
        match self {
            Nest::Leaf(v) => out.push(*v),
            Nest::Tuple(t) => t.iter().for_each(|n| n.flatten(out)),
        }
    }

    fn same_shape(&self, other: &Nest) -> bool {
        match (self, other) {
            (Nest::Leaf(_), Nest::Leaf(_)) => true,
            (Nest::Tuple(a), Nest::Tuple(b)) => a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.same_shape(y)),
            _ => false,
        }
    }

    fn size(&self) -> u64 {
        match self {
            Nest::Leaf(v) => *v,
            Nest::Tuple(t) => t.iter().map(Nest::size).product(),
        }
    }
}

impl fmt::Display for Nest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Nest::Leaf(v) => write!(f, "{v}"),
            Nest::Tuple(t) => {
                f.write_str("(")?;
                for (i, n) in t.iter().enumerate() {
                    if i > 0 {
                        f.write_str(",")?;
                    }
                    write!(f, "{n}")?;
                }
                f.write_str(")")
            }
        }
    }
}

pub fn leaf(v: u64) -> Nest {
    Nest::Leaf(v)
}

pub fn tuple(v: Vec<Nest>) -> Nest {
    Nest::Tuple(v)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Term {
    pub coeff: u64,
    pub coord: String,
}

impl Term {
    pub fn one(coord: &str) -> Term {
        Term { coeff: 1, coord: coord.to_string() }
    }

    pub fn by(coeff: u64, coord: &str) -> Term {
        Term { coeff, coord: coord.to_string() }
    }

    pub fn times(coord: &str, coeff: u64) -> Term {
        Term { coeff, coord: format!("{coord} * {coeff}") }
    }

    fn render(&self, dialect: Dialect) -> String {
        let u = if dialect == Dialect::Wgsl { "u" } else { "" };
        if self.coeff == 1 {
            return format!("{}{u}", self.coord);
        }
        if self.coord.contains(" * ") {
            return self.coord.clone();
        }
        format!("{}{u} * {}{u}", self.coeff, self.coord)
    }
}

pub fn offset(dialect: Dialect, terms: &[Term]) -> String {
    let parts: Vec<String> = terms.iter().map(|t| t.render(dialect)).collect();
    parts.join(" + ")
}

pub fn named(v: u64, names: &[(u64, &str)]) -> String {
    names
        .iter()
        .find(|(n, _)| *n == v)
        .map(|(_, s)| s.to_string())
        .unwrap_or_else(|| v.to_string())
}

pub fn addr_chain(dialect: Dialect, base: &str, steps: &[(&str, &str)]) -> String {
    let (cast, suf) = match dialect {
        Dialect::Cuda => ("(size_t)", ""),
        Dialect::Wgsl => ("", "u"),
        Dialect::Msl => ("(ulong)", ""),
    };
    let mut cur = format!("{cast}{base} * {}{suf} + {}{suf}", steps[0].0, steps[0].1);
    for (f, t) in &steps[1..] {
        cur = format!("({cur}) * {f}{suf} + {t}{suf}");
    }
    format!("({cur})")
}

pub fn addr_regions(dialect: Dialect, count: &str, first: &str, second: &str, coord: &str, indent: usize) -> String {
    let (cast, pad) = match dialect {
        Dialect::Cuda => ("(size_t)", " ".repeat(indent)),
        Dialect::Wgsl => ("", "\n".to_string()),
        Dialect::Msl => ("(ulong)", " ".repeat(indent)),
    };
    format!(
        "{coord} < {count} ? {cast}{coord} * {first}\n{pad}: {count} * {first} + {cast}({coord} - {count}) * {second}"
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialect {
    Cuda,
    Wgsl,
    Msl,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub shape: Nest,
    pub stride: Nest,
}

impl Layout {
    pub fn new(shape: Nest, stride: Nest) -> Result<Layout, String> {
        if !shape.same_shape(&stride) {
            return Err(format!("shape {shape} and stride {stride} are not congruent"));
        }
        let mut dims = Vec::new();
        shape.flatten(&mut dims);
        if dims.contains(&0) {
            return Err(format!("shape {shape} has a zero mode"));
        }
        Ok(Layout { shape, stride })
    }

    pub fn flat(shape: &[u64], stride: &[u64]) -> Result<Layout, String> {
        if shape.len() != stride.len() {
            return Err("shape and stride differ in rank".into());
        }
        Layout::new(
            tuple(shape.iter().map(|v| leaf(*v)).collect()),
            tuple(stride.iter().map(|v| leaf(*v)).collect()),
        )
    }

    pub fn row_major(shape: &[u64]) -> Result<Layout, String> {
        let mut stride = vec![1u64; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            stride[i] = stride[i + 1] * shape[i + 1];
        }
        Layout::flat(shape, &stride)
    }

    pub fn col_major(shape: &[u64]) -> Result<Layout, String> {
        let mut stride = vec![1u64; shape.len()];
        for i in 1..shape.len() {
            stride[i] = stride[i - 1] * shape[i - 1];
        }
        Layout::flat(shape, &stride)
    }

    pub fn size(&self) -> u64 {
        self.shape.size()
    }

    pub fn leaves(&self) -> Vec<(u64, u64)> {
        let (mut s, mut d) = (Vec::new(), Vec::new());
        self.shape.flatten(&mut s);
        self.stride.flatten(&mut d);
        s.into_iter().zip(d).collect()
    }

    pub fn cosize(&self) -> u64 {
        1 + self.leaves().iter().map(|(s, d)| (s - 1) * d).sum::<u64>()
    }

    pub fn rank(&self) -> usize {
        match &self.shape {
            Nest::Leaf(_) => 1,
            Nest::Tuple(t) => t.len(),
        }
    }

    pub fn mode(&self, i: usize) -> Option<Layout> {
        match (&self.shape, &self.stride) {
            (Nest::Tuple(s), Nest::Tuple(d)) => Some(Layout { shape: s.get(i)?.clone(), stride: d.get(i)?.clone() }),
            (s @ Nest::Leaf(_), d) if i == 0 => Some(Layout { shape: s.clone(), stride: d.clone() }),
            _ => None,
        }
    }

    pub fn offset(&self, index: u64) -> u64 {
        let mut rest = index;
        let mut off = 0;
        for (s, d) in self.leaves() {
            off += (rest % s) * d;
            rest /= s;
        }
        off
    }

    pub fn coalesce(&self) -> Layout {
        let mut out: Vec<(u64, u64)> = Vec::new();
        for (s, d) in self.leaves() {
            if s == 1 {
                continue;
            }
            match out.last_mut() {
                Some((ps, pd)) if *pd * *ps == d => *ps *= s,
                _ => out.push((s, d)),
            }
        }
        if out.is_empty() {
            return Layout { shape: leaf(1), stride: leaf(0) };
        }
        if out.len() == 1 {
            return Layout { shape: leaf(out[0].0), stride: leaf(out[0].1) };
        }
        Layout {
            shape: tuple(out.iter().map(|(s, _)| leaf(*s)).collect()),
            stride: tuple(out.iter().map(|(_, d)| leaf(*d)).collect()),
        }
    }

    pub fn compose(&self, inner: &Layout) -> Result<Layout, String> {
        let outer = self.coalesce();
        let (os, od) = match (&outer.shape, &outer.stride) {
            (Nest::Leaf(s), Nest::Leaf(d)) => (*s, *d),
            _ => return Err("composition needs a layout that coalesces to one mode".into()),
        };
        let mut out = Vec::new();
        for (s, d) in inner.leaves() {
            if (s - 1) * d >= os {
                return Err(format!("inner layout reaches {} but the outer has {os} elements", (s - 1) * d));
            }
            out.push((s, d * od));
        }
        Layout::flat(&out.iter().map(|x| x.0).collect::<Vec<_>>(), &out.iter().map(|x| x.1).collect::<Vec<_>>())
    }

    pub fn at(&self, coords: &[u64]) -> Result<u64, String> {
        if coords.len() != self.rank() {
            return Err(format!("layout {self} has rank {}, not {}", self.rank(), coords.len()));
        }
        Ok(coords.iter().enumerate().map(|(i, c)| self.mode(i).expect("rank checked").offset(*c)).sum())
    }

    fn single(&self, what: &str) -> Result<(u64, u64), String> {
        match self.coalesce().leaves().as_slice() {
            [one] => Ok(*one),
            _ => Err(format!("{what} needs a mode that coalesces to one leaf, not {self}")),
        }
    }

    pub fn divide(&self, tiler: &[u64]) -> Result<Layout, String> {
        if tiler.len() != self.rank() {
            return Err(format!("layout {self} has rank {}, the tiler {}", self.rank(), tiler.len()));
        }
        let mut shapes = Vec::new();
        let mut strides = Vec::new();
        for (i, &t) in tiler.iter().enumerate() {
            let (s, d) = self.mode(i).expect("rank checked").single("divide")?;
            if t == 0 || !s.is_multiple_of(t) {
                return Err(format!("a tile of {t} does not divide mode {i} of {self}"));
            }
            shapes.push(tuple(vec![leaf(t), leaf(s / t)]));
            strides.push(tuple(vec![leaf(d), leaf(t * d)]));
        }
        if shapes.len() == 1 && matches!(self.shape, Nest::Leaf(_)) {
            return Layout::new(shapes.remove(0), strides.remove(0));
        }
        Layout::new(tuple(shapes), tuple(strides))
    }

    pub fn partition(&self, threads: u64, per: u64) -> Result<Layout, String> {
        let (s, d) = self.single("partition")?;
        let tile = threads * per;
        if tile == 0 || !s.is_multiple_of(tile) {
            return Err(format!("{threads} threads of {per} values do not tile {self}"));
        }
        Layout::new(tuple(vec![leaf(threads), tuple(vec![leaf(per), leaf(s / tile)])]), tuple(vec![leaf(per * d), tuple(vec![leaf(d), leaf(tile * d)])]))
    }

    pub fn expr(&self, coords: &[&str], dialect: Dialect) -> Result<String, String> {
        if coords.len() != self.rank() {
            return Err(format!("layout rank {} needs {} coordinate names", self.rank(), self.rank()));
        }
        let u = match dialect {
            Dialect::Cuda | Dialect::Msl => "",
            Dialect::Wgsl => "u",
        };
        let mut terms = Vec::new();
        for (i, name) in coords.iter().enumerate() {
            let mode = self.mode(i).expect("rank checked");
            if let Ok(n) = name.parse::<u64>() {
                let (s, d) = mode.leaves().first().copied().unwrap_or((1, 0));
                if mode.leaves().len() != 1 || n >= s {
                    return Err(format!("constant coordinate {n} needs a single mode that holds it"));
                }
                if n * d != 0 {
                    terms.push(format!("{}{u}", n * d));
                }
                continue;
            }
            let mut div = 1u64;
            let leaves = mode.leaves();
            let count = leaves.len();
            for (j, (s, d)) in leaves.into_iter().enumerate() {
                if s > 1 && d != 0 {
                    let mut v = (*name).to_string();
                    if div > 1 {
                        v = format!("({v} / {div}{u})");
                    }
                    if j + 1 < count {
                        v = format!("({v} % {s}{u})");
                    }
                    terms.push(if d == 1 { v } else { format!("{v} * {d}{u}") });
                }
                div *= s;
            }
        }
        if terms.is_empty() {
            return Ok(format!("0{u}"));
        }
        Ok(terms.join(" + "))
    }
}

impl fmt::Display for Layout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.shape, self.stride)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn divide_splits_each_mode_into_tile_and_rest() {
        let l = Layout::row_major(&[16, 8]).unwrap();
        let d = l.divide(&[4, 8]).unwrap();
        assert_eq!(d.to_string(), "((4,4),(8,1)):((8,32),(1,8))");
        assert_eq!(d.size(), l.size());
        for r in 0..16 {
            for c in 0..8 {
                assert_eq!(d.at(&[r, c]).unwrap(), l.at(&[r, c]).unwrap());
            }
        }
        let flat = Layout::new(leaf(256), leaf(1)).unwrap().divide(&[32]).unwrap();
        assert_eq!(flat.to_string(), "(32,8):(1,32)");
        assert!(l.divide(&[3, 8]).unwrap_err().contains("does not divide"));
        assert!(l.divide(&[4]).is_err());
    }

    #[test]
    fn partition_maps_threads_to_strided_runs() {
        let k = Layout::new(leaf(1024), leaf(1)).unwrap();
        let p = k.partition(32, 8).unwrap();
        assert_eq!(p.to_string(), "(32,(8,4)):(8,(1,256))");
        let mut seen = vec![false; 1024];
        for lane in 0..32 {
            for i in 0..32 {
                let off = p.at(&[lane, i]).unwrap();
                assert_eq!(off, lane * 8 + i % 8 + (i / 8) * 256);
                assert!(!seen[off as usize]);
                seen[off as usize] = true;
            }
        }
        assert!(seen.iter().all(|s| *s));
        assert!(k.partition(32, 3).unwrap_err().contains("do not tile"));
        assert!(Layout::col_major(&[4, 4]).unwrap().partition(4, 1).is_ok());
        assert!(Layout::flat(&[4, 4], &[1, 8]).unwrap().partition(4, 1).is_err());
    }
}
