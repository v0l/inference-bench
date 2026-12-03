use crate::{Language, Target, fnv};

pub const KERNEL: &str = "block_dequant_bf16";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Elem {
    E2m1,
    E4m3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scale {
    E8m0,
    E4m3,
}

impl Elem {
    pub fn bits(self) -> u32 {
        match self {
            Elem::E2m1 => 4,
            Elem::E4m3 => 8,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Elem::E2m1 => "e2m1",
            Elem::E4m3 => "e4m3",
        }
    }
}

impl Scale {
    fn label(self) -> &'static str {
        match self {
            Scale::E8m0 => "e8m0",
            Scale::E4m3 => "e4m3",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockDequant {
    pub target: Target,
    pub elem: Elem,
    pub scale: Scale,
    pub group: u32,
    pub threads: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Launch {
    pub grid: u32,
    pub threads: u32,
}

impl BlockDequant {
    pub fn new(t: &Target, elem: Elem, scale: Scale, group: u32) -> Result<BlockDequant, String> {
        let k = BlockDequant { target: *t, elem, scale, group, threads: 256 };
        k.validate()?;
        Ok(k)
    }

    pub fn validate(&self) -> Result<(), String> {
        let t = &self.target;
        if t.language != Language::Cuda {
            return Err(format!("block dequant {} has no {:?} lowering", self.label(), t.language));
        }
        if self.group == 0 || !(self.group * self.elem.bits()).is_multiple_of(8) {
            return Err(format!("block dequant {}: a group of {} does not fill whole bytes", self.label(), self.group));
        }
        if self.threads > t.max_threads || !self.threads.is_multiple_of(t.warp_size) {
            return Err(format!("block dequant {}: {} threads does not fit the target", self.label(), self.threads));
        }
        Ok(())
    }

    pub fn name(&self) -> &'static str {
        KERNEL
    }

    fn label(&self) -> String {
        format!("{} {} g{}", self.elem.label(), self.scale.label(), self.group)
    }

    pub fn group_bytes(&self) -> u32 {
        self.group * self.elem.bits() / 8
    }

    pub fn launch(&self, groups: usize) -> Launch {
        Launch { grid: groups.div_ceil(self.threads as usize).max(1) as u32, threads: self.threads }
    }

    pub fn describe(&self) -> String {
        format!("{}\nblock dequant elem={:?} scale={:?} group={} threads={}", self.target.describe(), self.elem, self.scale, self.group, self.threads)
    }

    pub fn hash(&self) -> String {
        fnv(self.describe().bytes())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Pack {
    Lsb,
    Awq,
}

const AWQ_SLOT: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Affine {
    pub bits: u8,
    pub group: u16,
    pub scale: crate::Scalar,
    pub bias: Option<crate::Scalar>,
    pub order: Pack,
}

pub fn scalar_bytes(ty: crate::Scalar) -> Option<usize> {
    match ty {
        crate::Scalar::F32 => Some(4),
        crate::Scalar::Bf16 | crate::Scalar::F16 => Some(2),
        _ => None,
    }
}

pub fn scalar_at(ty: crate::Scalar, bytes: &[u8], i: usize) -> f32 {
    match ty {
        crate::Scalar::F32 => f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()),
        crate::Scalar::Bf16 => f32::from_bits((u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]) as u32) << 16),
        crate::Scalar::F16 => f16_to_f32(u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]])),
        _ => f32::NAN,
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, m) => {
            let shift = m.leading_zeros() - 21;
            sign | ((113 - shift) << 23) | (((m << shift) & 0x3ff) << 13)
        }
        (31, 0) => sign | 0x7f80_0000,
        (31, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

impl Affine {
    pub fn mlx(bits: u8, group: u16, scale: crate::Scalar) -> Affine {
        Affine { bits, group, scale, bias: Some(scale), order: Pack::Lsb }
    }

    pub fn validate(&self, k: usize) -> Result<(), String> {
        if ![2, 3, 4, 5, 6, 8].contains(&self.bits) {
            return Err(format!("affine quant: {} bits is not one of 2, 3, 4, 5, 6, 8", self.bits));
        }
        if ![32, 64, 128].contains(&self.group) {
            return Err(format!("affine quant: group {} is not 32, 64 or 128", self.group));
        }
        if k == 0 || !k.is_multiple_of(self.group as usize) || !k.is_multiple_of(32) {
            return Err(format!("affine quant: k {k} is not a multiple of the group {} and of 32", self.group));
        }
        if scalar_bytes(self.scale).is_none() || self.bias.is_some_and(|b| b != self.scale) {
            return Err(format!("affine quant: scale {:?} and bias {:?} must be one float dtype", self.scale, self.bias));
        }
        if self.order == Pack::Awq && self.bits != 4 {
            return Err(format!("affine quant: the AWQ nibble order needs 4 bits, not {}", self.bits));
        }
        Ok(())
    }

    pub fn row_bytes(&self, k: usize) -> usize {
        k * self.bits as usize / 8
    }

    pub fn groups(&self, k: usize) -> usize {
        k / self.group as usize
    }

    pub fn bit_at(&self, i: usize) -> usize {
        let bits = self.bits as usize;
        match self.order {
            Pack::Lsb => i * bits,
            Pack::Awq => (i / 8 * 8 + AWQ_SLOT[i % 8]) * bits,
        }
    }

    pub fn code(&self, row: &[u8], i: usize) -> u32 {
        let bits = self.bits as usize;
        let at = self.bit_at(i);
        let mut v = 0u32;
        for b in 0..bits {
            let p = at + b;
            v |= (((row[p / 8] >> (p % 8)) & 1) as u32) << b;
        }
        v
    }

    pub fn value(&self, row: &[u8], scales: &[u8], biases: &[u8], i: usize) -> f32 {
        let g = i / self.group as usize;
        let bias = self.bias.map_or(0.0, |ty| scalar_at(ty, biases, g));
        scalar_at(self.scale, scales, g) * self.code(row, i) as f32 + bias
    }

    pub fn describe(&self) -> String {
        format!("affine bits={} group={} scale={:?} bias={:?} order={:?}", self.bits, self.group, self.scale, self.bias, self.order)
    }

    pub fn name(&self) -> String {
        let ty = match self.scale {
            crate::Scalar::F32 => "f32",
            crate::Scalar::Bf16 => "bf16",
            _ => "f16",
        };
        let order = if self.order == Pack::Awq { "awq" } else { "lsb" };
        let bias = if self.bias.is_some() { "bias" } else { "nobias" };
        format!("DecAffine_b{}_g{}_{ty}_{bias}_{order}", self.bits, self.group)
    }

    pub fn from_name(name: &str) -> Option<Affine> {
        let mut parts = name.strip_prefix("DecAffine_b")?.split('_');
        let bits: u8 = parts.next()?.parse().ok()?;
        let group: u16 = parts.next()?.strip_prefix('g')?.parse().ok()?;
        let scale = match parts.next()? {
            "f32" => crate::Scalar::F32,
            "bf16" => crate::Scalar::Bf16,
            "f16" => crate::Scalar::F16,
            _ => return None,
        };
        let bias = match parts.next()? {
            "bias" => Some(scale),
            "nobias" => None,
            _ => return None,
        };
        let order = match parts.next()? {
            "lsb" => Pack::Lsb,
            "awq" => Pack::Awq,
            _ => return None,
        };
        let a = Affine { bits, group, scale, bias, order };
        (parts.next().is_none() && a.name() == name).then_some(a)
    }

    pub fn scale_bytes(&self) -> usize {
        scalar_bytes(self.scale).unwrap_or(4)
    }

    pub fn params_per_row(&self, k: usize) -> usize {
        self.groups(k) * if self.bias.is_some() { 2 } else { 1 }
    }

    pub fn bytes_per_weight(&self) -> f64 {
        self.bits as f64 / 8.0 + (self.params_per_row(self.group as usize) * self.scale_bytes()) as f64 / self.group as f64
    }
}
