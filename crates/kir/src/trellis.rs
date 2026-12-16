use crate::fnv;

pub const TILE: usize = 16;
pub const TILE_VALUES: usize = TILE * TILE;
pub const STATE_BITS: u32 = 16;
pub const WORD_BITS: usize = 16;
pub const HADAMARD_BLOCK: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Codebook {
    #[serde(rename = "3inst")]
    ThreeInst,
    Mcg,
    Mul1,
}

pub const MARKERS: [(&str, Codebook); 2] = [("mcg", Codebook::Mcg), ("mul1", Codebook::Mul1)];
pub const ALL: [Codebook; 3] = [Codebook::ThreeInst, Codebook::Mcg, Codebook::Mul1];
pub const HEADER_HALVES: usize = 1;
const HEADER_CODEBOOK_SHIFT: u32 = 8;

const THREE_INST_MUL: u32 = 89_226_354;
const THREE_INST_ADD: u32 = 64_248_484;
const MCG_MUL: u32 = 0xCBAC_1FED;
const MUL1_MUL: u32 = 0x83DC_D12D;
const HALF_MASK: u32 = 0x8FFF_8FFF;
const HALF_XOR: u32 = 0x3B60_3B60;
const MUL1_BIAS_BITS: u16 = 0x6400;
const MUL1_SCALE_BITS: u16 = 0x1EEE;
const MUL1_OFFSET_BITS: u16 = 0xC931;

pub struct CodebookConstants {
    pub three_inst_mul: u32,
    pub three_inst_add: u32,
    pub mcg_mul: u32,
    pub mul1_mul: u32,
    pub half_mask: u32,
    pub half_xor: u32,
    pub mul1_bias: u16,
    pub mul1_scale: u16,
    pub mul1_offset: u16,
}

pub const CONSTANTS: CodebookConstants = CodebookConstants {
    three_inst_mul: THREE_INST_MUL,
    three_inst_add: THREE_INST_ADD,
    mcg_mul: MCG_MUL,
    mul1_mul: MUL1_MUL,
    half_mask: HALF_MASK,
    half_xor: HALF_XOR,
    mul1_bias: MUL1_BIAS_BITS,
    mul1_scale: MUL1_SCALE_BITS,
    mul1_offset: MUL1_OFFSET_BITS,
};

impl Codebook {
    pub fn from_marker(name: &str) -> Option<Codebook> {
        MARKERS.iter().find(|(m, _)| *m == name).map(|(_, c)| *c)
    }

    pub fn marker(self) -> Option<&'static str> {
        MARKERS.iter().find(|(_, c)| *c == self).map(|(m, _)| *m)
    }

    pub fn label(self) -> &'static str {
        match self {
            Codebook::ThreeInst => "3inst",
            Codebook::Mcg => "mcg",
            Codebook::Mul1 => "mul1",
        }
    }

    pub fn id(self) -> u16 {
        ALL.iter().position(|c| *c == self).unwrap_or(0) as u16
    }

    pub fn from_id(id: u16) -> Option<Codebook> {
        ALL.get(id as usize).copied()
    }

    pub fn value_bits(self, state: u16) -> u16 {
        let x = state as u32;
        match self {
            Codebook::ThreeInst => half_pair_sum(x.wrapping_mul(THREE_INST_MUL).wrapping_add(THREE_INST_ADD)),
            Codebook::Mcg => half_pair_sum(x.wrapping_mul(MCG_MUL)),
            Codebook::Mul1 => {
                let m = x.wrapping_mul(MUL1_MUL);
                let bytes: u32 = m.to_le_bytes().iter().map(|&b| b as u32).sum();
                let h = f16_to_f64(MUL1_BIAS_BITS.wrapping_add(bytes as u16));
                f64_to_f16(h * f16_to_f64(MUL1_SCALE_BITS) + f16_to_f64(MUL1_OFFSET_BITS))
            }
        }
    }

    pub fn value(self, state: u16) -> f32 {
        f16_to_f64(self.value_bits(state)) as f32
    }
}

fn half_pair_sum(x: u32) -> u16 {
    let x = (x & HALF_MASK) ^ HALF_XOR;
    f64_to_f16(f16_to_f64(x as u16) + f16_to_f64((x >> 16) as u16))
}

pub fn f16_to_f64(h: u16) -> f64 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let man = (h & 0x3ff) as f64;
    match exp {
        0 => sign * man * (-24f64).exp2(),
        31 if man == 0.0 => sign * f64::INFINITY,
        31 => f64::NAN,
        e => sign * (1024.0 + man) * ((e - 25) as f64).exp2(),
    }
}

pub fn f64_to_f16(v: f64) -> u16 {
    if v.is_nan() {
        return 0x7e00;
    }
    let sign: u16 = if v.is_sign_negative() { 0x8000 } else { 0 };
    let a = v.abs();
    let min_normal = (-14f64).exp2();
    let ulp = if a < min_normal { (-24f64).exp2() } else { (a.log2().floor() - 10.0).exp2() };
    let q = a / ulp;
    let r = q.floor();
    let rounded = match (q - r).partial_cmp(&0.5) {
        Some(std::cmp::Ordering::Greater) => r + 1.0,
        Some(std::cmp::Ordering::Equal) if r % 2.0 == 1.0 => r + 1.0,
        _ => r,
    } * ulp;
    let overflow = (2.0 - (-11f64).exp2()) * 15f64.exp2();
    if rounded >= overflow {
        return sign | 0x7c00;
    }
    if rounded < min_normal {
        return sign | (rounded / (-24f64).exp2()) as u16;
    }
    let e = rounded.log2().floor() as i32;
    let man = (rounded / (e as f64).exp2() - 1.0) * 1024.0;
    sign | (((e + 15) as u16) << 10) | man as u16
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Trellis {
    pub bits: u8,
    pub codebook: Codebook,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrellisShape {
    pub tiles_k: usize,
    pub tiles_n: usize,
}

impl TrellisShape {
    pub fn k(&self) -> usize {
        self.tiles_k * TILE
    }

    pub fn n(&self) -> usize {
        self.tiles_n * TILE
    }
}

impl Trellis {
    pub fn from_shape(shape: &[usize], codebook: Codebook) -> Result<(Trellis, TrellisShape), String> {
        let [tiles_k, tiles_n, words] = shape else { return Err(format!("an EXL3 trellis has three dims (k tiles, n tiles, words), not {shape:?}")) };
        let bits = words * WORD_BITS / TILE_VALUES;
        if bits * TILE_VALUES != words * WORD_BITS {
            return Err(format!("an EXL3 trellis tile of {words} words is not a whole number of bits per weight over {TILE_VALUES} weights"));
        }
        let t = Trellis { bits: u8::try_from(bits).map_err(|_| format!("{bits} bits per weight"))?, codebook };
        t.validate()?;
        let shape = TrellisShape { tiles_k: *tiles_k, tiles_n: *tiles_n };
        if !shape.k().is_multiple_of(HADAMARD_BLOCK) || !shape.n().is_multiple_of(HADAMARD_BLOCK) {
            return Err(format!("an EXL3 linear of {}x{} is not a whole number of {HADAMARD_BLOCK} wide Hadamard blocks", shape.k(), shape.n()));
        }
        Ok((t, shape))
    }

    pub fn validate(&self) -> Result<(), String> {
        let bits = self.bits as u32;
        if bits == 0 || bits > STATE_BITS {
            return Err(format!("EXL3 at {bits} bits per weight: a step must be between 1 and the {STATE_BITS} bit state"));
        }
        Ok(())
    }

    pub fn tile_words(&self) -> usize {
        TILE_VALUES * self.bits as usize / WORD_BITS
    }

    pub fn tile_bits(&self) -> usize {
        TILE_VALUES * self.bits as usize
    }

    pub fn linear_bytes(&self, k: usize, n: usize) -> u64 {
        self.tile_bytes(k, n) + scale_slot_bytes(k, n)
    }

    pub fn tile_bytes(&self, k: usize, n: usize) -> u64 {
        let tiles = (k / TILE) as u64 * (n / TILE) as u64;
        tiles * (self.tile_words() * WORD_BITS / 8) as u64
    }

    pub fn header(&self) -> u16 {
        self.bits as u16 | self.codebook.id() << HEADER_CODEBOOK_SHIFT
    }

    pub fn from_header(h: u16) -> Option<Trellis> {
        let t = Trellis { bits: (h & ((1 << HEADER_CODEBOOK_SHIFT) - 1)) as u8, codebook: Codebook::from_id(h >> HEADER_CODEBOOK_SHIFT)? };
        t.validate().ok().map(|_| t)
    }

    pub fn scale_slot(&self, suh: &[u16], svh: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(scale_slot_bytes(suh.len(), svh.len()) as usize);
        out.extend_from_slice(&self.header().to_le_bytes());
        for h in suh.iter().chain(svh) {
            out.extend_from_slice(&h.to_le_bytes());
        }
        out
    }

    pub fn state(&self, tile: &[u16], i: usize) -> u16 {
        let total = self.tile_bits();
        let end = (i + 1) * self.bits as usize;
        let mut s = 0u32;
        for b in 0..STATE_BITS as usize {
            let q = (end + total - STATE_BITS as usize + b) % total;
            let word = tile[q / 32 * 2] as u32 | (tile[q / 32 * 2 + 1] as u32) << 16;
            s = s << 1 | (word >> (31 - q % 32)) & 1;
        }
        s as u16
    }

    pub fn position(i: usize) -> (usize, usize) {
        let (lane, j) = (i / 8, i % 8);
        let r0 = (lane % 4) * 2;
        let row = r0 + [0, 1, 8, 9][j % 4];
        let col = lane / 4 + if j < 4 { 0 } else { 8 };
        (row, col)
    }

    pub fn decode_tile(&self, tile: &[u16], out: &mut [u16; TILE_VALUES]) {
        for i in 0..TILE_VALUES {
            let (r, c) = Self::position(i);
            out[r * TILE + c] = self.codebook.value_bits(self.state(tile, i));
        }
    }

    pub fn inner(&self, trellis: &[u16], shape: TrellisShape) -> Vec<u16> {
        let n = shape.n();
        let words = self.tile_words();
        let mut out = vec![0u16; shape.k() * n];
        let mut tile = [0u16; TILE_VALUES];
        for tk in 0..shape.tiles_k {
            for tn in 0..shape.tiles_n {
                let at = (tk * shape.tiles_n + tn) * words;
                self.decode_tile(&trellis[at..at + words], &mut tile);
                for r in 0..TILE {
                    let row = (tk * TILE + r) * n + tn * TILE;
                    out[row..row + TILE].copy_from_slice(&tile[r * TILE..(r + 1) * TILE]);
                }
            }
        }
        out
    }

    pub fn weight(&self, trellis: &[u16], suh: &[f32], svh: &[f32], shape: TrellisShape) -> Vec<f32> {
        let (k, n) = (shape.k(), shape.n());
        let mut w: Vec<f32> = self.inner(trellis, shape).into_iter().map(|h| f16_to_f64(h) as f32).collect();
        let mut col = vec![0f32; k];
        for c in 0..n {
            (0..k).for_each(|r| col[r] = w[r * n + c]);
            block_hadamard(&mut col);
            (0..k).for_each(|r| w[r * n + c] = col[r] * suh[r]);
        }
        for row in w.chunks_mut(n) {
            block_hadamard(row);
            row.iter_mut().zip(svh).for_each(|(v, s)| *v *= s);
        }
        w
    }

    pub fn apply(&self, inner: &[u16], suh: &[f32], svh: &[f32], x: &[f32], shape: TrellisShape) -> Vec<f32> {
        let (k, n) = (shape.k(), shape.n());
        let mut xs: Vec<f32> = x.iter().zip(suh).map(|(a, b)| a * b).collect();
        block_hadamard(&mut xs);
        let mut y = vec![0f32; n];
        for (r, xv) in xs.iter().enumerate() {
            for (yv, &h) in y.iter_mut().zip(&inner[r * n..(r + 1) * n]) {
                *yv += xv * f16_to_f64(h) as f32;
            }
        }
        block_hadamard(&mut y);
        y.iter_mut().zip(svh).for_each(|(v, s)| *v *= s);
        debug_assert_eq!(xs.len(), k);
        y
    }

    pub fn describe(&self) -> String {
        format!("exl3 trellis bits={} codebook={} tile={TILE} state={STATE_BITS} hadamard={HADAMARD_BLOCK}", self.bits, self.codebook.label())
    }

    pub fn hash(&self) -> String {
        fnv(self.describe().bytes())
    }
}

pub fn scale_slot_bytes(k: usize, n: usize) -> u64 {
    2 * (HEADER_HALVES + k + n) as u64
}

pub fn smem_floats(k: usize, warps: usize, outputs: usize) -> usize {
    k + warps * HADAMARD_BLOCK + outputs * HADAMARD_BLOCK
}

pub const LINEAR_KERNEL: &str = "trellis_linear";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrellisLinear {
    pub target: crate::Target,
    pub threads: u32,
}

impl TrellisLinear {
    pub fn new(target: &crate::Target, threads: u32) -> Result<TrellisLinear, String> {
        let k = TrellisLinear { target: *target, threads };
        k.validate()?;
        Ok(k)
    }

    pub fn validate(&self) -> Result<(), String> {
        let t = &self.target;
        if t.language != crate::Language::Cuda {
            return Err(format!("the EXL3 trellis linear has no {:?} lowering", t.language));
        }
        if self.threads == 0 || self.threads > t.max_threads || !self.threads.is_multiple_of(t.warp_size) || (self.threads as usize) < HADAMARD_BLOCK / 2 {
            return Err(format!("the EXL3 trellis linear: {} threads must be whole warps within the target's {} and cover {} butterflies", self.threads, t.max_threads, HADAMARD_BLOCK / 2));
        }
        Ok(())
    }

    pub fn warps(&self) -> usize {
        (self.threads / self.target.warp_size) as usize
    }

    pub fn smem(&self, k: usize) -> u32 {
        (smem_floats(k, self.warps(), 1) * 4) as u32
    }

    pub fn fits(&self, k: usize, n: usize) -> Result<(), String> {
        if !k.is_multiple_of(HADAMARD_BLOCK) || !n.is_multiple_of(HADAMARD_BLOCK) {
            return Err(format!("an EXL3 linear of {k}x{n} is not a whole number of {HADAMARD_BLOCK} wide Hadamard blocks"));
        }
        if self.smem(k) > self.target.smem_limit {
            return Err(format!("the EXL3 linear over {k} inputs needs {} bytes of shared memory, the device allows {}", self.smem(k), self.target.smem_limit));
        }
        Ok(())
    }

    pub fn describe(&self) -> String {
        format!("{}\ntrellis linear threads={} tile={TILE} state={STATE_BITS} hadamard={HADAMARD_BLOCK}", self.target.describe(), self.threads)
    }

    pub fn hash(&self) -> String {
        fnv(self.describe().bytes())
    }
}

pub fn block_hadamard(v: &mut [f32]) {
    let scale = (HADAMARD_BLOCK as f32).sqrt().recip();
    for block in v.chunks_mut(HADAMARD_BLOCK) {
        let mut h = 1;
        while h < block.len() {
            for start in (0..block.len()).step_by(2 * h) {
                for i in start..start + h {
                    let (a, b) = (block[i], block[i + h]);
                    block[i] = a + b;
                    block[i + h] = a - b;
                }
            }
            h *= 2;
        }
        block.iter_mut().for_each(|x| *x *= scale);
    }
}
