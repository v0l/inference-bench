use crate::trellis::{TILE_VALUES, TrellisShape, f16_to_f64, f64_to_f16};

pub const TABLE: &str = "pair1-w16-v1";
pub const TABLE_DIGEST: &str = "c089b4eb";
pub const LOWEST_WORDS: u16 = 24;
pub const HIGHEST_WORDS: u16 = 64;
pub const WORDS_STEP: u16 = 2;
pub const PAIRS: usize = TILE_VALUES / 2;
pub const SCALE: f64 = 4096.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    pub mult: u32,
    pub rot: u32,
    pub mask0: u32,
    pub mask1: u32,
}

const fn r(mult: u32, rot: u32, mask0: u32, mask1: u32) -> Row {
    Row { mult, rot, mask0, mask1 }
}

pub const ROWS: [Row; ((HIGHEST_WORDS - LOWEST_WORDS) / WORDS_STEP + 1) as usize] = [
    r(0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),
    r(0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),
    r(0x7AA2BE15, 3, 0x8ED78C13, 0x8ECE8C03),
    r(0x7B229E11, 3, 0x8ED78C13, 0x8ECE8C03),
    r(0x3B22BE15, 3, 0x8ED78C13, 0x8ECE8C03),
    r(0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),
    r(0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),
    r(0x46C63E17, 19, 0x8E6E8F9A, 0x8E258FFE),
    r(0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),
    r(0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
    r(0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
    r(0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
    r(0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
    r(0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
    r(0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
    r(0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
    r(0x82439F67, 19, 0x8E6E8F9A, 0x8E258FAE),
    r(0xE2C7FC0D, 19, 0x8F408FB0, 0x8F918F89),
    r(0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),
    r(0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),
    r(0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),
];

pub fn row(words: u16) -> Option<Row> {
    let step = words.checked_sub(LOWEST_WORDS).filter(|s| s % WORDS_STEP == 0)?;
    ROWS.get((step / WORDS_STEP) as usize).copied()
}

fn half_sum_scaled(h: u32) -> u16 {
    let sum = f64_to_f16(f16_to_f64(h as u16) + f16_to_f64((h >> 16) as u16));
    f64_to_f16(f16_to_f64(sum) * SCALE)
}

impl Row {
    pub fn decode(&self, codeword: u16) -> [u16; 2] {
        let product = u32::from(codeword).wrapping_mul(self.mult);
        [half_sum_scaled(product & self.mask0), half_sum_scaled(product.rotate_left(self.rot) & self.mask1)]
    }
}

pub fn pair_major_to_tiles(src: &[u16], shape: TrellisShape, words: usize) -> Result<Vec<u16>, String> {
    let (it, ot) = (shape.tiles_k, shape.tiles_n);
    if !ot.is_multiple_of(2) || src.len() != it * ot * words {
        return Err(format!("{} words are not the pair major tiles of {it}x{ot} tiles of {words} words", src.len()));
    }
    let mut out = vec![0u16; src.len()];
    for (at, tile) in src.chunks_exact(words).enumerate() {
        let (pair, tk, o) = (at / (2 * it), at / 2 % it, at % 2);
        let to = (tk * ot + pair * 2 + o) * words;
        out[to..to + words].copy_from_slice(tile);
    }
    Ok(out)
}
