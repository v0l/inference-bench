use kir::pair1::{self, ROWS};
use kir::trellis::{Codebook, Trellis, TrellisShape};
use sha2::{Digest, Sha256};

fn words() -> impl Iterator<Item = u16> {
    (pair1::LOWEST_WORDS..=pair1::HIGHEST_WORDS).step_by(pair1::WORDS_STEP as usize)
}

fn sha256(text: &str) -> String {
    Sha256::digest(text).iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn pair1_rows_carry_the_digest_the_packs_name() {
    let text: String = words().zip(ROWS).map(|(n, r)| format!("{n},{:08x},{:08x},{:08x},{:08x}\n", r.mult, r.rot, r.mask0, r.mask1)).collect();
    assert_eq!(words().count(), ROWS.len());
    assert_eq!(&sha256(&text)[..8], pair1::TABLE_DIGEST);
    assert_eq!(pair1::TABLE_DIGEST, "c089b4eb");
}

#[test]
fn pair1_rates_step_by_an_eighth_of_a_bit_and_round_trip_the_header() {
    for n in words() {
        let t = Trellis { words: n, codebook: Codebook::Pair1 };
        t.validate().unwrap();
        assert_eq!(t.bits(), f64::from(n) / 16.0);
        assert_eq!((t.tile_words(), t.tile_bits()), (n as usize, n as usize * 16));
        assert_eq!(Trellis::from_header(t.header()), Some(t));
    }
    for n in [0, 22, 25, 66, 128] {
        assert!(Trellis { words: n, codebook: Codebook::Pair1 }.validate().is_err(), "{n}");
    }
    assert!(Trellis { words: 50, codebook: Codebook::Mul1 }.validate().is_err());
}

#[test]
fn pair1_reads_both_weights_from_the_window_ending_at_the_second() {
    for n in words() {
        let t = Trellis { words: n, codebook: Codebook::Pair1 };
        let tile: Vec<u16> = (0..n).map(|i| i.wrapping_mul(0x9e37).wrapping_add(n)).collect();
        let mut out = [0u16; 256];
        t.decode_tile(&tile, &mut out);
        let bit = |q: usize| {
            let at = q % (n as usize * 16);
            let word = u32::from(tile[at / 32 * 2]) | u32::from(tile[at / 32 * 2 + 1]) << 16;
            (word >> (31 - at % 32)) & 1
        };
        for j in 0..128 {
            let end = ((2 * j + 2) * n as usize) >> 4;
            let cw = (0..16).fold(0u32, |w, b| w << 1 | bit(end + n as usize * 16 - 16 + b)) as u16;
            let want = pair1::row(n).unwrap().decode(cw);
            for (k, w) in want.into_iter().enumerate() {
                let (r, c) = Trellis::position(2 * j + k);
                assert_eq!(out[r * 16 + c], w, "rate {n} pair {j}");
            }
        }
    }
}

#[test]
fn pair1_pair_major_tiles_go_back_to_row_major_tiles() {
    let shape = TrellisShape { tiles_k: 3, tiles_n: 4 };
    let src: Vec<u16> = (0..2u16).flat_map(|pair| (0..3).flat_map(move |tk| (0..2).map(move |o| tk * 4 + pair * 2 + o))).collect();
    assert_eq!(pair1::pair_major_to_tiles(&src, shape, 1).unwrap(), (0..12).collect::<Vec<u16>>());
    assert!(pair1::pair_major_to_tiles(&src, shape, 2).is_err());
}
