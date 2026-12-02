use specrt::gguf::{DeviceRows, GgmlType};
use std::path::PathBuf;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }

    fn unit(&mut self) -> f32 {
        self.next() as f32 / (1u32 << 31) as f32 * 2.0 - 1.0
    }
}

fn half(v: f32) -> [u8; 2] {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let man = ((bits >> 13) & 0x3ff) as u16;
    (sign | ((exp.clamp(1, 30) as u16) << 10) | man).to_le_bytes()
}

fn random_blocks(kind: GgmlType, rows: usize, cols: usize, rng: &mut Lcg) -> Vec<u8> {
    let (elems, bytes) = kind.block().unwrap();
    let mut out = Vec::new();
    for _ in 0..rows * cols / elems {
        let mut b: Vec<u8> = (0..bytes).map(|_| rng.next() as u8).collect();
        let scale_at: &[usize] = match kind {
            GgmlType::Q4K | GgmlType::Q5K => &[0, 2],
            GgmlType::Q6K => &[208],
            _ => &[],
        };
        for &at in scale_at {
            b[at..at + 2].copy_from_slice(&half(rng.unit() * 0.1 + 0.11));
        }
        if matches!(kind, GgmlType::Q8_0) {
            b[..2].copy_from_slice(&half(rng.unit() * 0.1 + 0.11));
        }
        out.extend(b);
    }
    out
}

fn write_case(dir: &PathBuf, name: &str, rows: &DeviceRows) {
    std::fs::create_dir_all(dir).unwrap();
    let want: Vec<u8> = (0..rows.rows.len()).flat_map(|r| rows.row_f32(r)).flat_map(|v| v.to_le_bytes()).collect();
    let table: Vec<u8> = rows.rows.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(dir.join(format!("{name}.data")), rows.data().as_ref()).unwrap();
    std::fs::write(dir.join(format!("{name}.rows")), table).unwrap();
    std::fs::write(dir.join(format!("{name}.want")), want).unwrap();
    std::fs::write(dir.join(format!("{name}.meta")), format!("{} {}", rows.rows.len(), rows.cols)).unwrap();
}

#[test]
#[ignore = "writes the fixtures the Mac Metal harness reads, MAC_FIXTURE_DIR"]
fn write_ggml_dequant_fixtures_for_the_mac() {
    let dir = PathBuf::from(std::env::var("MAC_FIXTURE_DIR").expect("MAC_FIXTURE_DIR"));
    let (rows, cols) = (6, 1024);
    for (name, kind) in [("q8_0", GgmlType::Q8_0), ("q4_k", GgmlType::Q4K), ("q5_k", GgmlType::Q5K), ("q6_k", GgmlType::Q6K)] {
        let mut rng = Lcg(7 + cols as u64);
        let data = random_blocks(kind, rows, cols, &mut rng);
        write_case(&dir, name, &DeviceRows::pack(kind, &data, rows, cols).unwrap());
    }
    let mut rng = Lcg(3);
    let vals: Vec<u16> = (0..4 * 1024).map(|_| specrt::weights::f32_to_bf16(rng.unit() * 3.0)).collect();
    write_case(&dir, "bf16", &DeviceRows::from_bf16(&vals, 1024).unwrap());
    let f16_bytes: Vec<u8> = (0..4 * 1024).flat_map(|_| half(rng.unit() * 3.0)).collect();
    write_case(&dir, "f16", &DeviceRows::pack(GgmlType::F16, &f16_bytes, 4, 1024).unwrap());
}
