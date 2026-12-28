use serde_json::Value;
use sha2::{Digest, Sha256};
use specrt::basalt::Pack;
use specrt::gguf::GgmlType;
use std::io::Read;
use std::path::Path;

#[path = "../common/basalt_packs.rs"]
mod packs;
use packs::{PACKS, Unpacked, fixtures, manifest, open};

fn hash(data: &[u8]) -> String {
    Sha256::digest(data).iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn sections_match_what_basalts_converter_wrote() {
    for name in PACKS {
        let (_dir, pack) = open("sections", name);
        let want = manifest()[name]["sections"].as_object().unwrap().clone();
        assert_eq!(pack.sections().len(), want.len(), "{name}");
        for s in pack.sections() {
            let w = &want[&s.name];
            assert_eq!(s.bytes, w["bytes"].as_u64().unwrap(), "{name} {}", s.name);
            assert_eq!(hash(pack.section(&s.name).unwrap()), w["sha256"].as_str().unwrap(), "{name} {}", s.name);
            assert!(pack.verify(&s.name).unwrap(), "{name} {}", s.name);
        }
        assert_eq!(pack.name(), manifest()[name]["name"].as_str().unwrap());
    }
    let (_dir, parts) = open("parts", PACKS[1]);
    assert_eq!(parts.parts().len(), manifest()[PACKS[1]]["files"].as_array().unwrap().len());
    assert!(parts.sections().iter().any(|s| s.part > 0));
}

#[test]
fn tensors_match_names_shapes_and_bytes() {
    for name in PACKS {
        let (_dir, pack) = open("tensors", name);
        let want = manifest()[name]["tensors"].as_object().unwrap().clone();
        assert_eq!(pack.tensors().len(), want.len(), "{name}");
        for t in pack.tensors() {
            let w = &want[&t.name];
            assert_eq!(t.kind, GgmlType::from_id(w["type_id"].as_u64().unwrap() as u32), "{name} {}", t.name);
            assert_eq!(serde_json::json!(t.shape), w["shape"], "{name} {}", t.name);
            assert_eq!(t.bytes, w["bytes"].as_u64().unwrap(), "{name} {}", t.name);
            assert_eq!(hash(pack.data(t).unwrap()), w["sha256"].as_str().unwrap(), "{name} {}", t.name);
            assert_eq!(t.kind.row_bytes(t.cols()).unwrap() as u64 * t.rows() as u64, t.bytes, "{name} {}", t.name);
        }
        for (tensor, digest) in manifest()["source"].as_object().unwrap() {
            let t = pack.tensor(tensor).unwrap();
            assert_eq!(hash(pack.data(t).unwrap()), digest.as_str().unwrap(), "{name} {tensor} against the checkpoint");
        }
    }
}

#[test]
fn routed_experts_are_found_from_both_layouts() {
    for name in PACKS {
        let (_dir, pack) = open("experts", name);
        let layout = pack.expert_layout().unwrap().unwrap();
        let want = manifest()[name]["experts"].as_array().unwrap().clone();
        assert_eq!(layout.experts.len(), want.len(), "{name}");
        for (e, w) in layout.experts.iter().zip(&want) {
            let at = |k: &str| w[k].as_u64().unwrap();
            assert_eq!((e.layer as u64, e.expert as u64, e.gate_up as u64, e.down as u64, e.bytes), (at("layer"), at("expert"), at("gu"), at("d"), at("bytes")), "{name}");
            assert_eq!(hash(pack.expert(e).unwrap()), w["sha256"].as_str().unwrap(), "{name} layer {} expert {}", e.layer, e.expert);
        }
    }
}

#[test]
fn pair1_experts_decode_to_the_weights_stq_py_gives() {
    let (_dir, pack) = open("pair1", PACKS[1]);
    let layout = pack.expert_layout().unwrap().unwrap();
    let want: Value = serde_json::from_str(&std::fs::read_to_string(fixtures().join("pair1.json")).unwrap()).unwrap();
    let mut packed = Vec::new();
    flate2::read::GzDecoder::new(std::fs::File::open(fixtures().join("pair1-dense.bin.gz")).unwrap()).read_to_end(&mut packed).unwrap();
    let mut dense = packed.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b));
    assert_eq!(want["table"], kir::pair1::TABLE_DIGEST);
    let stride = want["stride"].as_u64().unwrap() as usize;
    let mut rates = std::collections::BTreeSet::new();
    for matrices in want["matrices"].as_array().unwrap().chunks(3) {
        let at = |k: &str| matrices[0][k].as_u64().unwrap() as usize;
        let expert = layout.experts.iter().find(|e| (e.layer, e.expert) == (at("layer"), at("expert"))).unwrap();
        let decoded = pack.pair1_expert(expert).unwrap();
        for (m, linear) in matrices.iter().zip([&decoded.gate, &decoded.up, &decoded.down]) {
            let name = format!("layer {} expert {} {}", m["layer"], m["expert"], m["role"]);
            assert_eq!(u64::from(linear.trellis.words), m["n"].as_u64().unwrap(), "{name}");
            rates.insert(linear.trellis.words);
            let inner: Vec<u8> = linear.inner().iter().flat_map(|h| h.to_le_bytes()).collect();
            assert_eq!(hash(&inner), m["inner_sha256"].as_str().unwrap(), "{name} inner tiles");
            let w = linear.weight();
            let bound = m["absmax"].as_f64().unwrap() as f32 * f32::EPSILON * 2.0 * kir::trellis::HADAMARD_BLOCK as f32;
            for (i, got) in w.iter().step_by(stride).enumerate() {
                let reference = dense.next().unwrap();
                assert!((got - reference).abs() <= bound, "{name} weight {}: {got} vs {reference}, bound {bound}", i * stride);
            }
        }
    }
    assert_eq!(dense.next(), None);
    assert_eq!(rates.into_iter().collect::<Vec<_>>(), [24, 26, 32, 48, 50, 64]);
}

#[test]
fn the_codebook_table_is_read_from_both_converters() {
    let table = kir::pair1::TABLE;
    for meta in [serde_json::json!({"checkpoint": {"experts": {"codebook": table}}}), serde_json::json!({"stq": {"codebook": table}})] {
        assert_eq!(specrt::basalt::codebook_table(&meta), Some(table), "{meta}");
    }
    assert_eq!(specrt::basalt::codebook_table(&serde_json::json!({"checkpoint": {"tokenizer_sha256": ""}})), None);
}

#[test]
fn a_pair1_expert_is_refused_outside_its_table_types_and_size() {
    let (_dir, stq) = open("pair1-refused", PACKS[1]);
    let expert = stq.expert_layout().unwrap().unwrap().experts[0];
    let error = |pack: &Pack, e| format!("{:#}", pack.pair1_expert(&e).unwrap_err());
    let other_type = error(&stq, specrt::basalt::Expert { down: 39, ..expert });
    assert!(other_type.contains("is not STQ PAIR1"), "{other_type}");
    let short = error(&stq, specrt::basalt::Expert { bytes: expert.bytes - 2, ..expert });
    assert!(short.contains(&format!("takes {} bytes", expert.bytes)), "{short}");
    let (_dir, mxfp4) = open("pair1-mxfp4", PACKS[0]);
    let e = mxfp4.expert_layout().unwrap().unwrap().experts[0];
    assert!(error(&mxfp4, e).contains("no stq codebook"));
}

#[test]
fn pair1_stacks_hold_each_experts_packed_bytes_at_one_stride_with_its_own_rate() {
    let (_dir, pack) = open("pair1-stacks", PACKS[1]);
    let layout = pack.expert_layout().unwrap().unwrap();
    let experts = &layout.experts[..layout.experts_per_layer];
    let strides = pack.pair1_strides().unwrap();
    let stacks = specrt::weights::pair1_stacks(&pack, experts).unwrap();
    let mut rates = std::collections::BTreeSet::new();
    for (which, stack) in stacks.iter().enumerate() {
        let specrt::weights::Stacked::Trellis { tiles, slots, .. } = stack else { panic!("not a trellis stack") };
        assert_eq!(tiles.len(), experts.len() * strides[which]);
        for (at, expert) in experts.iter().enumerate() {
            let linear = pack.pair1_packed(expert).unwrap()[which];
            assert_eq!(&tiles[at * strides[which]..][..linear.tiles.len()], linear.tiles);
            let slot = &slots[at * slots.len() / experts.len()..];
            assert_eq!(kir::trellis::Trellis::from_header(slot[0]), Some(linear.trellis));
            assert_eq!((usize::from(slot[1]) | usize::from(slot[2]) << 16) * kir::trellis::PLACE_UNIT, strides[which]);
            assert_eq!(u16::from_le_bytes([linear.suh[0], linear.suh[1]]), slot[3]);
            let bytes = linear.trellis.linear_bytes(linear.shape.k(), linear.shape.n()) - linear.tiles.len() as u64;
            assert_eq!(bytes as usize, 2 * slots.len() / experts.len());
            rates.insert((which, linear.trellis.words));
        }
    }
    assert!(rates.len() > stacks.len(), "the fixture must mix rates within a layer: {rates:?}");
}

#[test]
fn the_pack_tokenizer_splits_with_its_own_patterns() {
    let (_dir, pack) = open("tokenizer", PACKS[0]);
    let tokenizer: tokenizers::Tokenizer = pack.tokenizer_json().unwrap().parse().unwrap();
    let ids = |text: &str| tokenizer.encode(text, false).unwrap().get_ids().to_vec();
    let id = |t: &str| tokenizer.token_to_id(t).unwrap();
    assert_eq!(ids("<s>the a</s>"), [id("<s>"), id("the"), id("Ġa"), id("</s>")]);
    assert_eq!(tokenizer.get_vocab_size(true) as u64, manifest()[PACKS[0]]["vocab"].as_u64().unwrap());
    assert_eq!(pack.chat_template().unwrap(), manifest()[PACKS[0]]["chat_template"].as_str());
    assert_eq!(pack.metadata()["general.architecture"], "deepseek41");
}

#[test]
fn the_drafter_and_projector_read_as_gguf_in_place() {
    let (_dir, pack) = open("gguf", PACKS[0]);
    let drafter = pack.gguf("dspark/gguf").unwrap();
    let fc = drafter.tensor("blk.0.attn_q_a.weight").unwrap();
    assert_eq!((fc.kind.name().as_str(), fc.bytes), ("MXFP8", fc.rows() * fc.cols() / 128 * 132), "{:?}", fc.shape);
    assert!(drafter.tensors.values().all(|t| t.bytes > 0 && drafter.data(t).len() == t.bytes));
    assert_eq!(pack.gguf("vision/mmproj").unwrap().architecture().unwrap(), "clip");
}

#[test]
fn a_damaged_or_foreign_pack_is_refused_with_the_reason() {
    let dir = Unpacked::new("refused", PACKS[1]);
    let (first, second) = (dir.file(PACKS[1], 0), dir.file(PACKS[1], 1));
    let good = std::fs::read(&first).unwrap();
    let message = |p: &Path| format!("{:#}", Pack::open(p).err().expect("refused"));
    assert!(message(&second).contains("not part 1"), "{}", message(&second));
    let with = |at: usize, value: u8| {
        let mut bytes = good.clone();
        bytes[at] = value;
        std::fs::write(&first, bytes).unwrap();
        message(&first)
    };
    assert!(with(0, b'X').contains("not a basalt file"));
    assert!(with(8, 4).contains("version 4"));
    std::fs::write(&first, &good[..good.len() - 1]).unwrap();
    assert!(message(&first).contains("truncated"));
    std::fs::write(&first, &good).unwrap();
    std::fs::remove_file(&second).unwrap();
    assert!(message(&first).contains("-02.basalt"), "{}", message(&first));
}
