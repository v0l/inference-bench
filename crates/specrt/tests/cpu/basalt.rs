use serde_json::Value;
use sha2::{Digest, Sha256};
use specrt::basalt::Pack;
use specrt::chat::ChatTemplate;
use specrt::engine::resolve_spec;
use specrt::gguf::{GgmlType, Gguf};
use specrt::quant_map::TensorQuant;
use specrt::rowcache::RowSource;
use specrt::spec::{Quant, Spec};
use specrt::weights::{Checkpoint, Matrix};
use std::io::Read;
use std::path::Path;

#[path = "../common/basalt_packs.rs"]
pub mod packs;
#[path = "../common/drafter_tensors.rs"]
mod tensors;
use packs::{PACKS, TABLE, Unpacked, fixtures, manifest, open, with_engram_table};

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
    let config: Value = serde_json::from_slice(pack.section("tokenizer/tokenizer.json").unwrap()).unwrap();
    let declared = specrt::family::active().for_gguf("deepseek41").unwrap().gguf.pretokenizers[config["pre"].as_str().unwrap()].list().to_vec();
    assert_eq!(serde_json::json!(declared), config["pre_patterns"]);
    let tokenizer: tokenizers::Tokenizer = pack.tokenizer_json().unwrap().parse().unwrap();
    let ids = |text: &str| tokenizer.encode(text, false).unwrap().get_ids().to_vec();
    let id = |t: &str| tokenizer.token_to_id(t).unwrap();
    assert_eq!(ids("<s>the a</s>"), [id("<s>"), id("the"), id("Ġa"), id("</s>")]);
    assert_eq!(tokenizer.get_vocab_size(true) as u64, manifest()[PACKS[0]]["vocab"].as_u64().unwrap());
    assert_eq!(pack.chat_template().unwrap(), manifest()[PACKS[0]]["chat_template"].as_str());
    assert_eq!(pack.metadata()["general.architecture"], "deepseek41");
}

#[test]
fn the_spec_of_a_pack_is_the_spec_of_its_checkpoint_config() {
    let config = std::fs::read_to_string(fixtures().join("checkpoint-config.json")).unwrap();
    let mut want = Spec::from_hf_config_serving(&config).unwrap();
    for name in PACKS {
        let (dir, _) = open("spec", name);
        let path = dir.file(name, 0);
        let got = resolve_spec(path.to_str().unwrap()).unwrap();
        want.name = got.name.clone();
        want.repo = got.repo.clone();
        want.stored = got.stored.clone();
        want.attention.quant = Some(Quant::Mxfp8);
        want.quant_map = got.quant_map.clone();
        assert_eq!(got.quant_map.counts().keys().collect::<Vec<_>>(), [&TensorQuant::Mxfp8], "{name}");
        want.mtp = got.mtp.clone();
        let mtp = got.mtp.as_ref().expect("the pack has a drafter");
        let block = mtp.block.as_ref().unwrap();
        assert_eq!((mtp.layers, mtp.speculate, block.experts, block.active), (1, false, Some(4), Some(2)), "{name}");
        if name == PACKS[1] {
            let moe = want.moe.as_mut().unwrap();
            moe.expert_block = None;
            moe.expert_trellis = Some(kir::trellis::Trellis { words: 64, codebook: kir::trellis::Codebook::Pair1 });
        }
        assert_eq!(got.dims, want.dims, "{name}");
        assert_eq!(got.layers, want.layers, "{name}");
        assert_eq!(got.moe, want.moe, "{name}");
        assert_eq!(got.prelude, want.prelude, "{name}");
        assert_eq!(got, want, "{name}");
    }
}

fn tower_checkpoint(out: &Path, pack: &Pack) -> Vec<(String, Vec<usize>)> {
    let projector = pack.gguf("vision/mmproj").unwrap();
    let mut joined: std::collections::BTreeMap<String, (Vec<usize>, Vec<u8>)> = Default::default();
    for row in pack.meta()["conversions"]["tensors"].as_array().unwrap() {
        let Some(inner) = row["name"].as_str().unwrap().strip_prefix("vision/") else { continue };
        let t = projector.tensor(inner).unwrap();
        let mut values = vec![0f32; t.shape.iter().product()];
        specrt::gguf::dequantize(t.kind, projector.data(t), &mut values).unwrap();
        let mut shape = t.shape.clone();
        if shape.len() > 2 {
            shape = vec![shape[0], shape[1..].iter().product()];
        }
        let entry = joined.entry(row["from"][0].as_str().unwrap().to_string()).or_insert_with(|| (vec![0; shape.len()], Vec::new()));
        entry.0[0] += shape[0];
        entry.0[1..].copy_from_slice(&shape[1..]);
        entry.1.extend(values.iter().flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes()));
    }
    std::fs::create_dir_all(out).unwrap();
    let views = joined.iter().map(|(n, (shape, data))| (n.clone(), safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, shape.clone(), data).unwrap()));
    safetensors::serialize_to_file(views, None, &out.join("model.safetensors")).unwrap();
    std::fs::copy(fixtures().join("checkpoint-config.json"), out.join("config.json")).unwrap();
    joined.into_iter().map(|(n, (shape, _))| (n, shape)).collect()
}

#[test]
fn the_pack_vision_tower_gives_the_rows_of_the_safetensors_tower() {
    use specrt::vision_padded_host::{Linear, Tower, aligner, tower};
    for name in PACKS {
        let (dir, pack) = open("tower", name);
        let checkpoint = dir.file(name, 0).with_file_name("tower");
        let names = tower_checkpoint(&checkpoint, &pack);
        let path = dir.file(name, 0);
        let spec = resolve_spec(path.to_str().unwrap()).unwrap();
        let cfg = spec.vision.as_ref().expect("a pack with a projector has vision").config.clone();
        let packed = Checkpoint::for_repo(&spec.repo).unwrap();
        let plain = Checkpoint::open(&checkpoint).unwrap();
        for (tensor, shape) in &names {
            assert!(packed.has(tensor), "{tensor}");
            assert_eq!(packed.bf16(tensor, shape).unwrap(), plain.bf16(tensor, shape).unwrap(), "{tensor}");
        }
        let (ratio, out) = (cfg.downsample_ratio.unwrap(), cfg.out_hidden_size);
        let raw = 3 * cfg.patch_size * cfg.patch_size;
        let (n_h, n_w) = (ratio, 2 * ratio);
        let patches: Vec<f32> = (0..n_h * n_w * raw).map(|i| (i % 17) as f32 / 8.0 - 1.0).collect();
        let rows = |ck: &Checkpoint| {
            let read = |n: &str| {
                let shape = &names.iter().find(|(have, _)| have == n).unwrap_or_else(|| panic!("{n}")).1;
                ck.bf16(n, shape).unwrap().iter().map(|&v| f32::from_bits((v as u32) << 16)).collect::<Vec<f32>>()
            };
            let get = |n: &str| read(&format!("vision.{n}"));
            let hidden = tower(
                &Tower { dim: cfg.hidden_size, heads: cfg.num_heads, inter: cfg.intermediate_size, layers: cfg.depth, theta: cfg.rope_theta.unwrap() as f32, get: &get },
                &patches,
                raw,
                n_h,
                n_w,
            );
            let (w1, b1) = (read("aligner.w1.weight"), read("aligner.w1.bias"));
            let (w2, b2) = (read("aligner.w2.weight"), read("aligner.w2.bias"));
            let cols = cfg.hidden_size * ratio * ratio;
            let mut rows = aligner(&Linear { w: &w1, b: Some(&b1), rows: out, cols }, &Linear { w: &w2, b: Some(&b2), rows: out, cols: out }, &hidden, cfg.hidden_size, n_h, n_w, ratio);
            for delimiter in ["image_start", "image_end", "image_newline"] {
                rows.extend(read(delimiter));
            }
            rows
        };
        let got = rows(&packed);
        assert!(got.iter().any(|v| *v != 0.0) && got.iter().all(|v| v.is_finite()));
        assert_eq!(got, rows(&plain), "{name}");

        let config: Value = serde_json::from_str(&std::fs::read_to_string(fixtures().join("checkpoint-config.json")).unwrap()).unwrap();
        let want = specrt::vision_padded::PaddedConfig::from_vision(&spec.vision.as_ref().unwrap().config).unwrap();
        assert_eq!((want.downsample_ratio, want.max_image_tokens as u64), (3, config["vision_config"]["max_image_tokens"].as_u64().unwrap()));
        specrt::engine::media_prompt_assets(&spec).unwrap();
    }
}

#[test]
fn every_dense_tensor_of_the_checkpoint_resolves_in_the_pack() {
    let (dir, pack) = open("resolve", PACKS[0]);
    let path = dir.file(PACKS[0], 0);
    let spec = resolve_spec(path.to_str().unwrap()).unwrap();
    let ck = Checkpoint::for_repo(&spec.repo).unwrap();
    let mut checked = 0;
    for row in pack.meta()["conversions"]["tensors"].as_array().unwrap() {
        let stored = row["name"].as_str().unwrap();
        if stored.starts_with("vision/") || stored.starts_with("dspark/") || stored.ends_with("_exps.weight") || stored == "per_layer_token_embd.weight" {
            continue;
        }
        let want = pack.tensor(stored).unwrap();
        for from in row["from"].as_array().unwrap() {
            let public = spec.tensors.iter().fold(from.as_str().unwrap().to_string(), |n, (a, b)| specrt::weights::rename(&n, a, b));
            checked += 1;
            assert!(ck.has(&public), "{public} ({stored}) does not resolve");
            if public.ends_with(".engram.k_weight") {
                let ones = ck.f32_values(&public, &[want.rows() * want.cols()]).unwrap();
                assert!(ones.iter().all(|&v| v == 1.0), "{public}");
                continue;
            }
            assert_eq!(ck.shape_of(&public).unwrap(), want.shape, "{public}");
            if matches!(want.kind, GgmlType::F32 | GgmlType::Bf16 | GgmlType::Other(46)) {
                let values = ck.f32_values(&public, &want.shape).unwrap();
                let mut raw = vec![0f32; values.len()];
                specrt::gguf::dequantize(want.kind, pack.data(want).unwrap(), &mut raw).unwrap();
                assert_eq!(values, raw, "{public}");
            }
        }
    }
    assert!(checked > 40, "{checked}");
    let outside = ck.outside(&spec).unwrap();
    assert_eq!(outside.embed.len(), spec.dims.vocab * spec.dims.hidden);
}

fn as_bf16(m: &Matrix) -> Vec<u16> {
    match m {
        Matrix::Bf16(w) => w.to_vec(),
        Matrix::Mxfp8 { codes, scales } => specrt::dequant::MXFP8.decode_bf16(codes, scales).unwrap(),
        _ => panic!("a pack attention matrix is bf16 or mxfp8"),
    }
}

#[test]
fn expert_pages_read_from_the_pack_file_match_the_stacks_built_in_memory() {
    use specrt::diskio::{DirectFile, IoPool, ReadAt};
    use specrt::weights::Stacked;
    use specrt::weights::filed::read_pages;
    let pool = IoPool::new(2);
    for name in PACKS {
        let (dir, _) = open("filed", name);
        let mut spec = resolve_spec(dir.file(name, 0).to_str().unwrap()).unwrap();
        let ck = Checkpoint::for_repo(&spec.repo).unwrap().renamed(&spec.tensors);
        ck.complete_prelude(&mut spec, 0).unwrap();
        let mut checked = 0;
        for i in 0..spec.layers.count {
            let Some(moe) = ck.layer(&spec, i).unwrap().moe else { continue };
            for stack in [moe.gate, moe.up, moe.down] {
                let Stacked::Filed(filed) = stack else { panic!("{name} layer {i}: pack experts are not read in place") };
                let files: Vec<std::sync::Arc<dyn ReadAt>> = filed.pack.parts().into_iter().map(|p| std::sync::Arc::new(DirectFile::open(p).unwrap()) as _).collect();
                let want: Vec<Vec<u8>> = filed
                    .components
                    .iter()
                    .map(|c| {
                        let mut out = vec![0; c.len()];
                        c.write(&filed.pack, &mut out).unwrap();
                        out
                    })
                    .collect();
                let pages: Vec<_> = filed.components.iter().enumerate().flat_map(|(ci, c)| c.pages.iter().enumerate().rev().map(move |(e, p)| (ci, e, p, c.per))).collect();
                let asked: Vec<_> = pages.iter().map(|&(_, _, p, per)| (p, per)).collect();
                let mut buf = vec![0xab; asked.iter().map(|(p, per)| p.staged_len(*per)).sum()];
                let read = read_pages(&pool, &files, &filed.pack, &asked, &mut buf).unwrap();
                for (&(ci, e, _, per), at) in pages.iter().zip(read.at) {
                    assert!(buf[at..at + per] == want[ci][e * per..(e + 1) * per], "{name} layer {i} component {ci} expert {e}");
                    checked += 1;
                }
                assert!(read.bytes > 0, "{name} layer {i}: nothing came from the pack");
            }
        }
        assert!(checked > 0, "{name} has no experts");
    }
}

#[test]
fn dense_mxfp8_attention_weights_stay_packed_and_hold_the_bf16_values() {
    for name in PACKS {
        let (dir, _) = open("packed", name);
        let path = dir.file(name, 0);
        let spec = resolve_spec(path.to_str().unwrap()).unwrap();
        let mut plain = spec.clone();
        plain.attention.quant = None;
        let ck = Checkpoint::for_repo(&spec.repo).unwrap();
        let mut packed = 0;
        for i in 0..spec.layers.count {
            let (got, want) = (ck.layer_attention(&spec, i).unwrap(), ck.layer_attention(&plain, i).unwrap());
            for (linear, got, want) in [("qkv", &got.qkv, &want.qkv), ("o", &got.o, &want.o)] {
                assert!(matches!(want, Matrix::Bf16(_)), "{name} layer {i} {linear}");
                assert_eq!(as_bf16(got), as_bf16(want), "{name} layer {i} {linear}");
                let stored = spec.linear_quant(linear, i) == Quant::Mxfp8;
                assert_eq!(matches!(got, Matrix::Mxfp8 { .. }), stored, "{name} layer {i} {linear}");
                if let Matrix::Mxfp8 { codes, scales } = got {
                    packed += 1;
                    assert_eq!((codes.len() + scales.len()) * 64, as_bf16(want).len() * 2 * 33, "{name} layer {i} {linear}");
                }
            }
            assert_eq!(spec.linear_quant("o", i), Quant::Mxfp8, "{name} layer {i}");
            assert_eq!(got.packed.iter().map(|(n, _)| n.as_str()).collect::<std::collections::BTreeSet<_>>(), ["o_a_proj.weight", "q_b_proj.weight"].into(), "{name} layer {i}");
            assert!(want.packed.is_empty());
            for (n, blocks) in &got.packed {
                let plain = &want.extra.iter().find(|(w, _)| w == n).unwrap().1;
                let mut values = vec![0f32; plain.len()];
                specrt::gguf::dequantize(GgmlType::Other(46), blocks, &mut values).unwrap();
                assert_eq!(&values, plain, "{name} layer {i} {n}");
                assert_eq!(blocks.len() * 32, plain.len() * 33, "{name} layer {i} {n}");
                assert!(!got.extra.iter().any(|(e, _)| e == n), "{name} layer {i} {n} is loaded twice");
            }
        }
        assert_eq!(packed, 3, "{name}: both o matrices and the qkv of the layer without bf16 compressor rows");
    }
}

#[test]
fn the_packs_chat_template_and_token_map_are_the_ones_the_engine_uses() {
    let (dir, pack) = open("assets", PACKS[0]);
    let path = dir.file(PACKS[0], 0);
    let path = path.to_str().unwrap();
    let spec = resolve_spec(path).unwrap();
    let tables = Gguf::open(std::path::Path::new(path)).unwrap();
    let chat = ChatTemplate::from_files(&tables.tokenizer_config_json().expect("a chat template"), None).unwrap().expect("a chat template");
    assert_eq!(chat.render(&[serde_json::json!({"role": "user", "content": "the a"})]).unwrap(), "<s>the a</s>");
    assert_eq!(tables.tokenizer_json().unwrap(), pack.tokenizer_json().unwrap());
    let map = spec.prelude.as_ref().unwrap().token_map.as_ref().unwrap();
    let (built, size) = specrt::weights::build_token_map(&pack.tokenizer_json().unwrap(), &map.normalizer).unwrap();
    let stored: Vec<i32> = pack.metadata()["deepseek41.engram.token_map"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as i32).collect();
    assert_eq!((built, size), (stored, map.size));
}

#[test]
fn a_pack_only_family_is_not_claimed_for_plain_gguf_files() {
    let registry = specrt::family::active();
    assert!(registry.for_gguf("deepseek41").unwrap().gguf.pack_only);
    assert!(!registry.gguf_architectures().contains(&"deepseek41"));
    let file = specrt::gguf::writer::build(3, &[("general.architecture", specrt::gguf::writer::Kv::Str("deepseek41"))], &[]);
    let refused = format!("{:#}", Gguf::from_bytes(file).unwrap().spec().unwrap_err());
    assert!(refused.contains("deepseek41 is not supported"), "{refused}");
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
fn the_packs_drafter_loads_into_the_block_drafter() {
    for pack_name in PACKS {
        let (dir, pack) = open("block-draft", pack_name);
        let path = dir.file(pack_name, 0);
        let mut spec = resolve_spec(path.to_str().unwrap()).unwrap_or_else(|e| panic!("{e:#}"));
        assert!(spec.block_drafter().is_none(), "drafting is off until it is asked for");
        spec.mtp.as_mut().expect("the pack has a drafter").speculate = true;
        let own = spec.drafter_moe().expect("the drafter's experts have their own shape");
        assert_eq!((spec.mtp.as_ref().unwrap().layers, own.experts, own.active, own.expert_trellis), (1, 4, Some(2), None), "{pack_name}");
        assert_eq!(own.expert_block, Some(specrt::dequant::MXFP4), "{pack_name}");
        let ck = Checkpoint::for_repo(path.to_str().unwrap()).unwrap();
        let w = ck.block_draft(&spec).unwrap_or_else(|e| panic!("{pack_name}: {e:#}"));
        let want = tensors::drafter_tensors(&pack);
        let at = |n: &str| want.get(n).unwrap();
        assert_eq!(w.main_proj.floats().unwrap(), at("mtp.0.main_proj.weight"));
        for (name, matrix) in w.layers.iter().flat_map(|l| &l.matrices) {
            assert!(matches!(matrix, specrt::weights::NodeMatrix::Blocks(_)), "{pack_name}: {name} is stored as MXFP8 and stays packed");
        }
        assert_eq!(w.main_norm, at("mtp.0.main_norm.weight"));
        assert_eq!(w.final_norm, at("mtp.0.norm.weight"));
        assert_eq!(w.markov_embed, at("mtp.0.markov_head.embed.weight"));
        assert_eq!(w.markov_head, at("mtp.0.markov_head.head.weight"));
        assert_eq!(w.confidence, at("mtp.0.confidence_head.proj.weight"));
        let moe = w.layers[0].moe.as_ref().unwrap();
        let shared = moe.shared.as_ref().unwrap();
        for ((stack, shared), tail) in [&moe.gate, &moe.up, &moe.down].into_iter().zip(shared).zip(["w1", "w3", "w2"]) {
            let specrt::weights::Stacked::Block { packed, scales } = stack else { panic!("packed") };
            let mut got = Vec::new();
            for bits in specrt::dequant::MXFP4.decode_bf16(packed, scales).unwrap() {
                got.push(half(bits));
            }
            let routed: Vec<f32> = (0..4).flat_map(|e| at(&format!("mtp.0.ffn.experts.{e}.{tail}.weight")).to_vec()).collect();
            assert_eq!(got, routed, "{pack_name} {tail}");
            assert_eq!(shared.iter().map(|&b| half(b)).collect::<Vec<_>>(), at(&format!("mtp.0.ffn.shared_experts.{tail}.weight")), "{pack_name} shared {tail}");
        }
    }
}

#[test]
fn two_ranks_hold_half_of_the_drafters_experts_each() {
    let (dir, _) = open("draft-ranks", PACKS[1]);
    let path = dir.file(PACKS[1], 0);
    let mut spec = resolve_spec(path.to_str().unwrap()).unwrap();
    spec.vision = None;
    spec.mtp.as_mut().unwrap().speculate = true;
    let ck = Checkpoint::for_repo(path.to_str().unwrap()).unwrap();
    let packed = |s: &specrt::spec::Spec| -> Vec<Vec<u8>> {
        let moe = ck.block_draft(s).unwrap_or_else(|e| panic!("{e:#}")).layers.remove(0).moe.unwrap();
        [moe.gate, moe.up, moe.down].into_iter().map(|m| if let specrt::weights::Stacked::Block { packed, .. } = m { packed } else { panic!("packed") }).collect()
    };
    let whole = packed(&spec);
    let ranks: Vec<Vec<Vec<u8>>> = (0..2)
        .map(|rank| {
            let mut own = spec.clone();
            own.moe.as_mut().unwrap().local = specrt::tp::rank_spec_of(&spec, 2, rank).unwrap().moe.unwrap().local;
            let moe = own.drafter_moe().unwrap();
            assert_eq!((moe.experts, moe.local_experts(), moe.first_expert()), (4, 2, 2 * rank));
            packed(&own)
        })
        .collect();
    for (i, all) in whole.iter().enumerate() {
        assert_eq!(&[ranks[0][i].clone(), ranks[1][i].clone()].concat(), all);
    }
}

fn half(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[test]
fn the_drafters_expert_kernels_compile_with_nvrtc_without_a_device() {
    if specrt::hardware::skip_without_nvrtc() {
        return;
    }
    use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};
    let (dir, _) = open("draft-kernels", PACKS[1]);
    let mut spec = resolve_spec(dir.file(PACKS[1], 0).to_str().unwrap()).unwrap();
    spec.mtp.as_mut().unwrap().speculate = true;
    let modules = specrt::engine::native_modules(&spec, Some(256), None, &kir::Target::sm_120()).unwrap();
    let module = modules.iter().find(|m| !m.kernels.contains(&"markov_bias") && m.kernels.contains(&"moe_up_mx")).expect("the drafter's expert module");
    let opts = CompileOptions { arch: Some("compute_120"), options: vec!["--std=c++17".to_string()], ..Default::default() };
    compile_ptx_with_opts(&module.source, opts).unwrap_or_else(|e| panic!("{e:?}"));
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

fn float_hash(values: &[f32]) -> String {
    hash(&values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
}

fn decoded(kind: GgmlType, data: &[u8], values: usize) -> Vec<f32> {
    let mut out = vec![0f32; values];
    specrt::gguf::dequantize(kind, data, &mut out).unwrap();
    out
}

#[test]
fn every_tensor_of_the_pack_decodes_to_its_checkpoint_values() {
    let (_dir, pack) = open("values", PACKS[0]);
    let drafter = pack.gguf("dspark/gguf").unwrap();
    let projector = pack.gguf("vision/mmproj").unwrap();
    let manifest = manifest();
    let mut wrong = Vec::new();
    for (name, want) in manifest[PACKS[0]]["values"].as_object().unwrap() {
        let (kind, shape, data) = match name.split_once('/') {
            Some((prefix, inner)) => {
                let file = if prefix == "dspark" { &drafter } else { &projector };
                let t = file.tensor(inner).unwrap_or_else(|| panic!("{name}"));
                (t.kind, t.shape.clone(), file.data(t))
            }
            None => {
                let t = pack.tensor(name).unwrap_or_else(|| panic!("{name}"));
                (t.kind, t.shape.clone(), pack.data(t).unwrap())
            }
        };
        if float_hash(&decoded(kind, data, shape.iter().product())) != want.as_str().unwrap() {
            wrong.push(format!("{name} {}", kind.name()));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn mxfp4_experts_repack_into_block_stacks_with_the_checkpoint_values() {
    let (_dir, pack) = open("mxfp4-experts", PACKS[0]);
    let layout = pack.expert_layout().unwrap().unwrap();
    let meta = |k: &str| pack.metadata()[format!("deepseek41.{k}")].as_u64().unwrap() as usize;
    let (h, inter) = (meta("embedding_length"), meta("expert_feed_forward_length"));
    let want = manifest()[PACKS[0]]["expert_values"].clone();
    let mut want = want.as_array().unwrap().iter();
    let format = specrt::dequant::MXFP4;
    for layer in layout.experts.chunks(layout.experts_per_layer) {
        let stacks = specrt::weights::mxfp4_stacks(&pack, layer).unwrap();
        for (stack, (rows, cols)) in stacks.into_iter().zip([(inter, h), (inter, h), (h, inter)]) {
            let specrt::weights::Stacked::Block { packed, scales } = stack else { panic!("packed") };
            let padded = format.padded_cols(cols);
            let mut all = Vec::new();
            format.decode(&packed, &scales, &mut all).unwrap();
            assert_eq!(all.len(), layer.len() * rows * padded);
            let values: Vec<f32> = all.chunks(padded).flat_map(|r| r[..cols].to_vec()).collect();
            assert_eq!(float_hash(&values), want.next().unwrap().as_str().unwrap());
        }
    }
    assert!(want.next().is_none());
}

#[test]
fn no_module_of_a_pack_defines_a_device_function_twice() {
    for variant in ["f8", "q6k", "mxfp4"] {
        for pack in PACKS {
            let dir = Unpacked::new(&format!("once-{variant}"), pack);
            let path = with_engram_table(&dir, pack, variant);
            let spec = resolve_spec(path.to_str().unwrap()).unwrap();
            let mut runtime = spec.runtime.clone();
            runtime.offload.vram_budget = 1 << 30;
            for module in specrt::engine::native_modules(&spec, Some(256), Some(&runtime), &kir::Target::sm_120()).unwrap() {
                let source = module.source.to_string();
                let mut seen = std::collections::HashMap::<&str, usize>::new();
                for line in source.lines().filter(|l| l.contains("__device__") && l.ends_with(") {") && !l.starts_with(char::is_whitespace)) {
                    *seen.entry(line).or_default() += 1;
                }
                let unguarded: Vec<&str> = seen.into_iter().filter(|&(line, n)| n > 1 && !guarded(&source, line)).map(|(line, _)| line).collect();
                assert!(unguarded.is_empty(), "{pack} with a {variant} table: {unguarded:?}");
            }
        }
    }
}

fn guarded(source: &str, line: &str) -> bool {
    source.match_indices(line).all(|(at, _)| {
        let before = &source[..at];
        before.rfind("#ifndef ").is_some_and(|open| before.rfind("#endif").is_none_or(|close| close < open))
    })
}

#[test]
fn the_engram_table_of_a_pack_gathers_on_the_host_without_loading_the_table() {
    for variant in ["f8", "mxfp4", "q6k"] {
        let (dir, _) = open(&format!("engram-{variant}"), PACKS[0]);
        let path = with_engram_table(&dir, PACKS[0], variant);
        let path = path.to_str().unwrap();
        let mut spec = resolve_spec(path).unwrap();
        let ck = Checkpoint::for_repo(path).unwrap().renamed(&spec.tensors);
        ck.complete_prelude(&mut spec, 0).unwrap_or_else(|e| panic!("{variant}: {e:#}"));
        let prelude = spec.prelude.as_mut().unwrap();
        prelude.host.values_mut().for_each(|h| h.min_bytes = 0);
        let layer = prelude.layers[0];
        let tables = ck.host_prelude_tables(&spec, layer, layer).unwrap();
        let want = match variant {
            "f8" => manifest()[PACKS[0]]["values"][TABLE].clone(),
            v => manifest()["engram"][v]["values"].clone(),
        };
        let mut stored = std::collections::BTreeMap::new();
        for table in &tables {
            let mut rows = Vec::new();
            ck.host_rows(table, &(0..table.rows as i32).collect::<Vec<_>>(), &mut rows).unwrap();
            let source = specrt::weights::CheckpointRows::new(Checkpoint::for_repo(path).unwrap(), table.clone());
            let mut row = vec![0u8; source.row_bytes()];
            source.read_row(3, &mut row).unwrap();
            assert_eq!(row, rows[3 * row.len()..4 * row.len()], "{variant}");
            stored.insert(table.weight.clone(), rows);
        }
        let codes = &stored["table.weight"];
        let values = if variant == "q6k" {
            assert!(!stored.contains_key("table.scale"));
            codes.chunks(224).flat_map(|row| decoded(GgmlType::Q6K, &row[..210], 256)).collect()
        } else {
            let mut out = Vec::new();
            specrt::dequant::MXFP8.decode(codes, &stored["table.scale"], &mut out).unwrap();
            out
        };
        assert_eq!(float_hash(&values), want.as_str().unwrap(), "{variant}");
        spec.prelude.as_mut().unwrap().host.values_mut().for_each(|h| h.min_bytes = u64::MAX);
        for (weight, parts) in ck.stored_prelude(&spec, layer, layer).unwrap() {
            if let Some(hosted) = stored.get(&weight) {
                assert_eq!(&parts.parts.concat(), hosted, "{variant} {weight}");
            }
        }
        let kernels = specrt::codegen::prelude_kernels(&spec, 64, &kir::Target::sm_120()).unwrap_or_else(|e| panic!("{variant}: {e:#}"));
        let gather = kernels.iter().find(|k| k.name == "v41_engram_gather").unwrap();
        let source = kir::cuda::emit_module(std::slice::from_ref(gather)).unwrap().into_string();
        assert_eq!(source.contains("kir_q6k(table,"), variant == "q6k", "{variant}");
    }
}
