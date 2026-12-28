use serde_json::Value;
use sha2::{Digest, Sha256};
use specrt::basalt::Pack;
use specrt::chat::ChatTemplate;
use specrt::engine::resolve_spec;
use specrt::gguf::{GgmlType, Gguf};
use specrt::spec::Spec;
use specrt::weights::Checkpoint;
use std::io::Read;
use std::path::{Path, PathBuf};

const PACKS: [&str; 2] = ["tiny-deepseek-v41", "tiny-deepseek-v41-stq"];

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/basalt")
}

fn manifest() -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixtures().join("manifest.json")).unwrap()).unwrap()
}

struct Unpacked(PathBuf);

impl Unpacked {
    fn new(test: &str, pack: &str) -> Unpacked {
        let dir = std::env::temp_dir().join(format!("basalt-{test}-{pack}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for f in manifest()[pack]["files"].as_array().unwrap() {
            let name = f.as_str().unwrap();
            let packed = std::fs::File::open(fixtures().join(format!("{name}.gz"))).unwrap();
            let mut bytes = Vec::new();
            flate2::read::GzDecoder::new(packed).read_to_end(&mut bytes).unwrap();
            std::fs::write(dir.join(name), bytes).unwrap();
        }
        Unpacked(dir)
    }

    fn file(&self, pack: &str, part: usize) -> PathBuf {
        self.0.join(manifest()[pack]["files"][part].as_str().unwrap())
    }
}

impl Drop for Unpacked {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn hash(data: &[u8]) -> String {
    Sha256::digest(data).iter().map(|b| format!("{b:02x}")).collect()
}

fn open(test: &str, pack: &str) -> (Unpacked, Pack) {
    let dir = Unpacked::new(test, pack);
    let opened = Pack::open(&dir.file(pack, 0)).unwrap();
    (dir, opened)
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
    let config = std::fs::read_to_string(fixtures().join("config.json")).unwrap();
    let mut want = Spec::from_hf_config_serving(&config).unwrap();
    for name in PACKS {
        let (dir, _) = open("spec", name);
        let path = dir.file(name, 0);
        let got = resolve_spec(path.to_str().unwrap()).unwrap();
        want.name = got.name.clone();
        want.repo = got.repo.clone();
        want.mtp = None;
        want.vision = None;
        assert_eq!(got.dims, want.dims, "{name}");
        assert_eq!(got.layers, want.layers, "{name}");
        assert_eq!(got.moe, want.moe, "{name}");
        assert_eq!(got.prelude, want.prelude, "{name}");
        assert_eq!(got, want, "{name}");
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
            if matches!(want.kind, GgmlType::F32 | GgmlType::Bf16) {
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
