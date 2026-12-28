#[path = "../../specrt/tests/common/basalt_packs.rs"]
#[allow(dead_code)]
mod basalt_packs;
#[path = "../../specrt/tests/common/sized_pack.rs"]
#[allow(dead_code)]
mod sized_pack;

use inference_bench_core::fit;
use inference_bench_core::library::{Format, local_model_at, scan_folder, scan_hub};
use sized_pack::SizedPack;

#[test]
fn the_library_lists_a_pack_with_the_sizes_of_its_file() {
    let pack = SizedPack::new("library");
    let found = scan_folder(pack.file.parent().unwrap());
    assert_eq!(found.len(), 1, "{found:?}");
    let m = &found[0];
    assert_eq!((m.name.as_str(), m.format, m.format.label()), ("DeepSeek-V4.1-Flash-STQ", Format::Basalt, "basalt"));
    assert_eq!((m.architecture.as_str(), m.quant.as_str(), m.context_length), ("deepseek41", "STQ-PAIR1", Some(1_048_576)));
    assert_eq!(m.size_bytes, pack.sizes["file_bytes"].as_u64().unwrap());
    assert_eq!(m.model_id("specrt"), pack.file.display().to_string());
    assert_eq!(local_model_at(&pack.file).as_ref(), Some(m));

    let d = fit::describe(m).unwrap();
    assert_eq!(d.source, "basalt pack");
    let stored = d.spec.stored.as_ref().unwrap();
    assert_eq!(d.anatomy.total_bytes + stored.drafter + stored.projector, stored.total());
    assert_eq!(d.anatomy.moe.as_ref().unwrap().routed_bytes, pack.section("experts"));
}

#[test]
fn support_for_a_pack_is_what_the_engine_says() {
    let pack = SizedPack::new("support");
    let m = local_model_at(&pack.file).unwrap();
    let why = specrt::gguf::Gguf::open(&pack.file).unwrap().unsupported();
    let s = m.support_for("specrt").unwrap();
    assert_eq!(s.supported, why.is_none());
    if let Some(why) = why {
        assert_eq!(s.reason, why);
    }
    assert!(m.support_for("specrt (wgpu)").is_some());
}

#[test]
fn a_pack_in_parts_is_one_model_and_a_broken_one_says_why() {
    let (dir, opened) = basalt_packs::open("library-parts", "tiny-deepseek-v41-stq");
    let first = dir.file("tiny-deepseek-v41-stq", 0);
    let folder = first.parent().unwrap().to_path_buf();
    let found = scan_folder(&folder);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].name, "tiny-deepseek-v41-stq");
    assert_eq!(found[0].path, first);
    assert_eq!(found[0].files.len(), opened.parts().len());
    let bytes: u64 = opened.parts().iter().map(|p| std::fs::metadata(p).unwrap().len()).sum();
    assert_eq!(found[0].size_bytes, bytes);

    std::fs::remove_file(dir.file("tiny-deepseek-v41-stq", 1)).unwrap();
    let broken = scan_folder(&folder);
    assert_eq!(broken.len(), 1, "{broken:?}");
    let s = broken[0].support_for("specrt").unwrap();
    assert!(!s.supported && s.reason.contains("missing"), "{}", s.reason);
}

#[test]
fn a_pack_in_the_hub_is_named_with_its_repo() {
    let pack = SizedPack::new("hub");
    let hub = pack.file.parent().unwrap().join("hub");
    let snap = hub.join("models--acme--packs/snapshots/abc");
    std::fs::create_dir_all(&snap).unwrap();
    std::fs::rename(&pack.file, snap.join("Flash.basalt")).unwrap();
    let found = scan_hub(&hub);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!((found[0].name.as_str(), found[0].repo.as_str()), ("acme/packs Flash", "acme/packs"));
    assert_eq!(found[0].model_id("specrt"), snap.join("Flash.basalt").display().to_string());
}
