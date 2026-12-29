use std::collections::BTreeSet;

#[test]
fn every_module_with_a_tile_scan_defines_the_constants_and_kernels_it_uses() {
    let used = fancy_regex::Regex::new(r"\b(?:FM|DM|DC)_[A-Z][A-Z_]*\b").unwrap();
    let defined = fancy_regex::Regex::new(r"constexpr \w+ ((?:FM|DM|DC)_[A-Z_]+) =").unwrap();
    let mut tiled = BTreeSet::new();
    let mut bad = Vec::new();
    for (name, spec) in super::compile_plan::all_specs() {
        for planes in [1, 2] {
            let target = kir::Target::sm_120();
            let Ok(module) = specrt::codegen::Module::generate_kv(&spec, 256, planes, &target) else { continue };
            let source = module.source.to_string();
            let have: BTreeSet<&str> = defined.captures_iter(&source).map(|c| c.unwrap().get(1).unwrap().as_str()).collect();
            let missing: BTreeSet<&str> = used.find_iter(&source).map(|m| m.unwrap().as_str()).filter(|n| !have.contains(n)).collect();
            if !missing.is_empty() {
                bad.push(format!("{name} planes {planes}: {missing:?} undefined"));
            }
            for k in specrt::codegen::described_kernels(&spec, planes, 256, &target).unwrap().iter().flatten().filter(|k| k.tile_scan()) {
                tiled.insert(name.clone());
                for n in [format!("{}_mma", k.name), format!("{}_mma_dec", k.name), "batch_decode_combine".to_string()] {
                    if !module.kernels.contains(&n.as_str()) {
                        bad.push(format!("{name} planes {planes}: {n} is not loaded"));
                    }
                }
                if !module.smem.contains_key("flash_mma") {
                    bad.push(format!("{name} planes {planes}: no shared memory for the tile scan"));
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    assert!(tiled.contains("tiny-gpt-oss"), "{tiled:?}");
    eprintln!("tiled: {tiled:?}");
}
