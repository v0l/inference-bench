use std::path::Path;

fn workflows() -> Vec<(String, String)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.github/workflows");
    std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| matches!(p.extension().and_then(|e| e.to_str()), Some("yml" | "yaml")))
        .map(|p| {
            let text = std::fs::read_to_string(&p).unwrap().replace("\r\n", "\n");
            (p.file_name().unwrap().to_string_lossy().into_owned(), text)
        })
        .collect()
}

#[test]
fn checkout_ref_never_comes_from_the_tag_input() {
    let mut bad = Vec::new();
    for (name, text) in workflows() {
        for (i, line) in text.lines().enumerate() {
            let t = line.trim();
            if t.starts_with("ref:") && t.contains("inputs.") {
                bad.push(format!("{name}:{}: {t}", i + 1));
            }
        }
    }
    assert!(bad.is_empty(), "checkout ref fed from an input: {bad:#?}");
}
