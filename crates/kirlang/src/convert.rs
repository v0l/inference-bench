use kir::module;

pub fn convert(toml_text: &str) -> Result<String, String> {
    let kir_text = module::from_toml(toml_text)?;
    let back = module::to_table(&kir_text).map_err(|e| format!("the converted text does not parse: {e}"))?;
    let want: toml::Table = toml::from_str(toml_text).map_err(|e| e.to_string())?;
    let want = with_kind(want);
    if back != want {
        return Err("the converted text loads to different data".into());
    }
    Ok(kir_text)
}

fn with_kind(mut table: toml::Table) -> toml::Table {
    table.remove("kind").filter(|k| k.as_str() != Some(module::PLAIN_KIND)).into_iter().for_each(|k| {
        table.insert("kind".into(), k);
    });
    table
}

pub fn split(text: &str) -> Option<(&str, &str)> {
    let at = text.match_indices("\nfamily ").map(|m| m.0 + 1).next()?;
    let first = text.lines().map(str::trim).find(|l| !l.is_empty() && !l.starts_with("//"))?;
    ["import ", "fn ", "kernel ", "block "].iter().any(|k| first.starts_with(k)).then(|| text.split_at(at))
}

pub fn normalize(text: &str) -> Result<std::borrow::Cow<'_, str>, String> {
    if split(text).is_some() || module::is_native_kernel(text) || module::is_module(text) { to_toml(text).map(Into::into) } else { Ok(text.into()) }
}

pub fn to_toml(src: &str) -> Result<String, String> {
    let src = split(src).map_or(src, |s| s.1);
    if module::is_native_kernel(src) {
        let m = crate::parse(src).map_err(|e| e.to_string())?;
        let texts = crate::toml(&m).map_err(|e| e.to_string())?;
        let [text] = texts.as_slice() else { return Err("a spec file holds one kernel".into()) };
        return Ok(text.clone());
    }
    if module::is_module(src) {
        return module::to_toml(src);
    }
    Err("not a .kir file: it starts with neither a kernel nor a spec header".into())
}
