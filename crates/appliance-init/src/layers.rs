use toml::{Table, Value};

pub fn merge(base: &mut Table, over: Table) {
    for (k, v) in over {
        match (base.get_mut(&k), v) {
            (Some(Value::Table(b)), Value::Table(o)) => merge(b, o),
            (_, v) => {
                base.insert(k, v);
            }
        }
    }
}

pub fn value(text: &str) -> Value {
    format!("v = {text}")
        .parse::<Table>()
        .ok()
        .and_then(|mut t| t.remove("v"))
        .unwrap_or_else(|| Value::String(text.to_string()))
}

pub fn set_dotted(table: &mut Table, key: &str, v: Value) {
    let mut parts: Vec<&str> = key.split('.').collect();
    let last = parts.pop().unwrap_or(key);
    let mut at = table;
    for p in parts {
        if !matches!(at.get(p), Some(Value::Table(_))) {
            at.insert(p.to_string(), Value::Table(Table::new()));
        }
        at = match at.get_mut(p) {
            Some(Value::Table(t)) => t,
            _ => unreachable!(),
        };
    }
    at.insert(last.to_string(), v);
}

pub fn layered(files: &[(String, String)], keys: &[(String, String)]) -> Result<Table, String> {
    let mut out = Table::new();
    for (name, text) in files {
        let t: Table = text.parse().map_err(|e| format!("{name}: {e}"))?;
        merge(&mut out, t);
    }
    for (k, v) in keys {
        set_dotted(&mut out, k, value(v));
    }
    Ok(out)
}

pub fn bind_port(config: &Table) -> u16 {
    config
        .get("bind")
        .and_then(Value::as_str)
        .and_then(|b| b.rsplit_once(':'))
        .and_then(|(_, p)| p.parse().ok())
        .unwrap_or(8080)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn files(list: &[&str]) -> Vec<(String, String)> {
        list.iter().enumerate().map(|(i, t)| (format!("f{i}"), t.to_string())).collect()
    }

    #[test]
    fn the_image_file_then_the_data_disk_then_the_command_line_win_in_turn() {
        let image = "bind = '127.0.0.1:8080'\nmax_concurrent = 2\n[specs]\nauto_update = true\nrepo = 'a/b'\n[[models]]\nid = 'w'\nmodel = '/m'\n";
        let disk = "max_concurrent = 3\napi_keys = ['sk-disk']\n[specs]\nauto_update = false\n";
        let keys = vec![
            ("bind".to_string(), "0.0.0.0:8080".to_string()),
            ("specs.update_hours".to_string(), "6".to_string()),
            ("lazy_load".to_string(), "true".to_string()),
        ];
        let t = layered(&files(&[image, disk]), &keys).unwrap();
        assert_eq!(t["bind"].as_str(), Some("0.0.0.0:8080"));
        assert_eq!(t["max_concurrent"].as_integer(), Some(3));
        assert_eq!(t["api_keys"].as_array().unwrap()[0].as_str(), Some("sk-disk"));
        assert_eq!(t["specs"]["auto_update"].as_bool(), Some(false));
        assert_eq!(t["specs"]["repo"].as_str(), Some("a/b"));
        assert_eq!(t["specs"]["update_hours"].as_integer(), Some(6));
        assert_eq!(t["lazy_load"].as_bool(), Some(true));
        assert_eq!(t["models"].as_array().unwrap().len(), 1);
        assert_eq!(bind_port(&t), 8080);
    }

    #[test]
    fn a_broken_file_is_named_in_the_error() {
        let err = layered(&files(&["ok = 1", "bind = "]), &[]).unwrap_err();
        assert!(err.starts_with("f1:"), "{err}");
    }

    #[test]
    fn command_line_values_parse_as_toml_or_stay_strings() {
        assert_eq!(value("4"), Value::Integer(4));
        assert_eq!(value("['a', 'b']").as_array().unwrap().len(), 2);
        assert_eq!(value("/models/x"), Value::String("/models/x".into()));
        assert_eq!(value("0.0.0.0:9000"), Value::String("0.0.0.0:9000".into()));
    }

    #[test]
    fn a_dotted_key_replaces_a_scalar_in_its_way() {
        let mut t: Table = "specs = 1".parse().unwrap();
        set_dotted(&mut t, "specs.url", value("http://x"));
        assert_eq!(t["specs"]["url"].as_str(), Some("http://x"));
    }
}
