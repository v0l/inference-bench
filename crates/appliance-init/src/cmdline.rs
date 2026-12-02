pub const CONFIG_KEY: &str = "ib.config";
pub const PIN_KEY: &str = "ib.config_pin";
pub const RDMA_ADDR_KEY: &str = "rdma.addr";

#[derive(Debug, Default, Clone)]
pub struct Cmdline {
    pub words: Vec<(String, Option<String>)>,
}

fn split(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut word = String::new();
    let mut quoted = false;
    for c in text.chars() {
        match c {
            '"' => quoted = !quoted,
            c if c.is_whitespace() && !quoted => {
                if !word.is_empty() {
                    words.push(std::mem::take(&mut word));
                }
            }
            c => word.push(c),
        }
    }
    if !word.is_empty() {
        words.push(word);
    }
    words
}

impl Cmdline {
    pub fn parse(text: &str) -> Self {
        let words = split(text)
            .into_iter()
            .map(|w| match w.split_once('=') {
                Some((k, v)) => (k.to_string(), Some(v.to_string())),
                None => (w, None),
            })
            .collect();
        Self { words }
    }

    pub fn read() -> Self {
        Self::parse(&std::fs::read_to_string("/proc/cmdline").unwrap_or_default())
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.words.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v.as_deref().unwrap_or(""))
    }

    pub fn all(&self, key: &str) -> Vec<String> {
        self.words.iter().filter(|(k, _)| k == key).filter_map(|(_, v)| v.clone()).collect()
    }

    pub fn server_keys(&self) -> Vec<(String, String)> {
        self.words
            .iter()
            .filter(|(k, _)| k != CONFIG_KEY && k != PIN_KEY)
            .filter_map(|(k, v)| {
                let key = k.strip_prefix("ib.")?;
                (!key.is_empty())
                    .then(|| (key.to_string(), v.clone().unwrap_or_else(|| "true".into())))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ib_keys_become_server_keys_and_the_last_word_wins() {
        let c = Cmdline::parse(
            "BOOT_IMAGE=/x console=ttyS0 quiet ib.bind=0.0.0.0:8080 ib.config=/data/a.toml ib.config_pin=sha256//x ib.lazy_load ib.specs.auto_update=false ip=dhcp ip=off\n",
        );
        assert_eq!(
            c.server_keys(),
            vec![
                ("bind".into(), "0.0.0.0:8080".into()),
                ("lazy_load".into(), "true".into()),
                ("specs.auto_update".into(), "false".into())
            ]
        );
        assert_eq!(c.get("ip"), Some("off"));
        assert_eq!(c.get("quiet"), Some(""));
        assert_eq!(c.get(CONFIG_KEY), Some("/data/a.toml"));
        assert_eq!(c.get(PIN_KEY), Some("sha256//x"));
        assert_eq!(c.get("missing"), None);
        let r = Cmdline::parse("rdma.addr=eth1=10.0.0.1/24 x rdma.addr=eth2=10.0.1.1/24");
        assert_eq!(r.all(RDMA_ADDR_KEY), vec!["eth1=10.0.0.1/24", "eth2=10.0.1.1/24"]);
        assert!(r.server_keys().is_empty());
    }

    #[test]
    fn quoted_values_keep_their_spaces() {
        let c = Cmdline::parse("ib.reasoning_wrapup=\"Stop now.\" x");
        assert_eq!(c.server_keys(), vec![("reasoning_wrapup".into(), "Stop now.".into())]);
    }
}
