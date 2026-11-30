use std::collections::BTreeMap;
use std::io::Write;

#[derive(Debug, Clone, PartialEq)]
pub enum Node {
    Dir,
    File { data: Vec<u8>, mode: u32 },
    Symlink(String),
    CharDev { major: u32, minor: u32, mode: u32 },
}

#[derive(Debug, Default)]
pub struct Tree {
    pub nodes: BTreeMap<String, Node>,
}

pub fn clean(path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for p in path.split('/') {
        match p {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            p => parts.push(p),
        }
    }
    parts.join("/")
}

impl Tree {
    fn parents(&mut self, path: &str) {
        let mut at = String::new();
        let parts: Vec<&str> = path.split('/').collect();
        for p in &parts[..parts.len().saturating_sub(1)] {
            if !at.is_empty() {
                at.push('/');
            }
            at.push_str(p);
            self.nodes.entry(at.clone()).or_insert(Node::Dir);
        }
    }

    pub fn insert(&mut self, path: &str, node: Node) {
        let path = clean(path);
        if path.is_empty() {
            return;
        }
        self.parents(&path);
        self.nodes.insert(path, node);
    }

    pub fn dir(&mut self, path: &str) {
        let path = clean(path);
        self.parents(&path);
        self.nodes.entry(path).or_insert(Node::Dir);
    }

    pub fn file_bytes(&self) -> u64 {
        self.nodes
            .values()
            .map(|n| if let Node::File { data, .. } = n { data.len() as u64 } else { 0 })
            .sum()
    }
}

fn pad4(out: &mut Vec<u8>) {
    while !out.len().is_multiple_of(4) {
        out.push(0);
    }
}

fn header(
    out: &mut Vec<u8>,
    ino: u32,
    mode: u32,
    nlink: u32,
    size: usize,
    rdev: (u32, u32),
    name: &str,
) {
    let fields =
        [ino, mode, 0, 0, nlink, 0, size as u32, 0, 0, rdev.0, rdev.1, name.len() as u32 + 1, 0];
    out.extend_from_slice(b"070701");
    for f in fields {
        let _ = write!(out, "{f:08X}");
    }
    out.extend_from_slice(name.as_bytes());
    out.push(0);
    pad4(out);
}

pub fn newc(tree: &Tree) -> Vec<u8> {
    let mut out = Vec::new();
    for (i, (name, node)) in tree.nodes.iter().enumerate() {
        let ino = i as u32 + 1;
        let (mode, nlink, data, rdev): (u32, u32, &[u8], (u32, u32)) = match node {
            Node::Dir => (0o040755, 2, &[], (0, 0)),
            Node::File { data, mode } => (0o100000 | (mode & 0o7777), 1, data.as_slice(), (0, 0)),
            Node::Symlink(target) => (0o120777, 1, target.as_bytes(), (0, 0)),
            Node::CharDev { major, minor, mode } => {
                (0o020000 | (mode & 0o7777), 1, &[], (*major, *minor))
            }
        };
        header(&mut out, ino, mode, nlink, data.len(), rdev, name);
        out.extend_from_slice(data);
        pad4(&mut out);
    }
    header(&mut out, 0, 0, 1, 0, (0, 0), "TRAILER!!!");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(h: &[u8], i: usize) -> u32 {
        u32::from_str_radix(std::str::from_utf8(&h[6 + i * 8..14 + i * 8]).unwrap(), 16).unwrap()
    }

    #[test]
    fn entries_are_aligned_parents_come_first_and_the_trailer_ends_it() {
        let mut t = Tree::default();
        t.insert("/usr/bin/x", Node::File { data: b"hello".to_vec(), mode: 0o755 });
        t.insert("dev/console", Node::CharDev { major: 5, minor: 1, mode: 0o600 });
        t.insert("lib", Node::Symlink("usr/lib".into()));
        assert_eq!(clean("/opt/app/bin/../lib/./a.so"), "opt/app/lib/a.so");
        let a = newc(&t);
        let names: Vec<&String> = t.nodes.keys().collect();
        assert_eq!(names, ["dev", "dev/console", "lib", "usr", "usr/bin", "usr/bin/x"]);
        let mut at = 0;
        let mut seen = Vec::new();
        loop {
            assert_eq!(at % 4, 0);
            let h = &a[at..at + 110];
            assert_eq!(&h[..6], b"070701");
            let size = field(h, 6) as usize;
            let namesize = field(h, 11) as usize;
            let name =
                std::str::from_utf8(&a[at + 110..at + 110 + namesize - 1]).unwrap().to_string();
            let data_at = (at + 110 + namesize).next_multiple_of(4);
            let data = &a[data_at..data_at + size];
            if name == "usr/bin/x" {
                assert_eq!(data, b"hello");
                assert_eq!(field(h, 1), 0o100755);
            }
            if name == "dev/console" {
                assert_eq!((field(h, 1), field(h, 9), field(h, 10)), (0o020600, 5, 1));
            }
            if name == "lib" {
                assert_eq!(data, b"usr/lib");
            }
            at = (data_at + size).next_multiple_of(4);
            seen.push(name.clone());
            if name == "TRAILER!!!" {
                break;
            }
        }
        assert_eq!(at, a.len());
        assert_eq!(seen.len(), 7);
    }
}
