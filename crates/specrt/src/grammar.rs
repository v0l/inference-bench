use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

const MAX_DEPTH: usize = 128;
const ANY: u32 = 0;
const ANY_OBJECT: u32 = 1;

#[derive(Clone, Debug)]
enum Node {
    AnyOf(Vec<u32>),
    Object { props: Vec<Prop>, extra: Option<u32> },
    Array { items: u32 },
    Str,
    Num { int: bool },
    Lit(u32),
    Seq(Vec<(u32, bool)>),
    Raw(u32),
}

#[derive(Clone, Debug)]
struct Prop {
    key: u32,
    node: u32,
    required: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Frame {
    Value(u32),
    Lit(u32, u16),
    Str { cont: u8, esc: u8 },
    Num { phase: u8, int: bool },
    Obj { node: u32, next: u16, phase: u8 },
    Arr { node: u32, phase: u8 },
    Seq { node: u32, next: u16 },
    Raw { lit: u32, matched: u16 },
}

type Stack = Vec<Frame>;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct State(Vec<Stack>);

impl State {
    fn is_dead(&self) -> bool {
        self.0.is_empty()
    }
}

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

fn num_complete(phase: u8) -> bool {
    matches!(phase, 2 | 3 | 5 | 8)
}

fn num_step(phase: u8, int: bool, b: u8) -> Option<u8> {
    let digit = b.is_ascii_digit();
    match phase {
        1 => match b {
            b'0' => Some(2),
            b'1'..=b'9' => Some(3),
            _ => None,
        },
        2 | 3 | 5 | 8 if digit && phase == 3 => Some(3),
        2 | 3 if b == b'.' && !int => Some(4),
        2 | 3 | 5 if matches!(b, b'e' | b'E') && !int => Some(6),
        4 | 5 if digit => Some(5),
        6 => match b {
            b'+' | b'-' => Some(7),
            _ if digit => Some(8),
            _ => None,
        },
        7 | 8 if digit => Some(8),
        _ => None,
    }
}

struct Compiled {
    nodes: Vec<Node>,
    lits: Vec<Vec<u8>>,
}

impl Compiled {
    fn new() -> Self {
        let mut c = Compiled { nodes: Vec::new(), lits: Vec::new() };
        c.nodes.push(Node::AnyOf(Vec::new()));
        c.nodes.push(Node::Object { props: Vec::new(), extra: Some(ANY) });
        let array = c.push(Node::Array { items: ANY });
        let string = c.push(Node::Str);
        let number = c.push(Node::Num { int: false });
        let t = c.literal(b"true");
        let f = c.literal(b"false");
        let n = c.literal(b"null");
        c.nodes[ANY as usize] = Node::AnyOf(vec![ANY_OBJECT, array, string, number, t, f, n]);
        c
    }

    fn push(&mut self, node: Node) -> u32 {
        self.nodes.push(node);
        (self.nodes.len() - 1) as u32
    }

    fn lit_id(&mut self, bytes: &[u8]) -> u32 {
        if let Some(i) = self.lits.iter().position(|l| l == bytes) {
            return i as u32;
        }
        self.lits.push(bytes.to_vec());
        (self.lits.len() - 1) as u32
    }

    fn literal(&mut self, bytes: &[u8]) -> u32 {
        let id = self.lit_id(bytes);
        self.push(Node::Lit(id))
    }

    fn from_schema(schema: &Value) -> Result<(Self, u32), String> {
        let mut c = Compiled::new();
        let mut refs = HashMap::new();
        let root = c.schema(schema, schema, &mut refs, 0)?;
        Ok((c, root))
    }

    fn schema(&mut self, root: &Value, s: &Value, refs: &mut HashMap<String, u32>, depth: usize) -> Result<u32, String> {
        if depth > 64 {
            return Err("schema nests too deeply".into());
        }
        let obj = match s {
            Value::Bool(true) => return Ok(ANY),
            Value::Bool(false) => return Err("schema false matches nothing".into()),
            Value::Object(o) => o,
            _ => return Err("a schema must be an object or a boolean".into()),
        };
        if let Some(r) = obj.get("$ref") {
            let path = r.as_str().ok_or("$ref must be a string")?;
            if let Some(&id) = refs.get(path) {
                return Ok(id);
            }
            let pointer = path.strip_prefix('#').ok_or_else(|| format!("only local $ref is supported, got {path:?}"))?;
            let target = root.pointer(pointer).ok_or_else(|| format!("$ref {path:?} does not resolve"))?;
            let id = self.push(Node::AnyOf(Vec::new()));
            refs.insert(path.to_string(), id);
            let inner = self.schema(root, target, refs, depth + 1)?;
            if inner == id {
                return Err(format!("$ref {path:?} refers to itself"));
            }
            self.nodes[id as usize] = Node::AnyOf(vec![inner]);
            return Ok(id);
        }
        if let Some(v) = obj.get("const") {
            return Ok(self.values(std::slice::from_ref(v)));
        }
        if let Some(v) = obj.get("enum") {
            let list = v.as_array().filter(|a| !a.is_empty()).ok_or("enum must be a non-empty array")?;
            return Ok(self.values(list));
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(v) = obj.get(key) {
                let list = v.as_array().filter(|a| !a.is_empty()).ok_or_else(|| format!("{key} must be a non-empty array"))?;
                let mut alts = Vec::new();
                for item in list {
                    alts.push(self.schema(root, item, refs, depth + 1)?);
                }
                return Ok(self.push(Node::AnyOf(alts)));
            }
        }
        if let Some(v) = obj.get("allOf") {
            return match v.as_array().map(|a| a.as_slice()) {
                Some([one]) => self.schema(root, one, refs, depth + 1),
                _ => Err("allOf is only supported with a single schema".into()),
            };
        }
        match obj.get("type") {
            Some(Value::String(t)) => self.typed(root, obj, t, refs, depth),
            Some(Value::Array(types)) if !types.is_empty() => {
                let mut alts = Vec::new();
                for t in types {
                    alts.push(self.typed(root, obj, t.as_str().ok_or("type entries must be strings")?, refs, depth)?);
                }
                Ok(self.push(Node::AnyOf(alts)))
            }
            Some(_) => Err("type must be a string or a non-empty array".into()),
            None if obj.contains_key("properties") => self.typed(root, obj, "object", refs, depth),
            None if obj.contains_key("items") => self.typed(root, obj, "array", refs, depth),
            None => Ok(ANY),
        }
    }

    fn raw_lit(&mut self, text: &str) -> u32 {
        let id = self.lit_id(text.as_bytes());
        self.push(Node::Lit(id))
    }

    fn xml_param(&mut self, params: &Value, key: &str, schema: &Value, refs: &mut HashMap<String, u32>) -> Result<u32, String> {
        let open = self.raw_lit(&format!("<parameter={key}>\n"));
        let close_text = "\n</parameter>\n";
        let strings: Option<Vec<&str>> = schema.get("enum").and_then(|e| e.as_array()).and_then(|e| e.iter().map(|v| v.as_str()).collect());
        let (value, close) = match (strings, schema.get("type").and_then(|t| t.as_str())) {
            (Some(list), _) if !list.is_empty() => {
                let alts: Vec<u32> = list.iter().map(|v| self.raw_lit(v)).collect();
                (self.push(Node::AnyOf(alts)), self.raw_lit(close_text))
            }
            (_, Some("string")) => {
                let end = self.lit_id(b"\n</parameter>");
                (self.push(Node::Raw(end)), self.raw_lit("\n"))
            }
            _ => (self.schema(params, schema, refs, 1)?, self.raw_lit(close_text)),
        };
        Ok(self.push(Node::Seq(vec![(open, false), (value, false), (close, false)])))
    }

    fn tool_call(&mut self, tool: &Value, xml: bool) -> Result<u32, String> {
        let function = &tool["function"];
        let name = function["name"].as_str().ok_or("a tool needs a name")?;
        let params = &function["parameters"];
        let mut elems = Vec::new();
        if xml {
            elems.push((self.raw_lit(&format!("<tool_call>\n<function={name}>\n")), false));
            if let Some(props) = params["properties"].as_object() {
                let required: Vec<&str> = params["required"].as_array().map(|r| r.iter().filter_map(|x| x.as_str()).collect()).unwrap_or_default();
                for (key, sub) in props {
                    let mut refs = HashMap::new();
                    let node = self.xml_param(params, key, sub, &mut refs)?;
                    elems.push((node, !required.contains(&key.as_str())));
                }
            }
            elems.push((self.raw_lit("</function>\n</tool_call>"), false));
        } else {
            let head = format!("<tool_call>\n{{\"name\": {}, \"arguments\": ", Value::String(name.to_string()));
            elems.push((self.raw_lit(&head), false));
            let args = match params {
                Value::Object(_) => self.schema(params, params, &mut HashMap::new(), 1)?,
                _ => self.raw_lit("{}"),
            };
            elems.push((args, false));
            elems.push((self.raw_lit("}\n</tool_call>"), false));
        }
        Ok(self.push(Node::Seq(elems)))
    }

    fn tools(tools: &[Value], xml: bool, only: Option<&str>) -> Result<(Self, u32), String> {
        let mut c = Compiled::new();
        let mut alts = Vec::new();
        for tool in tools {
            if only.is_some_and(|n| tool["function"]["name"].as_str() != Some(n)) {
                continue;
            }
            alts.push(c.tool_call(tool, xml)?);
        }
        if alts.is_empty() {
            return Err(match only {
                Some(n) => format!("tool_choice names {n:?}, which is not in tools"),
                None => "tool_choice required needs at least one tool".into(),
            });
        }
        let root = if alts.len() == 1 { alts[0] } else { c.push(Node::AnyOf(alts)) };
        Ok((c, root))
    }

    fn values(&mut self, list: &[Value]) -> u32 {
        let alts: Vec<u32> = list.iter().map(|v| self.literal(v.to_string().as_bytes())).collect();
        if alts.len() == 1 { alts[0] } else { self.push(Node::AnyOf(alts)) }
    }

    fn typed(&mut self, root: &Value, obj: &serde_json::Map<String, Value>, t: &str, refs: &mut HashMap<String, u32>, depth: usize) -> Result<u32, String> {
        Ok(match t {
            "string" => self.push(Node::Str),
            "number" => self.push(Node::Num { int: false }),
            "integer" => self.push(Node::Num { int: true }),
            "boolean" => {
                let a = self.literal(b"true");
                let b = self.literal(b"false");
                self.push(Node::AnyOf(vec![a, b]))
            }
            "null" => self.literal(b"null"),
            "array" => {
                let items = match obj.get("items") {
                    Some(i) => self.schema(root, i, refs, depth + 1)?,
                    None => ANY,
                };
                self.push(Node::Array { items })
            }
            "object" => {
                let required: Vec<&str> = obj.get("required").and_then(|r| r.as_array()).map(|r| r.iter().filter_map(|x| x.as_str()).collect()).unwrap_or_default();
                let mut props = Vec::new();
                if let Some(p) = obj.get("properties") {
                    for (name, sub) in p.as_object().ok_or("properties must be an object")? {
                        let key = self.lit_id(Value::String(name.clone()).to_string().as_bytes());
                        let node = self.schema(root, sub, refs, depth + 1)?;
                        props.push(Prop { key, node, required: required.contains(&name.as_str()) });
                    }
                }
                for name in &required {
                    if !obj.get("properties").is_some_and(|p| p.get(*name).is_some()) {
                        return Err(format!("required property {name:?} is not declared in properties"));
                    }
                }
                let extra = {
                    match obj.get("additionalProperties") {
                        Some(Value::Bool(true)) => Some(ANY),
                        None if props.is_empty() => Some(ANY),
                        None => None,
                        Some(Value::Bool(false)) => None,
                        Some(sub) => Some(self.schema(root, sub, refs, depth + 1)?),
                    }
                };
                self.push(Node::Object { props, extra })
            }
            other => return Err(format!("unsupported type {other:?}")),
        })
    }
}

pub struct TokenTable {
    tokens: Vec<Vec<u8>>,
    trie: Vec<TrieNode>,
}

#[derive(Default)]
struct TrieNode {
    children: Vec<(u8, u32)>,
    tokens: Vec<u32>,
}

impl TokenTable {
    pub fn new(tokens: Vec<Vec<u8>>) -> Self {
        let mut trie = vec![TrieNode::default()];
        for (id, bytes) in tokens.iter().enumerate() {
            if bytes.is_empty() {
                continue;
            }
            let mut at = 0usize;
            for &b in bytes {
                at = match trie[at].children.iter().find(|c| c.0 == b) {
                    Some(c) => c.1 as usize,
                    None => {
                        trie.push(TrieNode::default());
                        let new = trie.len() - 1;
                        trie[at].children.push((b, new as u32));
                        new
                    }
                };
            }
            trie[at].tokens.push(id as u32);
        }
        TokenTable { tokens, trie }
    }

    pub fn from_tokenizer(tokenizer: &tokenizers::Tokenizer) -> Self {
        let vocab = tokenizer.get_vocab(true);
        let special: std::collections::HashSet<u32> = tokenizer.get_added_tokens_decoder().into_iter().filter(|(_, t)| t.special).map(|(id, _)| id).collect();
        let size = vocab.values().copied().max().map_or(0, |m| m as usize + 1);
        let mut tokens = vec![Vec::new(); size];
        for (text, id) in vocab {
            if !special.contains(&id) {
                tokens[id as usize] = token_bytes(&text);
            }
        }
        TokenTable::new(tokens)
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn bytes(&self, id: u32) -> &[u8] {
        self.tokens.get(id as usize).map_or(&[], |t| t.as_slice())
    }
}

fn byte_level_inverse(c: char) -> Option<u8> {
    let c = c as u32;
    if (0x21..=0x7e).contains(&c) || (0xa1..=0xac).contains(&c) || (0xae..=0xff).contains(&c) {
        return Some(c as u8);
    }
    let printable: Vec<u32> = (0x21..=0x7e).chain(0xa1..=0xac).chain(0xae..=0xff).collect();
    let mut extra = 0u32;
    for b in 0u32..256 {
        if !printable.contains(&b) {
            if 256 + extra == c {
                return Some(b as u8);
            }
            extra += 1;
        }
    }
    None
}

fn token_bytes(text: &str) -> Vec<u8> {
    if let Some(hex) = text.strip_prefix("<0x").and_then(|t| t.strip_suffix('>'))
        && let Ok(b) = u8::from_str_radix(hex, 16)
    {
        return vec![b];
    }
    let mapped: Option<Vec<u8>> = text.chars().map(byte_level_inverse).collect();
    match mapped {
        Some(bytes) => bytes,
        None => text.replace('\u{2581}', " ").into_bytes(),
    }
}

pub struct Grammar {
    compiled: Compiled,
    root: u32,
    table: Arc<TokenTable>,
    vocab: usize,
    stop: Vec<u32>,
    cache: Mutex<HashMap<State, Arc<Vec<u32>>>>,
}

impl PartialEq for Grammar {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl std::fmt::Debug for Grammar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Grammar(root {})", self.root)
    }
}

impl Grammar {
    pub fn json_object(table: Arc<TokenTable>, vocab: usize, stop: Vec<u32>) -> Arc<Grammar> {
        Arc::new(Grammar { compiled: Compiled::new(), root: ANY_OBJECT, table, vocab, stop, cache: Mutex::new(HashMap::new()) })
    }

    pub fn json_any(table: Arc<TokenTable>, vocab: usize, stop: Vec<u32>) -> Arc<Grammar> {
        Arc::new(Grammar { compiled: Compiled::new(), root: ANY, table, vocab, stop, cache: Mutex::new(HashMap::new()) })
    }

    pub fn cursor(self: &Arc<Self>) -> Cursor {
        Cursor { grammar: self.clone(), state: State(vec![vec![Frame::Value(self.root)]]) }
    }

    fn node(&self, n: u32) -> &Node {
        &self.compiled.nodes[n as usize]
    }

    fn feed(&self, mut st: Stack, b: u8, out: &mut Vec<Stack>) {
        let Some(top) = st.pop() else { return };
        match top {
            Frame::Value(n) => {
                if is_ws(b) {
                    st.push(Frame::Value(n));
                    out.push(st);
                } else {
                    self.begin(n, b, st, out);
                }
            }
            Frame::Lit(id, pos) => {
                let lit = &self.compiled.lits[id as usize];
                if lit[pos as usize] == b {
                    if (pos as usize) + 1 < lit.len() {
                        st.push(Frame::Lit(id, pos + 1));
                    }
                    out.push(st);
                }
            }
            Frame::Str { cont, esc } => {
                if let Some(next) = str_step(cont, esc, b) {
                    match next {
                        None => out.push(st),
                        Some((cont, esc)) => {
                            st.push(Frame::Str { cont, esc });
                            out.push(st);
                        }
                    }
                }
            }
            Frame::Num { phase, int } => match num_step(phase, int, b) {
                Some(p) => {
                    st.push(Frame::Num { phase: p, int });
                    out.push(st);
                }
                None if num_complete(phase) => self.feed(st, b, out),
                None => {}
            },
            Frame::Obj { node, next, phase } => self.feed_object(node, next, phase, st, b, out),
            Frame::Arr { node, phase } => self.feed_array(node, phase, st, b, out),
            Frame::Seq { node, next } => self.begin_seq(node, next as usize, b, st, out),
            Frame::Raw { lit, matched } => self.feed_raw(lit, matched, st, b, out),
        }
    }

    fn begin_seq(&self, n: u32, from: usize, b: u8, st: Stack, out: &mut Vec<Stack>) {
        let Node::Seq(elems) = self.node(n) else { return };
        for (j, &(elem, optional)) in elems.iter().enumerate().skip(from) {
            let mut cand = st.clone();
            if j + 1 < elems.len() {
                cand.push(Frame::Seq { node: n, next: (j + 1) as u16 });
            }
            self.begin(elem, b, cand, out);
            if !optional {
                break;
            }
        }
    }

    fn feed_raw(&self, lit: u32, matched: u16, mut st: Stack, b: u8, out: &mut Vec<Stack>) {
        let end = &self.compiled.lits[lit as usize];
        let next = if end[matched as usize] == b { matched + 1 } else { u16::from(b == end[0]) };
        if next as usize == end.len() {
            out.push(st);
        } else {
            st.push(Frame::Raw { lit, matched: next });
            out.push(st);
        }
    }

    fn begin(&self, n: u32, b: u8, mut st: Stack, out: &mut Vec<Stack>) {
        if st.len() >= MAX_DEPTH {
            return;
        }
        match self.node(n) {
            Node::AnyOf(alts) => {
                for &a in alts {
                    self.begin(a, b, st.clone(), out);
                }
            }
            Node::Lit(id) => {
                let lit = &self.compiled.lits[*id as usize];
                if lit[0] == b {
                    if lit.len() > 1 {
                        st.push(Frame::Lit(*id, 1));
                    }
                    out.push(st);
                }
            }
            Node::Str => {
                if b == b'"' {
                    st.push(Frame::Str { cont: 0, esc: 0 });
                    out.push(st);
                }
            }
            Node::Num { int } => {
                let phase = match b {
                    b'-' => 1,
                    b'0' => 2,
                    b'1'..=b'9' => 3,
                    _ => return,
                };
                st.push(Frame::Num { phase, int: *int });
                out.push(st);
            }
            Node::Seq(_) => self.begin_seq(n, 0, b, st, out),
            Node::Raw(lit) => self.feed_raw(*lit, 0, st, b, out),
            Node::Array { .. } => {
                if b == b'[' {
                    st.push(Frame::Arr { node: n, phase: 0 });
                    out.push(st);
                }
            }
            Node::Object { .. } => {
                if b == b'{' {
                    st.push(Frame::Obj { node: n, next: 0, phase: 0 });
                    out.push(st);
                }
            }
        }
    }

    fn closable(props: &[Prop], next: usize) -> bool {
        props[next.min(props.len())..].iter().all(|p| !p.required)
    }

    fn feed_object(&self, n: u32, next: u16, phase: u8, mut st: Stack, b: u8, out: &mut Vec<Stack>) {
        let Node::Object { props, extra } = self.node(n) else { return };
        let keep = |st: &mut Stack, next: u16, phase: u8| st.push(Frame::Obj { node: n, next, phase });
        if is_ws(b) {
            keep(&mut st, next, phase);
            out.push(st);
            return;
        }
        let next_i = next as usize;
        match phase {
            0 | 1 => {
                if b == b'}' && phase == 0 {
                    if props.is_empty() || Self::closable(props, next_i) {
                        out.push(st);
                    }
                } else if b == b'"' {
                    if extra.is_some() && Self::closable(props, next_i) {
                        let mut cand = st.clone();
                        keep(&mut cand, props.len() as u16, 2);
                        cand.push(Frame::Str { cont: 0, esc: 0 });
                        out.push(cand);
                    }
                    for j in next_i..props.len() {
                        let mut cand = st.clone();
                        keep(&mut cand, j as u16, 2);
                        cand.push(Frame::Lit(props[j].key, 1));
                        out.push(cand);
                        if props[j].required {
                            break;
                        }
                    }
                }
            }
            2 => {
                if b == b':' {
                    let (value, after) = if next_i >= props.len() {
                        let Some(e) = extra else { return };
                        (*e, next)
                    } else {
                        (props[next_i].node, next + 1)
                    };
                    keep(&mut st, after, 3);
                    st.push(Frame::Value(value));
                    out.push(st);
                }
            }
            _ => {
                if b == b',' {
                    if extra.is_some() || next_i < props.len() {
                        keep(&mut st, next, 1);
                        out.push(st);
                    }
                } else if b == b'}' && (props.is_empty() || Self::closable(props, next_i)) {
                    out.push(st);
                }
            }
        }
    }

    fn feed_array(&self, n: u32, phase: u8, mut st: Stack, b: u8, out: &mut Vec<Stack>) {
        let Node::Array { items } = self.node(n) else { return };
        if is_ws(b) {
            st.push(Frame::Arr { node: n, phase });
            out.push(st);
            return;
        }
        match phase {
            0 | 2 => {
                if b == b']' && phase == 0 {
                    out.push(st);
                } else {
                    st.push(Frame::Arr { node: n, phase: 1 });
                    self.begin(*items, b, st, out);
                }
            }
            _ => match b {
                b',' => {
                    st.push(Frame::Arr { node: n, phase: 2 });
                    out.push(st);
                }
                b']' => out.push(st),
                _ => {}
            },
        }
    }

    fn step(&self, state: &State, b: u8) -> State {
        let mut out = Vec::new();
        for st in &state.0 {
            self.feed(st.clone(), b, &mut out);
        }
        out.sort();
        out.dedup();
        State(out)
    }

    fn complete(&self, state: &State) -> bool {
        state.0.iter().any(|s| s.iter().all(|f| self.frame_can_end(f)))
    }

    fn frame_can_end(&self, f: &Frame) -> bool {
        match f {
            Frame::Num { phase, .. } => num_complete(*phase),
            Frame::Seq { node, next } => match self.node(*node) {
                Node::Seq(elems) => elems[*next as usize..].iter().all(|e| e.1),
                _ => false,
            },
            _ => false,
        }
    }

    fn walk(&self, state: &State, node: usize, words: &mut [u32]) {
        for &t in &self.table.trie[node].tokens {
            if (t as usize) < self.vocab {
                words[t as usize / 32] |= 1 << (t % 32);
            }
        }
        for &(b, child) in &self.table.trie[node].children {
            let next = self.step(state, b);
            if !next.is_dead() {
                self.walk(&next, child as usize, words);
            }
        }
    }

    fn mask(&self, state: &State) -> Arc<Vec<u32>> {
        if let Some(m) = self.cache.lock().unwrap().get(state) {
            return m.clone();
        }
        let mut words = vec![0u32; self.vocab.div_ceil(32)];
        self.walk(state, 0, &mut words);
        if self.complete(state) || words.iter().all(|&w| w == 0) {
            for &t in &self.stop {
                if (t as usize) < self.vocab {
                    words[t as usize / 32] |= 1 << (t % 32);
                }
            }
        }
        let words = Arc::new(words);
        self.cache.lock().unwrap().insert(state.clone(), words.clone());
        words
    }

    pub fn cached_states(&self) -> usize {
        self.cache.lock().unwrap().len()
    }
}

fn str_step(cont: u8, esc: u8, b: u8) -> Option<Option<(u8, u8)>> {
    if esc == 1 {
        return match b {
            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => Some(Some((0, 0))),
            b'u' => Some(Some((0, 14))),
            _ => None,
        };
    }
    if esc > 1 {
        if !b.is_ascii_hexdigit() {
            return None;
        }
        if esc == 14 && matches!(b, b'd' | b'D') {
            return Some(Some((0, 30)));
        }
        if esc == 30 {
            return matches!(b, b'0'..=b'7').then_some(Some((0, 12)));
        }
        let left = esc - 11;
        return Some(Some((0, if left == 0 { 0 } else { 10 + left })));
    }
    if cont > 0 {
        let range = match cont >> 4 {
            1 => 0xa0..=0xbf,
            2 => 0x80..=0x9f,
            3 => 0x90..=0xbf,
            4 => 0x80..=0x8f,
            _ => 0x80..=0xbf,
        };
        return range.contains(&b).then_some(Some(((cont & 0x0f) - 1, 0)));
    }
    match b {
        b'"' => Some(None),
        b'\\' => Some(Some((0, 1))),
        0..=0x1f => None,
        0x20..=0x7f => Some(Some((0, 0))),
        0xc2..=0xdf => Some(Some((1, 0))),
        0xe0 => Some(Some((0x12, 0))),
        0xed => Some(Some((0x22, 0))),
        0xe1..=0xef => Some(Some((2, 0))),
        0xf0 => Some(Some((0x33, 0))),
        0xf4 => Some(Some((0x43, 0))),
        0xf1..=0xf3 => Some(Some((3, 0))),
        _ => None,
    }
}

#[derive(Clone)]
pub struct Cursor {
    grammar: Arc<Grammar>,
    state: State,
}

impl std::fmt::Debug for Cursor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Cursor({} stacks)", self.state.0.len())
    }
}

impl PartialEq for Cursor {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.grammar, &other.grammar) && self.state == other.state
    }
}

impl Cursor {
    pub fn mask(&self) -> Arc<Vec<u32>> {
        self.grammar.mask(&self.state)
    }

    pub fn advance(&mut self, token: u32) -> bool {
        if self.grammar.stop.contains(&token) {
            return self.grammar.complete(&self.state);
        }
        let mut state = self.state.clone();
        for &b in self.grammar.table.bytes(token) {
            state = self.grammar.step(&state, b);
            if state.is_dead() {
                return false;
            }
        }
        self.state = state;
        true
    }

    pub fn complete(&self) -> bool {
        self.grammar.complete(&self.state)
    }

    pub fn finished(&self) -> bool {
        self.state.0.len() == 1 && self.state.0[0].is_empty()
    }
}

pub fn parse_response_format(value: &Value) -> Result<Option<Schema>, String> {
    if value.is_null() {
        return Ok(None);
    }
    match value["type"].as_str() {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(Schema::Object)),
        Some("json_schema") => {
            let schema = value["json_schema"].get("schema").ok_or("json_schema needs a schema")?;
            Compiled::from_schema(schema)?;
            Ok(Some(Schema::Json(schema.clone())))
        }
        Some(other) => Err(format!("response_format type {other:?} is not supported")),
        None => Err("response_format needs a type".into()),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Schema {
    Object,
    Json(Value),
    Tools { xml: bool, tools: Vec<Value>, only: Option<String> },
}

pub fn parse_tool_choice(choice: &Value, tools: &[Value], xml: bool) -> Result<Option<Schema>, String> {
    let only = match choice {
        Value::Null => return Ok(None),
        Value::String(s) if s == "auto" || s == "none" => return Ok(None),
        Value::String(s) if s == "required" => None,
        Value::Object(_) if choice["type"] == "function" => Some(choice["function"]["name"].as_str().ok_or("tool_choice function needs a name")?.to_string()),
        _ => return Err("tool_choice must be auto, none, required or a named function".into()),
    };
    let schema = Schema::Tools { xml, tools: tools.to_vec(), only };
    schema.compile()?;
    Ok(Some(schema))
}

impl Schema {
    fn compile(&self) -> Result<(Compiled, u32), String> {
        match self {
            Schema::Object => Ok((Compiled::new(), ANY_OBJECT)),
            Schema::Json(schema) => Compiled::from_schema(schema),
            Schema::Tools { xml, tools, only } => Compiled::tools(tools, *xml, only.as_deref()),
        }
    }

    pub fn key(&self) -> String {
        match self {
            Schema::Object => "object".into(),
            Schema::Json(v) => format!("json:{v}"),
            Schema::Tools { xml, tools, only } => format!("tools:{xml}:{only:?}:{}", Value::Array(tools.clone())),
        }
    }

    pub fn build(&self, table: Arc<TokenTable>, vocab: usize, stop: Vec<u32>) -> Arc<Grammar> {
        let (compiled, root) = self.compile().expect("schema was validated when parsed");
        Arc::new(Grammar { compiled, root, table, vocab, stop, cache: Mutex::new(HashMap::new()) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EOS: u32 = 0;

    fn single_bytes() -> Arc<TokenTable> {
        let mut tokens = vec![Vec::new()];
        tokens.extend((0u8..=255).map(|b| vec![b]));
        Arc::new(TokenTable::new(tokens))
    }

    fn accepts(g: &Arc<Grammar>, text: &str) -> bool {
        let mut c = g.cursor();
        text.bytes().all(|b| c.advance(b as u32 + 1)) && c.complete()
    }

    fn object() -> Arc<Grammar> {
        Grammar::json_object(single_bytes(), 257, vec![EOS])
    }

    #[test]
    fn json_object_accepts_objects() {
        let g = object();
        for ok in ["{}", " { }", r#"{"a":1}"#, r#"{"a": [1, 2.5, -3e+2, "x\n\u00e9", true, false, null, {"b": {}}], "c": ""}"#, "{\"é\": \"日本語\"}"] {
            assert!(accepts(&g, ok), "{ok}");
        }
    }

    #[test]
    fn json_object_rejects_everything_else() {
        let g = object();
        for bad in [
            "[]",
            "1",
            "\"a\"",
            "{",
            "{\"a\"}",
            "{\"a\":}",
            "{\"a\":1,}",
            "{\"a\":01}",
            "{\"a\":1.}",
            "{\"a\":tru}",
            "{'a':1}",
            "{\"a\":\"\\x\"}",
            "{\"a\":1} x",
            "{\"a\":\"\n\"}",
            "{\"a\":\"\\ud800\"}",
            "{\"a\":\"\\ud8\"}",
        ] {
            assert!(!accepts(&g, bad), "{bad}");
        }
    }

    #[test]
    fn strings_only_admit_valid_utf8_and_non_surrogate_escapes() {
        let g = object();
        let ok = |b: &[u8]| {
            let mut c = g.cursor();
            b.iter().all(|&x| c.advance(x as u32 + 1)) && c.complete()
        };
        let wrap = |inner: &[u8]| [b"{\"a\":\"".as_slice(), inner, b"\"}"].concat();
        assert!(ok(&wrap("é日𝄞".as_bytes())));
        assert!(ok(&wrap(br"\ud7ff\u0d00\uABCD")));
        for bad in [&[0xc0u8, 0x80][..], &[0xe0, 0x80, 0x80], &[0xed, 0xa0, 0x80], &[0xf4, 0x90, 0x80, 0x80], &[0xff], &[0xc3]] {
            assert!(!ok(&wrap(bad)), "{bad:?}");
        }
        assert!(!ok(&wrap(br"\udc00")));
    }

    #[test]
    fn json_any_accepts_scalars() {
        let g = Grammar::json_any(single_bytes(), 257, vec![EOS]);
        for ok in ["1", "-0.5e3", "\"x\"", "[]", "null", "{}"] {
            assert!(accepts(&g, ok), "{ok}");
        }
    }

    #[test]
    fn mask_only_allows_open_brace_first_and_stop_only_at_the_end() {
        let g = object();
        let mut c = g.cursor();
        let allowed = |m: &[u32], t: u32| m[t as usize / 32] >> (t % 32) & 1 == 1;
        let m = c.mask();
        let open: Vec<u32> = (0..257).filter(|&t| allowed(&m, t)).collect();
        let mut want: Vec<u32> = b" \t\n\r{".iter().map(|&b| b as u32 + 1).collect();
        want.sort();
        assert_eq!(open, want);
        assert!(c.advance(b'{' as u32 + 1) && c.advance(b'}' as u32 + 1));
        assert!(allowed(&c.mask(), EOS));
        assert!(!allowed(&c.mask(), b' ' as u32 + 1));
        assert!(c.advance(EOS));
    }

    #[test]
    fn multi_byte_tokens_are_checked_through_the_trie() {
        let mut tokens: Vec<Vec<u8>> = vec![Vec::new()];
        tokens.extend([b"{\"".to_vec(), b"a".to_vec(), b"\":".to_vec(), b"1}".to_vec(), b"x}".to_vec(), b"{}".to_vec(), b"}".to_vec()]);
        let g = Grammar::json_object(Arc::new(TokenTable::new(tokens)), 8, vec![EOS]);
        let mut c = g.cursor();
        let m = c.mask();
        assert_eq!(m[0] & 0xff, 0b0100_0010);
        for t in [1, 2, 3, 4] {
            assert!(c.advance(t), "{t}");
        }
        assert!(c.complete());
        assert!(!g.cursor().clone().advance(7));
    }

    #[test]
    fn masks_are_cached_per_state() {
        let g = object();
        let mut c = g.cursor();
        c.mask();
        assert!(c.advance(b'{' as u32 + 1));
        c.mask();
        let n = g.cached_states();
        c.mask();
        assert_eq!(g.cached_states(), n);
    }

    #[test]
    fn byte_level_tokens_map_back_to_bytes() {
        assert_eq!(token_bytes("\u{120}a"), b" a");
        assert_eq!(token_bytes("\u{10a}"), b"\n");
        assert_eq!(token_bytes("<0x41>"), b"A");
        assert_eq!(token_bytes("\u{2581}the"), b" the");
        assert_eq!(token_bytes("{\""), b"{\"");
    }

    fn validate(schema: &Value, root: &Value, v: &Value) -> bool {
        if let Some(r) = schema.get("$ref") {
            return validate(root.pointer(r.as_str().unwrap().trim_start_matches('#')).unwrap(), root, v);
        }
        if let Some(e) = schema.get("enum") {
            return e.as_array().unwrap().contains(v);
        }
        if let Some(a) = schema.get("anyOf") {
            return a.as_array().unwrap().iter().any(|s| validate(s, root, v));
        }
        match schema["type"].as_str().unwrap_or("") {
            "string" => v.is_string(),
            "integer" => v.is_i64() || v.is_u64() || v.as_f64().is_some_and(|f| f.fract() == 0.0),
            "number" => v.is_number(),
            "boolean" => v.is_boolean(),
            "null" => v.is_null(),
            "array" => v.as_array().is_some_and(|a| a.iter().all(|x| validate(&schema["items"], root, x))),
            "object" => {
                let Some(o) = v.as_object() else { return false };
                let props = schema["properties"].as_object().unwrap();
                let required = schema["required"].as_array().map(|r| r.iter().all(|k| o.contains_key(k.as_str().unwrap()))).unwrap_or(true);
                required && o.iter().all(|(k, x)| props.get(k).is_some_and(|s| validate(s, root, x)))
            }
            _ => true,
        }
    }

    fn random_output(g: &Arc<Grammar>, seed: u64) -> Option<Vec<u8>> {
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut c = g.cursor();
        let mut out = Vec::new();
        for _ in 0..400 {
            let m = c.mask();
            let allowed: Vec<u32> = (0..257u32).filter(|&t| m[t as usize / 32] >> (t % 32) & 1 == 1).collect();
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let t = allowed[(state >> 33) as usize % allowed.len()];
            if t == EOS {
                return Some(out);
            }
            assert!(c.advance(t));
            out.push((t - 1) as u8);
        }
        None
    }

    fn schema_value() -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
                "kind": {"enum": ["a", "bc", 7, null]},
                "tags": {"type": "array", "items": {"type": "boolean"}},
                "child": {"$ref": "#/$defs/leaf"},
                "either": {"anyOf": [{"type": "number"}, {"type": "null"}]}
            },
            "required": ["name", "age"],
            "additionalProperties": false,
            "$defs": {"leaf": {"type": "object", "properties": {"x": {"type": "integer"}, "next": {"$ref": "#/$defs/leaf"}}, "required": ["x"]}}
        })
    }

    #[test]
    fn json_schema_outputs_validate_over_many_seeds() {
        let schema = schema_value();
        let g = Schema::Json(schema.clone()).build(single_bytes(), 257, vec![EOS]);
        let mut finished = 0;
        for seed in 0..300 {
            let Some(bytes) = random_output(&g, seed) else { continue };
            let v: Value = match serde_json::from_slice(&bytes) {
                Ok(v) => v,
                Err(e) if e.to_string().contains("number out of range") => continue,
                Err(e) => panic!("{e}: {}", String::from_utf8_lossy(&bytes)),
            };
            assert!(validate(&schema, &schema, &v), "{v}");
            finished += 1;
        }
        assert!(finished >= 30, "only {finished} finished");
    }

    #[test]
    fn json_schema_accepts_and_rejects() {
        let schema = schema_value();
        let g = Schema::Json(schema).build(single_bytes(), 257, vec![EOS]);
        assert!(accepts(&g, r#"{"name":"x","age":-3}"#));
        assert!(accepts(&g, r#"{"name":"x","age":3,"kind":"bc","tags":[true,false],"child":{"x":1,"next":{"x":2}},"either":1.5}"#));
        for bad in [
            r#"{"name":"x"}"#,
            r#"{"name":1,"age":1}"#,
            r#"{"name":"x","age":1.5}"#,
            r#"{"name":"x","age":1,"zzz":1}"#,
            r#"{"name":"x","age":1,"kind":"b"}"#,
            r#"{"name":"x","age":1,"tags":[1]}"#,
            r#"{"age":1,"name":"x"}"#,
            "[]",
        ] {
            assert!(!accepts(&g, bad), "{bad}");
        }
    }

    #[test]
    fn json_schema_is_strict_by_default_and_additional_properties_true_relaxes_it() {
        let strict = serde_json::json!({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]});
        let mut loose = strict.clone();
        loose["additionalProperties"] = true.into();
        let mut typed = strict.clone();
        typed["additionalProperties"] = serde_json::json!({"type": "string"});
        let strict = Schema::Json(strict).build(single_bytes(), 257, vec![EOS]);
        let loose = Schema::Json(loose).build(single_bytes(), 257, vec![EOS]);
        let typed = Schema::Json(typed).build(single_bytes(), 257, vec![EOS]);
        let extra = r#"{"a":1,"z":[1,{}]}"#;
        assert!(accepts(&strict, r#"{"a":1}"#) && !accepts(&strict, extra));
        assert!(accepts(&loose, r#"{"a":1}"#) && accepts(&loose, extra) && accepts(&loose, r#"{"a":1,"y":null,"z":2}"#));
        assert!(!accepts(&loose, r#"{"z":1}"#));
        assert!(accepts(&typed, r#"{"a":1,"z":"s"}"#) && !accepts(&typed, extra));
    }

    #[test]
    fn json_schema_rejects_what_it_cannot_compile() {
        use serde_json::json;
        for bad in [json!({"type": "wat"}), json!({"$ref": "http://x"}), json!({"$ref": "#/nope"}), json!({"$ref": "#"}), json!({"type": "object", "required": ["a"]})] {
            assert!(parse_response_format(&json!({"type": "json_schema", "json_schema": {"schema": bad}})).is_err(), "{bad}");
        }
        assert!(parse_response_format(&json!({"type": "json_schema", "json_schema": {"name": "x"}})).is_err());
    }

    #[test]
    fn response_format_types() {
        use serde_json::json;
        assert_eq!(parse_response_format(&json!({"type": "json_object"})), Ok(Some(Schema::Object)));
        assert_eq!(parse_response_format(&json!({"type": "text"})), Ok(None));
        assert_eq!(parse_response_format(&Value::Null), Ok(None));
        assert!(parse_response_format(&json!({"type": "nope"})).is_err());
    }

    fn weather() -> Vec<Value> {
        vec![
            serde_json::json!({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"unit":{"type":"string","enum":["c","f"]}},"required":["city"]}}}),
            serde_json::json!({"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}),
        ]
    }

    fn tools_grammar(xml: bool, only: Option<&str>) -> Arc<Grammar> {
        let schema = Schema::Tools { xml, tools: weather(), only: only.map(String::from) };
        schema.compile().unwrap();
        schema.build(single_bytes(), 257, vec![EOS])
    }

    #[test]
    fn xml_tool_choice_accepts_only_the_wrapper_with_valid_parameters() {
        let g = tools_grammar(true, None);
        for ok in [
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nDublin\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nA\nB \"x\"\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=unit>\nc\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=ping>\n</function>\n</tool_call>",
        ] {
            assert!(accepts(&g, ok), "{ok}");
        }
        for bad in [
            "Sure",
            "<tool_call>\n<function=nope>\n",
            "<tool_call>\n<function=get_weather>\n</function>\n</tool_call>",
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nX\n</parameter>\n<parameter=days>\nx\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nX\n</parameter>\n<parameter=unit>\nk\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=ping>\n</function>\n</tool_call>x",
        ] {
            assert!(!accepts(&g, bad), "{bad}");
        }
    }

    #[test]
    fn named_tool_choice_excludes_other_tools() {
        let g = tools_grammar(true, Some("ping"));
        assert!(accepts(&g, "<tool_call>\n<function=ping>\n</function>\n</tool_call>"));
        assert!(!accepts(&g, "<tool_call>\n<function=get_weather>\n<parameter=city>\nX\n</parameter>\n</function>\n</tool_call>"));
        assert!(parse_tool_choice(&serde_json::json!({"type":"function","function":{"name":"zzz"}}), &weather(), true).is_err());
    }

    #[test]
    fn hermes_tool_choice_wraps_the_json_arguments() {
        let g = tools_grammar(false, Some("get_weather"));
        assert!(accepts(&g, "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\", \"days\": 2}}\n</tool_call>"));
        assert!(!accepts(&g, "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"days\": 2}}\n</tool_call>"));
    }

    #[test]
    fn a_finished_tool_call_only_allows_stop() {
        let g = tools_grammar(true, Some("ping"));
        let mut c = g.cursor();
        for b in "<tool_call>\n<function=ping>\n</function>\n</tool_call>".bytes() {
            assert!(c.advance(b as u32 + 1));
        }
        assert!(c.finished() || c.complete());
        let m = c.mask();
        let allowed: Vec<usize> = (0..257).filter(|&t| m[t / 32] >> (t % 32) & 1 == 1).collect();
        assert_eq!(allowed, vec![0]);
    }

    #[test]
    fn tool_choice_values() {
        let t = weather();
        assert_eq!(parse_tool_choice(&serde_json::json!("auto"), &t, true), Ok(None));
        assert_eq!(parse_tool_choice(&serde_json::json!("none"), &t, true), Ok(None));
        assert!(parse_tool_choice(&serde_json::json!("required"), &t, true).unwrap().is_some());
        assert!(parse_tool_choice(&serde_json::json!("required"), &[], true).is_err());
        assert!(parse_tool_choice(&serde_json::json!("bogus"), &t, true).is_err());
    }

    #[test]
    #[ignore]
    fn mask_time_on_a_248k_vocabulary() {
        let mut tokens = vec![Vec::new()];
        let mut n = 0u32;
        while tokens.len() < 248_000 {
            let len = 1 + (n % 7) as usize;
            let t: Vec<u8> = (0..len).map(|k| 32 + ((n.wrapping_mul(2654435761).rotate_left(k as u32 * 5) >> 3) % 95) as u8).collect();
            tokens.push(t);
            n += 1;
        }
        let g = Schema::Tools { xml: true, tools: weather(), only: None }.build(Arc::new(TokenTable::new(tokens)), 248_000, vec![0]);
        let mut c = g.cursor();
        let started = std::time::Instant::now();
        let _ = c.mask();
        let cold = started.elapsed();
        for b in "<tool_call>\n<function=get_weather>\n<parameter=city>\nDub".bytes() {
            c.state = g.step(&c.state, b);
        }
        assert!(!c.state.is_dead());
        let started = std::time::Instant::now();
        let _ = c.mask();
        println!("cold mask {cold:?}, string-state mask {:?}", started.elapsed());
    }
}
