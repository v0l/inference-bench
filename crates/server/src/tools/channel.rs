use super::*;
use inference_bench_core::specrt_chat::{ChannelSpec, ToolBody};

#[derive(Clone, Debug)]
pub(super) enum Channel {
    Header,
    Body { role: String, recipient: Option<String>, text: String },
}

fn role_of(spec: &ChannelSpec, head: &str) -> (String, Option<String>) {
    let after = head.split(spec.header_marker.as_str()).nth(1).unwrap_or(head).trim_start();
    if spec.header_marker == "to=" {
        return (String::new(), (!after.is_empty()).then(|| after.split(|c: char| c.is_whitespace() || c == '<').next().unwrap_or("").trim().to_string()));
    }
    let mut recipient = None;
    let mut role = String::new();
    for w in after.split(|c: char| c.is_whitespace() || c == '<') {
        if let Some(r) = w.strip_prefix("to=") {
            if !r.is_empty() && recipient.is_none() {
                recipient = Some(r.to_string());
            }
        } else if role.is_empty() && !w.is_empty() {
            role = w.to_string();
        }
    }
    (role.trim().to_string(), recipient)
}

fn safe_len(spec: &ChannelSpec, buffer: &str) -> usize {
    let Some(i) = buffer.rfind('<') else { return buffer.len() };
    let tail = &buffer[i..];
    if spec.ends.iter().any(|e| e.starts_with(tail) && tail.len() < e.len()) || spec.body_marker.starts_with(tail) || "<\u{7c}start\u{7c}>".starts_with(tail) { i } else { buffer.len() }
}

impl OutputParser {
    pub fn channel(mut self, spec: ChannelSpec) -> Self {
        self.channel = Some((spec, Channel::Header));
        self.state = State::Content;
        self
    }

    pub(super) fn channel_feed(&mut self, last: bool, out: &mut Vec<Delta>) {
        loop {
            let Some((spec, mode)) = self.channel.clone() else { return };
            match mode {
                Channel::Header => {
                    let at = self.buffer.find(spec.body_marker.as_str());
                    let (at, split) = match at {
                        Some(at) => (at, true),
                        None if last => (self.buffer.len(), false),
                        None => return,
                    };
                    let head: String = self.buffer.drain(..at).collect();
                    if split {
                        let _ = self.buffer.drain(..spec.body_marker.len());
                    }
                    let (role, recipient) = role_of(&spec, &head);
                    if role.is_empty() && recipient.is_none() && !split {
                        if !head.trim().is_empty() {
                            self.push_content(head, out);
                        }
                        return;
                    }
                    self.channel = Some((spec.clone(), Channel::Body { role, recipient, text: String::new() }));
                }
                Channel::Body { role, recipient, mut text } => {
                    let found = spec.ends.iter().filter_map(|e| self.buffer.find(e).map(|i| (i, e.len()))).min();
                    let (take, done) = match found {
                        Some((i, n)) => (i, Some(n)),
                        None if last => (self.buffer.len(), None),
                        None => (safe_len(&spec, &self.buffer), None),
                    };
                    let chunk: String = self.buffer.drain(..take).collect();
                    if !chunk.is_empty() {
                        let key = recipient.as_deref().unwrap_or(role.as_str());
                        if spec.reasoning.iter().any(|r| r == key) {
                            self.reasoning.push_str(&chunk);
                            out.push(Delta::Reasoning(chunk));
                        } else if spec.dropped.iter().any(|r| r == key) {
                        } else if spec.content.iter().any(|r| r == key) {
                            self.push_content(chunk, out);
                        } else {
                            text.push_str(&chunk);
                        }
                    }
                    match done {
                        Some(n) => {
                            self.buffer.drain(..n);
                            if let Some(r) = recipient.filter(|r| !spec.reasoning.iter().any(|x| x == r) && !spec.content.iter().any(|x| x == r) && !spec.dropped.iter().any(|x| x == r)) {
                                if self.tool_parsing {
                                    self.channel_call(spec.clone(), &r, &text, out);
                                } else {
                                    self.push_content(text, out);
                                }
                            }
                            self.channel = Some((spec.clone(), Channel::Header));
                        }
                        None => {
                            self.channel = Some((spec.clone(), Channel::Body { role, recipient, text }));
                            return;
                        }
                    }
                }
            }
        }
    }

    pub(super) fn channel_finish(&mut self, out: &mut Vec<Delta>) {
        self.channel_feed(true, out);
        if let Some((spec, Channel::Body { recipient: Some(r), text, .. })) = self.channel.clone()
            && !spec.reasoning.iter().any(|x| x == &r)
            && !spec.content.iter().any(|x| x == &r)
            && !spec.dropped.iter().any(|x| x == &r)
        {
            if self.tool_parsing {
                self.channel_call(spec, &r, &text, out);
            } else {
                self.push_content(text, out);
            }
        }
        if let Some((spec, _)) = self.channel.clone() {
            self.channel = Some((spec, Channel::Header));
        }
    }

    fn channel_call(&mut self, spec: ChannelSpec, role: &str, body: &str, out: &mut Vec<Delta>) {
        let name = spec.tool_prefix.as_ref().and_then(|p| role.strip_prefix(p.as_str())).unwrap_or(role).to_string();
        let args = match spec.body {
            ToolBody::Json => match body.trim() {
                "" => "{}".to_string(),
                b => b.to_string(),
            },
            ToolBody::Atem => atem_arguments(body, properties(&self.tools, &name)),
        };
        self.slots.push(Slot { name, ended: true, raw: body.to_string(), ..Slot::default() });
        let index = self.slots.len() - 1;
        if self.send_name(index, out) {
            self.slots[index].arguments = Some(args.clone());
            out.push(Delta::Args { index, arguments: args });
        } else {
            self.slots.remove(index);
        }
    }
}

fn atem_arguments(body: &str, props: Option<&Map<String, Value>>) -> String {
    let mut fields = Vec::new();
    let mut rest = body;
    while let Some(open) = rest.find("<atem:parameter") {
        let tag_end = rest[open..].find('>').unwrap_or(0);
        let after = &rest[open..open + tag_end];
        let Some(name_end) = after.find("name=\"") else {
            rest = &rest[open + 1..];
            continue;
        };
        let after_name = &after[name_end + 6..];
        let Some(quote) = after_name.find('"') else {
            rest = &rest[open + 1..];
            continue;
        };
        let key = &after_name[..quote];
        let value_start = open + tag_end + 1;
        let Some(close) = rest[value_start..].find("</atem:parameter") else { break };
        let value = trim_wrapping_newlines(&rest[value_start..value_start + close]);
        let rendered = match props.and_then(|p| p.get(key)).filter(|s| s.is_object()) {
            Some(schema) => coerce(value.trim(), &schema_types(schema)),
            None => py_json_repaired(value.trim()).unwrap_or_else(|| json_str(value)),
        };
        fields.push(format!("{}: {rendered}", json_str(key)));
        rest = &rest[value_start + close..];
    }
    format!("{{{}}}", fields.join(", "))
}
