use super::*;

pub(super) const TERMS: [(&str, Term); 4] = [("<think>", Term::ThinkStart), ("</think>", Term::ThinkEnd), ("<｜DSML｜ calls>", Term::ToolStart), ("</｜DSML｜ calls>", Term::ToolEnd)];

const INVOKE: &str = "<｜DSML｜ invoke name=\"";
const INVOKE_END: &str = "</｜DSML｜ invoke>";
const PARAM: &str = "<｜DSML｜ parameter name=\"";
const PARAM_END: &str = "</｜DSML｜ parameter>";
const STRING: &str = " string=\"";

fn element<'a>(text: &'a str, open: &str, close: &str) -> Option<(&'a str, &'a str, &'a str, &'a str)> {
    let after = &text[text.find(open)? + open.len()..];
    let (name, after) = after.split_once('"')?;
    let (attrs, after) = after.split_once('>')?;
    let (body, rest) = after.split_once(close)?;
    Some((name, attrs, body, rest))
}

impl OutputParser {
    pub fn dsml(mut self) -> Self {
        self.json_calls = true;
        self.dsml = true;
        self
    }

    pub(super) fn dsml_calls_in(&self, text: &str) -> Vec<(String, String)> {
        let mut calls = Vec::new();
        let mut rest = text;
        while let Some((name, _, body, next)) = element(rest, INVOKE, INVOKE_END) {
            let Some(name) = self.resolve(name) else { return Vec::new() };
            let arguments = dsml_arguments(body, properties(&self.tools, &name));
            calls.push((name, arguments));
            rest = next;
        }
        calls
    }
}

fn dsml_arguments(mut body: &str, props: Option<&Map<String, Value>>) -> String {
    let mut fields = Vec::new();
    while let Some((key, attrs, value, next)) = element(body, PARAM, PARAM_END) {
        let string = attrs.strip_prefix(STRING).is_some_and(|a| a.starts_with("true"));
        let rendered = match props.and_then(|p| p.get(key)).filter(|s| s.is_object()) {
            _ if string => json_str(value),
            Some(schema) => coerce(value.trim(), &schema_types(schema)),
            None => py_json_repaired(value.trim()).unwrap_or_else(|| json_str(value)),
        };
        fields.push(format!("{}: {rendered}", json_str(key)));
        body = next;
    }
    format!("{{{}}}", fields.join(", "))
}
