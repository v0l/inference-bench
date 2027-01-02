use crate::common::*;
use serde_json::{Value, json};

const AGENT: &str = "tool_parser = 'xml_function'\nreasoning_parser = 'think_tags'\n[chat_template_kwargs]\nreasoning_effort = 'medium'\n[[models]]\nid='m'\n";

fn pieces(text: &[&str]) -> Shape {
    Shape { pieces: text.iter().map(|s| s.to_string()).collect(), token_delay_ms: 0, ..Shape::default() }
}

fn glimmer_shape() -> Shape {
    let mut s = String::from("<\u{7c}start\u{7c}>assistant to=self<\u{7c}message\u{7c}>Need weather for Dallas.<\u{7c}eom\u{7c}><\u{7c}start\u{7c}>assistant to=get_weather<\u{7c}message\u{7c}>");
    s.push_str("<atem:function_calls>\n");
    s.push_str("<atem:invoke name=\"get_weather\">\n");
    s.push_str("<atem:parameter name=\"city\">Dallas");
    for c in ['<', '/', 'a', 't', 'e', 'm', ':', 'p', 'a', 'r', 'a', 'm', 'e', 't', 'e', 'r', '>'] {
        s.push(c);
    }
    s.push_str("<\u{7c}eom\u{7c}>");
    Shape { pieces: vec![s], token_delay_ms: 0, ..Shape::default() }
}

fn weather() -> Value {
    json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}}])
}

const CALL: [&str; 9] = [
    "Checking.\n",
    "</thi",
    "nk>\n\nLet me look.",
    "<tool_",
    "call>\n<function=get_weather>\n<parameter=city>\nDal",
    "las\n</parameter>\n<parameter=days>\n",
    "3\n</parameter>\n</function>\n</tool_call>",
    "<|im_end|>",
    "",
];

fn agent_body(stream: bool) -> Value {
    json!({
        "model": "m",
        "stream": stream,
        "max_tokens": 50,
        "tools": weather(),
        "messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "c0", "content": "sunny"},
            {"role": "user", "content": "and Dallas?"}
        ]
    })
}

fn events(body: &str) -> Vec<Value> {
    body.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|d| *d != "[DONE]").map(|d| serde_json::from_str(d).unwrap()).collect()
}

#[test]
fn a_tool_call_comes_back_parsed_with_reasoning_split_off() {
    let rig = start(config(AGENT), pieces(&CALL[..7]));
    let (status, body, _) = rig.post("/v1/chat/completions", None, agent_body(false));
    assert_eq!(status, 200, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let choice = &v["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    let m = &choice["message"];
    assert_eq!(m["reasoning_content"], "Checking.\n");
    assert_eq!(m["content"], "Let me look.");
    assert_eq!(m["tool_calls"][0]["type"], "function");
    assert_eq!(m["tool_calls"][0]["function"]["name"], "get_weather");
    assert_eq!(m["tool_calls"][0]["function"]["arguments"], r#"{"city": "Dallas", "days": 3}"#);
    assert!(m["tool_calls"][0]["id"].as_str().unwrap().starts_with("chatcmpl-tool-"));
    let r = rig.stats.requests.lock().unwrap()[0].clone();
    assert_eq!(r.template_vars["reasoning_effort"], "medium");
    assert_eq!(r.template_vars["tools"], weather());
    let history = r.openai_messages.unwrap();
    assert_eq!(history[1]["tool_calls"][0]["id"], "c0");
    assert_eq!(history[2]["role"], "tool");
    rig.stop();
}

#[test]
fn a_streamed_tool_call_split_across_chunks_arrives_as_openai_deltas() {
    let rig = start(config(AGENT), pieces(&CALL[..7]));
    let (status, body, _) = rig.post("/v1/chat/completions", None, agent_body(true));
    assert_eq!(status, 200, "{body}");
    let ev = events(&body);
    let deltas: Vec<&Value> = ev.iter().map(|e| &e["choices"][0]["delta"]).collect();
    let text = |k: &str| deltas.iter().filter_map(|d| d[k].as_str()).collect::<String>();
    assert_eq!(text("reasoning_content"), "Checking.\n");
    assert_eq!(text("content"), "\n\nLet me look.");
    let calls: Vec<&Value> = deltas.iter().filter_map(|d| d["tool_calls"].get(0)).collect();
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    assert!(calls[0]["id"].is_string());
    let args: String = calls.iter().filter_map(|c| c["function"]["arguments"].as_str()).collect();
    assert_eq!(args, r#"{"city": "Dallas", "days": 3}"#);
    assert!(calls.iter().all(|c| c["index"] == 0));
    assert_eq!(ev.iter().rev().find_map(|e| e["choices"][0]["finish_reason"].as_str()), Some("tool_calls"));
    assert!(body.trim_end().ends_with("data: [DONE]"));
    rig.stop();
}

#[test]
fn tool_choice_none_leaves_the_markup_as_content() {
    let rig = start(config(AGENT), pieces(&["</think>", "<tool_call>x</tool_call>"]));
    let mut body = agent_body(false);
    body["tool_choice"] = json!("none");
    let (_, body, _) = rig.post("/v1/chat/completions", None, body);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "<tool_call>x</tool_call>");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    rig.stop();
}

#[test]
fn enable_thinking_false_keeps_everything_in_content_and_reaches_the_template() {
    let rig = start(config(AGENT), pieces(&["plain ", "answer"]));
    let mut body = agent_body(false);
    body["chat_template_kwargs"] = json!({"enable_thinking": false});
    let (_, body, _) = rig.post("/v1/chat/completions", None, body);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "plain answer");
    assert!(v["choices"][0]["message"].get("reasoning_content").is_none());
    assert_eq!(rig.stats.requests.lock().unwrap()[0].template_vars["enable_thinking"], false);
    rig.stop();
}

#[test]
fn reasoning_effort_sets_the_template_kwargs() {
    let rig = start(config(AGENT), pieces(&["a</think>b"]));
    let mut body = agent_body(false);
    body["reasoning_effort"] = json!("low");
    rig.post("/v1/chat/completions", None, body);
    let vars = rig.stats.requests.lock().unwrap()[0].template_vars.clone();
    assert_eq!((vars["reasoning_effort"].as_str(), vars["enable_thinking"].as_bool()), (Some("low"), Some(true)));
    rig.stop();
}

#[test]
fn without_parsers_configured_thinking_is_off_and_text_is_raw() {
    let rig = start(config("[[models]]\nid='m'\n"), pieces(&["<think>x</think>y"]));
    let (_, body, _) = rig.post("/v1/chat/completions", None, json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}));
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "<think>x</think>y");
    assert_eq!(rig.stats.requests.lock().unwrap()[0].template_vars["enable_thinking"], false);
    rig.stop();
}

#[test]
fn a_stop_string_split_across_chunks_cuts_the_stream_and_ends_with_stop() {
    let shape = pieces(&["one two ", "EN", "D three", " four"]);
    let rig = start(config("[[models]]\nid='m'\n"), shape);
    let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "stop": ["END"], "stream": true, "max_tokens": 4});
    let (_, text, _) = rig.post("/v1/chat/completions", None, body);
    let ev = events(&text);
    let content: String = ev.iter().filter_map(|e| e["choices"][0]["delta"]["content"].as_str()).collect();
    assert_eq!(content, "one two ");
    assert_eq!(ev.iter().rev().find_map(|e| e["choices"][0]["finish_reason"].as_str()), Some("stop"));
    let (_, text, _) = rig.post("/v1/completions", None, json!({"model": "m", "prompt": "x", "stop": "two", "max_tokens": 4}));
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["choices"][0]["text"], "one ");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    rig.stop();
}

#[test]
fn malformed_tool_fields_are_rejected() {
    let rig = start(config(AGENT), Shape::default());
    for (field, value) in [("tools", json!("x")), ("tool_choice", json!("required")), ("stop", json!(3)), ("chat_template_kwargs", json!([]))] {
        let mut body = agent_body(false);
        body[field] = value;
        let (status, text, _) = rig.post("/v1/chat/completions", None, body);
        assert_eq!(status, 400, "{field}: {text}");
    }
    rig.stop();
}

#[test]
fn unsupported_fields_are_rejected_naming_the_field() {
    let rig = start(config(AGENT), Shape::default());
    let cases = [
        ("response_format", json!({"type": "json_object"})),
        ("n", json!(2)),
        ("logprobs", json!(true)),
        ("tool_choice", json!({"type": "function", "function": {"name": "get_weather"}})),
        ("mystery_field", json!(1)),
    ];
    for (field, value) in cases {
        let mut body = agent_body(false);
        body[field] = value;
        let (status, text, _) = rig.post("/v1/chat/completions", None, body);
        assert_eq!(status, 400, "{field}: {text}");
        if field != "tool_choice" {
            assert!(text.contains(field), "{field}: {text}");
        }
    }
    let mut body = agent_body(false);
    body["n"] = json!(1);
    body["response_format"] = json!({"type": "text"});
    body["logprobs"] = json!(false);
    let (status, text, _) = rig.post("/v1/chat/completions", None, body);
    assert_eq!(status, 200, "{text}");
    rig.stop();
}

#[test]
fn glimmer_tool_call_and_reasoning_over_http() {
    let mut shape = glimmer_shape();
    shape.tools = inference_bench_core::specrt_chat::ToolFormat::Channel(inference_bench_core::specrt_chat::ChannelSpec::atem());
    let rig = start(config("[[models]]\nid='m'\n"), shape);
    let v = ask(&rig, json!({"tools": weather()}));
    let m = &v["choices"][0]["message"];
    assert_eq!(m["reasoning_content"].as_str(), Some("Need weather for Dallas."));
    assert_eq!(m["tool_calls"][0]["function"]["name"].as_str(), Some("get_weather"));
    assert_eq!(m["tool_calls"][0]["function"]["arguments"].as_str(), Some(r#"{"city": "Dallas"}"#));
    assert!(m["content"].is_null());
    rig.stop();
}

#[test]
fn glimmer_tool_call_streams_over_http() {
    let mut shape = glimmer_shape();
    shape.tools = inference_bench_core::specrt_chat::ToolFormat::Channel(inference_bench_core::specrt_chat::ChannelSpec::atem());
    let rig = start(config("[[models]]\nid='m'\n"), shape);
    let (_, body, _) = rig.post("/v1/chat/completions", None, json!({"model": "m", "stream": true, "messages": [{"role": "user", "content": "hi"}], "tools": weather()}));
    assert!(body.contains("Need weather for Dallas."), "{body}");
    assert!(body.contains("get_weather"), "{body}");
    assert!(body.contains("Dallas"), "{body}");
    rig.stop();
}

#[test]
fn glimmer_plain_chat_without_tools_keeps_reasoning_and_content() {
    let mut shape = glimmer_shape();
    shape.tools = inference_bench_core::specrt_chat::ToolFormat::Channel(inference_bench_core::specrt_chat::ChannelSpec::atem());
    let rig = start(config("[[models]]\nid='m'\n"), shape);
    let v = ask(&rig, json!({}));
    let m = &v["choices"][0]["message"];
    assert_eq!(m["reasoning_content"].as_str(), Some("Need weather for Dallas."));
    let content = m["content"].as_str().unwrap_or("");
    assert!(content.contains("get_weather"), "{content}");
    assert!(!content.contains("<\u{7c}"), "{content}");
    assert!(m["tool_calls"].is_null());
    rig.stop();
}

#[test]
fn glimmer_plain_chat_without_tools_streams_clean() {
    let mut shape = glimmer_shape();
    shape.tools = inference_bench_core::specrt_chat::ToolFormat::Channel(inference_bench_core::specrt_chat::ChannelSpec::atem());
    let rig = start(config("[[models]]\nid='m'\n"), shape);
    let (_, body, _) = rig.post("/v1/chat/completions", None, json!({"model": "m", "stream": true, "messages": [{"role": "user", "content": "hi"}]}));
    assert!(body.contains("Need weather for Dallas."), "{body}");
    assert!(!body.contains("<\u{7c}start\u{7c}"), "{body}");
    assert!(!body.contains("<\u{7c}message\u{7c}"), "{body}");
    rig.stop();
}

#[test]
fn harmony_plain_chat_without_tools_keeps_reasoning_and_content() {
    let mut shape = Shape { pieces: vec!["<\u{7c}channel\u{7c}>analysis<\u{7c}message\u{7c}>User wants hi.<\u{7c}end\u{7c}><\u{7c}start\u{7c}>assistant<\u{7c}channel\u{7c}>final<\u{7c}message\u{7c}>Hello there<\u{7c}return\u{7c}>".to_string()], token_delay_ms: 0, ..Shape::default() };
    shape.tools = inference_bench_core::specrt_chat::ToolFormat::Channel(inference_bench_core::specrt_chat::ChannelSpec::harmony());
    let rig = start(config("[[models]]\nid='m'\n"), shape);
    let v = ask(&rig, json!({}));
    let m = &v["choices"][0]["message"];
    assert_eq!(m["reasoning_content"].as_str(), Some("User wants hi."));
    assert_eq!(m["content"].as_str(), Some("Hello there"));
    assert!(m["tool_calls"].is_null());
    rig.stop();
}

#[test]
fn harmony_plain_chat_without_tools_streams_clean() {
    let mut shape = Shape { pieces: vec!["<\u{7c}channel\u{7c}>analysis<\u{7c}message\u{7c}>User wants hi.<\u{7c}end\u{7c}><\u{7c}start\u{7c}>assistant<\u{7c}channel\u{7c}>final<\u{7c}message\u{7c}>Hello there<\u{7c}return\u{7c}>".to_string()], token_delay_ms: 0, ..Shape::default() };
    shape.tools = inference_bench_core::specrt_chat::ToolFormat::Channel(inference_bench_core::specrt_chat::ChannelSpec::harmony());
    let rig = start(config("[[models]]\nid='m'\n"), shape);
    let (_, body, _) = rig.post("/v1/chat/completions", None, json!({"model": "m", "stream": true, "messages": [{"role": "user", "content": "hi"}]}));
    assert!(body.contains("User wants hi."), "{body}");
    assert!(body.contains("Hello there"), "{body}");
    assert!(!body.contains("<\u{7c}channel\u{7c}"), "{body}");
    assert!(!body.contains("<\u{7c}message\u{7c}"), "{body}");
    rig.stop();
}

fn app_mode(thinking: inference_bench_core::specrt_chat::Thinking) -> inference_bench_server::config::ServerConfig {
    config("[[models]]\nid='m'\n").with_thinking(thinking)
}

fn ask(rig: &Rig, extra: Value) -> Value {
    let mut body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
    for (k, v) in extra.as_object().unwrap() {
        body[k] = v.clone();
    }
    let (status, text, _) = rig.post("/v1/chat/completions", None, body);
    assert_eq!(status, 200, "{text}");
    serde_json::from_str(&text).unwrap()
}

#[test]
fn app_mode_returns_reasoning_content_for_a_template_that_opens_the_think_block() {
    let rig = start(app_mode(inference_bench_core::specrt_chat::Thinking::OpensInPrompt), pieces(&["plan", "</think>", "answer"]));
    let v = ask(&rig, json!({}));
    let m = &v["choices"][0]["message"];
    assert_eq!((m["reasoning_content"].as_str(), m["content"].as_str()), (Some("plan"), Some("answer")));
    assert_eq!(m["reasoning"], "plan");
    assert_ne!(rig.stats.requests.lock().unwrap()[0].template_vars["enable_thinking"], false);
    rig.stop();
}

#[test]
fn app_mode_streams_reasoning_deltas_before_the_content() {
    let rig = start(app_mode(inference_bench_core::specrt_chat::Thinking::OpensInPrompt), pieces(&["plan", "</think>", "answer"]));
    let (_, body, _) = rig.post("/v1/chat/completions", None, json!({"model": "m", "stream": true, "messages": [{"role": "user", "content": "hi"}]}));
    let reasoning = body.find("\"reasoning_content\":\"plan\"").expect(&body);
    assert!(!body.contains("\"reasoning\":"), "{body}");
    let content = body.find("\"content\":\"answer\"").expect(&body);
    assert!(reasoning < content, "{body}");
    rig.stop();
}

#[test]
fn app_mode_thinking_can_be_turned_off_per_request() {
    let rig = start(app_mode(inference_bench_core::specrt_chat::Thinking::OpensInPrompt), pieces(&["answer"]));
    for extra in [json!({"reasoning_effort": "none"}), json!({"chat_template_kwargs": {"enable_thinking": false}})] {
        let v = ask(&rig, extra);
        assert_eq!(v["choices"][0]["message"]["content"], "answer");
        assert!(v["choices"][0]["message"].get("reasoning_content").is_none());
    }
    let seen = rig.stats.requests.lock().unwrap();
    assert!(seen.iter().all(|r| r.template_vars["enable_thinking"] == false));
    drop(seen);
    rig.stop();
}

#[test]
fn app_mode_leaves_a_model_without_thinking_alone() {
    let rig = start(app_mode(inference_bench_core::specrt_chat::Thinking::Unsupported), pieces(&["<think>x</think>y"]));
    let v = ask(&rig, json!({}));
    assert_eq!(v["choices"][0]["message"]["content"], "<think>x</think>y");
    assert_eq!(rig.stats.requests.lock().unwrap()[0].template_vars["enable_thinking"], false);
    rig.stop();
}

#[test]
fn required_and_named_tool_choice_are_checked_and_reach_the_engine() {
    let rig = start(config(AGENT), Shape { batched: true, ..pieces(&["<tool_call>\n<function=get_weather>\n</function>\n</tool_call>"]) });
    let mut body = agent_body(false);
    for choice in [json!("required"), json!({"type": "function", "function": {"name": "get_weather"}})] {
        body["tool_choice"] = choice;
        let (status, text, _) = rig.post("/v1/chat/completions", None, body.clone());
        assert_eq!(status, 200, "{text}");
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather");
    }
    body["tool_choice"] = json!({"type": "function", "function": {"name": "missing"}});
    let (status, text, _) = rig.post("/v1/chat/completions", None, body.clone());
    assert_eq!(status, 400, "{text}");
    assert!(text.contains("missing"), "{text}");
    body["tool_choice"] = json!("sometimes");
    let (status, _, _) = rig.post("/v1/chat/completions", None, body);
    assert_eq!(status, 400);
    rig.stop();
}
