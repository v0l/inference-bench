use specrt::chat::{ChannelSpec, ChatTemplate, ToolFormat};
use std::path::Path;

fn template(file: &str) -> ChatTemplate {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(file);
    ChatTemplate::from_tokenizer_config(&std::fs::read_to_string(path).unwrap()).unwrap().unwrap()
}

#[test]
fn the_recorded_agent_request_renders_to_the_vllm_token_ids() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let read = |f: &str| std::fs::read_to_string(fixtures.join(f)).unwrap();
    let t = ChatTemplate::from_files(&read("qwen3.8-27b.tokenizer_config.json"), Some(&read("qwen3.8-27b.chat_template.jinja"))).unwrap().unwrap();
    let req: serde_json::Value = serde_json::from_str(&read("agent-request.json")).unwrap();
    let want: serde_json::Value = serde_json::from_str(&read("agent-request.vllm.json")).unwrap();
    let tokenizer = specrt::weights::find_in_snapshot("orcarouter/Qwen3.8-27B-Uncensored-NVFP4", "tokenizer.json").ok().and_then(|p| tokenizers::Tokenizer::from_file(p).ok());
    let cases =
        [("medium", serde_json::json!({"reasoning_effort": "medium"})), ("no_thinking", serde_json::json!({"enable_thinking": false})), ("low", serde_json::json!({"reasoning_effort": "low"}))];
    for (name, mut vars) in cases {
        vars["tools"] = req["tools"].clone();
        let text = t.render_with(req["messages"].as_array().unwrap(), &vars).unwrap();
        assert_eq!(text, want[name]["text"].as_str().unwrap(), "{name}");
        if let Some(tok) = &tokenizer {
            let ids: Vec<u64> = tok.encode(text.as_str(), false).unwrap().get_ids().iter().map(|&i| i as u64).collect();
            let expected: Vec<u64> = want[name]["tokens"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
            assert_eq!(ids, expected, "{name}");
        }
    }
}

#[test]
fn qwen3_wraps_a_user_turn_and_closes_the_thinking_block() {
    assert_eq!(template("Qwen3-0.6B.tokenizer_config.json").render_user("hi").unwrap(), "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
}

#[test]
fn qwen25_adds_the_default_system_prompt() {
    assert_eq!(
        template("Qwen2.5-0.5B.tokenizer_config.json").render_user("hi").unwrap(),
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    );
}

#[test]
fn a_multi_turn_conversation_renders_each_message_with_its_role() {
    let messages = vec![
        serde_json::json!({"role": "system", "content": "Be brief."}),
        serde_json::json!({"role": "user", "content": "What is a KV cache?"}),
        serde_json::json!({"role": "assistant", "content": "Stored keys and values."}),
        serde_json::json!({"role": "user", "content": "Show Rust."}),
    ];
    let text = template("Qwen3-0.6B.tokenizer_config.json").render(&messages).unwrap();
    assert!(text.starts_with("<|im_start|>system\nBe brief.<|im_end|>\n"), "{text}");
    assert!(text.contains("<|im_start|>user\nWhat is a KV cache?<|im_end|>\n<|im_start|>assistant\n"), "{text}");
    assert!(text.contains("Stored keys and values.<|im_end|>\n<|im_start|>user\nShow Rust.<|im_end|>\n"), "{text}");
    assert!(text.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"), "{text}");
    assert!(!text.contains("Human:") && !text.contains("Assistant:"));
}

#[test]
fn the_template_says_whether_it_supports_and_opens_thinking() {
    use specrt::chat::Thinking;
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let read = |f: &str| std::fs::read_to_string(fixtures.join(f)).unwrap();
    let qwen = ChatTemplate::from_files(&read("qwen3.8-27b.tokenizer_config.json"), Some(&read("qwen3.8-27b.chat_template.jinja"))).unwrap().unwrap();
    assert_eq!(qwen.thinking(), Thinking::OpensInPrompt);
    assert_eq!(template("Qwen2.5-0.5B.tokenizer_config.json").thinking(), Thinking::Unsupported);
}

fn family_template(name: &str) -> ChatTemplate {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/templates").join(format!("{name}.jinja"));
    let source = std::fs::read_to_string(path).unwrap();
    ChatTemplate::from_files("{}", Some(&source)).unwrap().unwrap()
}

#[test]
fn every_family_template_gets_its_tool_parser_or_an_explicit_none() {
    let table = [
        ("gemma3", ToolFormat::None),
        ("smollm3", ToolFormat::Hermes),
        ("olmo2", ToolFormat::None),
        ("granite3", ToolFormat::ToolCallList),
        ("llama3", ToolFormat::BareJson),
        ("mistral-small3", ToolFormat::None),
        ("phi3", ToolFormat::None),
        ("phi4", ToolFormat::FunctionsList),
        ("qwen3", ToolFormat::Hermes),
        ("qwen3.5", ToolFormat::XmlFunction),
        ("qwen3.5-moe", ToolFormat::XmlFunction),
        ("qwen3.8", ToolFormat::XmlFunction),
        ("glm4.5", ToolFormat::KeyValueXml),
        ("gpt-oss", ToolFormat::Channel(ChannelSpec::harmony())),
    ];
    for (family, want) in table {
        let got = family_template(family).tool_format();
        eprintln!("{family}: {got:?}");
        assert_eq!(got, want, "{family}");
    }
}

#[test]
fn the_tool_format_comes_from_the_template_text() {
    let json = |t: &str| format!(r#"{{"chat_template": {}}}"#, serde_json::to_string(t).unwrap());
    let format = |t: &str| ChatTemplate::from_tokenizer_config(&json(t)).unwrap().unwrap().tool_format();
    assert_eq!(format("{{ messages }}"), ToolFormat::None);
    assert_eq!(format("{% if tools %}<tool_call>{\"name\": \"x\"}</tool_call>{% endif %}"), ToolFormat::Hermes);
    assert_eq!(format("{% if tools %}<tool_call>\n<function=x>\n<parameter=a>{% endif %}"), ToolFormat::XmlFunction);
    assert_eq!(format("{% if tools %}[AVAILABLE_TOOLS]{% endif %}"), ToolFormat::Unparsed);
    assert_eq!(format("{% if tools %}<tool_call>f\n<arg_key>a</arg_key>\n<arg_value>1</arg_value>{% endif %}"), ToolFormat::KeyValueXml);
    assert_eq!(ToolFormat::KeyValueXml.parser(), Some("xml_kv"));
    assert_eq!(ToolFormat::Hermes.parser(), Some("hermes"));
    assert_eq!(ToolFormat::Unparsed.parser(), None);
}

#[test]
fn channel_templates_get_a_channel_format_from_their_markers() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let gpt = std::fs::read_to_string(fixtures.join("templates/gpt-oss.jinja")).unwrap();
    let t = ChatTemplate::from_files("{}", Some(&gpt)).unwrap().unwrap();
    assert_eq!(t.tool_format(), ToolFormat::Channel(ChannelSpec::harmony()));
    assert_eq!(t.tool_format().parser(), Some("channel"));
    let glimmer = std::fs::read_to_string(fixtures.join("popular/meta-models__Muse-Glimmer-30B/chat_template.jinja")).unwrap();
    let t = ChatTemplate::from_files("{}", Some(&glimmer)).unwrap().unwrap();
    assert_eq!(t.tool_format(), ToolFormat::Channel(ChannelSpec::atem()));
    assert_eq!(t.tool_format().parser(), Some("channel"));
    assert!(!t.skips_special_tokens());
}

#[test]
fn the_glimmer_template_renders_reasoning_strength_and_atem_tool_calls() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let source = std::fs::read_to_string(fixtures.join("popular/meta-models__Muse-Glimmer-30B/chat_template.jinja")).unwrap();
    let t = ChatTemplate::from_files("{}", Some(&source)).unwrap().unwrap();
    let tool = serde_json::json!({"type": "function", "function": {"name": "get_current_weather", "description": "d", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}});
    let call = serde_json::json!({"id": "call_1", "type": "function", "function": {"name": "get_current_weather", "arguments": {"city": "Dallas", "days": 3}}});
    let messages = [
        serde_json::json!({"role": "user", "content": "weather?"}),
        serde_json::json!({"role": "assistant", "content": "", "reasoning_content": "Need weather.", "tool_calls": [call]}),
    ];
    let text = t.render_with(&messages, &serde_json::json!({"tools": [tool], "reasoning_strength": "high"})).unwrap();
    assert!(text.contains("Reasoning strength: high."), "{text}");
    assert!(text.contains("<\u{7c}start\u{7c}>assistant to=self<\u{7c}message\u{7c}>Need weather.<\u{7c}eom\u{7c}>"), "{text}");
    assert!(text.contains("<\u{7c}start\u{7c}>assistant to=get_current_weather<\u{7c}message\u{7c}>"), "{text}");
    assert!(text.contains("<atem:invoke name=\"get_current_weather\">"), "{text}");
    let mut close = String::new();
    for c in ['<', '/', 'a', 't', 'e', 'm', ':', 'p', 'a', 'r', 'a', 'm', 'e', 't', 'e', 'r', '>'] {
        close.push(c);
    }
    assert!(text.contains(&format!("<atem:parameter name=\"city\">Dallas{close}")), "{text}");
    assert!(text.contains(&format!("<atem:parameter name=\"days\">3{close}")), "{text}");
    assert!(text.contains("<\u{7c}eot\u{7c}>"), "{text}");
}

#[test]
fn the_glm_template_renders_tools_and_a_tool_call_in_the_key_value_xml_the_parser_reads() {
    let t = family_template("glm4.5");
    assert_eq!(t.tool_format().parser(), Some("xml_kv"));
    let tool = serde_json::json!({"type": "function", "function": {"name": "get_weather", "description": "d", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}});
    let call = serde_json::json!({"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Dublin", "days": 3}}});
    let messages = [
        serde_json::json!({"role": "user", "content": "weather?"}),
        serde_json::json!({"role": "assistant", "content": "", "tool_calls": [call]}),
        serde_json::json!({"role": "tool", "content": "rain"}),
    ];
    let text = t.render_with(&messages, &serde_json::json!({"tools": [tool]})).unwrap();
    assert!(text.starts_with("[gMASK]<sop>"), "{text}");
    assert!(text.contains("<tools>") && text.contains("\"name\": \"get_weather\""), "{text}");
    assert!(text.contains("<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Dublin</arg_value>"), "{text}");
    assert!(text.contains("<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n</tool_call>"), "{text}");
    assert!(text.contains("<tool_response>\nrain\n</tool_response>"), "{text}");
    assert!(text.ends_with("<\u{7c}assistant\u{7c}>\n<think>") || text.ends_with("<\u{7c}assistant\u{7c}>"), "{text}");
}

#[test]
fn the_gpt_oss_template_renders_with_tools_and_a_date() {
    let t = family_template("gpt-oss");
    let tool = serde_json::json!({"type": "function", "function": {"name": "get_weather", "description": "d", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}});
    let messages = [serde_json::json!({"role": "user", "content": "hi"})];
    let text = t.render_with(&messages, &serde_json::json!({"tools": [tool]})).unwrap();
    assert!(text.contains("Current date: 20") && text.contains("functions.get_weather") || text.contains("get_weather"), "{text}");
    assert!(text.ends_with("<\u{7c}start\u{7c}>assistant"), "{text}");
}

const HUB_FIXTURE_DATE: i64 = 1795521600;

#[test]
fn hub_templates_render_the_same_text_as_transformers() {
    let hub = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/templates/hub");
    let cases: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(hub.join("cases.json")).unwrap()).unwrap();
    let mut checked = 0;
    for entry in std::fs::read_dir(&hub).unwrap() {
        let dir = entry.unwrap().path();
        if !dir.is_dir() {
            continue;
        }
        let read = |f: &str| std::fs::read_to_string(dir.join(f)).unwrap();
        let t = ChatTemplate::from_files(&read("tokenizer_config.json"), Some(&read("chat_template.jinja"))).unwrap().unwrap().with_now(HUB_FIXTURE_DATE);
        let want: serde_json::Value = serde_json::from_str(&read("expected.json")).unwrap();
        for (name, case) in cases.as_object().unwrap() {
            let text = t.render_with(case["messages"].as_array().unwrap(), &case["vars"]).unwrap();
            assert_eq!(text, want[name].as_str().unwrap(), "{} {name}", dir.display());
            checked += 1;
        }
    }
    assert_eq!(checked, 12);
}
