use serde_json::{Value, json};

pub const CHAT: u16 = 1;
pub const COMPLETIONS: u16 = 2;
pub const BENCH: u16 = 4;
pub const IMAGES: u16 = 8;
pub const VIDEOS: u16 = 16;
pub const DUPLEX: u16 = 32;
pub const VOICES: u16 = 64;
pub const TRANSCRIBE: u16 = 128;
pub const SPEECH: u16 = 256;
const MEDIA: u16 = IMAGES | VIDEOS;
const GENERATE: u16 = CHAT | COMPLETIONS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Usage {
    Read,
    Validated,
    ZeroOnly,
    Ignored,
}

impl Usage {
    pub fn label(self) -> &'static str {
        match self {
            Usage::Read => "supported",
            Usage::Validated => "supported",
            Usage::ZeroOnly => "zero_only",
            Usage::Ignored => "ignored",
        }
    }
}

pub struct Field {
    pub name: &'static str,
    pub on: u16,
    pub usage: Usage,
    pub ty: &'static str,
    pub note: &'static str,
}

const fn f(name: &'static str, on: u16, usage: Usage, ty: &'static str, note: &'static str) -> Field {
    Field { name, on, usage, ty, note }
}

pub const FIELDS: &[Field] = &[
    f(
        "model",
        CHAT | COMPLETIONS | BENCH | MEDIA | DUPLEX | TRANSCRIBE | SPEECH,
        Usage::Read,
        "string",
        "a configured model id or served name; defaults to the only model; on transcriptions whisper-1 or an unknown id picks the loaded speech to text model; on speech tts-1 or an unknown id picks the loaded text to speech model, and a Kokoro id is refused because the engine has no Kokoro",
    ),
    f("input", SPEECH, Usage::Read, "string", "the text to say, 1 to 20000 characters"),
    f("lexicon", SPEECH, Usage::Read, "object", "words mapped to how they are said, replaced as whole words before the text is normalised"),
    f("speed", SPEECH, Usage::Ignored, "number", "accepted and ignored"),
    f("file", TRANSCRIBE, Usage::Read, "file", "multipart: a WAV, PCM16 or float32, any rate (resampled to the model's), mono or stereo (downmixed), up to media.max_audio_bytes"),
    f("language", TRANSCRIBE, Usage::Read, "string", "ISO code such as en; skips language detection on multilingual models, ignored by English only ones"),
    f(
        "type",
        DUPLEX,
        Usage::Validated,
        "string",
        "start; then control messages say, mode, interrupt, stop. The server sends ready, text, said, late, queued, end and error events and binary PCM16 frames",
    ),
    f(
        "card",
        DUPLEX,
        Usage::Read,
        "string or object",
        "the character card as text, or its fields from the model family (persona, name, gender, backchannel, other_name, relationship, situation for Haru)",
    ),
    f(
        "voice",
        DUPLEX | SPEECH,
        Usage::Read,
        "string or object",
        "voice reference: base64 PCM16 mono at the model rate, {id} from /v1/duplex/voices, or {wav} base64; on speech a voice name from /v1/audio/voices, case insensitive, an unknown name such as alloy gets the model's default voice",
    ),
    f("speak_first", DUPLEX, Usage::Read, "boolean", "the model opens the conversation"),
    f("mode", DUPLEX, Usage::Validated, "string", "free (default) or relay: with an empty say queue relay only allows silence"),
    f("resume", DUPLEX, Usage::Read, "string", "the resume token of a dropped session, when duplex.keep_idle_secs is set"),
    f("replay", DUPLEX, Usage::Read, "object", "test hook behind duplex.allow_replay: a raw prompt and recorded noise"),
    f("audio", VOICES, Usage::Read, "string", "base64 PCM16 mono or WAV"),
    f("format", VOICES, Usage::Validated, "string", "pcm16 (default) or wav"),
    f("sample_rate", VOICES, Usage::Read, "integer", "of pcm16 audio, default 24000"),
    f("size", MEDIA, Usage::Validated, "string", "WIDTHxHEIGHT, a multiple of the model's pixel step; refused with the nearest valid size; auto or absent takes the family default"),
    f("output_format", IMAGES, Usage::Validated, "string", "png only"),
    f("negative_prompt", MEDIA, Usage::Read, "string", "extension; used when guidance turns on classifier free guidance"),
    f("steps", MEDIA, Usage::Read, "integer", "extension, 1 to 200; defaults to the pipeline's steps"),
    f("guidance", MEDIA | DUPLEX, Usage::Read, "number", "extension, 0 to 30; defaults to the pipeline's guidance; on duplex the MeanFlow guidance"),
    f("sampler", MEDIA, Usage::Validated, "string", "extension; one of the family's samplers"),
    f("seconds", VIDEOS, Usage::Read, "string or number", "clip length; becomes the nearest frame count the video VAE takes at fps"),
    f("frames", VIDEOS, Usage::Read, "integer", "extension; 1 plus a multiple of the VAE's temporal step, wins over seconds"),
    f("fps", VIDEOS, Usage::Read, "integer", "extension, 1 to 120; the MP4 frame rate, defaults to the family's fps"),
    f("sequential_cfg", VIDEOS, Usage::Read, "boolean", "extension; run the guidance passes one after the other to save memory"),
    f("tiled_vae", VIDEOS, Usage::Read, "boolean", "extension; decode the video in tiles"),
    f("partial_images", IMAGES, Usage::Read, "integer", "with stream, a low resolution preview every k steps"),
    f("quality", IMAGES, Usage::Ignored, "string", "accepted and ignored"),
    f("style", IMAGES, Usage::Ignored, "string", "accepted and ignored"),
    f("background", IMAGES, Usage::Ignored, "string", "accepted and ignored"),
    f("moderation", IMAGES, Usage::Ignored, "string", "accepted and ignored"),
    f("messages", CHAT, Usage::Read, "array", "non-empty; text content only, images and video go through content parts when the model has vision"),
    f("prompt", COMPLETIONS | MEDIA | TRANSCRIBE, Usage::Read, "string", "one prompt; batched prompts are refused; on transcriptions the previous text, fed as the decoder's previous context"),
    f("prompts", BENCH, Usage::Read, "array", "non-empty array of strings"),
    f("repeat", BENCH, Usage::Read, "integer", "1 to 100"),
    f("max_tokens", CHAT | COMPLETIONS | BENCH, Usage::Read, "integer", "at least 1"),
    f("max_completion_tokens", GENERATE, Usage::Read, "integer", "wins over max_tokens"),
    f("temperature", GENERATE | DUPLEX | TRANSCRIBE, Usage::Read, "number", "defaults to 0; on duplex 0 to 2, defaults to the family's text temperature; on transcriptions 0 to 1, 0 is greedy"),
    f("top_p", GENERATE, Usage::Read, "number", ""),
    f("top_k", GENERATE, Usage::Read, "integer", "extension"),
    f("min_p", GENERATE, Usage::Read, "number", "extension"),
    f(
        "seed",
        GENERATE | MEDIA | DUPLEX | SPEECH,
        Usage::Read,
        "integer",
        "on images the same seed gives the same image, image i of n uses seed + i; on videos the same seed gives the same clip; on speech the same seed gives the same samples, random when absent",
    ),
    f("stop", GENERATE, Usage::Read, "string or array of strings", ""),
    f("stream", GENERATE | IMAGES, Usage::Read, "boolean", "on images: server sent events image_generation.progress, image_generation.partial_image, image_generation.completed"),
    f("stream_options", GENERATE, Usage::Read, "object", "include_usage"),
    f("ignore_eos", GENERATE, Usage::Read, "boolean", "extension"),
    f("tools", CHAT, Usage::Read, "array", "function tools with a name"),
    f(
        "tool_choice",
        CHAT,
        Usage::Read,
        "string",
        "auto, none, required or a named function object with type function; required and named choices force a tool call through a grammar and need a model with a known tool call format",
    ),
    f("chat_template_kwargs", CHAT, Usage::Read, "object", "passed to the chat template"),
    f("reasoning_effort", CHAT, Usage::Read, "string", "none, minimal, low, medium, high, xhigh or max"),
    f("reasoning", CHAT, Usage::Read, "object", "effort"),
    f("reasoning_budget_tokens", GENERATE, Usage::Read, "integer", "caps thinking tokens"),
    f("thinking_budget_tokens", GENERATE, Usage::Read, "integer", "alias of reasoning_budget_tokens"),
    f("cache_salt", GENERATE, Usage::Read, "string", "isolates the prefix cache"),
    f("n", GENERATE | IMAGES, Usage::Read, "integer", "1 to 16; above 1 needs a model loaded with more than one parallel request; on images 1 to the family's max_images"),
    f("logprobs", GENERATE, Usage::Read, "boolean or integer", "boolean on chat, integer on completions; needs the batched engine"),
    f("top_logprobs", CHAT, Usage::Read, "integer", "needs logprobs: true"),
    f(
        "response_format",
        GENERATE | IMAGES | TRANSCRIBE | SPEECH,
        Usage::Validated,
        "object or string",
        "chat and completions: json_object, json_schema, needs the batched engine; images: b64_json (default) or url, served from /v1/images/files for images.file_ttl_secs; transcriptions: json (default, {text}), text or verbose_json (language, duration, segments); speech: pcm streams audio/L16 frame by frame, anything else answers one audio/wav",
    ),
    f("frequency_penalty", GENERATE, Usage::ZeroOnly, "number", "only 0 or null is accepted"),
    f("presence_penalty", GENERATE, Usage::ZeroOnly, "number", "only 0 or null is accepted"),
    f("user", GENERATE | MEDIA, Usage::Ignored, "string", "accepted and ignored"),
    f("parallel_tool_calls", GENERATE, Usage::Ignored, "boolean", "accepted and ignored"),
    f("store", GENERATE, Usage::Ignored, "boolean", "accepted and ignored"),
    f("metadata", GENERATE, Usage::Ignored, "object", "accepted and ignored"),
];

pub fn lookup(name: &str) -> Option<&'static Field> {
    FIELDS.iter().find(|f| f.name == name)
}

pub fn model_features(model: &str) -> Result<inference_bench_core::doctor::ModelFeatures, String> {
    inference_bench_core::doctor::features(model).map(|(_, f)| f)
}

fn endpoint_of(method: &str, path: &str) -> u16 {
    match (method, path) {
        ("POST", "/v1/chat/completions") => CHAT,
        ("POST", "/v1/completions") => COMPLETIONS,
        ("POST", "/v1/bench") => BENCH,
        ("POST", "/v1/images/generations") => IMAGES,
        ("POST", "/v1/videos") => VIDEOS,
        ("GET", "/v1/duplex") => DUPLEX,
        ("POST", "/v1/duplex/voices") => VOICES,
        ("POST", "/v1/audio/transcriptions") => TRANSCRIBE,
        ("POST", "/v1/audio/speech") => SPEECH,
        _ => 0,
    }
}

pub fn fields_json(on: u16) -> Value {
    Value::Array(FIELDS.iter().filter(|f| f.on & on != 0).map(|f| json!({"name": f.name, "status": f.usage.label(), "type": f.ty, "note": f.note})).collect())
}

pub fn routes_with_fields(routes: &[crate::landing::ApiRoute]) -> Value {
    Value::Array(
        routes
            .iter()
            .map(|r| {
                let mut v = json!({"method": r.method, "path": r.path, "purpose": r.purpose});
                let on = endpoint_of(r.method, r.path);
                if on != 0 {
                    v["fields"] = fields_json(on);
                }
                if r.path == "/v1/audio/transcriptions" {
                    v["content_type"] = json!("multipart/form-data");
                    v["unknown_fields"] = json!("ignored");
                }
                if r.path == "/v1/audio/speech" {
                    v["unknown_fields"] = json!("ignored");
                    v["responses"] = json!({"pcm": "audio/L16, PCM16 little endian mono streamed frame by frame, rate in x-sample-rate, cache-control no-store", "other": "audio/wav, PCM16 mono"});
                }
                if r.path == "/v1/realtime" {
                    v["protocol"] = json!("websocket");
                    v["client_events"] = json!(["session.update", "input_audio_buffer.append"]);
                    v["server_events"] = json!(["session.created", "session.updated", "response.created", "response.output_audio.delta", "response.output_audio_transcript.delta", "error"]);
                    v["unsupported"] = json!(crate::duplex::REALTIME_UNSUPPORTED);
                }
                if r.path == "/v1/duplex" {
                    v["protocol"] = json!("websocket");
                    v["frames"] = json!("binary PCM16 little endian mono at the model rate, one model frame per message both ways (3200 samples, 6400 bytes for Haru)");
                }
                v
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn read_by_handlers() -> BTreeSet<String> {
        let source = concat!(include_str!("app.rs"), include_str!("images.rs"), include_str!("videos.rs"), include_str!("duplex.rs"), include_str!("audio.rs"));
        let mut names = BTreeSet::new();
        let marker = "body[\"";
        for (at, _) in source.match_indices(marker) {
            let rest = &source[at + marker.len()..];
            if let Some(end) = rest.find('"') {
                names.insert(rest[..end].to_string());
            }
        }
        names.extend(form_fields());
        names
    }

    fn form_fields() -> BTreeSet<String> {
        let source = include_str!("audio.rs");
        let body = &source[source.find("async fn read_form").unwrap()..];
        let body = &body[..body.find("\n}\n").unwrap()];
        body.lines().filter_map(|l| l.trim().strip_prefix('"')?.split_once("\" =>").map(|(n, _)| n.to_string())).collect()
    }

    #[test]
    fn the_tool_choice_text_matches_the_choices_the_server_accepts() {
        let text = lookup("tool_choice").unwrap().note;
        assert!(!text.contains("refused"), "{text}");
        let tools = vec![json!({"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}})];
        let named = json!({"type": "function", "function": {"name": "get_weather"}});
        for (word, choice) in [("auto", json!("auto")), ("none", json!("none")), ("required", json!("required")), ("function", named)] {
            assert!(text.contains(word), "{word} missing from {text}");
            inference_bench_core::specrt_grammar::parse_tool_choice(&choice, &tools, true).unwrap();
        }
        assert!(inference_bench_core::specrt_grammar::parse_tool_choice(&json!("sometimes"), &tools, true).is_err());
    }

    #[test]
    fn the_transcription_route_lists_exactly_the_form_fields_it_reads() {
        let listed: BTreeSet<String> = FIELDS.iter().filter(|f| f.on & TRANSCRIBE != 0).map(|f| f.name.to_string()).collect();
        assert_eq!(listed, form_fields());
        assert_eq!(form_fields().len(), 6);
    }

    #[test]
    fn every_field_the_handlers_read_is_in_the_manifest() {
        let missing: Vec<String> = read_by_handlers().into_iter().filter(|n| lookup(n).is_none()).collect();
        assert!(missing.is_empty(), "read by app.rs but missing from capabilities::FIELDS: {missing:?}");
    }

    #[test]
    fn every_supported_field_in_the_manifest_is_read_by_a_handler() {
        let read = read_by_handlers();
        let stale: Vec<&str> = FIELDS.iter().filter(|f| f.usage == Usage::Read && !read.contains(f.name)).map(|f| f.name).collect();
        assert!(stale.is_empty(), "in capabilities::FIELDS as supported but never read: {stale:?}");
    }

    #[test]
    fn field_names_are_unique_and_every_generate_endpoint_has_fields() {
        let names: BTreeSet<&str> = FIELDS.iter().map(|f| f.name).collect();
        assert_eq!(names.len(), FIELDS.len());
        for on in [CHAT, COMPLETIONS, BENCH, IMAGES, VIDEOS, DUPLEX, VOICES, TRANSCRIBE, SPEECH] {
            assert!(!fields_json(on).as_array().unwrap().is_empty());
        }
    }
}
