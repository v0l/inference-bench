use crate::loader::LoaderOptions;
use crate::serve::{ServeOptions, SpeculativeOptions};
use crate::spec::{BackendChoice, KvDtype, PrefixCacheOptions, Quant, RopeExtension, RuntimeOptions, TileChoice};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::time::Duration;

pub const DEFAULT_MAX_NUM_SEQS: usize = 8;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Profile {
    #[default]
    MaxPerformance,
    LowMemory,
}

impl Profile {
    pub const ALL: [Profile; 2] = [Profile::MaxPerformance, Profile::LowMemory];

    pub fn label(self) -> &'static str {
        match self {
            Profile::MaxPerformance => "max performance",
            Profile::LowMemory => "low memory",
        }
    }

    pub fn values(self) -> BTreeMap<String, Value> {
        let mut v = BTreeMap::new();
        match self {
            Profile::MaxPerformance => {
                v.insert("runtime.prefix_cache.enabled".into(), json!(true));
            }
            Profile::LowMemory => {
                v.insert("runtime.requant.mlp_tail".into(), json!("nvfp4_g16"));
                v.insert("speculative.enabled".into(), json!(false));
                v.insert("runtime.kv_dtype".into(), json!("fp8"));
                v.insert("serve.max_num_seqs".into(), json!(2));
                v.insert("serve.max_batched_tokens".into(), json!(2048));
                v.insert("runtime.prefill_chunk".into(), json!(512));
                v.insert("runtime.prefix_cache.enabled".into(), json!(false));
                v.insert("runtime.prefix_cache.max_snapshots".into(), json!(0));
                v.insert("runtime.vision.cache_mb".into(), json!(64));
                v.insert("runtime.vision.max_batch".into(), json!(1));
                v.insert("runtime.loader.host_budget_mb".into(), json!(512));
            }
        }
        v
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EngineChoice {
    pub profile: Profile,
    pub overrides: BTreeMap<String, Value>,
    #[serde(skip)]
    pub solved: Option<Box<crate::solve::Solved>>,
}

impl EngineChoice {
    pub fn is_custom(&self) -> bool {
        !self.overrides.is_empty()
    }

    pub fn select(&mut self, profile: Profile) {
        self.profile = profile;
        self.overrides.clear();
    }

    pub fn value(&self, key: &str) -> Value {
        if let Some(v) = self.overrides.get(key) {
            return v.clone();
        }
        if let Some(v) = self.solved.as_ref().and_then(|s| s.options.get(key)) {
            return v.clone();
        }
        if let Some(v) = self.profile.values().get(key) {
            return v.clone();
        }
        default_of(key).unwrap_or(Value::Null)
    }

    pub fn base(&self, key: &str) -> Value {
        self.profile.values().get(key).cloned().or_else(|| default_of(key)).unwrap_or(Value::Null)
    }

    pub fn is_default(&self, key: &str) -> bool {
        self.base(key) == self.value(key)
    }

    pub fn set(&mut self, key: &str, value: Value) {
        if self.base(key) == value {
            self.overrides.remove(key);
        } else {
            self.overrides.insert(key.to_string(), value);
        }
    }

    pub fn reset(&mut self, key: &str) {
        self.overrides.remove(key);
    }

    pub fn values(&self) -> BTreeMap<String, Value> {
        schema().iter().map(|f| (f.key.clone(), self.value(&f.key))).collect()
    }

    pub fn sparse_values(&self) -> BTreeMap<String, Value> {
        self.profile.values().into_iter().chain(self.overrides.clone()).collect()
    }

    pub fn apply(&self, opts: ServeOptions) -> Result<ServeOptions> {
        apply_sparse(&self.sparse_values(), opts)
    }

    pub fn apply_overrides(&self, opts: ServeOptions) -> Result<ServeOptions> {
        apply_sparse(&self.overrides, opts)
    }
}

fn validate(opts: &ServeOptions) -> Result<()> {
    let s = &opts.speculative;
    if let Some(crate::serve::DraftTokens::Fixed(k)) = s.draft_tokens {
        anyhow::ensure!(k >= 1, "speculative.draft_tokens (draft tokens) must be at least 1");
    }
    if let Some(b) = s.max_batch {
        anyhow::ensure!(b >= 1, "speculative.max_batch (mtp batch limit) must be at least 1");
        anyhow::ensure!(b <= opts.max_num_seqs, "speculative.max_batch (mtp batch limit) {b} is above parallel requests {}", opts.max_num_seqs);
    }
    if let Some(r) = &opts.runtime {
        r.prefix_cache.validate()?;
        r.loader.validate()?;
    }
    anyhow::ensure!(opts.max_batched_tokens >= 64, "serve.max_batched_tokens (batched tokens) must be at least 64");
    anyhow::ensure!(opts.max_long_in_flight >= 1, "serve.max_long_in_flight (long prompts at once) must be at least 1");
    Ok(())
}

pub fn apply_sparse(sparse: &BTreeMap<String, Value>, opts: ServeOptions) -> Result<ServeOptions> {
    let mut values: BTreeMap<String, Value> = schema().iter().map(|f| (f.key.clone(), f.default.clone())).collect();
    values.extend(sparse.clone());
    apply_values(&values, sparse, opts)
}

fn apply_values(values: &BTreeMap<String, Value>, sparse: &BTreeMap<String, Value>, mut opts: ServeOptions) -> Result<ServeOptions> {
    {
        if let Some(v) = values.get("serve.max_batched_tokens").and_then(Value::as_u64) {
            opts.max_batched_tokens = v as usize;
        }
        if let Some(v) = values.get("serve.itl_target_ms").and_then(Value::as_u64) {
            opts.itl_target = Duration::from_millis(v);
        }
        if let Some(v) = values.get("serve.step_cost").and_then(Value::as_f64) {
            opts.step_cost = v;
        }
        if let Some(v) = values.get("serve.whole_prompt_tokens").and_then(Value::as_u64) {
            opts.whole_prompt_tokens = v as usize;
        }
        if let Some(v) = values.get("serve.min_prefill_tokens").and_then(Value::as_u64) {
            opts.min_prefill_tokens = v as usize;
        }
        if let Some(v) = values.get("serve.swap_space_gb").and_then(Value::as_f64) {
            opts.swap_space_gb = v;
        }
        if let Some(v) = values.get("serve.admit_lookahead").and_then(Value::as_u64) {
            opts.admit_lookahead = v as usize;
        }
        if let Some(v) = values.get("serve.prefill_burst_tokens").and_then(Value::as_u64) {
            opts.prefill_burst_tokens = v as usize;
        }
        if let Some(v) = values.get("serve.max_long_in_flight").and_then(Value::as_u64) {
            opts.max_long_in_flight = v as usize;
        }
        if let Some(v) = values.get("serve.max_overtakes").and_then(Value::as_u64) {
            opts.max_overtakes = v as usize;
        }
        if let Some(v) = values.get("serve.stall_budget_ms").and_then(Value::as_u64) {
            opts.stall_budget = Duration::from_millis(v);
        }
        if let Some(v) = values.get("serve.min_stall_chunk_tokens").and_then(Value::as_u64) {
            opts.min_stall_chunk_tokens = v as usize;
        }
        if let Some(v) = values.get("serve.prefill_calls_per_step").and_then(Value::as_u64) {
            opts.prefill_calls_per_step = v as usize;
        }
        if let Some(v) = values.get("serve.tp").and_then(Value::as_u64) {
            opts.tp = v as usize;
        }
        let mut runtime = serde_json::to_value(RuntimeOptions::default())?;
        for (key, value) in values {
            if let Some(path) = key.strip_prefix("runtime.").filter(|_| !value.is_null()) {
                set_path(&mut runtime, path, value.clone());
            }
        }
        opts.runtime = Some(serde_json::from_value(runtime).context("runtime options")?);
        let mut spec = Map::new();
        for (k, v) in sparse {
            if let Some(rest) = k.strip_prefix("speculative.") {
                spec.insert(rest.to_string(), v.clone());
            }
        }
        opts.speculative = serde_json::from_value(Value::Object(spec)).context("speculative options")?;
        validate(&opts)?;
        Ok(opts)
    }
}

fn set_path(root: &mut Value, path: &str, value: Value) {
    let mut node = root;
    let parts: Vec<&str> = path.split('.').collect();
    for (i, part) in parts.iter().enumerate() {
        let Some(map) = node.as_object_mut() else { return };
        if i + 1 == parts.len() {
            map.insert(part.to_string(), value);
            return;
        }
        node = map.entry(part.to_string()).or_insert_with(|| Value::Object(Map::new()));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Group {
    Basic,
    Parallel,
    Mtp,
    PrefixCache,
    Serving,
    Runtime,
    Loader,
    Offload,
}

impl Group {
    pub const ALL: [Group; 8] = [Group::Basic, Group::Parallel, Group::Mtp, Group::PrefixCache, Group::Serving, Group::Runtime, Group::Loader, Group::Offload];

    pub fn label(self) -> &'static str {
        match self {
            Group::Basic => "basic",
            Group::Parallel => "parallel requests",
            Group::Mtp => "mtp",
            Group::PrefixCache => "prefix cache",
            Group::Serving => "serving",
            Group::Runtime => "runtime",
            Group::Loader => "loader",
            Group::Offload => "offload",
        }
    }

    pub fn advanced(self) -> bool {
        self != Group::Basic
    }

    pub fn heading(self) -> &'static str {
        match self {
            Group::Basic => "Common",
            Group::Parallel | Group::Serving => "Batching and prefill",
            Group::Mtp => "Speculative decoding",
            Group::PrefixCache => "Prefix cache",
            Group::Runtime => "Kernels and runtime",
            Group::Loader => "Loader",
            Group::Offload => "Offload and memory tiers",
        }
    }
}

pub const COMMON: &[&str] =
    &["serve.max_model_len", "runtime.kv_dtype", "serve.kv_cache_bytes", "serve.max_num_seqs", "runtime.offload.vram_budget", "speculative.enabled", "speculative.draft_tokens"];

pub const SECTION_ORDER: [&str; 6] = ["Batching and prefill", "Speculative decoding", "Prefix cache", "Offload and memory tiers", "Kernels and runtime", "Loader"];

pub struct Layout {
    pub common: Vec<Field>,
    pub sections: Vec<(&'static str, Vec<Field>)>,
}

pub fn layout(has_mtp: bool) -> Layout {
    let all = schema();
    let shown = |f: &Field| f.common && (has_mtp || f.group != Group::Mtp);
    let mut common: Vec<Field> = all.iter().filter(|f| shown(f)).cloned().collect();
    common.sort_by_key(|f| f.order);
    let mut sections: Vec<(&'static str, Vec<Field>)> = Vec::new();
    for heading in SECTION_ORDER {
        let members: Vec<Field> = all.iter().filter(|f| !shown(f) && f.group.heading() == heading).cloned().collect();
        if !members.is_empty() {
            sections.push((heading, members));
        }
    }
    Layout { common, sections }
}

pub fn matching(fields: &[Field], query: &str) -> Vec<Field> {
    let words: Vec<String> = query.split_whitespace().map(str::to_lowercase).collect();
    fields
        .iter()
        .filter(|f| {
            let hay = format!("{} {} {}", f.label, f.key, f.group.heading()).to_lowercase();
            words.iter().all(|w| hay.contains(w))
        })
        .cloned()
        .collect()
}

#[derive(Debug, Clone, PartialEq)]
pub enum Kind {
    Bool,
    Int { min: u64, max: u64 },
    Choice(&'static [&'static str]),
    Text,
    Json,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Field {
    pub key: String,
    pub label: &'static str,
    pub help: &'static str,
    pub group: Group,
    pub kind: Kind,
    pub optional: bool,
    pub default: Value,
    pub common: bool,
    pub order: usize,
}

impl Field {
    pub fn special(&self) -> bool {
        matches!(self.key.as_str(), "serve.max_model_len" | "serve.max_num_seqs" | "serve.kv_cache_bytes")
    }
}

struct Meta {
    key: &'static str,
    label: &'static str,
    group: Group,
    help: &'static str,
    choices: &'static [&'static str],
    range: (u64, u64),
}

const QUANTS: &[&str] = &["bf16", "fp8_channel", "nvfp4_g16"];

const META: &[Meta] = &[
    Meta {
        key: "serve.max_model_len",
        label: "context length",
        group: Group::Basic,
        help: "Tokens one conversation can hold. Bigger contexts keep more and cost more memory.",
        choices: &[],
        range: (1, u64::MAX),
    },
    Meta {
        key: "serve.kv_cache_bytes",
        label: "kv cache size",
        group: Group::Basic,
        help: "GPU memory to use. What is left after the weights becomes the KV cache that all requests share.",
        choices: &[],
        range: (0, u64::MAX),
    },
    Meta {
        key: "serve.max_num_seqs",
        label: "parallel requests",
        group: Group::Parallel,
        help: "Requests decoded together. They share one KV cache, and a single request still runs at full speed.",
        choices: &[],
        range: (1, 64),
    },
    Meta {
        key: "serve.tp",
        label: "tensor parallel",
        group: Group::Parallel,
        help: "GPUs one model is split across, by attention head and MLP column, with an allreduce after each half layer. One stream decodes faster when the GPUs have peer access. 1 keeps the model on one GPU.",
        choices: &[],
        range: (1, 8),
    },
    Meta {
        key: "serve.max_batched_tokens",
        label: "batched tokens",
        group: Group::Serving,
        help: "Token budget of one scheduler step. Larger prefills faster, smaller keeps decode steps short.",
        choices: &[],
        range: (64, 1 << 20),
    },
    Meta {
        key: "serve.itl_target_ms",
        label: "inter-token cap",
        group: Group::Serving,
        help: "Optional cap in milliseconds on how long a decode stream may wait between tokens while prompts are being read. 0 leaves it to the step cost.",
        choices: &[],
        range: (0, 10_000),
    },
    Meta {
        key: "serve.step_cost",
        label: "step cost",
        group: Group::Serving,
        help: "A step that reads prompts beside decoders may take this many times a plain decode step. Higher reads prompts faster, running streams wait longer between tokens. 1 or less turns it off.",
        choices: &[],
        range: (0, 64),
    },
    Meta {
        key: "serve.whole_prompt_tokens",
        label: "whole prompt limit",
        group: Group::Serving,
        help: "A new prompt up to this many tokens is read in a single step even while others decode. 0 keeps the inter-token target in charge.",
        choices: &[],
        range: (0, 1 << 20),
    },
    Meta {
        key: "serve.min_prefill_tokens",
        label: "guaranteed prefill per step",
        group: Group::Serving,
        help: "Prompt tokens read every step even when decoders already fill the inter-token target. Keeps time to first token bounded under load. 0 leaves prefill to the target alone.",
        choices: &[],
        range: (0, 1 << 20),
    },
    Meta {
        key: "serve.swap_space_gb",
        label: "swap space",
        group: Group::Serving,
        help: "Gigabytes of pinned host memory where a preempted request parks its KV cache and state, instead of recomputing its prompt. 0 always recomputes.",
        choices: &[],
        range: (0, 1 << 20),
    },
    Meta {
        key: "serve.admit_lookahead",
        label: "admission lookahead",
        group: Group::Serving,
        help: "Tokens of generation a new request and each running one reserve KV room for before another request is admitted. Fewer preemptions, later admission. 0 reserves the prompt only.",
        choices: &[],
        range: (0, 1 << 20),
    },
    Meta {
        key: "serve.prefill_burst_tokens",
        label: "long prompt burst",
        group: Group::Serving,
        help: "Prompt tokens read per step while a prompt over 2048 tokens is waiting or being read, even when decoders fill the inter-token target. Long prompts start sooner, running streams wait longer between tokens. 0 leaves long prompts to the guaranteed prefill.",
        choices: &[],
        range: (0, 1 << 20),
    },
    Meta {
        key: "serve.max_long_in_flight",
        label: "long prompts at once",
        group: Group::Serving,
        help: "Prompts over 2048 tokens read at the same time. More starts long prompts together instead of one after another.",
        choices: &[],
        range: (1, 64),
    },
    Meta {
        key: "serve.max_overtakes",
        label: "queue overtakes",
        group: Group::Serving,
        help: "A waiting request that does not fit the KV cache yet lets later requests that do fit start ahead of it, at most this many times. Then nothing behind it starts until it does. 0 keeps strict arrival order.",
        choices: &[],
        range: (0, 1 << 16),
    },
    Meta {
        key: "serve.stall_budget_ms",
        label: "decoder stall budget",
        group: Group::Serving,
        help: "Once a running stream has waited this many milliseconds since its last token, each step reads only the prompt tokens that fit in the budget. Below it prefill uses the full burst. 0 turns it off.",
        choices: &[],
        range: (0, 60_000),
    },
    Meta {
        key: "serve.prefill_calls_per_step",
        label: "prefill calls per step",
        group: Group::Serving,
        help: "Prompt chunks one step reads while other streams decode. Each chunk is as long as the engine reads in one call, so fewer calls keep every stream's wait shorter and long prompts start later. 0 reads up to the step budget.",
        choices: &[],
        range: (0, 64),
    },
    Meta {
        key: "serve.min_stall_chunk_tokens",
        label: "stall cap floor",
        group: Group::Serving,
        help: "Smallest prompt chunk a step reads while the decoder stall cap is active, so the cap never shrinks chunks to where prefill slows down. 0 has no floor.",
        choices: &[],
        range: (0, 1 << 20),
    },
    Meta {
        key: "speculative.enabled",
        label: "mtp",
        group: Group::Mtp,
        help: "Draft tokens with the model's own MTP head and verify them in one step. Output is unchanged.",
        choices: &[],
        range: (0, 0),
    },
    Meta {
        key: "speculative.draft_tokens",
        label: "draft tokens",
        group: Group::Mtp,
        help: "Tokens drafted per step. Auto (the default) picks the count per step from measured step time and acceptance.",
        choices: &[],
        range: (1, u64::MAX),
    },
    Meta { key: "speculative.max_batch", label: "mtp batch limit", group: Group::Mtp, help: "Largest batch that still drafts. Auto uses the model spec.", choices: &[], range: (1, 64) },
    Meta {
        key: "speculative.head_quant",
        label: "draft head",
        group: Group::Mtp,
        help: "Precision of the extra lm_head copy used for drafts. Auto is nvfp4_g16, bf16 makes no copy.",
        choices: QUANTS,
        range: (0, 0),
    },
    Meta {
        key: "runtime.prefix_cache.enabled",
        label: "prefix cache",
        group: Group::PrefixCache,
        help: "Reuse the KV of a prompt prefix seen before, so a long shared prompt is read once.",
        choices: &[],
        range: (0, 0),
    },
    Meta {
        key: "runtime.prefix_cache.snapshot_interval",
        label: "snapshot interval",
        group: Group::PrefixCache,
        help: "Tokens between recurrent state snapshots. A multiple of the 16 token block.",
        choices: &[],
        range: (16, 1 << 20),
    },
    Meta {
        key: "runtime.prefix_cache.max_snapshots",
        label: "max snapshots",
        group: Group::PrefixCache,
        help: "Recurrent state snapshots kept in host memory. 0 keeps none.",
        choices: &[],
        range: (0, 4096),
    },
    Meta {
        key: "runtime.prefix_cache.max_blocks",
        label: "max blocks",
        group: Group::PrefixCache,
        help: "KV blocks the cache may hold. 0 means no limit beyond the pool.",
        choices: &[],
        range: (0, 1 << 24),
    },
    Meta {
        key: "runtime.prefix_cache.async_snapshots",
        label: "async snapshots",
        group: Group::PrefixCache,
        help: "Copy snapshots to the host on a side stream instead of stalling the step.",
        choices: &[],
        range: (0, 0),
    },
    Meta {
        key: "runtime.backend",
        label: "backend",
        group: Group::Runtime,
        help: "Which compute backend runs the model. Auto picks CUDA when there is a card.",
        choices: &["auto", "cuda", "wgpu", "metal"],
        range: (0, 0),
    },
    Meta { key: "runtime.graphs", label: "cuda graphs", group: Group::Runtime, help: "Capture decode steps as CUDA graphs to cut launch overhead.", choices: &[], range: (0, 0) },
    Meta {
        key: "runtime.pdl",
        label: "programmatic launch",
        group: Group::Runtime,
        help: "Let each kernel of a decode graph start launching while the one before it finishes (Hopper and newer).",
        choices: &[],
        range: (0, 0),
    },
    Meta { key: "runtime.fuse", label: "fused kernels", group: Group::Runtime, help: "Fuse neighbouring operations into single kernels.", choices: &[], range: (0, 0) },
    Meta {
        key: "runtime.delta_joins",
        label: "joined delta-net prefill kernels",
        group: Group::Runtime,
        help: "In prefill, run delta conv with its qk norm, and delta gated norm with the lin_out fp8 quant, as one kernel each instead of two. Same bits; off until a paired nsys A/B shows 5 percent or more.",
        choices: &[],
        range: (0, 0),
    },
    Meta {
        key: "runtime.fuse_speculate",
        label: "fused speculative step",
        group: Group::Runtime,
        help: "With MTP drafting, run a prompt chunk and the speculative verify rows in one pass through every weight instead of two. Same tokens as the separate passes.",
        choices: &[],
        range: (0, 0),
    },
    Meta {
        key: "runtime.store_epilogue",
        label: "store epilogue",
        group: Group::Runtime,
        help: "In single stream decode, write a branch projection straight to its buffer instead of clearing the buffer first and adding into it. Same results, one launch fewer per branch.",
        choices: &[],
        range: (0, 0),
    },
    Meta {
        key: "runtime.pdl_hoist",
        label: "hoist weight loads",
        group: Group::Runtime,
        help: "With programmatic launch, prefetch a kernel's weights into L2 before it waits for the kernel ahead. Off until measured faster.",
        choices: &[],
        range: (0, 0),
    },
    Meta {
        key: "runtime.tile",
        label: "gemm tile",
        group: Group::Runtime,
        help: "Tile shape for matrix multiplies. Auto picks per shape.",
        choices: &["auto", "small", "big", "narrow"],
        range: (0, 0),
    },
    Meta {
        key: "runtime.gemm_select",
        label: "gemm selection",
        group: Group::Runtime,
        help: "How a weight matrix multiply picks its kernel at decode and verify row counts. measured times each candidate once per card and shape at load and keeps the fastest in the kernel cache; formula estimates from bytes and occupancy; fixed keeps the old row thresholds.",
        choices: &["measured", "formula", "fixed"],
        range: (0, 0),
    },
    Meta { key: "runtime.big_tile", label: "big tile", group: Group::Runtime, help: "Explicit tile [m, n, k, stages] for the big choice. Auto uses the built in one.", choices: &[], range: (0, 0) },
    Meta {
        key: "runtime.fp4_tile",
        label: "fp4 tile",
        group: Group::Runtime,
        help: "Explicit tile [m, n, k, stages] for the NVFP4 matrix multiply. Auto uses the built in one.",
        choices: &[],
        range: (0, 0),
    },
    Meta {
        key: "runtime.fp8_tile",
        label: "fp8 tile",
        group: Group::Runtime,
        help: "Explicit tile [m, n, wm, wn] for the large FP8 prefill matrix multiply. Auto uses the built in one.",
        choices: &[],
        range: (0, 0),
    },
    Meta { key: "runtime.fp4_stages", label: "fp4 stages", group: Group::Runtime, help: "Pipeline stages of the NVFP4 matrix multiply. Auto uses the built in count.", choices: &[], range: (1, 16) },
    Meta {
        key: "runtime.kv_f16_layers",
        label: "f16 kv layers",
        group: Group::Runtime,
        help: "With fp8 KV, how many of the first attention layers keep f16 KV. The early layers are the most sensitive. Auto keeps the first half up to 32k tokens of context and three quarters above it, where fewer f16 layers drift from f16.",
        choices: &[],
        range: (0, 256),
    },
    Meta { key: "runtime.prefill_chunk", label: "prefill chunk", group: Group::Runtime, help: "Tokens read per prefill pass. Auto sizes it from memory.", choices: &[], range: (16, 1 << 20) },
    Meta { key: "runtime.unsplit", label: "unsplit ops", group: Group::Runtime, help: "Names of fused operations to keep whole instead of splitting across the batch.", choices: &[], range: (0, 0) },
    Meta {
        key: "runtime.split_activations",
        label: "split activations",
        group: Group::Runtime,
        help: "Run each bf16 matrix multiply on a high and a low half of the activations, which matches an fp32 reference to 1e-3 at the cost of prefill speed. Off runs plain bf16 activations like other engines. Auto follows the model family.",
        choices: &[],
        range: (0, 0),
    },
    Meta {
        key: "runtime.chunked_scan",
        label: "chunked scan",
        group: Group::Runtime,
        help: "Read long prompts through recurrent mixers in tensor core chunks instead of one row at a time. Same results, faster prefill.",
        choices: &[],
        range: (0, 0),
    },
    Meta {
        key: "runtime.swap_rows",
        label: "swapped act quant rows",
        group: Group::Runtime,
        help: "On specs that quantise activations, let 2 to 64 row matrix multiplies (batched decode and speculative verify) use the native fp4 or fp8 kernel with the weights as the wide operand, and quantise activations from 2 rows instead of 9. Off keeps the previous kernels. Unset, it is on for specs without an MTP layer and off for specs with one, so a verify window and a single row quantise activations the same way.",
        choices: &[],
        range: (0, 0),
    },
    Meta {
        key: "runtime.fp4_tma",
        label: "fp4 tma prefill",
        group: Group::Runtime,
        help: "On cards with TMA, run NVFP4 prefill matrix multiplies above 96 rows with one producer warpgroup loading tiles by TMA and two mma warpgroups, persistent over the tiles. Off keeps the cp.async kernels.",
        choices: &[],
        range: (0, 0),
    },
    Meta {
        key: "runtime.wide_heads",
        label: "wide head tiles",
        group: Group::Runtime,
        help: "Give vocabulary wide bf16 matrices (the output head) a wider tile with deeper loads, same results bit for bit. Off keeps the previous tile.",
        choices: &[],
        range: (0, 0),
    },
    Meta {
        key: "runtime.gemm_fp32",
        label: "fp32 accumulate",
        group: Group::Runtime,
        help: "Accumulate matrix multiplies in fp32 on the plain path. Slower, for debugging.",
        choices: &[],
        range: (0, 0),
    },
    Meta {
        key: "runtime.wait",
        label: "gpu wait",
        group: Group::Runtime,
        help: "How the engine thread waits for the GPU. block sleeps until the GPU signals, so the thread uses almost no CPU. spin polls in a tight loop and holds one core at 100 percent.",
        choices: &["spin", "block"],
        range: (0, 0),
    },
    Meta {
        key: "runtime.vision.precision",
        label: "vision precision",
        group: Group::Runtime,
        help: "Arithmetic of the image encoder. fast runs f16 tensor cores; exact splits every value into two halves and matches transformers in f32 at about twice the time.",
        choices: &["fast", "exact"],
        range: (0, 0),
    },
    Meta {
        key: "runtime.vision.cache_mb",
        label: "vision cache",
        group: Group::Runtime,
        help: "Host memory for encoded images, keyed by the image bytes, so a repeated image is not encoded again. 0 turns it off.",
        choices: &[],
        range: (0, 1 << 20),
    },
    Meta { key: "runtime.vision.max_batch", label: "vision batch", group: Group::Runtime, help: "Images encoded together in one pass of the image encoder.", choices: &[], range: (1, 64) },
    Meta {
        key: "runtime.vision.pan_and_scan",
        label: "pan and scan",
        group: Group::Runtime,
        help: "For tiled image models, also read crops of wide or tall images so small details survive the downscale. Costs one more tile of tokens per crop.",
        choices: &[],
        range: (0, 0),
    },
    Meta {
        key: "runtime.kv_dtype",
        label: "kv cache type",
        group: Group::Runtime,
        help: "Precision of the KV cache. fp8 stores one byte per value with a scale per head and token, halving KV memory and attention reads against f16.",
        choices: &["f16", "fp8"],
        range: (0, 0),
    },
    Meta {
        key: "runtime.ssm_dtype",
        label: "delta-net state type",
        group: Group::Runtime,
        help: "Precision of the delta-net recurrent state kept per sequence. bf16 or f16 halve its memory and the bytes each decode step and speculative round reads and writes, at a small drift from the f32 state over long contexts.",
        choices: &["f32", "bf16", "f16"],
        range: (0, 0),
    },
    Meta {
        key: "runtime.rope_extension.type",
        label: "context extension",
        group: Group::Runtime,
        help: "How the context is stretched past what the model was trained on. YaRN changes short context numerics slightly, so leave it off unless you need the length.",
        choices: &["yarn"],
        range: (0, 0),
    },
    Meta {
        key: "runtime.rope_extension.factor",
        label: "extension factor",
        group: Group::Runtime,
        help: "Multiplies the model's own maximum context, so 4 takes 262144 tokens to 1048576. 1 or auto keeps the trained length.",
        choices: &[],
        range: (1, 16),
    },
    Meta {
        key: "runtime.requant.lin_in",
        label: "requant delta-net in",
        group: Group::Runtime,
        help: "Reformat the delta-net input projections at load. Auto keeps the checkpoint format.",
        choices: &["fp8_channel", "nvfp4_g16"],
        range: (0, 0),
    },
    Meta {
        key: "runtime.requant.lin_out",
        label: "requant delta-net out",
        group: Group::Runtime,
        help: "Reformat the delta-net output projections at load. Auto keeps the checkpoint format.",
        choices: &["fp8_channel", "nvfp4_g16"],
        range: (0, 0),
    },
    Meta {
        key: "runtime.requant.qkv",
        label: "requant qkv",
        group: Group::Runtime,
        help: "Reformat the attention q, k and v projections at load. Auto keeps the checkpoint format.",
        choices: &["fp8_channel", "nvfp4_g16"],
        range: (0, 0),
    },
    Meta {
        key: "runtime.requant.o",
        label: "requant attention out",
        group: Group::Runtime,
        help: "Reformat the attention output projections at load. Auto keeps the checkpoint format.",
        choices: &["fp8_channel", "nvfp4_g16"],
        range: (0, 0),
    },
    Meta {
        key: "runtime.requant.mlp_tail",
        label: "requant tail mlps",
        group: Group::Runtime,
        help: "Reformat the MLPs the checkpoint stores as FP8 (the last 8 layers of the 27B) at load. Auto keeps the checkpoint format.",
        choices: &["fp8_channel", "nvfp4_g16"],
        range: (0, 0),
    },
    Meta {
        key: "runtime.requant.lm_head",
        label: "requant lm head",
        group: Group::Runtime,
        help: "Reformat the output head at load. Auto keeps the checkpoint format.",
        choices: QUANTS,
        range: (0, 0),
    },
    Meta {
        key: "runtime.quantize",
        label: "quantize at load",
        group: Group::Runtime,
        help: "Quantise the large linear and expert weights of a bf16 checkpoint while they load, with a small scale search per group. Embeddings, the output head, routers, norms and the first and last two layers stay bf16. Off keeps the checkpoint format; auto picks nvfp4_g16; recipe follows the per layer recipe quantcheck wrote (quantize recipe).",
        choices: &["off", "auto", "nvfp4_g16", "fp8_channel", "recipe"],
        range: (0, 0),
    },
    Meta {
        key: "runtime.quantize_recipe",
        label: "quantize recipe",
        group: Group::Runtime,
        help: "The recipe file `inference-bench quantcheck` wrote (<model>.quantrecipe.toml). Used when quantize is recipe. A recipe for another model, layer count or format version is refused.",
        choices: &[],
        range: (0, 0),
    },
    Meta {
        key: "runtime.keep_warm_s",
        label: "keep warm",
        group: Group::Runtime,
        help: "On Metal, after this many idle seconds commit a tiny GPU copy and re-request residency of every weight and KV buffer, so the clocks and the residency set stay hot for the next request. Default 60 (the first token after 5 and 15 minutes idle came back 70 to 94 percent faster in 3 paired rounds on a 7B Q4_K_M). 0 is off. While idle the GPU wakes up once per period for a tiny copy, so on a laptop on battery it costs a little power: set 0 there.",
        choices: &[],
        range: (0, 86400),
    },
    Meta {
        key: "runtime.nocopy_weights",
        label: "map weights without copying",
        group: Group::Runtime,
        help: "On Metal, wrap the memory mapped checkpoint pages as GPU buffers instead of copying them at load. Off copies every tensor.",
        choices: &[],
        range: (0, 0),
    },
    Meta {
        key: "runtime.pipeline_depth",
        label: "pipelined decode steps",
        group: Group::Runtime,
        help: "On Metal, how many decode steps are committed ahead of the one the host waits for. Each step reads the token the one before it sampled on the device, so the host encodes the next step while the GPU runs. 0 waits after every submit.",
        choices: &[],
        range: (0, 3),
    },
    Meta {
        key: "runtime.metal_icb",
        label: "metal indirect command buffer",
        group: Group::Runtime,
        help: "On Metal, record the decode step once and replay it from an indirect command buffer, with barriers only between dependent dispatches. Off until measured.",
        choices: &[],
        range: (0, 0),
    },
    Meta {
        key: "runtime.quantize_cache",
        label: "keep quantised weights",
        group: Group::Runtime,
        help: "Write the weights quantised at load to a cache beside the model (not beside its files) so the next start reads them instead of converting again. Costs disk, saves load time.",
        choices: &[],
        range: (0, 0),
    },
    Meta { key: "runtime.cache_dir", label: "kernel cache", group: Group::Runtime, help: "Where compiled kernels are kept. Auto uses the user cache folder.", choices: &[], range: (0, 0) },
    Meta {
        key: "runtime.cache_max_bytes",
        label: "kernel cache size",
        group: Group::Runtime,
        help: "Most bytes of compiled kernels to keep. The oldest are deleted after a new one is written. Auto keeps 4 GB.",
        choices: &[],
        range: (1, u64::MAX),
    },
    Meta {
        key: "runtime.compile_jobs",
        label: "compile jobs",
        group: Group::Runtime,
        help: "Threads NVRTC may use to compile one kernel module. Auto is 1, because more than 1 makes register allocation at the 255 limit depend on the other kernels in the module (#1164).",
        choices: &[],
        range: (1, 64),
    },
    Meta { key: "runtime.loader.enabled", label: "fast loader", group: Group::Loader, help: "Read weights with parallel readers straight to the card.", choices: &[], range: (0, 0) },
    Meta { key: "runtime.loader.direct", label: "direct reads", group: Group::Loader, help: "Bypass the page cache with O_DIRECT reads.", choices: &[], range: (0, 0) },
    Meta { key: "runtime.loader.chunk_mb", label: "chunk size", group: Group::Loader, help: "Megabytes per read.", choices: &[], range: (1, 1024) },
    Meta { key: "runtime.loader.readers", label: "readers", group: Group::Loader, help: "Parallel read threads.", choices: &[], range: (1, 64) },
    Meta { key: "runtime.loader.ahead", label: "read ahead", group: Group::Loader, help: "Chunks queued ahead of the copy.", choices: &[], range: (1, 64) },
    Meta { key: "runtime.loader.workers", label: "workers", group: Group::Loader, help: "Threads that convert and upload tensors.", choices: &[], range: (1, 64) },
    Meta { key: "runtime.loader.lanes", label: "lanes", group: Group::Loader, help: "Parallel upload streams.", choices: &[], range: (1, 16) },
    Meta { key: "runtime.loader.skip_cached", label: "skip cached files", group: Group::Loader, help: "Read files already in the page cache the plain way.", choices: &[], range: (0, 0) },
    Meta { key: "runtime.loader.pinned", label: "pinned buffers", group: Group::Loader, help: "Use pinned host memory for staging.", choices: &[], range: (0, 0) },
    Meta {
        key: "runtime.offload.vram_budget",
        label: "gpu offload",
        group: Group::Offload,
        help: "How much of the weights stay on the GPU, in bytes. Layers beyond it stay in pinned host memory and stream in while earlier layers compute. 0 keeps every weight on the GPU.",
        choices: &[],
        range: (0, u64::MAX),
    },
    Meta {
        key: "runtime.offload.host_budget",
        label: "host memory cap",
        group: Group::Offload,
        help: "Bytes of pinned host memory for streamed layers. 0 means no cap.",
        choices: &[],
        range: (0, u64::MAX),
    },
    Meta {
        key: "runtime.offload.nvme_path",
        label: "disk spill folder",
        group: Group::Offload,
        help: "Folder on a fast drive for what fits neither tier. Empty uses the specrt cache folder.",
        choices: &[],
        range: (0, 0),
    },
    Meta { key: "runtime.offload.prefetch_depth", label: "prefetch depth", group: Group::Offload, help: "Layers copied ahead of the one computing.", choices: &[], range: (1, 8) },
    Meta {
        key: "runtime.offload.expert_slots",
        label: "expert slots",
        group: Group::Offload,
        help: "Experts kept on the card for a mixture of experts model, shared by every layer. Missing experts copy in after the router picks them. 0 sizes the cache from the gpu offload setting.",
        choices: &[],
        range: (0, 1 << 20),
    },
    Meta {
        key: "runtime.offload.expert_slots_per_part",
        label: "expert slots per card",
        group: Group::Offload,
        help: "Expert slots of each card when a model is split over several, in card order, such as [5700, 4600]. A card without an entry uses expert slots.",
        choices: &[],
        range: (0, 0),
    },
    Meta {
        key: "runtime.offload.pointer_table",
        label: "expert pointer table",
        group: Group::Offload,
        help: "Decode a layer whose experts are all on the card from a device table of expert addresses, with no wait on the host. Layers with a missing expert use the staged copy path.",
        choices: &[],
        range: (0, 0),
    },
    Meta {
        key: "runtime.offload.async_gather",
        label: "device side expert gather",
        group: Group::Offload,
        help: "Decode a cached expert layer without the host waiting for the router: a kernel writes the router's picks to pinned host memory and checks them against the layer's slot table. When every pick is on the card it goes straight on. Otherwise it waits while a host thread copies the missing experts in and updates the table. Not used with the pointer table or the score policy.",
        choices: &[],
        range: (0, 0),
    },
    Meta {
        key: "runtime.offload.hotlist",
        label: "expert hotlist",
        group: Group::Offload,
        help: "File of expert use counts from a calibration run. The most used experts are loaded first and guide prefetch before the router has history. Unset uses the list shipped for the model, if there is one; an empty value starts with an empty cache.",
        choices: &[],
        range: (0, 0),
    },
    Meta {
        key: "runtime.offload.routing_trace",
        label: "routing trace",
        group: Group::Offload,
        help: "File that receives one line per layer and step with the expert ids the router picked, for replaying cache policies offline. Off when unset, with no cost.",
        choices: &[],
        range: (0, 0),
    },
    Meta {
        key: "runtime.offload.policy",
        label: "eviction policy",
        group: Group::Offload,
        help: "Which resident page leaves first when a tier is full. Score keeps a decaying use score per expert and refills the expert cache between decode steps, off the token's path.",
        choices: &["lru", "frequency", "score"],
        range: (0, 0),
    },
    Meta {
        key: "runtime.offload.promote_margin",
        label: "promotion margin",
        group: Group::Offload,
        help: "With the score policy, a resident expert is replaced only when the newcomer's score is this many times higher, so the cache does not thrash.",
        choices: &[],
        range: (1, 16),
    },
    Meta {
        key: "runtime.offload.score_half_life",
        label: "score half life",
        group: Group::Offload,
        help: "Forward passes after which an expert's use score has halved, for the score policy. One decode step is one pass.",
        choices: &[],
        range: (1, 1 << 20),
    },
    Meta {
        key: "runtime.offload.row_cache_mb",
        label: "host row cache",
        group: Group::Offload,
        help: "Megabytes per host table (such as an embedding table kept in a file) for rows already read, so repeated token ids skip the disk. 0 turns the cache off.",
        choices: &[],
        range: (0, 1 << 20),
    },
    Meta {
        key: "runtime.offload.table_dir",
        label: "host table copies",
        group: Group::Offload,
        help: "Folder with raw copies of host tables (such as an embedding table), one file per tensor named like the tensor without its root, for example layers.1.engram.table.weight. Every host table is then read from its file here instead of from the checkpoint shard (a missing or wrong sized file fails the load), so the table can sit on a fast drive while the checkpoint stays on a slow one.",
        choices: &[],
        range: (0, 0),
    },
    Meta {
        key: "runtime.offload.hot_fraction",
        label: "pinned hot share",
        group: Group::Offload,
        help: "Share of the expert slots, 0 to 1, filled from the hotlist and never evicted by the cache policy. 0 keeps every slot under the policy.",
        choices: &[],
        range: (0, 1),
    },
    Meta {
        key: "runtime.offload.promote_per_step",
        label: "promotions per step",
        group: Group::Offload,
        help: "Most experts the score policy copies in between two decode steps.",
        choices: &[],
        range: (0, 1 << 20),
    },
    Meta { key: "runtime.loader.host_budget_mb", label: "host budget", group: Group::Loader, help: "Megabytes of host memory the loader may use for staging.", choices: &[], range: (64, 1 << 20) },
];

#[derive(Serialize)]
struct ServeKnobs {
    max_model_len: Option<usize>,
    max_num_seqs: usize,
    kv_cache_bytes: Option<u64>,
    max_batched_tokens: usize,
    itl_target_ms: u64,
    step_cost: f64,
    whole_prompt_tokens: usize,
    min_prefill_tokens: usize,
    swap_space_gb: f64,
    admit_lookahead: usize,
    prefill_burst_tokens: usize,
    max_long_in_flight: usize,
    max_overtakes: usize,
    stall_budget_ms: u64,
    min_stall_chunk_tokens: usize,
    prefill_calls_per_step: usize,
    tp: usize,
}

fn knobs(o: &ServeOptions) -> ServeKnobs {
    let ServeOptions {
        max_model_len,
        max_num_seqs,
        kv_cache_bytes,
        kv_cache_tokens: _,
        max_batched_tokens,
        itl_target,
        step_cost,
        whole_prompt_tokens,
        min_prefill_tokens,
        swap_space_gb,
        admit_lookahead,
        prefill_burst_tokens,
        max_long_in_flight,
        max_overtakes,
        stall_budget,
        min_stall_chunk_tokens,
        prefill_calls_per_step,
        runtime: _,
        speculative: _,
        placement: _,
        progress: _,
        watchdog: _,
        sessions: _,
        tp,
        grammar_cache: _,
        solved: _,
        decode_cpu: _,
    } = o;
    ServeKnobs {
        max_model_len: *max_model_len,
        max_num_seqs: *max_num_seqs,
        kv_cache_bytes: *kv_cache_bytes,
        max_batched_tokens: *max_batched_tokens,
        itl_target_ms: itl_target.as_millis() as u64,
        step_cost: *step_cost,
        whole_prompt_tokens: *whole_prompt_tokens,
        min_prefill_tokens: *min_prefill_tokens,
        swap_space_gb: *swap_space_gb,
        admit_lookahead: *admit_lookahead,
        prefill_burst_tokens: *prefill_burst_tokens,
        max_long_in_flight: *max_long_in_flight,
        max_overtakes: *max_overtakes,
        stall_budget_ms: stall_budget.as_millis() as u64,
        min_stall_chunk_tokens: *min_stall_chunk_tokens,
        prefill_calls_per_step: *prefill_calls_per_step,
        tp: *tp,
    }
}

fn populated_knobs() -> ServeKnobs {
    ServeKnobs {
        max_model_len: Some(1),
        max_num_seqs: 1,
        kv_cache_bytes: Some(1),
        max_batched_tokens: 1,
        itl_target_ms: 1,
        step_cost: 1.0,
        whole_prompt_tokens: 1,
        min_prefill_tokens: 1,
        swap_space_gb: 1.0,
        admit_lookahead: 1,
        prefill_burst_tokens: 1,
        max_long_in_flight: 1,
        max_overtakes: 1,
        stall_budget_ms: 1,
        min_stall_chunk_tokens: 1,
        prefill_calls_per_step: 1,
        tp: 1,
    }
}

fn populated_runtime() -> RuntimeOptions {
    RuntimeOptions {
        backend: BackendChoice::Cuda,
        graphs: true,
        pdl: true,
        fuse: true,
        delta_joins: true,
        fuse_speculate: false,
        store_epilogue: true,
        pdl_hoist: true,
        tile: TileChoice::Big,
        gemm_select: crate::spec::GemmSelect::Fixed,
        big_tile: Some([1, 1, 1, 1]),
        fp4_tile: Some([1, 1, 1, 1]),
        fp8_tile: Some([1, 1, 1, 1]),
        fp4_stages: Some(1),
        prefill_chunk: Some(1),
        unsplit: vec!["x".into()],
        split_activations: Some(false),
        gemm_fp32: true,
        wait: crate::spec::WaitMode::Spin,
        chunked_scan: false,
        swap_rows: Some(false),
        fp4_tma: false,
        wide_heads: false,
        kv_dtype: KvDtype::Fp8,
        ssm_dtype: crate::spec::SsmDtype::Bf16,
        kv_f16_layers: Some(1),
        rope_extension: Some(RopeExtension { kind: crate::spec::RopeExtensionKind::Yarn, factor: 4 }),
        cache_dir: Some("x".into()),
        cache_max_bytes: Some(1),
        compile_jobs: Some(1),
        prefix_cache: PrefixCacheOptions { enabled: true, snapshot_interval: 16, max_snapshots: 1, max_blocks: 1, async_snapshots: true },
        loader: LoaderOptions { enabled: true, direct: true, chunk_mb: 1, readers: 1, ahead: 1, workers: 1, lanes: 1, skip_cached: true, pinned: true, host_budget_mb: 64 },
        offload: crate::offload::OffloadSettings {
            vram_budget: 1,
            host_budget: 1,
            nvme_path: Some("x".into()),
            prefetch_depth: 2,
            policy: crate::offload::Policy::Frequency,
            expert_slots: 3,
            expert_slots_per_part: vec![3, 4],
            pointer_table: true,
            async_gather: false,
            hotlist: Some("x".into()),
            routing_trace: Some("x".into()),
            promote_margin: 1.5,
            score_half_life: 8,
            promote_per_step: 4,
            hot_fraction: 0.5,
            row_cache_mb: 3,
            table_dir: Some("x".into()),
        },
        vision: crate::spec::VisionOptions { precision: crate::vision_encoder::VisionPrecision::Exact, cache_mb: 1, max_batch: 1, pan_and_scan: false },
        requant: crate::spec::Requant { lin_in: Some(Quant::Bf16), lin_out: Some(Quant::Bf16), qkv: Some(Quant::Bf16), o: Some(Quant::Bf16), mlp_tail: Some(Quant::Bf16), lm_head: Some(Quant::Bf16) },
        quantize: crate::spec::QuantizeChoice::Auto,
        quantize_recipe: Some("x".into()),
        quantize_cache: true,
        keep_warm_s: 1,
        nocopy_weights: false,
        pipeline_depth: 2,
        metal_icb: true,
    }
}

fn populated_speculative() -> SpeculativeOptions {
    SpeculativeOptions { enabled: Some(true), draft_tokens: Some(crate::serve::DraftTokens::Fixed(1)), max_batch: Some(1), head_quant: Some(Quant::Bf16) }
}

fn flatten(prefix: &str, v: &Value, out: &mut BTreeMap<String, Value>) {
    match v {
        Value::Object(m) => {
            for (k, v) in m {
                flatten(&format!("{prefix}.{k}"), v, out);
            }
        }
        other => {
            out.insert(prefix.to_string(), other.clone());
        }
    }
}

fn flat(prefix: &str, v: impl Serialize) -> BTreeMap<String, Value> {
    let mut out = BTreeMap::new();
    flatten(prefix, &serde_json::to_value(v).expect("options serialise"), &mut out);
    out
}

fn defaults() -> BTreeMap<String, Value> {
    let mut d = flat("serve", knobs(&ServeOptions::default()));
    d.extend(flat("speculative", SpeculativeOptions::default()));
    d.extend(flat("runtime", RuntimeOptions::default()));
    d.extend(flat("runtime.prefix_cache", PrefixCacheOptions::default()));
    d.extend(flat("runtime.loader", LoaderOptions::default()));
    d.extend(flat("runtime.offload", crate::offload::OffloadSettings::default()));
    d.insert("speculative.enabled".into(), json!(true));
    d.insert("runtime.pdl".into(), json!(false));
    d
}

fn populated() -> BTreeMap<String, Value> {
    let mut d = flat("serve", populated_knobs());
    d.extend(flat("speculative", populated_speculative()));
    d.extend(flat("runtime", populated_runtime()));
    d
}

pub fn default_of(key: &str) -> Option<Value> {
    schema().into_iter().find(|f| f.key == key).map(|f| f.default)
}

pub fn declared_keys() -> Vec<String> {
    populated().into_keys().collect()
}

pub fn schema() -> Vec<Field> {
    let defaults = defaults();
    let sample = populated();
    let mut fields = Vec::new();
    for (key, shown) in &sample {
        let default = defaults.get(key).cloned().unwrap_or_else(|| if key.ends_with(".unsplit") { json!([]) } else { Value::Null });
        let meta = META.iter().find(|m| m.key == key);
        let kind = match (meta, shown) {
            (Some(m), _) if !m.choices.is_empty() => Kind::Choice(m.choices),
            (_, Value::Bool(_)) => Kind::Bool,
            (Some(m), Value::Number(_)) => Kind::Int { min: m.range.0, max: m.range.1 },
            (None, Value::Number(_)) => Kind::Int { min: 0, max: u64::MAX },
            (_, Value::Array(a)) if a.iter().all(Value::is_number) => Kind::Json,
            (_, Value::Array(_)) => Kind::Json,
            _ => Kind::Text,
        };
        fields.push(Field {
            key: key.clone(),
            label: meta.map_or("", |m| m.label),
            help: meta.map_or("", |m| m.help),
            group: meta.map_or(Group::Runtime, |m| m.group),
            kind,
            optional: default.is_null(),
            default,
            common: COMMON.contains(&key.as_str()),
            order: COMMON.iter().position(|c| *c == key).unwrap_or(usize::MAX),
        });
    }
    fields.sort_by_key(|f| (Group::ALL.iter().position(|g| *g == f.group), META.iter().position(|m| m.key == f.key)));
    fields
}

pub fn undocumented() -> Vec<String> {
    let keys = declared_keys();
    let mut out: Vec<String> = keys.iter().filter(|k| !META.iter().any(|m| m.key == k.as_str())).cloned().collect();
    out.extend(META.iter().filter(|m| !keys.iter().any(|k| k == m.key)).map(|m| format!("{} (no such option)", m.key)));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_declared_option_has_a_label_a_help_line_and_a_group() {
        assert_eq!(undocumented(), Vec::<String>::new());
        for f in schema() {
            assert!(!f.label.is_empty() && !f.help.is_empty(), "{}", f.key);
        }
    }

    #[test]
    fn schema_defaults_equal_the_engine_defaults() {
        let d = ServeOptions::default();
        let v = EngineChoice::default();
        assert_eq!(default_of("serve.max_batched_tokens"), Some(json!(d.max_batched_tokens)));
        assert_eq!(default_of("serve.itl_target_ms"), Some(json!(d.itl_target.as_millis() as u64)));
        assert_eq!(default_of("serve.whole_prompt_tokens"), Some(json!(d.whole_prompt_tokens)));
        assert_eq!(default_of("serve.min_prefill_tokens"), Some(json!(d.min_prefill_tokens)));
        assert_eq!(default_of("serve.swap_space_gb"), Some(json!(d.swap_space_gb)));
        assert_eq!(default_of("serve.admit_lookahead"), Some(json!(d.admit_lookahead)));
        assert_eq!(default_of("serve.prefill_burst_tokens"), Some(json!(16384)));
        assert_eq!(default_of("serve.max_long_in_flight"), Some(json!(4)));
        let burst = EngineChoice { overrides: [("serve.prefill_burst_tokens".to_string(), json!(16384)), ("serve.max_long_in_flight".to_string(), json!(4))].into(), ..Default::default() };
        let o = burst.apply(ServeOptions::default()).unwrap();
        assert_eq!((o.prefill_burst_tokens, o.max_long_in_flight), (16384, 4));
        assert_eq!(default_of("serve.max_overtakes"), Some(json!(32)));
        let strict = EngineChoice { overrides: [("serve.max_overtakes".to_string(), json!(0))].into(), ..Default::default() };
        assert_eq!(strict.apply(ServeOptions::default()).unwrap().max_overtakes, 0);
        assert_eq!(default_of("serve.max_num_seqs"), Some(json!(d.max_num_seqs)));
        assert_eq!(default_of("serve.tp"), Some(json!(1)));
        let two = EngineChoice { overrides: [("serve.tp".to_string(), json!(2))].into(), ..Default::default() };
        assert_eq!(two.apply(ServeOptions::default()).unwrap().tp, 2);
        let rt = RuntimeOptions::default();
        assert_eq!(default_of("runtime.graphs"), Some(json!(rt.graphs)));
        assert_eq!(default_of("runtime.pdl"), Some(json!(rt.pdl)));
        assert_eq!(default_of("runtime.loader.chunk_mb"), Some(json!(rt.loader.chunk_mb)));
        assert_eq!(default_of("runtime.prefix_cache.snapshot_interval"), Some(json!(rt.prefix_cache.snapshot_interval)));
        assert_eq!(default_of("runtime.big_tile"), Some(Value::Null));
        assert_eq!(default_of("speculative.draft_tokens"), Some(Value::Null));
        assert!(v.is_default("runtime.fuse"));
    }

    #[test]
    fn max_performance_turns_everything_on() {
        let o = EngineChoice::default().apply(ServeOptions::default()).unwrap();
        let rt = o.runtime.unwrap();
        assert!(rt.graphs && rt.fuse && rt.loader.enabled && rt.prefix_cache.enabled);
        assert_eq!(o.speculative, SpeculativeOptions::default());
    }

    #[test]
    fn low_memory_halves_the_kv_cache_shrinks_batches_and_drops_the_draft_head_and_snapshots() {
        let mut c = EngineChoice::default();
        c.select(Profile::LowMemory);
        assert!(!c.is_custom());
        let o = c.apply(ServeOptions::default()).unwrap();
        let rt = o.runtime.unwrap();
        assert_eq!(o.speculative.enabled, Some(false));
        assert!(!rt.prefix_cache.enabled);
        assert_eq!(rt.prefix_cache.max_snapshots, 0);
        assert_eq!(rt.loader.host_budget_mb, 512);
        assert_eq!(rt.kv_dtype, KvDtype::Fp8);
        assert_eq!(rt.prefill_chunk, Some(512));
        assert_eq!((rt.vision.cache_mb, rt.vision.max_batch), (64, 1));
        assert_eq!(o.max_batched_tokens, 2048);
        assert_eq!(c.value("serve.max_num_seqs"), json!(2));
        assert!(rt.graphs && rt.fuse);
        let max = EngineChoice::default();
        let changed = schema().iter().filter(|f| max.value(&f.key) != c.value(&f.key)).count();
        assert!(changed >= 9, "low memory changes only {changed} options");
        assert!(rt.graphs && rt.fuse);
    }

    #[test]
    fn low_memory_requantises_the_tail_mlps_and_checkpoint_exact_is_one_override_away() {
        let mut c = EngineChoice::default();
        c.select(Profile::LowMemory);
        let rt = c.apply(ServeOptions::default()).unwrap().runtime.unwrap();
        assert_eq!(rt.requant.mlp_tail, Some(Quant::Nvfp4G16));
        assert_eq!(rt.requant.lin_in, None);
        assert!(c.is_default("runtime.requant.mlp_tail"));
        c.set("runtime.requant.mlp_tail", Value::Null);
        assert!(c.is_custom());
        let exact = c.apply(ServeOptions::default()).unwrap().runtime.unwrap();
        assert_eq!(exact.requant, crate::spec::Requant::default());
        let max = EngineChoice::default().apply(ServeOptions::default()).unwrap().runtime.unwrap();
        assert_eq!(max.requant, crate::spec::Requant::default());
    }

    #[test]
    fn quantize_is_one_runtime_option_that_is_off_unless_chosen() {
        let field = schema().into_iter().find(|f| f.key == "runtime.quantize").expect("runtime.quantize is listed");
        assert_eq!(field.group, Group::Runtime);
        assert_eq!(field.kind, Kind::Choice(&["off", "auto", "nvfp4_g16", "fp8_channel", "recipe"]));
        for key in ["runtime.quantize_recipe", "runtime.quantize_cache"] {
            let f = schema().into_iter().find(|f| f.key == key).unwrap_or_else(|| panic!("{key} is listed"));
            assert_eq!(f.group, Group::Runtime);
        }
        let mut r = EngineChoice::default();
        r.set("runtime.quantize", json!("recipe"));
        r.set("runtime.quantize_recipe", json!("/m/model.quantrecipe.toml"));
        r.set("runtime.quantize_cache", json!(true));
        let rt = r.apply(ServeOptions::default()).unwrap().runtime.unwrap();
        assert_eq!((rt.quantize, rt.quantize_recipe.as_deref(), rt.quantize_cache), (crate::spec::QuantizeChoice::Recipe, Some(std::path::Path::new("/m/model.quantrecipe.toml")), true));
        let plain = EngineChoice::default().apply(ServeOptions::default()).unwrap().runtime.unwrap();
        assert!(!plain.quantize_cache && plain.quantize_recipe.is_none());
        assert_eq!(plain.quantize, crate::spec::QuantizeChoice::Off);
        let mut c = EngineChoice::default();
        c.set("runtime.quantize", json!("fp8_channel"));
        let rt = c.apply(ServeOptions::default()).unwrap().runtime.unwrap();
        assert_eq!(rt.quantize, crate::spec::QuantizeChoice::Fp8Channel);
        assert_eq!(rt.quantize.format(), Some(Quant::Fp8Channel));
        assert_eq!(crate::spec::QuantizeChoice::Auto.format(), Some(Quant::Nvfp4G16));
    }

    #[test]
    fn requant_options_are_listed_in_the_runtime_group_with_the_active_value() {
        let fields: Vec<Field> = schema().into_iter().filter(|f| f.key.starts_with("runtime.requant.")).collect();
        assert_eq!(fields.len(), 6);
        assert!(fields.iter().all(|f| f.group == Group::Runtime && !f.label.is_empty() && !f.help.is_empty()));
        let mut c = EngineChoice::default();
        assert_eq!(c.value("runtime.requant.mlp_tail"), Value::Null);
        c.select(Profile::LowMemory);
        assert_eq!(c.value("runtime.requant.mlp_tail"), json!("nvfp4_g16"));
    }

    #[test]
    fn a_changed_field_makes_the_choice_custom_and_reset_restores_the_default() {
        let mut c = EngineChoice::default();
        c.set("runtime.graphs", json!(false));
        assert!(c.is_custom() && !c.is_default("runtime.graphs"));
        c.reset("runtime.graphs");
        assert!(!c.is_custom() && c.is_default("runtime.graphs"));
        c.set("speculative.draft_tokens", json!(3));
        let o = c.apply(ServeOptions::default()).unwrap();
        assert_eq!(o.speculative.draft_tokens, Some(crate::serve::DraftTokens::Fixed(3)));
    }

    #[test]
    fn overrides_reach_the_runtime_options() {
        let mut c = EngineChoice::default();
        c.set("runtime.loader.readers", json!(3));
        c.set("runtime.prefill_chunk", json!(512));
        c.set("runtime.tile", json!("big"));
        c.set("runtime.big_tile", json!([64, 64, 32, 4]));
        c.set("serve.max_batched_tokens", json!(2048));
        c.set("speculative.head_quant", json!("bf16"));
        let o = c.apply(ServeOptions::default()).unwrap();
        let rt = o.runtime.unwrap();
        assert_eq!((rt.loader.readers, rt.prefill_chunk, rt.tile, rt.big_tile), (3, Some(512), TileChoice::Big, Some([64, 64, 32, 4])));
        assert_eq!(o.max_batched_tokens, 2048);
        assert_eq!(o.speculative.head_quant, Some(Quant::Bf16));
    }

    #[test]
    fn an_invalid_value_is_refused_naming_the_option() {
        for (key, value, named) in [
            ("speculative.draft_tokens", json!(0), "draft_tokens"),
            ("speculative.max_batch", json!(99), "max_batch"),
            ("runtime.prefix_cache.snapshot_interval", json!(100), "snapshot_interval"),
            ("runtime.loader.readers", json!(0), "readers"),
            ("serve.max_batched_tokens", json!(1), "max_batched_tokens"),
        ] {
            let mut c = EngineChoice::default();
            c.set(key, value);
            let e = c.apply(ServeOptions { max_num_seqs: 8, ..ServeOptions::default() }).unwrap_err();
            assert!(format!("{e:#}").contains(named), "{key}: {e:#}");
        }
    }

    #[test]
    fn the_common_options_come_first_in_the_stated_order_and_every_other_option_is_in_a_section() {
        let l = layout(true);
        let keys: Vec<&str> = l.common.iter().map(|f| f.key.as_str()).collect();
        assert_eq!(keys, COMMON);
        let total = l.common.len() + l.sections.iter().map(|(_, f)| f.len()).sum::<usize>();
        assert_eq!(total, schema().len());
        let mut seen: Vec<String> = l.common.iter().map(|f| f.key.clone()).collect();
        seen.extend(l.sections.iter().flat_map(|(_, f)| f.iter().map(|f| f.key.clone())));
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), schema().len());
        let names: Vec<&str> = l.sections.iter().map(|(n, _)| *n).collect();
        assert_eq!(names, SECTION_ORDER);
    }

    #[test]
    fn without_mtp_the_speculative_options_move_into_their_own_section_and_nothing_is_lost() {
        let l = layout(false);
        assert!(l.common.iter().all(|f| f.group != Group::Mtp));
        let total = l.common.len() + l.sections.iter().map(|(_, f)| f.len()).sum::<usize>();
        assert_eq!(total, schema().len());
        let spec = l.sections.iter().find(|(n, _)| *n == "Speculative decoding").unwrap();
        assert!(spec.1.iter().any(|f| f.key == "speculative.enabled"));
    }

    #[test]
    fn search_matches_label_key_and_section_and_loses_nothing() {
        let all = schema();
        let by_label = matching(&all, "KV cache");
        assert!(by_label.iter().any(|f| f.key == "runtime.kv_dtype"));
        let by_key = matching(&all, "loader.readers");
        assert_eq!(by_key.len(), 1);
        let by_section = matching(&all, "prefix cache");
        assert!(by_section.iter().filter(|f| f.group == Group::PrefixCache).count() >= 5);
        assert_eq!(matching(&all, "  ").len(), all.len());
        assert!(matching(&all, "zzzz nothing").is_empty());
        for f in &all {
            assert!(matching(&all, f.label).iter().any(|m| m.key == f.key), "{}", f.key);
        }
    }

    #[test]
    fn a_bad_value_is_refused() {
        let mut c = EngineChoice::default();
        c.set("runtime.tile", json!("huge"));
        assert!(c.apply(ServeOptions::default()).is_err());
    }
}
