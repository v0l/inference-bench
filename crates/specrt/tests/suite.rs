#[path = "common/basalt_packs.rs"]
mod basalt_packs;
#[path = "common/conv_cases.rs"]
mod conv_cases;
#[path = "common/drafter_tensors.rs"]
mod drafter_tensors;
#[path = "common/every_spec.rs"]
mod every_spec;
#[path = "common/max_abs.rs"]
mod max_abs;
#[path = "common/reference.rs"]
mod reference;
#[path = "common/rounding.rs"]
mod rounding;
#[path = "common/sized_pack.rs"]
mod sized_pack;
#[path = "common/specs.rs"]
mod specs;
#[path = "common/support.rs"]
mod support;

mod cpu;
mod glm5_host;

mod affine_gemv;
mod basalt_gpu;
mod csf;
mod deepseek_v3;
mod delta_join;
mod described;
mod discovery;
mod envelope;
mod exl3_model;
mod families;
mod flow_forms;
mod fp4_tma;
mod fp8_pb_wo;
mod gemma3;
mod gemma3_tiny_vision;
mod gemma3n;
mod gemma4;
mod gguf;
mod gguf_moe;
mod gguf_qwen35;
mod glm5_mixed;
mod glm5_next;
mod gpu_wait;
mod hy4_flash;
mod index_topk;
mod jit;
mod kernel_static;
mod kernel_vs;
mod kimi_k3;
mod kimi_linear;
mod kv_dtype;
mod lastkv;
mod linear;
mod llama4;
mod llama4_vision;
mod mamba;
mod metal_gemm;
mod metal_runtime;
mod modelopt;
mod moe_mma_bf16;
mod moe_mma_fp8;
mod msl;
mod mtp;
mod mxfp8;
mod nemotron_h;
mod popular_models;
mod prebuild;
mod prefix;
mod qsa_indexer;
mod quant_map;
mod quantize_cache;
mod qwen4;
mod qwen4_exp;
mod qwen4_exp_checkpoint;
mod qwen4_exp_mtp;
mod qwen4_exp_ple;
mod rdma;
mod requant;
mod serving;
mod sliding;
mod spec_mix;
mod speech;
mod stage;
mod tiny27b;
mod tiny_qwen3_vl;
mod tp;
mod v41_context;
mod v41_int4;
mod v41_model;
mod v41_ue8m0;
mod v4_attention;
mod v4_model;
mod variants;
mod vectorise;
mod vision_multi_gpu;
mod w4a16_nvfp4;
mod wgsl;
mod yarn;
