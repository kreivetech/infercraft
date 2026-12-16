# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.2] - 2026-12-16

### Added

- Direct quantized `wgpu` compute shader (`MATMUL_QUANT_WGSL`) supporting `Q4_0`, `Q8_0`, and `Q4_K` with persistent per-layer GPU weight buffers (`upload_quantized_weights` / `matmul_quant_cached`), eliminating CPU `f32` dequantization.
- Shared-input batched `wgpu` execution (`matmul_quant_batch` and `LinearProj::forward_batch`) for `QkvProj::Separate` (`q`/`k`/`v`) and `FfnProj::Separate` (`gate`/`up`) in a single command submission and CPU-GPU sync.

### Changed

- `StreamingLlamaWeights` now persists loaded transformer blocks in `layer_cache` across prefill chunks and decode steps, evicting only finished/inactive layers when available RAM drops below 256 MB, and releasing all cached layers automatically when generation ends.
- Adaptive token-aware prefill `chunk_size` for `wgpu` / integrated GPUs (`n <= 512` in a single pass, scaling up to `1024` for larger prompts).
- Reusable `ScratchBuffers` in `WgpuContext` to avoid per-projection Vulkan buffer allocation and teardown overhead.

### Fixed

- Continuously refreshed `LAST_ACTIVITY` during active prefill chunks and decode steps so the idle auto-unload watchdog does not trigger mid-inference.

## [0.3.1] - 2026-12-15

### Added

- Pure-Rust `wgpu` compute backend (`features = ["wgpu"]` / `features = ["igpu"]`) in `src/wgpu_backend.rs` with a WGSL `matmul_nt` shader, allowing Intel, AMD, and other Vulkan/DX12/Metal iGPUs to execute dequantized linear projections (`LinearProj::Wgpu`) instead of falling back solely to CPU.

## [0.3.0] - 2026-12-15

### Changed

- `InferConfig::max_tokens` and `InferConfig::max_context` are now `Option<usize>` (both `None` by default): when `None`, `infercraft` automatically uses the loaded GGUF model's native `context_length` and allows generation up to the full remaining context window.
- Replaced the hardcoded `4096` RoPE sequence cap in `streaming_llama` with dynamic on-demand RoPE table expansion up to each model's GGUF `context_length`.

### Added

- `InferCraft::context_length(&self)` and `ModelBackend::context_length(&self)` to inspect the active model's native context window.

## [0.2.1] - 2026-12-15

### Fixed

- Fixed Gemma / Gemma 2 / Gemma 3 corrupted output in `StreamingLlamaWeights` by disabling the duplicate `+1.0` offset on GGUF `RmsNorm` weights (GGUF converters already bake `+1.0` into Gemma norm tensors).
- Updated Gemma 3 local RoPE frequency metadata lookup to check `rope.local_freq_base` before falling back to `rope.freq_base_local`.

## [0.2.0] - 2026-12-14

### Added

- `ChatTemplate::Glm4` (`[gMASK]<sop>`) and `StreamingArch::Glm4` supporting Z.ai / Zhipu AI `GLM-4` and `GLM-Z1` models, with `<|observation|>` and `<|endoftext|>` stop token handling.
- Mixture-of-Experts (`MoE`) FFN layer streaming (`FfnProj::Moe`) supporting `ffn_gate_inp`, stacked `ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps`, and optional shared experts (`qwen2moe`, `qwen3moe`, `glm4moe`, Mixtral).
- `StreamingArch::Deepseek2` with Multi-head Latent Attention (`QkvProj::Mla`) for native `DeepSeek-V2`, `DeepSeek-V3`, and `DeepSeek-R1` GGUF models.
- Optional `history: Option<&[ChatTurn]>` parameter directly on `InferCraft::generate` and `InferCraft::generate_streaming`, with automatic role normalization (`human`/`model`/`bot`/`system`) and `Serialize`/`Deserialize` + `From` tuple conversions on `ChatTurn`.

### Removed

- Removed redundant `run_inference`, `run_inference_streaming`, `run_inference_with_config`, and `run_inference_streaming_with_config` free functions in favor of `InferCraft::generate` and `InferCraft::generate_streaming`.

## [0.1.3] - 2026-12-14

### Added

- `strip_thinking: bool` option in `InferConfig` (defaults to `false`) backed by `chat_template::ThinkFilter` for real-time `<think>...</think>` suppression during streaming and final output cleanup.
- `StreamingArch::Qwen3` support with NeoX RoPE and per-head `attn_q_norm` / `attn_k_norm`.
- `chat_template::detect_template_from_gguf` using GGUF `tokenizer.chat_template` and `general.architecture` metadata before filename prefix fallback.
- Partial rotary embedding support (`rope_dim < head_dim`) in `streaming_llama`.
- DeepSeek R1 `<｜end▁of▁sentence｜>` and Gemma `<end_of_turn>` stop/EOS token handling in `engine` and `loader`.

### Fixed

- Fixed Gemma 1/2/3 inference hallucinations by implementing zero-centered `(1.0 + weight)` RMSNorm, `attn_q_norm` / `attn_k_norm`, `query_pre_attn_scalar`, `attn_logit_softcapping` / `final_logit_softcapping`, Gemma 3 local/global RoPE frequency switching, and `<bos>` prefixing in `ChatTemplate::Gemma3`.

## [0.1.2] - 2026-12-14

### Added

- `InferCraft` high-level facade (`InferCraft::load`, `load_with_threads`, `generate`, `generate_streaming`, `model_name`, `close`) accepting a direct `.gguf` path, raw `prompt`, optional `system_prompt`, and `&InferConfig`.
- `InferConfig` struct with `Debug`, `Clone`, and `Default` implementations (keeping `GenerateParams` as a backward-compatible type alias).
- `run_inference_with_config` and `run_inference_streaming_with_config` free functions.
- `chat_template::ensure_template_with_system` helper for system-aware idempotent template injection.
- `StreamingArch` multi-architecture layer streaming supporting Llama, Qwen2, DeepSeek distillations, Phi-3/4, and Gemma 2/3.
- Automatic `ModelBackend::clear_cache()` cleanup after every `generate` and `generate_streaming` call via RAII guard.
- Rustdoc documentation across `hardware`, `loader`, `streaming_llama`, and `types` modules for `docs.rs`.

### Changed

- Unified all GGUF architectures under zero-copy mmap layer-by-layer streaming by default and removed the `UNEVEN_STREAMING_LAYERS` override.
- `loader::try_load_on_device` now falls back to `tokenizer.json` in the model directory when `<model_name>-tokenizer.json` is not present, and reports a library-agnostic error message.

## [0.1.1] - 2026-12-14

### Added

- Automatic chat template detection and injection in `run_inference` and `run_inference_streaming` for raw prompts via `chat_template::ensure_template` and `chat_template::has_template_tags`.
- Rustdoc documentation across public inference and chat template APIs for `docs.rs`.
- Unit tests covering empty system prompts, multi-turn history formatting, idempotent template injection, and prompt preparation.

### Fixed

- Fixed `run_inference_streaming` and `run_inference` passing raw prompts without model-specific chat template tags when `setup_generation` tokenizes with `add_special_tokens = false`.
- Fixed `chat_template::apply_template` emitting empty system blocks or extra leading newlines when `system` is empty.
- Prevented double-wrapping when callers pass prompts already formatted with chat template markers.
