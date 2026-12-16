# infercraft

[![Crates.io](https://img.shields.io/crates/v/infercraft.svg)](https://crates.io/crates/infercraft)
[![Docs.rs](https://docs.rs/infercraft/badge.svg)](https://docs.rs/infercraft)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

High-performance local LLM inference engine with zero-copy mmap, layer-by-layer weight streaming, and hardware calibration for Rust.

Built and maintained by **[Kreive Tech](https://kreive.com.br)**.

---

## Features

- **Layer-by-Layer Weight Streaming**: Default across all supported GGUF architectures (Llama, Qwen2/3, Qwen3-MoE, DeepSeek-V2/V3/R1, GLM-4/Z1, Gemma 1/2/3, Phi 3/4) — loads transformer blocks via zero-copy `mmap`, caches active layers across prefill chunks and decode steps (evicting only finished/inactive layers under low-RAM pressure), and releases all layer/KV/mask caches automatically when generation finishes. With `features = ["igpu"]` (`wgpu`), `Q4_0`, `Q8_0`, and `Q4_K` weights execute directly on the GPU without CPU `f32` dequantization.
- **Hardware-Aware Auto-Calibration**: Introspects dedicated GPUs (NVIDIA VRAM) and integrated GPUs with unified shared memory (Intel Iris, AMD Radeon, Apple Silicon UMA) to calculate optimal GPU offload layers (`gpu_layers`).
- **Multi-Architecture Support**: Native layer-by-layer streaming for dense and MoE GGUF models, including Multi-head Latent Attention (MLA) for native `deepseek2` checkpoints, `GLM-4`/`GLM-Z1`, and `Qwen3-MoE`.
- **Reasoning / Thinking Filter**: Optional `strip_thinking` flag in `InferConfig` (disabled by default) to suppress `<think>...</think>` blocks in both streaming and non-streaming responses.
- **Token Streaming & Interruption**: Non-blocking streaming generation with atomic cancellation tokens and sliding context windows.
- **Automatic Chat Template Injection**: Automatically detects and applies model-specific prompt tags (Llama 3, ChatML, DeepSeek R1, GLM-4, Gemma 2/3, Phi 3/4) for raw prompts while preserving pre-formatted prompts.
- **Resource Lifecycle Watchdog**: Automatic model memory unloading based on configurable idle timeouts to return 100% of RAM/VRAM to the operating system.

---

## Installation

Add `infercraft` to your `Cargo.toml`:

```toml
[dependencies]
infercraft = "0.3.2"
```

### Hardware Acceleration (Optional Features)

```toml
# Integrated / Discrete GPU acceleration via Vulkan / DX12 / Metal (Intel, AMD, Apple, NVIDIA)
infercraft = { version = "0.3.2", features = ["igpu"] }

# NVIDIA CUDA acceleration
infercraft = { version = "0.3.2", features = ["cuda"] }

# Apple Metal acceleration
infercraft = { version = "0.3.2", features = ["metal"] }
```

---

## Quick Examples

### 1. Simple Inference with `InferCraft` & `InferConfig`

Point `InferCraft::load` directly at your `.gguf` file (with `<stem>-tokenizer.json` or `tokenizer.json` in the same directory) and pass raw `prompt` / `system_prompt` strings — chat template tags are injected automatically.

```rust
use infercraft::{ChatTurn, InferConfig, InferCraft};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Load GGUF model directly by file path
    let llm = InferCraft::load("/path/to/smollm2-135m-q4.gguf").await?;

    // Explicit generation configuration (None = use model's native GGUF max context & remaining tokens)
    let config = InferConfig {
        temperature: 0.7,
        ..Default::default()
    };

    // Stream tokens in real time with optional system prompt and no history
    let answer = llm
        .generate_streaming(
            "Explain quantum computing in one short sentence.",
            Some("You are a concise technical assistant."),
            None,
            &config,
            |token| print!("{}", token),
        )
        .await?;

    // Multi-turn conversation using the same generate / generate_streaming methods
    let history = vec![
        ChatTurn::from(("user", "Hi, my name is Ana.")),
        ChatTurn::from(("assistant", "Hello Ana! How can I help?")),
    ];
    let follow_up = llm
        .generate("What is my name?", Some("Be brief."), Some(&history), &config)
        .await?;
    println!("\nFollow-up: {}", follow_up);

    println!("\nComplete response ({} chars).", answer.len());

    // Optionally close immediately to free all remaining memory
    llm.close().await;
    Ok(())
}
```

> **Note:** `InferCraft::generate` and `InferCraft::generate_streaming` automatically inject the loaded model's chat template tags for raw prompts, optional `system_prompt`, and optional `history`. Pre-formatted prompts built with `infercraft::chat_template::apply_template` are passed through without double-wrapping.

---

### 2. Hardware Profiling & UMA Detection

```rust
use infercraft::HardwareDetector;

fn main() {
    let detector = HardwareDetector::new();
    if let Ok(info) = detector.detect_system() {
        println!("CPU Cores: {}", info.cpu_cores);
        println!("RAM: {:.1} GB", info.ram_total_mb as f64 / 1024.0);
        println!("GPU Detected: {}", info.gpu.detected);
        println!("Integrated / UMA: {}", info.gpu.is_integrated);
        println!("Recommended GPU Layers: {}", info.gpu.gpu_layers);
        println!("System Diagnosis: {}", info.recommendation);
    }
}
```

---

### 3. Custom Model Directory & Idle Auto-Unload

```rust
use infercraft::{load_model, set_models_dir, set_unload_timeout_minutes, unload_model};
use std::path::PathBuf;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Custom storage directory for .gguf files
    set_models_dir(PathBuf::from("/opt/ai/models"));

    // Automatically unload weights from RAM after 10 minutes of inactivity
    set_unload_timeout_minutes(10);

    load_model("qwen-2.5-1.5b-q8", 4).await?;

    // ... run inference ...

    // Manually unload when finished
    unload_model().await;

    Ok(())
}
```

---

## Sponsor & Support

Developed by **[Kreive Tech](https://kreive.com.br)**.

For questions, enterprise agent support, or contributions, reach out to `contact@kreive.com.br`.

---

## License

MIT © [Kreive Tech](https://kreive.com.br)
