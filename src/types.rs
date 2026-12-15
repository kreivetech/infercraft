/// Configuration parameters controlling a single inference pass.
#[derive(Debug, Clone)]
pub struct InferConfig {
    /// Maximum number of new tokens to generate.
    pub max_tokens: usize,
    /// Sampling temperature (`0.0` for greedy decoding).
    pub temperature: f64,
    /// Optional nucleus sampling probability threshold (`0.0..=1.0`).
    pub top_p: Option<f64>,
    /// Penalty applied to recently generated tokens (`1.0` disables penalty).
    pub repeat_penalty: f32,
    /// Maximum total context window size (prompt + generated tokens).
    pub max_context: usize,
    /// Optional built-in grammar constraint identifier.
    pub grammar: Option<String>,
    /// When `true`, suppresses `<think>...</think>` reasoning blocks from output
    /// (both streaming callbacks and final returned text). Defaults to `false`.
    pub strip_thinking: bool,
}

impl Default for InferConfig {
    fn default() -> Self {
        Self {
            max_tokens: 512,
            temperature: 0.7,
            top_p: None,
            repeat_penalty: 1.1,
            max_context: 2048,
            grammar: None,
            strip_thinking: false,
        }
    }
}

/// Backward-compatible alias for [`InferConfig`].
pub type GenerateParams = InferConfig;
