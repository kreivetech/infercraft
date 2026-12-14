use regex::Regex;

/// Supported chat prompt template formats for instruction-tuned models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplate {
    /// Meta Llama 3 / 3.1 / 3.2 header-based format.
    Llama3,
    /// ChatML format used by Qwen and SmolLM models.
    Chatml,
    /// DeepSeek R1 full-width marker format.
    DeepseekR1,
    /// Google Gemma 2 / 3 turn-based format.
    Gemma3,
    /// Microsoft Phi-3 / Phi-4 role-tag format.
    Phi3,
}

const TEMPLATE_MARKERS: &[&str] = &[
    "<|begin_of_text|>",
    "<|start_header_id|>",
    "<|im_start|>",
    "<|system|>",
    "<|user|>",
    "<start_of_turn>",
    "<｜User｜>",
    "<｜begin▁of▁sentence｜>",
];

/// Infers the appropriate [`ChatTemplate`] from a model identifier or filename.
///
/// Defaults to [`ChatTemplate::Llama3`] when the prefix does not match a known family.
pub fn detect_template(model_id: &str) -> ChatTemplate {
    let id = model_id.to_lowercase();
    if id.starts_with("deepseek") {
        ChatTemplate::DeepseekR1
    } else if id.starts_with("llama") {
        ChatTemplate::Llama3
    } else if id.starts_with("smollm") || id.starts_with("qwen") {
        ChatTemplate::Chatml
    } else if id.starts_with("gemma") {
        ChatTemplate::Gemma3
    } else if id.starts_with("phi") {
        ChatTemplate::Phi3
    } else {
        ChatTemplate::Llama3
    }
}

/// A single prior conversation turn used when formatting multi-turn prompts.
#[derive(Debug, Clone)]
pub struct ChatTurn {
    /// Speaker role, typically `"user"` or `"assistant"`.
    pub role: String,
    /// Message content for this turn.
    pub content: String,
}

/// Formats a system prompt, optional conversation history, and user message
/// using the specified [`ChatTemplate`].
///
/// When `system` is empty, the system block is omitted while preserving any
/// required sequence-start token.
pub fn apply_template(
    template: &ChatTemplate,
    system: &str,
    history: &[ChatTurn],
    user: &str,
) -> String {
    match template {
        ChatTemplate::Llama3 => {
            let mut prompt = String::from("<|begin_of_text|>");
            if !system.is_empty() {
                prompt.push_str(&format!(
                    "<|start_header_id|>system<|end_header_id|>\n\n{}<|eot_id|>",
                    system
                ));
            }
            for turn in history {
                prompt.push_str(&format!(
                    "<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>",
                    role = turn.role,
                    content = turn.content
                ));
            }
            prompt.push_str(&format!(
                "<|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                user
            ));
            prompt
        }

        ChatTemplate::Chatml => {
            let mut prompt = String::new();
            if !system.is_empty() {
                prompt.push_str(&format!("<|im_start|>system\n{}<|im_end|>\n", system));
            }
            for turn in history {
                prompt.push_str(&format!(
                    "<|im_start|>{role}\n{content}<|im_end|>\n",
                    role = turn.role,
                    content = turn.content
                ));
            }
            prompt.push_str(&format!(
                "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                user
            ));
            prompt
        }

        ChatTemplate::DeepseekR1 => {
            // Note: DeepSeek R1 GGUF templates can be picky, using full-width characters in prompts
            let mut prompt = String::from("<｜begin▁of▁sentence｜>");
            if !system.is_empty() {
                prompt.push_str(&format!("{}\n", system));
            }
            for turn in history {
                if turn.role == "user" {
                    prompt.push_str(&format!("<｜User｜>{}\n", turn.content));
                } else {
                    prompt.push_str(&format!("<｜Assistant｜>{}<｜end▁of▁sentence｜>\n", turn.content));
                }
            }
            prompt.push_str(&format!("<｜User｜>{}\n<｜Assistant｜>", user));
            prompt
        }

        ChatTemplate::Gemma3 => {
            let mut prompt = String::new();
            if !system.is_empty() {
                prompt.push_str(&format!("<start_of_turn>user\n{}\n\n", system));
                if !history.is_empty() {
                    prompt.push_str("<end_of_turn>\n");
                    for turn in history {
                        let role = if turn.role == "user" { "user" } else { "model" };
                        prompt.push_str(&format!(
                            "<start_of_turn>{role}\n{content}<end_of_turn>\n",
                            role = role,
                            content = turn.content
                        ));
                    }
                    prompt.push_str(&format!(
                        "<start_of_turn>user\n{}<end_of_turn>\n<start_of_turn>model\n",
                        user
                    ));
                } else {
                    prompt.push_str(&format!("{}<end_of_turn>\n<start_of_turn>model\n", user));
                }
            } else {
                for turn in history {
                    let role = if turn.role == "user" { "user" } else { "model" };
                    prompt.push_str(&format!(
                        "<start_of_turn>{role}\n{content}<end_of_turn>\n",
                        role = role,
                        content = turn.content
                    ));
                }
                prompt.push_str(&format!(
                    "<start_of_turn>user\n{}<end_of_turn>\n<start_of_turn>model\n",
                    user
                ));
            }
            prompt
        }

        ChatTemplate::Phi3 => {
            let mut prompt = String::new();
            if !system.is_empty() {
                prompt.push_str(&format!("<|system|>\n{}<|end|>\n", system));
            }
            for turn in history {
                if turn.role == "user" {
                    prompt.push_str(&format!("<|user|>\n{}<|end|>\n", turn.content));
                } else {
                    prompt.push_str(&format!("<|assistant|>\n{}<|end|>\n", turn.content));
                }
            }
            prompt.push_str(&format!("<|user|>\n{}<|end|>\n<|assistant|>\n", user));
            prompt
        }
    }
}

/// Returns `true` if `prompt` already contains known chat template markers.
pub fn has_template_tags(prompt: &str) -> bool {
    TEMPLATE_MARKERS.iter().any(|marker| prompt.contains(marker))
}

/// Ensures `prompt` (and optional `system` prompt) is wrapped with `template` tags
/// if `prompt` does not already contain known template markers.
pub fn ensure_template_with_system(
    template: &ChatTemplate,
    system: Option<&str>,
    prompt: &str,
) -> String {
    if has_template_tags(prompt) {
        prompt.to_string()
    } else {
        apply_template(template, system.unwrap_or(""), &[], prompt)
    }
}

/// Ensures `prompt` is wrapped with `template` tags if it is not already formatted.
///
/// If [`has_template_tags`] returns `true`, `prompt` is returned unchanged to avoid
/// double-wrapping pre-formatted prompts.
pub fn ensure_template(template: &ChatTemplate, prompt: &str) -> String {
    ensure_template_with_system(template, None, prompt)
}

/// Removes `<think>...</think>` reasoning blocks from model output.
pub fn strip_thinking_tokens(text: &str) -> String {
    let re = Regex::new(r"(?s)<think>.*?</think>\s*").expect("valid regex");
    re.replace_all(text, "").trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detect_template() {
        assert_eq!(detect_template("llama-3-8b"), ChatTemplate::Llama3);
        assert_eq!(detect_template("qwen-2.5"), ChatTemplate::Chatml);
        assert_eq!(detect_template("smollm2-1.7b-q8"), ChatTemplate::Chatml);
        assert_eq!(detect_template("deepseek-r1-7b"), ChatTemplate::DeepseekR1);
    }

    #[test]
    fn test_strip_thinking_tokens() {
        let input = "hello <think>let me think\nabout this</think>world";
        assert_eq!(strip_thinking_tokens(input), "hello world");
    }

    #[test]
    fn test_apply_template_empty_system_omits_system_block() {
        assert_eq!(
            apply_template(&ChatTemplate::Llama3, "", &[], "Hi"),
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        );
        assert_eq!(
            apply_template(&ChatTemplate::Chatml, "", &[], "Hi"),
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(
            apply_template(&ChatTemplate::DeepseekR1, "", &[], "Hi"),
            "<｜begin▁of▁sentence｜><｜User｜>Hi\n<｜Assistant｜>"
        );
        assert_eq!(
            apply_template(&ChatTemplate::Gemma3, "", &[], "Hi"),
            "<start_of_turn>user\nHi<end_of_turn>\n<start_of_turn>model\n"
        );
        assert_eq!(
            apply_template(&ChatTemplate::Phi3, "", &[], "Hi"),
            "<|user|>\nHi<|end|>\n<|assistant|>\n"
        );
    }

    #[test]
    fn test_apply_template_with_system_and_history() {
        let history = vec![
            ChatTurn { role: "user".into(), content: "Ping".into() },
            ChatTurn { role: "assistant".into(), content: "Pong".into() },
        ];
        let out = apply_template(&ChatTemplate::Chatml, "Be brief.", &history, "Next?");
        assert_eq!(
            out,
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nPing<|im_end|>\n<|im_start|>assistant\nPong<|im_end|>\n<|im_start|>user\nNext?<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn test_ensure_template_injects_raw_and_preserves_formatted() {
        let raw = "Explain quantum computing";
        let wrapped = ensure_template(&ChatTemplate::Chatml, raw);
        assert_eq!(
            wrapped,
            "<|im_start|>user\nExplain quantum computing<|im_end|>\n<|im_start|>assistant\n"
        );
        // Calling ensure_template again must not double-wrap
        assert_eq!(ensure_template(&ChatTemplate::Chatml, &wrapped), wrapped);
        assert!(has_template_tags(&wrapped));
        assert!(!has_template_tags(raw));
    }
}
