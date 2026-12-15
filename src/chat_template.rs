use regex::Regex;
use serde::{Deserialize, Serialize};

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
    /// Zhipu AI / Z.ai GLM-4 and GLM-Z1 format (`[gMASK]<sop>`).
    Glm4,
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
    "[gMASK]<sop>",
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
    } else if id.starts_with("glm") || id.starts_with("chatglm") {
        ChatTemplate::Glm4
    } else {
        ChatTemplate::Llama3
    }
}

/// Infers the [`ChatTemplate`] using GGUF metadata (`tokenizer.chat_template` and
/// `general.architecture`) with fallback to [`detect_template`].
pub fn detect_template_from_gguf(
    model_id: &str,
    arch: &str,
    gguf_template: Option<&str>,
) -> ChatTemplate {
    if let Some(tpl) = gguf_template {
        if tpl.contains("<｜User｜>") || tpl.contains("<｜begin▁of▁sentence｜>") {
            return ChatTemplate::DeepseekR1;
        }
        if tpl.contains("<|start_header_id|>") {
            return ChatTemplate::Llama3;
        }
        if tpl.contains("<start_of_turn>") {
            return ChatTemplate::Gemma3;
        }
        if tpl.contains("<|user|>") {
            return ChatTemplate::Phi3;
        }
        if tpl.contains("<|im_start|>") {
            return ChatTemplate::Chatml;
        }
        if tpl.contains("[gMASK]<sop>") {
            return ChatTemplate::Glm4;
        }
    }

    if model_id.to_lowercase().starts_with("deepseek") {
        return ChatTemplate::DeepseekR1;
    }

    match arch {
        "qwen2" | "qwen3" | "qwen" => ChatTemplate::Chatml,
        "gemma" | "gemma2" | "gemma3" => ChatTemplate::Gemma3,
        "phi3" | "phi4" => ChatTemplate::Phi3,
        "glm4" | "chatglm" => ChatTemplate::Glm4,
        "deepseek2" => ChatTemplate::DeepseekR1,
        _ => detect_template(model_id),
    }
}

/// A single prior conversation turn used when formatting multi-turn prompts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatTurn {
    /// Speaker role, typically `"user"` or `"assistant"`.
    pub role: String,
    /// Message content for this turn.
    pub content: String,
}

impl ChatTurn {
    /// Creates a new [`ChatTurn`] with the given `role` and `content`.
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }
}

impl From<&ChatTurn> for ChatTurn {
    fn from(turn: &ChatTurn) -> Self {
        turn.clone()
    }
}

impl From<(&str, &str)> for ChatTurn {
    fn from((role, content): (&str, &str)) -> Self {
        Self::new(role, content)
    }
}

impl From<&(&str, &str)> for ChatTurn {
    fn from((role, content): &(&str, &str)) -> Self {
        Self::new(*role, *content)
    }
}

impl From<(String, String)> for ChatTurn {
    fn from((role, content): (String, String)) -> Self {
        Self::new(role, content)
    }
}

impl From<&(String, String)> for ChatTurn {
    fn from((role, content): &(String, String)) -> Self {
        Self::new(content_role_str(role), content.clone())
    }
}

fn content_role_str(role: &str) -> String {
    role.to_string()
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
            let mut prompt = String::from("<bos>");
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

        ChatTemplate::Glm4 => {
            let mut prompt = String::from("[gMASK]<sop>");
            if !system.is_empty() {
                prompt.push_str(&format!("<|system|>\n{}", system));
            }
            for turn in history {
                if turn.role == "user" {
                    prompt.push_str(&format!("<|user|>\n{}", turn.content));
                } else {
                    prompt.push_str(&format!("<|assistant|>\n{}", turn.content));
                }
            }
            prompt.push_str(&format!("<|user|>\n{}<|assistant|>\n", user));
            prompt
        }
    }
}

/// Returns `true` if `prompt` already contains known chat template markers.
pub fn has_template_tags(prompt: &str) -> bool {
    TEMPLATE_MARKERS.iter().any(|marker| prompt.contains(marker))
}

/// Ensures `prompt`, optional `system` prompt, and conversation `history`
/// are wrapped with `template` tags if `prompt` is not already formatted.
///
/// Role aliases in `history` are normalized (`"human"` -> `"user"`,
/// `"model"`/`"bot"` -> `"assistant"`), and any `"system"` turn in `history`
/// is promoted to the system block when `system` is `None`.
pub fn ensure_template_with_history(
    template: &ChatTemplate,
    system: Option<&str>,
    history: &[ChatTurn],
    prompt: &str,
) -> String {
    if has_template_tags(prompt) {
        return prompt.to_string();
    }

    let mut extracted_system: Option<String> = None;
    let mut normalized = Vec::with_capacity(history.len());

    for turn in history {
        let role_lower = turn.role.trim().to_lowercase();
        if role_lower == "system" {
            if system.is_none() && extracted_system.is_none() && !turn.content.is_empty() {
                extracted_system = Some(turn.content.clone());
            }
            continue;
        }
        let role = match role_lower.as_str() {
            "human" | "user" => "user",
            "model" | "bot" | "assistant" => "assistant",
            _ => "user",
        };
        normalized.push(ChatTurn::new(role, turn.content.clone()));
    }

    let effective_system = system
        .or(extracted_system.as_deref())
        .unwrap_or("");
    apply_template(template, effective_system, &normalized, prompt)
}

/// Ensures `prompt` (and optional `system` prompt) is wrapped with `template` tags
/// if `prompt` does not already contain known template markers.
pub fn ensure_template_with_system(
    template: &ChatTemplate,
    system: Option<&str>,
    prompt: &str,
) -> String {
    ensure_template_with_history(template, system, &[], prompt)
}

/// Ensures `prompt` is wrapped with `template` tags if it is not already formatted.
///
/// If [`has_template_tags`] returns `true`, `prompt` is returned unchanged to avoid
/// double-wrapping pre-formatted prompts.
pub fn ensure_template(template: &ChatTemplate, prompt: &str) -> String {
    ensure_template_with_system(template, None, prompt)
}

/// Removes `<think>...</think>` reasoning blocks (including unclosed trailing blocks)
/// from model output.
pub fn strip_thinking_tokens(text: &str) -> String {
    let re = Regex::new(r"(?s)<think>.*?(?:</think>\s*|$)").expect("valid regex");
    re.replace_all(text, "").trim().to_string()
}

/// Streaming state machine that filters `<think>...</think>` blocks across
/// arbitrary token boundaries.
#[derive(Debug, Default)]
pub struct ThinkFilter {
    in_think: bool,
    pending: String,
    trim_leading_after_think: bool,
}

impl ThinkFilter {
    /// Creates a new [`ThinkFilter`].
    pub fn new() -> Self {
        Self::default()
    }

    fn trailing_tag_prefix_len(text: &str, tag: &str) -> usize {
        let max_len = (tag.len() - 1).min(text.len());
        for len in (1..=max_len).rev() {
            if text.is_char_boundary(text.len() - len)
                && tag.starts_with(&text[text.len() - len..])
            {
                return len;
            }
        }
        0
    }

    /// Feeds a newly decoded text piece and returns the visible portion outside
    /// `<think>...</think>` blocks.
    pub fn push(&mut self, piece: &str) -> String {
        self.pending.push_str(piece);
        let mut out = String::new();

        loop {
            if self.in_think {
                if let Some(end_idx) = self.pending.find("</think>") {
                    self.pending.drain(..end_idx + "</think>".len());
                    self.in_think = false;
                    self.trim_leading_after_think = true;
                } else {
                    let keep = Self::trailing_tag_prefix_len(&self.pending, "</think>");
                    let drop_len = self.pending.len().saturating_sub(keep);
                    if drop_len > 0 && self.pending.is_char_boundary(drop_len) {
                        self.pending.drain(..drop_len);
                    }
                    break;
                }
            } else {
                if self.trim_leading_after_think {
                    let trimmed = self.pending.trim_start();
                    if trimmed.is_empty() {
                        self.pending.clear();
                        break;
                    }
                    let offset = self.pending.len() - trimmed.len();
                    self.pending.drain(..offset);
                    self.trim_leading_after_think = false;
                }

                if let Some(start_idx) = self.pending.find("<think>") {
                    out.push_str(&self.pending[..start_idx]);
                    self.pending.drain(..start_idx + "<think>".len());
                    self.in_think = true;
                } else {
                    let keep = Self::trailing_tag_prefix_len(&self.pending, "<think>");
                    let emit_len = self.pending.len() - keep;
                    if emit_len > 0 {
                        out.push_str(&self.pending[..emit_len]);
                        self.pending.drain(..emit_len);
                    }
                    break;
                }
            }
        }

        out
    }

    /// Flushes any remaining buffered text outside `<think>` blocks at end of stream.
    pub fn finish(&mut self) -> String {
        if self.in_think {
            self.pending.clear();
            String::new()
        } else {
            std::mem::take(&mut self.pending)
        }
    }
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
            "<bos><start_of_turn>user\nHi<end_of_turn>\n<start_of_turn>model\n"
        );
        assert_eq!(
            apply_template(&ChatTemplate::Phi3, "", &[], "Hi"),
            "<|user|>\nHi<|end|>\n<|assistant|>\n"
        );
        assert_eq!(
            apply_template(&ChatTemplate::Glm4, "", &[], "Hi"),
            "[gMASK]<sop><|user|>\nHi<|assistant|>\n"
        );
        assert_eq!(
            apply_template(&ChatTemplate::Glm4, "Sys", &[], "Hi"),
            "[gMASK]<sop><|system|>\nSys<|user|>\nHi<|assistant|>\n"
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

    #[test]
    fn test_detect_template_from_gguf() {
        assert_eq!(
            detect_template_from_gguf("custom-name", "qwen2", None),
            ChatTemplate::Chatml
        );
        assert_eq!(
            detect_template_from_gguf("custom-name", "qwen3", None),
            ChatTemplate::Chatml
        );
        assert_eq!(
            detect_template_from_gguf("custom-name", "gemma3", None),
            ChatTemplate::Gemma3
        );
        assert_eq!(
            detect_template_from_gguf(
                "custom-name",
                "llama",
                Some("<｜begin▁of▁sentence｜><｜User｜>{{content}}")
            ),
            ChatTemplate::DeepseekR1
        );
    }

    #[test]
    fn test_think_filter_streaming_across_boundaries() {
        let mut filter = ThinkFilter::new();
        let chunks = ["<thi", "nk>internal", " reasoning</thi", "nk>\n\nFinal ", "answer"];
        let mut out = String::new();
        for c in chunks {
            out.push_str(&filter.push(c));
        }
        out.push_str(&filter.finish());
        assert_eq!(out, "Final answer");
    }

    #[test]
    fn test_strip_thinking_tokens_unclosed() {
        assert_eq!(strip_thinking_tokens("<think>never closed"), "");
    }

    #[test]
    fn test_ensure_template_with_history_normalizes_roles_and_system() {
        let history = vec![
            ChatTurn::from(("system", "Be concise.")),
            ChatTurn::from(("human", "Ping")),
            ChatTurn::from(("model", "Pong")),
        ];
        let out = ensure_template_with_history(&ChatTemplate::Chatml, None, &history, "Next?");
        assert_eq!(
            out,
            "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nPing<|im_end|>\n<|im_start|>assistant\nPong<|im_end|>\n<|im_start|>user\nNext?<|im_end|>\n<|im_start|>assistant\n"
        );
    }
}
