use candle_core::quantized::{gguf_file, QMatMul};
use candle_core::{Device, IndexOp, Module, Result, Tensor};
use candle_transformers::quantized_nn::RmsNorm;
use candle_transformers::utils::{build_causal_mask, repeat_kv};
use std::collections::HashMap;
use std::io::Cursor;
use std::sync::Arc;

const MAX_SEQ_LEN: usize = 4096;

/// Supported GGUF model families for zero-copy layer-by-layer streaming.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamingArch {
    /// Meta Llama, Mistral, and Llama-based DeepSeek distillations.
    Llama,
    /// Alibaba Qwen 2 / 2.5 and Qwen-based DeepSeek distillations.
    Qwen2,
    /// Microsoft Phi-3 / Phi-4 with fused QKV and gate+up projections.
    Phi3,
    /// Google Gemma / Gemma 2 / Gemma 3 with GeGLU and optional post-norms.
    Gemma,
}

impl StreamingArch {
    /// Maps a GGUF `general.architecture` string to a [`StreamingArch`].
    pub fn from_gguf_arch(arch: &str) -> Self {
        match arch {
            "qwen2" | "qwen" => Self::Qwen2,
            "phi3" | "phi4" => Self::Phi3,
            "gemma" | "gemma2" | "gemma3" => Self::Gemma,
            _ => Self::Llama,
        }
    }
}

fn precomput_freqs_cis(
    head_dim: usize,
    freq_base: f32,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let theta: Vec<_> = (0..head_dim)
        .step_by(2)
        .map(|i| 1f32 / freq_base.powf(i as f32 / head_dim as f32))
        .collect();
    let theta = Tensor::new(theta.as_slice(), device)?;
    let idx_theta = Tensor::arange(0, MAX_SEQ_LEN as u32, device)?
        .to_dtype(candle_core::DType::F32)?
        .reshape((MAX_SEQ_LEN, 1))?
        .matmul(&theta.reshape((1, theta.elem_count()))?)?;
    let cos = idx_theta.cos()?;
    let sin = idx_theta.sin()?;
    Ok((cos, sin))
}

fn apply_rotary_emb(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    index_pos: usize,
    rope_is_neox: bool,
) -> Result<Tensor> {
    let (_b_sz, _n_head, seq_len, _n_embd) = x.dims4()?;
    let cos = cos.narrow(0, index_pos, seq_len)?;
    let sin = sin.narrow(0, index_pos, seq_len)?;
    let x = x.contiguous()?;
    if rope_is_neox {
        candle_nn::rotary_emb::rope(&x, &cos, &sin)
    } else {
        candle_nn::rotary_emb::rope_i(&x, &cos, &sin)
    }
}

fn masked_fill(on_false: &Tensor, mask: &Tensor, on_true: &Tensor) -> Result<Tensor> {
    let shape = mask.shape();
    let m = mask.where_cond(&on_true.broadcast_as(shape.dims())?, on_false)?;
    Ok(m)
}

enum QkvProj {
    Separate {
        wq: QMatMul,
        wk: QMatMul,
        wv: QMatMul,
        bq: Option<Tensor>,
        bk: Option<Tensor>,
        bv: Option<Tensor>,
    },
    Fused(QMatMul),
}

enum FfnProj {
    Separate {
        w1: QMatMul,
        w2: QMatMul,
        w3: QMatMul,
        use_gelu: bool,
    },
    FusedGateUp {
        up: QMatMul,
        down: QMatMul,
    },
}

/// Transient weights for a single transformer block loaded on-demand from mmap.
pub struct StreamingLayerWeights {
    qkv: QkvProj,
    attention_wo: QMatMul,
    attention_norm: RmsNorm,
    post_attention_norm: Option<RmsNorm>,
    ffn: FfnProj,
    ffn_norm: RmsNorm,
    post_ffn_norm: Option<RmsNorm>,
}

impl StreamingLayerWeights {
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        index_pos: usize,
        head_count: usize,
        head_count_kv: usize,
        head_dim: usize,
        rope_is_neox: bool,
        cos: &Tensor,
        sin: &Tensor,
        neg_inf: &Tensor,
        kv_cache: &mut Option<(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let (b_sz, seq_len, _n_embd) = x.dims3()?;
        let residual = x;
        let norm_x = self.attention_norm.forward(x)?;

        let (q, k, v) = match &self.qkv {
            QkvProj::Separate { wq, wk, wv, bq, bk, bv } => {
                let mut q = wq.forward(&norm_x)?;
                let mut k = wk.forward(&norm_x)?;
                let mut v = wv.forward(&norm_x)?;
                if let Some(bias) = bq {
                    q = q.broadcast_add(bias)?;
                }
                if let Some(bias) = bk {
                    k = k.broadcast_add(bias)?;
                }
                if let Some(bias) = bv {
                    v = v.broadcast_add(bias)?;
                }
                (q, k, v)
            }
            QkvProj::Fused(qkv_proj) => {
                let qkv = qkv_proj.forward(&norm_x)?;
                let q_dim = head_count * head_dim;
                let kv_dim = head_count_kv * head_dim;
                let q = qkv.narrow(2, 0, q_dim)?;
                let k = qkv.narrow(2, q_dim, kv_dim)?;
                let v = qkv.narrow(2, q_dim + kv_dim, kv_dim)?;
                (q, k, v)
            }
        };

        let q = q
            .reshape((b_sz, seq_len, head_count, head_dim))?
            .transpose(1, 2)?;
        let k = k
            .reshape((b_sz, seq_len, head_count_kv, head_dim))?
            .transpose(1, 2)?;
        let v = v
            .reshape((b_sz, seq_len, head_count_kv, head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = apply_rotary_emb(&q, cos, sin, index_pos, rope_is_neox)?;
        let k = apply_rotary_emb(&k, cos, sin, index_pos, rope_is_neox)?;

        let (k, v) = match kv_cache.as_ref() {
            None => (k, v),
            Some((prev_k, prev_v)) => {
                if index_pos == 0 {
                    (k, v)
                } else {
                    let k = Tensor::cat(&[prev_k, &k], 2)?;
                    let v = Tensor::cat(&[prev_v, &v], 2)?;
                    (k, v)
                }
            }
        };
        *kv_cache = Some((k.clone(), v.clone()));

        let k = repeat_kv(k, head_count / head_count_kv)?;
        let v = repeat_kv(v, head_count / head_count_kv)?;

        let att = (q.matmul(&k.t()?)? / (head_dim as f64).sqrt())?;
        let att = match mask {
            None => att,
            Some(mask) => {
                let mask = mask.broadcast_as(att.shape())?;
                masked_fill(&att, &mask, neg_inf)?
            }
        };
        let att = candle_nn::ops::softmax_last_dim(&att)?;
        let y = att.matmul(&v.contiguous()?)?;
        let y = y
            .transpose(1, 2)?
            .reshape((b_sz, seq_len, head_count * head_dim))?;
        let mut y = self.attention_wo.forward(&y)?;
        if let Some(post_norm) = &self.post_attention_norm {
            y = post_norm.forward(&y)?;
        }
        let x = (y + residual)?;

        // Feed forward (MLP)
        let residual = &x;
        let ffn_in = self.ffn_norm.forward(&x)?;
        let mut y = match &self.ffn {
            FfnProj::Separate { w1, w2, w3, use_gelu } => {
                let gate = w1.forward(&ffn_in)?;
                let up = w3.forward(&ffn_in)?;
                let act = if *use_gelu {
                    gate.gelu_erf()?
                } else {
                    candle_nn::ops::silu(&gate)?
                };
                w2.forward(&act.broadcast_mul(&up)?)?
            }
            FfnProj::FusedGateUp { up, down } => {
                let up_states = up.forward(&ffn_in)?;
                let half = up_states.dim(2)? / 2;
                let gate = up_states.narrow(2, 0, half)?;
                let val = up_states.narrow(2, half, half)?;
                let act = candle_nn::ops::silu(&gate)?.broadcast_mul(&val)?;
                down.forward(&act)?
            }
        };
        if let Some(post_norm) = &self.post_ffn_norm {
            y = post_norm.forward(&y)?;
        }
        y + residual
    }
}

/// Zero-copy, layer-by-layer streaming model for all supported GGUF architectures
/// (Llama, Qwen2, DeepSeek distillations, Phi-3/4, and Gemma 2/3).
///
/// Only keeps base embeddings, output norm, output head, and a single active
/// transformer block in memory during forward passes.
pub struct StreamingLlamaWeights {
    mmap: Arc<memmap2::Mmap>,
    content: Arc<gguf_file::Content>,
    arch: StreamingArch,
    tok_embeddings: candle_nn::Embedding,
    embedding_scale: Option<f64>,
    norm: RmsNorm,
    output: QMatMul,
    block_count: usize,
    head_dim: usize,
    head_count: usize,
    head_count_kv: usize,
    rope_is_neox: bool,
    rms_norm_eps: f64,
    cos: Tensor,
    sin: Tensor,
    neg_inf: Tensor,
    device: Device,
    kv_caches: Vec<Option<(Tensor, Tensor)>>,
    masks: HashMap<(usize, usize), Tensor>,
}

impl StreamingLlamaWeights {
    /// Initializes a streaming model from an mmapped GGUF file without loading
    /// individual transformer blocks into memory.
    pub fn from_mmap(
        mmap: Arc<memmap2::Mmap>,
        content: gguf_file::Content,
        device: &Device,
    ) -> Result<Self> {
        let raw_arch = content
            .metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .cloned()
            .unwrap_or_else(|| "llama".to_string());
        let arch = StreamingArch::from_gguf_arch(&raw_arch);

        let md_get = |suffix: &str| -> Result<&gguf_file::Value> {
            let primary = format!("{raw_arch}.{suffix}");
            if let Some(v) = content.metadata.get(&primary) {
                return Ok(v);
            }
            let fallback = format!("llama.{suffix}");
            content
                .metadata
                .get(&fallback)
                .ok_or_else(|| candle_core::Error::Msg(format!("cannot find {primary} in metadata")))
        };

        let head_count = md_get("attention.head_count")?.to_u32()? as usize;
        let head_count_kv = md_get("attention.head_count_kv")?.to_u32()? as usize;
        let block_count = md_get("block_count")?.to_u32()? as usize;
        let embedding_length = md_get("embedding_length")?.to_u32()? as usize;
        let head_dim = md_get("attention.key_length")
            .and_then(|v| v.to_u32())
            .map(|v| v as usize)
            .unwrap_or(embedding_length / head_count);
        let rope_dim = md_get("rope.dimension_count")
            .and_then(|v| v.to_u32())
            .map(|v| v as usize)
            .unwrap_or(head_dim);
        let rms_norm_eps = md_get("attention.layer_norm_rms_epsilon")?.to_f32()? as f64;
        let rope_freq_base = md_get("rope.freq_base")
            .and_then(|m| m.to_f32())
            .unwrap_or(10000f32);

        let rope_is_neox = matches!(
            arch,
            StreamingArch::Qwen2 | StreamingArch::Phi3 | StreamingArch::Gemma
        );

        let (cos, sin) = precomput_freqs_cis(rope_dim, rope_freq_base, device)?;
        let neg_inf = Tensor::new(f32::NEG_INFINITY, device)?;

        let mut cursor = Cursor::new(&mmap[..]);

        let tok_embeddings_q = content.tensor(&mut cursor, "token_embd.weight", device)?;
        let tok_embeddings_raw = tok_embeddings_q.dequantize(device)?;
        let tok_embeddings = candle_nn::Embedding::new(tok_embeddings_raw, embedding_length);
        let embedding_scale = if arch == StreamingArch::Gemma {
            Some((embedding_length as f64).sqrt())
        } else {
            None
        };

        let norm = RmsNorm::from_qtensor(
            content.tensor(&mut cursor, "output_norm.weight", device)?,
            rms_norm_eps,
        )?;

        let output = match content.tensor(&mut cursor, "output.weight", device) {
            Ok(tensor) => QMatMul::from_qtensor(tensor)?,
            Err(_) => QMatMul::from_qtensor(tok_embeddings_q)?,
        };

        let kv_caches = vec![None; block_count];

        Ok(Self {
            mmap,
            content: Arc::new(content),
            arch,
            tok_embeddings,
            embedding_scale,
            norm,
            output,
            block_count,
            head_dim,
            head_count,
            head_count_kv,
            rope_is_neox,
            rms_norm_eps,
            cos,
            sin,
            neg_inf,
            device: device.clone(),
            kv_caches,
            masks: HashMap::new(),
        })
    }

    fn load_optional_tensor(&self, cursor: &mut Cursor<&[u8]>, name: &str) -> Option<Tensor> {
        self.content
            .tensor(cursor, name, &self.device)
            .ok()
            .and_then(|qt| qt.dequantize(&self.device).ok())
    }

    fn load_optional_norm(&self, cursor: &mut Cursor<&[u8]>, name: &str) -> Option<RmsNorm> {
        self.content
            .tensor(cursor, name, &self.device)
            .ok()
            .and_then(|qt| RmsNorm::from_qtensor(qt, self.rms_norm_eps).ok())
    }

    /// Loads the weights for a single transformer block `layer_idx` from the mmap.
    pub fn load_layer(&self, layer_idx: usize) -> Result<StreamingLayerWeights> {
        let prefix = format!("blk.{layer_idx}");
        let mut cursor = Cursor::new(&self.mmap[..]);

        let qkv = if self.arch == StreamingArch::Phi3 {
            let qkv_w = QMatMul::from_qtensor(
                self.content
                    .tensor(&mut cursor, &format!("{prefix}.attn_qkv.weight"), &self.device)?,
            )?;
            QkvProj::Fused(qkv_w)
        } else {
            let wq = QMatMul::from_qtensor(
                self.content
                    .tensor(&mut cursor, &format!("{prefix}.attn_q.weight"), &self.device)?,
            )?;
            let wk = QMatMul::from_qtensor(
                self.content
                    .tensor(&mut cursor, &format!("{prefix}.attn_k.weight"), &self.device)?,
            )?;
            let wv = QMatMul::from_qtensor(
                self.content
                    .tensor(&mut cursor, &format!("{prefix}.attn_v.weight"), &self.device)?,
            )?;
            let (bq, bk, bv) = if self.arch == StreamingArch::Qwen2 {
                (
                    self.load_optional_tensor(&mut cursor, &format!("{prefix}.attn_q.bias")),
                    self.load_optional_tensor(&mut cursor, &format!("{prefix}.attn_k.bias")),
                    self.load_optional_tensor(&mut cursor, &format!("{prefix}.attn_v.bias")),
                )
            } else {
                (None, None, None)
            };
            QkvProj::Separate { wq, wk, wv, bq, bk, bv }
        };

        let attention_wo = QMatMul::from_qtensor(
            self.content
                .tensor(&mut cursor, &format!("{prefix}.attn_output.weight"), &self.device)?,
        )?;
        let attention_norm = RmsNorm::from_qtensor(
            self.content
                .tensor(&mut cursor, &format!("{prefix}.attn_norm.weight"), &self.device)?,
            self.rms_norm_eps,
        )?;
        let post_attention_norm = if self.arch == StreamingArch::Gemma {
            self.load_optional_norm(&mut cursor, &format!("{prefix}.post_attention_norm.weight"))
        } else {
            None
        };

        let ffn = if self.arch == StreamingArch::Phi3 {
            let up = QMatMul::from_qtensor(
                self.content
                    .tensor(&mut cursor, &format!("{prefix}.ffn_up.weight"), &self.device)?,
            )?;
            let down = QMatMul::from_qtensor(
                self.content
                    .tensor(&mut cursor, &format!("{prefix}.ffn_down.weight"), &self.device)?,
            )?;
            FfnProj::FusedGateUp { up, down }
        } else {
            let w1 = QMatMul::from_qtensor(
                self.content
                    .tensor(&mut cursor, &format!("{prefix}.ffn_gate.weight"), &self.device)?,
            )?;
            let w2 = QMatMul::from_qtensor(
                self.content
                    .tensor(&mut cursor, &format!("{prefix}.ffn_down.weight"), &self.device)?,
            )?;
            let w3 = QMatMul::from_qtensor(
                self.content
                    .tensor(&mut cursor, &format!("{prefix}.ffn_up.weight"), &self.device)?,
            )?;
            FfnProj::Separate {
                w1,
                w2,
                w3,
                use_gelu: self.arch == StreamingArch::Gemma,
            }
        };

        let ffn_norm = RmsNorm::from_qtensor(
            self.content
                .tensor(&mut cursor, &format!("{prefix}.ffn_norm.weight"), &self.device)?,
            self.rms_norm_eps,
        )?;
        let post_ffn_norm = if self.arch == StreamingArch::Gemma {
            self.load_optional_norm(&mut cursor, &format!("{prefix}.post_ffw_norm.weight"))
        } else {
            None
        };

        Ok(StreamingLayerWeights {
            qkv,
            attention_wo,
            attention_norm,
            post_attention_norm,
            ffn,
            ffn_norm,
            post_ffn_norm,
        })
    }

    fn mask(&mut self, seq_len: usize, index_pos: usize, device: &Device) -> Result<Tensor> {
        let kv_len = index_pos + seq_len;
        if let Some(mask) = self.masks.get(&(seq_len, kv_len)) {
            Ok(mask.clone())
        } else {
            let mask = build_causal_mask(seq_len, index_pos, device)?;
            self.masks.insert((seq_len, kv_len), mask.clone());
            Ok(mask)
        }
    }

    /// Clears all per-layer KV caches and cached causal attention masks.
    pub fn clear_cache(&mut self) {
        for cache in self.kv_caches.iter_mut() {
            *cache = None;
        }
        self.masks.clear();
    }

    /// Runs a full forward pass, streaming each transformer block one at a time.
    pub fn forward(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (_b_sz, seq_len) = x.dims2()?;
        let mask = if seq_len == 1 {
            None
        } else {
            Some(self.mask(seq_len, index_pos, x.device())?)
        };

        let mut layer_in = self.tok_embeddings.forward(x)?;
        if let Some(scale) = self.embedding_scale {
            layer_in = (layer_in * scale)?;
        }

        for layer_idx in 0..self.block_count {
            // Load ONLY the weights of the current layer from mmap
            let layer = self.load_layer(layer_idx)?;
            let mut kv = self.kv_caches[layer_idx].take();

            let out = layer.forward(
                &layer_in,
                mask.as_ref(),
                index_pos,
                self.head_count,
                self.head_count_kv,
                self.head_dim,
                self.rope_is_neox,
                &self.cos,
                &self.sin,
                &self.neg_inf,
                &mut kv,
            )?;

            // Store back only the KV cache
            self.kv_caches[layer_idx] = kv;
            layer_in = out;

            // Immediately drop layer to release RSS from memory
            drop(layer);
        }

        let x = self.norm.forward(&layer_in)?;
        let x = x.i((.., seq_len - 1, ..))?;
        self.output.forward(&x)
    }
}

#[cfg(test)]
mod tests {
    use super::StreamingArch;

    #[test]
    fn test_streaming_arch_mapping() {
        assert_eq!(StreamingArch::from_gguf_arch("llama"), StreamingArch::Llama);
        assert_eq!(StreamingArch::from_gguf_arch("qwen2"), StreamingArch::Qwen2);
        assert_eq!(StreamingArch::from_gguf_arch("phi3"), StreamingArch::Phi3);
        assert_eq!(StreamingArch::from_gguf_arch("phi4"), StreamingArch::Phi3);
        assert_eq!(StreamingArch::from_gguf_arch("gemma"), StreamingArch::Gemma);
        assert_eq!(StreamingArch::from_gguf_arch("gemma2"), StreamingArch::Gemma);
        assert_eq!(StreamingArch::from_gguf_arch("gemma3"), StreamingArch::Gemma);
        assert_eq!(StreamingArch::from_gguf_arch("deepseek"), StreamingArch::Llama);
    }
}
