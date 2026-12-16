use candle_core::quantized::{gguf_file, QMatMul, QTensor};
use candle_core::{DType, Device, IndexOp, Module, Result, Tensor};
use candle_transformers::quantized_nn::RmsNorm;
use candle_transformers::utils::{build_causal_mask, repeat_kv};
use std::collections::HashMap;
use std::io::Cursor;
use std::sync::Arc;

const INITIAL_ROPE_LEN: usize = 4096;

/// Supported GGUF model families for zero-copy layer-by-layer streaming.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamingArch {
    /// Meta Llama, Mistral, and Llama-based DeepSeek distillations.
    Llama,
    /// Alibaba Qwen 2 / 2.5 and Qwen-based DeepSeek distillations.
    Qwen2,
    /// Alibaba Qwen 3 with QK-Norm and NeoX RoPE.
    Qwen3,
    /// Microsoft Phi-3 / Phi-4 with fused QKV and gate+up projections.
    Phi3,
    /// Google Gemma / Gemma 2 / Gemma 3 with RMSNorm and GeGLU.
    Gemma,
    /// Zhipu AI / Z.ai GLM-4 and GLM-Z1 (with optional post-norms and fused MLP).
    Glm4,
    /// Native DeepSeek-V2 / V3 / R1 with Multi-head Latent Attention (MLA) and MoE.
    Deepseek2,
}

impl StreamingArch {
    /// Maps a GGUF `general.architecture` string to a [`StreamingArch`].
    pub fn from_gguf_arch(arch: &str) -> Self {
        match arch {
            "qwen2" | "qwen" | "qwen2moe" => Self::Qwen2,
            "qwen3" | "qwen3moe" => Self::Qwen3,
            "phi3" | "phi4" => Self::Phi3,
            "gemma" | "gemma2" | "gemma3" => Self::Gemma,
            "glm4" | "glm4moe" | "chatglm" => Self::Glm4,
            "deepseek2" => Self::Deepseek2,
            _ => Self::Llama,
        }
    }
}

enum LayerNorm {
    Standard(RmsNorm),
    ZeroCentered { weight: Tensor, eps: f64 },
}

impl LayerNorm {
    fn from_qtensor(qt: QTensor, eps: f64, device: &Device, zero_centered: bool) -> Result<Self> {
        if zero_centered {
            let weight = (qt.dequantize(device)?.to_dtype(DType::F32)? + 1.0)?;
            Ok(Self::ZeroCentered { weight, eps })
        } else {
            Ok(Self::Standard(RmsNorm::from_qtensor(qt, eps)?))
        }
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Standard(norm) => norm.forward(x),
            Self::ZeroCentered { weight, eps } => {
                let in_dtype = x.dtype();
                let x_f32 = x.to_dtype(DType::F32)?;
                candle_nn::ops::rms_norm(&x_f32, weight, *eps as f32)?.to_dtype(in_dtype)
            }
        }
    }
}

fn precomput_freqs_cis(
    head_dim: usize,
    freq_base: f32,
    max_seq_len: usize,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let theta: Vec<_> = (0..head_dim)
        .step_by(2)
        .map(|i| 1f32 / freq_base.powf(i as f32 / head_dim as f32))
        .collect();
    let theta = Tensor::new(theta.as_slice(), device)?;
    let idx_theta = Tensor::arange(0, max_seq_len as u32, device)?
        .to_dtype(DType::F32)?
        .reshape((max_seq_len, 1))?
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
    let (_b_sz, _n_head, seq_len, head_dim) = x.dims4()?;
    let cos = cos.narrow(0, index_pos, seq_len)?;
    let sin = sin.narrow(0, index_pos, seq_len)?;
    let rope_dim = cos.dim(1)? * 2;
    if rope_dim < head_dim {
        let x_rot = x.narrow(3, 0, rope_dim)?.contiguous()?;
        let x_pass = x.narrow(3, rope_dim, head_dim - rope_dim)?;
        let rotated = if rope_is_neox {
            candle_nn::rotary_emb::rope(&x_rot, &cos, &sin)?
        } else {
            candle_nn::rotary_emb::rope_i(&x_rot, &cos, &sin)?
        };
        Tensor::cat(&[&rotated, &x_pass], 3)
    } else {
        let x = x.contiguous()?;
        if rope_is_neox {
            candle_nn::rotary_emb::rope(&x, &cos, &sin)
        } else {
            candle_nn::rotary_emb::rope_i(&x, &cos, &sin)
        }
    }
}

fn masked_fill(on_false: &Tensor, mask: &Tensor, on_true: &Tensor) -> Result<Tensor> {
    let shape = mask.shape();
    let m = mask.where_cond(&on_true.broadcast_as(shape.dims())?, on_false)?;
    Ok(m)
}

enum LinearProj {
    Candle(QMatMul),
    #[cfg(feature = "wgpu")]
    Wgpu {
        ctx: Arc<crate::wgpu_backend::WgpuContext>,
        b_buf: Arc<wgpu::Buffer>,
        format: crate::wgpu_backend::QuantFormat,
        out_dim: usize,
        in_dim: usize,
    },
}

impl LinearProj {
    #[cfg(feature = "wgpu")]
    fn from_qtensor_with_wgpu(
        qt: QTensor,
        wgpu_ctx: Option<&Arc<crate::wgpu_backend::WgpuContext>>,
    ) -> Result<Self> {
        if let Some(ctx) = wgpu_ctx
            && qt.rank() == 2
        {
            let format = match qt.dtype() {
                candle_core::quantized::GgmlDType::Q4_0 => {
                    Some(crate::wgpu_backend::QuantFormat::Q4_0)
                }
                candle_core::quantized::GgmlDType::Q8_0 => {
                    Some(crate::wgpu_backend::QuantFormat::Q8_0)
                }
                candle_core::quantized::GgmlDType::Q4K => {
                    Some(crate::wgpu_backend::QuantFormat::Q4K)
                }
                _ => None,
            };
            if let Some(format) = format {
                let dims = qt.shape().dims();
                let (out_dim, in_dim) = (dims[0], dims[1]);
                let raw_bytes = qt.data()?;
                if raw_bytes.len() <= ctx.max_storage_buffer_bytes() {
                    let b_buf = ctx.upload_quantized_weights(&raw_bytes);
                    return Ok(Self::Wgpu {
                        ctx: Arc::clone(ctx),
                        b_buf,
                        format,
                        out_dim,
                        in_dim,
                    });
                }
            }
        }
        Ok(Self::Candle(QMatMul::from_qtensor(qt)?))
    }

    fn from_qtensor(qt: QTensor) -> Result<Self> {
        Ok(Self::Candle(QMatMul::from_qtensor(qt)?))
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Candle(q) => q.forward(x),
            #[cfg(feature = "wgpu")]
            Self::Wgpu {
                ctx,
                b_buf,
                format,
                out_dim,
                in_dim,
            } => {
                let dims = x.dims();
                let m = x.elem_count() / *in_dim;
                let a_vec = x
                    .reshape((m, *in_dim))?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let out_vec = ctx
                    .matmul_quant_cached(&a_vec, b_buf, *format, m, *out_dim, *in_dim)
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                let mut out_dims = dims.to_vec();
                if let Some(last) = out_dims.last_mut() {
                    *last = *out_dim;
                }
                Tensor::from_vec(out_vec, out_dims.as_slice(), x.device())?.to_dtype(x.dtype())
            }
        }
    }

    fn forward_batch(projs: &[&LinearProj], x: &Tensor) -> Result<Vec<Tensor>> {
        #[cfg(feature = "wgpu")]
        if projs.len() > 1
            && let Some(LinearProj::Wgpu { ctx, in_dim, .. }) = projs.first().copied()
        {
            let all_same_ctx = projs.iter().all(|p| {
                matches!(
                    p,
                    LinearProj::Wgpu { ctx: c2, in_dim: d2, .. }
                        if Arc::ptr_eq(ctx, c2) && *d2 == *in_dim
                )
            });
            if all_same_ctx {
                let dims = x.dims();
                let m = x.elem_count() / *in_dim;
                let a_vec = x
                    .reshape((m, *in_dim))?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let items: Vec<crate::wgpu_backend::QuantBatchItem<'_>> = projs
                    .iter()
                    .map(|p| match p {
                        LinearProj::Wgpu {
                            b_buf,
                            format,
                            out_dim,
                            ..
                        } => crate::wgpu_backend::QuantBatchItem {
                            b_buf,
                            format: *format,
                            n: *out_dim,
                        },
                        _ => unreachable!(),
                    })
                    .collect();
                let outs = ctx
                    .matmul_quant_batch(&a_vec, m, *in_dim, &items)
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                let mut tensors = Vec::with_capacity(outs.len());
                for (out_vec, p) in outs.into_iter().zip(projs.iter()) {
                    let out_dim = match p {
                        LinearProj::Wgpu { out_dim, .. } => *out_dim,
                        _ => unreachable!(),
                    };
                    let mut out_dims = dims.to_vec();
                    if let Some(last) = out_dims.last_mut() {
                        *last = out_dim;
                    }
                    tensors.push(
                        Tensor::from_vec(out_vec, out_dims.as_slice(), x.device())?
                            .to_dtype(x.dtype())?,
                    );
                }
                return Ok(tensors);
            }
        }

        let mut tensors = Vec::with_capacity(projs.len());
        for p in projs {
            tensors.push(p.forward(x)?);
        }
        Ok(tensors)
    }
}

enum QkvProj {
    Separate {
        wq: LinearProj,
        wk: LinearProj,
        wv: LinearProj,
        bq: Option<Tensor>,
        bk: Option<Tensor>,
        bv: Option<Tensor>,
    },
    Fused(LinearProj),
    Mla(MlaProj),
}

enum MlaQueryProj {
    Direct(LinearProj),
    Lora {
        q_a_proj: LinearProj,
        q_a_norm: LayerNorm,
        q_b_proj: LinearProj,
    },
}

struct MlaProj {
    q_proj: MlaQueryProj,
    kv_a_proj: LinearProj,
    kv_a_norm: LayerNorm,
    kv_b_proj: LinearProj,
    kv_lora_rank: usize,
    qk_nope_dim: usize,
    qk_rope_dim: usize,
    v_head_dim: usize,
}

impl MlaProj {
    fn project(
        &self,
        norm_x: &Tensor,
        head_count: usize,
        index_pos: usize,
        rope_is_neox: bool,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (b_sz, seq_len, _) = norm_x.dims3()?;
        let q = match &self.q_proj {
            MlaQueryProj::Direct(proj) => proj.forward(norm_x)?,
            MlaQueryProj::Lora { q_a_proj, q_a_norm, q_b_proj } => {
                let q_a = q_a_proj.forward(norm_x)?;
                let q_a = q_a_norm.forward(&q_a)?;
                q_b_proj.forward(&q_a)?
            }
        };
        let q_head_dim = self.qk_nope_dim + self.qk_rope_dim;
        let q = q
            .reshape((b_sz, seq_len, head_count, q_head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let q_nope = q.narrow(3, 0, self.qk_nope_dim)?;
        let q_pe = q.narrow(3, self.qk_nope_dim, self.qk_rope_dim)?;
        let q_pe = apply_rotary_emb(&q_pe, cos, sin, index_pos, rope_is_neox)?;
        let q = Tensor::cat(&[&q_nope, &q_pe], 3)?;

        let kv_a = self.kv_a_proj.forward(norm_x)?;
        let compressed_kv = kv_a.narrow(2, 0, self.kv_lora_rank)?.contiguous()?;
        let k_pe = kv_a
            .narrow(2, self.kv_lora_rank, self.qk_rope_dim)?
            .reshape((b_sz, seq_len, 1, self.qk_rope_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k_pe = apply_rotary_emb(&k_pe, cos, sin, index_pos, rope_is_neox)?;
        let k_pe = k_pe
            .broadcast_as((b_sz, head_count, seq_len, self.qk_rope_dim))?
            .contiguous()?;

        let compressed_kv = self.kv_a_norm.forward(&compressed_kv)?;
        let kv = self
            .kv_b_proj
            .forward(&compressed_kv)?
            .reshape((b_sz, seq_len, head_count, self.qk_nope_dim + self.v_head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k_nope = kv.narrow(3, 0, self.qk_nope_dim)?;
        let v = kv.narrow(3, self.qk_nope_dim, self.v_head_dim)?.contiguous()?;
        let k = Tensor::cat(&[&k_nope, &k_pe], 3)?;

        Ok((q, k, v))
    }
}

enum FfnProj {
    Separate {
        w1: LinearProj,
        w2: LinearProj,
        w3: LinearProj,
        use_gelu: bool,
    },
    FusedGateUp {
        up: LinearProj,
        down: LinearProj,
    },
    Moe(MoeFfn),
}

struct MoeFfn {
    gate_inp: LinearProj,
    gate_exps: Tensor,
    up_exps: Tensor,
    down_exps: Tensor,
    shared_expert: Option<(LinearProj, LinearProj, LinearProj)>,
    top_k: usize,
}

impl MoeFfn {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b_sz, seq_len, hidden) = x.dims3()?;
        let n_tokens = b_sz * seq_len;
        let x_flat = x.reshape((n_tokens, hidden))?;

        let router_logits = self.gate_inp.forward(&x_flat)?.to_dtype(DType::F32)?;
        let probs = candle_nn::ops::softmax_last_dim(&router_logits)?;
        let probs_vec = probs.to_vec2::<f32>()?;

        let mut token_outputs = Vec::with_capacity(n_tokens);
        for (t, row) in probs_vec.iter().enumerate() {
            let mut indexed: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
            indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
            indexed.truncate(self.top_k);

            let weight_sum: f32 = indexed.iter().map(|(_, w)| *w).sum::<f32>().max(1e-9);
            let x_tok = x_flat.i(t..t + 1)?;
            let mut acc = Tensor::zeros((1, hidden), x.dtype(), x.device())?;

            for (exp_idx, raw_w) in indexed {
                let weight = (raw_w / weight_sum) as f64;
                let g_w = self.gate_exps.i(exp_idx)?;
                let u_w = self.up_exps.i(exp_idx)?;
                let d_w = self.down_exps.i(exp_idx)?;

                let gate = x_tok.matmul(&g_w.t()?)?;
                let up = x_tok.matmul(&u_w.t()?)?;
                let act = candle_nn::ops::silu(&gate)?.broadcast_mul(&up)?;
                let exp_out = act.matmul(&d_w.t()?)?;
                acc = (acc + (exp_out * weight)?)?;
            }
            token_outputs.push(acc);
        }

        let mut out = Tensor::cat(&token_outputs, 0)?;
        if let Some((sg, su, sd)) = &self.shared_expert {
            let gate = sg.forward(&x_flat)?;
            let up = su.forward(&x_flat)?;
            let act = candle_nn::ops::silu(&gate)?.broadcast_mul(&up)?;
            let shared_out = sd.forward(&act)?;
            out = (out + shared_out)?;
        }

        out.reshape((b_sz, seq_len, hidden))
    }
}

/// Transient weights for a single transformer block loaded on-demand from mmap.
pub struct StreamingLayerWeights {
    qkv: QkvProj,
    attention_wo: LinearProj,
    attention_norm: LayerNorm,
    post_attention_norm: Option<LayerNorm>,
    q_norm: Option<LayerNorm>,
    k_norm: Option<LayerNorm>,
    ffn: FfnProj,
    ffn_norm: LayerNorm,
    post_ffn_norm: Option<LayerNorm>,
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
        attn_scale: f64,
        attn_logit_softcapping: Option<f64>,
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
                let mut qkv = LinearProj::forward_batch(&[wq, wk, wv], &norm_x)?;
                let mut v = qkv.pop().expect("v projection");
                let mut k = qkv.pop().expect("k projection");
                let mut q = qkv.pop().expect("q projection");
                if let Some(bias) = bq {
                    q = q.broadcast_add(bias)?;
                }
                if let Some(bias) = bk {
                    k = k.broadcast_add(bias)?;
                }
                if let Some(bias) = bv {
                    v = v.broadcast_add(bias)?;
                }
                let mut q = q
                    .reshape((b_sz, seq_len, head_count, head_dim))?
                    .transpose(1, 2)?
                    .contiguous()?;
                let mut k = k
                    .reshape((b_sz, seq_len, head_count_kv, head_dim))?
                    .transpose(1, 2)?
                    .contiguous()?;
                let v = v
                    .reshape((b_sz, seq_len, head_count_kv, head_dim))?
                    .transpose(1, 2)?
                    .contiguous()?;

                if let Some(q_norm) = &self.q_norm {
                    q = q_norm.forward(&q)?;
                }
                if let Some(k_norm) = &self.k_norm {
                    k = k_norm.forward(&k)?;
                }

                let q = apply_rotary_emb(&q, cos, sin, index_pos, rope_is_neox)?;
                let k = apply_rotary_emb(&k, cos, sin, index_pos, rope_is_neox)?;
                (q, k, v)
            }
            QkvProj::Fused(qkv_proj) => {
                let qkv = qkv_proj.forward(&norm_x)?;
                let q_dim = head_count * head_dim;
                let kv_dim = head_count_kv * head_dim;
                let q = qkv.narrow(2, 0, q_dim)?;
                let k = qkv.narrow(2, q_dim, kv_dim)?;
                let v = qkv.narrow(2, q_dim + kv_dim, kv_dim)?;
                let q = q
                    .reshape((b_sz, seq_len, head_count, head_dim))?
                    .transpose(1, 2)?
                    .contiguous()?;
                let k = k
                    .reshape((b_sz, seq_len, head_count_kv, head_dim))?
                    .transpose(1, 2)?
                    .contiguous()?;
                let v = v
                    .reshape((b_sz, seq_len, head_count_kv, head_dim))?
                    .transpose(1, 2)?
                    .contiguous()?;
                let q = apply_rotary_emb(&q, cos, sin, index_pos, rope_is_neox)?;
                let k = apply_rotary_emb(&k, cos, sin, index_pos, rope_is_neox)?;
                (q, k, v)
            }
            QkvProj::Mla(mla) => mla.project(
                &norm_x,
                head_count,
                index_pos,
                rope_is_neox,
                cos,
                sin,
            )?,
        };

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

        let k = if k.dim(1)? == head_count {
            k
        } else {
            repeat_kv(k, head_count / head_count_kv)?
        };
        let v = if v.dim(1)? == head_count {
            v
        } else {
            repeat_kv(v, head_count / head_count_kv)?
        };

        let mut att = (q.matmul(&k.t()?)? / attn_scale)?;
        if let Some(cap) = attn_logit_softcapping {
            att = ((att / cap)?.tanh()? * cap)?;
        }
        let att = match mask {
            None => att,
            Some(mask) => {
                let mask = mask.broadcast_as(att.shape())?;
                masked_fill(&att, &mask, neg_inf)?
            }
        };
        let att = candle_nn::ops::softmax_last_dim(&att)?;
        let y = att.matmul(&v.contiguous()?)?;
        let v_dim = y.dim(3)?;
        let y = y
            .transpose(1, 2)?
            .reshape((b_sz, seq_len, head_count * v_dim))?;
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
                let mut gu = LinearProj::forward_batch(&[w1, w3], &ffn_in)?;
                let up = gu.pop().expect("up projection");
                let gate = gu.pop().expect("gate projection");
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
            FfnProj::Moe(moe) => moe.forward(&ffn_in)?,
        };
        if let Some(post_norm) = &self.post_ffn_norm {
            y = post_norm.forward(&y)?;
        }
        y + residual
    }
}

struct CachedLayer {
    block: StreamingLayerWeights,
    is_wgpu: bool,
}

/// Zero-copy, layer-by-layer streaming model for all supported GGUF architectures
/// (Llama, Qwen2, Qwen3, DeepSeek distillations, Phi-3/4, and Gemma 1/2/3).
///
/// Loads transformer blocks from `mmap` on demand and caches active layers
/// across prefill chunks and decode steps, releasing them when generation ends.
pub struct StreamingLlamaWeights {
    mmap: Arc<memmap2::Mmap>,
    content: Arc<gguf_file::Content>,
    arch: StreamingArch,
    zero_centered_norm: bool,
    tok_embeddings: candle_nn::Embedding,
    embedding_scale: Option<f64>,
    norm: LayerNorm,
    output: LinearProj,
    #[cfg(feature = "wgpu")]
    wgpu_ctx: Option<Arc<crate::wgpu_backend::WgpuContext>>,
    block_count: usize,
    context_length: usize,
    head_dim: usize,
    head_count: usize,
    head_count_kv: usize,
    rope_dim: usize,
    rope_freq_base: f32,
    rope_freq_base_local: Option<f32>,
    attn_scale: f64,
    attn_logit_softcapping: Option<f64>,
    final_logit_softcapping: Option<f64>,
    sliding_window_pattern: Option<usize>,
    expert_used_count: usize,
    kv_lora_rank: usize,
    qk_nope_dim: usize,
    qk_rope_dim: usize,
    v_head_dim: usize,
    rope_is_neox: bool,
    rms_norm_eps: f64,
    cos: Tensor,
    sin: Tensor,
    cos_local: Option<Tensor>,
    sin_local: Option<Tensor>,
    neg_inf: Tensor,
    device: Device,
    kv_caches: Vec<Option<(Tensor, Tensor)>>,
    layer_cache: Vec<Option<CachedLayer>>,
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
        // GGUF converters (llama.cpp) already add +1.0 to Gemma/Gemma2/Gemma3 norm weights.
        // Adding +1.0 again at runtime corrupts activations and causes gibberish output.
        let zero_centered_norm = false;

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
        let context_length = md_get("context_length")
            .and_then(|v| v.to_u32())
            .map(|v| v as usize)
            .unwrap_or(INITIAL_ROPE_LEN)
            .max(1);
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

        let attn_scale = md_get("attention.query_pre_attn_scalar")
            .and_then(|v| v.to_f32())
            .map(|v| (v as f64).sqrt())
            .unwrap_or_else(|_| (head_dim as f64).sqrt());
        let attn_logit_softcapping = md_get("attn_logit_softcapping")
            .and_then(|v| v.to_f32())
            .ok()
            .map(|v| v as f64);
        let final_logit_softcapping = md_get("final_logit_softcapping")
            .and_then(|v| v.to_f32())
            .ok()
            .map(|v| v as f64);

        let has_sliding_window = md_get("attention.sliding_window").is_ok();
        let sliding_window_pattern = if raw_arch == "gemma3" && has_sliding_window {
            Some(6)
        } else {
            None
        };
        let expert_used_count = md_get("expert_used_count")
            .and_then(|v| v.to_u32())
            .map(|v| v as usize)
            .unwrap_or(2);
        let kv_lora_rank = md_get("attention.kv_lora_rank")
            .and_then(|v| v.to_u32())
            .map(|v| v as usize)
            .unwrap_or(512);
        let qk_rope_dim = rope_dim;
        let qk_nope_dim = md_get("attention.key_length_nope")
            .and_then(|v| v.to_u32())
            .map(|v| v as usize)
            .unwrap_or_else(|_| head_dim.saturating_sub(qk_rope_dim));
        let v_head_dim = md_get("attention.value_length")
            .and_then(|v| v.to_u32())
            .map(|v| v as usize)
            .unwrap_or(head_dim);
        let initial_rope_len = context_length.clamp(1, INITIAL_ROPE_LEN);
        let rope_freq_base_local = if sliding_window_pattern.is_some() {
            Some(
                md_get("rope.local_freq_base")
                    .or_else(|_| md_get("rope.freq_base_local"))
                    .and_then(|v| v.to_f32())
                    .unwrap_or(10000f32),
            )
        } else {
            None
        };
        let (cos_local, sin_local) = if let Some(local_base) = rope_freq_base_local {
            let (cl, sl) = precomput_freqs_cis(rope_dim, local_base, initial_rope_len, device)?;
            (Some(cl), Some(sl))
        } else {
            (None, None)
        };

        let rope_is_neox = matches!(
            arch,
            StreamingArch::Qwen2
                | StreamingArch::Qwen3
                | StreamingArch::Phi3
                | StreamingArch::Gemma
        );

        let (cos, sin) = precomput_freqs_cis(rope_dim, rope_freq_base, initial_rope_len, device)?;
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

        let norm = LayerNorm::from_qtensor(
            content.tensor(&mut cursor, "output_norm.weight", device)?,
            rms_norm_eps,
            device,
            zero_centered_norm,
        )?;

        #[cfg(feature = "wgpu")]
        let wgpu_ctx = if device.is_cpu() {
            crate::wgpu_backend::WgpuContext::global()
        } else {
            None
        };

        let output_qt = match content.tensor(&mut cursor, "output.weight", device) {
            Ok(tensor) => tensor,
            Err(_) => tok_embeddings_q,
        };
        let output = LinearProj::from_qtensor(output_qt)?;

        let kv_caches = vec![None; block_count];
        let layer_cache = (0..block_count).map(|_| None).collect();

        Ok(Self {
            mmap,
            content: Arc::new(content),
            arch,
            zero_centered_norm,
            tok_embeddings,
            embedding_scale,
            norm,
            output,
            #[cfg(feature = "wgpu")]
            wgpu_ctx,
            block_count,
            context_length,
            head_dim,
            head_count,
            head_count_kv,
            rope_dim,
            rope_freq_base,
            rope_freq_base_local,
            attn_scale,
            attn_logit_softcapping,
            final_logit_softcapping,
            sliding_window_pattern,
            expert_used_count,
            kv_lora_rank,
            qk_nope_dim,
            qk_rope_dim,
            v_head_dim,
            rope_is_neox,
            rms_norm_eps,
            cos,
            sin,
            cos_local,
            sin_local,
            neg_inf,
            device: device.clone(),
            kv_caches,
            layer_cache,
            masks: HashMap::new(),
        })
    }

    fn load_optional_tensor(&self, cursor: &mut Cursor<&[u8]>, name: &str) -> Option<Tensor> {
        self.content
            .tensor(cursor, name, &self.device)
            .ok()
            .and_then(|qt| qt.dequantize(&self.device).ok())
    }

    fn load_optional_norm(&self, cursor: &mut Cursor<&[u8]>, name: &str) -> Option<LayerNorm> {
        self.content
            .tensor(cursor, name, &self.device)
            .ok()
            .and_then(|qt| {
                LayerNorm::from_qtensor(qt, self.rms_norm_eps, &self.device, self.zero_centered_norm)
                    .ok()
            })
    }

    fn make_linear_for_step(&self, qt: QTensor, use_wgpu: bool) -> Result<LinearProj> {
        #[cfg(feature = "wgpu")]
        if use_wgpu {
            return LinearProj::from_qtensor_with_wgpu(qt, self.wgpu_ctx.as_ref());
        }
        let _ = use_wgpu;
        LinearProj::from_qtensor(qt)
    }

    /// Loads the weights for a single transformer block `layer_idx` from the mmap.
    pub fn load_layer(&self, layer_idx: usize) -> Result<StreamingLayerWeights> {
        self.load_layer_for_step(layer_idx, true)
    }

    fn load_layer_for_step(
        &self,
        layer_idx: usize,
        use_wgpu: bool,
    ) -> Result<StreamingLayerWeights> {
        let make_linear = |qt: QTensor| self.make_linear_for_step(qt, use_wgpu);
        let prefix = format!("blk.{layer_idx}");
        let mut cursor = Cursor::new(&self.mmap[..]);

        let qkv = if self.arch == StreamingArch::Phi3 {
            let qkv_w = make_linear(
                self.content
                    .tensor(&mut cursor, &format!("{prefix}.attn_qkv.weight"), &self.device)?,
            )?;
            QkvProj::Fused(qkv_w)
        } else if self.arch == StreamingArch::Deepseek2 {
            let q_proj = if let Ok(q_a_qt) = self.content.tensor(
                &mut cursor,
                &format!("{prefix}.attn_q_a.weight"),
                &self.device,
            ) {
                let q_a_proj = make_linear(q_a_qt)?;
                let q_a_norm = LayerNorm::from_qtensor(
                    self.content.tensor(
                        &mut cursor,
                        &format!("{prefix}.attn_q_a_norm.weight"),
                        &self.device,
                    )?,
                    self.rms_norm_eps,
                    &self.device,
                    false,
                )?;
                let q_b_proj = make_linear(self.content.tensor(
                    &mut cursor,
                    &format!("{prefix}.attn_q_b.weight"),
                    &self.device,
                )?)?;
                MlaQueryProj::Lora {
                    q_a_proj,
                    q_a_norm,
                    q_b_proj,
                }
            } else {
                let q_w = make_linear(self.content.tensor(
                    &mut cursor,
                    &format!("{prefix}.attn_q.weight"),
                    &self.device,
                )?)?;
                MlaQueryProj::Direct(q_w)
            };

            let kv_a_proj = make_linear(self.content.tensor(
                &mut cursor,
                &format!("{prefix}.attn_kv_a_mqa.weight"),
                &self.device,
            )?)?;
            let kv_a_norm = LayerNorm::from_qtensor(
                self.content.tensor(
                    &mut cursor,
                    &format!("{prefix}.attn_kv_a_norm.weight"),
                    &self.device,
                )?,
                self.rms_norm_eps,
                &self.device,
                false,
            )?;
            let kv_b_proj = make_linear(self.content.tensor(
                &mut cursor,
                &format!("{prefix}.attn_kv_b.weight"),
                &self.device,
            )?)?;

            QkvProj::Mla(MlaProj {
                q_proj,
                kv_a_proj,
                kv_a_norm,
                kv_b_proj,
                kv_lora_rank: self.kv_lora_rank,
                qk_nope_dim: self.qk_nope_dim,
                qk_rope_dim: self.qk_rope_dim,
                v_head_dim: self.v_head_dim,
            })
        } else {
            let wq = make_linear(
                self.content
                    .tensor(&mut cursor, &format!("{prefix}.attn_q.weight"), &self.device)?,
            )?;
            let wk = make_linear(
                self.content
                    .tensor(&mut cursor, &format!("{prefix}.attn_k.weight"), &self.device)?,
            )?;
            let wv = make_linear(
                self.content
                    .tensor(&mut cursor, &format!("{prefix}.attn_v.weight"), &self.device)?,
            )?;
            let (bq, bk, bv) = if matches!(self.arch, StreamingArch::Qwen2 | StreamingArch::Glm4) {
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

        let attention_wo = make_linear(
            self.content
                .tensor(&mut cursor, &format!("{prefix}.attn_output.weight"), &self.device)?,
        )?;
        let attention_norm = LayerNorm::from_qtensor(
            self.content
                .tensor(&mut cursor, &format!("{prefix}.attn_norm.weight"), &self.device)?,
            self.rms_norm_eps,
            &self.device,
            self.zero_centered_norm,
        )?;
        let post_attention_norm = if matches!(self.arch, StreamingArch::Gemma | StreamingArch::Glm4) {
            self.load_optional_norm(&mut cursor, &format!("{prefix}.post_attention_norm.weight"))
        } else {
            None
        };
        let (q_norm, k_norm) = if matches!(self.arch, StreamingArch::Gemma | StreamingArch::Qwen3) {
            (
                self.load_optional_norm(&mut cursor, &format!("{prefix}.attn_q_norm.weight")),
                self.load_optional_norm(&mut cursor, &format!("{prefix}.attn_k_norm.weight")),
            )
        } else {
            (None, None)
        };

        let ffn = if let Ok(gate_inp_qt) =
            self.content
                .tensor(&mut cursor, &format!("{prefix}.ffn_gate_inp.weight"), &self.device)
        {
            let gate_inp = make_linear(gate_inp_qt)?;
            let gate_exps = self
                .content
                .tensor(&mut cursor, &format!("{prefix}.ffn_gate_exps.weight"), &self.device)?
                .dequantize(&self.device)?;
            let up_exps = self
                .content
                .tensor(&mut cursor, &format!("{prefix}.ffn_up_exps.weight"), &self.device)?
                .dequantize(&self.device)?;
            let down_exps = self
                .content
                .tensor(&mut cursor, &format!("{prefix}.ffn_down_exps.weight"), &self.device)?
                .dequantize(&self.device)?;

            let shared_expert = if let (Ok(sg), Ok(su), Ok(sd)) = (
                self.content
                    .tensor(&mut cursor, &format!("{prefix}.ffn_gate_shexp.weight"), &self.device),
                self.content
                    .tensor(&mut cursor, &format!("{prefix}.ffn_up_shexp.weight"), &self.device),
                self.content
                    .tensor(&mut cursor, &format!("{prefix}.ffn_down_shexp.weight"), &self.device),
            ) {
                Some((
                    make_linear(sg)?,
                    make_linear(su)?,
                    make_linear(sd)?,
                ))
            } else {
                None
            };

            FfnProj::Moe(MoeFfn {
                gate_inp,
                gate_exps,
                up_exps,
                down_exps,
                shared_expert,
                top_k: self.expert_used_count,
            })
        } else if self.arch == StreamingArch::Phi3
            || (self.arch == StreamingArch::Glm4
                && self
                    .content
                    .tensor(&mut cursor, &format!("{prefix}.ffn_gate.weight"), &self.device)
                    .is_err())
        {
            let up = make_linear(
                self.content
                    .tensor(&mut cursor, &format!("{prefix}.ffn_up.weight"), &self.device)?,
            )?;
            let down = make_linear(
                self.content
                    .tensor(&mut cursor, &format!("{prefix}.ffn_down.weight"), &self.device)?,
            )?;
            FfnProj::FusedGateUp { up, down }
        } else {
            let w1 = make_linear(
                self.content
                    .tensor(&mut cursor, &format!("{prefix}.ffn_gate.weight"), &self.device)?,
            )?;
            let w2 = make_linear(
                self.content
                    .tensor(&mut cursor, &format!("{prefix}.ffn_down.weight"), &self.device)?,
            )?;
            let w3 = make_linear(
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

        let ffn_norm = LayerNorm::from_qtensor(
            self.content
                .tensor(&mut cursor, &format!("{prefix}.ffn_norm.weight"), &self.device)?,
            self.rms_norm_eps,
            &self.device,
            self.zero_centered_norm,
        )?;
        let post_ffn_norm = if matches!(self.arch, StreamingArch::Gemma | StreamingArch::Glm4) {
            self.load_optional_norm(&mut cursor, &format!("{prefix}.post_ffw_norm.weight"))
        } else {
            None
        };

        Ok(StreamingLayerWeights {
            qkv,
            attention_wo,
            attention_norm,
            post_attention_norm,
            q_norm,
            k_norm,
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

    /// Clears all per-layer KV caches, cached transformer blocks, and attention masks.
    pub fn clear_cache(&mut self) {
        for cache in self.kv_caches.iter_mut() {
            *cache = None;
        }
        for layer in self.layer_cache.iter_mut() {
            *layer = None;
        }
        self.masks.clear();
    }

    fn available_ram_mb() -> Option<u64> {
        #[cfg(target_os = "linux")]
        {
            let content = std::fs::read_to_string("/proc/meminfo").ok()?;
            for line in content.lines() {
                if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
                    return Some(kb / 1024);
                }
            }
            None
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }

    /// Evicts only finished/unused cached layers when available RAM drops below a safe floor.
    fn evict_unused_layers_if_low_mem(&mut self, active_layer: usize) {
        const LOW_RAM_MB: u64 = 256;
        const TARGET_RAM_MB: u64 = 384;

        let Some(avail) = Self::available_ram_mb() else {
            return;
        };
        if avail >= LOW_RAM_MB {
            return;
        }

        // First evict layers that already finished executing in the current forward pass
        for idx in 0..active_layer {
            if self.layer_cache[idx].take().is_some()
                && Self::available_ram_mb().is_some_and(|mb| mb >= TARGET_RAM_MB)
            {
                return;
            }
        }

        // If still under pressure, evict any remaining non-active cached layers
        for idx in (active_layer + 1)..self.layer_cache.len() {
            if self.layer_cache[idx].take().is_some()
                && Self::available_ram_mb().is_some_and(|mb| mb >= TARGET_RAM_MB)
            {
                return;
            }
        }
    }

    fn should_keep_layer_cached() -> bool {
        Self::available_ram_mb().is_none_or(|mb| mb >= 128)
    }

    /// Returns the native context window length reported by the GGUF metadata.
    pub fn context_length(&self) -> usize {
        self.context_length
    }

    fn ensure_rope_capacity(&mut self, required_len: usize) -> Result<()> {
        let current_len = self.cos.dim(0)?;
        if required_len <= current_len {
            return Ok(());
        }
        let target_len = required_len
            .next_power_of_two()
            .min(self.context_length)
            .max(required_len);
        let (cos, sin) =
            precomput_freqs_cis(self.rope_dim, self.rope_freq_base, target_len, &self.device)?;
        self.cos = cos;
        self.sin = sin;
        if let Some(local_base) = self.rope_freq_base_local {
            let (cl, sl) =
                precomput_freqs_cis(self.rope_dim, local_base, target_len, &self.device)?;
            self.cos_local = Some(cl);
            self.sin_local = Some(sl);
        }
        Ok(())
    }

    /// Runs a full forward pass, streaming each transformer block one at a time.
    pub fn forward(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (_b_sz, seq_len) = x.dims2()?;
        self.ensure_rope_capacity(index_pos + seq_len)?;
        let mask = if seq_len == 1 {
            None
        } else {
            Some(self.mask(seq_len, index_pos, x.device())?)
        };

        let mut layer_in = self.tok_embeddings.forward(x)?;
        if let Some(scale) = self.embedding_scale {
            layer_in = (layer_in * scale)?;
        }

        let use_wgpu = seq_len > 1;
        for layer_idx in 0..self.block_count {
            // Reuse cached layer across prefill chunks and decode steps; only load on miss or backend switch
            let mut cached = self.layer_cache[layer_idx].take();
            let needs_load = cached
                .as_ref()
                .is_none_or(|entry| entry.is_wgpu != use_wgpu);
            if needs_load {
                drop(cached);
                self.evict_unused_layers_if_low_mem(layer_idx);
                let block = self.load_layer_for_step(layer_idx, use_wgpu)?;
                cached = Some(CachedLayer {
                    block,
                    is_wgpu: use_wgpu,
                });
            }
            let entry = cached.as_ref().expect("layer must be loaded");
            let mut kv = self.kv_caches[layer_idx].take();

            let is_global = self
                .sliding_window_pattern
                .is_none_or(|p| (layer_idx + 1) % p == 0);
            let (cos, sin) = match (&self.cos_local, &self.sin_local) {
                (Some(cl), Some(sl)) if !is_global => (cl, sl),
                _ => (&self.cos, &self.sin),
            };

            let out = entry.block.forward(
                &layer_in,
                mask.as_ref(),
                index_pos,
                self.head_count,
                self.head_count_kv,
                self.head_dim,
                self.attn_scale,
                self.attn_logit_softcapping,
                self.rope_is_neox,
                cos,
                sin,
                &self.neg_inf,
                &mut kv,
            )?;

            // Store back the KV cache and keep the layer cached until generation ends
            self.kv_caches[layer_idx] = kv;
            layer_in = out;

            if Self::should_keep_layer_cached() {
                self.layer_cache[layer_idx] = cached;
            }
        }

        let x = self.norm.forward(&layer_in)?;
        let x = x.i((.., seq_len - 1, ..))?;
        let mut logits = self.output.forward(&x)?;
        if let Some(cap) = self.final_logit_softcapping {
            logits = ((logits / cap)?.tanh()? * cap)?;
        }
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_streaming_arch_mapping() {
        assert_eq!(StreamingArch::from_gguf_arch("llama"), StreamingArch::Llama);
        assert_eq!(StreamingArch::from_gguf_arch("qwen2"), StreamingArch::Qwen2);
        assert_eq!(StreamingArch::from_gguf_arch("qwen3"), StreamingArch::Qwen3);
        assert_eq!(StreamingArch::from_gguf_arch("phi3"), StreamingArch::Phi3);
        assert_eq!(StreamingArch::from_gguf_arch("phi4"), StreamingArch::Phi3);
        assert_eq!(StreamingArch::from_gguf_arch("gemma"), StreamingArch::Gemma);
        assert_eq!(StreamingArch::from_gguf_arch("gemma2"), StreamingArch::Gemma);
        assert_eq!(StreamingArch::from_gguf_arch("gemma3"), StreamingArch::Gemma);
        assert_eq!(StreamingArch::from_gguf_arch("glm4"), StreamingArch::Glm4);
        assert_eq!(StreamingArch::from_gguf_arch("glm4moe"), StreamingArch::Glm4);
        assert_eq!(StreamingArch::from_gguf_arch("qwen3moe"), StreamingArch::Qwen3);
        assert_eq!(StreamingArch::from_gguf_arch("deepseek2"), StreamingArch::Deepseek2);
        assert_eq!(StreamingArch::from_gguf_arch("deepseek"), StreamingArch::Llama);
    }

    #[test]
    fn test_mla_projection_shapes() -> Result<()> {
        let dev = Device::Cpu;
        let hidden = 8;
        let heads = 2;
        let kv_lora_rank = 4;
        let qk_nope_dim = 2;
        let qk_rope_dim = 2;
        let v_head_dim = 3;

        let q_w = Tensor::ones((heads * (qk_nope_dim + qk_rope_dim), hidden), DType::F32, &dev)?;
        let kv_a_w = Tensor::ones((kv_lora_rank + qk_rope_dim, hidden), DType::F32, &dev)?;
        let kv_b_w = Tensor::ones((heads * (qk_nope_dim + v_head_dim), kv_lora_rank), DType::F32, &dev)?;
        let norm_w = Tensor::ones((kv_lora_rank,), DType::F32, &dev)?;

        let mla = MlaProj {
            q_proj: MlaQueryProj::Direct(LinearProj::Candle(QMatMul::from_qtensor(
                QTensor::quantize(&q_w, candle_core::quantized::GgmlDType::F32)?,
            )?)),
            kv_a_proj: LinearProj::Candle(QMatMul::from_qtensor(QTensor::quantize(
                &kv_a_w,
                candle_core::quantized::GgmlDType::F32,
            )?)?),
            kv_a_norm: LayerNorm::ZeroCentered {
                weight: norm_w,
                eps: 1e-6,
            },
            kv_b_proj: LinearProj::Candle(QMatMul::from_qtensor(QTensor::quantize(
                &kv_b_w,
                candle_core::quantized::GgmlDType::F32,
            )?)?),
            kv_lora_rank,
            qk_nope_dim,
            qk_rope_dim,
            v_head_dim,
        };

        let (cos, sin) = precomput_freqs_cis(qk_rope_dim, 10000.0, 64, &dev)?;
        let x = Tensor::ones((1, 2, hidden), DType::F32, &dev)?;
        let (q, k, v) = mla.project(&x, heads, 0, false, &cos, &sin)?;
        assert_eq!(q.dims4()?, (1, heads, 2, qk_nope_dim + qk_rope_dim));
        assert_eq!(k.dims4()?, (1, heads, 2, qk_nope_dim + qk_rope_dim));
        assert_eq!(v.dims4()?, (1, heads, 2, v_head_dim));
        Ok(())
    }

    #[test]
    fn test_moe_ffn_forward_routes_top_k() -> Result<()> {
        let dev = Device::Cpu;
        let hidden = 4;
        let interm = 2;
        let num_experts = 2;

        let router_t = Tensor::new(&[[10.0f32, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], &dev)?;
        let gate_inp = LinearProj::Candle(QMatMul::from_qtensor(QTensor::quantize(
            &router_t,
            candle_core::quantized::GgmlDType::F32,
        )?)?);

        let gate_exps = Tensor::ones((num_experts, interm, hidden), DType::F32, &dev)?;
        let up_exps = Tensor::ones((num_experts, interm, hidden), DType::F32, &dev)?;
        let down_exps = Tensor::ones((num_experts, hidden, interm), DType::F32, &dev)?;

        let moe = MoeFfn {
            gate_inp,
            gate_exps,
            up_exps,
            down_exps,
            shared_expert: None,
            top_k: 1,
        };

        let x = Tensor::ones((1, 2, hidden), DType::F32, &dev)?;
        let out = moe.forward(&x)?;
        assert_eq!(out.dims3()?, (1, 2, hidden));
        Ok(())
    }

    #[test]
    fn test_zero_centered_rmsnorm_adds_one() -> Result<()> {
        let dev = Device::Cpu;
        // Weight = 0.0 -> zero-centered scale should be 1.0 + 0.0 = 1.0 (identity)
        let weight = Tensor::zeros((4,), DType::F32, &dev)?;
        let norm = LayerNorm::ZeroCentered {
            weight: (weight + 1.0)?,
            eps: 1e-6,
        };
        let x = Tensor::new(&[[[1.0f32, 1.0, 1.0, 1.0]]], &dev)?;
        let out = norm.forward(&x)?;
        let vals = out.flatten_all()?.to_vec1::<f32>()?;
        for v in vals {
            assert!((v - 1.0).abs() < 1e-5);
        }
        Ok(())
    }
}
