use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use once_cell::sync::OnceCell;
use std::sync::Arc;
use wgpu::util::DeviceExt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum QuantFormat {
    Q4_0 = 0,
    Q8_0 = 1,
    Q4K = 2,
}

const MATMUL_NT_WGSL: &str = r#"
struct Params {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> c: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.y;
    let col = gid.x;
    if (row >= params.m || col >= params.n) {
        return;
    }

    var acc: f32 = 0.0;
    let a_base = row * params.k;
    let b_base = col * params.k;
    for (var i: u32 = 0u; i < params.k; i = i + 1u) {
        acc = acc + a[a_base + i] * b[b_base + i];
    }
    c[row * params.n + col] = acc;
}
"#;

const MATMUL_QUANT_WGSL: &str = r#"
struct QuantParams {
    m: u32,
    n: u32,
    k: u32,
    fmt: u32,
};

@group(0) @binding(0) var<uniform> params: QuantParams;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<u32>;
@group(0) @binding(3) var<storage, read_write> c: array<f32>;

fn read_u8(byte_off: u32) -> u32 {
    let word = b[byte_off >> 2u];
    let shift = (byte_off & 3u) * 8u;
    return (word >> shift) & 0xFFu;
}

fn read_u16(byte_off: u32) -> u32 {
    let lo = read_u8(byte_off);
    let hi = read_u8(byte_off + 1u);
    return lo | (hi << 8u);
}

fn read_f16(byte_off: u32) -> f32 {
    return unpack2x16float(read_u16(byte_off)).x;
}

fn read_i8(byte_off: u32) -> f32 {
    let u = read_u8(byte_off);
    return f32(select(i32(u), i32(u) - 256, u >= 128u));
}

fn q4k_scale_min(j: u32, scales_off: u32) -> vec2<f32> {
    if (j < 4u) {
        let d = read_u8(scales_off + j) & 63u;
        let m = read_u8(scales_off + j + 4u) & 63u;
        return vec2<f32>(f32(d), f32(m));
    } else {
        let q_j4 = read_u8(scales_off + j + 4u);
        let q_jm4 = read_u8(scales_off + j - 4u);
        let q_j = read_u8(scales_off + j);
        let d = (q_j4 & 0xFu) | ((q_jm4 >> 6u) << 4u);
        let m = (q_j4 >> 4u) | ((q_j >> 6u) << 4u);
        return vec2<f32>(f32(d), f32(m));
    }
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.y;
    let col = gid.x;
    if (row >= params.m || col >= params.n) {
        return;
    }

    var acc: f32 = 0.0;
    let a_base = row * params.k;

    if (params.fmt == 0u) {
        // Q4_0: 18 bytes per 32 elements (f16 d + 16x u8 nibbles)
        let blocks_per_row = params.k / 32u;
        for (var blk: u32 = 0u; blk < blocks_per_row; blk = blk + 1u) {
            let base = (col * blocks_per_row + blk) * 18u;
            let d = read_f16(base);
            let a_blk = a_base + blk * 32u;
            for (var j: u32 = 0u; j < 16u; j = j + 1u) {
                let q = read_u8(base + 2u + j);
                let x0 = f32(i32(q & 0xFu) - 8) * d;
                let x1 = f32(i32(q >> 4u) - 8) * d;
                acc = acc + a[a_blk + j] * x0 + a[a_blk + j + 16u] * x1;
            }
        }
    } else if (params.fmt == 1u) {
        // Q8_0: 34 bytes per 32 elements (f16 d + 32x i8)
        let blocks_per_row = params.k / 32u;
        for (var blk: u32 = 0u; blk < blocks_per_row; blk = blk + 1u) {
            let base = (col * blocks_per_row + blk) * 34u;
            let d = read_f16(base);
            let a_blk = a_base + blk * 32u;
            for (var j: u32 = 0u; j < 32u; j = j + 1u) {
                acc = acc + a[a_blk + j] * (read_i8(base + 2u + j) * d);
            }
        }
    } else {
        // Q4_K: 144 bytes per 256 elements (f16 d + f16 dmin + 12B scales + 128B qs)
        let blocks_per_row = params.k / 256u;
        for (var blk: u32 = 0u; blk < blocks_per_row; blk = blk + 1u) {
            let base = (col * blocks_per_row + blk) * 144u;
            let d = read_f16(base);
            let dmin = read_f16(base + 2u);
            let scales_off = base + 4u;
            let qs_off = base + 16u;
            let a_blk = a_base + blk * 256u;

            for (var sub: u32 = 0u; sub < 4u; sub = sub + 1u) {
                let sm1 = q4k_scale_min(sub * 2u, scales_off);
                let sm2 = q4k_scale_min(sub * 2u + 1u, scales_off);
                let d1 = d * sm1.x;
                let m1 = dmin * sm1.y;
                let d2 = d * sm2.x;
                let m2 = dmin * sm2.y;
                let q_sub = qs_off + sub * 32u;
                let a_sub = a_blk + sub * 64u;

                for (var l: u32 = 0u; l < 32u; l = l + 1u) {
                    let q = read_u8(q_sub + l);
                    let w0 = d1 * f32(q & 0xFu) - m1;
                    let w1 = d2 * f32(q >> 4u) - m2;
                    acc = acc + a[a_sub + l] * w0 + a[a_sub + l + 32u] * w1;
                }
            }
        }
    }

    c[row * params.n + col] = acc;
}
"#;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MatmulParams {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

pub struct QuantBatchItem<'a> {
    pub b_buf: &'a wgpu::Buffer,
    pub format: QuantFormat,
    pub n: usize,
}

struct BatchSlot {
    params_buf: wgpu::Buffer,
    c_buf: wgpu::Buffer,
    c_cap: u64,
}

struct ScratchBuffers {
    params_buf: wgpu::Buffer,
    a_buf: wgpu::Buffer,
    a_cap: u64,
    c_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    out_cap: u64,
    batch_slots: Vec<BatchSlot>,
}

/// Pure-Rust GPU compute context backed by `wgpu` (Vulkan / DX12 / Metal),
/// enabling hardware acceleration on integrated and discrete GPUs.
pub struct WgpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    quant_pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    adapter_name: String,
    max_storage_bytes: usize,
    scratch: std::sync::Mutex<Option<ScratchBuffers>>,
}

static GLOBAL_WGPU: OnceCell<Option<Arc<WgpuContext>>> = OnceCell::new();

impl WgpuContext {
    /// Returns the lazily initialized global [`WgpuContext`], if a hardware
    /// GPU/iGPU adapter is available.
    pub fn global() -> Option<Arc<Self>> {
        GLOBAL_WGPU
            .get_or_init(|| match Self::try_init() {
                Ok(ctx) => {
                    tracing::info!("Inference: initialized wgpu adapter '{}'", ctx.adapter_name);
                    Some(Arc::new(ctx))
                }
                Err(e) => {
                    tracing::warn!("Inference: wgpu initialization skipped ({e})");
                    None
                }
            })
            .clone()
    }

    fn try_init() -> Result<Self> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .context("No compatible wgpu adapter found")?;

        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            anyhow::bail!("Skipping software/CPU wgpu adapter '{}'", info.name);
        }

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("infercraft-wgpu"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| anyhow::anyhow!("Failed to open wgpu device: {e}"))?;
        let limits = device.limits();
        let max_storage_bytes = (limits.max_storage_buffer_binding_size as u64)
            .min(limits.max_buffer_size) as usize;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("matmul_nt_shader"),
            source: wgpu::ShaderSource::Wgsl(MATMUL_NT_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("matmul_nt_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("matmul_nt_pl"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("matmul_nt_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let quant_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("matmul_quant_shader"),
            source: wgpu::ShaderSource::Wgsl(MATMUL_QUANT_WGSL.into()),
        });

        let quant_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("matmul_quant_pipeline"),
            layout: Some(&pipeline_layout),
            module: &quant_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Ok(Self {
            device,
            queue,
            pipeline,
            quant_pipeline,
            bind_group_layout,
            adapter_name: info.name,
            max_storage_bytes,
            scratch: std::sync::Mutex::new(None),
        })
    }

    /// Returns the human-readable name of the active GPU/iGPU adapter.
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Returns the maximum single storage buffer size (in bytes) supported by the adapter.
    pub fn max_storage_buffer_bytes(&self) -> usize {
        self.max_storage_bytes
    }

    /// Uploads raw quantized weight bytes once into a reusable GPU storage buffer.
    pub fn upload_quantized_weights(&self, raw_bytes: &[u8]) -> Arc<wgpu::Buffer> {
        let rem = raw_bytes.len() % 4;
        let padded_storage;
        let contents = if rem == 0 {
            raw_bytes
        } else {
            padded_storage = [raw_bytes, &vec![0u8; 4 - rem]].concat();
            padded_storage.as_slice()
        };
        Arc::new(
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("matmul_quant_b"),
                    contents,
                    usage: wgpu::BufferUsages::STORAGE,
                }),
        )
    }

    /// Computes `C[m, n] = A[m, k] * B_quant[n, k]^T` directly from cached quantized GPU weights.
    pub fn matmul_quant_cached(
        &self,
        a: &[f32],
        b_buf: &wgpu::Buffer,
        format: QuantFormat,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        let params = MatmulParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            _pad: format as u32,
        };

        let a_bytes: &[u8] = bytemuck::cast_slice(a);
        let a_len = (a_bytes.len() as u64).max(4);
        let out_bytes = ((m * n * std::mem::size_of::<f32>()) as u64).max(4);

        let mut scratch_guard = self
            .scratch
            .lock()
            .map_err(|_| anyhow::anyhow!("wgpu scratch lock poisoned"))?;
        let scratch = scratch_guard.get_or_insert_with(|| {
            let params_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("matmul_quant_params"),
                size: std::mem::size_of::<MatmulParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let a_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("matmul_quant_a"),
                size: a_len,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let c_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("matmul_quant_c"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("matmul_quant_staging"),
                size: out_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            ScratchBuffers {
                params_buf,
                a_buf,
                a_cap: a_len,
                c_buf,
                staging_buf,
                out_cap: out_bytes,
                batch_slots: Vec::new(),
            }
        });

        if a_len > scratch.a_cap {
            scratch.a_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("matmul_quant_a"),
                size: a_len,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            scratch.a_cap = a_len;
        }
        if out_bytes > scratch.out_cap {
            scratch.c_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("matmul_quant_c"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            scratch.staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("matmul_quant_staging"),
                size: out_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            scratch.out_cap = out_bytes;
        }

        self.queue
            .write_buffer(&scratch.params_buf, 0, bytemuck::bytes_of(&params));
        self.queue.write_buffer(&scratch.a_buf, 0, a_bytes);

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("matmul_quant_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: scratch.params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scratch.a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: scratch.c_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("matmul_quant_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("matmul_quant_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.quant_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups((n as u32).div_ceil(16), (m as u32).div_ceil(16), 1);
        }
        encoder.copy_buffer_to_buffer(&scratch.c_buf, 0, &scratch.staging_buf, 0, out_bytes);
        self.queue.submit(Some(encoder.finish()));

        let slice = scratch.staging_buf.slice(0..out_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .context("Failed to receive wgpu map status")?
            .context("wgpu buffer mapping failed")?;

        let data = slice.get_mapped_range();
        let result: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        scratch.staging_buf.unmap();
        Ok(result)
    }

    /// Computes multiple `C_i[m, n_i] = A[m, k] * B_i[n_i, k]^T` sharing the same `A`
    /// in a single GPU command submission and single CPU-GPU sync.
    pub fn matmul_quant_batch(
        &self,
        a: &[f32],
        m: usize,
        k: usize,
        items: &[QuantBatchItem<'_>],
    ) -> Result<Vec<Vec<f32>>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        if items.len() == 1 {
            let it = &items[0];
            return Ok(vec![self.matmul_quant_cached(a, it.b_buf, it.format, m, it.n, k)?]);
        }

        let a_bytes: &[u8] = bytemuck::cast_slice(a);
        let a_len = (a_bytes.len() as u64).max(4);
        let item_sizes: Vec<u64> = items
            .iter()
            .map(|it| ((m * it.n * std::mem::size_of::<f32>()) as u64).max(4))
            .collect();
        let total_out_bytes: u64 = item_sizes.iter().sum();

        let mut scratch_guard = self
            .scratch
            .lock()
            .map_err(|_| anyhow::anyhow!("wgpu scratch lock poisoned"))?;
        let scratch = scratch_guard.get_or_insert_with(|| {
            let params_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("matmul_quant_params"),
                size: std::mem::size_of::<MatmulParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let a_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("matmul_quant_a"),
                size: a_len,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let c_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("matmul_quant_c"),
                size: total_out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("matmul_quant_staging"),
                size: total_out_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            ScratchBuffers {
                params_buf,
                a_buf,
                a_cap: a_len,
                c_buf,
                staging_buf,
                out_cap: total_out_bytes,
                batch_slots: Vec::new(),
            }
        });

        if a_len > scratch.a_cap {
            scratch.a_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("matmul_quant_a"),
                size: a_len,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            scratch.a_cap = a_len;
        }
        if total_out_bytes > scratch.out_cap {
            scratch.c_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("matmul_quant_c"),
                size: total_out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            scratch.staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("matmul_quant_staging"),
                size: total_out_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            scratch.out_cap = total_out_bytes;
        }

        while scratch.batch_slots.len() < items.len() {
            let idx = scratch.batch_slots.len();
            let sz = item_sizes[idx];
            scratch.batch_slots.push(BatchSlot {
                params_buf: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("matmul_batch_params"),
                    size: std::mem::size_of::<MatmulParams>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                c_buf: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("matmul_batch_c"),
                    size: sz,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                c_cap: sz,
            });
        }
        for (slot, &sz) in scratch.batch_slots.iter_mut().zip(item_sizes.iter()) {
            if sz > slot.c_cap {
                slot.c_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("matmul_batch_c"),
                    size: sz,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                slot.c_cap = sz;
            }
        }

        self.queue.write_buffer(&scratch.a_buf, 0, a_bytes);
        for (it, slot) in items.iter().zip(scratch.batch_slots.iter()) {
            let params = MatmulParams {
                m: m as u32,
                n: it.n as u32,
                k: k as u32,
                _pad: it.format as u32,
            };
            self.queue
                .write_buffer(&slot.params_buf, 0, bytemuck::bytes_of(&params));
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("matmul_quant_batch_encoder"),
            });
        let mut staging_offset = 0u64;
        for (idx, it) in items.iter().enumerate() {
            let slot = &scratch.batch_slots[idx];
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("matmul_quant_batch_bg"),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: slot.params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: scratch.a_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: it.b_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: slot.c_buf.as_entire_binding(),
                    },
                ],
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("matmul_quant_batch_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.quant_pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups((it.n as u32).div_ceil(16), (m as u32).div_ceil(16), 1);
            }
            let sz = item_sizes[idx];
            encoder.copy_buffer_to_buffer(&slot.c_buf, 0, &scratch.staging_buf, staging_offset, sz);
            staging_offset += sz;
        }
        self.queue.submit(Some(encoder.finish()));

        let slice = scratch.staging_buf.slice(0..total_out_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .context("Failed to receive wgpu batch map status")?
            .context("wgpu batch buffer mapping failed")?;

        let data = slice.get_mapped_range();
        let all_f32: &[f32] = bytemuck::cast_slice(&data);
        let mut results = Vec::with_capacity(items.len());
        let mut elem_off = 0usize;
        for it in items {
            let count = m * it.n;
            results.push(all_f32[elem_off..elem_off + count].to_vec());
            elem_off += count;
        }
        drop(data);
        scratch.staging_buf.unmap();
        Ok(results)
    }

    /// Computes `C[m, n] = A[m, k] * B[n, k]^T` on the GPU/iGPU.
    pub fn matmul_nt(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        let params = MatmulParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            _pad: 0,
        };

        let params_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("matmul_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let a_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("matmul_a"),
                contents: bytemuck::cast_slice(a),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let b_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("matmul_b"),
                contents: bytemuck::cast_slice(b),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let out_bytes = (m * n * std::mem::size_of::<f32>()) as u64;
        let c_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("matmul_c"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("matmul_staging"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("matmul_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: c_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("matmul_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("matmul_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups((n as u32).div_ceil(16), (m as u32).div_ceil(16), 1);
        }
        encoder.copy_buffer_to_buffer(&c_buf, 0, &staging_buf, 0, out_bytes);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .context("Failed to receive wgpu map status")?
            .context("wgpu buffer mapping failed")?;

        let data = slice.get_mapped_range();
        let result: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging_buf.unmap();
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wgpu_matmul_nt_if_adapter_available() {
        let Some(ctx) = WgpuContext::global() else {
            return;
        };
        // A = [[1, 2, 3], [4, 5, 6]] (2x3)
        // B = [[1, 0, 1], [0, 1, 1]] (2x3, transposed -> 3x2)
        // C = A * B^T = [[4, 5], [10, 11]] (2x2)
        let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [1.0f32, 0.0, 1.0, 0.0, 1.0, 1.0];
        let c = ctx.matmul_nt(&a, &b, 2, 2, 3).unwrap();
        assert_eq!(c, vec![4.0, 5.0, 10.0, 11.0]);
    }

    #[test]
    fn test_wgpu_matmul_quant_matches_candle() {
        let Some(ctx) = WgpuContext::global() else {
            return;
        };
        use candle_core::{Device, Tensor};
        use candle_core::quantized::{GgmlDType, QTensor};

        let dev = Device::Cpu;
        let m = 2usize;
        let n = 4usize;
        let k = 256usize;
        let a_data: Vec<f32> = (0..(m * k)).map(|i| ((i % 17) as f32 - 8.0) * 0.125).collect();
        let b_data: Vec<f32> = (0..(n * k)).map(|i| ((i % 23) as f32 - 11.0) * 0.0625).collect();
        let a_tensor = Tensor::from_slice(&a_data, (m, k), &dev).unwrap();
        let b_tensor = Tensor::from_slice(&b_data, (n, k), &dev).unwrap();

        for (dtype, fmt) in [
            (GgmlDType::Q4_0, QuantFormat::Q4_0),
            (GgmlDType::Q8_0, QuantFormat::Q8_0),
            (GgmlDType::Q4K, QuantFormat::Q4K),
        ] {
            let qt = QTensor::quantize(&b_tensor, dtype).unwrap();
            let raw = qt.data().unwrap();
            let b_buf = ctx.upload_quantized_weights(&raw);
            let got = ctx.matmul_quant_cached(&a_data, &b_buf, fmt, m, n, k).unwrap();

            let ref_b = qt.dequantize(&dev).unwrap();
            let ref_c = a_tensor.matmul(&ref_b.t().unwrap()).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
            for (idx, (g, r)) in got.iter().zip(ref_c.iter()).enumerate() {
                assert!(
                    (g - r).abs() < 1e-3,
                    "Mismatch for {:?} at {}: got {}, ref {}",
                    dtype,
                    idx,
                    g,
                    r
                );
            }
        }
    }
}
