use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use once_cell::sync::OnceCell;
use std::sync::Arc;
use wgpu::util::DeviceExt;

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

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MatmulParams {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

/// Pure-Rust GPU compute context backed by `wgpu` (Vulkan / DX12 / Metal),
/// enabling hardware acceleration on integrated and discrete GPUs.
pub struct WgpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    adapter_name: String,
    max_storage_bytes: usize,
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

        Ok(Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
            adapter_name: info.name,
            max_storage_bytes,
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
}
