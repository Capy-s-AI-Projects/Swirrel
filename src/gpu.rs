//! Thin layer over wgpu: one context, compute kernels with inferred layouts, and readback.

use anyhow::{Context, Result, anyhow};
use bytemuck::Pod;
use wgpu::util::DeviceExt;

pub const RGBA16F: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

#[derive(Clone)]
pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub name: String,
}

pub struct Kernel {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

pub type Dims = [u32; 3];

pub fn cells(d: Dims) -> u64 {
    d[0] as u64 * d[1] as u64 * d[2] as u64
}

pub fn groups(d: Dims, size: Dims) -> Dims {
    [d[0].div_ceil(size[0]), d[1].div_ceil(size[1]), d[2].div_ceil(size[2])]
}

/// The device Swirrel needs: whatever the adapter allows, since big grids exceed WebGPU's defaults.
pub fn device_descriptor(adapter: &wgpu::Adapter) -> wgpu::DeviceDescriptor<'static> {
    wgpu::DeviceDescriptor {
        label: Some("swirrel"),
        required_features: wgpu::Features::empty(),
        required_limits: adapter.limits(),
        ..Default::default()
    }
}

impl Gpu {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, info: &wgpu::AdapterInfo) -> Self {
        Self { device, queue, name: format!("{} ({:?})", info.name, info.backend) }
    }

    /// Opens a GPU with no window, for the command line and tests.
    pub fn headless() -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .context("no compatible GPU found")?;
        let (device, queue) = pollster::block_on(adapter.request_device(&device_descriptor(&adapter)))?;
        Ok(Self::new(device, queue, &adapter.get_info()))
    }

    pub fn module(&self, label: &str, parts: &[&str]) -> wgpu::ShaderModule {
        self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(parts.join("\n").into()),
        })
    }

    pub fn kernel(&self, module: &wgpu::ShaderModule, entry: &str) -> Kernel {
        let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        let layout = pipeline.get_bind_group_layout(0);
        Kernel { pipeline, layout }
    }

    /// A zeroed storage buffer (wgpu guarantees the zeroing).
    pub fn storage(&self, label: &str, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(16).next_multiple_of(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn uniform<T: Pod>(&self, label: &str, value: &T) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::bytes_of(value),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        })
    }

    pub fn volume(&self, label: &str, d: Dims) -> Volume {
        self.volume_with(label, d, RGBA16F, wgpu::TextureUsages::STORAGE_BINDING)
    }

    pub fn volume_with(&self, label: &str, d: Dims, format: wgpu::TextureFormat, extra: wgpu::TextureUsages) -> Volume {
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: d[0], height: d[1], depth_or_array_layers: d[2] },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST
                | extra,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        Volume { texture, view, dims: d }
    }

    pub fn encoder(&self) -> wgpu::CommandEncoder {
        self.device.create_command_encoder(&Default::default())
    }

    pub fn submit(&self, enc: wgpu::CommandEncoder) {
        self.queue.submit([enc.finish()]);
    }

    pub fn wait(&self) {
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }

    pub fn read_buffer<T: Pod>(&self, src: &wgpu::Buffer) -> Result<Vec<T>> {
        let staging = self.staging(src.size());
        let mut enc = self.encoder();
        enc.copy_buffer_to_buffer(src, 0, &staging, 0, src.size());
        self.submit(enc);
        self.map(&staging, |bytes| bytemuck::pod_collect_to_vec(bytes))
    }

    fn staging(&self, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn map<R>(&self, buf: &wgpu::Buffer, f: impl FnOnce(&[u8]) -> R) -> Result<R> {
        let (tx, rx) = std::sync::mpsc::channel();
        buf.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        rx.recv()??;
        let view = buf.get_mapped_range(..).map_err(|e| anyhow!("mapping failed: {e:?}"))?;
        Ok(f(&view))
    }

    /// Reads a texture back as tightly packed rows (x fastest, then y, then z).
    pub fn read_texture(&self, tex: &wgpu::Texture, texel: u32) -> Result<Vec<u8>> {
        let s = tex.size();
        let row = s.width * texel;
        let stride = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let rows = s.height as usize * s.depth_or_array_layers as usize;
        let staging = self.staging(stride as u64 * rows as u64);
        let mut enc = self.encoder();
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: Some(s.height),
                },
            },
            s,
        );
        self.submit(enc);
        self.map(&staging, |bytes| {
            let mut out = Vec::with_capacity(row as usize * rows);
            for r in bytes.chunks(stride as usize) {
                out.extend_from_slice(&r[..row as usize]);
            }
            out
        })
    }

    pub fn read_volume(&self, v: &Volume) -> Result<Vec<[half::f16; 4]>> {
        Ok(bytemuck::pod_collect_to_vec(&self.read_texture(&v.texture, 8)?))
    }
}

pub struct Volume {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub dims: Dims,
}

impl Volume {
    pub fn res(&self) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::TextureView(&self.view)
    }
}

impl Kernel {
    /// Bindings must be exactly the ones the entry point uses.
    pub fn bind(&self, gpu: &Gpu, entries: &[(u32, wgpu::BindingResource)]) -> wgpu::BindGroup {
        let entries: Vec<_> = entries
            .iter()
            .map(|(binding, resource)| wgpu::BindGroupEntry { binding: *binding, resource: resource.clone() })
            .collect();
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &entries,
        })
    }

    pub fn run(&self, pass: &mut wgpu::ComputePass, bind: &wgpu::BindGroup, groups: Dims) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind, &[]);
        pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
    }

    pub fn run_indirect(&self, pass: &mut wgpu::ComputePass, bind: &wgpu::BindGroup, args: &wgpu::Buffer) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind, &[]);
        pass.dispatch_workgroups_indirect(args, 0);
    }
}
