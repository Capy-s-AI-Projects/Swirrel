//! Thin layer over wgpu: one context, compute kernels with inferred layouts, and readback.

use anyhow::{Context, Result, anyhow, bail};
use bytemuck::Pod;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use wgpu::util::DeviceExt;

pub const RGBA16F: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

#[derive(Clone)]
pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub name: String,
    /// When set, `lap` times each stage. Slow, so only for `bench --stages`.
    pub laps: Option<Arc<Mutex<Laps>>>,
}

/// Seconds spent per stage.
pub struct Laps {
    last: Instant,
    pub total: Vec<(&'static str, f64)>,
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
        Self { device, queue, name: format!("{} ({:?})", info.name, info.backend), laps: None }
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

    /// Runs `f`, turning GPU complaints (usually running out of memory) into an error.
    pub fn checked<R>(&self, f: impl FnOnce() -> R) -> Result<R> {
        let invalid = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let memory = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let out = f();
        let (memory, invalid) = (pollster::block_on(memory.pop()), pollster::block_on(invalid.pop()));
        if memory.is_some() {
            bail!("not enough graphics memory. Try a lower resolution");
        }
        if let Some(e) = invalid {
            log::error!("{e}");
            bail!("the GPU cannot handle a grid this large. Try a lower resolution");
        }
        Ok(out)
    }

    pub fn module(&self, label: &str, parts: &[&str]) -> wgpu::ShaderModule {
        let d = wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(parts.join("\n").into()),
        };
        // EXPERIMENT: SWIRREL_CHECKS = all (default) | loops | none
        let mut c = wgpu::ShaderRuntimeChecks::checked();
        match std::env::var("SWIRREL_CHECKS").as_deref() {
            Ok("loops") => c.force_loop_bounding = false,
            Ok("none") => c = wgpu::ShaderRuntimeChecks::unchecked(),
            _ => {}
        }
        unsafe { self.device.create_shader_module_trusted(d, c) }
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

    pub fn start_laps(&mut self) {
        self.wait();
        self.laps = Some(Arc::new(Mutex::new(Laps { last: Instant::now(), total: vec![] })));
    }

    /// Marks the end of a stage. Does nothing unless timing was asked for.
    pub fn lap(&self, enc: &mut wgpu::CommandEncoder, stage: &'static str) {
        let Some(laps) = &self.laps else { return };
        self.submit(std::mem::replace(enc, self.encoder()));
        self.wait();
        let mut l = laps.lock().unwrap();
        let took = l.last.elapsed().as_secs_f64();
        match l.total.iter_mut().find(|t| t.0 == stage) {
            Some(t) => t.1 += took,
            None => l.total.push((stage, took)),
        }
        l.last = Instant::now();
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
