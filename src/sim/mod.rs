pub mod cache;
pub mod gas;
pub mod liquid;
pub mod pressure;

use crate::gpu::{Dims, Gpu, RGBA16F, Volume};
use crate::mesh::{FIELD, MAX_MESHES, MeshField};
use crate::scene::{Fluid, Scene, SimUniform};
use rayon::prelude::*;
use std::sync::Arc;

/// Textures and samplers every solver and the renderer share.
pub struct Shared {
    pub noise: Volume,
    pub grain: Volume,
    pub wrap: wgpu::Sampler,
    pub clamped: wgpu::Sampler,
    pub meshes: Volume,
    loaded: Vec<Arc<MeshField>>,
}

pub fn sampler(gpu: &Gpu, mode: wgpu::AddressMode) -> wgpu::Sampler {
    gpu.device.create_sampler(&wgpu::SamplerDescriptor {
        address_mode_u: mode,
        address_mode_v: mode,
        address_mode_w: mode,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    })
}

impl Shared {
    pub fn new(gpu: &Gpu) -> Self {
        let noise = gpu.volume_with("noise", [NOISE as u32; 3], RGBA16F, wgpu::TextureUsages::empty());
        upload(gpu, &noise, &curl_noise(), 0);
        let f = FIELD as u32;
        let meshes = gpu.volume_with(
            "meshes",
            [f, f, f * MAX_MESHES as u32],
            RGBA16F,
            wgpu::TextureUsages::empty(),
        );
        Self {
            noise,
            grain: grain(gpu),
            wrap: sampler(gpu, wgpu::AddressMode::Repeat),
            clamped: sampler(gpu, wgpu::AddressMode::ClampToEdge),
            meshes,
            loaded: vec![],
        }
    }

    /// Uploads any mesh the scene uses that is not already in the atlas.
    pub fn sync_meshes(&mut self, gpu: &Gpu, scene: &Scene) {
        let want = crate::scene::mesh_slots(scene);
        if want.is_empty() || want == self.loaded {
            return;
        }
        for (slot, m) in want.iter().enumerate() {
            if self.loaded.get(slot) != Some(m) {
                upload(gpu, &self.meshes, &m.field, slot * FIELD);
            }
        }
        self.loaded = want;
    }
}

/// What the solver reported about its latest step.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// Fastest velocity component, m/s.
    pub speed: f32,
    /// Particles for liquid, busy 8^3 tiles for gas.
    pub count: u32,
}

/// Everything that decides buffer sizes: fluid type, grid, walls and particle limit.
type BuildKey = (std::mem::Discriminant<Fluid>, Dims, u32, u32);

pub enum Simulation {
    Gas(Box<gas::Gas>),
    Liquid(Box<liquid::Liquid>),
}

/// Runs whichever solver the scene asks for and keeps its clock.
pub struct Runner {
    pub shared: Shared,
    pub sim: Simulation,
    pub frame: u32,
    pub stats: Stats,
    pub substeps: u32,
    built_for: BuildKey,
    step: u32,
    pending: Option<Pending>,
}

struct Pending {
    buffer: wgpu::Buffer,
    ready: Arc<std::sync::atomic::AtomicU8>,
}

fn build_key(s: &Scene) -> BuildKey {
    let particles = if let Fluid::Liquid(l) = &s.fluid { l.max_particles } else { 0 };
    (std::mem::discriminant(&s.fluid), s.domain.dims(), s.domain.open_walls, particles)
}

fn build(gpu: &Gpu, shared: &Shared, scene: &Scene) -> Simulation {
    match &scene.fluid {
        Fluid::Gas(_) => Simulation::Gas(Box::new(gas::Gas::new(gpu, shared, scene))),
        Fluid::Liquid(l) => Simulation::Liquid(Box::new(liquid::Liquid::new(gpu, shared, scene, *l))),
    }
}

impl Runner {
    pub fn new(gpu: &Gpu, scene: &Scene) -> anyhow::Result<Self> {
        let shared = Shared::new(gpu);
        let sim = gpu.checked(|| build(gpu, &shared, scene))?;
        Ok(Self {
            sim, shared, frame: 0, stats: Stats::default(), substeps: 1, built_for: build_key(scene),
            step: 0, pending: None,
        })
    }

    /// Whether this scene needs different buffers from the ones allocated.
    pub fn needs_rebuild(&self, scene: &Scene) -> bool {
        self.built_for != build_key(scene)
    }

    /// Back to frame 0, reallocating if the scene's grid or fluid changed. On failure the old
    /// simulation is kept.
    pub fn reset(&mut self, gpu: &Gpu, scene: &Scene) -> anyhow::Result<()> {
        if self.needs_rebuild(scene) {
            self.sim = gpu.checked(|| build(gpu, &self.shared, scene))?;
            self.built_for = build_key(scene);
        } else {
            match &mut self.sim {
                Simulation::Gas(g) => g.reset(gpu),
                Simulation::Liquid(l) => l.reset(gpu),
            }
        }
        self.frame = 0;
        self.step = 0;
        self.stats = Stats::default();
        self.pending = None;
        Ok(())
    }

    /// Lets the renderer see moved objects while the simulation itself is paused.
    pub fn refresh(&mut self, gpu: &Gpu, scene: &Scene) {
        self.shared.sync_meshes(gpu, scene);
        let u = SimUniform::new(scene, 1.0 / scene.fps, self.frame as f32 / scene.fps);
        gpu.queue.write_buffer(self.sim.uniform(), 0, bytemuck::bytes_of(&u));
    }

    /// Advances one frame. `exact` waits for the solver's own speed reading, so bakes are
    /// repeatable; otherwise the reading arrives a frame late and nothing stalls.
    pub fn advance(&mut self, gpu: &Gpu, scene: &Scene, exact: bool) -> anyhow::Result<()> {
        self.shared.sync_meshes(gpu, scene);
        let frame_dt = 1.0 / scene.fps;
        let start = self.frame as f32 * frame_dt;
        let (cells_per_step, cap) = match (&self.sim, exact) {
            (Simulation::Gas(_), false) => (8.0, 2),
            (Simulation::Gas(_), true) => (4.0, 8),
            (Simulation::Liquid(_), false) => (4.0, 3),
            (Simulation::Liquid(_), true) => (2.5, 10),
        };
        // Emitters can add speed the last reading has not seen.
        let push = scene.emitters.iter().filter(|e| e.on).map(|e| (e.vel + e.shape.vel).abs().max_element());
        let speed = push.fold(self.stats.speed, f32::max);
        let n = (speed * frame_dt / scene.domain.voxel() / cells_per_step).ceil().clamp(1.0, cap as f32) as u32;
        self.substeps = n;
        let dt = frame_dt / n as f32;
        for i in 0..n {
            let t = start + i as f32 * dt;
            match (&mut self.sim, &scene.fluid) {
                (Simulation::Gas(g), Fluid::Gas(p)) => g.step(gpu, scene, p.quality, dt, t),
                (Simulation::Liquid(l), Fluid::Liquid(_)) => l.step(gpu, scene, dt, t, self.step),
                _ => anyhow::bail!("the scene changed fluid type without a reset"),
            }
            self.step += 1;
        }
        match &self.sim {
            Simulation::Gas(g) => g.build_drift(gpu),
            Simulation::Liquid(l) => l.build_surface(gpu),
        }
        self.frame += 1;
        self.read_stats(gpu, exact)
    }

    fn read_stats(&mut self, gpu: &Gpu, exact: bool) -> anyhow::Result<()> {
        use std::sync::atomic::{AtomicU8, Ordering};
        let src = match &self.sim {
            Simulation::Gas(g) => g.stats(),
            Simulation::Liquid(l) => l.stats(),
        };
        let decode = |v: &[u32]| Stats { speed: v[0] as f32 / 1000.0, count: v[1] };
        if exact {
            self.stats = decode(&gpu.read_buffer::<u32>(src)?);
            return Ok(());
        }
        gpu.device.poll(wgpu::PollType::Poll)?;
        if let Some(p) = &self.pending {
            match p.ready.load(Ordering::Acquire) {
                0 => return Ok(()),
                1 => {
                    if let Ok(view) = p.buffer.get_mapped_range(..) {
                        self.stats = decode(&bytemuck::pod_collect_to_vec::<u8, u32>(&view));
                    }
                }
                _ => {}
            }
            self.pending = None;
        }
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stats readback"),
            size: src.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = gpu.encoder();
        enc.copy_buffer_to_buffer(src, 0, &buffer, 0, src.size());
        gpu.submit(enc);
        let ready = Arc::new(AtomicU8::new(0));
        let flag = ready.clone();
        buffer.map_async(wgpu::MapMode::Read, .., move |r| flag.store(if r.is_ok() { 1 } else { 2 }, Ordering::Release));
        self.pending = Some(Pending { buffer, ready });
        Ok(())
    }
}

impl Simulation {
    pub fn dims(&self) -> Dims {
        match self {
            Self::Gas(g) => g.dims,
            Self::Liquid(l) => l.dims,
        }
    }

    pub fn uniform(&self) -> &wgpu::Buffer {
        match self {
            Self::Gas(g) => &g.uniform,
            Self::Liquid(l) => &l.uniform,
        }
    }

    /// The volume the renderer draws.
    pub fn field(&self) -> &Volume {
        match self {
            Self::Gas(g) => g.scalars(),
            Self::Liquid(l) => l.field(),
        }
    }

    /// How gas moves, for the renderer.
    pub fn drift(&self) -> Option<&Volume> {
        match self {
            Self::Gas(g) => Some(g.drift()),
            Self::Liquid(_) => None,
        }
    }

    pub fn occupancy(&self) -> &Volume {
        match self {
            Self::Gas(g) => g.occupancy(),
            Self::Liquid(l) => l.occupancy(),
        }
    }
}

/// Fills whole layers of a volume, starting at layer `z`.
pub fn upload(gpu: &Gpu, v: &Volume, data: &[[f32; 4]], z: usize) {
    let half: Vec<[half::f16; 4]> = data.par_iter().map(|p| p.map(half::f16::from_f32)).collect();
    let mut size = v.texture.size();
    size.depth_or_array_layers = data.len() as u32 / (size.width * size.height);
    let mut to = v.texture.as_image_copy();
    to.origin.z = z as u32;
    gpu.queue.write_texture(
        to,
        bytemuck::cast_slice(&half),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size.width * 8),
            rows_per_image: Some(size.height),
        },
        size,
    );
}

const NOISE: usize = 64;
const LATTICE: usize = 8;

/// Tiling noise in two sizes, with which the renderer adds detail finer than the grid.
pub fn grain(gpu: &Gpu) -> Volume {
    let v = gpu.volume_with("grain", [NOISE as u32; 3], RGBA16F, wgpu::TextureUsages::empty());
    let (large, small) = (smooth_noise(16, 0x1d87_2b41), smooth_noise(32, 0x6a09_e667));
    let both: Vec<[f32; 4]> = large.iter().zip(&small).map(|(a, b)| [a[0] + 0.6 * b[0], 0.0, 0.0, 0.0]).collect();
    let sd = (both.iter().map(|v| v[0] * v[0]).sum::<f32>() / both.len() as f32).sqrt();
    upload(gpu, &v, &both.iter().map(|v| [v[0] / sd * 0.41, 0.0, 0.0, 0.0]).collect::<Vec<_>>(), 0);
    v
}

/// Four channels of smooth random bumps, `lattice` to a side, that tile.
fn smooth_noise(lattice: usize, mut seed: u32) -> Vec<[f32; 4]> {
    let mut rand = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as f32 / u32::MAX as f32 * 2.0 - 1.0
    };
    let points: Vec<[f32; 4]> = (0..lattice.pow(3)).map(|_| std::array::from_fn(|_| rand())).collect();
    // Cubic B-spline: smooth enough that its curl is smooth too.
    let spline = |t: f32| {
        let u = 1.0 - t;
        [u * u * u, 3.0 * t * t * t - 6.0 * t * t + 4.0, 3.0 * u * u * u - 6.0 * u * u + 4.0, t * t * t]
            .map(|w| w / 6.0)
    };
    let step = NOISE / lattice;
    (0..NOISE.pow(3))
        .into_par_iter()
        .map(|i| {
            let (x, y, z) = (i % NOISE, i / NOISE % NOISE, i / NOISE / NOISE);
            let w = [x, y, z].map(|c| spline((c % step) as f32 / step as f32));
            let mut out = [0.0; 4];
            for k in 0..64 {
                let (a, b, c) = (k % 4, k / 4 % 4, k / 16);
                let l = |v: usize, o: usize| (v / step + o + lattice - 1) % lattice;
                let g = points[l(x, a) + lattice * (l(y, b) + lattice * l(z, c))];
                let f = w[0][a] * w[1][b] * w[2][c];
                (0..4).for_each(|j| out[j] += f * g[j]);
            }
            out
        })
        .collect()
}

/// Tiling curl noise (divergence-free, unit RMS) with a plain noise channel in w.
fn curl_noise() -> Vec<[f32; 4]> {
    let index = |i: usize| (i % NOISE, i / NOISE % NOISE, i / NOISE / NOISE);
    let potential = smooth_noise(LATTICE, 0x5317_1e1d);
    let at = |x: usize, y: usize, z: usize| potential[x % NOISE + NOISE * (y % NOISE + NOISE * (z % NOISE))];
    let mut out: Vec<[f32; 4]> = (0..NOISE.pow(3))
        .into_par_iter()
        .map(|i| {
            let (x, y, z) = index(i);
            let m = NOISE - 1;
            let d = |a: [f32; 4], b: [f32; 4], j: usize| a[j] - b[j];
            let (xp, xm) = (at(x + 1, y, z), at(x + m, y, z));
            let (yp, ym) = (at(x, y + 1, z), at(x, y + m, z));
            let (zp, zm) = (at(x, y, z + 1), at(x, y, z + m));
            [
                d(yp, ym, 2) - d(zp, zm, 1),
                d(zp, zm, 0) - d(xp, xm, 2),
                d(xp, xm, 1) - d(yp, ym, 0),
                potential[i][3],
            ]
        })
        .collect();
    let n = out.len() as f32;
    let rms = (out.iter().map(|v| v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sum::<f32>() / n).sqrt();
    let sd = (out.iter().map(|v| v[3] * v[3]).sum::<f32>() / n).sqrt();
    for v in &mut out {
        *v = [v[0] / rms, v[1] / rms, v[2] / rms, v[3] / sd * 0.35];
    }
    out
}
