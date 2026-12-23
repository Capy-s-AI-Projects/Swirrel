//! Liquid solver.

use super::{Shared, pressure::Multigrid};
use crate::gpu::{Dims, Gpu, Kernel, Volume, cells, groups};
use crate::scene::{Fluid, LiquidParams, Scene, SimUniform};

const PARTICLE_BYTES: u64 = 64;
/// Surface grid cells per simulation cell, per axis.
pub const DETAIL: u32 = 2;

pub struct Liquid {
    pub dims: Dims,
    pub uniform: wgpu::Buffer,
    pub capacity: u32,
    params: LiquidParams,
    counter: wgpu::Buffer,
    count: wgpu::Buffer,
    acc: wgpu::Buffer,
    args: wgpu::Buffer,
    stats: wgpu::Buffer,
    field: [Volume; 2],
    occ: [Volume; 2],
    mg: Multigrid,
    /// Per-step kernels in order, with how each is dispatched.
    scatter: Stage,
    before_solve: Vec<Stage>,
    after_solve: Vec<Stage>,
    gather: Stage,
    emit: Vec<Stage>,
    prepare: Stage,
    splat: Stage,
    resolve: Stage,
    blur: [Stage; 2],
    crest: Stage,
    finish: Stage,
    tiles: Vec<Stage>,
    fresh: bool,
}

struct Stage {
    kernel: Kernel,
    bind: wgpu::BindGroup,
    size: Size,
}

enum Size {
    Groups(Dims),
    /// One invocation per particle.
    Particles,
}

use std::slice::from_ref as one;

/// The most particles that are added to the limit for liquid that is there from the start.
const ROOM_TO_START: u64 = 8_000_000;

impl Liquid {
    pub fn new(gpu: &Gpu, shared: &Shared, scene: &Scene, params: LiquidParams) -> Self {
        let dims = scene.domain.dims();
        let faces = dims.map(|n| n + 1);
        let fine = dims.map(|n| n * DETAIL);
        let tile_dims = dims.map(|n| n / 8);
        let limit = gpu.device.limits().max_storage_buffer_binding_size;
        // A completely full grid needs 8 particles a cell, plus some slack for uneven packing.
        let most = (cells(dims) * 10).min(limit / PARTICLE_BYTES).min(16_000_000);
        // Whatever the liquid starts as must fit, or it appears in slices.
        let start: f32 = scene.emitters.iter().filter(|e| e.on).map(|e| e.shape.volume()).sum();
        let start = (start / scene.domain.voxel().powi(3) * 10.0) as u64;
        let capacity = (params.max_particles as u64).max(start.min(ROOM_TO_START)).clamp(1024, most) as u32;

        let m = gpu
            .module("liquid", &[include_str!("../shaders/common.wgsl"), include_str!("../shaders/liquid.wgsl")]);
        let uniform = gpu.uniform("sim", &SimUniform::new(scene, 1.0 / 60.0, 0.0));
        let particles = gpu.storage("particles", capacity as u64 * PARTICLE_BYTES);
        let counter = gpu.storage("counter", 16);
        let free_list = gpu.storage("free list", capacity as u64 * 4);
        let count = gpu.storage("count", cells(dims) * 4);
        let acc = gpu.storage("accumulate", (cells(faces) * 24).max(cells(fine) * 4));
        let grid = gpu.storage("grid", cells(faces) * 16);
        let old = gpu.storage("old grid", cells(faces) * 16);
        let stats = gpu.storage("stats", 16);
        let args = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("args"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let field = [gpu.volume("surface a", fine), gpu.volume("surface b", fine)];
        let occ = [gpu.volume("occ raw", tile_dims), gpu.volume("occ", tile_dims)];
        let mg = Multigrid::new(gpu, dims, scene.domain.open_walls | 0b100000);

        let resource = |binding: u32| match binding {
            0 => uniform.as_entire_binding(),
            1 => shared.noise.res(),
            2 => wgpu::BindingResource::Sampler(&shared.wrap),
            3 => wgpu::BindingResource::Sampler(&shared.clamped),
            4 => shared.meshes.res(),
            5 => particles.as_entire_binding(),
            6 => counter.as_entire_binding(),
            7 => free_list.as_entire_binding(),
            8 => count.as_entire_binding(),
            9 => acc.as_entire_binding(),
            10 => grid.as_entire_binding(),
            11 => old.as_entire_binding(),
            12 => mg.pressure.as_entire_binding(),
            13 => mg.rhs.as_entire_binding(),
            14 => mg.cell.as_entire_binding(),
            15 => stats.as_entire_binding(),
            16 => args.as_entire_binding(),
            _ => unreachable!(),
        };
        let stage = |entry: &str, used: &[u32], textures: Option<(&Volume, &Volume)>, size: Size| {
            let smooths = matches!(entry, "blur" | "crest" | "finish");
            let kernel = gpu.kernel(&m, entry);
            let mut e: Vec<_> = used.iter().map(|&b| (b, resource(b))).collect();
            if let Some((from, to)) = textures {
                e.extend([(17, from.res()), (18, to.res())]);
            }
            if smooths {
                e.push((19, occ[1].res()));
            }
            let bind = kernel.bind(gpu, &e);
            Stage { kernel, bind, size }
        };
        let g = [4; 3];
        let on = |d: Dims| Size::Groups(groups(d, g));
        let f = &field;
        Self {
            scatter: stage("scatter", &[0, 5, 6, 8, 9], None, Size::Particles),
            before_solve: vec![
                stage("classify", &[0, 3, 4, 8, 14], None, on(dims)),
                stage("forces", &[0, 1, 2, 3, 4, 9, 10, 11, 14], None, on(faces)),
                stage("divergence", &[0, 8, 10, 13, 14], None, on(dims)),
            ],
            after_solve: vec![
                stage("project", &[0, 10, 12, 14], None, on(faces)),
                stage("spread1", &[0, 10], None, on(faces)),
                stage("spread2", &[0, 10], None, on(faces)),
                stage("spread3", &[0, 10], None, on(faces)),
            ],
            gather: stage("gather", &[0, 3, 4, 5, 6, 7, 10, 11, 15], None, Size::Particles),
            emit: vec![
                stage("bin", &[0, 5, 6, 8], None, Size::Particles),
                stage("emit", &[0, 3, 4, 5, 6, 7, 8], None, on(dims)),
            ],
            prepare: stage("prepare", &[6, 15, 16], None, Size::Groups([1; 3])),
            splat: stage("splat", &[0, 5, 6, 9], None, Size::Particles),
            resolve: {
                let kernel = gpu.kernel(&m, "resolve");
                let mut e = [0, 6, 9, 10, 14].map(|b| (b, resource(b))).to_vec();
                e.push((18, f[0].res()));
                let bind = kernel.bind(gpu, &e);
                Stage { kernel, bind, size: on(fine) }
            },
            blur: [
                stage("blur", &[0, 3, 6], Some((&f[0], &f[1])), on(fine)),
                stage("blur", &[0, 3, 6], Some((&f[1], &f[0])), on(fine)),
            ],
            crest: {
                let kernel = gpu.kernel(&m, "crest");
                let mut e = [0, 6, 9].map(|b| (b, resource(b))).to_vec();
                e.extend([(17, f[1].res()), (19, occ[1].res())]);
                let bind = kernel.bind(gpu, &e);
                Stage { kernel, bind, size: on(dims) }
            },
            finish: stage("finish", &[0, 6, 9], Some((&f[1], &f[0])), on(fine)),
            tiles: vec![
                stage("tiles", &[6], Some((&f[0], &occ[0])), Size::Groups(tile_dims)),
                stage("dilate", &[0], Some((&occ[0], &occ[1])), on(tile_dims)),
            ],
            dims, uniform, capacity, params, counter, count, acc, args, stats, field, occ, mg,
            fresh: true,
        }
        .started(gpu)
    }

    fn started(mut self, gpu: &Gpu) -> Self {
        self.reset(gpu);
        self
    }

    pub fn reset(&mut self, gpu: &Gpu) {
        gpu.queue.write_buffer(&self.counter, 0, bytemuck::cast_slice(&[0u32, 0, self.capacity, DETAIL]));
        gpu.queue.write_buffer(&self.args, 0, bytemuck::cast_slice(&[0u32, 1, 1, 0]));
        let mut enc = gpu.encoder();
        enc.clear_buffer(&self.mg.pressure, 0, None);
        enc.clear_buffer(&self.stats, 0, None);
        gpu.submit(enc);
        self.fresh = true;
    }

    fn run(&self, enc: &mut wgpu::CommandEncoder, stages: &[Stage]) {
        let pass = &mut enc.begin_compute_pass(&Default::default());
        for s in stages {
            match s.size {
                Size::Groups(g) => s.kernel.run(pass, &s.bind, g),
                Size::Particles => s.kernel.run_indirect(pass, &s.bind, &self.args),
            }
        }
    }

    pub fn step(&mut self, gpu: &Gpu, scene: &Scene, dt: f32, time: f32, step: u32) {
        if let Fluid::Liquid(l) = &scene.fluid {
            self.params = *l;
        }
        let mut u = SimUniform::new(scene, dt, time);
        u.step = step;
        gpu.queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        let mut enc = gpu.encoder();
        enc.clear_buffer(&self.stats, 0, None);
        enc.clear_buffer(&self.count, 0, None);
        if scene.emitters.iter().any(|e| e.on) {
            self.run(&mut enc, &self.emit);
            enc.clear_buffer(&self.count, 0, None);
        }
        self.run(&mut enc, one(&self.prepare));
        gpu.lap(&mut enc, "emit");
        enc.clear_buffer(&self.acc, 0, Some(cells(self.dims.map(|n| n + 1)) * 24));
        self.run(&mut enc, one(&self.scatter));
        gpu.lap(&mut enc, "to grid");
        self.run(&mut enc, &self.before_solve);
        gpu.lap(&mut enc, "forces");
        {
            let mut p = enc.begin_compute_pass(&Default::default());
            self.mg.update_cells(&mut p);
            self.mg.solve(&mut p, self.params.quality + self.fresh as u32);
        }
        gpu.lap(&mut enc, "pressure");
        self.run(&mut enc, &self.after_solve);
        gpu.lap(&mut enc, "project");
        self.run(&mut enc, one(&self.gather));
        gpu.lap(&mut enc, "to particles");
        gpu.submit(enc);
        self.fresh = false;
    }

    /// Rebuilds the visible surface from the particles. Once per frame is enough.
    pub fn build_surface(&self, gpu: &Gpu) {
        let mut enc = gpu.encoder();
        enc.clear_buffer(&self.acc, 0, Some(cells(self.dims.map(|n| n * DETAIL)) * 4));
        self.run(&mut enc, one(&self.splat));
        gpu.lap(&mut enc, "surface splat");
        self.run(&mut enc, one(&self.resolve));
        // Marked with a margin before smoothing, so smoothing can skip everything empty.
        self.run(&mut enc, &self.tiles);
        gpu.lap(&mut enc, "surface resolve");
        // Ends in the second texture, whatever the smoothing.
        for i in 0..self.params.smoothing.clamp(1, 8) * 2 - 1 {
            self.run(&mut enc, one(&self.blur[i as usize % 2]));
        }
        self.run(&mut enc, one(&self.crest));
        self.run(&mut enc, one(&self.finish));
        gpu.lap(&mut enc, "surface smooth");
        gpu.submit(enc);
    }

    /// Velocity in xyz, fill fraction in w.
    pub fn field(&self) -> &Volume {
        &self.field[0]
    }

    pub fn occupancy(&self) -> &Volume {
        &self.occ[1]
    }

    pub fn stats(&self) -> &wgpu::Buffer {
        &self.stats
    }
}
