//! Smoke and fire solver.

use super::{Shared, pressure::Multigrid};
use crate::gpu::{Dims, Gpu, Kernel, Volume, groups};
use crate::scene::{Scene, SimUniform};

pub struct Gas {
    pub dims: Dims,
    pub uniform: wgpu::Buffer,
    vel: [Volume; 2],
    scal: [Volume; 2],
    occ: [Volume; 2],
    drift: Volume,
    stats: wgpu::Buffer,
    mg: Multigrid,
    k: Kernels,
    binds: [Binds; 2],
    solids_bind: wgpu::BindGroup,
    clears: Vec<(wgpu::BindGroup, Dims)>,
    /// Which of each pair holds the current state.
    now: usize,
    had_solids: Option<bool>,
    fresh: bool,
}

struct Kernels {
    clear: Kernel,
    solids: Kernel,
    curl: Kernel,
    forces: Kernel,
    divergence: Kernel,
    project: Kernel,
    move_velocity: Kernel,
    fix_velocity: Kernel,
    move_scalars: Kernel,
    fix_scalars: Kernel,
    tiles: Kernel,
    dilate: Kernel,
    drift: Kernel,
}

struct Binds {
    curl: wgpu::BindGroup,
    forces: wgpu::BindGroup,
    divergence: wgpu::BindGroup,
    project: wgpu::BindGroup,
    move_velocity: wgpu::BindGroup,
    fix_velocity: wgpu::BindGroup,
    move_scalars: wgpu::BindGroup,
    fix_scalars: wgpu::BindGroup,
    tiles: wgpu::BindGroup,
    dilate: wgpu::BindGroup,
    drift: wgpu::BindGroup,
}

const G: Dims = [4; 3];

/// Cells along each side of a block whose movement the renderer sees as one.
pub const DRIFT: u32 = 4;

impl Gas {
    pub fn new(gpu: &Gpu, shared: &Shared, scene: &Scene) -> Self {
        let dims = scene.domain.dims();
        let faces = dims.map(|n| n + 1);
        let tiles = dims.map(|n| n / 8);
        let m = gpu.module("gas", &[include_str!("../shaders/common.wgsl"), include_str!("../shaders/gas.wgsl")]);
        let k = |e| gpu.kernel(&m, e);
        let k = Kernels {
            clear: k("clear"),
            solids: k("solids"),
            curl: k("curl"),
            forces: k("forces"),
            divergence: k("divergence"),
            project: k("project"),
            move_velocity: k("move_velocity"),
            fix_velocity: k("fix_velocity"),
            move_scalars: k("move_scalars"),
            fix_scalars: k("fix_scalars"),
            tiles: k("tiles"),
            dilate: k("dilate"),
            drift: k("drift"),
        };
        let uniform = gpu.uniform("sim", &SimUniform::new(scene, 1.0 / 60.0, 0.0));
        let vel = [gpu.volume("vel a", faces), gpu.volume("vel b", faces)];
        let scal = [gpu.volume("scal a", dims), gpu.volume("scal b", dims)];
        let tmp = gpu.volume("tmp", faces);
        let solid = gpu.volume("solid", dims);
        let occ = [gpu.volume("occ raw", tiles), gpu.volume("occ", tiles)];
        let drift = gpu.volume("drift", dims.map(|n| n / DRIFT));
        let stats = gpu.storage("stats", 16);
        let mg = Multigrid::new(gpu, dims, scene.domain.open_walls);

        let u = || (0, uniform.as_entire_binding());
        let noise = || (1, shared.noise.res());
        let wrap = || (2, wgpu::BindingResource::Sampler(&shared.wrap));
        let clamped = || (3, wgpu::BindingResource::Sampler(&shared.clamped));
        let mesh = || (4, shared.meshes.res());
        let cell = || (13, mg.cell.as_entire_binding());
        let press = || (11, mg.pressure.as_entire_binding());
        let rhs = || (12, mg.rhs.as_entire_binding());
        let binds = [0, 1].map(|i| {
            // A step reads pair `i` and leaves its result in pair `1 - i`.
            let (va, vb) = (&vel[i], &vel[1 - i]);
            let (sa, sb) = (&scal[i], &scal[1 - i]);
            Binds {
                curl: k.curl.bind(gpu, &[u(), clamped(), (5, va.res()), (9, occ[1].res()), (10, tmp.res())]),
                forces: k.forces.bind(gpu, &[
                    u(), noise(), wrap(), clamped(), mesh(), (5, va.res()), (6, sa.res()), (7, tmp.res()),
                    (8, solid.res()), (9, occ[1].res()), (10, vb.res()), cell(),
                ]),
                divergence: k.divergence.bind(gpu, &[u(), (5, vb.res()), (6, sa.res()), rhs(), cell()]),
                project: k.project.bind(gpu, &[u(), (5, vb.res()), (10, va.res()), press(), cell()]),
                move_velocity: k.move_velocity.bind(gpu, &[u(), clamped(), (5, va.res()), (10, tmp.res())]),
                fix_velocity: k.fix_velocity
                    .bind(gpu, &[
                        u(), clamped(), (5, va.res()), (7, tmp.res()), (9, occ[1].res()), (10, vb.res()),
                    ]),
                move_scalars: k.move_scalars.bind(gpu, &[
                    u(), clamped(), (5, va.res()), (6, sa.res()), (9, occ[1].res()), (10, tmp.res()),
                ]),
                fix_scalars: k.fix_scalars.bind(gpu, &[
                    u(), noise(), wrap(), clamped(), mesh(), (5, va.res()), (6, sa.res()), (7, tmp.res()),
                    (9, occ[1].res()), (10, sb.res()), cell(),
                ]),
                tiles: k.tiles.bind(gpu, &[
                    (5, vb.res()), (6, sb.res()), (10, occ[0].res()), (14, stats.as_entire_binding()),
                ]),
                dilate: k.dilate.bind(gpu, &[u(), (9, occ[0].res()), (10, occ[1].res())]),
                drift: k.drift.bind(gpu, &[u(), (5, vb.res()), (6, sb.res()), (10, drift.res())]),
            }
        });
        let solids_bind = k.solids.bind(gpu, &[u(), clamped(), mesh(), (10, solid.res()), cell()]);
        let clears = [&vel[0], &vel[1], &scal[0], &scal[1], &occ[0], &occ[1], &drift]
            .map(|v| (k.clear.bind(gpu, &[(10, v.res())]), v.dims))
            .into();
        Self {
            dims, uniform, vel, scal, occ, drift, stats, mg, k, binds, solids_bind, clears,
            now: 0, had_solids: None, fresh: true,
        }
    }

    /// Back to still, empty air.
    pub fn reset(&mut self, gpu: &Gpu) {
        let mut enc = gpu.encoder();
        enc.clear_buffer(&self.mg.pressure, 0, None);
        enc.clear_buffer(&self.stats, 0, None);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for (b, d) in &self.clears {
                self.k.clear.run(&mut pass, b, groups(*d, G));
            }
        }
        gpu.submit(enc);
        self.fresh = true;
    }

    pub fn step(&mut self, gpu: &Gpu, scene: &Scene, quality: u32, dt: f32, time: f32) {
        gpu.queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&SimUniform::new(scene, dt, time)));
        let (k, b) = (&self.k, &self.binds[self.now]);
        let (cells, faces) = (groups(self.dims, G), groups(self.dims.map(|n| n + 1), G));
        let has_solids = !scene.colliders.is_empty();
        let mut enc = gpu.encoder();
        if self.had_solids == Some(true) && !has_solids {
            enc.clear_buffer(&self.mg.cell, 0, None);
        }
        enc.clear_buffer(&self.stats, 0, None);
        {
            let mut p = enc.begin_compute_pass(&Default::default());
            if has_solids {
                k.solids.run(&mut p, &self.solids_bind, cells);
            }
            if has_solids || self.had_solids != Some(false) {
                self.mg.update_cells(&mut p);
            }
        }
        gpu.lap(&mut enc, "objects");
        {
            let mut p = enc.begin_compute_pass(&Default::default());
            k.curl.run(&mut p, &b.curl, cells);
            k.forces.run(&mut p, &b.forces, faces);
            k.divergence.run(&mut p, &b.divergence, cells);
        }
        gpu.lap(&mut enc, "forces");
        {
            let mut p = enc.begin_compute_pass(&Default::default());
            // The first solve has no previous pressure to start from.
            self.mg.solve(&mut p, quality + self.fresh as u32);
            k.project.run(&mut p, &b.project, faces);
        }
        gpu.lap(&mut enc, "pressure");
        {
            let mut p = enc.begin_compute_pass(&Default::default());
            k.move_velocity.run(&mut p, &b.move_velocity, faces);
            k.fix_velocity.run(&mut p, &b.fix_velocity, faces);
        }
        gpu.lap(&mut enc, "move velocity");
        {
            let mut p = enc.begin_compute_pass(&Default::default());
            k.move_scalars.run(&mut p, &b.move_scalars, cells);
            k.fix_scalars.run(&mut p, &b.fix_scalars, cells);
            let tiles = self.dims.map(|n| n / 8);
            k.tiles.run(&mut p, &b.tiles, tiles);
            k.dilate.run(&mut p, &b.dilate, groups(tiles, G));
        }
        gpu.lap(&mut enc, "move smoke");
        gpu.submit(enc);
        self.had_solids = Some(has_solids);
        self.fresh = false;
        self.now = 1 - self.now;
    }

    /// Works out how the finished frame moves, for the renderer.
    pub fn build_drift(&self, gpu: &Gpu) {
        let mut enc = gpu.encoder();
        // The last step's bindings are the ones that lead to the current state.
        self.k.drift.run(&mut enc.begin_compute_pass(&Default::default()), &self.binds[1 - self.now].drift, groups(self.drift.dims, G));
        gpu.submit(enc);
    }

    pub fn drift(&self) -> &Volume {
        &self.drift
    }

    /// Density, temperature, fuel, flame per cell.
    pub fn scalars(&self) -> &Volume {
        &self.scal[self.now]
    }

    /// Velocity on lower cell faces, one layer larger than the grid.
    pub fn velocity(&self) -> &Volume {
        &self.vel[self.now]
    }

    /// Velocity as the pressure solve left it, before the last advection.
    pub fn projected_velocity(&self) -> &Volume {
        &self.vel[1 - self.now]
    }

    pub fn occupancy(&self) -> &Volume {
        &self.occ[1]
    }

    pub fn stats(&self) -> &wgpu::Buffer {
        &self.stats
    }
}
