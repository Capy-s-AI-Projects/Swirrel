//! Multigrid pressure solve, shared by the gas and liquid solvers.

use crate::gpu::{Dims, Gpu, Kernel, cells, groups};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LevelParams {
    dims: Dims,
    open_walls: u32,
    coarse: Dims,
    air_gain: f32,
}

struct Level {
    dims: Dims,
    params: wgpu::Buffer,
    red: wgpu::BindGroup,
    black: wgpu::BindGroup,
    /// Transfers to and from the next coarser level: restrict, prolong, coarsen.
    down: Option<[wgpu::BindGroup; 3]>,
}

pub struct Multigrid {
    smooth_red: Kernel,
    smooth_black: Kernel,
    restrict: Kernel,
    prolong: Kernel,
    build: Kernel,
    coarsen: Kernel,
    build_bind: wgpu::BindGroup,
    levels: Vec<Level>,
    /// Finest level. `rhs` and `cell` are filled by the caller, `pressure` holds the result.
    pub pressure: wgpu::Buffer,
    pub rhs: wgpu::Buffer,
    pub cell: wgpu::Buffer,
}

/// Smoothing sweeps each way on every level.
const SWEEPS: u32 = 2;
const COARSEST_SWEEPS: u32 = 12;

impl Multigrid {
    /// `open_walls` bits: -x +x -y +y -z +z.
    pub fn new(gpu: &Gpu, dims: Dims, open_walls: u32) -> Self {
        let m = gpu.module("pressure", &[include_str!("../shaders/pressure.wgsl")]);
        let k = |e| gpu.kernel(&m, e);
        let (smooth_red, smooth_black) = (k("smooth_red"), k("smooth_black"));
        let (restrict, prolong) = (k("restrict_residual"), k("prolong"));
        let (build, coarsen) = (k("build_weights"), k("coarsen_weights"));

        let mut sizes = vec![dims];
        while sizes.last().unwrap().iter().all(|&n| n >= 4) {
            let d = sizes.last().unwrap();
            sizes.push([d[0].div_ceil(2), d[1].div_ceil(2), d[2].div_ceil(2)]);
        }
        let bufs: Vec<[wgpu::Buffer; 3]> =
            sizes.iter().map(|&d| ["p", "b", "w"].map(|n| gpu.storage(n, cells(d) * 4))).collect();
        let cell = gpu.storage("cell", cells(dims) * 4);

        let mut levels = Vec::new();
        for (i, &d) in sizes.iter().enumerate() {
            let coarse = sizes.get(i + 1).copied().unwrap_or([1; 3]);
            // Distance from a cell centre to the zero-pressure plane, in cells of level `l`.
            let air = |l: usize| 0.5 + 0.5 / (1u64 << l) as f32;
            let air_gain = air(i) / air(i + 1);
            let params = gpu.uniform("level", &LevelParams { dims: d, open_walls, coarse, air_gain });
            let [p, b, w] = &bufs[i];
            let u = || (0, params.as_entire_binding());
            let own = [u(), entry(1, p), entry(2, b), entry(3, w)];
            let down = bufs.get(i + 1).map(|[cp, cb, cw]| {
                let (cp, cb, cw) = (entry(4, cp), entry(5, cb), entry(6, cw));
                [
                    restrict.bind(gpu, &[own.as_slice(), &[cp.clone(), cb]].concat()),
                    prolong.bind(gpu, &[own.as_slice(), &[cp]].concat()),
                    coarsen.bind(gpu, &[u(), own[3].clone(), cw]),
                ]
            });
            let (red, black) = (smooth_red.bind(gpu, &own), smooth_black.bind(gpu, &own));
            levels.push(Level { dims: d, red, black, down, params });
        }
        let [p, b, w] = bufs.into_iter().next().unwrap();
        let build_bind = build.bind(
            gpu,
            &[(0, levels[0].params.as_entire_binding()), (3, w.as_entire_binding()), (7, cell.as_entire_binding())],
        );
        Self {
            smooth_red, smooth_black, restrict, prolong, build, coarsen, build_bind, levels,
            pressure: p, rhs: b, cell,
        }
    }

    /// Rebuilds the operator after `cell` changes.
    pub fn update_cells(&self, pass: &mut wgpu::ComputePass) {
        self.build.run(pass, &self.build_bind, groups(self.levels[0].dims, [4; 3]));
        for (i, l) in self.levels.iter().enumerate() {
            if let Some([_, _, c]) = &l.down {
                self.coarsen.run(pass, c, groups(self.levels[i + 1].dims, [4; 3]));
            }
        }
    }

    fn smooth(&self, pass: &mut wgpu::ComputePass, l: &Level, sweeps: u32, red_first: bool) {
        let n = groups([l.dims[0].div_ceil(2), l.dims[1], l.dims[2]], [8, 8, 4]);
        for _ in 0..sweeps {
            if red_first {
                self.smooth_red.run(pass, &l.red, n);
                self.smooth_black.run(pass, &l.black, n);
            } else {
                self.smooth_black.run(pass, &l.black, n);
                self.smooth_red.run(pass, &l.red, n);
            }
        }
    }

    /// Runs V-cycles, starting from whatever `pressure` already holds.
    pub fn solve(&self, pass: &mut wgpu::ComputePass, cycles: u32) {
        let last = self.levels.len() - 1;
        for _ in 0..cycles {
            for i in 0..last {
                let l = &self.levels[i];
                self.smooth(pass, l, SWEEPS, true);
                self.restrict.run(pass, &l.down.as_ref().unwrap()[0], groups(self.levels[i + 1].dims, [4; 3]));
            }
            self.smooth(pass, &self.levels[last], COARSEST_SWEEPS, true);
            for l in self.levels[..last].iter().rev() {
                self.prolong.run(pass, &l.down.as_ref().unwrap()[1], groups(l.dims, [4; 3]));
                self.smooth(pass, l, SWEEPS, false);
            }
        }
    }
}

fn entry(binding: u32, buf: &wgpu::Buffer) -> (u32, wgpu::BindingResource<'_>) {
    (binding, buf.as_entire_binding())
}
