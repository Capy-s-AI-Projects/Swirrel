//! One frame of an export, back on the GPU.

use super::FluidSpec;
use crate::export::vdb;
use crate::gpu::{Dims, Gpu, Volume};
use crate::render::Lighting;
use crate::scene::SimUniform;
use crate::sim::{gas::DRIFT, liquid::DETAIL, upload};
use anyhow::{Context, Result, bail};
use glam::Vec3;
use rayon::prelude::*;
use std::time::SystemTime;

pub struct Fluid {
    pub spec: FluidSpec,
    changed: Option<SystemTime>,
    /// Cells of the solver, whose size is `spec.voxel`.
    pub dims: Dims,
    pub origin: Vec3,
    pub uniform: wgpu::Buffer,
    pub field: Volume,
    pub occupancy: Volume,
    /// How gas moves, or nothing if the export left it out.
    pub drift: Option<Volume>,
    /// The same field for the CPU. Gas: density, temperature, nothing, flame. Liquid: fill, last.
    pub values: Vec<[f32; 4]>,
    /// The light in it, and more of it for the other lamps, until something but the camera changes.
    pub lit: Option<(Lighting, Volume)>,
}

fn changed(spec: &FluidSpec) -> Option<SystemTime> {
    std::fs::metadata(&spec.file).and_then(|m| m.modified()).ok()
}

impl Fluid {
    pub fn is_from(&self, spec: &FluidSpec) -> bool {
        let s = &self.spec;
        (&s.file, s.liquid, s.voxel, s.size) == (&spec.file, spec.liquid, spec.voxel, spec.size) && self.changed == changed(spec)
    }

    pub fn open(gpu: &Gpu, spec: FluidSpec) -> Result<Self> {
        let what = || format!("could not read {}", spec.file.display());
        let changed = changed(&spec);
        let bytes = std::fs::read(&spec.file).with_context(what)?;
        let names: &[&str] = if spec.liquid { &["surface"] } else { &["density", "temperature", "flame", "velocity"] };
        let (velocity, grids): (Vec<_>, Vec<_>) = vdb::read(&bytes, names).with_context(what)?.into_iter().partition(|g| g.name == "velocity");
        let first = grids.first().with_context(|| format!("{} holds no fluid", spec.file.display()))?;
        // Liquid is stored finer than it was solved, with one empty cell added all around.
        let (detail, ring) = if spec.liquid { (DETAIL, 1) } else { (1, 0) };
        let origin = Vec3::from(first.origin.map(|o| (o + ring as f64 * first.voxel) as f32));
        let dims: Dims = match spec.size {
            Some(size) => (size / spec.voxel).to_array().map(|n| ((n / 8.0).round() as u32).max(1) * 8),
            None => {
                let reach = grids.iter().fold([0; 3], |r, g| std::array::from_fn(|a| r[a].max(g.reach()[a])));
                reach.map(|n| (n as u32).div_ceil(detail).max(1).next_multiple_of(8))
            }
        };
        let fine = dims.map(|n| n * detail);
        let most = gpu.device.limits().max_texture_dimension_3d;
        if fine.iter().any(|n| *n > most) {
            bail!("the GPU cannot handle a grid this large");
        }
        let mut values = vec![[0.0f32; 4]; fine.iter().map(|n| *n as usize).product()];
        for g in &grids {
            let slot = match g.name.as_str() {
                "density" => 0,
                "temperature" => 1,
                _ => 3,
            };
            g.each(|at, v| {
                let c = at.map(|n| (n as u32).wrapping_sub(ring));
                if (0..3).all(|a| c[a] < fine[a]) {
                    values[(c[0] + fine[0] * (c[1] + fine[1] * c[2])) as usize][slot] = v[0];
                }
            });
        }
        let field = gpu.checked(|| gpu.volume("fluid", fine))?;
        upload(gpu, &field, &values, 0);
        let tiles = dims.map(|n| n / 8);
        let occupancy = gpu.volume("blocks", tiles);
        upload(gpu, &occupancy, &busy(&values, fine, tiles), 0);
        let drift = velocity.first().map(|g| {
            let slow = dims.map(|n| n / DRIFT);
            // Each block here is 2 x 2 x 2 of the export's. Those without gas are zero and do not count.
            let mut sums = vec![[0.0f32; 4]; slow.iter().map(|n| *n as usize).product()];
            g.each(|at, v| {
                let c = at.map(|n| n as u32 * 2 / DRIFT);
                if (0..3).all(|a| c[a] < slow[a]) {
                    let s = &mut sums[(c[0] + slow[0] * (c[1] + slow[1] * c[2])) as usize];
                    *s = [s[0] + v[0], s[1] + v[1], s[2] + v[2], s[3] + 1.0];
                }
            });
            let mean: Vec<_> = sums.iter().map(|s| [s[0], s[1], s[2], 0.0].map(|x| x / s[3].max(1.0))).collect();
            let drift = gpu.volume("fluid drift", slow);
            upload(gpu, &drift, &mean, 0);
            drift
        });
        let uniform = gpu.uniform("grid", &SimUniform::grid(dims, origin, spec.voxel));
        Ok(Self { spec, changed, dims, origin, uniform, field, occupancy, drift, values, lit: None })
    }

    pub fn size(&self) -> Vec3 {
        Vec3::from(self.dims.map(|n| n as f32)) * self.spec.voxel
    }

    /// Seconds into the run, going by the number at the end of the file's name.
    pub fn time(&self) -> f32 {
        let name = self.spec.file.file_stem().unwrap_or_default().to_string_lossy();
        let number = name.rsplit(|c: char| !c.is_ascii_digit()).next().and_then(|n| n.parse::<f32>().ok());
        (number.unwrap_or(1.0) - 1.0) / self.spec.fps
    }

    /// The field at a place in the fluid's own space, and nothing outside the domain.
    pub fn at(&self, x: Vec3) -> [f32; 4] {
        let fine = self.field.dims;
        let cell = self.size() / Vec3::from(fine.map(|n| n as f32));
        let p = (x - self.origin) / cell;
        if p.min_element() < 0.0 || (Vec3::from(fine.map(|n| n as f32)) - p).min_element() < 0.0 {
            return [0.0; 4];
        }
        let p = p - 0.5;
        let (low, f) = (p.floor(), p - p.floor());
        let mut out = [0.0; 4];
        for k in 0..8 {
            let o = [k & 1, k >> 1 & 1, k >> 2];
            let c: [usize; 3] = std::array::from_fn(|a| (low[a] as i32 + o[a]).clamp(0, fine[a] as i32 - 1) as usize);
            let w: f32 = (0..3).map(|a| if o[a] == 1 { f[a] } else { 1.0 - f[a] }).product();
            let v = self.values[c[0] + fine[0] as usize * (c[1] + fine[1] as usize * c[2])];
            (0..4).for_each(|i| out[i] += w * v[i]);
        }
        out
    }
}

/// The most there is in each block or the ones touching it, so the renderer can skip empty ones.
fn busy(values: &[[f32; 4]], fine: Dims, tiles: Dims) -> Vec<[f32; 4]> {
    let [fx, fy, fz] = fine.map(|n| n as usize);
    let [tx, ty, tz] = tiles.map(|n| n as usize);
    let side = fx / tx;
    let own: Vec<f32> = (0..tx * ty * tz)
        .into_par_iter()
        .map(|i| {
            let [x, y, z] = [i % tx, i / tx % ty, i / tx / ty].map(|c| c * side);
            let mut most = 0.0f32;
            for z in z..(z + side).min(fz) {
                for y in y..(y + side).min(fy) {
                    let row = fx * (y + fy * z);
                    most = values[row + x..row + x + side].iter().fold(most, |m, v| m.max(v[0]).max(v[3]));
                }
            }
            most
        })
        .collect();
    let near = |c: usize, n: usize| c.saturating_sub(1)..=(c + 1).min(n - 1);
    (0..own.len())
        .map(|i| {
            let mut most = 0.0f32;
            for z in near(i / tx / ty, tz) {
                for y in near(i / tx % ty, ty) {
                    near(i % tx, tx).for_each(|x| most = most.max(own[x + tx * (y + ty * z)]));
                }
            }
            [most; 4]
        })
        .collect()
}
