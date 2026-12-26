//! Light between the fluid and the rest of the scene, in both directions.

use super::fluid::Fluid;
use super::{Eye, Lamp, LampKind, Lens};
use anyhow::{Context, Result};
use glam::{DVec3, Vec3};
use rayon::prelude::*;
use serde::Serialize;
use std::path::{Path, PathBuf};

/// How many lamps light the fluid. The shader has room for this many.
pub const MAX_LAMPS: usize = 7;

/// A ball around every fluid, in the world.
pub fn bounds(fluids: &[Fluid]) -> (DVec3, f64) {
    let corners: Vec<DVec3> = fluids.iter().flat_map(corners).collect();
    let low = corners.iter().fold(DVec3::INFINITY, |a, b| a.min(*b));
    let high = corners.iter().fold(DVec3::NEG_INFINITY, |a, b| a.max(*b));
    if corners.is_empty() { (DVec3::ZERO, 1.0) } else { ((low + high) * 0.5, ((high - low).length() * 0.5).max(1e-3)) }
}

fn corners(f: &Fluid) -> Vec<DVec3> {
    let m = f.spec.to_world();
    (0..8).map(|k| m.transform_point3((f.origin + f.size() * Vec3::new((k & 1) as f32, (k >> 1 & 1) as f32, (k >> 2) as f32)).as_dvec3())).collect()
}

pub fn toward(l: &Lamp, from: DVec3) -> DVec3 {
    let d = if l.kind == LampKind::Sun { -l.dir } else { l.place - from };
    d.try_normalize().unwrap_or(DVec3::Z)
}

/// The lamps that matter most to the fluid, brightest first, with where to look from for their shadows.
pub fn strongest(lamps: Vec<Lamp>, centre: DVec3, radius: f64) -> Vec<(Lamp, Option<Eye>)> {
    let arriving = |l: &Lamp| {
        let near = if l.kind == LampKind::Sun { 1.0 } else { (l.place - centre).length().max(radius * 0.5) };
        l.color.max_element() as f64 / (near * near)
    };
    let mut lamps: Vec<(f64, Lamp)> = lamps.into_iter().map(|l| (arriving(&l), l)).filter(|l| l.0 > 1e-6).collect();
    lamps.sort_by(|a, b| b.0.total_cmp(&a.0));
    lamps.truncate(MAX_LAMPS);
    lamps.into_iter().map(|(_, l)| (l.clone(), l.shadow.then(|| eye(&l, centre, radius)))).collect()
}

fn eye(l: &Lamp, centre: DVec3, radius: f64) -> Eye {
    let to = toward(l, centre);
    let (right, up) = (-to).any_orthonormal_pair();
    // The camera looks along `-to`, with its sides the right way round.
    let (right, up) = if right.cross(up).dot(to) > 0.0 { (right, up) } else { (up, right) };
    let reach = radius * 1.02;
    let away = (l.place - centre).length();
    let (lens, place, wide) = match l.kind {
        // From far enough back to catch whatever stands in the sun's way.
        LampKind::Sun => (Lens::Flat, centre + to * (reach * 20.0).max(200.0), reach),
        _ if away > radius * 1.3 => (Lens::Perspective, l.place, reach / (away * away - reach * reach).sqrt()),
        _ => (Lens::Round, l.place, 1.0),
    };
    Eye { lens, place, right: right * wide, up: up * wide, forward: -to }
}

#[derive(Debug, Serialize)]
pub struct Fire {
    place: DVec3,
    /// Sent each way, in watts per steradian.
    color: Vec3,
    radius: f64,
}

/// Glow of hot gas. Must match `flame_color` in `render.wgsl`.
fn flame_colour(t: f32, kelvin: f32) -> Vec3 {
    let k = t.clamp(0.35, 2.5) * kelvin;
    let hue = Vec3::from([23587.0, 26160.0, 30942.0].map(|c: f32| (-c * (1.0 / k - 1.0 / 6500.0)).exp()));
    hue / hue.max_element() * t.clamp(0.0, 2.5).powi(2)
}

/// Parts of the domain that each get a lamp. Fixed in place, so the light never jumps between frames.
const FIRE_CELLS: [usize; 3] = [2, 2, 3];

/// Blocks along the longest side, for working out how much light the smoke around a flame soaks up.
const BLOCKS: u32 = 32;

/// How much of the fire's light gets out through its own smoke, on average over all ways out.
/// For blocks of `side` cells. Blocks without fire are left at 1.
fn escaping(f: &Fluid, side: usize) -> ([usize; 3], Vec<f32>) {
    let dims = f.dims.map(|n| n as usize);
    let n = dims.map(|d| d.div_ceil(side));
    let ways: Vec<Vec3> = (0..27).filter(|&k| k != 13).map(|k| (Vec3::new((k % 3) as f32, (k / 3 % 3) as f32, (k / 9) as f32) - 1.0).normalize()).collect();
    let step = f.spec.voxel * side as f32;
    let (low, high) = (f.origin, f.origin + f.size());
    let one = |i: usize| {
        let block = [i % n[0], i / n[0] % n[1], i / n[0] / n[1]];
        let cells = |a: usize| block[a] * side..((block[a] + 1) * side).min(dims[a]);
        if !cells(2).any(|z| cells(1).any(|y| cells(0).any(|x| f.values[x + dims[0] * (y + dims[1] * z)][3] > 1e-3))) {
            return 1.0;
        }
        let from = low + (Vec3::from(block.map(|b| b as f32)) + 0.5) * step;
        let through = |way: &Vec3| {
            let (mut x, mut smoke) = (from + *way * step * 0.5, 0.0);
            while x.cmpge(low).all() && x.cmple(high).all() {
                smoke += f.spec.look.vivid(f.at(x)[0], 0.0).0 * step;
                x += *way * step;
            }
            (-smoke * f.spec.look.density).exp()
        };
        ways.iter().map(through).sum::<f32>() / ways.len() as f32
    };
    (n, (0..n[0] * n[1] * n[2]).into_par_iter().map(one).collect())
}

/// Stands in for the light of the flames.
pub fn fire(f: &Fluid) -> Vec<Fire> {
    if f.spec.liquid || f.spec.look.flame <= 0.0 {
        return vec![];
    }
    let [nx, ny, nz] = f.dims.map(|n| n as usize);
    let count = FIRE_CELLS.iter().product();
    let side = f.dims.iter().max().unwrap().div_ceil(BLOCKS) as usize;
    let (blocks, left) = escaping(f, side);
    // Per part: light in xyz, then where it comes from and how spread out it is, weighed by brightness.
    let empty = || vec![(Vec3::ZERO, DVec3::ZERO, 0.0f64, 0.0f64); count];
    let parts = (0..nz)
        .into_par_iter()
        .fold(empty, |mut parts, z| {
            // Between the middles of eight neighbours, as pictures blend them. Thin flames would come out
            // too bright and too yellow from the cells alone.
            for i in nx * ny * z..nx * ny * (z + 1) {
                let c = [i % nx, i / nx % ny, z];
                let near: [[f32; 4]; 8] = std::array::from_fn(|k| {
                    let n: [usize; 3] = std::array::from_fn(|a| (c[a] + (k >> a & 1)).min(f.dims[a] as usize - 1));
                    f.values[n[0] + nx * (n[1] + ny * n[2])]
                });
                if near.iter().all(|v| v[3] <= 1e-3) {
                    continue;
                }
                let mut light = Vec3::ZERO;
                for spot in 0..8 {
                    let (mut heat, mut flame) = (0.0, 0.0);
                    for (k, v) in near.iter().enumerate() {
                        let w: f32 = (0..3).map(|a| if (k ^ spot) >> a & 1 == 0 { 0.75 } else { 0.25 }).product();
                        heat += w * v[1];
                        flame += w * v[3];
                    }
                    light += flame_colour(heat, f.spec.look.kelvin) * f.spec.look.vivid(0.0, flame).1 / 8.0;
                }
                light *= left[c[0] / side + blocks[0] * (c[1] / side + blocks[1] * (c[2] / side))];
                let x = f.origin + (Vec3::from(c.map(|c| c as f32)) + 1.0) * f.spec.voxel;
                let w = light.element_sum() as f64;
                let [a, b, d]: [usize; 3] = std::array::from_fn(|a| c[a] * FIRE_CELLS[a] / f.dims[a] as usize);
                let p = &mut parts[a + FIRE_CELLS[0] * (b + FIRE_CELLS[1] * d)];
                p.0 += light;
                p.1 += x.as_dvec3() * w;
                p.2 += x.as_dvec3().length_squared() * w;
                p.3 += w;
            }
            parts
        })
        .reduce(empty, |a, b| a.into_iter().zip(b).map(|(a, b)| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3)).collect());
    let m = f.spec.to_world();
    let scale = m.determinant().abs().cbrt();
    // A fluid scaled up in Blender looks the same but larger, so it sends out as much more light.
    let per_cell = f.spec.look.flame * f.spec.voxel.powi(3) * (scale * scale) as f32;
    let all: f64 = parts.iter().map(|p| p.3).sum();
    parts
        .into_iter()
        .filter(|p| p.3 > all * 0.005)
        .map(|(light, x, square, w)| {
            let x = x / w;
            let spread = (square / w - x.length_squared()).max(0.0).sqrt();
            Fire { place: m.transform_point3(x), color: light * per_cell, radius: spread.max(f.spec.voxel as f64) * scale * 0.5 }
        })
        .collect()
}

/// Shadow of a fluid as a stack of tinted sheets, one behind the other as seen from the light.
#[derive(Debug, Serialize)]
pub struct Sheets {
    /// Full floats, red green blue alpha, from the bottom row up, one sheet above another.
    file: PathBuf,
    size: [usize; 2],
    /// For each sheet, the corners it hangs between: bottom left, then right, top right and top left.
    corners: Vec<[DVec3; 4]>,
}

const SHEETS: usize = 8;
const SHEET_SIZE: usize = 128;

pub fn sheets(f: &Fluid, toward: DVec3, path: &Path) -> Result<Option<Sheets>> {
    let (u, v) = toward.any_orthonormal_pair();
    let span = |axis: DVec3| {
        let along = corners(f).into_iter().map(|c| c.dot(axis));
        along.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| (a.min(x), b.max(x)))
    };
    // A little wider than the fluid, so the edges stay clear.
    let wide = |(a, b): (f64, f64)| (a - (b - a) * 0.03, b + (b - a) * 0.03);
    let ((u0, u1), (v0, v1), (w0, w1)) = (wide(span(u)), wide(span(v)), span(toward));
    let m = f.spec.to_world();
    let back = m.inverse();
    let scale = m.determinant().abs().cbrt();
    let look = &f.spec.look;
    let thick = (w1 - w0) / SHEETS as f64;
    let steps = (thick / (f.spec.voxel as f64 * scale)).ceil().clamp(1.0, 64.0) as usize;
    let step = thick / steps as f64;
    let local = (step / scale) as f32;
    // What is left of the light after this much smoke or water, all the way from the lamp.
    let left = |d: f32| {
        if f.spec.liquid {
            // Matches `liquid_shadow` in `studio.wgsl`, with the water's own colour added.
            (0.3 + 0.7 * (-d / (6.0 * f.spec.voxel)).exp()) * (-(Vec3::splat(1.05) - look.color).max(Vec3::ZERO) * 2.0 * d / look.clarity.max(0.01)).exp()
        } else {
            Vec3::splat((-d * look.density).exp())
        }
    };
    let n = SHEET_SIZE;
    let columns: Vec<[Vec3; SHEETS]> = (0..n * n)
        .into_par_iter()
        .map(|i| {
            let (a, b) = (((i % n) as f64 + 0.5) / n as f64, ((i / n) as f64 + 0.5) / n as f64);
            let base = u * (u0 + (u1 - u0) * a) + v * (v0 + (v1 - v0) * b);
            let (mut depth, mut before) = (0.0, Vec3::ONE);
            std::array::from_fn(|s| {
                for k in 0..steps {
                    let x = base + toward * (w1 - (s * steps + k) as f64 * step - 0.5 * step);
                    let v = f.at(back.transform_point3(x).as_vec3());
                    let there = if f.spec.liquid { ((v[3] - 0.3) / 0.4).clamp(0.0, 1.0) } else { look.vivid(v[0], 0.0).0 };
                    depth += there * local;
                }
                let now = left(depth);
                let share = now / before.max(Vec3::splat(1e-6));
                before = now;
                share
            })
        })
        .collect();
    if columns.iter().flatten().all(|c| c.min_element() > 0.99) {
        return Ok(None);
    }
    let pixels: Vec<[f32; 4]> = (0..SHEETS).flat_map(|s| columns.iter().map(move |c| c[s].extend(1.0).to_array())).collect();
    std::fs::write(path, bytemuck::cast_slice(&pixels)).with_context(|| format!("could not write {}", path.display()))?;
    let corners = (0..SHEETS)
        .map(|s| {
            let at = toward * (w1 - (s as f64 + 0.5) * thick);
            [(u0, v0), (u1, v0), (u1, v1), (u0, v1)].map(|(a, b)| at + u * a + v * b)
        })
        .collect();
    Ok(Some(Sheets { file: path.into(), size: [n, n * SHEETS], corners }))
}
