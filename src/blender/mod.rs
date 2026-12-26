//! Swirrel's side of the render engine in Blender. The add-on starts `swirrel blender` and sends one
//! line of JSON at a time: `prepare` says which fluids and lamps there are and gets back what the rest
//! of the scene needs, and `draw` puts the fluids into Blender's picture of it.
//!
//! Places are in Blender's world: metres, Z up. See docs/RENDER_ENGINE.md.

mod fluid;
mod images;
mod light;
mod paint;

use crate::gpu::Gpu;
use anyhow::{Context, Result};
use fluid::Fluid;
use glam::{DMat4, DVec3, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Goes up when the add-on and Swirrel would no longer understand each other.
pub const PROTOCOL: u32 = 2;

#[derive(Deserialize)]
#[serde(tag = "do", rename_all = "snake_case")]
enum Ask {
    Hello,
    Prepare(Prepare),
    Draw(Draw),
}

#[derive(Deserialize)]
struct Prepare {
    fluids: Vec<FluidSpec>,
    lamps: Vec<Lamp>,
    /// Which way is up, or toward the light if there are no lamps.
    #[serde(default = "up")]
    up: Vec3,
    /// Where to put files.
    folder: PathBuf,
}

fn up() -> Vec3 {
    Vec3::Z
}

#[derive(Clone, PartialEq, Deserialize)]
pub struct FluidSpec {
    file: PathBuf,
    liquid: bool,
    /// Metres per cell of the solver.
    voxel: f32,
    /// Size of the domain. Older exports do not say.
    #[serde(default)]
    size: Option<Vec3>,
    #[serde(default = "usual_fps")]
    fps: f32,
    /// From the fluid's own space to the world, row by row.
    matrix: [[f64; 4]; 4],
    look: Look,
}

fn usual_fps() -> f32 {
    24.0
}

impl FluidSpec {
    fn to_world(&self) -> DMat4 {
        DMat4::from_cols_array_2d(&self.matrix).transpose()
    }
}

#[derive(Clone, Copy, PartialEq, Deserialize)]
struct Look {
    color: Vec3,
    density: f32,
    anisotropy: f32,
    flame: f32,
    kelvin: f32,
    clarity: f32,
    ior: f32,
    #[serde(default)]
    contrast: f32,
    #[serde(default)]
    detail: f32,
}

impl Look {
    /// Density and flame as shown. Must match `vivid` in `render.wgsl`.
    fn vivid(&self, density: f32, flame: f32) -> (f32, f32) {
        if self.contrast <= 0.0 {
            return (density, flame);
        }
        let up = |x: f32| x.max(0.0).powf(self.contrast);
        (density * up((density.max(0.0) / 0.5 + 0.4) / 1.4), flame * up(flame / 0.55))
    }
}

#[derive(Clone, Debug, Deserialize)]
struct Lamp {
    kind: LampKind,
    place: DVec3,
    /// The way it shines.
    dir: DVec3,
    /// Light arriving from a sun, or sent each way by any other lamp.
    color: Vec3,
    #[serde(default)]
    radius: f32,
    /// Cosines of the angles where a spot's cone ends and where it starts to fade.
    #[serde(default)]
    cone: Option<[f32; 2]>,
    #[serde(default = "yes")]
    shadow: bool,
}

fn yes() -> bool {
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum LampKind {
    Sun,
    Point,
    Spot,
    Area,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Lens {
    Flat,
    Perspective,
    Round,
}

/// A camera. A flat or perspective one sees as far as `right` and `up` reach at the edges of its
/// picture, in metres, or in metres for each metre of depth.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Eye {
    pub lens: Lens,
    pub place: DVec3,
    pub right: DVec3,
    pub up: DVec3,
    pub forward: DVec3,
}

#[derive(Deserialize)]
struct Draw {
    camera: Eye,
    /// Blender's picture without the fluid.
    picture: PathBuf,
    /// Its depth, sharper by a whole number.
    depth: PathBuf,
    #[serde(default)]
    around: Option<Around>,
    /// Depth from each lamp, in the order `prepare` gave them.
    #[serde(default)]
    lamp_depths: Vec<Option<PathBuf>>,
    frame: u32,
    /// Where the finished picture goes: full floats, red green blue alpha, from the bottom row up.
    out: PathBuf,
}

#[derive(Deserialize)]
struct Around {
    file: PathBuf,
    /// The helper moves it when the first choice turns out to be inside something.
    place: DVec3,
}

struct Service {
    gpu: Gpu,
    painter: paint::Painter,
    fluids: Vec<Fluid>,
    lamps: Vec<(Lamp, Option<Eye>)>,
    /// The surroundings, which stay the same while only the camera moves.
    seen: Vec<(images::Stamp, Arc<images::Image<[f32; 4]>>)>,
}

/// Answers until the add-on closes the pipe.
pub fn serve() -> Result<()> {
    let gpu = Gpu::headless()?;
    let painter = paint::Painter::new(&gpu);
    let mut service = Service { gpu, painter, fluids: vec![], lamps: vec![], seen: vec![] };
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let answer = serde_json::from_str(&line)
            .context("the add-on asked for something this Swirrel does not know. Update both")
            .and_then(|ask| service.answer(ask))
            .unwrap_or_else(|e| json!({ "error": format!("{e:#}") }));
        let mut out = std::io::stdout().lock();
        writeln!(out, "{answer}")?;
        out.flush()?;
    }
    Ok(())
}

impl Service {
    fn answer(&mut self, ask: Ask) -> Result<serde_json::Value> {
        match ask {
            Ask::Hello => Ok(json!({ "protocol": PROTOCOL, "version": env!("CARGO_PKG_VERSION"), "gpu": self.gpu.name })),
            Ask::Prepare(p) => self.prepare(p),
            Ask::Draw(d) => self.draw(d).map(|()| json!({ "done": true })),
        }
    }

    fn prepare(&mut self, p: Prepare) -> Result<serde_json::Value> {
        let mut kept = std::mem::take(&mut self.fluids);
        for spec in p.fluids {
            // Drawing the same frame again, after moving the camera or a lamp, needs no reading.
            let same = kept.iter().position(|f| f.is_from(&spec)).map(|i| kept.swap_remove(i));
            let fluid = match same {
                Some(mut f) => {
                    f.spec = spec;
                    f.lit = None;
                    f
                }
                None => Fluid::open(&self.gpu, spec)?,
            };
            self.fluids.push(fluid);
        }
        let (centre, radius) = light::bounds(&self.fluids);
        self.lamps = light::strongest(p.lamps, centre, radius);
        let toward = self.lamps.first().map_or(p.up.as_dvec3(), |(l, _)| light::toward(l, centre));
        let mut sheets = vec![];
        let mut fire = vec![];
        for (i, f) in self.fluids.iter().enumerate() {
            fire.extend(light::fire(f));
            sheets.extend(light::sheets(f, toward, &p.folder.join(format!("sheets_{i}.bin")))?);
        }
        Ok(json!({
            "fire": fire,
            "sheets": sheets,
            "lamp_eyes": self.lamps.iter().map(|(_, eye)| eye).collect::<Vec<_>>(),
            "liquid": self.fluids.iter().any(|f| f.spec.liquid),
            "centre": centre,
            "radius": radius,
        }))
    }

    /// Reads a file of the surroundings, or takes it from last time if it has not changed.
    fn see(&mut self, path: &Path, read: impl Fn(&Path) -> Result<images::Image<[f32; 4]>>) -> Result<Arc<images::Image<[f32; 4]>>> {
        let stamp = images::stamp(path)?;
        if let Some((_, image)) = self.seen.iter().find(|s| s.0 == stamp) {
            return Ok(image.clone());
        }
        let image = Arc::new(read(path)?);
        self.seen.retain(|s| s.0.0 != stamp.0);
        self.seen.push((stamp, image.clone()));
        for f in &mut self.fluids {
            f.lit = None;
        }
        Ok(image)
    }

    fn draw(&mut self, d: Draw) -> Result<()> {
        let picture = images::read(&d.picture, images::Kind::Colour)?;
        let depth = images::read(&d.depth, images::Kind::Depth)?;
        let around = d.around.as_ref().map(|a| self.see(&a.file, images::read_around)).transpose()?;
        let lamp_depths = d
            .lamp_depths
            .iter()
            .map(|p| p.as_ref().map(|p| self.see(p, |p| images::read(p, images::Kind::Depth))).transpose())
            .collect::<Result<Vec<_>>>()?;
        let scene = paint::Scene {
            camera: d.camera,
            picture,
            depth,
            around: around.zip(d.around.map(|a| a.place)),
            lamps: &self.lamps,
            lamp_depths,
            frame: d.frame,
        };
        let done = self.painter.paint(&self.gpu, &mut self.fluids, &scene)?;
        images::write_raw(&d.out, &done, scene.picture.size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::vdb;
    use images::Image;

    const N: usize = 32;

    /// A ball of fluid 0.8 m wide in the middle of a 1 m box, written and read like any export.
    fn ball(gpu: &Gpu, liquid: bool, matrix: DMat4) -> Fluid {
        let voxel = 1.0 / N as f64;
        // Liquid is stored twice as fine, with an empty ring around it.
        let (n, cell, start) = if liquid { (2 * N + 2, voxel / 2.0, -voxel / 2.0) } else { (N, voxel, 0.0) };
        let inside = |i: usize| {
            let r = [i % n, i / n % n, i / n / n].map(|c| start + (c as f64 + 0.5) * cell - 0.5).iter().map(|x| x * x).sum::<f64>().sqrt();
            (0.5 + (0.4 - r) / (2.0 * cell)).clamp(0.0, 1.0) as f32
        };
        let grid = |name| vdb::Grid { name, dims: [n; 3], voxel: cell, origin: [start; 3], data: vdb::Data::Float(&inside), threshold: 1e-3 };
        let grids = if liquid { vec![grid("surface")] } else { vec![grid("density"), grid("temperature"), grid("flame")] };
        static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let file = std::env::temp_dir().join(format!("swirrel-ball-{}-{count}.vdb", std::process::id()));
        vdb::write(&file, &grids).unwrap();
        let look = Look { color: Vec3::splat(0.8), density: 9.0, anisotropy: 0.2, flame: 3.0, kelvin: 1500.0, clarity: 1.0, ior: 1.33, contrast: 0.0, detail: 0.0 };
        let m = matrix.transpose().to_cols_array_2d();
        let f = Fluid::open(gpu, FluidSpec { file: file.clone(), liquid, voxel: voxel as f32, size: Some(Vec3::ONE), fps: 24.0, matrix: m, look }).unwrap();
        std::fs::remove_file(file).unwrap();
        f
    }

    const SIZE: [u32; 2] = [48, 32];

    /// Looks along Y from 3 m away at something `depth` metres off, with a striped picture behind.
    fn shoot(gpu: &Gpu, fluids: &mut [Fluid], matrix: DMat4, depth: f32, alpha: f32) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
        let s = matrix.x_axis.length();
        let picture: Vec<[f32; 4]> = (0..SIZE[0] * SIZE[1]).map(|i| [0.2, 0.3 + 0.1 * (i % 3) as f32, 0.7, alpha]).collect();
        let sun = Lamp { kind: LampKind::Sun, place: DVec3::ZERO, dir: -DVec3::Z, color: Vec3::ONE, radius: 0.0, cone: None, shadow: false };
        let axis = |a: DVec3| matrix.transform_vector3(a) / s;
        let scene = paint::Scene {
            camera: Eye {
                lens: Lens::Perspective,
                place: matrix.transform_point3(DVec3::new(0.5, -2.5, 0.5)),
                right: axis(DVec3::X) * 0.3,
                up: axis(DVec3::Z) * 0.2,
                forward: axis(DVec3::Y),
            },
            picture: Image { size: SIZE, pixels: picture.clone() },
            depth: Image { size: SIZE.map(|n| n * 2), pixels: vec![[depth * s as f32, 0.0, 0.0, 0.0]; (SIZE[0] * SIZE[1] * 4) as usize] },
            around: None,
            lamps: &[(Lamp { dir: axis(sun.dir), ..sun }, None)],
            lamp_depths: vec![],
            frame: 1,
        };
        (picture, paint::Painter::new(gpu).paint(gpu, fluids, &scene).unwrap())
    }

    fn at(p: &[[f32; 4]], x: u32, y: u32) -> [f32; 4] {
        p[(y * SIZE[0] + x) as usize]
    }

    #[test]
    fn fluid_sits_between_what_is_in_front_and_behind() {
        let gpu = Gpu::headless().unwrap();
        for liquid in [false, true] {
            let mut fluids = [ball(&gpu, liquid, DMat4::IDENTITY)];
            // Something right in front hides the fluid without a trace.
            let (before, after) = shoot(&gpu, &mut fluids, DMat4::IDENTITY, 1.0, 1.0);
            assert_eq!(before, after);
            let (before, after) = shoot(&gpu, &mut fluids, DMat4::IDENTITY, 10.0, 1.0);
            assert_eq!(at(&before, 0, 0), at(&after, 0, 0), "nothing changes beside the fluid");
            let (b, a) = (at(&before, 24, 16), at(&after, 24, 16));
            assert!((0..3).any(|c| (a[c] - b[c]).abs() > 0.05), "{b:?} should differ from {a:?}");
            // Something halfway in hides half the smoke.
            if !liquid {
                let half = at(&shoot(&gpu, &mut fluids, DMat4::IDENTITY, 3.0, 1.0).1, 24, 16);
                assert!(half[2] > a[2] + 0.005 && half[2] < b[2] - 0.05, "{half:?}");
            }
            assert!(after.iter().flatten().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn a_moved_turned_and_scaled_fluid_looks_the_same() {
        let gpu = Gpu::headless().unwrap();
        let turn = glam::DQuat::from_euler(glam::EulerRot::XYZ, 0.3, -0.7, 1.9);
        let m = DMat4::from_scale_rotation_translation(DVec3::splat(3.0), turn, DVec3::new(20.0, -7.0, 4.0));
        for liquid in [false, true] {
            let (_, a) = shoot(&gpu, &mut [ball(&gpu, liquid, DMat4::IDENTITY)], DMat4::IDENTITY, 10.0, 1.0);
            let (_, b) = shoot(&gpu, &mut [ball(&gpu, liquid, m)], m, 10.0, 1.0);
            let off = a.iter().zip(&b).map(|(a, b)| (0..3).map(|c| (a[c] - b[c]).abs()).fold(0.0, f32::max)).sum::<f32>() / a.len() as f32;
            assert!(off < 0.004, "liquid {liquid}: {off}");
        }
    }

    #[test]
    fn a_transparent_film_stays_transparent_beside_the_fluid() {
        let gpu = Gpu::headless().unwrap();
        for liquid in [false, true] {
            let (_, p) = shoot(&gpu, &mut [ball(&gpu, liquid, DMat4::IDENTITY)], DMat4::IDENTITY, 1e10, 0.0);
            assert_eq!(at(&p, 0, 0)[3], 0.0);
            assert!(at(&p, 24, 16)[3] > 0.02, "{:?}", at(&p, 24, 16));
        }
    }

    #[test]
    fn fire_and_shadow_match_the_fluid() {
        let gpu = Gpu::headless().unwrap();
        let f = ball(&gpu, false, DMat4::from_scale(DVec3::splat(2.0)));
        let fire = light::fire(&f);
        assert_eq!(fire.len(), 12);
        let folder = std::env::temp_dir();
        let file = folder.join(format!("swirrel-sheets-{}.bin", std::process::id()));
        assert!(light::sheets(&f, DVec3::new(0.3, 0.2, 0.9).normalize(), &file).unwrap().is_some());
        let sheets: Vec<f32> = bytemuck::pod_collect_to_vec(&std::fs::read(&file).unwrap());
        std::fs::remove_file(file).unwrap();
        // Straight through the middle, all sheets together leave as much as 0.8 m of this smoke does.
        let n = 128;
        let left: f32 = (0..8).map(|s| sheets[(s * n * n + n / 2 * n + n / 2) * 4]).product();
        let want = (-0.8f32 * 9.0).exp();
        assert!((left.ln() / want.ln() - 1.0).abs() < 0.08, "{left} and {want}");
    }
}
