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
use std::path::PathBuf;

/// Goes up when the add-on and Swirrel would no longer understand each other.
pub const PROTOCOL: u32 = 1;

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
    /// From the fluid's own space to the world, row by row.
    matrix: [[f64; 4]; 4],
    look: Look,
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
}

/// Answers until the add-on closes the pipe.
pub fn serve() -> Result<()> {
    let gpu = Gpu::headless()?;
    let painter = paint::Painter::new(&gpu);
    let mut service = Service { gpu, painter, fluids: vec![], lamps: vec![] };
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
            "centre": centre,
            "radius": radius,
        }))
    }

    fn draw(&mut self, d: Draw) -> Result<()> {
        let picture = images::read(&d.picture, images::Kind::Colour)?;
        let depth = images::read(&d.depth, images::Kind::Depth)?;
        let around = d.around.as_ref().map(|a| images::read_around(&a.file)).transpose()?;
        let lamp_depths = d
            .lamp_depths
            .iter()
            .map(|p| p.as_ref().map(|p| images::read(p, images::Kind::Depth)).transpose())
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
