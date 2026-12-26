//! Baking a project to a folder Blender can open in one click.

pub mod blender;
pub mod film;
pub mod vdb;

use crate::gpu::Gpu;
use crate::graph::MeshCache;
use crate::project::Project;
use crate::scene::{Fluid, Scene};
use crate::sim::{Runner, Simulation};
use anyhow::{Context, Result, anyhow, bail};
use half::f16;
use rayon::prelude::*;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::mpsc;

/// Runs a project from its first frame on its own simulation, writing one VDB per frame.
pub struct Bake {
    pub dir: PathBuf,
    pub done: u32,
    pub total: u32,
    pub bytes: u64,
    name: String,
    project: Project,
    velocity: bool,
    runner: Runner,
    first: Scene,
    meshes: MeshCache,
    /// Frames are compressed and written off the main thread, at most two waiting at a time.
    jobs: Option<mpsc::SyncSender<Job>>,
    results: mpsc::Receiver<Result<u64>>,
    writer: Option<std::thread::JoinHandle<()>>,
}

struct Job {
    path: PathBuf,
    fps: f32,
    volumes: Volumes,
    voxel: f32,
    origin: [f64; 3],
    velocity: bool,
}

enum Volumes {
    Gas { dims: [u32; 3], scalars: Vec<[f16; 4]>, faces: Vec<[f16; 4]> },
    Liquid { dims: [u32; 3], field: Vec<[f16; 4]> },
}

/// A folder or file that does not exist yet, so an export never replaces an earlier one.
pub fn fresh_dir(parent: &Path, name: &str) -> PathBuf {
    let (stem, end) = name.rfind('.').filter(|i| *i > 0).map_or((name, ""), |i| name.split_at(i));
    (1..)
        .map(|n| parent.join(if n == 1 { name.to_string() } else { format!("{stem}_v{n:03}{end}") }))
        .find(|p| !p.exists())
        .unwrap()
}

/// Keeps names safe for file systems and Blender.
pub fn safe_name(name: &str) -> String {
    let s: String = name.chars().map(|c| if c.is_alphanumeric() || "-_".contains(c) { c } else { '_' }).collect();
    let s = s.trim_matches('_');
    if s.is_empty() { "swirrel".into() } else { s.into() }
}

impl Bake {
    pub fn start(gpu: &Gpu, project: &Project, parent: &Path, name: &str, velocity: bool) -> Result<Self> {
        let mut meshes = MeshCache::default();
        let (first, _) = project.graph.evaluate(0.0, project.fps, &mut meshes).map_err(|i| anyhow!(i.text))?;
        let name = safe_name(name);
        std::fs::create_dir_all(parent).with_context(|| format!("could not create {}", parent.display()))?;
        let dir = fresh_dir(parent, &name);
        std::fs::create_dir(&dir).with_context(|| format!("could not create {}", dir.display()))?;
        let (jobs, inbox) = mpsc::sync_channel::<Job>(2);
        let (report, results) = mpsc::channel();
        let writer = std::thread::spawn(move || {
            for job in inbox {
                if report.send(job.write()).is_err() {
                    break;
                }
            }
        });
        Ok(Self {
            runner: Runner::new(gpu, &first)?,
            dir,
            done: 0,
            total: project.frames,
            bytes: 0,
            name,
            project: project.clone(),
            velocity,
            first,
            meshes,
            jobs: Some(jobs),
            results,
            writer: Some(writer),
        })
    }

    /// Simulates and queues one frame. Returns true once everything is on disk.
    pub fn step(&mut self, gpu: &Gpu) -> Result<bool> {
        if self.done < self.total {
            let time = self.done as f32 / self.project.fps;
            let (scene, _) =
                self.project.graph.evaluate(time, self.project.fps, &mut self.meshes).map_err(|i| anyhow!(i.text))?;
            self.runner.advance(gpu, &scene, true)?;
            let volumes = match &self.runner.sim {
                Simulation::Gas(g) => Volumes::Gas {
                    dims: g.dims,
                    scalars: gpu.read_volume(g.scalars())?,
                    faces: if self.velocity { gpu.read_volume(g.velocity())? } else { vec![] },
                },
                Simulation::Liquid(l) => Volumes::Liquid { dims: l.field().dims, field: gpu.read_volume(l.field())? },
            };
            self.done += 1;
            let job = Job {
                path: self.dir.join(format!("{}_{:04}.vdb", self.name, self.done)),
                fps: self.project.fps,
                volumes,
                voxel: scene.domain.voxel(),
                origin: scene.domain.origin().to_array().map(f64::from),
                velocity: self.velocity,
            };
            if self.jobs.as_ref().is_none_or(|j| j.send(job).is_err()) {
                self.collect()?;
                bail!("the file writer stopped unexpectedly");
            }
        }
        self.collect()?;
        if self.done < self.total {
            return Ok(false);
        }
        self.finish()?;
        Ok(true)
    }

    fn collect(&mut self) -> Result<()> {
        while let Ok(r) = self.results.try_recv() {
            self.bytes += r?;
        }
        Ok(())
    }

    /// Waits for the writer, then adds the files that describe the bake. Also used when stopping
    /// early, so the frames already written are still usable.
    pub fn finish(&mut self) -> Result<()> {
        drop(self.jobs.take());
        if let Some(w) = self.writer.take() {
            w.join().map_err(|_| anyhow!("the file writer crashed"))?;
        }
        self.collect()?;
        std::fs::write(self.manifest(), serde_json::to_string_pretty(&self.describe())?)?;
        std::fs::write(self.dir.join("open_in_blender.py"), blender::SCRIPT)?;
        self.project.save(&self.dir.join(format!("{}.swirrel", self.name)))
    }

    pub fn manifest(&self) -> PathBuf {
        self.dir.join("swirrel.json")
    }

    fn describe(&self) -> serde_json::Value {
        let l = &self.first.look;
        let c = &self.project.camera;
        json!({
            "swirrel": 1,
            "name": self.name,
            "kind": if matches!(self.first.fluid, Fluid::Gas(_)) { "gas" } else { "liquid" },
            "first_file": format!("{}_0001.vdb", self.name),
            "frames": self.done,
            "fps": self.project.fps,
            "velocity": self.velocity,
            "voxel": self.first.domain.voxel(),
            "domain": { "origin": self.first.domain.origin().to_array(), "size": self.first.domain.extent().to_array() },
            "look": {
                "color": l.color, "density": l.density, "anisotropy": l.anisotropy, "flame": l.flame,
                "kelvin": l.kelvin, "clarity": l.clarity, "ior": l.ior, "contrast": l.contrast, "detail": l.detail,
                "sun": l.sun, "sun_direction": l.sun_dir, "ambient": l.ambient, "background": l.background,
                "exposure": l.exposure, "ground": l.ground,
            },
            "camera": { "eye": c.eye(), "target": c.target, "fov": c.fov },
        })
    }
}

impl Job {
    fn write(self) -> Result<u64> {
        let v = self.voxel;
        // Within an eighth of a cell per frame, far less than motion blur can show.
        let drift = v * self.fps / 4.0;
        let size = |d: [u32; 3]| d.map(|n| n as usize);
        let bytes = match &self.volumes {
            Volumes::Gas { dims, scalars, faces } => {
                let [nx, ny, _] = size(*dims);
                let channel = |c: usize| move |i: usize| rounded(scalars[i][c].to_f32());
                let (density, flame) = (channel(0), channel(3));
                // Heat and movement matter only where there is something to see.
                let seen = |i: usize| scalars[i][0].to_f32().max(scalars[i][3].to_f32()) >= 0.002;
                let temperature = |i: usize| if seen(i) { rounded(scalars[i][1].to_f32()) } else { 0.0 };
                // Motion blur needs no more than the average of every 2 x 2 x 2 cells. One ring further out
                // keeps the edges of the smoke from slowing down.
                let half = size(*dims).map(|n| n / 2);
                let block = |i: usize| [i % half[0], i / half[0] % half[1], i / half[0] / half[1]];
                let inner = |c: [usize; 3]| (0..8).map(move |k| c[0] * 2 + k % 2 + nx * (c[1] * 2 + k / 2 % 2 + ny * (c[2] * 2 + k / 4)));
                let busy: Vec<bool> = (0..if self.velocity { half.iter().product() } else { 0 }).into_par_iter().map(|i| inner(block(i)).any(seen)).collect();
                let velocity = |i: usize| {
                    let c = block(i);
                    let around = |a: usize| c[a].saturating_sub(1)..=(c[a] + 1).min(half[a] - 1);
                    if !around(2).any(|z| around(1).any(|y| around(0).any(|x| busy[x + half[0] * (y + half[1] * z)]))) {
                        return [0.0; 3];
                    }
                    let mut sum = [0.0; 3];
                    for i in inner(c) {
                        let (x, y, z) = (i % nx, i / nx % ny, i / nx / ny);
                        // Each cell's velocity is the average of the two faces around it.
                        let f = |x: usize, y: usize, z: usize, c: usize| faces[x + (nx + 1) * (y + (ny + 1) * z)][c].to_f32();
                        sum[0] += f(x, y, z, 0) + f(x + 1, y, z, 0);
                        sum[1] += f(x, y, z, 1) + f(x, y + 1, z, 1);
                        sum[2] += f(x, y, z, 2) + f(x, y, z + 1, 2);
                    }
                    sum.map(|c| to_step(c / 16.0, drift))
                };
                let grid = |name, data| vdb::Grid { name, dims: size(*dims), voxel: v as f64, origin: self.origin, data, threshold: 1e-3 };
                let mut grids = vec![
                    grid("density", vdb::Data::Float(&density)),
                    grid("temperature", vdb::Data::Float(&temperature)),
                    grid("flame", vdb::Data::Float(&flame)),
                ];
                if self.velocity {
                    grids.push(vdb::Grid { dims: half, voxel: 2.0 * v as f64, ..grid("velocity", vdb::Data::Vec3(&velocity)) });
                }
                vdb::encode(&grids)
            }
            Volumes::Liquid { dims, field } => {
                let d = size(*dims);
                // The mesher needs a full ring of values around the surface, walls included, so the
                // grid gains one empty cell on every side.
                let pad = d.map(|n| n + 2);
                let source = |i: usize| {
                    let c = [i % pad[0], i / pad[0] % pad[1], i / pad[0] / pad[1]];
                    (0..3).all(|a| c[a] >= 1 && c[a] <= d[a]).then(|| c[0] - 1 + d[0] * (c[1] - 1 + d[1] * (c[2] - 1)))
                };
                let fine = v as f64 * dims_ratio();
                // Only values around the surface shape it. Further away, full or empty is all there is to say.
                let near = near_surface(field, d);
                let surface = |i: usize| {
                    source(i).map_or(0.0, |i| match (near[i], field[i][3].to_f32()) {
                        // Halfway between steps, so nothing lands exactly on the surface or crosses it.
                        (true, fill) if fill >= 1.0 / 256.0 => ((fill * 256.0).floor() + 0.5) / 256.0,
                        (true, _) => 0.0,
                        (false, fill) => (fill > 0.5) as u32 as f32,
                    })
                };
                // The solver moves liquid on a grid this much coarser than the surface it draws.
                let n = crate::sim::liquid::DETAIL as usize;
                let coarse = d.map(|x| x / n);
                let velocity = |i: usize| {
                    let c = [i % coarse[0], i / coarse[0] % coarse[1], i / coarse[0] / coarse[1]];
                    let (mut sum, mut weight, mut close) = ([0.0; 3], 0.0, false);
                    for k in 0..n * n * n {
                        let i = c[0] * n + k % n + d[0] * (c[1] * n + k / n % n + d[1] * (c[2] * n + k / n / n));
                        let w = field[i][3].to_f32();
                        close |= near[i];
                        if w > 0.05 {
                            weight += w;
                            (0..3).for_each(|a| sum[a] += w * field[i][a].to_f32());
                        }
                    }
                    if close && weight > 0.0 { sum.map(|s| to_step(s / weight, drift)) } else { [0.0; 3] }
                };
                let mut grids = vec![vdb::Grid {
                    name: "surface", dims: pad, voxel: fine, origin: self.origin.map(|o| o - fine), data: vdb::Data::Float(&surface), threshold: 1e-3,
                }];
                if self.velocity {
                    grids.push(vdb::Grid {
                        name: "velocity", dims: coarse, voxel: v as f64, origin: self.origin, data: vdb::Data::Vec3(&velocity), threshold: 1e-3,
                    });
                }
                vdb::encode(&grids)
            }
        };
        std::fs::write(&self.path, &bytes).with_context(|| format!("could not write {}", self.path.display()))?;
        Ok(bytes.len() as u64)
    }
}

fn to_step(v: f32, step: f32) -> f32 {
    (v / step).round() * step
}

/// Drops the last digits, which are noise that will not compress. Keeps every value within 1.6%, or
/// within 0.002 for the faintest. Light crosses many cells, so the errors average out.
fn rounded(v: f32) -> f32 {
    let exponent = (v.to_bits() >> 23 & 0xff) as i32 - 127;
    to_step(v, 2f32.powi((exponent - 5).max(-8)))
}

/// Cells with the liquid's surface less than three cells away.
fn near_surface(field: &[[f16; 4]], d: [usize; 3]) -> Vec<bool> {
    // Bit 0: something empty is close. Bit 1: something full is.
    let mut seen: Vec<u8> = field.par_iter().map(|v| if v[3].to_f32() > 0.5 { 2 } else { 1 }).collect();
    let step = [1, d[0], d[0] * d[1]];
    for a in 0..3 {
        let from = seen;
        seen = (0..from.len())
            .into_par_iter()
            .map(|i| {
                let at = i / step[a] % d[a];
                (at.saturating_sub(2)..=(at + 2).min(d[a] - 1)).fold(0, |s, k| s | from[i + k * step[a] - at * step[a]])
            })
            .collect();
    }
    // Past the walls is empty.
    seen.par_iter()
        .enumerate()
        .map(|(i, s)| {
            let edge = (0..3).any(|a| {
                let at = i / step[a] % d[a];
                at < 2 || at + 2 >= d[a]
            });
            *s == 3 || (*s == 2 && edge)
        })
        .collect()
}

fn dims_ratio() -> f64 {
    1.0 / crate::sim::liquid::DETAIL as f64
}

/// Sum of a gas channel, for checks.
pub fn total(values: &[[f16; 4]], channel: usize) -> f64 {
    values.par_iter().map(|v| v[channel].to_f64()).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_stays_close() {
        for i in 0..4000 {
            let v = 1.7f32.powf(i as f32 / 200.0 - 12.0);
            let r = rounded(v);
            assert!((r - v).abs() <= (v * 0.0157).max(0.002), "{v} became {r}");
            assert_eq!(rounded(r), r);
        }
        assert_eq!(rounded(0.0), 0.0);
    }

    #[test]
    fn names_and_folders_are_safe() {
        assert_eq!(safe_name("My fire / v2"), "My_fire___v2");
        assert_eq!(safe_name("../.."), "swirrel");
        let dir = std::env::temp_dir().join(format!("swirrel-test-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("a")).unwrap();
        assert_eq!(fresh_dir(&dir, "a"), dir.join("a_v002"));
        assert_eq!(fresh_dir(&dir, "b"), dir.join("b"));
        std::fs::write(dir.join("c.mp4"), "").unwrap();
        assert_eq!(fresh_dir(&dir, "c.mp4"), dir.join("c_v002.mp4"));
    }
}
