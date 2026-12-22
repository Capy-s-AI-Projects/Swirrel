//! Command line: everything the app does, without a window.

use crate::export::Bake;
use crate::export::film::Film;
use crate::gpu::Gpu;
use crate::graph::MeshCache;
use crate::project::Project;
use crate::render::Renderer;
use crate::sim::Runner;
use anyhow::{Context, Result, anyhow, bail};
use std::path::{Path, PathBuf};
use std::time::Instant;

const HELP: &str = "\
Swirrel: realtime smoke, fire and liquid

  swirrel [project.swirrel]          Open the app
  swirrel presets                    List the built-in presets
  swirrel bake <project> [options]   Export a VDB sequence for Blender
  swirrel render <project> [options] Save a picture of one frame
  swirrel film <project> [options]   Save a video of the whole run
  swirrel bench [project]            Measure speed on this computer
  swirrel info                       Show which GPU is used

<project> is a .swirrel file or a preset name.

  -o, --out <path>       Output folder (bake, film) or PNG file (render)
      --frames <n>       How many frames to bake
      --frame <n>        Which frame to render (default 60)
      --size <WxH>       Picture size (default 1280x720)
      --resolution <n>   Cells along the longest side
      --no-velocity      Leave velocity out of the bake
      --stages           Break the benchmark down by stage
";

pub enum Outcome {
    /// Nothing asked for on the command line: open the window.
    OpenApp(Option<PathBuf>),
    Done,
}

struct Args {
    words: Vec<String>,
    out: Option<PathBuf>,
    frames: Option<u32>,
    frame: u32,
    size: [u32; 2],
    resolution: Option<f32>,
    velocity: bool,
    stages: bool,
}

fn parse(args: impl Iterator<Item = String>) -> Result<Args> {
    let mut a =
        Args { words: vec![], out: None, frames: None, frame: 60, size: [1280, 720], resolution: None, velocity: true, stages: false };
    let mut args = args;
    while let Some(w) = args.next() {
        let mut next = || args.next().with_context(|| format!("{w} needs a value"));
        match w.as_str() {
            "-o" | "--out" => a.out = Some(next()?.into()),
            "--frames" => a.frames = Some(next()?.parse::<u32>().context("--frames needs a whole number")?.max(1)),
            "--frame" => a.frame = next()?.parse::<u32>().context("--frame needs a whole number")?.max(1),
            "--resolution" => a.resolution = Some(next()?.parse().context("--resolution needs a number")?),
            "--size" => {
                let s = next()?;
                let (w, h) = s.split_once('x').context("--size looks like 1280x720")?;
                a.size = [w.parse()?, h.parse()?];
            }
            "--stages" => a.stages = true,
            "--no-velocity" => a.velocity = false,
            "-h" | "--help" => a.words = vec!["help".into()],
            // macOS adds this when an app is opened from Finder.
            _ if w.starts_with("-psn") => {}
            _ if w.starts_with('-') => bail!("unknown option {w}. Try --help"),
            _ => a.words.push(w),
        }
    }
    Ok(a)
}

fn load(what: &str, a: &Args) -> Result<(Project, String)> {
    let path = Path::new(what);
    let (mut p, name) = if path.is_file() {
        let (p, notes) = Project::open(path)?;
        notes.iter().for_each(|n| eprintln!("note: {n}"));
        (p, path.file_stem().unwrap_or_default().to_string_lossy().into_owned())
    } else {
        let p = crate::presets::load(what)
            .with_context(|| format!("'{what}' is not a file or a preset. See: swirrel presets"))?;
        (p, crate::export::safe_name(&what.to_lowercase()))
    };
    if let Some(r) = a.resolution {
        use crate::graph::{NodeType, Value};
        for n in p.graph.nodes.values_mut().filter(|n| matches!(n.kind, NodeType::Gas | NodeType::Liquid)) {
            n.values.insert("resolution".into(), Value::Float(r));
        }
    }
    if let Some(f) = a.frames {
        p.frames = f;
    }
    Ok((p, name))
}

pub fn run(args: impl Iterator<Item = String>) -> Result<Outcome> {
    let a = parse(args)?;
    let word = |i: usize| a.words.get(i).map(String::as_str);
    let project = || word(1).context("which project? Give a .swirrel file or a preset name");
    match word(0) {
        None => return Ok(Outcome::OpenApp(None)),
        Some("help") => print!("{HELP}"),
        Some("presets") => crate::presets::all().iter().for_each(|p| println!("{:<14} {}", p.name, p.about)),
        Some("info") => println!("{}", Gpu::headless()?.name),
        Some("bake") => bake(&a, project()?)?,
        Some("render") => render(&a, project()?)?,
        Some("film") => film(&a, project()?)?,
        Some("bench") => bench(&a)?,
        // Started by the Blender add-on, which talks to it over a pipe.
        Some("blender") => crate::blender::serve()?,
        Some(f) if Path::new(f).is_file() => return Ok(Outcome::OpenApp(Some(f.into()))),
        Some(f) => bail!("'{f}' is not a command or a file. Try --help"),
    }
    Ok(Outcome::Done)
}

fn bake(a: &Args, what: &str) -> Result<()> {
    let (p, name) = load(what, a)?;
    let gpu = Gpu::headless()?;
    let start = Instant::now();
    let mut b = Bake::start(&gpu, &p, a.out.as_deref().unwrap_or(Path::new("exports")), &name, a.velocity)?;
    loop {
        let done = b.step(&gpu)?;
        eprint!("\rframe {}/{}", b.done, b.total);
        if done {
            break;
        }
    }
    eprintln!();
    println!("{} frames, {:.1} MB, {:.1} s", b.done, b.bytes as f64 / 1e6, start.elapsed().as_secs_f32());
    println!("{}", b.manifest().display());
    Ok(())
}

fn film(a: &Args, what: &str) -> Result<()> {
    let (p, name) = load(what, a)?;
    let gpu = Gpu::headless()?;
    let mut f = Film::start(&gpu, &p, a.out.as_deref().unwrap_or(Path::new("exports")), &name, a.size, true)?;
    while !f.step(&gpu)? {
        eprint!("\rframe {}/{}", f.done, f.total);
    }
    eprintln!();
    println!("{} ({:.1} MB)", f.path.display(), f.bytes as f64 / 1e6);
    Ok(())
}

fn run_to(gpu: &Gpu, p: &Project, frame: u32) -> Result<(Runner, crate::scene::Scene)> {
    let mut meshes = MeshCache::default();
    let mut eval = |t| p.graph.evaluate(t, p.fps, &mut meshes).map_err(|i| anyhow!(i.text));
    let (mut scene, _) = eval(0.0)?;
    let mut r = Runner::new(gpu, &scene)?;
    for f in 0..frame {
        scene = eval(f as f32 / p.fps)?.0;
        r.advance(gpu, &scene, true)?;
    }
    Ok((r, scene))
}

fn render(a: &Args, what: &str) -> Result<()> {
    let (p, name) = load(what, a)?;
    let gpu = Gpu::headless()?;
    let (r, scene) = run_to(&gpu, &p, a.frame)?;
    let mut view = Renderer::new(&gpu, a.size);
    view.draw(&gpu, &r.shared, &r.sim, &p.camera, &scene.look);
    let out = a.out.clone().unwrap_or_else(|| format!("{name}.png").into());
    view.save_png(&gpu, &out)?;
    println!("{}", out.display());
    Ok(())
}

fn bench(a: &Args) -> Result<()> {
    let mut gpu = Gpu::headless()?;
    println!("{}", gpu.name);
    println!("{:<14} {:>14} {:>6} {:>10} {:>10} {:>8}", "", "cells", "steps", "sim ms", "draw ms", "fps");
    let names: Vec<String> = match a.words.get(1) {
        Some(n) => vec![n.clone()],
        None => vec!["Campfire".into(), "Explosion".into(), "Dam Break".into(), "Fountain".into()],
    };
    for n in names {
        let (p, name) = load(&n, a)?;
        // Let the fluid fill out first, then time a run of frames.
        let (mut r, scene) = run_to(&gpu, &p, 30)?;
        let mut view = Renderer::new(&gpu, a.size);
        view.draw(&gpu, &r.shared, &r.sim, &p.camera, &scene.look);
        gpu.wait();
        // Fewer frames on slow machines, so this always finishes soon.
        let t = Instant::now();
        r.advance(&gpu, &scene, false)?;
        gpu.wait();
        let count = (3.0 / t.elapsed().as_secs_f32()).clamp(3.0, 20.0) as u32;
        let t = Instant::now();
        let mut steps = 0;
        for _ in 0..count {
            r.advance(&gpu, &scene, false)?;
            steps += r.substeps;
        }
        gpu.wait();
        let sim = t.elapsed().as_secs_f32() * 1000.0 / count as f32;
        let t = Instant::now();
        for _ in 0..count {
            view.draw(&gpu, &r.shared, &r.sim, &p.camera, &scene.look);
        }
        gpu.wait();
        let draw = t.elapsed().as_secs_f32() * 1000.0 / count as f32;
        let d = r.sim.dims();
        println!(
            "{name:<14} {:>14} {:>6.1} {sim:>10.1} {draw:>10.1} {:>8.0}",
            format!("{}x{}x{}", d[0], d[1], d[2]), steps as f32 / count as f32, 1000.0 / (sim + draw)
        );
        if a.stages {
            gpu.start_laps();
            for _ in 0..count {
                r.advance(&gpu, &scene, false)?;
            }
            let laps = gpu.laps.take().unwrap();
            for (stage, s) in &laps.lock().unwrap().total {
                println!("    {stage:<18} {:>7.2} ms", s * 1000.0 / count as f64);
            }
        }
    }
    Ok(())
}
