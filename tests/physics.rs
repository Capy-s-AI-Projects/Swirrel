//! The solvers have to behave like fluids, not just run.

use half::f16;
use swirrel::export::total;
use swirrel::gpu::Gpu;
use swirrel::graph::{MeshCache, NodeType, Value};
use swirrel::project::Project;
use swirrel::sim::{Runner, Simulation};

fn preset(name: &str, resolution: f32) -> Project {
    let mut p = swirrel::presets::load(name).unwrap();
    set(&mut p, |k| matches!(k, NodeType::Gas | NodeType::Liquid), "resolution", Value::Float(resolution));
    p
}

fn set(p: &mut Project, which: impl Fn(NodeType) -> bool, key: &str, v: Value) {
    p.graph.nodes.values_mut().filter(|n| which(n.kind)).for_each(|n| {
        n.values.insert(key.into(), v.clone());
    });
}

struct Run {
    gpu: Gpu,
    p: Project,
    r: Runner,
    meshes: MeshCache,
}

impl Run {
    fn new(p: Project) -> Self {
        let gpu = Gpu::headless().unwrap();
        let mut meshes = MeshCache::default();
        let s = p.graph.evaluate(0.0, p.fps, &mut meshes).unwrap().0;
        Self { r: Runner::new(&gpu, &s).unwrap(), gpu, p, meshes }
    }

    fn to(&mut self, frame: u32) -> Vec<[f16; 4]> {
        while self.r.frame < frame {
            let t = self.r.frame as f32 / self.p.fps;
            let s = self.p.graph.evaluate(t, self.p.fps, &mut self.meshes).unwrap().0;
            self.r.advance(&self.gpu, &s, true).unwrap();
        }
        let v = self.gpu.read_volume(self.r.sim.field()).unwrap();
        assert!(v.iter().flatten().all(|x| x.is_finite()), "the field has a NaN or infinity");
        v
    }

    fn height(&self, v: &[[f16; 4]], channel: usize) -> f64 {
        let d = self.r.sim.field().dims;
        let layer = (d[0] * d[1]) as usize;
        let sum: f64 = v.iter().enumerate().map(|(i, s)| s[channel].to_f64() * (i / layer) as f64).sum();
        sum / total(v, channel) / d[2] as f64
    }
}

#[test]
fn hot_smoke_rises_and_goes_around_the_ball() {
    let mut run = Run::new(preset("Smoke Column", 48.0));
    let early = run.to(10);
    let late = run.to(40);
    assert!(run.height(&late, 0) > run.height(&early, 0) * 2.0);
    assert!(total(&late, 0) > total(&early, 0));
    // The ball sits at z = 0.95 with radius 0.24, slightly off centre.
    let s = run.p.graph.evaluate(0.0, 30.0, &mut run.meshes).unwrap().0;
    let (d, h, o) = (s.domain.dims(), s.domain.voxel(), s.domain.origin());
    let c = ((s.colliders[0].pos - o) / h).to_array().map(|x| x as usize);
    assert_eq!(late[c[0] + d[0] as usize * (c[1] + d[1] as usize * c[2])][0], f16::ZERO, "smoke inside the ball");
}

/// Air drawn in through open walls once kept its speed, so a hot fire slowly raised a gale.
#[test]
fn long_hot_fires_do_not_raise_a_wind() {
    let mut p = preset("Campfire", 40.0);
    set(&mut p, |k| k == NodeType::Emitter, "fuel", Value::Float(20.0));
    set(&mut p, |k| k == NodeType::Emitter, "temperature", Value::Float(10.0));
    let mut run = Run::new(p);
    let late = run.to(120);
    let Simulation::Gas(g) = &run.r.sim else { unreachable!() };
    let v = run.gpu.read_volume(g.velocity()).unwrap();
    let mean = |c: usize| total(&v, c) / v.len() as f64;
    println!("mean wind {:.2} {:.2} {:.2} m/s, heat at {:.2} of the height", mean(0), mean(1), mean(2), run.height(&late, 1));
    assert!(mean(0).abs() < 0.4 && mean(1).abs() < 0.4 && mean(2) > -0.1);
    assert!(run.height(&late, 1) > 0.3, "the fire was blown down");
}

/// Turbulence should ruffle a flame where it stands, not carry it off, whatever its settings.
#[test]
fn turbulence_does_not_carry_the_flame_away() {
    for (strength, speed) in [(0.5, 1.0), (3.0, 0.2), (3.0, 1.0)] {
        let mut p = preset("Campfire", 40.0);
        set(&mut p, |k| k == NodeType::Turbulence, "strength", Value::Float(strength));
        set(&mut p, |k| k == NodeType::Turbulence, "speed", Value::Float(speed));
        let mut run = Run::new(p);
        let v = run.to(90);
        let [nx, ny, _] = run.r.sim.field().dims.map(|n| n as usize);
        let heat = total(&v, 1);
        let mean = |f: &dyn Fn(usize) -> usize| v.iter().enumerate().map(|(i, s)| s[1].to_f64() * (f(i) as f64 + 0.5)).sum::<f64>() / heat;
        let (x, y) = (mean(&|i| i % nx) / nx as f64 - 0.5, mean(&|i| i / nx % ny) / ny as f64 - 0.5);
        println!("strength {strength}, speed {speed}: heat is off centre by {x:.3} {y:.3} of the width");
        assert!(x.hypot(y) < 0.1, "blown aside");
        assert!(run.height(&v, 1) > 0.12, "pressed down");
    }
}

#[test]
fn projected_flow_is_divergence_free() {
    let mut p = preset("Smoke Column", 48.0);
    set(&mut p, |k| k == NodeType::Gas, "quality", Value::Float(4.0));
    let mut run = Run::new(p);
    run.to(20);
    let Simulation::Gas(g) = &run.r.sim else { panic!() };
    let v = run.gpu.read_volume(g.projected_velocity()).unwrap();
    let [nx, ny, nz] = g.dims.map(|n| n as usize);
    let at = |x: usize, y: usize, z: usize, c: usize| v[x + (nx + 1) * (y + (ny + 1) * z)][c].to_f64();
    let (mut div, mut speed) = (0.0, 0.0);
    for z in 0..nz { for y in 0..ny { for x in 0..nx {
        let d = at(x + 1, y, z, 0) - at(x, y, z, 0) + at(x, y + 1, z, 1) - at(x, y, z, 1) + at(x, y, z + 1, 2) - at(x, y, z, 2);
        div += d * d;
        speed += at(x, y, z, 2).powi(2);
    } } }
    let ratio = (div / speed).sqrt();
    println!("divergence / speed = {ratio:.4}");
    assert!(ratio < 0.01, "{ratio}");
}

#[test]
fn fire_burns_its_fuel_and_goes_out() {
    let mut run = Run::new(preset("Explosion", 40.0));
    let blast = run.to(6);
    let after = run.to(75);
    assert!(total(&blast, 2) > 0.0 && total(&blast, 3) > 0.0, "nothing caught fire");
    assert!(total(&after, 2) < total(&blast, 2) * 0.05, "fuel is left over");
    assert!(total(&after, 3) < total(&blast, 3) * 0.1, "still burning");
    assert!(total(&after, 0) > 0.0, "no smoke");
}

#[test]
fn liquid_keeps_its_volume_and_settles_level() {
    let mut p = preset("Dam Break", 32.0);
    set(&mut p, |k| k == NodeType::Liquid, "open_top", Value::Bool(false));
    set(&mut p, |k| k == NodeType::Liquid, "splash", Value::Float(0.0));
    set(&mut p, |k| k == NodeType::Liquid, "viscosity", Value::Float(3.0));
    p.graph.links.retain(|l| l.input != "colliders");
    let mut run = Run::new(p);
    let first = run.to(1);
    let count = run.r.stats.count;
    let start = total(&first, 3);
    let last = run.to(240);
    assert_eq!(run.r.stats.count, count, "particles were lost in a closed box");
    let change = total(&last, 3) / start - 1.0;
    println!("volume change {:.1}%, speed {:.2} m/s", change * 100.0, run.r.stats.speed);
    assert!(change.abs() < 0.1, "volume changed by {:.1}%", change * 100.0);
    // Surface height in every column should agree once it is at rest.
    let d = run.r.sim.field().dims.map(|n| n as usize);
    let columns: Vec<f64> = (0..d[0] * d[1]).map(|c| (0..d[2]).map(|z| last[c + d[0] * d[1] * z][3].to_f64()).sum()).collect();
    let mean = columns.iter().sum::<f64>() / columns.len() as f64;
    let rough = (columns.iter().map(|h| (h - mean).powi(2)).sum::<f64>() / columns.len() as f64).sqrt();
    // 0.7 x 1.0 x 0.7 m of water in a 2 x 1 m tank is 0.245 m deep.
    let want = 0.245 / (1.0 / 32.0);
    assert!((mean / want - 1.0).abs() < 0.1, "depth is {mean:.2} cells, expected {want:.2}");
    println!("mean depth {mean:.1} cells, roughness {rough:.2}");
    let height = run.height(&last, 3) * d[2] as f64;
    assert!((height - mean / 2.0).abs() < 1.0, "liquid is hanging above the surface: {height:.1} vs {:.1}", mean / 2.0);
    assert!(rough < 1.0, "the surface is not level: {rough:.2} cells");
}

/// A default cube of water used to run out of particles, and appeared in slices.
#[test]
fn a_big_block_of_water_fills_completely() {
    let count = |limit: f32| {
        let mut p = preset("dam-break", 48.0);
        set(&mut p, |k| k == NodeType::Liquid, "max_particles", Value::Float(limit));
        let mut run = Run::new(p);
        run.to(1);
        run.r.stats.count
    };
    let (tight, roomy) = (count(0.02), count(2.0));
    assert!(roomy > 50_000, "{roomy}");
    assert_eq!(tight, roomy);
}

#[test]
fn reset_repeats_the_same_run() {
    for name in ["Campfire", "Dam Break"] {
        let mut run = Run::new(preset(name, 32.0));
        let a = run.to(12);
        let s = run.p.graph.evaluate(0.0, 30.0, &mut run.meshes).unwrap().0;
        run.r.reset(&run.gpu, &s).unwrap();
        let b = run.to(12);
        let diff = (0..4).map(|c| (total(&a, c) - total(&b, c)).abs() / total(&a, c).abs().max(1.0)).fold(0.0, f64::max);
        println!("{name} differs by {diff:.2e}");
        assert!(diff < 0.02, "{name} differs by {diff}");
    }
}

#[test]
fn mesh_shapes_emit() {
    let dir = std::env::temp_dir().join(format!("swirrel-mesh-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("cube.obj");
    std::fs::write(&file, "v -1 -1 -1\nv 1 -1 -1\nv 1 1 -1\nv -1 1 -1\nv -1 -1 1\nv 1 -1 1\nv 1 1 1\nv -1 1 1\n\
        f 4 3 2 1\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n").unwrap();
    let mut p = preset("Dam Break", 32.0);
    let source = *p.graph.nodes.iter().find(|(_, n)| n.kind == NodeType::LiquidSource).unwrap().0;
    let mesh = p.graph.add(NodeType::Mesh, [0.0; 2]);
    p.graph.set(mesh, "file", Value::Text(file.display().to_string()));
    p.graph.set(mesh, "scale", Value::Float(0.5));
    p.graph.set(mesh, "pos", Value::Vec3([-0.5, 0.0, 0.5]));
    assert!(p.graph.connect(mesh, source, "shape"));
    let mut run = Run::new(p);
    run.to(1);
    // A 0.5 m cube at 1/16 m per cell is 8^3 cells of 8 particles.
    let n = run.r.stats.count;
    assert!((3000..5400).contains(&n), "{n} particles");
}

/// A block that slides along x, as the Blender add-on would write it.
fn sliding_block(dir: &std::path::Path, frames: u32) -> std::path::PathBuf {
    let file = dir.join("block.swirmesh");
    let mut b = b"SWIRMESH".to_vec();
    let quads = [[4, 3, 2, 1], [5, 6, 7, 8], [1, 2, 6, 5], [2, 3, 7, 6], [3, 4, 8, 7], [4, 1, 5, 8u32]];
    b.extend([1, 30f32.to_bits(), frames].into_iter().flat_map(u32::to_le_bytes));
    for f in 0..frames {
        b.extend([8, if f == 0 { 12 } else { u32::MAX }].into_iter().flat_map(u32::to_le_bytes));
        if f == 0 {
            b.extend(quads.into_iter().flat_map(|q| [q[0], q[1], q[2], q[0], q[2], q[3]]).flat_map(|i| (i - 1).to_le_bytes()));
        }
        for [x, y, z] in [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1i32]] {
            // 0.4 m wide, 1.5 m/s.
            b.extend([x as f32 * 0.2 - 0.6 + f as f32 * 0.05, y as f32 * 0.2, z as f32 * 0.2 + 0.6].into_iter().flat_map(f32::to_le_bytes));
        }
    }
    std::fs::write(&file, b).unwrap();
    file
}

#[test]
fn moving_objects_carry_the_fluid_along() {
    let dir = std::env::temp_dir().join(format!("swirrel-clip-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = sliding_block(&dir, 20);
    let mut p = preset("Smoke Column", 48.0);
    let source = *p.graph.nodes.iter().find(|(_, n)| n.kind == NodeType::Emitter).unwrap().0;
    let solver = *p.graph.nodes.iter().find(|(_, n)| n.kind == NodeType::Gas).unwrap().0;
    p.graph.links.retain(|l| l.input != "colliders");
    let block = p.graph.add(NodeType::BlenderObject, [0.0; 2]);
    p.graph.set(block, "file", Value::Text(file.display().to_string()));
    assert!(p.graph.connect(block, source, "shape"));
    // The still shape the preset came with is gone, so the box fits the block's whole path.
    let fit = p.graph.fit(20, 30.0, &mut MeshCache::default()).unwrap();
    assert_eq!(fit.solver, solver);
    p.graph.apply(&fit);
    let mut run = Run::new(p);
    let smoke = run.to(18);
    let s = run.p.graph.evaluate(17.0 / 30.0, 30.0, &mut run.meshes).unwrap().0;
    assert!(s.domain.size.x > 1.35 && s.domain.size.x < 2.4, "{:?}", s.domain);
    assert!((s.emitters[0].shape.pos.x - 0.25).abs() < 0.01);
    let Simulation::Gas(g) = &run.r.sim else { unreachable!() };
    let (d, o, h) = (g.dims.map(|n| n as usize), s.domain.origin(), s.domain.voxel());
    let at = ((glam::Vec3::new(0.25, 0.0, 0.6) - o) / h).to_array().map(|v| v as usize);
    let v = run.gpu.read_volume(g.velocity()).unwrap();
    let speed = v[at[0] + (d[0] + 1) * (at[1] + (d[1] + 1) * at[2])][0].to_f32();
    println!("air inside the block moves at {speed:.2} m/s");
    assert!((speed - 1.5).abs() < 0.3, "{speed}");
    assert!(smoke[at[0] + d[0] * (at[1] + d[1] * at[2])][0].to_f32() > 0.3);
    std::fs::remove_dir_all(dir).unwrap();
}

fn full(v: &[[f16; 4]], d: [usize; 3], x: usize, y: usize, z: usize) -> bool {
    v[x + d[0] * (y + d[1] * z)][3].to_f32() > 0.5
}

/// Falling water once thinned out below the surface level and vanished halfway down.
#[test]
fn a_thin_curtain_of_water_stays_visible() {
    let mut run = Run::new(preset("Fountain", 64.0));
    let d = run.r.sim.field().dims.map(|n| n as usize);
    let v = run.to(40);
    // Look outwards from the jet in every direction, at heights between the pool and the crown.
    for part in [0.35, 0.45, 0.55, 0.65] {
        let z = (d[2] as f32 * part) as usize;
        let found = (0..64).filter(|i| {
            let (sin, cos) = (*i as f32 / 64.0 * std::f32::consts::TAU).sin_cos();
            let at = |r: usize| [d[0] as f32 * 0.5 + cos * r as f32, d[1] as f32 * 0.5 + sin * r as f32].map(|c| c as usize);
            (d[0] / 8..d[0] / 2).map(at).any(|[x, y]| full(&v, d, x, y, z))
        });
        let share = found.count() as f32 / 64.0;
        println!("at {part} of the height, water in {:.0}% of directions", share * 100.0);
        assert!(share > 0.85, "{part}: {share}");
    }
}

/// The jet once stopped for good as soon as the pool covered the nozzle.
#[test]
fn a_fountain_keeps_running_under_its_own_pool() {
    let mut run = Run::new(preset("Fountain", 48.0));
    let d = run.r.sim.field().dims.map(|n| n as usize);
    let c = d[0] / 2;
    for frame in [80, 100, 120] {
        let v = run.to(frame);
        let top = (0..d[2]).rev().find(|&z| (c - 8..c + 8).any(|x| (c - 8..c + 8).any(|y| full(&v, d, x, y, z)))).unwrap();
        let top = top as f32 / d[2] as f32;
        println!("frame {frame}: the jet reaches {top:.2} of the height");
        assert!(top > 0.6, "{top}");
    }
}

/// Fire on something twenty metres wide once hung still as a glowing ball.
#[test]
fn scale_makes_giants_move_like_small_things() {
    let smoke = |k: f32| {
        let mut p = preset("Smoke Column", 32.0);
        let of = |p: &Project, t| *p.graph.nodes.iter().find(|(_, n)| n.kind == t).unwrap().0;
        let (emitter, solver) = (of(&p, NodeType::Emitter), of(&p, NodeType::Gas));
        p.graph.links.retain(|l| l.input != "colliders" && l.input != "forces");
        let ball = p.graph.add(NodeType::Sphere, [0.0; 2]);
        p.graph.set(ball, "radius", Value::Float(0.35 * k));
        p.graph.set(ball, "pos", Value::Vec3([0.0, 0.0, 0.4 * k]));
        assert!(p.graph.connect(ball, emitter, "shape"));
        let fit = p.graph.fit(20, 30.0, &mut MeshCache::default()).unwrap();
        p.graph.apply(&fit);
        p.graph.set(solver, "scale", Value::Float(fit.scale));
        // What a scale of `k` does, without the rounding a suggested scale has.
        if fit.scale != 1.0 {
            assert!((fit.scale / k - 0.7).abs() < 0.05, "{} for {k}", fit.scale);
            p.graph.set(solver, "scale", Value::Float(k));
        }
        let mut run = Run::new(p);
        run.to(16)
    };
    let (small, big) = (smoke(1.0), smoke(20.0));
    assert_eq!(small.len(), big.len());
    let apart: f64 = small.iter().zip(&big).map(|(a, b)| (a[0].to_f64() - b[0].to_f64()).abs()).sum();
    let share = apart / total(&small, 0);
    println!("smoke differs by {:.2}%", share * 100.0);
    assert!(share < 0.02, "{share}");
}
