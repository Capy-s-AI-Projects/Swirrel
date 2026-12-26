//! Contrast and fine detail: they must change the look, not the fire.

use swirrel::gpu::Gpu;
use swirrel::graph::{MeshCache, NodeType, Value};
use swirrel::render::{Camera, Renderer};
use swirrel::scene::{Look, Scene};
use swirrel::sim::{Runner, cache::Cache};

const SIZE: u32 = 160;

struct Fire {
    gpu: Gpu,
    run: Runner,
    camera: Camera,
    scene: Scene,
    kept: Cache,
    view: Renderer,
}

fn fire(frames: u32) -> Fire {
    let mut p = swirrel::presets::load("Campfire").unwrap();
    p.graph.nodes.values_mut().filter(|n| n.kind == NodeType::Gas).for_each(|n| {
        n.values.insert("resolution".into(), Value::Float(48.0));
    });
    let gpu = Gpu::headless().unwrap();
    let scene = |f: u32| p.graph.evaluate(f as f32 / p.fps, p.fps, &mut MeshCache::default()).unwrap().0;
    let mut run = Runner::new(&gpu, &scene(0)).unwrap();
    let mut kept = Cache::default();
    for f in 0..frames {
        run.advance(&gpu, &scene(f), true).unwrap();
        kept.store(&gpu, f + 1, &run.sim);
    }
    let view = Renderer::new(&gpu, [SIZE; 2]);
    Fire { camera: p.camera, scene: scene(frames - 1), gpu, run, kept, view }
}

impl Fire {
    /// Red and green, which is where fire shows.
    fn draw(&mut self, change: impl Fn(&mut Look), from_kept: bool) -> Vec<f32> {
        let mut look = self.scene.look;
        // Dim enough not to burn out, with nothing else in the picture.
        (look.flame, look.ground) = (2.0, false);
        change(&mut look);
        let frame = self.run.frame;
        let kept = if from_kept { self.kept.open(&self.gpu, frame) } else { None };
        self.view.draw_frame(&self.gpu, &self.run.shared, &self.run.sim, kept, &self.camera, &look);
        self.view.read(&self.gpu).unwrap().chunks(4).map(|p| (p[0] as f32 + p[1] as f32) / 510.0).collect()
    }
}

fn apart(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).sum::<f32>() / a.len() as f32
}

#[test]
fn detail_adds_texture_but_keeps_the_brightness() {
    let mut f = fire(24);
    let plain = f.draw(|l| (l.contrast, l.detail) = (0.0, 0.0), false);
    let fine = f.draw(|l| (l.contrast, l.detail) = (0.0, 1.0), false);
    let sum = |p: &[f32]| p.iter().sum::<f32>();
    let ratio = sum(&fine) / sum(&plain);
    assert!((0.93..1.07).contains(&ratio), "brightness changed to {ratio}");
    assert!(apart(&plain, &fine) > 0.002, "{}", apart(&plain, &fine));
}

#[test]
fn replayed_frames_show_the_same_detail() {
    let mut f = fire(24);
    let look = |l: &mut Look| (l.contrast, l.detail) = (0.5, 1.0);
    let (live, again) = (f.draw(look, false), f.draw(look, true));
    let other = f.draw(|l| (l.contrast, l.detail, l.time) = (0.5, 1.0, l.time + 0.25), false);
    // Drawing twice differs by a little dither. Another moment has another pattern.
    println!("replayed {} later {}", apart(&live, &again), apart(&live, &other));
    assert!(apart(&live, &again) * 3.0 < apart(&live, &other));
}

#[test]
fn contrast_deepens_gaps_and_brightens_cores() {
    let mut f = fire(24);
    let plain = f.draw(|l| (l.contrast, l.detail) = (0.0, 0.0), false);
    let deep = f.draw(|l| (l.contrast, l.detail) = (1.0, 0.0), false);
    let mut order: Vec<usize> = (0..plain.len()).filter(|&i| plain[i] > plain[0] + 0.02).collect();
    order.sort_by(|a, b| plain[*a].total_cmp(&plain[*b]));
    let mean = |p: &[f32], of: &[usize]| of.iter().map(|&i| p[i]).sum::<f32>() / of.len() as f32;
    let (dim, bright) = (&order[..order.len() / 3], &order[order.len() * 19 / 20..]);
    assert!(mean(&deep, dim) < mean(&plain, dim) * 0.9, "{} {}", mean(&deep, dim), mean(&plain, dim));
    assert!(mean(&deep, bright) > mean(&plain, bright) * 0.97, "{} {}", mean(&deep, bright), mean(&plain, bright));
}
