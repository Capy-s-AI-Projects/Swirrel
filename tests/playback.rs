//! Kept frames: they must look like the originals, and a long run must stay playable.

use swirrel::graph::{MeshCache, NodeType, Value};
use swirrel::keys::Moment;
use swirrel::sim::cache::Cache;
use swirrel::{gpu::Gpu, presets, project::Project, sim::Runner};

fn small(name: &str, resolution: f32) -> Project {
    let mut p = presets::load(name).unwrap();
    let solver = *p.graph.nodes.iter().find(|(_, n)| matches!(n.kind, NodeType::Gas | NodeType::Liquid)).unwrap().0;
    p.graph.set(solver, "resolution", Value::Float(resolution));
    p
}

fn frame(gpu: &Gpu, p: &Project, r: &mut Option<Runner>, n: u32) {
    let scene = p.graph.evaluate(Moment::frame(n, p.fps).time, p.fps, &mut MeshCache::default()).unwrap().0;
    let run = r.get_or_insert_with(|| Runner::new(gpu, &scene).unwrap());
    run.advance(gpu, &scene, false).unwrap();
}

#[test]
fn kept_frames_match_the_originals() {
    let gpu = Gpu::headless().unwrap();
    for (name, channels) in [("Campfire", &[0usize, 1, 3][..]), ("Dam Break", &[3])] {
        let p = small(name, 48.0);
        let (mut r, mut cache, mut live) = (None, Cache::default(), vec![]);
        for n in 1..=6 {
            frame(&gpu, &p, &mut r, n);
            let sim = &r.as_ref().unwrap().sim;
            cache.store(&gpu, n, sim);
            live.push(gpu.read_volume(sim.field()).unwrap());
        }
        for n in [2, 6, 1, 4] {
            let kept = gpu.read_volume(&cache.open(&gpu, n).unwrap().field).unwrap();
            let mut worst = 0f32;
            for (a, b) in kept.iter().zip(&live[n as usize - 1]) {
                for &c in channels {
                    // Nothing hotter than 2.55 looks any different.
                    let b = if c == 1 { b[c].to_f32().min(2.55) } else { b[c].to_f32() };
                    worst = worst.max((a[c].to_f32() - b).abs());
                }
            }
            println!("{name} frame {n}: largest difference {worst:.4}");
            assert!(worst < 0.006, "{name} {n}: {worst}");
        }
    }
}

#[test]
fn a_long_run_stays_playable_in_little_memory() {
    let gpu = Gpu::headless().unwrap();
    let p = small("Fountain", 32.0);
    let mut r = None;
    frame(&gpu, &p, &mut r, 1);
    let sim = &r.as_ref().unwrap().sim;
    let each = sim.field().dims.iter().map(|&n| n as u64).product::<u64>();
    let mut cache = Cache::with_limit(each * 10);
    for n in 1..=100 {
        cache.store(&gpu, n, sim);
        assert_eq!(cache.reach(), n, "every frame counts as ready, kept or not");
    }
    for n in 1..=100 {
        let k = cache.kept(n).unwrap();
        assert!(k <= n && n - k < 16, "frame {n} shows {k}");
        assert!(cache.open(&gpu, n).is_some());
    }
    assert!(!cache.has(101));

    // Undoing the end of a run leaves the start, and the frame on screen.
    cache.open(&gpu, 70);
    cache.clear_from(50, 70);
    assert!(cache.has(49) && !cache.has(50) && cache.reach() == 49);
    assert!(cache.open(&gpu, 70).is_some(), "still on screen");
    assert!(cache.open(&gpu, 60).is_none());
    cache.store(&gpu, 50, sim);
    assert_eq!(cache.reach(), 50);
}
