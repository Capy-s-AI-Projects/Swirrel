//! Starting points, built in code so they always match the current nodes.

use crate::graph::{Graph, NodeId, NodeType, Value};
use crate::project::Project;
use NodeType::*;

pub struct Preset {
    pub name: &'static str,
    pub about: &'static str,
    build: fn(&mut Build),
}

const PRESETS: &[Preset] = &[
    Preset { name: "Campfire", about: "Flames with a little smoke", build: campfire },
    Preset { name: "Explosion", about: "One burst of burning fuel", build: explosion },
    Preset { name: "Smoke Column", about: "Thick smoke around a ball", build: smoke },
    Preset { name: "Flamethrower", about: "A jet of fire across the scene", build: flamethrower },
    Preset { name: "Fire Tornado", about: "Flames pulled into a spin", build: tornado },
    Preset { name: "Dam Break", about: "A wall of water hits an obstacle", build: dam },
    Preset { name: "Fountain", about: "A jet that falls back into its pool", build: fountain },
    Preset { name: "Pour", about: "A moving tap pours over a ball", build: pour },
];

pub fn all() -> &'static [Preset] {
    PRESETS
}

pub fn names() -> impl Iterator<Item = &'static str> {
    PRESETS.iter().map(|p| p.name)
}

pub fn load(name: &str) -> Option<Project> {
    let key = |s: &str| s.to_lowercase().replace([' ', '-', '_'], "");
    let p = PRESETS.iter().find(|p| key(p.name) == key(name))?;
    let mut b = Build { g: Graph::default(), rows: [0.0; 8] };
    (p.build)(&mut b);
    let mut project = Project { graph: b.g, ..Default::default() };
    if let Ok((s, _)) = project.graph.evaluate(0.0, project.fps, &mut Default::default()) {
        project.camera.frame(s.domain.base, s.domain.size);
    }
    Some(project)
}

/// Places nodes in columns, left to right.
struct Build {
    g: Graph,
    rows: [f32; 8],
}

trait IntoValue {
    fn value(self) -> Value;
}
impl IntoValue for f64 {
    fn value(self) -> Value {
        Value::Float(self as f32)
    }
}
impl IntoValue for [f64; 3] {
    fn value(self) -> Value {
        Value::Vec3(self.map(|v| v as f32))
    }
}
impl IntoValue for bool {
    fn value(self) -> Value {
        Value::Bool(self)
    }
}

macro_rules! node {
    ($b:expr, $col:expr, $kind:ident $(, $key:ident: $v:expr)* $(,)?) => {{
        let id = $b.add($col, $kind);
        $( $b.g.set(id, stringify!($key), IntoValue::value($v)); )*
        id
    }};
}

impl Build {
    fn add(&mut self, col: usize, kind: NodeType) -> NodeId {
        let id = self.g.add(kind, [col as f32 * 190.0, self.rows[col]]);
        self.rows[col] += 64.0 + 20.0 * kind.spec().inputs.len() as f32;
        id
    }

    fn link(&mut self, from: NodeId, to: NodeId, input: &str) {
        assert!(self.g.connect(from, to, input), "preset link {from} -> {to} {input}");
    }

    fn drive(&mut self, from: NodeId, to: NodeId, key: &str) {
        self.g.toggle_exposed(to, key);
        self.link(from, to, key);
    }

    /// Joins solver, look and output.
    fn finish(&mut self, solver: NodeId, look: NodeId, out: NodeId) {
        self.link(solver, look, "fluid");
        self.link(look, out, "look");
    }
}

fn campfire(b: &mut Build) {
    let shape = node!(b, 0, Cylinder, pos: [0.0, 0.0, 0.08], radius: 0.26, height: 0.1);
    let fire = node!(b, 1, Emitter, fuel: 1.1, temperature: 1.0, noise: 0.85, noise_scale: 0.09);
    let air = node!(b, 1, Turbulence, strength: 2.5, scale: 0.22, speed: 1.5);
    let gas = node!(b, 2, Gas, size: [1.3, 1.3, 1.95], buoyancy: 6.0, soot: 0.12, burn_rate: 2.6, heat: 0.9, vorticity: 0.6);
    let look = node!(b, 3, GasLook, density: 9.0, flame: 5.0, kelvin: 1450.0, contrast: 0.6, detail: 0.7, color: [0.55, 0.55, 0.57]);
    let out = node!(b, 4, Output, sun: 1.2, ambient: 0.35, background: [0.012, 0.012, 0.014]);
    b.link(shape, fire, "shape");
    b.link(fire, gas, "sources");
    b.link(air, gas, "forces");
    b.finish(gas, look, out);
}

fn explosion(b: &mut Build) {
    let shape = node!(b, 0, Sphere, pos: [0.0, 0.0, 0.35], radius: 0.3);
    let blast = node!(b, 1, Emitter, fuel: 5.0, temperature: 2.0, rate: 60.0, noise: 0.8, noise_scale: 0.16, length: 0.12);
    let air = node!(b, 1, Turbulence, strength: 2.5, scale: 0.4, speed: 1.0);
    let gas = node!(b, 2, Gas, size: [4.0, 4.0, 4.0], buoyancy: 5.0, weight: 0.15, soot: 0.8, burn_rate: 3.5, heat: 0.7, expansion: 1.0, vorticity: 0.3, cooling: 0.5, dissipation: 0.45, drag: 1.0);
    let look = node!(b, 3, GasLook, density: 9.0, flame: 6.0, kelvin: 1350.0, contrast: 0.6, detail: 0.7, color: [0.4, 0.37, 0.35]);
    let out = node!(b, 4, Output, sun: 5.0, ambient: 0.7);
    b.link(shape, blast, "shape");
    b.link(blast, gas, "sources");
    b.link(air, gas, "forces");
    b.finish(gas, look, out);
}

fn smoke(b: &mut Build) {
    let shape = node!(b, 0, Cylinder, pos: [0.0, 0.0, 0.08], radius: 0.24, height: 0.1);
    let ball = node!(b, 0, Sphere, pos: [0.05, 0.0, 0.95], radius: 0.24);
    let src = node!(b, 1, Emitter, fuel: 0.0, temperature: 1.0, density: 1.2, noise: 0.5, velocity: [0.0, 0.0, 0.6]);
    let gas = node!(b, 2, Gas, size: [1.6, 1.6, 2.4], buoyancy: 3.5, weight: 0.0, cooling: 0.3, dissipation: 0.1, vorticity: 0.5);
    let look = node!(b, 3, GasLook, density: 22.0, contrast: 0.3, detail: 0.6, color: [0.86, 0.86, 0.88], anisotropy: 0.3);
    let out = node!(b, 4, Output, sun: 7.0, ambient: 0.8);
    b.link(shape, src, "shape");
    b.link(src, gas, "sources");
    b.link(ball, gas, "colliders");
    b.finish(gas, look, out);
}

fn flamethrower(b: &mut Build) {
    let shape = node!(b, 0, Sphere, pos: [-1.35, 0.0, 0.6], radius: 0.11);
    let aim = node!(b, 0, Wave, center: 0.0, amount: 1.6, frequency: 0.35);
    let jet = node!(b, 1, Emitter, fuel: 5.0, temperature: 2.0, rate: 80.0, velocity: [7.0, 0.0, 0.8], noise: 0.35, noise_scale: 0.05);
    let air = node!(b, 1, Turbulence, strength: 4.0, scale: 0.3, speed: 2.0);
    let gas = node!(b, 2, Gas, size: [3.2, 1.6, 1.8], resolution: 144.0, buoyancy: 4.0, soot: 0.12, burn_rate: 1.6, heat: 1.0, expansion: 0.6, vorticity: 0.6);
    let look = node!(b, 3, GasLook, density: 6.0, flame: 6.0, kelvin: 1500.0, contrast: 0.6, detail: 0.7, color: [0.4, 0.38, 0.36]);
    let out = node!(b, 4, Output, sun: 1.5, ambient: 0.35);
    b.link(shape, jet, "shape");
    b.drive(aim, jet, "velocity.y");
    b.link(jet, gas, "sources");
    b.link(air, gas, "forces");
    b.finish(gas, look, out);
}

fn tornado(b: &mut Build) {
    let shape = node!(b, 0, Cylinder, pos: [0.0, 0.0, 0.06], radius: 0.3, height: 0.08);
    let fire = node!(b, 1, Emitter, fuel: 4.0, temperature: 1.5, noise: 0.6, noise_scale: 0.1);
    let spin = node!(b, 1, Vortex, pos: [0.0, 0.0, 0.8], strength: 4.0, radius: 0.45);
    let pull = node!(b, 1, Attractor, pos: [0.0, 0.0, 1.9], strength: 7.0, radius: 1.5);
    let gas = node!(b, 2, Gas, size: [1.5, 1.5, 3.0], resolution: 144.0, buoyancy: 7.0, soot: 0.08, burn_rate: 1.6, heat: 1.0, vorticity: 0.3, drag: 0.5);
    let look = node!(b, 3, GasLook, density: 6.0, flame: 5.0, kelvin: 1450.0, contrast: 0.6, detail: 0.7, color: [0.5, 0.48, 0.46]);
    let out = node!(b, 4, Output, sun: 1.2, ambient: 0.35);
    b.link(shape, fire, "shape");
    b.link(fire, gas, "sources");
    b.link(spin, gas, "forces");
    b.link(pull, gas, "forces");
    b.finish(gas, look, out);
}

fn dam(b: &mut Build) {
    let block = node!(b, 0, Box, pos: [-0.65, 0.0, 0.35], size: [0.7, 1.0, 0.7]);
    let post = node!(b, 0, Box, pos: [0.35, 0.0, 0.2], size: [0.18, 0.3, 0.4]);
    let water = node!(b, 1, LiquidSource);
    let sim = node!(b, 2, Liquid, size: [2.0, 1.0, 1.0]);
    let look = node!(b, 3, LiquidLook);
    let out = node!(b, 4, Output, sun: 4.0, ambient: 1.0);
    b.link(block, water, "shape");
    b.link(water, sim, "sources");
    b.link(post, sim, "colliders");
    b.finish(sim, look, out);
}

fn fountain(b: &mut Build) {
    let pool = node!(b, 0, Box, pos: [0.0, 0.0, 0.1], size: [2.0, 2.0, 0.2]);
    let jet = node!(b, 0, Cylinder, pos: [0.0, 0.0, 0.3], radius: 0.07, height: 0.12);
    let still = node!(b, 1, LiquidSource);
    let tap = node!(b, 1, LiquidSource, flow: true, velocity: [0.0, 0.0, 4.4]);
    let sim = node!(b, 2, Liquid, size: [1.6, 1.6, 1.6], resolution: 96.0);
    let look = node!(b, 3, LiquidLook, color: [0.5, 0.82, 0.92]);
    let out = node!(b, 4, Output, sun: 4.0, ambient: 1.0);
    b.link(pool, still, "shape");
    b.link(jet, tap, "shape");
    b.link(still, sim, "sources");
    b.link(tap, sim, "sources");
    b.finish(sim, look, out);
}

fn pour(b: &mut Build) {
    let sway = node!(b, 0, Wave, amount: 0.22, frequency: 0.6);
    let tap = node!(b, 1, Sphere, pos: [0.0, 0.0, 1.25], radius: 0.09);
    let ball = node!(b, 1, Sphere, pos: [0.0, 0.0, 0.5], radius: 0.28);
    let flow = node!(b, 2, LiquidSource, flow: true, velocity: [0.0, 0.0, -1.5]);
    let sim = node!(b, 3, Liquid, size: [1.4, 1.4, 1.4], resolution: 96.0, splash: 0.6);
    let look = node!(b, 4, LiquidLook, color: [0.95, 0.62, 0.2], clarity: 0.6, ior: 1.45);
    let out = node!(b, 5, Output, sun: 4.0, ambient: 1.0);
    b.drive(sway, tap, "pos.x");
    b.link(tap, flow, "shape");
    b.link(flow, sim, "sources");
    b.link(ball, sim, "colliders");
    b.finish(sim, look, out);
}

#[cfg(test)]
mod tests {
    #[test]
    fn presets_evaluate_without_complaints() {
        for n in super::names() {
            let p = super::load(n).unwrap();
            for t in [0.0, 1.0, 3.0] {
                let (_, issues) = p.graph.evaluate(t, p.fps, &mut Default::default()).unwrap();
                assert!(issues.is_empty(), "{n}: {issues:?}");
            }
        }
        assert!(super::load("fire-tornado").is_some());
    }
}
