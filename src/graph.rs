//! The node graph: what nodes exist, how they connect, and how they become a [`Scene`].
//!
//! `NodeType::spec` is the single description of every node. The editor, the inspector, saved files
//! and evaluation all read from it.

use crate::mesh::MeshField;
use crate::scene::*;
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Socket {
    Shape,
    Source,
    Force,
    Fluid,
    Look,
    Number,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NodeType {
    Sphere,
    Box,
    Cylinder,
    Torus,
    Mesh,
    Emitter,
    LiquidSource,
    Wind,
    Turbulence,
    Vortex,
    Attractor,
    Gas,
    Liquid,
    GasLook,
    LiquidLook,
    Output,
    Number,
    Time,
    Wave,
    Noise,
    Math,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Value {
    Bool(bool),
    Float(f32),
    Vec3([f32; 3]),
    Text(String),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Float { min: f32, max: f32, unit: &'static str },
    Int { min: f32, max: f32 },
    Vec3 { min: f32, max: f32, unit: &'static str },
    Color,
    Bool,
    Choice(&'static [&'static str]),
    File(&'static [&'static str]),
}

pub struct Param {
    pub key: &'static str,
    pub label: &'static str,
    pub kind: Kind,
    pub default: Value,
    pub tip: &'static str,
}

pub struct Input {
    pub key: &'static str,
    pub label: &'static str,
    pub socket: Socket,
    /// Accepts any number of links.
    pub many: bool,
}

pub struct Spec {
    pub title: &'static str,
    pub group: &'static str,
    pub tip: &'static str,
    pub inputs: Vec<Input>,
    pub output: Option<Socket>,
    pub params: Vec<Param>,
}

pub const MATH_OPS: &[&str] = &["Add", "Subtract", "Multiply", "Divide", "Minimum", "Maximum", "Power"];

fn float(key: &'static str, label: &'static str, v: f32, min: f32, max: f32, unit: &'static str, tip: &'static str) -> Param {
    Param { key, label, kind: Kind::Float { min, max, unit }, default: Value::Float(v), tip }
}
fn int(key: &'static str, label: &'static str, v: f32, min: f32, max: f32, tip: &'static str) -> Param {
    Param { key, label, kind: Kind::Int { min, max }, default: Value::Float(v), tip }
}
fn vec3(key: &'static str, label: &'static str, v: [f32; 3], min: f32, max: f32, unit: &'static str, tip: &'static str) -> Param {
    Param { key, label, kind: Kind::Vec3 { min, max, unit }, default: Value::Vec3(v), tip }
}
fn color(key: &'static str, label: &'static str, v: [f32; 3], tip: &'static str) -> Param {
    Param { key, label, kind: Kind::Color, default: Value::Vec3(v), tip }
}
fn toggle(key: &'static str, label: &'static str, v: bool, tip: &'static str) -> Param {
    Param { key, label, kind: Kind::Bool, default: Value::Bool(v), tip }
}
fn input(key: &'static str, label: &'static str, socket: Socket, many: bool) -> Input {
    Input { key, label, socket, many }
}

impl NodeType {
    pub const ALL: [NodeType; 21] = {
        use NodeType::*;
        [
            Sphere, Box, Cylinder, Torus, Mesh, Emitter, LiquidSource, Wind, Turbulence, Vortex, Attractor, Gas,
            Liquid, GasLook, LiquidLook, Output, Number, Time, Wave, Noise, Math,
        ]
    };

    pub fn spec(self) -> &'static Spec {
        static SPECS: std::sync::LazyLock<HashMap<NodeType, Spec>> =
            std::sync::LazyLock::new(|| NodeType::ALL.iter().map(|t| (*t, t.describe())).collect());
        &SPECS[&self]
    }

    fn describe(self) -> Spec {
        use Socket as S;
        const BIG: f32 = 1000.0;
        let pos = || vec3("pos", "Position", [0.0, 0.0, 0.3], -BIG, BIG, "m", "Centre of the shape");
        let rot = || vec3("rot", "Rotation", [0.0; 3], -360.0, 360.0, "°", "Rotation around X, Y and Z");
        let shape = |title, tip, params| Spec { title, group: "Shape", tip, inputs: vec![], output: Some(S::Shape), params };
        let force = |title, tip, params| Spec { title, group: "Force", tip, inputs: vec![], output: Some(S::Force), params };
        let value = |title, tip, inputs, params| Spec { title, group: "Value", tip, inputs, output: Some(S::Number), params };
        let timing = |on: f32| {
            [
                float("start", "Start", 0.0, 0.0, BIG, "s", "When it switches on"),
                float("length", "Length", on, 0.0, BIG, "s", "How long it stays on. 0 means forever"),
            ]
        };
        let domain = |size, open_sides| {
            vec![
                int("resolution", "Resolution", 128.0, 16.0, 512.0, "Cells along the longest side. The main speed and detail control"),
                vec3("size", "Domain size", size, 0.05, BIG, "m", "The box the simulation lives in"),
                vec3("base", "Domain base", [0.0; 3], -BIG, BIG, "m", "Centre of the box's floor"),
                toggle("open_top", "Open top", true, "Fluid can leave through the top"),
                toggle("open_sides", "Open sides", open_sides, "Fluid can leave through the sides"),
                toggle("open_floor", "Open floor", false, "Fluid can leave through the floor"),
            ]
        };
        let solver_inputs = || {
            vec![
                input("sources", "Sources", S::Source, true),
                input("forces", "Forces", S::Force, true),
                input("colliders", "Colliders", S::Shape, true),
            ]
        };
        match self {
            Self::Sphere => shape("Sphere", "A ball, or an ellipsoid when stretched", vec![
                pos(),
                float("radius", "Radius", 0.2, 0.001, BIG, "m", "Distance from centre to surface"),
                vec3("stretch", "Stretch", [1.0; 3], 0.01, 100.0, "×", "Scales each axis"),
                rot(),
            ]),
            Self::Box => shape("Box", "A rectangular block", vec![
                pos(),
                vec3("size", "Size", [0.4; 3], 0.001, BIG, "m", "Full width, depth and height"),
                rot(),
            ]),
            Self::Cylinder => shape("Cylinder", "A disc, column or pipe end", vec![
                pos(),
                float("radius", "Radius", 0.2, 0.001, BIG, "m", "Distance from axis to side"),
                float("height", "Height", 0.1, 0.001, BIG, "m", "Length along its axis"),
                rot(),
            ]),
            Self::Torus => shape("Torus", "A ring", vec![
                pos(),
                float("radius", "Radius", 0.3, 0.001, BIG, "m", "Centre of the ring to the middle of the tube"),
                float("thickness", "Thickness", 0.05, 0.001, BIG, "m", "Radius of the tube"),
                rot(),
            ]),
            Self::Mesh => shape("Mesh", "Any closed OBJ model", vec![
                Param { key: "file", label: "File", kind: Kind::File(&["obj"]), default: Value::Text(String::new()), tip: "An .obj file. In Blender: File > Export > Wavefront" },
                pos(),
                float("scale", "Size", 0.6, 0.001, BIG, "m", "Length of the longest side"),
                rot(),
            ]),
            Self::Emitter => Spec {
                title: "Emitter", group: "Source", tip: "Pours smoke, heat and fuel out of a shape",
                inputs: vec![input("shape", "Shape", S::Shape, false)], output: Some(S::Source),
                params: [
                    vec![
                        float("fuel", "Fuel", 1.0, 0.0, 20.0, "", "Burns into flame, heat and smoke"),
                        float("temperature", "Heat", 1.0, 0.0, 10.0, "", "Hot gas rises and lights fuel"),
                        float("density", "Smoke", 0.0, 0.0, 20.0, "", "Smoke added directly"),
                        vec3("velocity", "Velocity", [0.0; 3], -200.0, 200.0, "m/s", "Pushes gas as it comes out"),
                        float("rate", "Rate", 15.0, 0.1, 200.0, "/s", "How quickly the shape fills up"),
                        float("noise", "Noise", 0.6, 0.0, 1.0, "", "Breaks up the source so it looks less perfect"),
                        float("noise_scale", "Noise size", 0.12, 0.005, 10.0, "m", "Size of the noise blobs"),
                    ],
                    timing(0.0).into(),
                ].concat(),
            },
            Self::LiquidSource => Spec {
                title: "Liquid Source", group: "Source", tip: "Fills a shape with liquid",
                inputs: vec![input("shape", "Shape", S::Shape, false)], output: Some(S::Source),
                params: [
                    vec![
                        toggle("flow", "Keep flowing", false, "Off fills the shape once. On is a tap"),
                        vec3("velocity", "Velocity", [0.0; 3], -200.0, 200.0, "m/s", "Speed of new liquid"),
                    ],
                    timing(0.0).into(),
                ].concat(),
            },
            Self::Wind => force("Wind", "Drags the fluid towards a steady velocity", vec![
                vec3("velocity", "Velocity", [1.0, 0.0, 0.0], -200.0, 200.0, "m/s", "Speed and direction"),
                float("strength", "Strength", 0.5, 0.0, 50.0, "/s", "How quickly the fluid catches up"),
            ]),
            Self::Turbulence => force("Turbulence", "Stirs the fluid with swirling noise", vec![
                float("strength", "Strength", 3.0, 0.0, 200.0, "m/s²", "How hard it pushes"),
                float("scale", "Swirl size", 0.3, 0.01, 50.0, "m", "Size of the swirls"),
                float("speed", "Speed", 1.0, 0.0, 20.0, "", "How fast the pattern changes"),
            ]),
            Self::Vortex => force("Vortex", "Spins the fluid around an axis", vec![
                vec3("pos", "Position", [0.0, 0.0, 0.5], -BIG, BIG, "m", "A point on the axis"),
                vec3("axis", "Axis", [0.0, 0.0, 1.0], -1.0, 1.0, "", "Direction it spins around"),
                float("strength", "Strength", 10.0, -500.0, 500.0, "m/s²", "Negative spins the other way"),
                float("radius", "Radius", 0.5, 0.01, BIG, "m", "Fades beyond this distance"),
            ]),
            Self::Attractor => force("Attractor", "Pulls the fluid towards a point", vec![
                vec3("pos", "Position", [0.0, 0.0, 1.0], -BIG, BIG, "m", "The point"),
                float("strength", "Strength", 5.0, -500.0, 500.0, "m/s²", "Negative pushes away"),
                float("radius", "Radius", 0.8, 0.01, BIG, "m", "Fades beyond this distance"),
            ]),
            Self::Gas => Spec {
                title: "Smoke & Fire", group: "Solver", tip: "Simulates smoke, fire and explosions",
                inputs: solver_inputs(), output: Some(S::Fluid),
                params: [
                    domain([1.5, 1.5, 2.25], true),
                    vec![
                        float("buoyancy", "Lift", 5.0, -50.0, 50.0, "", "How strongly heat rises"),
                        float("weight", "Smoke weight", 0.3, -20.0, 20.0, "", "How strongly smoke sinks"),
                        float("vorticity", "Curl", 0.4, 0.0, 5.0, "", "Puts back small swirls the grid loses"),
                        float("detail", "Sharpness", 1.0, 0.0, 1.0, "", "Lower is softer"),
                        float("dissipation", "Smoke fade", 0.3, 0.0, 20.0, "/s", "How quickly smoke disappears"),
                        float("cooling", "Cooling", 0.8, 0.0, 20.0, "/s", "How quickly heat is lost"),
                        float("burn_rate", "Burn speed", 3.0, 0.0, 50.0, "/s", "Slow gives tall flames, fast gives short ones"),
                        float("ignition", "Ignition heat", 0.3, 0.01, 5.0, "", "Fuel lights above this heat"),
                        float("heat", "Heat from fuel", 1.2, 0.0, 20.0, "", "Heat released by burning"),
                        float("soot", "Smoke from fuel", 0.6, 0.0, 20.0, "", "Smoke released by burning"),
                        float("expansion", "Expansion", 1.0, 0.0, 100.0, "", "How much burning gas swells. High for explosions"),
                        float("drag", "Drag", 0.05, 0.0, 20.0, "/s", "Slows everything down"),
                        int("quality", "Solver passes", 1.0, 1.0, 6.0, "Raise if smoke leaks through colliders"),
                    ],
                ].concat(),
            },
            Self::Liquid => Spec {
                title: "Liquid", group: "Solver", tip: "Simulates water and other liquids",
                inputs: solver_inputs(), output: Some(S::Fluid),
                params: [
                    domain([2.0, 1.0, 1.0], false),
                    vec![
                        float("gravity", "Gravity", 9.81, -50.0, 50.0, "m/s²", "Pull towards the floor"),
                        float("splash", "Splash", 0.9, 0.0, 1.0, "", "Low is calm and thick, high is lively"),
                        float("viscosity", "Thickness", 0.0, 0.0, 60.0, "", "Water is 0, honey is around 30"),
                        int("smoothing", "Surface smoothing", 2.0, 1.0, 8.0, "Higher hides ripples and small drops"),
                        float("max_particles", "Particle limit", 2.0, 0.05, 16.0, "M", "Millions of particles to reserve memory for"),
                        int("quality", "Solver passes", 2.0, 1.0, 6.0, "Raise if liquid squashes or bounces"),
                    ],
                ].concat(),
            },
            Self::GasLook => Spec {
                title: "Gas Look", group: "Look", tip: "Colour and brightness of smoke and flame",
                inputs: vec![input("fluid", "Fluid", S::Fluid, false)], output: Some(S::Look),
                params: vec![
                    color("color", "Smoke colour", [0.8; 3], "Lighter smoke scatters more light"),
                    float("density", "Thickness", 12.0, 0.0, 500.0, "", "How much light smoke blocks"),
                    float("anisotropy", "Forward glow", 0.2, -0.9, 0.9, "", "Brightens smoke when lit from behind"),
                    float("flame", "Flame", 3.0, 0.0, 200.0, "", "Brightness of fire"),
                    float("kelvin", "Flame heat", 1500.0, 800.0, 12000.0, "K", "Low is red, high is blue-white"),
                ],
            },
            Self::LiquidLook => Spec {
                title: "Liquid Look", group: "Look", tip: "Colour and clarity of liquid",
                inputs: vec![input("fluid", "Fluid", S::Fluid, false)], output: Some(S::Look),
                params: vec![
                    color("color", "Colour", [0.35, 0.75, 0.9], "Tint of deep liquid"),
                    float("clarity", "Clarity", 1.5, 0.01, 100.0, "m", "How far you can see through it"),
                    float("ior", "Refraction", 1.33, 1.0, 2.5, "", "Water is 1.33, glass is 1.5"),
                ],
            },
            Self::Output => Spec {
                title: "Output", group: "Output", tip: "What the viewport shows and what gets exported",
                inputs: vec![input("look", "Look", S::Look, false)], output: None,
                params: vec![
                    float("sun", "Sun", 3.0, 0.0, 100.0, "", "Brightness of the main light"),
                    float("sun_angle", "Sun angle", -40.0, -360.0, 360.0, "°", "Compass direction of the sun"),
                    float("sun_height", "Sun height", 48.0, 0.0, 90.0, "°", "Height above the horizon"),
                    float("ambient", "Sky", 0.6, 0.0, 20.0, "", "Soft light from all around"),
                    float("exposure", "Exposure", 1.0, 0.01, 50.0, "", "Overall brightness"),
                    color("background", "Background", [0.02; 3], "Colour behind everything"),
                    toggle("ground", "Ground", true, "Show the floor"),
                ],
            },
            Self::Number => value("Number", "One value to share between nodes", vec![], vec![
                float("value", "Value", 1.0, -1e6, 1e6, "", "The value"),
            ]),
            Self::Time => value("Time", "Counts up as the simulation runs", vec![], vec![
                float("speed", "Speed", 1.0, -1000.0, 1000.0, "/s", "Added every second"),
                float("offset", "Offset", 0.0, -1e6, 1e6, "", "Value at the first frame"),
            ]),
            Self::Wave => value("Wave", "Swings smoothly back and forth", vec![], vec![
                float("center", "Centre", 0.0, -1e6, 1e6, "", "Middle of the swing"),
                float("amount", "Amount", 0.5, -1e6, 1e6, "", "How far it swings each way"),
                float("frequency", "Frequency", 0.5, 0.0, 100.0, "Hz", "Swings per second"),
                float("phase", "Phase", 0.0, -1.0, 1.0, "", "Where in the swing it starts"),
            ]),
            Self::Noise => value("Noise", "Wanders at random", vec![], vec![
                float("center", "Centre", 0.0, -1e6, 1e6, "", "Middle of the range"),
                float("amount", "Amount", 0.5, -1e6, 1e6, "", "How far it wanders each way"),
                float("frequency", "Frequency", 1.0, 0.0, 100.0, "Hz", "Changes per second"),
                int("seed", "Seed", 1.0, 0.0, 9999.0, "Pick a different pattern"),
            ]),
            Self::Math => value("Math", "Combines two values", vec![], vec![
                Param { key: "op", label: "Operation", kind: Kind::Choice(MATH_OPS), default: Value::Float(0.0), tip: "What to do with A and B" },
                float("a", "A", 0.0, -1e6, 1e6, "", "First value"),
                float("b", "B", 0.0, -1e6, 1e6, "", "Second value"),
            ]),
        }
    }
}

impl Clone for Param {
    fn clone(&self) -> Self {
        Self { default: self.default.clone(), ..*self }
    }
}

pub type NodeId = u32;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Node {
    pub kind: NodeType,
    pub pos: [f32; 2],
    /// Only values that differ from the defaults need to be here.
    #[serde(default)]
    pub values: BTreeMap<String, Value>,
    /// Number sockets shown on the node, such as `rate` or `pos.x`.
    #[serde(default)]
    pub exposed: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Link {
    pub from: NodeId,
    pub to: NodeId,
    pub input: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Graph {
    pub nodes: BTreeMap<NodeId, Node>,
    pub links: Vec<Link>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Issue {
    pub node: Option<NodeId>,
    pub text: String,
}

/// Loaded meshes, so a file is only read when its path changes. Failures are kept too.
#[derive(Default)]
pub struct MeshCache(HashMap<String, Result<Arc<MeshField>, String>>);

impl MeshCache {
    fn get(&mut self, path: &str) -> Result<Arc<MeshField>, String> {
        self.0
            .entry(path.into())
            .or_insert_with(|| MeshField::load(path.as_ref()).map(Arc::new).map_err(|e| format!("{e:#}")))
            .clone()
    }

    /// Forget a file so it is read again.
    pub fn forget(&mut self, path: &str) {
        self.0.remove(path);
    }
}

impl Graph {
    pub fn add(&mut self, kind: NodeType, pos: [f32; 2]) -> NodeId {
        let id = self.nodes.keys().next_back().map_or(1, |k| k + 1);
        self.nodes.insert(id, Node { kind, pos, values: BTreeMap::new(), exposed: vec![] });
        id
    }

    pub fn set(&mut self, id: NodeId, key: &str, value: Value) {
        if let Some(n) = self.nodes.get_mut(&id) {
            n.values.insert(key.into(), value);
        }
    }

    pub fn remove(&mut self, id: NodeId) {
        self.nodes.remove(&id);
        self.links.retain(|l| l.from != id && l.to != id);
    }

    /// The socket type of an input, if the node has it.
    pub fn input_socket(&self, id: NodeId, input: &str) -> Option<(Socket, bool)> {
        let node = self.nodes.get(&id)?;
        if node.exposed.iter().any(|e| e == input) {
            return Some((Socket::Number, false));
        }
        node.kind.spec().inputs.iter().find(|i| i.key == input).map(|i| (i.socket, i.many))
    }

    pub fn reaches(&self, from: NodeId, to: NodeId) -> bool {
        let mut seen = std::collections::HashSet::new();
        let mut todo = vec![from];
        while let Some(n) = todo.pop() {
            if n == to {
                return true;
            }
            if seen.insert(n) {
                todo.extend(self.links.iter().filter(|l| l.from == n).map(|l| l.to));
            }
        }
        false
    }

    pub fn can_connect(&self, from: NodeId, to: NodeId, input: &str) -> bool {
        let out = self.nodes.get(&from).and_then(|n| n.kind.spec().output);
        let into = self.input_socket(to, input).map(|s| s.0);
        out.is_some() && out == into && !self.reaches(to, from)
    }

    pub fn connect(&mut self, from: NodeId, to: NodeId, input: &str) -> bool {
        if !self.can_connect(from, to, input) {
            return false;
        }
        let many = self.input_socket(to, input).is_some_and(|s| s.1);
        self.links.retain(|l| !(l.to == to && l.input == input && (!many || l.from == from)));
        self.links.push(Link { from, to, input: input.into() });
        true
    }

    /// Shows or hides a number socket. Hiding also drops its link.
    pub fn toggle_exposed(&mut self, id: NodeId, key: &str) {
        let Some(n) = self.nodes.get_mut(&id) else { return };
        if let Some(i) = n.exposed.iter().position(|e| e == key) {
            n.exposed.remove(i);
            self.links.retain(|l| !(l.to == id && l.input == key));
        } else {
            n.exposed.push(key.into());
        }
    }

    pub fn value(&self, id: NodeId, key: &str) -> Value {
        let node = &self.nodes[&id];
        let param = node.kind.spec().params.iter().find(|p| p.key == key);
        let default = param.map(|p| p.default.clone()).unwrap_or(Value::Float(0.0));
        match node.values.get(key) {
            Some(v) if std::mem::discriminant(v) == std::mem::discriminant(&default) => v.clone(),
            _ => default,
        }
    }

    pub fn link_into(&self, id: NodeId, input: &str) -> Option<NodeId> {
        self.links.iter().find(|l| l.to == id && l.input == input).map(|l| l.from)
    }

    fn links_into(&self, id: NodeId, input: &str) -> impl Iterator<Item = NodeId> {
        self.links.iter().filter(move |l| l.to == id && l.input == input).map(|l| l.from)
    }

    /// Drops anything a hand-edited or newer file got wrong, and says what.
    pub fn repair(&mut self) -> Vec<String> {
        let mut notes = vec![];
        for (id, n) in &mut self.nodes {
            let spec = n.kind.spec();
            n.exposed.retain(|e| {
                let (key, axis) = e.split_once('.').map_or((e.as_str(), None), |(k, a)| (k, Some(a)));
                spec.params.iter().any(|p| p.key == key && match p.kind {
                    Kind::Float { .. } | Kind::Int { .. } => axis.is_none(),
                    Kind::Vec3 { .. } => matches!(axis, Some("x" | "y" | "z")),
                    _ => false,
                })
            });
            n.values.retain(|k, _| {
                let ok = spec.params.iter().any(|p| p.key == k);
                if !ok {
                    notes.push(format!("{} {id} has no setting called '{k}'", spec.title));
                }
                ok
            });
            if !n.pos.iter().all(|p| p.is_finite()) {
                n.pos = [0.0; 2];
            }
        }
        for l in std::mem::take(&mut self.links) {
            if !self.connect(l.from, l.to, &l.input) {
                notes.push(format!("dropped a link from {} to {} ({})", l.from, l.to, l.input));
            }
        }
        notes
    }

    /// The scene at `time`. `dt` is the frame length, used to measure how fast shapes move.
    pub fn evaluate(&self, time: f32, fps: f32, meshes: &mut MeshCache) -> Result<(Scene, Vec<Issue>), Issue> {
        Eval { g: self, time, dt: 1.0 / fps, meshes, issues: vec![] }.scene(fps)
    }

    /// Current value of a number socket or parameter, following links.
    pub fn number(&self, id: NodeId, key: &str, time: f32) -> f32 {
        if let Some(from) = self.link_into(id, key) {
            return self.output_number(from, time);
        }
        let (name, axis) = key.split_once('.').unwrap_or((key, ""));
        let v = match self.value(id, name) {
            Value::Float(v) => v,
            Value::Vec3(v) => v[match axis { "y" => 1, "z" => 2, _ => 0 }],
            Value::Bool(b) => b as u32 as f32,
            Value::Text(_) => 0.0,
        };
        if v.is_finite() { v } else { 0.0 }
    }

    pub fn output_number(&self, id: NodeId, time: f32) -> f32 {
        let Some(node) = self.nodes.get(&id) else { return 0.0 };
        let f = |k| self.number(id, k, time);
        let v = match node.kind {
            NodeType::Number => f("value"),
            NodeType::Time => f("offset") + f("speed") * time,
            NodeType::Wave => {
                f("center") + f("amount") * (std::f32::consts::TAU * (f("frequency") * time + f("phase"))).sin()
            }
            NodeType::Noise => f("center") + f("amount") * noise(f("frequency") * time, f("seed") as u32),
            NodeType::Math => {
                let (a, b) = (f("a"), f("b"));
                match f("op") as usize {
                    0 => a + b,
                    1 => a - b,
                    2 => a * b,
                    3 => if b == 0.0 { 0.0 } else { a / b },
                    4 => a.min(b),
                    5 => a.max(b),
                    _ => a.powf(b),
                }
            }
            _ => 0.0,
        };
        if v.is_finite() { v } else { 0.0 }
    }
}

/// Smooth 1D noise in -1..1.
fn noise(x: f32, seed: u32) -> f32 {
    let at = |i: i64| {
        let mut h = (i as u32).wrapping_mul(0x9E37_79B1) ^ seed.wrapping_mul(0x85EB_CA77);
        h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
        h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
        (h ^ (h >> 15)) as f32 / u32::MAX as f32 * 2.0 - 1.0
    };
    let i = x.floor();
    let t = x - i;
    let s = t * t * (3.0 - 2.0 * t);
    at(i as i64) * (1.0 - s) + at(i as i64 + 1) * s
}

struct Eval<'a> {
    g: &'a Graph,
    time: f32,
    dt: f32,
    meshes: &'a mut MeshCache,
    issues: Vec<Issue>,
}

impl Eval<'_> {
    fn f(&self, id: NodeId, key: &str) -> f32 {
        self.f_at(id, key, self.time)
    }

    fn f_at(&self, id: NodeId, key: &str, time: f32) -> f32 {
        let v = self.g.number(id, key, time);
        let name = key.split_once('.').map_or(key, |k| k.0);
        match self.g.nodes[&id].kind.spec().params.iter().find(|p| p.key == name).map(|p| p.kind) {
            Some(Kind::Float { min, max, .. } | Kind::Vec3 { min, max, .. }) => v.clamp(min, max),
            Some(Kind::Int { min, max }) => v.round().clamp(min, max),
            Some(Kind::Color) => v.clamp(0.0, 1.0),
            _ => v,
        }
    }

    fn v_at(&self, id: NodeId, key: &str, time: f32) -> Vec3 {
        Vec3::from(["x", "y", "z"].map(|a| self.f_at(id, &format!("{key}.{a}"), time)))
    }

    fn v(&self, id: NodeId, key: &str) -> Vec3 {
        self.v_at(id, key, self.time)
    }

    /// A speed added up since the start, so changing it over time never makes a pattern jump.
    fn travelled(&self, id: NodeId, key: &str) -> f32 {
        if self.g.link_into(id, key).is_none() {
            return self.f(id, key) * self.time;
        }
        let frames = (self.time / self.dt).round() as u32;
        (0..frames).map(|i| self.f_at(id, key, i as f32 * self.dt) * self.dt).sum()
    }

    fn on(&self, id: NodeId, key: &str) -> bool {
        self.g.value(id, key) == Value::Bool(true)
    }

    fn warn(&mut self, id: NodeId, text: impl Into<String>) {
        self.issues.push(Issue { node: Some(id), text: text.into() });
    }

    fn shape(&mut self, id: NodeId) -> Option<Shape> {
        let mut mesh = None;
        let (kind, size) = match self.g.nodes[&id].kind {
            NodeType::Sphere => (ShapeKind::Sphere, self.v(id, "stretch") * self.f(id, "radius") * 2.0),
            NodeType::Box => (ShapeKind::Box, self.v(id, "size")),
            NodeType::Cylinder => {
                let d = self.f(id, "radius") * 2.0;
                (ShapeKind::Cylinder, Vec3::new(d, d, self.f(id, "height")))
            }
            NodeType::Torus => {
                let t = self.f(id, "thickness");
                (ShapeKind::Torus, Vec3::new((self.f(id, "radius") + t) * 2.0, 1.0, t * 2.0))
            }
            NodeType::Mesh => {
                let Value::Text(path) = self.g.value(id, "file") else { return None };
                if path.is_empty() {
                    self.warn(id, "Choose an OBJ file");
                    return None;
                }
                match self.meshes.get(&path) {
                    Ok(m) => {
                        let size = m.aspect * self.f(id, "scale") * 1.1;
                        mesh = Some(m);
                        (ShapeKind::Mesh, size)
                    }
                    Err(e) => {
                        self.warn(id, format!("Could not load the mesh: {e}"));
                        return None;
                    }
                }
            }
            _ => return None,
        };
        let pos = self.v(id, "pos");
        let vel = if self.time >= self.dt * 0.5 { (pos - self.v_at(id, "pos", self.time - self.dt)) / self.dt } else { Vec3::ZERO };
        Some(Shape { kind, pos, size, rot: self.v(id, "rot"), vel, mesh })
    }

    fn source(&mut self, id: NodeId, liquid: bool) -> Option<Emitter> {
        let is_liquid = self.g.nodes[&id].kind == NodeType::LiquidSource;
        if is_liquid != liquid {
            self.warn(id, if liquid { "Use a Liquid Source with the Liquid solver" } else { "Use an Emitter with Smoke & Fire" });
            return None;
        }
        let Some(from) = self.g.link_into(id, "shape") else {
            self.warn(id, "Connect a shape to emit from");
            return None;
        };
        let shape = self.shape(from)?;
        let (start, length) = (self.f(id, "start"), self.f(id, "length"));
        // Half a frame of slack so rounding never drops the first frame.
        let age = self.time - start + self.dt * 0.5;
        let mut on = age >= 0.0 && (length == 0.0 || age < length.max(self.dt));
        if liquid && !self.on(id, "flow") {
            on = (0.0..self.dt).contains(&age);
        }
        let g = |k| if liquid { 0.0 } else { self.f(id, k) };
        Some(Emitter {
            shape,
            on,
            vel: self.v(id, "velocity"),
            density: g("density"),
            temperature: g("temperature"),
            fuel: g("fuel"),
            rate: g("rate"),
            noise: g("noise"),
            noise_scale: g("noise_scale"),
        })
    }

    fn force(&self, id: NodeId) -> Option<Force> {
        let base = Force {
            kind: ForceKind::Wind, pos: Vec3::ZERO, dir: Vec3::Z, strength: self.f(id, "strength"), radius: 1.0,
            scale: 1.0, speed: 0.0,
        };
        Some(match self.g.nodes[&id].kind {
            NodeType::Wind => Force { dir: self.v(id, "velocity"), ..base },
            NodeType::Turbulence => {
                Force { kind: ForceKind::Turbulence, scale: self.f(id, "scale"), speed: 2.0 * self.travelled(id, "speed"), ..base }
            }
            NodeType::Vortex => Force {
                kind: ForceKind::Vortex, pos: self.v(id, "pos"), dir: self.v(id, "axis"), radius: self.f(id, "radius"),
                ..base
            },
            NodeType::Attractor => {
                Force { kind: ForceKind::Attractor, pos: self.v(id, "pos"), radius: self.f(id, "radius"), ..base }
            }
            _ => return None,
        })
    }

    fn scene(mut self, fps: f32) -> Result<(Scene, Vec<Issue>), Issue> {
        let missing = |node, text: &str| Issue { node, text: text.into() };
        let out = self.g.nodes.iter().find(|(_, n)| n.kind == NodeType::Output).map(|(id, _)| *id);
        let out = out.ok_or_else(|| missing(None, "Add an Output node to see something"))?;
        let look = self.g.link_into(out, "look").ok_or_else(|| missing(Some(out), "Connect a look to the Output"))?;
        let solver =
            self.g.link_into(look, "fluid").ok_or_else(|| missing(Some(look), "Connect a solver to this look"))?;

        let liquid = self.g.nodes[&solver].kind == NodeType::Liquid;
        let liquid_look = self.g.nodes[&look].kind == NodeType::LiquidLook;
        if liquid != liquid_look {
            self.warn(look, if liquid { "Use a Liquid Look with the Liquid solver" } else { "Use a Gas Look with Smoke & Fire" });
        }

        let open = |s: &Self, k, bits| if s.on(solver, k) { bits } else { 0 };
        // The grid is fixed for a whole run, so these read their value at the first frame.
        let domain = Domain {
            base: self.v_at(solver, "base", 0.0),
            size: self.v_at(solver, "size", 0.0),
            resolution: self.f_at(solver, "resolution", 0.0) as u32,
            open_walls: open(&self, "open_sides", 0b001111) | open(&self, "open_top", 0b100000) | open(&self, "open_floor", 0b010000),
        };
        let s = |k| self.f(solver, k);
        let fluid = if liquid {
            Fluid::Liquid(LiquidParams {
                gravity: s("gravity"),
                splash: s("splash"),
                viscosity: s("viscosity"),
                max_particles: (self.f_at(solver, "max_particles", 0.0) * 1e6) as u32,
                smoothing: s("smoothing") as u32,
                quality: s("quality") as u32,
            })
        } else {
            Fluid::Gas(GasParams {
                buoyancy: s("buoyancy"),
                weight: s("weight"),
                vorticity: s("vorticity"),
                detail: s("detail"),
                dissipation: s("dissipation"),
                cooling: s("cooling"),
                burn_rate: s("burn_rate"),
                ignition: s("ignition"),
                heat: s("heat"),
                soot: s("soot"),
                expansion: s("expansion"),
                drag: s("drag"),
                quality: s("quality") as u32,
            })
        };

        let ids = |key| self.g.links_into(solver, key).collect::<Vec<_>>();
        let (sources, forces, colliders) = (ids("sources"), ids("forces"), ids("colliders"));
        for list in [&sources, &forces, &colliders] {
            if list.len() > MAX_ITEMS {
                self.warn(solver, format!("Only the first {MAX_ITEMS} inputs of each kind are used"));
            }
        }
        if sources.is_empty() {
            self.warn(solver, "Connect a source, or nothing will appear");
        }
        let emitters = sources.into_iter().filter_map(|id| self.source(id, liquid)).collect();
        let forces = forces.into_iter().filter_map(|id| self.force(id)).collect();
        let colliders = colliders.into_iter().filter_map(|id| self.shape(id)).collect();

        let d = Look::default();
        let l = |k, other| if liquid == liquid_look && self.g.nodes[&look].kind.spec().params.iter().any(|p| p.key == k) { self.f(look, k) } else { other };
        let o = |k| self.f(out, k);
        let (az, el) = (o("sun_angle").to_radians(), o("sun_height").to_radians());
        let look = Look {
            color: self.v(look, "color"),
            density: l("density", d.density),
            anisotropy: l("anisotropy", d.anisotropy),
            flame: l("flame", d.flame),
            kelvin: l("kelvin", d.kelvin),
            clarity: l("clarity", d.clarity),
            ior: l("ior", d.ior),
            sun_dir: Vec3::new(az.cos() * el.cos(), az.sin() * el.cos(), el.sin()),
            sun: o("sun"),
            ambient: o("ambient"),
            exposure: o("exposure"),
            background: self.v(out, "background"),
            ground: self.on(out, "ground"),
        };
        let mut scene = Scene { fluid, domain, emitters, colliders, forces, look, fps };
        // More than four different meshes would overflow the atlas.
        let slots = mesh_slots(&scene);
        let fits = |s: &Shape| s.mesh.as_ref().is_none_or(|m| slots.iter().any(|o| Arc::ptr_eq(o, m)));
        let before = scene.emitters.len() + scene.colliders.len();
        scene.emitters.retain(|e| fits(&e.shape));
        scene.colliders.retain(fits);
        if scene.emitters.len() + scene.colliders.len() < before {
            self.warn(solver, format!("Only {} different meshes can be used at once", crate::mesh::MAX_MESHES));
        }
        Ok((scene, self.issues))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval(g: &Graph, t: f32) -> (Scene, Vec<Issue>) {
        g.evaluate(t, 30.0, &mut MeshCache::default()).unwrap()
    }

    #[test]
    fn every_node_is_described_consistently() {
        for t in NodeType::ALL {
            let s = t.spec();
            let mut keys: Vec<_> = s.params.iter().map(|p| p.key).chain(s.inputs.iter().map(|i| i.key)).collect();
            let n = keys.len();
            keys.sort();
            keys.dedup();
            assert_eq!(keys.len(), n, "{t:?} repeats a key");
            for p in &s.params {
                assert!(!p.tip.is_empty() && !p.key.contains('.'), "{t:?} {}", p.key);
                match (&p.kind, &p.default) {
                    (Kind::Float { min, max, .. } | Kind::Int { min, max }, Value::Float(v)) => assert!(min <= v && v <= max),
                    (Kind::Vec3 { min, max, .. }, Value::Vec3(v)) => assert!(v.iter().all(|x| min <= x && x <= max)),
                    (Kind::Choice(_), Value::Float(_)) | (Kind::Color, Value::Vec3(_)) => {}
                    (Kind::Bool, Value::Bool(_)) | (Kind::File(_), Value::Text(_)) => {}
                    _ => panic!("{t:?} {} has a default of the wrong type", p.key),
                }
            }
        }
    }

    #[test]
    fn links_follow_types_and_never_loop() {
        let mut g = Graph::default();
        let (ball, em, gas) = (g.add(NodeType::Sphere, [0.0; 2]), g.add(NodeType::Emitter, [0.0; 2]), g.add(NodeType::Gas, [0.0; 2]));
        assert!(g.connect(ball, em, "shape"));
        assert!(!g.connect(ball, gas, "sources"));
        assert!(g.connect(em, gas, "sources") && g.connect(ball, gas, "colliders"));
        assert!(!g.connect(gas, em, "shape"));
        // A single input is replaced, not stacked.
        let other = g.add(NodeType::Box, [0.0; 2]);
        assert!(g.connect(other, em, "shape"));
        assert_eq!(g.link_into(em, "shape"), Some(other));
        // Value nodes could loop without the check.
        let (a, b) = (g.add(NodeType::Math, [0.0; 2]), g.add(NodeType::Math, [0.0; 2]));
        g.toggle_exposed(a, "a");
        g.toggle_exposed(b, "a");
        assert!(g.connect(a, b, "a") && !g.connect(b, a, "a") && !g.connect(a, a, "a"));
    }

    #[test]
    fn numbers_drive_parameters_and_motion() {
        let mut g = crate::presets::load("Campfire").unwrap().graph;
        let ball = *g.nodes.iter().find(|(_, n)| n.exposed.is_empty() && n.kind.spec().output == Some(Socket::Shape)).unwrap().0;
        let t = g.add(NodeType::Time, [0.0; 2]);
        g.set(t, "speed", Value::Float(2.0));
        g.toggle_exposed(ball, "pos.x");
        assert!(g.connect(t, ball, "pos.x"));
        let (s, _) = eval(&g, 0.5);
        let moving = s.emitters.iter().find(|e| (e.shape.pos.x - 1.0).abs() < 1e-5).unwrap();
        assert!((moving.shape.vel.x - 2.0).abs() < 1e-3);
        assert_eq!(eval(&g, 0.0).0.emitters[0].shape.vel, Vec3::ZERO);
    }

    #[test]
    fn liquid_fills_once() {
        let g = crate::presets::load("Dam Break").unwrap().graph;
        assert!(eval(&g, 0.0).0.emitters[0].on);
        assert!(!eval(&g, 1.0 / 30.0).0.emitters[0].on);
    }

    #[test]
    fn mistakes_are_explained() {
        let mut m = MeshCache::default();
        assert!(Graph::default().evaluate(0.0, 30.0, &mut m).unwrap_err().text.contains("Output"));
        let mut g = crate::presets::load("Campfire").unwrap().graph;
        let em = *g.nodes.iter().find(|(_, n)| n.kind == NodeType::Emitter).unwrap().0;
        g.links.retain(|l| l.to != em);
        assert!(eval(&g, 0.0).1.iter().any(|i| i.node == Some(em)));
    }

    #[test]
    fn repair_survives_nonsense() {
        let mut g = crate::presets::load("Campfire").unwrap().graph;
        let good = g.clone();
        g.links.push(Link { from: 99, to: 1, input: "shape".into() });
        g.nodes.get_mut(&1).unwrap().values.insert("bogus".into(), Value::Bool(true));
        g.nodes.get_mut(&1).unwrap().exposed.push("pos.w".into());
        assert_eq!(g.repair().len(), 2);
        assert_eq!(g, good);
    }
}
