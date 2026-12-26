//! The node graph: what nodes exist, how they connect, and how they become a [`Scene`].
//!
//! `NodeType::spec` is the single description of every node. The editor, the inspector, saved files
//! and evaluation all read from it.

use crate::keys::{self, Key, Moment};
use crate::mesh::{Clip, MeshField, PAD};
use crate::scene::*;
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, VecDeque};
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
    BlenderObject,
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

impl Param {
    /// The numbers this setting is made of. Empty if it has none.
    pub fn channels(&self) -> Vec<String> {
        match self.kind {
            Kind::Float { .. } | Kind::Int { .. } => vec![self.key.into()],
            Kind::Vec3 { .. } | Kind::Color => ["x", "y", "z"].map(|a| format!("{}.{a}", self.key)).into(),
            _ => vec![],
        }
    }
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
    pub const ALL: [NodeType; 22] = {
        use NodeType::*;
        [
            Sphere, Box, Cylinder, Torus, Mesh, BlenderObject, Emitter, LiquidSource, Wind, Turbulence, Vortex, Attractor, Gas,
            Liquid, GasLook, LiquidLook, Output, Number, Time, Wave, Noise, Math,
        ]
    };

    pub fn spec(self) -> &'static Spec {
        static SPECS: std::sync::LazyLock<HashMap<NodeType, Spec>> =
            std::sync::LazyLock::new(|| NodeType::ALL.iter().map(|t| (*t, t.describe())).collect());
        &SPECS[&self]
    }

    /// Whether a setting can change during a run. The grid cannot, and neither can start times.
    pub fn animates(self, p: &Param) -> bool {
        let fixed: &[&str] = match self {
            Self::Gas | Self::Liquid => &["base", "size", "scale", "resolution", "max_particles", "quality", "smoothing"],
            Self::Emitter | Self::LiquidSource => &["start", "length"],
            _ => &[],
        };
        !p.channels().is_empty() && !fixed.contains(&p.key)
    }

    fn describe(self) -> Spec {
        use Socket as S;
        const BIG: f32 = 1000.0;
        let pos = || vec3("pos", "Position", [0.0, 0.0, 0.3], -BIG, BIG, "m", "Centre of the shape");
        let rot = || vec3("rot", "Rotation", [0.0; 3], -3600.0, 3600.0, "°", "Rotation around X, Y and Z");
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
                toggle("fit", "Fit to shapes", false, "Keeps the box just big enough for the connected shapes, wherever they move"),
                vec3("size", "Domain size", size, 0.01, BIG, "m", "The box the simulation lives in"),
                vec3("base", "Domain base", [0.0; 3], -BIG, BIG, "m", "Centre of the box's floor"),
                float("scale", "Scale", 1.0, 0.01, 1000.0, "×", "1 moves as in real life, where big things look slow. 10 makes something 10 times bigger move like the small one"),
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
            Self::BlenderObject => shape("Blender Object", "An object sent from Blender, moving as it does there", vec![
                Param {
                    key: "file", label: "File", kind: Kind::File(&["swirmesh"]), default: Value::Text(String::new()),
                    tip: "Made by Send to Swirrel in Blender. Sending the object again updates it here",
                },
                vec3("pos", "Offset", [0.0; 3], -BIG, BIG, "m", "Moves it from where it was in Blender"),
                float("scale", "Scale", 1.0, 0.001, BIG, "×", "1 keeps the size it had in Blender"),
                vec3("rot", "Rotation", [0.0; 3], -3600.0, 3600.0, "°", "About Blender's origin"),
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
                        float("max_particles", "Particle limit", 2.0, 0.05, 16.0, "M", "Millions of particles to reserve memory for. Goes up by itself if the liquid needs more to start with"),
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
                    float("contrast", "Contrast", 0.0, 0.0, 2.0, "", "Brighter cores, darker gaps and crisper edges"),
                    float("detail", "Fine detail", 0.0, 0.0, 1.0, "", "Adds wisps finer than the grid, much faster than a higher Resolution"),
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

impl Node {
    /// What to call it: the file it stands for, if any, or else its kind.
    pub fn title(&self) -> String {
        match self.values.get("file") {
            Some(Value::Text(path)) if !path.is_empty() => {
                std::path::Path::new(path).file_stem().map(|s| s.to_string_lossy().replace('_', " ")).unwrap_or_default()
            }
            _ => self.kind.spec().title.to_string(),
        }
    }
}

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
    /// Keyframes by channel, such as `rate` or `pos.x`. Never holds an empty list.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub keys: BTreeMap<String, Vec<Key>>,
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
pub struct MeshCache {
    still: HashMap<String, Result<Arc<MeshField>, String>>,
    clips: HashMap<String, Result<Arc<Clip>, String>>,
    /// Fields of clips at recent moments, newest last.
    poses: VecDeque<(String, i32, Arc<MeshField>)>,
    /// Stand-ins by path, for asking what a graph does without loading or posing anything.
    dry: Option<HashMap<String, Arc<MeshField>>>,
}

impl MeshCache {
    fn dry() -> Self {
        Self { dry: Some(HashMap::new()), ..Default::default() }
    }

    fn stand_in(&mut self, path: &str) -> Option<Arc<MeshField>> {
        let blank = || Arc::new(MeshField { field: vec![], centre: Vec3::ONE, size: Vec3::ONE });
        self.dry.as_mut().map(|d| d.entry(path.into()).or_insert_with(blank).clone())
    }

    fn get(&mut self, path: &str) -> Result<Arc<MeshField>, String> {
        if let Some(m) = self.stand_in(path) {
            return Ok(m);
        }
        self.still
            .entry(path.into())
            .or_insert_with(|| MeshField::load(path.as_ref()).map(Arc::new).map_err(|e| format!("{e:#}")))
            .clone()
    }

    /// Forget a file so it is read again.
    pub fn forget(&mut self, path: &str) {
        self.still.remove(path);
        self.clips.remove(path);
        self.poses.retain(|p| p.0 != path);
    }

    pub fn clip(&mut self, path: &str) -> Result<Arc<Clip>, String> {
        self.clips
            .entry(path.into())
            .or_insert_with(|| Clip::load(path.as_ref()).map(Arc::new).map_err(|e| format!("{e:#}")))
            .clone()
    }

    /// A clip's field at one time, or nothing while the object is empty.
    pub fn pose(&mut self, path: &str, time: f32) -> Result<Option<Arc<MeshField>>, String> {
        if let Some(m) = self.stand_in(path) {
            return Ok(Some(m));
        }
        let clip = self.clip(path)?;
        // Past its end a clip stands still, so every later time is the same pose.
        let at = ((time * clip.fps * 64.0).round() as i32).min(clip.frames() as i32 * 64);
        if let Some(p) = self.poses.iter().find(|p| p.0 == path && p.1 == at) {
            return Ok(Some(p.2.clone()));
        }
        let (tris, vels) = clip.pose(at as f32 / 64.0 / clip.fps);
        let Ok(field) = MeshField::from_triangles(&tris, &vels) else { return Ok(None) };
        let field = Arc::new(field);
        self.poses.push_back((path.into(), at, field.clone()));
        if self.poses.len() > 48 {
            self.poses.pop_front();
        }
        Ok(Some(field))
    }
}

/// A solver's box sized to its shapes.
pub struct Fit {
    pub solver: NodeId,
    pub base: [f32; 3],
    pub size: [f32; 3],
    /// A good Scale for shapes this big.
    pub scale: f32,
    /// Length of the widest source.
    pub widest: f32,
}

/// Fire on a skyscraper would barely seem to move, and on a coin it would be gone in a blink. Anything
/// from the size of a hand to a metre is left true to life, the rest moves as if it were a metre wide.
fn natural_scale(widest: f32) -> f32 {
    if (0.15..=1.0).contains(&widest) {
        return 1.0;
    }
    let unit = 10f32.powf(widest.log10().floor() - 1.0);
    ((widest / unit).round() * unit).clamp(0.01, 1000.0)
}

impl Graph {
    /// The part that decides what the simulation does. Looks and node positions do not.
    pub fn physics(&self) -> Graph {
        let looks = |id: &NodeId| self.nodes.get(id).is_none_or(|n| matches!(n.kind, NodeType::GasLook | NodeType::LiquidLook | NodeType::Output));
        let nodes = self.nodes.iter().filter(|(id, _)| !looks(id)).map(|(id, n)| (*id, Node { pos: [0.0; 2], ..n.clone() })).collect();
        Graph { nodes, links: self.links.iter().filter(|l| !looks(&l.from) && !looks(&l.to)).cloned().collect() }
    }

    /// The first frame, up to `last`, on which two graphs would run the simulation differently.
    pub fn first_change(&self, other: &Graph, fps: f32, last: u32) -> Option<u32> {
        if self.physics() == other.physics() {
            return None;
        }
        let mut meshes = MeshCache::dry();
        let mut at = |g: &Graph, f| g.evaluate(Moment::frame(f, fps).time, fps, &mut meshes).ok().map(|s| Scene { look: Look::default(), ..s.0 });
        (1..=last.max(1)).find(|&f| {
            let (a, b) = (at(self, f), at(other, f));
            a.is_none() || a != b
        })
    }

    /// The solver whose fluid the Output shows.
    pub fn solver(&self) -> Option<NodeId> {
        let out = *self.nodes.iter().find(|(_, n)| n.kind == NodeType::Output)?.0;
        let solver = self.link_into(self.link_into(out, "look")?, "fluid")?;
        matches!(self.nodes.get(&solver)?.kind, NodeType::Gas | NodeType::Liquid).then_some(solver)
    }

    /// Models from outside that a solver uses, as sources or colliders.
    pub fn models_of(&self, solver: NodeId) -> Vec<NodeId> {
        let from = |to, key: &str| self.links_into(to, key).collect::<Vec<_>>();
        let mut all = from(solver, "colliders");
        all.extend(from(solver, "sources").into_iter().flat_map(|s| from(s, "shape")));
        all.retain(|id| self.nodes.get(id).is_some_and(|n| matches!(n.kind, NodeType::Mesh | NodeType::BlenderObject)));
        all
    }

    /// The box that holds the shapes connected to the solver, for as long as they move, with room for the
    /// fluid to spread. Nothing if there is no shape to go by.
    pub fn fit(&self, last: u32, fps: f32, meshes: &mut MeshCache) -> Option<Fit> {
        let id = self.solver()?;
        let none = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        let join = |a: (Vec3, Vec3), b: (Vec3, Vec3)| (a.0.min(b.0), a.1.max(b.1));
        let (mut sources, mut widest) = (none, 0f32);
        let mut colliders: Vec<((Vec3, Vec3), Vec3)> = vec![];
        for i in 0..24 {
            let frame = 1 + (last - 1) * i / 23;
            let (s, _) = self.evaluate(Moment::frame(frame, fps).time, fps, meshes).ok()?;
            let bounds = |s: &Shape| {
                let m = turned(s.rot);
                let size = s.solid_size();
                let half = (m.x_axis.abs() * size.x + m.y_axis.abs() * size.y + m.z_axis.abs() * size.z) * 0.5;
                (s.pos - half, s.pos + half)
            };
            for e in &s.emitters {
                sources = join(sources, bounds(&e.shape));
                widest = widest.max(e.shape.solid_size().max_element());
            }
            colliders.extend(s.colliders.iter().map(|c| (bounds(c), c.solid_size())));
        }
        // A floor or a building can be far bigger than the action, and must not stretch the box to its size.
        let action = if widest > 0.0 { widest.max((sources.1 - sources.0).max_element()) } else { f32::INFINITY };
        let matters = |size: Vec3| {
            let flat = size.min_element() < size.max_element() * 0.1;
            size.max_element() <= action * if flat { 3.0 } else { 10.0 }
        };
        let (lo, hi) = colliders.iter().filter(|c| matters(c.1)).fold(sources, |a, c| join(a, c.0));
        if widest == 0.0 {
            widest = colliders.iter().map(|c| c.1.max_element()).fold(0.0, f32::max);
        }
        if !lo.is_finite() || !hi.is_finite() || widest <= 0.0 {
            return None;
        }
        let gas = self.nodes[&id].kind == NodeType::Gas;
        let big = (hi - lo).max_element();
        let side = big * if gas { 0.3 } else { 0.35 };
        // Blender's ground is at zero, so rest the box there. Objects that float high above it, or
        // reach below it, take the floor with them.
        let floor = if lo.z > big * 2.0 { lo.z - big * 0.5 } else { lo.z.min(0.0) };
        let top = hi.z + big * if gas { 0.7 } else { 0.2 };
        // Neat numbers, whatever the size.
        let unit = 10f32.powf(big.log10().floor() - 2.0);
        let up = |v: f32| (v / unit).ceil() * unit + 0.0;
        Some(Fit {
            solver: id,
            base: [up((lo.x + hi.x) * 0.5), up((lo.y + hi.y) * 0.5), 0.0 - up(-floor)],
            size: [up(hi.x - lo.x + side * 2.0), up(hi.y - lo.y + side * 2.0), up(top - floor)],
            scale: natural_scale(widest),
            widest,
        })
    }

    pub fn apply(&mut self, fit: &Fit) {
        self.set(fit.solver, "base", Value::Vec3(fit.base));
        self.set(fit.solver, "size", Value::Vec3(fit.size));
    }

    pub fn add(&mut self, kind: NodeType, pos: [f32; 2]) -> NodeId {
        let id = self.nodes.keys().next_back().map_or(1, |k| k + 1);
        self.nodes.insert(id, Node { kind, pos, values: BTreeMap::new(), exposed: vec![], keys: BTreeMap::new() });
        id
    }

    pub fn set(&mut self, id: NodeId, key: &str, value: Value) {
        if let Some(n) = self.nodes.get_mut(&id) {
            n.values.insert(key.into(), value);
        }
    }

    /// Changes one number. If it is keyed, the change lands on a key at `frame`.
    pub fn put(&mut self, id: NodeId, channel: &str, v: f32, frame: i32) {
        let (key, axis) = channel.split_once('.').unwrap_or((channel, ""));
        let mut value = self.value(id, key);
        match &mut value {
            Value::Float(f) => *f = v,
            Value::Vec3(p) => p[match axis { "y" => 1, "z" => 2, _ => 0 }] = v,
            _ => return,
        }
        let Some(n) = self.nodes.get_mut(&id) else { return };
        if let Some(k) = n.keys.get_mut(channel) {
            keys::insert(k, frame, v);
        } else {
            n.values.insert(key.into(), value);
        }
    }

    /// Keys these channels at their current values.
    pub fn insert_key(&mut self, id: NodeId, channels: &[String], at: Moment) {
        for c in channels {
            let v = self.number(id, c, at);
            if self.link_into(id, c).is_none() && let Some(n) = self.nodes.get_mut(&id) {
                keys::insert(n.keys.entry(c.clone()).or_default(), at.number().round() as i32, v);
            }
        }
    }

    /// Removes the key on one frame, or all of them. The value stays as it looks now.
    pub fn remove_key(&mut self, id: NodeId, channels: &[String], at: Moment, all: bool) {
        for c in channels {
            let v = self.number(id, c, at);
            let Some(n) = self.nodes.get_mut(&id) else { return };
            let Some(k) = n.keys.get_mut(c) else { continue };
            k.retain(|k| !all && k.frame != at.number().round() as i32);
            if k.is_empty() {
                n.keys.remove(c);
                self.put(id, c, v, 0);
            }
        }
    }

    /// Whether any of these channels is keyed at all, and whether one has a key on this frame.
    pub fn keyed(&self, id: NodeId, channels: &[String], at: Moment) -> (bool, bool) {
        let frame = at.number().round() as i32;
        let lists = || channels.iter().filter_map(|c| self.nodes[&id].keys.get(c));
        (lists().next().is_some(), lists().any(|k| k.iter().any(|k| k.frame == frame)))
    }

    /// A setting as it stands at a moment, keyframes included.
    pub fn value_at(&self, id: NodeId, param: &Param, at: Moment) -> Value {
        let mut value = self.value(id, param.key);
        let channel = |c: &str| self.nodes[&id].keys.get(c).map(|k| keys::sample(k, at.number()));
        match &mut value {
            Value::Float(v) => *v = channel(param.key).unwrap_or(*v),
            Value::Vec3(p) => {
                for (v, c) in p.iter_mut().zip(param.channels()) {
                    *v = channel(&c).unwrap_or(*v);
                }
            }
            _ => {}
        }
        value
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
            let fits = |c: &String| spec.params.iter().any(|p| n.kind.animates(p) && p.channels().contains(c));
            n.keys.retain(|c, k| {
                keys::tidy(k);
                !k.is_empty() && fits(c)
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
    pub fn number(&self, id: NodeId, key: &str, at: Moment) -> f32 {
        if let Some(from) = self.link_into(id, key) {
            return self.output_number(from, at);
        }
        if let Some(k) = self.nodes[&id].keys.get(key) {
            return keys::sample(k, at.number());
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

    pub fn output_number(&self, id: NodeId, at: Moment) -> f32 {
        let Some(node) = self.nodes.get(&id) else { return 0.0 };
        let f = |k| self.number(id, k, at);
        let time = at.time;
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
        let v = self.g.number(id, key, Moment { time, fps: 1.0 / self.dt });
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
        if self.g.link_into(id, key).is_none() && !self.g.nodes[&id].keys.contains_key(key) {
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
                        let size = m.size / m.size.max_element() * self.f(id, "scale") * PAD;
                        mesh = Some(m);
                        (ShapeKind::Mesh, size)
                    }
                    Err(e) => {
                        self.warn(id, format!("Could not load the mesh: {e}"));
                        return None;
                    }
                }
            }
            NodeType::BlenderObject => return self.object(id),
            _ => return None,
        };
        let (pos, rot) = (self.v(id, "pos"), self.v(id, "rot"));
        let (mut vel, mut spin) = (Vec3::ZERO, Vec3::ZERO);
        if self.time >= self.dt * 0.5 {
            let before = self.time - self.dt;
            vel = (pos - self.v_at(id, "pos", before)) / self.dt;
            let turn = Quat::from_mat3(&(turned(rot) * turned(self.v_at(id, "rot", before)).transpose()));
            spin = turn.to_scaled_axis() / self.dt;
        }
        Some(Shape { kind, pos, size, rot, vel, spin, flex: 0.0, mesh })
    }

    fn object(&mut self, id: NodeId) -> Option<Shape> {
        let Value::Text(path) = self.g.value(id, "file") else { return None };
        if path.is_empty() {
            self.warn(id, "Send an object from Blender, or choose its file");
            return None;
        }
        let mesh = match self.meshes.pose(&path, self.time) {
            Ok(m) => m?,
            Err(e) => {
                self.warn(id, format!("Could not load the object: {e}"));
                return None;
            }
        };
        // Where a point fixed to the object's own space ends up.
        let place = |t: f32| self.v_at(id, "pos", t) + turned(self.v_at(id, "rot", t)) * (mesh.centre * self.f_at(id, "scale", t));
        let (pos, rot, scale) = (place(self.time), self.v(id, "rot"), self.f(id, "scale"));
        let (mut vel, mut spin) = (Vec3::ZERO, Vec3::ZERO);
        if self.time >= self.dt * 0.5 {
            let before = self.time - self.dt;
            vel = (pos - place(before)) / self.dt;
            let turn = Quat::from_mat3(&(turned(rot) * turned(self.v_at(id, "rot", before)).transpose()));
            spin = turn.to_scaled_axis() / self.dt;
        }
        Some(Shape { kind: ShapeKind::Mesh, pos, size: mesh.size * scale, rot, vel, spin, flex: scale, mesh: Some(mesh) })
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

        // Something k times bigger moves like the original if everything measured in metres grows by k.
        // Rates per second, and shapes, which are already that big, stay as they are.
        let k = self.f_at(solver, "scale", 0.0).max(1e-3);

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
                gravity: s("gravity") * k,
                splash: s("splash"),
                viscosity: s("viscosity"),
                max_particles: (self.f_at(solver, "max_particles", 0.0) * 1e6) as u32,
                smoothing: s("smoothing") as u32,
                quality: s("quality") as u32,
            })
        } else {
            Fluid::Gas(GasParams {
                buoyancy: s("buoyancy") * k,
                weight: s("weight") * k,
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
        let grow = |e: Emitter| Emitter { vel: e.vel * k, noise_scale: e.noise_scale * k, ..e };
        let emitters: Vec<(NodeId, Emitter)> =
            sources.into_iter().filter_map(|id| Some((id, grow(self.source(id, liquid)?)))).collect();
        let grow = |f: Force| match f.kind {
            // Wind is a speed in `dir`, reached at a rate per second.
            ForceKind::Wind => Force { dir: f.dir * k, ..f },
            _ => Force { strength: f.strength * k, scale: f.scale * k, ..f },
        };
        let forces = forces.into_iter().filter_map(|id| self.force(id).map(grow)).collect();
        let colliders: Vec<Shape> = colliders.into_iter().filter_map(|id| self.shape(id)).collect();
        for (id, e) in &emitters {
            if colliders.iter().any(|c| c.buries(&e.shape)) {
                self.warn(*id, "This is inside a solid object, so nothing can get out. Move it, or use the object as its shape");
            }
        }
        let emitters = emitters.into_iter().map(|e| e.1).collect();

        let d = Look::default();
        let l = |k, other| if liquid == liquid_look && self.g.nodes[&look].kind.spec().params.iter().any(|p| p.key == k) { self.f(look, k) } else { other };
        let o = |k| self.f(out, k);
        let (az, el) = (o("sun_angle").to_radians(), o("sun_height").to_radians());
        let look = Look {
            color: self.v(look, "color"),
            density: l("density", d.density) / k,
            anisotropy: l("anisotropy", d.anisotropy),
            flame: l("flame", d.flame) / k,
            kelvin: l("kelvin", d.kelvin),
            clarity: l("clarity", d.clarity) * k,
            ior: l("ior", d.ior),
            contrast: l("contrast", d.contrast),
            detail: l("detail", d.detail),
            time: self.time,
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
    fn the_box_ignores_a_huge_floor() {
        let mut g = crate::presets::load("Campfire").unwrap().graph;
        let solver = g.solver().unwrap();
        g.links.retain(|l| l.input != "colliders");
        let alone = g.fit(60, 30.0, &mut MeshCache::default()).unwrap();
        let mut add = |size: [f32; 3], z: f32| {
            let b = g.add(NodeType::Box, [0.0; 2]);
            g.set(b, "size", Value::Vec3(size));
            g.set(b, "pos", Value::Vec3([0.0, 0.0, z]));
            assert!(g.connect(b, solver, "colliders"));
            g.fit(60, 30.0, &mut MeshCache::default()).unwrap()
        };
        assert_eq!(add([80.0, 80.0, 0.1], -0.05).size, alone.size);
        let log = add([0.9, 0.2, 0.2], 0.3);
        assert!(log.size[0] > alone.size[0] && log.size[0] < 3.0, "{:?}", log.size);
        assert_eq!((alone.scale, natural_scale(43.7)), (1.0, 44.0));
        assert!((natural_scale(0.02) - 0.02).abs() < 1e-6);
    }

    /// Blender's default cube, as an object file.
    fn cube(name: &str) -> String {
        let path = std::env::temp_dir().join(format!("swirrel-{}-{name}.obj", std::process::id()));
        let mut text = String::new();
        for i in 0..8 {
            let s = |bit| if i & bit == 0 { -1 } else { 1 };
            // OBJ has Y up.
            text += &format!("v {} {} {}\n", s(1), s(2), s(4));
        }
        text += "f 1 3 4 2\nf 5 6 8 7\nf 1 2 6 5\nf 3 7 8 4\nf 1 5 7 3\nf 2 4 8 6\n";
        std::fs::write(&path, text).unwrap();
        path.display().to_string()
    }

    #[test]
    fn the_default_cube_fits_a_small_fire() {
        let file = cube("fit");
        let mut meshes = MeshCache::default();
        let mut g = crate::presets::load("Campfire").unwrap().graph;
        let solver = g.solver().unwrap();
        let mesh = g.add(NodeType::Mesh, [0.0; 2]);
        g.set(mesh, "file", Value::Text(file.clone()));
        g.set(mesh, "scale", Value::Float(2.0));
        let before = g.clone();
        assert!(g.connect(mesh, solver, "colliders"));
        // This only knows meshes by name, not by shape.
        assert_eq!(before.first_change(&g, 30.0, 60), Some(1));
        let fit = g.fit(60, 30.0, &mut meshes).unwrap();
        assert!(fit.size.iter().all(|s| *s > 2.0), "{:?}", fit.size);
        // The fire starts in the middle of the cube, so say why there is none to see.
        let buried = |g: &Graph, m: &mut MeshCache| g.evaluate(0.0, 30.0, m).unwrap().1.iter().any(|i| i.text.contains("inside a solid"));
        assert!(buried(&g, &mut meshes));
        g.set(mesh, "pos", Value::Vec3([3.0, 0.0, 0.0]));
        assert!(!buried(&g, &mut meshes));
        std::fs::remove_file(file).unwrap();
    }

    #[test]
    fn scale_grows_without_jumps() {
        let mut last = natural_scale(0.9);
        for i in 1..200 {
            let now = natural_scale(0.9 * 1.03f32.powi(i));
            assert!(now >= last && now < last * 1.12, "{last} to {now}");
            last = now;
        }
        assert_eq!(natural_scale(2.0), 2.0);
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
    fn keyframes_move_and_turn_shapes() {
        let mut g = crate::presets::load("Campfire").unwrap().graph;
        let em = *g.nodes.iter().find(|(_, n)| n.kind == NodeType::Emitter).unwrap().0;
        let ball = g.link_into(em, "shape").unwrap();
        let param = |k: &str| g.nodes[&ball].kind.spec().params.iter().find(|p| p.key == k).unwrap().channels();
        let (pos, rot) = (&param("pos")[..], &param("rot")[..]);
        let (a, b) = (Moment::frame(1, 30.0), Moment::frame(31, 30.0));
        g.insert_key(ball, pos, a);
        g.insert_key(ball, rot, a);
        // Changing a keyed value keys it.
        g.put(ball, "pos.x", 2.0, 31);
        g.put(ball, "rot.z", 90.0, 31);
        assert_eq!(g.keyed(ball, pos, b), (true, true));
        // A key only changes the frames after the one before it, and none if it changes nothing.
        let mut more = g.clone();
        more.insert_key(ball, pos, b);
        assert_eq!(g.first_change(&more, 30.0, 100), None);
        more.put(ball, "pos.x", 1.0, 60);
        assert_eq!(g.first_change(&more, 30.0, 100), Some(32));
        assert_eq!(g.first_change(&more, 30.0, 20), None);
        let mid = eval(&g, 0.5).0.emitters[0].shape.clone();
        assert!((mid.pos.x - 1.0).abs() < 1e-4 && mid.vel.x > 2.0, "{mid:?}");
        assert!(mid.spin.z > 1.5 && mid.spin.x.abs() < 1e-3, "{:?}", mid.spin);
        assert_eq!(eval(&g, 5.0).0.emitters[0].shape.pos.x, 2.0);
        // Clearing leaves the value where it was.
        g.remove_key(ball, pos, b, true);
        assert_eq!((g.keyed(ball, pos, b), g.number(ball, "pos.x", a)), ((false, false), 2.0));
        let kept = g.clone();
        assert!(g.repair().is_empty() && g == kept);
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
