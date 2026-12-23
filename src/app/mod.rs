//! The window: viewport, node graph, inspector, playback and export.

mod graph_view;
mod inbox;
mod input;
mod inspector;
mod theme;
mod timeline;
mod transform;
mod viewport;

use crate::export::film::{self, Film};
use crate::export::{Bake, blender};
use crate::gpu::{Gpu, device_descriptor};
use crate::graph::{Graph, Issue, MeshCache, NodeType, Value};
use crate::keys::Moment;
use crate::project::Project;
use crate::render::{Camera, Renderer};
use crate::scene::{Look, Scene};
use crate::sim::cache::Cache;
use crate::sim::{Runner, Simulation};
use anyhow::{Result, anyhow};
use eframe::egui::{
    self, Align, Align2, Button, Color32, DragValue, Frame, Key, KeyboardShortcut, Layout, Margin, Modifiers, Panel,
    Rect, RichText, Sense, Stroke, Ui, ViewportCommand, pos2, vec2,
};
use graph_view::GraphView;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};
use std::time::{Instant, SystemTime};
use timeline::Timeline;
use transform::{Mode, Transform};

/// Opens the window. `file` is a project to start with.
pub fn run(file: Option<PathBuf>) -> Result<()> {
    let mut setup = eframe::egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    // Compute shaders rule out the OpenGL fallback.
    setup.instance_descriptor.backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY);
    setup.device_descriptor = Arc::new(device_descriptor);
    let mut viewport = egui::ViewportBuilder::default()
        .with_title("Swirrel")
        .with_app_id("swirrel")
        .with_inner_size([1360.0, 860.0])
        .with_min_inner_size([760.0, 480.0]);
    if let Ok(icon) = eframe::icon_data::from_png_bytes(include_bytes!("../../packaging/icon.png")) {
        viewport = viewport.with_icon(icon);
    }
    let options = eframe::NativeOptions {
        viewport,
        wgpu_options: eframe::egui_wgpu::WgpuConfiguration {
            wgpu_setup: eframe::egui_wgpu::WgpuSetup::CreateNew(setup),
            ..Default::default()
        },
        ..Default::default()
    };
    eframe::run_native("Swirrel", options, Box::new(move |cc| Ok(Box::new(App::new(cc, file)?))))
        .map_err(|e| anyhow!("could not open the window: {e}"))
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
struct Settings {
    blender: Option<PathBuf>,
    export_to: PathBuf,
    velocity: bool,
    /// What the export window makes, and the size of its pictures.
    format: Format,
    size: [u32; 2],
    looping: bool,
    show_graph: bool,
    /// When objects from Blender were last picked up.
    inbox: SystemTime,
}

impl Default for Settings {
    fn default() -> Self {
        let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from);
        Self {
            blender: None,
            export_to: home.unwrap_or_default().join("Swirrel Exports"),
            velocity: true,
            format: Format::Blender,
            size: [1920, 1080],
            looping: true,
            show_graph: true,
            inbox: SystemTime::now(),
        }
    }
}

/// Something that would lose unsaved work, held until the person decides.
#[derive(Clone)]
enum Leaving {
    Quit,
    Open(Option<PathBuf>),
    Preset(&'static str),
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum Format {
    Blender,
    Video,
    Pictures,
}

enum Job {
    Bake(Box<Bake>),
    Film(Box<Film>),
}

impl Job {
    fn step(&mut self, gpu: &Gpu) -> Result<bool> {
        match self {
            Self::Bake(b) => b.step(gpu),
            Self::Film(f) => f.step(gpu),
        }
    }

    /// Frames finished, frames wanted, bytes written.
    fn progress(&self) -> (u32, u32, u64) {
        match self {
            Self::Bake(b) => (b.done, b.total, b.bytes),
            Self::Film(f) => (f.done, f.total, f.bytes),
        }
    }

    /// Ends after the frames already made, which are kept.
    fn stop(&mut self) {
        match self {
            Self::Bake(b) => b.total = b.done.max(1),
            Self::Film(f) => f.total = f.done.max(1),
        }
    }
}

enum Export {
    Closed,
    Setup { name: String, error: Option<String> },
    Running { job: Job, open_after: bool, started: Instant },
    /// `file` is the manifest of a bake, a video, or a folder of pictures.
    Done { file: PathBuf, bake: bool, summary: String, error: Option<String> },
}

struct App {
    gpu: Gpu,
    settings: Settings,
    project: Project,
    path: Option<PathBuf>,
    /// The project as last saved, to know when there is something to lose.
    saved: Project,
    /// The graph after the last finished edit, and what came before and after it.
    settled: Graph,
    /// The timeline the box was last fitted for. None fits it again.
    fitted: Option<(u32, f32)>,
    /// The Scale last suggested, to tell it from one set by hand.
    auto_scale: f32,
    undo: Vec<Graph>,
    redo: Vec<Graph>,

    meshes: MeshCache,
    runner: Option<Runner>,
    renderer: Renderer,
    texture: egui::TextureId,
    scene: Option<Scene>,
    issues: Vec<Issue>,
    problem: Option<String>,
    playing: bool,
    /// The frame asked for, and the one on screen. They differ while the simulation catches up.
    playhead: u32,
    shown: u32,
    cache: Cache,
    /// Whether the run so far matches the current settings from its first frame.
    clean: bool,
    /// The graph and frame rate last simulated, to notice edits.
    given: (Graph, f32),
    restart: bool,
    clock: f32,
    speed: f32,
    drawn: Option<(Camera, Look, u32, [u32; 2])>,
    quality: Quality,

    view: GraphView,
    viewport: Rect,
    timeline: Timeline,
    transform: Option<Transform>,
    inbox: mpsc::Receiver<PathBuf>,
    export: Export,
    leaving: Option<Leaving>,
    quitting: bool,
    title: String,
    /// Adding the panel to Blender, while that runs.
    installing: Option<mpsc::Receiver<Result<()>>>,
    toast: Option<(String, Instant)>,
}

/// Lowers viewport resolution when the GPU falls behind, and restores it when there is room.
struct Quality {
    scale: f32,
    slow: u32,
    smooth: u32,
    patience: u32,
}

impl Quality {
    fn update(&mut self, dt: f32) {
        if dt > 0.030 {
            (self.slow, self.smooth) = (self.slow + 1, 0);
        } else {
            (self.slow, self.smooth) = (self.slow.saturating_sub(1), self.smooth + 1);
        }
        if self.slow > 8 && self.scale > 0.5 {
            self.scale = (self.scale - 0.15).max(0.5);
            self.slow = 0;
            // Each time sharpening proves too much, wait longer before trying again.
            self.patience = (self.patience * 2).min(3600);
        } else if self.smooth > self.patience && self.scale < 1.0 {
            self.scale = (self.scale + 0.15).min(1.0);
            self.smooth = 0;
        }
    }
}

const SAVE: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::S);
const SAVE_AS: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND.plus(Modifiers::SHIFT), Key::S);
const OPEN: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::O);
const EXPORT: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::E);
const GRAPH: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::G);
const UNDO: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::Z);
const REDO: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND.plus(Modifiers::SHIFT), Key::Z);

impl App {
    fn new(cc: &eframe::CreationContext, file: Option<PathBuf>) -> Result<Self> {
        theme::apply(&cc.egui_ctx);
        let state = cc.wgpu_render_state.as_ref().ok_or_else(|| anyhow!("no compatible GPU found"))?;
        let gpu = Gpu::new(state.device.clone(), state.queue.clone(), &state.adapter.get_info());
        let renderer = Renderer::new(&gpu, [64, 64]);
        let texture = state.renderer.write().register_native_texture(&gpu.device, &renderer.image_view, wgpu::FilterMode::Linear);
        let settings: Settings = cc.storage.and_then(|s| eframe::get_value(s, "settings")).unwrap_or_default();
        let project = crate::presets::load("Campfire").unwrap();
        if inbox::home().is_dir() {
            // Swirrel may have moved since. Blender can still find it without this, only slower.
            let _ = blender::introduce(&inbox::home());
        }
        let mut app = Self {
            gpu,
            inbox: inbox::watch(cc.egui_ctx.clone(), settings.inbox),
            settings,
            saved: project.clone(),
            settled: project.graph.clone(),
            fitted: None,
            auto_scale: 1.0,
            project,
            path: None,
            undo: vec![],
            redo: vec![],
            meshes: MeshCache::default(),
            runner: None,
            renderer,
            texture,
            scene: None,
            issues: vec![],
            problem: None,
            playing: true,
            playhead: 1,
            shown: 0,
            cache: Cache::default(),
            clean: true,
            given: Default::default(),
            restart: true,
            clock: 0.0,
            speed: 0.0,
            drawn: None,
            quality: Quality { scale: 1.0, slow: 0, smooth: 0, patience: 90 },
            view: GraphView::default(),
            viewport: Rect::NOTHING,
            timeline: Timeline::default(),
            transform: None,
            export: Export::Closed,
            leaving: None,
            quitting: false,
            title: String::new(),
            installing: None,
            toast: None,
        };
        if let Some(f) = file {
            app.open(&f);
        }
        Ok(app)
    }

    fn say(&mut self, text: impl Into<String>) {
        self.toast = Some((text.into(), Instant::now()));
    }

    // --- Projects ---

    fn name(&self) -> String {
        let stem = self.path.as_ref().and_then(|p| p.file_stem()).map(|s| s.to_string_lossy().into_owned());
        stem.unwrap_or_else(|| "Untitled".into())
    }

    /// Moving the camera is not worth asking about.
    fn dirty(&self) -> bool {
        let (a, b) = (&self.project, &self.saved);
        a.graph != b.graph || a.frames != b.frames || a.fps != b.fps
    }

    fn replace(&mut self, project: Project, path: Option<PathBuf>) {
        self.saved = project.clone();
        self.settled = project.graph.clone();
        self.fitted = None;
        self.project = project;
        self.path = path;
        self.undo.clear();
        self.redo.clear();
        self.view = GraphView::default();
        self.timeline = Timeline::default();
        self.transform = None;
        self.playhead = 1;
        self.restart = true;
        self.playing = true;
    }

    fn open(&mut self, path: &Path) {
        match Project::open(path) {
            Ok((p, notes)) => {
                self.replace(p, Some(path.into()));
                if !notes.is_empty() {
                    self.say(format!("Opened, but some parts were skipped: {}", notes.join("; ")));
                }
            }
            Err(e) => self.say(format!("{e:#}")),
        }
    }

    /// Returns whether it was saved.
    fn save(&mut self, ask: bool) -> bool {
        let path = match &self.path {
            Some(p) if !ask => Some(p.clone()),
            _ => rfd::FileDialog::new()
                .add_filter("Swirrel project", &["swirrel"])
                .set_file_name(format!("{}.swirrel", self.name()))
                .save_file()
                .map(|p| if p.extension().is_none() { p.with_extension("swirrel") } else { p }),
        };
        let Some(path) = path else { return false };
        match self.project.save(&path) {
            Ok(()) => {
                self.saved = self.project.clone();
                self.path = Some(path);
                self.say("Saved");
                true
            }
            Err(e) => {
                self.say(format!("{e:#}"));
                false
            }
        }
    }

    fn leave(&mut self, ctx: &egui::Context, to: Leaving) {
        if self.dirty() {
            self.leaving = Some(to);
        } else {
            self.go(ctx, to);
        }
    }

    fn go(&mut self, ctx: &egui::Context, to: Leaving) {
        match to {
            Leaving::Quit => {
                self.quitting = true;
                ctx.send_viewport_cmd(ViewportCommand::Close);
            }
            Leaving::Preset(n) => self.replace(crate::presets::load(n).unwrap(), None),
            Leaving::Open(Some(p)) => self.open(&p),
            Leaving::Open(None) => {
                if let Some(p) = rfd::FileDialog::new().add_filter("Swirrel project", &["swirrel"]).pick_file() {
                    self.open(&p);
                }
            }
        }
    }

    // --- Editing ---

    /// Records an undo step once an edit has finished, so one drag is one step.
    fn track_edits(&mut self, ctx: &egui::Context) {
        let busy = ctx.input(|i| i.pointer.any_down()) || ctx.text_edit_focused() || self.transform.is_some() || self.view.busy();
        if !busy {
            self.fit_domain();
        }
        if !busy && self.project.graph != self.settled {
            let before = std::mem::replace(&mut self.settled, self.project.graph.clone());
            self.undo.push(before);
            if self.undo.len() > 200 {
                self.undo.remove(0);
            }
            self.redo.clear();
        }
    }

    /// Keeps the box around the shapes while Fit to shapes is on. A model from outside switches it on when
    /// it is first connected, and sizing the box by hand switches it off.
    fn fit_domain(&mut self) {
        let span = (self.project.frames, self.project.fps);
        let edited = self.project.graph != self.settled;
        if !edited && self.fitted == Some(span) {
            return;
        }
        let opened = self.fitted.is_none() && !edited;
        self.fitted = Some(span);
        let Some(fit) = self.project.graph.fit(span.0, span.1, &mut self.meshes) else { return };
        let id = fit.solver;
        // A Scale set by hand is left alone.
        let own_scale = self.project.graph.value(id, "scale") == Value::Float(self.auto_scale);
        self.auto_scale = fit.scale;
        if opened {
            return;
        }
        let on = |g: &Graph| g.nodes.contains_key(&id) && g.value(id, "fit") == Value::Bool(true);
        let sized = |g: &Graph| ["base", "size"].map(|k| g.value(id, k));
        let (now, before) = (&self.project.graph, &self.settled);
        let known = if before.nodes.contains_key(&id) { before.models_of(id) } else { vec![] };
        let arrived = now.models_of(id).into_iter().any(|m| !known.contains(&m));
        if arrived {
            self.project.graph.set(id, "fit", Value::Bool(true));
        } else if on(now) && on(before) && sized(now) != sized(before) {
            self.project.graph.set(id, "fit", Value::Bool(false));
        }
        if !on(&self.project.graph) {
            return;
        }
        let fresh = arrived || !on(&self.settled);
        self.project.graph.apply(&fit);
        if fresh || own_scale {
            self.project.graph.set(id, "scale", Value::Float(fit.scale));
        }
        if fresh {
            self.project.camera.frame(fit.base.into(), fit.size.into());
        }
        if arrived {
            let mut text = "The domain now fits your object".to_string();
            if fit.scale != 1.0 {
                text += &format!(". Scale {} keeps the fluid lively at this size", fit.scale);
            }
            let Value::Float(cells) = self.project.graph.value(id, "resolution") else { return };
            if cells * fit.widest / fit.size.into_iter().fold(0.0, f32::max) < 16.0 {
                text += ". Raise Resolution for more detail, as it travels far";
            }
            self.say(text);
        }
    }

    fn step_history(&mut self, back: bool) {
        let (from, to) = if back { (&mut self.undo, &mut self.redo) } else { (&mut self.redo, &mut self.undo) };
        if let Some(g) = from.pop() {
            to.push(std::mem::replace(&mut self.settled, g.clone()));
            self.project.graph = g;
        }
    }

    fn shortcuts(&mut self, ctx: &egui::Context) {
        let hit = |s: &KeyboardShortcut| ctx.input_mut(|i| i.consume_shortcut(s));
        // Longer shortcuts first, since the short ones would match them too.
        if hit(&SAVE_AS) {
            self.save(true);
        } else if hit(&SAVE) {
            self.save(false);
        }
        if hit(&REDO) {
            self.step_history(false);
        } else if hit(&UNDO) {
            self.step_history(true);
        }
        if hit(&OPEN) {
            self.leave(ctx, Leaving::Open(None));
        }
        if hit(&EXPORT) {
            self.open_export();
        }
        if ctx.egui_wants_keyboard_input() || self.transform.is_some() || self.view.busy() {
            return;
        }
        // Keys act on whatever is under the pointer, as in Blender.
        let pointer = ctx.input(|i| i.pointer.latest_pos()).unwrap_or_default();
        let over_view = self.viewport.contains(pointer);
        let over_graph = self.settings.show_graph && self.view.area.contains(pointer);
        let key = |m, k| ctx.input_mut(|i| i.consume_key(m, k));
        let (none, shift) = (Modifiers::NONE, Modifiers::SHIFT);
        if key(shift, Key::A) {
            self.settings.show_graph = true;
            self.view.open_menu(ctx);
        }
        if key(none, Key::Space) {
            self.toggle_play();
        }
        for (forward, k) in [(false, Key::ArrowLeft), (true, Key::ArrowRight)] {
            if key(shift, k) {
                self.seek(if forward { self.project.frames } else { 1 });
            } else if key(none, k) {
                self.step(forward);
            }
        }
        for (forward, k) in [(false, Key::ArrowDown), (true, Key::ArrowUp)] {
            if key(none, k) && let Some(f) = timeline::neighbour(&self.project.graph, &self.view.selected, self.playhead, forward) {
                self.seek(f);
            }
        }
        if key(none, Key::F12) {
            self.save_picture();
        }
        if key(Modifiers::COMMAND, Key::G) {
            self.settings.show_graph = !self.settings.show_graph;
        }
        if key(none, Key::F) || key(none, Key::Home) {
            self.frame_camera();
            self.view.fit();
        }
        if key(none, Key::X) || key(none, Key::Delete) || key(none, Key::Backspace) {
            if self.timeline.picked.is_empty() {
                self.view.remove_selected(&mut self.project.graph);
            } else {
                self.timeline.remove(&mut self.project.graph);
            }
        }
        if key(shift, Key::D) || key(Modifiers::COMMAND, Key::D) {
            self.view.duplicate(&mut self.project.graph);
            if over_graph {
                self.view.grab(&self.project.graph);
            }
        }
        if key(Modifiers::COMMAND, Key::A) || (over_graph && key(none, Key::A)) {
            self.view.select_all(&self.project.graph);
        }
        if over_graph && key(none, Key::G) {
            self.view.grab(&self.project.graph);
        }
        if !over_view {
            return;
        }
        let quarter = std::f32::consts::FRAC_PI_2;
        for (k, yaw, pitch) in [(Key::Num1, -quarter, 0.0), (Key::Num3, 0.0, 0.0), (Key::Num7, -quarter, 1.5)] {
            if key(none, k) {
                (self.project.camera.yaw, self.project.camera.pitch) = (yaw, pitch);
            }
        }
        let at = self.now();
        let Some(id) = self.view.focus().filter(|id| self.project.graph.nodes.contains_key(id)) else { return };
        for (k, mode) in [(Key::G, Mode::Move), (Key::R, Mode::Turn), (Key::S, Mode::Size)] {
            if key(none, k) && let Some(origin) = viewport::anchor(&self.project.graph, id, at, &mut self.meshes) {
                self.transform = Transform::begin(mode, &self.project.graph, id, origin, pointer);
            }
        }
        let remove = key(Modifiers::ALT, Key::I);
        if remove || key(none, Key::I) {
            // Where it is, how it is turned and how big it is, as Blender keys an object.
            let kind = self.project.graph.nodes[&id].kind;
            let own = ["pos", "rot", "scale", "radius", "stretch", "size", "height", "thickness"];
            let channels: Vec<String> =
                kind.spec().params.iter().filter(|p| own.contains(&p.key) && kind.animates(p)).flat_map(|p| p.channels()).collect();
            if remove {
                self.project.graph.remove_key(id, &channels, at, false);
            } else if !channels.is_empty() {
                self.project.graph.insert_key(id, &channels, at);
                self.say(format!("Keyed {} on frame {}", kind.spec().title, self.playhead));
            }
        }
    }

    /// The moment the playhead is on, which is where edits and keys go.
    fn now(&self) -> Moment {
        Moment::frame(self.playhead, self.project.fps)
    }

    /// Stops and goes to a frame.
    fn seek(&mut self, frame: u32) {
        self.playing = false;
        self.playhead = frame.clamp(1, self.project.frames);
    }

    /// Whether the picture is changing by itself: playing, or simulating towards the playhead.
    fn moving(&self) -> bool {
        self.playing || (self.shown != self.playhead && self.runner.is_some() && self.problem.is_none())
    }

    fn toggle_play(&mut self) {
        if self.moving() {
            // Stop at what is on screen, even when it was still on its way somewhere.
            self.playing = false;
            if self.shown > 0 {
                self.playhead = self.shown;
            }
        } else {
            self.playing = true;
            if self.playhead >= self.project.frames && !self.settings.looping {
                self.playhead = 1;
            }
        }
    }

    fn step(&mut self, forward: bool) {
        self.seek(if forward { self.playhead + 1 } else { self.playhead.saturating_sub(1) });
    }

    fn frame_camera(&mut self) {
        if let Some(s) = &self.scene {
            self.project.camera.frame(s.domain.base, s.domain.size);
        }
    }

    fn dropped_files(&mut self, ctx: &egui::Context) {
        let files: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect());
        for f in files {
            match f.extension().and_then(|e| e.to_str()).map(str::to_lowercase).as_deref() {
                Some("swirrel") => self.leave(ctx, Leaving::Open(Some(f))),
                Some("obj") => self.add_model(NodeType::Mesh, &f),
                Some("swirmesh") => self.receive(&f),
                _ => self.say("Swirrel opens .swirrel projects, .obj meshes and objects sent from Blender"),
            }
        }
    }

    fn add_model(&mut self, kind: NodeType, file: &Path) {
        let low = self.project.graph.nodes.values().map(|n| n.pos[1]).fold(0.0, f32::max);
        let id = self.project.graph.add(kind, [0.0, low + 90.0]);
        self.project.graph.set(id, "file", Value::Text(file.display().to_string()));
        self.view.selected = [id].into();
        self.view.fit();
    }

    /// Takes in an object from Blender: updates it where it is used, or adds it.
    fn receive(&mut self, file: &Path) {
        let path = file.display().to_string();
        let name = file.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        self.reload(&path);
        let clip = match self.meshes.clip(&path) {
            Ok(c) => c,
            Err(e) => return self.say(format!("{name} could not be read: {e}")),
        };
        let used = |n: &crate::graph::Node| n.values.get("file") == Some(&Value::Text(path.clone()));
        if self.project.graph.nodes.values().any(used) {
            return self.say(format!("{name} updated from Blender"));
        }
        self.add_model(NodeType::BlenderObject, file);
        self.show_models();
        let mut text = format!("{name} arrived from Blender. Connect it to a source or a collider");
        if clip.frames() > 1 && (clip.frames(), clip.fps) != (self.project.frames, self.project.fps) {
            (self.project.frames, self.project.fps) = (clip.frames(), clip.fps);
            text += &format!(". The timeline now matches Blender: {} frames at {} fps", clip.frames(), clip.fps);
        }
        self.say(text);
    }

    /// Steps back until objects from Blender are in view with the domain. The default cube would
    /// otherwise surround the camera. Floors run out of view anyway.
    fn show_models(&mut self) {
        let Some(solver) = self.project.graph.solver() else { return };
        let of = |key| if let Value::Vec3(v) = self.project.graph.value(solver, key) { v.into() } else { glam::Vec3::ONE };
        let (base, size): (glam::Vec3, glam::Vec3) = (of("base"), of("size"));
        let (low, high) = (base - size * glam::vec3(0.5, 0.5, 0.0), base + size * glam::vec3(0.5, 0.5, 1.0));
        let (mut lo, mut hi) = (low, high);
        for n in self.project.graph.nodes.values().filter(|n| n.kind == NodeType::BlenderObject) {
            let Some(Value::Text(path)) = n.values.get("file") else { continue };
            let Ok(clip) = self.meshes.clip(path) else { continue };
            let (a, b) = clip.bounds();
            if (b - a).min_element() >= (b - a).max_element() * 0.1 {
                (lo, hi) = (lo.min(a), hi.max(b));
            }
        }
        if (lo, hi) != (low, high) {
            let middle = (lo + hi) * 0.5;
            self.project.camera.frame(middle.with_z(lo.z), hi - lo);
        }
    }

    fn reload(&mut self, path: &str) {
        self.meshes.forget(path);
        // The graph has not changed, but what it stands for has.
        self.fitted = Some((0, 0.0));
        self.given = Default::default();
    }

    // --- Simulation ---

    /// Moves time on, then brings the frame it asks for on screen: from the cache if it is there,
    /// otherwise by simulating up to it.
    fn simulate(&mut self, ctx: &egui::Context) {
        let baking = matches!(self.export, Export::Running { .. });
        let (fps, last) = (self.project.fps, self.project.frames);
        self.playhead = self.playhead.clamp(1, last);

        let head = self.runner.as_ref().map_or(0, |r| r.frame);
        let mut edited = false;
        if self.given.0 != self.project.graph || self.given.1 != fps {
            let first = if self.given.1 != fps { Some(1) } else { self.given.0.first_change(&self.project.graph, fps, head.max(self.cache.reach())) };
            // A change further on than anything simulated so far still has to be noticed below.
            edited = first.is_some() || self.given.0.physics() != self.project.graph.physics();
            self.given = (self.project.graph.clone(), fps);
            if let Some(first) = first {
                self.cache.clear_from(first, self.shown);
                self.clean &= head < first;
                // Playing a kept run, or sitting on the first frame, the edit shows from the start.
                // Otherwise it joins the simulation as it runs.
                if (self.playing && self.shown != head) || self.shown <= 1 {
                    self.playhead = if self.playing { 1 } else { self.playhead };
                    self.restart = true;
                }
            }
        }

        if self.playing && !baking {
            let dt = ctx.input(|i| i.unstable_dt).min(0.1);
            self.clock += dt;
            self.quality.update(dt);
            if self.shown == self.playhead && !self.restart && self.clock >= 1.0 / fps {
                self.clock = (self.clock - 1.0 / fps).min(1.0 / fps);
                let took = ctx.input(|i| i.unstable_dt).max(1e-3);
                self.speed += ((1.0 / took).min(fps) - self.speed) * 0.05;
                if self.playhead < last {
                    self.playhead += 1;
                } else if self.settings.looping {
                    self.playhead = 1;
                    self.restart = self.cache.reach() < last;
                } else {
                    self.playing = false;
                }
            }
        }

        let scene = match self.project.graph.evaluate(Moment::frame(self.playhead, fps).time, fps, &mut self.meshes) {
            Ok((s, issues)) => {
                self.issues = issues;
                s
            }
            Err(issue) => {
                self.problem = Some(issue.text.clone());
                self.issues = vec![issue];
                self.scene = None;
                return;
            }
        };

        let dragging = ctx.input(|i| i.pointer.any_down()) || ctx.text_edit_focused() || self.transform.is_some();
        let stale = self.runner.as_ref().is_none_or(|r| r.needs_rebuild(&scene));
        if stale && dragging && self.runner.is_some() {
            // Wait for the drag or typing to end before rebuilding the grid. The old one stays on screen.
            return;
        }
        // A grid that failed to build is not retried until something changes.
        if stale && !edited && !self.restart && self.problem.is_some() {
            return;
        }
        // Stepping or scrubbing always shows what an export would, so a run edited midway starts over.
        let astray = head > self.playhead || (!self.playing && !self.clean);
        let behind = astray && !self.cache.has(self.playhead) && self.shown != self.playhead;
        if stale || self.restart || behind {
            if stale {
                self.playhead = 1;
                self.cache.clear_from(0, 0);
            }
            let first = self.project.graph.evaluate(0.0, fps, &mut self.meshes).map_or(scene.clone(), |s| s.0);
            let built = match &mut self.runner {
                Some(r) => r.reset(&self.gpu, &first),
                None => Runner::new(&self.gpu, &first).map(|r| self.runner = Some(r)),
            };
            self.restart = false;
            self.clean = true;
            self.clock = 0.0;
            self.shown = 0;
            self.problem = built.err().map(|e| format!("{e:#}"));
        }
        let Some(r) = self.runner.as_mut().filter(|r| !r.needs_rebuild(&scene)) else {
            self.scene = Some(scene);
            return;
        };
        if self.problem.is_some() && !stale && edited {
            self.problem = None;
        }

        let changed = self.scene.as_ref() != Some(&scene);
        if self.shown == self.playhead || baking {
            if changed || edited {
                r.refresh(&self.gpu, &scene);
                self.drawn = None;
            }
            self.scene = Some(scene);
        } else if (r.frame == self.playhead && self.clean) || (self.cache.has(self.playhead) && !(self.playing && r.frame + 1 == self.playhead)) {
            self.shown = self.playhead;
            r.refresh(&self.gpu, &scene);
            self.scene = Some(scene);
        } else {
            let next = match r.frame + 1 == self.playhead {
                true => scene,
                false => self.project.graph.evaluate(Moment::frame(r.frame + 1, fps).time, fps, &mut self.meshes).map_or(scene, |s| s.0),
            };
            if let Err(e) = r.advance(&self.gpu, &next, false) {
                self.problem = Some(format!("{e:#}"));
                self.playing = false;
            }
            self.shown = r.frame;
            if self.clean {
                self.cache.store(&self.gpu, r.frame, &r.sim);
            }
            self.scene = Some(next);
            self.drawn = None;
        }
        if self.playing || self.shown != self.playhead {
            ctx.request_repaint();
        }
    }

    fn draw(&mut self, frame: &eframe::Frame, points: egui::Vec2, pixels_per_point: f32) {
        let (Some(r), Some(scene)) = (&self.runner, &self.scene) else { return };
        let scale = if self.moving() { self.quality.scale } else { 1.0 };
        let size = [points.x, points.y].map(|p| (p * pixels_per_point * scale).round().max(8.0) as u32);
        let state = (self.project.camera, scene.look, self.shown, size);
        if self.drawn == Some(state) {
            return;
        }
        if self.renderer.resize(&self.gpu, size)
            && let Some(rs) = frame.wgpu_render_state()
        {
            rs.renderer.write().update_egui_texture_from_wgpu_texture(
                &self.gpu.device,
                &self.renderer.image_view,
                wgpu::FilterMode::Linear,
                self.texture,
            );
        }
        let kept = if self.shown == r.frame { None } else { self.cache.open(&self.gpu, self.shown) };
        self.renderer.draw_frame(&self.gpu, &r.shared, &r.sim, kept, &self.project.camera, &scene.look);
        self.drawn = Some(state);
    }

    // --- Panels ---

    fn top_bar(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        ui.horizontal_centered(|ui| {
            ui.menu_button("File", |ui| {
                ui.set_min_width(190.0);
                let item = |ui: &mut Ui, text: &str, keys: &KeyboardShortcut| {
                    let hit = ui.add(Button::new(text).shortcut_text(ui.ctx().format_shortcut(keys))).clicked();
                    if hit {
                        ui.close();
                    }
                    hit
                };
                if item(ui, "Open…", &OPEN) {
                    self.leave(&ctx, Leaving::Open(None));
                }
                ui.separator();
                if item(ui, "Save", &SAVE) {
                    self.save(false);
                }
                if item(ui, "Save as…", &SAVE_AS) {
                    self.save(true);
                }
                ui.separator();
                if item(ui, "Export…", &EXPORT) {
                    self.open_export();
                }
                if ui.add(Button::new("Save picture of this frame").shortcut_text("F12")).clicked() {
                    self.save_picture();
                }
                ui.separator();
                if ui.add_enabled(self.installing.is_none(), Button::new("Add Swirrel to Blender")).on_hover_text("Adds a Swirrel tab to Blender's sidebar, for sending objects here").clicked() {
                    self.install_addon(&ctx);
                }
            });
            ui.menu_button("Presets", |ui| {
                ui.set_min_width(150.0);
                for p in crate::presets::all() {
                    if ui.button(p.name).on_hover_text(p.about).clicked() {
                        self.leave(&ctx, Leaving::Preset(p.name));
                        ui.close();
                    }
                }
            });
            ui.menu_button("Edit", |ui| {
                ui.set_min_width(170.0);
                let keys = |k: &KeyboardShortcut| ui.ctx().format_shortcut(k);
                let (undo, redo) = (keys(&UNDO), keys(&REDO));
                if ui.add_enabled(!self.undo.is_empty(), Button::new("Undo").shortcut_text(undo)).clicked() {
                    self.step_history(true);
                }
                if ui.add_enabled(!self.redo.is_empty(), Button::new("Redo").shortcut_text(redo)).clicked() {
                    self.step_history(false);
                }
                ui.separator();
                if ui.add(Button::new("Add node").shortcut_text("Shift+A")).clicked() {
                    self.settings.show_graph = true;
                    self.view.open_menu(&ctx);
                    ui.close();
                }
                if ui.add(Button::new("Frame everything").shortcut_text("F")).clicked() {
                    self.frame_camera();
                    self.view.fit();
                }
                let label = if self.settings.show_graph { "Hide node graph" } else { "Show node graph" };
                if ui.add(Button::new(label).shortcut_text(ui.ctx().format_shortcut(&GRAPH))).clicked() {
                    self.settings.show_graph = !self.settings.show_graph;
                }
            });
            let title = format!("{}{}", self.name(), if self.dirty() { " •" } else { "" });
            ui.painter().text(ui.max_rect().center(), Align2::CENTER_CENTER, title, theme::medium(12.5), theme::MUTED);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("Export").on_hover_text("To Blender, a video or pictures").clicked() {
                    self.open_export();
                }
            });
        });
    }

    fn transport(&mut self, ui: &mut Ui) {
        ui.horizontal_centered(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            let button = |ui: &mut Ui, icon: Icon, tip: &str| {
                let (r, hit) = ui.allocate_exact_size(vec2(24.0, 24.0), Sense::click());
                icon.paint(ui.painter(), r.center(), icon_color(&hit));
                hit.on_hover_text(tip).clicked()
            };
            if button(ui, Icon::First, "First frame (Shift+Left)") {
                self.seek(1);
            }
            if button(ui, Icon::Back, "Back one frame (Left)") {
                self.step(false);
            }
            if button(ui, if self.moving() { Icon::Pause } else { Icon::Play }, "Play or pause (Space)") {
                self.toggle_play();
            }
            if button(ui, Icon::Forward, "Forward one frame (Right)") {
                self.step(true);
            }
            if button(ui, Icon::Last, "Last frame (Shift+Right)") {
                self.seek(self.project.frames);
            }
            ui.add_space(6.0);
            ui.spacing_mut().item_spacing.x = 8.0;
            let mut frame = self.playhead;
            if ui.add(DragValue::new(&mut frame).range(1..=self.project.frames).speed(0.3)).on_hover_text("Current frame").changed() {
                self.seek(frame);
            }
            ui.label(RichText::new("/").color(theme::MUTED));
            ui.add(DragValue::new(&mut self.project.frames).range(1..=100_000).speed(1.0)).on_hover_text("Length in frames");
            ui.add_space(4.0);
            ui.add(DragValue::new(&mut self.project.fps).range(1.0..=240.0).speed(0.2).max_decimals(3).suffix(" fps"))
                .on_hover_text("Frames per second, also used by the export");
            ui.toggle_value(&mut self.settings.looping, "Loop").on_hover_text("Start again at the end");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if let Some(r) = &self.runner {
                    let d = r.sim.dims();
                    let mut full = false;
                    let mut text = format!("{} × {} × {}", d[0], d[1], d[2]);
                    if let Simulation::Liquid(l) = &r.sim {
                        text += &format!("   {:.0}k particles", r.stats.count as f32 / 1000.0);
                        full = r.stats.count >= l.capacity;
                    }
                    if self.shown != self.playhead {
                        text += &format!("   Simulating frame {}", self.shown);
                    } else if let Some(k) = self.cache.kept(self.shown).filter(|k| !self.playing && *k != self.shown && r.frame != self.shown) {
                        text += &format!("   Showing frame {k}, the nearest one kept");
                    } else if self.playing {
                        text += &format!("   {:.0} fps", self.speed);
                    }
                    ui.label(RichText::new(text).small().color(theme::MUTED)).on_hover_text(&self.gpu.name);
                    if full {
                        ui.label(RichText::new("Particle limit reached").small().color(theme::WARN))
                            .on_hover_text("No more liquid can appear. Raise Particle limit on the Liquid node, or lower Resolution");
                    }
                }
            });
        });
    }

    fn viewport(&mut self, ui: &mut Ui, frame: &eframe::Frame) {
        let rect = ui.available_rect_before_wrap();
        self.draw(frame, rect.size(), ui.ctx().pixels_per_point());
        ui.painter().rect_filled(rect, 0.0, theme::BACK);
        if self.runner.is_some() && self.scene.is_some() {
            let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
            ui.painter().image(self.texture, rect, uv, Color32::WHITE);
        }
        self.viewport = rect;
        let at = self.now();
        let stage = viewport::Stage {
            focus: self.view.focus().filter(|id| self.project.graph.nodes.contains_key(id)),
            domain: self.scene.as_ref().map(|s| &s.domain),
            at,
            meshes: &mut self.meshes,
            transform: &mut self.transform,
        };
        let moved = viewport::show(ui, rect, &mut self.project.camera, &mut self.project.graph, stage);
        // Moving something keyed while it plays would leave a key on every frame.
        if moved && self.view.focus().is_some_and(|id| self.project.graph.nodes.get(&id).is_some_and(|n| !n.keys.is_empty())) {
            self.seek(self.playhead);
        }
        viewport::compass(&ui.painter_at(rect), rect, &self.project.camera);
        if let Some(p) = &self.problem {
            note(ui, rect.center(), Align2::CENTER_CENTER, p, theme::TEXT);
        }
        if let Some((text, since)) = &self.toast {
            if since.elapsed().as_secs_f32() < 5.0 {
                note(ui, rect.center_top() + vec2(0.0, 10.0), Align2::CENTER_TOP, text, theme::TEXT);
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(500));
            } else {
                self.toast = None;
            }
        }
    }

    // --- Export ---

    fn open_export(&mut self) {
        if matches!(self.export, Export::Closed | Export::Done { .. }) {
            self.export = Export::Setup { name: self.name(), error: None };
        }
    }

    fn start_export(&mut self, name: &str, open_after: bool) {
        let (gpu, p, to) = (&self.gpu, &self.project, &self.settings.export_to);
        let job = match self.settings.format {
            Format::Blender => Bake::start(gpu, p, to, name, self.settings.velocity).map(|b| Job::Bake(Box::new(b))),
            f => Film::start(gpu, p, to, name, self.settings.size, f == Format::Video).map(|f| Job::Film(Box::new(f))),
        };
        self.export = match job {
            Ok(job) => Export::Running { job, open_after, started: Instant::now() },
            Err(e) => Export::Setup { name: name.into(), error: Some(format!("{e:#}")) },
        };
    }

    /// Saves the frame on screen as a picture.
    fn save_picture(&mut self) {
        let (Some(r), Some(scene)) = (&self.runner, &self.scene) else { return };
        let to = &self.settings.export_to;
        let path = crate::export::fresh_dir(to, &format!("{}_{:04}.png", crate::export::safe_name(&self.name()), self.shown));
        let kept = if self.shown == r.frame { None } else { self.cache.open(&self.gpu, self.shown) };
        let made = std::fs::create_dir_all(to).map_err(Into::into).and_then(|()| {
            film::picture(&self.gpu, &path, self.settings.size, |view| {
                view.draw_frame(&self.gpu, &r.shared, &r.sim, kept, &self.project.camera, &scene.look);
            })
        });
        self.say(match made {
            Ok(()) => format!("Saved {} in {}", path.file_name().unwrap_or_default().to_string_lossy(), to.file_name().unwrap_or_default().to_string_lossy()),
            Err(e) => format!("{e:#}"),
        });
    }

    /// Puts the Swirrel panel into Blender, on another thread since Blender takes a while to start.
    fn install_addon(&mut self, ctx: &egui::Context) {
        let found = self.blender().or_else(|| {
            let p = rfd::FileDialog::new().set_title("Find Blender").pick_file()?;
            self.settings.blender = Some(blender::resolve(&p));
            self.settings.blender.clone()
        });
        let Some(program) = found else { return };
        let (send, done) = mpsc::channel();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let done = blender::install(&program).and_then(|()| blender::introduce(&inbox::home()));
            let _ = send.send(done);
            ctx.request_repaint();
        });
        self.installing = Some(done);
        self.say("Adding Swirrel to Blender…");
    }

    fn blender(&self) -> Option<PathBuf> {
        self.settings.blender.clone().filter(|p| p.is_file()).or_else(blender::find)
    }

    /// Opens a finished export, returning what went wrong if it could not.
    fn send_to_blender(&self, manifest: &Path) -> Option<String> {
        match self.blender() {
            Some(b) => blender::open(&b, manifest).err().map(|e| format!("{e:#}")),
            None => Some("Blender was not found. Use \"Find Blender…\" to point to it".into()),
        }
    }

    fn export_window(&mut self, ctx: &egui::Context) {
        if let Export::Running { job, open_after, started } = &mut self.export {
            ctx.request_repaint();
            let end = match job.step(&self.gpu) {
                Ok(false) => None,
                Ok(true) => Some(None),
                Err(e) => Some(Some(format!("{e:#}"))),
            };
            if let Some(mut error) = end {
                let (done, total, bytes) = job.progress();
                let summary = format!("{done} of {total} frames, {:.1} MB, {:.0} s", bytes as f64 / 1e6, started.elapsed().as_secs_f32());
                let (file, bake) = match job {
                    Job::Bake(b) => (b.manifest(), true),
                    Job::Film(f) => (f.path.clone(), false),
                };
                if bake && error.is_none() {
                    error = blender::announce(&file, &inbox::home()).err().map(|e| format!("{e:#}"));
                    if *open_after && error.is_none() {
                        error = self.send_to_blender(&file);
                    }
                }
                self.export = Export::Done { file, bake, summary, error };
            }
        }
        if matches!(self.export, Export::Closed) {
            return;
        }
        let mut close = false;
        let mut start = None;
        let mut find = false;
        let has_blender = self.blender().is_some();
        let response = egui::Modal::new(egui::Id::unique("export")).frame(dialog(ctx)).show(ctx, |ui| {
            ui.set_width(380.0);
            ui.heading("Export");
            ui.add_space(6.0);
            match &mut self.export {
                Export::Closed => {}
                Export::Setup { name, error } => {
                    ui.horizontal(|ui| {
                        for (f, text) in [(Format::Blender, "Blender"), (Format::Video, "Video"), (Format::Pictures, "Pictures")] {
                            ui.selectable_value(&mut self.settings.format, f, text);
                        }
                    });
                    ui.add_space(6.0);
                    let format = self.settings.format;
                    egui::Grid::new("export fields").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
                        ui.label(RichText::new("Name").color(theme::MUTED));
                        ui.add(egui::TextEdit::singleline(name).desired_width(f32::INFINITY));
                        ui.end_row();
                        ui.label(RichText::new("Folder").color(theme::MUTED));
                        let folder = self.settings.export_to.display().to_string();
                        if ui.add(Button::new(&folder).truncate()).on_hover_text(&folder).clicked()
                            && let Some(d) = rfd::FileDialog::new().pick_folder()
                        {
                            self.settings.export_to = d;
                        }
                        ui.end_row();
                        ui.label(RichText::new("Frames").color(theme::MUTED));
                        ui.horizontal(|ui| {
                            ui.add(DragValue::new(&mut self.project.frames).range(1..=100_000));
                            ui.label(RichText::new(format!("{:.1} s at {} fps", self.project.frames as f32 / self.project.fps, self.project.fps)).color(theme::MUTED));
                        });
                        ui.end_row();
                        if format == Format::Blender {
                            ui.label(RichText::new("Motion blur").color(theme::MUTED));
                            ui.checkbox(&mut self.settings.velocity, "Include velocity").on_hover_text("Makes files larger");
                        } else {
                            ui.label(RichText::new("Size").color(theme::MUTED));
                            ui.horizontal(|ui| {
                                let largest = if format == Format::Video { 3840 } else { film::LARGEST };
                                let [w, h] = &mut self.settings.size;
                                ui.add(DragValue::new(w).range(16..=largest).speed(4.0));
                                ui.label(RichText::new("×").color(theme::MUTED));
                                ui.add(DragValue::new(h).range(16..=largest).speed(4.0).suffix(" px"));
                                ui.label(RichText::new("from this view").color(theme::MUTED));
                            });
                        }
                        ui.end_row();
                    });
                    if let Some(e) = error {
                        ui.label(RichText::new(e.as_str()).color(theme::WARN));
                    }
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        let main = |text| Button::new(RichText::new(text).color(Color32::BLACK)).fill(theme::ACCENT);
                        if format != Format::Blender {
                            if ui.add(main("Render")).clicked() {
                                start = Some((name.clone(), false));
                            }
                        } else {
                            if ui.add_enabled(has_blender, main("Export and open")).on_disabled_hover_text("Blender was not found").clicked() {
                                start = Some((name.clone(), true));
                            }
                            if ui.button("Export only").clicked() {
                                start = Some((name.clone(), false));
                            }
                            if !has_blender {
                                find = ui.button("Find Blender…").clicked();
                            }
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| close = ui.button("Cancel").clicked());
                    });
                }
                Export::Running { job, started, .. } => {
                    let (frame, total, _) = job.progress();
                    let done = frame as f32 / total as f32;
                    ui.add(egui::ProgressBar::new(done).fill(theme::ACCENT).desired_height(6.0));
                    let left = started.elapsed().as_secs_f32() / done.max(1e-3) * (1.0 - done);
                    ui.horizontal(|ui| {
                        let text = format!("Frame {frame} of {total}   about {left:.0} s left");
                        ui.label(RichText::new(text).color(theme::MUTED));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui.button("Stop").on_hover_text("Keeps the frames already exported").clicked() {
                                job.stop();
                            }
                        });
                    });
                }
                Export::Done { file, bake, summary, error } => {
                    ui.label(summary.as_str());
                    if let Some(e) = error {
                        ui.label(RichText::new(e.as_str()).color(theme::WARN));
                    }
                    ui.add_space(10.0);
                    let (file, bake) = (file.clone(), *bake);
                    ui.horizontal(|ui| {
                        if !bake {
                            if ui.button("Open").clicked() {
                                show(&file);
                            }
                        } else if has_blender {
                            if ui.button("Open in Blender").clicked() {
                                let failed = self.send_to_blender(&file);
                                if let Export::Done { error, .. } = &mut self.export {
                                    *error = failed;
                                }
                            }
                        } else {
                            find = ui.button("Find Blender…").clicked();
                        }
                        if ui.button("Show files").clicked() {
                            show(file.parent().unwrap());
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| close = ui.button("Done").clicked());
                    });
                }
            }
        });
        if find && let Some(p) = rfd::FileDialog::new().set_title("Find Blender").pick_file() {
            self.settings.blender = Some(blender::resolve(&p));
        }
        if let Some((name, open)) = start {
            self.start_export(&name, open);
        } else if close || (response.should_close() && !matches!(self.export, Export::Running { .. })) {
            self.export = Export::Closed;
        }
    }

    fn unsaved_window(&mut self, ctx: &egui::Context) {
        let Some(to) = self.leaving.clone() else { return };
        let mut choice = None;
        let r = egui::Modal::new(egui::Id::unique("unsaved")).frame(dialog(ctx)).show(ctx, |ui| {
            ui.set_width(300.0);
            ui.heading("Save your changes?");
            ui.label(RichText::new("They will be lost otherwise.").color(theme::MUTED));
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                if ui.add(Button::new(RichText::new("Save").color(Color32::BLACK)).fill(theme::ACCENT)).clicked() {
                    choice = Some(true);
                }
                if ui.button("Don't save").clicked() {
                    choice = Some(false);
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button("Cancel").clicked() {
                        self.leaving = None;
                    }
                });
            });
        });
        if r.should_close() {
            self.leaving = None;
        }
        if let Some(save) = choice {
            self.leaving = None;
            if !save || self.save(false) {
                self.go(ctx, to);
            }
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        if ctx.input(|i| i.viewport().close_requested()) && !self.quitting && self.dirty() {
            ctx.send_viewport_cmd(ViewportCommand::CancelClose);
            self.leaving = Some(Leaving::Quit);
        }
        if self.leaving.is_none() && matches!(self.export, Export::Closed) {
            self.shortcuts(&ctx);
            self.dropped_files(&ctx);
            if let Some(result) = self.installing.as_ref().and_then(|i| i.try_recv().ok()) {
                self.installing = None;
                self.say(match result {
                    Ok(()) => "Swirrel is now in Blender: press N in the 3D view and open the Swirrel tab. Restart Blender if it is open".into(),
                    Err(e) => format!("Swirrel could not be added to Blender: {e:#}"),
                });
            }
            while let Ok(f) = self.inbox.try_recv() {
                self.settings.inbox = SystemTime::now();
                self.receive(&f);
            }
        }
        self.simulate(&ctx);

        let bar = |m| Frame::new().fill(theme::PANEL).inner_margin(m);
        Panel::top("top").exact_size(36.0).frame(bar(Margin::symmetric(10, 0))).show(ui, |ui| self.top_bar(ui));
        if let Some(id) = self.view.focus().filter(|id| self.project.graph.nodes.contains_key(id)) {
            let at = self.now();
            let mut asked = inspector::Asked::default();
            Panel::right("inspector").default_size(284.0).size_range(260.0..=420.0).frame(bar(Margin::symmetric(10, 6))).show(ui, |ui| {
                asked = inspector::show(ui, &mut self.project.graph, id, &self.issues, at);
            });
            if let Some(path) = asked.reload {
                self.reload(&path);
            }
            if asked.hold {
                self.seek(self.playhead);
            }
        }
        if self.settings.show_graph {
            let half = ui.available_height() * 0.7;
            Panel::bottom("graph").default_size(250.0).size_range(120.0..=half.max(121.0)).resizable(true).frame(Frame::new()).show(ui, |ui| {
                self.view.show(ui, &mut self.project.graph, &self.issues);
            });
        }
        Panel::bottom("timeline").exact_size(46.0).frame(Frame::new()).show(ui, |ui| {
            let show = timeline::Show { frame: self.playhead, last: self.project.frames, ready: self.cache.reach(), selected: &self.view.selected };
            if let Some(f) = self.timeline.show(ui, &mut self.project.graph, show) {
                self.seek(f);
            }
        });
        Panel::bottom("transport").exact_size(34.0).frame(bar(Margin::symmetric(10, 0))).show(ui, |ui| self.transport(ui));
        egui::CentralPanel::no_frame().show(ui, |ui| self.viewport(ui, frame));

        self.export_window(&ctx);
        self.unsaved_window(&ctx);
        self.track_edits(&ctx);
        let title = format!("{} - Swirrel", self.name());
        if self.title != title {
            ctx.send_viewport_cmd(ViewportCommand::Title(title.clone()));
            self.title = title;
        }
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, "settings", &self.settings);
    }
}

/// Opens a file or folder in whatever the system uses for it.
fn show(path: &Path) {
    let tool = if cfg!(target_os = "macos") { "open" } else if cfg!(windows) { "explorer" } else { "xdg-open" };
    let _ = std::process::Command::new(tool).arg(path).spawn();
}

fn dialog(ctx: &egui::Context) -> Frame {
    Frame::popup(&ctx.global_style()).inner_margin(16.0)
}

fn note(ui: &Ui, at: egui::Pos2, align: Align2, text: &str, color: Color32) {
    let text = text.chars().take(1).flat_map(char::to_uppercase).chain(text.chars().skip(1)).collect::<String>();
    let galley = ui.painter().layout(text, egui::FontId::proportional(13.0), color, 420.0);
    let r = align.anchor_size(at, galley.size()).expand2(vec2(12.0, 8.0));
    ui.painter().rect_filled(r, 8.0, theme::PANEL.gamma_multiply(0.95));
    ui.painter().galley(r.min + vec2(12.0, 8.0), galley, color);
}

fn icon_color(hit: &egui::Response) -> Color32 {
    if hit.hovered() { theme::TEXT } else { theme::MUTED }
}

#[derive(Clone, Copy)]
enum Icon {
    First,
    Back,
    Play,
    Pause,
    Forward,
    Last,
}

impl Icon {
    fn paint(self, p: &egui::Painter, c: egui::Pos2, color: Color32) {
        let bar = |x: f32, w: f32| p.rect_filled(Rect::from_center_size(c + vec2(x, 0.0), vec2(w, 11.0)), 1.0, color);
        // Points right when `d` is positive.
        let arrow = |x: f32, d: f32, h: f32| {
            let points = vec![c + vec2(x - d, -h), c + vec2(x + d, 0.0), c + vec2(x - d, h)];
            p.add(egui::Shape::convex_polygon(points, color, Stroke::NONE));
        };
        match self {
            Self::First => {
                bar(-6.0, 2.0);
                arrow(1.5, -4.5, 5.5);
            }
            Self::Back => {
                bar(4.5, 2.0);
                arrow(-1.5, -3.5, 4.5);
            }
            Self::Play => arrow(1.0, 6.0, 7.0),
            Self::Pause => {
                bar(-3.5, 3.5);
                bar(3.5, 3.5);
            }
            Self::Forward => {
                bar(-4.5, 2.0);
                arrow(1.5, 3.5, 4.5);
            }
            Self::Last => {
                bar(6.0, 2.0);
                arrow(-1.5, 4.5, 5.5);
            }
        }
    }
}
