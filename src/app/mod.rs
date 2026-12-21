//! The window: viewport, node graph, inspector, playback and export.

mod graph_view;
mod input;
mod inspector;
mod theme;
mod viewport;

use crate::export::{Bake, blender};
use crate::gpu::{Gpu, device_descriptor};
use crate::graph::{Graph, Issue, MeshCache, NodeType, Value};
use crate::project::Project;
use crate::render::{Camera, Renderer};
use crate::scene::{Look, Scene};
use crate::sim::{Runner, Simulation};
use anyhow::{Result, anyhow};
use eframe::egui::{
    self, Align, Align2, Button, Color32, DragValue, Frame, Key, KeyboardShortcut, Layout, Margin, Modifiers, Panel,
    Rect, RichText, Sense, Stroke, Ui, ViewportCommand, pos2, vec2,
};
use graph_view::GraphView;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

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
    looping: bool,
    show_graph: bool,
}

impl Default for Settings {
    fn default() -> Self {
        let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from);
        Self {
            blender: None,
            export_to: home.unwrap_or_default().join("Swirrel Exports"),
            velocity: true,
            looping: true,
            show_graph: true,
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

enum Export {
    Closed,
    Setup { name: String, error: Option<String> },
    Running { bake: Box<Bake>, open_after: bool, started: Instant },
    Done { manifest: PathBuf, summary: String, error: Option<String> },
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
    restart: bool,
    clock: f32,
    speed: f32,
    drawn: Option<(Camera, Look, u32, [u32; 2])>,
    quality: Quality,

    view: GraphView,
    export: Export,
    leaving: Option<Leaving>,
    quitting: bool,
    title: String,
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
const UNDO: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::Z);
const REDO: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND.plus(Modifiers::SHIFT), Key::Z);

impl App {
    fn new(cc: &eframe::CreationContext, file: Option<PathBuf>) -> Result<Self> {
        theme::apply(&cc.egui_ctx);
        let state = cc.wgpu_render_state.as_ref().ok_or_else(|| anyhow!("no compatible GPU found"))?;
        let gpu = Gpu::new(state.device.clone(), state.queue.clone(), &state.adapter.get_info());
        let renderer = Renderer::new(&gpu, [64, 64]);
        let texture = state.renderer.write().register_native_texture(&gpu.device, &renderer.image_view, wgpu::FilterMode::Linear);
        let settings = cc.storage.and_then(|s| eframe::get_value(s, "settings")).unwrap_or_default();
        let project = crate::presets::load("Campfire").unwrap();
        let mut app = Self {
            gpu,
            settings,
            saved: project.clone(),
            settled: project.graph.clone(),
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
            restart: true,
            clock: 0.0,
            speed: 0.0,
            drawn: None,
            quality: Quality { scale: 1.0, slow: 0, smooth: 0, patience: 90 },
            view: GraphView::default(),
            export: Export::Closed,
            leaving: None,
            quitting: false,
            title: String::new(),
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
        self.project = project;
        self.path = path;
        self.undo.clear();
        self.redo.clear();
        self.view = GraphView::default();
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
        let busy = ctx.input(|i| i.pointer.any_down()) || ctx.text_edit_focused();
        if !busy && self.project.graph != self.settled {
            let before = std::mem::replace(&mut self.settled, self.project.graph.clone());
            self.undo.push(before);
            if self.undo.len() > 200 {
                self.undo.remove(0);
            }
            self.redo.clear();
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
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let key = |m, k| ctx.input_mut(|i| i.consume_key(m, k));
        if key(Modifiers::SHIFT, Key::A) {
            self.settings.show_graph = true;
            self.view.open_menu(ctx);
        }
        if key(Modifiers::NONE, Key::Space) {
            self.playing = !self.playing;
        }
        if key(Modifiers::NONE, Key::R) {
            self.restart = true;
        }
        if key(Modifiers::NONE, Key::G) {
            self.settings.show_graph = !self.settings.show_graph;
        }
        if key(Modifiers::NONE, Key::F) {
            self.frame_camera();
            self.view.fit();
        }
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
                Some("obj") => {
                    let low = self.project.graph.nodes.values().map(|n| n.pos[1]).fold(0.0, f32::max);
                    let id = self.project.graph.add(NodeType::Mesh, [0.0, low + 90.0]);
                    self.project.graph.set(id, "file", Value::Text(f.display().to_string()));
                    self.view.selected = [id].into();
                    self.view.fit();
                }
                _ => self.say("Swirrel opens .swirrel projects and .obj meshes"),
            }
        }
    }

    // --- Simulation ---

    fn simulate(&mut self, ctx: &egui::Context) {
        let baking = matches!(self.export, Export::Running { .. });
        let fps = self.project.fps;
        let frame = if self.restart { 0 } else { self.runner.as_ref().map_or(0, |r| r.frame) };
        let time = frame.saturating_sub(!self.playing as u32) as f32 / fps;
        let scene = match self.project.graph.evaluate(time, fps, &mut self.meshes) {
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
        let edited = self.scene.as_ref() != Some(&scene);
        let dragging = ctx.input(|i| i.pointer.any_down()) || ctx.text_edit_focused();
        let mut single = false;

        let stale = self.runner.as_ref().is_none_or(|r| r.needs_rebuild(&scene));
        if stale && dragging && self.runner.is_some() {
            // Wait for the drag or typing to end before rebuilding the grid. The old one stays on screen.
            return;
        }
        // A grid that failed to build is not retried until something changes.
        if (stale && (edited || self.problem.is_none())) || self.restart {
            let built = match &mut self.runner {
                Some(r) => r.reset(&self.gpu, &scene),
                None => Runner::new(&self.gpu, &scene).map(|r| self.runner = Some(r)),
            };
            self.restart = false;
            self.clock = 0.0;
            self.problem = built.err().map(|e| format!("{e:#}"));
            // Show the starting state even when paused.
            single = true;
        } else if stale {
            return;
        }
        if self.problem.is_some() && !stale {
            self.problem = None;
        }
        let Some(r) = self.runner.as_mut().filter(|r| !r.needs_rebuild(&scene)) else {
            self.scene = Some(scene);
            return;
        };

        if self.playing && !baking {
            let dt = ctx.input(|i| i.unstable_dt).min(0.1);
            self.clock += dt;
            self.quality.update(dt);
            if self.settings.looping && r.frame >= self.project.frames {
                self.restart = true;
            } else if r.frame >= self.project.frames {
                self.playing = false;
            }
        }
        let due = self.playing && !baking && self.clock >= 1.0 / fps;
        if (due || single) && !self.restart {
            if due {
                self.clock = (self.clock - 1.0 / fps).min(1.0 / fps);
                let took = ctx.input(|i| i.unstable_dt).max(1e-3);
                self.speed += ((1.0 / took).min(fps) - self.speed) * 0.05;
            }
            if let Err(e) = r.advance(&self.gpu, &scene, false) {
                self.problem = Some(format!("{e:#}"));
                self.playing = false;
            }
            self.drawn = None;
        } else if edited {
            r.refresh(&self.gpu, &scene);
            self.drawn = None;
        }
        self.scene = Some(scene);
        if self.playing || self.restart {
            ctx.request_repaint();
        }
    }

    fn draw(&mut self, frame: &eframe::Frame, points: egui::Vec2, pixels_per_point: f32) {
        let (Some(r), Some(scene)) = (&self.runner, &self.scene) else { return };
        let scale = if self.playing { self.quality.scale } else { 1.0 };
        let size = [points.x, points.y].map(|p| (p * pixels_per_point * scale).round().max(8.0) as u32);
        let state = (self.project.camera, scene.look, r.frame, size);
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
        self.renderer.draw(&self.gpu, &r.shared, &r.sim, &self.project.camera, &scene.look);
        self.drawn = Some(state);
    }

    // --- Panels ---

    fn top_bar(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        ui.horizontal_centered(|ui| {
            ui.menu_button("File", |ui| {
                ui.set_min_width(190.0);
                ui.menu_button("New from preset", |ui| {
                    for p in crate::presets::all() {
                        if ui.button(p.name).on_hover_text(p.about).clicked() {
                            self.leave(&ctx, Leaving::Preset(p.name));
                            ui.close();
                        }
                    }
                });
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
                if item(ui, "Export to Blender…", &EXPORT) {
                    self.open_export();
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
                if ui.add(Button::new(label).shortcut_text("G")).clicked() {
                    self.settings.show_graph = !self.settings.show_graph;
                }
            });
            let title = format!("{}{}", self.name(), if self.dirty() { " •" } else { "" });
            ui.painter().text(ui.max_rect().center(), Align2::CENTER_CENTER, title, theme::medium(12.5), theme::MUTED);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let b = Button::new(RichText::new("Export to Blender").color(Color32::BLACK)).fill(theme::ACCENT);
                if ui.add(b).clicked() {
                    self.open_export();
                }
            });
        });
    }

    fn transport(&mut self, ui: &mut Ui) {
        let frame = self.runner.as_ref().map_or(0, |r| r.frame);
        ui.horizontal_centered(|ui| {
            let (r, hit) = ui.allocate_exact_size(vec2(26.0, 24.0), Sense::click());
            icon_back(ui, &hit, r);
            if hit.on_hover_text("Restart (R)").clicked() {
                self.restart = true;
            }
            let (r, hit) = ui.allocate_exact_size(vec2(26.0, 24.0), Sense::click());
            icon_play(ui, &hit, r, self.playing);
            if hit.on_hover_text("Play or pause (Space)").clicked() {
                self.playing = !self.playing;
            }
            ui.add_space(4.0);
            ui.label(RichText::new(format!("{frame:>3}")).monospace());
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
                    if self.playing {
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
        // Progress along the bottom edge, quiet but always there.
        let r = ui.max_rect().expand2(vec2(10.0, 0.0));
        let done = (frame as f32 / self.project.frames as f32).min(1.0);
        let y = ui.clip_rect().top() + 1.0;
        ui.painter().line_segment([pos2(r.left(), y), pos2(r.left() + r.width() * done, y)], Stroke::new(2.0, theme::ACCENT.gamma_multiply(0.8)));
    }

    fn viewport(&mut self, ui: &mut Ui, frame: &eframe::Frame) {
        let rect = ui.available_rect_before_wrap();
        self.draw(frame, rect.size(), ui.ctx().pixels_per_point());
        ui.painter().rect_filled(rect, 0.0, theme::BACK);
        if self.runner.is_some() && self.scene.is_some() {
            let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
            ui.painter().image(self.texture, rect, uv, Color32::WHITE);
        }
        let time = self.runner.as_ref().map_or(0, |r| r.frame.saturating_sub(1)) as f32 / self.project.fps;
        viewport::show(
            ui, rect, &mut self.project.camera, &mut self.project.graph, self.view.focus(),
            self.scene.as_ref().map(|s| &s.domain), time,
        );
        viewport::compass(&ui.painter_at(rect), rect, &self.project.camera);
        if let Some(p) = &self.problem {
            note(ui, rect.center(), Align2::CENTER_CENTER, p, theme::TEXT);
        }
        if let Some((text, since)) = &self.toast {
            if since.elapsed().as_secs_f32() < 5.0 {
                note(ui, rect.center_top() + vec2(0.0, 22.0), Align2::CENTER_CENTER, text, theme::TEXT);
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
        self.export = match Bake::start(&self.gpu, &self.project, &self.settings.export_to, name, self.settings.velocity) {
            Ok(bake) => Export::Running { bake: Box::new(bake), open_after, started: Instant::now() },
            Err(e) => Export::Setup { name: name.into(), error: Some(format!("{e:#}")) },
        };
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
        if let Export::Running { bake, open_after, started } = &mut self.export {
            ctx.request_repaint();
            let end = match bake.step(&self.gpu) {
                Ok(false) => None,
                Ok(true) => Some(None),
                Err(e) => Some(Some(format!("{e:#}"))),
            };
            if let Some(mut error) = end {
                let summary = format!(
                    "{} of {} frames, {:.1} MB, {:.0} s",
                    bake.done, bake.total, bake.bytes as f64 / 1e6, started.elapsed().as_secs_f32()
                );
                let (manifest, open) = (bake.manifest(), *open_after && error.is_none());
                if open {
                    error = self.send_to_blender(&manifest);
                }
                self.export = Export::Done { manifest, summary, error };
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
            ui.heading("Export to Blender");
            ui.add_space(6.0);
            match &mut self.export {
                Export::Closed => {}
                Export::Setup { name, error } => {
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
                        ui.label(RichText::new("Motion blur").color(theme::MUTED));
                        ui.checkbox(&mut self.settings.velocity, "Include velocity").on_hover_text("Makes files larger");
                        ui.end_row();
                    });
                    if let Some(e) = error {
                        ui.label(RichText::new(e.as_str()).color(theme::WARN));
                    }
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        let b = Button::new(RichText::new("Export and open").color(Color32::BLACK)).fill(theme::ACCENT);
                        if ui.add_enabled(has_blender, b).on_disabled_hover_text("Blender was not found").clicked() {
                            start = Some((name.clone(), true));
                        }
                        if ui.button("Export only").clicked() {
                            start = Some((name.clone(), false));
                        }
                        if !has_blender {
                            find = ui.button("Find Blender…").clicked();
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| close = ui.button("Cancel").clicked());
                    });
                }
                Export::Running { bake, started, .. } => {
                    let done = bake.done as f32 / bake.total as f32;
                    ui.add(egui::ProgressBar::new(done).fill(theme::ACCENT).desired_height(6.0));
                    let left = started.elapsed().as_secs_f32() / done.max(1e-3) * (1.0 - done);
                    ui.horizontal(|ui| {
                        let text = format!("Frame {} of {}   about {:.0} s left", bake.done, bake.total, left);
                        ui.label(RichText::new(text).color(theme::MUTED));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui.button("Stop").on_hover_text("Keeps the frames already exported").clicked() {
                                bake.total = bake.done.max(1);
                            }
                        });
                    });
                }
                Export::Done { manifest, summary, error } => {
                    ui.label(summary.as_str());
                    if let Some(e) = error {
                        ui.label(RichText::new(e.as_str()).color(theme::WARN));
                    }
                    ui.add_space(10.0);
                    let manifest = manifest.clone();
                    ui.horizontal(|ui| {
                        if has_blender {
                            if ui.button("Open in Blender").clicked() {
                                let failed = self.send_to_blender(&manifest);
                                if let Export::Done { error, .. } = &mut self.export {
                                    *error = failed;
                                }
                            }
                        } else {
                            find = ui.button("Find Blender…").clicked();
                        }
                        if ui.button("Show files").clicked() {
                            let tool = if cfg!(target_os = "macos") { "open" } else if cfg!(windows) { "explorer" } else { "xdg-open" };
                            let _ = std::process::Command::new(tool).arg(manifest.parent().unwrap()).spawn();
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
        }
        self.simulate(&ctx);

        let bar = |m| Frame::new().fill(theme::PANEL).inner_margin(m);
        Panel::top("top").exact_size(36.0).frame(bar(Margin::symmetric(10, 0))).show(ui, |ui| self.top_bar(ui));
        if let Some(id) = self.view.focus().filter(|id| self.project.graph.nodes.contains_key(id)) {
            let time = self.runner.as_ref().map_or(0, |r| r.frame) as f32 / self.project.fps;
            let mut reload = None;
            Panel::right("inspector").default_size(270.0).size_range(240.0..=420.0).frame(bar(Margin::symmetric(10, 6))).show(ui, |ui| {
                inspector::show(ui, &mut self.project.graph, id, &self.issues, time, &mut reload);
            });
            if let Some(path) = reload {
                self.meshes.forget(&path);
            }
        }
        if self.settings.show_graph {
            let half = ui.available_height() * 0.7;
            Panel::bottom("graph").default_size(250.0).size_range(120.0..=half.max(121.0)).resizable(true).frame(Frame::new()).show(ui, |ui| {
                self.view.show(ui, &mut self.project.graph, &self.issues);
            });
        }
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

fn icon_play(ui: &Ui, hit: &egui::Response, r: Rect, playing: bool) {
    let (c, color) = (r.center(), icon_color(hit));
    if playing {
        for x in [-4.0, 4.0] {
            ui.painter().rect_filled(Rect::from_center_size(c + vec2(x, 0.0), vec2(4.0, 13.0)), 1.0, color);
        }
    } else {
        let p = vec![c + vec2(-5.0, -7.0), c + vec2(7.0, 0.0), c + vec2(-5.0, 7.0)];
        ui.painter().add(egui::Shape::convex_polygon(p, color, Stroke::NONE));
    }
}

fn icon_back(ui: &Ui, hit: &egui::Response, r: Rect) {
    let (c, color) = (r.center(), icon_color(hit));
    ui.painter().rect_filled(Rect::from_center_size(c + vec2(-6.0, 0.0), vec2(2.5, 12.0)), 1.0, color);
    let p = vec![c + vec2(6.0, -6.0), c + vec2(6.0, 6.0), c + vec2(-4.0, 0.0)];
    ui.painter().add(egui::Shape::convex_polygon(p, color, Stroke::NONE));
}
