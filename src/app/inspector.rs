//! Settings for the selected node. Keyframes work as in Blender: I over a value adds one, Alt+I takes
//! it away, and the field turns green when animated and yellow on a key.

use super::theme;
use super::timeline::diamond;
use crate::graph::{Graph, Issue, Kind, NodeId, NodeType, Param, Socket, Value};
use crate::keys::Moment;
use eframe::egui::{self, Align, Color32, DragValue, Key, Layout, Modifiers, RichText, Sense, Stroke, Ui, vec2};

const LABEL: f32 = 108.0;
const MARK: f32 = 14.0;

/// What the inspector asks of the app.
#[derive(Default)]
pub struct Asked {
    /// Read this file again.
    pub reload: Option<String>,
    /// A keyed value was changed, so playback should wait.
    pub hold: bool,
    /// Size this solver's box around its shapes.
    pub fit: bool,
}

pub fn show(ui: &mut Ui, g: &mut Graph, id: NodeId, issues: &[Issue], at: Moment) -> Asked {
    let mut asked = Asked::default();
    let spec = g.nodes[&id].kind.spec();
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        if let Some(s) = spec.output {
            let (r, _) = ui.allocate_exact_size(vec2(8.0, 8.0), Sense::hover());
            ui.painter().circle_filled(r.center(), 4.0, theme::socket(s));
        }
        ui.heading(spec.title);
    });
    ui.label(RichText::new(spec.tip).small().color(theme::MUTED));
    for i in issues.iter().filter(|i| i.node == Some(id)) {
        ui.add_space(2.0);
        ui.label(RichText::new(&i.text).color(theme::WARN));
    }
    if matches!(g.nodes[&id].kind, NodeType::Gas | NodeType::Liquid) {
        ui.add_space(4.0);
        asked.fit = ui.button("Fit domain to shapes").on_hover_text("Makes the box just big enough for the connected shapes, wherever they move").clicked();
    }
    ui.add_space(6.0);
    egui::ScrollArea::vertical().auto_shrink([false; 2]).show(ui, |ui| {
        for p in &spec.params {
            let row = ui.scope(|ui| param(ui, g, id, p, at, &mut asked)).response.rect;
            if g.nodes[&id].kind.animates(p) && ui.rect_contains_pointer(row) && !ui.ctx().text_edit_focused() {
                if ui.input_mut(|i| i.consume_key(Modifiers::ALT, Key::I)) {
                    g.remove_key(id, &p.channels(), at, false);
                } else if ui.input_mut(|i| i.consume_key(Modifiers::NONE, Key::I)) {
                    g.insert_key(id, &p.channels(), at);
                }
            }
        }
        ui.add_space(12.0);
    });
    asked
}

fn param(ui: &mut Ui, g: &mut Graph, id: NodeId, p: &Param, at: Moment, asked: &mut Asked) {
    let mut value = g.value_at(id, p, at);
    let before = value.clone();
    let tall = matches!(p.kind, Kind::Vec3 { .. });
    let channels = p.channels();
    let animates = g.nodes[&id].kind.animates(p);
    let state = g.keyed(id, &channels, at);
    ui.horizontal(|ui| {
        if matches!(p.kind, Kind::Float { .. } | Kind::Int { .. }) {
            pin(ui, g, id, p.key);
        } else {
            ui.add_space(12.0 + ui.spacing().item_spacing.x);
        }
        let label = ui.allocate_ui_with_layout(vec2(LABEL, 22.0), Layout::left_to_right(Align::Center), |ui| {
            ui.set_width(LABEL);
            ui.add(egui::Label::new(RichText::new(p.label).color(theme::MUTED)).truncate().sense(Sense::click()))
        });
        label.inner.on_hover_text(p.tip).context_menu(|ui| {
            if animates {
                if ui.add(egui::Button::new("Insert keyframe").shortcut_text("I")).clicked() {
                    g.insert_key(id, &channels, at);
                }
                if ui.add_enabled(state.1, egui::Button::new("Delete keyframe").shortcut_text("Alt+I")).clicked() {
                    g.remove_key(id, &channels, at, false);
                }
                if ui.add_enabled(state.0, egui::Button::new("Clear keyframes")).clicked() {
                    g.remove_key(id, &channels, at, true);
                }
                ui.separator();
            }
            if ui.button("Reset to default").clicked() {
                value = p.default.clone();
            }
        });
        if tall {
            return;
        }
        let width = ui.available_width() - MARK - ui.spacing().item_spacing.x;
        tint(ui, state);
        match (&p.kind, &mut value) {
            (Kind::Float { min, max, unit }, Value::Float(v)) => number(ui, g, id, p.key, v, (*min, *max), unit, at, width),
            (Kind::Int { min, max }, Value::Float(v)) => {
                if !driven(ui, g, id, p.key, "", at, width) {
                    let mut n = v.round() as i64;
                    let speed = ((*max - *min) / 400.0).clamp(0.03, 1.0);
                    if ui.add_sized([width, 22.0], DragValue::new(&mut n).range(*min as i64..=*max as i64).speed(speed)).changed() {
                        *v = n as f32;
                    }
                }
            }
            (Kind::Bool, Value::Bool(b)) => {
                switch(ui, b);
            }
            (Kind::Choice(options), Value::Float(v)) => {
                let mut n = (*v as usize).min(options.len() - 1);
                egui::ComboBox::from_id_salt((id, p.key)).width(width).show_index(ui, &mut n, options.len(), |i| options[i]);
                *v = n as f32;
            }
            (Kind::Color, Value::Vec3(c)) => {
                ui.spacing_mut().interact_size.x = width;
                ui.color_edit_button_rgb(c);
            }
            (Kind::File(types), Value::Text(path)) => {
                let name = std::path::Path::new(path.as_str()).file_stem().map(|n| n.to_string_lossy().into_owned());
                let label = name.unwrap_or_else(|| "Choose…".into());
                let r = ui.add_sized([width - 14.0, 22.0], egui::Button::new(label).truncate());
                if r.on_hover_text(if path.is_empty() { p.tip } else { path.as_str() }).clicked() {
                    let mut ask = rfd::FileDialog::new().add_filter("Model", types);
                    if types.contains(&"swirmesh") {
                        ask = ask.set_directory(super::inbox::folder());
                    }
                    if let Some(f) = ask.pick_file() {
                        *path = f.display().to_string();
                    }
                }
                if reload(ui, !path.is_empty()) {
                    asked.reload = Some(path.clone());
                }
            }
            _ => {}
        }
        if animates {
            mark(ui, g, id, &channels, at);
        }
    });
    if let (Kind::Vec3 { min, max, unit }, Value::Vec3(v)) = (&p.kind, &mut value) {
        for ((axis, v), key) in ["X", "Y", "Z"].iter().zip(v.iter_mut()).zip(&channels) {
            ui.horizontal(|ui| {
                pin(ui, g, id, key);
                ui.add_space(LABEL - 20.0);
                ui.label(RichText::new(*axis).color(theme::MUTED));
                let width = ui.available_width() - MARK - ui.spacing().item_spacing.x;
                tint(ui, g.keyed(id, std::slice::from_ref(key), at));
                number(ui, g, id, key, v, (*min, *max), unit, at, width);
                if animates {
                    mark(ui, g, id, std::slice::from_ref(key), at);
                }
            });
        }
    }
    if value == before {
        return;
    }
    let numbers = |v: &Value| match v {
        Value::Float(v) => vec![*v],
        Value::Vec3(v) => v.to_vec(),
        _ => vec![],
    };
    if channels.is_empty() {
        g.set(id, p.key, value);
        return;
    }
    for ((c, new), old) in channels.iter().zip(numbers(&value)).zip(numbers(&before)) {
        if new != old {
            asked.hold |= g.nodes[&id].keys.contains_key(c);
            g.put(id, c, new, at.number().round() as i32);
        }
    }
}

/// Colours a field by whether it is animated, and whether this frame has a key.
fn tint(ui: &mut Ui, (any, here): (bool, bool)) {
    if !any {
        return;
    }
    let fill = if here { theme::KEYED } else { theme::ANIMATED };
    let w = &mut ui.visuals_mut().widgets;
    for (w, light) in [(&mut w.inactive, 1.0), (&mut w.hovered, 1.15), (&mut w.active, 1.25)] {
        let c = |v: u8| (v as f32 * light).min(255.0) as u8;
        w.weak_bg_fill = Color32::from_rgb(c(fill.r()), c(fill.g()), c(fill.b()));
        w.bg_fill = w.weak_bg_fill;
    }
}

/// The dot beside a value that adds or removes a key, as in Blender's properties.
fn mark(ui: &mut Ui, g: &mut Graph, id: NodeId, channels: &[String], at: Moment) {
    let (r, hit) = ui.allocate_exact_size(vec2(MARK, 22.0), Sense::click());
    if channels.iter().any(|c| g.link_into(id, c).is_some()) {
        return;
    }
    let (any, here) = g.keyed(id, channels, at);
    let color = if hit.hovered() { theme::TEXT } else if any { theme::PICKED } else { theme::LINE };
    if any {
        diamond(ui.painter(), r.center(), 4.5, color, here);
    } else {
        ui.painter().circle_filled(r.center(), 2.0, if hit.hovered() { theme::TEXT } else { theme::MUTED.gamma_multiply(0.6) });
    }
    if hit.on_hover_text(if here { "Delete keyframe (Alt+I)" } else { "Insert keyframe (I)" }).clicked() {
        if here {
            g.remove_key(id, channels, at, false);
        } else {
            g.insert_key(id, channels, at);
        }
    }
}

/// The dot that turns a setting into a socket.
fn pin(ui: &mut Ui, g: &mut Graph, id: NodeId, key: &str) {
    let on = g.nodes[&id].exposed.iter().any(|e| e == key);
    let (r, hit) = ui.allocate_exact_size(vec2(12.0, 22.0), Sense::click());
    let color = theme::socket(Socket::Number);
    if on {
        ui.painter().circle_filled(r.center(), 4.0, color);
    } else {
        ui.painter().circle_stroke(r.center(), 3.0, Stroke::new(1.0, if hit.hovered() { color } else { theme::LINE }));
    }
    if hit.on_hover_text(if on { "Remove this socket from the node" } else { "Add a socket, to drive this with another node" }).clicked() {
        g.toggle_exposed(id, key);
    }
}

/// Shows the incoming value instead of a field when a link sets it.
fn driven(ui: &mut Ui, g: &Graph, id: NodeId, key: &str, unit: &str, at: Moment, width: f32) -> bool {
    let Some(from) = g.link_into(id, key) else { return false };
    let text = format!("{:.3} {unit}", g.output_number(from, at));
    ui.add_enabled_ui(false, |ui| ui.add_sized([width, 22.0], egui::Button::new(text)))
        .response
        .on_disabled_hover_text(format!("Set by {}", g.nodes[&from].kind.spec().title));
    true
}

#[allow(clippy::too_many_arguments)]
fn number(ui: &mut Ui, g: &Graph, id: NodeId, key: &str, v: &mut f32, (min, max): (f32, f32), unit: &str, at: Moment, width: f32) {
    if driven(ui, g, id, key, unit, at, width) {
        return;
    }
    // Drag speed follows the size of the number, so small and large values both feel right.
    let speed = (v.abs() * 0.01).max(0.004).min((max - min) / 200.0);
    let suffix = if unit.is_empty() { String::new() } else { format!(" {unit}") };
    // A fixed name, so a field keeps its place while keys come and go around it.
    ui.push_id((id, key), |ui| {
        ui.add_sized([width, 22.0], DragValue::new(v).range(min..=max).speed(speed).max_decimals(3).suffix(suffix));
    });
}

/// A turning arrow, drawn because the fonts lack one.
fn reload(ui: &mut Ui, on: bool) -> bool {
    let (r, hit) = ui.allocate_exact_size(vec2(18.0, 22.0), if on { Sense::click() } else { Sense::hover() });
    let color = if on && hit.hovered() { theme::TEXT } else { theme::MUTED };
    let at = |i: f32| r.center() + egui::Vec2::angled(i / 16.0 * 5.0 - 0.9) * 5.0;
    ui.painter().add(egui::Shape::line((0..=16).map(|i| at(i as f32)).collect(), Stroke::new(1.5, color)));
    let tip = at(0.0);
    ui.painter().add(egui::Shape::convex_polygon(vec![tip + vec2(-4.0, -1.5), tip + vec2(2.5, -4.0), tip + vec2(2.0, 2.5)], color, Stroke::NONE));
    hit.on_hover_text("Read the file again").clicked()
}

fn switch(ui: &mut Ui, on: &mut bool) {
    let (r, hit) = ui.allocate_exact_size(vec2(32.0, 18.0), Sense::click());
    if hit.clicked() {
        *on = !*on;
    }
    let t = ui.ctx().animate_bool(hit.id, *on);
    let fill = theme::FIELD.lerp_to_gamma(theme::ACCENT, t);
    ui.painter().rect_filled(r, 9.0, fill);
    let x = egui::lerp(r.left() + 9.0..=r.right() - 9.0, t);
    ui.painter().circle_filled(egui::pos2(x, r.center().y), 6.0, theme::TEXT);
}
