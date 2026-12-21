//! Settings for the selected node.

use super::theme;
use crate::graph::{Graph, Issue, Kind, NodeId, Param, Socket, Value};
use eframe::egui::{self, Align, DragValue, Layout, RichText, Sense, Stroke, Ui, vec2};

const LABEL: f32 = 108.0;

pub fn show(ui: &mut Ui, g: &mut Graph, id: NodeId, issues: &[Issue], time: f32, reload: &mut Option<String>) {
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
    ui.add_space(6.0);
    egui::ScrollArea::vertical().auto_shrink([false; 2]).show(ui, |ui| {
        for p in &spec.params {
            param(ui, g, id, p, time, reload);
        }
        ui.add_space(12.0);
    });
}

fn param(ui: &mut Ui, g: &mut Graph, id: NodeId, p: &Param, time: f32, reload: &mut Option<String>) {
    let mut value = g.value(id, p.key);
    let before = value.clone();
    let tall = matches!(p.kind, Kind::Vec3 { .. });
    ui.horizontal(|ui| {
        let numeric = matches!(p.kind, Kind::Float { .. } | Kind::Int { .. });
        if numeric {
            pin(ui, g, id, p.key);
        } else {
            ui.add_space(12.0 + ui.spacing().item_spacing.x);
        }
        let label = ui.allocate_ui_with_layout(vec2(LABEL, 22.0), Layout::left_to_right(Align::Center), |ui| {
            ui.set_width(LABEL);
            ui.add(egui::Label::new(RichText::new(p.label).color(theme::MUTED)).truncate().sense(Sense::click()))
        });
        let label = label.inner.on_hover_text(p.tip);
        label.context_menu(|ui| {
            if ui.button("Reset to default").clicked() {
                value = p.default.clone();
            }
        });
        if tall {
            return;
        }
        let width = ui.available_width() - 4.0;
        match (&p.kind, &mut value) {
            (Kind::Float { min, max, unit }, Value::Float(v)) => number(ui, g, id, p.key, v, (*min, *max), unit, time, width),
            (Kind::Int { min, max }, Value::Float(v)) => {
                if driven(ui, g, id, p.key, "", time, width) {
                    return;
                }
                let mut n = v.round() as i64;
                let speed = ((*max - *min) / 400.0).clamp(0.03, 1.0);
                if ui.add_sized([width, 22.0], DragValue::new(&mut n).range(*min as i64..=*max as i64).speed(speed)).changed() {
                    *v = n as f32;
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
                ui.color_edit_button_rgb(c);
            }
            (Kind::File(types), Value::Text(path)) => {
                let name = std::path::Path::new(path.as_str()).file_name().map(|n| n.to_string_lossy().into_owned());
                let label = name.unwrap_or_else(|| "Choose…".into());
                let r = ui.add_sized([width - 30.0, 22.0], egui::Button::new(label).truncate());
                if r.on_hover_text(if path.is_empty() { p.tip } else { path.as_str() }).clicked()
                    && let Some(f) = rfd::FileDialog::new().add_filter("Model", types).pick_file()
                {
                    *path = f.display().to_string();
                }
                if ui.add_enabled(!path.is_empty(), egui::Button::new("⟳")).on_hover_text("Read the file again").clicked() {
                    *reload = Some(path.clone());
                }
            }
            _ => {}
        }
    });
    if let (Kind::Vec3 { min, max, unit }, Value::Vec3(v)) = (&p.kind, &mut value) {
        for (axis, v) in ["x", "y", "z"].iter().zip(v.iter_mut()) {
            let key = format!("{}.{axis}", p.key);
            ui.horizontal(|ui| {
                pin(ui, g, id, &key);
                ui.add_space(LABEL - 20.0);
                ui.label(RichText::new(axis.to_uppercase()).color(theme::MUTED));
                let width = ui.available_width() - 4.0;
                number(ui, g, id, &key, v, (*min, *max), unit, time, width);
            });
        }
    }
    if value != before {
        g.set(id, p.key, value);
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
fn driven(ui: &mut Ui, g: &Graph, id: NodeId, key: &str, unit: &str, time: f32, width: f32) -> bool {
    let Some(from) = g.link_into(id, key) else { return false };
    let text = format!("{:.3} {unit}", g.output_number(from, time));
    ui.add_enabled_ui(false, |ui| ui.add_sized([width, 22.0], egui::Button::new(text)))
        .response
        .on_disabled_hover_text(format!("Set by {}", g.nodes[&from].kind.spec().title));
    true
}

#[allow(clippy::too_many_arguments)]
fn number(ui: &mut Ui, g: &Graph, id: NodeId, key: &str, v: &mut f32, (min, max): (f32, f32), unit: &str, time: f32, width: f32) {
    if driven(ui, g, id, key, unit, time, width) {
        return;
    }
    // Drag speed follows the size of the number, so small and large values both feel right.
    let speed = (v.abs() * 0.01).max(0.004).min((max - min) / 200.0);
    let suffix = if unit.is_empty() { String::new() } else { format!(" {unit}") };
    ui.add_sized([width, 22.0], DragValue::new(v).range(min..=max).speed(speed).max_decimals(3).suffix(suffix));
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
