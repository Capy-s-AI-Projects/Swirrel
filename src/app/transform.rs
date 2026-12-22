//! Blender's grab, rotate and scale: press G, R or S, move the mouse, click to keep it.

use super::theme;
use super::viewport::Lens;
use crate::graph::{Graph, NodeId, NodeType};
use crate::keys::Moment;
use crate::scene::turned;
use eframe::egui::{Align2, Color32, Event, Key, PointerButton, Pos2, Stroke, Ui, vec2};
use glam::{EulerRot, Mat3, Vec3};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Move,
    Turn,
    Size,
}

pub struct Transform {
    mode: Mode,
    node: NodeId,
    before: Graph,
    /// Where the node sits, and where the pointer was when this began.
    origin: Vec3,
    start: Pos2,
    axis: Option<usize>,
    typed: String,
}

const NAMES: [&str; 3] = ["X", "Y", "Z"];
const LETTERS: [&str; 3] = ["x", "y", "z"];

pub fn place_key(g: &Graph, id: NodeId) -> Option<&'static str> {
    let params = &g.nodes.get(&id)?.kind.spec().params;
    ["pos", "base"].into_iter().find(|k| params.iter().any(|p| p.key == *k && !p.channels().is_empty()))
}

/// Numbers that scaling multiplies.
fn sizes(kind: NodeType, axis: Option<usize>) -> Vec<String> {
    let each = |key: &str| (0..3).filter(|a| axis.is_none_or(|x| x == *a)).map(|a| format!("{key}.{}", LETTERS[a])).collect();
    let named = |k: &[&str]| k.iter().map(|s| s.to_string()).collect();
    match (kind, axis) {
        (NodeType::Sphere, None) => named(&["radius"]),
        (NodeType::Sphere, _) => each("stretch"),
        (NodeType::Box | NodeType::Gas | NodeType::Liquid, _) => each("size"),
        (NodeType::Cylinder, None) => named(&["radius", "height"]),
        (NodeType::Cylinder, Some(2)) => named(&["height"]),
        (NodeType::Cylinder | NodeType::Vortex | NodeType::Attractor, _) => named(&["radius"]),
        (NodeType::Torus, _) => named(&["radius", "thickness"]),
        (NodeType::Mesh | NodeType::BlenderObject, _) => named(&["scale"]),
        _ => vec![],
    }
}

impl Transform {
    pub fn begin(mode: Mode, g: &Graph, id: NodeId, origin: Vec3, start: Pos2) -> Option<Self> {
        let kind = g.nodes.get(&id)?.kind;
        let fits = match mode {
            Mode::Move => place_key(g, id).is_some(),
            Mode::Turn => kind.spec().params.iter().any(|p| p.key == "rot"),
            Mode::Size => !sizes(kind, None).is_empty(),
        };
        fits.then(|| Self { mode, node: id, before: g.clone(), origin, start, axis: None, typed: String::new() })
    }

    /// Follows the mouse and keyboard for a frame. Returns false once finished.
    pub fn update(&mut self, ui: &Ui, lens: &Lens, g: &mut Graph, at: Moment) -> bool {
        let events = ui.input(|i| i.events.clone());
        let pressed = |k| ui.input(|i| i.key_pressed(k));
        for (a, key) in [Key::X, Key::Y, Key::Z].into_iter().enumerate() {
            if pressed(key) {
                self.axis = if self.axis == Some(a) { None } else { Some(a) };
            }
        }
        for e in &events {
            if let Event::Text(t) = e {
                self.typed.extend(t.chars().filter(|c| c.is_ascii_digit() || "-.".contains(*c)));
            }
        }
        if pressed(Key::Backspace) {
            self.typed.pop();
        }
        let click = |b| ui.input(|i| i.pointer.button_pressed(b));
        if pressed(Key::Escape) || click(PointerButton::Secondary) {
            *g = self.before.clone();
            return false;
        }

        let pointer = ui.input(|i| i.pointer.latest_pos()).unwrap_or(self.start);
        *g = self.before.clone();
        let text = self.apply(lens, g, at, pointer);
        let painter = ui.painter_at(lens.rect);
        if let Some(a) = self.axis {
            let d = Vec3::AXES[a] * lens.camera.distance * 4.0;
            lens.line(&painter, self.origin - d, self.origin + d, Stroke::new(1.0, super::viewport::AXES[a].1.gamma_multiply(0.7)));
        } else if self.mode != Mode::Move && let Some(c) = lens.point(self.origin) {
            painter.line_segment([c, pointer], Stroke::new(1.0, Color32::from_white_alpha(90)));
        }
        let hint = format!("{text}     X Y Z  lock axis     Click  keep     Esc  cancel");
        // Above the wireframes, which are drawn after this.
        let layer = eframe::egui::LayerId::new(eframe::egui::Order::Foreground, eframe::egui::Id::unique("transform hint"));
        let painter = ui.ctx().layer_painter(layer).with_clip_rect(lens.rect);
        let galley = painter.layout_no_wrap(hint, eframe::egui::FontId::proportional(12.0), theme::TEXT);
        let r = Align2::CENTER_TOP.anchor_size(lens.rect.center_top() + vec2(0.0, 10.0), galley.size() + vec2(20.0, 10.0));
        painter.rect_filled(r, 6.0, theme::PANEL.gamma_multiply(0.95));
        painter.galley(r.min + vec2(10.0, 5.0), galley, theme::TEXT);
        !(pressed(Key::Enter) || click(PointerButton::Primary))
    }

    /// Changes the graph and describes the change.
    fn apply(&self, lens: &Lens, g: &mut Graph, at: Moment, pointer: Pos2) -> String {
        let id = self.node;
        let frame = at.number().round() as i32;
        let typed = self.typed.parse::<f32>().ok();
        let along = self.axis.map_or(String::new(), |a| format!(" {}", NAMES[a]));
        let was = |c: &str| self.before.number(id, c, at);
        match self.mode {
            Mode::Move => {
                let metres = lens.metres_at(self.origin);
                let d = pointer - self.start;
                let c = lens.camera;
                let mut by = (c.right() * d.x - c.up() * d.y) * metres;
                if let Some(a) = self.axis {
                    // How far along the axis brings its point under the pointer.
                    let dir = lens.point(self.origin + Vec3::AXES[a] * 50.0 * metres).zip(lens.point(self.origin)).map(|(b, a)| b - a);
                    let dir = dir.filter(|d| d.length() > 5.0);
                    by = Vec3::AXES[a] * dir.map_or(0.0, |dir| d.dot(dir) / dir.length_sq() * 50.0 * metres);
                }
                if let Some(v) = typed {
                    by = Vec3::AXES[self.axis.unwrap_or(0)] * v;
                }
                let Some(key) = place_key(g, id) else { return String::new() };
                for a in 0..3 {
                    let c = format!("{key}.{}", LETTERS[a]);
                    if by[a] != 0.0 && g.link_into(id, &c).is_none() {
                        g.put(id, &c, was(&c) + by[a], frame);
                    }
                }
                match self.axis {
                    Some(a) => format!("Move{along}  {:.3} m", by[a]),
                    None => format!("Move  {:.3}, {:.3}, {:.3} m", by.x, by.y, by.z),
                }
            }
            Mode::Turn => {
                let centre = lens.point(self.origin).unwrap_or(self.start);
                let mut angle = (self.start - centre).angle() - (pointer - centre).angle();
                angle = (angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
                let toward = -lens.camera.forward();
                let axis = self.axis.map_or(toward, |a| Vec3::AXES[a]);
                if axis.dot(toward) < 0.0 {
                    angle = -angle;
                }
                if let Some(v) = typed {
                    angle = v.to_radians();
                }
                let old = Vec3::from(LETTERS.map(|a| was(&format!("rot.{a}"))));
                let (z, y, x) = (Mat3::from_axis_angle(axis, angle) * turned(old)).to_euler(EulerRot::ZYX);
                for (a, v) in [x, y, z].into_iter().enumerate() {
                    let c = format!("rot.{}", LETTERS[a]);
                    // The same direction can be written many ways. Stay near the old one, so keys turn the short way.
                    let v = v.to_degrees();
                    let v = v + ((old[a] - v) / 360.0).round() * 360.0;
                    if (v - old[a]).abs() > 1e-3 && g.link_into(id, &c).is_none() {
                        g.put(id, &c, v, frame);
                    }
                }
                format!("Rotate{along}  {:.1}°", angle.to_degrees())
            }
            Mode::Size => {
                let centre = lens.point(self.origin).unwrap_or(self.start);
                let factor = typed.unwrap_or((pointer - centre).length() / (self.start - centre).length().max(8.0));
                for c in sizes(g.nodes[&id].kind, self.axis) {
                    if g.link_into(id, &c).is_none() {
                        g.put(id, &c, was(&c) * factor.abs(), frame);
                    }
                }
                format!("Scale{along}  {factor:.3}")
            }
        }
    }
}
