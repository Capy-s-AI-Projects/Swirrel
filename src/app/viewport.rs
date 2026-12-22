//! The 3D view: camera control, outlines and drag handles.

use super::transform::{Transform, place_key};
use super::{input, theme};
use crate::graph::{Graph, MeshCache, NodeId, NodeType, Value};
use crate::render::Camera;
use crate::keys::Moment;
use crate::scene::{Domain, turned};
use eframe::egui::{self, Color32, CursorIcon, Id, Painter, PointerButton, Pos2, Rect, Sense, Stroke, Ui, pos2, vec2};
use glam::{Mat3, Vec3};

const HANDLE: f32 = 58.0;
pub const AXES: [(Vec3, Color32); 3] = [
    (Vec3::X, Color32::from_rgb(235, 90, 90)),
    (Vec3::Y, Color32::from_rgb(120, 200, 90)),
    (Vec3::Z, Color32::from_rgb(90, 145, 245)),
];

pub struct Lens<'a> {
    pub camera: &'a Camera,
    pub rect: Rect,
}

impl Lens<'_> {
    pub fn point(&self, p: Vec3) -> Option<Pos2> {
        let uv = self.camera.project(p, self.rect.width() / self.rect.height())?;
        Some(self.rect.min + vec2(uv.x * self.rect.width(), uv.y * self.rect.height()))
    }

    /// Metres covered by one point of screen at some depth.
    pub fn metres_at(&self, p: Vec3) -> f32 {
        self.camera.eye().distance(p) * (self.camera.fov * 0.5).tan() * 2.0 / self.rect.height()
    }

    pub fn line(&self, painter: &Painter, a: Vec3, b: Vec3, stroke: Stroke) {
        if let (Some(a), Some(b)) = (self.point(a), self.point(b)) {
            painter.line_segment([a, b], stroke);
        }
    }

    fn ring(&self, painter: &Painter, centre: Vec3, u: Vec3, v: Vec3, stroke: Stroke) {
        let at = |i: i32| {
            let (s, c) = (i as f32 / 48.0 * std::f32::consts::TAU).sin_cos();
            centre + u * c + v * s
        };
        (0..48).for_each(|i| self.line(painter, at(i), at(i + 1), stroke));
    }
}

/// What the viewport draws over and edits.
pub struct Stage<'a> {
    pub focus: Option<NodeId>,
    pub domain: Option<&'a Domain>,
    pub at: Moment,
    pub meshes: &'a mut MeshCache,
    pub transform: &'a mut Option<Transform>,
}

/// Where a node sits in the world. A Blender object sits at its middle, wherever its offset is from.
pub fn anchor(g: &Graph, id: NodeId, at: Moment, meshes: &mut MeshCache) -> Option<Vec3> {
    let pos = vector(g, id, place_key(g, id)?, at);
    let Value::Text(path) = g.value(id, "file") else { return Some(pos) };
    if g.nodes[&id].kind != NodeType::BlenderObject {
        return Some(pos);
    }
    let middle = meshes.pose(&path, at.time).ok().flatten().map_or(Vec3::ZERO, |m| m.centre);
    Some(pos + turned(vector(g, id, "rot", at)) * (middle * g.number(id, "scale", at)))
}

/// Handles input over the image and draws guides on top. Returns whether something was moved.
pub fn show(ui: &mut Ui, rect: Rect, camera: &mut Camera, g: &mut Graph, stage: Stage) -> bool {
    let Stage { focus, domain, at, meshes, transform } = stage;
    let hit = ui.interact(rect, ui.scope_id().with("view"), Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    let mut moving = transform.is_some();
    if let Some(t) = transform {
        if !t.update(ui, &Lens { camera, rect }, g, at) {
            *transform = None;
        }
    } else {
        moving = focus.is_some_and(|id| handles(ui, &painter, &Lens { camera, rect }, g, id, at, meshes));
        if !moving {
            navigate(ui, &hit, rect, camera);
        }
    }
    let lens = Lens { camera, rect };
    if let Some(d) = domain {
        let (o, e) = (d.origin(), d.extent());
        boxed(&lens, &painter, o + e * 0.5, e, Mat3::IDENTITY, Stroke::new(1.0, Color32::from_white_alpha(22)));
    }
    if let Some(id) = focus {
        outline(&lens, &painter, g, id, at, meshes);
    }
    moving
}

fn navigate(ui: &Ui, hit: &egui::Response, rect: Rect, c: &mut Camera) {
    let scale = c.distance * (c.fov * 0.5).tan() * 2.0 / rect.height();
    let mut orbit = egui::Vec2::ZERO;
    let mut pan = egui::Vec2::ZERO;
    let shift = ui.input(|i| i.modifiers.shift);
    let command = ui.input(|i| i.modifiers.ctrl || i.modifiers.command);
    let turns = hit.dragged_by(PointerButton::Primary) || hit.dragged_by(PointerButton::Middle);
    if turns && command {
        c.distance = (c.distance * (hit.drag_delta().y * 0.006).exp()).clamp(0.05, 5000.0);
    } else if turns && !shift {
        orbit += hit.drag_delta();
    } else if hit.dragged() {
        pan += hit.drag_delta();
    }
    if ui.input(|i| i.pointer.hover_pos()).is_some_and(|p| rect.contains(p)) && hit.contains_pointer() {
        let s = input::scroll(ui);
        if s.shift { pan += s.slide } else { orbit += s.slide }
        c.distance = (c.distance / s.zoom).clamp(0.05, 5000.0);
    }
    c.yaw -= orbit.x * 0.008;
    c.pitch = (c.pitch + orbit.y * 0.008).clamp(-1.5, 1.5);
    c.target += (c.up() * pan.y - c.right() * pan.x) * scale;
}

/// Three arrows that move whatever the node's position setting controls.
fn handles(ui: &Ui, painter: &Painter, lens: &Lens, g: &mut Graph, id: NodeId, at: Moment, meshes: &mut MeshCache) -> bool {
    let (Some(key), Some(origin)) = (place_key(g, id), anchor(g, id, at, meshes)) else { return false };
    let Some(from) = lens.point(origin) else { return false };
    let metres = lens.metres_at(origin);
    let mut busy = false;
    for (i, (axis, color)) in AXES.into_iter().enumerate() {
        // A linked axis belongs to its node, not to the mouse.
        if g.link_into(id, &format!("{key}.{}", ["x", "y", "z"][i])).is_some() {
            continue;
        }
        let Some(to) = lens.point(origin + axis * HANDLE * metres) else { continue };
        let dir = to - from;
        // Pointing straight at the camera, an arrow cannot be dragged sensibly.
        if dir.length() < HANDLE * 0.15 {
            continue;
        }
        let grip = Rect::from_center_size(to, vec2(20.0, 20.0));
        let hit = ui.interact(grip.intersect(lens.rect), Id::unique(("move", id, i)), Sense::drag()).on_hover_cursor(CursorIcon::Grab);
        let lit = hit.hovered() || hit.dragged();
        let stroke = Stroke::new(if lit { 3.0 } else { 2.0 }, color);
        painter.line_segment([from, to], stroke);
        painter.circle_filled(to, if lit { 6.5 } else { 5.0 }, color);
        if hit.dragged() {
            busy = true;
            let d = hit.drag_delta().dot(dir) / dir.length_sq() * HANDLE * metres;
            let channel = format!("{key}.{}", ["x", "y", "z"][i]);
            g.put(id, &channel, g.number(id, &channel, at) + d, at.number().round() as i32);
        }
    }
    painter.circle_filled(from, 3.0, theme::TEXT);
    busy
}

fn vector(g: &Graph, id: NodeId, key: &str, at: Moment) -> Vec3 {
    Vec3::from(["x", "y", "z"].map(|a| g.number(id, &format!("{key}.{a}"), at)))
}

fn boxed(lens: &Lens, painter: &Painter, centre: Vec3, size: Vec3, m: Mat3, stroke: Stroke) {
    let corner = |i: usize| {
        let s = Vec3::new((i & 1) as f32, (i >> 1 & 1) as f32, (i >> 2) as f32) - 0.5;
        centre + m * (s * size)
    };
    for a in 0..8usize {
        for bit in [1, 2, 4] {
            if a & bit == 0 {
                lens.line(painter, corner(a), corner(a | bit), stroke);
            }
        }
    }
}

/// The selected node's shape, drawn even when fluid or an object hides it.
fn outline(lens: &Lens, painter: &Painter, g: &Graph, id: NodeId, at: Moment, meshes: &mut MeshCache) {
    let stroke = Stroke::new(1.5, theme::ACCENT.gamma_multiply(0.8));
    let n = |k: &str| g.number(id, k, at);
    let v = |k: &str| vector(g, id, k, at);
    let spun = || turned(v("rot"));
    match g.nodes[&id].kind {
        NodeType::Sphere => {
            let (p, m, s) = (v("pos"), spun(), v("stretch") * n("radius"));
            let (x, y, z) = (m.x_axis * s.x, m.y_axis * s.y, m.z_axis * s.z);
            lens.ring(painter, p, x, y, stroke);
            lens.ring(painter, p, y, z, stroke);
            lens.ring(painter, p, x, z, stroke);
        }
        NodeType::Box => boxed(lens, painter, v("pos"), v("size"), spun(), stroke),
        NodeType::Mesh => boxed(lens, painter, v("pos"), Vec3::splat(n("scale")), spun(), stroke),
        NodeType::BlenderObject => {
            let Value::Text(path) = g.value(id, "file") else { return };
            let Ok(clip) = meshes.clip(&path) else { return };
            let (tris, _) = clip.pose(at.time);
            let (p, m, s) = (v("pos"), spun(), n("scale"));
            // Heavy models are thinned out. It only has to show where the object is.
            let thin = Stroke::new(1.0, theme::ACCENT.gamma_multiply(0.35));
            for t in tris.iter().step_by(tris.len() / 3000 + 1) {
                let t = t.map(|c| p + m * (c * s));
                lens.line(painter, t[0], t[1], thin);
                lens.line(painter, t[1], t[2], thin);
            }
        }
        NodeType::Cylinder => {
            let (p, m, r, h) = (v("pos"), spun(), n("radius"), n("height") * 0.5);
            for end in [-h, h] {
                lens.ring(painter, p + m.z_axis * end, m.x_axis * r, m.y_axis * r, stroke);
            }
            for side in [m.x_axis, -m.x_axis, m.y_axis, -m.y_axis] {
                lens.line(painter, p + side * r - m.z_axis * h, p + side * r + m.z_axis * h, stroke);
            }
        }
        NodeType::Torus => {
            let (p, m) = (v("pos"), spun());
            for r in [n("radius") - n("thickness"), n("radius") + n("thickness")] {
                lens.ring(painter, p, m.x_axis * r, m.y_axis * r, stroke);
            }
        }
        NodeType::Vortex => {
            let axis = v("axis").try_normalize().unwrap_or(Vec3::Z);
            let (u, w) = axis.any_orthonormal_pair();
            lens.ring(painter, v("pos"), u * n("radius"), w * n("radius"), stroke);
            lens.line(painter, v("pos") - axis * n("radius"), v("pos") + axis * n("radius"), stroke);
        }
        NodeType::Attractor => {
            let r = n("radius");
            lens.ring(painter, v("pos"), Vec3::X * r, Vec3::Y * r, stroke);
            lens.ring(painter, v("pos"), Vec3::X * r, Vec3::Z * r, stroke);
        }
        _ => {}
    }
}

/// Bottom-left hint of which way is which.
pub fn compass(painter: &Painter, rect: Rect, c: &Camera) {
    let o = pos2(rect.left() + 34.0, rect.bottom() - 34.0);
    let mut axes = AXES.map(|(a, color)| (a.dot(c.forward()), vec2(a.dot(c.right()), -a.dot(c.up())) * 20.0, color));
    axes.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (depth, d, color) in axes {
        let color = if depth > 0.2 { color.gamma_multiply(0.5) } else { color };
        painter.line_segment([o, o + d], Stroke::new(2.0, color));
        painter.circle_filled(o + d, 3.0, color);
    }
}
