//! The node editor.

use super::timeline::diamond;
use super::{input, theme};
use crate::graph::{Graph, Issue, Kind, Node, NodeId, NodeType, Socket};
use eframe::egui::{
    self, Align2, Color32, CursorIcon, FontId, Id, Key, Painter, PointerButton, Pos2, Rect, Sense, Stroke,
    StrokeKind, Ui, Vec2, pos2, vec2,
};
use std::collections::BTreeSet;

const WIDTH: f32 = 150.0;
const HEADER: f32 = 28.0;
const ROW: f32 = 20.0;

pub struct GraphView {
    /// Graph position shown at the panel's top left.
    pan: Vec2,
    zoom: f32,
    pub selected: BTreeSet<NodeId>,
    wire: Option<Wire>,
    /// Corner where a selection box started, in graph space.
    lasso: Option<Pos2>,
    menu: Option<Menu>,
    fit: bool,
    /// Selected nodes follow the pointer until a click, as after G in Blender.
    grab: Option<Graph>,
    /// The click that ended a grab is still going, and should do nothing else.
    settling: bool,
    /// The panel's area when last drawn.
    pub area: Rect,
}

/// A link being dragged, from an output or towards one.
#[derive(Clone, Debug)]
enum Wire {
    From(NodeId),
    Into(NodeId, String),
}

struct Menu {
    /// Where the menu opened, on screen and in the graph.
    at: Pos2,
    place: Pos2,
    search: String,
    wire: Option<Wire>,
    first: bool,
}

impl Default for GraphView {
    fn default() -> Self {
        Self { pan: Vec2::ZERO, zoom: 1.0, selected: BTreeSet::new(), wire: None, lasso: None, menu: None, fit: true, grab: None, settling: false, area: Rect::NOTHING }
    }
}

struct Row {
    key: String,
    label: String,
    socket: Socket,
}

fn rows(n: &Node) -> Vec<Row> {
    let spec = n.kind.spec();
    let fixed = spec.inputs.iter().map(|i| Row { key: i.key.into(), label: i.label.into(), socket: i.socket });
    let numbers = n.exposed.iter().map(|e| {
        let (key, axis) = e.split_once('.').unwrap_or((e, ""));
        let label = spec.params.iter().find(|p| p.key == key).map_or(key, |p| p.label);
        Row { key: e.clone(), label: format!("{label} {}", axis.to_uppercase()).trim().into(), socket: Socket::Number }
    });
    fixed.chain(numbers).collect()
}

fn node_size(n: &Node) -> Vec2 {
    let r = rows(n).len() as f32;
    vec2(WIDTH, HEADER + if r > 0.0 { r * ROW + 6.0 } else { 0.0 })
}

fn node_rect(n: &Node) -> Rect {
    Rect::from_min_size(n.pos.into(), node_size(n))
}

fn input_pos(n: &Node, row: usize) -> Pos2 {
    pos2(n.pos[0], n.pos[1] + HEADER + ROW * (row as f32 + 0.5))
}

fn output_pos(n: &Node) -> Pos2 {
    pos2(n.pos[0] + WIDTH, n.pos[1] + HEADER * 0.5)
}

/// Keeps a long object name inside its node.
fn short(name: String) -> String {
    if name.chars().count() <= 16 { name } else { name.chars().take(15).chain(['…']).collect() }
}

impl GraphView {
    /// Shows the whole graph on the next frame.
    pub fn fit(&mut self) {
        self.fit = true;
    }

    /// The one node the inspector should show.
    pub fn focus(&self) -> Option<NodeId> {
        (self.selected.len() == 1).then(|| *self.selected.first().unwrap())
    }

    pub fn open_menu(&mut self, ctx: &egui::Context) {
        let at = ctx.input(|i| i.pointer.hover_pos()).unwrap_or(ctx.content_rect().center());
        self.menu = Some(Menu { at, place: Pos2::ZERO, search: String::new(), wire: None, first: true });
    }

    pub fn select_all(&mut self, g: &Graph) {
        self.selected = g.nodes.keys().copied().collect();
    }

    pub fn grab(&mut self, g: &Graph) {
        if !self.selected.is_empty() {
            self.grab = Some(g.clone());
        }
    }

    /// Whether a grab or a menu is waiting for keys.
    pub fn busy(&self) -> bool {
        self.grab.is_some() || self.menu.is_some()
    }

    pub fn remove_selected(&mut self, g: &mut Graph) {
        for id in std::mem::take(&mut self.selected) {
            g.remove(id);
        }
    }

    pub fn duplicate(&mut self, g: &mut Graph) {
        let mut twin = std::collections::BTreeMap::new();
        for id in std::mem::take(&mut self.selected) {
            let Some(mut n) = g.nodes.get(&id).cloned() else { continue };
            let new = g.add(n.kind, [n.pos[0] + 30.0, n.pos[1] + 30.0]);
            n.pos = g.nodes[&new].pos;
            g.nodes.insert(new, n);
            twin.insert(id, new);
            self.selected.insert(new);
        }
        // Copies keep the links they arrived with, or the copied node at the other end.
        for l in g.links.clone() {
            if let Some(&to) = twin.get(&l.to) {
                g.connect(*twin.get(&l.from).unwrap_or(&l.from), to, &l.input);
            }
        }
    }

    pub fn show(&mut self, ui: &mut Ui, g: &mut Graph, issues: &[Issue]) {
        self.selected.retain(|id| g.nodes.contains_key(id));
        let rect = ui.available_rect_before_wrap();
        self.area = rect;
        self.follow(ui, g);
        self.settling &= ui.input(|i| i.pointer.any_down() || i.pointer.any_released());
        let kept = self.settling.then(|| self.selected.clone());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, theme::BACK);
        let back = ui.allocate_rect(rect, Sense::click_and_drag());

        if self.fit && rect.width() > 50.0 {
            self.fit_to(g, rect);
            self.fit = false;
        }
        self.navigate(ui, &back, rect);
        let (pan, zoom) = (self.pan, self.zoom);
        let to_screen = |p: Pos2| rect.min + (p.to_vec2() - pan) * zoom;
        let to_graph = |p: Pos2| ((p - rect.min) / zoom + pan).to_pos2();
        dots(&painter, rect, pan, zoom);

        let pointer = ui.input(|i| i.pointer.latest_pos());
        for l in &g.links {
            let (Some(a), Some(b)) = (g.nodes.get(&l.from), g.nodes.get(&l.to)) else { continue };
            let Some(row) = rows(b).iter().position(|r| r.key == l.input) else { continue };
            let color = a.kind.spec().output.map_or(theme::MUTED, theme::socket);
            curve(&painter, to_screen(output_pos(a)), to_screen(input_pos(b, row)), color.gamma_multiply(0.75), zoom);
        }

        // Nodes, then sockets on top so they win the pointer.
        let ids: Vec<NodeId> = g.nodes.keys().copied().collect();
        let mut drop_on: Option<(NodeId, Option<String>)> = None;
        for id in ids {
            let node = g.nodes[&id].clone();
            let r = node_rect(&node);
            let screen = Rect::from_min_max(to_screen(r.min), to_screen(r.max));
            let hit = ui.interact(screen.intersect(rect), Id::unique(("node", id)), Sense::click_and_drag());
            if self.grab.is_none() && (hit.clicked() || hit.drag_started_by(PointerButton::Primary)) {
                let extend = ui.input(|i| i.modifiers.shift || i.modifiers.command);
                if extend && hit.clicked() {
                    if !self.selected.remove(&id) {
                        self.selected.insert(id);
                    }
                } else if !self.selected.contains(&id) || hit.clicked() {
                    self.selected = [id].into();
                }
            }
            if hit.dragged_by(PointerButton::Primary) {
                let d = hit.drag_delta() / zoom;
                for s in &self.selected {
                    if let Some(n) = g.nodes.get_mut(s) {
                        n.pos = [n.pos[0] + d.x, n.pos[1] + d.y];
                    }
                }
            }
            let mine: Vec<&Issue> = issues.iter().filter(|i| i.node == Some(id)).collect();
            self.draw_node(&painter, &node, screen, &hit, !mine.is_empty(), self.selected.contains(&id));
            let over = pointer.is_some_and(|p| screen.expand(6.0 * zoom).contains(p));
            if over && self.wire.is_some() {
                drop_on = Some((id, None));
            }
            let mut tip = node.kind.spec().tip.to_string();
            for i in &mine {
                tip = format!("⚠ {}\n{tip}", i.text);
            }
            if self.wire.is_none() && !hit.dragged() {
                hit.on_hover_text(tip);
            }

            for (row, info) in rows(&node).iter().enumerate() {
                let p = to_screen(input_pos(&node, row));
                let hit = self.socket(ui, &painter, rect, p, info.socket, Id::unique(("in", id, &info.key)));
                painter.text(
                    p + vec2(11.0, 0.0) * zoom,
                    Align2::LEFT_CENTER,
                    &info.label,
                    FontId::proportional(11.5 * zoom),
                    theme::MUTED,
                );
                if hit.drag_started_by(PointerButton::Primary) {
                    // Pulling on a connected input picks its link up.
                    let many = g.input_socket(id, &info.key).is_some_and(|s| s.1);
                    let from = g.links.iter().rev().find(|l| l.to == id && l.input == info.key).map(|l| l.from);
                    self.wire = Some(match from {
                        Some(from) if !many || ui.input(|i| i.modifiers.alt) => {
                            g.links.retain(|l| !(l.to == id && l.input == info.key && l.from == from));
                            Wire::From(from)
                        }
                        _ => Wire::Into(id, info.key.clone()),
                    });
                }
                let row_rect = Rect::from_center_size(p, vec2(30.0, ROW) * zoom).with_max_x(screen.right());
                if self.wire.is_some() && pointer.is_some_and(|q| row_rect.contains(q)) {
                    drop_on = Some((id, Some(info.key.clone())));
                }
            }
            if let Some(out) = node.kind.spec().output {
                let hit = self.socket(ui, &painter, rect, to_screen(output_pos(&node)), out, Id::unique(("out", id)));
                if hit.drag_started_by(PointerButton::Primary) {
                    self.wire = Some(Wire::From(id));
                }
            }
        }

        self.drag_wire(ui, &painter, g, pointer, drop_on, &to_screen, &to_graph);
        self.lasso(ui, &painter, g, &back, &to_screen, &to_graph);
        if back.clicked() {
            self.selected.clear();
        }
        if (back.secondary_clicked() || back.double_clicked()) && let Some(p) = pointer {
            self.menu = Some(Menu { at: p, place: to_graph(p), search: String::new(), wire: None, first: true });
        }
        if let Some(m) = &mut self.menu && m.place == Pos2::ZERO {
            m.place = if rect.contains(m.at) { to_graph(m.at) } else { to_graph(rect.center()) };
        }
        if let Some(kept) = kept {
            self.selected = kept;
            (self.menu, self.lasso) = (None, None);
        }
        self.add_menu(ui, g);
    }

    fn follow(&mut self, ui: &Ui, g: &mut Graph) {
        let Some(before) = &self.grab else { return };
        let (d, keep, cancel) = ui.input(|i| {
            let click = |b| i.pointer.button_pressed(b);
            (i.pointer.delta(), click(PointerButton::Primary) || i.key_pressed(Key::Enter), click(PointerButton::Secondary) || i.key_pressed(Key::Escape))
        });
        if cancel {
            *g = before.clone();
        } else {
            for s in &self.selected {
                if let Some(n) = g.nodes.get_mut(s) {
                    n.pos = [n.pos[0] + d.x / self.zoom, n.pos[1] + d.y / self.zoom];
                }
            }
        }
        if keep || cancel {
            self.grab = None;
            self.settling = true;
        }
    }

    fn fit_to(&mut self, g: &Graph, rect: Rect) {
        let all = g.nodes.values().map(node_rect).reduce(|a, b| a.union(b)).unwrap_or(Rect::ZERO).expand(30.0);
        self.zoom = (rect.width() / all.width()).min(rect.height() / all.height()).clamp(0.4, 1.0);
        self.pan = all.center().to_vec2() - rect.size() * 0.5 / self.zoom;
    }

    fn navigate(&mut self, ui: &Ui, back: &egui::Response, rect: Rect) {
        let by = |b| back.dragged_by(b);
        let space = ui.input(|i| i.modifiers.alt);
        if by(PointerButton::Middle) || by(PointerButton::Secondary) || (by(PointerButton::Primary) && space) {
            self.pan -= back.drag_delta() / self.zoom;
        }
        if let Some(p) = ui.input(|i| i.pointer.hover_pos()).filter(|p| rect.contains(*p) && self.menu.is_none()) {
            let s = input::scroll(ui);
            self.pan -= s.slide / self.zoom;
            let under = (p - rect.min) / self.zoom + self.pan;
            self.zoom = (self.zoom * s.zoom).clamp(0.3, 2.5);
            self.pan = under - (p - rect.min) / self.zoom;
        }
    }

    fn draw_node(&self, painter: &Painter, n: &Node, r: Rect, hit: &egui::Response, issue: bool, selected: bool) {
        let z = self.zoom;
        painter.rect_filled(r, 6.0 * z, theme::NODE);
        let edge = if selected {
            Stroke::new(1.5, theme::ACCENT)
        } else if hit.hovered() {
            Stroke::new(1.0, theme::MUTED.gamma_multiply(0.6))
        } else {
            Stroke::new(1.0, theme::LINE)
        };
        painter.rect_stroke(r, 6.0 * z, edge, StrokeKind::Inside);
        painter.text(r.min + vec2(12.0, HEADER * 0.5) * z, Align2::LEFT_CENTER, short(n.title()), theme::medium(12.5 * z), theme::TEXT);
        if !n.keys.is_empty() {
            diamond(painter, pos2(r.right() - (if issue { 34.0 } else { 18.0 }) * z, r.top() + HEADER * 0.5 * z), 4.5 * z, theme::PICKED, true);
        }
        if issue {
            painter.circle_filled(pos2(r.right() - 18.0 * z, r.top() + HEADER * 0.5 * z), 3.5 * z, theme::WARN);
        }
    }

    fn socket(&self, ui: &Ui, painter: &Painter, clip: Rect, p: Pos2, s: Socket, id: Id) -> egui::Response {
        let area = Rect::from_center_size(p, Vec2::splat(18.0 * self.zoom.max(0.7))).intersect(clip);
        let hit = ui.interact(area, id, Sense::click_and_drag()).on_hover_cursor(CursorIcon::Crosshair);
        let r = if hit.hovered() || hit.dragged() { 6.0 } else { 4.5 };
        painter.circle(p, r * self.zoom, theme::socket(s), Stroke::new(1.5, theme::BACK));
        hit
    }

    #[allow(clippy::too_many_arguments)]
    fn drag_wire(
        &mut self,
        ui: &Ui,
        painter: &Painter,
        g: &mut Graph,
        pointer: Option<Pos2>,
        drop_on: Option<(NodeId, Option<String>)>,
        to_screen: &impl Fn(Pos2) -> Pos2,
        to_graph: &impl Fn(Pos2) -> Pos2,
    ) {
        let (Some(wire), Some(p)) = (self.wire.clone(), pointer) else { return };
        let target = drop_on.and_then(|(id, key)| resolve(g, &wire, id, key));
        match &wire {
            Wire::From(from) => {
                let Some(n) = g.nodes.get(from) else {
                    self.wire = None;
                    return;
                };
                let end = target.as_ref().and_then(|(_, to, key)| {
                    let n = &g.nodes[to];
                    rows(n).iter().position(|r| &r.key == key).map(|row| to_screen(input_pos(n, row)))
                });
                curve(painter, to_screen(output_pos(n)), end.unwrap_or(p), n.kind.spec().output.map_or(theme::MUTED, theme::socket), self.zoom);
            }
            Wire::Into(to, key) => {
                let Some(n) = g.nodes.get(to) else {
                    self.wire = None;
                    return;
                };
                let row = rows(n).iter().position(|r| &r.key == key).unwrap_or(0);
                let start = target.as_ref().map_or(p, |(from, _, _)| to_screen(output_pos(&g.nodes[from])));
                let color = g.input_socket(*to, key).map_or(theme::MUTED, |s| theme::socket(s.0));
                curve(painter, start, to_screen(input_pos(n, row)), color, self.zoom);
            }
        }
        if ui.input(|i| i.pointer.any_released()) {
            self.wire = None;
            if let Some((from, to, key)) = target {
                g.connect(from, to, &key);
            } else if painter.clip_rect().contains(p) && !g.nodes.values().any(|n| node_rect(n).contains(to_graph(p))) {
                // Dropping on nothing offers nodes that would fit.
                self.menu = Some(Menu { at: p, place: to_graph(p), search: String::new(), wire: Some(wire), first: true });
            }
        }
    }

    fn lasso(
        &mut self,
        ui: &Ui,
        painter: &Painter,
        g: &Graph,
        back: &egui::Response,
        to_screen: &impl Fn(Pos2) -> Pos2,
        to_graph: &impl Fn(Pos2) -> Pos2,
    ) {
        let Some(p) = back.interact_pointer_pos() else {
            self.lasso = None;
            return;
        };
        if back.drag_started_by(PointerButton::Primary) && !ui.input(|i| i.modifiers.alt) {
            self.lasso = Some(to_graph(p));
        }
        if let Some(start) = self.lasso {
            let area = Rect::from_two_pos(start, to_graph(p));
            self.selected = g.nodes.iter().filter(|(_, n)| node_rect(n).intersects(area)).map(|(id, _)| *id).collect();
            let r = Rect::from_two_pos(to_screen(start), p);
            painter.rect(r, 2.0, theme::ACCENT.gamma_multiply(0.08), Stroke::new(1.0, theme::ACCENT.gamma_multiply(0.6)), StrokeKind::Inside);
        }
    }

    fn add_menu(&mut self, ui: &Ui, g: &mut Graph) {
        let Some(menu) = &mut self.menu else { return };
        let mut chosen = None;
        let area = egui::Area::new(Id::unique("add node")).order(egui::Order::Foreground).fixed_pos(menu.at).constrain(true);
        let shown = area.show(ui.ctx(), |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| {
                ui.set_width(190.0);
                let edit = ui.add(egui::TextEdit::singleline(&mut menu.search).hint_text("Add a node").desired_width(f32::INFINITY));
                if menu.first {
                    edit.request_focus();
                }
                let enter = ui.input(|i| i.key_pressed(Key::Enter));
                let query = menu.search.to_lowercase();
                egui::ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
                    let mut group = "";
                    for t in NodeType::ALL {
                        let spec = t.spec();
                        let fits = match &menu.wire {
                            None => true,
                            Some(w) => plug(g, w, t).is_some(),
                        };
                        let found = query.is_empty() || spec.title.to_lowercase().contains(&query) || spec.group.to_lowercase().contains(&query);
                        if !fits || !found {
                            continue;
                        }
                        if spec.group != group {
                            group = spec.group;
                            ui.add_space(2.0);
                            ui.label(egui::RichText::new(group).small().color(theme::MUTED));
                        }
                        let b = egui::Button::new(spec.title).frame_when_inactive(false).min_size(vec2(ui.available_width(), 20.0));
                        if ui.add(b).on_hover_text(spec.tip).clicked() || (enter && chosen.is_none()) {
                            chosen = Some(t);
                        }
                    }
                });
            });
        });
        let outside = ui.input(|i| i.pointer.any_pressed() && i.pointer.interact_pos().is_some_and(|p| !shown.response.rect.contains(p)));
        let close = chosen.is_some() || ui.input(|i| i.key_pressed(Key::Escape)) || (outside && !menu.first);
        menu.first = false;
        if let Some(t) = chosen {
            let (place, wire) = (menu.place, menu.wire.clone());
            let id = add_node(g, t, place, wire);
            self.selected = [id].into();
        }
        if close {
            self.menu = None;
        }
    }
}

/// Which input of a new `t` node, or which output, a loose wire would go to.
fn plug(g: &Graph, wire: &Wire, t: NodeType) -> Option<String> {
    let spec = t.spec();
    match wire {
        Wire::From(from) => {
            let out = g.nodes.get(from)?.kind.spec().output?;
            if out == Socket::Number {
                let p = spec.params.iter().find(|p| matches!(p.kind, Kind::Float { .. } | Kind::Int { .. }))?;
                return (spec.output == Some(Socket::Number)).then(|| p.key.into());
            }
            spec.inputs.iter().find(|i| i.socket == out).map(|i| i.key.into())
        }
        Wire::Into(to, key) => (spec.output == g.input_socket(*to, key).map(|s| s.0)).then(String::new),
    }
}

fn add_node(g: &mut Graph, t: NodeType, place: Pos2, wire: Option<Wire>) -> NodeId {
    let id = g.add(t, [place.x, place.y - HEADER * 0.5]);
    if matches!(t, NodeType::Gas | NodeType::Liquid) {
        g.set(id, "fit", crate::graph::Value::Bool(true));
    }
    if t == NodeType::GasLook {
        // Left at none for older projects, which should look as they did.
        g.set(id, "contrast", crate::graph::Value::Float(0.4));
        g.set(id, "detail", crate::graph::Value::Float(0.5));
    }
    match wire {
        Some(Wire::From(from)) => {
            if let Some(key) = plug(g, &Wire::From(from), t) {
                if g.input_socket(id, &key).is_none() {
                    g.toggle_exposed(id, &key);
                }
                g.connect(from, id, &key);
            }
        }
        Some(Wire::Into(to, key)) => {
            g.nodes.get_mut(&id).unwrap().pos[0] -= WIDTH;
            g.connect(id, to, &key);
        }
        None => {}
    }
    id
}

/// Turns a drop into a link, choosing the first fitting input when the drop was on the node itself.
fn resolve(g: &Graph, wire: &Wire, id: NodeId, key: Option<String>) -> Option<(NodeId, NodeId, String)> {
    match wire {
        Wire::From(from) => {
            let ok = |k: &str| g.can_connect(*from, id, k);
            let key = key.filter(|k| ok(k)).or_else(|| rows(&g.nodes[&id]).into_iter().map(|r| r.key).find(|k| ok(k)))?;
            Some((*from, id, key))
        }
        Wire::Into(to, key) => g.can_connect(id, *to, key).then(|| (id, *to, key.clone())),
    }
}

fn curve(painter: &Painter, a: Pos2, b: Pos2, color: Color32, zoom: f32) {
    let bend = vec2(((b.x - a.x).abs() * 0.5).clamp(20.0 * zoom, 120.0 * zoom), 0.0);
    painter.add(egui::epaint::CubicBezierShape::from_points_stroke(
        [a, a + bend, b - bend, b],
        false,
        Color32::TRANSPARENT,
        Stroke::new(2.0 * zoom.max(0.6), color),
    ));
}

fn dots(painter: &Painter, rect: Rect, pan: Vec2, zoom: f32) {
    let gap = 24.0 * zoom;
    if gap < 9.0 {
        return;
    }
    let start = vec2((-pan.x * zoom).rem_euclid(gap), (-pan.y * zoom).rem_euclid(gap));
    let mut y = rect.top() + start.y;
    while y < rect.bottom() {
        let mut x = rect.left() + start.x;
        while x < rect.right() {
            painter.circle_filled(pos2(x, y), 0.8, theme::LINE);
            x += gap;
        }
        y += gap;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dropped_wires_find_a_home() {
        let mut g = Graph::default();
        let ball = g.add(NodeType::Sphere, [0.0; 2]);
        // From a shape into empty space: an emitter fits and is linked.
        let em = add_node(&mut g, NodeType::Emitter, pos2(300.0, 0.0), Some(Wire::From(ball)));
        assert_eq!(g.link_into(em, "shape"), Some(ball));
        assert!(plug(&g, &Wire::From(ball), NodeType::Wind).is_none());
        // Pulling out of an input offers nodes that could feed it.
        let gas = g.add(NodeType::Gas, [600.0, 0.0]);
        let wind = add_node(&mut g, NodeType::Wind, pos2(0.0, 200.0), Some(Wire::Into(gas, "forces".into())));
        assert_eq!(g.link_into(gas, "forces"), Some(wind));
        // Dropping an emitter anywhere on a solver finds Sources.
        assert_eq!(resolve(&g, &Wire::From(em), gas, None), Some((em, gas, "sources".into())));
        // Number wires expose what they connect to.
        let n = g.add(NodeType::Number, [0.0; 2]);
        let m = add_node(&mut g, NodeType::Math, pos2(100.0, 0.0), Some(Wire::From(n)));
        assert_eq!(g.link_into(m, "a"), Some(n));
    }

    #[test]
    fn duplicates_keep_their_links() {
        let mut g = crate::presets::load("Campfire").unwrap().graph;
        let em = *g.nodes.iter().find(|(_, n)| n.kind == NodeType::Emitter).unwrap().0;
        let shape = g.link_into(em, "shape").unwrap();
        let mut v = GraphView { selected: [em, shape].into(), ..Default::default() };
        v.duplicate(&mut g);
        let copy = *v.selected.iter().find(|id| g.nodes[id].kind == NodeType::Emitter).unwrap();
        let from = g.link_into(copy, "shape").unwrap();
        assert!(from != shape && v.selected.contains(&from));
    }
}
