//! The timeline: scrubbing, cached frames and keyframes, laid out as in Blender.

use super::theme;
use crate::graph::{Graph, NodeId};
use crate::keys::{self, Ease};
use eframe::egui::{self, Align2, Color32, FontId, Id, Pos2, Rect, Sense, Stroke, Ui, pos2, vec2};
use std::collections::{BTreeMap, BTreeSet};

type Pick = (NodeId, String, i32);

#[derive(Default)]
pub struct Timeline {
    pub picked: BTreeSet<Pick>,
    /// How many frames the picked keys are being dragged by.
    slide: Option<f32>,
    /// A press that began on a key but moved off it before the frame that saw it.
    flick: bool,
}

/// Every keyed frame of the selected nodes, or of all nodes when the selection has none.
fn keyed(g: &Graph, selected: &BTreeSet<NodeId>) -> BTreeMap<i32, Vec<Pick>> {
    let collect = |all: bool| {
        let mut out: BTreeMap<i32, Vec<Pick>> = BTreeMap::new();
        for (id, n) in g.nodes.iter().filter(|(id, _)| all || selected.contains(id)) {
            for (c, k) in &n.keys {
                k.iter().for_each(|k| out.entry(k.frame).or_default().push((*id, c.clone(), k.frame)));
            }
        }
        out
    };
    let mine = collect(false);
    if mine.is_empty() { collect(true) } else { mine }
}

/// The closest keyed frame before or after this one.
pub fn neighbour(g: &Graph, selected: &BTreeSet<NodeId>, frame: u32, forward: bool) -> Option<u32> {
    let k = keyed(g, selected);
    let f = frame as i32;
    let next = if forward { k.range(f + 1..).next() } else { k.range(..f).next_back() };
    next.map(|(f, _)| (*f).max(1) as u32)
}

pub struct Show<'a> {
    pub frame: u32,
    pub last: u32,
    /// Frames up to this one can be shown at once. 0 for none.
    pub ready: u32,
    pub selected: &'a BTreeSet<NodeId>,
}

impl Timeline {
    /// Returns the frame the person asked for, if they scrubbed.
    pub fn show(&mut self, ui: &mut Ui, g: &mut Graph, s: Show) -> Option<u32> {
        let rect = ui.available_rect_before_wrap();
        let back = ui.allocate_rect(rect, Sense::click_and_drag());
        let p = ui.painter_at(rect);
        p.rect_filled(rect, 0.0, theme::BACK);
        let area = rect.shrink2(vec2(22.0, 0.0));
        let per = area.width() / (s.last.max(2) - 1) as f32;
        let x = |f: f32| area.left() + (f - 1.0) * per;
        let ruler = Rect::from_min_max(rect.min, pos2(rect.right(), rect.top() + 18.0));
        p.rect_filled(ruler, 0.0, theme::PANEL);

        let gap = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000].into_iter().find(|&g| g as f32 * per >= 46.0).unwrap_or(50000);
        for f in (0..=s.last).step_by(gap).filter(|f| *f >= 1) {
            let at = x(f as f32);
            p.line_segment([pos2(at, ruler.bottom()), pos2(at, rect.bottom())], Stroke::new(1.0, theme::LINE.gamma_multiply(0.7)));
            if (at - x(s.frame as f32)).abs() < 24.0 {
                continue;
            }
            p.text(pos2(at, ruler.center().y), Align2::CENTER_CENTER, f, FontId::proportional(10.5), theme::MUTED);
        }
        if s.ready > 0 {
            let bar = Rect::from_x_y_ranges(area.left()..=x(s.ready as f32 + 0.5).min(area.right()), rect.bottom() - 3.0..=rect.bottom());
            p.rect_filled(bar, 0.0, theme::ACCENT.gamma_multiply(0.55));
        }

        let head = x(s.frame as f32);
        p.line_segment([pos2(head, ruler.center().y), pos2(head, rect.bottom())], Stroke::new(1.5, theme::PLAYHEAD));

        let keys = keyed(g, s.selected);
        self.picked.retain(|k| g.nodes.get(&k.0).and_then(|n| n.keys.get(&k.1)).is_some_and(|l| l.iter().any(|l| l.frame == k.2)));
        let lane = (ruler.bottom() + rect.bottom() - 3.0) * 0.5;
        let extend = ui.input(|i| i.modifiers.shift);
        let mut ease = None;
        let mut remove = false;
        let mut dropped = false;
        // Where the button went down, which on a slow frame is not where the pointer is now.
        let press = ui.input(|i| i.pointer.press_origin());
        let along = |ui: &Ui| ui.input(|i| Some((i.pointer.latest_pos()?.x - i.pointer.press_origin()?.x) / per));
        if back.drag_started_by(egui::PointerButton::Primary) || (back.is_pointer_button_down_on() && ui.input(|i| i.pointer.primary_pressed())) {
            let near = |f: &i32| press.is_some_and(|q| (q.x - x(*f as f32)).abs() <= 7.0 && (q.y - lane).abs() <= 9.0);
            if let Some((_, list)) = keys.iter().find(|(f, _)| near(f)) {
                self.flick = true;
                if !list.iter().any(|k| self.picked.contains(k)) {
                    if !extend {
                        self.picked.clear();
                    }
                    self.picked.extend(list.iter().cloned());
                }
            }
        }
        if self.flick {
            if ui.input(|i| i.pointer.primary_down()) {
                self.slide = along(ui);
            } else {
                dropped = true;
            }
        }
        for (f, list) in &keys {
            let on = list.iter().any(|k| self.picked.contains(k));
            let shift = if on { self.slide.unwrap_or(0.0).round() } else { 0.0 };
            let at = pos2(x(*f as f32 + shift), lane);
            let hit = ui.interact(Rect::from_center_size(at, vec2(14.0, 18.0)).intersect(rect), Id::unique(("key", f)), Sense::click_and_drag());
            if (hit.clicked() || hit.secondary_clicked() || hit.drag_started()) && !(on && !hit.clicked()) {
                if !extend {
                    self.picked.clear();
                }
                if on && extend {
                    list.iter().for_each(|k| {
                        self.picked.remove(k);
                    });
                } else {
                    self.picked.extend(list.iter().cloned());
                }
            }
            if hit.dragged() {
                self.slide = along(ui).or(self.slide);
            }
            dropped |= hit.drag_stopped();
            diamond(&p, at, 5.5, if on { theme::PICKED } else { Color32::from_gray(190) }, true);
            let frame = *f + shift as i32;
            hit.clone().on_hover_text(format!("Frame {frame}. Drag to move, right-click for more"));
            hit.context_menu(|ui| {
                for (text, e) in [("Bezier", Ease::Bezier), ("Linear", Ease::Linear), ("Constant", Ease::Constant)] {
                    let current = self.picked.iter().all(|(id, c, f)| g.nodes[id].keys[c].iter().any(|k| k.frame == *f && k.ease == e));
                    if ui.selectable_label(current, text).clicked() {
                        ease = Some(e);
                        ui.close();
                    }
                }
                ui.separator();
                if ui.button("Delete").clicked() {
                    remove = true;
                    ui.close();
                }
            });
        }
        if let Some(e) = ease {
            self.change(g, |k| k.ease = e);
        }
        if remove {
            self.remove(g);
        }
        if dropped {
            let by = self.slide.take().unwrap_or(0.0).round() as i32;
            self.shift(g, by);
        }

        // The playhead's label goes over everything.
        let label = p.layout_no_wrap(s.frame.to_string(), theme::medium(11.0), Color32::WHITE);
        let tag = Rect::from_center_size(pos2(head, ruler.center().y), vec2(label.size().x.max(16.0) + 10.0, 16.0));
        p.rect_filled(tag, 4.0, theme::PLAYHEAD);
        p.galley(tag.center() - label.size() * 0.5, label, Color32::WHITE);

        if std::mem::take(&mut self.flick) {
            self.flick = !dropped;
            return None;
        }
        if back.clicked() {
            self.picked.clear();
        }
        let to = back.interact_pointer_pos().filter(|_| back.dragged() || back.is_pointer_button_down_on() || back.clicked())?;
        Some((((to.x - area.left()) / per).round() + 1.0).clamp(1.0, s.last as f32) as u32)
    }

    fn change(&self, g: &mut Graph, f: impl Fn(&mut keys::Key)) {
        for (id, c, frame) in &self.picked {
            if let Some(k) = g.nodes.get_mut(id).and_then(|n| n.keys.get_mut(c)).and_then(|l| l.iter_mut().find(|k| k.frame == *frame)) {
                f(k);
            }
        }
    }

    /// Moves the picked keys. One that lands on another replaces it.
    fn shift(&mut self, g: &mut Graph, by: i32) {
        let first = self.picked.iter().map(|k| k.2).min().unwrap_or(1);
        let by = by.max(1 - first);
        let mut moving: Vec<(NodeId, String, keys::Key)> = vec![];
        for (id, c, frame) in &self.picked {
            if let Some(l) = g.nodes.get_mut(id).and_then(|n| n.keys.get_mut(c)) && let Some(i) = l.iter().position(|k| k.frame == *frame) {
                moving.push((*id, c.clone(), l.remove(i)));
            }
        }
        self.picked.clear();
        for (id, c, mut k) in moving {
            k.frame += by;
            let l = g.nodes.get_mut(&id).unwrap().keys.get_mut(&c).unwrap();
            l.push(k);
            keys::tidy(l);
            self.picked.insert((id, c, k.frame));
        }
    }

    /// Deletes the picked keys. A setting that loses its last key keeps that key's value.
    pub fn remove(&mut self, g: &mut Graph) {
        for (id, c, frame) in std::mem::take(&mut self.picked) {
            let Some(l) = g.nodes.get_mut(&id).and_then(|n| n.keys.get_mut(&c)) else { continue };
            let last = l.first().map_or(0.0, |k| k.value);
            l.retain(|k| k.frame != frame);
            if l.is_empty() {
                g.nodes.get_mut(&id).unwrap().keys.remove(&c);
                g.put(id, &c, last, 0);
            }
        }
    }
}

/// A key's mark. Hollow means the setting is animated but has no key here.
pub fn diamond(p: &egui::Painter, c: Pos2, r: f32, color: Color32, full: bool) {
    let points = vec![c - vec2(0.0, r), c + vec2(r, 0.0), c + vec2(0.0, r), c - vec2(r, 0.0)];
    let shape = if full {
        egui::Shape::convex_polygon(points, color, Stroke::new(1.0, theme::BACK))
    } else {
        egui::Shape::closed_line(points, Stroke::new(1.2, color))
    };
    p.add(shape);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{NodeType, Value};

    #[test]
    fn keys_can_be_moved_and_removed() {
        let mut g = Graph::default();
        let n = g.add(NodeType::Number, [0.0; 2]);
        let list = &mut g.nodes.get_mut(&n).unwrap().keys.entry("value".into()).or_default();
        for (f, v) in [(1, 0.0), (10, 5.0), (20, 9.0)] {
            keys::insert(list, f, v);
        }
        let frames = |g: &Graph| g.nodes[&n].keys.get("value").map_or(vec![], |k| k.iter().map(|k| k.frame).collect());
        assert_eq!(neighbour(&g, &[].into(), 10, true), Some(20));
        assert_eq!(neighbour(&g, &[].into(), 10, false), Some(1));
        let mut t = Timeline { picked: [(n, "value".into(), 10)].into(), ..Default::default() };
        t.shift(&mut g, 10);
        assert_eq!(frames(&g), [1, 20]);
        assert_eq!(g.nodes[&n].keys["value"][1].value, 5.0);
        // Nothing can be dragged to before the first frame.
        t.shift(&mut g, -50);
        assert_eq!(frames(&g), [1]);
        t.remove(&mut g);
        assert!(frames(&g).is_empty());
        assert_eq!(g.value(n, "value"), Value::Float(5.0));
    }
}
