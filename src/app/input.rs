//! Scrolling that means the right thing for the device: a mouse wheel zooms, a trackpad moves.

use eframe::egui::{Event, MouseWheelUnit, Ui, Vec2, vec2};

#[derive(Default)]
pub struct Scroll {
    /// Trackpad movement in points.
    pub slide: Vec2,
    /// Zoom factor from the wheel or a pinch. 1 is none.
    pub zoom: f32,
    pub shift: bool,
}

pub fn scroll(ui: &Ui) -> Scroll {
    ui.input(|i| {
        let mut s = Scroll { slide: Vec2::ZERO, zoom: 1.0, shift: i.modifiers.shift };
        for e in &i.raw.events {
            match e {
                Event::Zoom(z) => s.zoom *= z,
                Event::MouseWheel { unit, delta, modifiers, .. } => {
                    let along = if delta.y != 0.0 { delta.y } else { delta.x };
                    match unit {
                        MouseWheelUnit::Point if !modifiers.command => s.slide += *delta,
                        MouseWheelUnit::Point => s.zoom *= (along * 0.005).exp(),
                        // Some systems turn a shifted wheel sideways.
                        _ if modifiers.shift => s.slide += vec2(0.0, along * 40.0),
                        _ => s.zoom *= (along * 0.12).exp(),
                    }
                }
                _ => {}
            }
        }
        s.zoom = s.zoom.clamp(0.2, 5.0);
        s
    })
}
