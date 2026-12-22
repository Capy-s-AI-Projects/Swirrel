//! Colours and type. One accent, quiet greys everywhere else.

use crate::graph::Socket;
use eframe::egui::{self, Color32, CornerRadius, FontFamily, FontId, Stroke, TextStyle, vec2};

pub const ACCENT: Color32 = Color32::from_rgb(255, 138, 61);
pub const BACK: Color32 = Color32::from_rgb(20, 20, 22);
pub const PANEL: Color32 = Color32::from_rgb(27, 27, 30);
pub const NODE: Color32 = Color32::from_rgb(38, 38, 42);
pub const FIELD: Color32 = Color32::from_rgb(44, 44, 49);
pub const LINE: Color32 = Color32::from_rgb(50, 50, 55);
pub const TEXT: Color32 = Color32::from_rgb(222, 222, 226);
pub const MUTED: Color32 = Color32::from_rgb(140, 140, 148);
/// Blender's colours for animation: the playhead, picked keys, keyed settings.
pub const PLAYHEAD: Color32 = Color32::from_rgb(71, 114, 179);
pub const PICKED: Color32 = Color32::from_rgb(255, 190, 50);
pub const ANIMATED: Color32 = Color32::from_rgb(62, 104, 42);
pub const KEYED: Color32 = Color32::from_rgb(138, 122, 34);
pub const WARN: Color32 = Color32::from_rgb(240, 190, 80);

pub fn socket(s: Socket) -> Color32 {
    match s {
        Socket::Shape => Color32::from_rgb(120, 170, 235),
        Socket::Source => ACCENT,
        Socket::Force => Color32::from_rgb(180, 140, 235),
        Socket::Fluid => Color32::from_rgb(90, 205, 195),
        Socket::Look => Color32::from_rgb(235, 120, 160),
        Socket::Number => Color32::from_rgb(160, 160, 168),
    }
}

pub fn medium(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("medium".into()))
}

pub fn apply(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    for (name, bytes) in [
        ("inter", &include_bytes!("../../assets/Inter-Regular.ttf")[..]),
        ("inter-medium", &include_bytes!("../../assets/Inter-Medium.ttf")[..]),
    ] {
        fonts.font_data.insert(name.into(), egui::FontData::from_static(bytes).into());
    }
    let fallback = fonts.families[&FontFamily::Proportional].clone();
    fonts.families.get_mut(&FontFamily::Proportional).unwrap().insert(0, "inter".into());
    fonts
        .families
        .insert(FontFamily::Name("medium".into()), [vec!["inter-medium".to_string()], fallback].concat());
    ctx.set_fonts(fonts);

    ctx.set_theme(egui::Theme::Dark);
    ctx.all_styles_mut(|s| {
        s.text_styles = [
            (TextStyle::Heading, medium(15.0)),
            (TextStyle::Body, FontId::proportional(12.5)),
            (TextStyle::Button, FontId::proportional(12.5)),
            (TextStyle::Small, FontId::proportional(11.0)),
            (TextStyle::Monospace, FontId::monospace(12.0)),
        ]
        .into();
        s.spacing.item_spacing = vec2(8.0, 6.0);
        s.spacing.button_padding = vec2(8.0, 3.0);
        s.spacing.interact_size = vec2(36.0, 22.0);
        s.interaction.selectable_labels = false;
        let v = &mut s.visuals;
        v.panel_fill = PANEL;
        v.window_fill = PANEL;
        v.window_stroke = Stroke::new(1.0, LINE);
        v.window_corner_radius = CornerRadius::same(8);
        v.menu_corner_radius = CornerRadius::same(8);
        v.extreme_bg_color = BACK;
        v.selection.bg_fill = ACCENT.gamma_multiply(0.35);
        v.selection.stroke = Stroke::new(1.0, ACCENT);
        v.hyperlink_color = ACCENT;
        v.warn_fg_color = WARN;
        for (w, fill) in [
            (&mut v.widgets.noninteractive, PANEL),
            (&mut v.widgets.inactive, FIELD),
            (&mut v.widgets.hovered, Color32::from_rgb(56, 56, 62)),
            (&mut v.widgets.active, Color32::from_rgb(66, 66, 73)),
            (&mut v.widgets.open, FIELD),
        ] {
            w.bg_fill = fill;
            w.weak_bg_fill = fill;
            w.bg_stroke = Stroke::NONE;
            w.fg_stroke = Stroke::new(1.0, TEXT);
            w.corner_radius = CornerRadius::same(5);
            w.expansion = 0.0;
        }
        v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, LINE);
        v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT);
    });
}
