//! The folder Blender drops objects into. New files join the project on their own.

use eframe::egui;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration, SystemTime};

/// Where Swirrel and its Blender add-on leave things for each other. Both must agree on it.
pub fn home() -> PathBuf {
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from).unwrap_or_default();
    home.join("Swirrel Exports")
}

pub fn folder() -> PathBuf {
    home().join("From Blender")
}

pub fn is_object(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == "swirmesh")
}

fn list() -> HashMap<PathBuf, SystemTime> {
    let files = std::fs::read_dir(folder()).into_iter().flatten().flatten();
    files.filter(|f| is_object(&f.path())).filter_map(|f| Some((f.path(), f.metadata().ok()?.modified().ok()?))).collect()
}

/// Watches from another thread, so an idle window stays idle. `since` is when files were last seen.
pub fn watch(ctx: egui::Context, since: SystemTime) -> mpsc::Receiver<PathBuf> {
    let (send, inbox) = mpsc::channel();
    std::thread::spawn(move || {
        let mut known: HashMap<PathBuf, SystemTime> = list().into_iter().filter(|(_, t)| *t <= since).collect();
        loop {
            for (path, t) in list() {
                if known.get(&path) != Some(&t) {
                    known.insert(path.clone(), t);
                    if send.send(path).is_err() {
                        return;
                    }
                    ctx.request_repaint();
                }
            }
            std::thread::sleep(Duration::from_millis(400));
        }
    });
    inbox
}
