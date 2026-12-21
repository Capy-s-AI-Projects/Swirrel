//! What a `.swirrel` file holds.

use crate::graph::Graph;
use crate::render::Camera;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const FORMAT: u32 = 1;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Project {
    pub format: u32,
    pub graph: Graph,
    #[serde(default)]
    pub camera: Camera,
    #[serde(default = "default_frames")]
    pub frames: u32,
    #[serde(default = "default_fps")]
    pub fps: f32,
}

fn default_frames() -> u32 {
    120
}
fn default_fps() -> f32 {
    30.0
}

impl Default for Project {
    fn default() -> Self {
        Self { format: FORMAT, graph: Graph::default(), camera: Camera::default(), frames: 120, fps: 30.0 }
    }
}

impl Project {
    /// Also returns notes about anything that had to be dropped.
    pub fn parse(text: &str) -> Result<(Self, Vec<String>)> {
        #[derive(Deserialize)]
        struct Version {
            format: u32,
        }
        let v: Version = serde_json::from_str(text).context("this is not a Swirrel project")?;
        if v.format > FORMAT {
            bail!("this project was made with a newer version of Swirrel");
        }
        let mut p: Self = serde_json::from_str(text).context("the project file is damaged")?;
        p.fps = if p.fps.is_finite() { p.fps.clamp(1.0, 240.0) } else { 30.0 };
        p.frames = p.frames.clamp(1, 100_000);
        let c = &p.camera;
        if !(c.target.is_finite() && c.yaw.is_finite() && c.pitch.is_finite() && c.distance > 0.0 && c.fov > 0.01 && c.fov < 3.0) {
            p.camera = Camera::default();
        }
        let notes = p.graph.repair();
        Ok((p, notes))
    }

    pub fn open(path: &Path) -> Result<(Self, Vec<String>)> {
        Self::parse(&std::fs::read_to_string(path).with_context(|| format!("could not read {}", path.display()))?)
    }

    /// Writes beside the target and swaps it in, so a crash never leaves half a file.
    pub fn save(&self, path: &Path) -> Result<()> {
        let tmp = path.with_extension("swirrel-saving");
        std::fs::write(&tmp, serde_json::to_string_pretty(self)?)
            .and_then(|_| std::fs::rename(&tmp, path))
            .with_context(|| format!("could not save {}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        for name in crate::presets::names() {
            let p = crate::presets::load(name).unwrap();
            let (q, notes) = Project::parse(&serde_json::to_string(&p).unwrap()).unwrap();
            assert_eq!(p, q);
            assert!(notes.is_empty(), "{name}: {notes:?}");
        }
    }

    #[test]
    fn bad_files_are_refused_politely() {
        assert!(Project::parse("hello").is_err());
        assert!(Project::parse(r#"{"format": 99}"#).unwrap_err().to_string().contains("newer"));
    }
}
