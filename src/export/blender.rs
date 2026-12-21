//! Finding Blender and handing it a finished bake.

use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Builds the Blender scene. Doubles as an add-on that adds File > Import > Swirrel.
pub const SCRIPT: &str = include_str!("../../blender/swirrel_blender.py");

pub fn find() -> Option<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
    let mut places = vec![
        PathBuf::from("/Applications/Blender.app/Contents/MacOS/Blender"),
        home.join("Applications/Blender.app/Contents/MacOS/Blender"),
    ];
    if let Some(path) = std::env::var_os("PATH") {
        places.extend(std::env::split_paths(&path).map(|p| p.join("blender")));
    }
    places.into_iter().find(|p| p.is_file())
}

/// Accepts either the program itself or `Blender.app`.
pub fn resolve(path: &Path) -> PathBuf {
    let inner = path.join("Contents/MacOS/Blender");
    if inner.is_file() { inner } else { path.into() }
}

pub fn open(blender: &Path, manifest: &Path) -> Result<()> {
    let script = manifest.with_file_name("open_in_blender.py");
    if !script.is_file() || !manifest.is_file() {
        bail!("that export is missing its Blender files");
    }
    Command::new(blender)
        .arg("--python")
        .arg(script)
        .arg("--")
        .arg(manifest)
        .spawn()
        .with_context(|| format!("could not start {}", blender.display()))?;
    Ok(())
}
