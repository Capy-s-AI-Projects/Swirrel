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

/// Adds the Swirrel panel to Blender and switches it on, for good.
const INSTALL: &str = "
import bpy, sys
path = sys.argv[sys.argv.index('--') + 1]
bpy.ops.preferences.addon_install(filepath=path, overwrite=True)
bpy.ops.preferences.addon_enable(module='swirrel_blender')
if 'swirrel_blender' not in bpy.context.preferences.addons:
    raise SystemExit('the add-on did not switch on')
bpy.ops.wm.save_userpref()
";

pub fn install(blender: &Path) -> Result<()> {
    let dir = std::env::temp_dir().join(format!("swirrel-addon-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let (addon, script) = (dir.join("swirrel_blender.py"), dir.join("install.py"));
    std::fs::write(&addon, SCRIPT)?;
    std::fs::write(&script, INSTALL)?;
    let run = Command::new(blender)
        .args(["--background", "--python-exit-code", "1", "--python"])
        .arg(&script)
        .arg("--")
        .arg(&addon)
        .output()
        .with_context(|| format!("could not start {}", blender.display()));
    let _ = std::fs::remove_dir_all(&dir);
    let run = run?;
    if !run.status.success() {
        let text = String::from_utf8_lossy(&run.stderr);
        bail!("Blender refused it: {}", text.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("no reason given"));
    }
    Ok(())
}

/// Tells the add-on where this program is, so Blender can draw with it.
pub fn introduce(home: &Path) -> Result<()> {
    let me = std::env::current_exe()?;
    // Until it is moved, macOS runs a downloaded app from a hidden place that changes every time.
    if me.components().any(|c| c.as_os_str() == "AppTranslocation") {
        return Ok(());
    }
    std::fs::create_dir_all(home)?;
    Ok(std::fs::write(home.join("app.txt"), me.display().to_string())?)
}

/// Tells the add-on where the newest export is.
pub fn announce(manifest: &Path, home: &Path) -> Result<()> {
    introduce(home)?;
    std::fs::create_dir_all(home)?;
    Ok(std::fs::write(home.join("latest.txt"), manifest.display().to_string())?)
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
