//! Pictures passed between Blender and Swirrel.

use anyhow::{Context, Result, ensure};
use exr::prelude as exr;
use exr::{ReadChannels, ReadLayers};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Rows run from the top down.
pub struct Image<T> {
    pub size: [u32; 2],
    pub pixels: Vec<T>,
}

/// A file as it was at some moment, for not reading it again until it changes.
pub type Stamp = (PathBuf, SystemTime);

pub fn stamp(path: &Path) -> Result<Stamp> {
    let time = std::fs::metadata(path).and_then(|m| m.modified());
    Ok((path.to_path_buf(), time.with_context(|| format!("could not read {}", path.display()))?))
}

#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    Colour,
    Depth,
}

/// Every pass of an OpenEXR file from Blender, as `Combined.R` and so on.
struct Passes {
    size: [u32; 2],
    channels: Vec<(String, Vec<f32>)>,
}

impl Passes {
    fn open(path: &Path) -> Result<Self> {
        let image = exr::read()
            .no_deep_data()
            .largest_resolution_level()
            .all_channels()
            .all_layers()
            .all_attributes()
            .from_file(path)
            .with_context(|| format!("could not read {}", path.display()))?;
        let mut out = Self { size: [0; 2], channels: vec![] };
        for layer in image.layer_data {
            out.size = [layer.size.width() as u32, layer.size.height() as u32];
            for c in layer.channel_data.list {
                // The name starts with the view layer's, which may contain dots itself.
                let name = c.name.to_string();
                let short = name.rsplitn(3, '.').take(2).collect::<Vec<_>>();
                out.channels.push((short.into_iter().rev().collect::<Vec<_>>().join("."), c.sample_data.values_as_f32().collect()));
            }
        }
        Ok(out)
    }

    fn get(&self, name: &str) -> Result<&[f32]> {
        let c = self.channels.iter().find(|c| c.0 == name).with_context(|| format!("Blender's picture has no {name}"))?;
        ensure!(c.1.len() == (self.size[0] * self.size[1]) as usize, "Blender's picture is incomplete");
        Ok(&c.1)
    }

    fn colour(&self) -> Result<Vec<[f32; 4]>> {
        let c = [self.get("Combined.R")?, self.get("Combined.G")?, self.get("Combined.B")?, self.get("Combined.A")?];
        Ok((0..c[0].len()).into_par_iter().map(|i| c.map(|c| c[i])).collect())
    }
}

/// Plain floats, as the live view passes them on: width and height, then the pixels from the bottom row up.
fn read_plain(path: &Path, kind: Kind) -> Result<Image<[f32; 4]>> {
    let bytes = std::fs::read(path).with_context(|| format!("could not read {}", path.display()))?;
    let channels = if kind == Kind::Colour { 4 } else { 1 };
    ensure!(bytes.len() >= 8, "Blender's picture is incomplete");
    let (head, body) = bytes.split_at(8);
    let size: [u32; 2] = bytemuck::pod_read_unaligned(head);
    let row = size[0] as usize * channels * 4;
    ensure!(row > 0 && size[1] > 0 && body.len() == row * size[1] as usize, "Blender's picture is incomplete");
    let mut pixels = Vec::with_capacity(size[0] as usize * size[1] as usize);
    for row in body.chunks_exact(row).rev() {
        match kind {
            Kind::Colour => pixels.extend(row.as_chunks::<16>().0.iter().map(|p| bytemuck::pod_read_unaligned::<[f32; 4]>(p))),
            Kind::Depth => pixels.extend(row.as_chunks::<4>().0.iter().map(|z| [f32::from_le_bytes(*z), 0.0, 0.0, 0.0])),
        }
    }
    Ok(Image { size, pixels })
}

pub fn read(path: &Path, kind: Kind) -> Result<Image<[f32; 4]>> {
    if path.extension().is_some_and(|e| e == "bin") {
        return read_plain(path, kind);
    }
    let p = Passes::open(path)?;
    let pixels = match kind {
        Kind::Colour => p.colour()?,
        Kind::Depth => p.get("Depth.Z")?.iter().map(|z| [*z, 0.0, 0.0, 0.0]).collect(),
    };
    Ok(Image { size: p.size, pixels })
}

/// Colour, with distance in place of alpha.
pub fn read_around(path: &Path) -> Result<Image<[f32; 4]>> {
    let p = Passes::open(path)?;
    let depth = p.get("Depth.Z")?;
    let pixels = p.colour()?.into_iter().zip(depth).map(|(c, d)| [c[0], c[1], c[2], *d]).collect();
    Ok(Image { size: p.size, pixels })
}

/// Bottom row first, as Blender keeps its pictures.
pub fn write_raw(path: &Path, pixels: &[[f32; 4]], size: [u32; 2]) -> Result<()> {
    let mut bytes = Vec::with_capacity(pixels.len() * 16);
    for row in pixels.chunks(size[0] as usize).rev() {
        bytes.extend_from_slice(bytemuck::cast_slice(row));
    }
    std::fs::write(path, bytes).with_context(|| format!("could not write {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_pictures_turn_the_right_way_up() {
        let path = std::env::temp_dir().join(format!("swirrel-plain-{}.bin", std::process::id()));
        let mut bytes = bytemuck::cast_slice(&[2u32, 3]).to_vec();
        bytes.extend_from_slice(bytemuck::cast_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]));
        std::fs::write(&path, &bytes).unwrap();
        let read = read(&path, Kind::Depth).unwrap();
        assert_eq!(read.size, [2, 3]);
        assert_eq!(read.pixels.iter().map(|p| p[0]).collect::<Vec<_>>(), [5.0, 6.0, 3.0, 4.0, 1.0, 2.0]);
        // Cut short, it is an error and not a crash.
        std::fs::write(&path, &bytes[..20]).unwrap();
        assert!(super::read(&path, Kind::Depth).is_err());
        assert!(super::read(&path, Kind::Colour).is_err());
        std::fs::remove_file(path).unwrap();
    }
}
