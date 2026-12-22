//! Pictures passed between Blender and Swirrel.

use anyhow::{Context, Result, ensure};
use exr::prelude as exr;
use exr::{ReadChannels, ReadLayers};
use rayon::prelude::*;
use std::path::Path;

/// Rows run from the top down.
pub struct Image<T> {
    pub size: [u32; 2],
    pub pixels: Vec<T>,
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

pub fn read(path: &Path, kind: Kind) -> Result<Image<[f32; 4]>> {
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
