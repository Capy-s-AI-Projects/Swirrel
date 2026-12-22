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

/// Depths beyond this are open sky.
pub const NOTHING: f32 = 1e6;

/// EEVEE draws partly see-through surfaces as specks, which leaves holes in their depth. This fills the ones that
/// are mostly surrounded, as Cycles does with surfaces that are more solid than not. `z` is where the depth is.
fn fill_holes(image: &mut Image<[f32; 4]>, z: usize) {
    let [w, h] = image.size.map(|n| n as i32);
    for _ in 0..2 {
        let from = &image.pixels;
        let filled: Vec<(usize, f32)> = (0..from.len())
            .into_par_iter()
            .filter(|i| from[*i][z] >= NOTHING)
            .filter_map(|i| {
                let (x, y) = (i as i32 % w, i as i32 / w);
                let (mut sum, mut count) = (0.0, 0);
                for (dx, dy) in [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
                    let (x, y) = (x + dx, y + dy);
                    if (0..w).contains(&x) && (0..h).contains(&y) {
                        let d = from[(y * w + x) as usize][z];
                        if d < NOTHING {
                            sum += d;
                            count += 1;
                        }
                    }
                }
                (count >= 5).then(|| (i, sum / count as f32))
            })
            .collect();
        for (i, d) in filled {
            image.pixels[i][z] = d;
        }
    }
}

pub fn read(path: &Path, kind: Kind) -> Result<Image<[f32; 4]>> {
    let mut image = if path.extension().is_some_and(|e| e == "bin") { read_plain(path, kind)? } else { read_exr(path, kind)? };
    if kind == Kind::Depth {
        fill_holes(&mut image, 0);
    }
    Ok(image)
}

fn read_exr(path: &Path, kind: Kind) -> Result<Image<[f32; 4]>> {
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
    let mut image = Image { size: p.size, pixels };
    fill_holes(&mut image, 3);
    Ok(image)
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
    fn specks_are_filled_but_the_sky_stays() {
        // Sky above a floor with a hole in every ninth pixel.
        let (w, h) = (30u32, 30u32);
        let sky = |y: u32| y < 12;
        let depth = |x: u32, y: u32| if sky(y) || (x % 3 == 1 && y % 3 == 1) { 1e10 } else { y as f32 };
        let mut image = Image { size: [w, h], pixels: (0..w * h).map(|i| [depth(i % w, i / w), 0.0, 0.0, 0.0]).collect() };
        fill_holes(&mut image, 0);
        for (i, p) in image.pixels.iter().enumerate() {
            let y = i as u32 / w;
            assert!(if sky(y) { p[0] == 1e10 } else { (p[0] - y as f32).abs() < 0.6 }, "row {y}: {}", p[0]);
        }
    }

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
