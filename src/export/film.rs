//! The built-in renderer's output: a video, a folder of pictures, or a single one.

use super::fresh_dir;
use crate::gpu::Gpu;
use crate::graph::MeshCache;
use crate::project::Project;
use crate::render::Renderer;
use crate::sim::Runner;
use anyhow::{Context, Result, anyhow, bail};
use openh264::OpenH264API;
use openh264::encoder::{BitRate, Encoder, EncoderConfig, FrameRate, FrameType, IntraFramePeriod, QpRange, RateControlMode, VuiConfig};
use openh264::formats::YUVSlices;
use rayon::prelude::*;
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::mpsc;

/// Pictures are drawn this much larger and averaged down, which smooths edges and grain.
const FINER: u32 = 2;
/// The largest side a picture can have.
pub const LARGEST: u32 = 8192 / FINER;

/// Runs a project from its first frame, drawing each one through the project's camera.
pub struct Film {
    pub path: PathBuf,
    pub done: u32,
    pub total: u32,
    pub bytes: u64,
    project: Project,
    runner: Runner,
    view: Renderer,
    meshes: MeshCache,
    /// Drawn frames go to another thread to be shrunk and written.
    frames: Option<mpsc::SyncSender<Vec<u8>>>,
    writer: Option<std::thread::JoinHandle<Result<u64>>>,
}

impl Film {
    pub fn start(gpu: &Gpu, project: &Project, parent: &Path, name: &str, size: [u32; 2], video: bool) -> Result<Self> {
        let mut meshes = MeshCache::default();
        let (first, _) = project.graph.evaluate(0.0, project.fps, &mut meshes).map_err(|i| anyhow!(i.text))?;
        let runner = Runner::new(gpu, &first)?;
        let name = super::safe_name(name);
        std::fs::create_dir_all(parent).with_context(|| format!("could not create {}", parent.display()))?;
        // Video needs even sides, and stays within what players accept.
        let size = if video { size.map(|n| n.clamp(16, 3840) & !1) } else { size.map(|n| n.clamp(16, LARGEST)) };
        let path = fresh_dir(parent, &if video { format!("{name}.mp4") } else { format!("{name}_pictures") });
        let mut sink = if video {
            Sink::Video(Box::new(Video::create(&path, size, project.fps)?))
        } else {
            std::fs::create_dir(&path)?;
            Sink::Pictures { dir: path.clone(), name, count: 0 }
        };
        let (frames, inbox) = mpsc::sync_channel::<Vec<u8>>(2);
        let writer = std::thread::spawn(move || {
            let mut bytes = 0;
            for frame in inbox {
                bytes += sink.write(&shrink(&frame, size), size)?;
            }
            sink.finish()?;
            Ok(bytes)
        });
        Ok(Self {
            path,
            done: 0,
            total: project.frames,
            bytes: 0,
            project: project.clone(),
            runner,
            view: Renderer::new(gpu, size.map(|n| n * FINER)),
            meshes,
            frames: Some(frames),
            writer: Some(writer),
        })
    }

    /// Simulates and draws one frame. Returns true once everything is on disk.
    pub fn step(&mut self, gpu: &Gpu) -> Result<bool> {
        if self.done < self.total {
            let (p, time) = (&self.project, self.done as f32 / self.project.fps);
            let (scene, _) = p.graph.evaluate(time, p.fps, &mut self.meshes).map_err(|i| anyhow!(i.text))?;
            self.runner.advance(gpu, &scene, true)?;
            self.view.draw(gpu, &self.runner.shared, &self.runner.sim, &p.camera, &scene.look);
            let image = self.view.read(gpu)?;
            if self.frames.as_ref().is_none_or(|f| f.send(image).is_err()) {
                self.finish()?;
                bail!("the file writer stopped unexpectedly");
            }
            self.done += 1;
        }
        if self.done < self.total {
            return Ok(false);
        }
        self.finish()?;
        Ok(true)
    }

    fn finish(&mut self) -> Result<()> {
        drop(self.frames.take());
        if let Some(w) = self.writer.take() {
            self.bytes = w.join().map_err(|_| anyhow!("the file writer crashed"))??;
        }
        Ok(())
    }
}

/// Averages blocks of FINER x FINER pixels. Keeps red, green and blue.
fn shrink(rgba: &[u8], [w, h]: [u32; 2]) -> Vec<u8> {
    let (w, f) = (w as usize, FINER as usize);
    let mut out = vec![0u8; w * h as usize * 3];
    out.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        for (i, v) in row.iter_mut().enumerate() {
            let (x, c) = (i / 3, i % 3);
            let sum: u32 = (0..f * f).map(|k| rgba[((y * f + k / f) * w * f + x * f + k % f) * 4 + c] as u32).sum();
            *v = ((sum + FINER * FINER / 2) / (FINER * FINER)) as u8;
        }
    });
    out
}

/// Saves one picture through the same steps as a film. `draw` fills the renderer's image.
pub fn picture(gpu: &Gpu, path: &Path, size: [u32; 2], draw: impl FnOnce(&mut Renderer)) -> Result<()> {
    let size = size.map(|n| n.clamp(16, LARGEST));
    let mut view = Renderer::new(gpu, size.map(|n| n * FINER));
    draw(&mut view);
    write_png(path, &shrink(&view.read(gpu)?, size), size).map(|_| ())
}

fn write_png(path: &Path, rgb: &[u8], [w, h]: [u32; 2]) -> Result<u64> {
    let file = File::create(path).with_context(|| format!("could not write {}", path.display()))?;
    let mut e = png::Encoder::new(BufWriter::new(file), w, h);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    e.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    e.write_header()?.write_image_data(rgb)?;
    Ok(std::fs::metadata(path)?.len())
}

enum Sink {
    Video(Box<Video>),
    Pictures { dir: PathBuf, name: String, count: u32 },
}

impl Sink {
    fn write(&mut self, rgb: &[u8], size: [u32; 2]) -> Result<u64> {
        match self {
            Self::Video(v) => v.write(rgb),
            Self::Pictures { dir, name, count } => {
                *count += 1;
                write_png(&dir.join(format!("{name}_{count:04}.png")), rgb, size)
            }
        }
    }

    fn finish(self) -> Result<()> {
        if let Self::Video(mut v) = self {
            v.out.as_mut().context("nothing was drawn")?.write_end()?;
        }
        Ok(())
    }
}

/// H.264 in an MP4 file.
struct Video {
    encoder: Encoder,
    size: [u32; 2],
    fps: f32,
    file: Option<File>,
    /// Opened with the first frame, which is what describes the stream.
    out: Option<mp4::Mp4Writer<BufWriter<File>>>,
    count: u64,
}

/// Time units per frame.
const TICKS: u32 = 1000;

impl Video {
    fn create(path: &Path, size: [u32; 2], fps: f32) -> Result<Self> {
        let rate = (size[0] * size[1]) as f32 * fps * 0.3;
        let config = EncoderConfig::new()
            .bitrate(BitRate::from_bps(rate.clamp(4e6, 1.2e8) as u32))
            .max_frame_rate(FrameRate::from_hz(fps))
            .rate_control_mode(RateControlMode::Quality)
            .qp(QpRange::new(8, 26))
            .skip_frames(false)
            .background_detection(false)
            .intra_frame_period(IntraFramePeriod::from_num_frames(fps.round().max(1.0) as u32))
            .vui(VuiConfig::bt709());
        Ok(Self {
            encoder: Encoder::with_api_config(OpenH264API::from_source(), config)?,
            size,
            fps,
            file: Some(File::create(path).with_context(|| format!("could not write {}", path.display()))?),
            out: None,
            count: 0,
        })
    }

    fn write(&mut self, rgb: &[u8]) -> Result<u64> {
        let [w, h] = self.size.map(|n| n as usize);
        let (y, u, v) = to_yuv(rgb, w, h);
        let stream = self.encoder.encode(&YUVSlices::new((&y, &u, &v), (w, h), (w, w / 2, w / 2)))?;
        let key = matches!(stream.frame_type(), FrameType::IDR);
        let (mut sps, mut pps, mut sample) = (vec![], vec![], vec![]);
        for l in 0..stream.num_layers() {
            let layer = stream.layer(l).unwrap();
            for n in 0..layer.nal_count() {
                let unit = layer.nal_unit(n).unwrap();
                // Units start with 00 00 01 or 00 00 00 01. MP4 stores their length instead.
                let body = &unit[unit.iter().position(|b| *b == 1).map_or(0, |i| i + 1)..];
                match body.first().map(|b| b & 31) {
                    Some(7) => sps = body.to_vec(),
                    Some(8) => pps = body.to_vec(),
                    Some(_) => {
                        sample.extend((body.len() as u32).to_be_bytes());
                        sample.extend(body);
                    }
                    None => {}
                }
            }
        }
        if let Some(file) = self.file.take() {
            let brand = |s: &str| s.parse::<mp4::FourCC>().unwrap();
            let config = mp4::Mp4Config {
                major_brand: brand("isom"),
                minor_version: 512,
                compatible_brands: ["isom", "iso2", "avc1", "mp41"].map(brand).into(),
                timescale: 1000,
            };
            let mut out = mp4::Mp4Writer::write_start(BufWriter::new(file), &config)?;
            out.add_track(&mp4::TrackConfig {
                track_type: mp4::TrackType::Video,
                timescale: (self.fps * TICKS as f32).round() as u32,
                language: "und".into(),
                media_conf: mp4::MediaConfig::AvcConfig(mp4::AvcConfig {
                    width: w as u16,
                    height: h as u16,
                    seq_param_set: sps,
                    pic_param_set: pps,
                }),
            })?;
            self.out = Some(out);
        }
        let bytes = sample.len() as u64;
        let sample = mp4::Mp4Sample {
            start_time: self.count * TICKS as u64,
            duration: TICKS,
            rendering_offset: 0,
            is_sync: key,
            bytes: sample.into(),
        };
        self.out.as_mut().unwrap().write_sample(1, &sample)?;
        self.count += 1;
        Ok(bytes)
    }
}

/// Full-size brightness and half-size colour, as HD video expects (BT.709, limited range).
fn to_yuv(rgb: &[u8], w: usize, h: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let luma = |r: f32, g: f32, b: f32| 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let y = rgb.par_chunks_exact(3).map(|p| (16.5 + luma(p[0] as f32, p[1] as f32, p[2] as f32) * 219.0 / 255.0) as u8).collect();
    let chroma: Vec<[u8; 2]> = (0..w / 2 * (h / 2))
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % (w / 2) * 2, i / (w / 2) * 2);
            let mean = |c: usize| [0, 1, w, w + 1].iter().map(|o| rgb[(y * w + x + o) * 3 + c] as f32).sum::<f32>() / 4.0;
            let (r, b, l) = (mean(0), mean(2), luma(mean(0), mean(1), mean(2)));
            [(b - l) / 1.8556, (r - l) / 1.5748].map(|d| (128.5 + d * 224.0 / 255.0) as u8)
        })
        .collect();
    (y, chroma.iter().map(|c| c[0]).collect(), chroma.iter().map(|c| c[1]).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colours_survive_the_trip() {
        // One flat colour per picture, checked against the BT.709 definition.
        for (rgb, want) in [([255, 255, 255], (235, 128, 128)), ([0, 0, 0], (16, 128, 128)), ([255, 0, 0], (63, 102, 240))] {
            let (y, u, v) = to_yuv(&rgb.repeat(16), 4, 4);
            assert_eq!((y[0], u[0], v[0]), want);
        }
        let mut big = vec![0u8; 4 * 4 * 4];
        big[0] = 200;
        big[4] = 100;
        assert_eq!(shrink(&big, [2, 2])[0], 75);
    }

    #[test]
    fn a_video_can_be_read_back() {
        let path = std::env::temp_dir().join(format!("swirrel-{}.mp4", std::process::id()));
        let mut v = Sink::Video(Box::new(Video::create(&path, [64, 48], 24.0).unwrap()));
        for i in 0..30u8 {
            v.write(&[i * 8, 90, 20].repeat(64 * 48), [64, 48]).unwrap();
        }
        v.finish().unwrap();
        let file = File::open(&path).unwrap();
        let len = file.metadata().unwrap().len();
        let r = mp4::Mp4Reader::read_header(std::io::BufReader::new(file), len).unwrap();
        let t = &r.tracks()[&1];
        assert_eq!((t.width(), t.height(), t.sample_count()), (64, 48, 30));
        assert!((t.frame_rate() - 24.0).abs() < 0.1 && (r.duration().as_secs_f32() - 1.25).abs() < 0.05);
        std::fs::remove_file(path).unwrap();
    }
}
