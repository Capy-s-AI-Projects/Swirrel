//! Draws a simulation into a texture the UI can show or the command line can save.

use crate::gpu::{Dims, Gpu, Kernel, Volume, cells, groups};
use crate::scene::Look;
use crate::sim::cache::Snapshot;
use crate::sim::{Shared, Simulation};
use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};
use std::path::Path;

/// Orbits a target. Angles in radians.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Camera {
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    /// Vertical field of view.
    pub fov: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self { target: Vec3::new(0.0, 0.0, 1.0), yaw: -1.1, pitch: 0.22, distance: 4.0, fov: 0.7 }
    }
}

impl Camera {
    /// Frames a box.
    pub fn frame(&mut self, base: Vec3, size: Vec3) {
        self.target = base + Vec3::new(0.0, 0.0, size.z * 0.48);
        self.distance = size.length() * 0.5 / (self.fov * 0.5).sin() * 0.95;
    }

    pub fn forward(&self) -> Vec3 {
        let (sp, cp) = self.pitch.sin_cos();
        let (sy, cy) = self.yaw.sin_cos();
        -Vec3::new(cy * cp, sy * cp, sp)
    }

    pub fn eye(&self) -> Vec3 {
        self.target - self.forward() * self.distance
    }

    pub fn right(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        Vec3::new(-sy, cy, 0.0)
    }

    pub fn up(&self) -> Vec3 {
        self.right().cross(self.forward())
    }

    /// World point to normalised image coordinates (0..1, y down), if in front of the camera.
    pub fn project(&self, p: Vec3, aspect: f32) -> Option<Vec2> {
        let d = p - self.eye();
        let z = d.dot(self.forward());
        let t = (self.fov * 0.5).tan();
        (z > 0.01).then(|| {
            Vec2::new(d.dot(self.right()) / (z * t * aspect), -d.dot(self.up()) / (z * t)) * 0.5 + 0.5
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct View {
    eye: Vec3,
    tan_half: f32,
    right: Vec3,
    aspect: f32,
    up: Vec3,
    exposure: f32,
    forward: Vec3,
    ground: f32,
    sun_dir: Vec3,
    sun: f32,
    background: Vec3,
    ambient: f32,
    color: Vec3,
    density: f32,
    anisotropy: f32,
    flame: f32,
    kelvin: f32,
    clarity: f32,
    size: [u32; 2],
    frame: u32,
    ior: f32,
    contrast: f32,
    detail: f32,
    time: f32,
    pad: f32,
}

pub struct Renderer {
    light: Kernel,
    embers: Kernel,
    glow: Kernel,
    gas_image: Kernel,
    liquid_image: Kernel,
    view: wgpu::Buffer,
    /// Lighting volumes, rebuilt when the grid size changes.
    lighting: Option<Lighting>,
    pub image: wgpu::Texture,
    pub image_view: wgpu::TextureView,
    frame: u32,
}

/// Volumes that say how much light reaches each part of the fluid.
pub struct Lighting {
    pub dims: Dims,
    pub light: Volume,
    pub embers: Volume,
    pub glow: Volume,
}

impl Lighting {
    pub fn new(gpu: &Gpu, dims: Dims) -> Self {
        // Every glow block lights every other, so keep their number down.
        let mut block = 8;
        while cells(groups(dims, [block; 3])) > 4096 {
            block *= 2;
        }
        let coarse = groups(dims, [block; 3]);
        Self {
            dims,
            light: gpu.volume("light", dims.map(|n| n / 2)),
            embers: gpu.volume("embers", coarse),
            glow: gpu.volume("glow", coarse),
        }
    }
}

impl Renderer {
    pub fn new(gpu: &Gpu, size: [u32; 2]) -> Self {
        let m = gpu.module("render", &[include_str!("shaders/common.wgsl"), include_str!("shaders/render.wgsl"), include_str!("shaders/studio.wgsl")]);
        let k = |e| gpu.kernel(&m, e);
        let (image, image_view) = make_image(gpu, size);
        Self {
            light: k("light"),
            embers: k("embers"),
            glow: k("glow"),
            gas_image: k("gas_image"),
            liquid_image: k("liquid_image"),
            view: gpu.uniform("view", &View::zeroed()),
            lighting: None,
            image,
            image_view,
            frame: 0,
        }
    }

    pub fn size(&self) -> [u32; 2] {
        [self.image.width(), self.image.height()]
    }

    /// Returns true if the image texture was replaced.
    pub fn resize(&mut self, gpu: &Gpu, size: [u32; 2]) -> bool {
        let size = size.map(|n| n.clamp(8, 8192));
        if self.size() == size {
            return false;
        }
        (self.image, self.image_view) = make_image(gpu, size);
        true
    }

    pub fn draw(&mut self, gpu: &Gpu, shared: &Shared, sim: &Simulation, camera: &Camera, look: &Look) {
        self.draw_frame(gpu, shared, sim, None, camera, look);
    }

    /// Draws a kept frame in place of the simulation's current one.
    pub fn draw_frame(&mut self, gpu: &Gpu, shared: &Shared, sim: &Simulation, kept: Option<&Snapshot>, camera: &Camera, look: &Look) {
        let (field, occupancy) = kept.map_or((sim.field(), sim.occupancy()), |s| (&s.field, &s.occupancy));
        let drift = kept.map_or(sim.drift(), |s| s.drift.as_ref());
        let size = self.size();
        self.frame = self.frame.wrapping_add(1);
        let view = View {
            eye: camera.eye(),
            tan_half: (camera.fov * 0.5).tan(),
            right: camera.right(),
            aspect: size[0] as f32 / size[1] as f32,
            up: camera.up(),
            exposure: look.exposure,
            forward: camera.forward(),
            ground: look.ground as u32 as f32,
            sun_dir: look.sun_dir.try_normalize().unwrap_or(Vec3::Z),
            sun: look.sun,
            background: look.background,
            ambient: look.ambient,
            color: look.color,
            density: look.density,
            anisotropy: look.anisotropy.clamp(-0.9, 0.9),
            flame: look.flame,
            kelvin: look.kelvin,
            clarity: look.clarity,
            size,
            frame: self.frame,
            ior: look.ior,
            contrast: look.contrast,
            detail: look.detail,
            time: look.time,
            pad: 0.0,
        };
        gpu.queue.write_buffer(&self.view, 0, bytemuck::bytes_of(&view));

        let dims = sim.dims();
        if self.lighting.as_ref().is_none_or(|l| l.dims != dims) {
            self.lighting = Some(Lighting::new(gpu, dims));
        }
        let l = self.lighting.as_ref().unwrap();

        let sim_u = || (0, sim.uniform().as_entire_binding());
        let clamped = || (3, wgpu::BindingResource::Sampler(&shared.clamped));
        let mesh = || (4, shared.meshes.res());
        let view = || (5, self.view.as_entire_binding());
        let field_in = || (6, field.res());
        let occ = || (7, occupancy.res());
        let image = || (11, wgpu::BindingResource::TextureView(&self.image_view));
        let mut enc = gpu.encoder();
        {
            let mut p = enc.begin_compute_pass(&Default::default());
            let tiles = [size[0].div_ceil(8), size[1].div_ceil(8), 1];
            let g = [4; 3];
            match sim {
                Simulation::Gas(gas) => {
                    let drift = drift.unwrap_or(gas.drift());
                    let b = self.light.bind(gpu, &[
                        sim_u(), clamped(), mesh(), view(), field_in(), occ(), (10, l.light.res()),
                    ]);
                    self.light.run(&mut p, &b, groups(l.light.dims, g));
                    let b = self.embers.bind(gpu, &[clamped(), view(), field_in(), (10, l.embers.res())]);
                    self.embers.run(&mut p, &b, groups(l.embers.dims, g));
                    let b = self.glow.bind(gpu, &[sim_u(), (9, l.embers.res()), (10, l.glow.res())]);
                    self.glow.run(&mut p, &b, groups(l.glow.dims, g));
                    let b = self.gas_image.bind(gpu, &[
                        sim_u(), clamped(), mesh(), view(), field_in(), occ(), (8, l.light.res()), (9, l.glow.res()),
                        image(), (19, shared.grain.res()), (2, wgpu::BindingResource::Sampler(&shared.wrap)), (18, drift.res()),
                    ]);
                    self.gas_image.run(&mut p, &b, tiles);
                }
                Simulation::Liquid(_) => {
                    let b = self.liquid_image.bind(gpu, &[
                        sim_u(), clamped(), mesh(), view(), field_in(), occ(), (9, l.glow.res()), image(),
                    ]);
                    self.liquid_image.run(&mut p, &b, tiles);
                }
            }
        }
        gpu.submit(enc);
    }

    pub fn read(&self, gpu: &Gpu) -> Result<Vec<u8>> {
        gpu.read_texture(&self.image, 4)
    }

    pub fn save_png(&self, gpu: &Gpu, path: &Path) -> Result<()> {
        let [w, h] = self.size();
        let mut e = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(path)?), w, h);
        e.set_color(png::ColorType::Rgba);
        e.set_depth(png::BitDepth::Eight);
        e.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        e.write_header()?.write_image_data(&self.read(gpu)?)?;
        Ok(())
    }
}

fn make_image(gpu: &Gpu, size: [u32; 2]) -> (wgpu::Texture, wgpu::TextureView) {
    let t = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("viewport"),
        size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let v = t.create_view(&Default::default());
    (t, v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_basis_and_projection() {
        let c = Camera::default();
        assert!(c.forward().dot(c.right()).abs() < 1e-6 && c.up().z > 0.0);
        let mid = c.project(c.target, 1.5).unwrap();
        assert!((mid - 0.5).length() < 1e-5);
        assert!(c.project(c.target + Vec3::Z * 0.5, 1.5).unwrap().y < 0.5);
        assert!(c.project(c.eye() - c.forward(), 1.5).is_none());
    }
}
