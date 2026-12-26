//! Draws fluids into a picture of the rest of the scene.

use super::fluid::Fluid;
use super::images::{Image, NOTHING};
use super::light::MAX_LAMPS;
use super::{Eye, Lamp, LampKind, Lens};
use crate::gpu::{Gpu, Kernel, Volume, groups};
use crate::render::Lighting;
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{DMat3, DMat4, DVec3, Vec3, Vec4};
use std::sync::Arc;

/// Drawn in pieces, so no single one keeps the GPU busy for long.
const TILE: u32 = 512;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuCamera {
    rows: [Vec4; 3],
    kind: u32,
    bias: f32,
    layer: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuLamp {
    place: Vec3,
    sun: u32,
    color: Vec3,
    radius: f32,
    dir: Vec3,
    outer: f32,
    inner: f32,
    area: u32,
    pad: [u32; 2],
    seen: GpuCamera,
}

/// Mirrors `View` in `blender.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct View {
    eye: Vec3,
    ortho: u32,
    right: Vec3,
    lamp_count: u32,
    up: Vec3,
    scale: f32,
    forward: Vec3,
    finer: u32,
    top: Vec3,
    glint: f32,
    sky: Vec3,
    pad: f32,
    color: Vec3,
    density: f32,
    anisotropy: f32,
    flame: f32,
    kelvin: f32,
    clarity: f32,
    corner: [u32; 2],
    frame: u32,
    ior: f32,
    contrast: f32,
    detail: f32,
    time: f32,
    pad1: f32,
    camera: GpuCamera,
    probe: GpuCamera,
    lamps: [GpuLamp; MAX_LAMPS],
}

pub struct Scene<'a> {
    pub camera: Eye,
    pub picture: Image<[f32; 4]>,
    pub depth: Image<[f32; 4]>,
    pub around: Option<(Arc<Image<[f32; 4]>>, DVec3)>,
    pub lamps: &'a [(Lamp, Option<Eye>)],
    pub lamp_depths: Vec<Option<Arc<Image<[f32; 4]>>>>,
    pub frame: u32,
}

pub struct Painter {
    light: Kernel,
    embers: Kernel,
    glow: Kernel,
    gas_image: Kernel,
    liquid_image: Kernel,
    view: wgpu::Buffer,
    clamped: wgpu::Sampler,
    wrap: wgpu::Sampler,
    grain: Volume,
}

struct Flat {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

fn flat(gpu: &Gpu, label: &str, [w, h]: [u32; 2], layers: Option<u32>, format: wgpu::TextureFormat, extra: wgpu::TextureUsages) -> Flat {
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: layers.unwrap_or(1) },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC | extra,
        view_formats: &[],
    });
    let dimension = if layers.is_some() { wgpu::TextureViewDimension::D2Array } else { wgpu::TextureViewDimension::D2 };
    let view = texture.create_view(&wgpu::TextureViewDescriptor { dimension: Some(dimension), ..Default::default() });
    Flat { texture, view }
}

impl Flat {
    fn write(&self, gpu: &Gpu, layer: u32, bytes: &[u8], [w, h]: [u32; 2]) {
        let mut to = self.texture.as_image_copy();
        to.origin.z = layer;
        let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bytes.len() as u32 / h), rows_per_image: Some(h) };
        gpu.queue.write_texture(to, bytes, layout, wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 });
    }

    fn res(&self) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::TextureView(&self.view)
    }
}

/// Depth only, with a limit so that open sky stays an ordinary number.
fn depths(image: &Image<[f32; 4]>) -> Vec<f32> {
    image.pixels.iter().map(|p| if p[0].is_finite() { p[0].min(NOTHING) } else { NOTHING }).collect()
}

/// What the sky and surroundings send down on a level surface, as an even glow. `top` is up.
fn sky(around: &Image<[f32; 4]>, eye: &Eye, top: DVec3) -> Vec3 {
    let [w, h] = around.size.map(|n| n as usize);
    let (mut sum, mut total) = (Vec3::ZERO, 0.0f32);
    for (i, p) in around.pixels.iter().enumerate() {
        let turn = ((i % w) as f64 + 0.5) / w as f64 * std::f64::consts::TAU - std::f64::consts::PI;
        let rise = (0.5 - ((i / w) as f64 + 0.5) / h as f64) * std::f64::consts::PI;
        let d = (eye.right * turn.sin() + eye.forward * turn.cos()) * rise.cos() + eye.up * rise.sin();
        let share = (d.dot(top).max(0.0) * rise.cos()) as f32;
        let c = Vec3::new(p[0], p[1], p[2]);
        if c.is_finite() {
            sum += c * share;
            total += share;
        }
    }
    sum / total.max(1e-6)
}

/// The eye around the fluid always faces the same way.
fn round(place: DVec3) -> Eye {
    Eye { lens: Lens::Round, place, right: DVec3::X, up: DVec3::Z, forward: DVec3::Y }
}

/// Goes from the fluid's own space to image coordinates and depth.
fn camera(eye: &Eye, to_world: &DMat4, bias: f32, layer: usize) -> GpuCamera {
    let axes = DMat4::from_mat3_translation(DMat3::from_cols(eye.right, eye.up, eye.forward), eye.place);
    let rows = (axes.inverse() * *to_world).transpose();
    GpuCamera {
        rows: [rows.x_axis, rows.y_axis, rows.z_axis].map(|r| r.as_vec4()),
        kind: match eye.lens {
            Lens::Flat => 1,
            Lens::Perspective => 2,
            Lens::Round => 3,
        },
        bias,
        layer: layer as u32,
        pad: 0,
    }
}

impl Painter {
    pub fn new(gpu: &Gpu) -> Self {
        let m = gpu.module("blender", &[
            include_str!("../shaders/common.wgsl"),
            include_str!("../shaders/render.wgsl"),
            include_str!("../shaders/blender.wgsl"),
        ]);
        let k = |e| gpu.kernel(&m, e);
        Self {
            light: k("light"),
            embers: k("embers"),
            glow: k("glow"),
            gas_image: k("gas_image"),
            liquid_image: k("liquid_image"),
            view: gpu.uniform("view", &View::zeroed()),
            clamped: crate::sim::sampler(gpu, wgpu::AddressMode::ClampToEdge),
            wrap: crate::sim::sampler(gpu, wgpu::AddressMode::Repeat),
            grain: crate::sim::grain(gpu),
        }
    }

    pub fn paint(&mut self, gpu: &Gpu, fluids: &mut [Fluid], scene: &Scene) -> Result<Vec<[f32; 4]>> {
        let size = scene.picture.size;
        let finer = scene.depth.size[0] / size[0];
        ensure!(finer > 0 && scene.depth.size == size.map(|n| n * finer), "Blender's picture and its depth do not match");
        // Far ones first, so nearer ones are drawn over them.
        let away = |f: &Fluid| {
            let centre = f.spec.to_world().transform_point3((f.origin + f.size() * 0.5).as_dvec3());
            (centre - scene.camera.place).dot(scene.camera.forward)
        };
        fluids.sort_by(|a, b| away(b).total_cmp(&away(a)));

        let textures = gpu.checked(|| self.upload(gpu, scene))?;
        let mut pictures = textures.pictures.iter().cycle();
        let (mut from, mut to) = (pictures.next().unwrap(), pictures.next().unwrap());
        for f in fluids.iter_mut() {
            gpu.checked(|| self.paint_one(gpu, f, scene, finer, &textures, from, to))?;
            std::mem::swap(&mut from, &mut to);
        }
        Ok(bytemuck::pod_collect_to_vec(&gpu.read_texture(&from.texture, 16)?))
    }

    fn upload(&self, gpu: &Gpu, scene: &Scene) -> Textures {
        use wgpu::TextureFormat::{R32Float, Rgba32Float};
        let none = wgpu::TextureUsages::empty();
        let size = scene.picture.size;
        let pictures = ["picture", "picture 2"].map(|n| flat(gpu, n, size, None, Rgba32Float, wgpu::TextureUsages::STORAGE_BINDING));
        pictures[0].write(gpu, 0, bytemuck::cast_slice(&scene.picture.pixels), size);
        let depth = flat(gpu, "depth", scene.depth.size, None, R32Float, none);
        depth.write(gpu, 0, bytemuck::cast_slice(&depths(&scene.depth)), scene.depth.size);
        let around = match &scene.around {
            Some((image, _)) => {
                let t = flat(gpu, "around", image.size, None, Rgba32Float, none);
                t.write(gpu, 0, bytemuck::cast_slice(&image.pixels), image.size);
                t
            }
            None => flat(gpu, "around", [1, 1], None, Rgba32Float, none),
        };
        let maps = scene.lamp_depths.iter().flatten().next().map_or([1, 1], |i| i.size);
        let lamps = flat(gpu, "lamp depths", maps, Some(scene.lamp_depths.len().max(1) as u32), R32Float, none);
        for (i, image) in scene.lamp_depths.iter().enumerate() {
            if let Some(image) = image.as_ref().filter(|m| m.size == maps) {
                lamps.write(gpu, i as u32, bytemuck::cast_slice(&depths(image)), maps);
            }
        }
        Textures { pictures, depth, around, lamps, maps }
    }

    fn view(&self, f: &Fluid, scene: &Scene, finer: u32, maps: [u32; 2]) -> View {
        let to_world = f.spec.to_world();
        let back = to_world.inverse();
        let scale = to_world.determinant().abs().cbrt();
        let place = |x: DVec3| back.transform_point3(x).as_vec3();
        let along = |x: DVec3| back.transform_vector3(x).as_vec3();
        let unit = |x: DVec3| back.transform_vector3(x).as_vec3().normalize_or(Vec3::Z);
        let look = &f.spec.look;
        let c = &scene.camera;
        let mut v = View {
            eye: place(c.place),
            ortho: (c.lens == Lens::Flat) as u32,
            right: along(c.right),
            lamp_count: scene.lamps.len() as u32,
            up: along(c.up),
            scale: scale as f32,
            forward: along(c.forward),
            finer,
            top: unit(DVec3::Z),
            glint: 8.0,
            sky: Vec3::ZERO,
            color: look.color,
            density: look.density,
            anisotropy: look.anisotropy.clamp(-0.9, 0.9),
            flame: look.flame,
            kelvin: look.kelvin,
            clarity: look.clarity,
            frame: scene.frame,
            ior: look.ior,
            contrast: look.contrast,
            // Without knowing how the gas moves, the noise would stand still.
            detail: if f.drift.is_some() { look.detail } else { 0.0 },
            time: f.time(),
            camera: camera(c, &to_world, 0.0, 0),
            ..View::zeroed()
        };
        if let Some((image, place)) = &scene.around {
            let eye = round(*place);
            v.sky = sky(image, &eye, DVec3::Z);
            v.probe = camera(&eye, &to_world, 0.0, 0);
        }
        for (i, (lamp, eye)) in scene.lamps.iter().enumerate() {
            let [outer, inner] = lamp.cone.unwrap_or([-2.0, -1.5]);
            let sun = lamp.kind == LampKind::Sun;
            v.lamps[i] = GpuLamp {
                place: if sun { unit(-lamp.dir) } else { place(lamp.place) },
                sun: sun as u32,
                color: lamp.color,
                radius: lamp.radius.max(1e-3),
                dir: unit(lamp.dir),
                outer,
                inner,
                area: (lamp.kind == LampKind::Area) as u32,
                pad: [0; 2],
                seen: GpuCamera::zeroed(),
            };
            if let (Some(eye), Some(Some(image))) = (eye, scene.lamp_depths.get(i))
                && image.size == maps
            {
                // A texel at the fluid is this wide, and the depth inside it can differ by about as much.
                let away = if eye.lens == Lens::Flat { 1.0 } else { (eye.place - to_world.transform_point3(f.origin.as_dvec3())).length() };
                let texel = if eye.lens == Lens::Round { std::f64::consts::PI / maps[1] as f64 } else { 2.0 * eye.right.length() / maps[0] as f64 };
                let bias = texel * away * 2.0 + f.spec.voxel as f64 * scale * 0.5;
                v.lamps[i].seen = camera(eye, &to_world, bias as f32, i);
            }
        }
        v
    }

    #[allow(clippy::too_many_arguments)]
    fn paint_one(&self, gpu: &Gpu, f: &mut Fluid, scene: &Scene, finer: u32, t: &Textures, from: &Flat, to: &Flat) {
        let mut view = self.view(f, scene, finer, t.maps);
        let size = scene.picture.size;
        gpu.queue.write_buffer(&self.view, 0, bytemuck::bytes_of(&view));
        // The light in the fluid is the same from wherever it is seen.
        let lit = f.lit.is_some();
        let kept = f.lit.take().unwrap_or_else(|| {
            let l = Lighting::new(gpu, f.dims);
            let more = gpu.volume("more light", l.light.dims);
            (l, more)
        });
        let (l, more) = &kept;
        let grid = || (0, f.uniform.as_entire_binding());
        let clamped = || (3, wgpu::BindingResource::Sampler(&self.clamped));
        let eye = || (5, self.view.as_entire_binding());
        let field = || (6, f.field.res());
        let busy = || (7, f.occupancy.res());
        let lamps = || (15, t.lamps.res());
        let g = [4; 3];
        if !f.spec.liquid && !lit {
            let mut enc = gpu.encoder();
            {
                let mut p = enc.begin_compute_pass(&Default::default());
                let b = self.light.bind(gpu, &[grid(), clamped(), eye(), field(), busy(), (10, l.light.res()), lamps(), (17, more.res())]);
                self.light.run(&mut p, &b, groups(l.light.dims, g));
                let b = self.embers.bind(gpu, &[clamped(), eye(), field(), (10, l.embers.res())]);
                self.embers.run(&mut p, &b, groups(l.embers.dims, g));
                let b = self.glow.bind(gpu, &[grid(), (9, l.embers.res()), (10, l.glow.res())]);
                self.glow.run(&mut p, &b, groups(l.glow.dims, g));
            }
            gpu.submit(enc);
        }
        let behind = || [(11, to.res()), (12, from.res()), (13, t.depth.res())];
        let (kernel, bind) = if f.spec.liquid {
            let [a, b, c] = behind();
            let k = &self.liquid_image;
            (k, k.bind(gpu, &[grid(), clamped(), eye(), field(), busy(), a, b, c, (14, t.around.res()), lamps()]))
        } else {
            let [a, b, c] = behind();
            let k = &self.gas_image;
            (k, k.bind(gpu, &[
                grid(), clamped(), eye(), field(), busy(), (8, l.light.res()), (9, l.glow.res()), a, b, c, (16, more.res()),
                (19, self.grain.res()), (2, wgpu::BindingResource::Sampler(&self.wrap)), (18, f.drift.as_ref().unwrap_or(&f.occupancy).res()),
            ]))
        };
        for y in (0..size[1]).step_by(TILE as usize) {
            for x in (0..size[0]).step_by(TILE as usize) {
                view.corner = [x, y];
                gpu.queue.write_buffer(&self.view, 0, bytemuck::bytes_of(&view));
                let mut enc = gpu.encoder();
                let count = [size[0] - x, size[1] - y].map(|n| n.min(TILE).div_ceil(8));
                kernel.run(&mut enc.begin_compute_pass(&Default::default()), &bind, [count[0], count[1], 1]);
                gpu.submit(enc);
            }
        }
        f.lit = Some(kept);
    }
}

struct Textures {
    pictures: [Flat; 2],
    depth: Flat,
    around: Flat,
    lamps: Flat,
    maps: [u32; 2],
}
