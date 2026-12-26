//! What the solvers and renderer consume: a flat description of one moment in time.
//! The node graph evaluates to this. Units are metres, seconds and Blender's Z-up axes.

use bytemuck::{Pod, Zeroable};
use glam::{EulerRot, Mat3, Vec3};
use std::sync::Arc;

pub const MAX_ITEMS: usize = 16;

#[derive(Clone, Debug, PartialEq)]
pub struct Scene {
    pub fluid: Fluid,
    pub domain: Domain,
    pub emitters: Vec<Emitter>,
    pub colliders: Vec<Shape>,
    pub forces: Vec<Force>,
    pub look: Look,
    pub fps: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Fluid {
    Gas(GasParams),
    Liquid(LiquidParams),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Domain {
    /// Centre of the floor.
    pub base: Vec3,
    pub size: Vec3,
    /// Cells along the longest side.
    pub resolution: u32,
    /// Bits: -x +x -y +y -z +z. Set means fluid may leave.
    pub open_walls: u32,
}

impl Domain {
    pub fn voxel(&self) -> f32 {
        self.size.max_element().max(1e-3) / self.resolution as f32
    }

    /// Cell counts, rounded to multiples of 8 so tiles and multigrid levels line up.
    pub fn dims(&self) -> [u32; 3] {
        (self.size / self.voxel()).to_array().map(|n| ((n / 8.0).round() as u32).max(1) * 8)
    }

    pub fn extent(&self) -> Vec3 {
        Vec3::from(self.dims().map(|n| n as f32)) * self.voxel()
    }

    pub fn origin(&self) -> Vec3 {
        let e = self.extent();
        self.base - Vec3::new(e.x * 0.5, e.y * 0.5, 0.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ShapeKind {
    Sphere,
    Box,
    Cylinder,
    Torus,
    Mesh,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    pub kind: ShapeKind,
    pub pos: Vec3,
    /// Full extents along each local axis. A torus uses x for its diameter and z for its thickness.
    pub size: Vec3,
    /// Euler XYZ in degrees, as Blender shows it.
    pub rot: Vec3,
    pub vel: Vec3,
    /// Turning speed about `pos`, radians per second.
    pub spin: Vec3,
    /// Scales the velocities an animated mesh carries. 0 for anything rigid.
    pub flex: f32,
    pub mesh: Option<Arc<crate::mesh::MeshField>>,
}

impl Shape {
    /// Its size without the empty margin around a mesh.
    pub fn solid_size(&self) -> Vec3 {
        if self.mesh.is_some() { self.size / crate::mesh::PAD } else { self.size }
    }

    /// Roughly how much it holds, in cubic metres. Never too little.
    pub fn volume(&self) -> f32 {
        self.size.element_product() * self.mesh.as_ref().map_or(1.0, |m| m.filled())
    }

    /// Whether all of `other` is buried in this mesh.
    pub fn buries(&self, other: &Shape) -> bool {
        let Some(mesh) = &self.mesh else { return false };
        let (from, to) = (turned(other.rot), turned(self.rot).transpose());
        let half = other.solid_size() * 0.5;
        (0..9).all(|i| {
            let sign = |bit: i32| if i & bit == 0 { 1.0 } else { -1.0 };
            let corner = if i == 8 { Vec3::ZERO } else { half * Vec3::new(sign(1), sign(2), sign(4)) };
            mesh.inside(to * (other.pos + from * corner - self.pos) / self.size + 0.5)
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Emitter {
    pub shape: Shape,
    pub on: bool,
    pub vel: Vec3,
    pub density: f32,
    pub temperature: f32,
    pub fuel: f32,
    /// How quickly the fluid inside reaches those values, per second.
    pub rate: f32,
    pub noise: f32,
    pub noise_scale: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ForceKind {
    Wind,
    Turbulence,
    Vortex,
    Attractor,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Force {
    pub kind: ForceKind,
    pub pos: Vec3,
    pub dir: Vec3,
    pub strength: f32,
    pub radius: f32,
    /// Turbulence: swirl size in metres.
    pub scale: f32,
    /// Turbulence: how fast the pattern changes.
    pub speed: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GasParams {
    pub buoyancy: f32,
    pub weight: f32,
    pub vorticity: f32,
    pub detail: f32,
    pub dissipation: f32,
    pub cooling: f32,
    pub burn_rate: f32,
    pub ignition: f32,
    pub heat: f32,
    pub soot: f32,
    pub expansion: f32,
    pub drag: f32,
    pub quality: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiquidParams {
    pub gravity: f32,
    /// 0 is calm (APIC), 1 keeps every splash (FLIP).
    pub splash: f32,
    pub viscosity: f32,
    pub max_particles: u32,
    pub smoothing: u32,
    pub quality: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    pub color: Vec3,
    pub density: f32,
    pub anisotropy: f32,
    pub flame: f32,
    pub kelvin: f32,
    /// Liquid: how far light travels before being tinted, in metres.
    pub clarity: f32,
    pub ior: f32,
    /// Gas: thicker where it is thick and thinner where it is thin.
    pub contrast: f32,
    /// Gas: strength of the noise that adds detail finer than the grid.
    pub detail: f32,
    /// Seconds into the run, which moves that noise.
    pub time: f32,
    pub sun_dir: Vec3,
    pub sun: f32,
    pub ambient: f32,
    pub exposure: f32,
    pub background: Vec3,
    pub ground: bool,
}

impl Default for Look {
    fn default() -> Self {
        Self {
            color: Vec3::splat(0.8),
            density: 12.0,
            anisotropy: 0.2,
            flame: 3.0,
            kelvin: 1500.0,
            clarity: 1.5,
            ior: 1.33,
            contrast: 0.0,
            detail: 0.0,
            time: 0.0,
            sun_dir: Vec3::new(0.5, -0.45, 0.75),
            sun: 3.0,
            ambient: 0.6,
            exposure: 1.0,
            background: Vec3::splat(0.02),
            ground: true,
        }
    }
}

/// Rotation from the angles Blender shows. Its XYZ order turns about X first.
pub fn turned(degrees: Vec3) -> Mat3 {
    let r = degrees * std::f32::consts::PI / 180.0;
    Mat3::from_euler(EulerRot::ZYX, r.z, r.y, r.x)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuShape {
    pos: Vec3,
    kind: u32,
    size: Vec3,
    mesh: u32,
    /// Rows of the world-to-local rotation, with the spin in the last column.
    rows: [[f32; 4]; 3],
    vel: Vec3,
    flex: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuEmitter {
    shape: GpuShape,
    vel: Vec3,
    density: f32,
    temperature: f32,
    fuel: f32,
    rate: f32,
    noise: f32,
    noise_scale: f32,
    pad: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuForce {
    pos: Vec3,
    kind: u32,
    dir: Vec3,
    strength: f32,
    radius: f32,
    scale: f32,
    speed: f32,
    pad: f32,
}

/// Mirrors `Sim` in `common.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SimUniform {
    dims: [u32; 3],
    pub step: u32,
    origin: Vec3,
    h: f32,
    pub dt: f32,
    pub time: f32,
    emitter_count: u32,
    collider_count: u32,
    force_count: u32,
    open_walls: u32,
    pad: [u32; 2],
    /// Gas: buoyancy, weight, vorticity, detail, dissipation, cooling, burn_rate, ignition,
    /// heat, soot, expansion, drag. Liquid: gravity, splash, viscosity.
    params: [[f32; 4]; 3],
    emitters: [GpuEmitter; MAX_ITEMS],
    colliders: [GpuShape; MAX_ITEMS],
    forces: [GpuForce; MAX_ITEMS],
}

/// Distinct meshes in the order the shader's atlas stores them.
pub fn mesh_slots(scene: &Scene) -> Vec<Arc<crate::mesh::MeshField>> {
    let mut out: Vec<Arc<crate::mesh::MeshField>> = vec![];
    for m in scene.emitters.iter().map(|e| &e.shape).chain(&scene.colliders).filter_map(|s| s.mesh.as_ref()) {
        if !out.iter().any(|o| Arc::ptr_eq(o, m)) && out.len() < crate::mesh::MAX_MESHES {
            out.push(m.clone());
        }
    }
    out
}

impl SimUniform {
    /// Only the grid, for drawing a fluid that is not being simulated.
    pub fn grid(dims: [u32; 3], origin: Vec3, voxel: f32) -> Self {
        Self { dims, origin, h: voxel, ..Self::zeroed() }
    }

    pub fn new(scene: &Scene, dt: f32, time: f32) -> Self {
        let slots = mesh_slots(scene);
        let shape = |s: &Shape| {
            let m = turned(s.rot);
            let row = |a: Vec3, spin: f32| [a.x, a.y, a.z, spin];
            GpuShape {
                pos: s.pos,
                kind: s.kind as u32,
                size: s.size.max(Vec3::splat(1e-4)),
                mesh: s.mesh.as_ref().and_then(|m| slots.iter().position(|o| Arc::ptr_eq(o, m))).unwrap_or(0) as u32,
                rows: [row(m.x_axis, s.spin.x), row(m.y_axis, s.spin.y), row(m.z_axis, s.spin.z)],
                vel: s.vel,
                flex: s.flex,
            }
        };
        let mut u = Self::zeroed();
        u.dims = scene.domain.dims();
        u.origin = scene.domain.origin();
        u.h = scene.domain.voxel();
        u.dt = dt;
        u.time = time;
        u.open_walls = scene.domain.open_walls;
        u.params = match &scene.fluid {
            Fluid::Gas(g) => [
                [g.buoyancy, g.weight, g.vorticity, g.detail],
                [g.dissipation, g.cooling, g.burn_rate, g.ignition],
                [g.heat, g.soot, g.expansion, g.drag],
            ],
            Fluid::Liquid(l) => [[l.gravity, l.splash, l.viscosity, 0.0], [0.0; 4], [0.0; 4]],
        };
        for e in scene.emitters.iter().filter(|e| e.on).take(MAX_ITEMS) {
            u.emitters[u.emitter_count as usize] = GpuEmitter {
                shape: shape(&e.shape),
                vel: e.vel,
                density: e.density,
                temperature: e.temperature,
                fuel: e.fuel,
                rate: e.rate,
                noise: e.noise,
                noise_scale: e.noise_scale.max(1e-3),
                pad: [0.0; 3],
            };
            u.emitter_count += 1;
        }
        for c in scene.colliders.iter().take(MAX_ITEMS) {
            u.colliders[u.collider_count as usize] = shape(c);
            u.collider_count += 1;
        }
        for f in scene.forces.iter().take(MAX_ITEMS) {
            u.forces[u.force_count as usize] = GpuForce {
                pos: f.pos,
                kind: f.kind as u32,
                dir: f.dir,
                strength: f.strength,
                radius: f.radius.max(1e-3),
                scale: f.scale.max(1e-3),
                speed: f.speed,
                pad: 0.0,
            };
            u.force_count += 1;
        }
        u
    }
}
