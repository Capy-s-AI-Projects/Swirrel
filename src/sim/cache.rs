//! Past frames kept on the GPU, so a run can be scrubbed and replayed.
//!
//! A run always fits: when memory is spent, every other frame is let go and later ones are kept half
//! as often. Asking for a frame that was let go gives the one just before it.

use super::Simulation;
use super::gas::DRIFT;
use crate::gpu::{Dims, Gpu, Kernel, Volume, cells, groups};
use std::collections::BTreeMap;

/// What the renderer needs from one frame: the visible field and which blocks have anything in them.
pub struct Snapshot {
    pub field: Volume,
    pub occupancy: Volume,
    /// How gas moves.
    pub drift: Option<Volume>,
}

struct Packed {
    field: wgpu::Buffer,
    occupancy: Volume,
    drift: Option<Volume>,
}

#[derive(Clone, Copy, PartialEq)]
struct Shape {
    field: Dims,
    occupancy: Dims,
    liquid: bool,
}

impl Shape {
    fn bytes(self) -> u64 {
        self.field_bytes() + self.drift().map_or(0, |d| cells(d) * 8)
    }

    fn drift(self) -> Option<Dims> {
        (!self.liquid).then(|| self.field.map(|n| n / DRIFT))
    }

    fn field_bytes(self) -> u64 {
        cells(self.field) * if self.liquid { 1 } else { 4 }
    }
}

struct Kernels {
    pack: Kernel,
    unpack: Kernel,
}

pub struct Cache {
    frames: BTreeMap<u32, Packed>,
    /// Emptied frames, ready to be filled again.
    spare: Vec<Packed>,
    shape: Option<Shape>,
    /// For gas and for liquid.
    kernels: [Option<Kernels>; 2],
    /// One frame, unpacked for drawing, and which it is.
    open: Option<Snapshot>,
    loaded: Option<u32>,
    /// The frame on screen when the rest was thrown away. It is still unpacked.
    held: Option<u32>,
    /// Frames 1 to `reach` have all been offered.
    reach: u32,
    /// One in this many frames is kept.
    stride: u32,
    limit: u64,
}

const LIMIT: u64 = 2 << 30;

impl Default for Cache {
    fn default() -> Self {
        Self {
            frames: BTreeMap::new(),
            spare: vec![],
            shape: None,
            kernels: [None, None],
            open: None,
            loaded: None,
            held: None,
            reach: 0,
            stride: 1,
            limit: LIMIT,
        }
    }
}

impl Cache {
    /// Uses at most this many bytes.
    pub fn with_limit(limit: u64) -> Self {
        Self { limit, ..Default::default() }
    }

    /// Keeps the simulation's current frame. Frames must be offered in order.
    pub fn store(&mut self, gpu: &Gpu, frame: u32, sim: &Simulation) {
        let shape = Shape { field: sim.field().dims, occupancy: sim.occupancy().dims, liquid: matches!(sim, Simulation::Liquid(_)) };
        if self.shape != Some(shape) {
            *self = Self { limit: self.limit, kernels: std::mem::take(&mut self.kernels), shape: Some(shape), ..Default::default() };
        }
        if frame != self.reach + 1 {
            return;
        }
        if !(frame - 1).is_multiple_of(self.stride) {
            self.reach = frame;
            return;
        }
        let Some(slot) = self.slot(gpu, shape, frame) else { return };
        self.reach = frame;
        let Some(slot) = slot else { return };
        self.prepare(gpu, shape.liquid);
        let k = &self.kernels[shape.liquid as usize].as_ref().unwrap().pack;
        let bind = k.bind(gpu, &[(0, sim.field().res()), (1, slot.field.as_entire_binding())]);
        let mut enc = gpu.encoder();
        k.run(&mut enc.begin_compute_pass(&Default::default()), &bind, dispatch(shape));
        copy(&mut enc, sim.occupancy(), &slot.occupancy);
        if let (Some(from), Some(to)) = (sim.drift(), &slot.drift) {
            copy(&mut enc, from, to);
        }
        gpu.submit(enc);
        if self.loaded == Some(frame) {
            self.loaded = None;
        }
        self.frames.insert(frame, slot);
    }

    /// Room for a frame, thinning out the others when there is none. `Some(None)` means this frame is
    /// one of those skipped, and `None` that not even one fits.
    fn slot(&mut self, gpu: &Gpu, shape: Shape, frame: u32) -> Option<Option<Packed>> {
        loop {
            if let Some(s) = self.spare.pop() {
                return Some(Some(s));
            }
            if (self.frames.len() as u64 + 1) * shape.bytes() <= self.limit {
                let made = gpu.checked(|| Packed {
                    field: gpu.storage("kept frame", shape.field_bytes()),
                    occupancy: gpu.volume_with("kept blocks", shape.occupancy, crate::gpu::RGBA16F, wgpu::TextureUsages::empty()),
                    drift: shape.drift().map(|d| gpu.volume_with("kept drift", d, crate::gpu::RGBA16F, wgpu::TextureUsages::empty())),
                });
                match made {
                    Ok(p) => return Some(Some(p)),
                    // The computer has less to give than hoped.
                    Err(_) => self.limit = self.frames.len() as u64 * shape.bytes(),
                }
            }
            if self.frames.len() < 2 {
                return None;
            }
            self.stride *= 2;
            let every = self.stride;
            let gone: Vec<u32> = self.frames.keys().copied().filter(|f| !(f - 1).is_multiple_of(every)).collect();
            self.spare.extend(gone.iter().filter_map(|f| self.frames.remove(f)));
            if !(frame - 1).is_multiple_of(every) {
                return Some(None);
            }
        }
    }

    fn prepare(&mut self, gpu: &Gpu, liquid: bool) {
        self.kernels[liquid as usize].get_or_insert_with(|| {
            let m = gpu.module("pack", &[include_str!("../shaders/pack.wgsl")]);
            let [pack, unpack] = if liquid { ["pack_liquid", "unpack_liquid"] } else { ["pack_gas", "unpack_gas"] };
            Kernels { pack: gpu.kernel(&m, pack), unpack: gpu.kernel(&m, unpack) }
        });
    }

    /// Unpacks a frame for drawing.
    pub fn open(&mut self, gpu: &Gpu, frame: u32) -> Option<&Snapshot> {
        let Some(kept) = self.kept(frame) else {
            return if self.held == Some(frame) { self.open.as_ref() } else { None };
        };
        if self.loaded != Some(kept) {
            let shape = self.shape?;
            self.prepare(gpu, shape.liquid);
            let p = &self.frames[&kept];
            let fits = |s: &Snapshot| s.field.dims == shape.field && s.occupancy.dims == shape.occupancy;
            if !self.open.as_ref().is_some_and(fits) {
                self.open = Some(Snapshot {
                    field: gpu.volume("open frame", shape.field),
                    occupancy: gpu.volume("open blocks", shape.occupancy),
                    drift: shape.drift().map(|d| gpu.volume("open drift", d)),
                });
            }
            let out = self.open.as_ref().unwrap();
            let k = &self.kernels[shape.liquid as usize].as_ref().unwrap().unpack;
            let bind = k.bind(gpu, &[(1, p.field.as_entire_binding()), (2, out.field.res())]);
            let mut enc = gpu.encoder();
            k.run(&mut enc.begin_compute_pass(&Default::default()), &bind, dispatch(shape));
            copy(&mut enc, &p.occupancy, &out.occupancy);
            if let (Some(from), Some(to)) = (&p.drift, &out.drift) {
                copy(&mut enc, from, to);
            }
            gpu.submit(enc);
            self.loaded = Some(kept);
            self.held = None;
        }
        self.open.as_ref()
    }

    /// Forgets frames from `first` on, except that `showing` can still be drawn.
    pub fn clear_from(&mut self, first: u32, showing: u32) {
        let loaded = self.loaded.is_some() && self.loaded == self.kept(showing);
        if self.kept(showing).is_some() {
            self.held = loaded.then_some(showing);
        }
        self.spare.extend(self.frames.split_off(&first).into_values());
        self.reach = self.reach.min(first.saturating_sub(1));
        if self.loaded.is_some_and(|l| l >= first) {
            self.loaded = None;
        }
        if self.frames.is_empty() {
            // The next run may be shorter, so it gets another chance to keep everything.
            (self.reach, self.stride) = (0, 1);
        }
    }

    /// The frame that stands in for this one, if the run got that far.
    pub fn kept(&self, frame: u32) -> Option<u32> {
        if frame > self.reach { None } else { self.frames.range(..=frame).next_back().map(|k| *k.0) }
    }

    pub fn has(&self, frame: u32) -> bool {
        self.kept(frame).is_some()
    }

    /// How far the kept run goes, or 0.
    pub fn reach(&self) -> u32 {
        if self.frames.is_empty() { 0 } else { self.reach }
    }
}

fn copy(enc: &mut wgpu::CommandEncoder, from: &Volume, to: &Volume) {
    enc.copy_texture_to_texture(from.texture.as_image_copy(), to.texture.as_image_copy(), from.texture.size());
}

fn dispatch(s: Shape) -> Dims {
    let [x, y, z] = s.field;
    groups([if s.liquid { x / 4 } else { x }, y, z], [4; 3])
}
