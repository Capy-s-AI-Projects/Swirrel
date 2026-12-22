//! Pictures of past frames kept on the GPU, so a run can be scrubbed and replayed.

use super::Simulation;
use crate::gpu::{Dims, Gpu, Volume};
use std::collections::BTreeMap;

/// What the renderer needs from one frame: the visible field and which blocks have anything in them.
pub struct Snapshot {
    pub field: Volume,
    pub occupancy: Volume,
}

pub struct Cache {
    frames: BTreeMap<u32, Snapshot>,
    /// The frame on screen when the rest was thrown away.
    held: Option<(u32, Snapshot)>,
    /// Emptied snapshots, ready to be filled again.
    spare: Vec<Snapshot>,
    limit: u64,
}

const LIMIT: u64 = 2 << 30;

fn bytes(d: Dims) -> u64 {
    d.iter().map(|&n| n as u64).product::<u64>() * 8
}

impl Default for Cache {
    fn default() -> Self {
        Self { frames: BTreeMap::new(), held: None, spare: vec![], limit: LIMIT }
    }
}

impl Cache {
    /// Copies the simulation's current frame, unless there is no room left.
    pub fn store(&mut self, gpu: &Gpu, frame: u32, sim: &Simulation) {
        let (field, occupancy) = (sim.field(), sim.occupancy());
        if self.frames.contains_key(&frame) {
            return;
        }
        self.spare.retain(|s| s.field.dims == field.dims && s.occupancy.dims == occupancy.dims);
        let snap = match self.spare.pop() {
            Some(s) => s,
            None => {
                let each = bytes(field.dims) + bytes(occupancy.dims);
                if (self.frames.len() as u64 + 1) * each > self.limit {
                    return;
                }
                let like = |v: &Volume| gpu.volume_with("cached frame", v.dims, v.texture.format(), wgpu::TextureUsages::empty());
                Snapshot { field: like(field), occupancy: like(occupancy) }
            }
        };
        let mut enc = gpu.encoder();
        for (from, to) in [(field, &snap.field), (occupancy, &snap.occupancy)] {
            enc.copy_texture_to_texture(from.texture.as_image_copy(), to.texture.as_image_copy(), from.texture.size());
        }
        gpu.submit(enc);
        self.frames.insert(frame, snap);
    }

    /// Forgets frames from `first` on, except that `showing` can still be drawn.
    pub fn clear_from(&mut self, first: u32, showing: u32) {
        let mut gone = self.frames.split_off(&first);
        if let Some(s) = gone.remove(&showing) {
            self.spare.extend(self.held.replace((showing, s)).map(|h| h.1));
        }
        self.spare.extend(gone.into_values());
    }

    /// The latest frame kept, or 0.
    pub fn last(&self) -> u32 {
        self.frames.keys().next_back().copied().unwrap_or(0)
    }

    pub fn has(&self, frame: u32) -> bool {
        self.frames.contains_key(&frame)
    }

    pub fn get(&self, frame: u32) -> Option<&Snapshot> {
        self.frames.get(&frame).or(self.held.as_ref().filter(|h| h.0 == frame).map(|h| &h.1))
    }

    /// Whether every frame up to `last` can be replayed.
    pub fn complete(&self, last: u32) -> bool {
        self.frames.range(1..=last).count() as u32 == last
    }

    /// Runs of cached frames, first and last.
    pub fn runs(&self) -> Vec<(u32, u32)> {
        let mut out: Vec<(u32, u32)> = vec![];
        for &f in self.frames.keys() {
            match out.last_mut() {
                Some(r) if r.1 + 1 == f => r.1 = f,
                _ => out.push((f, f)),
            }
        }
        out
    }
}
