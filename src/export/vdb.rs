//! Writes OpenVDB files (format 224) with zip compression and active-value masks.
//!
//! The layout is the standard 5-4-3 tree Blender, Houdini and others expect: a root map of 4096^3
//! nodes, each holding 32^3 children, each holding 16^3 leaves of 8^3 voxels.

use anyhow::Result;
use flate2::{Compression, write::ZlibEncoder};
use half::f16;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::io::Write;

pub struct Grid<'a> {
    pub name: &'a str,
    pub dims: [usize; 3],
    /// Metres per voxel.
    pub voxel: f64,
    /// World position of the grid's lower corner.
    pub origin: [f64; 3],
    pub data: Data<'a>,
    /// Voxels whose largest component is at or below this are left out.
    pub threshold: f32,
}

/// Returns values by voxel index, x fastest.
pub enum Data<'a> {
    Float(&'a (dyn Fn(usize) -> f32 + Sync)),
    Vec3(&'a (dyn Fn(usize) -> [f32; 3] + Sync)),
}

const VERSION: u32 = 224;
const COMPRESS: u32 = 0x1 | 0x2; // zip | active mask
const LEAF: usize = 512;

/// One leaf: which voxels are on, and all values with components side by side.
struct Leaf {
    mask: [u64; 8],
    bytes: Vec<u8>,
}

#[derive(Default)]
struct Out(Vec<u8>);

impl Out {
    fn u32(&mut self, v: u32) {
        self.0.extend(v.to_le_bytes());
    }
    fn i64(&mut self, v: i64) {
        self.0.extend(v.to_le_bytes());
    }
    fn f64s(&mut self, v: &[f64]) {
        v.iter().for_each(|x| self.0.extend(x.to_le_bytes()));
    }
    fn str(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.0.extend(s.as_bytes());
    }
    fn meta(&mut self, name: &str, kind: &str, value: &[u8]) {
        self.str(name);
        self.str(kind);
        self.u32(value.len() as u32);
        self.0.extend(value);
    }
    fn mask(&mut self, m: &[u64]) {
        m.iter().for_each(|w| self.0.extend(w.to_le_bytes()));
    }
}

/// Zip block as OpenVDB reads it: a length, or minus the length when stored raw.
fn zip(raw: &[u8]) -> Vec<u8> {
    let mut e = ZlibEncoder::new(Vec::new(), Compression::default());
    e.write_all(raw).expect("writing to memory");
    let packed = e.finish().expect("writing to memory");
    let (len, body) = if packed.len() < raw.len() { (packed.len() as i64, &packed[..]) } else { (-(raw.len() as i64), raw) };
    let mut out = len.to_le_bytes().to_vec();
    out.extend(body);
    out
}

fn set(mask: &mut [u64], i: usize) {
    mask[i / 64] |= 1 << (i % 64);
}

fn make_leaf(g: &Grid, at: [usize; 3]) -> Option<Leaf> {
    let parts = if matches!(g.data, Data::Vec3(_)) { 3 } else { 1 };
    let mut mask = [0u64; 8];
    let mut raw = Vec::with_capacity(LEAF * 2 * parts);
    for i in 0..LEAF {
        // VDB leaves run z fastest.
        let c = [at[0] * 8 + (i >> 6), at[1] * 8 + (i >> 3 & 7), at[2] * 8 + (i & 7)];
        if (0..3).any(|a| c[a] >= g.dims[a]) {
            continue;
        }
        let idx = c[0] + g.dims[0] * (c[1] + g.dims[1] * c[2]);
        let v = match &g.data {
            Data::Float(f) => [f(idx), 0.0, 0.0],
            Data::Vec3(f) => f(idx),
        };
        let v = v.map(|x| if x.is_finite() { x } else { 0.0 });
        if v.iter().any(|x| x.abs() > g.threshold) {
            set(&mut mask, i);
            v[..parts].iter().for_each(|&x| raw.extend(f16::from_f32(x).to_le_bytes()));
        }
    }
    // Byte 0: inactive voxels are all background, and only active ones follow.
    (!raw.is_empty()).then(|| Leaf { mask, bytes: [vec![0u8], zip(&raw)].concat() })
}

fn internal_node(out: &mut Out, log2: usize, children: impl Iterator<Item = usize>) {
    let words = (1usize << (3 * log2)) / 64;
    let mut child = vec![0u64; words];
    children.for_each(|i| set(&mut child, i));
    out.mask(&child);
    out.mask(&vec![0u64; words]);
    // No active tiles. Half-float grids write nothing at all for an empty value block.
    out.0.push(0);
}

fn write_grid(out: &mut Out, g: &Grid) -> [usize; 3] {
    let vec = matches!(g.data, Data::Vec3(_));
    let start = out.0.len();
    out.u32(COMPRESS);

    out.u32(if vec { 5 } else { 4 });
    out.meta("class", "string", if vec { b"unknown" } else { b"fog volume" });
    out.meta("file_compression", "string", b"zip + active values");
    out.meta("is_saved_as_half_float", "bool", &[1]);
    out.meta("name", "string", g.name.as_bytes());
    if vec {
        out.meta("vector_type", "string", b"contravariant relative");
    }

    let v = g.voxel;
    out.str("UniformScaleTranslateMap");
    // Voxel centres sit half a voxel in from the corner.
    out.f64s(&g.origin.map(|o| o + 0.5 * v));
    out.f64s(&[v; 3]);
    out.f64s(&[v; 3]);
    out.f64s(&[1.0 / v; 3]);
    out.f64s(&[1.0 / (v * v); 3]);
    out.f64s(&[0.5 / v; 3]);

    let n = g.dims.map(|d| d.div_ceil(8));
    // Offsets inside each node also run z fastest, so sorted keys give OpenVDB's order.
    // Position in the tree: root key, then offsets in the upper and lower nodes.
    type Place = ([usize; 3], usize, usize);
    let leaves: Vec<(Place, Leaf)> = (0..n[0] * n[1] * n[2])
        .into_par_iter()
        .filter_map(|i| {
            let c = [i % n[0], i / n[0] % n[1], i / n[0] / n[1]];
            let leaf = make_leaf(g, c)?;
            let within = |shift: usize, bits: usize| {
                let m = (1 << bits) - 1;
                ((c[0] >> shift & m) << (2 * bits)) | ((c[1] >> shift & m) << bits) | (c[2] >> shift & m)
            };
            Some(((c.map(|x| x >> 9), within(4, 5), within(0, 4)), leaf))
        })
        .collect();
    let mut tree: BTreeMap<[usize; 3], BTreeMap<usize, BTreeMap<usize, Leaf>>> = BTreeMap::new();
    for ((root, upper, lower), leaf) in leaves {
        tree.entry(root).or_default().entry(upper).or_default().insert(lower, leaf);
    }

    out.u32(1); // buffer count
    out.0.extend(vec![0u8; if vec { 12 } else { 4 }]); // background
    out.u32(0); // tiles
    out.u32(tree.len() as u32);
    for (key, uppers) in &tree {
        key.iter().for_each(|k| out.u32((k * 4096) as u32));
        internal_node(out, 5, uppers.keys().copied());
        for lowers in uppers.values() {
            internal_node(out, 4, lowers.keys().copied());
            lowers.values().for_each(|l| out.mask(&l.mask));
        }
    }
    let blocks = out.0.len();
    for l in tree.values().flat_map(|u| u.values()).flat_map(|l| l.values()) {
        out.mask(&l.mask);
        out.0.extend(&l.bytes);
    }
    [start, blocks, out.0.len()]
}

pub fn encode(grids: &[Grid]) -> Vec<u8> {
    let mut out = Out::default();
    out.i64(0x5644_4220);
    out.u32(VERSION);
    out.u32(12); // library version that wrote it: 12.0
    out.u32(0);
    out.0.push(1); // grid offsets present
    out.0.extend(b"53776972-7265-6c00-8000-000000000001");
    out.u32(1);
    out.meta("creator", "string", concat!("Swirrel ", env!("CARGO_PKG_VERSION")).as_bytes());
    out.u32(grids.len() as u32);
    for g in grids {
        out.str(g.name);
        out.str(if matches!(g.data, Data::Vec3(_)) { "Tree_vec3s_5_4_3_HalfFloat" } else { "Tree_float_5_4_3_HalfFloat" });
        out.str("");
        let at = out.0.len();
        out.0.extend([0u8; 24]);
        for (i, p) in write_grid(&mut out, g).iter().enumerate() {
            out.0[at + i * 8..at + i * 8 + 8].copy_from_slice(&(*p as i64).to_le_bytes());
        }
    }
    out.0
}

pub fn write(path: &std::path::Path, grids: &[Grid]) -> Result<()> {
    std::fs::write(path, encode(grids))?;
    Ok(())
}
