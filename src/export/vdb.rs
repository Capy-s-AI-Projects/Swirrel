//! Writes OpenVDB files (format 224) with zip compression and active-value masks, and reads them back.
//!
//! The layout is the standard 5-4-3 tree Blender, Houdini and others expect: a root map of 4096^3
//! nodes, each holding 32^3 children, each holding 16^3 leaves of 8^3 voxels.

use anyhow::{Context, Result, bail};
use flate2::{Compression, read::ZlibDecoder, write::ZlibEncoder};
use half::f16;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::io::{Read, Write};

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

/// A grid read back from one of our own files.
pub struct Loaded {
    pub name: String,
    pub voxel: f64,
    /// World position of the grid's lower corner.
    pub origin: [f64; 3],
    /// Values a voxel holds: 1, or 3 for a vector.
    pub parts: usize,
    leaves: Vec<([usize; 3], Vec<[f32; 3]>)>,
}

impl Loaded {
    /// Calls `f` with the place and value of each voxel that was written.
    pub fn each(&self, mut f: impl FnMut([usize; 3], [f32; 3])) {
        for (at, values) in &self.leaves {
            for (i, v) in values.iter().enumerate().filter(|(_, v)| **v != [0.0; 3]) {
                f([at[0] + (i >> 6), at[1] + (i >> 3 & 7), at[2] + (i & 7)], *v);
            }
        }
    }

    /// One past the furthest voxel written, in whole leaves.
    pub fn reach(&self) -> [usize; 3] {
        self.leaves.iter().fold([0; 3], |r, (at, _)| std::array::from_fn(|a| r[a].max(at[a] + 8)))
    }
}

struct In<'a>(&'a [u8]);

impl<'a> In<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.0.len() {
            bail!("the file ends too soon");
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn f64s(&mut self) -> Result<[f64; 3]> {
        let b = self.take(24)?;
        Ok(std::array::from_fn(|i| f64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap())))
    }
    fn str(&mut self) -> Result<String> {
        let n = self.u32()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn skip_meta(&mut self) -> Result<()> {
        for _ in 0..self.u32()? {
            self.str()?;
            self.str()?;
            let n = self.u32()? as usize;
            self.take(n)?;
        }
        Ok(())
    }
    fn mask(&mut self, words: usize) -> Result<Vec<usize>> {
        let b = self.take(words * 8)?;
        Ok((0..words * 64).filter(|i| b[i / 8] >> (i % 8) & 1 == 1).collect())
    }
    /// Which children a branch of the tree has. Ours never hold values themselves.
    fn node(&mut self, log2: usize) -> Result<Vec<usize>> {
        let words = (1 << (3 * log2)) / 64;
        let child = self.mask(words)?;
        if !self.mask(words)?.is_empty() || self.u8()? != 0 {
            bail!("only files written by Swirrel can be read");
        }
        Ok(child)
    }
}

/// Reads the named grids of a file `encode` wrote. Files from other programs are refused.
pub fn read(bytes: &[u8], names: &[&str]) -> Result<Vec<Loaded>> {
    let mut f = In(bytes);
    if f.i64()? != 0x5644_4220 {
        bail!("this is not an OpenVDB file");
    }
    if f.u32()? != VERSION {
        bail!("only files written by Swirrel can be read");
    }
    f.take(8 + 1 + 36)?;
    f.skip_meta()?;
    let mut out = vec![];
    for _ in 0..f.u32()? {
        let name = f.str()?;
        let kind = f.str()?;
        f.str()?;
        let [_, _, end] = [f.i64()?, f.i64()?, f.i64()?];
        if names.contains(&name.as_str()) {
            let parts = match kind.as_str() {
                "Tree_float_5_4_3_HalfFloat" => 1,
                "Tree_vec3s_5_4_3_HalfFloat" => 3,
                _ => bail!("only files written by Swirrel can be read"),
            };
            out.push(read_grid(&mut f, name, parts)?);
        }
        f = In(bytes.get(usize::try_from(end)?..).context("the file ends too soon")?);
    }
    Ok(out)
}

fn read_grid(f: &mut In, name: String, parts: usize) -> Result<Loaded> {
    if f.u32()? != COMPRESS {
        bail!("only files written by Swirrel can be read");
    }
    f.skip_meta()?;
    if f.str()? != "UniformScaleTranslateMap" {
        bail!("only files written by Swirrel can be read");
    }
    let centre = f.f64s()?;
    let voxel = f.f64s()?[0];
    f.take(24 * 4)?;
    f.take(4 + 4 * parts)?;
    let (tiles, children) = (f.u32()?, f.u32()?);
    if tiles != 0 {
        bail!("only files written by Swirrel can be read");
    }
    let place = |i: usize, bits: usize| [i >> (2 * bits), i >> bits & ((1 << bits) - 1), i & ((1 << bits) - 1)];
    let mut corners = vec![];
    for _ in 0..children {
        let root = [f.u32()?, f.u32()?, f.u32()?].map(|k| k as usize);
        for upper in f.node(5)? {
            let u = place(upper, 5);
            let lowers = f.node(4)?;
            for lower in &lowers {
                let l = place(*lower, 4);
                corners.push(std::array::from_fn(|a| root[a] + u[a] * 128 + l[a] * 8));
            }
            f.take(lowers.len() * 64)?;
        }
    }
    // Find where each leaf's block starts, then unpack them side by side.
    let mut blocks = vec![];
    for at in corners {
        let on = f.mask(8)?;
        if f.u8()? != 0 {
            bail!("only files written by Swirrel can be read");
        }
        let len = f.i64()?;
        blocks.push((at, on, len > 0, f.take(usize::try_from(len.unsigned_abs())?)?));
    }
    let leaves = blocks
        .into_par_iter()
        .map(|(at, on, packed, body)| {
            let mut raw = Vec::with_capacity(on.len() * 2 * parts);
            if packed {
                ZlibDecoder::new(body).take(LEAF as u64 * 8).read_to_end(&mut raw)?;
            } else {
                raw.extend_from_slice(body);
            }
            if raw.len() != on.len() * 2 * parts {
                bail!("the file is damaged");
            }
            let mut values = vec![[0.0; 3]; LEAF];
            for (i, v) in on.iter().zip(raw.chunks_exact(2 * parts)) {
                (0..parts).for_each(|c| values[*i][c] = f16::from_le_bytes([v[c * 2], v[c * 2 + 1]]).to_f32());
            }
            Ok((at, values))
        })
        .collect::<Result<_>>()?;
    Ok(Loaded { name, voxel, origin: centre.map(|c| c - 0.5 * voxel), parts, leaves })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_can_be_read_back() {
        // Long enough to need more than one branch at every level of the tree.
        let dims = [300, 20, 11];
        let place = |i: usize| [i % 300, i / 300 % 20, i / 6000];
        let density = |i: usize| if i.is_multiple_of(7) { (i % 1000) as f32 * 0.25 } else { 0.0 };
        let velocity = |i: usize| place(i).map(|c| c as f32 - 4.0);
        let grid = |name, data| Grid { name, dims, voxel: 0.05, origin: [-1.0, 2.0, 0.5], data, threshold: 1e-3 };
        let bytes = encode(&[grid("density", Data::Float(&density)), grid("velocity", Data::Vec3(&velocity))]);
        let got = read(&bytes, &["velocity", "density"]).unwrap();
        for (g, parts) in got.iter().zip([1, 3]) {
            assert_eq!(g.parts, parts);
            assert!((g.voxel - 0.05).abs() < 1e-12 && (0..3).all(|a| (g.origin[a] - [-1.0, 2.0, 0.5][a]).abs() < 1e-9));
            assert_eq!(g.reach(), [304, 24, 16]);
            let mut all = vec![[0.0f32; 3]; 300 * 20 * 11];
            g.each(|[x, y, z], v| all[x + 300 * (y + 20 * z)] = v);
            for (i, v) in all.iter().enumerate() {
                assert_eq!(*v, if parts == 1 { [density(i), 0.0, 0.0] } else { velocity(i) });
            }
        }
        assert_eq!(read(&bytes, &["density"]).unwrap().len(), 1);
        for cut in (0..bytes.len()).step_by(997) {
            assert!(read(&bytes[..cut], &["density", "velocity"]).is_err());
        }
        assert!(read(b"hello, this is some other file", &[]).is_err());
    }
}
