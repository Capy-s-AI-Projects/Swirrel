//! Meshes as shapes: still ones from OBJ files, and moving ones sent over from Blender. Each becomes
//! a small distance field that also remembers how fast the surface moves.

use anyhow::{Context, Result, bail};
use glam::Vec3;
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;

pub const FIELD: usize = 64;
pub const MAX_MESHES: usize = 4;

/// A mesh sampled on a FIELD^3 grid over its padded bounding box. Each cell holds the signed distance
/// to the surface, in units of the box's shortest side, and the velocity of the nearest surface.
#[derive(Debug)]
pub struct MeshField {
    pub field: Vec<[f32; 4]>,
    pub centre: Vec3,
    /// Full size of the padded box.
    pub size: Vec3,
}

/// The box is this much larger than the mesh, so the surface never touches its edge.
pub const PAD: f32 = 1.1;

impl PartialEq for MeshField {
    fn eq(&self, o: &Self) -> bool {
        std::ptr::eq(self, o)
    }
}

type Tri = [Vec3; 3];

pub fn parse_obj(text: &str) -> Result<Vec<Tri>> {
    let mut verts = vec![];
    let mut tris = vec![];
    for line in text.lines() {
        let mut w = line.split_whitespace();
        match w.next() {
            Some("v") => {
                let p: Vec<f32> = w.take(3).filter_map(|s| s.parse().ok()).collect();
                if p.len() < 3 {
                    bail!("bad vertex line: {line}");
                }
                // OBJ files are Y-up by convention, Swirrel and Blender are Z-up.
                verts.push(Vec3::new(p[0], -p[2], p[1]));
            }
            Some("f") => {
                let mut idx = vec![];
                for s in w {
                    let i: i64 = s.split('/').next().unwrap_or("").parse()?;
                    let i = if i < 0 { verts.len() as i64 + i } else { i - 1 };
                    match verts.get(i as usize) {
                        Some(v) => idx.push(*v),
                        None => bail!("face refers to a missing vertex: {line}"),
                    }
                }
                for k in 1..idx.len().saturating_sub(1) {
                    tris.push([idx[0], idx[k], idx[k + 1]]);
                }
            }
            _ => {}
        }
    }
    if tris.is_empty() {
        bail!("no faces found");
    }
    Ok(tris)
}

/// Weights of the point on a triangle nearest to `p`.
fn nearest(p: Vec3, [a, b, c]: &Tri) -> [f32; 3] {
    let (ab, ac, ap) = (*b - *a, *c - *a, p - *a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return [1.0, 0.0, 0.0];
    }
    let bp = p - *b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return [0.0, 1.0, 0.0];
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let t = d1 / (d1 - d3);
        return [1.0 - t, t, 0.0];
    }
    let cp = p - *c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return [0.0, 0.0, 1.0];
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let t = d2 / (d2 - d6);
        return [1.0 - t, 0.0, t];
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return [0.0, 1.0 - t, t];
    }
    let k = 1.0 / (va + vb + vc);
    [(vb + vc).mul_add(-k, 1.0), vb * k, vc * k]
}

/// What a grid cell knows about the surface so far.
#[derive(Clone, Copy)]
struct Near {
    point: Vec3,
    vel: Vec3,
    d2: f32,
}

impl Near {
    /// Takes over a neighbour's nearest point if it is closer to this cell too.
    fn learn(&mut self, from: Near, p: Vec3) {
        if from.d2 < f32::INFINITY {
            let d2 = p.distance_squared(from.point);
            if d2 < self.d2 {
                *self = Near { d2, ..from };
            }
        }
    }
}

const N: usize = FIELD;

/// For each line of cells along `axis`, how many times the surface has been crossed by each cell,
/// counting entering and leaving with opposite signs. Not zero means inside.
fn crossings(tris: &[Tri], lo: Vec3, cell: Vec3, axis: usize) -> Vec<i16> {
    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
    let stride = [1, N, N * N];
    let mut n = vec![0i16; N * N * N];
    // Lines sit slightly off the cell centres so they never run exactly along an edge.
    let line = |i: usize, a: usize| lo[a] + (i as f32 + 0.5 + [0.00137, 0.00251, 0.00193][a]) * cell[a];
    for t in tris {
        let area = (t[1][u] - t[0][u]) * (t[2][v] - t[0][v]) - (t[2][u] - t[0][u]) * (t[1][v] - t[0][v]);
        if area == 0.0 {
            continue;
        }
        let range = |a: usize| {
            let (min, max) = (t[0][a].min(t[1][a]).min(t[2][a]), t[0][a].max(t[1][a]).max(t[2][a]));
            let at = |x: f32| (((x - lo[a]) / cell[a] - 0.5).floor().max(0.0) as usize).min(N - 1);
            at(min)..=(at(max) + 1).min(N - 1)
        };
        for j in range(v) {
            for i in range(u) {
                let (x, y) = (line(i, u), line(j, v));
                let w = |a: &Vec3, b: &Vec3| ((b[u] - a[u]) * (y - a[v]) - (x - a[u]) * (b[v] - a[v])) / area;
                let (w0, w1, w2) = (w(&t[1], &t[2]), w(&t[2], &t[0]), w(&t[0], &t[1]));
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let hit = w0 * t[0][axis] + w1 * t[1][axis] + w2 * t[2][axis];
                let k = ((hit - lo[axis]) / cell[axis] - 0.5).ceil().max(0.0) as usize;
                if k < N {
                    n[k * stride[axis] + i * stride[u] + j * stride[v]] += if area > 0.0 { 1 } else { -1 };
                }
            }
        }
    }
    let s = stride[axis];
    for i in 0..n.len() {
        if !(i / s).is_multiple_of(N) {
            n[i] += n[i - s];
        }
    }
    n
}

impl MeshField {
    /// Whether a point is inside the mesh. The box runs from 0 to 1. Always no if only the box is known,
    /// as while fitting the domain.
    pub fn inside(&self, at: Vec3) -> bool {
        if self.field.is_empty() || at.min_element() < 0.0 || at.max_element() >= 1.0 {
            return false;
        }
        let [x, y, z] = (at * N as f32).to_array().map(|v| v as usize);
        self.field[x + N * (y + N * z)][0] < 0.0
    }

    /// How much of the box is inside the mesh, from 0 to 1.
    pub fn filled(&self) -> f32 {
        if self.field.is_empty() {
            return 1.0;
        }
        self.field.iter().filter(|c| c[0] < 0.0).count() as f32 / self.field.len() as f32
    }

    pub fn load(path: &Path) -> Result<Self> {
        let tris = parse_obj(&std::fs::read_to_string(path)?)?;
        let still = vec![[Vec3::ZERO; 3]; tris.len()];
        Self::from_triangles(&tris, &still)
    }

    /// `vels` holds the velocity of each corner.
    pub fn from_triangles(tris: &[Tri], vels: &[Tri]) -> Result<Self> {
        let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for v in tris.iter().flatten() {
            lo = lo.min(*v);
            hi = hi.max(*v);
        }
        let longest = (hi - lo).max_element();
        if !longest.is_finite() || longest <= 0.0 {
            bail!("the mesh has no size");
        }
        let size = (hi - lo).max(Vec3::splat(0.04 * longest)) * PAD;
        let centre = (lo + hi) * 0.5;
        let lo = centre - size * 0.5;
        let cell = size / N as f32;
        let at = |x: usize, y: usize, z: usize| lo + (Vec3::new(x as f32, y as f32, z as f32) + 0.5) * cell;

        // Exact distances close to the surface, one layer of cells at a time.
        const BAND: f32 = 1.75;
        let span = |t: &Tri, a: usize| {
            let (min, max) = (t[0][a].min(t[1][a]).min(t[2][a]), t[0][a].max(t[1][a]).max(t[2][a]));
            let first = ((min - lo[a]) / cell[a] - 0.5 - BAND).ceil().max(0.0) as usize;
            let last = ((max - lo[a]) / cell[a] - 0.5 + BAND).floor().max(0.0) as usize;
            (first, last.min(N - 1))
        };
        let mut layers: Vec<Vec<u32>> = vec![vec![]; N];
        for (i, t) in tris.iter().enumerate() {
            let (a, b) = span(t, 2);
            layers[a..=b].iter_mut().for_each(|l| l.push(i as u32));
        }
        let mut near = vec![Near { point: Vec3::ZERO, vel: Vec3::ZERO, d2: f32::INFINITY }; N * N * N];
        near.par_chunks_mut(N * N).zip(&layers).enumerate().for_each(|(z, (layer, list))| {
            for &i in list {
                let (t, v) = (&tris[i as usize], &vels[i as usize]);
                let ((x0, x1), (y0, y1)) = (span(t, 0), span(t, 1));
                for y in y0..=y1 {
                    for x in x0..=x1 {
                        let p = at(x, y, z);
                        let w = nearest(p, t);
                        let point = t[0] * w[0] + t[1] * w[1] + t[2] * w[2];
                        let d2 = p.distance_squared(point);
                        let c = &mut layer[x + N * y];
                        if d2 < c.d2 {
                            *c = Near { point, vel: v[0] * w[0] + v[1] * w[1] + v[2] * w[2], d2 };
                        }
                    }
                }
            }
        });

        // Everything further away learns its nearest point from its neighbours.
        for _ in 0..2 {
            for up in [true, false] {
                for i in 1..N {
                    let (z, back) = if up { (i, i - 1) } else { (N - 1 - i, N - i) };
                    let (low, high) = near.split_at_mut(z.max(back) * N * N);
                    let (to, from) = if up { (&mut high[..N * N], &low[back * N * N..]) } else { (&mut low[z * N * N..], &high[..N * N]) };
                    for (k, (c, o)) in to.iter_mut().zip(from).enumerate() {
                        c.learn(*o, at(k % N, k / N, z));
                    }
                }
            }
            near.par_chunks_mut(N * N).enumerate().for_each(|(z, l)| {
                for step in [1, N] {
                    for k in 0..N * N {
                        if k / step % N > 0 {
                            let from = l[k - step];
                            l[k].learn(from, at(k % N, k / N, z));
                        }
                    }
                    for k in (0..N * N).rev() {
                        if k / step % N < N - 1 {
                            let from = l[k + step];
                            l[k].learn(from, at(k % N, k / N, z));
                        }
                    }
                }
            });
        }

        // Three directions vote on what is inside, so a hole in the mesh cannot spill along one.
        let (x, (y, z)) = rayon::join(
            || crossings(tris, lo, cell, 0),
            || rayon::join(|| crossings(tris, lo, cell, 1), || crossings(tris, lo, cell, 2)),
        );
        let inside = |i: usize| [x[i], y[i], z[i]].iter().filter(|n| **n != 0).count() >= 2;
        // A sheet encloses nothing, so give it a little thickness.
        let sheet = if (0..N * N * N).into_par_iter().any(inside) { 0.0 } else { cell.max_element() * 0.8 };
        let shortest = size.min_element();
        let field = near
            .par_iter()
            .enumerate()
            .map(|(i, c)| {
                let d = c.d2.sqrt();
                let d = if inside(i) { -d } else { d - sheet };
                [d / shortest, c.vel.x, c.vel.y, c.vel.z]
            })
            .collect();
        Ok(Self { field, centre, size })
    }
}

/// An animated mesh in world space, as written by the Blender add-on.
#[derive(Debug)]
pub struct Clip {
    pub fps: f32,
    frames: Vec<Pose>,
}

#[derive(Debug)]
struct Pose {
    verts: Vec<Vec3>,
    tris: Arc<Vec<[u32; 3]>>,
}

/// Whole numbers from a zip block that holds their first bytes, then their second bytes, and so on.
fn unpack(data: &[u8], n: usize) -> Result<Vec<i32>> {
    use std::io::Read;
    let size = n.checked_mul(4).context("the file is damaged")?;
    let mut raw = vec![];
    flate2::read::ZlibDecoder::new(data).take(size as u64 + 1).read_to_end(&mut raw).context("the file is damaged")?;
    if raw.len() != size {
        bail!("the file is damaged");
    }
    Ok((0..n).map(|i| i32::from_le_bytes(std::array::from_fn(|b| raw[i + b * n]))).collect())
}

impl Clip {
    pub fn load(path: &Path) -> Result<Self> {
        Self::parse(&std::fs::read(path)?)
    }

    /// Layout, little endian: "SWIRMESH", version, fps, frame count, then per frame a vertex count, a
    /// triangle count (all ones repeats the last triangles), triangles and vertices.
    ///
    /// Version 2 adds a step size after the frame count, and its triangles and vertices are zip blocks of
    /// whole numbers, vertices counted in steps. Each number is the change since the last frame where the
    /// triangles repeat, and otherwise since the number, or vertex, before it.
    pub fn parse(data: &[u8]) -> Result<Self> {
        let mut rest = data.strip_prefix(b"SWIRMESH").context("this is not a Swirrel mesh")?;
        let mut take = |n: usize| -> Result<&[u8]> {
            let (a, b) = rest.split_at_checked(n).context("the file is cut short")?;
            rest = b;
            Ok(a)
        };
        let word = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap());
        let version = word(take(4)?);
        if !(1..=2).contains(&version) {
            bail!("this file needs a newer version of Swirrel");
        }
        let fps = f32::from_bits(word(take(4)?));
        let count = word(take(4)?);
        if !(fps > 0.0 && fps < 1e4) || count == 0 {
            bail!("the file is damaged");
        }
        let packed = version == 2;
        let step = if packed { f32::from_bits(word(take(4)?)) } else { 1.0 };
        if !(step > 0.0 && step.is_finite()) {
            bail!("the file is damaged");
        }
        let mut frames: Vec<Pose> = vec![];
        // The last frame's vertices, in steps.
        let mut at: Vec<[i32; 3]> = vec![];
        for _ in 0..count {
            let (nv, nt) = (word(take(4)?) as usize, word(take(4)?));
            if packed {
                let mut block = |n: usize| -> Result<Vec<i32>> {
                    let len = word(take(4)?) as usize;
                    unpack(take(len)?, n)
                };
                let last = frames.last().map(|p| p.tris.clone());
                let tris = if nt == u32::MAX {
                    last.filter(|_| at.len() == nv).context("the file is damaged")?
                } else {
                    at = vec![];
                    let mut sum = 0i32;
                    let flat: Vec<u32> = block(nt as usize * 3)?.into_iter().map(|d| { sum = sum.wrapping_add(d); sum as u32 }).collect();
                    Arc::new(flat.as_chunks::<3>().0.to_vec())
                };
                let change = block(nv * 3)?;
                let change = change.as_chunks::<3>().0;
                let add = |a: [i32; 3], b: [i32; 3]| std::array::from_fn(|i| a[i].wrapping_add(b[i]));
                if nt == u32::MAX {
                    at.iter_mut().zip(change).for_each(|(p, d)| *p = add(*p, *d));
                } else {
                    let mut p = [0; 3];
                    at = change.iter().map(|d| { p = add(p, *d); p }).collect();
                }
                if tris.iter().flatten().any(|&i| i as usize >= nv) {
                    bail!("the file is damaged");
                }
                frames.push(Pose { verts: at.iter().map(|p| Vec3::from(p.map(|c| c as f32 * step))).collect(), tris });
                continue;
            }
            let tris = if nt == u32::MAX {
                frames.last().context("the file is damaged")?.tris.clone()
            } else {
                let b = take((nt as usize).checked_mul(12).context("the file is damaged")?)?;
                Arc::new(b.as_chunks::<12>().0.iter().map(|t| std::array::from_fn(|i| word(&t[i * 4..i * 4 + 4]))).collect::<Vec<[u32; 3]>>())
            };
            let b = take(nv.checked_mul(12).context("the file is damaged")?)?;
            let verts: Vec<Vec3> =
                b.as_chunks::<12>().0.iter().map(|v| Vec3::from(std::array::from_fn(|i| f32::from_bits(word(&v[i * 4..i * 4 + 4]))))).collect();
            if tris.iter().flatten().any(|&i| i as usize >= nv) || verts.iter().any(|v| !v.is_finite()) {
                bail!("the file is damaged");
            }
            frames.push(Pose { verts, tris });
        }
        Ok(Self { fps, frames })
    }

    /// The box around every frame.
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let all = self.frames.iter().flat_map(|f| &f.verts);
        all.fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), v| (lo.min(*v), hi.max(*v)))
    }

    pub fn frames(&self) -> u32 {
        self.frames.len() as u32
    }

    /// Triangles and corner velocities at a time in seconds. Holds still past the last frame.
    pub fn pose(&self, time: f32) -> (Vec<Tri>, Vec<Tri>) {
        let last = self.frames.len() - 1;
        let at = (time * self.fps).clamp(0.0, last as f32);
        let over = time * self.fps > last as f32 + 0.5;
        // Between two frames, or arriving at the last one.
        let i = (at.floor() as usize).min(last.saturating_sub(1));
        let (a, b) = (&self.frames[i], &self.frames[(i + 1).min(last)]);
        let same = Arc::ptr_eq(&a.tris, &b.tris) && a.verts.len() == b.verts.len();
        if !same {
            let p = &self.frames[at.round() as usize];
            let tris: Vec<Tri> = p.tris.iter().map(|t| t.map(|i| p.verts[i as usize])).collect();
            let still = vec![[Vec3::ZERO; 3]; tris.len()];
            return (tris, still);
        }
        let t = at - i as f32;
        let speed = if over { 0.0 } else { self.fps };
        let corner = |i: u32| a.verts[i as usize].lerp(b.verts[i as usize], t);
        let vel = |i: u32| (b.verts[i as usize] - a.verts[i as usize]) * speed;
        (a.tris.iter().map(|t| t.map(corner)).collect(), a.tris.iter().map(|t| t.map(vel)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CUBE: &str = "v -1 -1 -1\nv 1 -1 -1\nv 1 1 -1\nv -1 1 -1\nv -1 -1 1\nv 1 -1 1\nv 1 1 1\nv -1 1 1\n\
        f 4 3 2 1\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n";

    fn still(t: &[Tri]) -> Vec<Tri> {
        vec![[Vec3::ZERO; 3]; t.len()]
    }

    #[test]
    fn cube_distance_field() {
        let tris = parse_obj(CUBE).unwrap();
        for holes in [0, 1] {
            // Losing a face should not change what counts as inside.
            let t = &tris[holes * 2..];
            let m = MeshField::from_triangles(t, &still(t)).unwrap();
            let at = |x: usize, y: usize, z: usize| m.field[x + N * (y + N * z)][0];
            // The cube fills 1/1.1 of the box, so its centre is 0.4545 from the nearest face.
            assert!((at(N / 2, N / 2, N / 2) + 0.4545 - 0.5 / N as f32).abs() < 0.01, "{}", at(N / 2, N / 2, N / 2));
            assert!(at(0, N / 2, N / 2) > 0.0 && at(N - 1, N - 1, N - 1) > 0.0);
            let inside = m.field.iter().filter(|d| d[0] < 0.0).count() as f32 / m.field.len() as f32;
            assert!((inside - 0.7513).abs() < 0.05, "{inside}");
        }
    }

    #[test]
    fn distances_match_brute_force() {
        // Two overlapping boxes, one long and thin, as when a character is made of parts.
        let mut tris = parse_obj(CUBE).unwrap();
        let more: Vec<Tri> = tris.iter().map(|t| t.map(|v| v * Vec3::new(2.5, 0.2, 0.3) + Vec3::splat(0.4))).collect();
        tris.extend(more);
        let m = MeshField::from_triangles(&tris, &still(&tris)).unwrap();
        let (cell, short) = (m.size / N as f32, m.size.min_element());
        let inside = |p: Vec3| p.abs().max_element() < 1.0 || ((p - 0.4) / Vec3::new(2.5, 0.2, 0.3)).abs().max_element() < 1.0;
        for i in (0..N * N * N).step_by(97) {
            let p = m.centre - m.size * 0.5 + (Vec3::new((i % N) as f32, (i / N % N) as f32, (i / N / N) as f32) + 0.5) * cell;
            let true_d = tris.iter().map(|t| {
                let w = nearest(p, t);
                p.distance(t[0] * w[0] + t[1] * w[1] + t[2] * w[2])
            }).fold(f32::INFINITY, f32::min);
            let d = m.field[i][0] * short;
            assert!((d.abs() - true_d).abs() < 0.1 * cell.max_element(), "{p}: {d} instead of {true_d}");
            assert!((d < 0.0) == inside(p) || true_d < 0.02 * cell.max_element(), "{p} is on the wrong side");
        }
    }

    #[test]
    fn a_sheet_has_thickness() {
        let t = [[Vec3::ZERO, Vec3::X, Vec3::Y]];
        let m = MeshField::from_triangles(&t, &still(&t)).unwrap();
        assert!(m.field.iter().any(|d| d[0] < 0.0));
    }

    /// A one-triangle clip that slides a metre along x each frame, at 10 frames a second.
    pub fn clip(frames: u32) -> Vec<u8> {
        let mut b = b"SWIRMESH".to_vec();
        let mut put = |w: u32| b.extend(w.to_le_bytes());
        [1, 10f32.to_bits(), frames].into_iter().for_each(&mut put);
        for f in 0..frames {
            put(3);
            if f == 0 { [1, 0, 1, 2].into_iter().for_each(&mut put) } else { put(u32::MAX) }
            for v in [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0f32]] {
                [v[0] + f as f32, v[1], v[2]].into_iter().for_each(|x| put(x.to_bits()));
            }
        }
        b
    }

    #[test]
    fn clips_move_between_frames() {
        let c = Clip::parse(&clip(4)).unwrap();
        let x = |t: f32| (c.pose(t).0[0][0].x, c.pose(t).1[0][0].x);
        let near = |a: (f32, f32), b: (f32, f32)| (a.0 - b.0).abs() < 1e-4 && (a.1 - b.1).abs() < 1e-4;
        assert!(near(x(0.0), (0.0, 10.0)) && near(x(0.15), (1.5, 10.0)) && near(x(0.3), (3.0, 10.0)) && near(x(9.0), (3.0, 0.0)));
        assert!(Clip::parse(&clip(1)).unwrap().pose(5.0).1[0][0] == Vec3::ZERO);
        let bytes = clip(3);
        for cut in [0, 7, 12, 25, 60, bytes.len() - 1] {
            assert!(Clip::parse(&bytes[..cut]).is_err());
        }
    }

    /// The same clip the way the add-on writes it now, in steps of a quarter of a metre.
    fn packed_clip(frames: u32) -> Vec<u8> {
        use std::io::Write;
        let mut b = b"SWIRMESH".to_vec();
        [2, 10f32.to_bits(), frames, 0.25f32.to_bits()].into_iter().for_each(|w| b.extend(w.to_le_bytes()));
        let block = |v: &[i32]| {
            let raw: Vec<u8> = (0..4).flat_map(|k| v.iter().map(move |x| x.to_le_bytes()[k])).collect();
            let mut e = flate2::write::ZlibEncoder::new(vec![], flate2::Compression::fast());
            e.write_all(&raw).unwrap();
            let z = e.finish().unwrap();
            [&(z.len() as u32).to_le_bytes()[..], &z].concat()
        };
        for f in 0..frames {
            b.extend(3u32.to_le_bytes());
            b.extend(if f == 0 { 1 } else { u32::MAX }.to_le_bytes());
            if f == 0 {
                b.extend(block(&[0, 1, 1]));
                b.extend(block(&[0, 0, 0, 4, 0, 0, -4, 4, 0]));
            } else {
                b.extend(block(&[4, 0, 0, 4, 0, 0, 4, 0, 0]));
            }
        }
        b
    }

    #[test]
    fn packed_clips_read_the_same() {
        let (a, bytes) = (Clip::parse(&clip(4)).unwrap(), packed_clip(4));
        let b = Clip::parse(&bytes).unwrap();
        for t in [0.0, 0.15, 0.3, 9.0] {
            assert_eq!(a.pose(t), b.pose(t));
        }
        for cut in 0..bytes.len() {
            assert!(Clip::parse(&bytes[..cut]).is_err());
        }
    }

    #[test]
    fn broken_files_are_errors() {
        assert!(parse_obj("v 1 2\n").is_err());
        assert!(parse_obj("v 0 0 0\nf 1 2 3\n").is_err());
        assert!(parse_obj("").is_err());
    }
}
