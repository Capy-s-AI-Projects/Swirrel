//! OBJ meshes as shapes: loaded once, turned into a small distance field.

use anyhow::{Result, bail};
use glam::Vec3;
use rayon::prelude::*;
use std::path::Path;

pub const FIELD: usize = 64;
pub const MAX_MESHES: usize = 4;

/// Signed distance on a FIELD^3 grid over the mesh's bounding box (plus a margin), scaled so the
/// box is one unit across.
#[derive(Debug)]
pub struct MeshField {
    pub path: String,
    pub sdf: Vec<f32>,
    /// Relative proportions of the padded box, longest side 1.
    pub aspect: Vec3,
}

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

fn dist2(p: Vec3, [a, b, c]: &Tri) -> f32 {
    let (ab, ac, ap) = (*b - *a, *c - *a, p - *a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length_squared();
    }
    let bp = p - *b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length_squared();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return (ap - ab * (d1 / (d1 - d3))).length_squared();
    }
    let cp = p - *c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length_squared();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return (ap - ac * (d2 / (d2 - d6))).length_squared();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (bp - (*c - *b) * t).length_squared();
    }
    let k = 1.0 / (va + vb + vc);
    (ap - ab * (vb * k) - ac * (vc * k)).length_squared()
}

/// Solid angle of a triangle, for a winding number that tolerates small holes.
fn solid_angle(p: Vec3, t: &Tri) -> f32 {
    let [a, b, c] = t.map(|v| v - p);
    let (la, lb, lc) = (a.length(), b.length(), c.length());
    let den = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
    2.0 * a.dot(b.cross(c)).atan2(den)
}

impl MeshField {
    pub fn load(path: &Path) -> Result<Self> {
        Self::from_triangles(&path.display().to_string(), parse_obj(&std::fs::read_to_string(path)?)?)
    }

    pub fn from_triangles(path: &str, mut tris: Vec<Tri>) -> Result<Self> {
        let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for v in tris.iter().flatten() {
            lo = lo.min(*v);
            hi = hi.max(*v);
        }
        let longest = (hi - lo).max_element();
        if !longest.is_finite() || longest <= 0.0 {
            bail!("mesh has no size");
        }
        let half = ((hi - lo) * 0.5 / longest).max(Vec3::splat(0.02)) * 1.1;
        let mid = (lo + hi) * 0.5;
        tris.iter_mut().flatten().for_each(|v| *v = (*v - mid) / longest);

        // Unit-box coordinates are stretched when the mesh is not a cube. Distances are measured in
        // real proportions, then divided by the shortest side to match `shape_sdf`.
        let full = half * 2.0;
        let shortest = full.min_element();
        // Coarse pass bounds the search so big meshes stay quick.
        const C: usize = FIELD / 8;
        let at = |x: f32, y: f32, z: f32, n: usize| (Vec3::new(x, y, z) / n as f32 - 0.5) * full;
        let reach = (full / C as f32).length() * 0.5;
        let near: Vec<Vec<u32>> = (0..C * C * C)
            .into_par_iter()
            .map(|i| {
                let p = at((i % C) as f32 + 0.5, (i / C % C) as f32 + 0.5, (i / C / C) as f32 + 0.5, C);
                let d: Vec<f32> = tris.iter().map(|t| dist2(p, t).sqrt()).collect();
                let best = d.iter().copied().fold(f32::INFINITY, f32::min);
                (0..tris.len() as u32).filter(|&j| d[j as usize] <= best + 2.0 * reach).collect()
            })
            .collect();
        let mut sdf: Vec<f32> = (0..FIELD * FIELD * FIELD)
            .into_par_iter()
            .map(|i| {
                let (x, y, z) = (i % FIELD, i / FIELD % FIELD, i / FIELD / FIELD);
                let p = at(x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5, FIELD);
                let list = &near[x / 8 + C * (y / 8 + C * (z / 8))];
                list.iter().map(|&j| dist2(p, &tris[j as usize])).fold(f32::INFINITY, f32::min).sqrt() / shortest
            })
            .collect();
        // The sign is constant away from the surface, so only near cells need the winding number.
        let cell = full.max_element() / FIELD as f32 / shortest;
        let inside: Vec<Option<bool>> = sdf
            .par_iter()
            .enumerate()
            .map(|(i, &d)| {
                (d < 1.5 * cell || i % FIELD == 0).then(|| {
                    let (x, y, z) = (i % FIELD, i / FIELD % FIELD, i / FIELD / FIELD);
                    let p = at(x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5, FIELD);
                    let w: f32 = tris.iter().map(|t| solid_angle(p, t)).sum();
                    (w / (4.0 * std::f32::consts::PI)).abs() > 0.5
                })
            })
            .collect();
        for row in 0..FIELD * FIELD {
            let mut last = false;
            for i in row * FIELD..(row + 1) * FIELD {
                last = inside[i].unwrap_or(last);
                if last {
                    sdf[i] = -sdf[i];
                }
            }
        }
        Ok(Self { path: path.into(), sdf, aspect: full / full.max_element() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CUBE: &str = "v -1 -1 -1\nv 1 -1 -1\nv 1 1 -1\nv -1 1 -1\nv -1 -1 1\nv 1 -1 1\nv 1 1 1\nv -1 1 1\n\
        f 4 3 2 1\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n";

    #[test]
    fn cube_distance_field() {
        let m = MeshField::from_triangles("cube", parse_obj(CUBE).unwrap()).unwrap();
        let at = |x: usize, y: usize, z: usize| m.sdf[x + FIELD * (y + FIELD * z)];
        // The cube fills 1/1.1 of the box, so its centre is 0.4545 from the nearest face.
        assert!((at(32, 32, 32) + 0.4545 - 0.5 / 64.0).abs() < 0.01, "{}", at(32, 32, 32));
        assert!(at(0, 32, 32) > 0.0 && at(63, 63, 63) > 0.0);
        let inside = m.sdf.iter().filter(|&&d| d < 0.0).count() as f32 / m.sdf.len() as f32;
        assert!((inside - 0.7513).abs() < 0.05, "{inside}");
    }

    #[test]
    fn broken_files_are_errors() {
        assert!(parse_obj("v 1 2\n").is_err());
        assert!(parse_obj("v 0 0 0\nf 1 2 3\n").is_err());
        assert!(parse_obj("").is_err());
    }
}
