//! Writes a small known volume, for checking the exporter against other software.
use swirrel::export::vdb::*;
fn main() -> anyhow::Result<()> {
    let dims = [40usize, 24, 150];
    let at = |i: usize| [i % 40, i / 40 % 24, i / 960];
    let f = |i: usize| { let [x, y, z] = at(i); if x >= 3 && y >= 5 && z >= 7 { x as f32 + 0.25 * y as f32 + 0.125 * z as f32 } else { 0.0 } };
    let v = |i: usize| { let [x, y, z] = at(i); [x as f32, -(y as f32), z as f32 * 0.5] };
    let grid = |name, data| Grid { name, dims, voxel: 0.05, origin: [-1.0, 2.0, 0.5], data, threshold: 0.0 };
    write(std::env::args().nth(1).expect("output path").as_ref(), &[grid("density", Data::Float(&f)), grid("velocity", Data::Vec3(&v))])
}
