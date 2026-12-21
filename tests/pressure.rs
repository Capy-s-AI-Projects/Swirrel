//! The pressure solver must converge with walls, obstacles and a ragged liquid surface.

use swirrel::{gpu::Gpu, sim::pressure::Multigrid};

struct Case {
    dims: [u32; 3],
    open: u32,
    cell: Vec<u32>,
}

impl Case {
    fn new(dims: [u32; 3], open: u32, f: impl Fn(u32, u32, u32) -> u32) -> Self {
        let mut cell = vec![];
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    cell.push(f(x, y, z));
                }
            }
        }
        Self { dims, open, cell }
    }

    fn kind(&self, c: [i32; 3]) -> u32 {
        for (a, (&x, &n)) in c.iter().zip(&self.dims).enumerate() {
            let bit = if x < 0 { a * 2 } else if x >= n as i32 { a * 2 + 1 } else { continue };
            return if self.open >> bit & 1 == 1 { 2 } else { 1 };
        }
        self.cell[self.idx(c)]
    }

    fn idx(&self, c: [i32; 3]) -> usize {
        (c[0] + self.dims[0] as i32 * (c[1] + self.dims[1] as i32 * c[2])) as usize
    }

    /// Independent CPU version of the operator, so a shared mistake cannot hide.
    fn residual(&self, p: &[f32], b: &[f32]) -> f64 {
        let mut s = 0.0f64;
        for z in 0..self.dims[2] as i32 {
            for y in 0..self.dims[1] as i32 {
                for x in 0..self.dims[0] as i32 {
                    let i = self.idx([x, y, z]);
                    if self.cell[i] != 0 {
                        continue;
                    }
                    let mut r = b[i];
                    for d in [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]] {
                        let n = [x + d[0], y + d[1], z + d[2]];
                        match self.kind(n) {
                            0 => r -= p[i] - p[self.idx(n)],
                            2 => r -= p[i],
                            _ => {}
                        }
                    }
                    s += (r as f64).powi(2);
                }
            }
        }
        s.sqrt()
    }

    fn rates(&self, gpu: &Gpu, compatible: bool) -> Vec<f64> {
        let mg = Multigrid::new(gpu, self.dims, self.open);
        let mut seed = 7u32;
        let mut b: Vec<f32> = self.cell.iter().map(|&c| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            if c == 0 { (seed >> 8) as f32 / (1 << 23) as f32 - 1.0 } else { 0.0 }
        }).collect();
        if compatible {
            let n = self.cell.iter().filter(|&&c| c == 0).count() as f32;
            let mean = b.iter().sum::<f32>() / n;
            b.iter_mut().zip(&self.cell).for_each(|(v, &c)| if c == 0 { *v -= mean });
        }
        gpu.queue.write_buffer(&mg.cell, 0, bytemuck::cast_slice(&self.cell));
        gpu.queue.write_buffer(&mg.rhs, 0, bytemuck::cast_slice(&b));
        let mut prev = self.residual(&vec![0.0; b.len()], &b);
        (0..5).map(|i| {
            let mut enc = gpu.encoder();
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                if i == 0 { mg.update_cells(&mut pass); }
                mg.solve(&mut pass, 1);
            }
            gpu.submit(enc);
            let p: Vec<f32> = gpu.read_buffer(&mg.pressure).unwrap();
            let r = self.residual(&p, &b);
            let rate = r / prev;
            prev = r;
            rate
        }).collect()
    }
}

fn check(name: &str, case: Case, compatible: bool, worst: f64) {
    let gpu = Gpu::headless().unwrap();
    let r = case.rates(&gpu, compatible);
    println!("{name}: {r:.3?}");
    let mean = r.iter().product::<f64>().powf(1.0 / r.len() as f64);
    assert!(mean < worst, "{name}: residual only fell to {mean:.3} of itself per cycle");
}

fn ball(x: u32, y: u32, z: u32, c: f32, r: f32) -> bool {
    let d = |v: u32| (v as f32 + 0.5 - c).powi(2);
    d(x) + d(y) + d(z) < r * r
}

#[test]
fn closed_box() {
    check("closed", Case::new([32, 32, 48], 0, |_, _, _| 0), true, 0.2);
}

#[test]
fn open_box_with_obstacle() {
    check("obstacle", Case::new([40, 32, 50], 0b101111, |x, y, z| ball(x, y, z, 16.0, 7.0) as u32), false, 0.2);
}

#[test]
fn ragged_liquid_surface() {
    check("liquid", Case::new([48, 32, 32], 0, |x, y, z| {
        if z == 0 && x > 20 && x < 24 { return 1 }
        let h = 12 + (x * 7 + y * 13) % 5 + if x < 16 { 10 } else { 0 };
        if z < h || ball(x, y, z, 24.0, 5.0) { 0 } else { 2 }
    }), false, 0.2);
}
