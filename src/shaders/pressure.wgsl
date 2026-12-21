// Geometric multigrid for  sum_faces w (p_i - p_j) + d p_i = b_i.
//
// Each cell packs its three lower-face weights and its Dirichlet weight (faces touching air or an
// open wall, stored * 42/255 so whole counts survive the 8 bits exactly) into one u32. Coarse
// weights are face averages of fine ones, so solids and the liquid surface keep their effect on
// every level.

struct Level { dims: vec3<u32>, open_walls: u32, coarse: vec3<u32>, air_gain: f32 }

// Past an open wall pressure carries on through zero.
const GHOST: f32 = -0.5;
const AIR_SCALE: f32 = 255.0 / 42.0;

@group(0) @binding(0) var<uniform> L: Level;
@group(0) @binding(1) var<storage, read_write> p: array<f32>;
@group(0) @binding(2) var<storage, read_write> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> w: array<u32>;
@group(0) @binding(4) var<storage, read_write> cp: array<f32>;
@group(0) @binding(5) var<storage, read_write> cb: array<f32>;
@group(0) @binding(6) var<storage, read_write> cw: array<u32>;
@group(0) @binding(7) var<storage, read_write> cell: array<u32>;

fn at(c: vec3<u32>) -> u32 { return c.x + L.dims.x * (c.y + L.dims.y * c.z); }
fn at_coarse(c: vec3<u32>) -> u32 { return c.x + L.coarse.x * (c.y + L.coarse.y * c.z); }
fn weights(i: u32) -> vec4<f32> { return unpack4x8unorm(w[i]) * vec4(1.0, 1.0, 1.0, AIR_SCALE); }

struct Row { sum: f32, diag: f32 }

fn row(c: vec3<u32>, i: u32) -> Row {
    let sx = 1u; let sy = L.dims.x; let sz = L.dims.x * L.dims.y;
    let q = weights(i);
    var r = Row(0.0, q.x + q.y + q.z + q.w);
    if (c.x > 0u) { r.sum += q.x * p[i - sx]; }
    if (c.y > 0u) { r.sum += q.y * p[i - sy]; }
    if (c.z > 0u) { r.sum += q.z * p[i - sz]; }
    if (c.x + 1u < L.dims.x) { let a = weights(i + sx).x; r.diag += a; r.sum += a * p[i + sx]; }
    if (c.y + 1u < L.dims.y) { let a = weights(i + sy).y; r.diag += a; r.sum += a * p[i + sy]; }
    if (c.z + 1u < L.dims.z) { let a = weights(i + sz).z; r.diag += a; r.sum += a * p[i + sz]; }
    return r;
}

fn smooth_colour(id: vec3<u32>, colour: u32) {
    let c = vec3(id.x * 2u + ((id.y + id.z + colour) & 1u), id.y, id.z);
    if (any(c >= L.dims)) { return; }
    let i = at(c);
    // Air and solid cells: nothing flows and nothing is asked of them.
    if (w[i] == 0u && b[i] == 0.0) { return; }
    let r = row(c, i);
    if (r.diag > 0.01) { p[i] = (b[i] + r.sum) / r.diag; } else { p[i] = 0.0; }
}

@compute @workgroup_size(8, 8, 4)
fn smooth_red(@builtin(global_invocation_id) id: vec3<u32>) { smooth_colour(id, 0u); }
@compute @workgroup_size(8, 8, 4)
fn smooth_black(@builtin(global_invocation_id) id: vec3<u32>) { smooth_colour(id, 1u); }

fn residual(c: vec3<u32>) -> f32 {
    if (any(c >= L.dims)) { return 0.0; }
    let i = at(c);
    if (w[i] == 0u && b[i] == 0.0) { return 0.0; }
    let r = row(c, i);
    if (r.diag <= 0.01) { return 0.0; }
    return b[i] + r.sum - r.diag * p[i];
}

@compute @workgroup_size(4, 4, 4)
fn restrict_residual(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= L.coarse)) { return; }
    var s = 0.0;
    for (var k = 0u; k < 8u; k++) { s += residual(id * 2u + vec3(k & 1u, (k >> 1u) & 1u, k >> 2u)); }
    let i = at_coarse(id);
    cb[i] = 0.5 * s;
    cp[i] = 0.0;
}

fn wall_open(c: vec3<i32>, dims: vec3<i32>) -> bool {
    var bit = 6u;
    if (c.x < 0) { bit = 0u; } else if (c.x >= dims.x) { bit = 1u; }
    if (c.y < 0) { bit = 2u; } else if (c.y >= dims.y) { bit = 3u; }
    if (c.z < 0) { bit = 4u; } else if (c.z >= dims.z) { bit = 5u; }
    return ((L.open_walls >> bit) & 1u) == 1u;
}

fn coarse_p(c: vec3<i32>, home: f32) -> f32 {
    let d = vec3<i32>(L.coarse);
    if (any(c < vec3(0)) || any(c >= d)) { return select(home, GHOST * home, wall_open(c, d)); }
    return cp[at_coarse(vec3<u32>(c))];
}

// Trilinear, weights 27/64, 9/64, 3/64, 1/64.
@compute @workgroup_size(4, 4, 4)
fn prolong(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= L.dims)) { return; }
    let i = at(id);
    if (w[i] == 0u && b[i] == 0.0) { return; }
    let c = vec3<i32>(id / 2u);
    let s = vec3<i32>(id & vec3(1u)) * 2 - 1;
    let home = cp[at_coarse(vec3<u32>(c))];
    var v = 0.0;
    for (var k = 0; k < 8; k++) {
        let o = vec3(k & 1, (k >> 1u) & 1, k >> 2u);
        let f = select(vec3(0.75), vec3(0.25), o == vec3(1));
        v += f.x * f.y * f.z * coarse_p(c + o * s, home);
    }
    p[i] += v;
}

// Cell types: 0 fluid, 1 solid, 2 air. open_walls bits: -x +x -y +y -z +z.
fn kind(c: vec3<i32>) -> u32 {
    let d = vec3<i32>(L.dims);
    if (any(c < vec3(0)) || any(c >= d)) { return select(1u, 2u, wall_open(c, d)); }
    return cell[at(vec3<u32>(c))];
}

@compute @workgroup_size(4, 4, 4)
fn build_weights(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= L.dims)) { return; }
    let c = vec3<i32>(id);
    var q = vec4(0.0);
    if (kind(c) == 0u) {
        for (var a = 0; a < 3; a++) {
            var e = vec3(0); e[a] = 1;
            let lo = kind(c - e); let hi = kind(c + e);
            q[a] = select(0.0, 1.0, lo == 0u);
            q.w += select(0.0, 1.0, lo == 2u) + select(0.0, 1.0, hi == 2u);
        }
    }
    q.w /= AIR_SCALE;
    w[at(id)] = pack4x8unorm(q);
}

fn fine_weights(c: vec3<u32>) -> vec4<f32> {
    if (any(c >= L.dims)) { return vec4(0.0); }
    return unpack4x8unorm(w[at(c)]);
}

@compute @workgroup_size(4, 4, 4)
fn coarsen_weights(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= L.coarse)) { return; }
    var q = vec4(0.0);
    for (var k = 0u; k < 8u; k++) {
        let o = vec3(k & 1u, (k >> 1u) & 1u, k >> 2u);
        let f = fine_weights(id * 2u + o);
        q += f * vec4(vec3<f32>(vec3(1u) - o), 1.0);
    }
    // Pressure is zero half a *fine* cell outside the face. A coarse centre sits further away in fine
    // cells but closer in its own units, so its Dirichlet weight grows with every level.
    cw[at_coarse(id)] = pack4x8unorm(q * 0.25 * vec4(1.0, 1.0, 1.0, L.air_gain));
}
