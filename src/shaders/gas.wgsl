// Smoke and fire on a staggered grid. Positions are in cells unless named `world`.
// Velocity component a lives on the lower a-face of each cell, so velocity textures have one extra
// layer per axis. Scalars pack density, temperature, fuel and flame.

@group(0) @binding(5) var vel_in: texture_3d<f32>;
@group(0) @binding(6) var scal_in: texture_3d<f32>;
@group(0) @binding(7) var tmp_in: texture_3d<f32>;
@group(0) @binding(8) var solid_in: texture_3d<f32>;
@group(0) @binding(9) var occ_in: texture_3d<f32>;
@group(0) @binding(10) var out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(11) var<storage, read_write> pressure: array<f32>;
@group(0) @binding(12) var<storage, read_write> rhs: array<f32>;
@group(0) @binding(13) var<storage, read_write> cell: array<u32>;
@group(0) @binding(14) var<storage, read_write> stats: array<atomic<u32>, 4>;

const TILE: u32 = 8u;
const DRIFT: u32 = 4u;
const EMPTY: f32 = 1e-3;
// Tiles are dilated by one, so nothing may cross more than a tile per step.
const MAX_CELLS_PER_STEP: f32 = 12.0;

fn at(c: vec3<u32>) -> u32 { return c.x + S.dims.x * (c.y + S.dims.y * c.z); }
fn axis(a: i32) -> vec3<f32> { return vec3(f32(a == 0), f32(a == 1), f32(a == 2)); }
fn to_world(x: vec3<f32>) -> vec3<f32> { return S.origin + x * S.h; }

fn velocity(x: vec3<f32>) -> vec3<f32> {
    let n = 1.0 / vec3<f32>(S.dims + 1u);
    return vec3(
        textureSampleLevel(vel_in, clamped, (x + vec3(0.5, 0.0, 0.0)) * n, 0.0).x,
        textureSampleLevel(vel_in, clamped, (x + vec3(0.0, 0.5, 0.0)) * n, 0.0).y,
        textureSampleLevel(vel_in, clamped, (x + vec3(0.0, 0.0, 0.5)) * n, 0.0).z);
}

// Second-order trace along the flow. dir = 1 goes back in time, -1 forward.
fn trace(x: vec3<f32>, dir: f32) -> vec3<f32> {
    let k = dir * S.dt / S.h;
    return x - k * velocity(x - 0.5 * k * velocity(x));
}

fn is_wall(c: vec3<i32>) -> bool {
    let d = vec3<i32>(S.dims);
    var bit = 6u;
    if (c.x < 0) { bit = 0u; } else if (c.x >= d.x) { bit = 1u; }
    if (c.y < 0) { bit = 2u; } else if (c.y >= d.y) { bit = 3u; }
    if (c.z < 0) { bit = 4u; } else if (c.z >= d.z) { bit = 5u; }
    return bit < 6u && ((S.open_walls >> bit) & 1u) == 0u;
}
// Past an open wall. The air out there is still and empty: if it kept the speed of the air inside,
// any inflow would feed itself and end up as a gale through the whole domain.
fn from_outdoors(x: vec3<f32>) -> bool {
    return (any(x < vec3(0.0)) || any(x > vec3<f32>(S.dims))) && !is_wall(vec3<i32>(floor(x)));
}
fn outside(c: vec3<i32>) -> bool { return any(c < vec3(0)) || any(c >= vec3<i32>(S.dims)); }
fn solid_at(c: vec3<i32>) -> bool {
    return S.collider_count > 0u && !outside(c) && cell[at(vec3<u32>(c))] == SOLID;
}

@compute @workgroup_size(4, 4, 4)
fn clear(@builtin(global_invocation_id) id: vec3<u32>) { textureStore(out, id, vec4(0.0)); }

@compute @workgroup_size(4, 4, 4)
fn solids(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= S.dims)) { return; }
    let h = colliders_at(to_world(vec3<f32>(id) + 0.5));
    textureStore(out, id, vec4(h.vel, h.d));
    cell[at(id)] = select(FLUID, SOLID, h.d < 0.0);
}

@compute @workgroup_size(4, 4, 4)
fn curl(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= S.dims)) { return; }
    if (!active_tile(id)) { textureStore(out, id, vec4(0.0)); return; }
    let x = vec3<f32>(id) + 0.5;
    let dx = velocity(x + vec3(1.0, 0.0, 0.0)) - velocity(x - vec3(1.0, 0.0, 0.0));
    let dy = velocity(x + vec3(0.0, 1.0, 0.0)) - velocity(x - vec3(0.0, 1.0, 0.0));
    let dz = velocity(x + vec3(0.0, 0.0, 1.0)) - velocity(x - vec3(0.0, 0.0, 1.0));
    let w = vec3(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x) / (2.0 * S.h);
    textureStore(out, id, vec4(w, length(w)));
}

fn curl_at(x: vec3<f32>) -> vec4<f32> {
    return textureSampleLevel(tmp_in, clamped, x / vec3<f32>(S.dims + 1u), 0.0);
}

fn confinement(x: vec3<f32>) -> vec3<f32> {
    let g = vec3(
        curl_at(x + vec3(1.0, 0.0, 0.0)).w - curl_at(x - vec3(1.0, 0.0, 0.0)).w,
        curl_at(x + vec3(0.0, 1.0, 0.0)).w - curl_at(x - vec3(0.0, 1.0, 0.0)).w,
        curl_at(x + vec3(0.0, 0.0, 1.0)).w - curl_at(x - vec3(0.0, 0.0, 1.0)).w);
    return S.params[0].z * 10.0 * S.h * cross(g / (length(g) + 1e-4), curl_at(x).xyz);
}

fn scalar_or_zero(c: vec3<i32>) -> vec4<f32> {
    if (outside(c)) { return vec4(0.0); }
    return textureLoad(scal_in, c, 0);
}

@compute @workgroup_size(4, 4, 4)
fn forces(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id > S.dims)) { return; }
    let c = vec3<i32>(id);
    var v = textureLoad(vel_in, c, 0).xyz;
    let s = 0.5 * (scalar_or_zero(c) + scalar_or_zero(c - vec3(0, 0, 1)));
    v.z += S.dt * (S.params[0].x * s.y - S.params[0].y * s.x);
    // Fine swirls only matter where there is something to see.
    let swirls = S.params[0].z > 0.0 && active_tile(id);
    for (var a = 0; a < 3; a++) {
        let e = vec3<i32>(axis(a));
        let lo = c - e;
        if (is_wall(c) || is_wall(lo)) { v[a] = 0.0; continue; }
        if (solid_at(c)) { v[a] = textureLoad(solid_in, c, 0)[a]; continue; }
        if (solid_at(lo)) { v[a] = textureLoad(solid_in, lo, 0)[a]; continue; }
        let x = vec3<f32>(id) + 0.5 - 0.5 * axis(a);
        if (swirls) { v[a] += S.dt * confinement(x)[a]; }
        let world = to_world(x);
        if (S.force_count > 0u) { v[a] += S.dt * forces_at(world, velocity(x))[a]; }
        for (var i = 0u; i < S.emitter_count; i++) {
            let em = S.emitters[i];
            let m = emitter_mask(em, world);
            if (m <= 0.0) { continue; }
            let push = em.vel + shape_velocity(em.shape, world);
            v[a] = mix(v[a], push[a], (1.0 - exp(-em.rate * S.dt)) * m * f32(any(push != vec3(0.0))));
        }
    }
    v *= exp(-S.params[2].w * S.dt);
    textureStore(out, id, vec4(v, 0.0));
}

fn burning(s: vec4<f32>) -> f32 {
    // Fraction per second of the fuel here that burns now.
    return S.params[1].z * smoothstep(0.7, 1.0, s.y / max(S.params[1].w, 1e-3));
}

@compute @workgroup_size(4, 4, 4)
fn divergence(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= S.dims)) { return; }
    let c = vec3<i32>(id);
    let i = at(id);
    if (S.collider_count > 0u && cell[i] == SOLID) { rhs[i] = 0.0; return; }
    let v = textureLoad(vel_in, c, 0).xyz;
    let d = textureLoad(vel_in, c + vec3(1, 0, 0), 0).x + textureLoad(vel_in, c + vec3(0, 1, 0), 0).y
          + textureLoad(vel_in, c + vec3(0, 0, 1), 0).z - v.x - v.y - v.z;
    let s = textureLoad(scal_in, c, 0);
    rhs[i] = S.params[2].z * min(s.z, 1.0) * burning(s) * S.h - d;
}

fn pressure_at(c: vec3<i32>) -> f32 {
    if (outside(c)) { return 0.0; }
    return pressure[at(vec3<u32>(c))];
}

@compute @workgroup_size(4, 4, 4)
fn project(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id > S.dims)) { return; }
    let c = vec3<i32>(id);
    var v = textureLoad(vel_in, c, 0).xyz;
    let here = pressure_at(c);
    for (var a = 0; a < 3; a++) {
        let lo = c - vec3<i32>(axis(a));
        if (is_wall(c) || is_wall(lo) || solid_at(c) || solid_at(lo)) { continue; }
        v[a] -= here - pressure_at(lo);
    }
    textureStore(out, id, vec4(v, 0.0));
}

@compute @workgroup_size(4, 4, 4)
fn move_velocity(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id > S.dims)) { return; }
    var v: vec3<f32>;
    for (var a = 0; a < 3; a++) {
        let origin = trace(vec3<f32>(id) + 0.5 - 0.5 * axis(a), 1.0);
        v[a] = select(velocity(origin)[a], 0.0, from_outdoors(origin));
    }
    textureStore(out, id, vec4(v, 0.0));
}

@compute @workgroup_size(4, 4, 4)
fn fix_velocity(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id > S.dims)) { return; }
    let n = vec3<f32>(S.dims + 1u);
    let top = vec3<i32>(S.dims);
    let old = textureLoad(vel_in, id, 0).xyz;
    var v = textureLoad(tmp_in, id, 0).xyz;
    if (S.params[0].w > 0.0 && active_tile(id)) {
        for (var a = 0; a < 3; a++) {
            let x = vec3<f32>(id) + 0.5 - 0.5 * axis(a);
            let there = textureSampleLevel(tmp_in, clamped, (trace(x, -1.0) + 0.5 * axis(a)) / n, 0.0)[a];
            let origin = trace(x, 1.0);
            if (from_outdoors(origin)) { continue; }
            let b = vec3<i32>(floor(origin + 0.5 * axis(a) - 0.5));
            var lo = 1e9; var hi = -1e9;
            for (var k = 0u; k < 8u; k++) {
                let q = clamp(b + vec3<i32>(vec3(k & 1u, (k >> 1u) & 1u, k >> 2u)), vec3(0), top);
                let s = textureLoad(vel_in, q, 0)[a];
                lo = min(lo, s); hi = max(hi, s);
            }
            v[a] = clamp(v[a] + 0.5 * S.params[0].w * (old[a] - there), lo, hi);
        }
    }
    let limit = MAX_CELLS_PER_STEP * S.h / S.dt;
    textureStore(out, id, vec4(clamp(v, vec3(-limit), vec3(limit)), 0.0));
}

fn active_tile(id: vec3<u32>) -> bool { return textureLoad(occ_in, min(id, S.dims - 1u) / TILE, 0).w > EMPTY; }

fn scalars(x: vec3<f32>) -> vec4<f32> {
    if (from_outdoors(x)) { return vec4(0.0); }
    return textureSampleLevel(scal_in, clamped, x / vec3<f32>(S.dims), 0.0);
}

@compute @workgroup_size(4, 4, 4)
fn move_scalars(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= S.dims)) { return; }
    var s = vec4(0.0);
    if (active_tile(id)) { s = scalars(trace(vec3<f32>(id) + 0.5, 1.0)); }
    textureStore(out, id, s);
}

fn react(s0: vec4<f32>, world: vec3<f32>) -> vec4<f32> {
    var s = s0;
    for (var i = 0u; i < S.emitter_count; i++) {
        let e = S.emitters[i];
        let m = emitter_mask(e, world);
        if (m <= 0.0) { continue; }
        let k = 1.0 - exp(-e.rate * S.dt * m);
        s = vec4(max(s.xyz, mix(s.xyz, vec3(e.density, e.temperature, e.fuel), k)), s.w);
    }
    let rate = burning(s);
    let burn = s.z * (1.0 - exp(-rate * S.dt));
    s.z -= burn;
    s.y += burn * S.params[2].x;
    s.x += burn * S.params[2].y;
    // Flame is how brightly gas glows. It jumps while fuel burns and fades just after.
    s.w = max(s.w * exp(-6.0 * S.dt), min(s.z * rate / max(S.params[1].z, 1e-3) * 2.0, 1.0));
    s.x *= exp(-S.params[1].x * S.dt);
    s.y *= exp(-S.params[1].y * S.dt * (0.4 + min(s.y, 4.0)));
    s.z *= exp(-0.3 * S.dt);
    // Thin out before an open wall instead of ending in a hard slice.
    let x = (world - S.origin) / S.h;
    let far = vec3<f32>(S.dims) - x;
    let near = array<f32, 6>(x.x, far.x, x.y, far.y, x.z, far.z);
    for (var i = 0u; i < 6u; i++) {
        if (((S.open_walls >> i) & 1u) == 1u) {
            s *= exp(-S.dt * 25.0 * (1.0 - smoothstep(0.0, 8.0, near[i])));
        }
    }
    return select(s, vec4(0.0), s < vec4(2e-4));
}

@compute @workgroup_size(4, 4, 4)
fn fix_scalars(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= S.dims)) { return; }
    let x = vec3<f32>(id) + 0.5;
    if (S.collider_count > 0u && cell[at(id)] == SOLID) { textureStore(out, id, vec4(0.0)); return; }
    var s = vec4(0.0);
    if (active_tile(id)) {
        s = textureLoad(tmp_in, id, 0);
        if (S.params[0].w > 0.0) {
            let there = textureSampleLevel(tmp_in, clamped, trace(x, -1.0) / vec3<f32>(S.dims + 1u), 0.0);
            let b = vec3<i32>(floor(trace(x, 1.0) - 0.5));
            var lo = vec4(1e9); var hi = vec4(-1e9);
            for (var k = 0u; k < 8u; k++) {
                let v = scalar_or_zero(b + vec3<i32>(vec3(k & 1u, (k >> 1u) & 1u, k >> 2u)));
                lo = min(lo, v); hi = max(hi, v);
            }
            s = clamp(s + 0.5 * S.params[0].w * (textureLoad(scal_in, id, 0) - there), lo, hi);
        }
    }
    textureStore(out, id, react(s, to_world(x)));
}

var<workgroup> peak: array<atomic<u32>, 3>;

// Per 8^3 tile: peak density, peak heat/fuel/flame, peak speed.
@compute @workgroup_size(4, 4, 4)
fn tiles(@builtin(workgroup_id) tile: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>,
         @builtin(local_invocation_index) li: u32) {
    var m = vec3(0.0);
    for (var k = 0u; k < 8u; k++) {
        let c = tile * TILE + l * 2u + vec3(k & 1u, (k >> 1u) & 1u, k >> 2u);
        let s = textureLoad(scal_in, c, 0);
        let v = abs(textureLoad(vel_in, c, 0).xyz);
        m = max(m, vec3(s.x, max(s.y, max(s.z, s.w)), max(v.x, max(v.y, v.z))));
    }
    for (var i = 0; i < 3; i++) { atomicMax(&peak[i], u32(min(m[i], 60000.0) * 2048.0)); }
    workgroupBarrier();
    if (li == 0u) {
        let r = vec3(f32(atomicLoad(&peak[0])), f32(atomicLoad(&peak[1])), f32(atomicLoad(&peak[2]))) / 2048.0;
        atomicMax(&stats[0], u32(r.z * 1000.0));
        if (max(r.x, r.y) > EMPTY) { atomicAdd(&stats[1], 1u); }
        textureStore(out, tile, vec4(r, 0.0));
    }
}

@compute @workgroup_size(4, 4, 4)
fn dilate(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = vec3<i32>(S.dims / TILE);
    if (any(vec3<i32>(id) >= n)) { return; }
    var m = 0.0;
    for (var k = 0; k < 27; k++) {
        let c = vec3<i32>(id) + vec3(k % 3, (k / 3) % 3, k / 9) - 1;
        if (any(c < vec3(0)) || any(c >= n)) { continue; }
        let t = textureLoad(occ_in, c, 0);
        m = max(m, max(t.x, t.y));
    }
    textureStore(out, id, vec4(textureLoad(occ_in, id, 0).xyz, m));
}

// How the visible gas moves on average, one value per 4 x 4 x 4 cells. The renderer carries detail finer
// than the grid along with it.
@compute @workgroup_size(4, 4, 4)
fn drift(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= S.dims / DRIFT)) { return; }
    var sum = vec4(0.0);
    for (var k = 0u; k < DRIFT * DRIFT * DRIFT; k++) {
        let c = id * DRIFT + vec3(k % DRIFT, k / DRIFT % DRIFT, k / (DRIFT * DRIFT));
        let s = textureLoad(scal_in, c, 0);
        let v = textureLoad(vel_in, c, 0).xyz + vec3(textureLoad(vel_in, c + vec3(1u, 0u, 0u), 0).x,
            textureLoad(vel_in, c + vec3(0u, 1u, 0u), 0).y, textureLoad(vel_in, c + vec3(0u, 0u, 1u), 0).z);
        sum += vec4(v * 0.5, 1.0) * (s.x + s.w + 0.01);
    }
    textureStore(out, id, vec4(sum.xyz / sum.w, 0.0));
}
