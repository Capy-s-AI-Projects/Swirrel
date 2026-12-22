// Liquid as particles that carry velocity (APIC, with a FLIP blend for splashes) over a staggered
// grid that keeps it incompressible. Particle positions are in cells, velocities in m/s.

struct Particle {
    pos: vec3<f32>, alive: f32,
    vel: vec3<f32>, c00: f32,
    c1: vec4<f32>, // c01 c02 c10 c11
    c2: vec4<f32>, // c12 c20 c21 c22
}
// `made` counts slots ever used, `free` the recycled ones waiting in `free_list`.
struct Counter { made: atomic<i32>, free: atomic<i32>, max: i32, detail: u32 }

@group(0) @binding(5) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(6) var<storage, read_write> counter: Counter;
@group(0) @binding(7) var<storage, read_write> free_list: array<u32>;
@group(0) @binding(8) var<storage, read_write> count: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read_write> acc: array<atomic<i32>>;
@group(0) @binding(10) var<storage, read_write> grid: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read_write> old: array<vec4<f32>>;
@group(0) @binding(12) var<storage, read_write> pressure: array<f32>;
@group(0) @binding(13) var<storage, read_write> rhs: array<f32>;
@group(0) @binding(14) var<storage, read_write> cell: array<u32>;
@group(0) @binding(15) var<storage, read_write> stats: array<atomic<u32>, 4>;
@group(0) @binding(16) var<storage, read_write> args: array<u32, 4>;
@group(0) @binding(17) var field_in: texture_3d<f32>;
@group(0) @binding(18) var out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(19) var near: texture_3d<f32>;

const PER_CELL: u32 = 8u;
const FIXED: f32 = 1048576.0;
const MAX_CELLS_PER_STEP: f32 = 5.0;
const TILE: u32 = 8u;

fn at(c: vec3<u32>) -> u32 { return c.x + S.dims.x * (c.y + S.dims.y * c.z); }
fn face(c: vec3<u32>) -> u32 { return c.x + (S.dims.x + 1u) * (c.y + (S.dims.y + 1u) * c.z); }
fn axis(a: i32) -> vec3<f32> { return vec3(f32(a == 0), f32(a == 1), f32(a == 2)); }
fn to_world(x: vec3<f32>) -> vec3<f32> { return S.origin + x * S.h; }
fn corner(k: u32) -> vec3<u32> { return vec3(k & 1u, (k >> 1u) & 1u, k >> 2u); }
fn affine(p: Particle) -> mat3x3<f32> {
    // Column a is the velocity gradient of component a.
    return mat3x3(vec3(p.c00, p.c1.xy), vec3(p.c1.zw, p.c2.x), p.c2.yzw);
}
fn hash(n: u32) -> u32 { var x = n * 747796405u + 2891336453u; x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u; return (x >> 22u) ^ x; }
fn random3(n: u32) -> vec3<f32> {
    let a = hash(n); let b = hash(a); let c = hash(b);
    return vec3(f32(a), f32(b), f32(c)) / 4294967296.0;
}
fn wall_bit(c: vec3<i32>) -> u32 {
    let d = vec3<i32>(S.dims);
    var bit = 6u;
    if (c.x < 0) { bit = 0u; } else if (c.x >= d.x) { bit = 1u; }
    if (c.y < 0) { bit = 2u; } else if (c.y >= d.y) { bit = 3u; }
    if (c.z < 0) { bit = 4u; } else if (c.z >= d.z) { bit = 5u; }
    return bit;
}
fn kind(c: vec3<i32>) -> u32 {
    let bit = wall_bit(c);
    // A closed roof stops particles but never holds pressure, or liquid would hang from it.
    if (bit == 5u) { return AIR; }
    if (bit < 6u) { return select(SOLID, AIR, ((S.open_walls >> bit) & 1u) == 1u); }
    return cell[at(vec3<u32>(c))];
}

// Liquid with no air on any side.
fn is_deep(c: vec3<i32>) -> bool {
    if (kind(c) != FLUID) { return false; }
    for (var a = 0; a < 3; a++) {
        let e = vec3<i32>(axis(a));
        if (kind(c + e) == AIR || kind(c - e) == AIR) { return false; }
    }
    return true;
}

// Stencil for one velocity component at a point.
struct Stencil { base: vec3<i32>, f: vec3<f32> }
fn stencil(x: vec3<f32>, a: i32) -> Stencil {
    let g = x - 0.5 + 0.5 * axis(a);
    let hi = vec3<f32>(S.dims);
    let q = clamp(g, vec3(0.0), hi - 0.001);
    return Stencil(vec3<i32>(floor(q)), fract(q));
}
fn weight(s: Stencil, o: vec3<u32>) -> f32 {
    let w = mix(1.0 - s.f, s.f, vec3<f32>(o));
    return w.x * w.y * w.z;
}

fn grid_velocity(x: vec3<f32>) -> vec3<f32> {
    var v = vec3(0.0);
    for (var a = 0; a < 3; a++) {
        let s = stencil(x, a);
        for (var k = 0u; k < 8u; k++) {
            let o = corner(k);
            v[a] += weight(s, o) * grid[face(vec3<u32>(s.base) + o)][a];
        }
    }
    return v;
}

// --- Particles in ---

@compute @workgroup_size(256)
fn bin(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= u32(atomicLoad(&counter.made))) { return; }
    let p = particles[id.x];
    if (p.alive > 0.5) { atomicAdd(&count[at(min(vec3<u32>(p.pos), S.dims - 1u))], 1u); }
}

// Tops up every cell inside an emitter to its full share of particles.
@compute @workgroup_size(4, 4, 4)
fn emit(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= S.dims)) { return; }
    let have = atomicLoad(&count[at(id)]);
    if (have >= PER_CELL) { return; }
    let world = to_world(vec3<f32>(id) + 0.5);
    for (var i = 0u; i < S.emitter_count; i++) {
        let e = S.emitters[i];
        if (shape_sdf(e.shape, world) > 0.0 || colliders_at(world).d < 0.0) { continue; }
        for (var n = have; n < PER_CELL; n++) {
            let seed = at(id) * 8u + n + S.step * 7919u;
            let x = vec3<f32>(id) + (vec3<f32>(corner(n)) + 0.1 + 0.8 * random3(seed)) * 0.5;
            var slot: i32;
            let f = atomicSub(&counter.free, 1);
            if (f > 0) { slot = i32(free_list[f - 1]); } else {
                slot = atomicAdd(&counter.made, 1);
                if (slot >= counter.max) { atomicSub(&counter.made, 1); return; }
            }
            particles[slot] = Particle(x, 1.0, e.vel + shape_velocity(e.shape, world), 0.0, vec4(0.0), vec4(0.0));
        }
        return;
    }
}

@compute @workgroup_size(1)
fn prepare() {
    atomicMax(&counter.free, 0);
    atomicMin(&counter.made, counter.max);
    let n = atomicLoad(&counter.made);
    args[0] = (u32(n) + 255u) / 256u; args[1] = 1u; args[2] = 1u;
    atomicStore(&stats[1], u32(n - atomicLoad(&counter.free)));
}

// --- Particles to grid ---

@compute @workgroup_size(256)
fn scatter(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= u32(atomicLoad(&counter.made))) { return; }
    let p = particles[id.x];
    if (p.alive < 0.5) { return; }
    let to_grid = S.dt / S.h * FIXED;
    let c = affine(p);
    atomicAdd(&count[at(min(vec3<u32>(p.pos), S.dims - 1u))], 1u);
    for (var a = 0; a < 3; a++) {
        let s = stencil(p.pos, a);
        for (var k = 0u; k < 8u; k++) {
            let o = corner(k);
            let w = weight(s, o);
            let node = vec3<f32>(s.base) + vec3<f32>(o) + 0.5 - 0.5 * axis(a);
            let v = p.vel[a] + dot(c[a], node - p.pos);
            let i = (face(vec3<u32>(s.base) + o) * 3u + u32(a)) * 2u;
            atomicAdd(&acc[i], i32(w * clamp(v * to_grid, -8.0 * FIXED, 8.0 * FIXED)));
            atomicAdd(&acc[i + 1u], i32(w * FIXED));
        }
    }
}

@compute @workgroup_size(4, 4, 4)
fn classify(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= S.dims)) { return; }
    let i = at(id);
    var k = select(AIR, FLUID, atomicLoad(&count[i]) > 0u);
    if (S.collider_count > 0u && colliders_at(to_world(vec3<f32>(id) + 0.5)).d < 0.0) { k = SOLID; }
    cell[i] = k;
}

@compute @workgroup_size(4, 4, 4)
fn forces(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id > S.dims)) { return; }
    let c = vec3<i32>(id);
    let i = face(id);
    var v = vec3(0.0);
    var known = vec3(0.0);
    for (var a = 0; a < 3; a++) {
        let j = (i * 3u + u32(a)) * 2u;
        let w = f32(atomicLoad(&acc[j + 1u]));
        if (w > 0.0) { v[a] = f32(atomicLoad(&acc[j])) / w * S.h / S.dt; known[a] = 1.0; }
    }
    old[i] = vec4(v, dot(known, vec3(1.0, 2.0, 4.0)));
    if (any(known > vec3(0.0))) {
        v.z -= S.params[0].x * S.dt;
        if (S.force_count > 0u) { v += S.dt * forces_at(to_world(vec3<f32>(id) + 0.5), v); }
    }
    // A tap keeps pushing when it is under the surface, where there is no room to add liquid.
    if (S.emitter_count > 0u) {
        for (var a = 0; a < 3; a++) {
            if (known[a] == 0.0) { continue; }
            let world = to_world(vec3<f32>(id) + 0.5 - 0.5 * axis(a));
            for (var i = 0u; i < S.emitter_count; i++) {
                let e = S.emitters[i];
                if (e.vel[a] == 0.0 || shape_sdf(e.shape, world) > 0.0) { continue; }
                let want = e.vel[a] + shape_velocity(e.shape, world)[a];
                v[a] = select(min(v[a], want), max(v[a], want), e.vel[a] > 0.0);
            }
        }
    }
    for (var a = 0; a < 3; a++) {
        let lo = c - vec3<i32>(axis(a));
        if (kind(c) == SOLID || kind(lo) == SOLID) {
            v[a] = 0.0;
            if (S.collider_count > 0u && (wall_bit(c) == 6u) && (wall_bit(lo) == 6u)) {
                v[a] = colliders_at(to_world(vec3<f32>(id) + 0.5 - 0.5 * axis(a))).vel[a];
            }
        }
    }
    grid[i] = vec4(v, 0.0);
}

// --- Pressure ---

@compute @workgroup_size(4, 4, 4)
fn divergence(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= S.dims)) { return; }
    let i = at(id);
    if (cell[i] != FLUID) { rhs[i] = 0.0; return; }
    let v = grid[face(id)].xyz;
    let d = grid[face(id + vec3(1u, 0u, 0u))].x + grid[face(id + vec3(0u, 1u, 0u))].y
          + grid[face(id + vec3(0u, 0u, 1u))].z - v.x - v.y - v.z;
    // Hold the packing at its starting density: crowded cells push outwards and, away from the
    // surface, sparse ones draw in. Without both the volume drifts over time.
    let crowd = f32(atomicLoad(&count[i])) / f32(PER_CELL) - 1.0;
    let fix = select(clamp(crowd - 0.25, 0.0, 1.5), clamp(crowd, -0.75, 1.5), is_deep(vec3<i32>(id)));
    rhs[i] = fix * 0.15 * S.h / S.dt - d;
}

@compute @workgroup_size(4, 4, 4)
fn project(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id > S.dims)) { return; }
    let c = vec3<i32>(id);
    let i = face(id);
    var v = grid[i].xyz;
    var level = 0.0;
    let kc = kind(c);
    var here = 0.0;
    if (kc == FLUID) { here = pressure[at(id)]; }
    var place = 1.0;
    for (var a = 0; a < 3; a++) {
        let lo = c - vec3<i32>(axis(a));
        let kl = kind(lo);
        if (kc == SOLID || kl == SOLID) { level += place; }
        else if (kc == FLUID || kl == FLUID) {
            var below = 0.0;
            if (kl == FLUID) { below = pressure[at(vec3<u32>(lo))]; }
            v[a] -= here - below;
            level += place;
        }
        place *= 16.0;
    }
    grid[i] = vec4(v, level);
}

// Carries velocity outwards from the liquid one layer per pass. `w` holds, per component, the pass
// that filled it (0 = not yet), so passes can share one buffer.
fn spread(id: vec3<u32>, pass_index: f32) {
    if (any(id > S.dims)) { return; }
    let i = face(id);
    var g = grid[i];
    let mine = vec3(g.w % 16.0, floor(g.w / 16.0) % 16.0, floor(g.w / 256.0));
    if (all(mine > vec3(0.0))) { return; }
    var sum = vec3(0.0); var n = vec3(0.0);
    for (var a = 0; a < 3; a++) {
        for (var s = -1; s <= 1; s += 2) {
            let q = vec3<i32>(id) + s * vec3<i32>(axis(a));
            if (any(q < vec3(0)) || any(q > vec3<i32>(S.dims))) { continue; }
            let o = grid[face(vec3<u32>(q))];
            let l = vec3(o.w % 16.0, floor(o.w / 16.0) % 16.0, floor(o.w / 256.0));
            let ok = select(vec3(0.0), vec3(1.0), (l > vec3(0.0)) & (l <= vec3(pass_index)));
            sum += ok * o.xyz; n += ok;
        }
    }
    let fill = (mine == vec3(0.0)) & (n > vec3(0.0));
    let v = select(g.xyz, sum / max(n, vec3(1.0)), fill);
    grid[i] = vec4(v, dot(select(mine, vec3(pass_index + 1.0), fill), vec3(1.0, 16.0, 256.0)));
}
@compute @workgroup_size(4, 4, 4)
fn spread1(@builtin(global_invocation_id) id: vec3<u32>) { spread(id, 1.0); }
@compute @workgroup_size(4, 4, 4)
fn spread2(@builtin(global_invocation_id) id: vec3<u32>) { spread(id, 2.0); }
@compute @workgroup_size(4, 4, 4)
fn spread3(@builtin(global_invocation_id) id: vec3<u32>) { spread(id, 3.0); }

// --- Grid to particles ---

@compute @workgroup_size(256)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= u32(atomicLoad(&counter.made))) { return; }
    var p = particles[id.x];
    if (p.alive < 0.5) { return; }
    var pic = vec3(0.0); var change = vec3(0.0);
    var c = mat3x3<f32>();
    for (var a = 0; a < 3; a++) {
        let s = stencil(p.pos, a);
        var dw = 0.0;
        for (var k = 0u; k < 8u; k++) {
            let o = corner(k);
            let i = face(vec3<u32>(s.base) + o);
            let w = mix(1.0 - s.f, s.f, vec3<f32>(o));
            let ww = w.x * w.y * w.z;
            let v = grid[i][a];
            pic[a] += ww * v;
            let g = vec3<f32>(o) * 2.0 - 1.0;
            c[a] += v * g * vec3(w.y * w.z, w.x * w.z, w.x * w.y);
            let was = old[i];
            if (((u32(was.w) >> u32(a)) & 1u) == 1u) { change[a] += ww * (v - was[a]); dw += ww; }
        }
        change[a] /= max(dw, 0.05);
    }
    let calm = exp(-S.params[0].z * S.dt);
    var v = mix(pic, p.vel + change, S.params[0].y * 0.97 * calm);

    let limit = MAX_CELLS_PER_STEP * S.h / S.dt;
    v = clamp(v, vec3(-limit), vec3(limit));
    let k = S.dt / S.h;
    // Midpoint step, with the velocity halfway along estimated from the gradient just gathered.
    let bend = 0.5 * k * vec3(dot(c[0], pic), dot(c[1], pic), dot(c[2], pic));
    let most = 0.5 * length(pic);
    let course = pic + bend * min(1.0, most / max(length(bend), 1e-6));
    var x = p.pos + k * clamp(course, vec3(-limit), vec3(limit));

    if (S.collider_count > 0u) {
        let w = to_world(x);
        let d = colliders_at(w).d;
        if (d < 0.1 * S.h) {
            let e = vec2(0.5 * S.h, 0.0);
            let n = normalize(vec3(colliders_at(w + e.xyy).d, colliders_at(w + e.yxy).d, colliders_at(w + e.yyx).d) - d + 1e-7);
            x += n * min((0.1 * S.h - d) / S.h, 2.0);
            let hit = colliders_at(w).vel;
            v -= n * min(dot(v - hit, n), 0.0);
        }
    }
    c = c * calm;
    let bit = wall_bit(vec3<i32>(floor(x)));
    if (bit < 6u && ((S.open_walls >> bit) & 1u) == 1u) {
        particles[id.x].alive = 0.0;
        free_list[atomicAdd(&counter.free, 1)] = id.x;
        return;
    }
    let lo = vec3(0.02); let hi = vec3<f32>(S.dims) - 0.02;
    v = select(v, vec3(0.0), ((x < lo) & (v < vec3(0.0))) | ((x > hi) & (v > vec3(0.0))));
    x = clamp(x, lo, hi);
    let speed = max(abs(v.x), max(abs(v.y), abs(v.z)));
    atomicMax(&stats[0], u32(speed * 1000.0));
    particles[id.x] = Particle(x, 1.0, v, c[0].x, vec4(c[0].yz, c[1].xy), vec4(c[1].z, c[2]));
}

// --- Surface ---
// Particle mass is splatted onto a grid `detail` times finer, then smoothed into a fill fraction.
// Velocity comes from the solver's own grid.

@compute @workgroup_size(256)
fn splat(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= u32(atomicLoad(&counter.made))) { return; }
    let p = particles[id.x];
    if (p.alive < 0.5) { return; }
    let n = S.dims * counter.detail;
    let g = p.pos * f32(counter.detail) - 0.5;
    let b = vec3<i32>(floor(g));
    let f = g - floor(g);
    let mass = FIXED / 16.0;
    for (var k = 0u; k < 8u; k++) {
        let o = corner(k);
        let c = vec3<u32>(clamp(b + vec3<i32>(o), vec3(0), vec3<i32>(n) - 1));
        let ww = mix(1.0 - f, f, vec3<f32>(o));
        let w = ww.x * ww.y * ww.z * mass;
        atomicAdd(&acc[c.x + n.x * (c.y + n.y * c.z)], i32(w));
    }
}

@compute @workgroup_size(4, 4, 4)
fn resolve(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = S.dims * counter.detail;
    if (any(id >= n)) { return; }
    let w = f32(atomicLoad(&acc[id.x + n.x * (id.y + n.y * id.z)]));
    let c = vec3<i32>(id / counter.detail);
    // Deep inside there are no gaps, only uneven particles. Left alone they would become bubbles.
    let deep = is_deep(c);
    if (w == 0.0 && !deep) { textureStore(out, id, vec4(0.0)); return; }
    let share = f32(PER_CELL) / f32(counter.detail * counter.detail * counter.detail);
    // Counting anything over half full as solid liquid keeps thin sheets and hides sampling noise.
    var fill = min(w / (FIXED / 16.0) / share * 1.6, 1.0);
    if (deep) { fill = 1.0; }
    let v = grid_velocity((vec3<f32>(id) + 0.5) / f32(counter.detail));
    textureStore(out, id, vec4(v * fill, fill));
}

@compute @workgroup_size(4, 4, 4)
fn blur(@builtin(global_invocation_id) id: vec3<u32>) {
    if (textureLoad(near, id / (TILE * counter.detail), 0).w == 0.0) { textureStore(out, id, vec4(0.0)); return; }
    let n = vec3<f32>(S.dims * counter.detail);
    if (any(vec3<f32>(id) >= n)) { return; }
    // Eight linear taps at half-cell offsets make a 3^3 binomial filter.
    var s = vec4(0.0);
    for (var k = 0u; k < 8u; k++) {
        s += textureSampleLevel(field_in, clamped, (vec3<f32>(id) + vec3<f32>(corner(k))) / n, 0.0);
    }
    textureStore(out, id, s / 8.0);
}

// The fullest point in and just around each simulation cell. Reuses the splatting buffer.
@compute @workgroup_size(4, 4, 4)
fn crest(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= S.dims)) { return; }
    var m = 0.0;
    if (textureLoad(near, id / TILE, 0).w > 0.0) {
        let n = vec3<i32>(S.dims * counter.detail);
        let k = i32(counter.detail) + 2;
        // Deep liquid, which is most of it, needs only one look.
        m = textureLoad(field_in, id * counter.detail, 0).w;
        for (var i = 0; i < k * k * k && m < 0.98; i++) {
            let c = vec3<i32>(id * counter.detail) + vec3(i % k, (i / k) % k, i / (k * k)) - 1;
            m = max(m, textureLoad(field_in, clamp(c, vec3(0), n - 1), 0).w);
        }
    }
    atomicStore(&acc[at(id)], i32(m * 65536.0));
}

// Smoothing thins out falling sheets and spray until they miss the surface level, though the liquid is
// still there. Measuring fill against the fullest point nearby keeps them, and leaves deep liquid alone.
const FAINTEST: f32 = 0.15;

// Velocity was weighted by fill for smoothing. That is undone here too.
@compute @workgroup_size(4, 4, 4)
fn finish(@builtin(global_invocation_id) id: vec3<u32>) {
    if (textureLoad(near, id / (TILE * counter.detail), 0).w == 0.0) { textureStore(out, id, vec4(0.0)); return; }
    let s = textureLoad(field_in, id, 0);
    if (s.w < 0.001) { textureStore(out, id, vec4(0.0)); return; }
    if (s.w > 0.98) { textureStore(out, id, vec4(s.xyz / s.w, s.w)); return; }
    let g = (vec3<f32>(id) + 0.5) / f32(counter.detail) - 0.5;
    let b = floor(g);
    var m = 0.0;
    for (var k = 0u; k < 8u; k++) {
        let o = corner(k);
        let c = vec3<u32>(clamp(vec3<i32>(b) + vec3<i32>(o), vec3(0), vec3<i32>(S.dims) - 1));
        let w = mix(1.0 - (g - b), g - b, vec3<f32>(o));
        m += w.x * w.y * w.z * f32(atomicLoad(&acc[at(c)])) / 65536.0;
    }
    textureStore(out, id, vec4(s.xyz / max(s.w, 0.01), min(s.w / max(m, FAINTEST), 1.0)));
}

var<workgroup> peak: atomic<u32>;
@compute @workgroup_size(4, 4, 4)
fn tiles(@builtin(workgroup_id) tile: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>,
         @builtin(local_invocation_index) li: u32) {
    let k = 2u * counter.detail;
    var m = 0.0;
    for (var i = 0u; i < k * k * k; i++) {
        let c = (tile * 4u + l) * k + vec3(i % k, (i / k) % k, i / (k * k));
        m = max(m, textureLoad(field_in, c, 0).w);
    }
    atomicMax(&peak, u32(m * 65535.0));
    workgroupBarrier();
    if (li == 0u) { textureStore(out, tile, vec4(f32(atomicLoad(&peak)) / 65535.0)); }
}

// Marks tiles that hold liquid, or touch one that does.
@compute @workgroup_size(4, 4, 4)
fn dilate(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = vec3<i32>(S.dims / TILE);
    if (any(vec3<i32>(id) >= n)) { return; }
    var m = 0.0;
    for (var k = 0; k < 27; k++) {
        let c = clamp(vec3<i32>(id) + vec3(k % 3, (k / 3) % 3, k / 9) - 1, vec3(0), n - 1);
        m = max(m, textureLoad(field_in, c, 0).w);
    }
    textureStore(out, id, vec4(m));
}
