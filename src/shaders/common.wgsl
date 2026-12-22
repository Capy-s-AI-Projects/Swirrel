struct Shape {
    pos: vec3<f32>, kind: u32,
    size: vec3<f32>, mesh: u32,
    // World-to-local rotation, with the turning speed in w.
    r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>,
    // `flex` scales the velocities stored with an animated mesh, and is 0 for anything rigid.
    vel: vec3<f32>, flex: f32,
}
struct Emitter {
    shape: Shape,
    vel: vec3<f32>, density: f32,
    temperature: f32, fuel: f32, rate: f32, noise: f32,
    noise_scale: f32, pad0: f32, pad1: f32, pad2: f32,
}
struct Force {
    pos: vec3<f32>, kind: u32,
    dir: vec3<f32>, strength: f32,
    radius: f32, scale: f32, speed: f32, pad: f32,
}
struct Sim {
    dims: vec3<u32>, step: u32,
    origin: vec3<f32>, h: f32,
    dt: f32, time: f32, emitter_count: u32, collider_count: u32,
    force_count: u32, open_walls: u32, pad0: u32, pad1: u32,
    params: array<vec4<f32>, 3>,
    emitters: array<Emitter, 16>,
    colliders: array<Shape, 16>,
    forces: array<Force, 16>,
}

@group(0) @binding(0) var<uniform> S: Sim;
// Tiling curl noise in xyz, plain noise in w.
@group(0) @binding(1) var noise_tex: texture_3d<f32>;
@group(0) @binding(2) var wrap: sampler;
@group(0) @binding(3) var clamped: sampler;
// Meshes stacked along z: distance in units of the mesh's own box, then surface velocity.
@group(0) @binding(4) var mesh_tex: texture_3d<f32>;

const MESHES: f32 = 4.0;
const FLUID: u32 = 0u;
const SOLID: u32 = 1u;
const AIR: u32 = 2u;

fn box_sdf(q: vec3<f32>, half: vec3<f32>) -> f32 {
    let d = abs(q) - half;
    return length(max(d, vec3(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

fn shape_local(s: Shape, x: vec3<f32>) -> vec3<f32> {
    let d = x - s.pos;
    return vec3(dot(s.r0.xyz, d), dot(s.r1.xyz, d), dot(s.r2.xyz, d));
}

// Signed distance in metres, negative inside.
fn shape_sdf(s: Shape, x: vec3<f32>) -> f32 {
    let q = shape_local(s, x);
    let r = s.size * 0.5;
    switch s.kind {
        case 0u: {
            // Ellipsoid. Exact for a sphere.
            let k0 = length(q / r);
            let k1 = length(q / (r * r));
            if (k1 < 1e-6) { return -min(r.x, min(r.y, r.z)); }
            return k0 * (k0 - 1.0) / k1;
        }
        case 1u: { return box_sdf(q, r); }
        case 2u: {
            let m = min(r.x, r.y);
            let d = vec2(length(q.xy / r.xy) * m - m, abs(q.z) - r.z);
            return min(max(d.x, d.y), 0.0) + length(max(d, vec2(0.0)));
        }
        case 3u: { return length(vec2(length(q.xy) - (r.x - r.z), q.z)) - r.z; }
        default: {
            let outside = box_sdf(q, r);
            let u = clamp(q / s.size + 0.5, vec3(0.01), vec3(0.99));
            let d = textureSampleLevel(mesh_tex, clamped, vec3(u.xy, (u.z + f32(s.mesh)) / MESHES), 0.0).x;
            return max(d * min(s.size.x, min(s.size.y, s.size.z)), 0.0) + max(outside, 0.0)
                + min(d * min(s.size.x, min(s.size.y, s.size.z)), 0.0);
        }
    }
}

// How fast the shape's surface moves near a point.
fn shape_velocity(s: Shape, x: vec3<f32>) -> vec3<f32> {
    var v = s.vel + cross(vec3(s.r0.w, s.r1.w, s.r2.w), x - s.pos);
    if (s.flex != 0.0) {
        let u = clamp(shape_local(s, x) / s.size + 0.5, vec3(0.01), vec3(0.99));
        let own = textureSampleLevel(mesh_tex, clamped, vec3(u.xy, (u.z + f32(s.mesh)) / MESHES), 0.0).yzw * s.flex;
        v += s.r0.xyz * own.x + s.r1.xyz * own.y + s.r2.xyz * own.z;
    }
    return v;
}

struct Hit { d: f32, vel: vec3<f32> }

fn colliders_at(x: vec3<f32>) -> Hit {
    var h = Hit(1e4, vec3(0.0));
    var nearest = 0u;
    for (var i = 0u; i < S.collider_count; i++) {
        let d = shape_sdf(S.colliders[i], x);
        if (d < h.d) { h.d = d; nearest = i; }
    }
    // Only fluid within reach of a collider needs its speed.
    if (h.d < 3.0 * S.h) { h.vel = shape_velocity(S.colliders[nearest], x); }
    return h;
}

// 0 to 1: how strongly an emitter acts at a point.
fn emitter_mask(e: Emitter, x: vec3<f32>) -> f32 {
    let d = shape_sdf(e.shape, x);
    var m = smoothstep(S.h, -S.h, d);
    if (m > 0.0 && e.noise > 0.0) {
        let p = x / e.noise_scale;
        let n = textureSampleLevel(noise_tex, wrap, p / 8.0 + vec3(0.0, 0.0, -S.time * 0.21), 0.0).w
              + 0.5 * textureSampleLevel(noise_tex, wrap, p / 4.0 + vec3(0.13, S.time * 0.17, 0.4), 0.0).w;
        m *= mix(1.0, smoothstep(-0.25, 0.45, n), e.noise);
    }
    return m;
}

fn swirl(p: vec3<f32>, shift: f32) -> vec3<f32> {
    return textureSampleLevel(noise_tex, wrap, p + vec3(shift, shift * 0.5, -shift), 0.0).xyz;
}

// Acceleration from force nodes, given the velocity already there.
fn forces_at(x: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    var a = vec3(0.0);
    for (var i = 0u; i < S.force_count; i++) {
        let f = S.forces[i];
        let d = x - f.pos;
        switch f.kind {
            case 0u: { a += (f.dir - v) * f.strength; }
            case 1u: {
                let p = x / (f.scale * 4.0);
                // Two patterns turn into each other in place. Sliding one pattern along instead would
                // push whatever sits still, such as a flame, the same way for seconds.
                let c = cos(f.speed); let s = sin(f.speed);
                a += f.strength * (swirl(p, 0.0) * c + swirl(p, 0.37) * s
                    + 0.5 * (swirl(p * 2.03, 0.61) * cos(f.speed * 1.7) + swirl(p * 2.03, 0.83) * sin(f.speed * 1.7)));
            }
            case 2u: {
                let axis = normalize(f.dir + vec3(0.0, 0.0, 1e-6));
                let r = d - axis * dot(d, axis);
                a += f.strength * cross(axis, r / f.radius) * exp(-dot(r, r) / (f.radius * f.radius));
            }
            default: {
                let l = length(d);
                a -= f.strength * d / max(l, 0.05) * exp(-(l * l) / (f.radius * f.radius));
            }
        }
    }
    return a;
}
