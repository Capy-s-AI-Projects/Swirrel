// A scene from Blender around the fluid. Everything happens in the fluid's own space, so a fluid that
// was moved, turned or scaled in Blender needs nothing special. Depths are in Blender's metres.

// Turns a place into image coordinates from -1 to 1 (y up) and a depth.
struct Camera { x: vec4<f32>, y: vec4<f32>, z: vec4<f32>, kind: u32, bias: f32, layer: u32, pad: u32 }
const NO_CAMERA: u32 = 0u;
const FLAT: u32 = 1u;
const PERSPECTIVE: u32 = 2u;
const ROUND: u32 = 3u;

struct Lamp {
    // Toward a sun, or where any other lamp is.
    place: vec3<f32>, sun: u32,
    // Light arriving from a sun, or sent each way by any other lamp.
    color: vec3<f32>, radius: f32,
    // Where a spot or area lamp points, and the cosines at which a spot's cone ends and starts to fade.
    dir: vec3<f32>, outer: f32,
    inner: f32, area: u32, pad0: u32, pad1: u32,
    seen: Camera,
}
struct View {
    eye: vec3<f32>, ortho: u32,
    right: vec3<f32>, lamp_count: u32,
    up: vec3<f32>, scale: f32,
    forward: vec3<f32>, finer: u32,
    top: vec3<f32>, glint: f32,
    sky: vec3<f32>, pad: f32,
    color: vec3<f32>, density: f32,
    anisotropy: f32, flame: f32, kelvin: f32, clarity: f32,
    corner: vec2<u32>, frame: u32, ior: f32,
    contrast: f32, detail: f32, time: f32, pad1: f32,
    camera: Camera,
    probe: Camera,
    lamps: array<Lamp, 7>,
}

@group(0) @binding(5) var<uniform> V: View;
@group(0) @binding(11) var image: texture_storage_2d<rgba32float, write>;
// The rest of the scene: its picture, and its depth `finer` times as sharp.
@group(0) @binding(12) var picture: texture_2d<f32>;
@group(0) @binding(13) var depths: texture_2d<f32>;
// Colour and distance all around the fluid.
@group(0) @binding(14) var around: texture_2d<f32>;
@group(0) @binding(15) var lamp_depths: texture_2d_array<f32>;
// Light from lamps 0 to 3 is in `light_in`. Here are 4 to 6, and the sky in w.
@group(0) @binding(16) var light_more: texture_3d<f32>;
@group(0) @binding(17) var out_more: texture_storage_3d<rgba16float, write>;

const NOTHING: f32 = 1e6;

fn project(c: Camera, x: vec3<f32>) -> vec3<f32> {
    let q = vec3(dot(c.x, vec4(x, 1.0)), dot(c.y, vec4(x, 1.0)), dot(c.z, vec4(x, 1.0)));
    if (c.kind == PERSPECTIVE) { return vec3(q.xy / max(q.z, 1e-6), q.z); }
    if (c.kind == ROUND) {
        let d = max(length(q), 1e-6);
        return vec3(atan2(q.x, q.z) / PI, asin(clamp(q.y / d, -1.0, 1.0)) / (0.5 * PI), d);
    }
    return q;
}

fn texel(p: vec2<f32>, size: vec2<u32>) -> vec2<f32> { return (vec2(p.x, -p.y) * 0.5 + 0.5) * vec2<f32>(size); }

fn inside(p: vec2<f32>) -> bool { return all(abs(p) < vec2(1.0)); }

// How much of a lamp the scene's objects leave.
fn object_shadow(l: Lamp, x: vec3<f32>) -> f32 {
    if (l.seen.kind == NO_CAMERA) { return 1.0; }
    let p = project(l.seen, x);
    if (p.z <= 0.0 || !inside(p.xy)) { return 1.0; }
    let size = textureDimensions(lamp_depths);
    let at = texel(p.xy, size) - 0.5;
    let c = vec2<i32>(floor(at));
    let f = at - floor(at);
    var lit = 0.0;
    for (var i = 0; i < 16; i++) {
        let o = vec2(i % 4, i / 4) - 1;
        let k = clamp(c + o, vec2(0), vec2<i32>(size) - 1);
        // Three texels wide, sliding smoothly from one to the next.
        let w = clamp(vec2(2.0) - abs(vec2<f32>(o) - f), vec2(0.0), vec2(1.0));
        lit += w.x * w.y * f32(textureLoad(lamp_depths, k, l.seen.layer, 0).x > p.z - l.seen.bias);
    }
    return lit / 9.0;
}

// Which way a lamp is, how far, and the light arriving from it with nothing in between.
struct Arriving { dir: vec3<f32>, reach: f32, color: vec3<f32> }

fn arriving(l: Lamp, x: vec3<f32>) -> Arriving {
    if (l.sun == 1u) { return Arriving(l.place, NOTHING, l.color); }
    let d = l.place - x;
    let far = max(length(d), 1e-5);
    let dir = d / far;
    var c = l.color / max(far * far * V.scale * V.scale, l.radius * l.radius);
    let facing = dot(-dir, l.dir);
    if (l.area == 1u) { c *= max(facing, 0.0); }
    if (l.outer > -1.0) { c *= smoothstep(l.outer, l.inner, facing); }
    return Arriving(dir, far, c);
}

// Half-resolution lighting: how much of each lamp and of the sky reaches each point.
@compute @workgroup_size(4, 4, 4)
fn light(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = textureDimensions(out);
    if (any(id >= n)) { return; }
    let u = (vec3<f32>(id) + 0.5) / vec3<f32>(n);
    let x = S.origin + u * extent();
    var lit = array<f32, 8>(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0);
    if (textureSampleLevel(occ, clamped, u, 0.0).w > EMPTY) {
        for (var i = 0u; i < V.lamp_count; i++) {
            let a = arriving(V.lamps[i], x);
            lit[i] = march_shadow(x, a.dir, a.reach, 16) * object_shadow(V.lamps[i], x);
        }
        lit[7] = march_shadow(x, V.top, NOTHING, 6);
    }
    textureStore(out, id, vec4(lit[0], lit[1], lit[2], lit[3]));
    textureStore(out_more, id, vec4(lit[4], lit[5], lit[6], lit[7]));
}

fn scattered(x: vec3<f32>, rd: vec3<f32>) -> vec3<f32> {
    let a = textureSampleLevel(light_in, clamped, unit(x), 0.0);
    let b = textureSampleLevel(light_more, clamped, unit(x), 0.0);
    var c = V.sky * (0.25 + 0.75 * b.w);
    for (var i = 0u; i < V.lamp_count; i++) {
        var lit = 0.0;
        if (i < 4u) { lit = a[i]; } else { lit = b[i - 4u]; }
        if (lit <= 0.0) { continue; }
        let l = arriving(V.lamps[i], x);
        c += l.color * toward_eye(dot(rd, l.dir), lit);
    }
    return c;
}

fn body_light(x: vec3<f32>) -> vec3<f32> {
    var c = V.sky * 0.6;
    for (var i = 0u; i < V.lamp_count; i++) {
        c += arriving(V.lamps[i], x).color * object_shadow(V.lamps[i], x) * 0.25 / PI;
    }
    return c;
}

// Bilinear, by hand since full floats have no filtering everywhere.
fn picture_at(p: vec2<f32>) -> vec4<f32> {
    let size = textureDimensions(picture);
    let at = texel(p, size) - 0.5;
    let c = vec2<i32>(floor(at));
    let f = at - floor(at);
    let top = vec2<i32>(size) - 1;
    let a = textureLoad(picture, clamp(c, vec2(0), top), 0);
    let b = textureLoad(picture, clamp(c + vec2(1, 0), vec2(0), top), 0);
    let d = textureLoad(picture, clamp(c + vec2(0, 1), vec2(0), top), 0);
    let e = textureLoad(picture, clamp(c + vec2(1, 1), vec2(0), top), 0);
    return mix(mix(a, b, f.x), mix(d, e, f.x), f.y);
}

fn depth_at(p: vec2<f32>) -> f32 {
    let size = textureDimensions(depths);
    return textureLoad(depths, min(vec2<u32>(texel(p, size)), size - 1u), 0).x;
}

fn around_at(p: vec2<f32>) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(around));
    let at = texel(p, vec2<u32>(size)) - 0.5;
    let c = vec2<i32>(floor(at));
    let f = at - floor(at);
    var sum = vec4(0.0);
    for (var i = 0; i < 4; i++) {
        let o = vec2(i % 2, i / 2);
        // Sideways it goes all the way round.
        let k = vec2((c.x + o.x + size.x) % size.x, clamp(c.y + o.y, 0, size.y - 1));
        let w = mix(1.0 - f, f, vec2<f32>(o));
        sum += w.x * w.y * textureLoad(around, k, 0);
    }
    return sum;
}

// `on_picture` means the camera sees the very place the ray ends.
struct Seen { t: f32, on_picture: bool, at: vec2<f32> }

// The pixel being drawn, and what the camera sees in it.
var<private> here: vec2<u32>;
var<private> here_t: f32;
// How solid the last thing looked at was. Below 1 only where Blender's film is transparent.
var<private> solid: f32 = 1.0;

fn trace(ro: vec3<f32>, rd: vec3<f32>, first: bool) -> Seen {
    if (first) { return Seen(here_t, true, vec2(0.0)); }
    // Follow the ray across the picture until it passes behind what the camera saw there.
    var step = S.h;
    var t = 0.0;
    // A ray that starts on a surface, such as where water rests on the ground, counts as in front of it.
    let start = project(V.camera, ro);
    var before = start.z > 0.0 && inside(start.xy) && start.z - depth_at(start.xy) < 1.5 * S.h * V.scale;
    for (var i = 0; i < 44; i++) {
        let next = t + step;
        let p = project(V.camera, ro + rd * next);
        if (p.z <= 0.0 || !inside(p.xy)) { break; }
        let behind = p.z - depth_at(p.xy);
        // Far behind means something nearer hides this part of the ray, so it says nothing.
        if (behind > 0.0 && before && behind < (1.5 * step + 2.0 * S.h) * V.scale) {
            var a = t; var b = next;
            for (var k = 0; k < 6; k++) {
                let m = 0.5 * (a + b);
                let q = project(V.camera, ro + rd * m);
                if (q.z > depth_at(q.xy)) { b = m; } else { a = m; }
            }
            return Seen(b, true, project(V.camera, ro + rd * b).xy);
        }
        before = behind <= 0.0;
        t = next;
        step *= 1.18;
    }
    return Seen(NOTHING, false, vec2(0.0));
}

fn environment(ro: vec3<f32>, rd: vec3<f32>) -> vec3<f32> {
    var c = vec3(0.0);
    let far = project(V.camera, ro + rd * 1e5);
    if (far.z > 0.0 && inside(far.xy) && depth_at(far.xy) >= NOTHING) {
        // Open sky the camera can see itself, much sharper than the small view around the fluid.
        let s = picture_at(far.xy);
        solid = s.w;
        c = s.xyz;
    } else {
        // That view is from one place. Aim for where the ray meets what it shows, not just its direction.
        var t = 1e4;
        for (var i = 0; i < 4; i++) {
            let p = project(V.probe, ro + rd * t);
            let d = min(around_at(p.xy).w, 1e4);
            t = max(t + (d - p.z) / V.scale, S.h);
        }
        c = around_at(project(V.probe, ro + rd * t).xy).xyz;
    }
    // Lamps have no body in Blender's pictures, but water glitters with them.
    for (var i = 0u; i < V.lamp_count; i++) {
        let l = arriving(V.lamps[i], ro);
        c += l.color * pow(max(dot(rd, l.dir), 0.0), 600.0) * V.glint;
    }
    return c;
}

fn look(ro: vec3<f32>, rd: vec3<f32>, h: Seen, first: bool) -> vec3<f32> {
    solid = 1.0;
    if (!h.on_picture) { return environment(ro, rd); }
    var c = vec4(0.0);
    if (first) { c = textureLoad(picture, here, 0); } else { c = picture_at(h.at); }
    solid = c.w;
    return c.xyz;
}

fn scene(ro: vec3<f32>, rd: vec3<f32>) -> vec3<f32> { return look(ro, rd, trace(ro, rd, false), false); }

struct Ray { ro: vec3<f32>, rd: vec3<f32> }

// The ray through one of the finer points of a pixel. Also notes what the camera sees there.
fn view_ray(id: vec2<u32>, k: u32) -> Ray {
    let fine = id * V.finer + vec2(k % V.finer, k / V.finer);
    let p = (vec2<f32>(fine) + 0.5) / vec2<f32>(textureDimensions(depths)) * 2.0 - 1.0;
    let side = V.right * p.x - V.up * p.y;
    var r = Ray(V.eye + side, V.forward);
    if (V.ortho == 0u) { r = Ray(V.eye, V.forward + side); }
    let long = length(r.rd);
    here = id;
    here_t = min(textureLoad(depths, fine, 0).x * long, NOTHING);
    r.rd /= long;
    return r;
}

@compute @workgroup_size(8, 8)
fn gas_image(@builtin(global_invocation_id) g: vec3<u32>) {
    let id = g.xy + V.corner;
    if (any(id >= textureDimensions(image))) { return; }
    let n = V.finer * V.finer;
    var sum = vec4(0.0);
    for (var k = 0u; k < n; k++) {
        let r = view_ray(id, k);
        let g = gas_ray(r.ro, r.rd, here_t, jitter(id * V.finer + vec2(k % V.finer, k / V.finer)));
        sum += vec4(g.c, g.seen);
    }
    sum /= f32(n);
    let back = textureLoad(picture, id, 0);
    textureStore(image, id, vec4(sum.xyz + back.xyz * sum.w, 1.0 - (1.0 - back.w) * sum.w));
}

@compute @workgroup_size(8, 8)
fn liquid_image(@builtin(global_invocation_id) g: vec3<u32>) {
    let id = g.xy + V.corner;
    if (any(id >= textureDimensions(image))) { return; }
    let n = V.finer * V.finer;
    var sum = vec4(0.0);
    for (var k = 0u; k < n; k++) {
        let r = view_ray(id, k);
        passed = 0.0;
        let c = liquid_ray(r.ro, r.rd);
        sum += vec4(c, 1.0 - passed * (1.0 - solid));
    }
    textureStore(image, id, sum / f32(n));
}
