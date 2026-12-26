// Swirrel's own set: a sun, a soft sky, a ground and the colliders. Works in metres, Z up.

struct View {
    eye: vec3<f32>, tan_half: f32,
    right: vec3<f32>, aspect: f32,
    up: vec3<f32>, exposure: f32,
    forward: vec3<f32>, ground: f32,
    sun_dir: vec3<f32>, sun: f32,
    background: vec3<f32>, ambient: f32,
    color: vec3<f32>, density: f32,
    anisotropy: f32, flame: f32, kelvin: f32, clarity: f32,
    size: vec2<u32>, frame: u32, ior: f32,
    contrast: f32, detail: f32, time: f32, pad: f32,
}

@group(0) @binding(5) var<uniform> V: View;
@group(0) @binding(11) var image: texture_storage_2d<rgba8unorm, write>;

fn collider_shadow(x: vec3<f32>, dir: vec3<f32>) -> f32 {
    if (S.collider_count == 0u) { return 1.0; }
    var t = S.h * 2.0;
    var lit = 1.0;
    for (var i = 0; i < 24; i++) {
        let d = colliders_at(x + dir * t).d;
        lit = min(lit, 0.5 + 12.0 * d / t);
        if (lit <= 0.0) { return 0.0; }
        t += max(d, S.h);
        if (t > 30.0) { break; }
    }
    return smoothstep(0.0, 1.0, lit);
}

// Half-resolution lighting: sunlight and skylight reaching each point.
@compute @workgroup_size(4, 4, 4)
fn light(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = textureDimensions(out);
    if (any(id >= n)) { return; }
    let u = (vec3<f32>(id) + 0.5) / vec3<f32>(n);
    let x = S.origin + u * extent();
    if (textureSampleLevel(occ, clamped, u, 0.0).w <= EMPTY) { textureStore(out, id, vec4(1.0)); return; }
    let sun = march_shadow(x, normalize(V.sun_dir), 1e6, 16) * collider_shadow(x, normalize(V.sun_dir));
    let sky = march_shadow(x, vec3(0.0, 0.0, 1.0), 1e6, 6);
    textureStore(out, id, vec4(sun, sky, 0.0, 1.0));
}

fn environment(rd: vec3<f32>) -> vec3<f32> {
    let up = smoothstep(-0.1, 0.8, rd.z);
    let sun = pow(max(dot(rd, normalize(V.sun_dir)), 0.0), 600.0) * V.sun * 8.0;
    return mix(V.background * 1.5, vec3(0.55, 0.62, 0.7) * V.ambient, up) + sun;
}

fn scattered(x: vec3<f32>, rd: vec3<f32>) -> vec3<f32> {
    let lit = textureSampleLevel(light_in, clamped, unit(x), 0.0);
    return vec3(V.sun * toward_eye(dot(rd, normalize(V.sun_dir)), lit.x) + V.ambient * (0.25 + 0.75 * lit.y) * 0.5);
}

fn body_light(x: vec3<f32>) -> vec3<f32> { return vec3(V.sun / PI * 0.25 + V.ambient * 0.3); }

// Liquid lets most light through, so its shadow is soft and never black.
fn liquid_shadow(x0: vec3<f32>, dir: vec3<f32>) -> f32 {
    let span = domain_span(x0, dir);
    if (span.y <= span.x) { return 1.0; }
    let step = (span.y - span.x) / 32.0;
    var depth = 0.0;
    for (var i = 0; i < 32; i++) {
        depth += step * smoothstep(0.3, 0.7, sample_field(x0 + dir * (span.x + (f32(i) + 0.5) * step)).w);
    }
    return 0.3 + 0.7 * exp(-depth / (6.0 * S.h));
}

fn shade(x: vec3<f32>, n: vec3<f32>, albedo: vec3<f32>, smoke: bool) -> vec3<f32> {
    let l = normalize(V.sun_dir);
    var sun = max(dot(n, l), 0.0);
    if (sun > 0.0) { sun *= collider_shadow(x + n * S.h * 0.5, l); }
    if (sun > 0.0) { if (smoke) { sun *= march_shadow(x, l, 1e6, 40); } else { sun *= liquid_shadow(x, l); } }
    var c = albedo * (sun * V.sun / PI + V.ambient * (0.35 + 0.15 * n.z));
    if (smoke) { c += albedo * glow_at(x) / PI; }
    return c;
}

// What a ray meets first of the ground and colliders. Lighting it costs far more than finding it, so
// that is left to `look`, for the rays that turn out to need it.
struct Seen { t: f32, n: vec3<f32>, albedo: vec3<f32>, fade: f32 }

fn trace(ro: vec3<f32>, rd: vec3<f32>, first: bool) -> Seen {
    var r = Seen(1e6, vec3(0.0, 0.0, 1.0), vec3(0.0), 0.0);
    // Just below the domain, so liquid resting on the bottom never fights with it.
    let floor = S.origin.z - 0.25 * S.h;
    if (V.ground > 0.5 && rd.z < -1e-4 && ro.z > floor) {
        r.t = (floor - ro.z) / rd.z;
        let x = ro + rd * r.t;
        let size = max(extent().x, extent().y);
        let away = length(x.xy - S.origin.xy - extent().xy * 0.5) / size;
        r.fade = exp(-away * away * 0.25);
        // Faint metre lines give a sense of scale.
        let w = fwidth_at(r.t, rd.z);
        let g = abs(fract(x.xy + 0.5) - 0.5);
        let line = max(1.0 - g.x / w, 1.0 - g.y / w);
        r.albedo = V.background * 1.5 + vec3(0.015) + 0.018 * clamp(line, 0.0, 1.0);
    }
    if (S.collider_count > 0u) {
        var t = 0.0;
        for (var i = 0; i < 96; i++) {
            let d = colliders_at(ro + rd * t).d;
            if (d < 0.0005 * (1.0 + t)) {
                let x = ro + rd * t;
                let e = vec2(0.002, 0.0);
                let n = normalize(vec3(
                    colliders_at(x + e.xyy).d - colliders_at(x - e.xyy).d,
                    colliders_at(x + e.yxy).d - colliders_at(x - e.yxy).d,
                    colliders_at(x + e.yyx).d - colliders_at(x - e.yyx).d));
                r = Seen(t, n, vec3(0.22), 1.0);
                break;
            }
            t += d * 0.9;
            if (t > r.t) { break; }
        }
    }
    return r;
}

// The colour of a hit. `flat_sky` keeps the backdrop plain behind the subject.
fn look_past(ro: vec3<f32>, rd: vec3<f32>, h: Seen, flat_sky: bool, smoke: bool) -> vec3<f32> {
    var c = select(environment(rd), V.background, flat_sky);
    if (h.fade > 0.002) { c = mix(c, shade(ro + rd * h.t, h.n, h.albedo, smoke), h.fade); }
    return c;
}

fn look(ro: vec3<f32>, rd: vec3<f32>, h: Seen, first: bool) -> vec3<f32> { return look_past(ro, rd, h, first, false); }

fn scene(ro: vec3<f32>, rd: vec3<f32>) -> vec3<f32> { return look(ro, rd, trace(ro, rd, false), false); }

fn fwidth_at(t: f32, slope: f32) -> f32 {
    return max(t * V.tan_half * 2.0 / f32(V.size.y) / max(abs(slope), 0.05), 0.004) * 1.2;
}

fn view_ray(id: vec2<u32>) -> vec3<f32> {
    let p = (vec2<f32>(id) + 0.5) / vec2<f32>(V.size) * 2.0 - 1.0;
    return normalize(V.forward + V.right * p.x * V.tan_half * V.aspect - V.up * p.y * V.tan_half);
}

fn finish(c0: vec3<f32>) -> vec4<f32> {
    let c = c0 * V.exposure;
    let m = clamp(c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14), vec3(0.0), vec3(1.0));
    let s = select(1.055 * pow(m, vec3(1.0 / 2.4)) - 0.055, 12.92 * m, m <= vec3(0.0031308));
    return vec4(s, 1.0);
}

@compute @workgroup_size(8, 8)
fn gas_image(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= V.size)) { return; }
    let rd = view_ray(id.xy);
    let back = trace(V.eye, rd, true);
    let g = gas_ray(V.eye, rd, back.t, jitter(id.xy));
    textureStore(image, id.xy, finish(g.c + g.seen * look_past(V.eye, rd, back, true, true)));
}

@compute @workgroup_size(8, 8)
fn liquid_image(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= V.size)) { return; }
    textureStore(image, id.xy, finish(liquid_ray(V.eye, view_ray(id.xy))));
}
