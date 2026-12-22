// Turns the current simulation into an image. Works in world units (metres, Z up).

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
}

@group(0) @binding(5) var<uniform> V: View;
@group(0) @binding(6) var field: texture_3d<f32>;
@group(0) @binding(7) var occ: texture_3d<f32>;
@group(0) @binding(8) var light_in: texture_3d<f32>;
@group(0) @binding(9) var glow_in: texture_3d<f32>;
@group(0) @binding(10) var out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(11) var image: texture_storage_2d<rgba8unorm, write>;

const PI: f32 = 3.14159265;
const EMPTY: f32 = 1e-3;
const TILE: f32 = 8.0;

fn extent() -> vec3<f32> { return vec3<f32>(S.dims) * S.h; }
fn unit(x: vec3<f32>) -> vec3<f32> { return (x - S.origin) / extent(); }
fn sample_field(x: vec3<f32>) -> vec4<f32> { return textureSampleLevel(field, clamped, unit(x), 0.0); }

// Entry and exit distances for the domain box.
fn domain_span(ro: vec3<f32>, rd: vec3<f32>) -> vec2<f32> {
    let inv = 1.0 / select(rd, vec3(1e-7), abs(rd) < vec3(1e-7));
    let a = (S.origin - ro) * inv;
    let b = (S.origin + extent() - ro) * inv;
    let lo = min(a, b); let hi = max(a, b);
    return vec2(max(max(lo.x, max(lo.y, lo.z)), 0.0), min(hi.x, min(hi.y, hi.z)));
}

// Glow of hot gas. Hue follows Wien's law; brightness is one at the flame's own temperature.
fn flame_color(t: f32) -> vec3<f32> {
    let k = clamp(t, 0.35, 2.5) * V.kelvin;
    let hue = exp(-vec3(23587.0, 26160.0, 30942.0) * (1.0 / k - 1.0 / 6500.0));
    return hue / max(hue.r, max(hue.g, hue.b)) * pow(clamp(t, 0.0, 2.5), 2.0);
}

// Extinction only, for shadows.
fn march_shadow(x0: vec3<f32>, dir: vec3<f32>, steps: i32) -> f32 {
    let span = domain_span(x0, dir);
    if (span.y <= span.x) { return 1.0; }
    var step = max((span.y - span.x) / f32(steps) * 0.25, S.h);
    var t = span.x + 0.5 * step;
    var tau = 0.0;
    for (var i = 0; i < steps * 2; i++) {
        if (t > span.y || tau > 8.0) { break; }
        tau += sample_field(x0 + dir * t).x * step;
        t += step;
        step *= 1.12;
    }
    return exp(-tau * V.density);
}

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
    let sun = march_shadow(x, normalize(V.sun_dir), 16) * collider_shadow(x, normalize(V.sun_dir));
    let sky = march_shadow(x, vec3(0.0, 0.0, 1.0), 6);
    textureStore(out, id, vec4(sun, sky, 0.0, 1.0));
}

// Average flame per coarse block...
@compute @workgroup_size(4, 4, 4)
fn embers(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = textureDimensions(out);
    if (any(id >= n)) { return; }
    var sum = vec3(0.0);
    for (var k = 0; k < 64; k++) {
        let o = (vec3(f32(k % 4), f32((k / 4) % 4), f32(k / 16)) + 0.5) / 4.0;
        let s = textureSampleLevel(field, clamped, (vec3<f32>(id) + o) / vec3<f32>(n), 0.0);
        sum += s.w * flame_color(s.y);
    }
    textureStore(out, id, vec4(sum / 64.0, 1.0));
}

// ...then every block lights every other, which is cheap at this size.
@compute @workgroup_size(4, 4, 4)
fn glow(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = textureDimensions(out);
    if (any(id >= n)) { return; }
    let block = extent() / vec3<f32>(n);
    let vol = block.x * block.y * block.z;
    let soft = dot(block, block) * 0.3;
    var sum = vec3(0.0);
    for (var z = 0u; z < n.z; z++) { for (var y = 0u; y < n.y; y++) { for (var x = 0u; x < n.x; x++) {
        let e = textureLoad(glow_in, vec3(x, y, z), 0).xyz;
        if (e.x <= 0.0) { continue; }
        let d = (vec3(f32(x), f32(y), f32(z)) - vec3<f32>(id)) * block;
        sum += e * vol / (dot(d, d) + soft);
    } } }
    textureStore(out, id, vec4(sum, 1.0));
}

fn glow_at(x: vec3<f32>) -> vec3<f32> {
    let c = clamp(x, S.origin, S.origin + extent());
    let d = x - c;
    let reach = dot(extent(), extent()) * 0.05;
    return textureSampleLevel(glow_in, clamped, unit(c), 0.0).xyz * V.flame * reach / (reach + dot(d, d));
}

fn environment(rd: vec3<f32>) -> vec3<f32> {
    let up = smoothstep(-0.1, 0.8, rd.z);
    let sun = pow(max(dot(rd, normalize(V.sun_dir)), 0.0), 600.0) * V.sun * 8.0;
    return mix(V.background * 1.5, vec3(0.55, 0.62, 0.7) * V.ambient, up) + sun;
}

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
    if (sun > 0.0) { if (smoke) { sun *= march_shadow(x, l, 40); } else { sun *= liquid_shadow(x, l); } }
    var c = albedo * (sun * V.sun / PI + V.ambient * (0.35 + 0.15 * n.z));
    if (smoke) { c += albedo * glow_at(x) / PI; }
    return c;
}

// What a ray meets first of the ground and colliders. Lighting it costs far more than finding it, so
// that is left to `look`, for the rays that turn out to need it.
struct Seen { t: f32, n: vec3<f32>, albedo: vec3<f32>, fade: f32 }

fn trace(ro: vec3<f32>, rd: vec3<f32>) -> Seen {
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
fn look(ro: vec3<f32>, rd: vec3<f32>, h: Seen, flat_sky: bool, smoke: bool) -> vec3<f32> {
    var c = select(environment(rd), V.background, flat_sky);
    if (h.fade > 0.002) { c = mix(c, shade(ro + rd * h.t, h.n, h.albedo, smoke), h.fade); }
    return c;
}

fn scene(ro: vec3<f32>, rd: vec3<f32>) -> vec3<f32> { return look(ro, rd, trace(ro, rd), false, false); }

fn fwidth_at(t: f32, slope: f32) -> f32 {
    return max(t * V.tan_half * 2.0 / f32(V.size.y) / max(abs(slope), 0.05), 0.004) * 1.2;
}

fn view_ray(id: vec2<u32>) -> vec3<f32> {
    let p = (vec2<f32>(id) + 0.5) / vec2<f32>(V.size) * 2.0 - 1.0;
    return normalize(V.forward + V.right * p.x * V.tan_half * V.aspect - V.up * p.y * V.tan_half);
}

fn jitter(id: vec2<u32>) -> f32 {
    let p = vec2<f32>(id) + 5.588 * f32(V.frame % 64u);
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

fn finish(c0: vec3<f32>) -> vec4<f32> {
    let c = c0 * V.exposure;
    let m = clamp(c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14), vec3(0.0), vec3(1.0));
    let s = select(1.055 * pow(m, vec3(1.0 / 2.4)) - 0.055, 12.92 * m, m <= vec3(0.0031308));
    return vec4(s, 1.0);
}

fn phase(c: f32, g: f32) -> f32 {
    return (1.0 - g * g) / (4.0 * PI * pow(1.0 + g * g - 2.0 * g * c, 1.5));
}

// Distance to leave the empty tile at `x`, or 0 when the tile has something in it.
fn skip_empty(x: vec3<f32>, rd: vec3<f32>) -> f32 {
    let c = (x - S.origin) / (S.h * TILE);
    let tile = clamp(vec3<i32>(floor(c)), vec3(0), vec3<i32>(S.dims / 8u) - 1);
    if (textureLoad(occ, tile, 0).w > EMPTY) { return 0.0; }
    let inv = 1.0 / select(rd, vec3(1e-7), abs(rd) < vec3(1e-7));
    let far = max((vec3<f32>(tile) - c) * inv, (vec3<f32>(tile) + 1.0 - c) * inv);
    return max(min(far.x, min(far.y, far.z)), 0.0) * S.h * TILE + 0.01 * S.h;
}

@compute @workgroup_size(8, 8)
fn gas_image(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= V.size)) { return; }
    let rd = view_ray(id.xy);
    let back = trace(V.eye, rd);
    let span = domain_span(V.eye, rd);
    let end = min(span.y, back.t);
    var seen = 1.0;
    var c = vec3(0.0);
    if (end > span.x) {
        let mu = dot(rd, normalize(V.sun_dir));
        // The second lobe stands in for light that has bounced more than once.
        let p1 = phase(mu, V.anisotropy);
        let p2 = phase(mu, V.anisotropy * 0.4) * 0.6;
        let step = S.h * 0.9;
        var t = span.x + jitter(id.xy) * step;
        for (var i = 0; i < 1024; i++) {
            if (t >= end || seen < 0.005) { break; }
            let x = V.eye + rd * t;
            let gap = skip_empty(x, rd);
            if (gap > 0.0) { t += gap; continue; }
            let s = sample_field(x);
            if (max(s.x, s.w) > EMPTY) {
                let sigma = s.x * V.density;
                let lit = textureSampleLevel(light_in, clamped, unit(x), 0.0);
                let scatter = V.color * (V.sun * (p1 * lit.x + p2 * pow(lit.x, 0.35))
                    + V.ambient * (0.25 + 0.75 * lit.y) * 0.5 + glow_at(x) / (4.0 * PI));
                let a = 1.0 - exp(-sigma * step);
                c += seen * (scatter * a + flame_color(s.y) * s.w * V.flame * step);
                seen *= 1.0 - a;
            }
            t += step;
        }
    }
    textureStore(image, id.xy, finish(c + seen * look(V.eye, rd, back, true, true)));
}

// --- Liquid: `field` holds velocity in xyz and fill in w; the surface is where fill = 0.5. ---

fn fill(x: vec3<f32>) -> f32 { return sample_field(x).w - 0.5; }

fn fill_normal(x: vec3<f32>) -> vec3<f32> {
    let e = vec2(S.h, 0.0);
    return -normalize(vec3(fill(x + e.xyy) - fill(x - e.xyy), fill(x + e.yxy) - fill(x - e.yxy),
        fill(x + e.yyx) - fill(x - e.yyx)) + vec3(0.0, 0.0, -1e-6));
}

// First place along the ray where fill crosses to the wanted side.
fn cross_surface(ro: vec3<f32>, rd: vec3<f32>, t0: f32, t1: f32, enter: bool) -> f32 {
    let side = select(-1.0, 1.0, enter);
    // Stride where the answer is far off, and tread finely near a surface so thin sheets are not missed.
    let long = S.h * 0.8;
    var step = long;
    var t = t0;
    for (var i = 0; i < 1024; i++) {
        if (t >= t1) { break; }
        let x = ro + rd * t;
        if (enter) {
            let gap = skip_empty(x, rd);
            if (gap > 0.0) { t += gap; continue; }
        }
        let f = fill(x) * side;
        if (f > 0.0) {
            var a = max(t - step, t0); var b = t;
            for (var k = 0; k < 6; k++) {
                let m = 0.5 * (a + b);
                if (fill(ro + rd * m) * side > 0.0) { b = m; } else { a = m; }
            }
            return b;
        }
        step = select(long * 0.5, long, f < -0.47);
        t += step;
    }
    return 1e6;
}

fn face_normal(x: vec3<f32>) -> vec3<f32> {
    let u = unit(x) * 2.0 - 1.0;
    let a = abs(u);
    if (a.x > a.y && a.x > a.z) { return vec3(sign(u.x), 0.0, 0.0); }
    if (a.y > a.z) { return vec3(0.0, sign(u.y), 0.0); }
    return vec3(0.0, 0.0, sign(u.z));
}

// Light passes through several sheets, one after another.
const LAYERS: i32 = 5;

@compute @workgroup_size(8, 8)
fn liquid_image(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= V.size)) { return; }
    var ro = V.eye;
    var rd = view_ray(id.xy);
    var c = vec3(0.0);
    // How much of what lies further on still reaches the eye.
    var seen = vec3(1.0);
    let f0 = pow((V.ior - 1.0) / (V.ior + 1.0), 2.0);
    for (var layer = 0; layer <= LAYERS; layer++) {
        let back = trace(ro, rd);
        let span = domain_span(ro, rd);
        let t0 = span.x + 0.001 * S.h;
        var t = 1e6;
        if (span.y > span.x && layer < LAYERS) { t = cross_surface(ro, rd, t0, min(span.y, back.t), true); }
        if (t >= back.t) { c += seen * look(ro, rd, back, layer == 0, false); break; }

        let x = ro + rd * t;
        var n = fill_normal(x);
        if (t <= t0 + 0.02 * S.h && span.x > 0.0) { n = face_normal(x); }
        if (dot(n, rd) > 0.0) { n = normalize(n - 1.01 * dot(n, rd) * rd); }
        let fresnel = clamp(f0 + (1.0 - f0) * pow(1.0 - max(dot(-rd, n), 0.0), 5.0), 0.0, 1.0);
        if (max(seen.x, max(seen.y, seen.z)) * fresnel > 0.01) {
            c += seen * fresnel * scene(x + n * S.h, reflect(rd, n));
        }

        let dir = refract(rd, n, 1.0 / V.ior);
        let inside = domain_span(x, dir);
        let blocked = trace(x, dir);
        let leave = min(cross_surface(x, dir, 0.1 * S.h, inside.y, false), max(inside.y, 0.0));
        let depth = min(leave, blocked.t);
        let tint = exp(-depth / max(V.clarity, 0.01) * (1.05 - V.color) * 2.0);
        // Light scattered back from inside deep liquid.
        let body = V.color * (V.sun / PI * 0.25 + V.ambient * 0.3) * (1.0 - exp(-depth / max(V.clarity, 0.01) * 0.5));
        c += seen * (1.0 - fresnel) * body * 0.5;
        seen *= (1.0 - fresnel) * tint;
        if (max(seen.x, max(seen.y, seen.z)) < 0.01) { break; }
        if (leave >= blocked.t) { c += seen * look(x, dir, blocked, false, false); break; }

        let y = x + dir * leave;
        // Liquid touches the ground with no air between, so nothing bends or bounces there.
        if (y.z < S.origin.z + 0.5 * S.h) { c += seen * scene(y, dir); break; }
        var m = -fill_normal(y);
        if (leave >= inside.y - S.h) { m = -face_normal(y); }
        if (dot(m, dir) > 0.0) { m = normalize(m - 1.01 * dot(m, dir) * dir); }
        // The two faces of a thin sheet are almost parallel, so light leaves the way it came. The faces
        // found here are rougher than that, and bending by them alone would look like frosted glass.
        let thin = 0.6 * (1.0 - smoothstep(S.h, 4.0 * S.h, depth));
        var through = refract(dir, m, V.ior);
        if (dot(through, through) == 0.0) {
            if (thin <= 0.0) { c += seen * scene(y, reflect(dir, m)); break; }
            through = rd;
        }
        through = normalize(mix(through, rd, thin));
        ro = y + through * 0.25 * S.h;
        rd = through;
    }
    textureStore(image, id.xy, finish(c));
}
