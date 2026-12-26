// How light travels through gas and liquid. `studio.wgsl` puts Swirrel's own set around it, and
// `blender.wgsl` a scene from Blender. Each brings the view `V`, the kernels that draw, and:
//   scattered(x, rd)            light that smoke at x turns toward the eye
//   body_light(x)               light inside deep liquid
//   trace(ro, rd, first)        what a ray meets first, other than fluid
//   look(ro, rd, hit, first)    the colour there. `first` means straight from the eye
//   scene(ro, rd)               both together

@group(0) @binding(6) var field: texture_3d<f32>;
@group(0) @binding(7) var occ: texture_3d<f32>;
@group(0) @binding(8) var light_in: texture_3d<f32>;
@group(0) @binding(9) var glow_in: texture_3d<f32>;
@group(0) @binding(10) var out: texture_storage_3d<rgba16float, write>;
// How gas moves, on a coarser grid.
@group(0) @binding(18) var drift: texture_3d<f32>;
// Tiling noise in two sizes, for detail.
@group(0) @binding(19) var grain_tex: texture_3d<f32>;

const PI: f32 = 3.14159265;
const EMPTY: f32 = 1e-3;
const TILE: f32 = 8.0;

fn extent() -> vec3<f32> { return vec3<f32>(S.dims) * S.h; }
fn unit(x: vec3<f32>) -> vec3<f32> { return (x - S.origin) / extent(); }
fn sample_field(x: vec3<f32>) -> vec4<f32> { return textureSampleLevel(field, clamped, unit(x), 0.0); }

// Density, temperature and flame as shown. Contrast makes what is thick thicker and what is thin thinner,
// around values typical for smoke and fire.
fn vivid(s: vec4<f32>) -> vec4<f32> {
    if (V.contrast <= 0.0) { return s; }
    // Thin smoke may be all there is, so it keeps some.
    let smoke = s.x * pow((max(s.x, 0.0) / PLAIN_SMOKE + 0.4) / 1.4, V.contrast);
    return vec4(smoke, s.y, s.z, s.w * pow(max(s.w, 0.0) / PLAIN_FLAME, V.contrast));
}
const DETAIL: f32 = 1.6;
const PLAIN_SMOKE: f32 = 0.5;
const PLAIN_FLAME: f32 = 0.55;
fn sample_gas(x: vec3<f32>) -> vec4<f32> { return vivid(sample_field(x)); }

// Noise finer than the grid that travels with the gas. It is carried from where it would have been a
// moment ago, and before it is pulled out of shape a fresh one has faded in. Two take turns, and
// different places swap at different times. Nothing is remembered, so any frame can be drawn on its own.
const CARRY: f32 = 0.5;
fn grain(x: vec3<f32>) -> f32 {
    let v = textureSampleLevel(drift, clamped, unit(x), 0.0).xyz;
    // Its largest bumps are three cells across, sixteen to a tile.
    let q = x / (48.0 * S.h);
    let turn = V.time / CARRY + 0.3 * (sin(q.x * 11.0 + q.z * 7.0) + sin(q.y * 9.0 - q.z * 5.0));
    let back = v * CARRY / (48.0 * S.h);
    let age = fract(vec2(turn, turn + 0.5)) - 0.5;
    let weight = 1.0 - 2.0 * abs(age);
    let fresh = vec3(0.37, 0.61, 0.83);
    let a = textureSampleLevel(grain_tex, wrap, q - back * age.x + fresh * floor(turn), 0.0).x;
    let b = textureSampleLevel(grain_tex, wrap, q - back * age.y + fresh * (floor(turn + 0.5) + 0.5), 0.0).x;
    return dot(vec2(a, b), weight) / length(weight);
}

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

// Extinction only, for shadows. `reach` is how far away the light is.
fn march_shadow(x0: vec3<f32>, dir: vec3<f32>, reach: f32, steps: i32) -> f32 {
    var span = domain_span(x0, dir);
    span.y = min(span.y, reach);
    if (span.y <= span.x) { return 1.0; }
    var step = max((span.y - span.x) / f32(steps) * 0.25, S.h);
    var t = span.x + 0.5 * step;
    var tau = 0.0;
    for (var i = 0; i < steps * 2; i++) {
        if (t > span.y || tau > 8.0) { break; }
        tau += sample_gas(x0 + dir * t).x * step;
        t += step;
        step *= 1.12;
    }
    return exp(-tau * V.density);
}

// Average flame per coarse block...
@compute @workgroup_size(4, 4, 4)
fn embers(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = textureDimensions(out);
    if (any(id >= n)) { return; }
    var sum = vec3(0.0);
    for (var k = 0; k < 64; k++) {
        let o = (vec3(f32(k % 4), f32((k / 4) % 4), f32(k / 16)) + 0.5) / 4.0;
        let s = vivid(textureSampleLevel(field, clamped, (vec3<f32>(id) + o) / vec3<f32>(n), 0.0));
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

fn jitter(id: vec2<u32>) -> f32 {
    let p = vec2<f32>(id) + 5.588 * f32(V.frame % 64u);
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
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

// What a stretch of gas adds to a ray, and how much of what lies behind still shows.
struct Through { c: vec3<f32>, seen: f32 }

fn gas_ray(ro: vec3<f32>, rd: vec3<f32>, stop: f32, start: f32) -> Through {
    let span = domain_span(ro, rd);
    let end = min(span.y, stop);
    var seen = 1.0;
    var c = vec3(0.0);
    if (end > span.x) {
        let step = S.h * select(0.9, 0.6, V.detail > 0.0);
        var t = span.x + start * step;
        for (var i = 0; i < 1024; i++) {
            if (t >= end || seen < 0.005) { break; }
            let x = ro + rd * t;
            let gap = skip_empty(x, rd);
            if (gap > 0.0) { t += gap; continue; }
            var s = sample_field(x);
            if (max(s.x, s.w) > EMPTY) {
                // Where a step adds next to nothing, detail would not show.
                if (V.detail > 0.0 && (s.x * V.density + s.w * V.flame) * step * seen > 5e-4) {
                    // The second part keeps the average as it was.
                    let d = V.detail * DETAIL;
                    let more = exp(d * grain(x) - 0.085 * d * d);
                    s = vec4(s.x * more, s.y, s.z, s.w * more);
                }
                s = vivid(s);
                let sigma = s.x * V.density;
                let scatter = V.color * (scattered(x, rd) + glow_at(x) / (4.0 * PI));
                let a = 1.0 - exp(-sigma * step);
                c += seen * (scatter * a + flame_color(s.y) * s.w * V.flame * step);
                seen *= 1.0 - a;
            }
            t += step;
        }
    }
    return Through(c, seen);
}

// The second lobe stands in for light that has bounced more than once.
fn toward_eye(mu: f32, lit: f32) -> f32 {
    return phase(mu, V.anisotropy) * lit + phase(mu, V.anisotropy * 0.4) * 0.6 * pow(lit, 0.35);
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

// The share of light that got all the way through, set by `liquid_ray`.
var<private> passed: f32 = 0.0;

fn liquid_ray(ro0: vec3<f32>, rd0: vec3<f32>) -> vec3<f32> {
    var ro = ro0;
    var rd = rd0;
    var c = vec3(0.0);
    // How much of what lies further on still reaches the eye.
    var seen = vec3(1.0);
    let f0 = pow((V.ior - 1.0) / (V.ior + 1.0), 2.0);
    for (var layer = 0; layer <= LAYERS; layer++) {
        let back = trace(ro, rd, layer == 0);
        let span = domain_span(ro, rd);
        let t0 = span.x + 0.001 * S.h;
        var t = 1e6;
        if (span.y > span.x && layer < LAYERS) { t = cross_surface(ro, rd, t0, min(span.y, back.t), true); }
        if (t >= back.t) {
            passed = dot(seen, vec3(1.0 / 3.0));
            c += seen * look(ro, rd, back, layer == 0);
            break;
        }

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
        let blocked = trace(x, dir, false);
        let leave = min(cross_surface(x, dir, 0.1 * S.h, inside.y, false), max(inside.y, 0.0));
        let depth = min(leave, blocked.t);
        let tint = exp(-depth / max(V.clarity, 0.01) * (1.05 - V.color) * 2.0);
        // Light scattered back from inside deep liquid.
        let body = V.color * body_light(x) * (1.0 - exp(-depth / max(V.clarity, 0.01) * 0.5));
        c += seen * (1.0 - fresnel) * body * 0.5;
        seen *= (1.0 - fresnel) * tint;
        if (max(seen.x, max(seen.y, seen.z)) < 0.01) { break; }
        if (leave >= blocked.t) { c += seen * look(x, dir, blocked, false); break; }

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
    return c;
}
