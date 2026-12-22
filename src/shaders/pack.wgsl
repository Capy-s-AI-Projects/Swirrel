// Shrinks a finished frame for safekeeping, and brings it back. Only what the renderer reads is kept:
// a byte of fill for each cell of liquid, and density, temperature and flame in four bytes for gas.

@group(0) @binding(0) var from_tex: texture_3d<f32>;
@group(0) @binding(1) var<storage, read_write> packed: array<u32>;
@group(0) @binding(2) var to_tex: texture_storage_3d<rgba16float, write>;

// The renderer treats everything hotter than this alike.
const HOTTEST: f32 = 2.55;

@compute @workgroup_size(4, 4, 4)
fn pack_gas(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = textureDimensions(from_tex);
    if (any(id >= n)) { return; }
    let s = textureLoad(from_tex, id, 0);
    let bytes = pack4x8unorm(vec4(0.0, 0.0, s.y / HOTTEST, s.w));
    packed[id.x + n.x * (id.y + n.y * id.z)] = (pack2x16float(vec2(s.x, 0.0)) & 0xffffu) | bytes;
}

@compute @workgroup_size(4, 4, 4)
fn unpack_gas(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = textureDimensions(to_tex);
    if (any(id >= n)) { return; }
    let p = packed[id.x + n.x * (id.y + n.y * id.z)];
    let b = unpack4x8unorm(p);
    textureStore(to_tex, id, vec4(unpack2x16float(p & 0xffffu).x, b.z * HOTTEST, 0.0, b.w));
}

// Four cells along x share a word.
@compute @workgroup_size(4, 4, 4)
fn pack_liquid(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = textureDimensions(from_tex);
    if (id.x * 4u >= n.x || any(id.yz >= n.yz)) { return; }
    var v = vec4(0.0);
    for (var i = 0u; i < 4u; i++) { v[i] = textureLoad(from_tex, vec3(id.x * 4u + i, id.yz), 0).w; }
    packed[id.x + n.x / 4u * (id.y + n.y * id.z)] = pack4x8unorm(v);
}

@compute @workgroup_size(4, 4, 4)
fn unpack_liquid(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = textureDimensions(to_tex);
    if (id.x * 4u >= n.x || any(id.yz >= n.yz)) { return; }
    let v = unpack4x8unorm(packed[id.x + n.x / 4u * (id.y + n.y * id.z)]);
    for (var i = 0u; i < 4u; i++) { textureStore(to_tex, vec3(id.x * 4u + i, id.yz), vec4(0.0, 0.0, 0.0, v[i])); }
}
