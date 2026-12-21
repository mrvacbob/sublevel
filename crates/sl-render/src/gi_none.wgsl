// No ray-traced lighting (no ray queries, or the lightmap did not fit): the GI entry points
// exist but are never used.
struct GiLit {
    direct: vec3<f32>,
    indirect: vec3<f32>,
    key: vec3<f32>,
    key_i: f32,
    band_sum: bool,
    floor_k: f32,
};

fn gi_light(cell: u32, x: vec3<f32>, ng: vec3<f32>, nm: vec3<f32>, lm: vec2<f32>, dx: vec3<f32>, dy: vec3<f32>, shadows: bool) -> GiLit {
    var o: GiLit;
    o.direct = vec3<f32>(0.0);
    o.indirect = vec3<f32>(0.0);
    o.key = KEY_DIR;
    o.key_i = 0.0;
    o.band_sum = false;
    o.floor_k = 1.0;
    return o;
}

const GI_BAND_SOFT: f32 = 0.22;
// Least light, as a share of the authored light at the same spot.
const GI_FLOOR: f32 = 0.85;
