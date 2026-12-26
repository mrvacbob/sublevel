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
    return GiLit(vec3<f32>(0.0), vec3<f32>(0.0), KEY_DIR, 0.0, false, 1.0);
}

const GI_BAND_SOFT: f32 = 0.22;
