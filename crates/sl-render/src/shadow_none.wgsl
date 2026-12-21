
// ---- Shadow rays: none (no ray queries on this adapter; appended to scene.wgsl) ---------------
fn shadow_ray(o: vec3<f32>, d: vec3<f32>, tmax: f32, mask: u32) -> f32 {
    return 1.0;
}

// No ray-traced lighting either: the GI entry points exist but are never used.
struct GiLit {
    direct: vec3<f32>,
    indirect: vec3<f32>,
    key: vec3<f32>,
    key_i: f32,
    band_sum: bool,
};

fn gi_light(cell: u32, x: vec3<f32>, ng: vec3<f32>, nm: vec3<f32>, lm: vec2<f32>, dx: vec3<f32>, dy: vec3<f32>, shadows: bool) -> GiLit {
    var o: GiLit;
    o.direct = vec3<f32>(0.0);
    o.indirect = vec3<f32>(0.0);
    o.key = KEY_DIR;
    o.key_i = 0.0;
    o.band_sum = false;
    return o;
}

const GI_BAND_SOFT: f32 = 0.22;
