// Put in front of scene.wgsl, gi.wgsl and pt_common.wgsl.

const PI: f32 = 3.14159265;
const SKY_REPEATS: f32 = 4.0;
// Vertical angle (radians) the sky image spans, centred on the horizon. Wide enough that the
// image isn't stretched near the top of a 75 degree view.
const SKY_SPAN: f32 = 1.85;

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Largest channel of a colour.
fn max_rgb(c: vec3<f32>) -> f32 {
    return max(c.r, max(c.g, c.b));
}

// Where the sky image shows direction `d`: cylindrical, v outside 0..1 beyond the image.
fn sky_image_uv(d: vec3<f32>) -> vec2<f32> {
    return vec2<f32>(atan2(d.x, -d.z) / (2.0 * PI) * SKY_REPEATS, 0.5 - asin(clamp(d.y, -1.0, 1.0)) / SKY_SPAN);
}

// Untextured sky of colour `c` along `d`.
fn sky_gradient(c: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    return mix(c, c * 0.35 + vec3<f32>(0.01, 0.015, 0.04), pow(max(d.y, 0.0), 0.6)) * select(0.7, 1.0, d.y >= 0.0);
}

// A unit vector perpendicular to `n`.
fn tangent_of(n: vec3<f32>) -> vec3<f32> {
    return normalize(select(cross(n, vec3<f32>(0.0, 1.0, 0.0)), cross(n, vec3<f32>(1.0, 0.0, 0.0)), abs(n.y) > 0.9));
}

fn hash(x: u32) -> u32 {
    var v = x * 747796405u + 2891336453u;
    v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (v >> 22u) ^ v;
}

// Four half floats in two words.
fn unpack4(v: vec2<u32>) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y));
}

fn pack4(c: vec4<f32>) -> vec2<u32> {
    let x = clamp(c, vec4<f32>(-65000.0), vec4<f32>(65000.0));
    return vec2<u32>(pack2x16float(x.xy), pack2x16float(x.zw));
}

