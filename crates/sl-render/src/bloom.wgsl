// Bloom: threshold + downsample chain (13-tap, Jimenez 2014) and tent upsample, additively
// accumulated back up to the half-resolution top mip.

struct Params {
    // x threshold, y soft knee, zw unused.
    v: vec4<f32>,
};

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> p: Params;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var o: VsOut;
    o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.uv = vec2<f32>(x, y);
    return o;
}

fn s(uv: vec2<f32>, t: vec2<f32>, ox: f32, oy: f32) -> vec3<f32> {
    return textureSampleLevel(src, samp, uv + vec2<f32>(ox, oy) * t, 0.0).rgb;
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Karis average weight: tames single bright texels (fireflies) in the first downsample.
fn karis(c: vec3<f32>) -> f32 {
    return 1.0 / (1.0 + luma(c));
}

fn threshold(c: vec3<f32>) -> vec3<f32> {
    let l = max(c.r, max(c.g, c.b));
    let knee = p.v.y;
    var soft = clamp(l - p.v.x + knee, 0.0, 2.0 * knee);
    soft = soft * soft / (4.0 * knee + 1e-4);
    let w = max(soft, l - p.v.x) / max(l, 1e-4);
    return c * w;
}

fn down13(uv: vec2<f32>, prefilter: bool) -> vec3<f32> {
    let t = 1.0 / vec2<f32>(textureDimensions(src, 0));
    let a = s(uv, t, -2.0, -2.0);
    let b = s(uv, t, 0.0, -2.0);
    let c = s(uv, t, 2.0, -2.0);
    let d = s(uv, t, -2.0, 0.0);
    let e = s(uv, t, 0.0, 0.0);
    let f = s(uv, t, 2.0, 0.0);
    let g = s(uv, t, -2.0, 2.0);
    let h = s(uv, t, 0.0, 2.0);
    let i = s(uv, t, 2.0, 2.0);
    let j = s(uv, t, -1.0, -1.0);
    let k = s(uv, t, 1.0, -1.0);
    let l = s(uv, t, -1.0, 1.0);
    let m = s(uv, t, 1.0, 1.0);
    if !prefilter {
        return e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
    }
    // Five 2x2 groups, each Karis-weighted, then thresholded.
    let g0 = (j + k + l + m) * 0.25;
    let g1 = (a + b + d + e) * 0.25;
    let g2 = (b + c + e + f) * 0.25;
    let g3 = (d + e + g + h) * 0.25;
    let g4 = (e + f + h + i) * 0.25;
    let w0 = 0.5 * karis(g0);
    let w1 = 0.125 * karis(g1);
    let w2 = 0.125 * karis(g2);
    let w3 = 0.125 * karis(g3);
    let w4 = 0.125 * karis(g4);
    let sum = g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4;
    return threshold(sum / (w0 + w1 + w2 + w3 + w4));
}

@fragment
fn fs_prefilter(i: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(down13(i.uv, true), 1.0);
}

@fragment
fn fs_down(i: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(down13(i.uv, false), 1.0);
}

// 3x3 tent from the smaller mip, added onto the larger one by the blend state.
@fragment
fn fs_up(i: VsOut) -> @location(0) vec4<f32> {
    let t = 1.0 / vec2<f32>(textureDimensions(src, 0));
    let c = s(i.uv, t, 0.0, 0.0) * 4.0
        + (s(i.uv, t, -1.0, 0.0) + s(i.uv, t, 1.0, 0.0) + s(i.uv, t, 0.0, -1.0) + s(i.uv, t, 0.0, 1.0)) * 2.0
        + s(i.uv, t, -1.0, -1.0) + s(i.uv, t, 1.0, -1.0) + s(i.uv, t, -1.0, 1.0) + s(i.uv, t, 1.0, 1.0);
    return vec4<f32>(c / 16.0, 1.0);
}
