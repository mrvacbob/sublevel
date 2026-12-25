// HDR (Rgba16Float) + bloom -> output, via a fullscreen triangle.
//
// SDR outputs get an ACES fit (and manual sRGB encoding for non-sRGB formats). Extended-range
// outputs (Rgba16Float swapchain in extended linear sRGB) get the same curve up to SDR white plus
// a shoulder that uses the display's EDR headroom, so architecture looks the same in both and
// only emitters / bloom go brighter than SDR white.

struct Params {
    exposure: f32,
    // 1.0 if the output format is not sRGB and we must encode manually.
    encode_srgb: f32,
    // 0 off, 1 smooth, 2 banded.
    bloom_mode: f32,
    bloom_strength: f32,
    // Display headroom as a multiple of SDR white; 1.0 for SDR outputs.
    headroom: f32,
    // Traced lights: highlights roll off early and keep their hue.
    roll_off: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var hdr: texture_2d<f32>;
@group(0) @binding(1) var<uniform> p: Params;
@group(0) @binding(2) var bloom: texture_2d<f32>;
@group(0) @binding(3) var samp: sampler;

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

// Narkowicz ACES fit.
fn aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Squeeze highlights above `KNEE` into the range the curve below still tells apart, all channels
// together so lamps and lit walls keep colour and shading. Only most of the way: what is left lets
// the curve turn the hottest reds and oranges toward yellow, as a warm lamp's glow should.
const KNEE: f32 = 0.45;
fn roll_off(x: vec3<f32>) -> vec3<f32> {
    let m = max(x.r, max(x.g, x.b));
    if m <= KNEE {
        return x;
    }
    let y = KNEE + 0.95 * (1.0 - 1.0 / (1.0 + (m - KNEE) / 1.1));
    return x * pow(y / m, 0.7);
}

// Bloom luminance snapped to three flat levels with ~1px smoothed edges: cel-style halos. The
// outer ring starts at about 0.21 so there is no wide, faint grey skirt.
fn bloom_bands(l: f32) -> f32 {
    let w = max(fwidth(l), 1e-4);
    let s1 = smoothstep(0.21 - w, 0.21 + w, l);
    let s2 = smoothstep(0.42 - w, 0.42 + w, l);
    let s3 = smoothstep(0.80 - w, 0.80 + w, l);
    return 0.16 * s1 + 0.18 * s2 + 0.36 * s3;
}

@fragment
fn fs_main(i: VsOut) -> @location(0) vec4<f32> {
    var c = textureLoad(hdr, vec2<i32>(i.pos.xy), 0).rgb;
    let b0 = textureSampleLevel(bloom, samp, i.uv, 0.0).rgb * p.bloom_strength;
    // A little more saturated than the source, so halos keep the lamp's colour.
    let b = max(mix(vec3<f32>(luma(b0)), b0, 1.25), vec3<f32>(0.0));
    let bl = luma(b);
    let banded = b * (bloom_bands(bl) / max(bl, 1e-4));
    if p.bloom_mode > 1.5 {
        c += banded;
    } else if p.bloom_mode > 0.5 {
        c += b;
    }
    let x = max(c * p.exposure, vec3<f32>(0.0));
    var o = aces(select(x, roll_off(x), p.roll_off > 0.5));
    if p.headroom > 1.0 {
        o += (p.headroom - 1.0) * (1.0 - exp(-max(x - 1.0, vec3<f32>(0.0)) / p.headroom));
    }
    if p.encode_srgb > 0.5 {
        o = linear_to_srgb(o);
    }
    return vec4<f32>(o, 1.0);
}
