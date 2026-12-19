// Cell geometry into the HDR target.
//
// Albedo (texture or flat material colour) and the light term stay separate until the end:
//   light = max(band(authored * shade * distance_dim, headlight), ambient) * light colour * warm key
//   colour = recede(albedo * light) + emissive, then haze.
// Emissive and sky bypass banding; emissive goes above 1.0 for bloom / HDR.

struct Globals {
    view_proj: mat4x4<f32>,
    // xyz camera position (world units), w time in seconds.
    cam_pos: vec4<f32>,
    // rgb haze colour (linear), a haze density per world unit.
    haze: vec4<f32>,
    // x bands (0 = off), y ambient floor, z headlight intensity, w headlight range (world units).
    look0: vec4<f32>,
    // x recede distance (world units), y recede on (0/1), z textures on (0/1), w light count.
    look1: vec4<f32>,
    // rgb warm key colour, a warm key strength.
    warm: vec4<f32>,
    // x bright bands on (0/1), y threshold, z steps, w top (multiple of full light).
    look2: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: Globals;
// rgb light colour, a animated intensity (evaluated on the CPU each frame).
const MAX_LIGHTS: u32 = 1024u;
@group(0) @binding(1) var<uniform> lights: array<vec4<f32>, 1024>;
@group(0) @binding(2) var tex: texture_2d_array<f32>;
@group(0) @binding(3) var samp: sampler;

// Convex screen-space clip region of the cell being drawn (its portal window), as half-planes
// in framebuffer pixels: a fragment is kept when dot(p.xy, frag.xy) + p.z >= 0 for every plane.
const MAX_CLIP_PLANES: u32 = 31u;
struct Clip {
    count: vec4<u32>,
    planes: array<vec4<f32>, 31>,
};

@group(1) @binding(0) var<uniform> clip: Clip;

const NO_LIGHT: u32 = 0xffffffffu;
const NO_LAYER: u32 = 0xffffu;
const MODE_SKY: u32 = 1u;
const MODE_ANIMATED: u32 = 2u;
const PI: f32 = 3.14159265;
const SKY_REPEATS: f32 = 4.0;
const SKY_SPAN: f32 = 1.25;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec3<f32>,
    @location(4) emissive: vec3<f32>,
    @location(5) light: u32,
    @location(6) info: u32,
    @location(7) cell: u32,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec3<f32>,
    @location(4) emissive: vec3<f32>,
    @location(5) @interpolate(flat) light: u32,
    @location(6) @interpolate(flat) info: u32,
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
    var o: VsOut;
    o.clip = g.view_proj * vec4<f32>(v.pos, 1.0);
    o.world = v.pos;
    o.normal = v.normal;
    o.uv = v.uv;
    o.color = v.color;
    o.emissive = v.emissive;
    o.light = v.light;
    o.info = v.info;
    return o;
}

// Quantize a light intensity into `n` bands, evenly spaced in sqrt (roughly perceptual) space so
// the steps are most visible in the dark. Rounds to the nearest band; `w` is the width of the
// smoothed step in band units (about one pixel, from fwidth) so band edges don't alias.
// Only the dark range is stepped: above the top band level ((n-1)/n)^2 the light stays smooth,
// so well-lit rooms don't show one big jump. Mirrored on the CPU by `sl_render::band`.
fn band(x: f32, n: f32, w: f32) -> f32 {
    if n < 1.0 {
        return x;
    }
    let top = (n - 1.0) / n;
    let cap = top * top;
    let k = sqrt(clamp(x, 0.0, cap)) * n + 0.5;
    let i = floor(k);
    let e = clamp(w, 1e-3, 0.5);
    let q = (i + smoothstep(1.0 - e, 1.0, k - i)) / n;
    return q * q + max(x - cap, 0.0);
}

// Bright bands: light above `t` steps up in `n` hard (antialiased) steps to `top` times full
// light, into HDR headroom. Below `t` the input passes through.
fn bright_band(x: f32, t: f32, n: f32, top: f32, w: f32) -> f32 {
    if x <= t || n < 1.0 {
        return x;
    }
    let s = (x - t) / max(1.0 - t, 1e-3) * n;
    let i = floor(s);
    let e = clamp(w, 1e-3, 0.5);
    let q = min(i + smoothstep(1.0 - e, 1.0, s - i), n);
    // Steps are evenly spaced in log space, so each reads as the same jump in brightness.
    return t * pow(top / t, q / n);
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Crisp-but-antialiased texel filter ("sharp bilinear"): nearest-looking when magnified, with a
// one-pixel blend across texel edges; reduces to bilinear (and mips) when minified.
fn sharp_uv(uv: vec2<f32>, size: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec2<f32> {
    let t = uv * size - 0.5;
    let w = max(abs(dx * size) + abs(dy * size), vec2<f32>(1e-4));
    let base = floor(t);
    let a = clamp((t - base - 0.5) / w + 0.5, vec2<f32>(0.0), vec2<f32>(1.0));
    return (base + 0.5 + a) / size;
}

@fragment
fn fs_main(i: VsOut) -> @location(0) vec4<f32> {
    let time = g.cam_pos.w;
    let mode = (i.info >> 16u) & 3u;
    let is_sky = mode == MODE_SKY;
    let to_frag = i.world - g.cam_pos.xyz;
    let dist = max(length(to_frag), 1e-4);
    let dir = to_frag / dist;
    let n = normalize(i.normal);

    // Texture coordinates. Everything needing derivatives is computed here, before any
    // non-uniform control flow.
    let scroll = select(vec2<f32>(0.0), vec2<f32>(time * 0.125, 0.0), mode == MODE_ANIMATED);
    let uv = i.uv + scroll;
    // Sky: cylindrical projection by view direction, independent of the surface's position.
    let az = atan2(dir.x, -dir.z) / (2.0 * PI) * SKY_REPEATS;
    let az2 = fract(az + 0.5) - 0.5; // same angle, seam elsewhere: pick whichever is smooth here
    // Vertically the texture spans SKY_SPAN radians centred on the horizon; beyond that the
    // edge rows extend (as in the classic renderers).
    let sky_v = 0.5 - asin(clamp(dir.y, -1.0, 1.0)) / SKY_SPAN;
    let sky_uv = vec2<f32>(az, clamp(sky_v, 0.002, 0.998));
    let daz = vec2<f32>(dpdx(az), dpdy(az));
    let daz2 = vec2<f32>(dpdx(az2), dpdy(az2));
    let dsv = vec2<f32>(dpdx(sky_v), dpdy(sky_v));
    let use2 = abs(daz2.x) + abs(daz2.y) < abs(daz.x) + abs(daz.y);
    let dazs = select(daz, daz2, use2);
    let duv_dx = select(dpdx(uv), vec2<f32>(dazs.x, dsv.x), is_sky);
    let duv_dy = select(dpdy(uv), vec2<f32>(dazs.y, dsv.y), is_sky);
    let suv = select(uv, sky_uv, is_sky);

    // Light term (scalar intensity), before banding.
    let lv = select(vec4<f32>(1.0), lights[min(i.light, MAX_LIGHTS - 1u)], i.light < min(MAX_LIGHTS, u32(g.look1.w)));
    let facing = max(dot(n, -dir), 0.0);
    let orient = 0.05 * n.x + 0.025 * n.z + 0.04 * n.y;
    let shade = 0.8 + 0.2 * facing + orient;
    let recede = g.look1.y * smoothstep(0.0, g.look1.x, dist);
    let authored = lv.w * shade * (1.0 - 0.5 * recede);
    let head_t = clamp(1.0 - dist / max(g.look0.w, 1e-3), 0.0, 1.0);
    // The headlight only fills dark surfaces, so its stepped falloff shows where it's dark.
    let head = g.look0.z * shade * pow(head_t, 1.6) * clamp(1.0 - 1.6 * lv.w, 0.0, 1.0);
    let intensity = max(authored, head);
    let bands = g.look0.x;
    let edge = fwidth(sqrt(max(intensity, 0.0)) * bands);

    // Albedo.
    let size = vec2<f32>(textureDimensions(tex, 0));
    let layer = i.info & NO_LAYER;
    let has_tex = layer != NO_LAYER && g.look1.z > 0.5;
    let texel = textureSampleGrad(tex, samp, sharp_uv(suv, size, duv_dx, duv_dy), i32(min(layer, textureNumLayers(tex) - 1u)), duv_dx, duv_dy);

    for (var k = 0u; k < min(clip.count.x, MAX_CLIP_PLANES); k++) {
        let p = clip.planes[k];
        if dot(p.xy, i.clip.xy) + p.z < 0.0 {
            discard;
        }
    }
    // Any texture with alpha is alpha-tested (cutout `_t` layers on portal middles, mostly).
    if has_tex && texel.a < 0.5 {
        discard;
    }
    let albedo = select(i.color, texel.rgb, has_tex);

    if is_sky {
        // Untextured sky: vertical gradient from the material colour at the horizon.
        let up = max(dir.y, 0.0);
        let grad = mix(i.color, i.color * 0.35 + vec3<f32>(0.01, 0.015, 0.04), pow(up, 0.6)) * select(0.7, 1.0, dir.y >= 0.0);
        return vec4<f32>(select(grad, texel.rgb, has_tex) + i.emissive, 1.0);
    }

    var lit = max(band(intensity, bands, edge), g.look0.y);
    if g.look2.x > 0.5 {
        let bright_edge = fwidth(intensity / max(1.0 - g.look2.y, 1e-3) * g.look2.z);
        lit = bright_band(lit, g.look2.y, g.look2.z, g.look2.w, bright_edge);
    }
    let key = smoothstep(0.4, 1.0, lit) * g.warm.a;
    let light_rgb = lv.rgb * lit * mix(vec3<f32>(1.0), g.warm.rgb, key);
    var c = albedo * light_rgb;
    // Architecture recedes: a little desaturated everywhere, more with distance.
    let desat = g.look1.y * (0.15 + 0.6 * recede);
    c = mix(c, vec3<f32>(luma(c)), desat);
    let fog = 1.0 - exp(-g.haze.a * dist);
    c = mix(c, g.haze.rgb, fog);
    // Emitters: unbanded, not receded, only half fogged.
    let emit = i.emissive * select(vec3<f32>(1.0), texel.rgb, has_tex);
    c += emit * (1.0 - 0.5 * fog);
    return vec4<f32>(c, 1.0);
}
