// Cell geometry into the HDR target.
//
// Albedo (texture or flat material colour) and the light term stay separate until the end:
//   lit    = max(band(max(authored * key_shade, headlight)), ambient)   (world-space only, so a
//            flat surface gets one band; only the camera fill light can make rings, by design)
//   colour = shadow_style(albedo, lit) * lit * light colour * warm/cool key
//   colour = desaturate + dim with distance (after banding, smooth), then haze, + emissive + glow.
// Emissive, glow masks and sky bypass banding; emissive goes above 1.0 for bloom / HDR.
//
// Materials (look5.x): a normal map perturbs the normal used for the world-space key shade, so
// bevels and seams step through the same bands (a flat, unbumped wall still gets exactly one
// band). A roughness / metalness highlight from the warm key and the camera fill is added after
// banding, unbanded and smooth, so it can never draw band arcs on flat walls; only where the
// normal map bends the surface is it sharpened into a hard cel glint. Highlights may exceed 1.0.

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
    // x headlight falloff exponent, y shadow style on, z glow on, w glow gain.
    look3: vec4<f32>,
    // x desaturation amount at the recede distance, y desaturation start, z dim floor.
    look4: vec4<f32>,
    // rgb bright-band tint, a backdrop sky layer (negative: none, draw the clear colour).
    bright_tint: vec4<f32>,
    inv_view_proj: mat4x4<f32>,
    // x materials on (0/1), y debug output (0 shaded, 1 albedo, 2 emissive, 3 normal,
    // 4 depth, 5 cell id).
    look5: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: Globals;
// rgb light colour, a animated intensity (evaluated on the CPU each frame).
const MAX_LIGHTS: u32 = 1024u;
@group(0) @binding(1) var<uniform> lights: array<vec4<f32>, 1024>;
@group(0) @binding(2) var tex: texture_2d_array<f32>;
@group(0) @binding(3) var samp: sampler;
@group(0) @binding(4) var glow_tex: texture_2d_array<f32>;
@group(0) @binding(5) var normal_tex: texture_2d_array<f32>;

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
// Vertical angle (radians) the sky image spans, centred on the horizon. Wide enough that the
// image isn't stretched near the top of a 75 degree view.
const SKY_SPAN: f32 = 1.85;
// Fixed world-space key direction for per-surface shade (half-Lambert).
const KEY_DIR: vec3<f32> = vec3<f32>(0.4468, 0.7745, 0.4170);
// Shadow-band tint, normalised to unit luma, and how far shadow bands go toward it.
const COOL: vec3<f32> = vec3<f32>(0.832, 0.999, 1.511);
const COOL_MIX: f32 = 0.55;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec3<f32>,
    @location(4) emissive: vec3<f32>,
    @location(5) light: u32,
    @location(6) info: u32,
    @location(7) cell: u32,
    @location(8) tangent: vec4<f32>,
    @location(9) pbr: u32,
    @location(10) material: u32,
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
    @location(7) tangent: vec4<f32>,
    @location(8) @interpolate(flat) pbr: u32,
    @location(9) @interpolate(flat) cell: u32,
};

// Sky lookup for a view direction: cylindrical, `SKY_SPAN` radians tall. Returns uv and the
// derivative-friendly second azimuth (seam moved) for gradient selection.
fn sky_coords(dir: vec3<f32>) -> vec3<f32> {
    let az = atan2(dir.x, -dir.z) / (2.0 * PI) * SKY_REPEATS;
    let sky_v = 0.5 - asin(clamp(dir.y, -1.0, 1.0)) / SKY_SPAN;
    return vec3<f32>(az, sky_v, fract(az + 0.5) - 0.5);
}

// Beyond the image's top / bottom rows the clamped edge row would smear into streaks toward the
// zenith / nadir: fade to that row's average colour instead.
fn sky_tone(c: vec3<f32>, dir: vec3<f32>, li: i32) -> vec3<f32> {
    if abs(dir.y) <= 0.55 {
        return c;
    }
    let v = select(0.996, 0.004, dir.y > 0.0);
    var avg = vec3<f32>(0.0);
    for (var k = 0; k < 8; k++) {
        avg += textureSampleLevel(tex, samp, vec2<f32>((f32(k) + 0.5) / 8.0, v), li, 2.0).rgb;
    }
    return mix(c, avg / 8.0, smoothstep(0.55, 0.92, abs(dir.y)));
}

// Backdrop: a fullscreen triangle at the far plane, drawn after the cells with depth test
// LessEqual, so it only fills pixels no cell covered (e.g. a fly camera above a sky ceiling).
struct BackOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_backdrop(@builtin(vertex_index) vi: u32) -> BackOut {
    let x = f32((vi << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vi & 2u) * 2.0 - 1.0;
    var o: BackOut;
    o.clip = vec4<f32>(x, y, 1.0, 1.0);
    o.ndc = vec2<f32>(x, y);
    return o;
}

@fragment
fn fs_backdrop(i: BackOut) -> @location(0) vec4<f32> {
    let far = g.inv_view_proj * vec4<f32>(i.ndc, 1.0, 1.0);
    let dir = normalize(far.xyz / far.w - g.cam_pos.xyz);
    let sc = sky_coords(dir);
    let daz = vec2<f32>(dpdx(sc.x), dpdy(sc.x));
    let daz2 = vec2<f32>(dpdx(sc.z), dpdy(sc.z));
    let dsv = vec2<f32>(dpdx(sc.y), dpdy(sc.y));
    let dz = select(daz, daz2, abs(daz2.x) + abs(daz2.y) < abs(daz.x) + abs(daz.y));
    let li = i32(max(g.bright_tint.w, 0.0));
    let c = textureSampleGrad(tex, samp, vec2<f32>(sc.x, clamp(sc.y, 0.002, 0.998)), li, vec2<f32>(dz.x, dsv.x), vec2<f32>(dz.y, dsv.y)).rgb;
    return vec4<f32>(sky_tone(c, dir, li), 1.0);
}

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
    o.tangent = v.tangent;
    o.pbr = v.pbr;
    o.cell = v.cell;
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

// Flat, distinct colour for an id (capture sets).
fn id_color(id: u32) -> vec3<f32> {
    var h = id * 0x9E3779B1u + 0x7F4A7C15u;
    h = (h ^ (h >> 15u)) * 0x2C1B3C6Du;
    h = h ^ (h >> 12u);
    let c = vec3<f32>(f32(h & 255u), f32((h >> 8u) & 255u), f32((h >> 16u) & 255u)) / 255.0;
    return 0.15 + 0.85 * c;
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
    let sc = sky_coords(dir);
    let az = sc.x;
    let az2 = sc.z; // same angle, seam elsewhere: pick whichever is smooth here
    // Vertically the texture spans SKY_SPAN radians centred on the horizon; beyond that the
    // edge rows extend (as in the classic renderers).
    let sky_v = sc.y;
    let sky_uv = vec2<f32>(az, clamp(sky_v, 0.002, 0.998));
    let daz = vec2<f32>(dpdx(az), dpdy(az));
    let daz2 = vec2<f32>(dpdx(az2), dpdy(az2));
    let dsv = vec2<f32>(dpdx(sky_v), dpdy(sky_v));
    let use2 = abs(daz2.x) + abs(daz2.y) < abs(daz.x) + abs(daz.y);
    let dazs = select(daz, daz2, use2);
    let duv_dx = select(dpdx(uv), vec2<f32>(dazs.x, dsv.x), is_sky);
    let duv_dy = select(dpdy(uv), vec2<f32>(dazs.y, dsv.y), is_sky);
    let suv = select(uv, sky_uv, is_sky);

    // Normal map (sampled here, in uniform control flow). A zero texel means "no map".
    let layer0 = i.info & NO_LAYER;
    let size0 = vec2<f32>(textureDimensions(tex, 0));
    let fuv0 = sharp_uv(suv, size0, duv_dx, duv_dy);
    let ni = i32(min(layer0, textureNumLayers(normal_tex) - 1u));
    let nraw = textureSampleGrad(normal_tex, samp, fuv0, ni, duv_dx, duv_dy).rg;
    let mat_on = g.look5.x > 0.5 && layer0 != NO_LAYER && !is_sky;
    var nm = n;
    var bumped = 0.0;
    if mat_on && dot(nraw, nraw) > 1e-4 {
        let t = normalize(i.tangent.xyz - n * dot(i.tangent.xyz, n));
        let b = cross(n, t) * i.tangent.w; // +v, down the image
        let xy = nraw * 2.0 - 1.0;
        let z = sqrt(max(1.0 - dot(xy, xy), 0.0));
        nm = normalize(t * xy.x - b * xy.y + n * z);
        bumped = clamp((1.0 - z) * 6.0, 0.0, 1.0);
    }

    // Light term (scalar intensity), before banding. Only world-space quantities go in here
    // (authored light, a fixed key direction), so a flat surface gets one band; camera distance
    // dimming comes after banding.
    let lv = select(vec4<f32>(1.0), lights[min(i.light, MAX_LIGHTS - 1u)], i.light < min(MAX_LIGHTS, u32(g.look1.w)));
    let ndl_flat = dot(n, KEY_DIR) * 0.5 + 0.5;
    // The normal map's tilt relative to the flat normal moves the shade further than the
    // geometry's own (squashed) half-Lambert, so bevels read; flat texels are unchanged.
    let ndl_map = dot(nm, KEY_DIR) * 0.5 + 0.5;
    let shade = 0.78 + 0.22 * ndl_flat + clamp(0.9 * (ndl_map - ndl_flat), -0.16, 0.12);
    let authored = lv.w * shade;
    let head_t = clamp(1.0 - dist / max(g.look0.w, 1e-3), 0.0, 1.0);
    // The headlight only fills dark surfaces, so its stepped falloff (rings) shows where it's dark.
    let head = g.look0.z * shade * pow(head_t, g.look3.x) * clamp(1.0 - 1.6 * lv.w, 0.0, 1.0);
    let intensity = max(authored, head);
    let bands = g.look0.x;
    let edge = fwidth(sqrt(max(intensity, 0.0)) * bands);

    // Albedo.
    let size = vec2<f32>(textureDimensions(tex, 0));
    let layer = i.info & NO_LAYER;
    let has_tex = layer != NO_LAYER && g.look1.z > 0.5;
    let li = i32(min(layer, textureNumLayers(tex) - 1u));
    let fuv = sharp_uv(suv, size, duv_dx, duv_dy);
    let texel = textureSampleGrad(tex, samp, fuv, li, duv_dx, duv_dy);
    let gi = i32(min(layer, textureNumLayers(glow_tex) - 1u));
    let glow_m = textureSampleGrad(glow_tex, samp, fuv, gi, duv_dx, duv_dy).r;
    // Base mip level, for the shadow-style samples below (taken in non-uniform control flow, so
    // they use explicit levels / gradients).
    let fp = max(length(duv_dx * size), length(duv_dy * size));
    let lod = log2(max(fp, 1e-4));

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
    let dbg = u32(g.look5.y);
    if dbg == 1u {
        return vec4<f32>(albedo, 1.0);
    }
    if dbg == 3u {
        return vec4<f32>(select(nm, -dir, is_sky) * 0.5 + 0.5, 1.0);
    }
    if dbg == 4u {
        return vec4<f32>(dist, dist, dist, 1.0);
    }
    if dbg == 5u {
        return vec4<f32>(id_color(i.cell), 1.0);
    }
    if dbg == 2u {
        var e = i.emissive * select(vec3<f32>(1.0), texel.rgb, has_tex);
        if has_tex && g.look3.z > 0.5 && !is_sky {
            e += albedo * g.look3.w * glow_m;
        }
        return vec4<f32>(e, 1.0);
    }

    if is_sky {
        // Untextured sky: vertical gradient from the material colour at the horizon.
        let up = max(dir.y, 0.0);
        let grad = mix(i.color, i.color * 0.35 + vec3<f32>(0.01, 0.015, 0.04), pow(up, 0.6)) * select(0.7, 1.0, dir.y >= 0.0);
        var sky = texel.rgb;
        if has_tex {
            sky = sky_tone(sky, dir, li);
        }
        return vec4<f32>(select(grad, sky, has_tex) + i.emissive, 1.0);
    }

    let banded = band(intensity, bands, edge);
    var lit = max(banded, g.look0.y);
    var bright_step = 0.0;
    if g.look2.x > 0.5 {
        let bright_edge = fwidth(intensity / max(1.0 - g.look2.y, 1e-3) * g.look2.z);
        let before = lit;
        lit = bright_band(lit, g.look2.y, g.look2.z, g.look2.w, bright_edge);
        bright_step = clamp((lit - before) * 8.0, 0.0, 1.0);
    }

    // Shadow amount from the band level: 1 in the darkest bands, about 0.5 at the 0.36 band of 5, 0 at the top band.
    // Quantized with the bands, so each band gets one treatment.
    var a = albedo;
    var tint = vec3<f32>(1.0);
    // From the authored light only: following the headlight's rings would draw a camera-centred
    // boundary in texture sharpness across a flat wall.
    let authored_band = band(authored, bands, fwidth(sqrt(max(authored, 0.0)) * bands));
    let shadow = g.look3.y * (1.0 - smoothstep(0.10, 0.62, max(authored_band, g.look0.y)));
    if shadow > 0.0 {
        if has_tex {
            // Quieten texture noise: +1.5 mip bias, then pull contrast toward the local midtone.
            let biased = textureSampleGrad(tex, samp, fuv, li, duv_dx * 2.83, duv_dy * 2.83).rgb;
            let mid = textureSampleLevel(tex, samp, suv, li, lod + 4.0).rgb;
            a = mix(a, biased, shadow);
            a = mid + (a - mid) * (1.0 - 0.7 * shadow);
        }
        tint = mix(vec3<f32>(1.0), COOL, COOL_MIX * shadow);
    }
    let key = smoothstep(0.50, 0.95, lit) * g.warm.a;
    let bt = mix(vec3<f32>(1.0), g.bright_tint.rgb, bright_step);
    let light_rgb = lv.rgb * lit * mix(vec3<f32>(1.0), g.warm.rgb, key) * tint * bt;
    var c = a * light_rgb;
    if mat_on && (i.pbr & 0x100000u) != 0u {
        let rough = max(f32(i.pbr & 255u) / 255.0, 0.04);
        let metal = f32((i.pbr >> 8u) & 255u) / 255.0;
        let kind = (i.pbr >> 16u) & 15u;
        // Metals keep some diffuse (their look lives in the albedo) and tint the highlight.
        c *= 1.0 - 0.35 * metal;
        let v = -dir;
        let shin = 2.0 / (rough * rough * rough * rough) - 2.0;
        let f0 = mix(vec3<f32>(0.04), max(albedo, vec3<f32>(0.04)), metal);
        let gloss = (1.0 - rough) * (1.0 - rough);
        // Warm key (fixed world direction), scaled by the surface's own light.
        let hk = normalize(KEY_DIR + v);
        let sk = pow(max(dot(nm, hk), 0.0), shin) * max(dot(nm, KEY_DIR), 0.0);
        // Camera fill: light from the eye, fading like the headlight.
        let sh = pow(max(dot(nm, v), 0.0), shin) * pow(head_t, g.look3.x);
        var spec = (sk * lv.w * 1.2 + sh * g.look0.z * 0.25) * gloss;
        // Hard cel glint only where the normal map bends the surface (bevels, seams): the
        // highlight snaps to one flat level instead of a gradient.
        spec = mix(spec, step(0.3, spec) * min(spec * 1.5, 0.6), step(0.5, bumped) * 0.5);
        // Screens / liquids: keep the sheen subtle on emitters, full on liquids.
        let k_amt = select(1.0, 0.4, kind == 8u);
        c += f0 * lv.rgb * mix(vec3<f32>(1.0), g.warm.rgb, 0.5) * spec * k_amt * 2.5;
    }
    // Architecture recedes with distance: none close up, then desaturated and dimmed. Smooth
    // and after banding, so it never draws arcs.
    let far = g.look1.y * smoothstep(g.look4.y, g.look1.x, dist);
    c = mix(c, vec3<f32>(luma(c)), g.look4.x * far);
    c *= mix(1.0, g.look4.z, far);
    let fog = 1.0 - exp(-g.haze.a * dist);
    c = mix(c, g.haze.rgb, fog);
    // Emitters: unbanded, not receded, only half fogged.
    let emit = i.emissive * select(vec3<f32>(1.0), texel.rgb, has_tex);
    c += emit * (1.0 - 0.5 * fog);
    // Glow masks (lamps, screens): self-lit at a multiple of the albedo, into HDR headroom.
    if has_tex && g.look3.z > 0.5 {
        c += albedo * (g.look3.w * glow_m * (1.0 - 0.5 * fog));
    }
    return vec4<f32>(c, 1.0);
}
