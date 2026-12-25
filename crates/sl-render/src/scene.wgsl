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
    // x desaturation amount at the recede distance, y desaturation start, z dim floor,
    // w shadow rays on (inferred lights with ray queries).
    look4: vec4<f32>,
    // rgb bright-band tint, a backdrop sky layer (negative: none, draw the clear colour).
    bright_tint: vec4<f32>,
    inv_view_proj: mat4x4<f32>,
    // x materials on (0/1), y debug output (0 shaded, 1 albedo, 2 emissive, 3 normal,
    // 4 depth, 5 cell id), z transparent pass on (0/1), w inferred lights on (0/1).
    look5: vec4<f32>,
    // Underwater: rgb colour of the liquid the camera is in. w: least inferred light, as a share
    // of the authored light (`Look::light_floor`).
    look6: vec4<f32>,
    // Underwater: x surface height (world units), y liquid kind (-1: not submerged), z on (0/1).
    // w: first texture layer that lives in `sky_tex`.
    look7: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: Globals;
// rgb light colour, a animated intensity (evaluated on the CPU each frame).
const MAX_LIGHTS: u32 = 1024u;
@group(0) @binding(1) var<uniform> lights: array<vec4<f32>, 1024>;
@group(0) @binding(2) var tex: texture_2d_array<f32>;
@group(0) @binding(3) var samp: sampler;
@group(0) @binding(4) var glow_tex: texture_2d_array<f32>;
@group(0) @binding(5) var normal_tex: texture_2d_array<f32>;
// Panoramas only sky surfaces use, in an array of their own size: layer g.look7.w + n is layer n here.
@group(0) @binding(6) var sky_tex: texture_2d_array<f32>;

// Convex screen-space clip region of the cell being drawn (its portal window), as half-planes
// in framebuffer pixels: a fragment is kept when dot(p.xy, frag.xy) + p.z >= 0 for every plane.
const MAX_CLIP_PLANES: u32 = 31u;
struct Clip {
    count: vec4<u32>,
    planes: array<vec4<f32>, 31>,
};

@group(1) @binding(0) var<uniform> clip: Clip;

// ---- Inferred lights (see sl-render/src/lights.rs) --------------------------------------------
// Emitters derived at load (glow-mask blobs, emissive surfaces, lava, fills), a sun and sky fill,
// per-cell emitter lists with the portal each emitter's light enters the cell through. Shadow
// rays come from `shadow_ray`, appended to this file: a ray query against the level, or 1.0
// when the adapter has no ray queries.

struct LightGlobals {
    // xyz toward the sun, w 1 when the level has one.
    sun_dir: vec4<f32>,
    // rgb sun colour, a strength (times the surface's authored light).
    sun_col: vec4<f32>,
    // rgb sky fill colour, a strength.
    sky_col: vec4<f32>,
    // x indoor ambient share, y sky-cell ambient share, z lift of the authored light, w most shadow rays per pixel
    // for emitters.
    params: vec4<f32>,
};

struct Emitter {
    // xyz position, w range.
    p: vec4<f32>,
    // rgb colour times strength (at the light's reference intensity), w softening radius squared.
    c: vec4<f32>,
    // xyz emission lobe (direction times directionality), w authored light id (bits).
    d: vec4<f32>,
    // x 1 / the light's reference intensity (its animation scales the emitter by current / ref).
    r: vec4<f32>,
};

@group(3) @binding(0) var<uniform> lg: LightGlobals;
@group(3) @binding(1) var<storage, read> emitters: array<Emitter>;
// Per cell: x first entry, y entry count | flags << 16 (1 sky, 2 near sky) | shadow ray mask << 24
// (skips overlapping cells' geometry), z sky amount (f32 bits), w the lifted authored target the
// emitters were solved for (f32 bits).
@group(3) @binding(2) var<storage, read> cell_lights: array<vec4<u32>>;
// x emitter, y portals the light may enter the cell through: offset << 4 | count into
// `portal_refs` (NO_PORTAL: the emitter's own cell).
@group(3) @binding(3) var<storage, read> light_entries: array<vec2<u32>>;
// Two per portal: (a.x, a.z, b.x, b.z), (lo, hi, 0, 0), world units.
@group(3) @binding(4) var<storage, read> portals: array<vec4<f32>>;
@group(3) @binding(6) var<storage, read> portal_refs: array<u32>;

const NO_PORTAL: u32 = 0xffffffffu;
// What is left of the camera fill light with inferred lights (added unbanded: no rings).
const INF_HEAD: f32 = 0.2;
// Ambient ("bounce") tint: slightly cool, so lit faces read warmer than shadowed ones.
const AMB_TINT: vec3<f32> = vec3<f32>(0.86, 0.95, 1.12);
// Sky surfaces sit at this depth with inferred lights, behind every real surface; depth-based
// effects treat anything at or past SKY_TEST as open sky.
const SKY_DEPTH: f32 = 0.9999995;
const SKY_TEST: f32 = 0.999999;

// The segment from `x` to `p` passes through portal `pi` (mirrors `lights::portal_pass`).
fn portal_pass(pi: u32, x: vec3<f32>, p: vec3<f32>) -> bool {
    let ab = portals[pi * 2u];
    let lh = portals[pi * 2u + 1u];
    let d = p.xz - x.xz;
    let e = ab.zw - ab.xy;
    let den = d.x * e.y - d.y * e.x;
    if abs(den) < 1e-6 {
        return false;
    }
    let ax = ab.xy - x.xz;
    let t = (ax.x * e.y - ax.y * e.x) / den;
    let s = (ax.x * d.y - ax.y * d.x) / den;
    let y = x.y + (p.y - x.y) * t;
    return t >= -0.02 && t <= 1.02 && s >= -0.02 && s <= 1.02 && y >= lh.x - 0.02 && y <= lh.y + 0.02;
}

struct Lit {
    rgb: vec3<f32>,
    // Direction of the strongest direct light (for highlights) and its intensity.
    key: vec3<f32>,
    key_i: f32,
};

// Sum of everything lighting point `x` of cell `cell` (geometric normal `ng`, shading normal
// `nm`, the surface's authored light `lv`), unbanded, linear RGB.
// `light` is the surface's authored light id: emitters animated by the same light are not
// animated again (the per-surface ratio below already follows it).
fn inferred_light(cell: u32, x: vec3<f32>, ng: vec3<f32>, nm: vec3<f32>, lv: vec4<f32>, light: u32, shadows: bool) -> Lit {
    var o: Lit;
    let cl = cell_lights[min(cell, arrayLength(&cell_lights) - 1u)];
    let sky = bitcast<f32>(cl.z);
    let flags = (cl.y >> 16u) & 0xffu;
    let count = cl.y & 0xffffu;
    let mask = cl.y >> 24u;
    // Authored light lifted toward full (lights::lift): the target the emitters were solved for.
    let lifted = lg.params.z + (1.0 - lg.params.z) * lv.w;
    let auth = lv.rgb * lifted;
    // Surfaces keep their authored brightness relative to the cell the emitters were solved for.
    let ratio = clamp(lifted / bitcast<f32>(cl.w), 0.25, 4.0);
    let sky_cell = (flags & 1u) != 0u;
    let amb_k = select(lg.params.x, lg.params.y, sky_cell);
    var sum = auth * (amb_k * (0.7 + 0.3 * dot(nm, KEY_DIR))) * AMB_TINT;
    var best = 0.0;
    var key = KEY_DIR;
    let origin = x + ng * 0.01;
    if sky > 0.0 {
        sum += auth * lg.sky_col.rgb * (lg.sky_col.w * sky * (0.75 + 0.25 * nm.y));
        let sd = lg.sun_dir.xyz;
        let ndl = max(dot(nm, sd), 0.0) * step(0.0, dot(ng, sd));
        let sun_ok = lg.sun_dir.w > 0.5 && (sky_cell || (shadows && (flags & 2u) != 0u));
        if sun_ok && ndl > 0.0 {
            var sh = 1.0;
            if shadows {
                sh = shadow_ray(origin, sd, 400.0, mask);
            }
            let s = lg.sun_col.w * ndl * sh;
            sum += auth * lg.sun_col.rgb * s;
            best = s * max(auth.r, max(auth.g, auth.b));
            key = sd;
        }
    }
    var rays = 0u;
    let max_rays = u32(lg.params.w);
    let nl = min(MAX_LIGHTS, u32(g.look1.w));
    for (var k = 0u; k < count; k++) {
        let en = light_entries[cl.x + k];
        let e = emitters[en.x];
        let d = e.p.xyz - x;
        let d2 = dot(d, d);
        let r2 = e.p.w * e.p.w;
        if d2 >= r2 || d2 < 1e-8 {
            continue;
        }
        let dist = sqrt(d2);
        let l = d / dist;
        let ndl = max(dot(nm, l), 0.0) * step(0.0, dot(ng, l));
        if ndl <= 0.0 {
            continue;
        }
        let q = d2 / r2;
        let w1 = max(1.0 - q * q, 0.0);
        let lobe = 1.0 - length(e.d.xyz) + max(dot(e.d.xyz, -l), 0.0);
        let lid = bitcast<u32>(e.d.w);
        // Light animation relative to the reference intensity the emitter was solved at,
        // capped so a light that loads dark (reference near 0) and is switched on stays sane.
        let anim = min(select(1.0, lights[min(lid, MAX_LIGHTS - 1u)].w * e.r.x, lid < nl && lid != light), 4.0);
        // Everything static first: which emitters get shadow rays must not change as lights
        // animate, or shadows would pop on and off.
        let f0 = w1 * w1 / (d2 + e.c.w) * lobe * ndl * ratio;
        if f0 <= 0.0 {
            continue;
        }
        if en.y != NO_PORTAL {
            var through = false;
            for (var j = 0u; j < (en.y & 15u); j++) {
                if portal_pass(portal_refs[(en.y >> 4u) + j], x, e.p.xyz) {
                    through = true;
                    break;
                }
            }
            if !through {
                continue;
            }
        }
        let c0 = e.c.rgb * f0;
        let ray = shadows && rays < max_rays && max(c0.r, max(c0.g, c0.b)) > 0.015;
        if ray {
            rays += 1u;
        }
        if anim <= 0.0 {
            continue;
        }
        var c = c0 * anim;
        if ray {
            c *= shadow_ray(origin, l, dist - 0.08, mask);
        }
        sum += c;
        let m = max(c.r, max(c.g, c.b));
        if m > best {
            best = m;
            key = l;
        }
    }
    o.rgb = sum;
    o.key = key;
    o.key_i = best;
    return o;
}

const NO_LIGHT: u32 = 0xffffffffu;
const NO_LAYER: u32 = 0xffffu;
const MODE_SKY: u32 = 1u;
const MODE_ANIMATED: u32 = 2u;
const INFO_BLEND: u32 = 0x80000u;
const KIND_GLASS: u32 = 6u;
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
    @location(11) lm: vec2<f32>,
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
    @location(10) lm: vec2<f32>,
};

// Sky lookup for a view direction: cylindrical, `SKY_SPAN` radians tall. Returns uv and the
// derivative-friendly second azimuth (seam moved) for gradient selection.
fn sky_coords(dir: vec3<f32>) -> vec3<f32> {
    let az = atan2(dir.x, -dir.z) / (2.0 * PI) * SKY_REPEATS;
    let sky_v = 0.5 - asin(clamp(dir.y, -1.0, 1.0)) / SKY_SPAN;
    return vec3<f32>(az, sky_v, fract(az + 0.5) - 0.5);
}

// Sample texture layer `layer`, from the sky array if it is one of those.
fn sky_grad(uv: vec2<f32>, layer: i32, dx: vec2<f32>, dy: vec2<f32>) -> vec4<f32> {
    let first = i32(g.look7.w);
    if layer >= first {
        return textureSampleGrad(sky_tex, samp, uv, layer - first, dx, dy);
    }
    return textureSampleGrad(tex, samp, uv, layer, dx, dy);
}

fn sky_level(uv: vec2<f32>, layer: i32, lod: f32) -> vec4<f32> {
    let first = i32(g.look7.w);
    if layer >= first {
        return textureSampleLevel(sky_tex, samp, uv, layer - first, lod);
    }
    return textureSampleLevel(tex, samp, uv, layer, lod);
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
        avg += sky_level(vec2<f32>((f32(k) + 0.5) / 8.0, v), li, 2.0).rgb;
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
    let c = sky_grad(vec2<f32>(sc.x, clamp(sc.y, 0.002, 0.998)), li, vec2<f32>(dz.x, dsv.x), vec2<f32>(dz.y, dsv.y)).rgb;
    return vec4<f32>(sky_tone(c, dir, li), 1.0);
}

@vertex
fn vs_main(v: VsIn) -> VsOut {
    var o: VsOut;
    o.clip = g.view_proj * vec4<f32>(v.pos, 1.0);
    if g.look5.w > 0.5 && ((v.info >> 16u) & 3u) == MODE_SKY {
        // Sky is infinitely far: keep it behind everything for depth-based effects.
        o.clip.z = o.clip.w * SKY_DEPTH;
    }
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
    o.lm = v.lm;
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

// Authored and inferred lights are separate entry points (separate pipelines), so the authored
// shader specialises to exactly the code it had before inferred lights existed.
@fragment
fn fs_main(i: VsOut) -> @location(0) vec4<f32> {
    return shade(i, false, false, false);
}

@fragment
fn fs_main_inferred(i: VsOut) -> @location(0) vec4<f32> {
    return shade(i, false, true, false);
}

@fragment
fn fs_main_gi(i: VsOut) -> @location(0) vec4<f32> {
    return shade(i, false, true, true);
}

// Blended portal middles (glass, translucent textures), back to front after the opaque scene.
@fragment
fn fs_glass(i: VsOut) -> @location(0) vec4<f32> {
    return shade(i, true, false, false);
}

@fragment
fn fs_glass_inferred(i: VsOut) -> @location(0) vec4<f32> {
    return shade(i, true, true, false);
}

@fragment
fn fs_glass_gi(i: VsOut) -> @location(0) vec4<f32> {
    return shade(i, true, true, true);
}

// Opaque surfaces, or with `glass` the blended copy of a glass / translucent middle (alpha out).
// `inferred`: light from inferred emitters, sun and sky instead of the authored light; with `use_gi`
// from the ray-traced lightmap (scene_gi.wgsl) instead of per-pixel emitter lists.
fn shade(i: VsOut, glass: bool, inferred: bool, use_gi: bool) -> vec4<f32> {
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
    // World-space pixel footprint (antialiased per-pixel sun shadows).
    let dwx = dpdx(i.world);
    let dwy = dpdy(i.world);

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
    // Inferred lights: the full lighting sum, banded afterwards by its brightest channel.
    var inf_rgb = vec3<f32>(0.0);
    var key_dir = KEY_DIR;
    var key_i = lv.w;
    var inf_i = 0.0;
    // Ray-traced lighting: indirect light, added smooth under the banded direct light (or banded
    // together with it, `band_sum`).
    var gi_ind = vec3<f32>(0.0);
    if inferred && !is_sky {
        if use_gi {
            let r = gi_light(i.cell, i.world, n, nm, i.lm, dwx, dwy, g.look4.w > 0.5);
            inf_rgb = r.direct;
            // The lightmap's bounce light is smooth: give it the normal map's relief the way the
            // authored light does (tilt toward the key brightens, away darkens).
            let kd = select(KEY_DIR, r.key, r.key_i > 0.0);
            let relief = 1.0 + clamp(0.9 * (dot(nm, kd) - dot(n, kd)) * 0.5, -0.16, 0.12);
            gi_ind = r.indirect * relief;
            // Floor: a share of the level's own light here stays (a room with no emitter the
            // lightmap could find still reads), made up in the authored light's colour.
            let have = max(r.direct.r, max(r.direct.g, r.direct.b)) + max(gi_ind.r, max(gi_ind.g, gi_ind.b));
            gi_ind += lv.rgb * max(g.look6.w * r.floor_k * max(authored, head) - have, 0.0);
            if r.band_sum {
                inf_rgb += gi_ind;
                gi_ind = vec3<f32>(0.0);
            }
            key_dir = r.key;
            key_i = r.key_i;
            inf_i = max(inf_rgb.r, max(inf_rgb.g, inf_rgb.b));
        } else {
            let r = inferred_light(i.cell, i.world, n, nm, lv, i.light, g.look4.w > 0.5);
            inf_rgb = r.rgb;
            key_dir = r.key;
            key_i = r.key_i;
            inf_i = max(r.rgb.r, max(r.rgb.g, r.rgb.b));
        }
    }
    // (Authored and inferred keep separate expressions so authored output stays bit-identical to
    // the renderer before inferred lights.)
    var intensity = max(authored, head);
    if inferred {
        intensity = inf_i;
    }
    let bands = g.look0.x;
    var edge = fwidth(sqrt(max(intensity, 0.0)) * bands);
    if use_gi {
        // Ray-traced light is smooth across big flat floors, where a one-pixel step would wander
        // along every faint ripple; a fixed minimum width keeps those contours soft, while steep
        // falloff still gets crisp steps.
        edge = max(edge, GI_BAND_SOFT);
    }

    // Albedo.
    let layer = i.info & NO_LAYER;
    let in_sky_tex = is_sky && layer != NO_LAYER && layer >= u32(g.look7.w);
    let size = vec2<f32>(select(textureDimensions(tex, 0), textureDimensions(sky_tex, 0), in_sky_tex));
    let has_tex = layer != NO_LAYER && g.look1.z > 0.5;
    let li = select(i32(min(layer, textureNumLayers(tex) - 1u)), i32(layer), in_sky_tex);
    let fuv = sharp_uv(suv, size, duv_dx, duv_dy);
    var texel: vec4<f32>;
    if in_sky_tex {
        texel = sky_grad(fuv, li, duv_dx, duv_dy);
    } else {
        texel = textureSampleGrad(tex, samp, fuv, li, duv_dx, duv_dy);
    }
    let gi = i32(min(layer, textureNumLayers(glow_tex) - 1u));
    let glow_m = textureSampleGrad(glow_tex, samp, fuv, gi, duv_dx, duv_dy).r;
    // Base mip level, for the shadow-style samples below (taken in non-uniform control flow, so
    // they use explicit levels / gradients).
    let fp = max(length(duv_dx * size), length(duv_dy * size));
    let lod = log2(max(fp, 1e-4));
    // Glass: two cel reflection streaks running diagonally across the pane (surface space).
    let streak_x = (i.uv.x + i.uv.y * 0.55) * 0.42;
    let streak_s = fract(streak_x);
    let streak_w = fwidth(streak_x) + 1e-4;

    for (var k = 0u; k < min(clip.count.x, MAX_CLIP_PLANES); k++) {
        let p = clip.planes[k];
        if dot(p.xy, i.clip.xy) + p.z < 0.0 {
            discard;
        }
    }
    if glass {
        if has_tex && texel.a < 0.02 {
            discard;
        }
    } else {
        // Blended surfaces are drawn by the transparent pass when it is on.
        if g.look5.z > 0.5 && (i.info & INFO_BLEND) != 0u {
            discard;
        }
        // Any texture with alpha is alpha-tested (cutout `_t` layers on portal middles, mostly).
        if has_tex && texel.a < 0.5 {
            discard;
        }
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
    let ind_i = max(gi_ind.r, max(gi_ind.g, gi_ind.b));
    if use_gi {
        lit = max(banded, max(g.look0.y - ind_i, 0.0));
    }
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
    // Inferred lights have no camera term in the sum, so their own bands drive it.
    var style_band = authored_band;
    if inferred {
        style_band = banded;
    }
    if use_gi {
        // Bounce light counts: a room lit mostly by the bounce is not in shadow. Unbanded: the
        // smooth light must not draw contours through the shadow style; the banded direct light
        // brings its own steps.
        style_band = banded + ind_i;
    }
    let shadow = g.look3.y * (1.0 - smoothstep(0.10, 0.62, max(style_band, g.look0.y)));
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
    // Inferred: the sum's colour (max channel 1) carries the band level; a faint, unbanded camera
    // fill keeps the darkest corners readable without drawing camera-centred rings.
    var chroma = lv.rgb;
    var light_rgb = lv.rgb * lit * mix(vec3<f32>(1.0), g.warm.rgb, key) * tint * bt;
    if inferred {
        chroma = (inf_rgb + vec3<f32>(0.002)) / (inf_i + 0.002);
        light_rgb = chroma * lit * mix(vec3<f32>(1.0), g.warm.rgb, key) * tint * bt;
        light_rgb += vec3<f32>(g.look0.z * INF_HEAD * pow(head_t, g.look3.x) * clamp(1.0 - 2.5 * (inf_i + ind_i), 0.0, 1.0));
        light_rgb += gi_ind * tint;
    }
    var c = a * light_rgb;
    if mat_on && (i.pbr & 0x100000u) != 0u {
        let kind = (i.pbr >> 16u) & 15u;
        // Inferred lights gate highlights by material kind: none on stone / concrete / organic,
        // crisp on bare metal, glass and liquid.
        let dull = inferred && (kind == 3u || kind == 4u || kind == 5u);
        let crisp = inferred && (kind == 1u || kind == 6u || kind == 7u);
        var rough = max(f32(i.pbr & 255u) / 255.0, 0.04);
        if crisp {
            rough = min(rough, 0.22);
        }
        let metal = f32((i.pbr >> 8u) & 255u) / 255.0;
        // Metals keep some diffuse (their look lives in the albedo) and tint the highlight.
        c *= 1.0 - 0.35 * metal;
        let v = -dir;
        let shin = 2.0 / (rough * rough * rough * rough) - 2.0;
        let f0 = mix(vec3<f32>(0.04), max(albedo, vec3<f32>(0.04)), metal);
        let gloss = (1.0 - rough) * (1.0 - rough);
        // Camera fill: light from the eye, fading like the headlight.
        let sh = pow(max(dot(nm, v), 0.0), shin) * pow(head_t, g.look3.x);
        var spec: f32;
        if inferred {
            // The strongest inferred light, at its own intensity.
            let hk = normalize(key_dir + v);
            let sk = pow(max(dot(nm, hk), 0.0), shin) * max(dot(nm, key_dir), 0.0);
            spec = (sk * min(key_i, 2.0) * 1.2 + sh * g.look0.z * INF_HEAD * 0.25) * gloss * select(1.0, 0.0, dull);
        } else {
            // Warm key (fixed world direction), scaled by the surface's own light.
            let hk = normalize(KEY_DIR + v);
            let sk = pow(max(dot(nm, hk), 0.0), shin) * max(dot(nm, KEY_DIR), 0.0);
            spec = (sk * lv.w * 1.2 + sh * g.look0.z * 0.25) * gloss;
        }
        // Hard cel glint only where the normal map bends the surface (bevels, seams): the
        // highlight snaps to one flat level instead of a gradient.
        spec = mix(spec, step(0.3, spec) * min(spec * 1.5, 0.6), step(0.5, bumped) * 0.5);
        // Screens / liquids: keep the sheen subtle on emitters, full on liquids.
        let k_amt = select(1.0, 0.4, kind == 8u);
        if inferred {
            c += f0 * chroma * mix(vec3<f32>(1.0), g.warm.rgb, 0.5) * spec * k_amt * 2.5;
        } else {
            c += f0 * lv.rgb * mix(vec3<f32>(1.0), g.warm.rgb, 0.5) * spec * k_amt * 2.5;
        }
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
    if !glass {
        return vec4<f32>(c, 1.0);
    }
    // Translucent textures keep their own alpha. Glass is a tinted pane: thin face on, denser
    // toward grazing angles (stepped), with two hard reflection streaks of the warm key.
    if ((i.pbr >> 16u) & 15u) != KIND_GLASS {
        return vec4<f32>(c, texel.a);
    }
    let cover = select(1.0, smoothstep(0.02, 0.5, texel.a), has_tex);
    let facing = abs(dot(n, dir));
    let fres = pow(1.0 - facing, 3.0);
    let fres_step = 0.5 * (step(0.18, fres) + step(0.5, fres));
    let aa = streak_w;
    let streak = max(
        smoothstep(0.10 - aa, 0.10, streak_s) * (1.0 - smoothstep(0.19, 0.19 + aa, streak_s)),
        smoothstep(0.25 - aa, 0.25, streak_s) * (1.0 - smoothstep(0.28, 0.28 + aa, streak_s)),
    );
    // Textured glass (bars, frosted panes) keeps its texture readable; plain panes are thinner
    // and carry stronger streaks.
    let base_a = select(0.28, 0.62, has_tex);
    let streak_k = select(0.75, 0.3, has_tex);
    let sheen = lv.rgb * mix(vec3<f32>(1.0), g.warm.rgb, 0.7) * max(lit, 0.35) * (1.0 - fog) * mix(vec3<f32>(1.0), albedo * 2.0 + 0.3, 0.5 * f32(has_tex));
    let col = c + sheen * (0.12 * fres_step + streak_k * streak);
    let alpha = clamp(base_a + 0.4 * fres_step + 0.5 * streak_k * streak, 0.0, 0.95) * cover;
    return vec4<f32>(col, alpha);
}

// ---- Liquids and the underwater tint (transparent pass) --------------------------------------

@group(2) @binding(0) var depth_tex: texture_depth_2d;

// World position of the opaque scene under framebuffer pixel `frag` at NDC depth `d`.
fn world_at(frag: vec2<f32>, d: f32) -> vec3<f32> {
    let size = vec2<f32>(textureDimensions(depth_tex));
    let ndc = vec2<f32>(frag.x / size.x * 2.0 - 1.0, 1.0 - frag.y / size.y * 2.0);
    let w = g.inv_view_proj * vec4<f32>(ndc, d, 1.0);
    return w.xyz / w.w;
}

fn hash2(p: vec2<f32>) -> f32 {
    var h = vec2<u32>(vec2<i32>(floor(p)) + vec2<i32>(4096));
    var x = h.x * 0x8da6b343u ^ h.y * 0xd8163841u;
    x = (x ^ (x >> 13u)) * 0x2c1b3c6du;
    x = x ^ (x >> 15u);
    return f32(x & 0xffffu) / 65535.0;
}

// Smooth value noise, 0..1.
fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash2(i);
    let b = hash2(i + vec2<f32>(1.0, 0.0));
    let c = hash2(i + vec2<f32>(0.0, 1.0));
    let d = hash2(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Per liquid kind (water, lava, sewage, goo, jjaro, other): x absorption per world unit (opacity
// with depth), y least opacity, z most opacity, w self-glow (times colour; lava blooms).
fn liquid_params(kind: u32) -> vec4<f32> {
    switch kind {
        case 1u: { return vec4<f32>(30.0, 0.94, 0.99, 1.0); }
        case 2u: { return vec4<f32>(3.5, 0.55, 0.95, 0.0); }
        case 3u: { return vec4<f32>(2.5, 0.42, 0.92, 0.12); }
        case 4u: { return vec4<f32>(1.6, 0.28, 0.88, 0.08); }
        default: { return vec4<f32>(1.1, 0.16, 0.84, 0.0); }
    }
}

// Underwater fog density per world unit for the full-screen tint.
fn liquid_fog_density(kind: u32) -> f32 {
    switch kind {
        case 1u: { return 4.0; }
        case 2u: { return 0.55; }
        case 3u: { return 0.40; }
        case 4u: { return 0.22; }
        default: { return 0.16; }
    }
}

// Stepped 0..1: `x` snapped to `n` levels, with `e` (fwidth) wide antialiased steps.
fn steps(x: f32, n: f32, e: f32) -> f32 {
    let s = clamp(x, 0.0, 1.0) * n;
    let k = floor(s);
    let w = clamp(e * n, 1e-3, 0.5);
    return min((k + smoothstep(1.0 - w, 1.0, s - k)) / n, 1.0);
}

// Underwater fog amount and colour for `wd` world units of travel inside the camera's liquid.
fn underwater_fog(wd: f32, e: f32) -> vec4<f32> {
    let kind = u32(max(g.look7.y, 0.0));
    let f = 1.0 - exp(-wd * liquid_fog_density(kind));
    let st = steps(f, 4.0, e);
    let glow = select(0.35, 1.6, kind == 1u);
    return vec4<f32>(g.look6.rgb * glow, 0.22 + 0.74 * st);
}

@fragment
fn fs_underwater(i: BackOut) -> @location(0) vec4<f32> {
    let d = textureLoad(depth_tex, vec2<i32>(i.clip.xy), 0);
    let far = world_at(i.clip.xy, d);
    let v = far - g.cam_pos.xyz;
    let dist = select(length(v), 1e4, d >= SKY_TEST);
    let dir = normalize(v);
    // Travel inside the liquid ends where the ray leaves through the surface plane.
    var wd = dist;
    if dir.y > 1e-4 {
        wd = min(dist, (g.look7.x - g.cam_pos.y) / dir.y);
    }
    let kind = u32(max(g.look7.y, 0.0));
    let f = 1.0 - exp(-wd * liquid_fog_density(kind));
    return underwater_fog(wd, fwidth(f));
}

@fragment
fn fs_liquid(i: VsOut) -> @location(0) vec4<f32> {
    let time = g.cam_pos.w;
    let to_frag = i.world - g.cam_pos.xyz;
    let dist = max(length(to_frag), 1e-4);
    let dir = to_frag / dist;
    let n = normalize(i.normal);
    let below = n.y < 0.0;
    let kind = i.pbr & 15u;
    let lava = kind == 1u;
    let prm = liquid_params(kind);
    // Flow: lava and goo crawl, water ripples.
    let speed = select(select(1.0, 0.5, kind == 3u || kind == 2u), 0.22, lava);
    let p = i.world.xz * select(2.6, 1.1, lava);
    let t = time * speed;
    let n1 = vnoise(p + vec2<f32>(t * 0.42, t * 0.27));
    let n2 = vnoise(p * 1.73 + vec2<f32>(-t * 0.31, t * 0.38) + 17.0);
    // Crest lines where the two drifting layers meet: cel highlights (water) or cracks (lava).
    let crest = 1.0 - abs(n1 - n2) * select(4.0, 2.5, lava);
    let crest_e = fwidth(crest) + 1e-4;
    let crest_band = smoothstep(0.86 - crest_e, 0.86 + crest_e, crest);
    let blob = n1 * 0.6 + n2 * 0.4;
    let blob_e = fwidth(blob) + 1e-4;
    let crust = 1.0 - smoothstep(0.42 - blob_e, 0.42 + blob_e, blob);

    // Optional texture (Medium.material), wobbling and scrolling.
    let layer = i.info & NO_LAYER;
    let has_tex = layer != NO_LAYER && g.look1.z > 0.5;
    let li = i32(min(layer, textureNumLayers(tex) - 1u));
    let wob = vec2<f32>(sin(i.world.z * 2.3 + time * 1.1), cos(i.world.x * 2.1 + time * 0.9)) * 0.03;
    let tuv = i.uv + wob + vec2<f32>(0.04, 0.025) * t;
    let texel = textureSampleGrad(tex, samp, tuv, li, dpdx(tuv), dpdy(tuv));

    // Thickness of liquid in front of the opaque scene along the view ray (from above), for
    // depth-based opacity: shallow edges clear, deep parts dense, stepped in three.
    let d = textureLoad(depth_tex, vec2<i32>(i.clip.xy), 0);
    let behind = world_at(i.clip.xy, d);
    let thick = select(length(behind - i.world), 1e3, d >= SKY_TEST);
    let opac = 1.0 - exp(-thick * prm.x);
    let opac_e = fwidth(opac);
    let deep = steps(opac, 3.0, opac_e);
    let shore_e = fwidth(thick) + 1e-4;
    let shore = 1.0 - smoothstep(0.05 - shore_e, 0.05 + shore_e, thick);

    // Light: the cell floor's authored light and the headlight, banded like opaque surfaces.
    let lv = select(vec4<f32>(1.0), lights[min(i.light, MAX_LIGHTS - 1u)], i.light < min(MAX_LIGHTS, u32(g.look1.w)));
    let shade_k = 0.78 + 0.22 * (dot(n, KEY_DIR) * 0.5 + 0.5);
    let authored = lv.w * shade_k;
    let head_t = clamp(1.0 - dist / max(g.look0.w, 1e-3), 0.0, 1.0);
    let head = g.look0.z * shade_k * pow(head_t, g.look3.x) * clamp(1.0 - 1.6 * lv.w, 0.0, 1.0);
    let intensity = max(authored, head);
    let bands = g.look0.x;
    let edge = fwidth(sqrt(max(intensity, 0.0)) * bands);
    // Grazing angles reflect more (stepped in two).
    let facing = abs(dot(n, dir));
    let fres = pow(1.0 - facing, 4.0);
    let fres_step = 0.5 * (step(0.12, fres) + step(0.45, fres));

    for (var k = 0u; k < min(clip.count.x, MAX_CLIP_PLANES); k++) {
        let pl = clip.planes[k];
        if dot(pl.xy, i.clip.xy) + pl.z < 0.0 {
            discard;
        }
    }

    let lit = max(band(intensity, bands, edge), g.look0.y);
    let key = smoothstep(0.50, 0.95, lit) * g.warm.a;
    let light_rgb = lv.rgb * lit * mix(vec3<f32>(1.0), g.warm.rgb, key);
    var body = i.color;
    if has_tex {
        body = texel.rgb;
    }
    let shallow_col = body * 1.5 + vec3<f32>(0.02, 0.03, 0.035);
    let deep_col = body * 0.55;

    var c: vec3<f32>;
    var alpha: f32;
    var emit = vec3<f32>(0.0);
    if lava {
        // Dark crust plates drifting on a molten body, glowing cracks; three flat glow levels.
        let molten = mix(1.0, 0.06, crust);
        let glow = max(molten, 2.6 * crest_band * (1.0 - crust) + 1.6 * shore);
        c = body * 0.12 * light_rgb * crust;
        emit = body * prm.w * glow * vec3<f32>(1.0, 0.7, 0.5) + vec3<f32>(0.3, 0.14, 0.0) * crest_band * (1.0 - crust);
        alpha = mix(prm.y, prm.z, deep);
    } else {
        c = mix(shallow_col, deep_col, deep) * light_rgb;
        // Cel highlights on ripple crests; flatter and fewer on thick liquids.
        let hl = select(0.3, 0.16, kind == 2u || kind == 3u);
        c += crest_band * hl * light_rgb * mix(vec3<f32>(1.0), g.warm.rgb, 0.5);
        c += light_rgb * 0.18 * fres_step;
        alpha = mix(prm.y, prm.z, deep);
        alpha = mix(alpha, 0.95, fres_step * 0.6);
        // Foam / wet line where the surface meets the floor and walls.
        let foam = shore * (1.0 - select(0.0, 0.5, below));
        c = mix(c, (body * 0.6 + vec3<f32>(0.55, 0.6, 0.6)) * light_rgb, foam);
        alpha = max(alpha, foam * 0.85);
        emit = body * prm.w * (1.0 + crest_band);
    }
    if below && !lava {
        // From underneath: the surface is a bright, wavy ceiling; total internal reflection
        // toward grazing angles makes it opaque.
        c = (mix(body, vec3<f32>(0.6, 0.7, 0.75), 0.25) + crest_band * 0.35) * light_rgb;
        alpha = mix(0.45, 0.95, fres_step);
    }

    let far = g.look1.y * smoothstep(g.look4.y, g.look1.x, dist);
    c = mix(c, vec3<f32>(luma(c)), g.look4.x * far);
    c *= mix(1.0, g.look4.z, far);
    let fog = 1.0 - exp(-g.haze.a * dist);
    c = mix(c, g.haze.rgb, fog);
    c += emit * (1.0 - 0.5 * fog);
    if g.look7.z > 0.5 {
        // Submerged camera: the way to the surface is through the liquid.
        let uf = underwater_fog(dist, 0.0);
        c = mix(c, uf.rgb, uf.a);
        alpha = max(alpha, uf.a);
    }
    return vec4<f32>(c, alpha);
}

// ---- Props: camera-facing billboards (sl-render/src/props.rs) ---------------------------------

@group(2) @binding(1) var sprite_tex: texture_2d<f32>;
// Self-lit texels of a sprite that is a light fixture's body.
@group(2) @binding(2) var sprite_mask: texture_2d<f32>;

// A billboard has no wall normal of its own; this is the key shade of a typical lit surface, fixed
// so that turning or walking round a prop never moves it across a light band.
const PROP_SHADE: f32 = 0.92;
const PROP_SELF_LIT: u32 = 1u;
// Planets and the like: part of the sky, so no haze or distance dimming.
const PROP_BACKDROP: u32 = 2u;

struct PropOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) @interpolate(flat) light: u32,
    @location(3) @interpolate(flat) cell: u32,
    @location(4) @interpolate(flat) flags: u32,
};

// `pos` is `world` pulled toward the camera: same pixels, depth a little nearer.
@vertex
fn vs_prop(@location(0) pos: vec3<f32>, @location(1) world: vec3<f32>, @location(2) uv: vec2<f32>,
           @location(3) light: u32, @location(4) cell: u32, @location(5) flags: u32) -> PropOut {
    var o: PropOut;
    o.clip = g.view_proj * vec4<f32>(pos, 1.0);
    o.world = world;
    o.uv = uv;
    o.light = light;
    o.cell = cell;
    o.flags = flags;
    return o;
}

@fragment
fn fs_prop(i: PropOut) -> @location(0) vec4<f32> {
    return shade_prop(i, false);
}

@fragment
fn fs_prop_inferred(i: PropOut) -> @location(0) vec4<f32> {
    return shade_prop(i, true);
}

fn shade_prop(i: PropOut, inferred: bool) -> vec4<f32> {
    let size = vec2<f32>(textureDimensions(sprite_tex, 0));
    let dx = dpdx(i.uv);
    let dy = dpdy(i.uv);
    // Stay half a texel inside: the material sampler repeats.
    let uv = clamp(sharp_uv(i.uv, size, dx, dy), 0.5 / size, 1.0 - 0.5 / size);
    let texel = textureSampleGrad(sprite_tex, samp, uv, dx, dy);
    let mask = textureSampleGrad(sprite_mask, samp, uv, dx, dy).r;

    let to_frag = i.world - g.cam_pos.xyz;
    let dist = max(length(to_frag), 1e-4);
    let dir = to_frag / dist;
    // Faces the camera, tipped up so light from above and below-horizon emitters both count.
    let facing = normalize(vec3<f32>(-dir.x, 0.0, -dir.z) + vec3<f32>(0.0, 1e-4, 0.0));
    let n = normalize(facing + vec3<f32>(0.0, 0.6, 0.0));
    let self_lit = (i.flags & PROP_SELF_LIT) != 0u;
    let lv = select(vec4<f32>(1.0), lights[min(i.light, MAX_LIGHTS - 1u)], i.light < min(MAX_LIGHTS, u32(g.look1.w)));
    let head_t = clamp(1.0 - dist / max(g.look0.w, 1e-3), 0.0, 1.0);
    var intensity = max(lv.w * PROP_SHADE, g.look0.z * PROP_SHADE * pow(head_t, g.look3.x) * clamp(1.0 - 1.6 * lv.w, 0.0, 1.0));
    var chroma = lv.rgb;
    if inferred {
        let r = inferred_light(i.cell, i.world, n, n, lv, i.light, false);
        intensity = max(r.rgb.r, max(r.rgb.g, r.rgb.b));
        chroma = (r.rgb + vec3<f32>(0.002)) / (intensity + 0.002);
    }
    // A lamp's own body glows with its light (dimming when it is switched off).
    let glow_k = clamp(lv.w * 3.0, 0.2, 1.0);
    if self_lit {
        let own = 0.85 * glow_k;
        if own > intensity {
            intensity = own;
            chroma = lv.rgb;
        }
    }
    let edge = fwidth(sqrt(max(intensity, 0.0)) * g.look0.x);

    for (var k = 0u; k < min(clip.count.x, MAX_CLIP_PLANES); k++) {
        let p = clip.planes[k];
        if dot(p.xy, i.clip.xy) + p.z < 0.0 {
            discard;
        }
    }
    if texel.a < 0.5 {
        discard;
    }
    let albedo = texel.rgb;
    let emit = select(0.0, mask * glow_k, self_lit && g.look3.z > 0.5);
    switch u32(g.look5.y) {
        case 1u: { return vec4<f32>(albedo, 1.0); }
        case 2u: { return vec4<f32>(albedo * g.look3.w * emit, 1.0); }
        case 3u: { return vec4<f32>(facing * 0.5 + 0.5, 1.0); }
        case 4u: { return vec4<f32>(dist, dist, dist, 1.0); }
        case 5u: { return vec4<f32>(id_color(i.cell), 1.0); }
        default: {}
    }

    var lit = max(band(intensity, g.look0.x, edge), g.look0.y);
    var bright_step = 0.0;
    if g.look2.x > 0.5 {
        let before = lit;
        lit = bright_band(lit, g.look2.y, g.look2.z, g.look2.w, 0.02);
        bright_step = clamp((lit - before) * 8.0, 0.0, 1.0);
    }
    let shadow = g.look3.y * (1.0 - smoothstep(0.10, 0.62, lit));
    let tint = mix(vec3<f32>(1.0), COOL, COOL_MIX * shadow);
    let key = smoothstep(0.50, 0.95, lit) * g.warm.a;
    let bt = mix(vec3<f32>(1.0), g.bright_tint.rgb, bright_step);
    var light_rgb = chroma * lit * mix(vec3<f32>(1.0), g.warm.rgb, key) * tint * bt;
    if inferred {
        light_rgb += vec3<f32>(g.look0.z * INF_HEAD * pow(head_t, g.look3.x) * clamp(1.0 - 2.5 * intensity, 0.0, 1.0));
    }
    var c = albedo * light_rgb;
    // The same distance recede and haze as the architecture.
    let recede = select(1.0, 0.0, (i.flags & PROP_BACKDROP) != 0u);
    let far = recede * g.look1.y * smoothstep(g.look4.y, g.look1.x, dist);
    c = mix(c, vec3<f32>(luma(c)), g.look4.x * far);
    c *= mix(1.0, g.look4.z, far);
    let fog = recede * (1.0 - exp(-g.haze.a * dist));
    c = mix(c, g.haze.rgb, fog);
    c += albedo * (g.look3.w * emit * (1.0 - 0.5 * fog));
    return vec4<f32>(c, 1.0);
}
