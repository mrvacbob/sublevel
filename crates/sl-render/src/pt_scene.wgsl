
// ---- Path-traced lighting: raster passes (appended to scene.wgsl and pt_common.wgsl) -----------
// G-buffer of the visible cells, the composite of the denoised light, and liquids and glass with
// mirror rays shaded from the radiance cache.

struct GOut {
    @location(0) albedo: vec4<f32>,
    // Light of its own (emissive, glow, sky).
    @location(1) emit: vec4<f32>,
    // Octahedral shading normal.
    @location(2) nrm: vec2<f32>,
    // Cell | flags | ray layer << 24, view depth bits (0: no lighting), cache texel (16.16 / 16),
    // octahedral geometric normal. Albedo's alpha holds the roughness, emission's the metalness
    // plus the material kind + 1 (0: no material data).
    @location(3) data: vec4<u32>,
};

// Exposure: x.
@group(3) @binding(30) var<storage, read> pt_expo: array<vec4<f32>>;

// Ambient light of last resort: none, what no light reaches is black (the camera fill, `Look::fill`,
// is there for finding the way).
const PT_AMBIENT: vec3<f32> = vec3<f32>(0.0);
// The sky is drawn this much brighter than its image, to sit right next to sunlit surfaces.
const PT_SKY_LOOK: f32 = 1.2;

fn oct_enc(n: vec3<f32>) -> vec2<f32> {
    let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if n.z >= 0.0 {
        return p;
    }
    return (1.0 - abs(p.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0));
}

fn oct_dec2(e: vec2<f32>) -> vec3<f32> {
    var v = vec3<f32>(e, 1.0 - abs(e.x) - abs(e.y));
    if v.z < 0.0 {
        v = vec3<f32>((1.0 - abs(v.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), v.xy >= vec2<f32>(0.0)), v.z);
    }
    return normalize(v);
}

fn view_z(x: vec3<f32>) -> f32 {
    // Rays are scaled to unit view depth, so depth is the projection on the central one.
    let fwd = pt.ray0.xyz + pt.rayx.xyz * (f32(pt.size.x) * 0.5) + pt.rayy.xyz * (f32(pt.size.y) * 0.5);
    return dot(x - pt.cam.xyz, fwd);
}

fn cell_bits(c: u32) -> u32 {
    return (c & 0xfffffu) | (pt_cell(c).layer << 24u);
}

fn lm_bits(lm: vec2<f32>) -> u32 {
    if lm.x < 0.0 {
        return PT_NONE;
    }
    let q = vec2<u32>(clamp(lm * 16.0 + 0.5, vec2<f32>(0.0), vec2<f32>(65535.0)));
    return q.x | (q.y << 16u);
}

fn clipped(frag: vec2<f32>) -> bool {
    for (var k = 0u; k < min(clip.count.x, MAX_CLIP_PLANES); k++) {
        let p = clip.planes[k];
        if dot(p.xy, frag) + p.z < 0.0 {
            return true;
        }
    }
    return false;
}

@fragment
fn fs_gbuffer(i: VsOut) -> GOut {
    let time = g.cam_pos.w;
    let mode = (i.info >> 16u) & 3u;
    let is_sky = mode == MODE_SKY;
    let dir = normalize(i.world - g.cam_pos.xyz);
    let n = normalize(i.normal);
    let uv = i.uv + select(vec2<f32>(0.0), vec2<f32>(time * 0.125, 0.0), mode == MODE_ANIMATED);
    let sc = sky_coords(dir);
    let daz = vec2<f32>(dpdx(sc.x), dpdy(sc.x));
    let daz2 = vec2<f32>(dpdx(sc.z), dpdy(sc.z));
    let dsv = vec2<f32>(dpdx(sc.y), dpdy(sc.y));
    let dazs = select(daz, daz2, abs(daz2.x) + abs(daz2.y) < abs(daz.x) + abs(daz.y));
    let duv_dx = select(dpdx(uv), vec2<f32>(dazs.x, dsv.x), is_sky);
    let duv_dy = select(dpdy(uv), vec2<f32>(dazs.y, dsv.y), is_sky);
    let suv = select(uv, vec2<f32>(sc.x, clamp(sc.y, 0.002, 0.998)), is_sky);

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
    let nraw = textureSampleGrad(normal_tex, samp, fuv, i32(min(layer, textureNumLayers(normal_tex) - 1u)), duv_dx, duv_dy).rg;
    let glow_m = textureSampleGrad(glow_tex, samp, fuv, i32(min(layer, textureNumLayers(glow_tex) - 1u)), duv_dx, duv_dy).r;

    if clipped(i.clip.xy) {
        discard;
    }
    if g.look5.z > 0.5 && (i.info & INFO_BLEND) != 0u {
        discard;
    }
    if has_tex && texel.a < 0.5 {
        discard;
    }
    var o: GOut;
    if is_sky {
        let grad = mix(i.color, i.color * 0.35 + vec3<f32>(0.01, 0.015, 0.04), pow(max(dir.y, 0.0), 0.6)) * select(0.7, 1.0, dir.y >= 0.0);
        var sky = texel.rgb;
        if has_tex {
            sky = sky_tone(sky, dir, li);
        }
        o.albedo = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        o.emit = vec4<f32>(select(grad, sky, has_tex) * PT_SKY_LOOK + i.emissive, 1.0);
        o.nrm = oct_enc(-dir);
        // Bit 21: sky (for the composite's haze).
        o.data = vec4<u32>(i.cell | 0x200000u, 0u, PT_NONE, 0u);
        return o;
    }
    var nm = n;
    if g.look5.x > 0.5 && layer != NO_LAYER && dot(nraw, nraw) > 1e-4 {
        let t = normalize(i.tangent.xyz - n * dot(i.tangent.xyz, n));
        let b = cross(n, t) * i.tangent.w;
        let xy = nraw * 2.0 - 1.0;
        nm = normalize(t * xy.x - b * xy.y + n * sqrt(max(1.0 - dot(xy, xy), 0.0)));
    }
    let albedo = select(i.color, texel.rgb, has_tex);
    var emit = i.emissive * select(vec3<f32>(1.0), texel.rgb, has_tex);
    if has_tex && g.look3.z > 0.5 {
        emit += glow_look(albedo, glow_m);
    }
    let lamp = lamp_look(i.cell, i.world, n);
    let kind = select(0.0, f32((i.pbr >> 16u) & 15u) + 1.0, (i.pbr & 0x100000u) != 0u);
    let cover = select(0.0, GLOW_COVER * glow_m * glow_m, has_tex && g.look3.z > 0.5);
    o.albedo = vec4<f32>(albedo * lamp.w * (1.0 - cover), f32(i.pbr & 255u) / 255.0);
    o.emit = vec4<f32>(emit + lamp.rgb, kind + f32((i.pbr >> 8u) & 255u) / 256.0);
    o.nrm = oct_enc(nm);
    o.data = vec4<u32>(cell_bits(i.cell), bitcast<u32>(view_z(i.world)), lm_bits(i.lm), pack2x16snorm(oct_enc(n)));
    return o;
}

@fragment
fn fs_gprop(i: PropOut) -> GOut {
    let size = vec2<f32>(textureDimensions(sprite_tex, 0));
    let dx = dpdx(i.uv);
    let dy = dpdy(i.uv);
    let uv = clamp(sharp_uv(i.uv, size, dx, dy), 0.5 / size, 1.0 - 0.5 / size);
    let texel = textureSampleGrad(sprite_tex, samp, uv, dx, dy);
    let mask = textureSampleGrad(sprite_mask, samp, uv, dx, dy).r;
    if clipped(i.clip.xy) || texel.a < 0.5 {
        discard;
    }
    let dir = normalize(i.world - g.cam_pos.xyz);
    let n = normalize(vec3<f32>(-dir.x, 0.0, -dir.z) + vec3<f32>(0.0, 0.6001, 0.0));
    let lv = select(vec4<f32>(1.0), lights[min(i.light, MAX_LIGHTS - 1u)], i.light < min(MAX_LIGHTS, u32(g.look1.w)));
    let self_lit = (i.flags & PROP_SELF_LIT) != 0u && g.look3.z > 0.5;
    var o: GOut;
    o.albedo = vec4<f32>(texel.rgb, 1.0);
    o.emit = vec4<f32>(texel.rgb * select(0.0, g.look3.w * (0.2 + 0.8 * mask) * clamp(lv.w * 3.0, 0.2, 1.0), self_lit), 0.0);
    o.nrm = oct_enc(n);
    o.data = vec4<u32>(cell_bits(i.cell) | 0x100000u, bitcast<u32>(view_z(i.world)), PT_NONE, pack2x16snorm(oct_enc(n)));
    if (i.flags & PROP_BACKDROP) != 0u {
        // Planets and the like are part of the sky.
        o.emit = vec4<f32>(texel.rgb * PT_SKY_LOOK, 1.0);
        o.albedo = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        o.data = vec4<u32>(i.cell | 0x200000u, 0u, PT_NONE, 0u);
    }
    return o;
}

// ---- Composite ---------------------------------------------------------------------------------------
@group(1) @binding(1) var c_albedo: texture_2d<f32>;
@group(1) @binding(2) var c_emit: texture_2d<f32>;
@group(1) @binding(3) var c_nrm: texture_2d<f32>;
@group(1) @binding(4) var c_data: texture_2d<u32>;
@group(1) @binding(5) var c_d: texture_2d<f32>;
@group(1) @binding(6) var c_dir: texture_2d<f32>;
@group(1) @binding(7) var c_i: texture_2d<f32>;

// The light the player carries, on albedo: near things only, from beside the eye so that they have
// shape, fading smoothly to nothing. Not exposed: it stays faint however dark-adapted the eye is.
const EGO_RANGE: f32 = 5.0;
const EGO_COLOR: vec3<f32> = vec3<f32>(0.80, 0.92, 1.10);

fn ego_light(x: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let dv = pt.ego.xyz - x;
    let d2 = dot(dv, dv);
    let f = clamp(1.0 - d2 / (EGO_RANGE * EGO_RANGE), 0.0, 1.0);
    // Wrapped a little: no hard edge where a surface turns away.
    let nl = max((dot(n, dv / max(sqrt(d2), 1e-4)) + 0.2) / 1.2, 0.0);
    return EGO_COLOR * (pt.ego.w * f * f / (1.0 + 0.5 * d2) * nl);
}

// Distance haze and the background's recede, as in `shade`, on exposed colour.
fn pt_grade(c0: vec3<f32>, dist: f32) -> vec3<f32> {
    let far = g.look1.y * smoothstep(g.look4.y, g.look1.x, dist);
    var c = mix(c0, vec3<f32>(luma(c0)), g.look4.x * 0.6 * far);
    c *= mix(1.0, g.look4.z, far);
    // Haze glows only as far as there is light in it: black stays black.
    let glow = clamp(luma(c0) * 20.0, 0.0, 1.0);
    return mix(c, g.haze.rgb * (0.5 * glow), 1.0 - exp(-g.haze.a * 0.4 * dist));
}

// SL_PT_SHOW: 1 direct light, 2 bounced light, 3 radiance cache, 4 ray check (a ray from the eye
// must meet the pixel's own surface: green it does, red blocked, blue nothing, yellow elsewhere), 5 exposure.
fn pt_debug(mode: u32, d: vec3<f32>, ind: vec3<f32>, x: vec3<f32>, z: f32, ray: vec3<f32>) -> vec3<f32> {
    if mode == 5u {
        // Exposure / 8 and the mean brightness behind it.
        return vec3<f32>(pt_expo[0].x / 8.0, exp2(pt_expo[0].y), 0.0);
    }
    if mode == 1u {
        return d;
    }
    if mode == 2u {
        return ind;
    }
    let h = pt_trace(pt.cam.xyz, ray, 1000.0, pt_cell(bitcast<u32>(pt.ray0.w)).layer);
    if mode == 3u && h.prim < PT_BLOCKED {
        let c = cache_hit(h.prim, x);
        return c.direct + c.indirect;
    }
    if h.prim == PT_BLOCKED {
        return vec3<f32>(1.0, 0.0, 0.0);
    }
    if h.prim == PT_NONE {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    return select(vec3<f32>(1.0, 1.0, 0.0), vec3<f32>(0.0, 0.3, 0.0), abs(h.t - z) < 0.002 + 0.002 * z);
}

@fragment
fn fs_composite(i: BackOut) -> @location(0) vec4<f32> {
    var px = vec2<i32>(i.clip.xy);
    var gd = textureLoad(c_data, px, 0);
    if gd.x == 0u && gd.y == 0u {
        // Hairline cracks between cells would show the bright backdrop: borrow a neighbour.
        for (var k = 0; k < 4; k++) {
            let q = px + vec2<i32>(select(0, k * 2 - 1, k < 2), select(0, k * 2 - 5, k >= 2));
            let h = textureLoad(c_data, clamp(q, vec2<i32>(0), vec2<i32>(pt.size.xy) - 1), 0);
            if bitcast<f32>(h.y) > 0.0 {
                px = q;
                gd = h;
                break;
            }
        }
    }
    let emit4 = textureLoad(c_emit, px, 0);
    let emit = emit4.rgb;
    let ex = pt_expo[0].x;
    // Lamps and sky keep their looks when the eye adapts to a dark room, up to a point.
    let glow_ex = clamp(mix(1.0, ex, 0.5), 0.6, 1.25);
    let dbg = u32(g.look5.y);
    let z = bitcast<f32>(gd.y);
    let ray = pt.ray0.xyz + pt.rayx.xyz * i.clip.x + pt.rayy.xyz * i.clip.y;
    if z <= 0.0 {
        if gd.x == 0u {
            // No cell here: the level's sky, if it has one.
            if g.bright_tint.w < 0.0 || pt.sky.w < -1.5 {
                return vec4<f32>(emit, 1.0);
            }
            return vec4<f32>(pt_sky_look(normalize(ray), 0.0) * PT_SKY_LOOK * glow_ex, 1.0);
        }
        return vec4<f32>(emit * glow_ex, 1.0);
    }
    let al4 = textureLoad(c_albedo, px, 0);
    let albedo = al4.rgb;
    let ns = oct_dec2(textureLoad(c_nrm, px, 0).xy);
    let ng = oct_dec2(unpack2x16snorm(gd.w));
    let x = pt.cam.xyz + ray * z;
    let dist = length(ray) * z;
    var d = textureLoad(c_d, px, 0).rgb;
    var ind = textureLoad(c_i, px, 0).rgb + PT_AMBIENT;
    let dm = textureLoad(c_dir, px, 0).xyz;
    if pt.cam.w > 0.5 {
        return vec4<f32>(pt_debug(u32(pt.cam.w), d, ind, x, z, ray), 1.0);
    }
    // Relief: the light was gathered on the flat surface; the normal map tilts it toward or away
    // from the mean light direction.
    let dl = length(dm);
    let ldir = dm / max(dl, 1e-6);
    let focus = clamp(dl / max(luma(d), 1e-5), 0.0, 1.0);
    let rel = clamp((dot(ns, ldir) + 0.12) / (max(dot(ng, ldir), 0.0) + 0.12), 0.15, 2.2);
    d *= mix(1.0, rel, focus);
    ind *= clamp(1.0 + 0.6 * (dot(ns, normalize(ng + vec3<f32>(0.0, 0.5, 0.0))) - dot(ng, normalize(ng + vec3<f32>(0.0, 0.5, 0.0)))), 0.5, 1.3);
    var e = d + ind;
    // Stepped bands, on the filtered light only.
    if g.look0.x > 0.5 {
        let v = max(e.r, max(e.g, e.b)) * ex;
        let w = clamp(fwidth(sqrt(v)) * g.look0.x, 0.2, 0.5);
        e *= band(v, g.look0.x, w) / max(v, 1e-5);
    }
    var c = albedo * e;
    if emit4.a >= 1.0 && g.look5.x > 0.5 && dl > 0.0 {
        let kind = u32(emit4.a) - 1u;
        let metal = fract(emit4.a);
        let rough = clamp(al4.a, 0.12, 1.0);
        c *= 1.0 - 0.35 * metal;
        if kind != 5u /* organic */ {
            // Highlight of the mean light direction (GGX).
            let v = -normalize(ray);
            let h = normalize(ldir + v);
            let a2 = pow(rough, 4.0);
            let nh = max(dot(ns, h), 0.0);
            let den = nh * nh * (a2 - 1.0) + 1.0;
            let f0 = mix(vec3<f32>(0.04), albedo, metal);
            let fr = f0 + (1.0 - f0) * pow(1.0 - max(dot(v, h), 0.0), 5.0);
            let nv = max(dot(ns, v), 0.05);
            let k = min(a2 / (den * den) * 0.25 / max(nv, 0.2), 6.0);
            c += fr * (d / max(luma(d), 1e-5)) * (luma(d) * focus * k);
        }
    }
    if dbg == 1u {
        return vec4<f32>(albedo, 1.0);
    }
    // Camera fill, on what is dark only.
    let dark = clamp(1.0 - 2.5 * max(e.r, max(e.g, e.b)) * ex, 0.0, 1.0);
    let head = g.look0.z * 0.3 * dark * pow(clamp(1.0 - dist / max(g.look0.w, 1e-3), 0.0, 1.0), g.look3.x) * (0.4 + 0.6 * max(dot(ns, -normalize(ray)), 0.0));
    c = pt_grade(c * ex + albedo * (head + ego_light(x, ns)), dist);
    c += emit * glow_ex;
    return vec4<f32>(c, 1.0);
}

// Inside a liquid: it is only as bright as the light on the bottom under the eye (lava glows).
@fragment
fn fs_underwater_pt(i: BackOut) -> @location(0) vec4<f32> {
    let d = textureLoad(depth_tex, vec2<i32>(i.clip.xy), 0);
    let v = world_at(i.clip.xy, d) - g.cam_pos.xyz;
    let dir = normalize(v);
    var wd = select(length(v), 1e4, d >= SKY_TEST);
    if dir.y > 1e-4 {
        wd = min(wd, (g.look7.x - g.cam_pos.y) / dir.y);
    }
    let kind = u32(max(g.look7.y, 0.0));
    let fog = underwater_fog(wd, 0.5);
    if kind == 1u {
        return fog;
    }
    let layer = pt_cell(bitcast<u32>(pt.ray0.w)).layer;
    let h = pt_trace(pt.cam.xyz, vec3<f32>(0.0, -1.0, 0.0), 100.0, layer);
    var lit = 0.0;
    if h.prim < PT_BLOCKED && !h.sky {
        let c = cache_hit(h.prim, pt.cam.xyz - vec3<f32>(0.0, h.t, 0.0));
        lit = pt_lum(c.direct + c.indirect);
    }
    return vec4<f32>(fog.rgb * min(lit * pt_expo[0].x * 5.0, 1.2), fog.a);
}

// ---- Liquids and glass: mirror rays --------------------------------------------------------------------

fn pt_mirror(x: vec3<f32>, r: vec3<f32>, layer: u32, foot: f32) -> vec3<f32> {
    let h = pt_trace(x, r, 1000.0, layer);
    let size = f32(textureDimensions(pt_tex, 0).x);
    let lod = clamp(log2(max(foot * (1.0 + h.t) * size, 1.0)), 0.0, 6.0);
    var c = hit_look(h, x + r * h.t, r, lod);
    if h.sky {
        c *= PT_SKY_LOOK;
        // The sun's glint, a little spread by ripples.
        c += pt.sun_col.rgb * (pt.sun_dir.w * 3.0 * pow(max(dot(r, pt.sun_dir.xyz), 0.0), 600.0));
    }
    return c;
}

@fragment
fn fs_liquid_pt(i: VsOut) -> @location(0) vec4<f32> {
    let time = g.cam_pos.w;
    let to = i.world - g.cam_pos.xyz;
    let dist = max(length(to), 1e-4);
    let dir = to / dist;
    let n0 = normalize(i.normal);
    let kind = i.pbr & 15u;
    let lava = kind == 1u;
    let foot = length(dpdx(i.world)) + length(dpdy(i.world));
    if clipped(i.clip.xy) {
        discard;
    }
    if lava {
        // Molten rock lights itself: the stylised surface, exposed.
        let p = i.world.xz * 1.1;
        let t = time * 0.22;
        let n1 = vnoise(p + vec2<f32>(t * 0.42, t * 0.27));
        let n2 = vnoise(p * 1.73 + vec2<f32>(-t * 0.31, t * 0.38) + 17.0);
        let crust = 1.0 - smoothstep(0.38, 0.46, n1 * 0.6 + n2 * 0.4);
        let crack = smoothstep(0.8, 0.95, 1.0 - abs(n1 - n2) * 2.5);
        let glow = max(mix(1.0, 0.08, crust), 1.6 * crack);
        return vec4<f32>(i.color * vec3<f32>(1.6, 0.8, 0.5) * glow * 1.8 + vec3<f32>(0.3, 0.14, 0.0) * crack, 0.98);
    }
    // Ripples: two drifting noise layers, flattened where they get smaller than a pixel.
    let thick_kind = kind == 2u || kind == 3u;
    let sp = time * select(1.0, 0.4, thick_kind);
    let p = i.world.xz;
    let e = 0.05;
    let q1 = p * 3.1 + vec2<f32>(sp * 0.42, sp * 0.27);
    let q2 = p * 7.3 + vec2<f32>(-sp * 0.61, sp * 0.55) + 17.0;
    let h0 = vnoise(q1) + 0.35 * vnoise(q2);
    let hx = vnoise(q1 + vec2<f32>(e * 3.1, 0.0)) + 0.35 * vnoise(q2 + vec2<f32>(e * 7.3, 0.0));
    let hz = vnoise(q1 + vec2<f32>(0.0, e * 3.1)) + 0.35 * vnoise(q2 + vec2<f32>(0.0, e * 7.3));
    let amp = 0.016 / e / (1.0 + 6.0 * foot);
    let n = normalize(n0 + vec3<f32>((h0 - hx) * amp, 0.0, (h0 - hz) * amp));
    let ex = pt_expo[0].x;
    let cell = pt_cell(i.cell);

    let cosv = max(dot(-dir, n), 0.0);
    var fres = 0.02 + 0.98 * pow(1.0 - cosv, 5.0);
    var r = reflect(dir, n);
    if dot(r, n0) < 0.02 {
        r = normalize(r + n0 * (0.02 - dot(r, n0)));
    }
    let below = n0.y < 0.0;
    if below {
        // From underneath: total reflection beyond the critical angle.
        fres = mix(0.06, 1.0, smoothstep(0.75, 0.62, cosv));
    }
    let refl = pt_mirror(i.world + n0 * 0.002, r, cell.layer, foot / dist * 0.5);

    // The liquid's own colour, lit by what reaches the bottom under this point.
    let down = pt_trace(i.world - vec3<f32>(0.0, select(0.002, -0.002, below), 0.0), vec3<f32>(0.0, -1.0, 0.0), 100.0, cell.layer);
    var lit = vec3<f32>(0.0);
    if down.prim < PT_BLOCKED && !down.sky {
        let c = cache_hit(down.prim, i.world - vec3<f32>(0.0, down.t, 0.0));
        lit = c.direct + c.indirect;
    }
    var prm = liquid_params(kind);
    let d = textureLoad(depth_tex, vec2<i32>(i.clip.xy), 0);
    let thick = select(length(world_at(i.clip.xy, d) - i.world), 1e3, d >= SKY_TEST);
    var opac = min(1.0 - (1.0 - 0.6 * prm.y) * exp(-thick * prm.x * 0.7), 0.97);
    if below {
        opac = 0.1;
    }
    let body = i.color * (0.9 * lit + 0.15 * prm.w + ego_light(i.world, n) / ex);
    // Over what is behind: the liquid's body, then the reflection on top.
    let a = 1.0 - (1.0 - opac) * (1.0 - fres);
    var c = body * opac * (1.0 - fres) + refl * fres;
    c = pt_grade(c / max(a, 1e-3) * ex, dist);
    return vec4<f32>(c, a);
}

@fragment
fn fs_glass_pt(i: VsOut) -> @location(0) vec4<f32> {
    let to = i.world - g.cam_pos.xyz;
    let dist = max(length(to), 1e-4);
    let dir = to / dist;
    let n = normalize(i.normal);
    let layer = i.info & NO_LAYER;
    let has_tex = layer != NO_LAYER && g.look1.z > 0.5;
    let texel = textureSample(tex, samp, i.uv, i32(min(layer, textureNumLayers(tex) - 1u)));
    let foot = (length(dpdx(i.world)) + length(dpdy(i.world))) / dist * 0.5;
    if clipped(i.clip.xy) || (has_tex && texel.a < 0.02) {
        discard;
    }
    let ex = pt_expo[0].x;
    let cell = pt_cell(i.cell);
    var lit = vec3<f32>(0.0);
    if i.lm.x >= 0.0 {
        let c = cache_at(i.lm);
        lit = c.direct + c.indirect;
    }
    let albedo = select(i.color, texel.rgb, has_tex);
    let emit = i.emissive * select(vec3<f32>(1.0), texel.rgb, has_tex);
    if ((i.pbr >> 16u) & 15u) != KIND_GLASS {
        return vec4<f32>(pt_grade(albedo * (lit * ex + ego_light(i.world, n)), dist) + emit, texel.a);
    }
    // A pane: thin tint, both faces mirror (twice the usual share).
    let fres = min(0.08 + 0.92 * pow(1.0 - max(dot(-dir, n), 0.0), 5.0), 1.0);
    let refl = pt_mirror(i.world + n * 0.002, reflect(dir, n), cell.layer, foot);
    let body = select(0.10, 0.5 * texel.a, has_tex);
    let a = 1.0 - (1.0 - body) * (1.0 - fres);
    let c = (albedo * lit * body * (1.0 - fres) + refl * fres) / max(a, 1e-3);
    return vec4<f32>(pt_grade(c * ex, dist) + emit, a);
}
