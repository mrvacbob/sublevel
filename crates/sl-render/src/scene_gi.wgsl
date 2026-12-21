
// ---- Ray-traced inferred lighting: lightmap lookup, hard emitters and sun per pixel (appended
// with ray queries; see sl-render/src/gi.rs). The lightmap holds soft emitters' light, the hard
// emitters' visible fraction, sun visibility, the bounce, ambient occlusion and the measured
// ambient. Hard emitters (small, strong lamps) and the sun are evaluated per pixel and traced
// per pixel where their shadows have an edge, so cast shadows stay crisp; everything else is
// smooth.

struct GiParams {
    sun_dir: vec4<f32>,
    sun_col: vec4<f32>,
    sky: vec4<f32>,
    // x sky radiance gain, y authored light count, z atlas width, w atlas height.
    misc: vec4<f32>,
    offs: vec4<u32>,
    // x 1: band direct + indirect together (else direct only), y indirect gain, z direct gain.
    style: vec4<f32>,
    // x display exposure, y ambient occlusion on.
    post: vec4<f32>,
};

@group(3) @binding(7) var<uniform> gp: GiParams;
@group(3) @binding(8) var gi_d: texture_2d<f32>;
@group(3) @binding(9) var gi_i: texture_2d<f32>;
@group(3) @binding(10) var gi_samp: sampler;
@group(3) @binding(11) var<storage, read> gi_geo: array<vec4<f32>>;
@group(3) @binding(12) var<storage, read> gi_lists: array<u32>;
@group(3) @binding(13) var gi_x: texture_2d<f32>;
@group(3) @binding(14) var gi_a: texture_2d<f32>;

// Most hard emitters per cell (`PIXEL_MAX` in gi.rs).
const GI_PIXEL_MAX: u32 = 6u;
// Least width of a band step (band units): keeps the faint ripples of a nearly flat light field
// from drawing wandering contours, while lamp pools and shadows still step crisply.
const GI_BAND_SOFT: f32 = 0.05;
// Least light, as a share of the authored light at the same spot, and how far ambient
// occlusion takes that down (`FLOOR`, `FLOOR_AO` in gi_gpu.rs).
const GI_FLOOR: f32 = 1.0;
const GI_FLOOR_AO: f32 = 0.6;
// Ambient occlusion on the bounce light (`AO_IND` in gi_gpu.rs).
const GI_AO_IND: f32 = 1.0;
// ... and on the soft emitters (big, area-like sources: half ambient).
const GI_AO_SOFT: f32 = 0.8;
// ... and a little on the hard emitters (contact darkening under a lamp too).
const GI_AO_HARD: f32 = 0.35;
// Most saturation (1 - min / max channel) of the smooth light (soft emitters, bounce): a
// strongly coloured strip tints the room without washing it in its colour.
const GI_SAT_MAX: f32 = 0.3;

fn gi_anim(e2: vec4<f32>, e3: vec4<f32>) -> f32 {
    let lid = bitcast<u32>(e2.w);
    if lid >= u32(gp.misc.y) {
        return 1.0;
    }
    return clamp(lights[min(lid, MAX_LIGHTS - 1u)].w * e3.x, 0.0, 4.0);
}

// Unshadowed light per unit radiance from emitter `eb` at `x`, normal `n` (mirrors
// `unit_light` in gi.wgsl).
fn gi_unit(eb: u32, x: vec3<f32>, n: vec3<f32>) -> f32 {
    let e0 = gi_geo[eb];
    let e1 = gi_geo[eb + 1u];
    let e3 = gi_geo[eb + 3u];
    let q = max(length(x - e0.xyz) - e3.z, 0.0) / e0.w;
    if q >= 1.0 {
        return 0.0;
    }
    let w1 = 1.0 - q * q * q * q;
    let win = w1 * w1;
    let bits = bitcast<u32>(e1.w);
    if (bits & 15u) == 1u {
        let dv = e0.xyz - x;
        let r2 = e3.w * e3.w;
        let d2 = max(dot(dv, dv), r2);
        return win * r2 / d2 * max(dot(n, normalize(dv)), 0.0);
    }
    if dot(x - e0.xyz, e1.xyz) <= 1e-4 {
        return 0.0;
    }
    let cnt = (bits >> 4u) & 15u;
    let fv = bits >> 8u;
    var qv: array<vec3<f32>, 10>;
    var m = 0u;
    var a = gi_geo[fv + cnt - 1u].xyz - x;
    var da = dot(a, n);
    for (var i = 0u; i < cnt; i++) {
        let b = gi_geo[fv + i].xyz - x;
        let db = dot(b, n);
        if (da >= 1e-4) != (db >= 1e-4) {
            qv[m] = a + (b - a) * ((1e-4 - da) / (db - da));
            m++;
        }
        if db >= 1e-4 {
            qv[m] = b;
            m++;
        }
        a = b;
        da = db;
    }
    if m < 3u {
        return 0.0;
    }
    var s = 0.0;
    var pa = normalize(qv[0]);
    for (var i = 0u; i < m; i++) {
        let pb = normalize(qv[(i + 1u) % m]);
        let cr = cross(pa, pb);
        let l = length(cr);
        if l > 1e-7 {
            s += atan2(l, dot(pa, pb)) * dot(cr, n) / l;
        }
        pa = pb;
    }
    return win * abs(s) / (2.0 * PI);
}

// Pull a colour's saturation down to `GI_SAT_MAX`, keeping its brightest channel.
fn gi_sat_limit(c: vec3<f32>) -> vec3<f32> {
    let hi = max(c.r, max(c.g, c.b));
    let lo = min(c.r, min(c.g, c.b));
    let sat = 1.0 - lo / max(hi, 1e-6);
    if sat <= GI_SAT_MAX {
        return c;
    }
    return vec3<f32>(hi) - (vec3<f32>(hi) - c) * (GI_SAT_MAX / sat);
}

struct GiLit {
    // Banded: hard emitters and the sun.
    direct: vec3<f32>,
    // Smooth: soft emitters, bounce and measured ambient.
    indirect: vec3<f32>,
    key: vec3<f32>,
    key_i: f32,
    band_sum: bool,
    // Multiplier on the authored-light floor (ambient occlusion).
    floor_k: f32,
};

// Crisp, antialiased visibility of point `y` (four rotated-grid samples over the pixel).
fn gi_vis4(b: vec3<f32>, y: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, mask: u32) -> f32 {
    var v = 0.0;
    for (var k = 0u; k < 4u; k++) {
        let o = select(select(dx * 0.125 - dy * 0.375, -dx * 0.125 + dy * 0.375, k == 3u), select(dx * 0.375 + dy * 0.125, -dx * 0.375 - dy * 0.125, k == 1u), k < 2u);
        let p = b + o;
        let dv = y - p;
        let l = length(dv);
        v += shadow_ray(p, dv / max(l, 1e-6), l - 0.01, mask);
    }
    return 0.25 * v;
}

// `dx`, `dy`: world-space size of the pixel (derivatives of the position), for antialiased
// shadow edges.
fn gi_light(cell: u32, x: vec3<f32>, ng: vec3<f32>, nm: vec3<f32>, lm: vec2<f32>, dx: vec3<f32>, dy: vec3<f32>, shadows: bool) -> GiLit {
    var o: GiLit;
    o.key = KEY_DIR;
    o.key_i = 0.0;
    o.band_sum = gp.style.x > 0.5;
    o.floor_k = 1.0;
    if lm.x < 0.0 {
        o.direct = vec3<f32>(0.0);
        o.indirect = vec3<f32>(0.02);
        return o;
    }
    let uv = lm / gp.misc.zw;
    let d = textureSampleLevel(gi_d, gi_samp, uv, 0.0);
    let ind = textureSampleLevel(gi_i, gi_samp, uv, 0.0);
    let ex = textureSampleLevel(gi_x, gi_samp, uv, 0.0);
    let amb = textureSampleLevel(gi_a, gi_samp, uv, 0.0).rgb;
    // Contrast curve: contact darkening reads, open surfaces stay at 1 (`ao_curve` in gi_gpu.rs).
    let ao1 = clamp((ex.r - 0.2) / 0.75, 0.0, 1.0);
    let ao = select(1.0, ao1 * ao1, gp.post.y > 0.5);
    let ncell = arrayLength(&gi_lists) / 4u;
    let c = min(cell, max(ncell, 1u) - 1u);
    let first = gi_lists[c * 4u];
    let npix = min(min(gi_lists[c * 4u + 3u] >> 8u, gi_lists[c * 4u + 1u]), GI_PIXEL_MAX);
    let mask = gi_lists[c * 4u + 2u];
    // Hard emitters, exact per pixel (unshadowed, with the shading normal), times their visible
    // fraction from the lightmap; where that is partial (a shadow edge is near), traced per
    // pixel to each emitter's centre instead, so the edge is hard and antialiased.
    let vis_l = clamp((luma(ex.gba) + 1e-5) / (ind.a + 1e-5), 0.0, 1.5);
    let edge = shadows && vis_l > 0.02 && vis_l < 0.98;
    let b = x + ng * 0.004;
    var e = vec3<f32>(0.0);
    var best = 0.0;
    var key = KEY_DIR;
    for (var k = 0u; k < npix; k++) {
        let eb = gi_lists[first + k] * 4u;
        let e2 = gi_geo[eb + 2u];
        let u = gi_unit(eb, x, nm);
        if u <= 0.0 {
            continue;
        }
        var ck = e2.rgb * (u * gi_anim(e2, gi_geo[eb + 3u]));
        let ctr = gi_geo[eb].xyz;
        if edge {
            ck *= gi_vis4(b, ctr, dx, dy, mask);
        } else {
            ck *= vis_l;
        }
        e += ck;
        let m = max(ck.r, max(ck.g, ck.b));
        if m > best {
            best = m;
            key = normalize(ctr - x);
        }
    }
    let ex_k = gp.post.x;
    let aoh = 1.0 + GI_AO_HARD * (ao - 1.0);
    var direct = e * (gp.style.z * ex_k * aoh);
    var key_i = max(direct.r, max(direct.g, direct.b));
    let sd = gp.sun_dir.xyz;
    if gp.sun_dir.w > 0.5 && dot(ng, sd) > 0.0 {
        var sv = d.a;
        if shadows && sv > 0.015 && sv < 0.985 {
            // A shadow edge is near: trace the sun per pixel, four rotated-grid samples over the
            // pixel's footprint, so the edge is crisp and antialiased.
            sv = 0.25 * (shadow_ray(b + dx * 0.375 + dy * 0.125, sd, 500.0, mask) + shadow_ray(b - dx * 0.375 - dy * 0.125, sd, 500.0, mask)
                + shadow_ray(b + dx * 0.125 - dy * 0.375, sd, 500.0, mask) + shadow_ray(b - dx * 0.125 + dy * 0.375, sd, 500.0, mask));
        }
        let s = gp.sun_col.rgb * (max(dot(nm, sd), 0.0) * sv) * ex_k;
        direct += s;
        let si = max(s.r, max(s.g, s.b));
        if si > 0.5 * key_i {
            key = sd;
        }
        key_i = max(key_i, si);
    }
    o.direct = direct;
    // Soft emitters and bounce from the lightmap, ambient occlusion on the bounce and the
    // measured ambient.
    let aoi = 1.0 + GI_AO_IND * (ao - 1.0);
    let aod = 1.0 + GI_AO_SOFT * (ao - 1.0);
    o.indirect = (gi_sat_limit(d.rgb) * (gp.style.z * aod) + (gi_sat_limit(ind.rgb) * aoi + amb * ao) * gp.style.y) * ex_k;
    o.key = key;
    o.key_i = key_i;
    o.floor_k = 1.0 - GI_FLOOR_AO * (1.0 - ao);
    if gp.post.z > 0.5 {
        // Debug view (SL_GI_SHOW=ao): ambient occlusion only.
        o.direct = vec3<f32>(0.0);
        o.indirect = vec3<f32>(ao);
        o.floor_k = 0.0;
    }
    return o;
}
