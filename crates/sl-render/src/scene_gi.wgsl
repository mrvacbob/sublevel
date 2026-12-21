
// ---- Ray-traced inferred lighting: lightmap lookup and per-pixel sun (appended with ray
// queries; see sl-render/src/gi.rs). The lightmap holds direct light from area emitters (soft
// shadows), sun visibility and the bounce; the sun is traced per pixel where its shadow has an
// edge, so cast shadows stay crisp.

struct GiParams {
    sun_dir: vec4<f32>,
    sun_col: vec4<f32>,
    sky: vec4<f32>,
    // x sky radiance gain, y authored light count, z atlas width, w atlas height.
    misc: vec4<f32>,
    offs: vec4<u32>,
    // x 1: band direct + indirect together (else direct only), y indirect gain, z direct gain.
    style: vec4<f32>,
};

@group(3) @binding(7) var<uniform> gp: GiParams;
@group(3) @binding(8) var gi_d: texture_2d<f32>;
@group(3) @binding(9) var gi_i: texture_2d<f32>;
@group(3) @binding(10) var gi_samp: sampler;
@group(3) @binding(11) var<storage, read> gi_geo: array<vec4<f32>>;
@group(3) @binding(12) var<storage, read> gi_lists: array<u32>;

const GI_PIXEL_LIST: u32 = 6u;
const GI_BAND_SOFT: f32 = 0.22;
// Least light, as a share of the authored light at the same spot.
const GI_FLOOR: f32 = 0.85;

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

struct GiLit {
    direct: vec3<f32>,
    indirect: vec3<f32>,
    key: vec3<f32>,
    key_i: f32,
    band_sum: bool,
};

// `dx`, `dy`: world-space size of the pixel (derivatives of the position), for antialiased
// sun shadow edges.
fn gi_light(cell: u32, x: vec3<f32>, ng: vec3<f32>, nm: vec3<f32>, lm: vec2<f32>, dx: vec3<f32>, dy: vec3<f32>, shadows: bool) -> GiLit {
    var o: GiLit;
    o.key = KEY_DIR;
    o.key_i = 0.0;
    o.band_sum = gp.style.x > 0.5;
    if lm.x < 0.0 {
        o.direct = vec3<f32>(0.0);
        o.indirect = vec3<f32>(0.02);
        return o;
    }
    let uv = lm / gp.misc.zw;
    let d = textureSampleLevel(gi_d, gi_samp, uv, 0.0);
    let ind = textureSampleLevel(gi_i, gi_samp, uv, 0.0);
    // Direct light from the cell's first emitters, exact per pixel (unshadowed, with the
    // shading normal), times the visible fraction the lightmap found: smooth where nothing is
    // in the way, soft shadows from the lightmap where something is.
    let ncell = arrayLength(&gi_lists) / 4u;
    let c = min(cell, max(ncell, 1u) - 1u);
    let first = gi_lists[c * 4u];
    let cnt = min(gi_lists[c * 4u + 1u], GI_PIXEL_LIST);
    let mask = gi_lists[c * 4u + 2u];
    var e = vec3<f32>(0.0);
    var best = 0.0;
    var key = KEY_DIR;
    for (var k = 0u; k < cnt; k++) {
        let eb = gi_lists[first + k] * 4u;
        let e2 = gi_geo[eb + 2u];
        let ck = e2.rgb * (gi_unit(eb, x, nm) * gi_anim(e2, gi_geo[eb + 3u]));
        e += ck;
        let m = max(ck.r, max(ck.g, ck.b));
        if m > best {
            best = m;
            key = normalize(gi_geo[eb].xyz - x);
        }
    }
    let vis = clamp((luma(d.rgb) + 1e-4) / (ind.a + 1e-4), 0.0, 2.0);
    var direct = e * vis * gp.style.z;
    var key_i = max(direct.r, max(direct.g, direct.b));
    let sd = gp.sun_dir.xyz;
    if gp.sun_dir.w > 0.5 && dot(ng, sd) > 0.0 {
        var sv = d.a;
        if shadows && sv > 0.015 && sv < 0.985 {
            // A shadow edge is near: trace the sun per pixel, four rotated-grid samples over the
            // pixel's footprint, so the edge is crisp and antialiased.
            let b = x + ng * 0.004;
            sv = 0.25 * (shadow_ray(b + dx * 0.375 + dy * 0.125, sd, 500.0, mask) + shadow_ray(b - dx * 0.375 - dy * 0.125, sd, 500.0, mask)
                + shadow_ray(b + dx * 0.125 - dy * 0.375, sd, 500.0, mask) + shadow_ray(b - dx * 0.125 + dy * 0.375, sd, 500.0, mask));
        }
        let s = gp.sun_col.rgb * (max(dot(nm, sd), 0.0) * sv);
        direct += s;
        let si = max(s.r, max(s.g, s.b));
        if si > 0.5 * key_i {
            key = sd;
        }
        key_i = max(key_i, si);
    }
    o.direct = direct;
    o.indirect = ind.rgb * gp.style.y;
    o.key = key;
    o.key_i = key_i;
    return o;
}
