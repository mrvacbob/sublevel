// Ray-traced inferred lighting: what the lightmap update (gi.wgsl) and the scene shader (appended with
// scene_gi.wgsl) share. Both declare `gp` (GiParams), `geo` (emitters and so on) and `lights`.

struct GiParams {
    // xyz toward the sun, w 1 when the level has one.
    sun_dir: vec4<f32>,
    // rgb sun colour times its strength.
    sun_col: vec4<f32>,
    // rgb untextured sky colour, w sky texture layer (>= 0), -1 untextured sky, -2 no sky.
    sky: vec4<f32>,
    // x sky radiance gain, y authored light count, z atlas width, w atlas height.
    misc: vec4<f32>,
    // x emitter vertex base, y primitive base, z chart base (vec4 offsets into `geo`), w texels.
    offs: vec4<u32>,
    // Scene shader only: x 1: band direct + indirect together (else direct only), y indirect gain,
    // z direct gain. w exposure on the emitters (update only).
    style: vec4<f32>,
    // Scene shader only: x display exposure, y ambient occlusion on (0/1), z show it (debug).
    post: vec4<f32>,
};

// ---- Emitters ---------------------------------------------------------------------------------
// e0 (centre, range), e1 (normal, bits: kind | count << 4 | first vertex << 8),
// e2 (radiance * gain, light id bits), e3 (1 / reference intensity, area, radius, sphere radius).

// Animation of an emitter: its light now, relative to the reference it was fitted for.
fn emitter_anim(e2: vec4<f32>, e3: vec4<f32>) -> f32 {
    let lid = bitcast<u32>(e2.w);
    if lid >= u32(gp.misc.y) {
        return 1.0;
    }
    return clamp(lights[min(lid, 1023u)].w * e3.x, 0.0, 4.0);
}

// Unshadowed light per unit radiance (mirrors gi::unit_light).
fn unit_light(eb: u32, x: vec3<f32>, n: vec3<f32>) -> f32 {
    let e0 = geo[eb];
    let e1 = geo[eb + 1u];
    let e3 = geo[eb + 3u];
    let q = max(length(x - e0.xyz) - e3.z, 0.0) / e0.w;
    if q >= 1.0 {
        return 0.0;
    }
    let w1 = 1.0 - q * q * q * q;
    let win = w1 * w1;
    let bits = bitcast<u32>(e1.w);
    if (bits & 15u) == 1u {
        let d = e0.xyz - x;
        let r2 = e3.w * e3.w;
        let d2 = max(dot(d, d), r2);
        return win * r2 / d2 * max(dot(n, normalize(d)), 0.0);
    }
    if dot(x - e0.xyz, e1.xyz) <= 1e-4 {
        return 0.0;
    }
    let cnt = (bits >> 4u) & 15u;
    let first = bits >> 8u;
    // Clip to the horizon, then Lambert's formula.
    var qv: array<vec3<f32>, 10>;
    var m = 0u;
    var a = geo[first + cnt - 1u].xyz - x;
    var da = dot(a, n);
    for (var i = 0u; i < cnt; i++) {
        let b = geo[first + i].xyz - x;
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
        let c = cross(pa, pb);
        let l = length(c);
        if l > 1e-7 {
            s += atan2(l, dot(pa, pb)) * dot(c, n) / l;
        }
        pa = pb;
    }
    return win * abs(s) / (2.0 * PI);
}

