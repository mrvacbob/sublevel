// Lightmap update for ray-traced inferred lighting (see sl-render/src/gi.rs).
//
// One invocation per lightmap texel. Each update: direct light from the cell's area emitters
// (exact unshadowed irradiance per emitter, visibility from shadow rays to random points on
// emitters picked by that irradiance), kept apart for the hard emitters at the head of the list
// (the scene shader evaluates those per pixel and only needs their visible fraction), sun
// visibility, and cosine-weighted bounce rays whose hits read last update's lightmap (so bounces
// add up over updates) and whose hit distances give ambient occlusion. Results go into a moving
// average per texel (rgba16f packed in u32 pairs), copied to the textures the next update and
// the scene shader sample.

enable wgpu_ray_query;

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
    // Scene shader only (scene_gi.wgsl), except w (exposure on the emitters).
    style: vec4<f32>,
    // Scene shader only: x display exposure, y ambient occlusion on (0/1).
    post: vec4<f32>,
};

struct GiFrame {
    frame: u32,
    first: u32,
    count: u32,
    // Shadow samples (emitters), bounce rays.
    ns: u32,
    nb: u32,
    // Smallest moving-average weight (f32 bits).
    alpha_min: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> P: GiParams;
@group(0) @binding(1) var<uniform> F: GiFrame;
// Four vec4 per texel: (pos, cell bits), (normal, atlas index bits), jitter u, jitter v.
@group(0) @binding(2) var<storage, read> texels: array<vec4<f32>>;
// Moving averages, rgba16f as two u32: direct (rgb soft emitters, a sun visibility), indirect
// (rgb, a unshadowed luminance of the cell's hard emitters, which the scene shader evaluates
// exactly per pixel and scales by the visible fraction) and extra (r ambient occlusion, gba
// shadowed light of the hard emitters).
@group(0) @binding(3) var<storage, read_write> acc_d: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> acc_i: array<vec2<u32>>;
// Samples taken per texel.
@group(0) @binding(14) var<storage, read_write> acc_n: array<u32>;
// Emitters (4 vec4), emitter vertices, primitives (2 vec4), charts (3 vec4).
@group(0) @binding(5) var<storage, read> geo: array<vec4<f32>>;
// Per cell (first, count, ray mask, sky), then list entries.
@group(0) @binding(6) var<storage, read> lists: array<u32>;
@group(0) @binding(7) var lm_d: texture_2d<f32>;
@group(0) @binding(8) var lm_i: texture_2d<f32>;
@group(0) @binding(9) var lm_samp: sampler;
@group(0) @binding(10) var level_as: acceleration_structure;
@group(0) @binding(11) var<uniform> lights: array<vec4<f32>, 1024>;
@group(0) @binding(12) var sky_tex: texture_2d_array<f32>;
@group(0) @binding(13) var sky_samp: sampler;
@group(0) @binding(18) var<storage, read_write> acc_x: array<vec2<u32>>;
@group(0) @binding(19) var lm_x: texture_2d<f32>;

const PI: f32 = 3.14159265;
const MAX_LIST: u32 = 64u;
// Saturation kept in sky light (`LIGHT_SATURATION` in gi.rs).
const SKY_SATURATION: f32 = 0.12;
// Bounce hits closer than this (world units) occlude.
const AO_RADIUS: f32 = 0.6;
const NO_LIGHT: u32 = 0xffffffffu;
const NO_CHART: u32 = 0xffffffffu;
const SKY_REPEATS: f32 = 4.0;
const SKY_SPAN: f32 = 1.85;

// ---- Random numbers: per-texel hash + golden-ratio sequence over updates --------------------
var<private> seed: u32;
var<private> dim: u32;
var<private> step_k: f32;

fn hash(x: u32) -> u32 {
    var v = x * 747796405u + 2891336453u;
    v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (v >> 22u) ^ v;
}

// Next dimension: Cranley-Patterson rotated additive recurrence (stratified over updates).
fn rnd() -> f32 {
    dim += 1u;
    let off = f32(hash(seed ^ (dim * 0x9E3779B9u)) >> 8u) / 16777216.0;
    let alpha = fract(f32(dim) * 0.7548776662 + 0.5698402910 * f32(dim * dim));
    return fract(off + step_k * (0.6180339887 + alpha));
}

fn lum3(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn shadow(o: vec3<f32>, d: vec3<f32>, tmax: f32, mask: u32) -> f32 {
    if tmax <= 0.002 {
        return 1.0;
    }
    var rq: ray_query;
    rayQueryInitialize(&rq, level_as, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT | RAY_FLAG_FORCE_OPAQUE, mask, 0.0005, tmax, o, d));
    loop {
        if !rayQueryProceed(&rq) {
            break;
        }
    }
    return select(1.0, 0.0, rayQueryGetCommittedIntersection(&rq).kind != RAY_QUERY_INTERSECTION_NONE);
}

// ---- Emitters ---------------------------------------------------------------------------------
// e0 (centre, range), e1 (normal, bits: kind | count << 4 | first vertex << 8),
// e2 (radiance * gain, light id bits), e3 (1 / reference intensity, area, radius, sphere radius).

fn anim_of(e2: vec4<f32>, e3: vec4<f32>) -> f32 {
    let lid = bitcast<u32>(e2.w);
    let nl = u32(P.misc.y);
    if lid == NO_LIGHT || lid >= nl {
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

// A uniformly random point on emitter `eb`, as seen from `x`.
fn emitter_point(eb: u32, x: vec3<f32>) -> vec3<f32> {
    let e0 = geo[eb];
    let e1 = geo[eb + 1u];
    let e3 = geo[eb + 3u];
    let bits = bitcast<u32>(e1.w);
    let r1 = rnd();
    let r2 = rnd();
    let r3 = rnd();
    if (bits & 15u) == 1u {
        // Disc facing x.
        let w = normalize(x - e0.xyz);
        let t = normalize(select(cross(w, vec3<f32>(0.0, 1.0, 0.0)), cross(w, vec3<f32>(1.0, 0.0, 0.0)), abs(w.y) > 0.9));
        let b = cross(w, t);
        let r = e3.w * sqrt(r1);
        let ph = 2.0 * PI * r2;
        return e0.xyz + w * e3.w + (t * cos(ph) + b * sin(ph)) * r;
    }
    let cnt = (bits >> 4u) & 15u;
    let first = bits >> 8u;
    let v0 = geo[first].xyz;
    // Pick a fan triangle by area.
    var pick = r1 * e3.y;
    var k = 1u;
    for (; k + 2u < cnt; k++) {
        let ar = 0.5 * length(cross(geo[first + k].xyz - v0, geo[first + k + 1u].xyz - v0));
        if pick < ar {
            break;
        }
        pick -= ar;
    }
    let su = sqrt(r2);
    let b1 = 1.0 - su;
    let b2 = r3 * su;
    return v0 * (1.0 - b1 - b2) + geo[first + k].xyz * b1 + geo[first + k + 1u].xyz * b2;
}

// ---- Sky and lightmap lookups ------------------------------------------------------------------

fn sky_radiance(d: vec3<f32>) -> vec3<f32> {
    let s = sky_radiance_raw(d);
    return mix(vec3<f32>(lum3(s)), s, SKY_SATURATION);
}

fn sky_radiance_raw(d: vec3<f32>) -> vec3<f32> {
    if P.sky.w < -1.5 {
        return vec3<f32>(0.0);
    }
    if P.sky.w < -0.5 {
        let up = max(d.y, 0.0);
        let c = P.sky.rgb;
        return mix(c, c * 0.35 + vec3<f32>(0.01, 0.015, 0.04), pow(up, 0.6)) * select(0.7, 1.0, d.y >= 0.0) * P.misc.x;
    }
    let az = atan2(d.x, -d.z) / (2.0 * PI) * SKY_REPEATS;
    let v = clamp(0.5 - asin(clamp(d.y, -1.0, 1.0)) / SKY_SPAN, 0.002, 0.998);
    return textureSampleLevel(sky_tex, sky_samp, vec2<f32>(az, v), i32(P.sky.w), 3.0).rgb * P.misc.x;
}

// Light leaving a surface hit at `p` (normal `hn`, primitive record `pr`): albedo times the
// lightmap there (direct, indirect, sun).
fn hit_radiance(p: vec3<f32>, pr: vec4<f32>, hn: vec3<f32>) -> vec3<f32> {
    let ch = bitcast<u32>(pr.w);
    if ch == NO_CHART {
        return vec3<f32>(0.0);
    }
    let cb = P.offs.z + ch * 3u;
    let cu = geo[cb];
    let cv = geo[cb + 1u];
    let rect = geo[cb + 2u];
    let t = clamp(vec2<f32>(dot(cu.xyz, p) + cu.w, dot(cv.xyz, p) + cv.w), rect.xy, rect.zw);
    let uv = t / P.misc.zw;
    let d = textureSampleLevel(lm_d, lm_samp, uv, 0.0);
    let ind = textureSampleLevel(lm_i, lm_samp, uv, 0.0);
    let ex = textureSampleLevel(lm_x, lm_samp, uv, 0.0);
    let sun = P.sun_col.rgb * (d.a * max(dot(hn, P.sun_dir.xyz), 0.0) * P.sun_dir.w);
    return pr.rgb * (d.rgb + ex.gba + ind.rgb + sun);
}

fn unpack4(v: vec2<u32>) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y));
}

fn pack4(c: vec4<f32>) -> vec2<u32> {
    let m = vec4<f32>(65000.0);
    let x = clamp(c, -m, m);
    return vec2<u32>(pack2x16float(x.xy), pack2x16float(x.zw));
}

@compute @workgroup_size(64)
fn update(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
    let k = gid.x + gid.y * ng.x * 64u;
    let total = P.offs.w;
    if k >= F.count || total == 0u {
        return;
    }
    let ti = (F.first + k) % total;
    let t0 = texels[ti * 4u];
    let t1 = texels[ti * 4u + 1u];
    let ju = texels[ti * 4u + 2u].xyz;
    let jv = texels[ti * 4u + 3u].xyz;
    let cell = bitcast<u32>(t0.w);
    let idx = bitcast<u32>(t1.w);
    let n = t1.xyz;
    seed = hash(ti * 0x9E3779B9u + 0x632BE5ABu);
    dim = 0u;
    step_k = f32(F.frame);

    let x = t0.xyz + ju * (rnd() - 0.5) + jv * (rnd() - 0.5);
    let o = x + n * 0.004;
    let ncell = arrayLength(&lists) / 4u;
    let ch = lists[min(cell, ncell - 1u) * 4u];
    let first = ch;
    let cnt = min(lists[min(cell, ncell - 1u) * 4u + 1u], MAX_LIST);
    let mask = lists[min(cell, ncell - 1u) * 4u + 2u];
    let npix = min(lists[min(cell, ncell - 1u) * 4u + 3u] >> 8u, cnt);

    // Direct: exact unshadowed light per emitter, visibility sampled.
    var lumk: array<f32, 64>;
    var tot = 0.0;
    var head = 0.0;
    for (var i = 0u; i < cnt; i++) {
        let eb = lists[first + i] * 4u;
        let e2 = geo[eb + 2u];
        let l = unit_light(eb, x, n) * anim_of(e2, geo[eb + 3u]) * lum3(e2.rgb);
        lumk[i] = l;
        if i < npix {
            head += l;
        } else {
            tot += l;
        }
    }
    // Hard emitters: one shadow ray each (they are small, so that is close to exact).
    var hard = vec3<f32>(0.0);
    for (var i = 0u; i < npix; i++) {
        if lumk[i] <= 0.0 {
            continue;
        }
        let eb = lists[first + i] * 4u;
        let y = emitter_point(eb, x);
        let dv = y - o;
        let dist = length(dv);
        let vis = shadow(o, dv / max(dist, 1e-6), dist - 0.003, mask);
        let e2 = geo[eb + 2u];
        hard += e2.rgb * (lumk[i] / max(lum3(e2.rgb), 1e-6)) * vis;
    }
    // Soft emitters: the strongest get one shadow ray each (no selection noise: fully lit texels
    // come out exact); one more ray samples the rest by their light.
    var direct = vec3<f32>(0.0);
    if tot > 1e-6 {
        var used0 = 0u;
        var used1 = 0u;
        let ns = max(F.ns, 1u);
        let soft = cnt - npix;
        let m = select(ns - 1u, soft, soft <= ns);
        var rest = tot;
        for (var j = 0u; j < m; j++) {
            var bi = 0u;
            var bl = -1.0;
            for (var i = npix; i < cnt; i++) {
                let bit = select(used0 & (1u << i), used1 & (1u << (i - 32u)), i >= 32u);
                if bit == 0u && lumk[i] > bl {
                    bl = lumk[i];
                    bi = i;
                }
            }
            if bl <= 0.0 {
                break;
            }
            if bi < 32u {
                used0 |= 1u << bi;
            } else {
                used1 |= 1u << (bi - 32u);
            }
            rest -= bl;
            let eb = lists[first + bi] * 4u;
            let y = emitter_point(eb, x);
            let dv = y - o;
            let dist = length(dv);
            let vis = shadow(o, dv / max(dist, 1e-6), dist - 0.003, mask);
            let e2 = geo[eb + 2u];
            direct += e2.rgb * (bl / max(lum3(e2.rgb), 1e-6)) * vis;
        }
        if soft > m && rest > 1e-3 * tot {
            var r = rnd() * rest;
            var i = npix;
            var last = npix;
            for (; i < cnt; i++) {
                let bit = select(used0 & (1u << i), used1 & (1u << (i - 32u)), i >= 32u);
                if bit != 0u {
                    continue;
                }
                last = i;
                if r < lumk[i] {
                    break;
                }
                r -= lumk[i];
            }
            let eb = lists[first + select(last, i, i < cnt)] * 4u;
            let y = emitter_point(eb, x);
            let dv = y - o;
            let dist = length(dv);
            let vis = shadow(o, dv / max(dist, 1e-6), dist - 0.003, mask);
            let e2 = geo[eb + 2u];
            direct += e2.rgb * (rest / max(lum3(e2.rgb), 1e-6)) * vis;
        }
    }

    // Sun visibility over the texel.
    var sunv = 0.0;
    if P.sun_dir.w > 0.5 && dot(n, P.sun_dir.xyz) > 0.0 {
        let a = rnd() * 2.0 * PI;
        let r = sqrt(rnd()) * 0.004;
        let sd = normalize(P.sun_dir.xyz + vec3<f32>(cos(a) * r, 0.0, sin(a) * r));
        sunv = shadow(o, sd, 500.0, mask);
    }

    // Bounce, and ambient occlusion from the bounce rays' hit distances.
    var ind = vec3<f32>(0.0);
    var ao = 0.0;
    let tb = normalize(select(cross(n, vec3<f32>(0.0, 1.0, 0.0)), cross(n, vec3<f32>(1.0, 0.0, 0.0)), abs(n.y) > 0.9));
    let bb = cross(n, tb);
    for (var b = 0u; b < F.nb; b++) {
        let r1 = rnd();
        let ph = 2.0 * PI * rnd();
        let sr = sqrt(r1);
        let d = normalize(tb * (cos(ph) * sr) + bb * (sin(ph) * sr) + n * sqrt(max(1.0 - r1, 0.0)));
        var rq: ray_query;
        rayQueryInitialize(&rq, level_as, RayDesc(RAY_FLAG_FORCE_OPAQUE, mask, 0.0005, 400.0, o, d));
        loop {
            if !rayQueryProceed(&rq) {
                break;
            }
        }
        let hit = rayQueryGetCommittedIntersection(&rq);
        var l = vec3<f32>(0.0);
        if hit.kind == RAY_QUERY_INTERSECTION_NONE {
            l = sky_radiance(d);
            ao += 1.0;
        } else {
            let k = min(hit.t / AO_RADIUS, 1.0);
            ao += k * (2.0 - k);
            let pi = P.offs.y + (hit.instance_custom_data + hit.primitive_index) * 2u;
            let pr = geo[pi];
            let hn = geo[pi + 1u].xyz;
            // Back faces (light leaking through a gap) stay dark.
            if dot(hn, d) < 0.0 {
                l = hit_radiance(o + d * hit.t, pr, hn);
            }
        }
        // Firefly clamp.
        let ll = lum3(l);
        ind += l * min(1.0, 6.0 / max(ll, 1e-6));
    }
    ind /= f32(max(F.nb, 1u));
    ao /= f32(max(F.nb, 1u));

    let old_d = unpack4(acc_d[idx]);
    let old_i = unpack4(acc_i[idx]);
    let old_x = unpack4(acc_x[idx]);
    let cnt0 = acc_n[ti];
    let a = max(1.0 / f32(cnt0 + 1u), bitcast<f32>(F.alpha_min));
    // style.w: exposure on the emitters (see `GiGpu::calibrate`); the per-pixel head stays
    // unscaled, so the scene shader's visible fraction carries it.
    acc_d[idx] = pack4(mix(old_d, vec4<f32>(direct * P.style.w, sunv), a));
    acc_i[idx] = pack4(mix(old_i, vec4<f32>(ind, head), a));
    acc_x[idx] = pack4(mix(old_x, vec4<f32>(ao, hard * P.style.w), a));
    acc_n[ti] = min(cnt0 + 1u, 1000000u);
}

// ---- Publish: a small spatial filter (within each chart) from the averages into the buffers
// copied to the lightmap textures. Takes the last bit of sampling noise out, so light bands
// drawn on top keep smooth contours.
// Chart of every atlas texel (NO_CHART: unused).
@group(0) @binding(15) var<storage, read> atlas_chart: array<u32>;
@group(0) @binding(16) var<storage, read_write> pub_d: array<vec2<u32>>;
@group(0) @binding(17) var<storage, read_write> pub_i: array<vec2<u32>>;
@group(0) @binding(20) var<storage, read_write> pub_x: array<vec2<u32>>;

@compute @workgroup_size(8, 8)
fn publish(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(P.misc.z);
    let h = u32(P.misc.w);
    if gid.x >= w || gid.y >= h {
        return;
    }
    let idx = gid.y * w + gid.x;
    let ch = atlas_chart[idx];
    if ch == NO_CHART {
        pub_d[idx] = vec2<u32>(0u);
        pub_i[idx] = vec2<u32>(0u);
        pub_x[idx] = vec2<u32>(0u);
        return;
    }
    let rect = geo[P.offs.z + ch * 3u + 2u];
    let lo = vec2<i32>(rect.xy);
    let hi = vec2<i32>(rect.zw);
    var sd = vec4<f32>(0.0);
    var si = vec4<f32>(0.0);
    var sx = vec4<f32>(0.0);
    var sw = 0.0;
    let c = vec2<i32>(gid.xy);
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            let p = c + vec2<i32>(dx, dy);
            if p.x < lo.x || p.y < lo.y || p.x > hi.x || p.y > hi.y {
                continue;
            }
            let wt = exp(-f32(dx * dx + dy * dy) / 3.0);
            let j = u32(p.y) * w + u32(p.x);
            sd += unpack4(acc_d[j]) * wt;
            si += unpack4(acc_i[j]) * wt;
            sx += unpack4(acc_x[j]) * wt;
            sw += wt;
        }
    }
    pub_d[idx] = pack4(sd / sw);
    pub_i[idx] = pack4(si / sw);
    pub_x[idx] = pack4(sx / sw);
}

