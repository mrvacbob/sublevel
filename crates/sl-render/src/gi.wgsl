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

@group(0) @binding(0) var<uniform> gp: GiParams;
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
// Per cell (first, count, ray mask, sky | hard count << 8), then list entries.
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

const MAX_LIST: u32 = 64u;
// Saturation kept in sky light.
const SKY_SATURATION: f32 = 0.12;
// Bounce hits closer than this (world units) occlude.
const AO_RADIUS: f32 = 0.8;
const NO_CHART: u32 = 0xffffffffu;

// ---- Random numbers: per-texel hash + golden-ratio sequence over updates --------------------
var<private> seed: u32;
var<private> dim: u32;
var<private> step_k: f32;

// Next dimension: Cranley-Patterson rotated additive recurrence (stratified over updates).
fn rnd() -> f32 {
    dim += 1u;
    let off = f32(hash(seed ^ (dim * 0x9E3779B9u)) >> 8u) / 16777216.0;
    let alpha = fract(f32(dim) * 0.7548776662 + 0.5698402910 * f32(dim * dim));
    return fract(off + step_k * (0.6180339887 + alpha));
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
        let t = tangent_of(w);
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

// Light of luminance `l` in the colour of emitter `eb`, if one shadow ray from `o` to a random
// point on it (as seen from `x`) gets through.
fn sampled_light(eb: u32, x: vec3<f32>, o: vec3<f32>, l: f32, mask: u32) -> vec3<f32> {
    let dv = emitter_point(eb, x) - o;
    let dist = length(dv);
    let vis = shadow(o, dv / max(dist, 1e-6), dist - 0.003, mask);
    let color = geo[eb + 2u].rgb;
    return color * (l / max(luma(color), 1e-6)) * vis;
}

// ---- Sky and lightmap lookups ------------------------------------------------------------------

fn sky_radiance(d: vec3<f32>) -> vec3<f32> {
    let s = sky_radiance_raw(d);
    return mix(vec3<f32>(luma(s)), s, SKY_SATURATION);
}

fn sky_radiance_raw(d: vec3<f32>) -> vec3<f32> {
    if gp.sky.w < -1.5 {
        return vec3<f32>(0.0);
    }
    if gp.sky.w < -0.5 {
        return sky_gradient(gp.sky.rgb, d) * gp.misc.x;
    }
    let uv = sky_image_uv(d);
    return textureSampleLevel(sky_tex, sky_samp, vec2<f32>(uv.x, clamp(uv.y, 0.002, 0.998)), i32(gp.sky.w), 3.0).rgb * gp.misc.x;
}

// Light leaving a surface hit at `p` (normal `hn`, primitive record `pr`): albedo times the
// lightmap there (direct, indirect, sun).
fn hit_radiance(p: vec3<f32>, pr: vec4<f32>, hn: vec3<f32>) -> vec3<f32> {
    let ch = bitcast<u32>(pr.w);
    if ch == NO_CHART {
        return vec3<f32>(0.0);
    }
    let cb = gp.offs.z + ch * 3u;
    let cu = geo[cb];
    let cv = geo[cb + 1u];
    let rect = geo[cb + 2u];
    let t = clamp(vec2<f32>(dot(cu.xyz, p) + cu.w, dot(cv.xyz, p) + cv.w), rect.xy, rect.zw);
    let uv = t / gp.misc.zw;
    let d = textureSampleLevel(lm_d, lm_samp, uv, 0.0);
    let ind = textureSampleLevel(lm_i, lm_samp, uv, 0.0);
    let ex = textureSampleLevel(lm_x, lm_samp, uv, 0.0);
    let sun = gp.sun_col.rgb * (d.a * max(dot(hn, gp.sun_dir.xyz), 0.0) * gp.sun_dir.w);
    return pr.rgb * (d.rgb + ex.gba + ind.rgb + sun);
}

@compute @workgroup_size(64)
fn update(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
    let k = gid.x + gid.y * ng.x * 64u;
    let total = gp.offs.w;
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
    let cl = min(cell, ncell - 1u) * 4u;
    let first = lists[cl];
    let cnt = min(lists[cl + 1u], MAX_LIST);
    let mask = lists[cl + 2u];
    let npix = min(lists[cl + 3u] >> 8u, cnt);

    // Direct: exact unshadowed light per emitter, visibility sampled.
    var lumk: array<f32, MAX_LIST>;
    var tot = 0.0;
    var head = 0.0;
    for (var i = 0u; i < cnt; i++) {
        let eb = lists[first + i] * 4u;
        let e2 = geo[eb + 2u];
        let l = unit_light(eb, x, n) * emitter_anim(e2, geo[eb + 3u]) * luma(e2.rgb);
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
        if lumk[i] > 0.0 {
            hard += sampled_light(lists[first + i] * 4u, x, o, lumk[i], mask);
        }
    }
    // Soft emitters: the strongest get one shadow ray each (no selection noise: fully lit texels
    // come out exact) and are marked done (-1); one more ray samples the rest by their light.
    var direct = vec3<f32>(0.0);
    if tot > 1e-6 {
        let ns = max(F.ns, 1u);
        let soft = cnt - npix;
        let m = select(ns - 1u, soft, soft <= ns);
        var rest = tot;
        for (var j = 0u; j < m; j++) {
            var bi = 0u;
            var bl = -1.0;
            for (var i = npix; i < cnt; i++) {
                if lumk[i] > bl {
                    bl = lumk[i];
                    bi = i;
                }
            }
            if bl <= 0.0 {
                break;
            }
            lumk[bi] = -1.0;
            rest -= bl;
            direct += sampled_light(lists[first + bi] * 4u, x, o, bl, mask);
        }
        if soft > m && rest > 1e-3 * tot {
            var r = rnd() * rest;
            var i = npix;
            var last = npix;
            for (; i < cnt; i++) {
                if lumk[i] < 0.0 {
                    continue;
                }
                last = i;
                if r < lumk[i] {
                    break;
                }
                r -= lumk[i];
            }
            direct += sampled_light(lists[first + select(last, i, i < cnt)] * 4u, x, o, rest, mask);
        }
    }

    // Sun visibility over the texel.
    var sunv = 0.0;
    if gp.sun_dir.w > 0.5 && dot(n, gp.sun_dir.xyz) > 0.0 {
        let a = rnd() * 2.0 * PI;
        let r = sqrt(rnd()) * 0.004;
        let sd = normalize(gp.sun_dir.xyz + vec3<f32>(cos(a) * r, 0.0, sin(a) * r));
        sunv = shadow(o, sd, 500.0, mask);
    }

    // Bounce, and ambient occlusion from the bounce rays' hit distances.
    var ind = vec3<f32>(0.0);
    var ao = 0.0;
    let tb = tangent_of(n);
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
            ao += min(hit.t / AO_RADIUS, 1.0);
            let pi = gp.offs.y + (hit.instance_custom_data + hit.primitive_index) * 2u;
            let pr = geo[pi];
            let hn = geo[pi + 1u].xyz;
            // Back faces (light leaking through a gap) stay dark.
            if dot(hn, d) < 0.0 {
                l = hit_radiance(o + d * hit.t, pr, hn);
            }
        }
        // Firefly clamp.
        let ll = luma(l);
        ind += l * min(1.0, 6.0 / max(ll, 1e-6));
    }
    ind /= f32(max(F.nb, 1u));
    ao /= f32(max(F.nb, 1u));

    let old_d = unpack4(acc_d[idx]);
    let old_i = unpack4(acc_i[idx]);
    let old_x = unpack4(acc_x[idx]);
    let cnt0 = acc_n[ti];
    let a = max(1.0 / f32(cnt0 + 1u), bitcast<f32>(F.alpha_min));
    // style.w: exposure on the emitters (see `GiGpu::calibrate_gain`); the per-pixel head stays
    // unscaled, so the scene shader's visible fraction carries it.
    acc_d[idx] = pack4(mix(old_d, vec4<f32>(direct * gp.style.w, sunv), a));
    acc_i[idx] = pack4(mix(old_i, vec4<f32>(ind, head), a));
    acc_x[idx] = pack4(mix(old_x, vec4<f32>(ao, hard * gp.style.w), a));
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
    let w = u32(gp.misc.z);
    let h = u32(gp.misc.w);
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
    let rect = geo[gp.offs.z + ch * 3u + 2u];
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
