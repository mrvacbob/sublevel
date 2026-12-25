// Path-traced lighting: compute passes (after pt_common.wgsl). See pt_gpu.rs for the frame order.
//
// update_cache  a few radiance-cache texels: direct light, sun, one bounce into the cache itself
//               (so bounces add up over updates)
// trace         per pixel: direct light and sun with shadow rays, one bounce ray into the cache
// temporal      reproject last frame's average, reject what belongs to other surfaces, blend
// atrous        edge-aware spatial filter, narrower as the average gets longer
// expose        automatic exposure from the filtered light

// Round to a half float up or down at random, in proportion (`r` uniform): a long average moves by
// less than half floats resolve, and plain rounding would freeze or bias it.
fn half_dither(v: vec3<f32>, r: vec3<f32>) -> vec3<f32> {
    let ulp = exp2(floor(log2(max(abs(v), vec3<f32>(6.2e-5)))) - 10.0);
    return floor(v / ulp + r) * ulp;
}

fn dither_rand() -> vec3<f32> {
    let h = pt_hash(rng_seed ^ (u32(rng_step) * 0x85EBCA6Bu));
    return vec3<f32>(vec3<u32>(h, h >> 10u, h >> 20u) & vec3<u32>(1023u)) / 1024.0;
}

// ---- Radiance cache update -----------------------------------------------------------------------
// Two vec4 per texel: (position, chart | interior bit 31), (cell, atlas index) as bits.
@group(1) @binding(0) var<storage, read> texels: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read_write> acc: array<vec4<u32>>;
// [0] largest sample count, [1] unused, then the blocks of 64 texels to update.
@group(1) @binding(2) var<storage, read> blocks: array<u32>;

const BOUNCE_MAX: f32 = 12.0;

struct Frame3 {
    t: vec3<f32>,
    b: vec3<f32>,
};

fn frame_of(n: vec3<f32>) -> Frame3 {
    let t = normalize(select(cross(n, vec3<f32>(0.0, 1.0, 0.0)), cross(n, vec3<f32>(1.0, 0.0, 0.0)), abs(n.y) > 0.9));
    return Frame3(t, cross(n, t));
}

fn cosine_dir(n: vec3<f32>) -> vec3<f32> {
    let r1 = rnd();
    let ph = 2.0 * PT_PI * rnd();
    let sr = sqrt(r1);
    let f = frame_of(n);
    return normalize(f.t * (cos(ph) * sr) + f.b * (sin(ph) * sr) + n * sqrt(max(1.0 - r1, 0.0)));
}

// Light along one bounce ray: cached light at the hit, or the sky for cells open to it (indoors
// the sky is in the light lists instead). Lights hit directly do not count: `pt_direct` has them.
fn bounce(o: vec3<f32>, d: vec3<f32>, c: PtCell) -> vec3<f32> {
    let h = pt_trace(o, d, 1000.0, c.layer);
    var l = vec3<f32>(0.0);
    if h.prim >= PT_BLOCKED {
        return l;
    }
    if h.sky {
        if (c.flags & CELL_OUTDOOR) != 0u {
            l = pt_sky_light(d);
        }
    } else {
        l = hit_diffuse(h, o + d * h.t);
    }
    return l * min(1.0, BOUNCE_MAX / max(pt_lum(l), 1e-6));
}

@compute @workgroup_size(64)
fn update_cache(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let ti = blocks[2u + wg.x] * 64u + li;
    if ti * 2u + 1u >= arrayLength(&texels) {
        return;
    }
    let t0 = texels[ti * 2u];
    let t1 = texels[ti * 2u + 1u];
    let cb = pt.offs.y + (bitcast<u32>(t0.w) & 0x7fffffffu) * 3u;
    let h = 1.0 / length(geo[cb].xyz);
    let au = geo[cb].xyz * h;
    let av = geo[cb + 1u].xyz * h;
    let idx = bitcast<u32>(t1.y);
    let old = acc[idx];
    let od = unpack4(old.x, old.y);
    let oi = unpack4(old.z, old.w);
    let n = t1.zw;
    let ng = vec3<f32>(n.x, select(0.0, n.y, abs(n.y) > 1.5), select(n.y, 0.0, abs(n.y) > 1.5));
    // Normals are packed as (x, z) for walls and (0, +-2) for floors and ceilings.
    let nn = normalize(ng);
    rng_seed = pt_hash(ti * 0x9E3779B9u + 0x632BE5ABu);
    rng_dim = 0u;
    // Updates so far (kept apart from the sample count, which stops growing).
    rng_step = oi.a;
    let jit = select(0.0, h, (bitcast<u32>(t0.w) & 0x80000000u) != 0u);
    let x = t0.xyz + au * ((rnd() - 0.5) * jit) + av * ((rnd() - 0.5) * jit);
    let c = pt_cell(bitcast<u32>(t1.x));
    let dl = pt_direct(x, nn, c, 2u);
    let direct = dl.rgb + pt_sun(x, nn, c);
    let ind = bounce(x + nn * 0.003, cosine_dir(nn), c);
    let cnt = min(od.a, f32(blocks[0]));
    let a = 1.0 / (cnt + 1.0);
    let nd = vec4<f32>(half_dither(mix(od.rgb, direct, a), dither_rand()), cnt + 1.0);
    let ni = vec4<f32>(half_dither(mix(oi.rgb, ind, a), dither_rand().zxy), select(oi.a + 1.0, 0.0, oi.a >= 1023.0));
    acc[idx] = vec4<u32>(pack4(nd), pack4(ni));
}

// ---- Pixels ----------------------------------------------------------------------------------------

@group(1) @binding(4) var g_data: texture_2d<u32>;
@group(1) @binding(6) var p_data: texture_2d<u32>;
@group(1) @binding(7) var in_d: texture_2d<f32>;
@group(1) @binding(8) var in_dir: texture_2d<f32>;
@group(1) @binding(9) var in_i: texture_2d<f32>;
@group(1) @binding(10) var h_d: texture_2d<f32>;
@group(1) @binding(11) var h_dir: texture_2d<f32>;
@group(1) @binding(12) var h_i: texture_2d<f32>;
@group(1) @binding(13) var out_d: texture_storage_2d<rgba16float, write>;
@group(1) @binding(14) var out_dir: texture_storage_2d<rgba16float, write>;
@group(1) @binding(15) var out_i: texture_storage_2d<rgba16float, write>;

fn oct_dec(e: vec2<f32>) -> vec3<f32> {
    var v = vec3<f32>(e, 1.0 - abs(e.x) - abs(e.y));
    if v.z < 0.0 {
        v = vec3<f32>((1.0 - abs(v.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), v.xy >= vec2<f32>(0.0)), v.z);
    }
    return normalize(v);
}

const DATA_CELL: u32 = 0xfffffu;
const DATA_PROP: u32 = 0x100000u;

// Only one pixel in `offs.w` (1, 2 or 4) is traced each frame, taking turns within 2x2 blocks:
// column, row of block pixel `slot`.
fn turn(px: vec2<u32>) -> bool {
    let rate = max(pt.offs.w, 1u);
    let slot = (px.x & 1u) * 2u + ((px.x ^ px.y) & 1u);
    return slot % rate == pt.size.z % rate;
}

@compute @workgroup_size(8, 8)
fn trace(@builtin(global_invocation_id) id: vec3<u32>) {
    // Compact dispatch: with turns, each invocation stands for a 1x1, 2x1 or 2x2 block.
    let rate = max(pt.offs.w, 1u);
    var gid = id.xy;
    let t = pt.size.z % rate;
    if rate == 2u {
        gid = vec2<u32>(id.x * 2u + ((id.y + t) & 1u), id.y);
    } else if rate == 4u {
        gid = id.xy * 2u + vec2<u32>(t >> 1u, (t >> 1u) ^ (t & 1u));
    }
    if gid.x >= pt.size.x || gid.y >= pt.size.y {
        return;
    }
    let px = vec2<i32>(gid);
    let g = textureLoad(g_data, px, 0);
    let z = bitcast<f32>(g.y);
    if z <= 0.0 {
        return;
    }
    var n = oct_dec(unpack2x16snorm(g.w));
    let pc = vec2<f32>(gid) + 0.5;
    let ray = pt.ray0.xyz + pt.rayx.xyz * pc.x + pt.rayy.xyz * pc.y;
    // Pull back a touch along the view ray: depth rounding must not put the point behind the wall.
    let x = pt.cam.xyz + ray * (z * 0.99995);
    let c = pt_cell(g.x & DATA_CELL);
    rng_seed = pt_hash(gid.x + gid.y * 8192u + 0x51633E2Du);
    rng_dim = 0u;
    rng_step = f32(pt.size.z / rate);
    // Sprites have no real back: light from behind counts too (a little less), or one between the
    // eye and a lamp would be a black cutout.
    var k0 = 1.0;
    if (g.x & DATA_PROP) != 0u {
        let back = (pt_hash(rng_seed ^ (u32(rng_step) >> 1u)) + u32(rng_step)) & 1u;
        k0 = select(1.2, 0.8, back == 1u);
        n = select(n, -n * vec3<f32>(1.0, -1.0, 1.0), back == 1u);
    }
    var dl = pt_direct(x, n, c, u32(pt.knobs.x));
    dl.rgb *= k0;
    let sun = pt_sun(x, n, c) * k0;
    var ind = vec3<f32>(0.0);
    let nb = max(u32(pt.knobs.y), 1u);
    for (var k = 0u; k < nb; k++) {
        ind += bounce(x + n * 0.003, cosine_dir(n), c);
    }
    textureStore(out_d, px, vec4<f32>(dl.rgb + sun, 1.0));
    textureStore(out_dir, px, vec4<f32>(dl.dir + pt.sun_dir.xyz * pt_lum(sun), 0.0));
    textureStore(out_i, px, vec4<f32>(ind / f32(nb), 1.0));
}

fn lm_of(v: u32) -> vec2<f32> {
    return vec2<f32>(f32(v & 0xffffu), f32(v >> 16u)) / 16.0;
}

@compute @workgroup_size(8, 8)
fn temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= pt.size.x || gid.y >= pt.size.y {
        return;
    }
    let px = vec2<i32>(gid.xy);
    let g = textureLoad(g_data, px, 0);
    let z = bitcast<f32>(g.y);
    if z <= 0.0 {
        textureStore(out_d, px, vec4<f32>(0.0));
        textureStore(out_dir, px, vec4<f32>(0.0));
        textureStore(out_i, px, vec4<f32>(0.0));
        return;
    }
    let rd = textureLoad(in_d, px, 0);
    let rdir = textureLoad(in_dir, px, 0);
    let ri = textureLoad(in_i, px, 0);
    let n = oct_dec(unpack2x16snorm(g.w));
    let pc = vec2<f32>(gid.xy) + 0.5;
    let x = pt.cam.xyz + (pt.ray0.xyz + pt.rayx.xyz * pc.x + pt.rayy.xyz * pc.y) * z;
    let layer = g.x >> 24u;
    let is_prop = (g.x & DATA_PROP) != 0u;

    var sd = vec4<f32>(0.0);
    var sm = vec4<f32>(0.0);
    var si = vec4<f32>(0.0);
    var sw = 0.0;
    if pt.prev_cam.w > 0.5 {
        let cp = pt.prev_view_proj * vec4<f32>(x, 1.0);
        if cp.w > 0.0 {
            let ndc = cp.xy / cp.w;
            let q = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * vec2<f32>(pt.size.xy) - 0.5;
            let qr = round(q);
            let still = max(abs(q.x - qr.x), abs(q.y - qr.y)) < 0.02;
            let b = select(floor(q), qr, still);
            let f = select(q - b, vec2<f32>(0.0), still);
            for (var k = 0; k < 4; k++) {
                let t = vec2<i32>(b) + vec2<i32>(k & 1, k >> 1);
                let w = mix(1.0 - f.x, f.x, f32(k & 1)) * mix(1.0 - f.y, f.y, f32(k >> 1));
                if w < 0.001 || t.x < 0 || t.y < 0 || t.x >= i32(pt.size.x) || t.y >= i32(pt.size.y) {
                    continue;
                }
                let pg = textureLoad(p_data, t, 0);
                let pz = bitcast<f32>(pg.y);
                if pz <= 0.0 || is_prop != ((pg.x & DATA_PROP) != 0u) {
                    continue;
                }
                let tc = vec2<f32>(t) + 0.5;
                let y = pt.prev_cam.xyz + (pt.prev_ray0.xyz + pt.prev_rayx.xyz * tc.x + pt.prev_rayy.xyz * tc.y) * pz;
                let tol = select(0.006 + 0.003 * z, 0.15, is_prop);
                if abs(dot(y - x, n)) > tol {
                    continue;
                }
                if !is_prop && dot(oct_dec(unpack2x16snorm(pg.w)), n) < 0.95 {
                    continue;
                }
                if (pg.x >> 24u) != layer {
                    continue;
                }
                sd += textureLoad(h_d, t, 0) * w;
                sm += textureLoad(h_dir, t, 0) * w;
                si += textureLoad(h_i, t, 0) * w;
                sw += w;
            }
        }
    }
    if sw > 0.05 {
        sd /= sw;
        sm /= sw;
        si /= sw;
    } else {
        // New to the screen: start from the radiance cache, as if a few samples old.
        sd = vec4<f32>(0.0);
        sm = vec4<f32>(0.0);
        si = vec4<f32>(0.0);
        if g.z != PT_NONE {
            let c = cache_at(lm_of(g.z));
            let l = pt_lum(c.direct);
            sd = vec4<f32>(c.direct, 3.0);
            sm = vec4<f32>(n * (0.5 * l), l * l * 1.5);
            si = vec4<f32>(c.indirect, 6.0);
        }
    }
    let cap = select(f32(pt.size.w), min(f32(pt.size.w), 32.0), is_prop);
    if !turn(gid.xy) {
        // Not traced this frame: keep the average.
        textureStore(out_d, px, sd);
        textureStore(out_dir, px, sm);
        textureStore(out_i, px, si);
        return;
    }
    let nd = min(sd.a, cap) + 1.0;
    let l = pt_lum(rd.rgb);
    rng_seed = pt_hash(gid.x + gid.y * 8192u + 0x2545F491u);
    rng_step = f32(pt.size.z);
    let dr = dither_rand();
    let d = half_dither(mix(sd.rgb, rd.rgb, 1.0 / nd), dr);
    let m = mix(sm, vec4<f32>(rdir.xyz, l * l), 1.0 / nd);
    let ni = min(si.a, cap) + 1.0;
    let i = vec4<f32>(half_dither(mix(si.rgb, ri.rgb, 1.0 / ni), dr.yzx), ni);
    textureStore(out_d, px, vec4<f32>(d, nd));
    textureStore(out_dir, px, m);
    textureStore(out_i, px, i);
}

// ---- Spatial filter ----------------------------------------------------------------------------------
struct Atrous {
    // Distances of the taps in pixels (every other one near, far).
    near: f32,
    far: f32,
    // 1 on the first pass: variance still to be worked out.
    first: u32,
    // Filter the light direction too (first pass only; its result stays in that texture).
    dirs: u32,
};
@group(1) @binding(16) var<uniform> at: Atrous;

// Direct light with the variance of its average.
fn load_d(q: vec2<i32>, dm: vec4<f32>) -> vec4<f32> {
    let d = textureLoad(in_d, q, 0);
    if at.first == 0u {
        return d;
    }
    let l = pt_lum(d.rgb);
    let v = max(dm.a - l * l, 0.0) / max(d.a, 1.0);
    // Few samples say little about their own variance.
    return vec4<f32>(d.rgb, max(v, l * l * 0.25 * clamp((8.0 - d.a) / 8.0, 0.0, 1.0)));
}

@compute @workgroup_size(8, 8)
fn atrous(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= pt.size.x || gid.y >= pt.size.y {
        return;
    }
    let px = vec2<i32>(gid.xy);
    let g = textureLoad(g_data, px, 0);
    let z = bitcast<f32>(g.y);
    if z <= 0.0 {
        return;
    }
    let ci = textureLoad(in_i, px, 0);
    var cdir = vec4<f32>(0.0);
    if at.dirs != 0u {
        cdir = textureLoad(in_dir, px, 0);
    }
    let cd = load_d(px, cdir);
    let n = oct_dec(unpack2x16snorm(g.w));
    let ray = pt.ray0.xyz + pt.rayx.xyz * (f32(px.x) + 0.5) + pt.rayy.xyz * (f32(px.y) + 0.5);
    let x = pt.cam.xyz + ray * z;
    let cl = pt_lum(cd.rgb);
    let sigma = 3.0 * sqrt(max(cd.a, 0.0)) + 1e-4;
    // Bounced light is smooth: filter it by age only.
    let age = clamp(32.0 / max(ci.a, 1.0), 0.0, 1.0);
    var sd = cd.rgb;
    var sv = cd.a;
    var sm = cdir;
    var wd = 1.0;
    var si = ci.rgb;
    var wi = 1.0;
    // Long averages need no filter.
    if sigma > 0.02 * cl + 2e-4 || age > 0.2 {
        let tol = 0.004 + 0.002 * z;
        // A ring of taps turned a little differently at every pixel, so no pattern shows.
        let turn0 = f32(pt_hash(gid.x + gid.y * 8192u + u32(at.near)) & 1023u) / 1024.0 * 0.7853982;
        for (var k = 0; k < 8; k++) {
            let ph = turn0 + f32(k) * 0.7853982;
            let q = px + vec2<i32>(round(vec2<f32>(cos(ph), sin(ph)) * select(at.far, at.near, (k & 1) == 0)));
            if q.x < 0 || q.y < 0 || q.x >= i32(pt.size.x) || q.y >= i32(pt.size.y) {
                continue;
            }
            let qg = textureLoad(g_data, q, 0);
            let qz = bitcast<f32>(qg.y);
            if qz <= 0.0 || (qg.x >> 24u) != (g.x >> 24u) {
                continue;
            }
            let y = pt.cam.xyz + (pt.ray0.xyz + pt.rayx.xyz * (f32(q.x) + 0.5) + pt.rayy.xyz * (f32(q.y) + 0.5)) * qz;
            if abs(dot(y - x, n)) > tol || dot(oct_dec(unpack2x16snorm(qg.w)), n) < 0.95 {
                continue;
            }
            var qdir = vec4<f32>(0.0);
            if at.dirs != 0u {
                qdir = textureLoad(in_dir, q, 0);
            }
            let qd = load_d(q, qdir);
            let w = 0.7 * exp(-abs(pt_lum(qd.rgb) - cl) / sigma);
            sd += qd.rgb * w;
            sv += qd.a * w * w;
            sm += qdir * w;
            wd += w;
            let qi = textureLoad(in_i, q, 0);
            let w2 = 0.9 * age;
            si += qi.rgb * w2;
            wi += w2;
        }
    }
    textureStore(out_d, px, vec4<f32>(sd / wd, sv / (wd * wd)));
    if at.dirs != 0u {
        textureStore(out_dir, px, sm / wd);
    }
    textureStore(out_i, px, vec4<f32>(si / wi, ci.a));
}

// ---- Exposure -----------------------------------------------------------------------------------------
@group(1) @binding(17) var g_albedo: texture_2d<f32>;
// x exposure, y mean log2 brightness.
@group(1) @binding(18) var<storage, read_write> expo: array<vec4<f32>>;
struct ExposeParams {
    // x blend toward this frame when brightening (1: jump), y key, z strength, w when darkening.
    p: vec4<f32>,
    // x least, y most, z brightest exposed highlight aimed for.
    range: vec4<f32>,
};
@group(1) @binding(19) var<uniform> ep: ExposeParams;

var<workgroup> part: array<vec3<f32>, 64>;

@compute @workgroup_size(64)
fn expose(@builtin(local_invocation_index) li: u32) {
    // 64 x 36 samples, a column each.
    var sum = 0.0;
    var wsum = 0.0;
    var hot = 0.0;
    for (var j = 0u; j < 36u; j++) {
        let f = (vec2<f32>(f32(li), f32(j)) + 0.5) / vec2<f32>(64.0, 36.0);
        let q = vec2<i32>(f * vec2<f32>(pt.size.xy));
        if bitcast<f32>(textureLoad(g_data, q, 0).y) <= 0.0 {
            continue;
        }
        // Mostly the light itself, a little of the surface colour: dark textures stay dark.
        let e = textureLoad(in_d, q, 0).rgb + textureLoad(in_i, q, 0).rgb;
        let a = textureLoad(g_albedo, q, 0).rgb;
        let l = pt_lum(e * (0.5 * a + 0.09));
        // Look at the middle of the picture more than at its edges.
        // And at what is lit more than at the dark: adapting is for the lit parts, a dark room with
        // one lamp stays dark around it.
        let w = (1.0 - 0.6 * length(f - 0.5)) * (0.03 + l / (l + 0.02));
        sum += w * log2(clamp(l, 0.0008, 1.5));
        wsum += w;
        hot += pow(min(l, 8.0), 4.0);
    }
    part[li] = vec3<f32>(sum, wsum, hot);
    workgroupBarrier();
    if li != 0u {
        return;
    }
    var all = vec3<f32>(0.0);
    for (var k = 0u; k < 64u; k++) {
        all += part[k];
    }
    let old = expo[0];
    let mean = select(old.y, all.x / max(all.y, 1e-3), all.y > 0.0);
    // The bright parts of the picture limit it: a dark surround must not push a lit wall over.
    let peak = pow(all.z / 2304.0, 0.25);
    let want = clamp(min(pow(ep.p.y / exp2(mean), ep.p.z), ep.range.z / max(peak, 1e-4)), ep.range.x, ep.range.y);
    let rate = select(ep.p.w, ep.p.x, want > old.x);
    let e = select(exp2(mix(log2(max(old.x, 1e-3)), log2(want), rate)), want, ep.p.x >= 1.0);
    expo[0] = vec4<f32>(select(e, 1.0, all.y <= 0.0 && ep.p.x >= 1.0), mean, 0.0, 0.0);
}
