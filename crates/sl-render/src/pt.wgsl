// Path-traced lighting: compute passes (after pt_common.wgsl). See pt_gpu.rs for the frame order.
//
// update_cache  a few radiance-cache texels: direct light, sun, one bounce into the cache itself
//               (so bounces add up over updates)
// trace         per pixel: direct light and sun with shadow rays, one bounce ray into the cache
// temporal      reproject last frame's average, reject what belongs to other surfaces, blend
// atrous        edge-aware spatial filter, narrower as the average gets longer
// expose        automatic exposure from the filtered light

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
            l = pt_sky_look(d, 4.0) * pt.misc.x;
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
    let nd = vec4<f32>(mix(od.rgb, direct, a), cnt + 1.0);
    let ni = vec4<f32>(mix(oi.rgb, ind, a), select(oi.a + 1.0, 0.0, oi.a >= 1023.0));
    acc[idx] = vec4<u32>(pack4(nd), pack4(ni));
}

// ---- Pixels ----------------------------------------------------------------------------------------

@group(1) @binding(3) var g_nrm: texture_2d<f32>;
@group(1) @binding(4) var g_data: texture_2d<u32>;
@group(1) @binding(5) var p_nrm: texture_2d<f32>;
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

@compute @workgroup_size(8, 8)
fn trace(@builtin(global_invocation_id) gid: vec3<u32>) {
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
    let n = oct_dec(textureLoad(g_nrm, px, 0).zw);
    let pc = vec2<f32>(gid.xy) + 0.5;
    let ray = pt.ray0.xyz + pt.rayx.xyz * pc.x + pt.rayy.xyz * pc.y;
    // Pull back a touch along the view ray: depth rounding must not put the point behind the wall.
    let x = pt.cam.xyz + ray * (z * 0.99995);
    let c = pt_cell(g.x & DATA_CELL);
    rng_seed = pt_hash(gid.x + gid.y * 8192u + 0x51633E2Du);
    rng_dim = 0u;
    rng_step = f32(pt.size.z);
    let dl = pt_direct(x, n, c, u32(pt.knobs.x));
    let sun = pt_sun(x, n, c);
    let direct = dl.rgb + sun;
    let dir = dl.dir + pt.sun_dir.xyz * pt_lum(sun);
    var ind = vec4<f32>(0.0);
    let rate = max(pt.offs.w, 1u);
    // One pixel in `rate` per frame, in 2x2 blocks.
    let slot = ((gid.x & 1u) + (gid.y & 1u) * 2u) ^ ((gid.x >> 1u) & 1u);
    if (slot * rate) / 4u == (pt.size.z * 3u) % rate {
        rng_dim = 40u;
        rng_step = f32(pt.size.z / rate);
        let nb = max(u32(pt.knobs.y), 1u);
        for (var k = 0u; k < nb; k++) {
            ind += vec4<f32>(bounce(x + n * 0.003, cosine_dir(n), c), 1.0);
        }
        ind /= f32(nb);
    }
    textureStore(out_d, px, vec4<f32>(direct, 1.0));
    textureStore(out_dir, px, vec4<f32>(dir, 0.0));
    textureStore(out_i, px, ind);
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
    let n = oct_dec(textureLoad(g_nrm, px, 0).zw);
    let pc = vec2<f32>(gid.xy) + 0.5;
    let x = pt.cam.xyz + (pt.ray0.xyz + pt.rayx.xyz * pc.x + pt.rayy.xyz * pc.y) * z;
    let layer = pt_cell(g.x & DATA_CELL).layer;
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
                if !is_prop && dot(oct_dec(textureLoad(p_nrm, t, 0).zw), n) < 0.95 {
                    continue;
                }
                if pt_cell(pg.x & DATA_CELL).layer != layer {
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
            sm = vec4<f32>(rdir.xyz / max(pt_lum(rd.rgb), 1e-6) * l, l * l * 1.5);
            si = vec4<f32>(c.indirect, 6.0);
        }
    }
    let cap = select(f32(pt.size.w), min(f32(pt.size.w), 32.0), is_prop);
    let nd = min(sd.a, cap) + 1.0;
    let l = pt_lum(rd.rgb);
    let d = mix(sd.rgb, rd.rgb, 1.0 / nd);
    let m = mix(sm, vec4<f32>(rdir.xyz, l * l), 1.0 / nd);
    var i = si;
    if ri.a > 0.0 {
        let ni = min(si.a, cap) + 1.0;
        i = vec4<f32>(mix(si.rgb, ri.rgb, 1.0 / ni), ni);
    }
    textureStore(out_d, px, vec4<f32>(d, nd));
    textureStore(out_dir, px, m);
    textureStore(out_i, px, i);
}

// ---- Spatial filter ----------------------------------------------------------------------------------
struct Atrous {
    // Tap distance in pixels, 1 on the first pass (variance still to be worked out).
    step: i32,
    first: u32,
    _a: u32,
    _b: u32,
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
    let cdir = textureLoad(in_dir, px, 0);
    let ci = textureLoad(in_i, px, 0);
    let cd = load_d(px, cdir);
    if z <= 0.0 {
        textureStore(out_d, px, vec4<f32>(0.0));
        textureStore(out_dir, px, vec4<f32>(0.0));
        textureStore(out_i, px, vec4<f32>(0.0));
        return;
    }
    let n = oct_dec(textureLoad(g_nrm, px, 0).zw);
    let ray = pt.ray0.xyz + pt.rayx.xyz * (f32(px.x) + 0.5) + pt.rayy.xyz * (f32(px.y) + 0.5);
    let x = pt.cam.xyz + ray * z;
    let layer = pt_cell(g.x & DATA_CELL).layer;
    let cl = pt_lum(cd.rgb);
    // Variance is noisy itself: use the largest nearby estimate in the first pass.
    let sigma = 3.0 * sqrt(max(cd.a, 0.0)) + 1e-4;
    var sd = cd.rgb * 0.25;
    var sv = cd.a * 0.0625;
    var sm = cdir * 0.25;
    var wd = 0.25;
    // Indirect light is smooth: filter it by age only.
    var si = ci.rgb * 0.25;
    var wi = 0.25;
    let age = clamp(48.0 / max(ci.a, 1.0), 0.0, 1.0);
    let tol = 0.004 + 0.002 * z;
    for (var k = 0; k < 9; k++) {
        let o = vec2<i32>(k % 3 - 1, k / 3 - 1);
        if o.x == 0 && o.y == 0 {
            continue;
        }
        let q = px + o * at.step;
        if q.x < 0 || q.y < 0 || q.x >= i32(pt.size.x) || q.y >= i32(pt.size.y) {
            continue;
        }
        let qg = textureLoad(g_data, q, 0);
        let qz = bitcast<f32>(qg.y);
        if qz <= 0.0 {
            continue;
        }
        let y = pt.cam.xyz + (pt.ray0.xyz + pt.rayx.xyz * (f32(q.x) + 0.5) + pt.rayy.xyz * (f32(q.y) + 0.5)) * qz;
        if abs(dot(y - x, n)) > tol || dot(oct_dec(textureLoad(g_nrm, q, 0).zw), n) < 0.95 || pt_cell(qg.x & DATA_CELL).layer != layer {
            continue;
        }
        let kw = select(0.125, 0.0625, o.x != 0 && o.y != 0);
        let qdir = textureLoad(in_dir, q, 0);
        let qd = load_d(q, qdir);
        let w = kw * exp(-abs(pt_lum(qd.rgb) - cl) / sigma);
        sd += qd.rgb * w;
        sv += qd.a * w * w;
        sm += qdir * w;
        wd += w;
        let qi = textureLoad(in_i, q, 0);
        // Pixels without samples yet do not count.
        let w2 = kw * age * clamp(qi.a, 0.0, 1.0);
        si += qi.rgb * w2;
        wi += w2;
    }
    textureStore(out_d, px, vec4<f32>(sd / wd, sv / (wd * wd)));
    textureStore(out_dir, px, sm / wd);
    textureStore(out_i, px, vec4<f32>(si / wi, ci.a));
}

// ---- Exposure -----------------------------------------------------------------------------------------
@group(1) @binding(17) var g_albedo: texture_2d<f32>;
// x exposure, y mean log2 brightness.
@group(1) @binding(18) var<storage, read_write> expo: array<vec4<f32>>;
struct ExposeParams {
    // x blend toward this frame (1: jump), y key, z strength, w unused.
    p: vec4<f32>,
    // x least, y most.
    range: vec4<f32>,
};
@group(1) @binding(19) var<uniform> ep: ExposeParams;

@compute @workgroup_size(1)
fn expose() {
    var sum = 0.0;
    var wsum = 0.0;
    for (var j = 0u; j < 36u; j++) {
        for (var i = 0u; i < 64u; i++) {
            let f = (vec2<f32>(f32(i), f32(j)) + 0.5) / vec2<f32>(64.0, 36.0);
            let q = vec2<i32>(f * vec2<f32>(pt.size.xy));
            if bitcast<f32>(textureLoad(g_data, q, 0).y) <= 0.0 {
                continue;
            }
            // Mostly the light itself, a little of the surface colour: dark textures stay dark.
            let e = textureLoad(in_d, q, 0).rgb + textureLoad(in_i, q, 0).rgb;
            let a = textureLoad(g_albedo, q, 0).rgb;
            let l = pt_lum(e * (0.5 * a + 0.09));
            // Look at the middle of the picture more than at its edges.
            let w = 1.0 - 0.6 * length(f - 0.5);
            sum += w * log2(clamp(l, 0.0008, 1.5));
            wsum += w;
        }
    }
    let old = expo[0];
    let mean = select(old.y, sum / max(wsum, 1e-3), wsum > 0.0);
    let want = clamp(pow(ep.p.y / exp2(mean), ep.p.z), ep.range.x, ep.range.y);
    let e = select(exp2(mix(log2(max(old.x, 1e-3)), log2(want), ep.p.x)), want, ep.p.x >= 1.0);
    expo[0] = vec4<f32>(select(e, 1.0, wsum <= 0.0 && ep.p.x >= 1.0), mean, 0.0, 0.0);
}
