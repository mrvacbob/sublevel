// Path-traced lighting: data and functions shared by the compute passes (pt.wgsl) and the raster
// passes (pt_scene.wgsl). `PTG` is replaced by the bind group number. See pt.rs and pt_gpu.rs.

struct Pt {
    prev_view_proj: mat4x4<f32>,
    // World position of a pixel at view depth z: cam + (ray0 + x * rayx + y * rayy) * z, with x, y
    // the pixel centre in pixels.
    cam: vec4<f32>,
    ray0: vec4<f32>,
    rayx: vec4<f32>,
    rayy: vec4<f32>,
    // Last frame's camera (w: 1 when history is usable).
    prev_cam: vec4<f32>,
    prev_ray0: vec4<f32>,
    prev_rayx: vec4<f32>,
    prev_rayy: vec4<f32>,
    // Width, height, frame number, history cap (frames).
    size: vec4<u32>,
    // Toward the sun; w 1 when there is one.
    sun_dir: vec4<f32>,
    // Sun light on a surface facing it; w the sun's angular radius.
    sun_col: vec4<f32>,
    // Untextured sky colour; w panorama layer (>= 0), -1 untextured, -2 no sky.
    sky: vec4<f32>,
    // x sky radiance gain, y authored light count, zw cache atlas size.
    misc: vec4<f32>,
    // x primitive base, y chart base (vec4 offsets into `geo`), z 1 when portals switch layers,
    // w tracing rate (1: every pixel every frame, 2, 4: one pixel in that many).
    offs: vec4<u32>,
    // x direct samples, y unused, z sky panorama is in `tex` (0) or `sky_tex` (1), w time.
    knobs: vec4<f32>,
    // x glow gain, y textures on, z glow on, w bounce saturation.
    knobs2: vec4<f32>,
    // Starlight added to the sky's own radiance (before the gain); w 1 when skies light the level.
    star: vec4<f32>,
    // Light the player carries: position, strength (0: off).
    ego: vec4<f32>,
};

@group(PTG) @binding(20) var<uniform> pt: Pt;
@group(PTG) @binding(21) var pt_as: acceleration_structure;
// Lights (4 vec4), light vertices, primitives (5 vec4), charts (3 vec4).
//   light: (centre, shadow radius) (normal, kind | vertex count << 4 | first vertex << 8)
//          (radiance, authored light) (1 / reference intensity (negative: animated), area, bounding radius, ball radius);
//          kind 0 polygon, 1 ball, 2 sky polygon
//   primitive: (mean albedo, chart) (normal, cell) (du/dp, u at the origin) (dv/dp, v at the
//          origin) (emissive, vertex info bits or portal bit 31 | target layer << 28)
//   chart: (u axis / texel, offset) (v axis / texel, offset) (texel centre bounds)
@group(PTG) @binding(22) var<storage, read> geo: array<vec4<f32>>;
// Per cell (first entry, count, layer | flags << 8, lamp light), then light list entries.
@group(PTG) @binding(23) var<storage, read> pt_cells: array<u32>;
// Radiance cache: irradiance per texel, (direct, indirect) as two rgba16f each.
@group(PTG) @binding(24) var<storage, read> cache: array<vec4<u32>>;
@group(PTG) @binding(25) var<uniform> pt_lights: array<vec4<f32>, 1024>;
@group(PTG) @binding(26) var pt_tex: texture_2d_array<f32>;
@group(PTG) @binding(27) var pt_glow: texture_2d_array<f32>;
@group(PTG) @binding(28) var pt_sky: texture_2d_array<f32>;
@group(PTG) @binding(29) var pt_samp: sampler;

const PT_PI: f32 = 3.14159265;
const PT_NONE: u32 = 0xffffffffu;
const PT_BLOCKED: u32 = 0xfffffffeu;
const PT_SKY_REPEATS: f32 = 4.0;
const PT_SKY_SPAN: f32 = 1.85;
const CELL_OUTDOOR: u32 = 1u;
const CELL_SUN: u32 = 2u;
// How bright an invented lamp looks, as a share of the light it casts (it would clip to flat white).
const LAMP_LOOK: f32 = 5.0;
// Light of one source on a surface levels off toward this ("lit" units): a wall right behind a
// lamp is about as bright as the lamp looks, not hundreds of times the room. (`LIGHT_CAP` in pt.rs)
const LIGHT_CAP: f32 = 5.0;

const BOUNCE_LIFT: f32 = 0.65;
// First word of the G-buffer's data: cell in the low bits, flags, ray layer from bit 24.
const DATA_CELL: u32 = 0xfffffu;
const DATA_PROP: u32 = 0x100000u;
const DATA_SKY: u32 = 0x200000u;

fn pt_lum(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn pt_max3(c: vec3<f32>) -> f32 {
    return max(c.r, max(c.g, c.b));
}

// View ray through `p` (pixels), scaled to unit view depth.
fn pixel_ray(p: vec2<f32>) -> vec3<f32> {
    return pt.ray0.xyz + pt.rayx.xyz * p.x + pt.rayy.xyz * p.y;
}

fn oct_dec(e: vec2<f32>) -> vec3<f32> {
    var v = vec3<f32>(e, 1.0 - abs(e.x) - abs(e.y));
    if v.z < 0.0 {
        v = vec3<f32>((1.0 - abs(v.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), v.xy >= vec2<f32>(0.0)), v.z);
    }
    return normalize(v);
}

struct Frame3 {
    t: vec3<f32>,
    b: vec3<f32>,
};

// Two directions perpendicular to `n` and each other.
fn frame_of(n: vec3<f32>) -> Frame3 {
    let t = normalize(select(cross(n, vec3<f32>(0.0, 1.0, 0.0)), cross(n, vec3<f32>(1.0, 0.0, 0.0)), abs(n.y) > 0.9));
    return Frame3(t, cross(n, t));
}

struct PtCell {
    first: u32,
    count: u32,
    layer: u32,
    flags: u32,
    lamp: u32,
};

fn pt_cell(c: u32) -> PtCell {
    let n = pt_cells[0] / 4u;
    let b = min(c, max(n, 1u) - 1u) * 4u;
    let lf = pt_cells[b + 2u];
    return PtCell(pt_cells[b], pt_cells[b + 1u], lf & 255u, lf >> 8u, pt_cells[b + 3u]);
}

// ---- Random numbers: per pixel and dimension a shuffled, scrambled base-2 sequence over frames ----
var<private> rng_seed: u32;
var<private> rng_dim: u32;
var<private> rng_step: f32;

fn pt_hash(x: u32) -> u32 {
    var v = x * 747796405u + 2891336453u;
    v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (v >> 22u) ^ v;
}

// Nested uniform scramble of the reversed bits (Laine and Karras).
fn scramble(v: u32, seed: u32) -> u32 {
    var x = v ^ (v * 0x3d20adeau);
    x += seed;
    x *= (seed >> 16u) | 1u;
    x ^= x * 0x05526c56u;
    x ^= x * 0x53a22864u;
    return x;
}

fn rnd() -> f32 {
    rng_dim += 1u;
    let s = pt_hash(rng_seed ^ (rng_dim * 0x9E3779B9u));
    let v = scramble(reverseBits(u32(rng_step)), s);
    return f32(reverseBits(scramble(reverseBits(v), pt_hash(s))) >> 8u) / 16777216.0;
}

// ---- Rays --------------------------------------------------------------------------------------

struct PtHit {
    // Primitive record (index into `geo`), PT_NONE: nothing within reach, PT_BLOCKED: nothing to see.
    prim: u32,
    t: f32,
    sky: bool,
};

fn pt_query(flags: u32, o: vec3<f32>, d: vec3<f32>, t0: f32, t1: f32, layer: u32) -> RayIntersection {
    var rq: ray_query;
    rayQueryInitialize(&rq, pt_as, RayDesc(RAY_FLAG_FORCE_OPAQUE | flags, 1u << layer, t0, t1, o, d));
    while rayQueryProceed(&rq) {}
    return rayQueryGetCommittedIntersection(&rq);
}

// Nearest surface along the ray from a point in `layer`, following portals into other layers.
fn pt_trace(o: vec3<f32>, d: vec3<f32>, tmax: f32, layer: u32) -> PtHit {
    var l = layer;
    var t0 = 0.0005;
    for (var k = 0u; k < 128u; k++) {
        let h = pt_query(0u, o, d, t0, tmax, l);
        if h.kind == RAY_QUERY_INTERSECTION_NONE {
            return PtHit(PT_NONE, tmax, false);
        }
        let pr = pt.offs.x + (h.instance_custom_data + h.primitive_index) * 5u;
        let info = bitcast<u32>(geo[pr + 4u].w);
        let front = dot(geo[pr + 1u].xyz, d) < 0.0;
        if (info & 0x80000000u) == 0u {
            // The back of a surface: the ray slipped out through a crack. Nothing there, but it blocks.
            return PtHit(select(PT_BLOCKED, pr, front), h.t, front && ((info >> 16u) & 3u) == 1u);
        }
        if front {
            // A portal: carry on in the layer behind it.
            l = (info >> 28u) & 7u;
            t0 = h.t;
        } else {
            // Its twin over there, seen from behind.
            t0 = h.t + 2e-5;
        }
    }
    return PtHit(PT_BLOCKED, tmax, false);
}

// 1 when the way is free.
fn pt_visible(o: vec3<f32>, d: vec3<f32>, tmax: f32, layer: u32) -> f32 {
    if tmax <= 0.002 {
        return 1.0;
    }
    if pt.offs.z == 0u {
        // One layer: any hit will do.
        let h = pt_query(RAY_FLAG_TERMINATE_ON_FIRST_HIT, o, d, 0.0005, tmax, layer);
        return select(0.0, 1.0, h.kind == RAY_QUERY_INTERSECTION_NONE);
    }
    return select(0.0, 1.0, pt_trace(o, d, tmax, layer).prim == PT_NONE);
}

// ---- Lights ------------------------------------------------------------------------------------

fn pt_anim(e2: vec4<f32>, e3: vec4<f32>) -> f32 {
    let lid = bitcast<u32>(e2.w);
    if lid >= u32(pt.misc.y) {
        return 1.0;
    }
    let a = min(pt_lights[min(lid, 1023u)].w * abs(e3.x), 4.0);
    return select(a, 0.3 + 0.7 * a, e3.x < 0.0);
}

// Unshadowed light at `x` (normal `n`) per unit radiance of light `eb`: exact for polygons
// (Lambert's formula, clipped to the horizon). Mirrors gi::unit_light.
fn pt_unit(eb: u32, x: vec3<f32>, n: vec3<f32>) -> f32 {
    let e0 = geo[eb];
    let e1 = geo[eb + 1u];
    let bits = bitcast<u32>(e1.w);
    if (bits & 15u) == 1u {
        let d = e0.xyz - x;
        let r = geo[eb + 3u].w;
        return r * r / max(dot(d, d), r * r) * max(dot(n, normalize(d)), 0.0);
    }
    if dot(x - e0.xyz, e1.xyz) <= 1e-4 {
        return 0.0;
    }
    let e3 = geo[eb + 3u];
    let dv = e0.xyz - x;
    let d2 = dot(dv, dv);
    if dot(dv, n) < -e3.z {
        return 0.0;
    }
    if d2 > 40.0 * e3.z * e3.z {
        // Far away: a point with the light's area.
        let dl = dv / sqrt(d2);
        return e3.y / (PT_PI * d2) * max(dot(n, dl), 0.0) * max(-dot(e1.xyz, dl), 0.0);
    }
    let cnt = min((bits >> 4u) & 15u, 8u);
    let fv = bits >> 8u;
    var qv: array<vec3<f32>, 10>;
    var m = 0u;
    var a = geo[fv + cnt - 1u].xyz - x;
    var da = dot(a, n);
    for (var i = 0u; i < cnt; i++) {
        let b = geo[fv + i].xyz - x;
        let db = dot(b, n);
        if (da >= 1e-4) != (db >= 1e-4) {
            qv[min(m, 9u)] = a + (b - a) * ((1e-4 - da) / (db - da));
            m++;
        }
        if db >= 1e-4 {
            qv[min(m, 9u)] = b;
            m++;
        }
        a = b;
        da = db;
    }
    m = min(m, 10u);
    if m < 3u {
        return 0.0;
    }
    var s = 0.0;
    var pa = normalize(qv[0]);
    let first = pa;
    for (var i = 0u; i < m; i++) {
        var pb = first;
        if i + 1u < m {
            pb = normalize(qv[i + 1u]);
        }
        let c = cross(pa, pb);
        let l = length(c);
        if l > 1e-7 {
            s += atan2(l, dot(pa, pb)) * dot(c, n) / l;
        }
        pa = pb;
    }
    return abs(s) / (2.0 * PT_PI);
}

// A random point on light `eb` as seen from `x`.
fn pt_point(eb: u32, x: vec3<f32>) -> vec3<f32> {
    let e0 = geo[eb];
    let e1 = geo[eb + 1u];
    let bits = bitcast<u32>(e1.w);
    let r1 = rnd();
    let r2 = rnd();
    if (bits & 15u) == 1u {
        let w = normalize(x - e0.xyz);
        let f = frame_of(w);
        let r = e0.w * sqrt(r1);
        let ph = 2.0 * PT_PI * r2;
        return e0.xyz + (f.t * cos(ph) + f.b * sin(ph)) * r;
    }
    let cnt = min((bits >> 4u) & 15u, 8u);
    let fv = bits >> 8u;
    let v0 = geo[fv].xyz;
    var pick = rnd() * geo[eb + 3u].y;
    var k = 1u;
    for (; k + 2u < cnt; k++) {
        let ar = 0.5 * length(cross(geo[fv + k].xyz - v0, geo[fv + k + 1u].xyz - v0));
        if pick < ar {
            break;
        }
        pick -= ar;
    }
    let su = sqrt(r1);
    let b1 = 1.0 - su;
    let b2 = r2 * su;
    return v0 * (1.0 - b1 - b2) + geo[fv + k].xyz * b1 + geo[fv + k + 1u].xyz * b2;
}

struct PtDirect {
    rgb: vec3<f32>,
    // Mean direction toward the light, weighted by its luminance.
    dir: vec3<f32>,
};

// The strongest lights of a cell's list are weighed every time, the rest in turns.
const HEAD: u32 = 10u;
const TAIL: u32 = 6u;

// Light from the cell's light list at `x`: `ns` lights picked in proportion to their unshadowed
// light, one shadow ray each. The unshadowed amount is exact, so only shadow edges are noisy.
fn pt_direct(x: vec3<f32>, n: vec3<f32>, c: PtCell, ns: u32) -> PtDirect {
    var out = PtDirect(vec3<f32>(0.0), vec3<f32>(0.0));
    var id: array<u32, 16>;
    var val: array<f32, 16>;
    var total = 0.0;
    let head = min(c.count, HEAD);
    let tail = c.count - head;
    let tn = min(tail, TAIL);
    let m = head + tn;
    let stride = f32(tail) / f32(max(tn, 1u));
    let jit = rnd();
    for (var i = 0u; i < m; i++) {
        var li = i;
        var w = 1.0;
        if i >= head {
            li = head + min(u32((f32(i - head) + jit) * stride), tail - 1u);
            w = stride;
        }
        let eb = pt_cells[c.first + li] * 4u;
        let e2 = geo[eb + 2u];
        let sky = (bitcast<u32>(geo[eb + 1u].w) & 15u) == 2u;
        var v = pt_unit(eb, x, n) * pt_anim(e2, geo[eb + 3u]) * pt_lum(e2.rgb) * select(1.0, pt.star.w, sky);
        v *= w / (1.0 + v / LIGHT_CAP);
        id[i] = eb;
        val[i] = v;
        total += v;
    }
    if total <= 1e-6 {
        return out;
    }
    let o = x + n * 0.003;
    let u0 = rnd();
    for (var s = 0u; s < ns; s++) {
        var r = (f32(s) + u0) / f32(ns) * total;
        var i = 0u;
        for (; i + 1u < m; i++) {
            if r < val[i] {
                break;
            }
            r -= val[i];
        }
        let eb = id[i];
        let dv = pt_point(eb, x) - o;
        let dist = length(dv);
        let d = dv / max(dist, 1e-6);
        if val[i] <= 0.0 || pt_visible(o, d, dist - 0.004, c.layer) == 0.0 {
            continue;
        }
        let e2 = geo[eb + 2u];
        out.rgb += e2.rgb * (total / (f32(ns) * max(pt_lum(e2.rgb), 1e-6)));
        out.dir += d * (total / f32(ns));
    }
    return out;
}

// Sun light at `x` (one shadow ray): it arrives when the ray reaches a sky surface first.
fn pt_sun(x: vec3<f32>, n: vec3<f32>, c: PtCell) -> vec3<f32> {
    let ndl = dot(n, pt.sun_dir.xyz);
    if pt.sun_dir.w < 0.5 || (c.flags & CELL_SUN) == 0u || ndl <= 0.0 {
        return vec3<f32>(0.0);
    }
    let a = rnd() * 2.0 * PT_PI;
    let r = sqrt(rnd()) * pt.sun_col.w;
    let sd = pt.sun_dir.xyz;
    let t = normalize(cross(sd, vec3<f32>(0.0, 1.0, 0.0)) + vec3<f32>(1e-5, 0.0, 0.0));
    let d = normalize(sd + (t * cos(a) + cross(sd, t) * sin(a)) * r);
    return pt.sun_col.rgb * (ndl * select(0.0, 1.0, pt_trace(x + n * 0.003, d, 1000.0, c.layer).sky));
}

// Sky light arriving along `d`: the panorama plus starlight, scaled to the level.
fn pt_sky_light(d: vec3<f32>) -> vec3<f32> {
    return (pt_sky_look(d, 4.0) + pt.star.rgb) * (pt.misc.x * pt.star.w);
}

// Untextured sky of colour `c` along `d`.
fn pt_sky_gradient(c: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    return mix(c, c * 0.35 + vec3<f32>(0.01, 0.015, 0.04), pow(max(d.y, 0.0), 0.6)) * select(0.7, 1.0, d.y >= 0.0);
}

// The sky as pictured along `d`.
fn pt_sky_look(d: vec3<f32>, lod: f32) -> vec3<f32> {
    if pt.sky.w < -1.5 {
        return vec3<f32>(0.0);
    }
    if pt.sky.w < -0.5 || pt.knobs2.y < 0.5 {
        return pt_sky_gradient(pt.sky.rgb, d);
    }
    let uv = vec2<f32>(atan2(d.x, -d.z) / (2.0 * PT_PI) * PT_SKY_REPEATS, clamp(0.5 - asin(clamp(d.y, -1.0, 1.0)) / PT_SKY_SPAN, 0.004, 0.996));
    if pt.knobs.z > 0.5 {
        return textureSampleLevel(pt_sky, pt_samp, uv, i32(pt.sky.w), lod).rgb;
    }
    return textureSampleLevel(pt_tex, pt_samp, uv, i32(pt.sky.w), lod).rgb;
}

// ---- Radiance cache ----------------------------------------------------------------------------

fn unpack4(a: u32, b: u32) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(a), unpack2x16float(b));
}

fn pack4(c: vec4<f32>) -> vec2<u32> {
    let x = clamp(c, vec4<f32>(-65000.0), vec4<f32>(65000.0));
    return vec2<u32>(pack2x16float(x.xy), pack2x16float(x.zw));
}

struct Cached {
    direct: vec3<f32>,
    indirect: vec3<f32>,
};

// Bilinear cache lookup at atlas texel coordinates (texel centres at .5, already kept inside
// their chart).
fn cache_at(t: vec2<f32>) -> Cached {
    let p = t - 0.5;
    let b = floor(p);
    let f = p - b;
    let w = u32(pt.misc.z);
    let h = u32(pt.misc.w);
    var d = vec3<f32>(0.0);
    var i = vec3<f32>(0.0);
    for (var k = 0u; k < 4u; k++) {
        let q = vec2<u32>(u32(b.x) + (k & 1u), u32(b.y) + (k >> 1u));
        let wt = mix(1.0 - f.x, f.x, f32(k & 1u)) * mix(1.0 - f.y, f.y, f32(k >> 1u));
        let v = cache[min(min(q.y, h - 1u) * w + min(q.x, w - 1u), arrayLength(&cache) - 1u)];
        d += unpack4(v.x, v.y).rgb * wt;
        i += unpack4(v.z, v.w).rgb * wt;
    }
    return Cached(d, i);
}

// Cached light, direct and bounced, at `p` on primitive `prim`.
fn cache_hit(prim: u32, p: vec3<f32>) -> vec3<f32> {
    let ch = bitcast<u32>(geo[prim].w);
    if ch == PT_NONE {
        return vec3<f32>(0.0);
    }
    let cb = pt.offs.y + ch * 3u;
    let cu = geo[cb];
    let cv = geo[cb + 1u];
    let r = geo[cb + 2u];
    let c = cache_at(clamp(vec2<f32>(dot(cu.xyz, p) + cu.w, dot(cv.xyz, p) + cv.w), r.xy, r.zw));
    return c.direct + c.indirect;
}

// Diffuse light leaving the surface hit (its mean colour).
fn hit_diffuse(h: PtHit, p: vec3<f32>) -> vec3<f32> {
    let al = geo[h.prim].rgb;
    let y = max(pt_lum(al), 1e-4);
    // Old textures were painted dark for flat full-bright rooms; as reflectances they would swallow
    // nearly all light at the first bounce. Bounced light sees them paler (0.1 -> 0.22, 0.5 -> 0.63).
    let a = min(mix(vec3<f32>(y), al, pt.knobs2.w) * pow(y, BOUNCE_LIFT - 1.0), vec3<f32>(0.85));
    return a * cache_hit(h.prim, p);
}

// Light of the invented lamp on cell `cell`'s surface at `p`: (colour, frame darkening). The lamp
// is drawn onto the wall or ceiling it sits on: a glowing strip in a thin dark frame.
fn lamp_look(cell: u32, p: vec3<f32>, n: vec3<f32>) -> vec4<f32> {
    let c = pt_cell(cell);
    if c.lamp == PT_NONE {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let eb = c.lamp * 4u;
    let e1 = geo[eb + 1u];
    let e2 = geo[eb + 2u];
    let q = p - geo[eb].xyz;
    if dot(n, e1.xyz) < 0.99 || abs(dot(q, n)) > 0.03 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let fv = bitcast<u32>(e1.w) >> 8u;
    let u = geo[fv + 1u].xyz - geo[fv].xyz;
    let v = geo[fv + 3u].xyz - geo[fv].xyz;
    let hu = 0.5 * length(u);
    let hv = 0.5 * length(v);
    let e = max(abs(dot(q, u) / (2.0 * hu)) - hu, abs(dot(q, v) / (2.0 * hv)) - hv);
    if e > 0.035 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    if e > 0.0 {
        return vec4<f32>(0.0, 0.0, 0.0, 0.25);
    }
    let core = mix(e2.rgb / max(pt_max3(e2.rgb), 1e-4), vec3<f32>(1.0), 0.35);
    return vec4<f32>(core * (LAMP_LOOK * pt_anim(e2, geo[eb + 3u])), 0.0);
}

// How much a glowing texel stops showing the light that falls on it.
const GLOW_COVER: f32 = 0.7;

// Glow of a masked texel. Paler parts glow more than in proportion, so a lamp panel keeps the shading
// painted on it instead of filling up with white.
fn glow_look(albedo: vec3<f32>, mask: f32) -> vec3<f32> {
    let m = pt_max3(albedo);
    // Squared: the mask's stepped rim fades into the lit surface.
    return albedo * (pt.knobs2.x * 0.85 * mask * mask * (0.3 + 0.7 * m));
}

// What a mirror ray sees: textured albedo times cached light, plus anything glowing.
fn hit_look(h: PtHit, p: vec3<f32>, d: vec3<f32>, lod: f32) -> vec3<f32> {
    if h.prim >= PT_BLOCKED {
        return vec3<f32>(0.0);
    }
    if h.sky {
        return pt_sky_look(d, lod);
    }
    let p0 = geo[h.prim];
    let p1 = geo[h.prim + 1u];
    let p2 = geo[h.prim + 2u];
    let p3 = geo[h.prim + 3u];
    let p4 = geo[h.prim + 4u];
    let info = bitcast<u32>(p4.w);
    let layer = info & 0xffffu;
    var albedo = p0.rgb;
    var glow = 0.0;
    var emit = p4.rgb;
    if layer != 0xffffu && pt.knobs2.y > 0.5 {
        let uv = vec2<f32>(dot(p2.xyz, p) + p2.w, dot(p3.xyz, p) + p3.w);
        albedo = textureSampleLevel(pt_tex, pt_samp, uv, i32(min(layer, textureNumLayers(pt_tex) - 1u)), lod).rgb;
        glow = textureSampleLevel(pt_glow, pt_samp, uv, i32(min(layer, textureNumLayers(pt_glow) - 1u)), lod).r * pt.knobs2.z;
        emit *= albedo;
    }
    let lamp = lamp_look(bitcast<u32>(p1.w), p, p1.xyz);
    return albedo * cache_hit(h.prim, p) * lamp.w * (1.0 - GLOW_COVER * glow * glow) + emit + glow_look(albedo, glow) + lamp.rgb;
}
