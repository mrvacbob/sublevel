// The map: a dark backing, cell floors, edge lines and markers, and the player arrow, drawn
// over the finished frame. Positions are world units relative to the level centre; all widths
// are in output pixels, so lines stay crisp at any zoom.

struct U {
    screen: vec2f,
    screen_centre: vec2f,
    centre: vec2f,
    rot: vec2f,
    player: vec2f,
    heading: vec2f, // screen space, y down
    scale: f32,     // pixels per world unit
    ui: f32,        // line width multiplier (hi-dpi)
    radius: f32,    // overlay: fade radius in pixels
    full: f32,
    encode: f32,    // 1: the target wants sRGB-encoded values
    pad0: f32,
    pad1: f32,
    pad2: f32,
}

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var cells: texture_2d<u32>;

const SEEN = 3u;
const VISITED = 2u;
const CURRENT = 4u;
const ABOVE = 8u;
const NONE = 0xffffffffu;

const WALL = 0u;
const STEP = 1u;
const OPEN = 2u;
const BLOCKS = 3u;
const DOOR = 4u;
const SWITCH = 5u;
const FIXTURE = 6u;
const TELEPORT = 7u;
const FRONTIER = 8u; // only made here, from a portal into the unknown

const BONE = vec3f(0.52, 0.62, 0.72);
const WARM = vec3f(1.0, 0.50, 0.06);

fn state(c: u32) -> u32 {
    return textureLoad(cells, vec2u(c % 1024u, c / 1024u), 0).r;
}

fn to_px(w: vec2f) -> vec2f {
    let d = w - u.centre;
    let r = vec2f(u.rot.x * d.x - u.rot.y * d.y, u.rot.y * d.x + u.rot.x * d.y);
    return u.screen_centre + vec2f(r.x, -r.y) * u.scale;
}

fn ndc(px: vec2f) -> vec4f {
    return vec4f(px.x / u.screen.x * 2.0 - 1.0, 1.0 - px.y / u.screen.y * 2.0, 0.0, 1.0);
}

fn fade(px: vec2f) -> f32 {
    if (u.full > 0.5) { return 1.0; }
    return 1.0 - smoothstep(u.radius * 0.72, u.radius, distance(px, u.screen_centre));
}

fn out_color(c: vec3f, a: f32) -> vec4f {
    var rgb = c;
    if (u.encode > 0.5) {
        rgb = select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3f(0.0031308));
    }
    return vec4f(rgb, a);
}

const HIDDEN = vec4f(0.0, 0.0, 0.0, 1.0);

// ---- backing ----

@vertex
fn vs_back(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32((i << 1u) & 2u) * 2.0 - 1.0, f32(i & 2u) * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_back(@builtin(position) p: vec4f) -> @location(0) vec4f {
    var a = 0.86;
    if (u.full < 0.5) {
        a = 0.74 * (1.0 - smoothstep(u.radius * 0.6, u.radius * 1.12, distance(p.xy, u.screen_centre)));
    }
    return out_color(vec3f(0.003, 0.006, 0.012), a);
}

// ---- floors ----

struct Fill {
    @builtin(position) pos: vec4f,
    @location(0) color: vec4f,
    @location(1) @interpolate(flat) hatch: u32,
}

@vertex
fn vs_fill(@location(0) p: vec2f, @location(1) cell: u32, @location(2) tint: vec4f) -> Fill {
    var o: Fill;
    let s = state(cell);
    if ((s & SEEN) == 0u || (s & CURRENT) == 0u) {
        o.pos = HIDDEN;
        return o;
    }
    let px = to_px(p);
    o.pos = ndc(px);
    let visited = (s & VISITED) != 0u;
    var c = select(vec4f(0.012, 0.022, 0.040, 0.72), vec4f(0.042, 0.078, 0.112, 0.86), visited);
    // tint.a: 0 plain, 0.5 lift platform, 1 liquid.
    if (tint.a > 0.75) {
        c = vec4f(mix(c.rgb, tint.rgb * select(0.20, 0.34, visited), 0.85), 0.86);
    }
    o.hatch = u32(tint.a > 0.25 && tint.a <= 0.75);
    o.color = vec4f(c.rgb, c.a * fade(px));
    return o;
}

@fragment
fn fs_fill(f: Fill) -> @location(0) vec4f {
    var c = f.color.rgb;
    if (f.hatch == 1u) {
        let t = fract((f.pos.x + f.pos.y) / (7.0 * u.ui));
        if (t < 0.3) { c = mix(c, WARM, 0.30); }
    }
    return out_color(c, f.color.a);
}

// ---- lines and markers ----

struct Line {
    @builtin(position) pos: vec4f,
    @location(0) local: vec2f, // along, across (pixels)
    @location(1) @interpolate(flat) len: f32,
    @location(2) @interpolate(flat) half: f32,
    @location(3) @interpolate(flat) kind: u32,
    @location(4) color: vec4f,
}

// Six vertices per instance for the faded other-layer pass (vertex 0..6), six more for the
// player's layer (6..12).
@vertex
fn vs_line(
    @builtin(vertex_index) vi: u32,
    @location(0) a: vec2f,
    @location(1) b: vec2f,
    @location(2) cell: u32,
    @location(3) nb: u32,
    @location(4) kind_in: u32,
) -> Line {
    var o: Line;
    o.pos = HIDDEN;
    let s = state(cell);
    if ((s & SEEN) == 0u) { return o; }
    let current = (s & CURRENT) != 0u;
    let main = vi >= 6u;
    if (current != main) { return o; }
    var kind = kind_in & 0xffu;
    var low = (kind_in & 0x200u) != 0u;
    let passable = (kind_in & 0x100u) != 0u;
    let quiet = (kind_in & 0x400u) != 0u;
    if (nb != NONE) {
        let n = state(nb);
        if ((n & SEEN) != 0u) {
            // Both sides known: one of them draws, the player's layer first.
            let ncur = (n & CURRENT) != 0u;
            if (current == ncur) {
                if (cell > nb) { return o; }
            } else if (!current) {
                return o;
            }
            if (kind == OPEN) {
                // Where the player's layer meets another, the floor ends: mark that edge.
                if (current == ncur) { return o; }
                kind = STEP;
                low = true;
            }
        } else if (kind == STEP || kind == OPEN) {
            kind = select(WALL, FRONTIER, passable);
        }
    }
    if (!main && !(kind == WALL || kind == BLOCKS || kind == DOOR)) { return o; }

    var width = 2.0;
    var color = vec4f(BONE, 1.0);
    switch kind {
        case STEP: { width = 1.0; color = vec4f(0.16, 0.27, 0.38, 0.95); }
        case BLOCKS: { width = 1.6; color = vec4f(0.16, 0.66, 0.70, 1.0); }
        case DOOR: { width = 3.2; color = vec4f(WARM * 0.85, 1.0); }
        case FRONTIER: { width = 2.0; color = vec4f(0.75, 0.80, 0.86, 0.9); }
        case SWITCH: { width = 9.0; color = vec4f(WARM, 1.0); }
        case FIXTURE: { width = 3.0; color = vec4f(0.55, 0.40, 0.20, 0.8); }
        case TELEPORT: { width = 11.0; color = vec4f(WARM, 0.9); }
        default: {}
    }
    if (kind == STEP && low) { color.a = select(0.45, 0.16, quiet); }
    var offset = vec2f(0.0);
    if (!main) {
        // Another storey: thin, dim and shifted, so it shows even where the rooms have the
        // same outline. Above is violet and lifted up and right, below is teal and sunk.
        width = 1.2;
        if ((s & ABOVE) != 0u) {
            color = vec4f(0.36, 0.22, 0.68, 0.70);
            offset = vec2f(4.0, -4.0) * u.ui;
        } else {
            color = vec4f(0.05, 0.30, 0.34, 0.75);
            offset = vec2f(-4.0, 4.0) * u.ui;
        }
        // Further storeys recede.
        color.a *= 1.0 - 0.25 * f32((s >> 4u) & 3u);
    }
    let half = width * u.ui * 0.5;
    let p0 = to_px(a) + offset;
    let p1 = to_px(b) + offset;
    let len = distance(p0, p1);
    var dir = vec2f(1.0, 0.0);
    if (len > 1e-4) { dir = (p1 - p0) / len; }
    let across = vec2f(-dir.y, dir.x);
    let pad = half + 1.5;
    var corner = array<vec2f, 6>(vec2f(0, -1), vec2f(1, -1), vec2f(1, 1), vec2f(0, -1), vec2f(1, 1), vec2f(0, 1));
    let k = corner[vi % 6u];
    let local = vec2f(mix(-pad, len + pad, k.x), k.y * pad);
    let px = p0 + dir * local.x + across * local.y;
    o.pos = ndc(px);
    o.local = local;
    o.len = len;
    o.half = half;
    o.kind = kind;
    o.color = vec4f(color.rgb, color.a * fade(px));
    return o;
}

@fragment
fn fs_line(l: Line) -> @location(0) vec4f {
    let q = vec2f(l.local.x - clamp(l.local.x, 0.0, l.len), l.local.y);
    var d = length(q) - l.half;
    switch l.kind {
        case SWITCH: { d = (abs(l.local.x) + abs(l.local.y)) * 0.7071 - l.half * 0.7071; }
        case TELEPORT: { d = abs(length(l.local) - l.half + u.ui) - u.ui * 0.8; }
        default: {}
    }
    var a = clamp(0.5 - d, 0.0, 1.0);
    if (l.kind == BLOCKS && fract(l.local.x / (8.0 * u.ui)) > 0.6) { a = 0.0; }
    if (l.kind == FRONTIER && fract(l.local.x / (6.0 * u.ui)) > 0.4) { a = 0.0; }
    return out_color(l.color.rgb, l.color.a * a);
}

// ---- player ----

struct Arrow {
    @builtin(position) pos: vec4f,
    @location(0) p: vec2f, // arrow space: +y forward, pixels / ui
}

@vertex
fn vs_player(@builtin(vertex_index) vi: u32) -> Arrow {
    var corner = array<vec2f, 6>(vec2f(-1, -1), vec2f(1, -1), vec2f(1, 1), vec2f(-1, -1), vec2f(1, 1), vec2f(-1, 1));
    let k = corner[vi] * 20.0;
    let f = u.heading;
    let r = vec2f(-f.y, f.x);
    var o: Arrow;
    o.pos = ndc(to_px(u.player) + (r * k.x + f * k.y) * u.ui);
    o.p = k;
    return o;
}

fn segment(p: vec2f, a: vec2f, b: vec2f) -> f32 {
    let e = b - a;
    return distance(p, a + e * clamp(dot(p - a, e) / dot(e, e), 0.0, 1.0));
}

@fragment
fn fs_player(a: Arrow) -> @location(0) vec4f {
    // Mirror-symmetric notched arrowhead, evaluated on the right half.
    let p = vec2f(abs(a.p.x), a.p.y);
    let tip = vec2f(0.0, 11.0);
    let wing = vec2f(8.0, -8.0);
    let notch = vec2f(0.0, -3.5);
    var d = min(segment(p, tip, wing), segment(p, wing, notch));
    let e0 = wing - tip;
    let e1 = notch - wing;
    let below_tip = e0.x * (p.y - tip.y) - e0.y * (p.x - tip.x);
    let above_notch = e1.x * (p.y - wing.y) - e1.y * (p.x - wing.x);
    if (below_tip < 0.0 && above_notch < 0.0) { d = -d; }
    d *= u.ui;
    let body = clamp(0.5 - d, 0.0, 1.0);
    let rim = clamp(0.5 - (d - 2.5 * u.ui), 0.0, 1.0);
    let halo = 0.28 * (1.0 - smoothstep(4.0, 9.0, d / u.ui));
    if (body > 0.0) {
        return out_color(mix(vec3f(0.004), vec3f(1.0, 0.66, 0.08), body), rim);
    }
    if (rim > 0.0) {
        return out_color(mix(WARM, vec3f(0.004), rim), max(rim, halo));
    }
    return out_color(WARM, halo);
}
