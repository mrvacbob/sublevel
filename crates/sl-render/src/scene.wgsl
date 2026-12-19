// Flat-colour cell geometry into the HDR target.

struct Globals {
    view_proj: mat4x4<f32>,
    // xyz camera position (world units), w unused.
    cam_pos: vec4<f32>,
    // rgb haze colour (linear), a haze density per world unit.
    haze: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: Globals;

// Convex screen-space clip region of the cell being drawn (its portal window), as half-planes
// in framebuffer pixels: a fragment is kept when dot(p.xy, frag.xy) + p.z >= 0 for every plane.
const MAX_CLIP_PLANES: u32 = 31u;
struct Clip {
    count: vec4<u32>,
    planes: array<vec4<f32>, 31>,
};

@group(1) @binding(0) var<uniform> clip: Clip;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) cell: u32,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
    var o: VsOut;
    o.clip = g.view_proj * vec4<f32>(v.pos, 1.0);
    o.world = v.pos;
    o.normal = v.normal;
    o.color = v.color;
    return o;
}

@fragment
fn fs_main(i: VsOut) -> @location(0) vec4<f32> {
    for (var k = 0u; k < min(clip.count.x, MAX_CLIP_PLANES); k++) {
        let p = clip.planes[k];
        if dot(p.xy, i.clip.xy) + p.z < 0.0 {
            discard;
        }
    }
    let to_cam = g.cam_pos.xyz - i.world;
    let dist = length(to_cam);
    let v = to_cam / max(dist, 1e-4);
    let n = normalize(i.normal);
    // Small facing term so flat rooms read: surfaces seen head-on are a bit brighter than grazing ones,
    // plus a fixed per-orientation bias so walls of different directions separate.
    let facing = max(dot(n, v), 0.0);
    let orient = 0.06 * n.x + 0.03 * n.z + 0.04 * n.y;
    let shade = 0.72 + 0.28 * facing + orient;
    var c = i.color * shade;
    let fog = 1.0 - exp(-g.haze.a * dist);
    c = mix(c, g.haze.rgb, fog);
    return vec4<f32>(c, 1.0);
}
