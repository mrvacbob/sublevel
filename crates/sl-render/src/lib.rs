//! wgpu renderer for Sublevel levels.
//!
//! The level is uploaded once as a single vertex/index buffer with one index range per cell.
//! Each frame the caller supplies a camera and the list of visible cells, each with the convex
//! screen-space clip region it is seen through (from portal visibility); only those ranges are
//! drawn, in the order given, and each draw is clipped exactly to its region (scissor to the
//! bounding box, then per-fragment half-plane tests). Overlapping cells (in XYZ) make "draw
//! everything with a depth buffer" wrong, so choosing that list is the caller's job. A cell
//! may appear several times with different regions (seen through several portals).
//!
//! Shading goes to an Rgba16Float target (lighting model in `scene.wgsl`: authored per-surface
//! light with a fixed world-space key, banded, with ambient floor, headlight, shadow style, warm
//! key and distance recede after banding; emissive and glow masks above 1.0), is bloomed, and tonemapped to the output view: ACES for SDR, plus an EDR shoulder for
//! extended-range `Rgba16Float` outputs.
//!
//! Nothing here blocks: no `poll(Wait)`, no buffer mapping. Readback lives with the caller.

pub mod automap;
pub mod gi;
pub mod gi_gpu;
pub mod lights;
pub mod mesh;
pub mod props;
pub mod pt;
mod pt_gpu;
pub mod rt;
pub mod textures;

use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use sl_map::{CellId, Level, Light, LightAnimKind, UNITS};
use wgpu::util::DeviceExt;

pub use mesh::{LevelMesh, Vertex, map_to_world, world_to_map};
pub use pt_gpu::PtQuality;
pub use textures::LevelTextures;

pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Most half-planes a clip region can have; longer polygons keep their longest edges (a
/// conservative superset). Must match `scene.wgsl`.
pub const MAX_CLIP_PLANES: usize = 31;
/// Bytes per clip record: a header vec4 plus the planes; a multiple of every adapter's uniform
/// offset alignment.
const CLIP_STRIDE: u64 = 16 * (1 + MAX_CLIP_PLANES as u64);

/// One draw: a cell and the convex region of the framebuffer it may cover.
#[derive(Debug, Clone, Default)]
pub struct DrawCell {
    pub cell: CellId,
    /// Convex polygon in framebuffer pixels (origin top left, y down), either winding.
    /// Empty means the whole target.
    pub clip: Vec<[f32; 2]>,
}

impl DrawCell {
    pub fn unclipped(cell: CellId) -> DrawCell {
        DrawCell { cell, clip: Vec::new() }
    }
}

/// Clip record for `poly`: (header + planes as f32 words, scissor x, y, w, h). `None` when the
/// region does not intersect the target.
fn clip_record(poly: &[[f32; 2]], (w, h): (u32, u32)) -> Option<([f32; 4 * (1 + MAX_CLIP_PLANES)], [u32; 4])> {
    let mut rec = [0f32; 4 * (1 + MAX_CLIP_PLANES)];
    if poly.len() < 3 {
        return Some((rec, [0, 0, w, h]));
    }
    let area: f32 = (0..poly.len())
        .map(|i| {
            let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
            a[0] * b[1] - b[0] * a[1]
        })
        .sum();
    let sign = if area < 0.0 { -1.0 } else { 1.0 };
    // Half a pixel of slack so seams between a portal and the walls around it never crack;
    // the depth test settles the shared pixels.
    let mut planes: Vec<([f32; 3], f32)> = (0..poly.len())
        .filter_map(|i| {
            let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
            let (dx, dy) = ((b[0] - a[0]) * sign, (b[1] - a[1]) * sign);
            let len = (dx * dx + dy * dy).sqrt();
            (len > 1e-4).then(|| {
                let (nx, ny) = (-dy / len, dx / len);
                ([nx, ny, -(nx * a[0] + ny * a[1]) + 0.5], len)
            })
        })
        .collect();
    if planes.len() > MAX_CLIP_PLANES {
        planes.sort_by(|x, y| y.1.total_cmp(&x.1));
        planes.truncate(MAX_CLIP_PLANES);
    }
    rec[0] = f32::from_bits(planes.len() as u32);
    for (k, (p, _)) in planes.iter().enumerate() {
        rec[4 + 4 * k..4 + 4 * k + 3].copy_from_slice(p);
    }
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for p in poly {
        (x0, y0, x1, y1) = (x0.min(p[0]), y0.min(p[1]), x1.max(p[0]), y1.max(p[1]));
    }
    let x0 = (x0 - 1.0).floor().clamp(0.0, w as f32) as u32;
    let y0 = (y0 - 1.0).floor().clamp(0.0, h as f32) as u32;
    let x1 = (x1 + 1.0).ceil().clamp(0.0, w as f32) as u32;
    let y1 = (y1 + 1.0).ceil().clamp(0.0, h as f32) as u32;
    (x1 > x0 && y1 > y0).then_some((rec, [x0, y0, x1 - x0, y1 - y0]))
}

/// Fly camera in world units. `yaw` follows the map convention (0 faces map +X, increasing toward
/// map +Y); `pitch` is positive looking up.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    pub pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    /// Vertical field of view, radians.
    pub fov_y: f32,
    pub near: f32,
    pub far: f32,
}

impl Camera {
    pub fn new(pos: Vec3, yaw: f32, pitch: f32) -> Camera {
        Camera { pos, yaw, pitch, fov_y: 75f32.to_radians(), near: 0.02, far: 500.0 }
    }

    /// Camera at a map position (map units) with height absolute.
    pub fn from_map(x: f64, y: f64, h: f64, yaw: f32, pitch: f32) -> Camera {
        Camera::new(map_to_world(x, y, h), yaw, pitch)
    }

    pub fn forward(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(cy * cp, sp, -sy * cp)
    }

    /// Horizontal right vector.
    pub fn right(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        Vec3::new(sy, 0.0, cy)
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let view = Mat4::look_to_rh(self.pos, self.forward(), Vec3::Y);
        let proj = Mat4::perspective_rh(self.fov_y, aspect, self.near, self.far);
        proj * view
    }
}

/// Bloom presentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BloomMode {
    Off,
    /// Classic soft glow.
    Smooth,
    /// Glow snapped to three flat levels (cel-style halos).
    Banded,
}

impl BloomMode {
    pub fn name(self) -> &'static str {
        match self {
            BloomMode::Off => "off",
            BloomMode::Smooth => "smooth",
            BloomMode::Banded => "bands",
        }
    }

    pub fn parse(s: &str) -> Option<BloomMode> {
        match s {
            "off" => Some(BloomMode::Off),
            "smooth" => Some(BloomMode::Smooth),
            "bands" | "banded" => Some(BloomMode::Banded),
            _ => None,
        }
    }

    pub fn next(self) -> BloomMode {
        match self {
            BloomMode::Off => BloomMode::Smooth,
            BloomMode::Smooth => BloomMode::Banded,
            BloomMode::Banded => BloomMode::Off,
        }
    }
}

/// Where surface light comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightMode {
    /// The level's flat per-surface brightness with a fixed world key and the camera fill light.
    Authored,
    /// Emitters inferred at load (see [`lights`]), normalised to the authored light.
    Inferred,
    /// Every pixel lit only by traced light: the level's emitters, sun and sky, and lamps invented
    /// for lampless bright rooms (see [`pt`]). Needs ray queries; authored light without them.
    Traced,
}

impl LightMode {
    pub fn name(self) -> &'static str {
        match self {
            LightMode::Authored => "authored",
            LightMode::Inferred => "inferred",
            LightMode::Traced => "traced",
        }
    }

    pub fn parse(s: &str) -> Option<LightMode> {
        match s {
            "authored" => Some(LightMode::Authored),
            "inferred" => Some(LightMode::Inferred),
            "traced" => Some(LightMode::Traced),
            _ => None,
        }
    }

    pub fn next(self) -> LightMode {
        match self {
            LightMode::Authored => LightMode::Inferred,
            LightMode::Inferred => LightMode::Traced,
            LightMode::Traced => LightMode::Authored,
        }
    }
}

/// Look parameters that are not part of the camera.
#[derive(Debug, Clone, Copy)]
pub struct Look {
    pub haze_color: [f32; 3],
    /// Per world unit.
    pub haze_density: f32,
    pub exposure: f32,
    pub clear: [f32; 3],
    /// Light bands: 0 = smooth, otherwise the number of steps between black and full light
    /// (3..=8 are useful).
    pub bands: u32,
    /// Light floor after banding so intensity 0 is not pure black.
    pub ambient: f32,
    /// Camera-centred fill light ("miner's light") so dark areas show stepped falloff.
    pub headlight: f32,
    /// World units at which the headlight reaches zero.
    pub headlight_range: f32,
    /// Exponent of the headlight's falloff toward `headlight_range`.
    pub headlight_falloff: f32,
    /// Distance-based desaturation and dimming of architecture.
    pub recede: bool,
    /// World units over which architecture recedes fully.
    pub recede_distance: f32,
    /// No desaturation closer than this (world units); it ramps up to `desat_amount` at
    /// `recede_distance`.
    pub desat_start: f32,
    pub desat_amount: f32,
    /// Lightest the distance dim gets (applied after banding, so it never makes arcs).
    pub dim_floor: f32,
    /// Shadow bands read through busy textures: darker bands quieten texture detail (mip bias,
    /// contrast pulled toward the local midtone) and shift cool; lit bands take the warm key.
    pub shadow_style: bool,
    /// Glow masks (`Material.glow`): masked texels add emissive at `glow_gain` times their albedo.
    pub glow: bool,
    pub glow_gain: f32,
    /// Warm key tint on bright surfaces (linear RGB multiplier) and how much of it to apply.
    pub warm_key: [f32; 3],
    pub warm_strength: f32,
    pub textures: bool,
    pub bloom: BloomMode,
    /// Bloom strength for `BloomMode::Smooth`.
    pub bloom_strength: f32,
    /// Bloom strength for `BloomMode::Banded` (the flat rings need more to read).
    pub bloom_strength_banded: f32,
    /// Bloom starts at this HDR value (max channel), with a soft knee.
    pub bloom_threshold: f32,
    /// Seconds, drives light animation and animated surfaces.
    pub time: f32,
    /// Material shading: normal maps (`Material.normal`) and a roughness / metalness highlight
    /// (`Material.roughness`, `metalness`, `kind`) from the warm key and the camera fill.
    pub materials: bool,
    /// Display headroom over SDR white for extended-range outputs (ignored for SDR formats).
    pub hdr_headroom: f32,
    /// Bright bands: light above `bright_threshold` is quantized into `BRIGHT_STEPS` hard steps
    /// that push up to `bright_top` times full light, into HDR headroom, instead of a smooth
    /// roll-off. The tonemap is monotonic, so SDR output still shows the steps.
    pub bright_bands: bool,
    pub bright_threshold: f32,
    pub bright_top: f32,
    /// Light colour multiplier on bright-band steps (slightly warm).
    pub bright_tint: [f32; 3],
    /// Transparent pass: liquid surfaces at `Medium` heights, blended glass / translucent portal
    /// middles (back to front by cell), and a full-screen tint while the camera is submerged.
    /// Off, the frame is exactly the opaque scene (glass falls back to alpha-test cutout).
    pub transparent: bool,
    /// Light model; [`LightMode::Authored`] renders exactly as before inferred lights existed.
    pub lights: LightMode,
    /// Ray-query shadows for inferred lights (sun and the strongest few emitters per pixel).
    /// Ignored when the device has no ray queries.
    pub shadows: bool,
    /// Ambient occlusion in ray-traced inferred lighting (corners, joins, under ledges).
    pub ao: bool,
    /// Draw `Level::props` as billboards.
    pub props: bool,
    /// Traced lights have their own band count and recede switch (defaults chosen for them), so
    /// changing one mode's look leaves the others alone.
    pub bands_traced: u32,
    pub recede_traced: bool,
    /// Inferred lights: least light on a surface, as a share of its authored light. 0 lets rooms
    /// no lamp reaches go black; about 0.85 keeps every room as bright as authored.
    pub light_floor: f32,
    /// Camera fill light (`headlight`) in inferred and traced lights, for finding the way in the
    /// dark. Authored light always has it.
    pub fill: bool,
    /// Traced lights: skies light the level (sky surfaces, sun, starlight).
    pub sky_light: bool,
    /// Traced lights: a faint light carried beside the eye (nearby surfaces only).
    pub ego: bool,
    /// Work per pixel of traced lights.
    pub pt_quality: PtQuality,
}

impl Look {
    /// Light bands of the current light mode.
    pub fn bands_now(&self) -> u32 {
        if self.lights == LightMode::Traced { self.bands_traced } else { self.bands }
    }

    pub fn recede_now(&self) -> bool {
        if self.lights == LightMode::Traced { self.recede_traced } else { self.recede }
    }

    pub fn bands_mut(&mut self) -> &mut u32 {
        if self.lights == LightMode::Traced { &mut self.bands_traced } else { &mut self.bands }
    }

    pub fn recede_mut(&mut self) -> &mut bool {
        if self.lights == LightMode::Traced { &mut self.recede_traced } else { &mut self.recede }
    }
}

/// Number of steps above `Look::bright_threshold` when bright bands are on. Must match the
/// shader's use of `look2.z`.
pub const BRIGHT_STEPS: u32 = 2;

impl Default for Look {
    fn default() -> Self {
        Look {
            haze_color: [0.022, 0.028, 0.048],
            haze_density: 0.022,
            exposure: 1.15,
            clear: [0.01, 0.01, 0.015],
            bands: 5,
            ambient: 0.06,
            headlight: 0.65,
            headlight_range: 14.0,
            headlight_falloff: 1.35,
            recede: true,
            recede_distance: 26.0,
            desat_start: 4.0,
            desat_amount: 0.62,
            dim_floor: 0.65,
            shadow_style: true,
            glow: true,
            glow_gain: 2.0,
            warm_key: [1.12, 0.96, 0.72],
            warm_strength: 0.6,
            textures: true,
            bloom: BloomMode::Smooth,
            bloom_strength: 0.65,
            bloom_strength_banded: 1.5,
            bloom_threshold: 0.95,
            time: 0.0,
            hdr_headroom: 1.0,
            materials: true,
            bright_bands: false,
            bright_threshold: 0.92,
            bright_top: 1.55,
            bright_tint: [1.15, 1.02, 0.82],
            transparent: true,
            lights: LightMode::Authored,
            shadows: true,
            ao: true,
            props: true,
            bands_traced: 0,
            recede_traced: false,
            light_floor: 0.4,
            fill: false,
            sky_light: true,
            ego: true,
            pt_quality: PtQuality::Medium,
        }
    }
}

/// CPU mirror of the shader's light banding (`band` in scene.wgsl): `x` quantized to `n` steps
/// evenly spaced in sqrt space, rounding to nearest, with a smoothed step `w` band units wide.
/// Above the top band level `((n-1)/n)^2` the input passes through, so only the dark range steps.
/// `n == 0` returns `x` unchanged.
pub fn band(x: f32, n: u32, w: f32) -> f32 {
    if n == 0 {
        return x;
    }
    let n = n as f32;
    let cap = ((n - 1.0) / n).powi(2);
    let k = x.clamp(0.0, cap).sqrt() * n + 0.5;
    let i = k.floor();
    let e = w.clamp(1e-3, 0.5);
    let t = ((k - i - (1.0 - e)) / e).clamp(0.0, 1.0);
    let q = (i + t * t * (3.0 - 2.0 * t)) / n;
    q * q + (x - cap).max(0.0)
}

/// Animated intensity of `light` at `time` seconds.
pub fn light_intensity(light: &Light, time: f32) -> f32 {
    let Some(a) = &light.anim else { return light.intensity };
    let period = a.period.max(1e-3);
    let ph = time / period + a.phase;
    let t = match a.kind {
        // 0 at intensity, 1 at alt_intensity.
        LightAnimKind::Smooth => 0.5 - 0.5 * (ph * std::f32::consts::TAU).cos(),
        LightAnimKind::Blink => {
            if ph.rem_euclid(1.0) < 0.5 {
                0.0
            } else {
                1.0
            }
        }
        LightAnimKind::Flicker => {
            // Eight random steps per period; mostly on, with dips toward alt_intensity.
            let step = (ph * 8.0).floor() as i64 as u64;
            let mut h = step.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (a.phase.to_bits() as u64);
            h ^= h >> 29;
            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h ^= h >> 32;
            let r = (h & 0xFFFF) as f32 / 65535.0;
            if r < 0.35 { 1.0 - r / 0.35 * 0.4 } else { 0.0 }
        }
    };
    light.intensity + (a.alt_intensity - light.intensity) * t
}

/// Most lights the shader indexes (one vec4 each, a 16 KiB uniform). Surfaces naming a light
/// beyond this get full intensity.
pub const MAX_LIGHTS: usize = 1024;
const BLOOM_MAX_MIPS: u32 = 6;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    haze: [f32; 4],
    look0: [f32; 4],
    look1: [f32; 4],
    warm: [f32; 4],
    look2: [f32; 4],
    look3: [f32; 4],
    look4: [f32; 4],
    bright_tint: [f32; 4],
    inv_view_proj: [[f32; 4]; 4],
    look5: [f32; 4],
    look6: [f32; 4],
    look7: [f32; 4],
}

/// What the scene pass writes. Everything but `Shaded` is for capture sets: flat, unlit
/// channels a person or a model can read (see `Renderer::render_debug`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DebugOutput {
    Shaded = 0,
    /// Texture (or flat colour) times nothing: no light, no fog.
    Albedo = 1,
    /// Emissive and glow-mask contribution only.
    Emissive = 2,
    /// World-space normal including normal maps, as n * 0.5 + 0.5.
    Normal = 3,
    /// Linear view distance in world units in red (read back from a float target).
    Depth = 4,
    /// Cell id as a flat colour.
    CellId = 5,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TonemapParams {
    exposure: f32,
    encode_srgb: f32,
    bloom_mode: f32,
    bloom_strength: f32,
    headroom: f32,
    roll_off: f32,
    _pad: [f32; 2],
}

struct Targets {
    size: (u32, u32),
    hdr_tex: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    /// Samples the depth target, for the transparent pass (liquid thickness, underwater fog).
    depth_bg: wgpu::BindGroup,
    tonemap_bg: wgpu::BindGroup,
    /// Bloom mip views (half resolution down), and a bind group sampling each as a source.
    bloom_views: Vec<wgpu::TextureView>,
    bloom_src_bgs: Vec<wgpu::BindGroup>,
    /// Bind group sampling the HDR target, for the prefilter pass.
    hdr_src_bg: wgpu::BindGroup,
}

struct Bloom {
    bgl: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    sampler: wgpu::Sampler,
    prefilter: wgpu::RenderPipeline,
    down: wgpu::RenderPipeline,
    up: wgpu::RenderPipeline,
}

/// A cell's liquid, for the underwater tint: surface height (world units), [`mesh::LIQUIDS`]
/// index, colour.
#[derive(Debug, Clone, Copy)]
struct CellMedium {
    height: f32,
    kind: u32,
    color: [f32; 3],
}

/// What inferred-light setup found, for logs and reports.
#[derive(Debug, Clone, Default)]
pub struct LightInfo {
    pub stats: lights::Stats,
    pub emitters: usize,
    pub sun: Option<lights::Sun>,
    /// Ray-query shadows available (acceleration structure built).
    pub ray_query: bool,
    pub shadow_triangles: u32,
    /// Overlap layers in the acceleration structure (1 when no cells overlap).
    pub shadow_layers: u32,
    pub as_millis: f64,
    /// Ray-traced lighting (lightmap) stats, when ray queries are available.
    pub gi: Option<gi::GiStats>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LightGlobals {
    sun_dir: [f32; 4],
    sun_col: [f32; 4],
    sky_col: [f32; 4],
    params: [f32; 4],
}

/// Most shadow rays per pixel for emitters (the sun gets its own).
const SHADOW_RAYS: f32 = 3.0;
/// Lightmap sweeps run on the first ray-traced frame.
const GI_WARMUP: u32 = 24;
/// Sweeps accumulated for the exposure fit.
const GI_CALIBRATE: u32 = 16;

/// Buffers of the old (per-pixel) inferred lights, bound with the ray-traced lighting.
struct LightBufs {
    ubuf: wgpu::Buffer,
    ebuf: wgpu::Buffer,
    cbuf: wgpu::Buffer,
    lbuf: wgpu::Buffer,
    pbuf: wgpu::Buffer,
    rbuf: wgpu::Buffer,
}

/// What building the ray-traced lighting needs, kept until its first use (and for rebuilding
/// the acceleration structure when geometry moves).
struct GiSource {
    /// The level as last seen (cell heights and lights follow `refresh_geometry`).
    level: Level,
    tex: gi::GiTex,
    fixtures: Vec<gi::Fixture>,
    shadow_layers: Vec<u8>,
    shadow_masks: Vec<u8>,
    ext: gi_gpu::GiExternal,
    /// Cell heights the lightmap texels were placed for.
    heights: Vec<(i32, i32)>,
}

struct GiDummy {
    params: wgpu::Buffer,
    view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    storage: wgpu::Buffer,
}

impl GiDummy {
    fn new(device: &wgpu::Device) -> GiDummy {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gi stand-in"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let buf = |label, size, usage| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        GiDummy {
            params: buf("gi stand-in params", std::mem::size_of::<gi_gpu::GiParams>() as u64, wgpu::BufferUsages::UNIFORM),
            view: tex.create_view(&Default::default()),
            sampler: device.create_sampler(&Default::default()),
            storage: buf("gi stand-in storage", 64, wgpu::BufferUsages::STORAGE),
        }
    }
}

/// Per-cell index ranges.
#[derive(Debug, Clone, Default)]
struct CellRanges {
    opaque: Range<u32>,
    glass: Range<u32>,
    liquid: Range<u32>,
}

pub struct Renderer {
    output_format: wgpu::TextureFormat,
    scene_pipeline: wgpu::RenderPipeline,
    glass_pipeline: wgpu::RenderPipeline,
    /// `fs_main` / `fs_glass` specialised for inferred lights.
    scene_inferred_pipeline: wgpu::RenderPipeline,
    glass_inferred_pipeline: wgpu::RenderPipeline,
    liquid_pipeline: wgpu::RenderPipeline,
    underwater_pipeline: wgpu::RenderPipeline,
    depth_bgl: wgpu::BindGroupLayout,
    cell_media: Vec<Option<CellMedium>>,
    translucent_layer: Vec<bool>,
    /// Inferred lights: emitters, per-cell lists, portals, sun (group 3).
    light_bg: wgpu::BindGroup,
    light_info: LightInfo,
    light_bgl: wgpu::BindGroupLayout,
    light_bufs: LightBufs,
    /// Shadow rays and ray-traced lighting (with ray queries); rebuilt when geometry moves.
    ray_scene: Option<rt::RayScene>,
    /// Ray-traced lighting (with ray queries), built on first use: what the build needs, the
    /// scene (lightmap layout, emitters; texels only on the GPU), GPU state, pipelines.
    gi_src: Option<GiSource>,
    gi_scene: Option<gi::GiScene>,
    gi: Option<gi_gpu::GiGpu>,
    /// Stand-in lightmap resources bound until the real ones exist.
    gi_dummy: Option<GiDummy>,
    /// The lightmap did not fit: inferred lights keep the old per-pixel path.
    gi_failed: bool,
    /// Geometry moved since the acceleration structure was built (rebuilt on the next inferred
    /// frame).
    geo_pending: Option<LevelMesh>,
    /// Path-traced lighting (with ray queries), built on first use.
    pt: Option<Box<pt_gpu::PtGpu>>,
    pt_ext: Option<pt_gpu::PtExternal>,
    /// It did not fit (or there are no ray queries): traced lights fall back to authored ones.
    pt_failed: bool,
    pt_pending: bool,
    scene_gi_pipeline: Option<wgpu::RenderPipeline>,
    glass_gi_pipeline: Option<wgpu::RenderPipeline>,
    /// Fills pixels no cell covered with the level's sky (when it has a textured one).
    backdrop_pipeline: wgpu::RenderPipeline,
    sky_layer: Option<u32>,
    /// Texture layers from here on are in the sky array.
    first_sky: u32,
    tonemap_pipeline: wgpu::RenderPipeline,
    tonemap_bgl: wgpu::BindGroupLayout,
    globals_buf: wgpu::Buffer,
    lights_buf: wgpu::Buffer,
    globals_bg: wgpu::BindGroup,
    tonemap_buf: wgpu::Buffer,
    clip_bgl: wgpu::BindGroupLayout,
    clip_buf: wgpu::Buffer,
    clip_bg: wgpu::BindGroup,
    clip_data: Vec<f32>,
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    material_layer: Vec<Option<u32>>,
    cell_ranges: Vec<CellRanges>,
    lights: Vec<Light>,
    light_data: Vec<[f32; 4]>,
    bloom: Bloom,
    texture_layers: (u32, u32),
    targets: Option<Targets>,
    /// Billboards for `Level::props`; `None` when there are none to draw.
    props: Option<props::Props>,
    debug_output: DebugOutput,
    pub look: Look,
}

/// Vertex attributes of [`Vertex`].
pub(crate) fn scene_attrs() -> [wgpu::VertexAttribute; 12] {
    wgpu::vertex_attr_array![
        0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Float32x3,
        4 => Float32x3, 5 => Uint32, 6 => Uint32, 7 => Uint32,
        8 => Float32x4, 9 => Uint32, 10 => Uint32, 11 => Float32x2
    ]
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

fn texture_entry(binding: u32, filterable: bool, dim: wgpu::TextureViewDimension) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: dim,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn fullscreen_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    fs: &str,
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState { module, entry_point: Some("vs_main"), compilation_options: Default::default(), buffers: &[] },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fs),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// Upload `images` (the walls or the skies of a level) as one 2D array with full mip chains.
/// Returns the texture and (layers, size); images past the device's layer limit are left out.
fn upload_textures(device: &wgpu::Device, queue: &wgpu::Queue, label: &str, images: &[textures::Image]) -> (wgpu::Texture, (u32, u32)) {
    let limits = device.limits();
    let max_layers = limits.max_texture_array_layers.min(mesh::NO_LAYER);
    let layers = (images.len() as u32).min(max_layers);
    let size = if layers == 0 { 1 } else { LevelTextures::layer_size(images, limits.max_texture_dimension_2d) };
    let mips = 32 - size.leading_zeros();
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: layers.max(1) },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
    });
    let upload = |layer: u32, levels: &[Vec<u8>]| {
        for (m, data) in levels.iter().enumerate() {
            let s = (size >> m).max(1);
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: m as u32,
                    origin: wgpu::Origin3d { x: 0, y: 0, z: layer },
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * s), rows_per_image: Some(s) },
                wgpu::Extent3d { width: s, height: s, depth_or_array_layers: 1 },
            );
        }
    };
    if layers == 0 {
        upload(0, &[vec![255, 255, 255, 255]]);
    }
    for (l, img) in images.iter().take(layers as usize).enumerate() {
        upload(l as u32, &textures::mip_chain(img, size));
    }
    (tex, (layers, size))
}

/// Texture layer of the first textured sky surface in the level, for the backdrop.
fn sky_material_layer(level: &Level, material_layer: &[Option<u32>]) -> Option<u32> {
    level.cells.iter().find_map(|c| {
        let edges = c.edges.iter().flat_map(|e| [e.wall.as_ref(), e.upper.as_ref(), e.lower.as_ref()]).flatten();
        [&c.ceiling, &c.floor]
            .into_iter()
            .chain(edges)
            .filter(|s| s.mode == sl_map::SurfaceMode::Sky)
            .find_map(|s| material_layer.get(s.material as usize).copied().flatten())
    })
}

/// Upload normal maps as an Rg8 array with the albedo array's layer layout and size. Layers
/// without a normal map stay zero, which the shader reads as "flat". With no normal maps at all
/// it is a single 1x1 zero layer.
fn upload_normals(device: &wgpu::Device, queue: &wgpu::Queue, textures: &LevelTextures, (layers, size): (u32, u32)) -> wgpu::Texture {
    let any = textures.normal.iter().take(layers as usize).any(|g| g.is_some());
    let (size, layers) = if any { (size, layers) } else { (1, 1) };
    let mips = 32 - size.leading_zeros();
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("normal maps"),
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: layers.max(1) },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rg8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
    });
    if !any {
        return tex;
    }
    for (l, img) in textures.normal.iter().take(layers as usize).enumerate() {
        let Some(img) = img else { continue };
        for (m, data) in textures::normal_chain(img, size).iter().enumerate() {
            let s = (size >> m).max(1);
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: m as u32,
                    origin: wgpu::Origin3d { x: 0, y: 0, z: l as u32 },
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(2 * s), rows_per_image: Some(s) },
                wgpu::Extent3d { width: s, height: s, depth_or_array_layers: 1 },
            );
        }
    }
    tex
}

/// Upload glow masks as an R8 array with the same layer layout and size as the albedo array.
/// Layers without a mask stay zero (wgpu zero-initialises textures). With no masks at all it is
/// a single 1x1 zero layer.
fn upload_glow(device: &wgpu::Device, queue: &wgpu::Queue, textures: &LevelTextures, (layers, size): (u32, u32)) -> wgpu::Texture {
    let any = textures.glow.iter().take(layers as usize).any(|g| g.is_some());
    let (size, layers) = if any { (size, layers) } else { (1, 1) };
    let mips = 32 - size.leading_zeros();
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("glow masks"),
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: layers.max(1) },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
    });
    if !any {
        return tex;
    }
    for (l, img) in textures.glow.iter().take(layers as usize).enumerate() {
        let Some(img) = img else { continue };
        for (m, data) in textures::mask_chain(img, size).iter().enumerate() {
            let s = (size >> m).max(1);
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: m as u32,
                    origin: wgpu::Origin3d { x: 0, y: 0, z: l as u32 },
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(s), rows_per_image: Some(s) },
                wgpu::Extent3d { width: s, height: s, depth_or_array_layers: 1 },
            );
        }
    }
    tex
}

impl Renderer {
    fn geometry_buffers(device: &wgpu::Device, mesh: &LevelMesh) -> (wgpu::Buffer, wgpu::Buffer) {
        // Avoid zero-sized buffers for empty levels.
        let verts: &[u8] = if mesh.vertices.is_empty() { &[0; 128] } else { bytemuck::cast_slice(&mesh.vertices) };
        let idx: &[u8] = if mesh.indices.is_empty() { &[0; 16] } else { bytemuck::cast_slice(&mesh.indices) };
        let vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("level vertices"),
            contents: verts,
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("level indices"),
            contents: idx,
            usage: wgpu::BufferUsages::INDEX,
        });

        (vbuf, ibuf)
    }

    /// Refresh moving floors, ceilings and adjoining walls without reloading textures.
    /// With ray queries the acceleration structure (and the lightmap texels on moved surfaces)
    /// follow on the next inferred-lights frame.
    pub fn refresh_geometry(&mut self, device: &wgpu::Device, level: &Level) {
        let mut mesh = LevelMesh::build_with(level, &self.material_layer, &self.translucent_layer);
        if let Some(s) = &self.gi_scene {
            s.atlas.assign(&mut mesh);
        }
        (self.vbuf, self.ibuf) = Self::geometry_buffers(device, &mesh);
        self.cell_ranges = Self::ranges(&mesh);
        self.cell_media = Self::media(level);
        if let Some(p) = &mut self.props {
            p.set_heights(level);
        }
        // Light switches and triggers change intensities and animations in place.
        self.lights = level.lights.iter().take(MAX_LIGHTS).cloned().collect();
        if let Some(src) = &mut self.gi_src {
            for (d, c) in src.level.cells.iter_mut().zip(&level.cells) {
                d.floor_h = c.floor_h;
                d.ceil_h = c.ceil_h;
            }
            src.level.lights.clone_from(&level.lights);
            if self.ray_scene.is_some() {
                self.geo_pending = Some(mesh);
            }
            self.pt_pending = self.pt.is_some();
        }
    }

    fn ranges(mesh: &LevelMesh) -> Vec<CellRanges> {
        mesh.cells.iter().map(|c| CellRanges { opaque: c.indices.clone(), glass: c.glass.clone(), liquid: c.liquid.clone() }).collect()
    }

    fn media(level: &Level) -> Vec<Option<CellMedium>> {
        level
            .cells
            .iter()
            .map(|c| {
                let m = level.media.get(c.medium? as usize)?;
                (m.height > c.floor_h).then(|| CellMedium {
                    height: m.height as f32 / UNITS as f32,
                    kind: mesh::liquid_index(&m.kind),
                    color: m.color,
                })
            })
            .collect()
    }

    /// `output_format` is the format of the view passed to [`Renderer::render`] (swapchain or
    /// offscreen texture). sRGB, non-sRGB and `Rgba16Float` (extended-range, linear) all work.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        level: &Level,
        textures: &LevelTextures,
        output_format: wgpu::TextureFormat,
    ) -> Renderer {
        let (wall_images, sky_images) = textures.images.split_at(textures.walls());
        let (tex, texture_layers) = upload_textures(device, queue, "material textures", wall_images);
        let (sky_tex, sky_layers) = upload_textures(device, queue, "sky textures", sky_images);
        // Layers count through the walls, then the skies; past a device limit it is flat colour.
        let first_sky = wall_images.len() as u32;
        let material_layer: Vec<Option<u32>> = textures
            .material_layer
            .iter()
            .map(|l| l.filter(|&l| l < mesh::NO_LAYER && if l < first_sky { l < texture_layers.0 } else { l - first_sky < sky_layers.0 }))
            .collect();
        let glow_tex = upload_glow(device, queue, textures, texture_layers);
        let normal_tex = upload_normals(device, queue, textures, texture_layers);
        let translucent_layer: Vec<bool> = textures.images.iter().map(|i| i.has_partial_alpha()).collect();
        let mesh = LevelMesh::build_with(level, &material_layer, &translucent_layer);

        let (shadow_layers, shadow_masks) = rt::overlap_layers(level);
        let ray_scene = rt::build(device, queue, &mesh, &shadow_layers);
        let rq = ray_scene.is_some();
        // Ray-traced lighting needs ray queries; it is built on first use (`ensure_gi`). The
        // scene shader carries its entry points whenever ray queries are there.
        let gi_src = if rq { include_str!("scene_gi.wgsl") } else { include_str!("gi_none.wgsl") };
        let scene_src = if rq {
            format!("enable wgpu_ray_query;\n{}{}{}", include_str!("scene.wgsl"), include_str!("shadow_rq.wgsl"), gi_src)
        } else {
            format!("{}{}{}", include_str!("scene.wgsl"), include_str!("shadow_none.wgsl"), gi_src)
        };
        let scene_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene.wgsl"),
            source: wgpu::ShaderSource::Wgsl(scene_src.into()),
        });
        let tonemap_shader = device.create_shader_module(wgpu::include_wgsl!("tonemap.wgsl"));
        let bloom_shader = device.create_shader_module(wgpu::include_wgsl!("bloom.wgsl"));

        let globals_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("globals"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                uniform_entry(1, wgpu::ShaderStages::FRAGMENT),
                texture_entry(2, true, wgpu::TextureViewDimension::D2Array),
                sampler_entry(3),
                texture_entry(4, true, wgpu::TextureViewDimension::D2Array),
                texture_entry(5, true, wgpu::TextureViewDimension::D2Array),
                texture_entry(6, true, wgpu::TextureViewDimension::D2Array),
            ],
        });
        let tonemap_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tonemap"),
            entries: &[
                texture_entry(0, false, wgpu::TextureViewDimension::D2),
                uniform_entry(1, wgpu::ShaderStages::FRAGMENT),
                texture_entry(2, true, wgpu::TextureViewDimension::D2),
                sampler_entry(3),
            ],
        });
        let bloom_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom"),
            entries: &[
                texture_entry(0, true, wgpu::TextureViewDimension::D2),
                sampler_entry(1),
                uniform_entry(2, wgpu::ShaderStages::FRAGMENT),
            ],
        });

        let globals_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lights_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lights"),
            size: (MAX_LIGHTS * 16) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let material_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("material"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });
        let tex_view = tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let sky_view = sky_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let glow_view = glow_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let normal_view = normal_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let globals_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals"),
            layout: &globals_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: globals_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: lights_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&tex_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&material_sampler) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&glow_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&normal_view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&sky_view) },
            ],
        });
        let tonemap_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tonemap params"),
            size: std::mem::size_of::<TonemapParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let clip_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("clip"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(CLIP_STRIDE),
                },
                count: None,
            }],
        });
        let (clip_buf, clip_bg) = Self::clip_buffer(device, &clip_bgl, 64);
        let depth_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene depth"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let sky_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("gi sky"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let (light_bgl, light_bufs, light_info) = Self::light_setup(device, level, textures, ray_scene.as_ref(), &shadow_masks);
        let gi_dummy = rq.then(|| GiDummy::new(device));
        let light_bg = Self::light_bind_group(device, &light_bgl, &light_bufs, ray_scene.as_ref(), None, gi_dummy.as_ref());
        let gi_tex = gi::GiTex::new(level, textures, &material_layer);
        let gi_sky = match gi_tex.sky_layer {
            Some(l) if l >= first_sky => (sky_view.clone(), l - first_sky),
            l => (tex_view.clone(), l.unwrap_or(0)),
        };
        let gi_source = rq.then(|| GiSource {
            level: level.clone(),
            tex: gi_tex,
            fixtures: gi::level_fixtures(level),
            shadow_layers: shadow_layers.clone(),
            shadow_masks: shadow_masks.clone(),
            ext: gi_gpu::GiExternal { lights_buf: lights_buf.clone(), light_count: level.lights.len().min(MAX_LIGHTS), sky_view: gi_sky.0, sky_view_layer: gi_sky.1, sky_sampler: sky_sampler.clone() },
            heights: level.cells.iter().map(|c| (c.floor_h, c.ceil_h)).collect(),
        });
        let trans_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("transparent"),
            bind_group_layouts: &[Some(&globals_bgl), Some(&clip_bgl), Some(&depth_bgl), Some(&light_bgl)],
            immediate_size: 0,
        });

        let scene_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene"),
            bind_group_layouts: &[Some(&globals_bgl), Some(&clip_bgl), None, Some(&light_bgl)],
            immediate_size: 0,
        });
        let tonemap_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tonemap"),
            bind_group_layouts: &[Some(&tonemap_bgl)],
            immediate_size: 0,
        });
        let bloom_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bloom"),
            bind_group_layouts: &[Some(&bloom_bgl)],
            immediate_size: 0,
        });

        let attrs = scene_attrs();
        let scene_pipeline_for = |fs: &str| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scene"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &scene_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &attrs,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &scene_shader,
                entry_point: Some(fs),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let scene_pipeline = scene_pipeline_for("fs_main");
        let scene_inferred_pipeline = scene_pipeline_for("fs_main_inferred");
        let scene_gi_pipeline = rq.then(|| scene_pipeline_for("fs_main_gi"));
        let backdrop_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky backdrop"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState { module: &scene_shader, entry_point: Some("vs_backdrop"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &scene_shader,
                entry_point: Some("fs_backdrop"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let alpha_blend = Some(wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        });
        // Transparent surfaces: depth-tested against the opaque scene, never written, back faces
        // culled (liquids carry an up- and a down-facing copy).
        let trans_pipeline = |label: &str, fs: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&trans_layout),
                vertex: wgpu::VertexState {
                    module: &scene_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<Vertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &attrs,
                    })],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &scene_shader,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend: alpha_blend, write_mask: wgpu::ColorWrites::ALL })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let glass_pipeline = trans_pipeline("glass", "fs_glass");
        let glass_inferred_pipeline = trans_pipeline("glass inferred", "fs_glass_inferred");
        let glass_gi_pipeline = rq.then(|| trans_pipeline("glass gi", "fs_glass_gi"));
        let liquid_pipeline = trans_pipeline("liquid", "fs_liquid");
        let underwater_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("underwater"),
            layout: Some(&trans_layout),
            vertex: wgpu::VertexState { module: &scene_shader, entry_point: Some("vs_backdrop"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &scene_shader,
                entry_point: Some("fs_underwater"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend: alpha_blend, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let sky_layer = sky_material_layer(level, &material_layer);
        let tonemap_pipeline =
            fullscreen_pipeline(device, "tonemap", &tonemap_layout, &tonemap_shader, "fs_main", output_format, None);
        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent::REPLACE,
        };
        let bloom = Bloom {
            prefilter: fullscreen_pipeline(device, "bloom prefilter", &bloom_layout, &bloom_shader, "fs_prefilter", HDR_FORMAT, None),
            down: fullscreen_pipeline(device, "bloom down", &bloom_layout, &bloom_shader, "fs_down", HDR_FORMAT, None),
            up: fullscreen_pipeline(device, "bloom up", &bloom_layout, &bloom_shader, "fs_up", HDR_FORMAT, Some(additive)),
            params: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bloom params"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("bloom"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            bgl: bloom_bgl,
        };

        let (vbuf, ibuf) = Self::geometry_buffers(device, &mesh);
        let props = props::Props::new(device, queue, level, &textures.props, [&globals_bgl, &clip_bgl, &light_bgl], &scene_shader);

        let pt_ext = rq.then(|| pt_gpu::PtExternal {
            globals_bgl: globals_bgl.clone(),
            clip_bgl: clip_bgl.clone(),
            depth_bgl: depth_bgl.clone(),
            sprite_bgl: props.as_ref().map(|p| p.sprite_bgl.clone()),
            lights_buf: lights_buf.clone(),
            tex: tex_view.clone(),
            glow: glow_view.clone(),
            sky: sky_view.clone(),
            sampler: material_sampler.clone(),
            first_sky,
        });

        Renderer {
            output_format,
            scene_pipeline,
            glass_pipeline,
            scene_inferred_pipeline,
            glass_inferred_pipeline,
            liquid_pipeline,
            underwater_pipeline,
            depth_bgl,
            cell_media: Self::media(level),
            translucent_layer,
            light_bg,
            light_info,
            light_bgl,
            light_bufs,
            ray_scene,
            gi_src: gi_source,
            gi_scene: None,
            gi: None,
            gi_dummy,
            gi_failed: false,
            geo_pending: None,
            pt: None,
            pt_ext,
            pt_failed: false,
            pt_pending: false,
            scene_gi_pipeline,
            glass_gi_pipeline,
            backdrop_pipeline,
            sky_layer,
            first_sky,
            tonemap_pipeline,
            tonemap_bgl,
            globals_buf,
            lights_buf,
            globals_bg,
            tonemap_buf,
            clip_bgl,
            clip_buf,
            clip_bg,
            clip_data: Vec::new(),
            vbuf,
            ibuf,
            material_layer,
            cell_ranges: Self::ranges(&mesh),
            lights: level.lights.iter().take(MAX_LIGHTS).cloned().collect(),
            light_data: Vec::new(),
            bloom,
            texture_layers,
            targets: None,
            props,
            debug_output: DebugOutput::Shaded,
            look: Look::default(),
        }
    }

    /// Derive inferred lights and upload them: (layout, buffers, info). With `ray` the layout
    /// also carries the acceleration structure for shadow rays and the ray-traced lighting.
    fn light_setup(device: &wgpu::Device, level: &Level, textures: &LevelTextures, ray: Option<&rt::RayScene>, shadow_masks: &[u8]) -> (wgpu::BindGroupLayout, LightBufs, LightInfo) {
        let inf = lights::infer(level, textures);
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let mut entries = vec![uniform_entry(0, wgpu::ShaderStages::FRAGMENT), storage(1), storage(2), storage(3), storage(4), storage(6)];
        if ray.is_some() {
            let fs = wgpu::ShaderStages::FRAGMENT;
            entries.push(wgpu::BindGroupLayoutEntry { binding: 5, visibility: fs, ty: wgpu::BindingType::AccelerationStructure { vertex_return: false }, count: None });
            entries.push(uniform_entry(7, fs));
            entries.push(texture_entry(8, true, wgpu::TextureViewDimension::D2));
            entries.push(texture_entry(9, true, wgpu::TextureViewDimension::D2));
            entries.push(sampler_entry(10));
            entries.push(storage(11));
            entries.push(storage(12));
            entries.push(texture_entry(13, true, wgpu::TextureViewDimension::D2));
            entries.push(texture_entry(14, true, wgpu::TextureViewDimension::D2));
        }
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("inferred lights"), entries: &entries });
        let (sun_dir, sun_col) = match inf.sun {
            Some(s) => ([s.dir.x, s.dir.y, s.dir.z, 1.0], [s.color[0], s.color[1], s.color[2], lights::SUN_K * inf.sky_scale]),
            None => ([0.0, 1.0, 0.0, 0.0], [0.0; 4]),
        };
        let lgl = LightGlobals {
            sun_dir,
            sun_col,
            sky_col: [inf.sky_color[0], inf.sky_color[1], inf.sky_color[2], lights::SKY_K * inf.sky_scale],
            params: [lights::AMBIENT_INDOOR, lights::AMBIENT_SKY, lights::LIFT, SHADOW_RAYS],
        };
        let buf = |label, contents: &[u8], usage| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage });
        let st = wgpu::BufferUsages::STORAGE;
        let (cells, list, refs) = inf.cell_words(shadow_masks);
        let bufs = LightBufs {
            ubuf: buf("light globals", bytemuck::bytes_of(&lgl), wgpu::BufferUsages::UNIFORM),
            ebuf: buf("emitters", bytemuck::cast_slice(&inf.emitter_words(level)), st),
            rbuf: buf("light portal refs", bytemuck::cast_slice(&refs), st),
            cbuf: buf("cell lights", bytemuck::cast_slice(&cells), st),
            lbuf: buf("light entries", bytemuck::cast_slice(&list), st),
            pbuf: buf("light portals", bytemuck::cast_slice(&inf.portal_words()), st),
        };
        let info = LightInfo {
            emitters: inf.emitters.len(),
            sun: inf.sun,
            ray_query: ray.is_some(),
            shadow_triangles: ray.map_or(0, |r| r.triangles),
            shadow_layers: ray.map_or(0, |r| r.layers),
            as_millis: ray.map_or(0.0, |r| r.millis),
            stats: inf.stats,
            gi: None,
        };
        (bgl, bufs, info)
    }

    /// Group 3: inferred lights, the acceleration structure and the lightmap (or stand-ins).
    fn light_bind_group(device: &wgpu::Device, bgl: &wgpu::BindGroupLayout, b: &LightBufs, ray: Option<&rt::RayScene>, gi: Option<&gi_gpu::GiGpu>, dummy: Option<&GiDummy>) -> wgpu::BindGroup {
        let e = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let tv = wgpu::BindingResource::TextureView;
        let mut entries = vec![
            e(0, b.ubuf.as_entire_binding()),
            e(1, b.ebuf.as_entire_binding()),
            e(2, b.cbuf.as_entire_binding()),
            e(3, b.lbuf.as_entire_binding()),
            e(4, b.pbuf.as_entire_binding()),
            e(6, b.rbuf.as_entire_binding()),
        ];
        if let Some(r) = ray {
            entries.push(e(5, r.tlas.as_binding()));
            match (gi, dummy) {
                (Some(g), _) => entries.extend([
                    e(7, g.params_buf.as_entire_binding()),
                    e(8, tv(&g.view_d)),
                    e(9, tv(&g.view_i)),
                    e(10, wgpu::BindingResource::Sampler(&g.sampler)),
                    e(11, g.geo_buf.as_entire_binding()),
                    e(12, g.list_buf.as_entire_binding()),
                    e(13, tv(&g.view_x)),
                    e(14, tv(&g.view_a)),
                ]),
                (None, Some(d)) => entries.extend([
                    e(7, d.params.as_entire_binding()),
                    e(8, tv(&d.view)),
                    e(9, tv(&d.view)),
                    e(10, wgpu::BindingResource::Sampler(&d.sampler)),
                    e(11, d.storage.as_entire_binding()),
                    e(12, d.storage.as_entire_binding()),
                    e(13, tv(&d.view)),
                    e(14, tv(&d.view)),
                ]),
                (None, None) => unreachable!("ray queries come with lightmap stand-ins"),
            }
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("inferred lights"), layout: bgl, entries: &entries })
    }

    /// Build the ray-traced lighting on its first use (no-op once built, or without ray queries,
    /// or when the lightmap does not fit the device: then inferred lights keep the old path).
    pub fn ensure_gi(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.gi.is_some() || self.gi_failed || self.ray_scene.is_none() {
            return;
        }
        let Some(src) = &self.gi_src else { return };
        let t0 = std::time::Instant::now();
        let mut mesh = LevelMesh::build_with(&src.level, &self.material_layer, &self.translucent_layer);
        let atlas = (std::env::var_os("SL_NO_GI").is_none()).then(|| gi::Atlas::build(&mesh)).flatten().filter(|a| {
            let lim = device.limits();
            let texel_bytes = a.texels() as u64 * 64;
            let atlas_bytes = a.width as u64 * a.height as u64 * 8;
            let fits = a.width <= lim.max_texture_dimension_2d
                && a.height <= lim.max_texture_dimension_2d
                && texel_bytes.max(atlas_bytes) <= lim.max_buffer_size.min(lim.max_storage_buffer_binding_size as u64);
            if !fits {
                eprintln!("ray-traced lighting off: lightmap {}x{} ({} texels) exceeds device limits", a.width, a.height, a.texels());
            }
            fits
        });
        let Some(atlas) = atlas else {
            self.gi_failed = true;
            return;
        };
        atlas.assign(&mut mesh);
        let mut scene = gi::GiScene::build(&src.level, &mesh, atlas, &src.tex, &src.fixtures);
        if let Ok(v) = std::env::var("SL_GI_DEBUG") {
            for c in v.split(',').filter_map(|c| c.parse::<usize>().ok()) {
                scene.debug_cell(c);
            }
        }
        // The acceleration structure must match this mesh (triangle order).
        self.geo_pending = None;
        self.ray_scene = rt::build(device, queue, &mesh, &src.shadow_layers);
        let Some(ray) = &self.ray_scene else {
            self.gi_failed = true;
            return;
        };
        let tri_normal = |t: u32| Vec3::from(mesh.vertices[mesh.indices[t as usize * 3] as usize].normal);
        let g = gi_gpu::GiGpu::new(device, &mut scene, ray, &tri_normal, &src.shadow_masks, src.ext.clone());
        (self.vbuf, self.ibuf) = Self::geometry_buffers(device, &mesh);
        self.cell_ranges = Self::ranges(&mesh);
        let mut stats = scene.stats.clone();
        stats.millis = t0.elapsed().as_secs_f64() * 1000.0;
        self.light_info.gi = Some(stats);
        self.light_bg = Self::light_bind_group(device, &self.light_bgl, &self.light_bufs, Some(ray), Some(&g), None);
        let heights = src.level.cells.iter().map(|c| (c.floor_h, c.ceil_h)).collect();
        if let Some(src) = &mut self.gi_src {
            src.heights = heights;
        }
        self.gi = Some(g);
        self.gi_scene = Some(scene);
    }

    /// Geometry moved (doors, lifts): rebuild the acceleration structure, rebind, and move the
    /// lightmap texels of the cells that changed (and their neighbours), whose averages restart.
    fn apply_geometry(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let Some(mesh) = self.geo_pending.take() else { return };
        let Some(src) = &mut self.gi_src else { return };
        self.ray_scene = rt::build(device, queue, &mesh, &src.shadow_layers);
        let Some(ray) = &self.ray_scene else { return };
        if let (Some(g), Some(scene)) = (&mut self.gi, &mut self.gi_scene) {
            scene.set_mesh(&mesh, &src.tex);
            let tri_normal = |t: u32| Vec3::from(mesh.vertices[mesh.indices[t as usize * 3] as usize].normal);
            g.rebind(device, queue, scene, ray, &tri_normal);
            // Cells whose heights changed, and their neighbours (walls joining them).
            let lv = &src.level;
            let mut changed = vec![false; lv.cells.len()];
            for (c, cell) in lv.cells.iter().enumerate() {
                if src.heights.get(c).is_some_and(|&h| h != (cell.floor_h, cell.ceil_h)) {
                    changed[c] = true;
                    for nb in cell.edges.iter().filter_map(|e| e.neighbor) {
                        if let Some(x) = changed.get_mut(nb as usize) {
                            *x = true;
                        }
                    }
                }
            }
            if changed.iter().any(|&c| c) {
                let by_key: std::collections::HashMap<u64, usize> = mesh.polys.iter().enumerate().map(|(i, p)| (p.key, i)).collect();
                let mut first = 0u32;
                let mut out = Vec::new();
                for ch in &scene.atlas.charts {
                    let n = ch.w * ch.h;
                    if let Some(&pi) = by_key.get(&scene.atlas.key_of(ch)) {
                        if changed.get(mesh.polys[pi].cell as usize).copied().unwrap_or(false) && mesh.polys[pi].count >= 3 {
                            out.clear();
                            gi::chart_texels(&mesh, &scene.atlas, ch, pi, &mut out);
                            g.move_texels(queue, first, &out);
                        }
                    }
                    first += n;
                }
                src.heights = lv.cells.iter().map(|c| (c.floor_h, c.ceil_h)).collect();
            }
        }
        let ray = self.ray_scene.as_ref();
        self.light_bg = Self::light_bind_group(device, &self.light_bgl, &self.light_bufs, ray, self.gi.as_ref(), self.gi_dummy.as_ref());
    }

    /// Build the path-traced lighting on first use; `false` when it cannot run here (said once).
    pub fn ensure_pt(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        if self.pt.is_none() && !self.pt_failed {
            self.pt = match (&self.gi_src, &self.pt_ext) {
                (Some(src), Some(ext)) => {
                    let mesh = LevelMesh::build_with(&src.level, &self.material_layer, &self.translucent_layer);
                    pt_gpu::PtGpu::new(device, queue, &src.level, mesh, &src.tex, &src.fixtures, ext.clone()).map(Box::new)
                }
                _ => {
                    eprintln!("traced lights need ray queries, which this device lacks: showing authored light");
                    None
                }
            };
            self.pt_failed = self.pt.is_none();
            self.pt_pending = false;
        }
        self.pt.is_some()
    }

    /// Path-traced lighting stats, once it runs: what was set up, and GPU bytes used.
    pub fn pt_info(&self) -> Option<(&pt::PtStats, u64)> {
        self.pt.as_ref().map(|p| (p.stats(), p.memory()))
    }

    /// Start the traced picture's average over (as after a cut).
    pub fn pt_reset(&mut self) {
        if let Some(p) = &mut self.pt {
            p.reset_history();
        }
    }

    /// What inferred-light setup derived at load.
    pub fn light_info(&self) -> &LightInfo {
        &self.light_info
    }

    /// Whether `--lights inferred` uses ray-traced lighting (a lightmap updated over frames).
    pub fn gi_active(&self) -> bool {
        self.gi.is_some() || (self.gi_src.is_some() && self.ray_scene.is_some() && !self.gi_failed)
    }

    /// Lightmap updates for every texel to be touched once (1 unless the level is large).
    pub fn gi_sweep(&self) -> u32 {
        self.gi.as_ref().map_or(0, |g| g.sweep())
    }

    /// Sample counts of lightmap updates ([`gi_gpu::GiQuality::REALTIME`] by default).
    pub fn set_gi_quality(&mut self, q: gi_gpu::GiQuality) {
        if let Some(g) = &mut self.gi {
            g.quality = q;
        }
    }

    /// Animated light intensities at `look.time`.
    fn upload_lights(&mut self, queue: &wgpu::Queue) {
        let time = self.look.time;
        self.light_data.clear();
        self.light_data.extend(self.lights.iter().map(|l| {
            let [r, g, b] = l.color;
            [r, g, b, light_intensity(l, time)]
        }));
        if !self.light_data.is_empty() {
            queue.write_buffer(&self.lights_buf, 0, bytemuck::cast_slice(&self.light_data));
        }
    }

    /// Run `sweeps` full lightmap updates now (submitting as it goes, no waiting), so a still
    /// frame rendered next is converged. No-op without ray-traced lighting.
    pub fn gi_accumulate(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, sweeps: u32) {
        self.ensure_gi(device, queue);
        if self.gi.is_none() {
            return;
        }
        self.gi_calibrate(device, queue);
        self.upload_lights(queue);
        let Some(g) = &mut self.gi else { return };
        let mut left = sweeps * g.sweep();
        while left > 0 {
            let n = left.min(gi_gpu::SLOTS);
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("gi accumulate") });
            g.encode(queue, &mut enc, n);
            queue.submit([enc.finish()]);
            left -= n;
        }
    }

    /// Calibration on first use: a short accumulation, measure, fit the emitter gain, start
    /// over; accumulate again, measure the ambient each cell lacks and the exposure that matches
    /// the authored brightness, start over.
    fn gi_calibrate(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.gi.as_ref().is_none_or(|g| g.calibration.is_some()) {
            return;
        }
        let q = self.gi.as_ref().expect("checked").quality;
        // Marks the fit as running (the accumulation below calls back here).
        self.gi.as_mut().expect("checked").calibration = Some(Default::default());
        self.set_gi_quality(gi_gpu::GiQuality::STILL);
        self.gi_accumulate(device, queue, GI_CALIBRATE);
        let g = self.gi.as_mut().expect("checked");
        g.calibrate_gain(device, queue);
        let mut enc = device.create_command_encoder(&Default::default());
        g.reset(&mut enc);
        queue.submit([enc.finish()]);
        self.gi_accumulate(device, queue, GI_CALIBRATE);
        let level = &self.gi_src.as_ref().expect("gi built from a source").level;
        let g = self.gi.as_mut().expect("checked");
        let c = g.calibrate_ambient(device, queue, level);
        if std::env::var_os("SL_GI_DEBUG").is_some() {
            eprintln!("gi calibration: {c:?}");
        }
        g.calibration = Some(c);
        let mut enc = device.create_command_encoder(&Default::default());
        g.reset(&mut enc);
        queue.submit([enc.finish()]);
        g.quality = q;
    }

    /// Emitter gain the ray-traced lighting settled on (after the first accumulation).
    pub fn gi_exposure(&self) -> Option<f32> {
        self.gi.as_ref().and_then(|g| g.calibration).map(|c| c.gain)
    }

    /// What calibration found (after the first accumulation).
    pub fn gi_calibration(&self) -> Option<gi_gpu::GiCalibration> {
        self.gi.as_ref().and_then(|g| g.calibration)
    }

    fn clip_buffer(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, records: u64) -> (wgpu::Buffer, wgpu::BindGroup) {
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("clip regions"),
            size: records * CLIP_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("clip regions"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(CLIP_STRIDE),
                }),
            }],
        });
        (buf, bg)
    }

    pub fn output_format(&self) -> wgpu::TextureFormat {
        self.output_format
    }

    /// Whether the output is extended-range (linear `Rgba16Float`, values above 1.0 shown
    /// brighter than SDR white).
    pub fn hdr_output(&self) -> bool {
        self.output_format == wgpu::TextureFormat::Rgba16Float
    }

    pub fn cell_count(&self) -> usize {
        self.cell_ranges.len()
    }

    /// (texture array layers, layer edge in texels).
    pub fn texture_layers(&self) -> (u32, u32) {
        self.texture_layers
    }

    /// Select what the next [`Renderer::render`] calls write. With anything but
    /// [`DebugOutput::Shaded`], `render` stops after the scene pass (no bloom, no tonemap,
    /// `output` untouched) and the raw values are in [`Renderer::hdr_texture`] (Rgba16Float).
    pub fn set_debug_output(&mut self, d: DebugOutput) {
        self.debug_output = d;
    }

    /// The HDR scene target of the last frame (Rgba16Float, COPY_SRC), once rendered.
    pub fn hdr_texture(&self) -> Option<&wgpu::Texture> {
        self.targets.as_ref().map(|t| &t.hdr_tex)
    }

    /// (Re)create the HDR, depth and bloom targets if the size changed. Called by `render`.
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let (width, height) = (width.max(1), height.max(1));
        if self.targets.as_ref().is_some_and(|t| t.size == (width, height)) {
            return;
        }
        let size = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
        let mk_tex = |label, format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let hdr_tex = mk_tex(
            "hdr",
            HDR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
        );
        let hdr_view = hdr_tex.create_view(&Default::default());
        let depth_view = mk_tex("depth", DEPTH_FORMAT, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING)
            .create_view(&Default::default());
        let depth_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene depth"),
            layout: &self.depth_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&depth_view) }],
        });

        let (bw, bh) = ((width / 2).max(1), (height / 2).max(1));
        let mips = (31 - bw.min(bh).max(1).leading_zeros()).saturating_sub(2).clamp(1, BLOOM_MAX_MIPS);
        let bloom_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bloom"),
            size: wgpu::Extent3d { width: bw, height: bh, depth_or_array_layers: 1 },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let bloom_views: Vec<wgpu::TextureView> = (0..mips)
            .map(|m| {
                bloom_tex.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: m,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let src_bg = |view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bloom source"),
                layout: &self.bloom.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.bloom.sampler) },
                    wgpu::BindGroupEntry { binding: 2, resource: self.bloom.params.as_entire_binding() },
                ],
            })
        };
        let bloom_src_bgs = bloom_views.iter().map(src_bg).collect();
        let hdr_src_bg = src_bg(&hdr_view);
        let tonemap_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tonemap"),
            layout: &self.tonemap_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&hdr_view) },
                wgpu::BindGroupEntry { binding: 1, resource: self.tonemap_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&bloom_views[0]) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.bloom.sampler) },
            ],
        });
        self.targets =
            Some(Targets { size: (width, height), hdr_tex, hdr_view, depth_view, depth_bg, tonemap_bg, bloom_views, bloom_src_bgs, hdr_src_bg });
    }

    /// Record the frame into `encoder`: draw `visible` cells (in order, each clipped to its
    /// region) into the HDR target, bloom it, then tonemap into `output` (which must have
    /// `output_format` and the given size). Unknown cell ids are ignored. The caller submits.
    /// `visible[0]` must be the camera's cell (it decides the underwater tint).
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        output: &wgpu::TextureView,
        size: (u32, u32),
        camera: &Camera,
        visible: &[DrawCell],
    ) {
        self.resize(device, size.0, size.1);
        let target_size = self.targets.as_ref().expect("targets created by resize").size;
        let mut draws = Vec::with_capacity(visible.len());
        let mut draw_cells = Vec::with_capacity(visible.len());
        self.clip_data.clear();
        let transparent = self.look.transparent && self.debug_output == DebugOutput::Shaded;
        let mut any_trans = false;
        for d in visible {
            let Some(r) = self.cell_ranges.get(d.cell as usize) else { continue };
            let has_trans = transparent && !(r.glass.is_empty() && r.liquid.is_empty());
            let has_props = self.look.props && self.props.is_some();
            if r.opaque.is_empty() && !has_trans && !has_props {
                continue;
            }
            let Some((rec, scissor)) = clip_record(&d.clip, target_size) else { continue };
            let offset = (self.clip_data.len() * 4) as u32;
            self.clip_data.extend_from_slice(&rec);
            any_trans |= has_trans;
            draws.push((r.clone(), offset, scissor));
            draw_cells.push(d.cell);
        }
        // Submerged: the camera's cell (the first draw from portal visibility) has a liquid
        // above the eye.
        let underwater = visible
            .first()
            .and_then(|d| self.cell_media.get(d.cell as usize).copied().flatten())
            .filter(|m| transparent && camera.pos.y < m.height);
        let need = draws.len().max(1) as u64;
        if self.clip_buf.size() < need * CLIP_STRIDE {
            let (buf, bg) = Self::clip_buffer(device, &self.clip_bgl, need.next_power_of_two());
            self.clip_buf = buf;
            self.clip_bg = bg;
        }
        if !self.clip_data.is_empty() {
            queue.write_buffer(&self.clip_buf, 0, bytemuck::cast_slice(&self.clip_data));
        }
        let look = self.look;
        self.upload_lights(queue);
        let inferred = look.lights == LightMode::Inferred;
        if inferred {
            self.ensure_gi(device, queue);
            if self.geo_pending.is_some() {
                self.apply_geometry(device, queue);
            }
        }
        let use_gi = inferred && self.gi.is_some();
        let traced = look.lights == LightMode::Traced && self.debug_output == DebugOutput::Shaded && self.ensure_pt(device, queue);
        if traced {
            let pt = self.pt.as_mut().expect("checked");
            if std::mem::take(&mut self.pt_pending) {
                let src = self.gi_src.as_ref().expect("traced lights are built from it");
                let mesh = LevelMesh::build_with(&src.level, &self.material_layer, &self.translucent_layer);
                pt.set_geometry(device, queue, &src.level, mesh, &src.tex);
            }
            pt.quality = look.pt_quality;
            pt.begin(
                device,
                queue,
                encoder,
                &pt_gpu::PtFrame {
                    camera,
                    size: target_size,
                    time: look.time,
                    lights: &self.light_data,
                    cells: &draw_cells,
                    textures: look.textures,
                    glow: look.glow,
                    glow_gain: look.glow_gain,
                    sky_light: look.sky_light,
                    ego: look.ego,
                },
            );
        }
        if let Some(g) = &mut self.gi {
            g.set_ao(queue, look.ao);
        }
        if use_gi && self.debug_output == DebugOutput::Shaded {
            // First use: warm the lightmap up and fit the exposure (waits for the GPU once).
            if self.gi.as_ref().is_some_and(|g| g.updates == 0) {
                self.gi_accumulate(device, queue, GI_WARMUP);
            } else {
                self.gi.as_mut().expect("checked").encode(queue, encoder, 1);
            }
        }
        let prop_draws = match &mut self.props {
            Some(p) if look.props => p.prepare(device, queue, &draw_cells, camera.pos, camera.right()),
            _ => Vec::new(),
        };
        let t = self.targets.as_ref().expect("targets created by resize");
        let aspect = t.size.0 as f32 / t.size.1 as f32;

        let on = |b: bool| if b { 1.0 } else { 0.0 };
        let vp = camera.view_proj(aspect);
        // Share of the authored look's black-lifting terms (ambient floor, camera fill, haze) that
        // stays: inferred light scales them with its floor, traced light has none.
        let lift = match look.lights {
            _ if traced => 0.0,
            _ if inferred => (look.light_floor / gi_gpu::FLOOR).clamp(0.0, 1.0),
            _ => 1.0,
        };
        let fill = if look.fill { 1.0 } else { lift };
        let haze_k = if traced { 1.0 } else { lift };
        let globals = Globals {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: vp.inverse().to_cols_array_2d(),
            cam_pos: [camera.pos.x, camera.pos.y, camera.pos.z, look.time],
            haze: [look.haze_color[0] * haze_k, look.haze_color[1] * haze_k, look.haze_color[2] * haze_k, look.haze_density],
            look0: [if traced { look.bands_traced } else { look.bands } as f32, look.ambient * lift, look.headlight * fill, look.headlight_range],
            look1: [look.recede_distance, on(if traced { look.recede_traced } else { look.recede }), on(look.textures), self.lights.len() as f32],
            warm: [look.warm_key[0], look.warm_key[1], look.warm_key[2], look.warm_strength],
            look2: [on(look.bright_bands), look.bright_threshold, BRIGHT_STEPS as f32, look.bright_top],
            look3: [look.headlight_falloff, on(look.shadow_style), on(look.glow && look.textures), look.glow_gain],
            look4: [look.desat_amount, look.desat_start, look.dim_floor, on(inferred && look.shadows && self.light_info.ray_query)],
            look5: [on(look.materials && look.textures), self.debug_output as u32 as f32, on(transparent), on(inferred || traced)],
            look6: underwater.map_or([0.0, 0.0, 0.0, look.light_floor], |m| {
                // Inferred: the liquid darkens with everything else (lava lights itself).
                let k = if traced || m.kind == 1 { 1.0 } else { lift };
                [m.color[0] * k, m.color[1] * k, m.color[2] * k, look.light_floor]
            }),
            look7: underwater.map_or([0.0, -1.0, 0.0, self.first_sky as f32], |m| [m.height, m.kind as f32, 1.0, self.first_sky as f32]),
            bright_tint: [look.bright_tint[0], look.bright_tint[1], look.bright_tint[2], self.sky_layer.map_or(-1.0, |l| l as f32)],
        };
        queue.write_buffer(&self.globals_buf, 0, bytemuck::bytes_of(&globals));
        let mips = t.bloom_views.len();
        let params = TonemapParams {
            exposure: look.exposure,
            encode_srgb: on(!self.output_format.has_srgb_suffix() && !self.hdr_output()),
            bloom_mode: match look.bloom {
                BloomMode::Off => 0.0,
                BloomMode::Smooth => 1.0,
                BloomMode::Banded => 2.0,
            },
            bloom_strength: if look.bloom == BloomMode::Banded { look.bloom_strength_banded } else { look.bloom_strength }
                / mips as f32,
            headroom: if self.hdr_output() { look.hdr_headroom.max(1.0) } else { 1.0 },
            roll_off: on(traced),
            _pad: [0.0; 2],
        };
        queue.write_buffer(&self.tonemap_buf, 0, bytemuck::bytes_of(&params));
        queue.write_buffer(&self.bloom.params, 0, bytemuck::cast_slice(&[look.bloom_threshold, 0.35, 0.0, 0.0]));

        let store_depth = if any_trans || underwater.is_some() { wgpu::StoreOp::Store } else { wgpu::StoreOp::Discard };
        if traced {
            let pt = self.pt.as_ref().expect("checked");
            {
                let clear = |view| {
                    Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                    })
                };
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("pt g-buffer"),
                    color_attachments: &pt.attachments().map(clear),
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &t.depth_view,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: store_depth }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&pt.gbuffer_pipe);
                pass.set_bind_group(0, &self.globals_bg, &[]);
                pass.set_bind_group(3, &pt.raster_bg, &[]);
                pass.set_vertex_buffer(0, pt.vbuf.slice(..));
                pass.set_index_buffer(pt.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                for (r, offset, [x, y, w, h]) in draws.iter().filter(|d| !d.0.opaque.is_empty()) {
                    pass.set_bind_group(1, &self.clip_bg, &[*offset]);
                    pass.set_scissor_rect(*x, *y, *w, *h);
                    pass.draw_indexed(r.opaque.clone(), 0, 0..1);
                }
                if let (Some(p), Some(pipe)) = (self.props.as_ref().filter(|_| !prop_draws.is_empty()), &pt.prop_pipe) {
                    pass.set_pipeline(pipe);
                    pass.set_vertex_buffer(0, p.vbuf.slice(..));
                    for &(sprite, draw, first) in &prop_draws {
                        let (_, offset, [x, y, w, h]) = &draws[draw];
                        pass.set_bind_group(1, &self.clip_bg, &[*offset]);
                        pass.set_bind_group(2, &p.bind_groups[sprite as usize], &[]);
                        pass.set_scissor_rect(*x, *y, *w, *h);
                        pass.draw(first..first + 6, 0..1);
                    }
                }
            }
            pt.light(encoder);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pt composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pt.composite_pipe);
            pass.set_bind_group(0, &self.globals_bg, &[]);
            pass.set_bind_group(1, pt.composite_bg(), &[]);
            pass.set_bind_group(3, &pt.raster_bg, &[]);
            pass.draw(0..3, 0..1);
        } else {
            let [r, g, b] = look.clear;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        // Debug outputs clear alpha to 0 so captures can tell background from geometry.
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: r as f64,
                            g: g as f64,
                            b: b as f64,
                            a: if self.debug_output == DebugOutput::Shaded { 1.0 } else { 0.0 },
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: store_depth,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(match (inferred, &self.scene_gi_pipeline) {
                (true, Some(p)) if use_gi => p,
                (true, _) => &self.scene_inferred_pipeline,
                (false, _) => &self.scene_pipeline,
            });
            pass.set_bind_group(0, &self.globals_bg, &[]);
            pass.set_bind_group(3, &self.light_bg, &[]);
            pass.set_vertex_buffer(0, self.vbuf.slice(..));
            pass.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            for (r, offset, [x, y, w, h]) in &draws {
                if r.opaque.is_empty() {
                    continue;
                }
                pass.set_bind_group(1, &self.clip_bg, &[*offset]);
                pass.set_scissor_rect(*x, *y, *w, *h);
                pass.draw_indexed(r.opaque.clone(), 0, 0..1);
            }
            // Billboards: alpha tested and depth writing, so their order does not matter.
            if let Some(p) = self.props.as_ref().filter(|_| !prop_draws.is_empty()) {
                pass.set_pipeline(if inferred { &p.pipeline_inferred } else { &p.pipeline });
                pass.set_vertex_buffer(0, p.vbuf.slice(..));
                for &(sprite, draw, first) in &prop_draws {
                    let (_, offset, [x, y, w, h]) = &draws[draw];
                    pass.set_bind_group(1, &self.clip_bg, &[*offset]);
                    pass.set_bind_group(2, &p.bind_groups[sprite as usize], &[]);
                    pass.set_scissor_rect(*x, *y, *w, *h);
                    pass.draw(first..first + 6, 0..1);
                }
            }
            let backdrop_ok = matches!(self.debug_output, DebugOutput::Shaded | DebugOutput::Albedo);
            if self.sky_layer.is_some() && look.textures && backdrop_ok {
                pass.set_pipeline(&self.backdrop_pipeline);
                pass.set_bind_group(1, &self.clip_bg, &[0]);
                pass.set_scissor_rect(0, 0, t.size.0, t.size.1);
                pass.draw(0..3, 0..1);
            }
        }
        if self.debug_output != DebugOutput::Shaded {
            return;
        }
        if any_trans || underwater.is_some() {
            // Transparent pass: the depth target is read-only here, so it can also be sampled.
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("transparent"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.depth_view,
                    depth_ops: None,
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.globals_bg, &[]);
            pass.set_bind_group(2, &t.depth_bg, &[]);
            pass.set_bind_group(3, &self.light_bg, &[]);
            if underwater.is_some() {
                // Fog first, up to the surface; surfaces drawn after fog themselves.
                match self.pt.as_ref().filter(|_| traced) {
                    Some(p) => {
                        pass.set_bind_group(3, &p.raster_bg, &[]);
                        pass.set_pipeline(&p.underwater_pipe);
                    }
                    None => pass.set_pipeline(&self.underwater_pipeline),
                }
                pass.set_bind_group(1, &self.clip_bg, &[0]);
                pass.set_scissor_rect(0, 0, t.size.0, t.size.1);
                pass.draw(0..3, 0..1);
            }
            let pt = self.pt.as_ref().filter(|_| traced);
            let (vbuf, ibuf) = pt.map_or((&self.vbuf, &self.ibuf), |p| (&p.vbuf, &p.ibuf));
            if let Some(p) = pt {
                pass.set_bind_group(3, &p.raster_bg, &[]);
            }
            pass.set_vertex_buffer(0, vbuf.slice(..));
            pass.set_index_buffer(ibuf.slice(..), wgpu::IndexFormat::Uint32);
            // Back to front: portal traversal order reversed. Within a cell, glass sits on its
            // exit edges, behind anything inside the cell such as its liquid.
            let mut current = None;
            for (r, offset, [x, y, w, h]) in draws.iter().rev() {
                if r.glass.is_empty() && r.liquid.is_empty() {
                    continue;
                }
                pass.set_bind_group(1, &self.clip_bg, &[*offset]);
                pass.set_scissor_rect(*x, *y, *w, *h);
                for (range, liquid) in [(&r.glass, false), (&r.liquid, true)] {
                    if range.is_empty() {
                        continue;
                    }
                    if current != Some(liquid) {
                        let glass = match (inferred, &self.glass_gi_pipeline) {
                            (true, Some(p)) if use_gi => p,
                            (true, _) => &self.glass_inferred_pipeline,
                            (false, _) => &self.glass_pipeline,
                        };
                        pass.set_pipeline(match (pt, liquid) {
                            (Some(p), true) => &p.liquid_pipe,
                            (Some(p), false) => &p.glass_pipe,
                            (None, true) => &self.liquid_pipeline,
                            (None, false) => glass,
                        });
                        current = Some(liquid);
                    }
                    pass.draw_indexed(range.clone(), 0, 0..1);
                }
            }
        }
        if look.bloom != BloomMode::Off {
            let fullscreen = |encoder: &mut wgpu::CommandEncoder,
                              label: &str,
                              pipeline: &wgpu::RenderPipeline,
                              src: &wgpu::BindGroup,
                              dst: &wgpu::TextureView,
                              load: wgpu::LoadOp<wgpu::Color>| {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(label),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: dst,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, src, &[]);
                pass.draw(0..3, 0..1);
            };
            let clear = wgpu::LoadOp::Clear(wgpu::Color::BLACK);
            fullscreen(encoder, "bloom prefilter", &self.bloom.prefilter, &t.hdr_src_bg, &t.bloom_views[0], clear);
            for m in 1..mips {
                fullscreen(encoder, "bloom down", &self.bloom.down, &t.bloom_src_bgs[m - 1], &t.bloom_views[m], clear);
            }
            for m in (0..mips.saturating_sub(1)).rev() {
                fullscreen(encoder, "bloom up", &self.bloom.up, &t.bloom_src_bgs[m + 1], &t.bloom_views[m], wgpu::LoadOp::Load);
            }
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tonemap"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: output,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.tonemap_pipeline);
            pass.set_bind_group(0, &t.tonemap_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        if traced {
            self.pt.as_mut().expect("checked").end();
        }
    }
}

/// Map units per world unit, re-exported for callers converting positions.
pub const MAP_UNITS: i32 = UNITS;

#[cfg(test)]
mod tests {
    use super::*;

    /// Banding never makes a brighter input darker, keeps 0 and 1 fixed, and steps in the dark range.
    #[test]
    fn band_is_monotonic_and_stepped() {
        for n in [4u32, 6] {
            for w in [0.001f32, 0.1, 0.5] {
                let mut prev = 0.0f32;
                for k in 0..=4000 {
                    let x = k as f32 / 4000.0 * 1.2;
                    let y = band(x, n, w);
                    assert!(y >= prev - 1e-6, "n={n} w={w}: band({x})={y} < {prev}");
                    prev = y;
                }
                assert_eq!(band(0.0, n, w), 0.0);
                assert!((band(1.0, n, w) - 1.0).abs() < 1e-5);
            }
            // Below the top band level the output takes only a few distinct values.
            let cap = ((n - 1) as f32 / n as f32).powi(2);
            let levels: std::collections::BTreeSet<u32> =
                (0..=1000).map(|k| (band(k as f32 / 1000.0 * cap * 0.98, n, 0.001) * 1e4) as u32).collect();
            assert!(levels.len() <= n as usize + 1 + 2 * n as usize, "{n} bands gave {} levels", levels.len());
        }
    }
}
