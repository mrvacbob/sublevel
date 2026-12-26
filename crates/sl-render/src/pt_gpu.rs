//! Path-traced lighting (`--lights traced`), GPU side; `pt.rs` prepares the level.
//!
//! One frame: update part of the radiance cache (a lightmap holding direct and bounced light,
//! read by bounce rays, reflections and pixels that just came into view); draw the visible cells
//! into a G-buffer; trace one or more shadow rays to picked lights, one to the sun and a bounce
//! ray per pixel; blend with last frame's reprojected average; filter; adapt the exposure;
//! compose into the HDR target. Everything is seeded by pixel and frame number, so a given
//! sequence of frames always renders the same.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use sl_map::Level;

use crate::gpu::*;
use crate::gi::{self, GiTex, Texel, vec4};
use crate::mesh::LevelMesh;
use crate::pt::{self, PtScene, PtStats};
use crate::rt::{self, RayScene};
use crate::props;
use crate::{COMMON_WGSL, Camera, HDR_FORMAT, LEVEL_VERTICES, RAY_QUERY, Renderer};

const PT_COMMON_WGSL: &str = include_str!("pt_common.wgsl");

const ALBEDO: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const NORMAL: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
const DATA: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Uint;
/// Cache texels per compute workgroup.
const BLOCK: u32 = 64;
/// Cache blocks updated per frame (about 65k texels).
const FRAME_BLOCKS: usize = 1024;
/// Full cache sweeps before the first frame.
const WARMUP: u32 = 64;
/// Longest average, in frames: with nothing moving, with animated lights in view, and while
/// geometry moves (and for [`SETTLE`] frames after).
const HISTORY: u32 = 512;
const HISTORY_ANIM: u32 = 24;
const HISTORY_MOVE: u32 = 12;
const SETTLE: u32 = 24;
/// Exposure: middle brightness aimed for, how far toward it, and its limits. The exponent keeps
/// dark places darker than bright ones.
const EXPO_KEY: f32 = 0.10;
const EXPO_POWER: f32 = 0.7;
const EXPO_RANGE: [f32; 2] = [0.35, 12.0];
/// The brightest parts of the picture (fourth-power mean) are exposed to at most this.
const EXPO_PEAK: f32 = 0.45;
/// Eye adaptation, seconds to get 63% of the way: to the dark, to the light.
const EXPO_TIME: [f32; 2] = [0.5, 0.2];
/// Light the player carries: strength, and where it is (right, up and back of the eye, world units).
const EGO_LIGHT: f32 = 0.10;
const EGO_AT: [f32; 3] = [0.28, 0.12, 0.10];
/// Sun's angular radius, radians.
const SUN_RADIUS: f32 = 0.006;
/// How coloured bounced light gets (1: the surface's full colour).
const BOUNCE_SAT: f32 = 0.9;

/// Work per pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PtQuality {
    /// One pixel in four per frame: a light sample and a bounce ray; a single filter pass.
    Low,
    /// The same on every other pixel.
    Medium,
    /// Every pixel, two light samples.
    High,
}

impl PtQuality {
    pub fn name(self) -> &'static str {
        match self {
            PtQuality::Low => "low",
            PtQuality::Medium => "medium",
            PtQuality::High => "high",
        }
    }

    pub fn parse(s: &str) -> Option<PtQuality> {
        [PtQuality::Low, PtQuality::Medium, PtQuality::High].into_iter().find(|q| q.name() == s)
    }

    /// (light samples, one pixel in this many per frame); always one bounce ray.
    fn samples(self) -> (u32, u32) {
        match self {
            PtQuality::Low => (1, 4),
            PtQuality::Medium => (1, 2),
            PtQuality::High => (2, 1),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PtUniform {
    prev_view_proj: [[f32; 4]; 4],
    cam: [f32; 4],
    ray0: [f32; 4],
    rayx: [f32; 4],
    rayy: [f32; 4],
    prev_cam: [f32; 4],
    prev_ray0: [f32; 4],
    prev_rayx: [f32; 4],
    prev_rayy: [f32; 4],
    size: [u32; 4],
    sun_dir: [f32; 4],
    sun_col: [f32; 4],
    sky: [f32; 4],
    misc: [f32; 4],
    offs: [u32; 4],
    knobs: [f32; 4],
    knobs2: [f32; 4],
    star: [f32; 4],
    ego: [f32; 4],
}

/// Renderer resources the traced passes share.
#[derive(Clone)]
pub(crate) struct PtExternal {
    pub globals_bgl: wgpu::BindGroupLayout,
    pub clip_bgl: wgpu::BindGroupLayout,
    pub depth_bgl: wgpu::BindGroupLayout,
    pub sprite_bgl: Option<wgpu::BindGroupLayout>,
    pub lights_buf: wgpu::Buffer,
    pub tex: wgpu::TextureView,
    pub glow: wgpu::TextureView,
    pub sky: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    pub first_sky: u32,
}

/// What a frame needs besides the G-buffer draws.
pub(crate) struct PtFrame<'a> {
    pub camera: &'a Camera,
    pub size: (u32, u32),
    pub time: f32,
    /// Current colour and intensity of every light.
    pub lights: &'a [[f32; 4]],
    pub cells: &'a [u32],
    pub textures: bool,
    pub glow: bool,
    pub glow_gain: f32,
    /// Skies (and the sun) light the level.
    pub sky_light: bool,
    /// The player carries a faint light.
    pub ego: bool,
}

struct PtTargets {
    size: (u32, u32),
    albedo: wgpu::TextureView,
    emit: wgpu::TextureView,
    nrm: wgpu::TextureView,
    /// This and the bind groups below by which G-buffer / history is current.
    data: [wgpu::TextureView; 2],
    trace: [wgpu::BindGroup; 2],
    temporal: [wgpu::BindGroup; 2],
    atrous: [Vec<wgpu::BindGroup>; 2],
    atrous_low: [wgpu::BindGroup; 2],
    expose: [wgpu::BindGroup; 2],
    composite: [wgpu::BindGroup; 2],
    composite_low: [wgpu::BindGroup; 2],
    bytes: u64,
}

pub(crate) struct PtGpu {
    pub scene: PtScene,
    pub vbuf: wgpu::Buffer,
    pub ibuf: wgpu::Buffer,
    pub quality: PtQuality,
    ray: RayScene,
    ext: PtExternal,
    uniform: wgpu::Buffer,
    geo_buf: wgpu::Buffer,
    cells_buf: wgpu::Buffer,
    acc_buf: wgpu::Buffer,
    cache_buf: wgpu::Buffer,
    texel_buf: wgpu::Buffer,
    block_buf: wgpu::Buffer,
    expo_buf: wgpu::Buffer,
    expo_params: wgpu::Buffer,
    common_bgl: wgpu::BindGroupLayout,
    raster_bgl: wgpu::BindGroupLayout,
    common_bg: wgpu::BindGroup,
    pub raster_bg: wgpu::BindGroup,
    cache_bg: wgpu::BindGroup,
    bgls: Bgls,
    compute: ComputePipes,
    pub gbuffer_pipe: wgpu::RenderPipeline,
    pub prop_pipe: Option<wgpu::RenderPipeline>,
    pub composite_pipe: wgpu::RenderPipeline,
    pub liquid_pipe: wgpu::RenderPipeline,
    pub glass_pipe: wgpu::RenderPipeline,
    pub underwater_pipe: wgpu::RenderPipeline,
    targets: Option<PtTargets>,
    bases: [u32; 2],
    /// First texel of each cell.
    cell_texels: Vec<u32>,
    /// Cell heights the texels were placed for.
    heights: Vec<(i32, i32)>,
    cursor: usize,
    visible_cursor: usize,
    /// Debug view, see `pt_debug` in `pt_scene.wgsl`.
    show: f32,
    frame: u32,
    warm: bool,
    settle: u32,
    prev: Option<PtUniform>,
    prev_lights: Vec<[f32; 4]>,
    /// Lights (authored ids) that animate some emitter.
    used_lights: Vec<bool>,
    prev_view_proj: glam::Mat4,
    prev_time: f32,
    prev_sky_light: bool,
}

struct Bgls {
    cache: wgpu::BindGroupLayout,
    trace: wgpu::BindGroupLayout,
    temporal: wgpu::BindGroupLayout,
    atrous: wgpu::BindGroupLayout,
    expose: wgpu::BindGroupLayout,
    composite: wgpu::BindGroupLayout,
}

/// Near and far tap distances (pixels) of the spatial filter's passes.
const ATROUS: [[f32; 2]; 2] = [[1.5, 4.0], [8.0, 16.0]];
/// The only pass at low quality (each costs about 2 ms at 1080p).
const ATROUS_LOW: [f32; 2] = [2.5, 8.0];

/// A screen-sized texture read texel by texel; `uint` for the G-buffer's data.
fn screen_entry(binding: u32, visibility: wgpu::ShaderStages, uint: bool) -> wgpu::BindGroupLayoutEntry {
    texture_entry(binding, visibility, if uint { UINT } else { UNFILTERED }, D2)
}

/// Bind group 1 of the compute passes, by binding number (see `pt.wgsl`).
fn compute_bgl(device: &wgpu::Device, label: &str, bindings: &[u32]) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = bindings
        .iter()
        .map(|&b| match b {
            0 | 2 => storage_entry(b, COMPUTE, true),
            1 | 18 => storage_entry(b, COMPUTE, false),
            16 | 19 => uniform_entry(b, COMPUTE),
            13..=15 => layout_entry(b, COMPUTE, wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: HDR_FORMAT, view_dimension: D2 }),
            _ => screen_entry(b, COMPUTE, b == 4 || b == 6),
        })
        .collect();
    bind_group_layout(device, label, &entries)
}

fn storage(device: &wgpu::Device, label: &str, contents: &[u8]) -> wgpu::Buffer {
    buffer_with(device, label, contents, STORAGE_DST)
}

/// A bind group of textures and whole buffers, by binding number.
fn group_of(device: &wgpu::Device, label: &str, layout: &wgpu::BindGroupLayout, views: &[(u32, &wgpu::TextureView)], bufs: &[(u32, &wgpu::Buffer)]) -> wgpu::BindGroup {
    let entries: Vec<_> = views.iter().map(|&(b, v)| bind_texture(b, v)).chain(bufs.iter().map(|&(b, x)| bind_buffer(b, x))).collect();
    bind_group(device, label, layout, &entries)
}

/// Two vec4 per cache texel, see `texels` in `pt.wgsl`.
fn texel_words(t: &Texel, chart: u32) -> [[f32; 4]; 2] {
    let n = if t.normal.y.abs() > 0.5 { [0.0, 2.0 * t.normal.y.signum()] } else { [t.normal.x, t.normal.z] };
    let inner = if t.ju != Vec3::ZERO { 1u32 << 31 } else { 0 };
    [vec4(t.pos, f32::from_bits(chart | inner)), [f32::from_bits(t.cell), f32::from_bits(t.index), n[0], n[1]]]
}

/// Layouts of bind group 0 of the compute passes, and of group 3 of the raster passes (the same plus
/// the exposure).
fn common_bgls(device: &wgpu::Device) -> (wgpu::BindGroupLayout, wgpu::BindGroupLayout) {
    let vis = COMPUTE | FRAGMENT;
    let array = |binding| texture_entry(binding, vis, FILTERED, D2_ARRAY);
    let mut entries = vec![
        uniform_entry(20, vis),
        rays_entry(21, vis),
        storage_entry(22, vis, true),
        storage_entry(23, vis, true),
        storage_entry(24, vis, true),
        uniform_entry(25, vis),
        array(26),
        array(27),
        array(28),
        sampler_entry(29, vis),
    ];
    let common = bind_group_layout(device, "pt common", &entries);
    entries.push(storage_entry(30, FRAGMENT, true));
    let raster = bind_group_layout(device, "pt raster", &entries);
    (common, raster)
}

struct ComputePipes {
    update: wgpu::ComputePipeline,
    trace: wgpu::ComputePipeline,
    temporal: wgpu::ComputePipeline,
    atrous: wgpu::ComputePipeline,
    expose: wgpu::ComputePipeline,
}

impl ComputePipes {
    fn new(device: &wgpu::Device, common: &wgpu::BindGroupLayout, bgls: &Bgls) -> ComputePipes {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pt.wgsl"),
            source: wgpu::ShaderSource::Wgsl(format!("{RAY_QUERY}{COMMON_WGSL}{}{}", PT_COMMON_WGSL.replace("PTG", "0"), include_str!("pt.wgsl")).into()),
        });
        let pipe = |entry: &str, bgl: &wgpu::BindGroupLayout| compute_pipeline(device, entry, &[Some(common), Some(bgl)], &module, entry);
        ComputePipes {
            update: pipe("update_cache", &bgls.cache),
            trace: pipe("trace", &bgls.trace),
            temporal: pipe("temporal", &bgls.temporal),
            atrous: pipe("atrous", &bgls.atrous),
            expose: pipe("expose", &bgls.expose),
        }
    }
}

struct RasterPipes {
    gbuffer: wgpu::RenderPipeline,
    prop: Option<wgpu::RenderPipeline>,
    composite: wgpu::RenderPipeline,
    liquid: wgpu::RenderPipeline,
    glass: wgpu::RenderPipeline,
    underwater: wgpu::RenderPipeline,
}

impl RasterPipes {
    fn new(device: &wgpu::Device, ext: &PtExternal, raster_bgl: &wgpu::BindGroupLayout, composite_bgl: &wgpu::BindGroupLayout) -> RasterPipes {
        let raster = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pt_scene.wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "{RAY_QUERY}{COMMON_WGSL}{}{}{}{}{}",
                    include_str!("scene.wgsl"),
                    include_str!("shadow_none.wgsl"),
                    include_str!("gi_none.wgsl"),
                    PT_COMMON_WGSL.replace("PTG", "3"),
                    include_str!("pt_scene.wgsl")
                )
                .into(),
            ),
        });
        let layout = |label, groups: [Option<&wgpu::BindGroupLayout>; 4]| pipeline_layout(device, label, &groups);
        let gtargets = [ALBEDO, HDR_FORMAT, NORMAL, DATA].map(|format| color_target(format, None));
        let blended = [color_target(HDR_FORMAT, Some(ALPHA_BLEND))];
        // (label, layout, vertex entry, vertex buffers, fragment entry, targets, cull, depth write; `None`: no depth)
        #[allow(clippy::too_many_arguments)]
        let rpipe = |label: &str, layout: &wgpu::PipelineLayout, vs: &str, buffers: &[Option<wgpu::VertexBufferLayout>], fs: &str, targets: &[Option<wgpu::ColorTargetState>], cull: bool, depth: Option<bool>| {
            // Full-screen passes (no vertices) cover everything.
            let compare = if buffers.is_empty() { wgpu::CompareFunction::Always } else { wgpu::CompareFunction::Less };
            let desc = PipelineDesc { label, layout, shader: &raster, vs, fs, buffers, cull_mode: cull.then_some(wgpu::Face::Back), depth: depth.map(|write| (write, compare)), targets };
            desc.create(device)
        };
        let g = Some(&ext.globals_bgl);
        let c = Some(&ext.clip_bgl);
        let r = Some(raster_bgl);
        let trans = layout("pt transparent", [g, c, Some(&ext.depth_bgl), r]);
        RasterPipes {
            gbuffer: rpipe("pt g-buffer", &layout("pt g-buffer", [g, c, None, r]), "vs_main", &[LEVEL_VERTICES], "fs_gbuffer", &gtargets, true, Some(true)),
            prop: ext.sprite_bgl.as_ref().map(|s| rpipe("pt props", &layout("pt props", [g, c, Some(s), r]), "vs_prop", &[props::VERTICES], "fs_gprop", &gtargets, false, Some(true))),
            composite: rpipe("pt composite", &layout("pt composite", [g, Some(composite_bgl), None, r]), "vs_backdrop", &[], "fs_composite", &[color_target(HDR_FORMAT, None)], false, None),
            liquid: rpipe("pt liquid", &trans, "vs_main", &[LEVEL_VERTICES], "fs_liquid_pt", &blended, true, Some(false)),
            underwater: rpipe("pt underwater", &trans, "vs_backdrop", &[], "fs_underwater_pt", &blended, false, Some(false)),
            glass: rpipe("pt glass", &trans, "vs_main", &[LEVEL_VERTICES], "fs_glass_pt", &blended, true, Some(false)),
        }
    }
}

impl PtGpu {
    /// `None` (with a message) when the level does not fit the device; `mesh` is a fresh mesh of
    /// `level`.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, level: &Level, mut mesh: LevelMesh, gt: &GiTex, fixtures: &[gi::Fixture], ext: PtExternal) -> Option<PtGpu> {
        let lim = device.limits();
        if lim.max_storage_textures_per_shader_stage < 3 || lim.max_color_attachments < 4 || lim.max_color_attachment_bytes_per_sample < 36 {
            eprintln!("traced lights off: device limits too low");
            return None;
        }
        let Some(mut scene) = PtScene::build(level, &mesh, gt, fixtures) else {
            eprintln!("traced lights off: level too large for the radiance cache");
            return None;
        };
        scene.sort_texels();
        scene.atlas.assign(&mut mesh);
        let (parts, portals) = scene.ray_geometry(level, &mesh);
        let ray = rt::build_parts(device, queue, parts)?;
        let (geo, bases) = scene.geo_words(&mesh, gt, &ray.prim_tris, &portals);
        let cell_words = scene.cell_words();
        let max_bind = lim.max_buffer_size.min(lim.max_storage_buffer_binding_size as u64);
        let atlas_texels = scene.atlas.width as u64 * scene.atlas.height as u64;
        if (geo.len() as u64 * 16).max(cell_words.len() as u64 * 4).max(atlas_texels * 16).max(scene.texels.len() as u64 * 32) > max_bind {
            eprintln!("traced lights off: level data exceeds the device's buffer limits");
            return None;
        }
        let (vbuf, ibuf) = Renderer::geometry_buffers(device, &mesh);
        let charts = scene.atlas.chart_map();
        let mut words: Vec<[f32; 4]> = scene.texels.iter().flat_map(|t| texel_words(t, charts[t.index as usize])).collect();
        if words.is_empty() {
            words.resize(2, [0.0; 4]);
        }
        let cell_texels = scene.cell_texels();
        let blocks = scene.texels.len().div_ceil(BLOCK as usize);
        let geo_buf = storage(device, "pt geometry", bytemuck::cast_slice(&geo));
        let cells_buf = storage(device, "pt cells", bytemuck::cast_slice(&cell_words));
        let texel_buf = storage(device, "pt cache texels", bytemuck::cast_slice(&words));
        drop(words);
        let mk = |label, size: u64, usage| buffer(device, label, size.max(64), usage);
        let acc_buf = mk("pt cache averages", atlas_texels * 16, STORAGE_DST | wgpu::BufferUsages::COPY_SRC);
        let cache_buf = mk("pt cache", atlas_texels * 16, STORAGE_DST);
        let block_buf = mk("pt cache blocks", (blocks as u64 + 2) * 4, STORAGE_DST);
        let expo_buf = mk("pt exposure", 16, STORAGE_DST);
        let expo_params = mk("pt exposure params", 32, UNIFORM_DST);
        let uniform = mk("pt frame", std::mem::size_of::<PtUniform>() as u64, UNIFORM_DST);

        let (common_bgl, raster_bgl) = common_bgls(device);
        let bgls = Bgls {
            cache: compute_bgl(device, "pt cache update", &[0, 1, 2]),
            trace: compute_bgl(device, "pt trace", &[4, 13, 14, 15]),
            temporal: compute_bgl(device, "pt temporal", &[4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]),
            atrous: compute_bgl(device, "pt filter", &[4, 7, 8, 9, 13, 14, 15, 16]),
            expose: compute_bgl(device, "pt exposure", &[4, 7, 9, 17, 18, 19]),
            composite: bind_group_layout(device, "pt composite", &[1, 2, 3, 4, 5, 6, 7].map(|b| screen_entry(b, FRAGMENT, b == 4))),
        };

        let compute = ComputePipes::new(device, &common_bgl, &bgls);
        let raster = RasterPipes::new(device, &ext, &raster_bgl, &bgls.composite);
        let cache_bg = group_of(device, "pt cache update", &bgls.cache, &[], &[(0, &texel_buf), (1, &acc_buf), (2, &block_buf)]);
        let (common_bg, raster_bg) = Self::common_groups(device, &common_bgl, &raster_bgl, &ext, &ray, &uniform, [&geo_buf, &cells_buf, &cache_buf, &expo_buf]);
        let mut used_lights = vec![false; level.lights.len()];
        for e in &scene.lights {
            if let Some(u) = used_lights.get_mut(e.light as usize) {
                *u = true;
            }
        }
        scene.stats.layers = ray.layers;
        scene.texels = Vec::new();
        Some(PtGpu {
            scene,
            vbuf,
            ibuf,
            quality: PtQuality::Medium,
            ray,
            ext,
            uniform,
            geo_buf,
            cells_buf,
            acc_buf,
            cache_buf,
            texel_buf,
            block_buf,
            expo_buf,
            expo_params,
            common_bgl,
            raster_bgl,
            common_bg,
            raster_bg,
            cache_bg,
            bgls,
            compute,
            gbuffer_pipe: raster.gbuffer,
            prop_pipe: raster.prop,
            composite_pipe: raster.composite,
            liquid_pipe: raster.liquid,
            glass_pipe: raster.glass,
            underwater_pipe: raster.underwater,
            targets: None,
            bases,
            cell_texels,
            heights: crate::cell_heights(level),
            cursor: 0,
            visible_cursor: 0,
            show: std::env::var("SL_PT_SHOW").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
            frame: 0,
            warm: false,
            settle: 0,
            prev: None,
            prev_lights: Vec::new(),
            used_lights,
            prev_view_proj: glam::Mat4::IDENTITY,
            prev_time: 0.0,
            prev_sky_light: true,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn common_groups(
        device: &wgpu::Device,
        common: &wgpu::BindGroupLayout,
        raster: &wgpu::BindGroupLayout,
        ext: &PtExternal,
        ray: &RayScene,
        uniform: &wgpu::Buffer,
        [geo, cells, cache, expo]: [&wgpu::Buffer; 4],
    ) -> (wgpu::BindGroup, wgpu::BindGroup) {
        let mut entries = vec![
            bind_buffer(20, uniform),
            bind_rays(21, &ray.tlas),
            bind_buffer(22, geo),
            bind_buffer(23, cells),
            bind_buffer(24, cache),
            bind_buffer(25, &ext.lights_buf),
            bind_texture(26, &ext.tex),
            bind_texture(27, &ext.glow),
            bind_texture(28, &ext.sky),
            bind_sampler(29, &ext.sampler),
        ];
        let c = bind_group(device, "pt common", common, &entries);
        entries.push(bind_buffer(30, expo));
        let r = bind_group(device, "pt raster", raster, &entries);
        (c, r)
    }

    /// Follow moved floors, ceilings and walls: rays, lights on them, cache texels.
    pub fn set_geometry(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, level: &Level, mut mesh: LevelMesh, gt: &GiTex) {
        self.scene.atlas.assign(&mut mesh);
        (self.vbuf, self.ibuf) = Renderer::geometry_buffers(device, &mesh);
        let now = crate::cell_heights(level);
        let changed = crate::moved_cells(level, &self.heights);
        self.scene.move_lights(&self.heights, &now);
        let (parts, portals) = self.scene.ray_geometry(level, &mesh);
        if let Some(ray) = rt::build_parts(device, queue, parts) {
            let (geo, bases) = self.scene.geo_words(&mesh, gt, &ray.prim_tris, &portals);
            self.bases = bases;
            let bytes: &[u8] = bytemuck::cast_slice(&geo);
            if bytes.len() as u64 <= self.geo_buf.size() {
                queue.write_buffer(&self.geo_buf, 0, bytes);
            } else {
                self.geo_buf = storage(device, "pt geometry", bytes);
            }
            self.ray = ray;
        }
        (self.common_bg, self.raster_bg) =
            Self::common_groups(device, &self.common_bgl, &self.raster_bgl, &self.ext, &self.ray, &self.uniform, [&self.geo_buf, &self.cells_buf, &self.cache_buf, &self.expo_buf]);
        // Texels of the changed cells, in the same order as at build time.
        let mut tmp = Vec::new();
        let mut per_cell: BTreeMap<u32, Vec<(Texel, u32)>> = Default::default();
        for (pi, p) in mesh.polys.iter().enumerate() {
            if p.count < 3 || !changed.get(p.cell as usize).copied().unwrap_or(false) {
                continue;
            }
            let Some(k) = self.scene.atlas.chart_of(p.key, p.normal) else { continue };
            tmp.clear();
            gi::chart_texels(&mesh, &self.scene.atlas, &self.scene.atlas.charts[k as usize], pi, &mut tmp);
            per_cell.entry(p.cell).or_default().extend(tmp.iter().map(|t| (*t, k)));
        }
        for (c, mut texels) in per_cell {
            let r = self.texel_range(c as usize);
            // A cell whose polygons came or went keeps its old texels until they are all back.
            if texels.len() == r.len() {
                texels.sort_by_key(|t| t.0.index);
                let words: Vec<_> = texels.iter().map(|(t, k)| texel_words(t, *k)).collect();
                queue.write_buffer(&self.texel_buf, r.start as u64 * 32, bytemuck::cast_slice(&words));
            }
        }
        self.heights = now;
        self.settle = SETTLE;
    }

    fn texel_range(&self, c: usize) -> Range<u32> {
        match (self.cell_texels.get(c), self.cell_texels.get(c + 1)) {
            (Some(&a), Some(&b)) => a..b,
            _ => 0..0,
        }
    }

    pub fn stats(&self) -> &PtStats {
        &self.scene.stats
    }

    /// Bytes of GPU buffers and screen-sized textures the traced mode adds.
    pub fn memory(&self) -> u64 {
        [&self.vbuf, &self.ibuf, &self.geo_buf, &self.cells_buf, &self.acc_buf, &self.cache_buf, &self.texel_buf, &self.block_buf].iter().map(|b| b.size()).sum::<u64>()
            + self.targets.as_ref().map_or(0, |t| t.bytes)
    }

    /// Forget the picture so far (the radiance cache stays).
    pub fn reset_history(&mut self) {
        self.prev = None;
        self.frame = 0;
    }

    fn resize(&mut self, device: &wgpu::Device, (w, h): (u32, u32)) {
        if self.targets.as_ref().is_some_and(|t| t.size == (w, h)) {
            return;
        }
        let bytes = std::cell::Cell::new(0u64);
        let tex = |label, format: wgpu::TextureFormat, usage| {
            bytes.set(bytes.get() + w as u64 * h as u64 * format.block_copy_size(None).unwrap_or(16) as u64);
            texture_2d(device, label, (w, h), 1, format, usage | wgpu::TextureUsages::TEXTURE_BINDING).create_view(&Default::default())
        };
        let ra = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let sb = wgpu::TextureUsages::STORAGE_BINDING;
        let albedo = tex("pt albedo", ALBEDO, ra);
        let emit = tex("pt emission", HDR_FORMAT, ra);
        let nrm = tex("pt normals", NORMAL, ra);
        let data = [tex("pt data a", DATA, ra), tex("pt data b", DATA, ra)];
        // (direct + samples or variance, light direction + second moment, indirect + samples)
        let light = |label| [tex(label, HDR_FORMAT, sb), tex(label, HDR_FORMAT, sb), tex(label, HDR_FORMAT, sb)];
        let hist = [light("pt history a"), light("pt history b")];
        let tmp = [light("pt filter a"), light("pt filter b")];
        let group = |label, layout, views: &[(u32, &wgpu::TextureView)], bufs: &[(u32, &wgpu::Buffer)]| group_of(device, label, layout, views, bufs);
        let trace = [0, 1].map(|k| group("pt trace", &self.bgls.trace, &[(4, &data[k]), (13, &tmp[0][0]), (14, &tmp[0][1]), (15, &tmp[0][2])], &[]));
        let temporal = [0, 1].map(|k| {
            let (t, h, o) = (&tmp[0], &hist[1 - k], &hist[k]);
            let new = [(4, &data[k]), (6, &data[1 - k]), (7, &t[0]), (8, &t[1]), (9, &t[2])];
            let old_and_out = [(10, &h[0]), (11, &h[1]), (12, &h[2]), (13, &o[0]), (14, &o[1]), (15, &o[2])];
            group("pt temporal", &self.bgls.temporal, &[&new[..], &old_and_out[..]].concat(), &[])
        });
        // One pass of the spatial filter; the first also works out the variance.
        let filter = |k: usize, src: &[wgpu::TextureView; 3], dst: &[wgpu::TextureView; 3], [near, far]: [f32; 2], first: bool| {
            let step = buffer_with(device, "pt filter step", bytemuck::cast_slice(&[near.to_bits(), far.to_bits(), first as u32, 0]), wgpu::BufferUsages::UNIFORM);
            let views = [(4, &data[k]), (7, &src[0]), (8, &src[1]), (9, &src[2]), (13, &dst[0]), (14, &dst[1]), (15, &dst[2])];
            group("pt filter", &self.bgls.atrous, &views, &[(16, &step)])
        };
        let atrous = [0, 1].map(|k| {
            let pass = |(i, &taps)| filter(k, if i == 0 { &hist[k] } else { &tmp[(i - 1) % 2] }, &tmp[i % 2], taps, i == 0);
            ATROUS.iter().enumerate().map(pass).collect::<Vec<_>>()
        });
        let out = &tmp[(ATROUS.len() - 1) % 2];
        let atrous_low = [0, 1].map(|k| filter(k, &hist[k], out, ATROUS_LOW, true));
        let expose = [0, 1].map(|k| {
            group("pt exposure", &self.bgls.expose, &[(4, &data[k]), (7, &out[0]), (9, &out[2]), (17, &albedo)], &[(18, &self.expo_buf), (19, &self.expo_params)])
        });
        // The filtered light direction stays where the first pass wrote it.
        let composite_for = |k: usize, dir| {
            group("pt composite", &self.bgls.composite, &[(1, &albedo), (2, &emit), (3, &nrm), (4, &data[k]), (5, &out[0]), (6, dir), (7, &out[2])], &[])
        };
        let composite = [0, 1].map(|k| composite_for(k, &tmp[0][1]));
        let composite_low = [0, 1].map(|k| composite_for(k, &out[1]));
        self.targets = Some(PtTargets { size: (w, h), albedo, emit, nrm, data, trace, temporal, atrous, atrous_low, expose, composite, composite_low, bytes: bytes.get() });
        self.prev = None;
    }

    /// Which of the two G-buffers this frame uses.
    fn side(&self) -> usize {
        (self.frame & 1) as usize
    }

    /// Per-frame constants and the cache update. Call before the G-buffer pass.
    pub fn begin(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, f: &PtFrame) {
        self.resize(device, f.size);
        let (w, h) = (f.size.0 as f32, f.size.1 as f32);
        let cam = f.camera;
        let fwd = cam.forward();
        let right = cam.right();
        let up = right.cross(fwd);
        let ty = (cam.fov_y * 0.5).tan();
        let tx = ty * w / h;
        // Direction of pixel (x, y), scaled to unit view depth.
        let ray0 = fwd - right * tx + up * ty;
        let rayx = right * (2.0 * tx / w);
        let rayy = -up * (2.0 * ty / h);
        let animated = f
            .lights
            .iter()
            .zip(&self.prev_lights)
            .zip(&self.used_lights)
            .any(|((a, b), &u)| u && (a[3] - b[3]).abs() > 1e-4);
        if f.sky_light != self.prev_sky_light {
            self.prev_sky_light = f.sky_light;
            self.settle = SETTLE;
        }
        let cap = if self.settle > 0 {
            self.settle -= 1;
            HISTORY_MOVE
        } else if animated {
            HISTORY_ANIM
        } else {
            HISTORY
        };
        self.prev_lights = f.lights.to_vec();
        let s = &self.scene;
        let (sky_layer, sky_arr) = match (s.any_sky, s.sky_layer) {
            (false, _) => (-2.0, 0.0),
            (true, None) => (-1.0, 0.0),
            (true, Some(l)) if l >= self.ext.first_sky => ((l - self.ext.first_sky) as f32, 1.0),
            (true, Some(l)) => (l as f32, 0.0),
        };
        let (direct, rate) = self.quality.samples();
        let on = |b: bool| if b { 1.0 } else { 0.0 };
        let p = self.prev.unwrap_or(Zeroable::zeroed());
        let layers = s.layer.iter().any(|&l| l != s.layer[0]);
        let u = PtUniform {
            prev_view_proj: self.prev_view_proj.to_cols_array_2d(),
            cam: vec4(cam.pos, self.show),
            ray0: vec4(ray0, f32::from_bits(f.cells.first().copied().unwrap_or(0))),
            rayx: vec4(rayx, 0.0),
            rayy: vec4(rayy, 0.0),
            prev_cam: [p.cam[0], p.cam[1], p.cam[2], on(self.prev.is_some())],
            prev_ray0: p.ray0,
            prev_rayx: p.rayx,
            prev_rayy: p.rayy,
            size: [f.size.0, f.size.1, self.frame, cap],
            sun_dir: s.sun.map_or([0.0, 1.0, 0.0, 0.0], |x| vec4(x.dir, on(f.sky_light))),
            sun_col: s.sun.map_or([0.0; 4], |x| {
                let k = s.sun_light / gi::lum(x.color).max(1e-3);
                [x.color[0] * k, x.color[1] * k, x.color[2] * k, SUN_RADIUS]
            }),
            sky: vec4(s.sky_color.into(), sky_layer),
            misc: [s.sky_gain, f.lights.len() as f32, s.atlas.width as f32, s.atlas.height as f32],
            offs: [self.bases[0], self.bases[1], layers as u32, rate],
            knobs: [direct as f32, 0.0, sky_arr, f.time],
            knobs2: [f.glow_gain, on(f.textures), on(f.glow && f.textures), BOUNCE_SAT],
            star: vec4(pt::STARLIGHT.into(), on(f.sky_light)),
            ego: vec4(cam.pos + right * EGO_AT[0] + up * EGO_AT[1] - fwd * EGO_AT[2], if f.ego { EGO_LIGHT } else { 0.0 }),
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        // By the clock, so adapting takes as long at any frame rate (a still clock counts as 60 Hz).
        let first = self.prev.is_none();
        let dt = Some(f.time - self.prev_time).filter(|d| *d > 0.0 && *d < 0.25).unwrap_or(1.0 / 60.0);
        self.prev_time = f.time;
        let rate = |t: f32| if first { 1.0 } else { 1.0 - (-dt / t).exp() };
        queue.write_buffer(
            &self.expo_params,
            0,
            bytemuck::cast_slice(&[rate(EXPO_TIME[0]), EXPO_KEY, EXPO_POWER, rate(EXPO_TIME[1]), EXPO_RANGE[0], EXPO_RANGE[1], EXPO_PEAK, 0.0]),
        );
        self.prev = Some(u);
        self.prev_view_proj = cam.view_proj(w / h);
        self.update_cache(queue, enc, f.cells, cap);
    }

    /// Radiance cache: everything a number of times at first, later the visible `cells` and a moving
    /// window over the rest. `max`: longest average, in updates.
    fn update_cache(&mut self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, cells: &[u32], max: u32) {
        let total = self.cell_texels.last().copied().unwrap_or(0).div_ceil(BLOCK) as usize;
        if total == 0 {
            return;
        }
        let mut list = vec![max, 0];
        let sweeps = if self.warm {
            let mut seen = BTreeSet::new();
            for &c in cells {
                let r = self.texel_range(c as usize);
                if !r.is_empty() {
                    seen.extend(r.start / BLOCK..=(r.end - 1) / BLOCK);
                }
            }
            let seen: Vec<u32> = seen.into_iter().collect();
            let mut pick = BTreeSet::new();
            let budget = if self.quality == PtQuality::Low { FRAME_BLOCKS / 4 } else { FRAME_BLOCKS };
            let near = seen.len().min(budget * 3 / 4);
            for k in 0..near {
                pick.insert(seen[(self.visible_cursor + k) % seen.len()]);
            }
            self.visible_cursor = if seen.is_empty() { 0 } else { (self.visible_cursor + near) % seen.len() };
            for k in 0..(budget - near).min(total) {
                pick.insert(((self.cursor + k) % total) as u32);
            }
            self.cursor = (self.cursor + budget - near) % total;
            list.extend(pick);
            1
        } else {
            list.extend(0..total as u32);
            self.warm = true;
            WARMUP
        };
        queue.write_buffer(&self.block_buf, 0, bytemuck::cast_slice(&list));
        for _ in 0..sweeps {
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("pt cache"), timestamp_writes: None });
                pass.set_pipeline(&self.compute.update);
                pass.set_bind_group(0, &self.common_bg, &[]);
                pass.set_bind_group(1, &self.cache_bg, &[]);
                pass.dispatch_workgroups(list.len() as u32 - 2, 1, 1);
            }
            enc.copy_buffer_to_buffer(&self.acc_buf, 0, &self.cache_buf, 0, self.cache_buf.size());
        }
    }

    /// The G-buffer pass's colour attachments.
    pub fn attachments(&self) -> [&wgpu::TextureView; 4] {
        let t = self.targets.as_ref().expect("made by begin");
        let k = self.side();
        [&t.albedo, &t.emit, &t.nrm, &t.data[k]]
    }

    /// Trace, accumulate, filter, expose. Call after the G-buffer pass.
    pub fn light(&self, enc: &mut wgpu::CommandEncoder) {
        let t = self.targets.as_ref().expect("made by begin");
        let k = self.side();
        let (gx, gy) = (t.size.0.div_ceil(8), t.size.1.div_ceil(8));
        let (tx, ty) = match self.quality.samples().1 {
            4 => (t.size.0.div_ceil(16), t.size.1.div_ceil(16)),
            2 => (t.size.0.div_ceil(16), gy),
            _ => (gx, gy),
        };
        // One pass per step: wgpu orders the texture accesses between dispatches.
        let mut run = |label: &'static str, pipe: &wgpu::ComputePipeline, bg: &wgpu::BindGroup, x, y| {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: None });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &self.common_bg, &[]);
            pass.set_bind_group(1, bg, &[]);
            pass.dispatch_workgroups(x, y, 1);
        };
        run("pt trace", &self.compute.trace, &t.trace[k], tx, ty);
        run("pt temporal", &self.compute.temporal, &t.temporal[k], gx, gy);
        let filter = if self.quality == PtQuality::Low { std::slice::from_ref(&t.atrous_low[k]) } else { &t.atrous[k][..] };
        for bg in filter {
            run("pt filter", &self.compute.atrous, bg, gx, gy);
        }
        run("pt exposure", &self.compute.expose, &t.expose[k], 1, 1);
    }

    /// Bind group 1 of the composite pass.
    pub fn composite_bg(&self) -> &wgpu::BindGroup {
        let t = self.targets.as_ref().expect("made by begin");
        let sides = if self.quality == PtQuality::Low { &t.composite_low } else { &t.composite };
        &sides[self.side()]
    }

    /// The frame is recorded.
    pub fn end(&mut self) {
        self.frame = self.frame.wrapping_add(1);
    }
}
