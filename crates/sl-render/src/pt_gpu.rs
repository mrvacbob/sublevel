//! Path-traced lighting (`--lights traced`), GPU side; `pt.rs` prepares the level.
//!
//! One frame: update part of the radiance cache (a lightmap holding direct and bounced light,
//! read by bounce rays, reflections and pixels that just came into view); draw the visible cells
//! into a G-buffer; trace one or more shadow rays to picked lights, one to the sun and a bounce
//! ray per pixel; blend with last frame's reprojected average; filter; adapt the exposure;
//! compose into the HDR target. Everything is seeded by pixel and frame number, so a given
//! sequence of frames always renders the same.

use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use sl_map::Level;
use wgpu::util::DeviceExt;

use crate::gi::{self, GiTex, Texel};
use crate::mesh::{LevelMesh, Vertex};
use crate::pt::{PtScene, PtStats};
use crate::rt::{self, RayScene};
use crate::{Camera, DEPTH_FORMAT, HDR_FORMAT};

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

    /// (light samples, bounce rays, one pixel in this many per frame).
    fn samples(self) -> (u32, u32, u32) {
        match self {
            PtQuality::Low => (1, 1, 4),
            PtQuality::Medium => (1, 1, 2),
            PtQuality::High => (2, 1, 1),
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
    data: [wgpu::TextureView; 2],
    trace: wgpu::BindGroup,
    /// By which G-buffer / history is current.
    temporal: [wgpu::BindGroup; 2],
    trace_alt: wgpu::BindGroup,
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
    update_pipe: wgpu::ComputePipeline,
    trace_pipe: wgpu::ComputePipeline,
    temporal_pipe: wgpu::ComputePipeline,
    atrous_pipe: wgpu::ComputePipeline,
    expose_pipe: wgpu::ComputePipeline,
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

fn buffer_entry(binding: u32, visibility: wgpu::ShaderStages, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility, ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None }, count: None }
}

/// Bind group 1 of the compute passes, by binding number (see `pt.wgsl`).
fn compute_bgl(device: &wgpu::Device, label: &str, bindings: &[u32]) -> wgpu::BindGroupLayout {
    let cs = wgpu::ShaderStages::COMPUTE;
    let ro = wgpu::BufferBindingType::Storage { read_only: true };
    let rw = wgpu::BufferBindingType::Storage { read_only: false };
    let entries: Vec<_> = bindings
        .iter()
        .map(|&b| match b {
            0 | 2 => buffer_entry(b, cs, ro),
            1 | 18 => buffer_entry(b, cs, rw),
            16 | 19 => buffer_entry(b, cs, wgpu::BufferBindingType::Uniform),
            13..=15 => wgpu::BindGroupLayoutEntry {
                binding: b,
                visibility: cs,
                ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: HDR_FORMAT, view_dimension: wgpu::TextureViewDimension::D2 },
                count: None,
            },
            _ => wgpu::BindGroupLayoutEntry {
                binding: b,
                visibility: cs,
                ty: wgpu::BindingType::Texture {
                    sample_type: if b == 4 || b == 6 { wgpu::TextureSampleType::Uint } else { wgpu::TextureSampleType::Float { filterable: false } },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries: &entries })
}

fn storage(device: &wgpu::Device, label: &str, contents: &[u8]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST })
}

fn views_entry(binding: u32, v: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) }
}

/// Two vec4 per cache texel, see `texels` in `pt.wgsl`.
fn texel_words(t: &Texel, chart: u32) -> [[f32; 4]; 2] {
    let n = if t.normal.y.abs() > 0.5 { [0.0, 2.0 * t.normal.y.signum()] } else { [t.normal.x, t.normal.z] };
    let inner = if t.ju != Vec3::ZERO { 1u32 << 31 } else { 0 };
    [[t.pos.x, t.pos.y, t.pos.z, f32::from_bits(chart | inner)], [f32::from_bits(t.cell), f32::from_bits(t.index), n[0], n[1]]]
}

/// Chart of every atlas texel.
fn chart_map(scene: &PtScene) -> Vec<u32> {
    let a = &scene.atlas;
    let mut out = vec![0; (a.width * a.height) as usize];
    for (k, c) in a.charts.iter().enumerate() {
        for y in c.off[1]..c.off[1] + c.h {
            let s = (y * a.width + c.off[0]) as usize;
            out[s..s + c.w as usize].fill(k as u32);
        }
    }
    out
}

fn vertex_buffers(device: &wgpu::Device, mesh: &LevelMesh) -> (wgpu::Buffer, wgpu::Buffer) {
    crate::Renderer::geometry_buffers(device, mesh)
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
        let (vbuf, ibuf) = vertex_buffers(device, &mesh);
        let charts = chart_map(&scene);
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
        let mk = |label, size: u64, usage| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(64), usage, mapped_at_creation: false });
        let st = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let un = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let acc_buf = mk("pt cache averages", atlas_texels * 16, st | wgpu::BufferUsages::COPY_SRC);
        let cache_buf = mk("pt cache", atlas_texels * 16, st);
        let block_buf = mk("pt cache blocks", (blocks as u64 + 2) * 4, st);
        let expo_buf = mk("pt exposure", 16, st);
        let expo_params = mk("pt exposure params", 32, un);
        let uniform = mk("pt frame", std::mem::size_of::<PtUniform>() as u64, un);

        let vis = wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT;
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let array = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vis,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false },
            count: None,
        };
        let mut entries = vec![
            buffer_entry(20, vis, wgpu::BufferBindingType::Uniform),
            wgpu::BindGroupLayoutEntry { binding: 21, visibility: vis, ty: wgpu::BindingType::AccelerationStructure { vertex_return: false }, count: None },
            buffer_entry(22, vis, ro),
            buffer_entry(23, vis, ro),
            buffer_entry(24, vis, ro),
            buffer_entry(25, vis, wgpu::BufferBindingType::Uniform),
            array(26),
            array(27),
            array(28),
            wgpu::BindGroupLayoutEntry { binding: 29, visibility: vis, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
        ];
        let common_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("pt common"), entries: &entries });
        entries.push(buffer_entry(30, wgpu::ShaderStages::FRAGMENT, ro));
        let raster_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("pt raster"), entries: &entries });
        let ctex = |binding, uint| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: if uint { wgpu::TextureSampleType::Uint } else { wgpu::TextureSampleType::Float { filterable: false } },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let bgls = Bgls {
            cache: compute_bgl(device, "pt cache update", &[0, 1, 2]),
            trace: compute_bgl(device, "pt trace", &[4, 13, 14, 15]),
            temporal: compute_bgl(device, "pt temporal", &[4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]),
            atrous: compute_bgl(device, "pt filter", &[4, 7, 8, 9, 13, 14, 15, 16]),
            expose: compute_bgl(device, "pt exposure", &[4, 7, 9, 17, 18, 19]),
            composite: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("pt composite"),
                entries: &[ctex(1, false), ctex(2, false), ctex(3, false), ctex(4, true), ctex(5, false), ctex(6, false), ctex(7, false)],
            }),
        };

        let common = include_str!("pt_common.wgsl");
        let compute = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pt.wgsl"),
            source: wgpu::ShaderSource::Wgsl(format!("enable wgpu_ray_query;\n{}{}", common.replace("PTG", "0"), include_str!("pt.wgsl")).into()),
        });
        let raster = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pt_scene.wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "enable wgpu_ray_query;\n{}{}{}{}{}",
                    include_str!("scene.wgsl"),
                    include_str!("shadow_none.wgsl"),
                    include_str!("gi_none.wgsl"),
                    common.replace("PTG", "3"),
                    include_str!("pt_scene.wgsl")
                )
                .into(),
            ),
        });
        let cpipe = |entry: &str, bgl: &wgpu::BindGroupLayout| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(entry), bind_group_layouts: &[Some(&common_bgl), Some(bgl)], immediate_size: 0 });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &compute,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let update_pipe = cpipe("update_cache", &bgls.cache);
        let trace_pipe = cpipe("trace", &bgls.trace);
        let temporal_pipe = cpipe("temporal", &bgls.temporal);
        let atrous_pipe = cpipe("atrous", &bgls.atrous);
        let expose_pipe = cpipe("expose", &bgls.expose);

        let layout = |label, groups: [Option<&wgpu::BindGroupLayout>; 4]| device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &groups, immediate_size: 0 });
        let attrs = crate::scene_attrs();
        let level_vb = [Some(wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<Vertex>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &attrs })];
        let prop_attrs = crate::props::vertex_attrs();
        let prop_vb = [Some(wgpu::VertexBufferLayout { array_stride: crate::props::VERTEX_STRIDE, step_mode: wgpu::VertexStepMode::Vertex, attributes: &prop_attrs })];
        let t = |format, blend| Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL });
        let gtargets = [t(ALBEDO, None), t(HDR_FORMAT, None), t(NORMAL, None), t(DATA, None)];
        let blend = Some(wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::SrcAlpha, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
        });
        // (label, layout, vertex entry, vertex buffers, fragment entry, targets, cull, depth write; `None`: no depth)
        #[allow(clippy::too_many_arguments)]
        let rpipe = |label: &str, layout: &wgpu::PipelineLayout, vs: &str, buffers: &[Option<wgpu::VertexBufferLayout>], fs: &str, targets: &[Option<wgpu::ColorTargetState>], cull: bool, depth: Option<bool>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState { module: &raster, entry_point: Some(vs), compilation_options: Default::default(), buffers },
                primitive: wgpu::PrimitiveState { cull_mode: cull.then_some(wgpu::Face::Back), ..Default::default() },
                depth_stencil: depth.map(|write| wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(write),
                    // Full-screen passes (no vertices) cover everything.
                    depth_compare: Some(if buffers.is_empty() { wgpu::CompareFunction::Always } else { wgpu::CompareFunction::Less }),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module: &raster, entry_point: Some(fs), compilation_options: Default::default(), targets }),
                multiview_mask: None,
                cache: None,
            })
        };
        let g = Some(&ext.globals_bgl);
        let c = Some(&ext.clip_bgl);
        let r = Some(&raster_bgl);
        let trans = layout("pt transparent", [g, c, Some(&ext.depth_bgl), r]);
        let gbuffer_pipe = rpipe("pt g-buffer", &layout("pt g-buffer", [g, c, None, r]), "vs_main", &level_vb, "fs_gbuffer", &gtargets, true, Some(true));
        let prop_pipe = ext.sprite_bgl.as_ref().map(|s| rpipe("pt props", &layout("pt props", [g, c, Some(s), r]), "vs_prop", &prop_vb, "fs_gprop", &gtargets, false, Some(true)));
        let composite_pipe = rpipe("pt composite", &layout("pt composite", [g, Some(&bgls.composite), None, r]), "vs_backdrop", &[], "fs_composite", &[t(HDR_FORMAT, None)], false, None);
        let liquid_pipe = rpipe("pt liquid", &trans, "vs_main", &level_vb, "fs_liquid_pt", &[t(HDR_FORMAT, blend)], true, Some(false));
        let underwater_pipe = rpipe("pt underwater", &trans, "vs_backdrop", &[], "fs_underwater_pt", &[t(HDR_FORMAT, blend)], false, Some(false));
        let glass_pipe = rpipe("pt glass", &trans, "vs_main", &level_vb, "fs_glass_pt", &[t(HDR_FORMAT, blend)], true, Some(false));

        let bg = |label, layout: &wgpu::BindGroupLayout, bufs: &[(u32, &wgpu::Buffer)]| {
            let entries: Vec<_> = bufs.iter().map(|(b, x)| wgpu::BindGroupEntry { binding: *b, resource: x.as_entire_binding() }).collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
        };
        let cache_bg = bg("pt cache update", &bgls.cache, &[(0, &texel_buf), (1, &acc_buf), (2, &block_buf)]);
        let (common_bg, raster_bg) = Self::common_groups(device, &common_bgl, &raster_bgl, &ext, &ray, &uniform, [&geo_buf, &cells_buf, &cache_buf, &expo_buf]);
        let mut used_lights = vec![false; level.lights.len()];
        for e in &scene.lights {
            if let Some(u) = used_lights.get_mut(e.light as usize) {
                *u = true;
            }
        }
        let mut stats = scene.stats.clone();
        stats.layers = ray.layers;
        scene.stats = stats;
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
            update_pipe,
            trace_pipe,
            temporal_pipe,
            atrous_pipe,
            expose_pipe,
            gbuffer_pipe,
            prop_pipe,
            composite_pipe,
            liquid_pipe,
            glass_pipe,
            underwater_pipe,
            targets: None,
            bases,
            cell_texels,
            heights: level.cells.iter().map(|c| (c.floor_h, c.ceil_h)).collect(),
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
        let e = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let mut entries = vec![
            e(20, uniform.as_entire_binding()),
            e(21, ray.tlas.as_binding()),
            e(22, geo.as_entire_binding()),
            e(23, cells.as_entire_binding()),
            e(24, cache.as_entire_binding()),
            e(25, ext.lights_buf.as_entire_binding()),
            views_entry(26, &ext.tex),
            views_entry(27, &ext.glow),
            views_entry(28, &ext.sky),
            e(29, wgpu::BindingResource::Sampler(&ext.sampler)),
        ];
        let c = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("pt common"), layout: common, entries: &entries });
        entries.push(e(30, expo.as_entire_binding()));
        let r = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("pt raster"), layout: raster, entries: &entries });
        (c, r)
    }

    /// Follow moved floors, ceilings and walls: rays, lights on them, cache texels.
    pub fn set_geometry(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, level: &Level, mut mesh: LevelMesh, gt: &GiTex) {
        self.scene.atlas.assign(&mut mesh);
        (self.vbuf, self.ibuf) = vertex_buffers(device, &mesh);
        let now: Vec<(i32, i32)> = level.cells.iter().map(|c| (c.floor_h, c.ceil_h)).collect();
        let mut changed = vec![false; now.len()];
        for c in 0..now.len() {
            if self.heights.get(c).is_some_and(|&h| h != now[c]) {
                changed[c] = true;
                for nb in level.cells[c].edges.iter().filter_map(|e| e.neighbor) {
                    if let Some(x) = changed.get_mut(nb as usize) {
                        *x = true;
                    }
                }
            }
        }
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
        let mut by_cell: std::collections::BTreeMap<u32, Vec<[[f32; 4]; 2]>> = Default::default();
        let mut tmp = Vec::new();
        let mut per_cell: std::collections::BTreeMap<u32, Vec<(Texel, u32)>> = Default::default();
        for (pi, p) in mesh.polys.iter().enumerate() {
            if p.count < 3 || !changed.get(p.cell as usize).copied().unwrap_or(false) {
                continue;
            }
            let Some(k) = self.scene.atlas.chart_of(p.key, p.normal) else { continue };
            tmp.clear();
            gi::chart_texels(&mesh, &self.scene.atlas, &self.scene.atlas.charts[k as usize], pi, &mut tmp);
            per_cell.entry(p.cell).or_default().extend(tmp.iter().map(|t| (*t, k)));
        }
        for (c, mut v) in per_cell {
            v.sort_by_key(|t| t.0.index);
            by_cell.insert(c, v.iter().map(|(t, k)| texel_words(t, *k)).collect());
        }
        for (c, words) in by_cell {
            let r = self.texel_range(c as usize);
            // A cell whose polygons came or went keeps its old texels until they are all back.
            if words.len() == r.len() {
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
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: usage | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default())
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
        let group = |label, layout: &wgpu::BindGroupLayout, views: &[(u32, &wgpu::TextureView)], bufs: &[(u32, &wgpu::Buffer)]| {
            let entries: Vec<_> = views
                .iter()
                .map(|(b, v)| views_entry(*b, v))
                .chain(bufs.iter().map(|(b, x)| wgpu::BindGroupEntry { binding: *b, resource: x.as_entire_binding() }))
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
        };
        let trace_for = |k: usize| {
            group("pt trace", &self.bgls.trace, &[(4, &data[k]), (13, &tmp[0][0]), (14, &tmp[0][1]), (15, &tmp[0][2])], &[])
        };
        let temporal = [0, 1].map(|k| {
            let (h, o) = (&hist[1 - k], &hist[k]);
            let t = &tmp[0];
            group(
                "pt temporal",
                &self.bgls.temporal,
                &[
                    (4, &data[k]),
                    (6, &data[1 - k]),
                    (7, &t[0]),
                    (8, &t[1]),
                    (9, &t[2]),
                    (10, &h[0]),
                    (11, &h[1]),
                    (12, &h[2]),
                    (13, &o[0]),
                    (14, &o[1]),
                    (15, &o[2]),
                ],
                &[],
            )
        });
        let steps: Vec<wgpu::Buffer> = ATROUS
            .iter()
            .enumerate()
            .map(|(i, &[near, far])| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("pt filter step"),
                    contents: bytemuck::cast_slice(&[near.to_bits(), far.to_bits(), (i == 0) as u32, (i == 0) as u32]),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            })
            .collect();
        let atrous = [0, 1].map(|k| {
            (0..ATROUS.len())
                .map(|i| {
                    let src = if i == 0 { &hist[k] } else { &tmp[(i - 1) % 2] };
                    let dst = &tmp[i % 2];
                    group(
                        "pt filter",
                        &self.bgls.atrous,
                        &[(4, &data[k]), (7, &src[0]), (8, &src[1]), (9, &src[2]), (13, &dst[0]), (14, &dst[1]), (15, &dst[2])],
                        &[(16, &steps[i])],
                    )
                })
                .collect::<Vec<_>>()
        });
        let out = &tmp[(ATROUS.len() - 1) % 2];
        let low = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pt filter step"),
            contents: bytemuck::cast_slice(&[ATROUS_LOW[0].to_bits(), ATROUS_LOW[1].to_bits(), 1, 1]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let atrous_low = [0, 1].map(|k| {
            let h = &hist[k];
            group("pt filter", &self.bgls.atrous, &[(4, &data[k]), (7, &h[0]), (8, &h[1]), (9, &h[2]), (13, &out[0]), (14, &out[1]), (15, &out[2])], &[(16, &low)])
        });
        let expose = [0, 1].map(|k| {
            group("pt exposure", &self.bgls.expose, &[(4, &data[k]), (7, &out[0]), (9, &out[2]), (17, &albedo)], &[(18, &self.expo_buf), (19, &self.expo_params)])
        });
        // The filtered light direction stays where the first pass wrote it.
        let composite_for = |k: usize, dir| {
            group("pt composite", &self.bgls.composite, &[(1, &albedo), (2, &emit), (3, &nrm), (4, &data[k]), (5, &out[0]), (6, dir), (7, &out[2])], &[])
        };
        let composite = [0, 1].map(|k| composite_for(k, &tmp[0][1]));
        let composite_low = [0, 1].map(|k| composite_for(k, &out[1]));
        let (trace, trace_alt) = (trace_for(0), trace_for(1));
        self.targets = Some(PtTargets { size: (w, h), albedo, emit, nrm, data, trace, trace_alt, temporal, atrous, atrous_low, expose, composite, composite_low, bytes: bytes.get() });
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
        let v4 = |v: Vec3, w: f32| [v.x, v.y, v.z, w];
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
        let (direct, bounce, rate) = self.quality.samples();
        let on = |b: bool| if b { 1.0 } else { 0.0 };
        let p = self.prev.unwrap_or(Zeroable::zeroed());
        let layers = s.layer.iter().any(|&l| l != s.layer[0]);
        let u = PtUniform {
            prev_view_proj: self.prev_view_proj.to_cols_array_2d(),
            cam: v4(cam.pos, self.show),
            ray0: v4(ray0, f32::from_bits(f.cells.first().copied().unwrap_or(0))),
            rayx: v4(rayx, 0.0),
            rayy: v4(rayy, 0.0),
            prev_cam: [p.cam[0], p.cam[1], p.cam[2], on(self.prev.is_some())],
            prev_ray0: p.ray0,
            prev_rayx: p.rayx,
            prev_rayy: p.rayy,
            size: [f.size.0, f.size.1, self.frame, cap],
            sun_dir: s.sun.map_or([0.0, 1.0, 0.0, 0.0], |x| v4(x.dir, on(f.sky_light))),
            sun_col: s.sun.map_or([0.0; 4], |x| {
                let l = gi::lum(x.color).max(1e-3);
                let k = s.sun_light / l;
                [x.color[0] * k, x.color[1] * k, x.color[2] * k, SUN_RADIUS]
            }),
            sky: [s.sky_color[0], s.sky_color[1], s.sky_color[2], sky_layer],
            misc: [s.sky_gain, f.lights.len() as f32, s.atlas.width as f32, s.atlas.height as f32],
            offs: [self.bases[0], self.bases[1], layers as u32, rate],
            knobs: [direct as f32, bounce as f32, sky_arr, f.time],
            knobs2: [f.glow_gain, on(f.textures), on(f.glow && f.textures), BOUNCE_SAT],
            star: [crate::pt::STARLIGHT[0], crate::pt::STARLIGHT[1], crate::pt::STARLIGHT[2], on(f.sky_light)],
            ego: v4(cam.pos + right * EGO_AT[0] + up * EGO_AT[1] - fwd * EGO_AT[2], if f.ego { EGO_LIGHT } else { 0.0 }),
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

        // Radiance cache: everything a number of times at first, later the visible cells and a
        // moving window over the rest.
        let total = (self.cell_texels.last().copied().unwrap_or(0)).div_ceil(BLOCK) as usize;
        if total == 0 {
            return;
        }
        let max = if cap == HISTORY { 512 } else { cap };
        let mut list = vec![max, 0];
        let sweeps = if self.warm {
            let mut seen = std::collections::BTreeSet::new();
            for &c in f.cells {
                let r = self.texel_range(c as usize);
                if !r.is_empty() {
                    seen.extend(r.start / BLOCK..=(r.end - 1) / BLOCK);
                }
            }
            let seen: Vec<u32> = seen.into_iter().collect();
            let mut pick = std::collections::BTreeSet::new();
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
                pass.set_pipeline(&self.update_pipe);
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
        let (tx, ty) = match self.quality.samples().2 {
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
        run("pt trace", &self.trace_pipe, if k == 0 { &t.trace } else { &t.trace_alt }, tx, ty);
        run("pt temporal", &self.temporal_pipe, &t.temporal[k], gx, gy);
        let filter = if self.quality == PtQuality::Low { std::slice::from_ref(&t.atrous_low[k]) } else { &t.atrous[k][..] };
        for bg in filter {
            run("pt filter", &self.atrous_pipe, bg, gx, gy);
        }
        run("pt exposure", &self.expose_pipe, &t.expose[k], 1, 1);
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
