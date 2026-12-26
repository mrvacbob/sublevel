//! GPU side of ray-traced inferred lighting (see [`crate::gi`]): buffers, the lightmap update
//! compute pass (`gi.wgsl`), the lightmap textures the scene shader samples, and the
//! calibration that reads the lightmap back (emitter gain, measured ambient, exposure match).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use wgpu::util::DeviceExt;

use crate::gi::{self, Atlas, GiScene, Texel, env_f32, lum, weighted_median};
use crate::lights::{KEY_DIR, max3};
use crate::rt::RayScene;

/// Most lightmap texels one update touches (larger levels update round-robin).
pub const PER_UPDATE: u32 = 1 << 18;
/// Update slots (dynamic uniform offsets) per submit.
pub const SLOTS: u32 = 64;
const SLOT_STRIDE: u64 = 256;
/// Cells measured below this share of their (lifted) authored light get the rest as ambient.
const AMB_SHARE: f32 = 0.95;
/// Least light, as a share of the authored light, that the exposure is fitted with (`GI_FLOOR` in
/// scene_gi.wgsl); the renderer draws with `Look::light_floor`, usually much lower, and how far
/// ambient occlusion takes it down (`GI_FLOOR_AO`).
pub const FLOOR: f32 = 0.85;
const FLOOR_AO: f32 = 0.45;
/// Ambient occlusion on the bounce light (`GI_AO_IND` in scene_gi.wgsl).
const AO_IND: f32 = 0.85;
/// ... and on the soft emitters (`GI_AO_SOFT`).
const AO_SOFT: f32 = 0.5;
/// Ambient occlusion as the scene shader applies it (contrast curve).
fn ao_curve(ao: f32) -> f32 {
    let a = ((ao - 0.2) / 0.75).clamp(0.0, 1.0);
    a * a
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GiParams {
    pub sun_dir: [f32; 4],
    pub sun_col: [f32; 4],
    pub sky: [f32; 4],
    pub misc: [f32; 4],
    pub offs: [u32; 4],
    pub style: [f32; 4],
    /// x display exposure (matches the authored image's brightness), y ambient occlusion on.
    pub post: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GiFrame {
    frame: u32,
    first: u32,
    count: u32,
    ns: u32,
    nb: u32,
    alpha_min: u32,
    _p: [u32; 2],
}

/// Samples per update and the moving average's smallest weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GiQuality {
    /// Shadow rays to soft emitters per texel (hard emitters get one each).
    pub shadow: u32,
    /// Bounce rays per texel.
    pub bounce: u32,
    /// The average weights new samples by at least this (lower: smoother, slower to follow
    /// animated lights).
    pub alpha_min: f32,
}

impl GiQuality {
    /// Interactive: cheap updates, follows light animation within about half a second.
    pub const REALTIME: GiQuality = GiQuality { shadow: 2, bounce: 1, alpha_min: 1.0 / 32.0 };
    /// Screenshots: more samples per update and a longer average.
    pub const STILL: GiQuality = GiQuality { shadow: 8, bounce: 4, alpha_min: 1.0 / 96.0 };
}

/// What calibration found.
#[derive(Debug, Clone, Copy, Default)]
pub struct GiCalibration {
    /// Gain on the guessed emitters.
    pub gain: f32,
    /// Cells given measured ambient.
    pub ambient_cells: usize,
    /// Display exposure matching the authored mean brightness.
    pub exposure: f32,
    /// Mean sqrt of the light (max channel) of authored and inferred over the middle half of all
    /// texels, after the match.
    pub authored_mean: f32,
    pub inferred_mean: f32,
}

/// Resources the update pass binds that live outside the lightmap.
#[derive(Clone)]
pub struct GiExternal {
    pub lights_buf: wgpu::Buffer,
    pub light_count: usize,
    /// The texture array holding the sky panorama, and its layer there.
    pub sky_view: wgpu::TextureView,
    pub sky_view_layer: u32,
    pub sky_sampler: wgpu::Sampler,
}

/// The lightmap is three rgba16f layers: direct, indirect and extra (see `acc_d`, `acc_i` and
/// `acc_x` in gi.wgsl). `[_; 3]` fields hold one item per layer, in that order.
pub struct GiGpu {
    update: wgpu::ComputePipeline,
    publish: wgpu::ComputePipeline,
    /// Bind groups of the two pipelines (always set once [`GiGpu::new`] returns).
    groups: Option<(wgpu::BindGroup, wgpu::BindGroup)>,
    frame_buf: wgpu::Buffer,
    pub params_buf: wgpu::Buffer,
    texel_buf: wgpu::Buffer,
    chart_buf: wgpu::Buffer,
    /// Moving averages, and samples taken per texel.
    acc: [wgpu::Buffer; 3],
    acc_n: wgpu::Buffer,
    /// Filtered averages, copied to `tex`.
    published: [wgpu::Buffer; 3],
    tex: [wgpu::Texture; 3],
    /// Measured ambient.
    tex_a: wgpu::Texture,
    pub view_d: wgpu::TextureView,
    pub view_i: wgpu::TextureView,
    pub view_x: wgpu::TextureView,
    pub view_a: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    pub geo_buf: wgpu::Buffer,
    pub list_buf: wgpu::Buffer,
    ext: GiExternal,
    width: u32,
    height: u32,
    total: u32,
    /// Updates run so far.
    pub updates: u64,
    pub quality: GiQuality,
    /// Calibration result, once run.
    pub calibration: Option<GiCalibration>,
    params: GiParams,
    cal: Calibration,
}

/// What calibration needs: every texel (atlas index, cell, position, normal, interior), per-cell
/// targets and colours. Dropped after calibration.
#[derive(Default)]
struct Calibration {
    texels: Vec<(u32, u32, Vec3, Vec3, bool)>,
    target: Vec<f32>,
    authored: Vec<f32>,
    light_color: Vec<[f32; 3]>,
    fit_cell: Vec<bool>,
    sky_cell: Vec<bool>,
    sun: Option<(Vec3, [f32; 3])>,
}

/// IEEE half to f32.
fn half_to_f32(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 31) as i32;
    let m = (h & 1023) as f32;
    s * match e {
        0 => m * (2f32).powi(-24),
        31 => f32::INFINITY,
        _ => (1.0 + m / 1024.0) * (2f32).powi(e - 15),
    }
}

/// Four vec4 per texel: (pos, cell bits), (normal, atlas index bits), (jitter u), (jitter v).
pub fn texel_words(texels: &[Texel]) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity(texels.len() * 4 + 4);
    for t in texels {
        out.push([t.pos.x, t.pos.y, t.pos.z, f32::from_bits(t.cell)]);
        out.push([t.normal.x, t.normal.y, t.normal.z, f32::from_bits(t.index)]);
        out.push([t.ju.x, t.ju.y, t.ju.z, 0.0]);
        out.push([t.jv.x, t.jv.y, t.jv.z, 0.0]);
    }
    if out.is_empty() {
        out.resize(4, [0.0; 4]);
    }
    out
}

/// Chart of every atlas texel ([`gi::NO_CHART`]: unused).
fn atlas_charts(atlas: &Atlas) -> Vec<u32> {
    let mut out = vec![gi::NO_CHART; (atlas.width * atlas.height) as usize];
    for (k, c) in atlas.charts.iter().enumerate() {
        for y in c.off[1]..c.off[1] + c.h {
            let row = (y * atlas.width + c.off[0]) as usize;
            out[row..row + c.w as usize].fill(k as u32);
        }
    }
    out
}

fn geometry_buffer(device: &wgpu::Device, contents: &[u8]) -> wgpu::Buffer {
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("gi geometry"), contents, usage })
}

/// Size of a [`GiFrame`] binding.
fn frame_size() -> Option<wgpu::BufferSize> {
    wgpu::BufferSize::new(std::mem::size_of::<GiFrame>() as u64)
}

/// Pipelines of gi.wgsl: lightmap update, publish.
fn pipelines(device: &wgpu::Device) -> (wgpu::ComputePipeline, wgpu::ComputePipeline) {
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
    let buffer = |binding, ty, has_dynamic_offset, min_binding_size| entry(binding, wgpu::BindingType::Buffer { ty, has_dynamic_offset, min_binding_size });
    let uniform = |binding| buffer(binding, wgpu::BufferBindingType::Uniform, false, None);
    let storage = |binding, read_only| buffer(binding, wgpu::BufferBindingType::Storage { read_only }, false, None);
    let texture = |binding, view_dimension| {
        entry(binding, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension, multisampled: false })
    };
    let sampler = |binding| entry(binding, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering));
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gi.wgsl"), source: wgpu::ShaderSource::Wgsl(include_str!("gi.wgsl").into()) });
    let pipeline = |label, entry_point, entries: &[wgpu::BindGroupLayoutEntry]| {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            module: &module,
            entry_point: Some(entry_point),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let update = pipeline(
        "gi update",
        "update",
        &[
            uniform(0),
            buffer(1, wgpu::BufferBindingType::Uniform, true, frame_size()),
            storage(2, true),
            storage(3, false),
            storage(4, false),
            storage(5, true),
            storage(6, true),
            texture(7, wgpu::TextureViewDimension::D2),
            texture(8, wgpu::TextureViewDimension::D2),
            sampler(9),
            entry(10, wgpu::BindingType::AccelerationStructure { vertex_return: false }),
            uniform(11),
            texture(12, wgpu::TextureViewDimension::D2Array),
            sampler(13),
            storage(14, false),
            storage(18, false),
            texture(19, wgpu::TextureViewDimension::D2),
        ],
    );
    let publish = pipeline(
        "gi publish",
        "publish",
        &[uniform(0), storage(3, false), storage(4, false), storage(5, true), storage(15, true), storage(16, false), storage(17, false), storage(18, false), storage(20, false)],
    );
    (update, publish)
}

impl GiGpu {
    /// Upload `scene` (its `texels` are consumed: they only live on the GPU and, until
    /// calibration, in a compact copy).
    pub fn new(device: &wgpu::Device, scene: &mut GiScene, ray: &RayScene, tri_normal: &dyn Fn(u32) -> Vec3, ray_masks: &[u8], ext: GiExternal) -> GiGpu {
        let (geo, [vert_base, prim_base, chart_base]) = scene.geo_words(&ray.prim_tris, tri_normal);
        let lists = scene.list_words(ray_masks);
        let texels = std::mem::take(&mut scene.texels);
        let (width, height) = (scene.atlas.width, scene.atlas.height);
        let total = texels.len() as u32;
        let sun = scene.sun.as_ref().map(|s| (s.dir, s.color.map(|c| c * scene.sun_k)));
        let [sky_r, sky_g, sky_b] = scene.sky_color;
        let params = GiParams {
            sun_dir: sun.map_or([0.0, 1.0, 0.0, 0.0], |(d, _)| [d.x, d.y, d.z, 1.0]),
            sun_col: sun.map_or([0.0; 4], |(_, [r, g, b])| [r, g, b, 0.0]),
            sky: [sky_r, sky_g, sky_b, if !scene.any_sky { -2.0 } else { scene.sky_layer.map_or(-1.0, |_| ext.sky_view_layer as f32) }],
            misc: [scene.sky_gain, ext.light_count as f32, width as f32, height as f32],
            offs: [vert_base, prim_base, chart_base, total],
            style: [env_f32("SL_GI_BAND_SUM", 0.0), env_f32("SL_GI_IND", 1.0), env_f32("SL_GI_DIRECT", 1.0), 1.0],
            post: [1.0, 1.0, if std::env::var("SL_GI_SHOW").is_ok_and(|v| v == "ao") { 1.0 } else { 0.0 }, 0.0],
        };
        let buf = |label, contents: &[u8], usage| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage });
        let st = wgpu::BufferUsages::STORAGE;
        let params_buf = buf("gi params", bytemuck::bytes_of(&params), wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let geo_buf = geometry_buffer(device, bytemuck::cast_slice(&geo));
        let list_buf = buf("gi lists", bytemuck::cast_slice(&lists), st);
        let texel_buf = buf("gi texels", bytemuck::cast_slice(&texel_words(&texels)), st | wgpu::BufferUsages::COPY_DST);
        let chart_buf = buf("gi atlas charts", bytemuck::cast_slice(&atlas_charts(&scene.atlas)), st);
        let empty = |label, size, usage| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        let layer = |label| empty(label, (width as u64 * height as u64 * 8).max(16), st | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST);
        let acc = ["gi direct average", "gi indirect average", "gi extra average"].map(layer);
        let published = ["gi direct filtered", "gi indirect filtered", "gi extra filtered"].map(layer);
        let acc_n = empty("gi sample counts", (total as u64 * 4).max(16), st | wgpu::BufferUsages::COPY_DST);
        let frame_buf = empty("gi update slots", SLOT_STRIDE * SLOTS as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let texture = |label| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let tex = ["gi lightmap direct", "gi lightmap indirect", "gi lightmap ao + hard"].map(texture);
        let tex_a = texture("gi lightmap ambient");
        let [view_d, view_i, view_x] = tex.each_ref().map(|t| t.create_view(&Default::default()));
        let view_a = tex_a.create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("gi lightmap"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let (update, publish) = pipelines(device);
        let cal = Calibration {
            texels: texels.iter().map(|t| (t.index, t.cell, t.pos, t.normal, t.ju != Vec3::ZERO)).collect(),
            target: scene.target.clone(),
            authored: scene.authored.clone(),
            light_color: scene.light_color.clone(),
            fit_cell: scene.fit_cell.clone(),
            sky_cell: scene.sky_cell.clone(),
            sun,
        };
        let mut gpu = GiGpu {
            update,
            publish,
            groups: None,
            frame_buf,
            params_buf,
            texel_buf,
            chart_buf,
            acc,
            acc_n,
            published,
            tex,
            tex_a,
            view_d,
            view_i,
            view_x,
            view_a,
            sampler,
            geo_buf,
            list_buf,
            ext,
            width,
            height,
            total,
            updates: 0,
            quality: GiQuality::REALTIME,
            calibration: None,
            params,
            cal,
        };
        gpu.groups = Some(gpu.bind_groups(device, ray));
        gpu
    }

    /// Bind groups for the update and publish pipelines.
    fn bind_groups(&self, device: &wgpu::Device, ray: &RayScene) -> (wgpu::BindGroup, wgpu::BindGroup) {
        let e = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let view = wgpu::BindingResource::TextureView;
        let [acc_d, acc_i, acc_x] = &self.acc;
        let [pub_d, pub_i, pub_x] = &self.published;
        let update = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gi update"),
            layout: &self.update.get_bind_group_layout(0),
            entries: &[
                e(0, self.params_buf.as_entire_binding()),
                e(1, wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.frame_buf, offset: 0, size: frame_size() })),
                e(2, self.texel_buf.as_entire_binding()),
                e(3, acc_d.as_entire_binding()),
                e(4, acc_i.as_entire_binding()),
                e(5, self.geo_buf.as_entire_binding()),
                e(6, self.list_buf.as_entire_binding()),
                e(7, view(&self.view_d)),
                e(8, view(&self.view_i)),
                e(9, wgpu::BindingResource::Sampler(&self.sampler)),
                e(10, ray.tlas.as_binding()),
                e(11, self.ext.lights_buf.as_entire_binding()),
                e(12, view(&self.ext.sky_view)),
                e(13, wgpu::BindingResource::Sampler(&self.ext.sky_sampler)),
                e(14, self.acc_n.as_entire_binding()),
                e(18, acc_x.as_entire_binding()),
                e(19, view(&self.view_x)),
            ],
        });
        let publish = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gi publish"),
            layout: &self.publish.get_bind_group_layout(0),
            entries: &[
                e(0, self.params_buf.as_entire_binding()),
                e(3, acc_d.as_entire_binding()),
                e(4, acc_i.as_entire_binding()),
                e(5, self.geo_buf.as_entire_binding()),
                e(15, self.chart_buf.as_entire_binding()),
                e(16, pub_d.as_entire_binding()),
                e(17, pub_i.as_entire_binding()),
                e(18, acc_x.as_entire_binding()),
                e(20, pub_x.as_entire_binding()),
            ],
        });
        (update, publish)
    }

    fn write_params(&self, queue: &wgpu::Queue) {
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.params));
    }

    /// Geometry moved: a new acceleration structure (and primitive table). Returns whether the
    /// geometry buffer was replaced (the scene's light bind group must then be rebuilt).
    pub fn rebind(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, scene: &GiScene, ray: &RayScene, tri_normal: &dyn Fn(u32) -> Vec3) -> bool {
        let (geo, [_, prim_base, chart_base]) = scene.geo_words(&ray.prim_tris, tri_normal);
        let bytes: &[u8] = bytemuck::cast_slice(&geo);
        let replaced = bytes.len() as u64 != self.geo_buf.size();
        if replaced {
            self.geo_buf = geometry_buffer(device, bytes);
        } else {
            queue.write_buffer(&self.geo_buf, 0, bytes);
        }
        self.params.offs[1] = prim_base;
        self.params.offs[2] = chart_base;
        self.write_params(queue);
        self.groups = Some(self.bind_groups(device, ray));
        replaced
    }

    /// Move texels `first..first + texels.len()` (a chart whose polygon moved) and let them
    /// follow quickly: their running averages restart at a weight of 1/3.
    pub fn move_texels(&mut self, queue: &wgpu::Queue, first: u32, texels: &[Texel]) {
        if texels.is_empty() || first as usize + texels.len() > self.total as usize {
            return;
        }
        queue.write_buffer(&self.texel_buf, first as u64 * 64, bytemuck::cast_slice(&texel_words(texels)));
        queue.write_buffer(&self.acc_n, first as u64 * 4, bytemuck::cast_slice(&vec![2u32; texels.len()]));
    }

    /// Ambient occlusion on or off (scene shader only).
    pub fn set_ao(&mut self, queue: &wgpu::Queue, on: bool) {
        let v = if on { 1.0 } else { 0.0 };
        if self.params.post[1] != v {
            self.params.post[1] = v;
            self.write_params(queue);
        }
    }

    /// Updates needed for every texel to be touched once.
    pub fn sweep(&self) -> u32 {
        self.total.div_ceil(PER_UPDATE).max(1)
    }

    /// Record `n` (at most [`SLOTS`]) lightmap updates into `encoder`; the caller submits before
    /// recording more (the update parameters live in per-submit slots).
    pub fn encode(&mut self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, n: u32) {
        let n = n.min(SLOTS);
        let Some((update_group, publish_group)) = &self.groups else { return };
        if n == 0 || self.total == 0 {
            return;
        }
        let per = self.total.min(PER_UPDATE);
        let mut slots = vec![0u8; (SLOT_STRIDE * n as u64) as usize];
        for k in 0..n {
            let u = self.updates + k as u64;
            let f = GiFrame {
                frame: u as u32,
                first: ((u * per as u64) % self.total as u64) as u32,
                count: per,
                ns: self.quality.shadow,
                nb: self.quality.bounce,
                alpha_min: self.quality.alpha_min.to_bits(),
                _p: [0; 2],
            };
            let o = (SLOT_STRIDE * k as u64) as usize;
            slots[o..o + std::mem::size_of::<GiFrame>()].copy_from_slice(bytemuck::bytes_of(&f));
        }
        queue.write_buffer(&self.frame_buf, 0, &slots);
        let groups = per.div_ceil(64);
        let (gx, gy) = if groups > 65535 { (65535, groups.div_ceil(65535)) } else { (groups, 1) };
        for k in 0..n {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("gi update"), timestamp_writes: None });
            pass.set_pipeline(&self.update);
            pass.set_bind_group(0, update_group, &[(SLOT_STRIDE * k as u64) as u32]);
            pass.dispatch_workgroups(gx, gy, 1);
            if k + 1 == n {
                pass.set_pipeline(&self.publish);
                pass.set_bind_group(0, publish_group, &[]);
                pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
            }
        }
        for (buffer, tex) in self.published.iter().zip(&self.tex) {
            encoder.copy_buffer_to_texture(wgpu::TexelCopyBufferInfo { buffer, layout: self.texel_layout() }, tex.as_image_copy(), tex.size());
        }
        self.updates += n as u64;
    }

    /// Lightmap texels in a buffer.
    fn texel_layout(&self) -> wgpu::TexelCopyBufferLayout {
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(self.width * 8), rows_per_image: Some(self.height) }
    }

    /// The published lightmap (direct, indirect, extra), as half floats. Waits for the GPU.
    fn readback(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<[Vec<u16>; 3]> {
        let size = self.width as u64 * self.height as u64 * 8;
        let bufs = ["gi readback d", "gi readback i", "gi readback x"].map(|label| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
        });
        let mut enc = device.create_command_encoder(&Default::default());
        for (src, dst) in self.published.iter().zip(&bufs) {
            enc.copy_buffer_to_buffer(src, 0, dst, 0, size);
        }
        queue.submit([enc.finish()]);
        let mapped: [_; 3] = std::array::from_fn(|_| Arc::new(AtomicBool::new(false)));
        for (b, ok) in bufs.iter().zip(&mapped) {
            let ok = ok.clone();
            b.map_async(wgpu::MapMode::Read, .., move |r| ok.store(r.is_ok(), Ordering::Release));
        }
        // Device lost or a failed map: no calibration (the buffers are dropped unread, which is
        // fine mapped or not; unmapping one that never mapped would be a validation error).
        let polled = device.poll(wgpu::PollType::wait_indefinitely()).is_ok();
        if !polled || !mapped.iter().all(|m| m.load(Ordering::Acquire)) {
            return None;
        }
        let out = bufs.each_ref().map(|b| -> Vec<u16> { b.get_mapped_range(..).map(|v| bytemuck::cast_slice(&v).to_vec()).unwrap_or_default() });
        for b in &bufs {
            b.unmap();
        }
        let n = self.width as usize * self.height as usize * 4;
        out.iter().all(|v| v.len() >= n).then_some(out)
    }

    /// Light at every calibration texel from the lightmap (linear rgb, before display exposure):
    /// soft and hard emitters, bounce (with ambient occlusion as the scene shader applies it) and
    /// sun; and the ambient occlusion (after its contrast curve).
    fn measure(&self, [d, i, x]: &[Vec<u16>; 3]) -> Vec<([f32; 3], f32)> {
        let f = half_to_f32;
        self.cal
            .texels
            .iter()
            .map(|&(index, _, _, normal, _)| {
                let k = index as usize * 4;
                let ao = ao_curve(f(x[k]));
                let aoi = 1.0 + AO_IND * (ao - 1.0);
                let aod = 1.0 + AO_SOFT * (ao - 1.0);
                let mut rgb: [f32; 3] = std::array::from_fn(|j| f(d[k + j]) * aod + f(x[k + 1 + j]) + f(i[k + j]) * aoi);
                if let Some((dir, col)) = self.cal.sun {
                    let s = f(d[k + 3]) * normal.dot(dir).max(0.0);
                    for j in 0..3 {
                        rgb[j] += col[j] * s;
                    }
                }
                (rgb.map(|v| if v.is_finite() { v.max(0.0) } else { 0.0 }), ao)
            })
            .collect()
    }

    /// Step 1 of calibration: one gain on all guessed emitters, so the lit level lands where
    /// the authored light levels ask (log median over the floors of non-sky cells), and a gentle
    /// gain on sun and sky for sky cells. Takes effect on later updates (reset and accumulate
    /// again). Waits for the GPU.
    pub fn calibrate_gain(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> f32 {
        let Some(rb) = self.readback(device, queue) else { return 1.0 };
        let lit = self.measure(&rb);
        let cal = &self.cal;
        let ncell = cal.target.len();
        let mut sum = vec![0f64; ncell];
        let mut cnt = vec![0u32; ncell];
        for (&(_, cell, _, normal, interior), (rgb, _)) in cal.texels.iter().zip(&lit) {
            let c = cell as usize;
            if c >= ncell || !interior || normal.y <= 0.7 {
                continue;
            }
            sum[c] += lum(*rgb) as f64;
            cnt[c] += 1;
        }
        // Log median of target / measured over the chosen cells, weighted by sqrt(floor area).
        let median = |pick: &dyn Fn(usize) -> bool| -> Option<f32> {
            let logs = (0..ncell)
                .filter(|&c| pick(c) && cnt[c] > 0)
                .filter_map(|c| {
                    let mean = (sum[c] / cnt[c] as f64) as f32;
                    (mean > 1e-4).then(|| ((cal.target[c] / mean).ln().clamp(-3.0, 3.0), (cnt[c] as f32).sqrt()))
                })
                .collect();
            weighted_median(logs)
        };
        let sky_m = median(&|c| cal.sky_cell[c]);
        // Only cells the emitters actually light: the rest get measured ambient afterwards, and
        // must not pull the gain up (that would blow out the lamps that are there).
        let lit_by_emitters = |c: usize| cal.fit_cell[c] && cnt[c] > 0 && (sum[c] / cnt[c] as f64) as f32 >= 0.2 * cal.target[c];
        let fit_m = if (0..ncell).filter(|&c| lit_by_emitters(c)).count() >= 3 { median(&lit_by_emitters) } else { median(&|c| cal.fit_cell[c]) };
        // Outdoors (sky cells): the sun and sky, gently.
        if let Some(m) = sky_m {
            let k = m.exp().clamp(0.5, 2.5);
            if std::env::var("SL_GI_DEBUG").is_ok() {
                eprintln!("gi exposure: sun and sky x{k:.2} (wanted {:.2})", m.exp());
            }
            for j in 0..3 {
                self.params.sun_col[j] *= k;
            }
            self.params.misc[0] *= k;
            if let Some((_, col)) = &mut self.cal.sun {
                *col = col.map(|c| c * k);
            }
        }
        let gain = match fit_m {
            Some(m) => (self.params.style[3] * m.exp()).clamp(0.25, 4.0),
            None => self.params.style[3],
        };
        self.params.style[3] = gain;
        self.write_params(queue);
        gain
    }

    /// Step 2 of calibration, on a lightmap accumulated after [`GiGpu::calibrate_gain`]: cells
    /// measured well below their authored light get the difference as ambient (in the authored
    /// light's colour, blended across cell boundaries), then one display exposure makes the mean
    /// light over all texels match the authored mean. Frees the calibration data.
    pub fn calibrate_ambient(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, level: &sl_map::Level) -> GiCalibration {
        let mut out = GiCalibration { gain: self.params.style[3], exposure: 1.0, ..Default::default() };
        let Some(rb) = self.readback(device, queue) else { return out };
        let lit = self.measure(&rb);
        let cal = std::mem::take(&mut self.cal);
        let ncell = cal.target.len();
        // Per cell: mean light (max channel) on its floors, else on everything.
        let mut sum = vec![[0f64; 2]; ncell];
        let mut cnt = vec![[0u32; 2]; ncell];
        for (&(_, cell, _, normal, interior), (rgb, _)) in cal.texels.iter().zip(&lit) {
            let c = cell as usize;
            if c >= ncell || !interior {
                continue;
            }
            let k = (normal.y > 0.7) as usize;
            sum[c][k] += max3(*rgb) as f64;
            cnt[c][k] += 1;
        }
        let amb_k = env_f32("SL_GI_AMB", AMB_SHARE);
        let measured: Vec<Option<f32>> = (0..ncell)
            .map(|c| {
                let k = if cnt[c][1] > 0 { 1 } else { 0 };
                (cnt[c][k] > 0).then(|| (sum[c][k] / cnt[c][k] as f64) as f32)
            })
            .collect();
        // Ambient a cell needs (before display exposure `e`) to reach its share of the target.
        let need = |c: usize, e: f32| -> f32 {
            match measured[c] {
                Some(m) => {
                    let a = (amb_k * cal.target[c] / e - m).max(0.0);
                    if a > 0.01 * cal.target[c] { a } else { 0.0 }
                }
                None => 0.0,
            }
        };
        // Exposure: authored light (with the look's key shading) against the inferred light the
        // scene shader makes of the lightmap, with the ambient and the floor at a share of the
        // authored light. In a roughly perceptual space (what the eye calls the image's
        // brightness), highlights clipped: a few hot walls by the lamps must not darken it all.
        let p = |x: f32| x.clamp(0.0, 1.5).sqrt();
        let samples: Vec<(usize, f32, f32, f32, f32)> = cal
            .texels
            .iter()
            .zip(&lit)
            .filter_map(|(&(_, cell, _, normal, _), (rgb, ao))| {
                let c = cell as usize;
                if c >= ncell {
                    return None;
                }
                let shade = 0.78 + 0.22 * (normal.dot(Vec3::from(KEY_DIR)) * 0.5 + 0.5);
                let authored = (cal.authored[c] * shade).max(0.06);
                let floor = FLOOR * authored * (1.0 - FLOOR_AO * (1.0 - ao));
                Some((c, p(authored), max3(*rgb), (0.85 + 0.15 * normal.y) * ao, floor))
            })
            .collect();
        // Robust to hot spots: the mean of the middle half (25th..75th percentile), on a
        // subsample.
        let step = (samples.len() / 200_000).max(1);
        let samples: Vec<_> = samples.into_iter().step_by(step).collect();
        let mid_mean = |mut v: Vec<f32>| -> f32 {
            v.sort_by(|a, b| a.total_cmp(b));
            let (a, b) = (v.len() / 4, (v.len() * 3 / 4).max(v.len() / 4 + 1).min(v.len()));
            if a >= b { 0.0 } else { v[a..b].iter().sum::<f32>() / (b - a) as f32 }
        };
        let want = mid_mean(samples.iter().map(|s| s.1).collect());
        let mean_at = |e: f32| mid_mean(samples.iter().map(|s| p((e * (s.2 + need(s.0, e) * s.3)).max(s.4).max(0.06))).collect());
        let e = if samples.is_empty() {
            1.0
        } else {
            let (mut lo, mut hi) = (0.25f32, 4.0f32);
            for _ in 0..30 {
                let mid = (lo * hi).sqrt();
                if mean_at(mid) < want {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            (lo * hi).sqrt().clamp(0.35, 1.25)
        };
        if std::env::var_os("SL_GI_DEBUG").is_some() {
            let pct = |mut v: Vec<f32>| -> [f32; 5] {
                v.sort_by(|a, b| a.total_cmp(b));
                [0.1, 0.25, 0.5, 0.75, 0.9].map(|q| v.get((q * (v.len().max(1) - 1) as f32) as usize).copied().unwrap_or(0.0))
            };
            eprintln!("gi exposure: authored pct {:?}", pct(samples.iter().map(|s| s.1 * s.1).collect()));
            eprintln!("gi exposure: measured pct {:?}", pct(samples.iter().map(|s| s.2).collect()));
            eprintln!("gi exposure: floor pct {:?}", pct(samples.iter().map(|s| s.4).collect()));
            eprintln!("gi exposure: ambient pct {:?}", pct(samples.iter().map(|s| need(s.0, 1.0) * s.3).collect()));
        }
        out.exposure = e;
        out.authored_mean = want;
        out.inferred_mean = mean_at(e);
        let amb: Vec<[f32; 3]> = (0..ncell)
            .map(|c| {
                let a = need(c, e);
                if a <= 0.0 {
                    return [0.0; 3];
                }
                out.ambient_cells += 1;
                if std::env::var("SL_GI_DEBUG").is_ok() {
                    eprintln!("gi ambient cell {c}: measured {:.3}, target {:.3}, ambient {a:.3}", measured[c].unwrap_or(0.0), cal.target[c]);
                }
                cal.light_color[c].map(|x| a * x)
            })
            .collect();
        let words = gi::ambient_texels(level, cal.texels.iter().map(|&(i, c, p, n, _)| (i, c, p, n)), &amb, self.width, self.height);
        queue.write_texture(self.tex_a.as_image_copy(), bytemuck::cast_slice(&words), self.texel_layout(), self.tex_a.size());
        self.params.post[0] = out.exposure;
        self.write_params(queue);
        out
    }

    /// Forget the accumulated light (the next updates start over).
    pub fn reset(&mut self, encoder: &mut wgpu::CommandEncoder) {
        for buf in self.acc.iter().chain([&self.acc_n]) {
            encoder.clear_buffer(buf, 0, None);
        }
        self.updates = 0;
    }
}
