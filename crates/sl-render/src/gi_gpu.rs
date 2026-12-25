//! GPU side of ray-traced inferred lighting (see [`crate::gi`]): buffers, the lightmap update
//! compute pass (`gi.wgsl`), the lightmap textures the scene shader samples, and the
//! calibration that reads the lightmap back (emitter gain, measured ambient, exposure match).

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use wgpu::util::DeviceExt;

use crate::gi::{GiScene, Texel};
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
/// The fixed key direction of the authored look (`KEY_DIR` in scene.wgsl).
const KEY_DIR: Vec3 = Vec3::new(0.4468, 0.7745, 0.4170);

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

pub struct GiGpu {
    pipeline: wgpu::ComputePipeline,
    publish: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    pbgl: wgpu::BindGroupLayout,
    pbg: wgpu::BindGroup,
    bg: wgpu::BindGroup,
    pub_d: wgpu::Buffer,
    pub_i: wgpu::Buffer,
    pub_x: wgpu::Buffer,
    frame_buf: wgpu::Buffer,
    pub params_buf: wgpu::Buffer,
    texel_buf: wgpu::Buffer,
    chart_buf: wgpu::Buffer,
    acc_d: wgpu::Buffer,
    acc_i: wgpu::Buffer,
    acc_x: wgpu::Buffer,
    acc_n: wgpu::Buffer,
    tex_d: wgpu::Texture,
    tex_i: wgpu::Texture,
    tex_x: wgpu::Texture,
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

fn maxc(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2])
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

impl GiGpu {
    /// Upload `scene` (its `texels` are consumed: they only live on the GPU and, until
    /// calibration, in a compact copy).
    pub fn new(device: &wgpu::Device, scene: &mut GiScene, ray: &RayScene, tri_normal: &dyn Fn(u32) -> Vec3, ray_masks: &[u8], ext: GiExternal) -> GiGpu {
        let (geo, [vert_base, prim_base, chart_base]) = scene.geo_words(&ray.prim_tris, tri_normal);
        let _ = vert_base;
        let lists = scene.list_words(ray_masks);
        let texels = std::mem::take(&mut scene.texels);
        let (width, height) = (scene.atlas.width, scene.atlas.height);
        let total = texels.len() as u32;
        let env = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let params = GiParams {
            sun_dir: match &scene.sun {
                Some(s) => [s.dir.x, s.dir.y, s.dir.z, 1.0],
                None => [0.0, 1.0, 0.0, 0.0],
            },
            sun_col: match &scene.sun {
                Some(s) => [s.color[0] * scene.sun_k, s.color[1] * scene.sun_k, s.color[2] * scene.sun_k, 0.0],
                None => [0.0; 4],
            },
            sky: [
                scene.sky_color[0],
                scene.sky_color[1],
                scene.sky_color[2],
                if !scene.any_sky { -2.0 } else { scene.sky_layer.map_or(-1.0, |_| ext.sky_view_layer as f32) },
            ],
            misc: [scene.sky_gain, ext.light_count as f32, width as f32, height as f32],
            offs: [vert_base, prim_base, chart_base, total],
            style: [env("SL_GI_BAND_SUM", 0.0), env("SL_GI_IND", 1.0), env("SL_GI_DIRECT", 1.0), 1.0],
            post: [1.0, 1.0, if std::env::var("SL_GI_SHOW").is_ok_and(|v| v == "ao") { 1.0 } else { 0.0 }, 0.0],
        };
        let buf = |label, contents: &[u8], usage| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage });
        let st = wgpu::BufferUsages::STORAGE;
        let params_buf = buf("gi params", bytemuck::bytes_of(&params), wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let geo_buf = buf("gi geometry", bytemuck::cast_slice(&geo), st | wgpu::BufferUsages::COPY_DST);
        let list_buf = buf("gi lists", bytemuck::cast_slice(&lists), st);
        let texel_buf = buf("gi texels", bytemuck::cast_slice(&texel_words(&texels)), st | wgpu::BufferUsages::COPY_DST);
        let acc_size = (width as u64 * height as u64 * 8).max(16);
        let acc = |label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: acc_size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let acc_d = acc("gi direct average");
        let acc_i = acc("gi indirect average");
        let acc_x = acc("gi extra average");
        let pub_d = acc("gi direct filtered");
        let pub_i = acc("gi indirect filtered");
        let pub_x = acc("gi extra filtered");
        let mut chart_of = vec![crate::gi::NO_CHART; (width * height) as usize];
        for (k, c) in scene.atlas.charts.iter().enumerate() {
            for y in c.off[1]..c.off[1] + c.h {
                for x in c.off[0]..c.off[0] + c.w {
                    chart_of[(y * width + x) as usize] = k as u32;
                }
            }
        }
        let chart_buf = buf("gi atlas charts", bytemuck::cast_slice(&chart_of), st);
        drop(chart_of);
        let acc_n = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gi sample counts"),
            size: (total as u64 * 4).max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gi update slots"),
            size: SLOT_STRIDE * SLOTS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tex = |label| {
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
        let tex_d = tex("gi lightmap direct");
        let tex_i = tex("gi lightmap indirect");
        let tex_x = tex("gi lightmap ao + hard");
        let tex_a = tex("gi lightmap ambient");
        let view_d = tex_d.create_view(&Default::default());
        let view_i = tex_i.create_view(&Default::default());
        let view_x = tex_x.create_view(&Default::default());
        let view_a = tex_a.create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("gi lightmap"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let cs = wgpu::ShaderStages::COMPUTE;
        let uniform = |binding, dynamic| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: cs,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: dynamic, min_binding_size: None },
            count: None,
        };
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: cs,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let texture = |binding, dim| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: cs,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: dim, multisampled: false },
            count: None,
        };
        let sampler_e = |binding| wgpu::BindGroupLayoutEntry { binding, visibility: cs, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gi update"),
            entries: &[
                uniform(0, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: cs,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<GiFrame>() as u64),
                    },
                    count: None,
                },
                storage(2, true),
                storage(3, false),
                storage(4, false),
                storage(5, true),
                storage(6, true),
                texture(7, wgpu::TextureViewDimension::D2),
                texture(8, wgpu::TextureViewDimension::D2),
                sampler_e(9),
                wgpu::BindGroupLayoutEntry { binding: 10, visibility: cs, ty: wgpu::BindingType::AccelerationStructure { vertex_return: false }, count: None },
                uniform(11, false),
                texture(12, wgpu::TextureViewDimension::D2Array),
                sampler_e(13),
                storage(14, false),
                storage(18, false),
                texture(19, wgpu::TextureViewDimension::D2),
            ],
        });
        let pbgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gi publish"),
            entries: &[uniform(0, false), storage(3, false), storage(4, false), storage(5, true), storage(15, true), storage(16, false), storage(17, false), storage(18, false), storage(20, false)],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gi.wgsl"), source: wgpu::ShaderSource::Wgsl(include_str!("gi.wgsl").into()) });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("gi update"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gi update"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("update"),
            compilation_options: Default::default(),
            cache: None,
        });
        let playout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("gi publish"), bind_group_layouts: &[Some(&pbgl)], immediate_size: 0 });
        let publish = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gi publish"),
            layout: Some(&playout),
            module: &module,
            entry_point: Some("publish"),
            compilation_options: Default::default(),
            cache: None,
        });
        let cal = Calibration {
            texels: texels.iter().map(|t| (t.index, t.cell, t.pos, t.normal, t.ju != Vec3::ZERO)).collect(),
            target: scene.target.clone(),
            authored: scene.authored.clone(),
            light_color: scene.light_color.clone(),
            fit_cell: scene.fit_cell.clone(),
            sky_cell: scene.sky_cell.clone(),
            sun: scene.sun.as_ref().map(|s| (s.dir, [s.color[0] * scene.sun_k, s.color[1] * scene.sun_k, s.color[2] * scene.sun_k])),
        };
        drop(texels);
        let (bg, pbg) = Self::bind_groups(device, &bgl, &pbgl, ray, &ext, &params_buf, &frame_buf, &texel_buf, &geo_buf, &list_buf, &chart_buf, [&acc_d, &acc_i, &acc_x, &acc_n], [&pub_d, &pub_i, &pub_x], [&view_d, &view_i, &view_x], &sampler);
        GiGpu {
            pipeline,
            publish,
            bgl,
            pbgl,
            pbg,
            bg,
            pub_d,
            pub_i,
            pub_x,
            frame_buf,
            params_buf,
            texel_buf,
            chart_buf,
            acc_d,
            acc_i,
            acc_x,
            acc_n,
            tex_d,
            tex_i,
            tex_x,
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
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_groups(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        pbgl: &wgpu::BindGroupLayout,
        ray: &RayScene,
        ext: &GiExternal,
        params_buf: &wgpu::Buffer,
        frame_buf: &wgpu::Buffer,
        texel_buf: &wgpu::Buffer,
        geo_buf: &wgpu::Buffer,
        list_buf: &wgpu::Buffer,
        chart_buf: &wgpu::Buffer,
        [acc_d, acc_i, acc_x, acc_n]: [&wgpu::Buffer; 4],
        [pub_d, pub_i, pub_x]: [&wgpu::Buffer; 3],
        [view_d, view_i, view_x]: [&wgpu::TextureView; 3],
        sampler: &wgpu::Sampler,
    ) -> (wgpu::BindGroup, wgpu::BindGroup) {
        let e = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gi update"),
            layout: bgl,
            entries: &[
                e(0, params_buf.as_entire_binding()),
                e(
                    1,
                    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: frame_buf,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<GiFrame>() as u64),
                    }),
                ),
                e(2, texel_buf.as_entire_binding()),
                e(3, acc_d.as_entire_binding()),
                e(4, acc_i.as_entire_binding()),
                e(5, geo_buf.as_entire_binding()),
                e(6, list_buf.as_entire_binding()),
                e(7, wgpu::BindingResource::TextureView(view_d)),
                e(8, wgpu::BindingResource::TextureView(view_i)),
                e(9, wgpu::BindingResource::Sampler(sampler)),
                e(10, ray.tlas.as_binding()),
                e(11, ext.lights_buf.as_entire_binding()),
                e(12, wgpu::BindingResource::TextureView(&ext.sky_view)),
                e(13, wgpu::BindingResource::Sampler(&ext.sky_sampler)),
                e(14, acc_n.as_entire_binding()),
                e(18, acc_x.as_entire_binding()),
                e(19, wgpu::BindingResource::TextureView(view_x)),
            ],
        });
        let pbg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gi publish"),
            layout: pbgl,
            entries: &[
                e(0, params_buf.as_entire_binding()),
                e(3, acc_d.as_entire_binding()),
                e(4, acc_i.as_entire_binding()),
                e(5, geo_buf.as_entire_binding()),
                e(15, chart_buf.as_entire_binding()),
                e(16, pub_d.as_entire_binding()),
                e(17, pub_i.as_entire_binding()),
                e(18, acc_x.as_entire_binding()),
                e(20, pub_x.as_entire_binding()),
            ],
        });
        (bg, pbg)
    }

    /// Geometry moved: a new acceleration structure (and primitive table). Returns whether the
    /// geometry buffer was replaced (the scene's light bind group must then be rebuilt).
    pub fn rebind(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, scene: &GiScene, ray: &RayScene, tri_normal: &dyn Fn(u32) -> Vec3) -> bool {
        let (geo, [_, prim_base, chart_base]) = scene.geo_words(&ray.prim_tris, tri_normal);
        let bytes: &[u8] = bytemuck::cast_slice(&geo);
        let replaced = bytes.len() as u64 != self.geo_buf.size();
        if replaced {
            self.geo_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gi geometry"),
                contents: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        } else {
            queue.write_buffer(&self.geo_buf, 0, bytes);
        }
        self.params.offs[1] = prim_base;
        self.params.offs[2] = chart_base;
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.params));
        (self.bg, self.pbg) = Self::bind_groups(
            device,
            &self.bgl,
            &self.pbgl,
            ray,
            &self.ext,
            &self.params_buf,
            &self.frame_buf,
            &self.texel_buf,
            &self.geo_buf,
            &self.list_buf,
            &self.chart_buf,
            [&self.acc_d, &self.acc_i, &self.acc_x, &self.acc_n],
            [&self.pub_d, &self.pub_i, &self.pub_x],
            [&self.view_d, &self.view_i, &self.view_x],
            &self.sampler,
        );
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
            queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.params));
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
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bg, &[(SLOT_STRIDE * k as u64) as u32]);
            pass.dispatch_workgroups(gx, gy, 1);
            if k + 1 == n {
                pass.set_pipeline(&self.publish);
                pass.set_bind_group(0, &self.pbg, &[]);
                pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
            }
        }
        for (buf, tex) in [(&self.pub_d, &self.tex_d), (&self.pub_i, &self.tex_i), (&self.pub_x, &self.tex_x)] {
            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo { buffer: buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(self.width * 8), rows_per_image: Some(self.height) } },
                wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 },
            );
        }
        self.updates += n as u64;
    }

    /// The published lightmap (direct, indirect, extra), as half floats. Waits for the GPU.
    fn readback(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<[Vec<u16>; 3]> {
        let size = self.width as u64 * self.height as u64 * 8;
        let rb = |label| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let bufs = [rb("gi readback d"), rb("gi readback i"), rb("gi readback x")];
        let mut enc = device.create_command_encoder(&Default::default());
        for (src, dst) in [&self.pub_d, &self.pub_i, &self.pub_x].into_iter().zip(&bufs) {
            enc.copy_buffer_to_buffer(src, 0, dst, 0, size);
        }
        queue.submit([enc.finish()]);
        let mapped: [_; 3] = std::array::from_fn(|_| std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)));
        for (b, ok) in bufs.iter().zip(&mapped) {
            let ok = ok.clone();
            b.map_async(wgpu::MapMode::Read, .., move |r| ok.store(r.is_ok(), std::sync::atomic::Ordering::Release));
        }
        // Device lost or a failed map: no calibration (the buffers are dropped unread, which is
        // fine mapped or not; unmapping one that never mapped would be a validation error).
        let polled = device.poll(wgpu::PollType::wait_indefinitely()).is_ok();
        if !polled || !mapped.iter().all(|m| m.load(std::sync::atomic::Ordering::Acquire)) {
            return None;
        }
        let read = |b: &wgpu::Buffer| -> Vec<u16> { b.get_mapped_range(..).map(|v| bytemuck::cast_slice(&v).to_vec()).unwrap_or_default() };
        let out = [read(&bufs[0]), read(&bufs[1]), read(&bufs[2])];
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
        let f = |h: u16| half_to_f32(h);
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
            sum[c] += (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) as f64;
            cnt[c] += 1;
        }
        // Log median of target / measured over the chosen cells, weighted by sqrt(floor area).
        let median = |pick: &dyn Fn(usize) -> bool| -> Option<f32> {
            let mut logs: Vec<(f32, f32)> = (0..ncell)
                .filter(|&c| pick(c) && cnt[c] > 0)
                .filter_map(|c| {
                    let mean = (sum[c] / cnt[c] as f64) as f32;
                    (mean > 1e-4).then(|| ((cal.target[c] / mean).ln().clamp(-3.0, 3.0), (cnt[c] as f32).sqrt()))
                })
                .collect();
            if logs.is_empty() {
                return None;
            }
            logs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let total: f32 = logs.iter().map(|l| l.1).sum();
            let mut acc = 0.0;
            for l in &logs {
                acc += l.1;
                if acc >= 0.5 * total {
                    return Some(l.0);
                }
            }
            logs.last().map(|l| l.0)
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
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.params));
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
        let cal = std::mem::replace(
            &mut self.cal,
            Calibration { texels: Vec::new(), target: Vec::new(), authored: Vec::new(), light_color: Vec::new(), fit_cell: Vec::new(), sky_cell: Vec::new(), sun: None },
        );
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
            sum[c][k] += maxc(*rgb) as f64;
            cnt[c][k] += 1;
        }
        let amb_k = std::env::var("SL_GI_AMB").ok().and_then(|v| v.parse().ok()).unwrap_or(AMB_SHARE);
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
                let shade = 0.78 + 0.22 * (normal.dot(KEY_DIR) * 0.5 + 0.5);
                let authored = (cal.authored[c] * shade).max(0.06);
                let floor = FLOOR * authored * (1.0 - FLOOR_AO * (1.0 - ao));
                Some((c, p(authored), maxc(*rgb), (0.85 + 0.15 * normal.y) * ao, floor))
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
        let tx: Vec<(u32, u32, Vec3, Vec3)> = cal.texels.iter().map(|&(i, c, p, n, _)| (i, c, p, n)).collect();
        let words = crate::gi::ambient_texels(level, &tx, &amb, self.width, self.height);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &self.tex_a, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(&words),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(self.width * 8), rows_per_image: Some(self.height) },
            wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 },
        );
        self.params.post[0] = out.exposure;
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.params));
        out
    }

    /// Forget the accumulated light (the next updates start over).
    pub fn reset(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.acc_d, 0, None);
        encoder.clear_buffer(&self.acc_i, 0, None);
        encoder.clear_buffer(&self.acc_x, 0, None);
        encoder.clear_buffer(&self.acc_n, 0, None);
        self.updates = 0;
    }
}
