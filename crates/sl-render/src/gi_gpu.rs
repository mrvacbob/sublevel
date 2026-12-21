//! GPU side of ray-traced inferred lighting (see [`crate::gi`]): buffers, the lightmap update
//! compute pass (`gi.wgsl`) and the lightmap textures the scene shader samples.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::gi::GiScene;
use crate::rt::RayScene;

/// Most lightmap texels one update touches (larger levels update round-robin).
pub const PER_UPDATE: u32 = 1 << 18;
/// Update slots (dynamic uniform offsets) per submit.
pub const SLOTS: u32 = 64;
const SLOT_STRIDE: u64 = 256;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GiParams {
    pub sun_dir: [f32; 4],
    pub sun_col: [f32; 4],
    pub sky: [f32; 4],
    pub misc: [f32; 4],
    pub offs: [u32; 4],
    pub style: [f32; 4],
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
    /// Shadow rays to emitters per texel.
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

pub struct GiGpu {
    pipeline: wgpu::ComputePipeline,
    publish: wgpu::ComputePipeline,
    pbg: wgpu::BindGroup,
    pub_d: wgpu::Buffer,
    pub_i: wgpu::Buffer,
    bg: wgpu::BindGroup,
    frame_buf: wgpu::Buffer,
    pub params_buf: wgpu::Buffer,
    acc_d: wgpu::Buffer,
    acc_i: wgpu::Buffer,
    acc_n: wgpu::Buffer,
    tex_d: wgpu::Texture,
    tex_i: wgpu::Texture,
    pub view_d: wgpu::TextureView,
    pub view_i: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    pub geo_buf: wgpu::Buffer,
    pub list_buf: wgpu::Buffer,
    width: u32,
    height: u32,
    total: u32,
    /// Updates run so far.
    pub updates: u64,
    pub quality: GiQuality,
    /// Exposure from [`GiGpu::calibrate`], once run.
    pub exposure: Option<f32>,
    params: GiParams,
    cal: Calibration,
}

/// What the exposure fit needs: interior texels (atlas index, cell, normal), per-cell targets.
struct Calibration {
    texels: Vec<(u32, u32, glam::Vec3)>,
    target: Vec<f32>,
    fit_cell: Vec<bool>,
    sky_cell: Vec<bool>,
    sun: Option<(glam::Vec3, [f32; 3])>,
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

impl GiGpu {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        scene: &GiScene,
        ray: &RayScene,
        tri_normal: &dyn Fn(u32) -> glam::Vec3,
        ray_masks: &[u8],
        lights_buf: &wgpu::Buffer,
        light_count: usize,
        sky_view: &wgpu::TextureView,
        sky_sampler: &wgpu::Sampler,
    ) -> GiGpu {
        let (geo, [vert_base, prim_base, chart_base]) = scene.geo_words(&ray.prim_tris, tri_normal);
        let _ = vert_base;
        let lists = scene.list_words(ray_masks);
        let texels = scene.texel_words();
        let (width, height) = (scene.atlas.width, scene.atlas.height);
        let total = scene.texels.len() as u32;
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
                if !scene.any_sky { -2.0 } else { scene.sky_layer.map_or(-1.0, |l| l as f32) },
            ],
            misc: [scene.sky_gain, light_count as f32, width as f32, height as f32],
            offs: [vert_base, prim_base, chart_base, total],
            style: [env("SL_GI_BAND_SUM", 0.0), env("SL_GI_IND", 1.0), env("SL_GI_DIRECT", 1.0), 1.0],
        };
        let buf = |label, contents: &[u8], usage| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage });
        let st = wgpu::BufferUsages::STORAGE;
        let params_buf = buf("gi params", bytemuck::bytes_of(&params), wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let geo_buf = buf("gi geometry", bytemuck::cast_slice(&geo), st);
        let list_buf = buf("gi lists", bytemuck::cast_slice(&lists), st);
        let texel_buf = buf("gi texels", bytemuck::cast_slice(&texels), st);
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
        let pub_d = acc("gi direct filtered");
        let pub_i = acc("gi indirect filtered");
        let mut chart_of = vec![crate::gi::NO_CHART; (width * height) as usize];
        for (k, c) in scene.atlas.charts.iter().enumerate() {
            for y in c.off[1]..c.off[1] + c.h {
                for x in c.off[0]..c.off[0] + c.w {
                    chart_of[(y * width + x) as usize] = k as u32;
                }
            }
        }
        let chart_buf = buf("gi atlas charts", bytemuck::cast_slice(&chart_of), st);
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
        let view_d = tex_d.create_view(&Default::default());
        let view_i = tex_i.create_view(&Default::default());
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
            ],
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gi update"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &frame_buf,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<GiFrame>() as u64),
                    }),
                },
                wgpu::BindGroupEntry { binding: 2, resource: texel_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: acc_d.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: acc_i.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: geo_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: list_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&view_d) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&view_i) },
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::Sampler(&sampler) },
                wgpu::BindGroupEntry { binding: 10, resource: ray.tlas.as_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: lights_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::TextureView(sky_view) },
                wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::Sampler(sky_sampler) },
                wgpu::BindGroupEntry { binding: 14, resource: acc_n.as_entire_binding() },
            ],
        });
        let pbgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gi publish"),
            entries: &[uniform(0, false), storage(3, false), storage(4, false), storage(5, true), storage(15, true), storage(16, false), storage(17, false)],
        });
        let pbg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gi publish"),
            layout: &pbgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: acc_d.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: acc_i.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: geo_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 15, resource: chart_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 16, resource: pub_d.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 17, resource: pub_i.as_entire_binding() },
            ],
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
        GiGpu {
            pipeline,
            publish,
            pbg,
            pub_d,
            pub_i,
            bg,
            frame_buf,
            params_buf,
            acc_d,
            acc_i,
            acc_n,
            tex_d,
            tex_i,
            view_d,
            view_i,
            sampler,
            geo_buf,
            list_buf,
            width,
            height,
            total,
            updates: 0,
            quality: GiQuality::REALTIME,
            exposure: None,
            params,
            cal: Calibration {
                // Floors: what the authored light levels describe best (ceilings under downward
                // lights are dark in any lighting).
                texels: scene.texels.iter().filter(|t| t.ju != glam::Vec3::ZERO && t.normal.y > 0.7).map(|t| (t.index, t.cell, t.normal)).collect(),
                target: scene.target.clone(),
                fit_cell: scene.fit_cell.clone(),
                sky_cell: scene.sky_cell.clone(),
                sun: scene.sun.as_ref().map(|s| (s.dir, [s.color[0] * scene.sun_k, s.color[1] * scene.sun_k, s.color[2] * scene.sun_k])),
            },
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
        {
            for (buf, tex) in [(&self.pub_d, &self.tex_d), (&self.pub_i, &self.tex_i)] {
                encoder.copy_buffer_to_texture(
                    wgpu::TexelCopyBufferInfo {
                        buffer: buf,
                        layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(self.width * 8), rows_per_image: Some(self.height) },
                    },
                    wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                    wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 },
                );
            }
        }
        self.updates += n as u64;
    }

    /// Exposure: one gain on all emitters, so the lit level lands where the authored light
    /// levels ask (log median over the floors of non-sky cells, which the sun and sky fit
    /// separately). Reads the published lightmap back, so it includes shadows and bounce; waits
    /// for the GPU. Takes effect on later updates (reset and accumulate again). Returns the gain.
    pub fn calibrate(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> f32 {
        let cal = &self.cal;
        let size = self.width as u64 * self.height as u64 * 8;
        let rb = |label| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let (rd, ri) = (rb("gi readback d"), rb("gi readback i"));
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.pub_d, 0, &rd, 0, size);
        enc.copy_buffer_to_buffer(&self.pub_i, 0, &ri, 0, size);
        queue.submit([enc.finish()]);
        for b in [&rd, &ri] {
            b.map_async(wgpu::MapMode::Read, .., |_| {});
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let read = |b: &wgpu::Buffer| -> Vec<u16> { b.get_mapped_range(..).map(|v| bytemuck::cast_slice(&v).to_vec()).unwrap_or_default() };
        let (d, i) = (read(&rd), read(&ri));
        rd.unmap();
        ri.unmap();
        if d.len() < self.width as usize * self.height as usize * 4 || i.len() < d.len() {
            return 1.0;
        }
        let f = |h: u16| half_to_f32(h);
        let sun = cal.sun;
        let ncell = cal.target.len();
        let mut sum = vec![0f64; ncell];
        let mut cnt = vec![0u32; ncell];
        for &(index, cell, normal) in &cal.texels {
            let c = cell as usize;
            if c >= ncell {
                continue;
            }
            let k = index as usize * 4;
            let mut rgb = [f(d[k]) + f(i[k]), f(d[k + 1]) + f(i[k + 1]), f(d[k + 2]) + f(i[k + 2])];
            if let Some((dir, col)) = sun {
                let s = f(d[k + 3]) * normal.dot(dir).max(0.0);
                for j in 0..3 {
                    rgb[j] += col[j] * s;
                }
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
        if let Ok(v) = std::env::var("SL_GI_DEBUG") {
            for c in v.split(',').filter_map(|c| c.parse::<usize>().ok()).filter(|&c| c < ncell) {
                eprintln!("gi cell {c}: mean light {:.3} over {} texels, target {:.3}", sum[c] / cnt[c].max(1) as f64, cnt[c], cal.target[c]);
            }
        }
        // Outdoors (sky cells): the sun and sky, gently.
        if let Some(m) = median(&|c| cal.sky_cell[c]) {
            let k = m.exp().clamp(0.5, 2.5);
            if std::env::var("SL_GI_DEBUG").is_ok() {
                eprintln!("gi exposure: sun and sky x{k:.2} (wanted {:.2})", m.exp());
            }
            for j in 0..3 {
                self.params.sun_col[j] *= k;
            }
            self.params.misc[0] *= k;
        }
        let gain = match median(&|c| cal.fit_cell[c]) {
            Some(m) => (self.params.style[3] * m.exp()).clamp(0.25, 6.0),
            None => self.params.style[3],
        };
        self.params.style[3] = gain;
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.params));
        gain
    }

    /// Forget the accumulated light (the next updates start over).
    pub fn reset(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.acc_d, 0, None);
        encoder.clear_buffer(&self.acc_i, 0, None);
        encoder.clear_buffer(&self.acc_n, 0, None);
        self.updates = 0;
    }
}
