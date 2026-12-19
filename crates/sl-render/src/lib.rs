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
//! Shading goes to an Rgba16Float target and is tonemapped to the output view, so later lighting
//! work has headroom.
//!
//! Nothing here blocks: no `poll(Wait)`, no buffer mapping. Readback lives with the caller.

pub mod mesh;

use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use sl_map::{CellId, Level, UNITS};
use wgpu::util::DeviceExt;

pub use mesh::{LevelMesh, Vertex, map_to_world, world_to_map};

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

/// Look parameters that are not part of the camera.
#[derive(Debug, Clone, Copy)]
pub struct Look {
    pub haze_color: [f32; 3],
    /// Per world unit.
    pub haze_density: f32,
    pub exposure: f32,
    pub clear: [f32; 3],
}

impl Default for Look {
    fn default() -> Self {
        Look { haze_color: [0.035, 0.04, 0.05], haze_density: 0.04, exposure: 1.0, clear: [0.01, 0.01, 0.015] }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    haze: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TonemapParams {
    exposure: f32,
    encode_srgb: f32,
    _pad: [f32; 2],
}

struct Targets {
    size: (u32, u32),
    hdr_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    tonemap_bg: wgpu::BindGroup,
}

pub struct Renderer {
    output_format: wgpu::TextureFormat,
    scene_pipeline: wgpu::RenderPipeline,
    tonemap_pipeline: wgpu::RenderPipeline,
    tonemap_bgl: wgpu::BindGroupLayout,
    globals_buf: wgpu::Buffer,
    globals_bg: wgpu::BindGroup,
    tonemap_buf: wgpu::Buffer,
    clip_bgl: wgpu::BindGroupLayout,
    clip_buf: wgpu::Buffer,
    clip_bg: wgpu::BindGroup,
    clip_data: Vec<f32>,
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    cell_ranges: Vec<Range<u32>>,
    targets: Option<Targets>,
    pub look: Look,
}

impl Renderer {
    /// `output_format` is the format of the view passed to [`Renderer::render`] (swapchain or
    /// offscreen texture). sRGB and non-sRGB formats both work.
    pub fn new(device: &wgpu::Device, level: &Level, output_format: wgpu::TextureFormat) -> Renderer {
        let mesh = LevelMesh::build(level);

        let scene_shader = device.create_shader_module(wgpu::include_wgsl!("scene.wgsl"));
        let tonemap_shader = device.create_shader_module(wgpu::include_wgsl!("tonemap.wgsl"));

        let globals_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("globals"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let tonemap_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tonemap"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let globals_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let globals_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals"),
            layout: &globals_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: globals_buf.as_entire_binding() }],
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

        let scene_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene"),
            bind_group_layouts: &[Some(&globals_bgl), Some(&clip_bgl)],
            immediate_size: 0,
        });
        let tonemap_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tonemap"),
            bind_group_layouts: &[Some(&tonemap_bgl)],
            immediate_size: 0,
        });

        let attrs = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Uint32];
        let scene_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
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
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let tonemap_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("tonemap"),
            layout: Some(&tonemap_layout),
            vertex: wgpu::VertexState {
                module: &tonemap_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &tonemap_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: output_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        // Avoid zero-sized buffers for empty levels.
        let verts: &[u8] = if mesh.vertices.is_empty() { &[0; 64] } else { bytemuck::cast_slice(&mesh.vertices) };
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

        Renderer {
            output_format,
            scene_pipeline,
            tonemap_pipeline,
            tonemap_bgl,
            globals_buf,
            globals_bg,
            tonemap_buf,
            clip_bgl,
            clip_buf,
            clip_bg,
            clip_data: Vec::new(),
            vbuf,
            ibuf,
            cell_ranges: mesh.cells.into_iter().map(|c| c.indices).collect(),
            targets: None,
            look: Look::default(),
        }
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

    pub fn cell_count(&self) -> usize {
        self.cell_ranges.len()
    }

    /// (Re)create the HDR and depth targets if the size changed. Called by `render` as needed.
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let (width, height) = (width.max(1), height.max(1));
        if self.targets.as_ref().is_some_and(|t| t.size == (width, height)) {
            return;
        }
        let size = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
        let mk = |label, format, usage| {
            device
                .create_texture(&wgpu::TextureDescriptor {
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
                .create_view(&Default::default())
        };
        let hdr_view = mk(
            "hdr",
            HDR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let depth_view = mk("depth", DEPTH_FORMAT, wgpu::TextureUsages::RENDER_ATTACHMENT);
        let tonemap_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tonemap"),
            layout: &self.tonemap_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&hdr_view) },
                wgpu::BindGroupEntry { binding: 1, resource: self.tonemap_buf.as_entire_binding() },
            ],
        });
        self.targets = Some(Targets { size: (width, height), hdr_view, depth_view, tonemap_bg });
    }

    /// Record the frame into `encoder`: draw `visible` cells (in order, each clipped to its
    /// region) into the HDR target, then tonemap into `output` (which must have `output_format`
    /// and the given size). Unknown cell ids are ignored. The caller submits.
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
        self.clip_data.clear();
        for d in visible {
            let Some(r) = self.cell_ranges.get(d.cell as usize).filter(|r| !r.is_empty()) else { continue };
            let Some((rec, scissor)) = clip_record(&d.clip, target_size) else { continue };
            let offset = (self.clip_data.len() * 4) as u32;
            self.clip_data.extend_from_slice(&rec);
            draws.push((r.clone(), offset, scissor));
        }
        let need = draws.len().max(1) as u64;
        if self.clip_buf.size() < need * CLIP_STRIDE {
            let (buf, bg) = Self::clip_buffer(device, &self.clip_bgl, need.next_power_of_two());
            self.clip_buf = buf;
            self.clip_bg = bg;
        }
        if !self.clip_data.is_empty() {
            queue.write_buffer(&self.clip_buf, 0, bytemuck::cast_slice(&self.clip_data));
        }
        let t = self.targets.as_ref().expect("targets created by resize");
        let aspect = t.size.0 as f32 / t.size.1 as f32;

        let globals = Globals {
            view_proj: camera.view_proj(aspect).to_cols_array_2d(),
            cam_pos: [camera.pos.x, camera.pos.y, camera.pos.z, 0.0],
            haze: [self.look.haze_color[0], self.look.haze_color[1], self.look.haze_color[2], self.look.haze_density],
        };
        queue.write_buffer(&self.globals_buf, 0, bytemuck::bytes_of(&globals));
        let params = TonemapParams {
            exposure: self.look.exposure,
            encode_srgb: if self.output_format.has_srgb_suffix() { 0.0 } else { 1.0 },
            _pad: [0.0; 2],
        };
        queue.write_buffer(&self.tonemap_buf, 0, bytemuck::bytes_of(&params));

        {
            let [r, g, b] = self.look.clear;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: r as f64, g: g as f64, b: b as f64, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.scene_pipeline);
            pass.set_bind_group(0, &self.globals_bg, &[]);
            pass.set_vertex_buffer(0, self.vbuf.slice(..));
            pass.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            for (range, offset, [x, y, w, h]) in draws {
                pass.set_bind_group(1, &self.clip_bg, &[offset]);
                pass.set_scissor_rect(x, y, w, h);
                pass.draw_indexed(range, 0, 0..1);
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
    }
}

/// Map units per world unit, re-exported for callers converting positions.
pub const MAP_UNITS: i32 = UNITS;
