//! `Level::props` as upright camera-facing billboards: loading the sprites (untrusted paths),
//! placing them, and turning the visible ones into quads each frame. The shading is `fs_prop` /
//! `fs_prop_inferred` in `scene.wgsl`.
//!
//! A sprite is alpha tested, so it writes depth and needs no sorting. Props are not in the
//! acceleration structure, so they cast no ray-query shadows.

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use sl_map::{CellId, Level, UNITS};

use crate::mesh::{NO_LIGHT, map_to_world};
use crate::textures::{Image, decode_png, srgb_to_linear};

/// Largest sprite side accepted, pixels.
const MAX_SPRITE_DIM: u32 = 1024;
/// Largest sprite file read, bytes.
const MAX_SPRITE_BYTES: u64 = 8 << 20;
/// Most distinct sprites per level, and most texels over all of them.
const MAX_SPRITES: usize = 512;
const MAX_TOTAL_TEXELS: u64 = 32 << 20;
/// Largest distance of a sprite edge from its origin, world units.
const MAX_EXTENT: f32 = 64.0;
/// Height given to a sprite whose prop has no extent, world units.
const DEFAULT_HEIGHT: f32 = 0.5;
/// Furthest a sprite is pulled toward the camera (depth only; the projection is unchanged), so
/// one standing against a wall is not sliced by it.
const MAX_PULL: f32 = 0.25;
/// Furthest a sprite is moved to keep it out of the floor or ceiling, world units.
const MAX_FIT: f32 = 0.5;
/// A sprite with both sides longer than this (world units) is backdrop scenery, such as a planet
/// or a ship hung in the sky: no haze or distance dimming, and its cell's walls never slice it.
const BACKDROP_SIDE: f32 = 2.1;
/// Flag bits, matching `scene.wgsl`: the prop is the body of a light fixture; it is a backdrop.
const SELF_LIT: u32 = 1;
const BACKDROP: u32 = 2;

/// One decoded sprite with its self-lit mask (one byte per texel).
#[derive(Debug, Clone)]
pub struct Sprite {
    pub image: Image,
    pub mask: Vec<u8>,
}

/// The distinct sprites of a level and which one each prop uses.
#[derive(Debug, Clone, Default)]
pub struct PropSprites {
    pub sprites: Vec<Sprite>,
    /// Indexed like `Level::props`; `None`: not drawn.
    pub prop_sprite: Vec<Option<u32>>,
}

/// `rel` resolved inside `base`. Refuses absolute paths, `..`, and anything (such as a symlink)
/// that leads outside `base`.
pub fn resolve_sprite_path(base: &Path, rel: &str) -> Result<PathBuf, String> {
    let p = Path::new(rel);
    if rel.is_empty() || !p.components().all(|c| matches!(c, Component::Normal(_) | Component::CurDir)) {
        return Err("path must be relative and stay inside the level directory".into());
    }
    let base = if base.as_os_str().is_empty() { Path::new(".") } else { base };
    let root = base.canonicalize().map_err(|e| e.to_string())?;
    let full = root.join(p).canonicalize().map_err(|e| e.to_string())?;
    if !full.starts_with(&root) {
        return Err("path leads outside the level directory".into());
    }
    Ok(full)
}

fn load_sprite(base: &Path, rel: &str) -> Result<Image, String> {
    let path = resolve_sprite_path(base, rel)?;
    let meta = std::fs::metadata(&path).map_err(|e| e.to_string())?;
    if !meta.is_file() || meta.len() > MAX_SPRITE_BYTES {
        return Err("not a file, or too large".into());
    }
    let bytes = std::fs::read(&path).map_err(|e| e.to_string())?;
    // Check the header's size before anything allocates for the pixels.
    let reader = png::Decoder::new(std::io::Cursor::new(&bytes[..])).read_info().map_err(|e| e.to_string())?;
    let (w, h) = (reader.info().width, reader.info().height);
    if w == 0 || h == 0 || w > MAX_SPRITE_DIM || h > MAX_SPRITE_DIM {
        return Err(format!("sprite is {w}x{h}; the limit is {MAX_SPRITE_DIM}"));
    }
    decode_png(&bytes)
}

/// The lit part of a sprite that belongs to a light: bright, or bright and strongly coloured
/// (the test `sl-import` uses to find lamps). A sprite with hardly any such texels gets its
/// brightest tenth.
fn lit_mask(img: &Image) -> Vec<u8> {
    let stats = |p: &[u8]| {
        let [r, g, b] = [p[0], p[1], p[2]].map(|v| v as f32 / 255.0);
        let (mx, mn) = (r.max(g).max(b), r.min(g).min(b));
        let sat = if mx > 0.0 { (mx - mn) / mx } else { 0.0 };
        (mx, sat, 0.2126 * r + 0.7152 * g + 0.0722 * b)
    };
    let opaque = |p: &[u8]| p[3] >= 128;
    let mut mask: Vec<u8> = img
        .rgba
        .chunks_exact(4)
        .map(|p| {
            let (v, sat, luma) = stats(p);
            let lit = (luma > 0.88 && sat < 0.55) || (sat > 0.5 && v > 0.80 && luma > 0.45);
            if opaque(p) && lit { 255 } else { 0 }
        })
        .collect();
    if mask.iter().filter(|&&m| m > 0).count() < 5 {
        let score = |p: &[u8]| {
            let (v, sat, _) = stats(p);
            v * (0.6 + sat)
        };
        let mut scores: Vec<f32> = img.rgba.chunks_exact(4).filter(|p| opaque(p)).map(score).collect();
        scores.sort_by(|a, b| b.total_cmp(a));
        if let Some(&cut) = scores.get(scores.len() / 10) {
            for (m, p) in mask.iter_mut().zip(img.rgba.chunks_exact(4)) {
                *m = if opaque(p) && score(p) >= cut { 255 } else { 0 };
            }
        }
    }
    mask
}

impl PropSprites {
    /// Load every sprite named by a prop, relative to `base` (the level file's directory).
    /// A sprite that cannot be used is reported in `missing` and its props are skipped.
    pub fn load(level: &Level, base: &Path, missing: &mut Vec<(String, String)>) -> PropSprites {
        let mut out = PropSprites::default();
        let mut by_path: HashMap<&str, Option<u32>> = HashMap::new();
        let mut texels = 0u64;
        for prop in &level.props {
            let layer = prop.sprite.as_deref().and_then(|rel| {
                *by_path.entry(rel).or_insert_with(|| {
                    let loaded = if out.sprites.len() >= MAX_SPRITES {
                        Err("too many sprites".into())
                    } else {
                        load_sprite(base, rel).and_then(|img| {
                            let n = img.width as u64 * img.height as u64;
                            if texels + n > MAX_TOTAL_TEXELS {
                                return Err("sprites use too much memory".into());
                            }
                            texels += n;
                            Ok(img)
                        })
                    };
                    match loaded {
                        Ok(image) => {
                            let mask = lit_mask(&image);
                            out.sprites.push(Sprite { image, mask });
                            Some(out.sprites.len() as u32 - 1)
                        }
                        Err(e) => {
                            eprintln!("warning: prop sprite {rel}: {e}; skipping its props");
                            missing.push((rel.to_string(), e));
                            None
                        }
                    }
                })
            });
            out.prop_sprite.push(layer);
        }
        out
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PropVertex {
    /// Pulled toward the camera (depth), same screen position as `world`.
    pos: [f32; 3],
    world: [f32; 3],
    uv: [f32; 2],
    light: u32,
    cell: u32,
    flags: u32,
}

struct Placed {
    prop: usize,
    cell: CellId,
    sprite: u32,
    /// World x, z of the origin.
    xz: [f32; 2],
    /// `[left, right, bottom, top]`, world units.
    extent: [f32; 4],
    /// Height of the origin above the floor, or (hanging) above the ceiling, map units.
    height: i32,
    hanging: bool,
    light: u32,
    flags: u32,
    /// Origin height and the vertical shift that keeps it in the room, world units.
    y: f32,
}

pub(crate) const VERTEX_STRIDE: u64 = std::mem::size_of::<PropVertex>() as u64;

pub(crate) fn vertex_attrs() -> [wgpu::VertexAttribute; 6] {
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Uint32, 4 => Uint32, 5 => Uint32]
}

/// The quads to draw this frame: (sprite, draw-list index, first vertex).
pub(crate) type PropDraw = (u32, usize, u32);

pub(crate) struct Props {
    placed: Vec<Placed>,
    /// Per cell: props (indices into `placed`) whose footprint reaches into it.
    by_cell: Vec<Vec<u32>>,
    pub(crate) pipeline: wgpu::RenderPipeline,
    pub(crate) pipeline_inferred: wgpu::RenderPipeline,
    pub(crate) bind_groups: Vec<wgpu::BindGroup>,
    pub(crate) sprite_bgl: wgpu::BindGroupLayout,
    pub(crate) vbuf: wgpu::Buffer,
    verts: Vec<PropVertex>,
}

fn extent_of(e: Option<[f32; 4]>, img: &Image) -> Option<[f32; 4]> {
    let Some(e) = e else {
        let half = DEFAULT_HEIGHT * img.width as f32 / img.height as f32 * 0.5;
        return Some([-half, half, 0.0, DEFAULT_HEIGHT]);
    };
    let ok = e.iter().all(|v| v.is_finite() && v.abs() <= MAX_EXTENT) && e[0] < e[1] && e[2] < e[3];
    ok.then_some(e)
}

/// Squared distance from `p` to segment `ab`, map units.
fn dist2_segment(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (e, d) = ([b[0] - a[0], b[1] - a[1]], [p[0] - a[0], p[1] - a[1]]);
    let t = ((d[0] * e[0] + d[1] * e[1]) / (e[0] * e[0] + e[1] * e[1]).max(1e-9)).clamp(0.0, 1.0);
    (d[0] - e[0] * t).powi(2) + (d[1] - e[1] * t).powi(2)
}

/// Cells a disc of radius `r` (map units) at `p` in `start` reaches through portals. A sprite
/// straddling a portal is drawn through each of these cells' windows, or it would be cut off.
fn footprint(level: &Level, start: CellId, p: [f64; 2], r: f64) -> Vec<CellId> {
    let vert = |v: u32| level.vertices.get(v as usize).map_or([0.0; 2], |v| [v[0] as f64, v[1] as f64]);
    let mut out = vec![start];
    let mut k = 0;
    while k < out.len() && out.len() < 32 {
        let cell = &level.cells[out[k] as usize];
        k += 1;
        for (i, edge) in cell.edges.iter().enumerate() {
            let Some(n) = edge.neighbor else { continue };
            if out.contains(&n) || n as usize >= level.cells.len() || cell.verts.is_empty() {
                continue;
            }
            let (a, b) = (vert(cell.verts[i % cell.verts.len()]), vert(cell.verts[(i + 1) % cell.verts.len()]));
            if dist2_segment(p, a, b) <= r * r {
                out.push(n);
            }
        }
    }
    out
}

impl Props {
    /// `None` when there is nothing to draw.
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        level: &Level,
        sprites: &PropSprites,
        layouts: [&wgpu::BindGroupLayout; 3],
        shader: &wgpu::ShaderModule,
    ) -> Option<Props> {
        let u = UNITS as f64;
        let mut placed = Vec::new();
        let mut by_cell = vec![Vec::new(); level.cells.len()];
        for (i, prop) in level.props.iter().enumerate() {
            let Some(sprite) = sprites.prop_sprite.get(i).copied().flatten() else { continue };
            let Some(cell) = level.cells.get(prop.cell as usize) else { continue };
            let Some(extent) = extent_of(prop.extent, &sprites.sprites[sprite as usize].image) else { continue };
            let room = cell.ceil_h.saturating_sub(cell.floor_h);
            let hanging = prop.pos[2] >= room.saturating_sub(8);
            let surface_light = if hanging { cell.ceiling.light } else { cell.floor.light };
            let p = [prop.pos[0] as f64, prop.pos[1] as f64];
            let reach = extent[0].abs().max(extent[1].abs()) as f64 * u;
            for c in footprint(level, prop.cell, p, reach) {
                by_cell[c as usize].push(placed.len() as u32);
            }
            let world = map_to_world(p[0], p[1], 0.0);
            placed.push(Placed {
                prop: i,
                cell: prop.cell,
                sprite,
                xz: [world.x, world.z],
                extent,
                height: if hanging { prop.pos[2].saturating_sub(room) } else { prop.pos[2] },
                hanging,
                light: surface_light.filter(|&l| (l as usize) < level.lights.len()).unwrap_or(NO_LIGHT),
                flags: if (extent[1] - extent[0]).min(extent[3] - extent[2]) > BACKDROP_SIDE { BACKDROP } else { 0 },
                y: 0.0,
            });
        }
        if placed.is_empty() {
            return None;
        }
        // A fixture's body is the prop at the same spot whose picture covers the light point.
        for f in &level.fixtures {
            let body = placed.iter_mut().find(|p| {
                let prop = &level.props[p.prop];
                let h = f.pos[2] as f32 - prop.pos[2] as f32;
                let slack = f.radius.max(0.25);
                prop.cell == f.cell
                    && prop.pos[0].abs_diff(f.pos[0]) <= 8
                    && prop.pos[1].abs_diff(f.pos[1]) <= 8
                    && (p.extent[2] - slack..=p.extent[3] + slack).contains(&(h / UNITS as f32))
                    && p.flags & SELF_LIT == 0
            });
            if let Some(p) = body {
                p.flags |= SELF_LIT;
            }
        }

        let sprite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sprite"),
            entries: &[
                crate::texture_entry(1, true, wgpu::TextureViewDimension::D2),
                crate::texture_entry(2, true, wgpu::TextureViewDimension::D2),
            ],
        });
        let bind_groups = sprites.sprites.iter().map(|s| upload(device, queue, &sprite_bgl, s)).collect();
        let [globals, clip, light] = layouts;
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("props"),
            bind_group_layouts: &[Some(globals), Some(clip), Some(&sprite_bgl), Some(light)],
            immediate_size: 0,
        });
        let attrs = vertex_attrs();
        let pipeline_for = |fs: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("props"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some("vs_prop"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: VERTEX_STRIDE,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &attrs,
                    })],
                },
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: crate::DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: shader,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: crate::HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipeline = pipeline_for("fs_prop");
        let pipeline_inferred = pipeline_for("fs_prop_inferred");
        let mut props = Props {
            vbuf: vertex_buffer(device, 6 * 64),
            placed,
            by_cell,
            pipeline,
            pipeline_inferred,
            bind_groups,
            sprite_bgl,
            verts: Vec::new(),
        };
        props.set_heights(level);
        Some(props)
    }

    /// Follow the cells' current floor and ceiling heights (doors, lifts). Hanging props move
    /// with the ceiling, the rest with the floor.
    pub(crate) fn set_heights(&mut self, level: &Level) {
        let u = UNITS as f32;
        for p in &mut self.placed {
            let Some(c) = level.cells.get(p.cell as usize) else { continue };
            let (floor, ceil) = (c.floor_h as f32 / u, c.ceil_h as f32 / u);
            let y = if p.hanging { ceil } else { floor } + p.height as f32 / u;
            // Sprites reach a little past their origin; over a depth buffer that part would be
            // buried, so move it back into the room.
            let fit = if p.hanging { (ceil - (y + p.extent[3])).min(0.0) } else { (floor - (y + p.extent[2])).max(0.0) };
            p.y = y + fit.clamp(-MAX_FIT, MAX_FIT);
        }
    }

    /// Build this frame's quads. A prop is drawn when its own cell is among `draw_cells` (the
    /// frame's draws, in order), through the window of every drawn cell its footprint reaches.
    ///
    /// The pull toward the camera is only for its own cell's window, which shows nothing nearer
    /// than that cell. A neighbour's window also covers the neighbour's own walls, and a pulled
    /// prop just behind one of those would show through it.
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        draw_cells: &[CellId],
        cam_pos: Vec3,
        right: Vec3,
    ) -> Vec<PropDraw> {
        self.verts.clear();
        let mut out = Vec::new();
        let mut visible = vec![false; self.by_cell.len()];
        for &c in draw_cells {
            visible[c as usize] = true;
        }
        let mut first = vec![[None::<u32>; 2]; self.placed.len()];
        for (draw, &c) in draw_cells.iter().enumerate() {
            for &i in &self.by_cell[c as usize] {
                let p = &self.placed[i as usize];
                if !visible[p.cell as usize] {
                    continue;
                }
                let own = c == p.cell;
                let v = *first[i as usize][own as usize].get_or_insert_with(|| {
                    let v = self.verts.len() as u32;
                    push_quad(&mut self.verts, p, cam_pos, right, own);
                    v
                });
                out.push((p.sprite, draw, v));
            }
        }
        let bytes: &[u8] = bytemuck::cast_slice(&self.verts);
        if bytes.len() as u64 > self.vbuf.size() {
            self.vbuf = vertex_buffer(device, self.verts.len().next_power_of_two());
        }
        if !bytes.is_empty() {
            queue.write_buffer(&self.vbuf, 0, bytes);
        }
        out
    }
}

fn push_quad(out: &mut Vec<PropVertex>, p: &Placed, cam: Vec3, right: Vec3, pulled: bool) {
    let [l, r, b, t] = p.extent;
    let origin = Vec3::new(p.xz[0], p.y, p.xz[1]);
    let to = Vec3::new(origin.x - cam.x, 0.0, origin.z - cam.z);
    let reach = l.abs().max(r.abs());
    let pull = if p.flags & BACKDROP != 0 { reach } else { reach.min(MAX_PULL) };
    let k = if pulled { 1.0 - pull / to.length().max(pull * 3.0) } else { 1.0 };
    let corner = |x: f32, y: f32, uv: [f32; 2]| {
        let world = origin + right * x + Vec3::Y * y;
        PropVertex {
            pos: (cam + (world - cam) * k).to_array(),
            world: world.to_array(),
            uv,
            light: p.light,
            cell: p.cell,
            flags: p.flags,
        }
    };
    let (bl, br) = (corner(l, b, [0.0, 1.0]), corner(r, b, [1.0, 1.0]));
    let (tl, tr) = (corner(l, t, [0.0, 0.0]), corner(r, t, [1.0, 0.0]));
    out.extend([bl, br, tr, bl, tr, tl]);
}

fn vertex_buffer(device: &wgpu::Device, vertices: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("prop vertices"),
        size: (vertices * std::mem::size_of::<PropVertex>()) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Mip chain of a sprite of any size: (width, height, sRGB RGBA, mask). Colour is averaged
/// weighted by alpha, and transparent texels take their neighbours' colour so filtering at the
/// cutout edge never pulls in black.
fn sprite_mips(s: &Sprite) -> Vec<(u32, u32, Vec<u8>, Vec<u8>)> {
    let (mut w, mut h) = (s.image.width, s.image.height);
    // Premultiplied linear colour, alpha, mask.
    let mut cur: Vec<[f32; 5]> = s
        .image
        .rgba
        .chunks_exact(4)
        .zip(&s.mask)
        .map(|(p, &m)| {
            let a = p[3] as f32 / 255.0;
            [srgb_to_linear(p[0]) * a, srgb_to_linear(p[1]) * a, srgb_to_linear(p[2]) * a, a, m as f32 / 255.0 * a]
        })
        .collect();
    let srgb = |c: f32| {
        let c = c.clamp(0.0, 1.0);
        let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
        (s * 255.0 + 0.5) as u8
    };
    let mut out = Vec::new();
    loop {
        let mut rgba: Vec<u8> = cur
            .iter()
            .flat_map(|p| {
                let k = if p[3] > 1e-5 { 1.0 / p[3] } else { 0.0 };
                [srgb(p[0] * k), srgb(p[1] * k), srgb(p[2] * k), (p[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8]
            })
            .collect();
        bleed(&mut rgba, w as usize, h as usize);
        let mask = cur.iter().map(|p| (if p[3] > 1e-5 { p[4] / p[3] } else { 0.0 } * 255.0 + 0.5) as u8).collect();
        out.push((w, h, rgba, mask));
        if w == 1 && h == 1 {
            break;
        }
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        cur = (0..nw * nh)
            .map(|i| {
                let (x, y) = (i % nw, i / nw);
                let (x0, x1) = (x * w / nw, ((x + 1) * w).div_ceil(nw));
                let (y0, y1) = (y * h / nh, ((y + 1) * h).div_ceil(nh));
                let mut acc = [0.0f32; 5];
                for sy in y0..y1 {
                    for sx in x0..x1 {
                        for (a, v) in acc.iter_mut().zip(cur[(sy * w + sx) as usize]) {
                            *a += v;
                        }
                    }
                }
                acc.map(|v| v / ((x1 - x0) * (y1 - y0)) as f32)
            })
            .collect();
        (w, h) = (nw, nh);
    }
    out
}

/// Give fully transparent texels next to opaque ones their average colour (two rings).
fn bleed(rgba: &mut [u8], w: usize, h: usize) {
    let mut filled: Vec<bool> = rgba.chunks_exact(4).map(|p| p[3] > 0).collect();
    for _ in 0..2 {
        let before = filled.clone();
        for y in 0..h {
            for x in 0..w {
                if before[y * w + x] {
                    continue;
                }
                let (mut sum, mut n) = ([0u32; 3], 0u32);
                for ny in y.saturating_sub(1)..(y + 2).min(h) {
                    for nx in x.saturating_sub(1)..(x + 2).min(w) {
                        if before[ny * w + nx] {
                            n += 1;
                            for k in 0..3 {
                                sum[k] += rgba[(ny * w + nx) * 4 + k] as u32;
                            }
                        }
                    }
                }
                if n > 0 {
                    for k in 0..3 {
                        rgba[(y * w + x) * 4 + k] = (sum[k] / n) as u8;
                    }
                    filled[y * w + x] = true;
                }
            }
        }
    }
}

fn upload(device: &wgpu::Device, queue: &wgpu::Queue, layout: &wgpu::BindGroupLayout, s: &Sprite) -> wgpu::BindGroup {
    let mips = sprite_mips(s);
    let tex = |label, format, texel: u32, data: &dyn Fn(usize) -> Vec<u8>| {
        let t = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: s.image.width, height: s.image.height, depth_or_array_layers: 1 },
            mip_level_count: mips.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        for (m, &(w, h, ..)) in mips.iter().enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &t, mip_level: m as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                &data(m),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(texel * w), rows_per_image: Some(h) },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
        }
        t.create_view(&Default::default())
    };
    let color = tex("sprite", wgpu::TextureFormat::Rgba8UnormSrgb, 4, &|m| mips[m].2.clone());
    let mask = tex("sprite mask", wgpu::TextureFormat::R8Unorm, 1, &|m| mips[m].3.clone());
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sprite"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&color) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&mask) },
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sprite paths are untrusted: nothing outside the level directory resolves.
    #[test]
    fn sprite_paths_cannot_escape() {
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        assert!(resolve_sprite_path(&base, "props.rs").is_ok());
        for bad in ["../Cargo.toml", "a/../../Cargo.toml", "/etc/hosts", ""] {
            assert!(resolve_sprite_path(&base, bad).is_err(), "{bad:?}");
        }
    }
}
