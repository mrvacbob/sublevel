//! Capture sets: the displayed frame plus plain auxiliary images for one view, for a person or
//! an image model to read (F12 in the window, `--capture-set <dir>` headless).
//!
//! Written into the directory:
//! - `color.png` the final tonemapped frame (bloom included), 8-bit sRGB;
//! - `albedo.png` texture times material colour, no light, no fog (sRGB);
//! - `emissive.png` emissive and glow-mask contribution only (sRGB, clipped at 1);
//! - `normal.png` world-space normal including normal maps, n * 0.5 + 0.5 (world axes: x right
//!   on the map, y up, z = -map y);
//! - `depth.png` 16-bit linear view distance, 0 at the eye to 65535 at `depth_far` (see
//!   meta.json; background is 65535), and `depth_view.png` an 8-bit near-bright view of it;
//! - `cell_id.png` each cell as a flat, distinct colour (background black);
//! - `meta.json` level path, pose arguments that reproduce the view, size, FOV, near/far.
//!
//! The extra images come from re-rendering the visible set with a debug output selector in the
//! scene shader; nothing extra runs when not capturing.

use std::path::Path;

use sl_map::Level;
use sl_render::{DebugOutput, LevelTextures, Look, Renderer};

use crate::{Pose, VisMode, draw_list, gpu, look_args};

fn f16_to_f32(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as f32;
    s * match e {
        0 => m / 1024.0 * 2f32.powi(-14),
        31 => {
            if m == 0.0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

fn linear_to_srgb8(c: f32) -> u8 {
    let c = if c.is_finite() { c.clamp(0.0, 1.0) } else { 0.0 };
    let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0 + 0.5) as u8
}

/// Copy `tex` (one mip, `bpp` bytes per texel) to the CPU, waiting for the GPU.
fn read_texture(device: &wgpu::Device, queue: &wgpu::Queue, tex: &wgpu::Texture, (w, h): (u32, u32), bpp: u32) -> Result<Vec<u8>, String> {
    let row = (w * bpp).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("capture readback"),
        size: (row * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    queue.submit([enc.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    buf.map_async(wgpu::MapMode::Read, .., move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("poll: {e}"))?;
    rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("map: {e}"))?;
    let mut out = Vec::with_capacity((w * h * bpp) as usize);
    {
        let data = buf.get_mapped_range(..).map_err(|e| format!("mapped range: {e}"))?;
        for y in 0..h {
            let s = (y * row) as usize;
            out.extend_from_slice(&data[s..s + (w * bpp) as usize]);
        }
    }
    buf.unmap();
    Ok(out)
}

fn write_png(path: &Path, (w, h): (u32, u32), color: png::ColorType, depth: png::BitDepth, data: &[u8], srgb: bool) -> Result<(), String> {
    let file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
    enc.set_color(color);
    enc.set_depth(depth);
    if srgb {
        enc.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    }
    let mut wr = enc.write_header().map_err(|e| e.to_string())?;
    wr.write_image_data(data).map_err(|e| e.to_string())
}

/// Render the view once per output and write the capture set into `dir`.
#[allow(clippy::too_many_arguments)]
pub fn write_set(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut Renderer,
    level: &Level,
    level_path: &str,
    pose: Pose,
    vis: VisMode,
    (w, h): (u32, u32),
    dir: &Path,
) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let cells = draw_list(level, vis, &pose, (w, h));
    let camera = pose.camera();
    let format = renderer.output_format();
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("capture colour"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = target.create_view(&Default::default());
    let render = |renderer: &mut Renderer, d: DebugOutput| {
        renderer.set_debug_output(d);
        let mut enc = device.create_command_encoder(&Default::default());
        renderer.render(device, queue, &mut enc, &view, (w, h), &camera, &cells);
        queue.submit([enc.finish()]);
    };
    let n = (w * h) as usize;

    // Final frame, in whatever format the renderer outputs.
    render(renderer, DebugOutput::Shaded);
    let rgba: Vec<u8> = match format {
        wgpu::TextureFormat::Rgba16Float => read_texture(device, queue, &target, (w, h), 8)?
            .chunks_exact(8)
            .flat_map(|p| {
                let c = |k: usize| linear_to_srgb8(f16_to_f32(u16::from_le_bytes([p[2 * k], p[2 * k + 1]])));
                [c(0), c(1), c(2), 255]
            })
            .collect(),
        f => {
            let raw = read_texture(device, queue, &target, (w, h), 4)?;
            let bgra = matches!(f, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb);
            raw.chunks_exact(4).flat_map(|p| if bgra { [p[2], p[1], p[0], 255] } else { [p[0], p[1], p[2], 255] }).collect()
        }
    };
    write_png(&dir.join("color.png"), (w, h), png::ColorType::Rgba, png::BitDepth::Eight, &rgba, true)?;

    // Debug outputs from the HDR target.
    let grab = |renderer: &mut Renderer, d: DebugOutput| -> Result<Vec<[f32; 4]>, String> {
        render(renderer, d);
        let tex = renderer.hdr_texture().ok_or("no HDR target")?;
        let raw = read_texture(device, queue, tex, (w, h), 8)?;
        Ok(raw.chunks_exact(8).map(|p| std::array::from_fn(|k| f16_to_f32(u16::from_le_bytes([p[2 * k], p[2 * k + 1]])))).collect())
    };
    let result = (|| -> Result<f32, String> {
        let srgb = |v: &[[f32; 4]]| -> Vec<u8> { v.iter().flat_map(|p| [linear_to_srgb8(p[0]), linear_to_srgb8(p[1]), linear_to_srgb8(p[2])]).collect() };
        let raw8 = |v: &[[f32; 4]]| -> Vec<u8> {
            v.iter().flat_map(|p| [0, 1, 2].map(|k| if p[3] > 0.5 { (p[k].clamp(0.0, 1.0) * 255.0 + 0.5) as u8 } else { 0 })).collect()
        };
        let a = grab(renderer, DebugOutput::Albedo)?;
        write_png(&dir.join("albedo.png"), (w, h), png::ColorType::Rgb, png::BitDepth::Eight, &srgb(&a), true)?;
        let e = grab(renderer, DebugOutput::Emissive)?;
        let e: Vec<[f32; 4]> = e.into_iter().map(|p| if p[3] > 0.5 { p } else { [0.0; 4] }).collect();
        write_png(&dir.join("emissive.png"), (w, h), png::ColorType::Rgb, png::BitDepth::Eight, &srgb(&e), true)?;
        let nrm = grab(renderer, DebugOutput::Normal)?;
        write_png(&dir.join("normal.png"), (w, h), png::ColorType::Rgb, png::BitDepth::Eight, &raw8(&nrm), false)?;
        let ids = grab(renderer, DebugOutput::CellId)?;
        write_png(&dir.join("cell_id.png"), (w, h), png::ColorType::Rgb, png::BitDepth::Eight, &raw8(&ids), false)?;
        let d = grab(renderer, DebugOutput::Depth)?;
        let far = d.iter().filter(|p| p[3] > 0.5 && p[0].is_finite()).map(|p| p[0]).fold(0.0f32, f32::max).max(1.0);
        let depth16: Vec<u8> = d
            .iter()
            .flat_map(|p| {
                let v = if p[3] > 0.5 { (p[0] / far).clamp(0.0, 1.0) } else { 1.0 };
                ((v * 65535.0 + 0.5) as u16).to_be_bytes()
            })
            .collect();
        write_png(&dir.join("depth.png"), (w, h), png::ColorType::Grayscale, png::BitDepth::Sixteen, &depth16, false)?;
        let view8: Vec<u8> = d.iter().map(|p| if p[3] > 0.5 { ((1.0 - (p[0] / far).clamp(0.0, 1.0).sqrt()) * 255.0) as u8 } else { 0 }).collect();
        write_png(&dir.join("depth_view.png"), (w, h), png::ColorType::Grayscale, png::BitDepth::Eight, &view8, false)?;
        let _ = n;
        Ok(far)
    })();
    renderer.set_debug_output(DebugOutput::Shaded);
    let far = result?;
    let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
    let meta = format!(
        "{{\n  \"level\": \"{}\",\n  \"level_name\": \"{}\",\n  \"args\": \"{} {}\",\n  \"size\": [{w}, {h}],\n  \"fov_y_degrees\": {:.2},\n  \"camera_near\": {},\n  \"camera_far\": {},\n  \"depth_far\": {far:.4},\n  \"depth_units\": \"world units (1024 map units); depth.png is linear view distance / depth_far, background 65535\",\n  \"normal_space\": \"world: x = map +x, y = up, z = map -y; encoded n*0.5+0.5\",\n  \"visible_cells\": {}\n}}\n",
        esc(level_path),
        esc(&level.name),
        pose.args(),
        esc(&look_args(&renderer.look)),
        camera.fov_y.to_degrees(),
        camera.near,
        camera.far,
        cells.len()
    );
    std::fs::write(dir.join("meta.json"), meta).map_err(|e| format!("meta.json: {e}"))?;
    Ok(())
}

/// Headless capture set (no window): `--capture-set <dir>` with the usual pose flags.
#[allow(clippy::too_many_arguments)]
pub fn run_headless(
    level: &Level,
    level_path: &str,
    textures: &LevelTextures,
    look: Look,
    pose: Pose,
    vis: VisMode,
    size: (u32, u32),
    dir: &Path,
    accumulate: u32,
) -> Result<(), String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let g = pollster::block_on(gpu::init(instance, None))?;
    let mut renderer = Renderer::new(&g.device, &g.queue, level, textures, wgpu::TextureFormat::Rgba8UnormSrgb);
    renderer.look = look;
    if look.lights == sl_render::LightMode::Inferred {
        renderer.set_gi_quality(sl_render::gi_gpu::GiQuality::STILL);
        renderer.gi_accumulate(&g.device, &g.queue, accumulate);
    }
    if look.lights == sl_render::LightMode::Traced {
        converge_traced(&g.device, &g.queue, &mut renderer, level, pose, vis, size, accumulate);
    }
    write_set(&g.device, &g.queue, &mut renderer, level, level_path, pose, vis, size, dir)?;
    eprintln!("wrote capture set {}", dir.display());
    Ok(())
}

/// Average `frames` traced frames at `pose` (output thrown away), so the next one is smooth.
#[allow(clippy::too_many_arguments)]
fn converge_traced(device: &wgpu::Device, queue: &wgpu::Queue, renderer: &mut Renderer, level: &Level, pose: Pose, vis: VisMode, (w, h): (u32, u32), frames: u32) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("converge"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: renderer.output_format(),
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&Default::default());
    let cells = draw_list(level, vis, &pose, (w, h));
    for _ in 1..frames {
        let mut enc = device.create_command_encoder(&Default::default());
        renderer.render(device, queue, &mut enc, &view, (w, h), &pose.camera(), &cells);
        queue.submit([enc.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }
}
