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
use sl_render::{DebugOutput, LevelTextures, LightMode, Look, Renderer};

use crate::{Pose, VisMode, draw_list, gpu, look_args};

/// RGBA texels of an `Rgba16Float` readback.
fn rgba16f(raw: &[u8]) -> impl Iterator<Item = [f32; 4]> {
    raw.as_chunks::<8>().0.iter().map(|p| std::array::from_fn(|k| f16_to_f32(u16::from_le_bytes([p[2 * k], p[2 * k + 1]]))))
}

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

pub fn write_png(path: &Path, (w, h): (u32, u32), color: png::ColorType, depth: png::BitDepth, data: &[u8], srgb: bool) -> Result<(), String> {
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

/// The auxiliary images, from debug renders into the HDR target (`grab`). Returns the view
/// distance that `depth.png` maps to full scale.
fn write_debug_images(dir: &Path, size: (u32, u32), mut grab: impl FnMut(DebugOutput) -> Result<Vec<[f32; 4]>, String>) -> Result<f32, String> {
    let rgb = |name: &str, data: &[u8], srgb: bool| write_png(&dir.join(name), size, png::ColorType::Rgb, png::BitDepth::Eight, data, srgb);
    let gray = |name: &str, depth: png::BitDepth, data: &[u8]| write_png(&dir.join(name), size, png::ColorType::Grayscale, depth, data, false);
    let srgb = |v: &[[f32; 4]]| -> Vec<u8> { v.iter().flat_map(|p| [linear_to_srgb8(p[0]), linear_to_srgb8(p[1]), linear_to_srgb8(p[2])]).collect() };
    let raw8 = |v: &[[f32; 4]]| -> Vec<u8> {
        v.iter().flat_map(|p| [0, 1, 2].map(|k| if p[3] > 0.5 { (p[k].clamp(0.0, 1.0) * 255.0 + 0.5) as u8 } else { 0 })).collect()
    };
    rgb("albedo.png", &srgb(&grab(DebugOutput::Albedo)?), true)?;
    let mut emissive = grab(DebugOutput::Emissive)?;
    for p in &mut emissive {
        if p[3] <= 0.5 {
            *p = [0.0; 4];
        }
    }
    rgb("emissive.png", &srgb(&emissive), true)?;
    rgb("normal.png", &raw8(&grab(DebugOutput::Normal)?), false)?;
    rgb("cell_id.png", &raw8(&grab(DebugOutput::CellId)?), false)?;
    let d = grab(DebugOutput::Depth)?;
    let far = d.iter().filter(|p| p[3] > 0.5 && p[0].is_finite()).map(|p| p[0]).fold(0.0f32, f32::max).max(1.0);
    let depth16: Vec<u8> = d
        .iter()
        .flat_map(|p| {
            let v = if p[3] > 0.5 { (p[0] / far).clamp(0.0, 1.0) } else { 1.0 };
            ((v * 65535.0 + 0.5) as u16).to_be_bytes()
        })
        .collect();
    gray("depth.png", png::BitDepth::Sixteen, &depth16)?;
    let view8: Vec<u8> = d.iter().map(|p| if p[3] > 0.5 { ((1.0 - (p[0] / far).clamp(0.0, 1.0).sqrt()) * 255.0) as u8 } else { 0 }).collect();
    gray("depth_view.png", png::BitDepth::Eight, &view8)?;
    Ok(far)
}

/// Render the view once per output and write the capture set into `dir`.
#[allow(clippy::too_many_arguments)]
pub fn write_set(
    g: &gpu::Gpu,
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
    let target = gpu::target(&g.device, "capture colour", (w, h), format, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC);
    let view = target.create_view(&Default::default());
    let render = |renderer: &mut Renderer, d: DebugOutput| {
        renderer.set_debug_output(d);
        gpu::draw_frame(g, renderer, &view, (w, h), &pose, &cells);
    };

    // Final frame, in whatever format the renderer outputs.
    render(renderer, DebugOutput::Shaded);
    let rgba: Vec<u8> = match format {
        wgpu::TextureFormat::Rgba16Float => rgba16f(&gpu::read_texture(g, &target, (w, h), 8)?)
            .flat_map(|p| [linear_to_srgb8(p[0]), linear_to_srgb8(p[1]), linear_to_srgb8(p[2]), 255])
            .collect(),
        f => {
            let raw = gpu::read_texture(g, &target, (w, h), 4)?;
            let bgra = matches!(f, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb);
            raw.as_chunks::<4>().0.iter().flat_map(|p| if bgra { [p[2], p[1], p[0], 255] } else { [p[0], p[1], p[2], 255] }).collect()
        }
    };
    write_png(&dir.join("color.png"), (w, h), png::ColorType::Rgba, png::BitDepth::Eight, &rgba, true)?;

    // Debug outputs from the HDR target.
    let result = write_debug_images(dir, (w, h), |d| {
        render(renderer, d);
        let tex = renderer.hdr_texture().ok_or("no HDR target")?;
        Ok(rgba16f(&gpu::read_texture(g, tex, (w, h), 8)?).collect())
    });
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
    let g = gpu::headless()?;
    let mut renderer = Renderer::new(&g.device, &g.queue, level, textures, wgpu::TextureFormat::Rgba8UnormSrgb);
    renderer.look = look;
    if look.lights == LightMode::Inferred {
        renderer.set_gi_quality(sl_render::gi_gpu::GiQuality::STILL);
        renderer.gi_accumulate(&g.device, &g.queue, accumulate);
    }
    if look.lights == LightMode::Traced {
        converge_traced(&g, &mut renderer, level, pose, vis, size, accumulate);
    }
    write_set(&g, &mut renderer, level, level_path, pose, vis, size, dir)?;
    eprintln!("wrote capture set {}", dir.display());
    Ok(())
}

/// Average `frames` traced frames at `pose` (output thrown away), so the next one is smooth.
fn converge_traced(g: &gpu::Gpu, renderer: &mut Renderer, level: &Level, pose: Pose, vis: VisMode, size: (u32, u32), frames: u32) {
    let tex = gpu::target(&g.device, "converge", size, renderer.output_format(), wgpu::TextureUsages::RENDER_ATTACHMENT);
    let view = tex.create_view(&Default::default());
    let cells = draw_list(level, vis, &pose, size);
    for _ in 1..frames {
        gpu::draw_frame(g, renderer, &view, size, &pose, &cells);
        let _ = gpu::wait(&g.device);
    }
}
