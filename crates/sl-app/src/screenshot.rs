//! Offscreen single-frame render to PNG (native only; blocks on readback).

use sl_map::Level;
use sl_render::{LevelTextures, Look, Renderer};

use crate::{Pose, VisMode, draw_list, gpu};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// `--path`: distances in map units and a turn (radians), spread evenly over `frames`.
#[derive(Debug, Clone, Copy)]
pub struct PathMove {
    pub forward: f64,
    pub right: f64,
    pub yaw: f32,
    pub frames: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn run(
    level: &Level,
    textures: &LevelTextures,
    look: Look,
    pose: Pose,
    vis: VisMode,
    (w, h): (u32, u32),
    out: &str,
    bench: u32,
    accumulate: u32,
    path: Option<PathMove>,
) -> Result<(), String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let g = pollster::block_on(gpu::init(instance, None))?;
    let t_load = std::time::Instant::now();
    let mut renderer = Renderer::new(&g.device, &g.queue, level, textures, FORMAT);
    let li = renderer.light_info();
    eprintln!(
        "renderer setup {:.1} ms; inferred lights: {} emitters ({} fixtures, {} liquid, {} fills), {} sky cells, sun {}, solve error {:.2}, derive {:.1} ms; ray query {} ({} triangles, AS build {:.1} ms)",
        t_load.elapsed().as_secs_f64() * 1000.0,
        li.emitters,
        li.stats.fixtures,
        li.stats.liquids,
        li.stats.fills,
        li.stats.sky_cells,
        li.sun.map_or("none".to_string(), |s| format!(
            "{} dir {:.2},{:.2},{:.2} (found {:.0} deg)",
            if s.from_sky { "from sky" } else { "fallback" },
            s.dir.x,
            s.dir.y,
            s.dir.z,
            s.found_elevation
        )),
        li.stats.mean_error,
        li.stats.millis,
        if li.ray_query { "on" } else { "off" },
        li.shadow_triangles,
        li.as_millis
    );
    renderer.look = look;

    let target = g.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("screenshot"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = target.create_view(&Default::default());
    let row = (w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let readback = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (row * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    // One frame at `pose`, not read back (traced lights carry their history over).
    let frame = |renderer: &mut Renderer, pose: &Pose| {
        let cells = draw_list(level, vis, pose, (w, h));
        let mut enc = g.device.create_command_encoder(&Default::default());
        renderer.render(&g.device, &g.queue, &mut enc, &view, (w, h), &pose.camera(), &cells);
        g.queue.submit([enc.finish()]);
        let _ = g.device.poll(wgpu::PollType::wait_indefinitely());
    };
    let traced_frames = accumulate.saturating_sub(1);
    let accumulate = if look.lights == sl_render::LightMode::Inferred && renderer.gi_active() { accumulate } else { 0 };
    let mut map = crate::map::MapState::headless(level, &pose, (w, h));
    if bench > 0 {
        // One untimed frame first: ray-traced lighting warms up and fits its exposure on first use.
        let mut t0 = std::time::Instant::now();
        for k in 0..=bench {
            if k == 1 {
                t0 = std::time::Instant::now();
            }
            // With `--path`, sweep its turn there and back: moving pictures cost more to clean up.
            let pose = path.map_or(pose, |p| {
                let t = ((k as f32 / p.frames.max(1) as f32) * std::f32::consts::PI).sin();
                Pose { yaw: pose.yaw + p.yaw * t, ..pose }
            });
            let cells = draw_list(level, vis, &pose, (w, h));
            let mut enc = g.device.create_command_encoder(&Default::default());
            renderer.render(&g.device, &g.queue, &mut enc, &view, (w, h), &pose.camera(), &cells);
            map.draw(&g.device, &g.queue, &mut enc, &view, (w, h), FORMAT, level, &pose);
            g.queue.submit([enc.finish()]);
            g.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("poll: {e}"))?;
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / bench as f64;
        eprintln!("bench: {ms:.3} ms/frame over {bench} frames ({w}x{h}, visibility + render + GPU wait)");
    }
    if accumulate > 0 {
        // Converge the lightmap at still-image quality (deterministic: a fixed number of updates).
        renderer.set_gi_quality(sl_render::gi_gpu::GiQuality::STILL);
        let t0 = std::time::Instant::now();
        renderer.gi_accumulate(&g.device, &g.queue, accumulate);
        g.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("poll: {e}"))?;
        eprintln!("accumulate: {accumulate} sweeps x {} updates in {:.0} ms, emitter gain {:.2}", renderer.gi_sweep(), t0.elapsed().as_secs_f64() * 1000.0, renderer.gi_exposure().unwrap_or(1.0));
    }
    if look.lights == sl_render::LightMode::Traced {
        // Still picture: this many frames averaged (seeded, so always the same).
        renderer.pt_reset();
        for _ in 0..traced_frames {
            frame(&mut renderer, &pose);
        }
    }
    if let Some((s, bytes)) = renderer.pt_info() {
        eprintln!(
            "traced lights: {} lights ({} fixtures, {} emissive x {:.2}, {} sky, {} invented lamps), {} cells without direct light ({} of them authored bright), {} list entries (longest {}, {} cut), {} ray layers ({} clashes), {} cache texels of {:.2}, set up in {:.0} ms, {:.0} MB",
            s.lights, s.fixtures, s.emissive, s.gain, s.sky, s.lamps, s.dark_cells, s.dark_but_authored, s.entries, s.longest_list, s.cut_lists, s.layers, s.layer_clashes, s.texels, s.texel, s.millis, bytes as f64 / 1e6
        );
    }
    if let Some(gs) = &renderer.light_info().gi {
        eprintln!(
            "ray-traced lighting: {} texels in {} charts ({}x{} atlas, texel {:.3}), {} surface + {} glow + {} liquid + {} fixture emitters ({} hard), gain {:.2}, fit error {:.2} (log), {} full lists, build {:.1} ms",
            gs.texels, gs.charts, gs.atlas.0, gs.atlas.1, gs.texel, gs.surfaces, gs.glows, gs.liquids, gs.fixtures, gs.hard, gs.gain, gs.mean_log_error, gs.full_lists, gs.millis
        );
    }
    if let Some(c) = renderer.gi_calibration() {
        eprintln!(
            "calibration: emitter gain {:.2}, ambient in {} cells, exposure {:.2} (mean light authored {:.3}, inferred {:.3})",
            c.gain, c.ambient_cells, c.exposure, c.authored_mean, c.inferred_mean
        );
    }
    // Debug: SL_MOVE_CELL=cell,dh raises a cell's floor by dh map units after accumulating, a
    // step every frame over 32 interactive frames (a lift moving continuously), then renders 32
    // more, to check that lighting follows moved geometry and what moving costs per frame.
    let moved;
    let level = match std::env::var("SL_MOVE_CELL").ok().and_then(|v| v.split_once(',').and_then(|(c, d)| Some((c.parse::<usize>().ok()?, d.parse::<i32>().ok()?)))) {
        Some((c, dh)) if c < level.cells.len() => {
            let mut lv = level.clone();
            let base = lv.cells[c].floor_h;
            renderer.set_gi_quality(sl_render::gi_gpu::GiQuality::REALTIME);
            let t0 = std::time::Instant::now();
            for f in 0..64 {
                if f < 32 {
                    lv.cells[c].floor_h = base + dh * (f + 1) / 32;
                    renderer.refresh_geometry(&g.device, &lv);
                }
                if f == 32 {
                    eprintln!("moving cell {c}: {:.2} ms/frame (refresh + render + GPU wait)", t0.elapsed().as_secs_f64() * 1000.0 / 32.0);
                }
                let cells = draw_list(&lv, vis, &pose, (w, h));
                let mut enc = g.device.create_command_encoder(&Default::default());
                renderer.render(&g.device, &g.queue, &mut enc, &view, (w, h), &pose.camera(), &cells);
                g.queue.submit([enc.finish()]);
                if f < 32 {
                    let _ = g.device.poll(wgpu::PollType::wait_indefinitely());
                }
            }
            moved = lv;
            &moved
        }
        _ => level,
    };
    let t0 = std::time::Instant::now();
    let cells = draw_list(level, vis, &pose, (w, h));
    let vis_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut shoot = |renderer: &mut Renderer, pose: &Pose, cells: &[sl_render::DrawCell], out: &str| -> Result<(), String> {
        let mut enc = g.device.create_command_encoder(&Default::default());
        renderer.render(&g.device, &g.queue, &mut enc, &view, (w, h), &pose.camera(), cells);
        map.draw(&g.device, &g.queue, &mut enc, &view, (w, h), FORMAT, level, pose);
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &target, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        g.queue.submit([enc.finish()]);
        save(&g.device, &readback, (w, h), row, out)
    };
    shoot(&mut renderer, &pose, &cells, out)?;
    if let Some(p) = path.filter(|_| bench == 0) {
        // Fly on from the pose, one picture per frame, with everything carried from frame to frame.
        let stem = out.strip_suffix(".png").unwrap_or(out);
        let mut at = pose;
        let k = p.frames.max(1) as f64;
        for f in 1..=p.frames {
            let (sy, cy) = (at.yaw as f64).sin_cos();
            let (fwd, right) = (p.forward / k, p.right / k);
            let to = [at.pos[0] + cy * fwd + sy * right, at.pos[1] + sy * fwd - cy * right];
            let (cell, xy) = crate::nav::move_point(level, at.cell, [at.pos[0], at.pos[1]], to, at.pos[2]);
            at.cell = cell;
            at.pos = [xy[0], xy[1], crate::nav::clamp_height(level, cell, at.pos[2])];
            at.yaw += p.yaw / p.frames as f32;
            renderer.look.time += 1.0 / 60.0;
            let cells = draw_list(level, vis, &at, (w, h));
            shoot(&mut renderer, &at, &cells, &format!("{stem}.{f:03}.png"))?;
        }
    }
    let mut distinct: Vec<_> = cells.iter().map(|d| d.cell).collect();
    distinct.sort_unstable();
    distinct.dedup();
    eprintln!(
        "wrote {out} ({w}x{h}, cell {}, {vis:?}: {} draws of {} distinct cells, visibility {vis_ms:.2} ms)\n  {} {}",
        pose.cell,
        cells.len(),
        distinct.len(),
        pose.args(),
        crate::look_args(&renderer.look)
    );
    Ok(())
}

/// Wait for `readback` and write it as a PNG.
fn save(device: &wgpu::Device, readback: &wgpu::Buffer, (w, h): (u32, u32), row: u32, out: &str) -> Result<(), String> {
    let (tx, rx) = std::sync::mpsc::channel();
    readback.map_async(wgpu::MapMode::Read, .., move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("poll: {e}"))?;
    rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("map: {e}"))?;

    let mut pixels = Vec::with_capacity((w * h * 4) as usize);
    {
        let data = readback.get_mapped_range(..).map_err(|e| format!("mapped range: {e}"))?;
        for y in 0..h {
            let start = (y * row) as usize;
            pixels.extend_from_slice(&data[start..start + (w * 4) as usize]);
        }
    }
    readback.unmap();

    let file = std::fs::File::create(out).map_err(|e| format!("{out}: {e}"))?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    let mut writer = enc.write_header().map_err(|e| e.to_string())?;
    writer.write_image_data(&pixels).map_err(|e| e.to_string())?;
    Ok(())
}
