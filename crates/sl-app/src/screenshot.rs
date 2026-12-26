//! Offscreen single-frame render to PNG (native only; blocks on readback).

use std::path::Path;
use std::time::Instant;

use sl_map::Level;
use sl_render::{DrawCell, LevelTextures, LightMode, Look, Renderer};

use crate::{Pose, VisMode, capture, draw_list, gpu, map, nav};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// `--path`: distances in map units and a turn (radians), spread evenly over `frames`.
#[derive(Debug, Clone, Copy)]
pub struct PathMove {
    pub forward: f64,
    pub right: f64,
    pub yaw: f32,
    pub frames: u32,
}

/// The flags that only apply to `--screenshot`.
pub struct Options {
    pub bench: u32,
    pub accumulate: u32,
    pub path: Option<PathMove>,
    pub map: map::Options,
}

/// The offscreen picture being rendered to.
struct Offscreen {
    g: gpu::Gpu,
    target: wgpu::Texture,
    view: wgpu::TextureView,
    size: (u32, u32),
}

impl Offscreen {
    /// One frame at `pose`, not read back (traced lights carry their history over).
    fn frame(&self, renderer: &mut Renderer, level: &Level, vis: VisMode, pose: &Pose) {
        let cells = draw_list(level, vis, pose, self.size);
        gpu::draw_frame(&self.g, renderer, &self.view, self.size, pose, &cells);
    }

    /// Render `cells` from `pose` with the map over it, and submit.
    fn frame_with_map(&self, renderer: &mut Renderer, map: &mut map::MapState, level: &Level, pose: &Pose, cells: &[DrawCell]) {
        let (g, view, size) = (&self.g, &self.view, self.size);
        let mut enc = g.device.create_command_encoder(&Default::default());
        renderer.render(&g.device, &g.queue, &mut enc, view, size, &pose.camera(), cells);
        map.draw(&g.device, &g.queue, &mut enc, view, size, FORMAT, level, pose);
        g.queue.submit([enc.finish()]);
    }

    /// `frame_with_map`, written to the PNG file `out`.
    fn shoot(&self, renderer: &mut Renderer, map: &mut map::MapState, level: &Level, pose: &Pose, cells: &[DrawCell], out: &str) -> Result<(), String> {
        self.frame_with_map(renderer, map, level, pose, cells);
        let pixels = gpu::read_texture(&self.g, &self.target, self.size, 4)?;
        capture::write_png(Path::new(out), self.size, png::ColorType::Rgba, png::BitDepth::Eight, &pixels, true)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run(
    level: &Level,
    textures: &LevelTextures,
    look: Look,
    pose: Pose,
    vis: VisMode,
    size @ (w, h): (u32, u32),
    out: &str,
    opts: Options,
) -> Result<(), String> {
    let Options { bench, accumulate, path, map } = opts;
    let g = gpu::headless()?;
    let t_load = Instant::now();
    let mut renderer = Renderer::new(&g.device, &g.queue, level, textures, FORMAT);
    report_setup(&renderer, t_load.elapsed().as_secs_f64() * 1000.0);
    renderer.look = look;

    let target = gpu::target(&g.device, "screenshot", size, FORMAT, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC);
    let view = target.create_view(&Default::default());
    let off = Offscreen { g, target, view, size };

    let traced_frames = accumulate.saturating_sub(1);
    let accumulate = if look.lights == LightMode::Inferred && renderer.gi_active() { accumulate } else { 0 };
    let mut map = map::MapState::headless(map, level, &pose, size);
    if bench > 0 {
        // One untimed frame first: ray-traced lighting warms up and fits its exposure on first use.
        let mut t0 = Instant::now();
        for k in 0..=bench {
            if k == 1 {
                t0 = Instant::now();
            }
            // With `--path`, sweep its turn there and back: moving pictures cost more to clean up.
            let pose = path.map_or(pose, |p| {
                let t = ((k as f32 / p.frames.max(1) as f32) * std::f32::consts::PI).sin();
                Pose { yaw: pose.yaw + p.yaw * t, ..pose }
            });
            let cells = draw_list(level, vis, &pose, size);
            off.frame_with_map(&mut renderer, &mut map, level, &pose, &cells);
            gpu::wait(&off.g.device)?;
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / bench as f64;
        eprintln!("bench: {ms:.3} ms/frame over {bench} frames ({w}x{h}, visibility + render + GPU wait)");
    }
    if accumulate > 0 {
        // Converge the lightmap at still-image quality (deterministic: a fixed number of updates).
        renderer.set_gi_quality(sl_render::gi_gpu::GiQuality::STILL);
        let t0 = Instant::now();
        renderer.gi_accumulate(&off.g.device, &off.g.queue, accumulate);
        gpu::wait(&off.g.device)?;
        eprintln!("accumulate: {accumulate} sweeps x {} updates in {:.0} ms, emitter gain {:.2}", renderer.gi_sweep(), t0.elapsed().as_secs_f64() * 1000.0, renderer.gi_exposure().unwrap_or(1.0));
    }
    if look.lights == LightMode::Traced {
        // Still picture: this many frames averaged (seeded, so always the same).
        renderer.pt_reset();
        for _ in 0..traced_frames {
            off.frame(&mut renderer, level, vis, &pose);
            let _ = gpu::wait(&off.g.device);
        }
    }
    report_lighting(&renderer);
    let moved = move_cell(&off, &mut renderer, level, vis, &pose);
    let level = moved.as_ref().unwrap_or(level);
    let t0 = Instant::now();
    let cells = draw_list(level, vis, &pose, size);
    let vis_ms = t0.elapsed().as_secs_f64() * 1000.0;
    off.shoot(&mut renderer, &mut map, level, &pose, &cells, out)?;
    if let Some(p) = path.filter(|_| bench == 0) {
        // Fly on from the pose, one picture per frame, with everything carried from frame to frame.
        let stem = out.strip_suffix(".png").unwrap_or(out);
        let mut at = pose;
        let k = p.frames.max(1) as f64;
        for f in 1..=p.frames {
            let (sy, cy) = (at.yaw as f64).sin_cos();
            let (fwd, right) = (p.forward / k, p.right / k);
            let to = [at.pos[0] + cy * fwd + sy * right, at.pos[1] + sy * fwd - cy * right, at.pos[2]];
            (at.cell, at.pos) = nav::fly(level, at.cell, at.pos, to);
            at.yaw += p.yaw / p.frames as f32;
            renderer.look.time += 1.0 / 60.0;
            let cells = draw_list(level, vis, &at, size);
            off.shoot(&mut renderer, &mut map, level, &at, &cells, &format!("{stem}.{f:03}.png"))?;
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

fn report_setup(renderer: &Renderer, setup_ms: f64) {
    let li = renderer.light_info();
    eprintln!(
        "renderer setup {:.1} ms; inferred lights: {} emitters ({} fixtures, {} liquid, {} fills), {} sky cells, sun {}, solve error {:.2}, derive {:.1} ms; ray query {} ({} triangles, AS build {:.1} ms)",
        setup_ms,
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
}

/// What the lighting of the current mode was built from.
fn report_lighting(renderer: &Renderer) {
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
}

/// Debug: SL_MOVE_CELL=cell,dh raises a cell's floor by dh map units after accumulating, a step
/// every frame over 32 interactive frames (a lift moving continuously), then renders 32 more, to
/// check that lighting follows moved geometry and what moving costs per frame. Returns the level
/// as moved.
fn move_cell(off: &Offscreen, renderer: &mut Renderer, level: &Level, vis: VisMode, pose: &Pose) -> Option<Level> {
    let var = std::env::var("SL_MOVE_CELL").ok()?;
    let (c, dh) = var.split_once(',')?;
    let (c, dh) = (c.parse::<usize>().ok()?, dh.parse::<i32>().ok()?);
    let base = level.cells.get(c)?.floor_h;
    let mut lv = level.clone();
    renderer.set_gi_quality(sl_render::gi_gpu::GiQuality::REALTIME);
    let t0 = Instant::now();
    for f in 0..64 {
        if f < 32 {
            lv.cells[c].floor_h = base + dh * (f + 1) / 32;
            renderer.refresh_geometry(&off.g.device, &lv);
        }
        if f == 32 {
            eprintln!("moving cell {c}: {:.2} ms/frame (refresh + render + GPU wait)", t0.elapsed().as_secs_f64() * 1000.0 / 32.0);
        }
        off.frame(renderer, &lv, vis, pose);
        if f < 32 {
            let _ = gpu::wait(&off.g.device);
        }
    }
    Some(lv)
}
