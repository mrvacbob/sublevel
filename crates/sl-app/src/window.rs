//! Interactive window. F toggles walk/fly. Space jumps in walk mode; in liquid, holding it swims
//! up (and out, when pushing against a bank), C/Q dives, and swimming forward while looking
//! steeply up or down goes that way; without any of these the player slowly sinks.
//!
//! Click to capture the mouse. WASD move, Space/E up and C/Q down in fly mode, Shift faster, Esc releases the
//! mouse (or quits if already released). Tab cycles portal / BFS / all-cells visibility (only
//! portal is correct where cells overlap; the others are for debugging), [ and ] change the BFS
//! depth, P prints `--screenshot` arguments for the current view (including the look flags).
//! Look keys: B bands 3..8 / off, N bloom off / smooth / bands, G distance desaturation,
//! T textures, H bright bands (stepped light above the normal range, into HDR headroom),
//! K shadow style (quiet, cool shadow bands), L glow masks, Z materials (normal maps and
//! highlights), V props (billboard sprites), O transparent pass (liquids, blended glass, underwater tint), X texture set (original / enhanced / remake, for imported levels; reloads).
//! Light keys: J authored / inferred / traced, U shadow rays, Y ambient occlusion, / camera fill
//! (inferred, traced), . ego light and comma sky light (traced).
//! Map keys: M map off / overlay / full screen; while it is open, I heading-up or north-up,
//! - and = zoom, 0 reveal everything (see `map.rs`).
//! F12 writes a capture set (final frame plus albedo, emissive, normal, depth and cell-id
//! images and meta.json) to `captures/shot_<unix time>/`.
//!
//! Output is HDR (Rgba16Float, extended linear sRGB, EDR on macOS) when the surface offers it,
//! unless `--sdr`; the tonemap's shoulder follows the display's live EDR headroom.

use std::collections::HashSet;
use std::sync::Arc;

// TODO(wasm): std Instant panics on wasm32; swap for web-time when the web target lands.
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalSize};
use winit::event::{DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop, OwnedDisplayHandle};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

use sl_map::{Level, UNITS};
use sl_render::{LevelTextures, Look, Renderer};

use crate::{Pose, VisMode, draw_list, gpu, look_args, nav, next_bands};

const SPEED: f64 = 4.0 * UNITS as f64; // map units per second
const FAST: f64 = 3.0;
const MOUSE_SENS: f32 = 0.0025;

struct Gfx {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    gpu: gpu::Gpu,
    config: wgpu::SurfaceConfiguration,
    renderer: Renderer,
}

pub struct Options {
    pub look: Look,
    /// Force SDR output even when HDR is available.
    pub sdr: bool,
    /// Close after this many frames (0 = run until closed).
    pub frames: u64,
    pub texset: crate::TexSet,
    pub level_path: String,
}

struct App {
    level: Level,
    walker: sl_sim::Walker,
    walking: bool,
    accumulator: f64,
    jump: bool,
    textures: LevelTextures,
    opts: Options,
    start: Instant,
    frame_count: u64,
    headroom_timer: f64,
    pose: Pose,
    vis: VisMode,
    map: crate::map::MapState,
    last_bfs: u32,
    initial_size: (u32, u32),
    display: OwnedDisplayHandle,
    gfx: Option<Gfx>,
    keys: HashSet<KeyCode>,
    grabbed: bool,
    exit_requested: bool,
    last: Instant,
    frame_ms: f64,
    title_timer: f64,
}

pub fn run(level: Level, textures: LevelTextures, opts: Options, pose: Pose, vis: VisMode, size: (u32, u32)) -> Result<(), String> {
    let event_loop = EventLoop::new().map_err(|e| e.to_string())?;
    let last_bfs = match vis {
        VisMode::Bfs(d) => d,
        _ => 8,
    };
    let map = crate::map::MapState::new(&level);
    let mut app = App {
        map,
        walker: sl_sim::Walker::new(&level, pose.cell, pose.pos),
        walking: true,
        accumulator: 0.0,
        jump: false,
        level,
        textures,
        opts,
        start: Instant::now(),
        frame_count: 0,
        headroom_timer: 0.0,
        pose,
        vis,
        last_bfs,
        initial_size: size,
        display: event_loop.owned_display_handle(),
        gfx: None,
        keys: HashSet::new(),
        grabbed: false,
        exit_requested: false,
        last: Instant::now(),
        frame_ms: 0.0,
        title_timer: 0.0,
    };
    event_loop.run_app(&mut app).map_err(|e| e.to_string())
}

impl App {
    fn init_gfx(&mut self, el: &ActiveEventLoop) -> Result<Gfx, String> {
        let attrs = Window::default_attributes()
            .with_title("Sublevel")
            .with_inner_size(LogicalSize::new(self.initial_size.0, self.initial_size.1));
        let window = Arc::new(el.create_window(attrs).map_err(|e| e.to_string())?);
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle_from_env(Box::new(
            self.display.clone(),
        )));
        let surface = instance.create_surface(window.clone()).map_err(|e| e.to_string())?;
        // Native: block once at startup. A web build would spawn this future instead.
        let gpu = pollster::block_on(gpu::init(instance, Some(&surface)))?;
        let PhysicalSize { width, height } = window.inner_size();
        let mut config = surface
            .get_default_config(&gpu.adapter, width.max(1), height.max(1))
            .ok_or("surface not supported by adapter")?;
        let caps = surface.get_capabilities(&gpu.adapter);
        if let Some(&f) = caps.formats.iter().find(|f| f.has_srgb_suffix()) {
            config.format = f;
        }
        let hdr = caps.format_capabilities.iter().any(|c| {
            c.format == wgpu::TextureFormat::Rgba16Float && c.color_spaces.contains(wgpu::SurfaceColorSpaces::EXTENDED_SRGB_LINEAR)
        });
        if hdr && !self.opts.sdr {
            config.format = wgpu::TextureFormat::Rgba16Float;
            config.color_space = wgpu::SurfaceColorSpace::ExtendedSrgbLinear;
        }
        config.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&gpu.device, &config);
        let info = surface.display_hdr_info(&gpu.adapter);
        eprintln!(
            "output: {:?} {:?} (extended-range available: {hdr}); display headroom {:?}, tone-map headroom {:?}",
            config.format,
            config.color_space,
            info.headroom,
            info.tone_map_headroom()
        );
        let mut renderer = Renderer::new(&gpu.device, &gpu.queue, &self.level, &self.textures, config.format);
        renderer.look = self.opts.look;
        renderer.look.hdr_headroom = info.tone_map_headroom().unwrap_or(1.0);
        Ok(Gfx { window, surface, gpu, config, renderer })
    }

    fn set_grab(&mut self, grab: bool) {
        let Some(g) = &self.gfx else { return };
        if grab {
            let ok = g
                .window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| g.window.set_cursor_grab(CursorGrabMode::Confined))
                .is_ok();
            g.window.set_cursor_visible(!ok);
            self.grabbed = ok;
        } else {
            let _ = g.window.set_cursor_grab(CursorGrabMode::None);
            g.window.set_cursor_visible(true);
            self.grabbed = false;
        }
    }

    fn update(&mut self, dt: f64) {
        let k = |c| self.keys.contains(&c);
        let axis = |pos, neg| (k(pos) as i32 - k(neg) as i32) as f64;
        let fwd = axis(KeyCode::KeyW, KeyCode::KeyS);
        let strafe = axis(KeyCode::KeyD, KeyCode::KeyA);
        let up = (k(KeyCode::Space) || k(KeyCode::KeyE)) as i32 as f64 - (k(KeyCode::KeyC) || k(KeyCode::KeyQ)) as i32 as f64;
        let fast = if k(KeyCode::ShiftLeft) || k(KeyCode::ShiftRight) { FAST } else { 1.0 };
        let step = SPEED * fast * dt;

        // Map-space basis: yaw 0 faces +X, increasing toward +Y.
        let (sy, cy) = (self.pose.yaw as f64).sin_cos();
        if self.walking {
            let direction = glam::DVec2::new(cy * fwd + sy * strafe, sy * fwd - cy * strafe);
            // Cap catch-up after a hitch so the sim never spirals.
            self.accumulator = (self.accumulator + dt).min(0.25);
            let mut dirty = false;
            while self.accumulator >= sl_sim::DT {
                // A tap latches until a tick sees it; holding Space does not repeat (the sim
                // wants a fresh press). E uses a wall panel; walking up to one also works.
                let input = sl_sim::Input {
                    direction,
                    jump: std::mem::take(&mut self.jump) || k(KeyCode::Space),
                    down: k(KeyCode::KeyC) || k(KeyCode::KeyQ),
                    run: fast > 1.0,
                    use_key: k(KeyCode::KeyE),
                    yaw: Some(self.pose.yaw as f64),
                    pitch: self.pose.pitch as f64,
                };
                dirty |= self.walker.tick_input(&mut self.level, &input);
                self.accumulator -= sl_sim::DT;
            }
            self.pose.cell = self.walker.cell;
            self.pose.pos = self.walker.eye();
            if dirty && let Some(g) = &mut self.gfx {
                g.renderer.refresh_geometry(&g.gpu.device, &self.level);
            }
            return;
        }
        let (sp, cp) = (self.pose.pitch as f64).sin_cos();
        let f = [cy * cp, sy * cp, sp];
        let r = [sy, -cy, 0.0];
        let d: [f64; 3] = std::array::from_fn(|i| (f[i] * fwd + r[i] * strafe) * step + if i == 2 { up * step } else { 0.0 });
        if d == [0.0; 3] {
            return;
        }
        let p = self.pose.pos;
        let h = p[2] + d[2];
        let (cell, xy) = nav::move_point(&self.level, self.pose.cell, [p[0], p[1]], [p[0] + d[0], p[1] + d[1]], h);
        self.pose.cell = cell;
        self.pose.pos = [xy[0], xy[1], nav::clamp_height(&self.level, cell, h)];
    }

    fn redraw(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last).as_secs_f64().min(0.1);
        self.last = now;
        self.frame_ms = self.frame_ms * 0.9 + dt * 1000.0 * 0.1;
        self.update(dt);

        let Some(g) = &mut self.gfx else { return };
        let cells = draw_list(&self.level, self.vis, &self.pose, (g.config.width, g.config.height));
        g.renderer.look.time = self.opts.look.time + self.start.elapsed().as_secs_f32();
        // EDR headroom changes with display brightness; follow it.
        self.headroom_timer += dt;
        if g.renderer.hdr_output() && self.headroom_timer > 1.0 {
            self.headroom_timer = 0.0;
            if let Some(h) = g.surface.display_hdr_info(&g.gpu.adapter).tone_map_headroom() {
                g.renderer.look.hdr_headroom = h;
            }
        }

        self.title_timer += dt;
        if self.title_timer > 0.25 {
            self.title_timer = 0.0;
            let vis = match self.vis {
                VisMode::Portal => "portal".to_string(),
                VisMode::All => "all".to_string(),
                VisMode::Bfs(d) => format!("bfs {d}"),
            };
            let l = &g.renderer.look;
            g.window.set_title(&format!(
                "Sublevel - {} - {} - cell {} - {:.2} ms - {} ({} draws) - pos {:.0},{:.0},{:.0} - bands {} bloom {} desat {} tex {} ({}) shadow {} glow {} mat {} trans {}{}",
                self.level.name,
                if self.walking { "walk" } else { "fly" },
                self.pose.cell,
                self.frame_ms,
                vis,
                cells.len(),
                self.pose.pos[0],
                self.pose.pos[1],
                self.pose.pos[2],
                l.bands_now(),
                l.bloom.name(),
                l.recede_now(),
                l.textures,
                self.opts.texset.name(),
                l.shadow_style,
                l.glow,
                l.materials,
                l.transparent,
                if g.renderer.hdr_output() { format!(" - HDR x{:.1}", l.hdr_headroom) } else { String::new() }
            ));
        }

        let frame = match g.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                g.surface.configure(&g.gpu.device, &g.config);
                return;
            }
            _ => return,
        };
        let view = frame.texture.create_view(&Default::default());
        let mut enc = g.gpu.device.create_command_encoder(&Default::default());
        g.renderer.render(
            &g.gpu.device,
            &g.gpu.queue,
            &mut enc,
            &view,
            (g.config.width, g.config.height),
            &self.pose.camera(),
            &cells,
        );
        self.map.observe(self.walking, self.vis, &self.pose, &cells);
        let format = g.renderer.output_format();
        self.map.draw(&g.gpu.device, &g.gpu.queue, &mut enc, &view, (g.config.width, g.config.height), format, &self.level, &self.pose);
        g.gpu.queue.submit([enc.finish()]);
        g.window.pre_present_notify();
        g.gpu.queue.present(frame);
        self.frame_count += 1;
        if self.opts.frames > 0 && self.frame_count >= self.opts.frames {
            self.exit_requested = true;
        }
    }

    fn key(&mut self, el: &ActiveEventLoop, ev: KeyEvent) {
        let PhysicalKey::Code(code) = ev.physical_key else { return };
        match ev.state {
            ElementState::Pressed => {
                self.keys.insert(code);
                if ev.repeat {
                    return;
                }
                match code {
                    KeyCode::Escape => {
                        if self.grabbed {
                            self.set_grab(false);
                        } else {
                            el.exit();
                        }
                    }
                    KeyCode::Space if self.walking => self.jump = true,
                    // R: platforms obey their flags (strict) or also open on approach (explore).
                    KeyCode::KeyR => {
                        self.walker.rules = match self.walker.rules {
                            sl_sim::Rules::Explore => sl_sim::Rules::Strict,
                            sl_sim::Rules::Strict => sl_sim::Rules::Explore,
                        };
                    }
                    KeyCode::KeyF => {
                        self.walking = !self.walking;
                        self.jump = false;
                        if self.walking {
                            self.walker.place(&self.level, self.pose.cell, self.pose.pos);
                        }
                    }
                    KeyCode::Tab => {
                        self.vis = match self.vis {
                            VisMode::Portal => VisMode::Bfs(self.last_bfs),
                            VisMode::Bfs(_) => VisMode::All,
                            VisMode::All => VisMode::Portal,
                        }
                    }
                    KeyCode::BracketLeft | KeyCode::BracketRight => {
                        let d = if code == KeyCode::BracketLeft {
                            self.last_bfs.saturating_sub(1)
                        } else {
                            self.last_bfs + 1
                        };
                        self.last_bfs = d;
                        self.vis = VisMode::Bfs(d);
                    }
                    KeyCode::KeyX => {
                        self.opts.texset = self.opts.texset.next();
                        self.textures = crate::load_textures(&self.level, &self.opts.level_path, self.opts.texset);
                        if let Some(g) = &mut self.gfx {
                            let look = g.renderer.look;
                            g.renderer = Renderer::new(&g.gpu.device, &g.gpu.queue, &self.level, &self.textures, g.config.format);
                            g.renderer.look = look;
                        }
                    }
                    KeyCode::F12 => {
                        if let Some(g) = &mut self.gfx {
                            let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
                            let dir = std::path::PathBuf::from(format!("captures/shot_{secs}"));
                            let size = (g.config.width, g.config.height);
                            match crate::capture::write_set(
                                &g.gpu.device,
                                &g.gpu.queue,
                                &mut g.renderer,
                                &self.level,
                                &self.opts.level_path,
                                self.pose,
                                self.vis,
                                size,
                                &dir,
                            ) {
                                Ok(()) => eprintln!("wrote capture set {}", dir.display()),
                                Err(e) => eprintln!("capture failed: {e}"),
                            }
                        }
                    }
                    KeyCode::KeyP => {
                        let look = self.gfx.as_ref().map_or(self.opts.look, |g| g.renderer.look);
                        println!("{} {}", self.pose.args(), look_args(&look));
                    }
                    KeyCode::KeyB
                    | KeyCode::KeyN
                    | KeyCode::KeyG
                    | KeyCode::KeyT
                    | KeyCode::KeyH
                    | KeyCode::KeyK
                    | KeyCode::KeyZ
                    | KeyCode::KeyO
                    | KeyCode::KeyJ
                    | KeyCode::KeyU
                    | KeyCode::KeyY
                    | KeyCode::Slash
                    | KeyCode::Period
                    | KeyCode::Comma
                    | KeyCode::KeyV
                    | KeyCode::KeyL => {
                        if let Some(g) = &mut self.gfx {
                            let l = &mut g.renderer.look;
                            match code {
                                KeyCode::KeyB => *l.bands_mut() = next_bands(l.bands_now()),
                                KeyCode::KeyN => l.bloom = l.bloom.next(),
                                KeyCode::KeyG => *l.recede_mut() = !l.recede_now(),
                                KeyCode::KeyH => l.bright_bands = !l.bright_bands,
                                KeyCode::KeyK => l.shadow_style = !l.shadow_style,
                                KeyCode::KeyL => l.glow = !l.glow,
                                KeyCode::KeyZ => l.materials = !l.materials,
                                KeyCode::KeyO => l.transparent = !l.transparent,
                                KeyCode::KeyJ => l.lights = l.lights.next(),
                                KeyCode::KeyU => l.shadows = !l.shadows,
                                KeyCode::KeyY => l.ao = !l.ao,
                                KeyCode::Slash => l.fill = !l.fill,
                                KeyCode::Period => l.ego = !l.ego,
                                KeyCode::Comma => l.sky_light = !l.sky_light,
                                KeyCode::KeyV => l.props = !l.props,
                                _ => l.textures = !l.textures,
                            }
                            self.opts.look = Look { time: self.opts.look.time, ..*l };
                        }
                    }
                    KeyCode::KeyM | KeyCode::KeyI | KeyCode::Minus | KeyCode::Equal | KeyCode::Digit0 => self.map.key(code),
                    _ => {}
                }
            }
            ElementState::Released => {
                self.keys.remove(&code);
            }
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.gfx.is_some() {
            return;
        }
        match self.init_gfx(el) {
            Ok(g) => self.gfx = Some(g),
            Err(e) => {
                eprintln!("graphics init failed: {e}");
                el.exit();
            }
        }
        self.last = Instant::now();
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(size) => {
                if let Some(g) = &mut self.gfx {
                    g.config.width = size.width.max(1);
                    g.config.height = size.height.max(1);
                    g.surface.configure(&g.gpu.device, &g.config);
                }
            }
            WindowEvent::KeyboardInput { event, .. } => self.key(el, event),
            WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Left, .. } => {
                if !self.grabbed {
                    self.set_grab(true);
                }
            }
            WindowEvent::Focused(false) => {
                self.keys.clear();
                self.set_grab(false);
            }
            WindowEvent::RedrawRequested => self.redraw(),
            _ => {}
        }
    }

    fn device_event(&mut self, _el: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event
            && self.grabbed {
                self.pose.yaw -= dx as f32 * MOUSE_SENS;
                self.pose.pitch = (self.pose.pitch - dy as f32 * MOUSE_SENS).clamp(-1.55, 1.55);
            }
    }

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        if self.exit_requested {
            el.exit();
            return;
        }
        if let Some(g) = &self.gfx {
            g.window.request_redraw();
        }
    }
}
