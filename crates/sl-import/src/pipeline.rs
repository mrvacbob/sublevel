//! Scenario-wide texture post-processing after all levels are converted: material
//! classification, enhancement (`--enhance`) and the optional remake texture set (`--remake`).
//!
//! Output layout next to the level JSON files:
//! - `textures/` original exports (always written by the caller);
//! - `textures_enh/<name>.png` enhanced colour, `<name>_n.png` normal map (height in alpha),
//!   `<name>_glow.png` glow mask at the enhanced size; materials point here after `--enhance`;
//! - `textures_remake/` the same names from a replacement plugin, for comparison in the viewer;
//! - `.enhance-cache/` enhanced results keyed by a content hash of the source texels and
//!   settings, so re-imports skip the filtering;
//! - `materials_sheet.png` the review sheet (texture, normal map, predicted kind).

use crate::enhance::{self, Detail, Img, Mode};
use crate::material::{self, Authored, Guess, Stats, Usage};
use crate::remake::{self, Plugin};
use crate::scenery::SpriteImage;
use crate::tex::{decode_png, encode_png_z, Orient, Rendered};
use sl_map::Level;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Bump when the enhancement output changes, to invalidate the cache.
const CACHE_VERSION: &[u8] = b"sl-enhance-v26";
/// Share of a texture that is lit screen from which it is treated as one, whatever its material.
const SCREEN_SHARE: f32 = 0.08;
/// Normal map slope gain at material strength 1.
const NORMAL_GAIN: f32 = 3.0;

#[derive(Debug, Clone, Default)]
pub struct Options {
    pub enhance: bool,
    /// Leave scenery sprites at their source size when enhancing.
    pub plain_sprites: bool,
    /// Extracted replacement-texture plugin directory.
    pub remake: Option<PathBuf>,
    /// Material sheet output (default `<dir>/materials_sheet.png` when enhancing).
    pub sheet: Option<PathBuf>,
    /// Worker threads (0 = all cores).
    pub jobs: usize,
}

struct Job {
    name: String,
    w: usize,
    h: usize,
    rgba: Vec<u8>,
    glow: Option<Vec<u8>>,
    mode: Mode,
    strength: f32,
    /// Coherence gate for the height map (1 for man-made materials, 0 for rock and organics).
    gate: f32,
    /// Synthesised fine grain, see [`enhance::add_grain`].
    grain: f32,
    molten: bool,
    /// Keep the source's texels (screens: text and icons).
    pixels: bool,
}

struct Done {
    w: usize,
    h: usize,
    albedo: Vec<u8>,
    normal: Option<Vec<u8>>,
    glow: Option<Vec<u8>>,
    cached: bool,
}

fn run_job(j: &Job, cache: &Path) -> Result<Done, String> {
    let mode_b = [j.mode as u8, j.pixels as u8, j.molten as u8];
    let sb = [j.strength.to_le_bytes(), j.gate.to_le_bytes(), j.grain.to_le_bytes()].concat();
    let (wb, hb) = ((j.w as u32).to_le_bytes(), (j.h as u32).to_le_bytes());
    let glow_b: &[u8] = j.glow.as_deref().unwrap_or(&[]);
    let hash = enhance::fnv1a(&[CACHE_VERSION, &wb, &hb, &j.rgba, &mode_b, &sb, glow_b]);
    let stem = cache.join(format!("{hash:016x}"));
    let paths = (stem.with_extension("png"), cache.join(format!("{hash:016x}_n.png")), cache.join(format!("{hash:016x}_g.png")));
    let want_n = j.strength > 0.0;
    let want_g = j.glow.is_some();
    if paths.0.exists() && (!want_n || paths.1.exists()) && (!want_g || paths.2.exists()) {
        let read = |p: &Path| std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()));
        let albedo = read(&paths.0)?;
        if let Ok((w, h, _)) = decode_png(&albedo) {
            return Ok(Done {
                w,
                h,
                albedo,
                normal: if want_n { Some(read(&paths.1)?) } else { None },
                glow: if want_g { Some(read(&paths.2)?) } else { None },
                cached: true,
            });
        }
    }
    let src = Img::from_rgba8(j.w, j.h, &j.rgba);
    let (out, structure) = enhance::enhance_layers(&src, j.mode, &Detail { grain: j.grain, glow: j.glow.as_deref(), molten: j.molten, pixels: j.pixels });
    let albedo = encode_png_z(out.w, out.h, &out.to_rgba8());
    let normal = want_n.then(|| {
        let hm = enhance::height_map(&structure, j.gate);
        encode_png_z(out.w, out.h, &enhance::normal_map(&hm, out.w, out.h, NORMAL_GAIN * j.strength))
    });
    let glow = j.glow.as_ref().map(|m| {
        let up = enhance::upscale_mask(j.w, j.h, m, enhance::scale_for(j.w, j.h), j.pixels);
        let px: Vec<u8> = up.iter().flat_map(|&v| [v, v, v, 255]).collect();
        encode_png_z(out.w, out.h, &px)
    });
    let _ = std::fs::create_dir_all(cache);
    let _ = std::fs::write(&paths.0, &albedo);
    if let Some(n) = &normal {
        let _ = std::fs::write(&paths.1, n);
    }
    if let Some(g) = &glow {
        let _ = std::fs::write(&paths.2, g);
    }
    Ok(Done { w: out.w, h: out.h, albedo, normal, glow, cached: false })
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// Run `f` over `items` on `jobs` threads, results in order.
fn parallel<T: Sync, R: Send>(items: &[T], jobs: usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let out: Vec<Mutex<Option<R>>> = items.iter().map(|_| Mutex::new(None)).collect();
    let n = if jobs == 0 { std::thread::available_parallelism().map_or(4, |n| n.get()) } else { jobs }.max(1);
    std::thread::scope(|s| {
        for _ in 0..n.min(items.len().max(1)) {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= items.len() {
                        break;
                    }
                    let r = f(&items[i]);
                    if let Ok(mut slot) = out[i].lock() {
                        *slot = Some(r);
                    }
                }
            });
        }
    });
    out.into_iter().map(|m| m.into_inner().ok().flatten().expect("every item processed")).collect()
}

/// Enhanced PNGs for scenery sprites, in order (see [`enhance::enhance_sprite`]).
pub fn enhance_sprites(sprites: &[Rc<SpriteImage>], jobs: usize) -> Vec<Vec<u8>> {
    let items: Vec<(usize, usize, &[u8])> = sprites.iter().map(|s| (s.w, s.h, s.rgba.as_slice())).collect();
    parallel(&items, jobs, |&(w, h, rgba)| {
        let up = enhance::enhance_sprite(&Img::from_rgba8(w, h, rgba));
        encode_png_z(up.w, up.h, &up.to_rgba8())
    })
}

/// What happened, for the caller to print.
#[derive(Debug, Default)]
pub struct Summary {
    pub lines: Vec<String>,
}

fn mode_of(t: &Rendered) -> Mode {
    if t.key.orient == Orient::Sky {
        Mode::Sky
    } else if t.key.cutout || t.rgba.chunks_exact(4).any(|p| p[3] < 128) {
        Mode::Cutout
    } else {
        Mode::Opaque
    }
}

/// Classify, enhance and/or build the remake set for `textures` (every texture the levels in
/// `levels` reference), patching the levels' materials when enhancing. `authored` is how the
/// source maps use them.
pub fn process(dir: &Path, levels: &mut [Level], textures: &[Rc<Rendered>], authored: &Authored, opts: &Options) -> Result<Summary, String> {
    let mut sum = Summary::default();
    let t0 = std::time::Instant::now();

    // One representative per base key for statistics: one the maps use themselves, not just a
    // borrowed variant, and preferably the upright wall export.
    let mut reps: HashMap<String, Rc<Rendered>> = HashMap::new();
    for t in textures {
        let k = material::base_key(&t.path);
        let rank = |t: &Rendered| (authored.paths.contains(&t.path), t.key.orient == Orient::WallPlain);
        let better = reps.get(&k).is_none_or(|r| rank(t) > rank(r));
        if better {
            reps.insert(k, t.clone());
        }
    }
    let mut keys: Vec<&String> = reps.keys().collect();
    keys.sort();
    let items: Vec<(String, Stats, Usage)> = keys
        .iter()
        .map(|k| {
            let t = &reps[*k];
            let st = material::stats(t.width, t.height, &t.rgba, t.glow.as_ref());
            ((*k).clone(), st, authored.usage.get(*k).cloned().unwrap_or_default())
        })
        .collect();
    let guesses = material::classify(&items);
    if std::env::var_os("SL_MATERIAL_DEBUG").is_some() {
        for (k, st, u) in &items {
            let sc = material::scores(st, u);
            println!(
                "{k:16} {:14} l{:.2} sd{:.2} sat{:.2} gr{:.2} br{:.2} bl{:.2} wm{:.2} ax{:.2} or{:.2} ln{:.2} nz{:.2} sp{:.3} fl{:.2} gw{:.2} | f{} c{} w{} m{} liq{} pl{} an{} | {:?}",
                guesses[k].kind, st.mean_l, st.std_l, st.mean_sat, st.green, st.brown, st.blue, st.warm, st.axis, st.oriented, st.lines, st.noise,
                st.spec, st.flat, st.screen, u.floor, u.ceiling, u.wall, u.middle, u.liquid, u.platform, u.animated,
                sc.map(|v| (v * 100.0).round() / 100.0)
            );
        }
    }
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for g in guesses.values() {
        *counts.entry(g.kind).or_default() += 1;
    }
    let mut cl: Vec<_> = counts.into_iter().collect();
    cl.sort();
    sum.lines.push(format!("materials: {} bitmaps classified: {cl:?}", guesses.len()));
    let guess_of = |t: &Rendered| guesses.get(&material::base_key(&t.path));

    let mut normals_for_sheet: HashMap<String, (usize, usize, Vec<u8>)> = HashMap::new();
    let mut enh_names: HashMap<String, (bool, bool)> = HashMap::new();
    if opts.enhance {
        let jobs: Vec<Job> = textures
            .iter()
            .map(|t| {
                let g = guess_of(t);
                let mode = mode_of(t);
                let liquid = g.is_some_and(|g| g.kind == "liquid");
                Job {
                    name: t.name.clone(),
                    w: t.width,
                    h: t.height,
                    rgba: t.rgba.clone(),
                    glow: match t.glow.as_ref() {
                        _ if mode == Mode::Sky => None,
                        Some(g) if !liquid || g.molten => Some(g.mask.clone()),
                        _ if liquid => crate::glow::liquid(&t.rgba),
                        _ => None,
                    },
                    mode,
                    strength: if mode == Mode::Sky { 0.0 } else { g.map_or(0.5, |g| g.normal_strength) },
                    gate: if g.is_some_and(|g| matches!(g.kind, "stone" | "organic" | "concrete")) { 0.0 } else { 1.0 },
                    grain: match g.map(|g| g.kind) {
                        Some("stone" | "concrete" | "organic") => 1.0,
                        Some("liquid" | "screen" | "glass") => 0.0,
                        _ => 0.7,
                    },
                    molten: liquid || t.glow.as_ref().is_some_and(|g| g.molten),
                    pixels: mode != Mode::Sky && (g.is_some_and(|g| g.kind == "screen") || t.glow.as_ref().is_some_and(|g| g.screen >= SCREEN_SHARE)),
                }
            })
            .collect();
        let cache = dir.join(".enhance-cache");
        let te = std::time::Instant::now();
        let done = parallel(&jobs, opts.jobs, |j| run_job(j, &cache));
        let mut hits = 0;
        for (j, d) in jobs.iter().zip(done) {
            let d = d?;
            hits += d.cached as usize;
            write(&dir.join(format!("textures_enh/{}.png", j.name)), &d.albedo)?;
            if let Some(n) = &d.normal {
                write(&dir.join(format!("textures_enh/{}_n.png", j.name)), n)?;
                if j.mode != Mode::Sky && !normals_for_sheet.contains_key(&material::base_key(&j.name)) {
                    if let Ok(img) = decode_png(n) {
                        normals_for_sheet.insert(material::base_key(&j.name), img);
                    }
                }
            }
            if let Some(g) = &d.glow {
                write(&dir.join(format!("textures_enh/{}_glow.png", j.name)), g)?;
            }
            let _ = (d.w, d.h);
            enh_names.insert(j.name.clone(), (d.normal.is_some(), d.glow.is_some()));
        }
        sum.lines.push(format!(
            "enhanced {} textures in {:.2} s ({hits} from cache) into {}",
            jobs.len(),
            te.elapsed().as_secs_f64(),
            dir.join("textures_enh").display()
        ));
        // Point materials at the enhanced set and record the material estimate.
        for level in levels.iter_mut() {
            for m in &mut level.materials {
                let Some(tex) = m.texture.clone() else { continue };
                let name = tex.rsplit('/').next().unwrap_or(&tex).trim_end_matches(".png").to_string();
                let Some(&(has_n, has_g)) = enh_names.get(&name) else { continue };
                m.texture = Some(format!("textures_enh/{name}.png"));
                m.glow = has_g.then(|| format!("textures_enh/{name}_glow.png"));
                m.normal = has_n.then(|| format!("textures_enh/{name}_n.png"));
                if let Some(g) = guesses.get(&material::base_key(&tex)) {
                    m.kind = Some(g.kind.to_string());
                    m.roughness = Some((g.roughness * 100.0).round() / 100.0);
                    m.metalness = Some((g.metalness * 100.0).round() / 100.0);
                }
            }
        }
        // Material review sheet.
        let sheet_path = opts.sheet.clone().unwrap_or_else(|| dir.join("materials_sheet.png"));
        let entries: Vec<(String, Rc<Rendered>, &Guess)> =
            keys.iter().filter_map(|k| guesses.get(*k).map(|g| ((*k).clone(), reps[*k].clone(), g))).collect();
        let sheet_items: Vec<material::SheetItem> = entries
            .iter()
            .map(|(k, t, g)| material::SheetItem {
                name: k,
                guess: g,
                rgba: &t.rgba,
                w: t.width,
                h: t.height,
                normal: normals_for_sheet.get(k).map(|(w, h, v)| (v.as_slice(), *w, *h)),
            })
            .collect();
        let (w, h, img) = material::material_sheet(&sheet_items, 8);
        write(&sheet_path, &encode_png_z(w, h, &img))?;
        sum.lines.push(format!("wrote material sheet to {}", sheet_path.display()));
    }

    if let Some(pd) = &opts.remake {
        let plugin = Plugin::load(pd)?;
        let tr = std::time::Instant::now();
        // Decode/convert in parallel: plain data in, plain data out.
        struct RJob {
            name: String,
            key: crate::tex::TexKey,
            bitmap: usize,
            w: usize,
            h: usize,
            rgba: Vec<u8>,
            mine_glow: bool,
            kind: &'static str,
        }
        let rjobs: Vec<RJob> = textures
            .iter()
            .map(|t| {
                let g = guess_of(t);
                RJob {
                    name: t.name.clone(),
                    key: t.key,
                    bitmap: t.bitmap,
                    w: t.width,
                    h: t.height,
                    rgba: t.rgba.clone(),
                    mine_glow: t.glow.as_ref().is_some_and(|m| m.molten || g.is_none_or(|g| g.kind != "liquid")),
                    kind: g.map_or("other", |g| g.kind),
                }
            })
            .collect();
        let built = parallel(&rjobs, opts.jobs, |j| remake::build(&plugin, j.key, j.bitmap, (j.w, j.h, &j.rgba)));
        let (mut n, mut errors) = (0usize, Vec::new());
        // Cross-check tallies: relief of their normal maps per predicted kind; glow agreement.
        let mut relief: HashMap<&str, (f32, usize)> = HashMap::new();
        let (mut g_both, mut g_mine, mut g_theirs, mut g_none) = (0, 0, 0, 0);
        let (mut corr_sum, mut corr_n) = (0.0f32, 0usize);
        let (mut sign_x, mut sign_y) = (0.0f32, 0.0f32);
        let mut scr = (0, 0);
        for (j, b) in rjobs.iter().zip(built) {
            let b = match b {
                Ok(Some(b)) => b,
                Ok(None) => continue,
                Err(e) => {
                    errors.push(e);
                    continue;
                }
            };
            n += 1;
            write(&dir.join(format!("textures_remake/{}.png", j.name)), &encode_png_z(b.w, b.h, &b.rgba))?;
            if let Some(nm) = &b.normal {
                write(&dir.join(format!("textures_remake/{}_n.png", j.name)), &encode_png_z(b.w, b.h, nm))?;
                if j.key.orient != Orient::Sky {
                    let r: f32 = nm.chunks_exact(4).map(|p| 1.0 - (p[2] as f32 / 255.0 * 2.0 - 1.0).clamp(-1.0, 1.0)).sum::<f32>()
                        / (b.w * b.h).max(1) as f32;
                    let e = relief.entry(j.kind).or_default();
                    e.0 += r;
                    e.1 += 1;
                    // Correlate their tilt magnitude with ours (our enhanced normal map, when
                    // written), on a 64x64 grid.
                    if let Ok(ours) = std::fs::read(dir.join(format!("textures_enh/{}_n.png", j.name))) {
                        if let Ok((ow, oh, ov)) = decode_png(&ours) {
                            let tilt = |v: &[u8], w: usize, h: usize, gx: usize, gy: usize| -> f32 {
                                let (x0, y0) = (gx * w / 64, gy * h / 64);
                                let (x1, y1) = (((gx + 1) * w / 64).max(x0 + 1), ((gy + 1) * h / 64).max(y0 + 1));
                                let mut s = 0.0;
                                for y in y0..y1 {
                                    for x in x0..x1 {
                                        let p = &v[(y * w + x) * 4..];
                                        let (a, bb) = (p[0] as f32 / 127.5 - 1.0, p[1] as f32 / 127.5 - 1.0);
                                        s += (a * a + bb * bb).sqrt();
                                    }
                                }
                                s / ((x1 - x0) * (y1 - y0)) as f32
                            };
                            // Signed agreement of the x and y components (checks the green
                            // convention): per-texel products on a 128 grid.
                            for (k, acc) in [(0usize, &mut sign_x), (1usize, &mut sign_y)] {
                                let mut sp = 0.0f32;
                                for i in 0..128 * 128 {
                                    let (gx, gy) = (i % 128, i / 128);
                                    let a = ov[((gy * oh / 128) * ow + gx * ow / 128) * 4 + k] as f32 / 127.5 - 1.0;
                                    let c = nm[((gy * b.h / 128) * b.w + gx * b.w / 128) * 4 + k] as f32 / 127.5 - 1.0;
                                    sp += a * c;
                                }
                                *acc += sp;
                            }
                            let a: Vec<f32> = (0..64 * 64).map(|i| tilt(&ov, ow, oh, i % 64, i / 64)).collect();
                            let c: Vec<f32> = (0..64 * 64).map(|i| tilt(nm, b.w, b.h, i % 64, i / 64)).collect();
                            let (ma, mc) = (a.iter().sum::<f32>() / 4096.0, c.iter().sum::<f32>() / 4096.0);
                            let (mut sab, mut saa, mut scc) = (0.0, 0.0, 0.0);
                            for i in 0..4096 {
                                sab += (a[i] - ma) * (c[i] - mc);
                                saa += (a[i] - ma) * (a[i] - ma);
                                scc += (c[i] - mc) * (c[i] - mc);
                            }
                            if saa > 1e-6 && scc > 1e-6 {
                                corr_sum += sab / (saa * scc).sqrt();
                                corr_n += 1;
                            }
                        }
                    }
                }
            }
            let theirs = b.glow.as_ref().is_some_and(|g| g.iter().filter(|&&v| v > 64).count() > (b.w * b.h) / 2000);
            if let Some(g) = &b.glow {
                let px: Vec<u8> = g.iter().flat_map(|&v| [v, v, v, 255]).collect();
                write(&dir.join(format!("textures_remake/{}_glow.png", j.name)), &encode_png_z(b.w, b.h, &px))?;
            }
            match (j.mine_glow, theirs) {
                (true, true) => g_both += 1,
                (true, false) => g_mine += 1,
                (false, true) => g_theirs += 1,
                _ => g_none += 1,
            }
            if j.kind == "screen" {
                scr.0 += 1;
                scr.1 += theirs as usize;
            }
        }
        sum.lines.push(format!(
            "remake: {n} of {} textures replaced from {} in {:.2} s ({} errors)",
            textures.len(),
            pd.display(),
            tr.elapsed().as_secs_f64(),
            errors.len()
        ));
        for e in errors.iter().take(5) {
            sum.lines.push(format!("  remake error: {e}"));
        }
        let mut rel: Vec<_> = relief.into_iter().map(|(k, (s, c))| format!("{k}={:.3} (n={c})", s / c as f32)).collect();
        rel.sort();
        sum.lines.push(format!("  cross-check, mean relief (1 - nz) of the remake normal maps by our kind: {}", rel.join(", ")));
        if corr_n > 0 {
            sum.lines.push(format!(
                "  cross-check, tilt-magnitude correlation ours vs remake normal maps: mean {:.2} over {corr_n} textures",
                corr_sum / corr_n as f32
            ));
            sum.lines.push(format!(
                "  cross-check, summed signed products ours x remake: x {sign_x:.0}, y {sign_y:.0} (positive = same convention)"
            ));
        }
        sum.lines.push(format!(
            "  cross-check, glow: both {g_both}, only ours {g_mine}, only remake {g_theirs}, neither {g_none}; textures we call screen with a remake glow map: {}/{}",
            scr.1, scr.0
        ));
    }
    sum.lines.push(format!("texture post-processing took {:.2} s", t0.elapsed().as_secs_f64()));
    Ok(sum)
}
