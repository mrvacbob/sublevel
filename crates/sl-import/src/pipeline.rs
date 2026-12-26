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
use crate::material::{self, base_key, Authored, Guess, Stats, Usage};
use crate::pixels::gray_rgba;
use crate::remake::{self, Built, Plugin};
use crate::scenery::SpriteImage;
use crate::tex::{decode_png, encode_png_z, Orient, Rendered};
use sl_map::Level;
use std::borrow::Cow;
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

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

/// One texture to enhance, and how.
struct Job<'a> {
    tex: &'a Rendered,
    glow: Option<Cow<'a, [u8]>>,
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

/// Finished PNGs for one [`Job`].
struct Done {
    albedo: Vec<u8>,
    normal: Option<Vec<u8>>,
    glow: Option<Vec<u8>>,
    cached: bool,
}

fn run_job(j: &Job, cache: &Path) -> Result<Done, String> {
    let (w, h, rgba) = (j.tex.width, j.tex.height, &j.tex.rgba);
    let mode_b = [j.mode as u8, j.pixels as u8, j.molten as u8];
    let sb = [j.strength.to_le_bytes(), j.gate.to_le_bytes(), j.grain.to_le_bytes()].concat();
    let (wb, hb) = ((w as u32).to_le_bytes(), (h as u32).to_le_bytes());
    let glow_b: &[u8] = j.glow.as_deref().unwrap_or(&[]);
    let hash = enhance::fnv1a(&[CACHE_VERSION, &wb, &hb, rgba, &mode_b, &sb, glow_b]);
    let [albedo_path, normal_path, glow_path] = ["", "_n", "_g"].map(|s| cache.join(format!("{hash:016x}{s}.png")));
    let want_n = j.strength > 0.0;
    let want_g = j.glow.is_some();
    if albedo_path.exists() && (!want_n || normal_path.exists()) && (!want_g || glow_path.exists()) {
        let read = |p: &Path| std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()));
        let albedo = read(&albedo_path)?;
        if decode_png(&albedo).is_ok() {
            return Ok(Done {
                albedo,
                normal: if want_n { Some(read(&normal_path)?) } else { None },
                glow: if want_g { Some(read(&glow_path)?) } else { None },
                cached: true,
            });
        }
    }
    let src = Img::from_rgba8(w, h, rgba);
    let (out, structure) = enhance::enhance_layers(&src, j.mode, &Detail { grain: j.grain, glow: j.glow.as_deref(), molten: j.molten, pixels: j.pixels });
    let albedo = encode_png_z(out.w, out.h, &out.to_rgba8());
    let normal = want_n.then(|| {
        let hm = enhance::height_map(&structure, j.gate);
        encode_png_z(out.w, out.h, &enhance::normal_map(&hm, out.w, out.h, NORMAL_GAIN * j.strength))
    });
    let glow = j.glow.as_ref().map(|m| {
        encode_png_z(out.w, out.h, &gray_rgba(&enhance::upscale_mask(w, h, m, enhance::scale_for(w, h), j.pixels)))
    });
    let _ = std::fs::create_dir_all(cache);
    let _ = std::fs::write(&albedo_path, &albedo);
    if let Some(n) = &normal {
        let _ = std::fs::write(&normal_path, n);
    }
    if let Some(g) = &glow {
        let _ = std::fs::write(&glow_path, g);
    }
    Ok(Done { albedo, normal, glow, cached: false })
}

/// Write a file, creating its directory if needed.
pub fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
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
    let items: Vec<&SpriteImage> = sprites.iter().map(|s| &**s).collect();
    parallel(&items, jobs, |s| {
        let up = enhance::enhance_sprite(&Img::from_rgba8(s.w, s.h, &s.rgba));
        encode_png_z(up.w, up.h, &up.to_rgba8())
    })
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

/// The textures' material estimates. Statistics and usage are per base key: one bitmap, whatever
/// its orientation.
struct Materials<'a> {
    /// (base key, the texture its statistics come from), sorted by key.
    reps: Vec<(String, &'a Rendered)>,
    guesses: HashMap<String, Guess>,
}

impl Materials<'_> {
    fn guess(&self, t: &Rendered) -> Option<&Guess> {
        self.guesses.get(&base_key(&t.path))
    }
}

fn classify<'a>(textures: &[&'a Rendered], authored: &Authored) -> Materials<'a> {
    // One representative per base key for statistics: one the maps use themselves, not just a
    // borrowed variant, and preferably the upright wall export.
    let rank = |t: &Rendered| (authored.paths.contains(&t.path), t.key.orient == Orient::WallPlain);
    let mut reps: BTreeMap<String, &Rendered> = BTreeMap::new();
    for &t in textures {
        let rep = reps.entry(base_key(&t.path)).or_insert(t);
        if rank(t) > rank(rep) {
            *rep = t;
        }
    }
    let items: Vec<(String, Stats, Usage)> = reps
        .iter()
        .map(|(k, t)| {
            let st = material::stats(t.width, t.height, &t.rgba, t.glow.as_ref());
            (k.clone(), st, authored.usage.get(k).cloned().unwrap_or_default())
        })
        .collect();
    let guesses = material::classify(&items);
    if std::env::var_os("SL_MATERIAL_DEBUG").is_some() {
        print_scores(&items, &guesses);
    }
    Materials { reps: reps.into_iter().collect(), guesses }
}

/// Everything the classifier went by, for tuning it (set `SL_MATERIAL_DEBUG`).
fn print_scores(items: &[(String, Stats, Usage)], guesses: &HashMap<String, Guess>) {
    for (k, st, u) in items {
        let sc = material::scores(st, u);
        println!(
            "{k:16} {:14} l{:.2} sd{:.2} sat{:.2} gr{:.2} br{:.2} bl{:.2} wm{:.2} ax{:.2} or{:.2} ln{:.2} nz{:.2} sp{:.3} fl{:.2} gw{:.2} | f{} c{} w{} m{} liq{} pl{} an{} | {:?}",
            guesses[k].kind, st.mean_l, st.std_l, st.mean_sat, st.green, st.brown, st.blue, st.warm, st.axis, st.oriented, st.lines, st.noise,
            st.spec, st.flat, st.screen, u.floor, u.ceiling, u.wall, u.middle, u.liquid, u.platform, u.animated,
            sc.map(|v| (v * 100.0).round() / 100.0)
        );
    }
}

/// Classify, enhance and/or build the remake set for `textures` (every texture the levels in
/// `levels` reference), patching the levels' materials when enhancing. `authored` is how the
/// source maps use them. Returns what happened, one line each for the caller to print.
pub fn process(dir: &Path, levels: &mut [Level], textures: &[Rc<Rendered>], authored: &Authored, opts: &Options) -> Result<Vec<String>, String> {
    let t0 = Instant::now();
    let mut lines = Vec::new();
    let textures: Vec<&Rendered> = textures.iter().map(|t| &**t).collect();
    let materials = classify(&textures, authored);
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for g in materials.guesses.values() {
        *counts.entry(g.kind).or_default() += 1;
    }
    let counts: Vec<_> = counts.into_iter().collect();
    lines.push(format!("materials: {} bitmaps classified: {counts:?}", materials.guesses.len()));
    if opts.enhance {
        enhance_set(dir, levels, &textures, &materials, opts, &mut lines)?;
    }
    if let Some(plugin) = &opts.remake {
        remake_set(dir, &textures, &materials, plugin, opts.jobs, &mut lines)?;
    }
    lines.push(format!("texture post-processing took {:.2} s", t0.elapsed().as_secs_f64()));
    Ok(lines)
}

/// How to enhance one texture, given its material.
fn job_for<'a>(t: &'a Rendered, g: Option<&Guess>) -> Job<'a> {
    let mode = mode_of(t);
    let sky = mode == Mode::Sky;
    let kind = g.map(|g| g.kind);
    let liquid = kind == Some("liquid");
    let molten = t.glow.as_ref().is_some_and(|g| g.molten);
    Job {
        tex: t,
        glow: match &t.glow {
            _ if sky => None,
            Some(g) if !liquid || g.molten => Some(Cow::Borrowed(&g.mask[..])),
            _ if liquid => crate::glow::liquid(&t.rgba).map(Cow::Owned),
            _ => None,
        },
        mode,
        strength: if sky { 0.0 } else { g.map_or(0.5, |g| g.normal_strength) },
        gate: if matches!(kind, Some("stone" | "organic" | "concrete")) { 0.0 } else { 1.0 },
        grain: match kind {
            Some("stone" | "concrete" | "organic") => 1.0,
            Some("liquid" | "screen" | "glass") => 0.0,
            _ => 0.7,
        },
        molten: liquid || molten,
        pixels: !sky && (kind == Some("screen") || t.glow.as_ref().is_some_and(|g| g.screen >= SCREEN_SHARE)),
    }
}

/// Write `textures_enh/` and the material review sheet, and point the levels' materials there.
fn enhance_set(dir: &Path, levels: &mut [Level], textures: &[&Rendered], materials: &Materials, opts: &Options, lines: &mut Vec<String>) -> Result<(), String> {
    let jobs: Vec<Job> = textures.iter().map(|t| job_for(t, materials.guess(t))).collect();
    let cache = dir.join(".enhance-cache");
    let t0 = Instant::now();
    let done = parallel(&jobs, opts.jobs, |j| run_job(j, &cache));
    let mut hits = 0;
    let mut normals_for_sheet: HashMap<String, (usize, usize, Vec<u8>)> = HashMap::new();
    // Per texture name: whether it has a normal map and a glow mask.
    let mut written: HashMap<&str, (bool, bool)> = HashMap::new();
    for (j, d) in jobs.iter().zip(done) {
        let d = d?;
        let name = j.tex.name.as_str();
        hits += d.cached as usize;
        write(&dir.join(format!("textures_enh/{name}.png")), &d.albedo)?;
        if let Some(n) = &d.normal {
            write(&dir.join(format!("textures_enh/{name}_n.png")), n)?;
            if j.mode != Mode::Sky
                && let Entry::Vacant(e) = normals_for_sheet.entry(base_key(name))
                && let Ok(img) = decode_png(n)
            {
                e.insert(img);
            }
        }
        if let Some(g) = &d.glow {
            write(&dir.join(format!("textures_enh/{name}_glow.png")), g)?;
        }
        written.insert(name, (d.normal.is_some(), d.glow.is_some()));
    }
    lines.push(format!(
        "enhanced {} textures in {:.2} s ({hits} from cache) into {}",
        jobs.len(),
        t0.elapsed().as_secs_f64(),
        dir.join("textures_enh").display()
    ));
    // Point materials at the enhanced set and record the material estimate.
    for m in levels.iter_mut().flat_map(|l| &mut l.materials) {
        let Some(tex) = m.texture.take() else { continue };
        let name = tex.rsplit('/').next().unwrap_or(&tex).trim_end_matches(".png");
        let Some(&(has_n, has_g)) = written.get(name) else {
            m.texture = Some(tex);
            continue;
        };
        m.texture = Some(format!("textures_enh/{name}.png"));
        m.glow = has_g.then(|| format!("textures_enh/{name}_glow.png"));
        m.normal = has_n.then(|| format!("textures_enh/{name}_n.png"));
        if let Some(g) = materials.guesses.get(&base_key(&tex)) {
            m.kind = Some(g.kind.to_string());
            m.roughness = Some((g.roughness * 100.0).round() / 100.0);
            m.metalness = Some((g.metalness * 100.0).round() / 100.0);
        }
    }
    // Material review sheet.
    let sheet_path = opts.sheet.clone().unwrap_or_else(|| dir.join("materials_sheet.png"));
    let sheet_items: Vec<material::SheetItem> = materials
        .reps
        .iter()
        .filter_map(|(k, t)| {
            Some(material::SheetItem {
                name: k,
                guess: materials.guesses.get(k)?,
                rgba: &t.rgba,
                w: t.width,
                h: t.height,
                normal: normals_for_sheet.get(k).map(|(w, h, v)| (v.as_slice(), *w, *h)),
            })
        })
        .collect();
    let (w, h, img) = material::material_sheet(&sheet_items, 8);
    write(&sheet_path, &encode_png_z(w, h, &img))?;
    lines.push(format!("wrote material sheet to {}", sheet_path.display()));
    Ok(())
}

/// Write `textures_remake/` from the plugin in `plugin_dir`, and report how it compares with
/// what we made of the same textures.
fn remake_set(dir: &Path, textures: &[&Rendered], materials: &Materials, plugin_dir: &Path, jobs: usize, lines: &mut Vec<String>) -> Result<(), String> {
    let plugin = Plugin::load(plugin_dir)?;
    let t0 = Instant::now();
    let built = parallel(textures, jobs, |t| remake::build(&plugin, t.key, t.bitmap, (t.width, t.height, &t.rgba)));
    let (mut n, mut errors) = (0usize, Vec::new());
    let mut check = CrossCheck::default();
    for (t, b) in textures.iter().zip(built) {
        let b = match b {
            Ok(Some(b)) => b,
            Ok(None) => continue,
            Err(e) => {
                errors.push(e);
                continue;
            }
        };
        n += 1;
        let kind = materials.guess(t).map_or("other", |g| g.kind);
        write(&dir.join(format!("textures_remake/{}.png", t.name)), &encode_png_z(b.w, b.h, &b.rgba))?;
        if let Some(nm) = &b.normal {
            write(&dir.join(format!("textures_remake/{}_n.png", t.name)), &encode_png_z(b.w, b.h, nm))?;
            if t.key.orient != Orient::Sky {
                // Our enhanced normal map, when written.
                let ours = std::fs::read(dir.join(format!("textures_enh/{}_n.png", t.name))).ok().and_then(|f| decode_png(&f).ok());
                check.add_normals(kind, (b.w, b.h, nm), ours);
            }
        }
        if let Some(g) = &b.glow {
            write(&dir.join(format!("textures_remake/{}_glow.png", t.name)), &encode_png_z(b.w, b.h, &gray_rgba(g)))?;
        }
        check.add_glow(kind, t.glow.as_ref().is_some_and(|m| m.molten || kind != "liquid"), &b);
    }
    lines.push(format!(
        "remake: {n} of {} textures replaced from {} in {:.2} s ({} errors)",
        textures.len(),
        plugin_dir.display(),
        t0.elapsed().as_secs_f64(),
        errors.len()
    ));
    lines.extend(errors.iter().take(5).map(|e| format!("  remake error: {e}")));
    check.report(lines);
    Ok(())
}

/// Tallies comparing a remake set with our own normal maps, glow masks and material kinds.
#[derive(Default)]
struct CrossCheck {
    /// Summed mean relief of the remake normal maps, and their number, per predicted kind.
    relief: BTreeMap<&'static str, (f32, usize)>,
    /// Summed correlation of tilt magnitudes, and the number of textures compared.
    tilt: (f32, usize),
    /// Summed products of the x and y components.
    sign: [f32; 2],
    /// Textures by glow: in both, only ours, only the remake, neither.
    glow: [usize; 4],
    /// Textures we call screens, and those of them with a remake glow map.
    screens: (usize, usize),
}

impl CrossCheck {
    fn add_normals(&mut self, kind: &'static str, theirs: (usize, usize, &[u8]), ours: Option<(usize, usize, Vec<u8>)>) {
        let (w, h, nm) = theirs;
        let relief: f32 = nm.chunks_exact(4).map(|p| 1.0 - (p[2] as f32 / 255.0 * 2.0 - 1.0).clamp(-1.0, 1.0)).sum::<f32>() / (w * h).max(1) as f32;
        let e = self.relief.entry(kind).or_default();
        e.0 += relief;
        e.1 += 1;
        let Some((ow, oh, ov)) = ours else { return };
        // Signed agreement of the x and y components (checks the green convention): per-texel
        // products on a 128 grid.
        for (k, acc) in self.sign.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for i in 0..128 * 128 {
                let (gx, gy) = (i % 128, i / 128);
                let at = |v: &[u8], w: usize, h: usize| v[((gy * h / 128) * w + gx * w / 128) * 4 + k] as f32 / 127.5 - 1.0;
                sum += at(&ov, ow, oh) * at(nm, w, h);
            }
            *acc += sum;
        }
        if let Some(r) = correlation(&tilts(&ov, ow, oh), &tilts(nm, w, h)) {
            self.tilt.0 += r;
            self.tilt.1 += 1;
        }
    }

    fn add_glow(&mut self, kind: &str, ours: bool, b: &Built) {
        let theirs = b.glow.as_ref().is_some_and(|g| g.iter().filter(|&&v| v > 64).count() > (b.w * b.h) / 2000);
        let class = match (ours, theirs) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        };
        self.glow[class] += 1;
        if kind == "screen" {
            self.screens.0 += 1;
            self.screens.1 += theirs as usize;
        }
    }

    fn report(&self, lines: &mut Vec<String>) {
        let mut relief: Vec<_> = self.relief.iter().map(|(k, (s, n))| format!("{k}={:.3} (n={n})", s / *n as f32)).collect();
        relief.sort();
        lines.push(format!("  cross-check, mean relief (1 - nz) of the remake normal maps by our kind: {}", relief.join(", ")));
        let (tilt, n) = self.tilt;
        if n > 0 {
            lines.push(format!(
                "  cross-check, tilt-magnitude correlation ours vs remake normal maps: mean {:.2} over {n} textures",
                tilt / n as f32
            ));
            let [x, y] = self.sign;
            lines.push(format!("  cross-check, summed signed products ours x remake: x {x:.0}, y {y:.0} (positive = same convention)"));
        }
        let [both, ours, theirs, neither] = self.glow;
        lines.push(format!(
            "  cross-check, glow: both {both}, only ours {ours}, only remake {theirs}, neither {neither}; textures we call screen with a remake glow map: {}/{}",
            self.screens.1, self.screens.0
        ));
    }
}

/// Mean tilt (length of the xy part) of a normal map in each cell of a 64x64 grid.
fn tilts(v: &[u8], w: usize, h: usize) -> Vec<f32> {
    let tilt = |i: usize| {
        let (gx, gy) = (i % 64, i / 64);
        let (x0, y0) = (gx * w / 64, gy * h / 64);
        let (x1, y1) = (((gx + 1) * w / 64).max(x0 + 1), ((gy + 1) * h / 64).max(y0 + 1));
        let mut s = 0.0;
        for y in y0..y1 {
            for x in x0..x1 {
                let p = &v[(y * w + x) * 4..];
                let (a, b) = (p[0] as f32 / 127.5 - 1.0, p[1] as f32 / 127.5 - 1.0);
                s += (a * a + b * b).sqrt();
            }
        }
        s / ((x1 - x0) * (y1 - y0)) as f32
    };
    (0..64 * 64).map(tilt).collect()
}

/// Pearson correlation; `None` if either side is constant.
fn correlation(a: &[f32], b: &[f32]) -> Option<f32> {
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    let (ma, mb) = (mean(a), mean(b));
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (a, b) in a.iter().zip(b) {
        sab += (a - ma) * (b - mb);
        saa += (a - ma) * (a - ma);
        sbb += (b - mb) * (b - mb);
    }
    (saa > 1e-6 && sbb > 1e-6).then(|| sab / (saa * sbb).sqrt())
}
