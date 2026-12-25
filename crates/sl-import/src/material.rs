//! Material type estimation for imported textures (`sl-import --enhance`).
//!
//! Each texture gets a score per kind from three groups of signals, which are added up:
//! - image statistics of the source bitmap ([`Stats`]): saturation and hue families, how much
//!   edge energy is axis-aligned and concentrated in a few rows/columns (panel lines), the
//!   density of local extrema (grain and noise), bright low-saturation streaks (specular-looking
//!   highlights), flat areas, and glow-mask coverage;
//! - how the scenario's maps use it ([`Usage`]): floor / wall / ceiling, as a liquid surface,
//!   on platforms and doors, as a see-through portal middle, animated, and how brightly lit the
//!   surfaces it sits on are;
//! - its collection: each texture's scores are pulled a little toward the mean of the other
//!   textures in the same collection (environment sets are made of related materials).
//!
//! The kind then sets roughness, metalness and how strong the derived normal map is.

use sl_map::{Level, SurfaceMode};
use std::collections::{HashMap, HashSet};

pub const KINDS: [&str; 9] = ["bare_metal", "painted_metal", "stone", "concrete", "organic", "glass", "liquid", "screen", "other"];

/// Base key of a texture file name: `textures/tex_c17_b5_k1_f_t.png` -> `tex_c17_b5_k1` (the
/// orientation and cutout variants of one bitmap share their usage and kind).
pub fn base_key(path: &str) -> String {
    let file = path.rsplit('/').next().unwrap_or(path);
    let mut s = file.strip_suffix(".png").unwrap_or(file);
    s = s.strip_suffix("_t").unwrap_or(s);
    for suf in ["_m", "_f", "_s"] {
        if let Some(t) = s.strip_suffix(suf) {
            s = t;
            break;
        }
    }
    s.to_string()
}

/// Collection number from a `tex_c{c}_b{b}...` key, if it has that form.
pub fn collection_of(key: &str) -> Option<u32> {
    key.strip_prefix("tex_c")?.split('_').next()?.parse().ok()
}

/// How the maps of a scenario use one texture (summed over all levels).
#[derive(Debug, Clone, Default)]
pub struct Usage {
    pub floor: u32,
    pub ceiling: u32,
    pub wall: u32,
    /// See-through middle of a portal edge.
    pub middle: u32,
    /// Liquid (medium) surface material.
    pub liquid: u32,
    /// On a moving platform or door, or on the sides next to one.
    pub platform: u32,
    pub sky: u32,
    pub animated: u32,
    light_sum: f64,
    light_n: u32,
}

impl Usage {
    pub fn add(&mut self, o: &Usage) {
        self.floor += o.floor;
        self.ceiling += o.ceiling;
        self.wall += o.wall;
        self.middle += o.middle;
        self.liquid += o.liquid;
        self.platform += o.platform;
        self.sky += o.sky;
        self.animated += o.animated;
        self.light_sum += o.light_sum;
        self.light_n += o.light_n;
    }

    pub fn total(&self) -> u32 {
        self.floor + self.ceiling + self.wall + self.middle
    }

    pub fn mean_light(&self) -> f32 {
        if self.light_n == 0 { 1.0 } else { (self.light_sum / self.light_n as f64) as f32 }
    }
}

/// The uses maps make of textures themselves, before any surface borrows one.
#[derive(Debug, Clone, Default)]
pub struct Authored {
    /// Per base key.
    pub usage: HashMap<String, Usage>,
    /// Texture paths some surface refers to.
    pub paths: HashSet<String>,
}

impl Authored {
    pub fn add(&mut self, o: &Authored) {
        for (k, u) in &o.usage {
            self.usage.entry(k.clone()).or_default().add(u);
        }
        self.paths.extend(o.paths.iter().cloned());
    }
}

/// How one level uses its textures.
pub fn usage(level: &Level) -> Authored {
    let mut out: HashMap<String, Usage> = HashMap::new();
    let mut paths = HashSet::new();
    {
        let key_of = |m: u32| level.materials.get(m as usize).and_then(|m| m.texture.as_deref()).map(base_key);
        let light_of = |s: &sl_map::Surface| s.light.and_then(|l| level.lights.get(l as usize)).map_or(1.0, |l| l.intensity);
        let mut add = |s: &sl_map::Surface, f: &dyn Fn(&mut Usage), platform: bool| {
            let Some(k) = key_of(s.material) else { return };
            paths.extend(level.materials[s.material as usize].texture.clone());
            let u = out.entry(k).or_default();
            f(u);
            if platform {
                u.platform += 1;
            }
            match s.mode {
                SurfaceMode::Sky => u.sky += 1,
                SurfaceMode::Animated => u.animated += 1,
                SurfaceMode::Normal => {}
            }
            u.light_sum += light_of(s) as f64;
            u.light_n += 1;
        };
        for cell in &level.cells {
            let plat = cell.platform.is_some();
            add(&cell.floor, &|u| u.floor += 1, plat);
            add(&cell.ceiling, &|u| u.ceiling += 1, plat);
            for e in &cell.edges {
                let nb_plat = e.neighbor.and_then(|n| level.cells.get(n as usize)).is_some_and(|c| c.platform.is_some());
                let portal = e.neighbor.is_some();
                if let Some(s) = &e.wall {
                    if portal {
                        add(s, &|u| u.middle += 1, plat || nb_plat);
                    } else {
                        add(s, &|u| u.wall += 1, plat);
                    }
                }
                for s in [&e.upper, &e.lower].into_iter().flatten() {
                    add(s, &|u| u.wall += 1, plat || nb_plat);
                }
            }
        }
        for m in &level.media {
            if let Some(k) = m.material.and_then(key_of) {
                out.entry(k).or_default().liquid += 1;
            }
        }
    }
    Authored { usage: out, paths }
}

/// Image statistics of a source texture (sRGB RGBA8), all roughly 0..1.
#[derive(Debug, Clone, Default)]
pub struct Stats {
    pub mean_l: f32,
    pub std_l: f32,
    pub mean_sat: f32,
    pub green: f32,
    pub brown: f32,
    pub blue: f32,
    pub warm: f32,
    /// Share of (squared) edge energy within 12 degrees of horizontal or vertical.
    pub axis: f32,
    /// How concentrated edge energy is in a few rows / columns (long straight lines).
    pub lines: f32,
    /// Share of edge energy in the two strongest of 8 orientation bins, rescaled so isotropic
    /// texture is 0 and pure lines (any direction, diagonals too) are 1.
    pub oriented: f32,
    /// Density of 3x3 local extrema, normalised so white noise is about 1.
    pub noise: f32,
    /// Bright, low-saturation texels in short runs (specular-looking streaks).
    pub spec: f32,
    /// Share of texels with almost no gradient.
    pub flat: f32,
    /// Share of the texture that is lit screen (terminals, readouts), not lamps.
    pub screen: f32,
    pub molten: bool,
}

pub(crate) fn hsv(p: &[u8]) -> (f32, f32, f32) {
    let [r, g, b] = [p[0], p[1], p[2]].map(|v| v as f32 / 255.0);
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let d = mx - mn;
    let s = if mx > 0.0 { d / mx } else { 0.0 };
    let h = if d <= 1e-6 {
        0.0
    } else if mx == r {
        60.0 * (((g - b) / d).rem_euclid(6.0))
    } else if mx == g {
        60.0 * ((b - r) / d + 2.0)
    } else {
        60.0 * ((r - g) / d + 4.0)
    };
    (h, s, mx)
}

pub fn stats(w: usize, h: usize, rgba: &[u8], glow: Option<&crate::tex::Glow>) -> Stats {
    let n = w * h;
    let mut st = Stats { screen: glow.map_or(0.0, |g| g.screen), molten: glow.is_some_and(|g| g.molten), ..Default::default() };
    if n == 0 || rgba.len() < n * 4 {
        return st;
    }
    let lum: Vec<f32> =
        rgba.chunks_exact(4).take(n).map(|p| (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32) / 255.0).collect();
    let opaque: Vec<bool> = rgba.chunks_exact(4).take(n).map(|p| p[3] >= 128).collect();
    let cnt = opaque.iter().filter(|&&o| o).count().max(1) as f32;
    let at = |x: isize, y: isize| lum[(y.rem_euclid(h as isize) as usize) * w + x.rem_euclid(w as isize) as usize];
    let mut sum = 0.0;
    let mut sum2 = 0.0;
    for (i, p) in rgba.chunks_exact(4).take(n).enumerate() {
        if !opaque[i] {
            continue;
        }
        let (hue, s, v) = hsv(p);
        sum += lum[i];
        sum2 += lum[i] * lum[i];
        st.mean_sat += s;
        if s > 0.2 && v > 0.12 && (70.0..170.0).contains(&hue) {
            st.green += 1.0;
        }
        if (15.0..50.0).contains(&hue) && (0.2..0.75).contains(&s) && v < 0.65 && v > 0.08 {
            st.brown += 1.0;
        }
        if (180.0..250.0).contains(&hue) && s > 0.2 && v > 0.12 {
            st.blue += 1.0;
        }
        if (hue < 45.0 || hue > 330.0) && s > 0.45 && v > 0.4 {
            st.warm += 1.0;
        }
    }
    st.mean_l = sum / cnt;
    st.std_l = (sum2 / cnt - st.mean_l * st.mean_l).max(0.0).sqrt();
    st.mean_sat /= cnt;
    st.green /= cnt;
    st.brown /= cnt;
    st.blue /= cnt;
    st.warm /= cnt;

    let (mut e_all, mut e_axis) = (0.0f32, 0.0f32);
    let mut obins = [0f32; 8];
    let mut rows = vec![0f32; h];
    let mut cols = vec![0f32; w];
    let (mut extrema, mut flat, mut hi_cnt) = (0usize, 0usize, 0usize);
    let hi_t = st.mean_l + 1.8 * st.std_l;
    let is_hi = |x: isize, y: isize| {
        let i = (y.rem_euclid(h as isize) as usize) * w + x.rem_euclid(w as isize) as usize;
        let (_, s, _) = hsv(&rgba[i * 4..i * 4 + 4]);
        lum[i] > hi_t && s < 0.3
    };
    for y in 0..h as isize {
        for x in 0..w as isize {
            let i = y as usize * w + x as usize;
            if !opaque[i] {
                continue;
            }
            let gx = (at(x + 1, y - 1) + 2.0 * at(x + 1, y) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2.0 * at(x - 1, y) - at(x - 1, y + 1)) / 4.0;
            let gy = (at(x - 1, y + 1) + 2.0 * at(x, y + 1) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2.0 * at(x, y - 1) - at(x + 1, y - 1)) / 4.0;
            let e = gx * gx + gy * gy;
            e_all += e;
            if gx.abs() > 4.7 * gy.abs() || gy.abs() > 4.7 * gx.abs() {
                e_axis += e;
            }
            if e > 1e-8 {
                let a = gy.atan2(gx).rem_euclid(std::f32::consts::PI);
                obins[((a / std::f32::consts::PI * 8.0 + 0.5) as usize) % 8] += e;
            }
            rows[y as usize] += gy.abs();
            cols[x as usize] += gx.abs();
            if e.sqrt() < 0.02 {
                flat += 1;
            }
            let c = at(x, y);
            let (mut is_max, mut is_min) = (true, true);
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let v = at(x + dx, y + dy);
                    is_max &= c > v + 0.008;
                    is_min &= c < v - 0.008;
                }
            }
            if is_max || is_min {
                extrema += 1;
            }
            if is_hi(x, y) {
                let runs = [(1, 0), (0, 1), (1, 1), (1, -1)];
                if runs.iter().any(|&(dx, dy)| is_hi(x + dx, y + dy) && is_hi(x - dx, y - dy)) {
                    hi_cnt += 1;
                }
            }
        }
    }
    st.axis = if e_all > 1e-9 { e_axis / e_all } else { 0.5 };
    let mut ob = obins;
    ob.sort_by(|a, b| b.total_cmp(a));
    st.oriented = if e_all > 1e-9 { (((ob[0] + ob[1]) / e_all - 0.25) / 0.75).clamp(0.0, 1.0) } else { 0.0 };
    let concentration = |v: &mut Vec<f32>| {
        let total: f32 = v.iter().sum();
        if total <= 1e-9 || v.len() < 8 {
            return 0.0;
        }
        v.sort_by(|a, b| b.total_cmp(a));
        let k = (v.len() / 16).max(1);
        let share = v[..k].iter().sum::<f32>() / total;
        let base = k as f32 / v.len() as f32;
        ((share - base) / (1.0 - base)).clamp(0.0, 1.0)
    };
    st.lines = 0.5 * (concentration(&mut rows) + concentration(&mut cols));
    // White noise has about 2/9 of texels as strict 3x3 extrema.
    st.noise = (extrema as f32 / cnt / 0.22).min(1.5);
    st.flat = flat as f32 / cnt;
    st.spec = hi_cnt as f32 / cnt;
    st
}

/// Predicted material for one texture.
#[derive(Debug, Clone)]
pub struct Guess {
    pub kind: &'static str,
    pub roughness: f32,
    pub metalness: f32,
    /// Normal map slope gain for [`crate::enhance::normal_map`]; 0 means write no normal map.
    pub normal_strength: f32,
    /// Margin of the winning score over the runner-up (low = unsure).
    pub margin: f32,
}

fn bump(x: f32, centre: f32, width: f32) -> f32 {
    let d = (x - centre) / width;
    (1.0 - d * d).max(0.0)
}

/// Raw per-kind scores (order of [`KINDS`]).
pub fn scores(s: &Stats, u: &Usage) -> [f32; 9] {
    let total = u.total().max(1) as f32;
    let (floor, ceil, wall) = (u.floor as f32 / total, u.ceiling as f32 / total, u.wall as f32 / total);
    let middle = u.middle as f32 / total;
    let liquid = (u.liquid as f32).min(1.0);
    let platform = (u.platform as f32 / total).min(1.0);
    let anim = (u.animated as f32 / total).min(1.0);
    let sat = (s.mean_sat / 0.45).min(1.0);
    // Palette textures have many ties, so strict extrema are rarer than in photos: scale so
    // grainy rock reads about 1.
    let noise = (s.noise / 0.25).min(1.0);
    let contrast = (s.std_l / 0.2).min(1.0);
    let glowing = (s.screen * 20.0).min(1.0);
    // Regular structure: axis-aligned panel lines, or straight lines in any one direction.
    let structure = s.axis.max(0.35 + 0.65 * s.oriented);
    let bare_metal = 1.1 * (1.0 - sat) + 0.9 * structure + 0.6 * s.lines + 6.0 * s.spec.min(0.15) + 0.5 * platform + 0.3 * ceil
        - 0.5 * noise
        - 1.0;
    let painted_metal =
        1.3 * bump(s.mean_sat, 0.35, 0.25) + 0.9 * structure + 0.9 * s.lines + 0.6 * s.flat + 0.4 * platform - 0.5 * noise - 1.0;
    let stone = 1.2 * noise + 1.6 * (0.55 - structure) + 0.8 * s.brown + 0.3 * floor + 0.1 * wall - 0.8 * s.lines
        - 0.3 * (s.mean_sat - 0.6).max(0.0)
        - 1.2 * (contrast - 0.55).max(0.0)
        - 0.5;
    let concrete = 0.9 * (1.0 - sat) + 0.8 * bump(noise, 0.55, 0.4) + 0.5 * (1.0 - s.lines) + 0.4 * (floor + ceil) - 1.0 * contrast - 0.9;
    let organic = 2.2 * s.green.min(0.6) + 1.2 * s.brown * noise + 1.0 * s.warm * noise * (1.0 - s.axis) + 0.4 * (1.0 - s.axis) - 1.0;
    let glass = 1.6 * middle * (1.0 - noise) + 0.6 * s.blue * s.flat - 0.8;
    let liquid_s = 3.0 * liquid + 1.6 * anim * (1.0 - 2.0 * s.lines).max(0.0) + 0.3 * s.blue * noise - 0.6 * s.lines - 0.4;
    let screen = 4.0 * s.screen.min(0.5) + 0.5 * glowing * sat * (1.0 - s.mean_l) + 0.3 * glowing * (u.mean_light() - 0.6).max(0.0)
        - 0.5 * floor
        - 0.6;
    let other = -0.2;
    [bare_metal, painted_metal, stone, concrete, organic, glass, liquid_s, screen, other]
}

/// Kind, roughness, metalness and normal strength from (collection-smoothed) scores.
pub fn decide(sc: &[f32; 9], s: &Stats, u: &Usage) -> Guess {
    let mut order: Vec<usize> = (0..9).collect();
    order.sort_by(|&a, &b| sc[b].total_cmp(&sc[a]));
    let k = order[0];
    let margin = sc[k] - sc[order[1]];
    let noise = (s.noise / 0.25).min(1.0);
    let (roughness, metalness, normal_strength) = match KINDS[k] {
        "bare_metal" => (0.42 + 0.3 * noise, 0.8, 0.8),
        "painted_metal" => (0.5 + 0.3 * noise, 0.2, 0.8),
        "stone" => (0.88 + 0.10 * noise, 0.0, 0.8),
        "concrete" => (0.92, 0.0, 0.4),
        "organic" => (0.55 + 0.3 * noise, 0.0, 0.7),
        "glass" => (0.08, 0.0, 0.1),
        "liquid" => (0.10, 0.0, 0.0),
        "screen" => (0.25, 0.0, 0.25),
        _ => (0.70, 0.0, 0.6),
    };
    // Sky surfaces never get relief.
    let normal_strength = if u.sky > 0 && u.sky >= u.total() { 0.0 } else { normal_strength };
    Guess { kind: KINDS[k], roughness, metalness, normal_strength, margin }
}

/// Classify every texture: `items` are (base key, stats, usage). Scores are blended 80/20 with
/// the mean scores of the other textures in the same collection, of those the maps use themselves.
pub fn classify(items: &[(String, Stats, Usage)]) -> HashMap<String, Guess> {
    let raw: Vec<[f32; 9]> = items.iter().map(|(_, s, u)| scores(s, u)).collect();
    let mut by_coll: HashMap<Option<u32>, ([f32; 9], usize)> = HashMap::new();
    let used = |u: &Usage| u.total() + u.liquid > 0;
    for ((k, _, _), sc) in items.iter().zip(&raw).filter(|((_, _, u), _)| used(u)) {
        let e = by_coll.entry(collection_of(k)).or_insert(([0.0; 9], 0));
        for i in 0..9 {
            e.0[i] += sc[i];
        }
        e.1 += 1;
    }
    // Share of each collection that looks like stone or concrete on its own.
    let rock = |sc: &[f32; 9]| sc[2].max(sc[3]) >= sc.iter().copied().fold(f32::MIN, f32::max);
    let mut rocks: HashMap<Option<u32>, usize> = HashMap::new();
    for ((k, _, _), sc) in items.iter().zip(&raw).filter(|((_, _, u), _)| used(u)) {
        *rocks.entry(collection_of(k)).or_default() += rock(sc) as usize;
    }
    items
        .iter()
        .zip(&raw)
        .map(|((k, s, u), sc)| {
            let (sum, n) = by_coll.get(&collection_of(k)).copied().unwrap_or(([0.0; 9], 0));
            // This texture's own share of the sums.
            let own = used(u) as usize;
            let mut blended = *sc;
            if n > own {
                for i in 0..9 {
                    let others = (sum[i] - sc[i] * own as f32) / (n - own) as f32;
                    blended[i] = 0.8 * sc[i] + 0.2 * others;
                }
            }
            // Columns and carved slabs in a masonry set have the straight lines of metal panels:
            // there, metal needs clearly better evidence, or marble gets a metallic sparkle.
            if rocks.get(&collection_of(k)).copied().unwrap_or(0) * 2 >= n && n >= 8 {
                blended[0] -= 0.5;
                blended[1] -= 0.3;
            }
            // Hard usage evidence wins over image statistics.
            if u.liquid > 0 || s.molten {
                blended[6] += 10.0;
            }
            (k.clone(), decide(&blended, s, u))
        })
        .collect()
}

/// Sheet colour per kind (for the label band).
pub fn kind_color(kind: &str) -> [u8; 3] {
    match kind {
        "bare_metal" => [170, 190, 210],
        "painted_metal" => [90, 140, 230],
        "stone" => [150, 120, 90],
        "concrete" => [140, 140, 130],
        "organic" => [80, 170, 60],
        "glass" => [120, 230, 230],
        "liquid" => [30, 90, 220],
        "screen" => [250, 220, 40],
        _ => [200, 80, 200],
    }
}

// 5x7 glyphs, one byte per row, low 5 bits, MSB on the left.
fn glyph(c: char) -> [u8; 7] {
    match c.to_ascii_uppercase() {
        'A' => [14, 17, 17, 31, 17, 17, 17],
        'B' => [30, 17, 17, 30, 17, 17, 30],
        'C' => [14, 17, 16, 16, 16, 17, 14],
        'D' => [30, 17, 17, 17, 17, 17, 30],
        'E' => [31, 16, 16, 30, 16, 16, 31],
        'F' => [31, 16, 16, 30, 16, 16, 16],
        'G' => [14, 17, 16, 23, 17, 17, 15],
        'H' => [17, 17, 17, 31, 17, 17, 17],
        'I' => [14, 4, 4, 4, 4, 4, 14],
        'J' => [7, 2, 2, 2, 2, 18, 12],
        'K' => [17, 18, 20, 24, 20, 18, 17],
        'L' => [16, 16, 16, 16, 16, 16, 31],
        'M' => [17, 27, 21, 21, 17, 17, 17],
        'N' => [17, 17, 25, 21, 19, 17, 17],
        'O' => [14, 17, 17, 17, 17, 17, 14],
        'P' => [30, 17, 17, 30, 16, 16, 16],
        'Q' => [14, 17, 17, 17, 21, 18, 13],
        'R' => [30, 17, 17, 30, 20, 18, 17],
        'S' => [15, 16, 16, 14, 1, 1, 30],
        'T' => [31, 4, 4, 4, 4, 4, 4],
        'U' => [17, 17, 17, 17, 17, 17, 14],
        'V' => [17, 17, 17, 17, 17, 10, 4],
        'W' => [17, 17, 17, 21, 21, 21, 10],
        'X' => [17, 17, 10, 4, 10, 17, 17],
        'Y' => [17, 17, 10, 4, 4, 4, 4],
        'Z' => [31, 1, 2, 4, 8, 16, 31],
        '0' => [14, 17, 19, 21, 25, 17, 14],
        '1' => [4, 12, 4, 4, 4, 4, 14],
        '2' => [14, 17, 1, 2, 4, 8, 31],
        '3' => [31, 2, 4, 2, 1, 17, 14],
        '4' => [2, 6, 10, 18, 31, 2, 2],
        '5' => [31, 16, 30, 1, 1, 17, 14],
        '6' => [6, 8, 16, 30, 17, 17, 14],
        '7' => [31, 1, 2, 4, 8, 8, 8],
        '8' => [14, 17, 17, 14, 17, 17, 14],
        '9' => [14, 17, 17, 15, 1, 2, 12],
        '.' => [0, 0, 0, 0, 0, 12, 12],
        '_' => [0, 0, 0, 0, 0, 0, 31],
        '-' => [0, 0, 0, 31, 0, 0, 0],
        ':' => [0, 12, 12, 0, 12, 12, 0],
        '?' => [14, 17, 1, 2, 4, 0, 4],
        _ => [0; 7],
    }
}

/// Draw `text` into an RGBA8 image at (x, y), 6 px per character, clipped to the image.
pub fn draw_text(img: &mut [u8], w: usize, h: usize, x: usize, y: usize, text: &str, rgb: [u8; 3]) {
    for (ci, c) in text.chars().enumerate() {
        let g = glyph(c);
        for (ry, row) in g.iter().enumerate() {
            for rx in 0..5 {
                if row & (16 >> rx) != 0 {
                    let (px, py) = (x + ci * 6 + rx, y + ry);
                    if px < w && py < h {
                        img[(py * w + px) * 4..][..4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                    }
                }
            }
        }
    }
}

/// One tile of the material sheet.
pub struct SheetItem<'a> {
    pub name: &'a str,
    pub guess: &'a Guess,
    /// Texture to show (RGBA8) and its size.
    pub rgba: &'a [u8],
    pub w: usize,
    pub h: usize,
    /// Normal map (RGBA8) shown beside it, if any.
    pub normal: Option<(&'a [u8], usize, usize)>,
}

/// Material review sheet: per texture, the texture (128 px), its normal map (64 px), and a
/// label band coloured by kind with the kind, roughness / metalness and file stem. Unsure
/// guesses (small score margin) get a '?' after the kind.
pub fn material_sheet(items: &[SheetItem], cols: usize) -> (usize, usize, Vec<u8>) {
    let (cw, ch) = (200usize, 150usize);
    let rows = items.len().div_ceil(cols).max(1);
    let (w, h) = (cols * cw, rows * ch);
    let mut img = vec![0u8; w * h * 4];
    for p in img.chunks_mut(4) {
        p.copy_from_slice(&[24, 24, 28, 255]);
    }
    let blit = |img: &mut Vec<u8>, src: &[u8], sw: usize, sh: usize, ox: usize, oy: usize, size: usize, opaque: bool| {
        let scale = sw.max(sh).max(1);
        for y in 0..size {
            for x in 0..size {
                let (sx, sy) = (x * scale / size, y * scale / size);
                if sx >= sw || sy >= sh {
                    continue;
                }
                let s = &src[(sy * sw + sx) * 4..][..4];
                let d = &mut img[((oy + y) * w + ox + x) * 4..][..4];
                if s[3] < 128 && !opaque {
                    d.copy_from_slice(&[255, 0, 255, 255]);
                } else {
                    d.copy_from_slice(&[s[0], s[1], s[2], 255]);
                }
            }
        }
    };
    for (i, it) in items.iter().enumerate() {
        let (ox, oy) = ((i % cols) * cw, (i / cols) * ch);
        blit(&mut img, it.rgba, it.w, it.h, ox + 2, oy + 2, 128, false);
        if let Some((n, nw, nh)) = it.normal {
            blit(&mut img, n, nw, nh, ox + 132, oy + 2, 64, true);
        }
        let col = kind_color(it.guess.kind);
        for y in oy + 132..oy + 148 {
            for x in ox + 2..ox + cw - 2 {
                img[(y * w + x) * 4..][..4].copy_from_slice(&[col[0] / 3, col[1] / 3, col[2] / 3, 255]);
            }
        }
        let unsure = if it.guess.margin < 0.15 { "?" } else { "" };
        let label = format!("{}{} R{:.0} M{:.0}", it.guess.kind, unsure, it.guess.roughness * 10.0, it.guess.metalness * 10.0);
        draw_text(&mut img, w, h, ox + 4, oy + 133, &label, col);
        let stem = it.name.strip_prefix("tex_").unwrap_or(it.name);
        draw_text(&mut img, w, h, ox + 132, oy + 70, &stem.chars().take(11).collect::<String>(), [200, 200, 200]);
        let stem2: String = stem.chars().skip(11).take(11).collect();
        if !stem2.is_empty() {
            draw_text(&mut img, w, h, ox + 132, oy + 80, &stem2, [200, 200, 200]);
        }
    }
    (w, h, img)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Usage evidence: a texture used as a liquid surface is classified as liquid whatever it
    /// looks like, and keys strip orientation / cutout suffixes.
    #[test]
    fn liquid_usage_wins_and_keys_strip_variants() {
        assert_eq!(base_key("textures/tex_c17_b5_k1_f_t.png"), "tex_c17_b5_k1");
        assert_eq!(base_key("textures_enh/tex_c17_b5_m.png"), "tex_c17_b5");
        assert_eq!(collection_of("tex_c17_b5_k1"), Some(17));
        let (w, h) = (32, 32);
        let rgba: Vec<u8> = (0..w * h).flat_map(|i| if (i / 8) % 2 == 0 { [90, 90, 100, 255] } else { [40, 40, 50, 255] }).collect();
        let s = stats(w, h, &rgba, None);
        let items = vec![
            ("tex_c17_b1".to_string(), s.clone(), Usage { liquid: 2, floor: 1, ..Default::default() }),
            ("tex_c17_b2".to_string(), s, Usage { wall: 10, ..Default::default() }),
        ];
        let g = classify(&items);
        assert_eq!(g["tex_c17_b1"].kind, "liquid");
        assert_ne!(g["tex_c17_b2"].kind, "liquid");
    }
}
