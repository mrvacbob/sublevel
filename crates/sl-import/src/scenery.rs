//! Scenery objects: which shape each scenery type draws, what the picture looks like, and
//! whether it is a light source.
//!
//! The scenery type table is part of the source engine (types are numbered per environment and
//! map to a shape of a scenery collection), so it is reproduced here as plain numbers. Whether
//! a type is a light is decided from the sprite itself: a compact, bright, self-coloured blob
//! that stands out from the rest of the picture. Shape names give a second opinion (a shape
//! called "light" or "lamp" that has no blob still counts as a dim glow), and broken or spark
//! variants are never lights.
//!
//! Everything here is bounds-checked; unknown types and unreadable shapes just yield `None`.

use crate::tex::{encode_png, srgb_to_linear, TextureSource};
use std::collections::BTreeMap;
use std::rc::Rc;

/// Second-generation (Marathon 2 / Infinity) scenery types 0..=60: `(collection, shape)` where
/// `shape` is the high-level shape index. Environments in order: lava (23), water (22),
/// sewage (24), pfhor (26), jjaro (25). Types 52..=60 are not documented anywhere we have; they
/// follow the remaining jjaro sprites in order (checked against how the maps use them: 59 stands
/// on the floor, 60 hangs from the ceiling, 53 and 54 float high up).
const M2_TABLE: [(u8, u8); 61] = [
    (23, 3), (23, 4), (23, 5), (23, 6), (23, 7), (23, 8), (23, 9), (23, 10), (23, 12), (23, 13), (23, 14), (23, 15), (23, 16),
    (22, 4), (22, 5), (22, 7), (22, 9), (22, 10), (22, 21), (22, 11), (22, 12), (22, 13), (22, 14), (22, 15), (22, 16), (22, 17), (22, 18), (22, 20),
    (24, 5), (24, 7), (24, 4), (24, 9), (24, 10), (24, 11), (24, 13), (24, 17), (24, 12), (24, 14), (24, 15),
    (26, 4), (26, 14), (26, 16), (26, 6), (26, 7), (26, 9), (26, 10), (26, 11), (26, 12), (26, 13), (26, 18),
    (25, 5), (25, 7), (25, 4), (25, 9), (25, 10), (25, 11), (25, 12), (25, 13), (25, 17), (25, 14), (25, 15),
];

/// First-generation scenery: no table is available, so type `i` is taken to be shape `i` of the
/// first scenery collection, for the 14 whose names and pictures agree. Higher types exist in
/// the maps but no sprite is known for them. Unverified; decoration only.
const M1_COLLECTION: u8 = 23;
const M1_TYPES: usize = 14;

/// Largest sprite side accepted, in pixels.
const MAX_SPRITE_DIM: usize = 1024;

/// What a lamp-like sprite looks like.
#[derive(Debug, Clone)]
pub struct Lamp {
    /// Hue of the lit part, linear RGB normalised to a maximum of 1.
    pub color: [f32; 3],
    /// Physical radius of the lit part in world units.
    pub radius: f32,
    /// 1.0 = ordinary lamp.
    pub intensity: f32,
    /// Where the centre of the lit part sits in the picture, 0 = top edge, 1 = bottom edge.
    pub y_frac: f32,
    /// True when found by pixels, false when only the name says "light".
    pub from_pixels: bool,
}

/// An exported sprite picture.
#[derive(Debug)]
pub struct SpriteImage {
    /// File stem, `scn_c22_s5`.
    pub name: String,
    /// Path relative to the level JSON, `sprites/scn_c22_s5.png`.
    pub path: String,
    pub png: Vec<u8>,
    pub w: usize,
    pub h: usize,
    pub rgba: Vec<u8>,
}

#[derive(Debug)]
pub struct SceneryType {
    pub index: i16,
    pub collection: usize,
    pub shape: usize,
    /// The shape's own name as authored (may be empty or garbled).
    pub name: String,
    pub sprite: Option<Rc<SpriteImage>>,
    /// `[left, right, bottom, top]` in world units relative to the object's origin.
    pub extent: [f32; 4],
    pub lamp: Option<Lamp>,
}

impl SceneryType {
    /// Our generic kind for an object of this type, if it is a light. `hanging`: the object is
    /// attached to the ceiling.
    pub fn fixture_kind(&self, hanging: bool) -> Option<&'static str> {
        let lamp = self.lamp.as_ref()?;
        let name = self.name.to_ascii_lowercase();
        let lampish = lamp_name(&name) || name.contains("rod");
        let flame = ["torch", "brazier", "fire", "flame"].iter().any(|k| name.contains(k)) || (lamp.from_pixels && is_flame(lamp.color) && !lampish);
        Some(if hanging {
            "ceiling_lamp"
        } else if flame {
            let (wide, tall) = (self.extent[1] - self.extent[0], self.extent[3] - self.extent[2]);
            // Tall and narrow (world units) is a torch; a wide fire is a brazier or campfire.
            if tall > 0.6 && tall > 1.5 * wide { "torch" } else { "brazier" }
        } else if lampish && !name.contains("sun") {
            "floor_lamp"
        } else {
            "glow"
        })
    }
}

/// Orange to red, saturated: fire rather than an electric lamp.
fn is_flame(c: [f32; 3]) -> bool {
    c[0] >= 0.99 && c[1] > 0.12 && c[1] < 0.75 && c[2] < 0.35 * c[0]
}

/// All scenery types of one generation, decoded from one shapes file.
#[derive(Debug)]
pub struct Catalog {
    pub m1: bool,
    pub types: Vec<Option<Rc<SceneryType>>>,
}

impl Catalog {
    pub fn get(&self, index: i16) -> Option<&Rc<SceneryType>> {
        usize::try_from(index).ok().and_then(|i| self.types.get(i)).and_then(|t| t.as_ref())
    }
}

impl TextureSource {
    /// The scenery catalog for this shapes file (built once per generation).
    pub fn scenery(&self, m1: bool) -> Rc<Catalog> {
        if let Some(c) = self.scenery.borrow().get(&m1) {
            return c.clone();
        }
        let c = Rc::new(build(self, m1));
        self.scenery.borrow_mut().insert(m1, c.clone());
        c
    }
}

fn build(src: &TextureSource, m1: bool) -> Catalog {
    let shapes = src.shapes();
    let table: Vec<(u8, u8)> = if m1 { (0..M1_TYPES as u8).map(|i| (M1_COLLECTION, i)).collect() } else { M2_TABLE.to_vec() };
    let mut types = Vec::with_capacity(table.len());
    let mut sprites: BTreeMap<(usize, usize), (Option<Rc<SpriteImage>>, [f32; 4], String, Option<Lamp>)> = BTreeMap::new();
    for (i, &(c, s)) in table.iter().enumerate() {
        let (c, s) = (c as usize, s as usize);
        let entry = sprites.entry((c, s)).or_insert_with(|| decode(shapes, c, s)).clone();
        let (sprite, extent, name, lamp) = entry;
        if sprite.is_none() && name.is_empty() {
            types.push(None);
            continue;
        }
        types.push(Some(Rc::new(SceneryType { index: i as i16, collection: c, shape: s, name, sprite, extent, lamp })));
    }
    Catalog { m1, types }
}

type Decoded = (Option<Rc<SpriteImage>>, [f32; 4], String, Option<Lamp>);

fn decode(shapes: &crate::shapes::ShapesFile, c: usize, s: usize) -> Decoded {
    let none = (None, [0.0; 4], String::new(), None);
    let Ok(coll) = shapes.collection(c) else { return none };
    let Some(hl) = coll.high_shape(s) else { return none };
    let name = hl.name.clone();
    let broken = ["broken", "destroyed", "spark", "splash"].iter().any(|k| name.to_ascii_lowercase().contains(k));
    let Some(low) = coll.low_shape(hl.low) else { return (None, [0.0; 4], name, None) };
    let Ok(bm) = coll.bitmap(low.bitmap) else { return (None, [0.0; 4], name, None) };
    if coll.clut_count == 0 || coll.color_count == 0 {
        return (None, [0.0; 4], name, None);
    }
    let table = &coll.colors[..coll.color_count];
    let (w, h) = (bm.width, bm.height);
    // Scenery sprites are small; refuse huge ones rather than hold (and blob-search) them.
    if w > MAX_SPRITE_DIM || h > MAX_SPRITE_DIM {
        return (None, [0.0; 4], name, None);
    }
    let mut rgba = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let sx = if low.x_mirrored { w - 1 - x } else { x };
            let idx = bm.at(sx, y);
            if idx == 0 && bm.rle {
                continue;
            }
            let col = table.get(idx as usize).copied().unwrap_or([0, 0, 0]);
            rgba[(y * w + x) * 4..][..4].copy_from_slice(&[col[0], col[1], col[2], 255]);
        }
    }
    let u = 1024.0f32;
    let (l, r) = if low.x_mirrored { (-low.right, -low.left) } else { (low.left, low.right) };
    let extent = [l as f32 / u, r as f32 / u, low.bottom as f32 / u, low.top as f32 / u];
    let file = format!("scn_c{c}_s{s}");
    let lamp = if broken { None } else { find_lamp(w, h, &rgba, extent, &name) };
    let img = SpriteImage { path: format!("sprites/{file}.png"), png: encode_png(w, h, &rgba), name: file, w, h, rgba };
    (Some(Rc::new(img)), extent, name, lamp)
}

fn hsv(p: &[u8]) -> (f32, f32, f32, f32) {
    let [r, g, b] = [p[0], p[1], p[2]].map(|v| v as f32 / 255.0);
    let (mx, mn) = (r.max(g).max(b), r.min(g).min(b));
    let sat = if mx > 0.0 { (mx - mn) / mx } else { 0.0 };
    (mx, sat, 0.2126 * r + 0.7152 * g + 0.0722 * b, mx - mn)
}

/// The shape's authored name says it gives light ("Dirt light" is a colour, not a lamp).
fn lamp_name(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    !l.contains("dirt") && ["light", "lamp", "lantern", "candle", "torch", "brazier", "siren", "flame", "fire", "sun"].iter().any(|k| l.contains(k))
}

/// Find a lamp-like blob in an RGBA sprite (`extent` in world units gives its physical size).
pub(crate) fn find_lamp(w: usize, h: usize, rgba: &[u8], extent: [f32; 4], name: &str) -> Option<Lamp> {
    let n = w * h;
    let opaque: Vec<bool> = rgba.chunks_exact(4).map(|p| p[3] >= 128).collect();
    let n_opaque = opaque.iter().filter(|&&o| o).count();
    let lampish_name = lamp_name(name);
    if n_opaque < 12 || w < 3 || h < 3 {
        return None;
    }
    let value = |i: usize| hsv(&rgba[i * 4..][..4]).0;
    let cand: Vec<bool> = (0..n)
        .map(|i| {
            if !opaque[i] {
                return false;
            }
            let (v, sat, luma, _) = hsv(&rgba[i * 4..][..4]);
            (luma > 0.88 && sat < 0.55) || (sat > 0.5 && v > 0.80 && luma > 0.45)
        })
        .collect();
    // Open with 2x2 (drops dither and one-pixel edges).
    let get = |m: &[bool], x: i64, y: i64| x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h && m[y as usize * w + x as usize];
    let eroded: Vec<bool> = (0..n)
        .map(|i| {
            let (x, y) = ((i % w) as i64, (i / w) as i64);
            get(&cand, x, y) && get(&cand, x + 1, y) && get(&cand, x, y + 1) && get(&cand, x + 1, y + 1)
        })
        .collect();
    let opened: Vec<bool> = (0..n)
        .map(|i| {
            let (x, y) = ((i % w) as i64, (i / w) as i64);
            get(&eroded, x, y) || get(&eroded, x - 1, y) || get(&eroded, x, y - 1) || get(&eroded, x - 1, y - 1)
        })
        .collect();
    // Components.
    let mut label = vec![usize::MAX; n];
    let mut keep: Vec<usize> = Vec::new();
    let min_area = (n_opaque / 150).max(5);
    for start in 0..n {
        if !opened[start] || label[start] != usize::MAX {
            continue;
        }
        let mut members = vec![];
        let mut stack = vec![start];
        label[start] = start;
        while let Some(i) = stack.pop() {
            members.push(i);
            let (x, y) = (i % w, i / w);
            let mut nb = Vec::with_capacity(4);
            if x > 0 { nb.push(i - 1); }
            if x + 1 < w { nb.push(i + 1); }
            if y > 0 { nb.push(i - w); }
            if y + 1 < h { nb.push(i + w); }
            for j in nb {
                if opened[j] && label[j] == usize::MAX {
                    label[j] = start;
                    stack.push(j);
                }
            }
        }
        if members.len() < min_area {
            continue;
        }
        // Stands out from its surroundings (opaque non-candidate pixels within 3 px).
        let (mut inside, mut ring, mut rn) = (0.0f32, 0.0f32, 0usize);
        let mut seen = std::collections::HashSet::new();
        for &i in &members {
            inside += value(i);
            let (x, y) = ((i % w) as i64, (i / w) as i64);
            for dy in -3..=3i64 {
                for dx in -3..=3i64 {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 0 || ny < 0 || nx as usize >= w || ny as usize >= h {
                        continue;
                    }
                    let j = ny as usize * w + nx as usize;
                    if opaque[j] && !cand[j] && seen.insert(j) {
                        ring += value(j);
                        rn += 1;
                    }
                }
            }
        }
        let contrast = if rn == 0 { 1.0 } else { inside / members.len() as f32 - ring / rn as f32 };
        if contrast >= 0.22 {
            keep.extend(members);
        }
    }
    // A blob that is most of the picture is a bright object, not a lamp in a fixture.
    if keep.is_empty() || keep.len() * 10 > n_opaque * 6 {
        return lampish_name.then(|| name_only_lamp(w, h, rgba, extent, &opaque));
    }
    let (mut sy, mut x0, mut x1, mut y0, mut y1) = (0.0f32, w, 0usize, h, 0usize);
    let mut lin = [0f32; 3];
    for &i in &keep {
        let (x, y) = (i % w, i / w);
        sy += y as f32 + 0.5;
        x0 = x0.min(x);
        x1 = x1.max(x);
        y0 = y0.min(y);
        y1 = y1.max(y);
        for k in 0..3 {
            lin[k] += srgb_to_linear(rgba[i * 4 + k]);
        }
    }
    let m = keep.len() as f32;
    // A white blob is only a lamp if the shape is called one (bones and chrome have highlights
    // too); a strongly coloured one is evidence enough.
    let mean_sat = keep.iter().map(|&i| hsv(&rgba[i * 4..][..4]).1).sum::<f32>() / m;
    if mean_sat < 0.5 && !lampish_name {
        return None;
    }
    let mx = lin.iter().cloned().fold(0.0f32, f32::max).max(1e-6);
    let color = lin.map(|v| (v / mx).clamp(0.0, 1.0));
    let (ww, wh) = ((extent[1] - extent[0]).abs() / w as f32, (extent[3] - extent[2]).abs() / h as f32);
    let (bw, bh) = ((x1 - x0 + 1) as f32 * ww, (y1 - y0 + 1) as f32 * wh);
    let radius = (bw.max(bh) * 0.5).max(0.01);
    let area = m * ww * wh;
    Some(Lamp { color, radius, intensity: (area.sqrt() / 0.12).clamp(0.5, 2.0), y_frac: (sy / m / h as f32).clamp(0.0, 1.0), from_pixels: true })
}

/// A shape called "light" with no clear lit blob: take the brightest, most colourful tenth of
/// its pixels as the lit part.
fn name_only_lamp(w: usize, h: usize, rgba: &[u8], extent: [f32; 4], opaque: &[bool]) -> Lamp {
    let mut scored: Vec<(f32, usize)> = (0..w * h)
        .filter(|&i| opaque[i])
        .map(|i| {
            let (v, sat, ..) = hsv(&rgba[i * 4..][..4]);
            (v * (0.6 + sat), i)
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let take = (scored.len() / 10).max(1);
    let (mut lin, mut sy, mut x0, mut x1, mut y0, mut y1) = ([0f32; 3], 0.0f32, w, 0usize, h, 0usize);
    for &(_, i) in &scored[..take] {
        let (x, y) = (i % w, i / w);
        sy += y as f32 + 0.5;
        (x0, x1, y0, y1) = (x0.min(x), x1.max(x), y0.min(y), y1.max(y));
        for k in 0..3 {
            lin[k] += srgb_to_linear(rgba[i * 4 + k]);
        }
    }
    let mx = lin.iter().cloned().fold(0.0f32, f32::max).max(1e-6);
    let (ww, wh) = ((extent[1] - extent[0]).abs() / w as f32, (extent[3] - extent[2]).abs() / h as f32);
    let radius = (((x1 - x0 + 1) as f32 * ww).max((y1 - y0 + 1) as f32 * wh) * 0.5).max(0.02);
    Lamp { color: lin.map(|v| (v / mx).clamp(0.0, 1.0)), radius, intensity: 0.6, y_frac: (sy / take as f32 / h as f32).clamp(0.0, 1.0), from_pixels: false }
}

/// One line per scenery type for a human to check: type, shape, name, verdict, use counts.
/// `used`: per type `(total, hanging)` over the imported levels.
pub fn table_lines(cat: &Catalog, used: &BTreeMap<i16, (usize, usize)>) -> Vec<String> {
    let mut out = Vec::new();
    for t in cat.types.iter().flatten() {
        let (n, hang) = used.get(&t.index).copied().unwrap_or((0, 0));
        let verdict = match (&t.lamp, t.fixture_kind(hang * 2 > n)) {
            (Some(l), Some(k)) => format!(
                "{k} ({}) colour {:.2},{:.2},{:.2} radius {:.3} intensity {:.1}",
                if l.from_pixels { "pixels" } else { "name only" },
                l.color[0], l.color[1], l.color[2], l.radius, l.intensity
            ),
            _ => "prop".to_string(),
        };
        out.push(format!(
            "  scenery {:2}: c{}/s{:<2} {:<26} -> {verdict}; {n} placed ({hang} hanging)",
            t.index, t.collection, t.shape, format!("'{}'", t.name)
        ));
    }
    out
}

/// Contact sheet of the scenery sprites used (or all with `all`): sprite on a checkerboard with
/// a cross at the lit centre for lights, a coloured label band (yellow = light, grey = prop),
/// the type number, verdict and name.
pub fn scenery_sheet(cat: &Catalog, used: &BTreeMap<i16, (usize, usize)>, only_used: bool) -> Vec<u8> {
    use crate::material::draw_text;
    let items: Vec<&Rc<SceneryType>> = cat
        .types
        .iter()
        .flatten()
        .filter(|t| t.sprite.is_some() && (!only_used || used.contains_key(&t.index)))
        .collect();
    let (cols, tile, band) = (8usize, 128usize, 30usize);
    let rows = items.len().div_ceil(cols).max(1);
    let (w, h) = (cols * tile, rows * (tile + band));
    let mut img = vec![0u8; w * h * 4];
    for (i, p) in img.chunks_mut(4).enumerate() {
        let c = if ((i % w) / 8 + (i / w) / 8) % 2 == 0 { 70 } else { 90 };
        p.copy_from_slice(&[c, c, c + 6, 255]);
    }
    for (k, t) in items.iter().enumerate() {
        let (ox, oy) = ((k % cols) * tile, (k / cols) * (tile + band));
        let sp = t.sprite.as_ref().expect("filtered");
        let scale = sp.w.max(sp.h).max(1);
        let fit = |v: usize| v * (tile - 4) / scale;
        let (dw, dh) = (fit(sp.w).max(1), fit(sp.h).max(1));
        let (bx, by) = (ox + (tile - dw) / 2, oy + (tile - dh) / 2);
        for y in 0..dh {
            for x in 0..dw {
                let (sx, sy) = (x * sp.w / dw, y * sp.h / dh);
                let s = &sp.rgba[(sy * sp.w + sx) * 4..][..4];
                if s[3] != 0 {
                    img[((by + y) * w + bx + x) * 4..][..4].copy_from_slice(s);
                }
            }
        }
        let (n, hang) = used.get(&t.index).copied().unwrap_or((0, 0));
        let kind = t.fixture_kind(hang * 2 > n);
        if let Some(l) = &t.lamp {
            let (cx, cy) = (bx + dw / 2, by + (l.y_frac * dh as f32) as usize);
            for d in 0..7usize {
                for (px, py) in [(cx + d, cy), (cx.saturating_sub(d), cy), (cx, cy + d), (cx, cy.saturating_sub(d))] {
                    if px < w && py < h {
                        img[(py * w + px) * 4..][..4].copy_from_slice(&[255, 0, 255, 255]);
                    }
                }
            }
        }
        let band_rgb = if kind.is_some() { [200, 170, 30] } else { [60, 60, 66] };
        for y in 0..band {
            for x in 0..tile {
                img[((oy + tile + y) * w + ox + x) * 4..][..4].copy_from_slice(&[band_rgb[0], band_rgb[1], band_rgb[2], 255]);
            }
        }
        let fg = if kind.is_some() { [0, 0, 0] } else { [230, 230, 230] };
        draw_text(&mut img, w, h, ox + 2, oy + tile + 2, &format!("{} {}", t.index, kind.unwrap_or("prop")), fg);
        let short: String = t.name.chars().take(20).collect();
        draw_text(&mut img, w, h, ox + 2, oy + tile + 11, &short, fg);
        draw_text(&mut img, w, h, ox + 2, oy + tile + 20, &format!("x{n} c{}s{}", t.collection, t.shape), fg);
    }
    encode_png(w, h, &img)
}
