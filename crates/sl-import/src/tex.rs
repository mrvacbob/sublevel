//! Turns shapes-file bitmaps into upright sRGB RGBA images and PNG bytes.
//!
//! Orientation (see the texture contract in AGENTS.md): a bitmap is first put in image order
//! (column-order storage means stored rows are image columns). The result is then rotated or
//! mirrored so that sampling it with the native uv rules reproduces what the source engine
//! showed. The matching `Surface.offset` conversions live in `convert.rs`.

use crate::glow;
use crate::shapes::ShapesFile;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::rc::Rc;

/// How the image is laid out relative to the stored bitmap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Orient {
    /// Wall image mirrored left-right (only for edges whose u direction disagrees with the source).
    Wall,
    /// Upright wall image, as stored (the normal case).
    WallPlain,
    /// Floor or ceiling: stored bitmaps are sampled transposed, with world +y running down the image.
    Floor,
    /// Landscape: the engine reads stored rows as scanlines, so the image is the transpose of
    /// the wall reading (a 270x512 column-order bitmap becomes 512 wide, 270 tall), and the
    /// stored scanlines run bottom to top, so it is also flipped vertically to come out upright
    /// (checked against upright remakes of the same landscapes: sky at the top, ground below).
    Sky,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TexKey {
    /// Source shape descriptor: clut bits, collection bits, low-level shape index.
    pub desc: u16,
    pub orient: Orient,
    /// Palette index 0 becomes transparent even in non-RLE bitmaps (see-through wall layers).
    pub cutout: bool,
}

impl TexKey {
    pub fn collection(&self) -> usize {
        ((self.desc >> 8) & 31) as usize
    }
    pub fn shape(&self) -> usize {
        (self.desc & 255) as usize
    }
    pub fn clut(&self) -> usize {
        ((self.desc >> 13) & 7) as usize
    }
    /// Material name and file stem. Plain walls keep the bare `tex_c{c}_b{b}` form.
    pub fn name(&self) -> String {
        let mut n = format!("tex_c{}_b{}", self.collection(), self.shape());
        if self.clut() != 0 {
            n += &format!("_k{}", self.clut());
        }
        n += match self.orient {
            Orient::Wall => "_m",
            Orient::WallPlain => "",
            Orient::Floor => "_f",
            Orient::Sky => "_s",
        };
        if self.cutout {
            n += "_t";
        }
        n
    }
}

/// An exported texture.
#[derive(Debug)]
pub struct Rendered {
    pub name: String,
    /// Path relative to the level JSON, e.g. `textures/tex_c17_b5.png`.
    pub path: String,
    pub png: Vec<u8>,
    /// Mean colour of the opaque pixels, linear RGB.
    pub average: [f32; 3],
    pub width: usize,
    pub height: usize,
    /// Unscaled RGBA, row-major (kept for contact sheets).
    pub rgba: Vec<u8>,
    /// Auto-extracted glow mask (lamps, screens), if the texture has a non-trivial one.
    pub glow: Option<Glow>,
    /// Has holes (transparent, or blacked out on a solid surface).
    pub see_through: bool,
    /// What it was rendered from.
    pub key: TexKey,
    /// Bitmap index within the collection (what replacement-texture packs are keyed by).
    pub bitmap: usize,
}

/// A glow mask exported next to its texture as `<name>_glow.png`.
#[derive(Debug)]
pub struct Glow {
    /// Path relative to the level JSON, e.g. `textures/tex_c17_b5_glow.png`.
    pub path: String,
    pub png: Vec<u8>,
    /// 0..255 per texel, same size as the texture.
    pub mask: Vec<u8>,
    /// Share of the texture that is lit screen, and whether it is molten rock (see `glow.rs`).
    pub screen: f32,
    pub molten: bool,
}

/// A shapes file plus a cache of everything rendered from it.
pub struct TextureSource {
    shapes: ShapesFile,
    cache: RefCell<HashMap<TexKey, Result<Rc<Rendered>, String>>>,
    panorama: RefCell<HashMap<u16, bool>>,
    /// Scenery catalogs built from this shapes file, keyed by `m1` (see `scenery.rs`).
    pub(crate) scenery: RefCell<HashMap<bool, Rc<crate::scenery::Catalog>>>,
}

impl fmt::Debug for TextureSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("TextureSource")
    }
}

impl TextureSource {
    pub fn new(shapes: ShapesFile) -> Rc<TextureSource> {
        Rc::new(TextureSource { shapes, cache: RefCell::new(HashMap::new()), panorama: RefCell::new(HashMap::new()), scenery: RefCell::new(HashMap::new()) })
    }

    pub fn shapes(&self) -> &ShapesFile {
        &self.shapes
    }

    /// Whether a shape descriptor names a sky panorama, going by its bitmap: much wider than
    /// tall once upright, where walls and floors are square. Maps sometimes put one on a surface
    /// without marking the surface as sky.
    pub fn is_panorama(&self, desc: u16) -> bool {
        if let Some(&p) = self.panorama.borrow().get(&desc) {
            return p;
        }
        let key = TexKey { desc, orient: Orient::Sky, cutout: false };
        let p = self.shapes.collection(key.collection()).ok().is_some_and(|c| {
            let bm = c.shape_bitmap(key.shape()).and_then(|b| c.bitmap(b).ok());
            // Stored rotated: rows are the panorama's columns.
            bm.is_some_and(|b| b.height >= 256 && b.height * 2 >= b.width * 3)
        });
        self.panorama.borrow_mut().insert(desc, p);
        p
    }

    pub fn get(&self, key: TexKey) -> Result<Rc<Rendered>, String> {
        if let Some(r) = self.cache.borrow().get(&key) {
            return r.clone();
        }
        let r = self.render(key).map(Rc::new);
        self.cache.borrow_mut().insert(key, r.clone());
        r
    }

    fn render(&self, key: TexKey) -> Result<Rendered, String> {
        let coll = self.shapes.collection(key.collection()).map_err(|e| format!("{}: {e}", key.name()))?;
        let err = |m: &str| format!("{}: {m}", key.name());
        let bi = coll.shape_bitmap(key.shape()).ok_or_else(|| err("no such shape or bitmap"))?;
        let bm = coll.bitmap(bi).map_err(|e| format!("{}: {e}", key.name()))?;
        if coll.clut_count == 0 || coll.color_count == 0 {
            return Err(err("collection has no colour table"));
        }
        let clut = if key.clut() < coll.clut_count { key.clut() } else { 0 };
        let table = &coll.colors[clut * coll.color_count..(clut + 1) * coll.color_count];
        let (iw, ih) = (bm.width, bm.height);
        let (w, h) = if matches!(key.orient, Orient::Floor | Orient::Sky) { (ih, iw) } else { (iw, ih) };
        let cut = bm.rle || key.cutout;
        let mut rgba = vec![0u8; w * h * 4];
        let mut keys = vec![false; w * h];
        // Texels of the see-through colour (index 0, when it is one of the usual keys).
        let blue_key = table.first().is_some_and(|&c| is_key(0, c));
        let mut holes = vec![false; w * h];
        for y in 0..h {
            for x in 0..w {
                // Source image coordinates for output pixel (x, y).
                let (sx, sy) = match key.orient {
                    Orient::Wall => (iw - 1 - x, y),
                    Orient::WallPlain => (x, y),
                    Orient::Floor => (iw - 1 - y, x),
                    Orient::Sky => (iw - 1 - y, x),
                };
                let idx = bm.at(sx, sy);
                let px = &mut rgba[(y * w + x) * 4..][..4];
                holes[y * w + x] = idx == 0 && blue_key;
                if idx == 0 && cut {
                    continue;
                }
                let c = table.get(idx as usize).copied().unwrap_or([0, 0, 0]);
                px[..3].copy_from_slice(&c);
                px[3] = 255;
                keys[y * w + x] = is_key(idx as usize, c);
            }
        }
        for i in despill(w, h, &mut rgba, &holes) {
            if cut { rgba[i * 4..i * 4 + 4].fill(0) } else { keys[i] = true }
        }
        clean_keys(w, h, &mut rgba, &keys);
        let see_through = (0..w * h).filter(|&i| holes[i] || rgba[i * 4 + 3] < 128).count() * 50 > w * h;
        let (mut sum, mut n) = ([0f64; 3], 0f64);
        for p in rgba.chunks_exact(4).filter(|p| p[3] == 255) {
            for k in 0..3 {
                sum[k] += srgb_to_linear(p[k]) as f64;
            }
            n += 1.0;
        }
        let average = if n > 0.0 { [(sum[0] / n) as f32, (sum[1] / n) as f32, (sum[2] / n) as f32] } else { [0.2; 3] };
        let name = key.name();
        // Skies are backdrops, never emitters.
        let glow = (key.orient != Orient::Sky).then(|| glow::detect(w, h, &rgba)).flatten().map(|g| {
            let mask = g.mask;
            let px: Vec<u8> = mask.iter().flat_map(|&m| [m, m, m, 255]).collect();
            Glow { path: format!("textures/{name}_glow.png"), png: encode_png(w, h, &px), mask, screen: g.screen, molten: g.molten }
        });
        Ok(Rendered {
            path: format!("textures/{name}.png"),
            png: encode_png(w, h, &rgba),
            name,
            average,
            width: w,
            height: h,
            see_through,
            rgba,
            glow,
            key,
            bitmap: bi,
        })
    }
}

/// Palette entries 0 and 1 of every collection are colour keys (pure blue, or cyan in one file,
/// and magenta), never meant to be seen.
fn is_key(index: usize, c: [u8; 3]) -> bool {
    match index {
        0 => c[2] > 240 && c[0] < 16 && (c[1] < 16 || c[1] > 240),
        1 => c[0] > 240 && c[1] < 16 && c[2] > 240,
        _ => false,
    }
}

/// Remove blue left around the holes of a see-through texture by art that was scaled or smoothed
/// against its blue key. Acts only where that is clearly what happened: a modest share of blue
/// texels, nearly all next to a hole, in a texture that is otherwise not blue. Darker ones take
/// the colour of the art around them; the rest are mostly key, and their indices are returned for
/// the caller to treat as holes.
fn despill(w: usize, h: usize, rgba: &mut [u8], hole: &[bool]) -> Vec<usize> {
    let n = w * h;
    let around = |i: usize, r: isize| {
        let (x, y) = ((i % w) as isize, (i / w) as isize);
        (-r..=r).flat_map(move |dy| {
            (-r..=r).map(move |dx| ((y + dy).rem_euclid(h as isize) as usize) * w + (x + dx).rem_euclid(w as isize) as usize)
        })
    };
    let art = |i: usize| !hole[i] && rgba[i * 4 + 3] >= 128;
    let blue = |i: usize| {
        let [r, g, b] = [rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2]].map(|v| v as u32);
        art(i) && b > 30 && 2 * b > 3 * r && 4 * b > 5 * g
    };
    let mut spill: Vec<bool> = (0..n).map(blue).collect();
    let near: Vec<bool> = (0..n).map(|i| spill[i] && around(i, 2).any(|j| hole[j])).collect();
    let (count, close) = (spill.iter().filter(|&&s| s).count(), near.iter().filter(|&&s| s).count());
    let (mut rest, mut m) = ([0u64; 3], 0usize);
    for i in (0..n).filter(|&i| art(i) && !spill[i]) {
        for c in 0..3 {
            rest[c] += rgba[i * 4 + c] as u64;
        }
        m += 1;
    }
    let total = count + m;
    if count * 100 < total || count * 10 > total * 3 || close * 5 < count * 4 || rest[2] * 6 > rest[0].max(rest[1]) * 7 {
        return Vec::new();
    }
    let gone: Vec<usize> = (0..n).filter(|&i| near[i] && rgba[i * 4 + 2] > 90).collect();
    let mut open = hole.to_vec();
    for &i in &gone {
        open[i] = true;
        spill[i] = false;
    }
    // Grow the surrounding art over the rest, ring by ring.
    loop {
        let mut done = Vec::new();
        for i in (0..n).filter(|&i| spill[i]) {
            let (mut acc, mut k) = ([0u32; 3], 0u32);
            for j in around(i, 1).filter(|&j| !spill[j] && !open[j] && rgba[j * 4 + 3] >= 128) {
                for c in 0..3 {
                    acc[c] += rgba[j * 4 + c] as u32;
                }
                k += 1;
            }
            if k > 0 {
                done.push((i, acc.map(|v| (v / k) as u8)));
            }
        }
        if done.is_empty() {
            break;
        }
        for (i, c) in done {
            rgba[i * 4..i * 4 + 3].copy_from_slice(&c);
            spill[i] = false;
        }
    }
    // Specks with no art next to them are key too.
    (0..n).filter(|&i| spill[i]).chain(gone).collect()
}

/// Replace opaque colour-key texels (`key` true). Strays (specks, border lines) take the colour
/// of the texels around them; larger regions are see-through parts of a texture that is used on
/// a solid surface, and become black: there is nothing behind them. Magenta inside something
/// purple is art (a lamp), and stays.
fn clean_keys(w: usize, h: usize, rgba: &mut [u8], key: &[bool]) {
    let n = w * h;
    let wrap = |x: isize, y: isize| (y.rem_euclid(h as isize) as usize) * w + x.rem_euclid(w as isize) as usize;
    let around = |i: usize, r: isize| {
        let (x, y) = ((i % w) as isize, (i / w) as isize);
        (-r..=r).flat_map(move |dy| (-r..=r).map(move |dx| wrap(x + dx, y + dy)))
    };
    let mut seen = vec![false; n];
    let mut fill = vec![false; n];
    for start in 0..n {
        if !key[start] || seen[start] {
            continue;
        }
        let mut at = vec![start];
        seen[start] = true;
        let mut k = 0;
        let (mut deep, mut ring, mut rn) = (false, [0u32; 3], 0u32);
        while k < at.len() {
            let i = at[k];
            k += 1;
            deep |= around(i, 2).all(|j| key[j]);
            for j in around(i, 1) {
                if key[j] {
                    if !seen[j] {
                        seen[j] = true;
                        at.push(j);
                    }
                } else if rgba[j * 4 + 3] >= 128 {
                    for c in 0..3 {
                        ring[c] += rgba[j * 4 + c] as u32;
                    }
                    rn += 1;
                }
            }
        }
        let magenta = rgba[start * 4] > 128;
        if magenta && rn > 0 && ring[0].min(ring[2]) / rn > ring[1] / rn + 30 {
            continue;
        }
        let stray = rn > 0 && !deep && at.len() * 100 <= n * 3;
        for i in at {
            fill[i] = stray;
            if !stray {
                rgba[i * 4..i * 4 + 3].fill(0);
            }
        }
    }
    // Grow the surroundings inward over the strays.
    while fill.iter().any(|&f| f) {
        let mut done = Vec::new();
        for i in (0..n).filter(|&i| fill[i]) {
            let (mut acc, mut m) = ([0u32; 3], 0u32);
            for j in around(i, 1).filter(|&j| !fill[j] && rgba[j * 4 + 3] >= 128) {
                for c in 0..3 {
                    acc[c] += rgba[j * 4 + c] as u32;
                }
                m += 1;
            }
            if m > 0 {
                done.push((i, acc.map(|v| (v / m) as u8)));
            }
        }
        if done.is_empty() {
            break;
        }
        for (i, c) in done {
            rgba[i * 4..i * 4 + 3].copy_from_slice(&c);
            fill[i] = false;
        }
    }
}

pub fn srgb_to_linear(v: u8) -> f32 {
    let c = v as f32 / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (i, t) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xedb88320 ^ (c >> 1) } else { c >> 1 };
        }
        *t = c;
    }
    !data.iter().fold(!0u32, |c, &b| table[((c ^ b as u32) & 255) as usize] ^ (c >> 8))
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]) {
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    let mut crc_in = kind.to_vec();
    crc_in.extend_from_slice(body);
    out.extend_from_slice(&crc_in);
    out.extend_from_slice(&crc32(&crc_in).to_be_bytes());
}

/// 8-bit RGBA PNG using uncompressed deflate blocks (the images are tiny).
pub fn encode_png(width: usize, height: usize, rgba: &[u8]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(height * (width * 4 + 1));
    for row in rgba.chunks(width * 4) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let mut z = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65535).collect();
    for (i, b) in blocks.iter().enumerate() {
        z.push((i + 1 == blocks.len()) as u8);
        z.extend_from_slice(&(b.len() as u16).to_le_bytes());
        z.extend_from_slice(&(!(b.len() as u16)).to_le_bytes());
        z.extend_from_slice(b);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &x in &raw {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    z.extend_from_slice(&((b << 16) | a).to_be_bytes());

    let mut out = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &z);
    chunk(&mut out, b"IEND", &[]);
    out
}

/// Compressed 8-bit RGBA PNG (for the larger enhanced textures).
pub fn encode_png_z(width: usize, height: usize, rgba: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, width as u32, height as u32);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_compression(png::Compression::Fast);
        match enc.write_header().and_then(|mut w| w.write_image_data(rgba)) {
            Ok(()) => {}
            Err(_) => return encode_png(width, height, rgba),
        }
    }
    out
}

/// Decode a PNG (any colour type, 8 or 16 bit) to RGBA8. Errors are returned, never panics.
pub fn decode_png(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    let mut dec = png::Decoder::new(std::io::Cursor::new(bytes));
    dec.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = dec.read_info().map_err(|e| e.to_string())?;
    let (iw, ih) = (reader.info().width, reader.info().height);
    if iw.max(ih) > 16384 {
        return Err(format!("image too large ({iw}x{ih})"));
    }
    let size = reader.output_buffer_size().ok_or("image too large")?;
    if size > 512 << 20 {
        return Err("image too large".into());
    }
    let mut buf = vec![0; size];
    let info = reader.next_frame(&mut buf).map_err(|e| e.to_string())?;
    let (w, h) = (info.width as usize, info.height as usize);
    if w == 0 || h == 0 {
        return Err("empty image".into());
    }
    let n = w * h;
    let src = &buf[..info.buffer_size()];
    let mut rgba = Vec::with_capacity(n * 4);
    match info.color_type {
        png::ColorType::Rgba => rgba.extend_from_slice(src.get(..n * 4).ok_or("short image data")?),
        png::ColorType::Rgb => src.chunks_exact(3).take(n).for_each(|p| rgba.extend_from_slice(&[p[0], p[1], p[2], 255])),
        png::ColorType::GrayscaleAlpha => src.chunks_exact(2).take(n).for_each(|p| rgba.extend_from_slice(&[p[0], p[0], p[0], p[1]])),
        png::ColorType::Grayscale => src.iter().take(n).for_each(|&g| rgba.extend_from_slice(&[g, g, g, 255])),
        png::ColorType::Indexed => return Err("indexed PNG was not expanded".into()),
    }
    if rgba.len() != n * 4 {
        return Err("short image data".into());
    }
    Ok((w, h, rgba))
}

/// Glow review sheet: pairs of tiles (texture, then its glow mask drawn as white over the texture
/// darkened to 25%), `cell` pixels each, `pairs` pairs per row. Textures with no mask show only
/// the darkened texture in the second tile, so rejected bright textures can be checked too.
pub fn glow_sheet(items: &[Rc<Rendered>], pairs: usize, cell: usize) -> Vec<u8> {
    let cols = pairs * 2;
    let rows = items.len().div_ceil(pairs).max(1);
    let (w, h) = (cols * cell, rows * cell);
    let mut img = vec![0u8; w * h * 4];
    for px in img.chunks_mut(4) {
        px.copy_from_slice(&[40, 0, 40, 255]);
    }
    for (i, t) in items.iter().enumerate() {
        let (ox, oy) = ((i % pairs) * 2 * cell, (i / pairs) * cell);
        let scale = t.width.max(t.height).max(1);
        for y in 0..cell {
            for x in 0..cell {
                let (sx, sy) = (x * scale / cell, y * scale / cell);
                if sx >= t.width || sy >= t.height {
                    continue;
                }
                let k = sy * t.width + sx;
                let s = &t.rgba[k * 4..][..4];
                if s[3] == 0 {
                    continue;
                }
                img[((oy + y) * w + ox + x) * 4..][..4].copy_from_slice(s);
                let lit = t.glow.as_ref().is_some_and(|g| g.mask[k] != 0);
                let d = if lit { [255, 255, 255, 255] } else { [s[0] / 4, s[1] / 4, s[2] / 4, 255] };
                img[((oy + y) * w + ox + cell + x) * 4..][..4].copy_from_slice(&d);
            }
        }
    }
    encode_png(w, h, &img)
}

/// Pack textures into one grid image (for a human to eyeball), `cell` pixels per tile.
pub fn contact_sheet(items: &[Rc<Rendered>], cols: usize, cell: usize) -> Vec<u8> {
    let rows = items.len().div_ceil(cols).max(1);
    let (w, h) = (cols * cell, rows * cell);
    let mut img = vec![0u8; w * h * 4];
    for px in img.chunks_mut(4) {
        px.copy_from_slice(&[255, 0, 255, 255]); // magenta shows transparency
    }
    for (i, t) in items.iter().enumerate() {
        let (ox, oy) = ((i % cols) * cell, (i / cols) * cell);
        for y in 0..cell.min(t.height * cell / t.width.max(1)) {
            for x in 0..cell {
                let (sx, sy) = (x * t.width / cell, y * t.width / cell);
                if sy >= t.height {
                    continue;
                }
                let s = &t.rgba[(sy * t.width + sx) * 4..][..4];
                if s[3] != 0 {
                    img[((oy + y) * w + ox + x) * 4..][..4].copy_from_slice(s);
                }
            }
        }
    }
    encode_png(w, h, &img)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Blue left between brown art and a hole goes away; a texture that is blue by design stays.
    #[test]
    fn despill_removes_blue_fringes_but_not_blue_art() {
        let (w, h) = (16, 16);
        let hole: Vec<bool> = (0..w * h).map(|i| i % w < 4).collect();
        let paint = |fringe_to: usize| -> Vec<u8> {
            (0..w * h)
                .flat_map(|i| match i % w {
                    x if x < 4 => [0, 0, 0, 0],
                    x if x == 4 && i / w < fringe_to => [28, 88, 150, 255],
                    x if x == 5 && i / w < fringe_to => [20, 24, 60, 255],
                    _ if fringe_to > h => [28, 88, 150, 255],
                    _ => [120, 70, 60, 255],
                })
                .collect()
        };
        let mut px = paint(h);
        let gone = despill(w, h, &mut px, &hole);
        assert_eq!(gone.len(), h, "the bright column is key");
        assert_eq!(px[5 * 4..5 * 4 + 3], [120, 70, 60], "the dark column takes the art's colour");
        let mut blue = paint(h + 1);
        let before = blue.clone();
        assert!(despill(w, h, &mut blue, &hole).is_empty() && blue == before);
    }
}
