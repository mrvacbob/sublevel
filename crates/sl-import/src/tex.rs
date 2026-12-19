//! Turns shapes-file bitmaps into upright sRGB RGBA images and PNG bytes.
//!
//! Orientation (see the texture contract in AGENTS.md): a bitmap is first put in image order
//! (column-order storage means stored rows are image columns). The result is then rotated or
//! mirrored so that sampling it with the native uv rules reproduces what the source engine
//! showed. The matching `Surface.offset` conversions live in `convert.rs`.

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
}

/// A shapes file plus a cache of everything rendered from it.
pub struct TextureSource {
    shapes: ShapesFile,
    cache: RefCell<HashMap<TexKey, Result<Rc<Rendered>, String>>>,
}

impl fmt::Debug for TextureSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("TextureSource")
    }
}

impl TextureSource {
    pub fn new(shapes: ShapesFile) -> Rc<TextureSource> {
        Rc::new(TextureSource { shapes, cache: RefCell::new(HashMap::new()) })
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
        let (mut sum, mut n) = ([0f64; 3], 0f64);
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
                if idx == 0 && cut {
                    continue;
                }
                let c = table.get(idx as usize).copied().unwrap_or([0, 0, 0]);
                px[..3].copy_from_slice(&c);
                px[3] = 255;
                for k in 0..3 {
                    sum[k] += srgb_to_linear(c[k]) as f64;
                }
                n += 1.0;
            }
        }
        let average = if n > 0.0 { [(sum[0] / n) as f32, (sum[1] / n) as f32, (sum[2] / n) as f32] } else { [0.2; 3] };
        let name = key.name();
        Ok(Rendered { path: format!("textures/{name}.png"), png: encode_png(w, h, &rgba), name, average, width: w, height: h, rgba })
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
