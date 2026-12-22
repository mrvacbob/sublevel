//! Loading `Material.texture` PNGs (see the texture contract in AGENTS.md) into CPU-side layers
//! of one texture array: every layer has the same power-of-two size and a full mip chain,
//! generated here in linear light. No GPU types, so it can be tested.

use std::collections::HashMap;
use std::path::Path;

use sl_map::Level;

use crate::props::PropSprites;

/// Largest layer edge. Bigger textures are box-filtered down to this.
pub const MAX_LAYER_SIZE: u32 = 1024;
const MIN_LAYER_SIZE: u32 = 16;

/// A decoded texture, 8-bit sRGB RGBA, row-major.
#[derive(Debug, Clone)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Textures for one level: a list of images and which image (array layer) each material uses.
#[derive(Debug, Clone, Default)]
pub struct LevelTextures {
    pub images: Vec<Image>,
    /// Glow mask per image (same index as `images`), from the first material naming that
    /// texture with a `glow` path. Single channel: max(r, g, b) times alpha.
    pub glow: Vec<Option<Image>>,
    /// Tangent-space normal map per image (same index as `images`), from the first material
    /// naming that texture with a `normal` path. RGB as in the texture contract.
    pub normal: Vec<Option<Image>>,
    /// Indexed by material id; `None` means flat colour.
    pub material_layer: Vec<Option<u32>>,
    /// Sprites of `Level::props`.
    pub props: PropSprites,
    /// Paths that were named but could not be read or decoded, with the reason.
    pub missing: Vec<(String, String)>,
}

impl LevelTextures {
    /// No textures: every material renders its flat colour.
    pub fn none(level: &Level) -> LevelTextures {
        LevelTextures { material_layer: vec![None; level.materials.len()], ..Default::default() }
    }

    /// Load every material's texture relative to `base_dir` (the level file's directory).
    /// Missing or unreadable files fall back to flat colour and are listed in `missing`.
    pub fn load(level: &Level, base_dir: &Path) -> LevelTextures {
        LevelTextures::load_mapped(level, base_dir, &|p| vec![p.to_string()])
    }

    /// Like [`LevelTextures::load`], but every path named by a material (texture, glow mask,
    /// normal map) is first passed through `map`, which returns candidate paths to try in
    /// order (e.g. the same file name in an alternative texture-set directory, then the
    /// original). Glow masks and normal maps may have any size; they are resampled to the
    /// layer size like the textures.
    pub fn load_mapped(level: &Level, base_dir: &Path, map: &dyn Fn(&str) -> Vec<String>) -> LevelTextures {
        let mut out = LevelTextures::none(level);
        let mut by_path: HashMap<&str, Option<u32>> = HashMap::new();
        let read = |rel: &str| -> Result<Image, String> {
            let mut err = String::from("no candidate path");
            for cand in map(rel) {
                match std::fs::read(base_dir.join(&cand)).map_err(|e| e.to_string()).and_then(|b| decode_png(&b)) {
                    Ok(img) => return Ok(img),
                    Err(e) => err = e,
                }
            }
            Err(err)
        };
        for (m, mat) in level.materials.iter().enumerate() {
            let Some(rel) = mat.texture.as_deref() else { continue };
            let layer = *by_path.entry(rel).or_insert_with(|| match read(rel) {
                Ok(img) => {
                    let mut extra = |p: Option<&str>| {
                        p.and_then(|g| match read(g) {
                            Ok(m) => Some(m),
                            Err(e) => {
                                out.missing.push((g.to_string(), e));
                                None
                            }
                        })
                    };
                    let glow = extra(mat.glow.as_deref());
                    let normal = extra(mat.normal.as_deref());
                    out.images.push(img);
                    out.glow.push(glow);
                    out.normal.push(normal);
                    Some(out.images.len() as u32 - 1)
                }
                Err(e) => {
                    out.missing.push((rel.to_string(), e));
                    None
                }
            });
            out.material_layer[m] = layer;
        }
        out.props = PropSprites::load(level, base_dir, &mut out.missing);
        out
    }

    /// Edge length every layer is resampled to: the largest texture rounded up to a power of
    /// two, clamped to `[16, min(MAX_LAYER_SIZE, max_dim)]`.
    pub fn layer_size(&self, max_dim: u32) -> u32 {
        let biggest = self.images.iter().map(|i| i.width.max(i.height)).max().unwrap_or(1);
        biggest.next_power_of_two().clamp(MIN_LAYER_SIZE, MAX_LAYER_SIZE.min(max_dim).max(MIN_LAYER_SIZE))
    }
}

impl Image {
    /// Whether the image has real translucency (glass, smoke), not just hard cutout edges: more
    /// than 4% of its non-empty texels have alpha strictly between 16 and 240.
    pub fn has_partial_alpha(&self) -> bool {
        let (mut partial, mut covered) = (0usize, 0usize);
        for a in self.rgba.chunks_exact(4).map(|p| p[3]) {
            covered += (a > 0) as usize;
            partial += (16 < a && a < 240) as usize;
        }
        covered > 0 && partial * 25 > covered
    }
}

pub fn decode_png(bytes: &[u8]) -> Result<Image, String> {
    let mut dec = png::Decoder::new(std::io::Cursor::new(bytes));
    dec.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = dec.read_info().map_err(|e| e.to_string())?;
    let mut buf = vec![0; reader.output_buffer_size().ok_or("image too large")?];
    let info = reader.next_frame(&mut buf).map_err(|e| e.to_string())?;
    let (w, h) = (info.width, info.height);
    let src = &buf[..info.buffer_size()];
    let n = (w * h) as usize;
    let mut rgba = Vec::with_capacity(n * 4);
    match info.color_type {
        png::ColorType::Rgba => rgba.extend_from_slice(&src[..n * 4]),
        png::ColorType::Rgb => src.chunks_exact(3).take(n).for_each(|p| rgba.extend_from_slice(&[p[0], p[1], p[2], 255])),
        png::ColorType::GrayscaleAlpha => src.chunks_exact(2).take(n).for_each(|p| rgba.extend_from_slice(&[p[0], p[0], p[0], p[1]])),
        png::ColorType::Grayscale => src.iter().take(n).for_each(|&g| rgba.extend_from_slice(&[g, g, g, 255])),
        png::ColorType::Indexed => return Err("indexed PNG was not expanded".into()),
    }
    if w == 0 || h == 0 {
        return Err("empty image".into());
    }
    Ok(Image { width: w, height: h, rgba })
}

pub(crate) fn srgb_to_linear(c: u8) -> f32 {
    let c = c as f32 / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn linear_to_srgb(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0 + 0.5) as u8
}

/// Mip chain for `img` resampled to `size`x`size`: level 0 first, down to 1x1, each as 8-bit
/// sRGB RGBA. Upscaling is nearest (keeps pixel art crisp; the shader's filter does the
/// antialiasing); downscaling and mips are alpha-weighted box filters in linear light.
pub fn mip_chain(img: &Image, size: u32) -> Vec<Vec<u8>> {
    let lut: Vec<f32> = (0..=255u8).map(srgb_to_linear).collect();
    let texel = |x: u32, y: u32| -> [f32; 4] {
        let i = ((y * img.width + x) * 4) as usize;
        let p = &img.rgba[i..i + 4];
        [lut[p[0] as usize], lut[p[1] as usize], lut[p[2] as usize], p[3] as f32 / 255.0]
    };
    // Level 0 in linear premultiplied form.
    let mut cur: Vec<[f32; 4]> = Vec::with_capacity((size * size) as usize);
    for y in 0..size {
        for x in 0..size {
            let (x0, x1) = span(x, size, img.width);
            let (y0, y1) = span(y, size, img.height);
            let mut acc = [0.0f32; 4];
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let t = texel(sx, sy);
                    acc[0] += t[0] * t[3];
                    acc[1] += t[1] * t[3];
                    acc[2] += t[2] * t[3];
                    acc[3] += t[3];
                }
            }
            let k = 1.0 / ((x1 - x0) * (y1 - y0)) as f32;
            cur.push(acc.map(|v| v * k));
        }
    }
    let encode = |px: &[[f32; 4]]| -> Vec<u8> {
        px.iter()
            .flat_map(|p| {
                let a = p[3];
                let un = |v: f32| if a > 1e-5 { v / a } else { 0.0 };
                [linear_to_srgb(un(p[0])), linear_to_srgb(un(p[1])), linear_to_srgb(un(p[2])), (a.clamp(0.0, 1.0) * 255.0 + 0.5) as u8]
            })
            .collect()
    };
    let mut levels = vec![encode(&cur)];
    let mut s = size;
    while s > 1 {
        let n = s / 2;
        let next: Vec<[f32; 4]> = (0..n * n)
            .map(|i| {
                let (x, y) = ((i % n) * 2, (i / n) * 2);
                let at = |dx: u32, dy: u32| cur[((y + dy) * s + x + dx) as usize];
                let (a, b, c, d) = (at(0, 0), at(1, 0), at(0, 1), at(1, 1));
                std::array::from_fn(|k| (a[k] + b[k] + c[k] + d[k]) * 0.25)
            })
            .collect();
        levels.push(encode(&next));
        cur = next;
        s = n;
    }
    levels
}

/// Mip chain of a glow mask resampled to `size`x`size`, one byte per texel (max(r, g, b) times
/// alpha), nearest upscaling and box-filtered mips like [`mip_chain`].
pub fn mask_chain(img: &Image, size: u32) -> Vec<Vec<u8>> {
    let texel = |x: u32, y: u32| -> f32 {
        let p = &img.rgba[((y * img.width + x) * 4) as usize..][..4];
        p[0].max(p[1]).max(p[2]) as f32 / 255.0 * p[3] as f32 / 255.0
    };
    let mut cur: Vec<f32> = Vec::with_capacity((size * size) as usize);
    for y in 0..size {
        for x in 0..size {
            let (x0, x1) = span(x, size, img.width);
            let (y0, y1) = span(y, size, img.height);
            let mut acc = 0.0;
            for sy in y0..y1 {
                for sx in x0..x1 {
                    acc += texel(sx, sy);
                }
            }
            cur.push(acc / ((x1 - x0) * (y1 - y0)) as f32);
        }
    }
    let encode = |v: &[f32]| v.iter().map(|&m| (m.clamp(0.0, 1.0) * 255.0 + 0.5) as u8).collect::<Vec<u8>>();
    let mut levels = vec![encode(&cur)];
    let mut s = size;
    while s > 1 {
        let n = s / 2;
        let next: Vec<f32> = (0..n * n)
            .map(|i| {
                let (x, y) = ((i % n) * 2, (i / n) * 2);
                let at = |dx: u32, dy: u32| cur[((y + dy) * s + x + dx) as usize];
                (at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1)) * 0.25
            })
            .collect();
        levels.push(encode(&next));
        cur = next;
        s = n;
    }
    levels
}

/// Mip chain of a tangent-space normal map resampled to `size`x`size`, two bytes per texel
/// (x, y as unorm; z is rebuilt in the shader). Vectors are averaged and renormalised per level,
/// so bumps flatten out with distance instead of aliasing.
pub fn normal_chain(img: &Image, size: u32) -> Vec<Vec<u8>> {
    let texel = |x: u32, y: u32| -> [f32; 3] {
        let p = &img.rgba[((y * img.width + x) * 4) as usize..][..4];
        [p[0] as f32 / 127.5 - 1.0, p[1] as f32 / 127.5 - 1.0, p[2] as f32 / 127.5 - 1.0]
    };
    let mut cur: Vec<[f32; 3]> = Vec::with_capacity((size * size) as usize);
    for y in 0..size {
        for x in 0..size {
            let (x0, x1) = span(x, size, img.width);
            let (y0, y1) = span(y, size, img.height);
            let mut acc = [0.0f32; 3];
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let t = texel(sx, sy);
                    for k in 0..3 {
                        acc[k] += t[k];
                    }
                }
            }
            cur.push(acc);
        }
    }
    let encode = |v: &[[f32; 3]]| -> Vec<u8> {
        v.iter()
            .flat_map(|n| {
                let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
                let e = |c: f32| ((c / len * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                [e(n[0]), e(n[1])]
            })
            .collect()
    };
    let mut levels = vec![encode(&cur)];
    let mut s = size;
    while s > 1 {
        let n = s / 2;
        let next: Vec<[f32; 3]> = (0..n * n)
            .map(|i| {
                let (x, y) = ((i % n) * 2, (i / n) * 2);
                let at = |dx: u32, dy: u32| cur[((y + dy) * s + x + dx) as usize];
                let (a, b, c, d) = (at(0, 0), at(1, 0), at(0, 1), at(1, 1));
                std::array::from_fn(|k| a[k] + b[k] + c[k] + d[k])
            })
            .collect();
        levels.push(encode(&next));
        cur = next;
        s = n;
    }
    levels
}

/// Source texel range covered by destination texel `d` of `dst`, at least one texel wide.
fn span(d: u32, dst: u32, src: u32) -> (u32, u32) {
    let a = (d as u64 * src as u64 / dst as u64) as u32;
    let b = (((d + 1) as u64 * src as u64).div_ceil(dst as u64) as u32).max(a + 1).min(src);
    (a.min(src - 1), b)
}
