//! Alternative texture set from a replacement-texture plugin the user has on disk (for
//! comparison only): an extracted plugin directory with MML files whose `<texture coll=..
//! bitmap=.. [clut=..] normal_image=.. [offset_image=..] [glow_image=..]>` entries map a
//! collection bitmap to a colour image, an optional normal ("offset") map and an optional glow
//! image, paths relative to the MML file's directory.
//!
//! Each exported texture whose bitmap has a replacement is written to `textures_remake/` under
//! the same name, rotated / mirrored like the original export (normal vectors rotated with it),
//! scaled down to at most [`MAX_SIZE`] texels. Untrusted input: every read is checked and
//! problems are reported, never panicked on.

use crate::enhance::{downsample, Img};
use crate::tex::{decode_png, Orient, TexKey};
use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};

/// Longest edge of a written remake texture, so it shares the renderer's 512 layer size.
pub const MAX_SIZE: usize = 512;
/// Largest replacement image accepted (either edge), and largest MML file read.
const MAX_INPUT: usize = 4096;
const MAX_MML_BYTES: u64 = 16 << 20;

/// `rel` (from an MML file in `base`) as a path inside the plugin directory `root`: refused if
/// absolute or climbing with `..`, or if links resolve it outside `root`. Missing files give
/// `None` too, which callers treat as "no image".
fn inside(root: &Path, base: &Path, rel: &str) -> Option<PathBuf> {
    let rel = Path::new(rel);
    if !rel.components().all(|c| matches!(c, Component::Normal(_) | Component::CurDir)) {
        return None;
    }
    let p = base.join(rel).canonicalize().ok()?;
    p.starts_with(root).then_some(p)
}

#[derive(Debug, Clone, Default)]
pub struct Entry {
    pub clut: Option<i32>,
    pub color: Option<PathBuf>,
    pub normal: Option<PathBuf>,
    pub glow: Option<PathBuf>,
}

/// Parsed plugin: (collection, bitmap) -> entries (one per clut variant).
#[derive(Debug, Default)]
pub struct Plugin {
    pub entries: HashMap<(u32, u32), Vec<Entry>>,
}

fn attrs(tag: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let b = tag.as_bytes();
    let mut i = 0;
    while i < b.len() {
        while i < b.len() && !(b[i].is_ascii_alphanumeric() || b[i] == b'_') {
            i += 1;
        }
        let s = i;
        while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
            i += 1;
        }
        let name = &tag[s..i];
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < b.len() && b[i] == b'=' {
            i += 1;
            while i < b.len() && b[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < b.len() && (b[i] == b'"' || b[i] == b'\'') {
                let q = b[i];
                i += 1;
                let vs = i;
                while i < b.len() && b[i] != q {
                    i += 1;
                }
                out.insert(name.to_ascii_lowercase(), tag[vs..i.min(b.len())].to_string());
                i += 1;
            }
        }
    }
    out
}

impl Plugin {
    /// Read every `.mml` file in `dir` or up to two levels below it.
    pub fn load(dir: &Path) -> Result<Plugin, String> {
        let root = dir.canonicalize().map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut files = Vec::new();
        let mut dirs = vec![(root.clone(), 0)];
        while let Some((d, depth)) = dirs.pop() {
            for e in std::fs::read_dir(&d).map_err(|e| format!("{}: {e}", d.display()))?.flatten() {
                let p = e.path();
                if p.is_dir() {
                    if depth < 2 {
                        dirs.push((p, depth + 1));
                    }
                } else if p.extension().is_some_and(|x| x.eq_ignore_ascii_case("mml")) {
                    files.push((p, d.clone()));
                }
            }
        }
        files.sort();
        let mut plugin = Plugin::default();
        for (f, base) in files {
            if std::fs::metadata(&f).map_err(|e| format!("{}: {e}", f.display()))?.len() > MAX_MML_BYTES {
                return Err(format!("{}: MML file too large", f.display()));
            }
            let text = std::fs::read(&f).map_err(|e| format!("{}: {e}", f.display()))?;
            let text = String::from_utf8_lossy(&text);
            let mut rest: &str = &text;
            while let Some(p) = rest.find("<texture") {
                let after = &rest[p + 8..];
                let end = after.find('>').unwrap_or(after.len());
                let a = attrs(&after[..end]);
                rest = &after[end..];
                let (Some(c), Some(b)) = (a.get("coll").and_then(|v| v.parse().ok()), a.get("bitmap").and_then(|v| v.parse().ok())) else {
                    continue;
                };
                let path = |k: &str| a.get(k).filter(|v| !v.is_empty()).and_then(|v| inside(&root, &base, &v.replace('\\', "/")));
                let entry = Entry {
                    clut: a.get("clut").and_then(|v| v.parse().ok()).filter(|&c: &i32| c >= 0),
                    color: path("normal_image"),
                    normal: path("offset_image"),
                    glow: path("glow_image"),
                };
                plugin.entries.entry((c, b)).or_default().push(entry);
            }
        }
        Ok(plugin)
    }

    /// Entry for collection `c`, bitmap `b`, colour table `clut`: an exact clut match, else one
    /// that applies to every clut.
    pub fn find(&self, c: u32, b: u32, clut: usize) -> Option<&Entry> {
        let v = self.entries.get(&(c, b))?;
        v.iter().find(|e| e.clut == Some(clut as i32)).or_else(|| v.iter().find(|e| e.clut.is_none()))
    }
}

fn load_img(p: &Path) -> Result<Img, String> {
    let bytes = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let (w, h, rgba) = decode_png(&bytes).map_err(|e| format!("{}: {e}", p.display()))?;
    if w.max(h) > MAX_INPUT {
        return Err(format!("{}: {w}x{h} is larger than {MAX_INPUT}", p.display()));
    }
    Ok(Img::from_rgba8(w, h, &rgba))
}

/// Scale down by powers of two until the longest edge is at most `MAX_SIZE`.
fn fit(mut img: Img, normal: bool) -> Img {
    while img.w.max(img.h) > MAX_SIZE {
        if img.w % 2 == 1 || img.h % 2 == 1 {
            // Odd edge: drop the last column / row so the halving stays exact.
            let (w, h) = (img.w & !1, img.h & !1);
            if w == 0 || h == 0 {
                break;
            }
            img = Img { w, h, px: (0..w * h).map(|i| img.px[(i / w) * img.w + i % w]).collect() };
        }
        img = if normal { downsample_plain(&img) } else { downsample(&img, 2) };
    }
    img
}

fn downsample_plain(img: &Img) -> Img {
    let (w, h) = (img.w / 2, img.h / 2);
    let mut px = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0f32; 4];
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let p = img.px[(2 * y + dy) * img.w + 2 * x + dx];
                for k in 0..4 {
                    acc[k] += p[k] * 0.25;
                }
            }
            px.push(acc);
        }
    }
    Img { w, h, px }
}

/// Image laid out like the original export for orientation `o` (replacements are drawn
/// upright, like the plain wall export). For normal maps the xy components are rotated too.
pub fn orient(img: &Img, o: Orient, normal: bool) -> Img {
    let (w, h) = (img.w, img.h);
    match o {
        Orient::WallPlain | Orient::Sky => img.clone(),
        Orient::Wall => {
            let mut out = img.clone();
            for y in 0..h {
                for x in 0..w {
                    let mut p = img.px[y * w + (w - 1 - x)];
                    if normal {
                        p[0] = 1.0 - p[0];
                    }
                    out.px[y * w + x] = p;
                }
            }
            out
        }
        Orient::Floor => {
            // out(x, y) = in(w - 1 - y, x); out is h wide, w tall.
            let mut px = Vec::with_capacity(w * h);
            for y in 0..w {
                for x in 0..h {
                    let mut p = img.px[x * w + (w - 1 - y)];
                    if normal {
                        // Image-down coordinates: n_out = (n_in.yd, -n_in.x); green is up.
                        let (nx, nyd) = (p[0] * 2.0 - 1.0, -(p[1] * 2.0 - 1.0));
                        let (ox, oyd) = (nyd, -nx);
                        p[0] = ox * 0.5 + 0.5;
                        p[1] = -oyd * 0.5 + 0.5;
                    }
                    px.push(p);
                }
            }
            Img { w: h, h: w, px }
        }
    }
}

/// One remake texture, ready to write.
#[derive(Debug)]
pub struct Built {
    pub w: usize,
    pub h: usize,
    pub rgba: Vec<u8>,
    /// Normal map (RGBA8, same size), if the plugin had one.
    pub normal: Option<Vec<u8>>,
    /// Glow mask (0..255 per texel, same size), if the plugin had one.
    pub glow: Option<Vec<u8>>,
}

/// Build the remake version of one exported texture, or `Ok(None)` if the plugin has no
/// replacement for its bitmap. `orig` is the original export (w, h, RGBA8), used for cutout
/// alpha when the replacement has none.
pub fn build(plugin: &Plugin, key: TexKey, bitmap: usize, orig: (usize, usize, &[u8])) -> Result<Option<Built>, String> {
    let Some(e) = plugin.find(key.collection() as u32, bitmap as u32, key.clut()) else { return Ok(None) };
    let Some(cp) = &e.color else { return Ok(None) };
    let color = orient(&fit(load_img(cp)?, false), key.orient, false);
    let (w, h) = (color.w, color.h);
    let mut rgba = color.to_rgba8();
    let has_alpha = rgba.chunks_exact(4).any(|p| p[3] < 250);
    let (ow, oh, oa) = orig;
    let cut = key.cutout || oa.chunks_exact(4).any(|p| p[3] < 128);
    if cut && !has_alpha && ow > 0 && oh > 0 {
        for y in 0..h {
            for x in 0..w {
                let (sx, sy) = (x * ow / w, y * oh / h);
                rgba[(y * w + x) * 4 + 3] = oa.get((sy * ow + sx) * 4 + 3).copied().unwrap_or(255);
            }
        }
    }
    let resized = |img: Img| -> Img {
        if img.w == w && img.h == h {
            return img;
        }
        let px = (0..w * h).map(|i| img.px[((i / w) * img.h / h) * img.w + (i % w) * img.w / w]).collect();
        Img { w, h, px }
    };
    let normal = e.normal.as_ref().and_then(|p| load_img(p).ok()).map(|i| resized(orient(&fit(i, true), key.orient, true)).to_rgba8());
    let glow = e.glow.as_ref().and_then(|p| load_img(p).ok()).map(|i| {
        resized(orient(&fit(i, false), key.orient, false))
            .px
            .iter()
            .map(|q| (q[0].max(q[1]).max(q[2]) * q[3] * 255.0 + 0.5).min(255.0) as u8)
            .collect()
    });
    Ok(Some(Built { w, h, rgba, normal, glow }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rotating a normal map for a floor export matches rotating the height field: a ramp rising
    /// to the right in the upright image rises up the image after the floor rotation
    /// (out(x, y) = in(w - 1 - y, x)), so its normal tilts down the image (green below 0.5).
    #[test]
    fn floor_orientation_rotates_normals_and_mml_attrs_parse() {
        let n = [0.25f32, 0.5, 0.9, 1.0];
        let img = Img { w: 4, h: 2, px: vec![n; 8] };
        let f = orient(&img, Orient::Floor, true);
        assert_eq!((f.w, f.h), (2, 4));
        let p = f.px[0];
        assert!((p[0] - 0.5).abs() < 1e-5 && p[1] < 0.3, "{p:?}");
        let a = attrs(r#" coll="17" bitmap='3' normal_image="XBLA/a b.png" "#);
        assert_eq!(a["coll"], "17");
        assert_eq!(a["bitmap"], "3");
        assert_eq!(a["normal_image"], "XBLA/a b.png");
    }

    /// Image paths in a pack may not leave the pack directory.
    #[test]
    fn pack_paths_stay_inside_the_pack() {
        let tmp = std::env::temp_dir().join(format!("sl_remake_test_{}", std::process::id()));
        let pack = tmp.join("pack");
        std::fs::create_dir_all(&pack).unwrap();
        std::fs::write(tmp.join("outside.png"), b"x").unwrap();
        std::fs::write(pack.join("in.png"), b"x").unwrap();
        let mml = format!(
            r#"<texture coll="1" bitmap="1" normal_image="in.png"/><texture coll="1" bitmap="2" normal_image="../outside.png"/><texture coll="1" bitmap="3" normal_image="{}"/>"#,
            tmp.join("outside.png").display()
        );
        std::fs::write(pack.join("a.mml"), mml).unwrap();
        let p = Plugin::load(&pack).unwrap();
        assert!(p.find(1, 1, 0).unwrap().color.is_some());
        assert!(p.find(1, 2, 0).unwrap().color.is_none());
        assert!(p.find(1, 3, 0).unwrap().color.is_none());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
