//! Which texels of a texture give off light, judged from the image alone. Three detectors, each
//! writing a graded mask (0..255), merged by maximum:
//! - lamps: compact blobs of near-white or strongly saturated bright texels that stand out from
//!   what surrounds them (tubes, discs, rings, lit windows, rows of small indicator lights);
//! - screens: near-black rectangles with saturated "ink" on them (terminals, readouts): the ink
//!   glows, the glass doesn't;
//! - molten rock: a texture mostly made of dark red to yellow heat colours, glowing by heat.
//!
//! Bright paint, snow, marble, white plastic and hazard stripes are what this has to refuse:
//! their bright regions are ragged, drawn as diagonal stripes, or barely brighter than their
//! surroundings. Indexing wraps, since textures tile.

/// Result of [`detect`].
#[derive(Debug, Clone)]
pub struct Glow {
    /// 0..255 per texel.
    pub mask: Vec<u8>,
    /// Share of the texture covered by lit screens (glass and ink).
    pub screen: f32,
    /// The whole texture is molten rock.
    pub molten: bool,
}

#[derive(Clone, Copy, Default)]
struct Texel {
    v: f32,
    sat: f32,
    hue: f32,
    luma: f32,
    opaque: bool,
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Glow mask for a `w`x`h` sRGB RGBA texture, or `None` when nothing in it reads as a light.
pub fn detect(w: usize, h: usize, rgba: &[u8]) -> Option<Glow> {
    let n = w * h;
    if n == 0 || rgba.len() < n * 4 {
        return None;
    }
    let px: Vec<Texel> = rgba
        .chunks_exact(4)
        .take(n)
        .map(|p| {
            let (hue, sat, v) = crate::material::hsv(p);
            let luma = (0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32) / 255.0;
            Texel { v, sat, hue, luma, opaque: p[3] >= 128 }
        })
        .collect();
    if let Some(mask) = molten(&px, rgba) {
        return Some(Glow { mask, screen: 0.0, molten: true });
    }
    let mut mask = vec![0u8; n];
    let screen = screens(w, h, &px, &mut mask);
    lamps(w, h, &px, &mut mask);
    mask.iter().any(|&m| m > 0).then_some(Glow { mask, screen, molten: false })
}

/// Lava: most texels on the black-body ramp, with both dark crust and orange / yellow heat.
fn molten(px: &[Texel], rgba: &[u8]) -> Option<Vec<u8>> {
    let share = |f: &dyn Fn(usize, &Texel) -> bool| px.iter().enumerate().filter(|(i, t)| t.opaque && f(*i, t)).count() as f32 / px.len() as f32;
    let warm = |t: &Texel| t.hue < 62.0 && t.sat > 0.75;
    let orange = share(&|i, t| warm(t) && t.v > 0.85 && rgba[i * 4 + 1] > 76);
    let crust = share(&|_, t| t.hue < 25.0 && t.sat > 0.75 && (0.08..0.7).contains(&t.v));
    let red = share(&|_, t| t.hue < 12.0 && t.sat > 0.85 && t.v > 0.6);
    if orange < 0.06 || crust < 0.1 || red < 0.04 || share(&|_, t| warm(t)) < 0.6 {
        return None;
    }
    Some(
        px.iter()
            .zip(rgba.chunks_exact(4))
            .map(|(t, p)| {
                let heat = (0.5 * p[0] as f32 + 0.7 * p[1] as f32) / 255.0;
                if t.opaque && (t.sat > 0.6 || (t.v > 0.9 && t.hue < 70.0)) { (smoothstep(0.3, 0.85, heat) * 255.0) as u8 } else { 0 }
            })
            .collect(),
    )
}

/// A connected region, in unwrapped coordinates relative to its first texel.
struct Region {
    /// (texel index, x, y)
    at: Vec<(usize, i32, i32)>,
}

struct Shape {
    x0: i32,
    y0: i32,
    w: usize,
    h: usize,
    /// Texels plus enclosed holes.
    filled: usize,
    /// Convex hull area.
    hull: f32,
    /// Ratio of the principal axes' variances, and the major axis' angle in degrees (0..90).
    elong: f32,
    angle: f32,
}

impl Region {
    /// Flood fill from `start` over texels where `ok(from, to)`; `seen` marks visited texels.
    fn grow(w: usize, h: usize, start: usize, seen: &mut [bool], ok: impl Fn(usize, usize) -> bool) -> Region {
        let mut at = vec![(start, 0, 0)];
        seen[start] = true;
        let mut k = 0;
        while k < at.len() {
            let (i, ox, oy) = at[k];
            k += 1;
            let (x, y) = (i % w, i / w);
            for (nx, ny, dx, dy) in [(x + 1, y, 1, 0), (x + w - 1, y, -1, 0), (x, y + 1, 0, 1), (x, y + h - 1, 0, -1)] {
                let j = (ny % h) * w + nx % w;
                if !seen[j] && ok(i, j) {
                    seen[j] = true;
                    at.push((j, ox + dx, oy + dy));
                }
            }
        }
        Region { at }
    }

    fn shape(&self) -> Shape {
        let (mut x0, mut x1, mut y0, mut y1) = (0, 0, 0, 0);
        for &(_, x, y) in &self.at {
            (x0, x1, y0, y1) = (x0.min(x), x1.max(x), y0.min(y), y1.max(y));
        }
        let (w, h) = ((x1 - x0 + 1) as usize, (y1 - y0 + 1) as usize);
        // Holes: whatever a flood from outside (one texel of margin) can't reach.
        let (gw, gh) = (w + 2, h + 2);
        // A thin blob can wind around the wrapped texture many times; unrolled, its box is then
        // far larger than the texture. No lamp or screen does that: report a hopeless shape.
        if gw * gh > 64 * (self.at.len() + 1024) {
            return Shape { x0, y0, w, h, filled: self.at.len(), hull: (w * h) as f32, elong: 1.0, angle: 0.0 };
        }
        let mut grid = vec![false; gw * gh];
        for &(_, x, y) in &self.at {
            grid[((y - y0) as usize + 1) * gw + (x - x0) as usize + 1] = true;
        }
        let mut stack = vec![0usize];
        grid[0] = true;
        let mut outside = 1;
        while let Some(i) = stack.pop() {
            let (x, y) = (i % gw, i / gw);
            let mut push = |j: usize| {
                if !grid[j] {
                    grid[j] = true;
                    outside += 1;
                    stack.push(j);
                }
            };
            if x > 0 {
                push(i - 1);
            }
            if x + 1 < gw {
                push(i + 1);
            }
            if y > 0 {
                push(i - gw);
            }
            if y + 1 < gh {
                push(i + gw);
            }
        }
        // Convex hull over texel corners (monotone chain); the row extremes are enough.
        let mut ext = vec![(i32::MAX, i32::MIN); h];
        for &(_, x, y) in &self.at {
            let e = &mut ext[(y - y0) as usize];
            *e = (e.0.min(x), e.1.max(x + 1));
        }
        let mut pts: Vec<(i64, i64)> = Vec::with_capacity(4 * h);
        for (i, &(a, b)) in ext.iter().enumerate() {
            if a <= b {
                for (x, y) in [(a, i as i32), (a, i as i32 + 1), (b, i as i32), (b, i as i32 + 1)] {
                    pts.push((x as i64, y as i64));
                }
            }
        }
        pts.sort_unstable();
        pts.dedup();
        let cross = |o: (i64, i64), a: (i64, i64), b: (i64, i64)| (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0);
        let chain = |it: &mut dyn Iterator<Item = (i64, i64)>| {
            let mut c: Vec<(i64, i64)> = Vec::new();
            for p in it {
                while c.len() >= 2 && cross(c[c.len() - 2], c[c.len() - 1], p) <= 0 {
                    c.pop();
                }
                c.push(p);
            }
            c.pop();
            c
        };
        let mut poly = chain(&mut pts.iter().copied());
        poly.extend(chain(&mut pts.iter().rev().copied()));
        let hull = (0..poly.len()).map(|i| (poly[i], poly[(i + 1) % poly.len()])).map(|(a, b)| a.0 * b.1 - a.1 * b.0).sum::<i64>().abs() as f32 * 0.5;
        // Second moments.
        let m = self.at.len() as f32;
        let (cx, cy) = self.centre();
        let (mut xx, mut yy, mut xy) = (0.0f32, 0.0f32, 0.0f32);
        for &(_, x, y) in &self.at {
            let (dx, dy) = (x as f32 - cx, y as f32 - cy);
            xx += dx * dx / m;
            yy += dy * dy / m;
            xy += dx * dy / m;
        }
        let d = ((xx - yy).powi(2) + 4.0 * xy * xy).sqrt();
        Shape {
            x0,
            y0,
            w,
            h,
            filled: gw * gh - outside,
            hull,
            elong: (xx + yy + d + 0.1) / (xx + yy - d + 0.1).max(0.05),
            angle: (0.5 * (2.0 * xy).atan2(xx - yy)).to_degrees().abs(),
        }
    }

    fn centre(&self) -> (f32, f32) {
        let m = self.at.len() as f32;
        (self.at.iter().map(|a| a.1 as f32).sum::<f32>() / m, self.at.iter().map(|a| a.2 as f32).sum::<f32>() / m)
    }
}

/// Morphological open with an `r`x`r` square (wrapping): drops specks and bridges thinner than `r`.
fn open(w: usize, h: usize, m: &[bool], r: usize) -> Vec<bool> {
    let at = |m: &[bool], x: usize, y: usize| m[(y % h) * w + x % w];
    let eroded: Vec<bool> = (0..w * h).map(|i| (0..r * r).all(|k| at(m, i % w + k % r, i / w + k / r))).collect();
    // `w * r` keeps the subtraction positive for textures narrower than `r`.
    (0..w * h).map(|i| (0..r * r).any(|k| at(&eroded, i % w + w * r - k % r, i / w + h * r - k / r))).collect()
}

/// Lit readouts: writes the ink into `mask`, returns the share of the texture that is screen.
fn screens(w: usize, h: usize, px: &[Texel], mask: &mut [u8]) -> f32 {
    let n = w * h;
    let dark = |t: &Texel| t.v < 0.17;
    let ink = |t: &Texel| t.sat > 0.55 && t.v > 0.2;
    let cand: Vec<bool> = px.iter().map(|t| t.opaque && (dark(t) || ink(t))).collect();
    let cand = open(w, h, &cand, 3);
    let mut seen = vec![false; n];
    let mut total = 0;
    for start in 0..n {
        if !cand[start] || seen[start] {
            continue;
        }
        let r = Region::grow(w, h, start, &mut seen, |_, j| cand[j]);
        let size = r.at.len();
        if size * 100 < n || size * 2 > n {
            continue;
        }
        let s = r.shape();
        let nd = r.at.iter().filter(|a| dark(&px[a.0])).count();
        // Ink that is well inside the glass: a painted strip next to a shadow gap doesn't count.
        let bright: Vec<_> = r.at.iter().filter(|a| px[a.0].sat > 0.6 && px[a.0].v > 0.4).collect();
        let inner = bright.iter().filter(|a| {
            let (x, y) = (a.1 - s.x0, a.2 - s.y0);
            x > 0 && y > 0 && x + 1 < s.w as i32 && y + 1 < s.h as i32
        });
        let inner = inner.count();
        let boxy = s.filled as f32 / (s.w * s.h) as f32;
        let vivid = bright.iter().filter(|a| px[a.0].v > 0.6).count();
        if vivid * 100 < size || striped(w, h, px, &r, &s) {
            continue;
        }
        if s.w < 8 || s.h < 6 || boxy < 0.72 || size * 10 < s.filled * 6 || nd * 5 < size * 2 || inner * 100 < size * 2 || inner * 10 < bright.len() * 8 {
            continue;
        }
        total += size;
        for &(i, _, _) in &r.at {
            let g = smoothstep(0.2, 0.55, px[i].v) * smoothstep(0.4, 0.65, px[i].sat);
            mask[i] = mask[i].max((g * 255.0) as u8);
        }
    }
    total as f32 / n as f32
}

/// Whether the ink in a dark region is hazard stripes (several parallel slanted pieces), wiring
/// (a piece meandering right across) or one big painted area, rather than writing and gauges.
fn striped(w: usize, h: usize, px: &[Texel], glass: &Region, s: &Shape) -> bool {
    let mut seen = vec![true; w * h];
    for a in &glass.at {
        seen[a.0] = !(px[a.0].sat > 0.55 && px[a.0].v > 0.35);
    }
    let ink: Vec<bool> = seen.iter().map(|&v| !v).collect();
    let (mut slanted, mut slanted_n, mut all) = (0usize, 0, 0usize);
    for &(i, _, _) in &glass.at {
        if seen[i] {
            continue;
        }
        let r = Region::grow(w, h, i, &mut seen, |_, j| ink[j]);
        let t = r.shape();
        all += r.at.len();
        if r.at.len() * 4 > glass.at.len() {
            return true; // a painted panel with shadows on it
        }
        if r.at.len() >= 12 && t.elong > 1.6 && (20.0..70.0).contains(&t.angle) {
            slanted += r.at.len();
            slanted_n += 1;
        }
        let across = t.h * 20 >= s.h * 17 || t.w * 20 >= s.w * 17;
        if across && t.w.min(t.h) >= 6 && t.filled * 2 < t.w * t.h {
            return true;
        }
    }
    slanted_n >= 2 && slanted * 5 > all * 2
}

/// An arc or ring (switch surrounds are often broken rings): every texel at nearly the same
/// distance from a centre fitted by least squares, over at least a quarter turn.
fn is_arc(r: &Region) -> bool {
    let m = r.at.len() as f32;
    if r.at.len() < 16 {
        return false;
    }
    let (cx, cy) = r.centre();
    let (mut suu, mut svv, mut suv, mut a, mut b) = (0f32, 0f32, 0f32, 0f32, 0f32);
    for &(_, x, y) in &r.at {
        let (u, v) = (x as f32 - cx, y as f32 - cy);
        let q = u * u + v * v;
        suu += u * u;
        svv += v * v;
        suv += u * v;
        a += u * q * 0.5;
        b += v * q * 0.5;
    }
    let det = suu * svv - suv * suv;
    if det < 1e-3 {
        return false;
    }
    let (uc, vc) = ((a * svv - b * suv) / det, (b * suu - a * suv) / det);
    let rad = (uc * uc + vc * vc + (suu + svv) / m).sqrt();
    let mut var = 0.0;
    let mut sectors = 0u32;
    for &(_, x, y) in &r.at {
        let (u, v) = (x as f32 - cx - uc, y as f32 - cy - vc);
        var += ((u * u + v * v).sqrt() - rad).powi(2) / m;
        sectors |= 1 << (((v.atan2(u) / std::f32::consts::TAU + 0.5) * 16.0) as u32).min(15);
    }
    (4.0..64.0).contains(&rad) && var.sqrt() < 0.13 * rad && sectors.count_ones() >= 5
}

/// Convexity (area with holes filled over convex hull) a lamp must have.
const LAMP_CONVEXITY: f32 = 0.80;

fn lamps(w: usize, h: usize, px: &[Texel], mask: &mut [u8]) {
    let n = w * h;
    let white = |t: &Texel| t.opaque && t.luma > 0.90 && t.sat < 0.12;
    let white_halo = |t: &Texel| t.opaque && t.luma > 0.74 && t.sat < 0.2;
    let vivid = |t: &Texel| t.opaque && t.sat > 0.75 && t.v > 0.65;
    let vivid_halo = |t: &Texel| t.opaque && t.sat > 0.6 && t.v > 0.5;
    // Texels visited by `stands_out`, tagged with the call's number (cleared by counting on).
    let stamps = std::cell::RefCell::new((vec![0u32; n], 0u32));
    for class in 0..2 {
        let strong: Vec<bool> = px.iter().map(|t| if class == 0 { white(t) } else { vivid(t) }).collect();
        let weak: Vec<bool> = px.iter().map(|t| if class == 0 { white(t) || white_halo(t) } else { vivid_halo(t) }).collect();
        let seeds = open(w, h, &strong, 2);
        let hue_near = |i: usize, j: usize| {
            let d = (px[i].hue - px[j].hue).abs();
            class == 0 || d.min(360.0 - d) < 40.0
        };
        // How much brighter a region is than the texels within three of it.
        let stands_out = |r: &Region| {
            let (near, call) = &mut *stamps.borrow_mut();
            *call += 1;
            for a in &r.at {
                near[a.0] = *call;
            }
            let (mut ring, mut rn) = (0.0f32, 0usize);
            for a in &r.at {
                let (x, y) = (a.0 % w + 3 * w, a.0 / w + 3 * h);
                for k in 0..49 {
                    let j = ((y + k / 7 - 3) % h) * w + (x + k % 7 - 3) % w;
                    if near[j] != *call {
                        near[j] = *call;
                        ring += px[j].v;
                        rn += 1;
                    }
                }
            }
            let inside = r.at.iter().map(|a| px[a.0].v).sum::<f32>() / r.at.len() as f32;
            if rn == 0 { 1.0 } else { inside - ring / rn as f32 }
        };
        // Stricter when the colour covers most of the texture: a painted wall, more likely.
        let blotch = if weak.iter().filter(|&&v| v).count() * 2 > n { 0.025 } else { 0.055 };
        let min_blob = (n / 512).max(8);
        let mut seen_weak = vec![false; n];
        let mut seen_strong = vec![false; n];
        let (mut keep, mut angled, mut small): (Vec<Region>, Vec<Region>, Vec<Region>) = Default::default();
        let mut ragged = 0usize;
        for start in 0..n {
            if !seeds[start] || seen_weak[start] {
                continue;
            }
            let full = Region::grow(w, h, start, &mut seen_weak, |i, j| (weak[j] || seeds[j]) && hue_near(i, j));
            // The blob with its halo if that is a lamp shape, else just its bright cores.
            let mut tries = Vec::new();
            for &(i, _, _) in &full.at {
                if seeds[i] && !seen_strong[i] {
                    tries.push(Region::grow(w, h, i, &mut seen_strong, |i, j| seeds[j] && hue_near(i, j)));
                }
            }
            let core: usize = tries.iter().map(|r| r.at.len()).sum();
            let judge = |r: &Region, convexity: f32| {
                let s = r.shape();
                // Scan artefacts: slivers lying along the texture's border.
                let border = |a: &(usize, i32, i32)| (a.0 % w + 3) % w < 6 || (a.0 / w + 3) % h < 6;
                if s.w.min(s.h) <= 3 && r.at.iter().all(border) {
                    return (false, s);
                }
                // Lamps are smooth inside; bright paint is blotchy.
                let blotchy = r.at.iter().filter(|a| {
                    let (x, y) = (a.0 % w, a.0 / w);
                    let nb = [y * w + (x + 1) % w, y * w + (x + w - 1) % w, ((y + 1) % h) * w + x, ((y + h - 1) % h) * w + x];
                    let nb: Vec<f32> = nb.iter().filter(|&&j| weak[j]).map(|&j| px[j].v).collect();
                    nb.len() == 4 && (nb.iter().sum::<f32>() / 4.0 - px[a.0].v).abs() > blotch
                });
                if class == 1 && blotchy.count() * 3 > r.at.len() {
                    return (false, s);
                }
                let holes = s.filled > r.at.len() * 23 / 20;
                let max = if class == 1 && holes { n * 6 / 100 } else { n * 3 / 10 };
                let shape_ok = (s.filled as f32 >= convexity * s.hull && !(holes && class == 0)) || (class == 1 && is_arc(r));
                let ok = r.at.len() <= max && shape_ok && stands_out(r) >= if class == 0 { 0.25 } else { 0.3 };
                (ok, s)
            };
            let (ok, s) = judge(&full, LAMP_CONVEXITY);
            let pieces = if ok && core * 4 >= full.at.len() { vec![(full, s)] } else {
                let mut v = Vec::new();
                for r in tries {
                    let (ok, s) = judge(&r, LAMP_CONVEXITY + 0.05);
                    if ok {
                        v.push((r, s));
                    } else {
                        ragged += r.at.len();
                    }
                }
                v
            };
            for (r, s) in pieces {
                let slant = if r.at.len() >= min_blob { 2.5 } else { 1.5 };
                if s.elong > slant && (15.0..75.0).contains(&s.angle) && !is_arc(&r) {
                    angled.push(r); // hazard stripes, scratches
                } else if r.at.len() >= min_blob {
                    keep.push(r);
                } else if r.at.len() >= 4 {
                    small.push(r);
                }
            }
        }
        // Mostly ragged bright areas: paint, snow or plastic, and the tidy bits are chance.
        let tidy: usize = keep.iter().map(|r| r.at.len()).sum();
        if ragged + angled.iter().map(|r| r.at.len()).sum::<usize>() > tidy {
            keep.clear();
        }
        // Small lights only count in rows or columns of similar ones.
        if (3..=64).contains(&small.len()) {
            let mut sizes: Vec<usize> = small.iter().map(|r| r.at.len()).collect();
            sizes.sort_unstable();
            let med = sizes[sizes.len() / 2];
            let pos: Vec<(f32, f32)> = small
                .iter()
                .map(|r| {
                    let (x, y) = r.centre();
                    ((r.at[0].0 % w) as f32 + x, (r.at[0].0 / w) as f32 + y)
                })
                .collect();
            let regular = |i: usize| {
                let near = |f: &dyn Fn((f32, f32)) -> f32| (0..pos.len()).filter(|&j| j != i && (f(pos[i]) - f(pos[j])).abs() < 1.1).count();
                small[i].at.len() * 2 >= med && small[i].at.len() <= med * 2 && near(&|p| p.0).max(near(&|p| p.1)) >= 2
            };
            let good: Vec<usize> = (0..small.len()).filter(|&i| regular(i)).collect();
            if good.len() * 4 >= small.len() * 3 && ragged <= tidy + good.len() * med {
                for (i, r) in small.into_iter().enumerate() {
                    if good.contains(&i) {
                        keep.push(r);
                    }
                }
            }
        }
        // Lamps account for most of what is this bright: stray tidy bits in a painting don't.
        let bright = (0..n).filter(|&i| seeds[i] && mask[i] == 0).count();
        let kept: usize = keep.iter().map(|r| r.at.iter().filter(|a| seeds[a.0]).count()).sum();
        if kept * 5 < bright * 2 {
            continue;
        }
        for r in &keep {
            for &(i, _, _) in &r.at {
                let g = if strong[i] { 1.0 } else if class == 0 { 0.4 + 0.6 * smoothstep(0.7, 0.92, px[i].luma) } else { smoothstep(0.5, 0.8, px[i].v) };
                mask[i] = mask[i].max((g * 255.0) as u8);
            }
        }
    }
}

/// Glow for a texture the maps use as a liquid surface: slime and goo in signal red or green
/// is self-lit (at reduced strength), water and mud are not.
pub fn liquid(rgba: &[u8]) -> Option<Vec<u8>> {
    let mut hot = 0;
    let mask: Vec<u8> = rgba
        .chunks_exact(4)
        .map(|p| {
            let (hue, sat, v) = crate::material::hsv(p);
            let lit = p[3] >= 128 && sat > 0.75 && !(150.0..260.0).contains(&hue);
            hot += (lit && v > 0.65) as usize;
            if lit { (0.5 * smoothstep(0.4, 0.9, v) * 255.0) as u8 } else { 0 }
        })
        .collect();
    (hot * 3 > mask.len()).then_some(mask)
}
