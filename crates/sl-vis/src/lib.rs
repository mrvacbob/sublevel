//! CPU visibility and capture for validated levels. Angles are radians.
use glam::{DVec2, DVec3};
use sl_map::{Cell, CellId, Edge, Level, Surface, UNITS};

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    /// World units, absolute height.
    pub pos: [f32; 3],
    pub cell: CellId,
    /// From +X towards +Y.
    pub yaw: f32,
    /// Positive down.
    pub pitch: f32,
    pub horizontal_fov: f32,
}

#[derive(Debug)]
pub struct Visible {
    pub cell: CellId,
    /// Convex polygon in pixel coordinates (origin top left, clockwise).
    pub clip: Vec<DVec2>,
}

pub struct Frame {
    pub rgba: Vec<u8>,
    /// Row major, u32::MAX for background.
    pub ids: Vec<u32>,
}

struct View<'a> {
    level: &'a Level,
    eye: DVec3,
    right: DVec3,
    down: DVec3,
    forward: DVec3,
    center: DVec2,
    focal: f64,
}

fn clip<
    T: Copy + std::ops::Sub<Output = T> + std::ops::Add<Output = T> + std::ops::Mul<f64, Output = T>,
>(
    poly: &[T],
    distance: impl Fn(T) -> f64,
) -> Vec<T> {
    let mut out = vec![];
    let Some(&start) = poly.last() else {
        return out;
    };
    let mut a = start;
    let mut da = distance(a);
    for &b in poly {
        let db = distance(b);
        if (da < 0.) != (db < 0.) {
            out.push(a + (b - a) * (da / (da - db)))
        }
        if db >= 0. {
            out.push(b)
        }
        a = b;
        da = db;
    }
    out
}

/// The polygon's edges `(from, to)`, closing back to the first vertex.
fn edges(poly: &[DVec2]) -> impl Iterator<Item = (DVec2, DVec2)> {
    poly.iter()
        .copied()
        .zip(poly.iter().copied().cycle().skip(1))
}

fn world(h: i32) -> f64 {
    h as f64 / UNITS as f64
}
fn wall(a: DVec2, b: DVec2, lo: i32, hi: i32) -> [DVec3; 4] {
    [
        a.extend(world(hi)),
        b.extend(world(hi)),
        b.extend(world(lo)),
        a.extend(world(lo)),
    ]
}

impl<'a> View<'a> {
    fn new(level: &'a Level, camera: Camera, w: u32, h: u32) -> Self {
        let (s, c) = (camera.yaw as f64).sin_cos();
        let (p, q) = (camera.pitch as f64).sin_cos();
        let right = DVec3::new(s, -c, 0.);
        let forward = DVec3::new(c * q, s * q, -p);
        let center = DVec2::new(w as f64, h as f64) * 0.5;
        Self {
            level,
            eye: DVec3::from_array(camera.pos.map(f64::from)),
            right,
            forward,
            down: forward.cross(right),
            center,
            focal: center.x / (camera.horizontal_fov as f64 * 0.5).tan(),
        }
    }
    fn vertex(&self, id: u32) -> DVec2 {
        DVec2::from_array(self.level.vertices[id as usize].map(world))
    }
    fn project(&self, points: &[DVec3], window: &[DVec2]) -> Vec<DVec2> {
        let front = clip(points, |p| (p - self.eye).dot(self.forward) - 1e-7);
        let mut poly: Vec<_> = front
            .into_iter()
            .map(|p| {
                let v = p - self.eye;
                self.center
                    + DVec2::new(v.dot(self.right), v.dot(self.down))
                        * (self.focal / v.dot(self.forward))
            })
            .collect();
        for (a, b) in edges(window) {
            poly = clip(&poly, |p| (b - a).perp_dot(p - a));
            if poly.len() < 3 {
                return vec![];
            }
        }
        tidy(poly)
    }

    // Only exits face the eye from inside. An entry wall must never cover its portal.
    fn exits<'b>(&'b self, c: &'b Cell) -> impl Iterator<Item = (DVec2, DVec2, &'b Edge)> {
        c.edges.iter().enumerate().filter_map(move |(i, e)| {
            let a = self.vertex(c.verts[i]);
            let b = self.vertex(c.verts[(i + 1) % c.verts.len()]);
            ((b - a).perp_dot(self.eye.truncate() - a) > 0.).then_some((a, b, e))
        })
    }
}

/// Drop coincident vertices and wind the polygon clockwise on screen; empty if it has no area.
fn tidy(mut poly: Vec<DVec2>) -> Vec<DVec2> {
    // Clipping can leave two vertices a rounding error apart. The edge between them has an
    // arbitrary direction, and as a window edge its half-plane would reject everything.
    poly.dedup_by(|a, b| a.distance_squared(*b) < 1e-12);
    if poly.len() > 1 && poly[0].distance_squared(poly[poly.len() - 1]) < 1e-12 {
        poly.pop();
    }
    if poly.len() < 3 {
        return vec![];
    }
    let area: f64 = poly
        .windows(2)
        .map(|ab| (ab[0] - poly[0]).perp_dot(ab[1] - poly[0]))
        .sum();
    if area.abs() < 1e-9 {
        return vec![];
    }
    if area < 0. {
        poly.reverse()
    }
    poly
}

fn bounds(poly: &[DVec2]) -> (DVec2, DVec2) {
    poly.iter()
        .fold((poly[0], poly[0]), |(lo, hi), &p| (lo.min(p), hi.max(p)))
}

#[derive(Default)]
struct Windows {
    indices: [usize; 4],
    len: usize,
}

impl Windows {
    // Return only new or expanded windows for the next depth.
    fn insert(&mut self, entry: Visible, out: &mut Vec<Visible>) -> Option<usize> {
        let (lo, hi) = bounds(&entry.clip);
        let mut nearest = 0;
        let mut distance = f64::INFINITY;
        for &i in &self.indices[..self.len] {
            let poly = &out[i].clip;
            let (min, max) = bounds(poly);
            if min.cmple(lo).all()
                && max.cmpge(hi).all()
                && edges(poly)
                    .all(|(a, b)| entry.clip.iter().all(|&p| (b - a).perp_dot(p - a) >= 0.))
            {
                return None;
            }
            let gap = (lo - max).max(min - hi).max(DVec2::ZERO).length_squared();
            if gap < distance {
                distance = gap;
                nearest = i;
            }
        }
        // Keep separated doorways independent until all four slots are used.
        if distance > 1e-16 && self.len < self.indices.len() {
            let i = out.len();
            self.indices[self.len] = i;
            self.len += 1;
            out.push(entry);
            Some(i)
        } else {
            // A clockwise bounding rectangle covers both clips, including any gap.
            let poly = &mut out[nearest].clip;
            let (min, max) = bounds(poly);
            let a = min.min(lo);
            let b = max.max(hi);
            poly.clear();
            poly.extend([a, DVec2::new(b.x, a.y), b, DVec2::new(a.x, b.y)]);
            Some(nearest)
        }
    }
}

const MAX_DEPTH: usize = 128;

pub fn visible(level: &Level, camera: Camera, width: u32, height: u32) -> Vec<Visible> {
    if camera.cell as usize >= level.cells.len() {
        return vec![];
    }
    let view = View::new(level, camera, width, height);
    let size = DVec2::new(width as f64, height as f64);
    let clip = vec![DVec2::ZERO, DVec2::X * size.x, size, DVec2::Y * size.y];
    let mut windows = Vec::new();
    windows.resize_with(level.cells.len(), Windows::default);
    let mut out = vec![];
    windows[camera.cell as usize].insert(
        Visible {
            cell: camera.cell,
            clip,
        },
        &mut out,
    );
    let mut frontier = vec![0];
    let mut arrivals = vec![];
    // Finish each depth before modifying its clips, so a path is at most MAX_DEPTH portals.
    for _ in 0..MAX_DEPTH {
        for i in frontier.drain(..) {
            let entry = &out[i];
            let c = &level.cells[entry.cell as usize];
            for (a, b, e) in view.exits(c) {
                let Some(cell) = e.neighbor else { continue };
                let (lo, hi) = c.opening(&level.cells[cell as usize]);
                if hi <= lo {
                    continue;
                }
                let clip = view.project(&wall(a, b, lo, hi), &entry.clip);
                if !clip.is_empty() {
                    arrivals.push(Visible { cell, clip })
                }
            }
        }
        for entry in arrivals.drain(..) {
            if let Some(i) = windows[entry.cell as usize].insert(entry, &mut out) {
                frontier.push(i);
            }
        }
        if frontier.is_empty() {
            break;
        }
        frontier.sort_unstable();
        frontier.dedup();
    }
    out
}

// Convex scan conversion. Include shared boundaries to tolerate rounding at seams.
fn fill(frame: &mut Frame, width: usize, poly: &[DVec2], cell: CellId, color: [u8; 4]) {
    if poly.is_empty() {
        return;
    }
    let (min, max) = bounds(poly);
    for row in min.y.floor() as usize..(max.y.ceil() as usize).min(frame.ids.len() / width) {
        let y = row as f64 + 0.5;
        let (mut left, mut right) = (f64::INFINITY, f64::NEG_INFINITY);
        for (a, b) in edges(poly) {
            if y < a.y.min(b.y) - 1e-8 || y > a.y.max(b.y) + 1e-8 || a.y == b.y {
                continue;
            }
            let x = a.x + (b.x - a.x) * ((y - a.y) / (b.y - a.y)).clamp(0., 1.);
            left = left.min(x);
            right = right.max(x);
        }
        for x in
            (left - 0.50000001).ceil() as usize..((right + 0.50000001).floor() as usize).min(width)
        {
            let i = row * width + x;
            frame.ids[i] = cell;
            frame.rgba[4 * i..4 * i + 4].copy_from_slice(&color);
        }
    }
}

/// Gamma-encoded material colour under the surface's static light.
fn flat_color(level: &Level, s: &Surface, shade: f32) -> [u8; 4] {
    let light = s.light.map_or(1., |i| level.lights[i as usize].intensity);
    let [r, g, b] = level.materials[s.material as usize]
        .color
        .map(|v| ((v * light * shade).clamp(0., 1.).powf(1. / 2.2) * 255.).round() as u8);
    [r, g, b, 255]
}

pub fn render(level: &Level, camera: Camera, width: u32, height: u32) -> Frame {
    let size = width as usize * height as usize;
    let mut frame = Frame {
        rgba: vec![0; size * 4],
        ids: vec![u32::MAX; size],
    };
    let view = View::new(level, camera, width, height);
    for entry in visible(level, camera, width, height) {
        let c = &level.cells[entry.cell as usize];
        let mut draw = |points: &[DVec3], s: &Surface, shade: f32| {
            let poly = view.project(points, &entry.clip);
            let color = flat_color(level, s, shade);
            fill(&mut frame, width as usize, &poly, entry.cell, color);
        };
        for (h, s, shade) in [(c.floor_h, &c.floor, 1.), (c.ceil_h, &c.ceiling, 0.75)] {
            let points: Vec<_> = c
                .verts
                .iter()
                .map(|&id| view.vertex(id).extend(world(h)))
                .collect();
            draw(&points, s, shade);
        }
        for (a, b, e) in view.exits(c) {
            let shade = 0.7 + 0.2 * (b - a).normalize().y.abs() as f32;
            let fallback = e.wall.as_ref().unwrap_or(&c.floor);
            if let Some(id) = e.neighbor {
                let (lo, hi) = c.opening(&level.cells[id as usize]);
                if lo > c.floor_h {
                    draw(
                        &wall(a, b, c.floor_h, lo.min(c.ceil_h)),
                        e.lower.as_ref().unwrap_or(fallback),
                        shade,
                    )
                }
                if hi < c.ceil_h {
                    draw(
                        &wall(a, b, hi.max(c.floor_h), c.ceil_h),
                        e.upper.as_ref().unwrap_or(fallback),
                        shade,
                    )
                }
            } else {
                draw(&wall(a, b, c.floor_h, c.ceil_h), fallback, shade)
            }
        }
    }
    frame
}

#[cfg(test)]
mod tests;
