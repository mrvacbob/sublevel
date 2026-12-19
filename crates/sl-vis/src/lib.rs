//! CPU visibility and capture for validated levels. Angles are radians.
use glam::{DVec2, DVec3};
use sl_map::{Cell, CellId, Level, Surface, UNITS};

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

fn world(h: i32) -> f64 {
    h as f64 / UNITS as f64
}
fn opening(c: &Cell, n: &Cell) -> (i32, i32) {
    (c.floor_h.max(n.floor_h), c.ceil_h.min(n.ceil_h))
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
        for (&a, &b) in window.iter().zip(window.iter().cycle().skip(1)) {
            poly = clip(&poly, |p| (b - a).perp_dot(p - a));
            if poly.len() < 3 {
                return vec![];
            }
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

    // Only exits face the eye from inside. An entry wall must never cover its portal.
    fn exits<'b>(
        &'b self,
        c: &'b Cell,
    ) -> impl Iterator<Item = (DVec2, DVec2, &'b sl_map::Edge)> + 'b {
        c.edges.iter().enumerate().filter_map(move |(i, e)| {
            let a = self.vertex(c.verts[i]);
            let b = self.vertex(c.verts[(i + 1) % c.verts.len()]);
            ((b - a).perp_dot(self.eye.truncate() - a) > 0.).then_some((a, b, e))
        })
    }
    fn visit(&self, entry: Visible, depth: usize, out: &mut Vec<Visible>) {
        let c = &self.level.cells[entry.cell as usize];
        let index = out.len();
        out.push(entry);
        if depth >= 128 {
            return;
        }
        for (a, b, e) in self.exits(c) {
            let Some(cell) = e.neighbor else { continue };
            let (lo, hi) = opening(c, &self.level.cells[cell as usize]);
            if hi <= lo {
                continue;
            }
            let clip = self.project(&wall(a, b, lo, hi), &out[index].clip);
            if !clip.is_empty() {
                self.visit(Visible { cell, clip }, depth + 1, out)
            }
        }
    }
}

pub fn visible(level: &Level, camera: Camera, width: u32, height: u32) -> Vec<Visible> {
    let mut out = vec![];
    if level.cells.get(camera.cell as usize).is_some() {
        let size = DVec2::new(width as f64, height as f64);
        let clip = vec![DVec2::ZERO, DVec2::X * size.x, size, DVec2::Y * size.y];
        View::new(level, camera, width, height).visit(
            Visible {
                cell: camera.cell,
                clip,
            },
            0,
            &mut out,
        );
    }
    out
}

// Convex scan conversion. Include shared boundaries to tolerate rounding at seams.
fn fill(frame: &mut Frame, width: usize, poly: &[DVec2], cell: CellId, color: [u8; 4]) {
    if poly.is_empty() {
        return;
    }
    let min = poly.iter().copied().reduce(DVec2::min).unwrap();
    let max = poly.iter().copied().reduce(DVec2::max).unwrap();
    for row in min.y.floor() as usize..(max.y.ceil() as usize).min(frame.ids.len() / width) {
        let y = row as f64 + 0.5;
        let (mut left, mut right) = (f64::INFINITY, f64::NEG_INFINITY);
        for (&a, &b) in poly.iter().zip(poly.iter().cycle().skip(1)) {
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
            let light = s.light.map_or(1., |i| level.lights[i as usize].intensity);
            let [r, g, b] = level.materials[s.material as usize]
                .color
                .map(|v| ((v * light * shade).clamp(0., 1.).powf(1. / 2.2) * 255.).round() as u8);
            fill(
                &mut frame,
                width as usize,
                &poly,
                entry.cell,
                [r, g, b, 255],
            );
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
                let (lo, hi) = opening(c, &level.cells[id as usize]);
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
