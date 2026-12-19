//! Quick top-down SVG preview of a level, for a human to eyeball.

use sl_map::{Level, UNITS};
use std::fmt::Write;

pub fn to_svg(level: &Level) -> String {
    let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
    for v in &level.vertices {
        x0 = x0.min(v[0]);
        y0 = y0.min(v[1]);
        x1 = x1.max(v[0]);
        y1 = y1.max(v[1]);
    }
    let s = 26.0 / UNITS as f64; // px per map unit
    let pad = 20.0;
    let w = (x1 - x0) as f64 * s + 2.0 * pad;
    let h = (y1 - y0) as f64 * s + 2.0 * pad;
    // +Y is up on the map, so flip for the screen.
    let px = |p: [i32; 2]| ((p[0] - x0) as f64 * s + pad, (y1 - p[1]) as f64 * s + pad);
    let mut o = String::new();
    writeln!(o, r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w:.0}" height="{h:.0}" viewBox="0 0 {w:.0} {h:.0}">"#).unwrap();
    writeln!(o, r##"<rect width="100%" height="100%" fill="#14161a"/>"##).unwrap();
    // Low floors first so higher cells draw over them where they overlap.
    let mut order: Vec<usize> = (0..level.cells.len()).collect();
    order.sort_by_key(|&i| level.cells[i].floor_h);
    for &i in &order {
        let c = &level.cells[i];
        let col = level.materials[c.floor.material as usize].color;
        let rgb = |c: f32| (c.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
        let pts: Vec<String> = c
            .verts
            .iter()
            .map(|&v| {
                let (x, y) = px(level.vertices[v as usize]);
                format!("{x:.1},{y:.1}")
            })
            .collect();
        writeln!(
            o,
            r##"<polygon points="{}" fill="rgb({},{},{})" fill-opacity="0.6" stroke="none"/>"##,
            pts.join(" "),
            rgb(col[0]),
            rgb(col[1]),
            rgb(col[2])
        )
        .unwrap();
    }
    for &i in &order {
        let c = &level.cells[i];
        let n = c.verts.len();
        for (k, e) in c.edges.iter().enumerate() {
            let (ax, ay) = px(level.vertices[c.verts[k] as usize]);
            let (bx, by) = px(level.vertices[c.verts[(k + 1) % n] as usize]);
            let style = if e.neighbor.is_some() {
                r##"stroke="#58c878" stroke-width="0.8" stroke-dasharray="3,3" stroke-opacity="0.7""##
            } else {
                r##"stroke="#f2f2f2" stroke-width="2""##
            };
            writeln!(o, r#"<line x1="{ax:.1}" y1="{ay:.1}" x2="{bx:.1}" y2="{by:.1}" {style}/>"#).unwrap();
        }
    }
    for &i in &order {
        let c = &level.cells[i];
        let n = c.verts.len() as f64;
        let (mut cx, mut cy) = (0.0, 0.0);
        for &v in &c.verts {
            let (x, y) = px(level.vertices[v as usize]);
            cx += x / n;
            cy += y / n;
        }
        let label = format!("{i}  z{:.2}", c.floor_h as f64 / UNITS as f64);
        writeln!(o, r##"<text x="{cx:.1}" y="{cy:.1}" font-size="6" fill="#ffd95a" text-anchor="middle" font-family="monospace">{label}</text>"##).unwrap();
    }
    for sp in &level.spawns {
        let (x, y) = px([sp.pos[0], sp.pos[1]]);
        let (dx, dy) = (sp.yaw.cos() as f64 * 12.0, -(sp.yaw.sin() as f64) * 12.0);
        writeln!(o, r##"<circle cx="{x:.1}" cy="{y:.1}" r="4" fill="#ff4060"/><line x1="{x:.1}" y1="{y:.1}" x2="{:.1}" y2="{:.1}" stroke="#ff4060" stroke-width="2"/>"##, x + dx, y + dy).unwrap();
    }
    writeln!(o, "</svg>").unwrap();
    o
}
