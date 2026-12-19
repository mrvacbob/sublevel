//! Quick top-down SVG of a native level, for a human to look at.

use sl_map::Level;
use std::fmt::Write;

pub fn to_svg(level: &Level) -> String {
    let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
    for v in &level.vertices {
        x0 = x0.min(v[0]);
        x1 = x1.max(v[0]);
        y0 = y0.min(v[1]);
        y1 = y1.max(v[1]);
    }
    if x0 > x1 {
        return "<svg xmlns=\"http://www.w3.org/2000/svg\"/>".into();
    }
    let (fmin, fmax) = level
        .cells
        .iter()
        .fold((i32::MAX, i32::MIN), |a, c| (a.0.min(c.floor_h), a.1.max(c.floor_h)));
    let scale = 1000.0 / (x1 - x0).max(y1 - y0).max(1) as f64;
    let w = (x1 - x0) as f64 * scale;
    let h = (y1 - y0) as f64 * scale;
    let tx = |v: [i32; 2]| ((v[0] - x0) as f64 * scale, (y1 - v[1]) as f64 * scale);
    let mut s = String::new();
    let _ = writeln!(
        s,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"-10 -10 {:.0} {:.0}\" width=\"1200\" height=\"{:.0}\" style=\"background:#111\">",
        w + 20.0,
        h + 20.0,
        (h + 20.0) * 1200.0 / (w + 20.0)
    );
    for c in &level.cells {
        let t = if fmax > fmin { (c.floor_h - fmin) as f64 / (fmax - fmin) as f64 } else { 0.5 };
        let shade = (50.0 + 160.0 * t) as u32;
        let pts: Vec<String> = c
            .verts
            .iter()
            .map(|&v| {
                let (x, y) = tx(level.vertices[v as usize]);
                format!("{x:.1},{y:.1}")
            })
            .collect();
        let fill = if c.platform.is_some() { format!("rgb({shade},{},60)", shade / 2 + 60) } else if c.medium.is_some() { format!("rgb(40,{},{})", shade / 2 + 40, shade + 20) } else { format!("rgb({shade},{shade},{shade})") };
        let _ = writeln!(s, "<polygon points=\"{}\" fill=\"{fill}\" stroke=\"none\"/>", pts.join(" "));
    }
    for c in &level.cells {
        let n = c.verts.len();
        for (i, e) in c.edges.iter().enumerate() {
            let (ax, ay) = tx(level.vertices[c.verts[i] as usize]);
            let (bx, by) = tx(level.vertices[c.verts[(i + 1) % n] as usize]);
            let (col, wd) = if e.neighbor.is_none() { ("#e8c060", 1.2) } else { ("#335", 0.3) };
            let _ = writeln!(s, "<line x1=\"{ax:.1}\" y1=\"{ay:.1}\" x2=\"{bx:.1}\" y2=\"{by:.1}\" stroke=\"{col}\" stroke-width=\"{wd}\"/>");
        }
    }
    for sp in &level.spawns {
        let (x, y) = tx([sp.pos[0], sp.pos[1]]);
        let (dx, dy) = (sp.yaw.cos() * 18.0, -sp.yaw.sin() * 18.0);
        let _ = writeln!(s, "<circle cx=\"{x:.1}\" cy=\"{y:.1}\" r=\"6\" fill=\"#f33\"/><line x1=\"{x:.1}\" y1=\"{y:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#f33\" stroke-width=\"2\"/>", x + dx as f64, y + dy as f64);
    }
    s.push_str("</svg>\n");
    s
}
