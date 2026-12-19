use super::*;
use sl_map::{Edge, FORMAT_VERSION, Material, SurfaceMode};

fn room(verts: &[u32], material: u32) -> Cell {
    let floor = Surface {
        material,
        offset: [0; 2],
        light: None,
        mode: SurfaceMode::Normal,
    };
    Cell {
        verts: verts.to_vec(),
        edges: vec![Edge::default(); verts.len()],
        floor_h: 0,
        ceil_h: 2048,
        ceiling: floor.clone(),
        floor,
        medium: None,
        platform: None,
        tags: vec![],
    }
}
fn doorway() -> Level {
    let mut a = room(&[0, 1, 2, 3, 4, 5], 0);
    let mut b = room(&[2, 6, 7, 3], 1);
    a.edges[2].neighbor = Some(1);
    b.edges[3].neighbor = Some(0);
    b.floor_h = 256;
    b.ceil_h = 1792;
    Level {
        version: FORMAT_VERSION,
        name: "doorway".into(),
        vertices: vec![
            [-2, -2],
            [2, -2],
            [2, -1],
            [2, 1],
            [2, 2],
            [-2, 2],
            [5, -1],
            [5, 1],
        ]
        .into_iter()
        .map(|p| p.map(|x| x * UNITS))
        .collect(),
        cells: vec![a, b],
        materials: [[0.25, 0.45, 0.65], [0.9, 0.35, 0.1]]
            .into_iter()
            .map(|color| Material {
                name: String::new(),
                color,
                texture: None,
                emissive: [0.; 3],
            })
            .collect(),
        lights: vec![],
        media: vec![],
        spawns: vec![],
    }
}
fn no_errors(l: &Level) -> bool {
    l.validate().iter().all(|i| i.severity != sl_map::Severity::Error)
}
fn camera(cell: u32) -> Camera {
    Camera {
        pos: [0., 0., 1.],
        cell,
        yaw: 0.,
        pitch: 0.1,
        horizontal_fov: 1.8,
    }
}
#[test]
fn reciprocal() {
    let mut l = doorway();
    assert!(no_errors(&l));
    l.cells[1].edges[3].neighbor = None;
    assert!(
        l.validate()
            .iter()
            .any(|i| i.cell == Some(0) && i.severity == sl_map::Severity::Error)
    );
}
#[test]
fn overlap() {
    let mut l = doorway();
    l.cells.push(room(&[0, 1, 2, 3, 4, 5], 1));
    assert!(!render(&l, camera(2), 320, 180).ids.contains(&u32::MAX));
    // Coincident rooms connected around a bend: 0 -> 1 -> 3 -> 4 -> 2.
    l.vertices
        .extend([[5, 3], [2, 3], [-2, 3]].map(|p| p.map(|x| x * UNITS)));
    l.cells.push(room(&[3, 7, 8, 9, 4], 0));
    l.cells.push(room(&[5, 4, 9, 10], 1));
    for (a, i, b, j) in [(1usize, 2usize, 3usize, 0usize), (3, 3, 4, 1), (4, 0, 2, 4)] {
        l.cells[a].edges[i].neighbor = Some(b as u32);
        l.cells[b].edges[j].neighbor = Some(a as u32);
    }
    assert!(no_errors(&l));
    let cells = |id| {
        visible(&l, camera(id), 320, 180)
            .into_iter()
            .map(|v| v.cell)
            .collect::<Vec<_>>()
    };
    assert_eq!(cells(0), [0, 1, 3]);
    assert_eq!(cells(2), [2, 4, 3]);
    assert!(!render(&l, camera(2), 320, 180).ids.contains(&u32::MAX));
}
#[test]
fn separate_windows() {
    let mut l = doorway();
    let mut b = room(&[1, 6, 7, 4, 3, 2], 1);
    l.vertices[6][1] = -2 * UNITS;
    l.vertices[7][1] = 2 * UNITS;
    l.cells[0].edges[2].neighbor = None;
    for (i, j) in [(1, 5), (3, 3)] {
        l.cells[0].edges[i].neighbor = Some(1);
        b.edges[j].neighbor = Some(0);
    }
    l.cells[1] = b;
    assert!(no_errors(&l));
    let entries = visible(&l, camera(0), 320, 180);
    assert_eq!(entries.iter().filter(|v| v.cell == 1).count(), 2);
    let ids = render(&l, camera(0), 320, 180).ids;
    assert!(!ids.contains(&u32::MAX));
    assert!(ids.contains(&1));
}
