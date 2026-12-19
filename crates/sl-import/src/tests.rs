//! Tests run on tiny synthetic buffers built here; nothing depends on any real map file.

use crate::wad::tag;
use crate::{check, convert, list_levels, raw::RawLevel, Options, WadFile};

fn be16(v: &mut Vec<u8>, x: i16) {
    v.extend_from_slice(&x.to_be_bytes());
}
fn be32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_be_bytes());
}

fn chunk_chain(chunks: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (i, (t, data)) in chunks.iter().enumerate() {
        out.extend_from_slice(*t);
        let next = if i + 1 == chunks.len() { 0 } else { (out.len() - 4 + 12 + 4 + data.len()) as u32 };
        be32(&mut out, next);
        be32(&mut out, data.len() as u32);
        be32(&mut out, 0);
        out.extend_from_slice(data);
    }
    out
}

/// One-level container with 74-byte application directory data carrying the level name.
fn container(level: &[u8], name: &str) -> Vec<u8> {
    let mut f = Vec::new();
    be16(&mut f, 4);
    be16(&mut f, 1);
    f.extend_from_slice(&[0u8; 64]);
    be32(&mut f, 0);
    be32(&mut f, (128 + level.len()) as u32);
    be16(&mut f, 1);
    be16(&mut f, 74);
    be16(&mut f, 16);
    be16(&mut f, 10);
    f.resize(128, 0);
    f.extend_from_slice(level);
    be32(&mut f, 128);
    be32(&mut f, level.len() as u32);
    be16(&mut f, 0);
    let mut app = vec![0u8; 74];
    app[8..8 + name.len()].copy_from_slice(name.as_bytes());
    f.extend_from_slice(&app);
    f
}

fn line(v: &mut Vec<u8>, a: i16, b: i16) {
    be16(v, a);
    be16(v, b);
    v.extend_from_slice(&[0u8; 2 + 2 + 2 + 2]); // flags, length, adjacent heights
    be16(v, -1);
    be16(v, -1);
    v.extend_from_slice(&[0u8; 4 + 12]);
}

fn poly(v: &mut Vec<u8>, eps: [i16; 4], lines: [i16; 4], floor: i16, ceil: i16) {
    let start = v.len();
    be16(v, 0);
    be16(v, 0);
    be16(v, -1);
    be16(v, 4);
    for i in 0..8 {
        be16(v, *eps.get(i).unwrap_or(&-1));
    }
    for i in 0..8 {
        be16(v, *lines.get(i).unwrap_or(&-1));
    }
    be16(v, -1); // floor texture
    be16(v, -1);
    be16(v, floor);
    be16(v, ceil);
    be16(v, -1);
    be16(v, -1);
    v.resize(start + 128, 0);
}

/// Two unit squares side by side, drawn clockwise on a y-down page, sharing one line.
fn two_square_level() -> Vec<u8> {
    let mut pnts = Vec::new();
    for (x, y) in [(0, 0), (1024, 0), (1024, 1024), (0, 1024), (2048, 0), (2048, 1024)] {
        be16(&mut pnts, x);
        be16(&mut pnts, y);
    }
    let mut lins = Vec::new();
    for (a, b) in [(0, 1), (1, 2), (2, 3), (3, 0), (1, 4), (4, 5), (5, 2)] {
        line(&mut lins, a, b);
    }
    let mut polys = Vec::new();
    poly(&mut polys, [0, 1, 2, 3], [0, 1, 2, 3], 0, 1024);
    poly(&mut polys, [1, 4, 5, 2], [4, 5, 6, 1], 256, 2048);
    let mut objs = Vec::new();
    for v in [3, 0, 128, 0, 512, 512, 0, 0] {
        be16(&mut objs, v);
    }
    chunk_chain(&[(b"PNTS", pnts), (b"LINS", lins), (b"POLY", polys), (b"OBJS", objs)])
}

#[test]
fn container_header_and_directory() {
    let level = chunk_chain(&[(b"AAAA", vec![1, 2, 3]), (b"BBBB", vec![]), (b"CCCC", vec![9; 5])]);
    let file = WadFile::parse(container(&level, "Test Level")).unwrap();
    assert_eq!(file.len(), 1);
    let w = file.wad(0).unwrap();
    assert_eq!(w.chunks.len(), 3);
    assert_eq!(w.get(tag(b"AAAA")), Some(&[1u8, 2, 3][..]));
    assert_eq!(w.get(tag(b"CCCC")).map(|d| d.len()), Some(5));
    let info = list_levels(&file);
    assert_eq!(info[0].name, "Test Level");
}

#[test]
fn malformed_input_errors_instead_of_panicking() {
    let good = container(&two_square_level(), "T");
    for cut in (0..good.len()).step_by(7) {
        if let Ok(f) = WadFile::parse(good[..cut].to_vec()) {
            let _ = RawLevel::read(&f, 0).map(|r| convert::convert(&r, &Options::default()));
        }
    }
    // Scribble over every 5th byte after the header, too.
    let mut bad = good.clone();
    for i in (130..bad.len()).step_by(5) {
        bad[i] = bad[i].wrapping_mul(31).wrapping_add(77);
    }
    if let Ok(f) = WadFile::parse(bad) {
        let _ = RawLevel::read(&f, 0).map(|r| convert::convert(&r, &Options::default()));
    }
    assert!(WadFile::parse(vec![0u8; 10]).is_err());
}

#[test]
fn two_polygons_become_two_cells_with_reciprocal_portal() {
    let file = WadFile::parse(container(&two_square_level(), "Pair")).unwrap();
    let (level, report) = crate::import_level(&file, 0, &Options::default()).unwrap();
    assert!(report.skipped.is_empty());
    assert_eq!(level.cells.len(), 2);
    assert_eq!(level.vertices.len(), 6);
    let portals: Vec<_> = level
        .cells
        .iter()
        .enumerate()
        .flat_map(|(i, c)| c.edges.iter().filter_map(move |e| e.neighbor.map(|n| (i as u32, n))))
        .collect();
    assert_eq!(portals.len(), 2);
    assert!(portals.contains(&(0, 1)) && portals.contains(&(1, 0)));
    let c = check::check(&level);
    assert!(c.problems.is_empty(), "{:?}", c.problems);
    assert_eq!(c.spawn_inside, Some(true));
    assert_eq!((level.cells[1].floor_h, level.cells[1].ceil_h), (256, 2048));
    // Materials are named from texture descriptors; untextured surfaces share one fallback.
    assert!(level.materials.iter().any(|m| m.name == "tex_none"));
    // Round-trips through the native JSON format.
    assert_eq!(sl_map::Level::from_json(&level.to_json()).unwrap(), level);
}

#[test]
fn macbinary_wrapper_is_unwrapped() {
    let inner = container(&two_square_level(), "Wrapped");
    let mut f = vec![0u8; 128];
    f[1] = 3;
    f[2..5].copy_from_slice(b"Map");
    f[83..87].copy_from_slice(&(inner.len() as u32).to_be_bytes());
    f.extend_from_slice(&inner);
    f.extend_from_slice(&[7u8; 300]); // resource fork, ignored
    let file = WadFile::parse(f).unwrap();
    assert_eq!(list_levels(&file)[0].name, "Wrapped");
}
