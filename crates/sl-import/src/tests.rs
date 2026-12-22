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
    two_square_level_with_floor(-1, [0, 0])
}

/// As `two_square_level`, with a texture descriptor and origin on the first polygon's floor.
fn two_square_level_with_floor(floor_tex: i16, origin: [i16; 2]) -> Vec<u8> {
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
    polys[40..42].copy_from_slice(&floor_tex.to_be_bytes());
    polys[108..112].copy_from_slice(&[origin[0].to_be_bytes(), origin[1].to_be_bytes()].concat());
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

/// Palette index i has red channel 16 * i, so pixels can be told apart by their red byte.
fn ramp() -> Vec<[u16; 3]> {
    (0..5u16).map(|i| [(i * 16) << 8, 0, 0]).collect()
}

#[test]
fn shapes_bitmap_decodes_in_each_orientation() {
    use crate::shapes::{synthetic_file, ShapesFile};
    use crate::tex::{Orient, TexKey, TextureSource};
    // Column-order 2x2 bitmap: column 0 is [1, 2], column 1 is [3, 4] (top to bottom).
    let file = synthetic_file(2, 2, true, false, &[1, 2, 3, 4], &ramp());
    let src = TextureSource::new(ShapesFile::parse(file).unwrap());
    let reds = |orient, cutout| {
        let key = TexKey { desc: 17 << 8, orient, cutout };
        let r = src.get(key).unwrap();
        assert_eq!((r.width, r.height), (2, 2));
        (r.rgba.chunks(4).map(|p| p[0] / 16).collect::<Vec<_>>(), r.rgba.chunks(4).map(|p| p[3]).collect::<Vec<_>>())
    };
    assert_eq!(reds(Orient::WallPlain, false).0, [1, 3, 2, 4]); // row-major: top row first
    assert_eq!(reds(Orient::Wall, false).0, [3, 1, 4, 2]); // mirrored left-right
    assert_eq!(reds(Orient::Floor, false).0, [3, 4, 1, 2]);
    assert_eq!(reds(Orient::Sky, false).0, [3, 4, 1, 2]); // transposed and flipped upright
    // Index 0 is only transparent when asked for (or in run-length data).
    let zero = synthetic_file(2, 2, true, false, &[0, 2, 3, 4], &ramp());
    let src = TextureSource::new(ShapesFile::parse(zero).unwrap());
    let alpha = |cutout| src.get(TexKey { desc: 17 << 8, orient: Orient::WallPlain, cutout }).unwrap().rgba[3];
    assert_eq!((alpha(false), alpha(true)), (255, 0));
    // Bad requests are errors, not panics.
    assert!(src.get(TexKey { desc: 17 << 8 | 9, orient: Orient::Wall, cutout: false }).is_err());
    assert!(src.get(TexKey { desc: 3 << 8, orient: Orient::Wall, cutout: false }).is_err());
    // Run-length bitmaps read the same way, and truncated or scribbled files never panic.
    let rle = synthetic_file(2, 2, true, true, &[1, 2, 3, 4], &ramp());
    let src = TextureSource::new(ShapesFile::parse(rle.clone()).unwrap());
    let key = TexKey { desc: 17 << 8, orient: Orient::WallPlain, cutout: false };
    assert_eq!(src.get(key).unwrap().rgba[0] / 16, 1);
    for cut in 0..rle.len() {
        if let Ok(f) = ShapesFile::parse(rle[..cut].to_vec()) {
            let _ = TextureSource::new(f).get(key);
        }
    }
}

#[test]
fn floor_materials_get_textures_and_converted_offsets() {
    use crate::shapes::{synthetic_file, ShapesFile};
    use crate::tex::TextureSource;
    let shapes = synthetic_file(2, 2, true, false, &[1, 2, 3, 4], &ramp());
    let file = WadFile::parse(container(&two_square_level_with_floor(17 << 8, [16, 24]), "Tex")).unwrap();
    let opts = Options { textures: Some(TextureSource::new(ShapesFile::parse(shapes).unwrap())), ..Default::default() };
    let (level, report) = crate::import_level(&file, 0, &opts).unwrap();
    let floor = &level.cells[0].floor;
    let m = &level.materials[floor.material as usize];
    assert_eq!((m.name.as_str(), m.texture.as_deref()), ("tex_c17_b0_f", Some("textures/tex_c17_b0_f.png")));
    assert_eq!(floor.offset, [16, 1024 - 24]); // v is negated: native +y is the source's -y
    assert_eq!(report.textures.len(), 1);
    assert!(m.color.iter().any(|&c| c > 0.0));
    // Without a shapes file the same level keeps flat colours and raw offsets.
    let (flat, _) = crate::import_level(&file, 0, &Options::default()).unwrap();
    assert!(flat.materials.iter().all(|m| m.texture.is_none()));
    assert_eq!(flat.cells[0].floor.offset, [16, 24]);
}

#[test]
fn coincident_vertices_merge_and_edge_spawn_moves_inside() {
    // Two squares that do not share endpoint indices but touch along x = 1024 at equal coordinates.
    let mut pnts = Vec::new();
    for (x, y) in [(0, 0), (1024, 0), (1024, 1024), (0, 1024), (1024, 0), (2048, 0), (2048, 1024), (1024, 1024)] {
        be16(&mut pnts, x);
        be16(&mut pnts, y);
    }
    let mut lins = Vec::new();
    for (a, b) in [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4)] {
        line(&mut lins, a, b);
    }
    let mut polys = Vec::new();
    poly(&mut polys, [0, 1, 2, 3], [0, 1, 2, 3], 0, 1024);
    poly(&mut polys, [4, 5, 6, 7], [4, 5, 6, 7], 0, 1024);
    let mut objs = Vec::new();
    for v in [3, 0, 0, 0, 0, 512, 0, 0] {
        be16(&mut objs, v); // player start exactly on the first square's west edge
    }
    let level = chunk_chain(&[(b"PNTS", pnts), (b"LINS", lins), (b"POLY", polys), (b"OBJS", objs)]);
    let file = WadFile::parse(container(&level, "Merge")).unwrap();
    let (level, report) = crate::import_level(&file, 0, &Options::default()).unwrap();
    assert_eq!(level.vertices.len(), 6);
    let s = &level.spawns[0];
    assert!(s.pos[0] > 0 && convert::spawn_inside(&level, s));
    assert_eq!(report.counts.get("spawn_nudged_off_cell_edge"), Some(&1));
}

/// Palette entry 0 (blue) and 1 (magenta) are colour keys: whatever the orientation and use, no
/// opaque texel keeps one, strays take their surroundings' colour, and skies never glow.
#[test]
fn colour_keys_never_survive_and_skies_have_no_glow() {
    use crate::shapes::{synthetic_file, ShapesFile};
    use crate::tex::{Orient, TexKey, TextureSource};
    let clut = [[0, 0, 0xffff], [0xffff, 0, 0xffff], [0x6000, 0x6000, 0x6000], [0xffff, 0xffff, 0xffff]];
    let n = 32usize;
    // Grey with a white lamp, a see-through hole, and stray texels of both keys.
    let texels: Vec<u8> = (0..n * n)
        .map(|i| match (i % n, i / n) {
            (4..=11, 4..=11) => 3,
            (18..=28, 18..=28) => 0,
            (20, 5) => 0,
            (15, 15) | (24, 8) => 1,
            _ => 2,
        })
        .collect();
    let src = TextureSource::new(ShapesFile::parse(synthetic_file(n as i16, n as i16, true, false, &texels, &clut)).unwrap());
    for orient in [Orient::WallPlain, Orient::Wall, Orient::Floor, Orient::Sky] {
        for cutout in [false, true] {
            let r = src.get(TexKey { desc: 17 << 8, orient, cutout }).unwrap();
            for p in r.rgba.chunks(4).filter(|p| p[3] > 0) {
                assert!(p[0] == p[1] && p[1] == p[2], "{orient:?}: coloured texel {p:?}");
            }
            assert_eq!(r.rgba.chunks(4).filter(|p| p[3] == 0).count(), if cutout { 122 } else { 0 });
            assert_eq!(r.rgba.chunks(4).filter(|p| p[..3] == [0, 0, 0] && p[3] > 0).count(), if cutout { 0 } else { 121 });
            assert_eq!(r.glow.is_some(), orient != Orient::Sky);
        }
    }
}

/// Glow extraction keeps a solid lamp-sized white block on a dark wall and ignores isolated
/// white dither speckle (and a material without `glow` still loads: the field is optional).
#[test]
fn glow_mask_keeps_lamps_and_ignores_speckle() {
    let (w, h) = (64usize, 64usize);
    let mut rgba = vec![0u8; w * h * 4];
    for (i, px) in rgba.chunks_mut(4).enumerate() {
        let (x, y) = (i % w, i / w);
        let lamp = (10..18).contains(&x) && (20..26).contains(&y);
        // Single white texels every 5 texels: speckle, never two adjacent.
        let speck = x % 5 == 0 && y % 5 == 0 && x > 30;
        let v = if lamp || speck { 255 } else { 40 };
        px.copy_from_slice(&[v, v, v, 255]);
    }
    let mask = crate::glow::detect(w, h, &rgba).expect("the lamp qualifies").mask;
    for (i, &m) in mask.iter().enumerate() {
        let (x, y) = (i % w, i / w);
        let lamp = (10..18).contains(&x) && (20..26).contains(&y);
        assert_eq!(m != 0, lamp, "texel {x},{y}");
    }
    // Speckle alone: no mask at all.
    for (i, px) in rgba.chunks_mut(4).enumerate() {
        if (i % w) < 30 {
            px.copy_from_slice(&[40, 40, 40, 255]);
        }
    }
    assert!(crate::glow::detect(w, h, &rgba).is_none());

    let level = sl_map::Level::from_json(
        r#"{"version":1,"name":"t","vertices":[],"cells":[],"materials":[{"name":"m","color":[1,1,1],"texture":"a.png"}]}"#,
    )
    .expect("a material without glow deserialises");
    assert_eq!(level.materials[0].glow, None);
}

#[test]
fn first_game_shapes_resource_fork_and_opcode_rle() {
    use crate::shapes::{synthetic_file, ShapesFile};
    // A collection taken from the later layout, with its bitmap rows re-coded as opcode runs
    // (n>0 literal bytes, n<0 skip, 0 ends the row), wrapped as a `.256` resource with id 145.
    let plain = synthetic_file(2, 2, false, false, &[1, 2, 3, 4], &ramp());
    let mut coll = plain[32 * 32..].to_vec();
    let bm_start = coll.len() - (10 + 16 + 12 + 4);
    coll.truncate(bm_start + 10 + 16 + 12);
    coll[bm_start + 4..bm_start + 6].copy_from_slice(&(-1i16).to_be_bytes()); // bytes per row = RLE
    for row in [[1u8, 2], [3, 4]] {
        coll.extend_from_slice(&[0, 2, row[0], row[1], 0, 0]); // literal run of 2, end of row
    }
    let mut rf = vec![0u8; 16];
    let mut data = (coll.len() as u32).to_be_bytes().to_vec();
    data.extend_from_slice(&coll);
    rf[0..4].copy_from_slice(&16u32.to_be_bytes());
    let map_off = 16 + data.len();
    rf[4..8].copy_from_slice(&(map_off as u32).to_be_bytes());
    rf[8..12].copy_from_slice(&(data.len() as u32).to_be_bytes());
    rf.extend_from_slice(&data);
    let mut map = vec![0u8; 24];
    map.extend_from_slice(&28u16.to_be_bytes()); // type list offset
    map.extend_from_slice(&[0, 0]);
    map.extend_from_slice(&0u16.to_be_bytes()); // one type
    map.extend_from_slice(b".256");
    map.extend_from_slice(&0u16.to_be_bytes()); // one resource
    map.extend_from_slice(&10u16.to_be_bytes()); // reference list offset from type list
    map.extend_from_slice(&145i16.to_be_bytes());
    map.extend_from_slice(&[0xff, 0xff, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    rf[12..16].copy_from_slice(&(map.len() as u32).to_be_bytes());
    rf.extend_from_slice(&map);
    let f = ShapesFile::parse(rf).unwrap();
    assert!(f.has_collection(17));
    assert!(!f.has_collection(16));
    let bm = f.collection(17).unwrap().bitmap(0).unwrap();
    assert_eq!((bm.width, bm.height), (2, 2));
}

#[test]
fn switches_triggers_and_platform_flags_are_imported() {
    use crate::raw::{RawPlat, RawSide, Tex, SIDE_PANEL};
    let file = WadFile::parse(container(&two_square_level(), "Pair")).unwrap();
    let mut raw = RawLevel::read(&file, 0).unwrap();
    // Polygon 1 is a lift that only a switch or trigger operates; polygon 0 triggers it, and a
    // platform-switch panel on polygon 0's first line also points at it.
    raw.polys[1].ptype = 5;
    raw.polys[0].ptype = 7;
    raw.polys[0].permutation = 1;
    raw.plats.push(RawPlat {
        ptype: 3,
        speed: 10,
        max_height: 1000,
        min_height: 256,
        flags: 1 << 6, // comes from floor, not player-controllable
        polygon: 1,
        tag: 4,
        extents: None,
    });
    let tex = Tex { x0: 0, y0: 0, texture: 0xffff };
    raw.sides.push(RawSide {
        stype: 0,
        flags: SIDE_PANEL,
        primary: tex,
        secondary: tex,
        transparent: tex,
        primary_xfer: 0,
        secondary_xfer: 0,
        transparent_xfer: 0,
        primary_light: -1,
        secondary_light: -1,
        transparent_light: -1,
        panel_type: 5,
        panel_perm: 1,
    });
    raw.lines[0].cw_side = 0;
    let (level, _) = convert(&raw, &Options::default());
    let plat = level.cells[1].platform.as_ref().unwrap();
    assert!(!plat.auto && plat.channel == 4);
    let t = level.cells[0].trigger.unwrap();
    assert_eq!((t.effect, t.target), (sl_map::TriggerEffect::PlatformOn, 1));
    let sw = level.cells[0].edges.iter().find_map(|e| e.switch).unwrap();
    assert_eq!((sw.kind, sw.target), (sl_map::SwitchKind::Platform, 1));
    assert!(level.validate().iter().all(|i| i.severity != sl_map::Severity::Error), "{:?}", level.validate());
    // Targets that are not platforms are dropped rather than left dangling.
    raw.plats.clear();
    raw.polys[1].ptype = 0;
    let (level, _) = convert(&raw, &Options::default());
    assert!(level.cells[0].trigger.is_none() && level.cells[0].edges.iter().all(|e| e.switch.is_none()));
}

#[test]
fn lamp_blob_found_in_a_dark_fixture_and_not_in_plain_junk() {
    // 24x32 sprite: dark metal body, a 6x8 hot yellow-white lamp near the top.
    let (w, h) = (24usize, 32usize);
    let mut img = vec![0u8; w * h * 4];
    for y in 4..30 {
        for x in 4..20 {
            img[(y * w + x) * 4..][..4].copy_from_slice(&[50, 52, 58, 255]);
        }
    }
    let plain = img.clone();
    for y in 8..16 {
        for x in 9..15 {
            img[(y * w + x) * 4..][..4].copy_from_slice(&[255, 240, 150, 255]);
        }
    }
    let extent = [-0.25, 0.25, 0.0, 0.7];
    let lamp = crate::scenery::find_lamp(w, h, &img, extent, "short light").expect("lamp found");
    assert!(lamp.from_pixels && lamp.color[0] >= 0.99 && lamp.color[2] < lamp.color[0]);
    assert!(lamp.y_frac > 0.2 && lamp.y_frac < 0.5, "lit part is in the upper half: {}", lamp.y_frac);
    assert!(lamp.radius > 0.02 && lamp.radius < 0.2);
    assert!(crate::scenery::find_lamp(w, h, &plain, extent, "rocks").is_none());
    // A white highlight on something not called a lamp does not count.
    assert!(crate::scenery::find_lamp(w, h, &img, extent, "ribcage").is_none());
}
