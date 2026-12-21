//! Raw per-level records, decoded from chunk bytes (big-endian, fixed record sizes).

use crate::wad::{c_string, tag, ImportError, Reader, Result, Wad, WadFile};

pub const NONE: i16 = -1;
pub const UNONE: u16 = 0xffff;

#[derive(Debug, Clone, Copy, Default)]
pub struct Tex {
    pub x0: i16,
    pub y0: i16,
    pub texture: u16,
}

#[derive(Debug, Clone, Copy)]
pub struct RawLine {
    pub ep: [i16; 2],
    pub flags: u16,
    pub cw_side: i16,
    pub ccw_side: i16,
}

#[derive(Debug, Clone, Copy)]
pub struct RawSide {
    pub stype: i16,
    pub flags: u16,
    pub primary: Tex,
    pub secondary: Tex,
    pub transparent: Tex,
    pub primary_xfer: i16,
    pub secondary_xfer: i16,
    pub transparent_xfer: i16,
    pub primary_light: i16,
    pub secondary_light: i16,
    pub transparent_light: i16,
    /// Control panel: type index and permutation (only meaningful with `flags & SIDE_PANEL`).
    pub panel_type: i16,
    pub panel_perm: i16,
}

/// Line flag: solid (blocks movement even when the line is a portal).
pub const LINE_SOLID: u16 = 0x4000;

/// Side flag bits.
pub const SIDE_PANEL: u16 = 1 << 1;
pub const SIDE_REPAIR: u16 = 1 << 2;
pub const SIDE_DESTRUCTIVE: u16 = 1 << 3;
pub const SIDE_LIGHTED: u16 = 1 << 4;

#[derive(Debug, Clone, Copy)]
pub struct RawPoly {
    pub ptype: i16,
    pub flags: u16,
    pub permutation: i16,
    pub nverts: u16,
    pub ep: [i16; 8],
    pub lines: [i16; 8],
    pub floor_tex: u16,
    pub ceil_tex: u16,
    pub floor_h: i16,
    pub ceil_h: i16,
    pub floor_light: i16,
    pub ceil_light: i16,
    pub floor_xfer: i16,
    pub ceil_xfer: i16,
    pub floor_origin: [i16; 2],
    pub ceil_origin: [i16; 2],
    pub media_index: i16,
}

/// A light reduced to what a static viewer needs.
#[derive(Debug, Clone, Copy)]
pub struct RawLight {
    /// Rest intensity (initial state), 0..1.
    pub rest: f32,
    /// The other extreme, 0..1.
    pub alt: f32,
    /// 0 none, 1 smooth, 2 blink, 3 flicker.
    pub anim: u8,
    pub period_ticks: i16,
    pub initially_active: bool,
    /// Link tag shared with tag switches (0 = none; later record layout only).
    pub tag: i16,
}

#[derive(Debug, Clone, Copy)]
pub struct RawMedia {
    pub kind: i16,
    pub light_index: i16,
    pub low: i16,
    pub high: i16,
    pub height: i16,
}

#[derive(Debug, Clone, Copy)]
pub struct RawPlat {
    pub ptype: i16,
    pub speed: i16,
    pub max_height: i16,
    pub min_height: i16,
    pub flags: u32,
    pub polygon: i16,
    /// Link tag shared with tag switches (0 = none).
    pub tag: i16,
    /// Preprocessed maps store the computed extents: (min floor, max floor, min ceiling, max
    /// ceiling) and the initial floor and ceiling heights.
    pub extents: Option<[i16; 4]>,
}

#[derive(Debug, Clone, Copy)]
pub struct RawObject {
    pub otype: i16,
    pub index: i16,
    pub facing: i16,
    pub polygon: i16,
    pub x: i16,
    pub y: i16,
    pub z: i16,
    /// Placement flags; bit 1 (0x0002) = hanging from the ceiling (z is then a delta below it).
    pub flags: u16,
}

#[derive(Debug, Clone, Default)]
pub struct RawLevel {
    pub name: String,
    /// Container data version (0 = first-generation records, 1/2 = later).
    pub data_version: i16,
    pub points: Vec<[i16; 2]>,
    pub lines: Vec<RawLine>,
    pub sides: Vec<RawSide>,
    pub polys: Vec<RawPoly>,
    pub lights: Vec<RawLight>,
    pub media: Vec<RawMedia>,
    pub plats: Vec<RawPlat>,
    pub objects: Vec<RawObject>,
}

fn records<'a>(wad: &Wad<'a>, t: &[u8; 4], size: usize, what: &'static str) -> Result<(Reader<'a>, usize)> {
    let data = wad.get(tag(t)).unwrap_or(&[]);
    if data.len() % size != 0 {
        return Err(ImportError::Bad(format!("{what} chunk length {} is not a multiple of {size}", data.len())));
    }
    Ok((Reader::new(data, what), data.len() / size))
}

fn tex(r: &mut Reader) -> Result<Tex> {
    Ok(Tex { x0: r.i16()?, y0: r.i16()?, texture: r.u16()? })
}

fn fixed01(v: i32) -> f32 {
    (v as f32 / 65536.0).clamp(0.0, 1.0)
}

/// Light-function spec in the later record layout: function, period, delta_period, intensity,
/// delta_intensity.
fn light_spec(r: &mut Reader) -> Result<(i16, i16, i32)> {
    let function = r.i16()?;
    let period = r.i16()?;
    let _dp = r.i16()?;
    let intensity = r.i32()?;
    let _di = r.i32()?;
    Ok((function, period, intensity))
}

/// Level name and polygon count without decoding the whole level.
pub fn summary(file: &WadFile, index: usize) -> Result<(String, usize)> {
    let wad = file.wad(index)?;
    Ok((level_name(file, index, &wad), wad.get(tag(b"POLY")).map_or(0, |d| d.len() / 128)))
}

fn level_name(file: &WadFile, index: usize, wad: &Wad) -> String {
    let app = file.app_data(index);
    if app.len() >= 74 {
        c_string(&app[8..74])
    } else if let Some(m) = wad.get(tag(b"Minf")) {
        m.get(18..84).map(c_string).unwrap_or_default()
    } else {
        String::new()
    }
}

impl RawLevel {
    pub fn read(file: &WadFile, index: usize) -> Result<RawLevel> {
        let wad = file.wad(index)?;
        let mut lvl = RawLevel { data_version: file.header.data_version, ..Default::default() };

        lvl.name = level_name(file, index, &wad);

        // Points: plain 4-byte points, or the 16-byte endpoint records.
        let (mut r, n) = records(&wad, b"PNTS", 4, "PNTS")?;
        if n > 0 {
            for _ in 0..n {
                lvl.points.push([r.i16()?, r.i16()?]);
            }
        } else {
            let (mut r, n) = records(&wad, b"EPNT", 16, "EPNT")?;
            for _ in 0..n {
                r.skip(6)?; // flags, highest floor, lowest ceiling
                lvl.points.push([r.i16()?, r.i16()?]);
                r.skip(6)?; // transformed point, supporting polygon
            }
        }

        let (mut r, n) = records(&wad, b"LINS", 32, "LINS")?;
        for _ in 0..n {
            let ep = [r.i16()?, r.i16()?];
            let flags = r.u16()?;
            r.skip(6)?; // length, adjacent heights
            let cw_side = r.i16()?;
            let ccw_side = r.i16()?;
            r.skip(4 + 12)?; // owners, unused
            lvl.lines.push(RawLine { ep, flags, cw_side, ccw_side });
        }

        let (mut r, n) = records(&wad, b"SIDS", 64, "SIDS")?;
        for _ in 0..n {
            let stype = r.i16()?;
            let flags = r.u16()?;
            let primary = tex(&mut r)?;
            let secondary = tex(&mut r)?;
            let transparent = tex(&mut r)?;
            r.skip(16)?; // exclusion zone
            let panel_type = r.i16()?;
            let panel_perm = r.i16()?;
            let primary_xfer = r.i16()?;
            let secondary_xfer = r.i16()?;
            let transparent_xfer = r.i16()?;
            r.skip(4)?; // polygon, line
            let primary_light = r.i16()?;
            let secondary_light = r.i16()?;
            let transparent_light = r.i16()?;
            r.skip(4 + 2)?; // ambient delta, unused
            lvl.sides.push(RawSide {
                stype,
                flags,
                primary,
                secondary,
                transparent,
                primary_xfer,
                secondary_xfer,
                transparent_xfer,
                primary_light,
                secondary_light,
                transparent_light,
                panel_type,
                panel_perm,
            });
        }

        let (mut r, n) = records(&wad, b"POLY", 128, "POLY")?;
        for _ in 0..n {
            let ptype = r.i16()?;
            let flags = r.u16()?;
            let permutation = r.i16()?;
            let nverts = r.u16()?;
            let mut ep = [0i16; 8];
            let mut lines = [0i16; 8];
            for e in ep.iter_mut() {
                *e = r.i16()?;
            }
            for l in lines.iter_mut() {
                *l = r.i16()?;
            }
            let floor_tex = r.u16()?;
            let ceil_tex = r.u16()?;
            let floor_h = r.i16()?;
            let ceil_h = r.i16()?;
            let floor_light = r.i16()?;
            let ceil_light = r.i16()?;
            r.skip(4 + 2 + 6)?; // area, first object, exclusion zone bookkeeping
            let floor_xfer = r.i16()?;
            let ceil_xfer = r.i16()?;
            r.skip(16 + 4 + 4 + 16)?; // adjacent, neighbours, centre, side indexes
            let floor_origin = [r.i16()?, r.i16()?];
            let ceil_origin = [r.i16()?, r.i16()?];
            let mut media_index = r.i16()?;
            r.skip(2 + 6 + 2)?; // media light, sound indexes, unused
            if file.header.data_version == 0 {
                // First-generation maps have no liquids and no texture origins.
                media_index = NONE;
            }
            lvl.polys.push(RawPoly {
                ptype,
                flags,
                permutation,
                nverts,
                ep,
                lines,
                floor_tex,
                ceil_tex,
                floor_h,
                ceil_h,
                floor_light,
                ceil_light,
                floor_xfer,
                ceil_xfer,
                floor_origin: if file.header.data_version == 0 { [0, 0] } else { floor_origin },
                ceil_origin: if file.header.data_version == 0 { [0, 0] } else { ceil_origin },
                media_index,
            });
        }

        if file.header.data_version == 0 {
            let (mut r, n) = records(&wad, b"LITE", 32, "LITE")?;
            for _ in 0..n {
                let _flags = r.u16()?;
                let ltype = r.i16()?;
                let mode = r.i16()?;
                let _phase = r.i16()?;
                let min = fixed01(r.i32()?);
                let max = fixed01(r.i32()?);
                let period = r.i16()?;
                r.skip(4 + 10)?;
                let active = matches!(mode, 0 | 1);
                let (rest, alt) = if active { (max, min) } else { (min, max) };
                let anim = match ltype {
                    2 | 4 | 6 => 3,
                    3 => 2,
                    5 => 1,
                    _ => 0,
                };
                lvl.lights.push(RawLight { rest, alt, anim, period_ticks: period, initially_active: active, tag: 0 });
            }
        } else {
            let (mut r, n) = records(&wad, b"LITE", 100, "LITE")?;
            for _ in 0..n {
                r.skip(2)?; // type
                let flags = r.u16()?;
                r.skip(2)?; // phase
                let pa = light_spec(&mut r)?;
                r.skip(14)?; // secondary active
                r.skip(14)?; // becoming active
                let pi = light_spec(&mut r)?;
                r.skip(14 + 14)?; // secondary/becoming inactive
                let tag = r.i16()?;
                r.skip(8)?; // unused
                let active = flags & 1 != 0;
                let (cur, other) = if active { (pa, pi) } else { (pi, pa) };
                let anim = match cur.0 {
                    2 => 1,
                    3 => 3,
                    _ => 0,
                };
                lvl.lights.push(RawLight {
                    rest: fixed01(cur.2),
                    alt: fixed01(other.2),
                    anim,
                    period_ticks: cur.1,
                    initially_active: active,
                    tag,
                });
            }
        }

        let (mut r, n) = records(&wad, b"medi", 32, "medi")?;
        for _ in 0..n {
            let kind = r.i16()?;
            r.skip(2)?; // flags
            let light_index = r.i16()?;
            r.skip(4)?; // current
            let low = r.i16()?;
            let high = r.i16()?;
            r.skip(4)?; // origin
            let height = r.i16()?;
            r.skip(4 + 2 + 2 + 4)?;
            lvl.media.push(RawMedia { kind, light_index, low, high, height });
        }

        let (mut r, n) = records(&wad, b"plat", 32, "plat")?;
        for _ in 0..n {
            let ptype = r.i16()?;
            let speed = r.i16()?;
            r.skip(2)?; // delay
            let max_height = r.i16()?;
            let min_height = r.i16()?;
            let flags = r.u32()?;
            let polygon = r.i16()?;
            let tag = r.i16()?;
            r.skip(14)?;
            lvl.plats.push(RawPlat { ptype, speed, max_height, min_height, flags, polygon, tag, extents: None });
        }
        // Preprocessed (shipped) maps carry the 140-byte runtime records instead, with the
        // extents already worked out. They take precedence over the static ones.
        let (mut r, n) = records(&wad, b"PLAT", 140, "PLAT")?;
        if n > 0 && lvl.plats.is_empty() {
            for _ in 0..n {
                let ptype = r.i16()?;
                let flags = r.u32()?;
                let speed = r.i16()?;
                r.skip(2)?; // delay
                let ext = [r.i16()?, r.i16()?, r.i16()?, r.i16()?];
                let polygon = r.i16()?;
                // Dynamic flags, heights, restart timer, endpoint owners (64), parent index.
                r.skip(94 - 20)?;
                let tag = r.i16()?;
                r.skip(140 - 96)?;
                lvl.plats.push(RawPlat { ptype, speed, max_height: NONE, min_height: NONE, flags, polygon, tag, extents: Some(ext) });
            }
        }

        let (mut r, n) = records(&wad, b"OBJS", 16, "OBJS")?;
        for _ in 0..n {
            let otype = r.i16()?;
            let index = r.i16()?;
            let facing = r.i16()?;
            let polygon = r.i16()?;
            let x = r.i16()?;
            let y = r.i16()?;
            let z = r.i16()?;
            let flags = r.u16()?;
            lvl.objects.push(RawObject { otype, index, facing, polygon, x, y, z, flags });
        }

        Ok(lvl)
    }
}
