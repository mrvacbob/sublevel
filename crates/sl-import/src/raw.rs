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

/// One texture layer of a side, with its light and transfer mode.
#[derive(Debug, Clone, Copy)]
pub struct Layer {
    pub tex: Tex,
    pub light: i16,
    pub xfer: i16,
}

impl RawSide {
    pub fn primary(&self) -> Layer {
        Layer { tex: self.primary, light: self.primary_light, xfer: self.primary_xfer }
    }
    pub fn secondary(&self) -> Layer {
        Layer { tex: self.secondary, light: self.secondary_light, xfer: self.secondary_xfer }
    }
    pub fn transparent(&self) -> Layer {
        Layer { tex: self.transparent, light: self.transparent_light, xfer: self.transparent_xfer }
    }
}

/// Line flag: solid (blocks movement even when the line is a portal).
pub const LINE_SOLID: u16 = 0x4000;

/// Side flag: carries a control panel.
pub const SIDE_PANEL: u16 = 1 << 1;

#[derive(Debug, Clone, Copy)]
pub struct RawPoly {
    pub ptype: i16,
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
    /// ceiling).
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

/// Decode every `size`-byte record of the chunk tagged `what` (none if it is absent).
fn records<T>(wad: &Wad, what: &'static str, size: usize, mut record: impl FnMut(&mut Reader) -> Result<T>) -> Result<Vec<T>> {
    let data = what.as_bytes().first_chunk().and_then(|t| wad.get(tag(t))).unwrap_or(&[]);
    if data.len() % size != 0 {
        return Err(ImportError::Bad(format!("{what} chunk length {} is not a multiple of {size}", data.len())));
    }
    let mut r = Reader::new(data, what);
    (0..data.len() / size).map(|_| record(&mut r)).collect()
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
        let data_version = file.header.data_version;
        let first_gen = data_version == 0;
        Ok(RawLevel {
            name: level_name(file, index, &wad),
            data_version,
            points: read_points(&wad)?,
            lines: records(&wad, "LINS", 32, line)?,
            sides: records(&wad, "SIDS", 64, side)?,
            polys: records(&wad, "POLY", 128, |r| polygon(r, first_gen))?,
            lights: if first_gen { records(&wad, "LITE", 32, first_gen_light)? } else { records(&wad, "LITE", 100, light)? },
            media: records(&wad, "medi", 32, media)?,
            plats: read_platforms(&wad)?,
            objects: records(&wad, "OBJS", 16, object)?,
        })
    }
}

/// Plain 4-byte points, or the 16-byte endpoint records.
fn read_points(wad: &Wad) -> Result<Vec<[i16; 2]>> {
    let points = records(wad, "PNTS", 4, |r| Ok([r.i16()?, r.i16()?]))?;
    if !points.is_empty() {
        return Ok(points);
    }
    records(wad, "EPNT", 16, |r| {
        r.skip(6)?; // flags, highest floor, lowest ceiling
        let point = [r.i16()?, r.i16()?];
        r.skip(6)?; // transformed point, supporting polygon
        Ok(point)
    })
}

fn line(r: &mut Reader) -> Result<RawLine> {
    let ep = [r.i16()?, r.i16()?];
    let flags = r.u16()?;
    r.skip(6)?; // length, adjacent heights
    let cw_side = r.i16()?;
    let ccw_side = r.i16()?;
    r.skip(4 + 12)?; // owners, unused
    Ok(RawLine { ep, flags, cw_side, ccw_side })
}

fn side(r: &mut Reader) -> Result<RawSide> {
    let stype = r.i16()?;
    let flags = r.u16()?;
    let primary = tex(r)?;
    let secondary = tex(r)?;
    let transparent = tex(r)?;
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
    Ok(RawSide {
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
    })
}

/// First-generation maps have no liquids and no texture origins.
fn polygon(r: &mut Reader, first_gen: bool) -> Result<RawPoly> {
    let ptype = r.i16()?;
    r.skip(2)?; // flags
    let permutation = r.i16()?;
    let nverts = r.u16()?;
    let mut ep = [0i16; 8];
    let mut lines = [0i16; 8];
    for v in ep.iter_mut().chain(&mut lines) {
        *v = r.i16()?;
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
    let media_index = r.i16()?;
    r.skip(2 + 6 + 2)?; // media light, sound indexes, unused
    Ok(RawPoly {
        ptype,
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
        floor_origin: if first_gen { [0, 0] } else { floor_origin },
        ceil_origin: if first_gen { [0, 0] } else { ceil_origin },
        media_index: if first_gen { NONE } else { media_index },
    })
}

fn first_gen_light(r: &mut Reader) -> Result<RawLight> {
    r.skip(2)?; // flags
    let ltype = r.i16()?;
    let mode = r.i16()?;
    r.skip(2)?; // phase
    let min = fixed01(r.i32()?);
    let max = fixed01(r.i32()?);
    let period_ticks = r.i16()?;
    r.skip(4 + 10)?;
    let initially_active = matches!(mode, 0 | 1);
    let (rest, alt) = if initially_active { (max, min) } else { (min, max) };
    let anim = match ltype {
        2 | 4 | 6 => 3,
        3 => 2,
        5 => 1,
        _ => 0,
    };
    Ok(RawLight { rest, alt, anim, period_ticks, initially_active, tag: 0 })
}

fn light(r: &mut Reader) -> Result<RawLight> {
    r.skip(2)?; // type
    let flags = r.u16()?;
    r.skip(2)?; // phase
    let active = light_spec(r)?;
    r.skip(14 + 14)?; // secondary/becoming active
    let inactive = light_spec(r)?;
    r.skip(14 + 14)?; // secondary/becoming inactive
    let tag = r.i16()?;
    r.skip(8)?; // unused
    let initially_active = flags & 1 != 0;
    let ((function, period_ticks, rest), (_, _, alt)) = if initially_active { (active, inactive) } else { (inactive, active) };
    let anim = match function {
        2 => 1,
        3 => 3,
        _ => 0,
    };
    Ok(RawLight { rest: fixed01(rest), alt: fixed01(alt), anim, period_ticks, initially_active, tag })
}

fn media(r: &mut Reader) -> Result<RawMedia> {
    let kind = r.i16()?;
    r.skip(2)?; // flags
    let light_index = r.i16()?;
    r.skip(4)?; // current
    let low = r.i16()?;
    let high = r.i16()?;
    r.skip(4)?; // origin
    let height = r.i16()?;
    r.skip(4 + 2 + 2 + 4)?;
    Ok(RawMedia { kind, light_index, low, high, height })
}

/// Platform records. Preprocessed (shipped) maps carry the 140-byte runtime records, with the
/// extents already worked out, instead of the static ones, which win if a map has both.
fn read_platforms(wad: &Wad) -> Result<Vec<RawPlat>> {
    let fixed = records(wad, "plat", 32, static_platform)?;
    let runtime = records(wad, "PLAT", 140, runtime_platform)?;
    Ok(if fixed.is_empty() { runtime } else { fixed })
}

fn static_platform(r: &mut Reader) -> Result<RawPlat> {
    let ptype = r.i16()?;
    let speed = r.i16()?;
    r.skip(2)?; // delay
    let max_height = r.i16()?;
    let min_height = r.i16()?;
    let flags = r.u32()?;
    let polygon = r.i16()?;
    let tag = r.i16()?;
    r.skip(14)?;
    Ok(RawPlat { ptype, speed, max_height, min_height, flags, polygon, tag, extents: None })
}

fn runtime_platform(r: &mut Reader) -> Result<RawPlat> {
    let ptype = r.i16()?;
    let flags = r.u32()?;
    let speed = r.i16()?;
    r.skip(2)?; // delay
    let extents = Some([r.i16()?, r.i16()?, r.i16()?, r.i16()?]);
    let polygon = r.i16()?;
    // Dynamic flags, heights, restart timer, endpoint owners (64), parent index.
    r.skip(94 - 20)?;
    let tag = r.i16()?;
    r.skip(140 - 96)?;
    Ok(RawPlat { ptype, speed, max_height: NONE, min_height: NONE, flags, polygon, tag, extents })
}

fn object(r: &mut Reader) -> Result<RawObject> {
    Ok(RawObject {
        otype: r.i16()?,
        index: r.i16()?,
        facing: r.i16()?,
        polygon: r.i16()?,
        x: r.i16()?,
        y: r.i16()?,
        z: r.i16()?,
        flags: r.u16()?,
    })
}
