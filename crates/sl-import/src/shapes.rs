//! Reader for the big-endian "shapes" container: 32 collection headers, then per-collection
//! blocks holding a colour-table array, shape tables and bitmaps. 8-bit data only.
//!
//! Everything is bounds-checked; malformed input yields `ImportError`, never a panic.

use crate::wad::{macbinary_data_fork, ImportError, Reader, Result};

pub const COLLECTIONS: usize = 32;
const HEADER_BYTES: usize = 32;
const COLLECTION_HEADER_BYTES: usize = 544;
const COLUMN_ORDER: u16 = 0x8000;
const MAX_DIM: usize = 4096;
const MAX_COUNT: usize = 4096;

#[derive(Debug, Clone, Copy)]
struct Header {
    offset: i32,
    offset16: i32,
}

pub struct ShapesFile {
    data: Vec<u8>,
    headers: Vec<Header>,
}

/// One colour-table entry, 8 bits per channel.
pub type Rgb = [u8; 3];

/// A decoded collection: colour tables plus accessors for shapes and bitmaps.
pub struct Collection<'a> {
    data: &'a [u8],
    pub color_count: usize,
    pub clut_count: usize,
    /// `clut_count * color_count` entries, table-major.
    pub colors: Vec<Rgb>,
    /// bitmap index per low-level shape.
    shape_bitmap: Vec<i16>,
    bitmap_offsets: Vec<u32>,
}

/// An 8-bit indexed bitmap in its stored order. Gaps in run-length data are index 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bitmap {
    pub width: usize,
    pub height: usize,
    pub column_order: bool,
    pub rle: bool,
    /// `rows * row_len` bytes: stored rows are columns when `column_order`, else scanlines.
    pub stored: Vec<u8>,
}

impl Bitmap {
    /// Pixel index at image column `x`, row `y` (row 0 is the top as stored).
    pub fn at(&self, x: usize, y: usize) -> u8 {
        if self.column_order {
            self.stored[x * self.height + y]
        } else {
            self.stored[y * self.width + x]
        }
    }
}

fn bad(msg: impl Into<String>) -> ImportError {
    ImportError::Bad(msg.into())
}

impl ShapesFile {
    pub fn parse(data: Vec<u8>) -> Result<ShapesFile> {
        match Self::parse_plain(data.clone()) {
            Ok(f) => Ok(f),
            Err(first) => match macbinary_data_fork(&data) {
                Some(fork) => Self::parse_plain(fork.to_vec()).map_err(|_| first),
                None => Err(first),
            },
        }
    }

    fn parse_plain(data: Vec<u8>) -> Result<ShapesFile> {
        let mut r = Reader::new(&data, "shapes collection headers");
        let mut headers = Vec::with_capacity(COLLECTIONS);
        let mut present = 0;
        for _ in 0..COLLECTIONS {
            let rec = r.take(HEADER_BYTES)?;
            let mut h = Reader::new(rec, "collection header");
            h.skip(4)?; // status, flags
            let offset = h.i32()?;
            let _length = h.i32()?;
            let offset16 = h.i32()?;
            for o in [offset, offset16] {
                if o != -1 && (o < 0 || o as usize + COLLECTION_HEADER_BYTES > data.len()) {
                    return Err(bad("not a recognised shapes file (collection offset outside the file)"));
                }
            }
            present += (offset != -1 || offset16 != -1) as usize;
            headers.push(Header { offset, offset16 });
        }
        if present == 0 {
            return Err(bad("not a recognised shapes file (no collections)"));
        }
        Ok(ShapesFile { data, headers })
    }

    /// Whether the file has 8-bit data for this collection.
    pub fn has_collection(&self, index: usize) -> bool {
        self.headers.get(index).is_some_and(|h| h.offset != -1)
    }

    pub fn collection(&self, index: usize) -> Result<Collection<'_>> {
        let h = self.headers.get(index).ok_or_else(|| bad(format!("no collection {index}")))?;
        if h.offset < 0 {
            return Err(bad(if h.offset16 >= 0 {
                format!("collection {index} only has 16-bit data")
            } else {
                format!("collection {index} is not present")
            }));
        }
        let data = &self.data[h.offset as usize..];
        let mut r = Reader::new(data, "collection definition");
        let _version = r.i16()?;
        let _ctype = r.i16()?;
        let _flags = r.u16()?;
        let color_count = r.i16()?;
        let clut_count = r.i16()?;
        let color_off = r.i32()?;
        let _hl_count = r.i16()?;
        let _hl_off = r.i32()?;
        let ll_count = r.i16()?;
        let ll_off = r.i32()?;
        let bm_count = r.i16()?;
        let bm_off = r.i32()?;
        let count = |v: i16, what: &str| -> Result<usize> {
            usize::try_from(v).ok().filter(|&n| n <= MAX_COUNT).ok_or_else(|| bad(format!("implausible {what} count {v}")))
        };
        let (color_count, clut_count) = (count(color_count, "colour")?.min(256), count(clut_count, "clut")?);
        let (ll_count, bm_count) = (count(ll_count, "shape")?, count(bm_count, "bitmap")?);
        let at = |off: i32| usize::try_from(off).ok().filter(|&o| o <= data.len()).ok_or(ImportError::Truncated("collection table"));

        let mut colors = Vec::with_capacity(color_count * clut_count);
        if color_count * clut_count > 0 {
            let mut c = Reader::new(&data[at(color_off)?..], "colour table");
            for _ in 0..color_count * clut_count {
                c.skip(2)?; // flags, value
                colors.push([(c.u16()? >> 8) as u8, (c.u16()? >> 8) as u8, (c.u16()? >> 8) as u8]);
            }
        }

        let offsets = |off: i32, n: usize, what: &'static str| -> Result<Vec<u32>> {
            let mut t = Reader::new(&data[at(off)?..], what);
            (0..n).map(|_| t.u32()).collect()
        };
        let mut shape_bitmap = Vec::with_capacity(ll_count);
        if ll_count > 0 {
            for o in offsets(ll_off, ll_count, "shape offset table")? {
                let rec = data.get(o as usize..).ok_or(ImportError::Truncated("low-level shape"))?;
                let mut s = Reader::new(rec, "low-level shape");
                s.skip(2 + 4)?; // flags, minimum light
                shape_bitmap.push(s.i16()?);
            }
        }
        let bitmap_offsets = if bm_count > 0 { offsets(bm_off, bm_count, "bitmap offset table")? } else { Vec::new() };
        Ok(Collection { data, color_count, clut_count, colors, shape_bitmap, bitmap_offsets })
    }
}

impl Collection<'_> {
    pub fn shape_count(&self) -> usize {
        self.shape_bitmap.len()
    }

    /// Bitmap index used by a low-level shape.
    pub fn shape_bitmap(&self, shape: usize) -> Option<usize> {
        self.shape_bitmap.get(shape).and_then(|&b| usize::try_from(b).ok()).filter(|&b| b < self.bitmap_offsets.len())
    }

    pub fn bitmap(&self, index: usize) -> Result<Bitmap> {
        let off = *self.bitmap_offsets.get(index).ok_or_else(|| bad(format!("no bitmap {index}")))? as usize;
        let rec = self.data.get(off..).ok_or(ImportError::Truncated("bitmap"))?;
        let mut r = Reader::new(rec, "bitmap");
        let width = r.i16()?;
        let height = r.i16()?;
        let bytes_per_row = r.i16()?;
        let flags = r.u16()?;
        let depth = r.i16()?;
        let dim = |v: i16| usize::try_from(v).ok().filter(|&n| (1..=MAX_DIM).contains(&n));
        let (Some(width), Some(height)) = (dim(width), dim(height)) else {
            return Err(bad(format!("implausible bitmap size {width}x{height}")));
        };
        if depth != 8 {
            return Err(bad(format!("unsupported bitmap depth {depth}")));
        }
        let column_order = flags & COLUMN_ORDER != 0;
        let (rows, row_len) = if column_order { (width, height) } else { (height, width) };
        r.skip(16 + (rows + 1) * 4)?; // reserved, row address table
        let rle = bytes_per_row == -1;
        let mut stored = vec![0u8; rows * row_len];
        if rle {
            for row in 0..rows {
                let first = r.i16()?;
                let last = r.i16()?;
                let (Ok(first), Ok(last)) = (usize::try_from(first), usize::try_from(last)) else {
                    return Err(bad("negative run bounds in bitmap"));
                };
                if first > last || last > row_len {
                    return Err(bad("run bounds outside bitmap row"));
                }
                stored[row * row_len + first..row * row_len + last].copy_from_slice(r.take(last - first)?);
            }
        } else {
            let bpr = usize::try_from(bytes_per_row).ok().filter(|&b| b >= row_len).ok_or_else(|| bad("bad bytes per row"))?;
            for row in 0..rows {
                stored[row * row_len..(row + 1) * row_len].copy_from_slice(&r.take(bpr)?[..row_len]);
            }
        }
        Ok(Bitmap { width, height, column_order, rle, stored })
    }
}

#[cfg(test)]
pub(crate) fn synthetic_file(width: i16, height: i16, column_order: bool, rle: bool, stored: &[u8], colors: &[[u16; 3]]) -> Vec<u8> {
    // One collection (index 17) with one shape, one bitmap, one colour table.
    let mut c: Vec<u8> = Vec::new();
    let put16 = |v: &mut Vec<u8>, x: i16| v.extend_from_slice(&x.to_be_bytes());
    let put32 = |v: &mut Vec<u8>, x: i32| v.extend_from_slice(&x.to_be_bytes());
    let color_off = COLLECTION_HEADER_BYTES as i32;
    let shape_tab = color_off + colors.len() as i32 * 8;
    let shape_rec = shape_tab + 4;
    let bm_tab = shape_rec + 36;
    let bm_rec = bm_tab + 4;
    put16(&mut c, 3);
    put16(&mut c, 1);
    put16(&mut c, 0);
    put16(&mut c, colors.len() as i16);
    put16(&mut c, 1);
    put32(&mut c, color_off);
    put16(&mut c, 0);
    put32(&mut c, 0);
    put16(&mut c, 1);
    put32(&mut c, shape_tab);
    put16(&mut c, 1);
    put32(&mut c, bm_tab);
    c.resize(COLLECTION_HEADER_BYTES, 0);
    for rgb in colors {
        c.extend_from_slice(&[0, 0]);
        for ch in rgb {
            c.extend_from_slice(&ch.to_be_bytes());
        }
    }
    put32(&mut c, shape_rec);
    put16(&mut c, 0);
    put32(&mut c, 0);
    put16(&mut c, 0); // bitmap 0
    c.resize(c.len() + 36 - 8, 0);
    put32(&mut c, bm_rec);
    let (rows, row_len) = if column_order { (width as usize, height as usize) } else { (height as usize, width as usize) };
    put16(&mut c, width);
    put16(&mut c, height);
    put16(&mut c, if rle { -1 } else { row_len as i16 });
    put16(&mut c, if column_order { COLUMN_ORDER as i16 } else { 0 });
    put16(&mut c, 8);
    c.resize(c.len() + 16 + (rows + 1) * 4, 0);
    for row in 0..rows {
        if rle {
            put16(&mut c, 0);
            put16(&mut c, row_len as i16);
        }
        c.extend_from_slice(&stored[row * row_len..(row + 1) * row_len]);
    }
    let mut f = vec![0u8; COLLECTIONS * HEADER_BYTES];
    for i in 0..COLLECTIONS {
        let (off, len) = if i == 17 { (f.len() as i32, c.len() as i32) } else { (-1, 0) };
        let h = &mut f[i * HEADER_BYTES..(i + 1) * HEADER_BYTES];
        h[4..8].copy_from_slice(&off.to_be_bytes());
        h[8..12].copy_from_slice(&len.to_be_bytes());
        h[12..16].copy_from_slice(&(-1i32).to_be_bytes());
    }
    f.extend_from_slice(&c);
    f
}
