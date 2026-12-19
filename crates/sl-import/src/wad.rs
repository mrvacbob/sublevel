//! Container reader for the big-endian "wad" files used by the source format.
//!
//! A file is a 128-byte header, the level payloads, and a directory. Each level payload is a
//! chain of tagged chunks. Everything is bounds-checked; malformed input yields `ImportError`.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImportError {
    Truncated(&'static str),
    Bad(String),
}

impl fmt::Display for ImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ImportError::Truncated(what) => write!(f, "truncated data while reading {what}"),
            ImportError::Bad(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for ImportError {}

pub type Result<T> = std::result::Result<T, ImportError>;

pub const HEADER_SIZE: usize = 128;

/// Four-character chunk tag as a big-endian integer.
pub const fn tag(s: &[u8; 4]) -> u32 {
    u32::from_be_bytes(*s)
}

/// Bounds-checked big-endian cursor.
pub struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
    what: &'static str,
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8], what: &'static str) -> Self {
        Reader { buf, pos: 0, what }
    }
    pub fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or(ImportError::Truncated(self.what))?;
        let s = self.buf.get(self.pos..end).ok_or(ImportError::Truncated(self.what))?;
        self.pos = end;
        Ok(s)
    }
    pub fn skip(&mut self, n: usize) -> Result<()> {
        self.take(n).map(|_| ())
    }
    pub fn u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }
    pub fn i16(&mut self) -> Result<i16> {
        self.u16().map(|v| v as i16)
    }
    pub fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }
    pub fn i32(&mut self) -> Result<i32> {
        self.u32().map(|v| v as i32)
    }
}

#[derive(Debug, Clone)]
pub struct Header {
    pub version: i16,
    pub data_version: i16,
    pub file_name: String,
    pub directory_offset: u32,
    pub wad_count: u16,
    pub app_dir_size: u16,
    pub entry_header_size: u16,
    pub dir_entry_base_size: u16,
}

#[derive(Debug, Clone)]
pub struct DirEntry {
    pub offset: u32,
    pub length: u32,
    /// Offset into the file of this entry's application-specific directory data.
    app_off: usize,
}

pub struct WadFile {
    data: Vec<u8>,
    pub header: Header,
    pub entries: Vec<DirEntry>,
}

/// One level's chunks, borrowed from the file buffer.
pub struct Wad<'a> {
    pub chunks: Vec<(u32, &'a [u8])>,
}

impl<'a> Wad<'a> {
    pub fn get(&self, t: u32) -> Option<&'a [u8]> {
        self.chunks.iter().find(|(x, _)| *x == t).map(|(_, d)| *d)
    }
}

pub fn c_string(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    bytes[..end]
        .iter()
        .map(|&b| match b {
            0x20..=0x7e => b as char,
            0xd2 | 0xd3 => '"',
            0xd4 | 0xd5 => '\'',
            _ => '?',
        })
        .collect::<String>()
        .trim()
        .to_string()
}

/// The data fork of a MacBinary-wrapped file (128-byte header, then the fork), if `data` looks
/// like one.
pub fn macbinary_data_fork(data: &[u8]) -> Option<&[u8]> {
    let name_len = data.get(1).copied().unwrap_or(0);
    let len = data.get(83..87).map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize)?;
    (data.len() > HEADER_SIZE
        && data[0] == 0
        && data[74] == 0
        && (1..=63).contains(&name_len)
        && len <= data.len() - HEADER_SIZE)
        .then(|| &data[HEADER_SIZE..HEADER_SIZE + len])
}

/// The resource fork of a MacBinary-wrapped file: it follows the data fork, which is padded to
/// a multiple of 128 bytes.
pub fn macbinary_resource_fork(data: &[u8]) -> Option<&[u8]> {
    macbinary_data_fork(data)?;
    let word = |at: usize| data.get(at..at + 4).map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize);
    let (data_len, res_len) = (word(83)?, word(87)?);
    let start = HEADER_SIZE.checked_add(data_len.checked_add(127)? / 128 * 128)?;
    data.get(start..start.checked_add(res_len)?)
}

impl WadFile {
    /// Parse a container, either bare or inside a MacBinary wrapper (128-byte header, then
    /// the data fork).
    pub fn parse(data: Vec<u8>) -> Result<WadFile> {
        match Self::parse_plain(data.clone()) {
            Ok(f) => Ok(f),
            Err(first) => match macbinary_data_fork(&data) {
                Some(fork) => Self::parse_plain(fork.to_vec()).map_err(|_| first),
                None => Err(first),
            },
        }
    }

    fn parse_plain(data: Vec<u8>) -> Result<WadFile> {
        let mut r = Reader::new(&data, "wad header");
        let version = r.i16()?;
        let data_version = r.i16()?;
        let name = c_string(r.take(64)?);
        let _checksum = r.u32()?;
        let directory_offset = r.u32()?;
        let wad_count = r.u16()?;
        let app_dir_size = r.u16()?;
        let entry_header_size = r.u16()?;
        let dir_entry_base_size = r.u16()?;
        let _parent = r.u32()?;
        if !(0..=4).contains(&version) || !(0..=2).contains(&data_version) || wad_count == 0 {
            return Err(ImportError::Bad(format!(
                "not a recognised map container (version {version}, data version {data_version}, {wad_count} levels)"
            )));
        }
        let (entry_header_size, dir_entry_base_size) = if version <= 1 {
            (12, 8)
        } else {
            (entry_header_size, dir_entry_base_size)
        };
        if !(12..=64).contains(&entry_header_size) || !(8..=64).contains(&dir_entry_base_size) {
            return Err(ImportError::Bad("implausible entry/directory sizes in header".into()));
        }
        let header = Header {
            version,
            data_version,
            file_name: name,
            directory_offset,
            wad_count,
            app_dir_size,
            entry_header_size,
            dir_entry_base_size,
        };
        let unit = dir_entry_base_size as usize + app_dir_size as usize;
        let mut entries = Vec::with_capacity(wad_count as usize);
        for i in 0..wad_count as usize {
            let off = (directory_offset as usize)
                .checked_add(i * unit)
                .ok_or(ImportError::Truncated("directory"))?;
            let rec = data.get(off..off + unit).ok_or(ImportError::Truncated("directory"))?;
            let mut r = Reader::new(rec, "directory entry");
            let offset = r.u32()?;
            let length = r.u32()?;
            if (offset as usize).checked_add(length as usize).is_none_or(|e| e > data.len()) {
                return Err(ImportError::Bad(format!("level {i} lies outside the file")));
            }
            entries.push(DirEntry {
                offset,
                length,
                app_off: off + dir_entry_base_size as usize,
            });
        }
        Ok(WadFile { data, header, entries })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The application-specific directory bytes for a level (may be empty).
    pub fn app_data(&self, index: usize) -> &[u8] {
        match self.entries.get(index) {
            Some(e) => self
                .data
                .get(e.app_off..e.app_off + self.header.app_dir_size as usize)
                .unwrap_or(&[]),
            None => &[],
        }
    }

    pub fn wad(&self, index: usize) -> Result<Wad<'_>> {
        let e = self
            .entries
            .get(index)
            .ok_or_else(|| ImportError::Bad(format!("no level {index}")))?;
        let body = &self.data[e.offset as usize..e.offset as usize + e.length as usize];
        let hs = self.header.entry_header_size as usize;
        let mut chunks = Vec::new();
        if body.is_empty() {
            return Ok(Wad { chunks });
        }
        let mut pos = 0usize;
        loop {
            let hdr = body.get(pos..pos + hs).ok_or(ImportError::Truncated("chunk header"))?;
            let mut r = Reader::new(hdr, "chunk header");
            let t = r.u32()?;
            let next = r.u32()? as usize;
            let len = r.u32()? as usize;
            let start = pos + hs;
            let d = start
                .checked_add(len)
                .and_then(|end| body.get(start..end))
                .ok_or(ImportError::Truncated("chunk body"))?;
            chunks.push((t, d));
            if next == 0 {
                break;
            }
            if next <= pos || chunks.len() > 4096 {
                return Err(ImportError::Bad(format!("level {index}: bad chunk chain")));
            }
            pos = next;
        }
        Ok(Wad { chunks })
    }
}
