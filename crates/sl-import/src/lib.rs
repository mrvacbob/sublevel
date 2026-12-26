//! Converts Marathon-format map files (which the user already owns) into native Sublevel levels.
//! Geometry and static properties only. Nothing from the source data is bundled here.

pub mod check;
pub mod convert;
pub mod enhance;
mod fill;
pub mod glow;
pub mod material;
pub mod pipeline;
mod pixels;
pub mod raw;
pub mod remake;
pub mod scenery;
pub mod shapes;
pub mod svg;
pub mod tex;
pub mod wad;

pub use convert::{convert, Options, Report};
pub use shapes::ShapesFile;
pub use tex::TextureSource;
pub use wad::{ImportError, WadFile};

use sl_map::Level;

pub struct LevelInfo {
    pub index: usize,
    pub name: String,
    pub polygons: usize,
}

pub fn list_levels(file: &WadFile) -> Vec<LevelInfo> {
    (0..file.len())
        .map(|index| {
            let (name, polygons) = raw::summary(file, index).unwrap_or_else(|e| (format!("<unreadable: {e}>"), 0));
            LevelInfo { index, name, polygons }
        })
        .collect()
}

pub fn import_level(file: &WadFile, index: usize, opts: &Options) -> Result<(Level, Report), ImportError> {
    let raw = raw::RawLevel::read(file, index)?;
    Ok(convert(&raw, opts))
}

#[cfg(test)]
mod tests;
