//! The three authored levels. `all()` returns `(file stem, level)` pairs.

use sl_map::{CellId, Level};

use crate::builder::{LevelBuilder, Style};

mod hangar;
mod overlap;
mod stacked;

pub fn all() -> Vec<(&'static str, Level)> {
    vec![("hangar", hangar::build()), ("stacked", stacked::build()), ("overlap", overlap::build())]
}

/// Rectangular grid of cells between the cut lines. `f(col, row)` gives `(floor, ceil, style)`
/// or `None` to leave a hole. Adjacent present cells are connected. Indexed `[row][col]`.
fn grid(
    b: &mut LevelBuilder,
    xs: &[f64],
    ys: &[f64],
    mut f: impl FnMut(usize, usize) -> Option<(f64, f64, Style)>,
) -> Vec<Vec<Option<CellId>>> {
    let mut ids = vec![vec![None; xs.len() - 1]; ys.len() - 1];
    for r in 0..ys.len() - 1 {
        for c in 0..xs.len() - 1 {
            if let Some((fl, ce, st)) = f(c, r) {
                ids[r][c] = Some(b.rect(xs[c], ys[r], xs[c + 1], ys[r + 1], fl, ce, &st));
            }
        }
    }
    for r in 0..ids.len() {
        for c in 0..ids[r].len() {
            let Some(a) = ids[r][c] else { continue };
            if let Some(Some(e)) = ids[r].get(c + 1) {
                b.connect(a, *e);
            }
            if let Some(Some(n)) = ids.get(r + 1).map(|row| row[c]) {
                b.connect(a, n);
            }
        }
    }
    ids
}
