//! Level generators and helpers for Sublevel. The builder, a private sanity pass and an SVG
//! preview writer live here; the actual level definitions are in `levels`.

pub mod builder;
pub mod levels;
pub mod sanity;
pub mod svg;

#[cfg(test)]
mod tests {
    use sl_map::Level;

    #[test]
    fn generated_levels_are_sane_and_round_trip() {
        for (name, level) in crate::levels::all() {
            crate::sanity::check(&level).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            let back = Level::from_json(&level.to_json()).expect("parses");
            assert_eq!(back, level, "{name} round trip");
        }
    }
}
