//include_map! bakes a .bruhl file at compile time; the first use borrows the baked tables from the binary, and every use after is the same MapFile
use bruhl::{AreaId, ImageBytes, MapFile};

const FIXTURE: &[u8] = include_bytes!("../../bruhl_map/src/map/nested_squares.bruhl");

fn nested_squares() -> &'static MapFile {
    bruhl::include_map!("../../bruhl_map/src/map/nested_squares.bruhl")
}

#[test]
fn include_map_embeds_the_map_built() {
    let (baked, loaded) = (nested_squares(), MapFile::from_bruhl(FIXTURE).unwrap());
    assert!(std::ptr::eq(baked, nested_squares()), "built once");
    assert_eq!(baked.map.areas_by_id("land").len(), 2);
    assert_eq!((&baked.layers, &baked.area_colors), (&loaded.layers, &loaded.area_colors));
    assert_eq!(baked.backgrounds, loaded.backgrounds);
    let relief = baked.background("relief").expect("the fixture's background");
    assert!(matches!(relief.image, ImageBytes::Baked(_)), "its image borrowed from the binary");
    assert_eq!(baked.map.area_count(), loaded.map.area_count());
    for a in (0..loaded.map.area_count() as u32).map(AreaId) {
        assert!(
            baked
                .map
                .area_cycles(a)
                .map(Vec::from_iter)
                .eq(loaded.map.area_cycles(a).map(Vec::from_iter))
        );
        assert_eq!(baked.map.area_bounds(a), loaded.map.area_bounds(a));
        assert_eq!(baked.map.neighbors(a), loaded.map.neighbors(a));
    }
}
