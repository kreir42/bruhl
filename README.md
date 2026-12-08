# bruhl

An OSS Rust map engine for interactable globes and flat world maps.

The workspace holds 9 crates:

- **`bruhl`**: the engine, GPU-free: it works headless, and names no wgpu type. It loads `.bruhl` map files with `MapFile::from_bruhl`, or embeds one in the binary with `bruhl::include_map!("world.bruhl")`, which validates and builds the map at compile time, so a broken file fails the build and the first use borrows the built map from the binary with nothing to parse. A `.bruhl` holds the map, group layers over its area ids (countries, regions, climate zones) or over another layer's groups (alliances of countries), per-id colors (`Color`: sRGB with straight alpha, shown alike on sRGB and plain render targets), places (points such as cities and silos, each with an id and a kind) and background images (PNG or JPEG, each with an id and where it lies on the sphere). A `.bruhl` is binary (postcard) or text (RON, readable and diffable). What to draw is described here too: a `MapMode` holds a map and styles it, so views of different modes can draw different maps side by side (`MapMode::set_file_style` styles it by one of the file's layers in a single call), `Markers` and `Labels` hold markers, paths and labels, a `Viewport` is a camera on the globe or a flat projection, `cursor_to_surface` and `pixel_radius_to_rad` go from the screen to the sphere, and `surface_to_screen` from the sphere back to the screen (to pin an app's own widgets to a point).
- **`bruhl_wgpu`**: bruhl's renderer, on raw `wgpu`: globe and flat projections, filled and patterned areas, styled borders, a graticule, background images, markers and paths, labels along curves and paths, and unified cursor picking (`MapView::pick`). `Bruhl` holds the GPU state views share (fonts, icons, background images: `Bruhl::load_background` decodes a file's background for `MapMode::set_background` to draw by its id), and each `MapView` draws a mode with its markers and labels, under its own overrides of their areas', edges' and paths' styles (`MapView::set_area_override` and the rest: a hover highlight on one view only). It is its own crate so that a wgpu major release (about every three months) is a release of bruhl_wgpu alone, not of bruhl. It reaches into bruhl's hidden internals, so each release takes one minor version of bruhl.
- **`bruhl_egui`**: bruhl in egui: a scene of the core, modes, views, markers and labels kept in egui_wgpu's callback resources, written through its `MapScene` handle, a paint callback that draws one of its views into an egui rect (`MapScene::paint`), and `Navigation`, which moves a view's viewport by egui's drags, scrolls and arrow keys.
- **`bruhl_map`**: bruhl's GPU-free model on its own (the `Map`, `.bruhl` files, and the types positions and colors are given as), which bruhl re-exports.
- **`bruhl_macros`**: `include_map!`, which bruhl re-exports.
- **`bruhl_showcase`**: a demo of the `bruhl` API, showing globe, equirectangular and Mercator views side by side. **[Try it in your browser](https://kreir42.github.io/bruhl/showcase/)** (needs WebGPU: recent Chrome, Edge, Safari, or Firefox on Windows/macOS or on Linux with dom.webgou.enabled).
- **`bruhl_edit`**: the common editing code for globe_tiler and bruhl_editor: the sphere's topology (vertices, great-circle edges, faces found from them), the editing tools with snapshot undo/redo, and the egui map canvas that draws through bruhl_egui and picks through bruhl.
- **`globe_tiler`**: a graphical editor for partitioning a sphere into non-overlapping labeled polyareas (e.g. countries, with holes and islands). Place vertices, connect them with great-circle edges, label the resulting closed regions, and export as GeoJSON or TopoJSON. **[Try it in your browser](https://kreir42.github.io/bruhl/)**.
- **`bruhl_editor`**: a native editor for `.bruhl` files, the maps a game embeds.

## Build and run

```
cargo build --release
cargo run --release -p bruhl_showcase   # the engine demo
cargo run --release -p bruhl_showcase -- --bench 8   # every showcase uncapped for 8 s, then frame-time statistics
cargo run --release -p globe_tiler      # the editor
cargo run --release -p bruhl_editor     # .bruhl maps: import GeoJSON/TopoJSON, edit geometry, ids, groups, colors, places and background images
cargo run --release -p bruhl_wgpu --example winit_map   # the least app drawing a map: a window, a mode, a view, a marker and a label
cargo run --release -p bruhl_egui --example eframe_map   # the same in egui, through a MapScene
cargo test
```

`cargo build -p bruhl` builds the GPU-free engine alone, without wgpu.

Positions on the sphere are `Point`s (unit vectors in f64, built with `Point::from_lat_lon` in radians) and positions on screen `ScreenPos` and `Rect` (logical pixels), so bruhl's API names no math library's types. The `glam` feature adds `From` conversions to and from glam's `DVec3` and `Vec2`; they follow the glam version bruhl uses inside.

For an exact import into bruhl_editor, export TopoJSON from globe_tiler with "Keep spherical winding" on, and without densifying or quantizing. GeoJSON is read on a best-effort basis.

globe_tiler and the showcase also build for the browser with [Trunk](https://trunkrs.dev): `rustup target add wasm32-unknown-unknown`, then `trunk serve --release` inside `globe_tiler/` or `bruhl_showcase/` serves it on localhost. In the browser the showcase's benchmark is `?bench=8` (or `?bench=8&showcase=5`), and it only runs uncapped with the browser's frame pacing off (Firefox: `layout.frame_rate` = 0; Chrome: `--disable-frame-rate-limit --disable-gpu-vsync`). Pushes to `master` publish both to GitHub Pages (`.github/workflows/pages.yml`), globe_tiler at the root and the showcase under `showcase/`.

## License

MIT, see [LICENSE](LICENSE).
