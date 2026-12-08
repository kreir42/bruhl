# bruhl

An map engine for interactable globes and flat world maps.

The workspace holds 9 crates:

- **`bruhl`**: the engine, GPU-free and headless. It can load `.bruhl` map files or embed one in a binary. A `.bruhl` holds the map, group layers over its area ids (countries, regions, climate zones) or over another layer's groups (alliances of countries), per-id colors, places (points such as cities, each with an id and a kind) and background images (PNG or JPEG, each with an id and where it lies on the sphere); in binary (postcard) or text (RON) format.
- **`bruhl_wgpu`**: bruhl's renderer, on raw `wgpu`: globe and flat projections, filled and patterned areas, styled borders, a graticule, background images, markers and paths, labels along curves and paths, and unified cursor picking. `Bruhl` holds the GPU state views share (fonts, icons, background images), and each `MapView` draws a stack of modes, each over its own map, with its markers and labels, under its own overrides of their areas', edges' and paths' styles.
- **`bruhl_egui`**: bruhl in egui: a scene of the core, modes, views, markers and labels kept in egui_wgpu's callback resources, written through its `MapScene` handle, a paint callback that draws one of its views into an egui rect, and `Navigation`, which moves a view's viewport by egui's drags, scrolls and arrow keys.
- **`bruhl_map`**: bruhl's GPU-free model on its own (the `Map`, `.bruhl` files, and the types positions and colors are given as), re-exported by bruhl.
- **`bruhl_macros`**: `include_map!`, re-exported by bruhl.
- **`bruhl_showcase`**: a demo of the `bruhl` API, showing globe, equirectangular and Mercator views side by side. **[Try it in your browser](https://kreir42.github.io/bruhl/showcase/)** (needs WebGPU: recent Chrome, Edge, Safari, or Firefox on Windows/macOS or on Linux with dom.webgou.enabled).
- **`bruhl_edit`**: the common editing code for globe_tiler and bruhl_editor: the sphere's topology (vertices, great-circle edges, faces found from them), and the editing tools with snapshot undo/redo.
- **`globe_tiler`**: a graphical editor for partitioning a sphere into non-overlapping labeled polyareas (e.g. countries, with holes and islands). Place vertices, connect them with great-circle edges, label the resulting closed regions, and export as GeoJSON or TopoJSON. **[Try it in your browser](https://kreir42.github.io/bruhl/)**.
- **`bruhl_editor`**: a native editor for `.bruhl` files.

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

Positions on the sphere are `Point`s (unit vectors in f64, built with `Point::from_lat_lon` in radians) and positions on screen `ScreenPos` and `Rect` (logical pixels), so bruhl's API names no math library's types. The `glam` feature adds `From` conversions to and from glam's `DVec3` and `Vec2`.

For an exact import into bruhl_editor, export TopoJSON from globe_tiler with "Keep spherical winding" on, and without densifying or quantizing. GeoJSON is read on a best-effort basis.

globe_tiler and the showcase also build for the browser with [Trunk](https://trunkrs.dev): `rustup target add wasm32-unknown-unknown`, then `trunk serve --release` inside `globe_tiler/` or `bruhl_showcase/` serves it on localhost. In the browser the showcase's benchmark is `?bench=8` (or `?bench=8&showcase=5`), and it only runs uncapped with the browser's frame pacing off (Firefox: `layout.frame_rate` = 0; Chrome: `--disable-frame-rate-limit --disable-gpu-vsync`).
