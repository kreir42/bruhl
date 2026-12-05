# bruhl

An OSS Rust map engine for interactable globes and flat world maps.

The workspace holds 3 crates:

- **`bruhl`**: the engine. Its GPU-free model (`Map`: areas, shared edges, adjacency, bounds, spatial queries, label anchors; spherical primitives as `bruhl::geo`) works headless. The default `render` feature adds raw `wgpu` rendering: globe and flat projections (equirectangular, Mercator), filled and patterned areas, styled borders, a graticule, background images, markers and paths, labels along curves and paths, and unified cursor picking.
- **`bruhl_showcase`**: a demo of the `bruhl` API, showing globe, equirectangular and Mercator views side by side. **[Try it in your browser](https://kreir42.github.io/bruhl/showcase/)** (needs WebGPU, like globe_tiler).
- **`globe_tiler`**: a graphical editor for partitioning a sphere into non-overlapping labeled polyareas (e.g. countries, with holes and islands). Place vertices, connect them with great-circle edges, label the resulting closed regions, and export as GeoJSON or TopoJSON. **[Try it in your browser](https://kreir42.github.io/bruhl/)** (needs WebGPU: recent Chrome, Edge, Safari, or Firefox on Windows/macOS).

## Build and run

```
cargo build --release
cargo run --release -p bruhl_showcase   # the engine demo
cargo run --release -p bruhl_showcase -- --bench 8   # every showcase uncapped for 8 s, then frame-time statistics
cargo run --release -p globe_tiler      # the editor
cargo test
```

`cargo build -p bruhl --no-default-features` builds the GPU-free model alone.

globe_tiler and the showcase also build for the browser with [Trunk](https://trunkrs.dev): `rustup target add wasm32-unknown-unknown`, then `trunk serve --release` inside `globe_tiler/` or `bruhl_showcase/` serves it on localhost. In the browser the showcase's benchmark is `?bench=8` (or `?bench=8&showcase=5`), and it only runs uncapped with the browser's frame pacing off (Firefox: `layout.frame_rate` = 0; Chrome: `--disable-frame-rate-limit --disable-gpu-vsync`). Pushes to `master` publish both to GitHub Pages (`.github/workflows/pages.yml`), globe_tiler at the root and the showcase under `showcase/`.
