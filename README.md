# Globe Tiler

A graphical, OSS, Rust editor for partitioning a sphere into non-overlapping labeled polyareas (e.g. countries, with holes and islands).

Place vertices, connect them with great-circle edges, label the resulting closed regions, and export GeoJSON.

## Build and run

```
cargo build
cargo run -p globe_tiler      # the editor
cargo run -p bruhl_showcase   # the bruhl engine demo
```
