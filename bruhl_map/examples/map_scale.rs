//how loading a .bruhl, or a baked map as include_map! embeds it, and the Map's lazy indexes scale with map size: time and heap per phase, and the cost of the per-call lookups, on lat/lon grids of growing size whose borders are split into `detail` edges each
//cargo run --release -p bruhl_map --example map_scale [max areas]
use bruhl_map::{
    __private::MapData, Area, AreaId, Color, Edge, EdgeId, Encoding, Group, GroupLayer, Map, MapBuilder, MapFile, Vertex, VertexId,
    geo::lat_lon_to_unit,
};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    collections::BTreeMap,
    hint::black_box,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::Instant,
};

//the heap in use and its high-water mark, in bytes
struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            PEAK.fetch_max(LIVE.fetch_add(layout.size(), Relaxed) + layout.size(), Relaxed);
        }
        p
    }

    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) };
        LIVE.fetch_sub(layout.size(), Relaxed);
    }

    unsafe fn realloc(&self, p: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, layout, new_size) };
        if !q.is_null() {
            LIVE.fetch_sub(layout.size(), Relaxed);
            PEAK.fetch_max(LIVE.fetch_add(new_size, Relaxed) + new_size, Relaxed);
        }
        q
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

fn mb(bytes: usize) -> f64 {
    bytes as f64 / (1 << 20) as f64
}

//seconds f takes, the best of reps runs, and its last result
fn time<T>(reps: usize, mut f: impl FnMut() -> T) -> (f64, T) {
    let mut best = f64::INFINITY;
    let mut out = None;
    for _ in 0..reps {
        let start = Instant::now();
        let r = f();
        best = best.min(start.elapsed().as_secs_f64());
        out = Some(r);
    }
    (best, out.unwrap())
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

//a grid of rows x 2 rows cells between two polar caps, the caps as tall as a row. every border between grid corners is split into detail edges; each cell has an id of its own, and a "country" layer groups them in 6 by 6 blocks
fn grid(rows: u32, detail: u32) -> MapData {
    let cols = 2 * rows;
    let dlat = 180.0 / (rows + 2) as f64;
    let dlon = 360.0 / cols as f64;
    let k = detail;
    let mut b = MapBuilder::default();
    let vertex = |b: &mut MapBuilder, lat: f64, lon: f64| {
        b.vertices.push(Vertex {
            pos: lat_lon_to_unit(lat.to_radians(), lon.to_radians()),
            tag: b.vertices.len() as u64,
        });
        VertexId(b.vertices.len() as u32 - 1)
    };
    //corner (r, c) for r in 0..=rows, the grid lines from the southern cap's rim to the northern's
    let corners: Vec<Vec<VertexId>> = (0..=rows)
        .map(|r| {
            (0..cols)
                .map(|c| vertex(&mut b, -90.0 + dlat * (r + 1) as f64, -180.0 + dlon * c as f64))
                .collect()
        })
        .collect();
    let chain = |b: &mut MapBuilder, from: VertexId, to: VertexId, at: &dyn Fn(f64) -> (f64, f64)| -> Vec<EdgeId> {
        let mut points = vec![from];
        for i in 1..k {
            let (lat, lon) = at(i as f64 / k as f64);
            points.push(vertex(b, lat, lon));
        }
        points.push(to);
        points
            .windows(2)
            .map(|w| {
                b.edges.push(Edge {
                    v0: w[0],
                    v1: w[1],
                    tag: b.edges.len() as u64,
                });
                EdgeId(b.edges.len() as u32 - 1)
            })
            .collect()
    };
    //east[r][c]: along grid line r from column c eastward; north[r][c]: up column line c from row line r
    let mut east = vec![vec![]; rows as usize + 1];
    let mut north = vec![vec![]; rows as usize];
    for r in 0..=rows {
        let lat = -90.0 + dlat * (r + 1) as f64;
        for c in 0..cols {
            let lon = -180.0 + dlon * c as f64;
            east[r as usize].push(chain(
                &mut b,
                corners[r as usize][c as usize],
                corners[r as usize][((c + 1) % cols) as usize],
                &|t| (lat, lon + dlon * t),
            ));
        }
        if r < rows {
            for c in 0..cols {
                let lon = -180.0 + dlon * c as f64;
                north[r as usize].push(chain(
                    &mut b,
                    corners[r as usize][c as usize],
                    corners[r as usize + 1][c as usize],
                    &|t| (lat + dlat * t, lon),
                ));
            }
        }
    }
    let fwd = |es: &[EdgeId]| es.iter().map(|&e| (e, false)).collect::<Vec<_>>();
    let back = |es: &[EdgeId]| es.iter().rev().map(|&e| (e, true)).collect::<Vec<_>>();
    let mut countries: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for r in 0..rows as usize {
        for c in 0..cols as usize {
            let mut cycle = fwd(&east[r][c]);
            cycle.extend(fwd(&north[r][(c + 1) % cols as usize]));
            cycle.extend(back(&east[r + 1][c]));
            cycle.extend(back(&north[r][c]));
            let id = format!("p{r}-{c}");
            countries.entry(format!("c{}-{}", r / 6, c / 6)).or_default().push(id.clone());
            b.areas.push(Area {
                cycles: vec![cycle],
                tag: b.areas.len() as u64,
                id: Some(id),
            });
        }
    }
    let south: Vec<_> = (0..cols as usize).rev().flat_map(|c| back(&east[0][c])).collect();
    let north_cap: Vec<_> = (0..cols as usize).flat_map(|c| fwd(&east[rows as usize][c])).collect();
    for (cycle, id) in [(south, "antarctic"), (north_cap, "arctic")] {
        b.areas.push(Area {
            cycles: vec![cycle],
            tag: b.areas.len() as u64,
            id: Some(id.to_owned()),
        });
    }
    let groups = countries
        .into_iter()
        .map(|(id, members)| Group {
            id,
            color: Some(Color::rgb(0.5, 0.5, 0.5)),
            members,
        })
        .collect();
    MapData {
        map: b,
        layers: vec![GroupLayer {
            id: "country".to_owned(),
            over: None,
            groups,
        }],
        ..MapData::default()
    }
}

//the lazy indexes' first queries and the per-call lookups on a loaded map, with the heap it holds after them over base
struct Queries {
    area_index: f64, //seconds
    spatial: f64,
    anchors: f64,
    lazy: usize,        //bytes
    per_call: [f64; 5], //ns: area_by_tag, border_edges, areas_by_id, neighbors, area_at
}

fn queries(map: &Map, base: usize) -> Queries {
    let areas = map.area_count();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let points: Vec<_> = (0..10_000)
        .map(|_| lat_lon_to_unit((rng.unit() * 2.0 - 1.0).asin(), (rng.unit() * 2.0 - 1.0) * std::f64::consts::PI))
        .collect();
    let (area_index, _) = time(1, || map.area_at(points[0], 1e-6));
    let (spatial, _) = time(1, || map.nearest_edge(points[0], 1e-3));
    let (anchors, _) = time(1, || {
        (0..areas).for_each(|a| {
            black_box(map.area_anchor(AreaId(a as u32)));
        })
    });
    let lazy = LIVE.load(Relaxed) - base;
    //per call, averaged over n random queries
    let n = 100_000;
    let per = |f: &mut dyn FnMut(usize)| {
        let start = Instant::now();
        for i in 0..n {
            f(i);
        }
        start.elapsed().as_secs_f64() * 1e9 / n as f64
    };
    let picks: Vec<AreaId> = (0..n).map(|_| AreaId((rng.next() % areas as u64) as u32)).collect();
    let ids: Vec<String> = picks.iter().map(|&a| map.area_id(a).unwrap().to_owned()).collect();
    let per_call = [
        per(&mut |i| {
            black_box(map.area_by_tag(picks[i].0 as u64));
        }),
        per(&mut |i| {
            let a = picks[i];
            let b = map.neighbors(a)[i % map.neighbors(a).len()];
            black_box(map.border_edges(a, b));
        }),
        per(&mut |i| {
            black_box(map.areas_by_id(&ids[i]));
        }),
        per(&mut |i| {
            black_box(map.neighbors(picks[i]));
        }),
        per(&mut |i| {
            black_box(map.area_at(points[i % points.len()], 1e-6));
        }),
    ];
    Queries {
        area_index,
        spatial,
        anchors,
        lazy,
        per_call,
    }
}

impl Queries {
    fn row(&self) -> String {
        let [tag, border, by_id, nbrs, at] = self.per_call;
        format!(
            "{:>7.1} {:>7.1} {:>7.1} {:>7.1} | {tag:>5.0} {border:>5.0} {by_id:>5.0} {nbrs:>5.0} {at:>6.0}",
            self.area_index * 1e3,
            self.spatial * 1e3,
            self.anchors * 1e3,
            mb(self.lazy)
        )
    }
}

const QUERY_HEADER: &str = " areaix spatial anchors MB+lazy |   tag border by id  nbrs     at";

fn main() {
    let max: usize = std::env::args().nth(1).map_or(250_000, |s| s.parse().expect("max areas: a number"));
    let mut loaded_rows = vec![format!(
        "  areas detail    verts    edges  file KB |   parse  valid.   build   total   per1k |  map MB peak MB |{QUERY_HEADER}"
    )];
    let mut baked_rows = vec![format!("  areas detail  blob KB |    bake    load  map KB |{QUERY_HEADER}")];
    for (target, detail) in [(2_500, 1), (2_500, 4), (25_000, 1), (25_000, 4), (100_000, 1), (100_000, 4), (250_000, 1)] {
        if target > max {
            continue;
        }
        let rows = ((target as f64 / 2.0).sqrt().round()) as u32;
        let data = grid(rows, detail);
        let bytes = data.to_bruhl(Encoding::Binary);
        let (vertices, edges, areas) = (data.map.vertices.len(), data.map.edges.len(), data.map.areas.len());
        drop(data);
        let reps = if areas < 10_000 { 5 } else { 2 };
        let ms = |s: f64| s * 1e3;
        //from_bruhl validates too, so parse and build are what remains once the other phases are taken off
        let (loaded, parsed) = time(reps, || MapData::from_bruhl(&bytes).unwrap());
        let (validate, _) = time(reps, || parsed.validate().unwrap());
        drop(parsed);
        let parse = loaded - validate;
        let (build, _) = time(reps, || MapData::from_bruhl(&bytes).unwrap().build());
        let build = build - loaded;
        //the heap a loaded file holds, and the most the load needed at once, over what was in use before it
        let base = LIVE.load(Relaxed);
        PEAK.store(base, Relaxed);
        let start = Instant::now();
        let file = MapFile::from_bruhl(&bytes).unwrap();
        let total = start.elapsed().as_secs_f64();
        let (held, peak) = (LIVE.load(Relaxed) - base, PEAK.load(Relaxed) - base);
        let q = queries(&file.map, base);
        loaded_rows.push(format!(
            "{areas:>7} {detail:>6} {vertices:>8} {edges:>8} {:>8.0} | {:>7.1} {:>7.1} {:>7.1} {:>7.1} {:>7.2} | {:>7.1} {:>7.1} | {}",
            bytes.len() as f64 / 1024.0,
            ms(parse),
            ms(validate),
            ms(build),
            ms(total),
            ms(total) / areas as f64 * 1e3,
            mb(held),
            mb(peak),
            q.row()
        ));
        //what include_map! embeds, in words so it is aligned as Aligned aligns it. a fresh file, so its lazy state is unbuilt
        let file = MapFile::from_bruhl(&bytes).unwrap();
        let (bake, blob) = time(reps, || file.to_blob());
        drop(file);
        let mut words = vec![0u64; blob.len().div_ceil(8)].into_boxed_slice();
        bytemuck::cast_slice_mut::<u64, u8>(&mut words)[..blob.len()].copy_from_slice(&blob);
        let words: *mut [u64] = Box::into_raw(words);
        //SAFETY: freed only at the end of this iteration, once nothing borrows it
        let static_blob: &'static [u8] = unsafe { &bytemuck::cast_slice::<u64, u8>(&*words)[..blob.len()] };
        let (load, _) = time(reps, || MapFile::from_blob(static_blob).unwrap());
        let base = LIVE.load(Relaxed);
        let file = MapFile::from_blob(static_blob).unwrap();
        let held = LIVE.load(Relaxed) - base;
        let q = queries(&file.map, base);
        baked_rows.push(format!(
            "{areas:>7} {detail:>6} {:>8.0} | {:>7.1} {:>7.3} {:>7.1} | {}",
            blob.len() as f64 / 1024.0,
            ms(bake),
            ms(load),
            held as f64 / 1024.0,
            q.row()
        ));
        drop(file);
        //SAFETY: from words leaked above, and nothing borrows them now the file is dropped
        drop(unsafe { Box::from_raw(words) });
    }
    println!("loaded from a .bruhl file (MapFile::from_bruhl):");
    loaded_rows.iter().for_each(|r| println!("{r}"));
    println!("\nbaked (MapFile::to_blob, then from_blob on its bytes, as include_map! embeds them):");
    baked_rows.iter().for_each(|r| println!("{r}"));
    println!(
        "\ntimes in ms (best of a few runs): parse = postcard to MapData, valid. = MapData::validate, build = MapData::build (MapBuilder::build and its Arc), total = one MapFile::from_bruhl, per1k = total per 1000 areas; bake = to_blob of a built file, load = from_blob"
    );
    println!(
        "map MB/KB = heap a loaded MapFile holds; peak MB = the most heap its load used at once; areaix, spatial = the first area_at and nearest_edge, which build their indexes; anchors = every area's label anchor; MB+lazy = the heap after those"
    );
    println!("lookups in ns per call: area_by_tag, border_edges, areas_by_id, neighbors, area_at");
}
