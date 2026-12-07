use super::*;
use crate::Color;
use crate::sphere::primitives::{lat_lon_to_unit, nearest_point_on_arc, point_in_spherical_polygon_eps, spherical_distance, unit_to_lat_lon};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    collections::{BTreeMap, HashMap},
    f64::consts::{PI, SQRT_2},
};

const OFFSET: f64 = 1e-4;

//counts this thread's allocations, so a test can pin a query as allocation-free
struct CountingAlloc;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOCATOR: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn verts(positions: &[DVec3]) -> Vec<Vertex> {
    positions
        .iter()
        .enumerate()
        .map(|(i, &pos)| Vertex {
            pos: Point(pos),
            tag: 50 + i as u64,
        })
        .collect()
}

fn edge(v0: u32, v1: u32, tag: u64) -> Edge {
    Edge {
        v0: VertexId(v0),
        v1: VertexId(v1),
        tag,
    }
}

//a cycle of (edge index, reversed)
fn cycle(oriented: &[(u32, bool)]) -> Vec<(EdgeId, bool)> {
    oriented.iter().map(|&(e, r)| (EdgeId(e), r)).collect()
}

fn area(cycles: Vec<Vec<(EdgeId, bool)>>, tag: u64) -> Area {
    Area { cycles, tag, id: None }
}

fn build(positions: &[DVec3], edges: Vec<Edge>, areas: Vec<Area>) -> Map {
    MapBuilder {
        vertices: verts(positions),
        edges,
        areas,
        ..MapBuilder::default()
    }
    .build()
}

fn deg(lat: f64, lon: f64) -> DVec3 {
    lat_lon_to_unit(lat.to_radians(), lon.to_radians())
}

//the tag of the area containing p
fn tag_at(m: &Map, p: DVec3) -> Option<u64> {
    m.area_at(Point(p), OFFSET).map(|a| m.area_tag(a))
}

//the sorted edge tags of the border between the two areas tagged a and b
fn border_tags(m: &Map, a: u64, b: u64) -> Vec<u64> {
    let (a, b) = (m.area_by_tag(a).unwrap(), m.area_by_tag(b).unwrap());
    let mut tags: Vec<u64> = m.border_edges(a, b).iter().map(|&e| m.edge_tag(e)).collect();
    tags.sort_unstable();
    tags
}

fn border_length(m: &Map, a: u64, b: u64) -> f64 {
    m.border_length(m.area_by_tag(a).unwrap(), m.area_by_tag(b).unwrap())
}

//a square (a=NW, b=NE, c=SE, d=SW) split by diagonal a-c into triangle abc (tag 1) and acd (tag 2). cycles are oriented interior-on-left (CCW seen from outside), so a point is inside a triangle iff inside its cycle
fn two_triangles() -> (Map, DVec3, DVec3) {
    let a = lat_lon_to_unit(0.1, -0.1); //NW
    let b = lat_lon_to_unit(0.1, 0.1); //NE
    let c = lat_lon_to_unit(-0.1, 0.1); //SE
    let d = lat_lon_to_unit(-0.1, -0.1); //SW
    let edges = vec![
        edge(0, 2, 100), //a-c, the shared diagonal border
        edge(0, 1, 101), //a-b
        edge(1, 2, 102), //b-c
        edge(0, 3, 103), //a-d
        edge(3, 2, 104), //d-c
    ];
    let p1 = area(vec![cycle(&[(0, false), (2, true), (1, true)])], 1); //a->c->b->a, interior (triangle abc) on the left
    let p2 = area(vec![cycle(&[(3, false), (4, false), (0, true)])], 2); //a->d->c->a, interior (triangle acd) on the left
    (build(&[a, b, c, d], edges, vec![p1, p2]), a, c)
}

//a lat/lon square (degrees, centered on lat 0) appended as 4 vertices SW, SE, NE, NW and the 4 edges between them in that order, tagged edge_tag.. . returns the index of its first edge
fn push_square(vertices: &mut Vec<DVec3>, edges: &mut Vec<Edge>, half_deg: f64, center_lon_deg: f64, edge_tag: u64) -> u32 {
    let (h, c) = (half_deg.to_radians(), center_lon_deg.to_radians());
    let base = vertices.len() as u32;
    vertices.extend([
        lat_lon_to_unit(-h, c - h),
        lat_lon_to_unit(-h, c + h),
        lat_lon_to_unit(h, c + h),
        lat_lon_to_unit(h, c - h),
    ]);
    let e = edges.len() as u32;
    for k in 0..4 {
        edges.push(edge(base + k, base + (k + 1) % 4, edge_tag + k as u64));
    }
    e
}

//the square's cycle with its inside on the left (SW->SE->NE->NW)
fn inside(e: u32) -> Vec<(EdgeId, bool)> {
    (e..e + 4).map(|i| (EdgeId(i), false)).collect()
}

//the square's cycle with its outside on the left (reversed edges, NW->NE->SE->SW)
fn outside(e: u32) -> Vec<(EdgeId, bool)> {
    (e..e + 4).rev().map(|i| (EdgeId(i), true)).collect()
}

fn ring_length(vertices: &[DVec3], edges: &[Edge], e: u32) -> f64 {
    (e..e + 4)
        .map(|i| {
            let te = edges[i as usize];
            spherical_distance(vertices[te.v0.index()], vertices[te.v1.index()])
        })
        .sum()
}

//three nested squares (±20°, ±10°, ±4°) split the sphere into: the outer face (tag 10), an area with a hole (11), the ring between the hole and an island (12, itself holed), and the island (13)
fn nested_squares() -> (Map, Vec<DVec3>, Vec<Edge>, [u32; 3]) {
    let (mut vertices, mut edges) = (Vec::new(), Vec::new());
    let big = push_square(&mut vertices, &mut edges, 20.0, 0.0, 100);
    let hole = push_square(&mut vertices, &mut edges, 10.0, 0.0, 200);
    let island = push_square(&mut vertices, &mut edges, 4.0, 0.0, 300);
    let areas = vec![
        area(vec![outside(big)], 10),
        area(vec![inside(big), outside(hole)], 11),
        area(vec![inside(hole), outside(island)], 12),
        area(vec![inside(island)], 13),
    ];
    (build(&vertices, edges.clone(), areas), vertices, edges, [big, hole, island])
}

//a partition of the sphere into step_deg lat/lon cells between ±(90 - step_deg), plus one cap around each pole
fn lat_lon_grid(step_deg: f64) -> Map {
    let (vertices, edges, areas) = lat_lon_grid_parts(step_deg);
    build(&vertices, edges, areas)
}

//lat_lon_grid's inputs: its edges' and areas' tags are 0..n in order
fn lat_lon_grid_parts(step_deg: f64) -> (Vec<DVec3>, Vec<Edge>, Vec<Area>) {
    let rows = (180.0 / step_deg) as u32 - 2; //cell rows between the polar caps
    let cols = (360.0 / step_deg) as u32;
    let v = |r: u32, c: u32| r * cols + c % cols;
    let mut vertices = Vec::new();
    for r in 0..=rows {
        for c in 0..cols {
            vertices.push(deg(-90.0 + step_deg * (r + 1) as f64, -180.0 + step_deg * c as f64));
        }
    }
    let mut edges = Vec::new();
    let row_edge = |r: u32, c: u32| r * (2 * cols) + c % cols; //r's eastward edge leaving column c
    let col_edge = |r: u32, c: u32| r * (2 * cols) + cols + c % cols; //the northward edge leaving (r, c)
    for r in 0..=rows {
        for c in 0..cols {
            edges.push(edge(v(r, c), v(r, c + 1), edges.len() as u64));
        }
        if r < rows {
            for c in 0..cols {
                edges.push(edge(v(r, c), v(r + 1, c), edges.len() as u64));
            }
        }
    }
    let mut areas = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let quad = [
                (row_edge(r, c), false),
                (col_edge(r, c + 1), false),
                (row_edge(r + 1, c), true),
                (col_edge(r, c), true),
            ];
            areas.push(area(vec![cycle(&quad)], areas.len() as u64));
        }
    }
    let south: Vec<(u32, bool)> = (0..cols).rev().map(|c| (row_edge(0, c), true)).collect();
    let north: Vec<(u32, bool)> = (0..cols).map(|c| (row_edge(rows, c), false)).collect();
    areas.push(area(vec![cycle(&south)], areas.len() as u64));
    areas.push(area(vec![cycle(&north)], areas.len() as u64));
    (vertices, edges, areas)
}

//the O(areas) scan area_at must agree with
fn area_at_by_scan(m: &Map, p: DVec3, offset: f64) -> Option<AreaId> {
    (0..m.area_count() as u32).map(AreaId).find(|&a| {
        m.area_rings(a)
            .all(|ring| point_in_spherical_polygon_eps(p, bytemuck::cast_slice(ring), offset))
    })
}

//deterministic points spread over the whole sphere
fn scattered_points(count: usize) -> impl Iterator<Item = DVec3> {
    let golden = PI * (3.0 - 5.0_f64.sqrt());
    (0..count).map(move |i| {
        let y = 1.0 - 2.0 * (i as f64 + 0.5) / count as f64;
        lat_lon_to_unit(y.asin(), (i as f64 * golden).rem_euclid(2.0 * PI) - PI)
    })
}

//tags 0..n in order (a .bruhl file's) are looked up with no table; others through a sorted one (lat_lon_grid's vertices are tagged from 50)
#[test]
fn dense_and_sparse_tags_both_find_their_elements() {
    let m = lat_lon_grid(30.0);
    let (areas, edges, vertices) = (m.area_count() as u64, m.edges().len() as u64, m.vertices().len() as u64);
    assert!((0..areas).all(|t| m.area_by_tag(t) == Some(AreaId(t as u32))));
    assert!((0..edges).all(|t| m.edge_by_tag(t) == Some(EdgeId(t as u32))));
    assert!((0..vertices).all(|t| m.vertex_by_tag(50 + t) == Some(VertexId(t as u32))));
    assert_eq!(
        (
            m.area_by_tag(areas),
            m.edge_by_tag(u64::MAX),
            m.vertex_by_tag(49),
            m.vertex_by_tag(50 + vertices)
        ),
        (None, None, None, None)
    );
}

//an id's areas are every area carrying it, ascending, and no other: not those whose id it is a prefix of, nor those whose id is a prefix of it
#[test]
fn areas_by_id_finds_every_piece_of_an_id() {
    let (vertices, edges, mut areas) = lat_lon_grid_parts(30.0);
    let names = ["sea", "a", "ab", "b"];
    for (a, area) in areas.iter_mut().enumerate() {
        area.id = (a % 7 != 0).then(|| names[a % 4].to_owned());
    }
    let ids: Vec<Option<String>> = areas.iter().map(|a| a.id.clone()).collect();
    let m = build(&vertices, edges, areas);
    for (a, id) in ids.iter().enumerate() {
        assert_eq!(m.area_id(AreaId(a as u32)), id.as_deref());
    }
    for name in names.into_iter().chain(["", "aa", "abc", "zz"]) {
        let want: Vec<AreaId> = (0..ids.len())
            .filter(|&a| ids[a].as_deref() == Some(name))
            .map(|a| AreaId(a as u32))
            .collect();
        assert_eq!(m.areas_by_id(name), want.as_slice(), "{name:?}");
    }
    assert!(m.border_edges(AreaId(9999), AreaId(0)).is_empty(), "an area past the end has no borders");
}

#[test]
fn ids_are_build_order_and_tags_map_both_ways() {
    let (m, ..) = two_triangles();
    assert_eq!(m.area_tag(AreaId(1)), 2);
    assert_eq!(m.area_by_tag(2), Some(AreaId(1)));
    assert_eq!(m.area_by_tag(99), None);
    assert_eq!(m.edge_tag(EdgeId(0)), 100);
    assert_eq!(m.edge_by_tag(102), Some(EdgeId(2)));
    assert_eq!(m.edge_by_tag(99), None);
    assert_eq!(m.vertex_tag(VertexId(3)), 53);
    assert_eq!(m.vertex_by_tag(51), Some(VertexId(1)));
    assert_eq!(m.vertex_by_tag(99), None);
}

#[test]
fn each_map_has_a_distinct_id() {
    assert_ne!(Map::default().id(), Map::default().id());
}

#[test]
fn edge_sides_follow_the_cycle_orientation() {
    let (m, ..) = two_triangles();
    let (t1, t2) = (Some(AreaId(0)), Some(AreaId(1)));
    assert_eq!(
        m.edge_sides(EdgeId(0)),
        EdgeSides { left: t1, right: t2 },
        "a-c: triangle abc runs it forward"
    );
    assert_eq!(
        m.edge_sides(EdgeId(1)),
        EdgeSides { left: None, right: t1 },
        "a-b: only abc, against its direction"
    );
    assert_eq!(
        m.edge_sides(EdgeId(3)),
        EdgeSides { left: t2, right: None },
        "a-d: only acd, along its direction"
    );
}

//both sides of a spur are the area around it, whether it is woven into a ring or dangles as its own whole-filament cycle
#[test]
fn edge_sides_put_one_area_on_both_sides_of_a_spur() {
    let (mut vertices, mut edges) = (Vec::new(), Vec::new());
    let sq = push_square(&mut vertices, &mut edges, 10.0, 0.0, 100);
    vertices.extend([deg(-2.0, -2.0), deg(2.0, 2.0), deg(3.0, 3.0)]);
    let woven = edges.len() as u32;
    edges.push(edge(0, 4, 900));
    edges.push(edge(5, 6, 901)); //a separate dangling chain, so its cycle is dropped
    let mut spurred = cycle(&[(woven, false), (woven, true)]);
    spurred.extend(inside(sq));
    let areas = vec![
        area(vec![spurred, cycle(&[(woven + 1, false), (woven + 1, true)])], 1),
        area(vec![outside(sq)], 2),
    ];
    let m = build(&vertices, edges, areas);
    let both = EdgeSides {
        left: Some(AreaId(0)),
        right: Some(AreaId(0)),
    };
    assert_eq!(m.edge_sides(EdgeId(woven)), both);
    assert_eq!(m.edge_sides(EdgeId(woven + 1)), both);
    assert_eq!(m.area_cycles(AreaId(0)).len(), 1, "the dangling chain's cycle is dropped");
}

#[test]
fn border_class_compares_the_groups_on_either_side() {
    let (a, b) = (Some(AreaId(0)), Some(AreaId(1)));
    let sides = |left, right| EdgeSides { left, right };
    let same = |_: AreaId| 7;
    let own = |area: AreaId| area.0;
    assert_eq!(sides(a, b).class(same), BorderClass::WithinGroup);
    assert_eq!(sides(a, b).class(own), BorderClass::BetweenGroups);
    assert_eq!(sides(a, a).class(own), BorderClass::OneSided, "a spur");
    assert_eq!(sides(a, None).class(own), BorderClass::OneSided, "the map's edge");
    assert_eq!(sides(None, None).class(own), BorderClass::OneSided, "an edge no area runs along");
}

#[test]
fn neighbors_are_sorted_and_exclude_self_and_non_adjacent_areas() {
    let (m, ..) = nested_squares();
    let id = |tag| m.area_by_tag(tag).unwrap();
    assert_eq!(m.neighbors(id(10)), &[id(11)]);
    assert_eq!(m.neighbors(id(11)), &[id(10), id(12)]);
    assert_eq!(m.neighbors(id(12)), &[id(11), id(13)]);
    assert_eq!(m.neighbors(id(13)), &[id(12)]);
    assert_eq!(Map::default().area_count(), 0);
}

#[test]
fn a_filament_edge_gives_no_neighbor() {
    let m = build(
        &[lat_lon_to_unit(0.0, 0.0), lat_lon_to_unit(0.1, 0.0)],
        vec![edge(0, 1, 100)],
        vec![area(vec![cycle(&[(0, false), (0, true)])], 1)],
    );
    assert!(m.neighbors(AreaId(0)).is_empty());
    assert!(m.border_edges(AreaId(0), AreaId(0)).is_empty(), "an area has no border with itself");
}

//two triangles abc and acd sharing edge a-c (edge index 0)
#[test]
fn border_queries_resolve_the_shared_edge() {
    let a = lat_lon_to_unit(0.0, 0.0);
    let b = lat_lon_to_unit(0.2, 0.0);
    let c = lat_lon_to_unit(0.0, 0.2);
    let d = lat_lon_to_unit(-0.2, 0.0);
    let edges = vec![
        edge(0, 2, 100), //a-c, the shared border
        edge(0, 1, 101), //a-b
        edge(1, 2, 102), //b-c
        edge(0, 3, 103), //a-d
        edge(3, 2, 104), //d-c
    ];
    let p1 = area(vec![cycle(&[(1, false), (2, false), (0, true)])], 1); //a->b->c->a, so the shared edge is traversed c->a (reversed)
    let p2 = area(vec![cycle(&[(0, false), (4, true), (3, true)])], 2); //a->c->d->a, so the shared edge is traversed a->c (forward)
    let m = build(&[a, b, c, d], edges, vec![p1, p2]);
    assert_eq!(border_tags(&m, 1, 2), vec![100], "the shared border is edge tag 100");
    assert_eq!(border_tags(&m, 2, 1), vec![100], "border query is order-independent");
    assert!((border_length(&m, 1, 2) - spherical_distance(a, c)).abs() < 1e-12);
    assert!(m.border_edges(AreaId(0), AreaId(999)).is_empty(), "non-adjacent pair yields no border");
    assert_eq!(m.border_length(AreaId(0), AreaId(999)), 0.0);
}

//the build drops a whole-filament cycle (a dangling chain that is its own boundary component) but keeps a real area cycle and an embedded-spur cycle (a spur woven into a real ring is one non-filament cycle)
#[test]
fn build_strips_whole_filament_cycles_but_keeps_embedded_spurs() {
    let a = lat_lon_to_unit(0.1, -0.1);
    let b = lat_lon_to_unit(0.1, 0.1);
    let c = lat_lon_to_unit(-0.1, 0.0);
    let tip = lat_lon_to_unit(0.0, 0.5); //spur tip, well outside the triangle
    let edges = vec![edge(0, 1, 300), edge(1, 2, 301), edge(2, 0, 302), edge(0, 3, 303)]; //a-b, b-c, c-a, a-tip (the spur)
    //one area with two cycles: a real ring with the spur woven in (a->tip->a->b->c->a), and a separate pure-filament cycle on the spur alone
    let pa = area(
        vec![
            cycle(&[(3, false), (3, true), (0, false), (1, false), (2, false)]), //embedded spur, not a filament overall
            cycle(&[(3, false), (3, true)]),                                     //whole filament: the spur out and back
        ],
        1,
    );
    let m = build(&[a, b, c, tip], edges, vec![pa]);
    let stored: Vec<_> = m.area_cycles(AreaId(0)).map(Vec::from_iter).collect();
    assert_eq!(stored.len(), 1, "the pure-filament cycle is dropped, the spurred ring is kept");
    assert_eq!(stored[0].len(), 5, "the kept cycle is the embedded-spur ring, untouched");
}

#[test]
fn area_rings_walk_the_start_vertex_of_each_oriented_edge() {
    let (m, a, c) = two_triangles();
    let b = lat_lon_to_unit(0.1, 0.1);
    let rings: Vec<&[DVec3]> = m.area_rings(AreaId(0)).map(bytemuck::cast_slice).collect();
    assert_eq!(rings, vec![&[a, c, b][..]]);
}

#[test]
fn bounds_cap_and_box_enclose_a_small_area() {
    let (m, ..) = two_triangles();
    let b = m.area_bounds(AreaId(0));
    assert!(!b.outer);
    assert!(b.cap_center.0.dot(DVec3::X) > 0.9, "the cap center points toward the area");
    assert!(b.cap_radius > 0.05 && b.cap_radius < 0.2);
    assert!(b.lon_min < 0.0 && b.lon_max > 0.0 && b.lat_min < 0.0 && b.lat_max > 0.0);
}

#[test]
fn bounds_flag_only_the_outer_face_of_a_small_triangle() {
    let (a, b, c) = (lat_lon_to_unit(0.1, -0.1), lat_lon_to_unit(0.1, 0.1), lat_lon_to_unit(-0.1, 0.0));
    let edges = vec![edge(0, 1, 200), edge(1, 2, 201), edge(2, 0, 202)];
    let inner = area(vec![cycle(&[(0, false), (1, false), (2, false)])], 1);
    let outer = area(vec![cycle(&[(2, true), (1, true), (0, true)])], 2);
    let m = build(&[a, b, c], edges, vec![inner, outer]);
    let flagged: Vec<bool> = [AreaId(0), AreaId(1)].map(|id| m.area_bounds(id).outer).to_vec();
    assert_eq!(flagged.iter().filter(|&&outer| outer).count(), 1, "exactly one face is the outer one");
}

#[test]
fn bounds_of_a_boundary_free_area_are_flagged_outer() {
    let m = build(&[], vec![], vec![area(vec![], 7)]);
    assert!(m.area_bounds(AreaId(0)).outer);
}

//a wrapped bounding box reports its covering arc: past PI on the east, starting west of the antimeridian
#[test]
fn bounds_box_wraps_through_the_antimeridian() {
    let (mut vertices, mut edges) = (Vec::new(), Vec::new());
    let sq = push_square(&mut vertices, &mut edges, 5.0, 180.0, 100);
    let m = build(&vertices, edges, vec![area(vec![inside(sq)], 1)]);
    let b = m.area_bounds(AreaId(0));
    assert!((b.lon_min - 175.0_f64.to_radians()).abs() < 1e-9);
    assert!((b.lon_max - 185.0_f64.to_radians()).abs() < 1e-9);
}

//the latitude range covers the interior, whose extremes lie on the boundary except at a pole the area holds
#[test]
fn bounds_latitude_reaches_a_held_pole() {
    let positions: Vec<DVec3> = (0..8).map(|k| deg(60.0, 45.0 * k as f64)).collect();
    let edges = (0..8).map(|k| edge(k, (k + 1) % 8, 600 + k as u64)).collect();
    let north = area(vec![(0..8).map(|k| (EdgeId(k), false)).collect()], 1); //eastward, the pole on the left
    let south = area(vec![(0..8).rev().map(|k| (EdgeId(k), true)).collect()], 2);
    let m = build(&positions, edges, vec![north, south]);
    let (n, s) = (m.area_bounds(AreaId(0)), m.area_bounds(AreaId(1)));
    assert_eq!(n.lat_max, std::f64::consts::FRAC_PI_2);
    assert!(
        n.lat_min > 59.9_f64.to_radians() && n.lat_min < 60.1_f64.to_radians(),
        "the cap's southern bound is its boundary"
    );
    assert_eq!(s.lat_min, -std::f64::consts::FRAC_PI_2);
    assert!(
        s.lat_max > 61.0_f64.to_radians() && s.lat_max < 62.5_f64.to_radians(),
        "the rest's northern bound is the boundary's poleward bow"
    );
}

#[test]
fn area_at_picks_the_containing_triangle() {
    let (m, ..) = two_triangles();
    assert_eq!(tag_at(&m, lat_lon_to_unit(0.05, 0.05)), Some(1), "inside abc, NE of the diagonal");
    assert_eq!(tag_at(&m, lat_lon_to_unit(-0.05, -0.05)), Some(2), "inside acd, SW of the diagonal");
    assert_eq!(
        tag_at(&m, lat_lon_to_unit(0.5, 0.5)),
        None,
        "the triangles leave the rest of the sphere uncovered"
    );
}

#[test]
fn area_at_on_an_edgeless_map_is_the_whole_sphere_area() {
    let m = build(&[], vec![], vec![area(vec![], 7)]);
    assert_eq!(tag_at(&m, DVec3::X), Some(7));
    assert_eq!(Map::default().area_at(Point(DVec3::X), OFFSET), None, "no areas at all");
}

#[test]
fn area_at_on_a_filament_only_map_is_the_whole_sphere_area() {
    let chain = [lat_lon_to_unit(0.0, -0.2), lat_lon_to_unit(0.0, 0.0), lat_lon_to_unit(0.0, 0.2)];
    let there_and_back = cycle(&[(0, false), (1, false), (1, true), (0, true)]);
    let m = build(&chain, vec![edge(0, 1, 300), edge(1, 2, 301)], vec![area(vec![there_and_back], 7)]);
    assert_eq!(m.area_cycles(AreaId(0)).len(), 0);
    for p in scattered_points(200) {
        assert_eq!(tag_at(&m, p), Some(7), "at {p:?}");
        assert_eq!(m.area_at(Point(p), OFFSET), area_at_by_scan(&m, p, OFFSET), "at {p:?}");
    }
    assert_eq!(
        tag_at(&m, chain[1]),
        Some(7),
        "the chain bounds nothing, so a point on it is still in the area"
    );
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "must be the only area")]
fn build_asserts_a_cycle_less_area_is_alone() {
    let (a, b, c) = (lat_lon_to_unit(0.1, -0.1), lat_lon_to_unit(0.1, 0.1), lat_lon_to_unit(-0.1, 0.0));
    let triangle = cycle(&[(0, false), (1, false), (2, false)]);
    build(
        &[a, b, c],
        vec![edge(0, 1, 300), edge(1, 2, 301), edge(2, 0, 302)],
        vec![area(vec![], 1), area(vec![triangle], 2)],
    );
}

#[test]
fn area_at_resolves_holes_islands_and_the_outer_face() {
    let (m, ..) = nested_squares();
    assert_eq!(tag_at(&m, deg(0.0, 0.0)), Some(13), "the island");
    assert_eq!(tag_at(&m, deg(7.0, 0.0)), Some(12), "between the hole's edge and the island");
    assert_eq!(tag_at(&m, deg(-7.0, -7.0)), Some(12));
    assert_eq!(tag_at(&m, deg(15.0, 0.0)), Some(11), "the holed area, outside its hole");
    assert_eq!(tag_at(&m, deg(-15.0, 15.0)), Some(11));
    assert_eq!(tag_at(&m, deg(40.0, 0.0)), Some(10), "the outer face");
    assert_eq!(tag_at(&m, deg(0.0, 180.0)), Some(10), "the outer face reaches the antipode");
    assert_eq!(tag_at(&m, DVec3::Y), Some(10), "and both poles");
    assert_eq!(tag_at(&m, -DVec3::Y), Some(10));
}

#[test]
fn border_queries_follow_nesting() {
    let (m, vertices, edges, [big, hole, island]) = nested_squares();
    assert_eq!(
        border_tags(&m, 10, 11),
        vec![100, 101, 102, 103],
        "outer face / holed area share the big square"
    );
    assert_eq!(
        border_tags(&m, 11, 12),
        vec![200, 201, 202, 203],
        "a hole's ring is a border with what fills it"
    );
    assert_eq!(border_tags(&m, 13, 12), vec![300, 301, 302, 303], "an island borders the area around it");
    for (a, b, e) in [(10, 11, big), (11, 12, hole), (12, 13, island)] {
        let want = ring_length(&vertices, &edges, e);
        assert!((border_length(&m, a, b) - want).abs() < 1e-12, "border {a}-{b} sums its edge lengths");
        assert_eq!(border_length(&m, a, b), border_length(&m, b, a), "order-independent");
    }
    //nested but not touching: no border
    for (a, b) in [(10, 12), (10, 13), (11, 13)] {
        assert!(border_tags(&m, a, b).is_empty(), "{a} and {b} are not adjacent");
        assert_eq!(border_length(&m, a, b), 0.0);
    }
}

//an outer face whose boundary is two disjoint islands: a point is in the sea iff outside both
#[test]
fn area_at_resolves_an_outer_face_with_two_islands() {
    let (mut vertices, mut edges) = (Vec::new(), Vec::new());
    let west = push_square(&mut vertices, &mut edges, 5.0, -30.0, 100);
    let east = push_square(&mut vertices, &mut edges, 5.0, 30.0, 200);
    let areas = vec![
        area(vec![outside(west), outside(east)], 1),
        area(vec![inside(west)], 2),
        area(vec![inside(east)], 3),
    ];
    let m = build(&vertices, edges.clone(), areas);
    assert_eq!(tag_at(&m, deg(0.0, -30.0)), Some(2));
    assert_eq!(tag_at(&m, deg(0.0, 30.0)), Some(3));
    assert_eq!(tag_at(&m, deg(0.0, 0.0)), Some(1), "between the islands");
    assert_eq!(tag_at(&m, deg(0.0, 180.0)), Some(1));
    assert_eq!(border_tags(&m, 1, 2), vec![100, 101, 102, 103]);
    assert_eq!(border_tags(&m, 1, 3), vec![200, 201, 202, 203]);
    assert!(border_tags(&m, 2, 3).is_empty(), "the islands don't touch");
    assert!((border_length(&m, 1, 3) - ring_length(&vertices, &edges, east)).abs() < 1e-12);
}

//a ±10° square with a spur from its SW corner to (-2°, -2°), woven into the inside face's cycle. points beside and beyond the spur tip classify as for the plain square, and the spur (same area both sides) is not a border
#[test]
fn area_at_and_borders_ignore_an_embedded_spur() {
    let (mut vertices, mut edges) = (Vec::new(), Vec::new());
    let sq = push_square(&mut vertices, &mut edges, 10.0, 0.0, 100);
    vertices.push(deg(-2.0, -2.0));
    let spur = edges.len() as u32;
    edges.push(edge(0, 4, 900));
    let mut spurred = cycle(&[(spur, false), (spur, true)]); //out from SW to the tip and back, then round the square
    spurred.extend(inside(sq));
    let m = build(&vertices, edges, vec![area(vec![spurred], 1), area(vec![outside(sq)], 2)]);
    for p in [
        deg(-6.0, -5.0),
        deg(-5.0, -6.0),
        deg(0.0, 0.0),
        deg(5.0, 5.0),
        deg(-9.0, 9.0),
        deg(9.0, -9.0),
    ] {
        assert_eq!(tag_at(&m, p), Some(1), "{p:?} is inside the spurred square");
    }
    assert_eq!(tag_at(&m, deg(-15.0, -15.0)), Some(2), "past the spurred corner, outside");
    assert_eq!(tag_at(&m, deg(0.0, 180.0)), Some(2));
    assert_eq!(border_tags(&m, 1, 2), vec![100, 101, 102, 103], "the spur is not part of the border");
    assert!(border_tags(&m, 1, 1).is_empty());
}

//a ±20° square with a ±10° hole, joined by a bridge edge from the outer SW corner to the hole's SW corner, so the annulus is one keyhole cycle traversing the bridge both ways
#[test]
fn area_at_and_borders_handle_a_bridged_hole() {
    let (mut vertices, mut edges) = (Vec::new(), Vec::new());
    let outer = push_square(&mut vertices, &mut edges, 20.0, 0.0, 100);
    let hole = push_square(&mut vertices, &mut edges, 10.0, 0.0, 200);
    let bridge = edges.len() as u32;
    edges.push(edge(0, 4, 900)); //outer SW -> hole SW
    //round the outer square from SW, across the bridge, round the hole clockwise from its SW, and back across the bridge
    let mut keyhole = inside(outer);
    keyhole.push((EdgeId(bridge), false));
    keyhole.extend(outside(hole));
    keyhole.push((EdgeId(bridge), true));
    let m = build(
        &vertices,
        edges.clone(),
        vec![area(vec![keyhole], 1), area(vec![inside(hole)], 2), area(vec![outside(outer)], 3)],
    );
    assert_eq!(m.area_cycles(AreaId(0)).len(), 1, "the keyhole is kept as one cycle");
    //both sides of the bridge, and the far side of the annulus
    for p in [deg(-15.0, -13.0), deg(-13.0, -15.0), deg(15.0, 15.0), deg(0.0, 15.0)] {
        assert_eq!(tag_at(&m, p), Some(1), "{p:?} is in the annulus");
    }
    assert_eq!(tag_at(&m, deg(0.0, 0.0)), Some(2), "the hole");
    assert_eq!(tag_at(&m, deg(-5.0, -5.0)), Some(2), "the hole, toward the bridged corner");
    assert_eq!(tag_at(&m, deg(40.0, 0.0)), Some(3), "outside");
    assert_eq!(
        border_tags(&m, 1, 2),
        vec![200, 201, 202, 203],
        "the bridge is not part of the hole's border"
    );
    assert_eq!(border_tags(&m, 1, 3), vec![100, 101, 102, 103]);
    assert!((border_length(&m, 1, 2) - ring_length(&vertices, &edges, hole)).abs() < 1e-12);
    assert!(border_tags(&m, 2, 3).is_empty());
}

//a border made of several edges (a ±10° square split into west/east halves by a two-edge chain through its center) lists every shared edge and sums their lengths
#[test]
fn border_spanning_several_edges_sums_them() {
    let (sw, s_mid, se, ne, n_mid, nw, c) = (
        deg(-10.0, -10.0),
        deg(-10.0, 0.0),
        deg(-10.0, 10.0),
        deg(10.0, 10.0),
        deg(10.0, 0.0),
        deg(10.0, -10.0),
        deg(0.0, 0.0),
    );
    let edges = vec![
        edge(0, 1, 100), //sw - s_mid
        edge(1, 2, 101), //s_mid - se
        edge(2, 3, 102), //se - ne
        edge(3, 4, 103), //ne - n_mid
        edge(4, 5, 104), //n_mid - nw
        edge(5, 0, 105), //nw - sw
        edge(1, 6, 200), //s_mid - c, the shared border's first edge
        edge(6, 4, 201), //c - n_mid, its second
    ];
    let west = area(vec![cycle(&[(0, false), (6, false), (7, false), (4, false), (5, false)])], 1); //sw->s_mid->c->n_mid->nw->sw
    let east = area(vec![cycle(&[(1, false), (2, false), (3, false), (7, true), (6, true)])], 2); //s_mid->se->ne->n_mid->c->s_mid
    let outer_cycle: Vec<(u32, bool)> = (0..6).rev().map(|i| (i, true)).collect();
    let outer = area(vec![cycle(&outer_cycle)], 3);
    let m = build(&[sw, s_mid, se, ne, n_mid, nw, c], edges, vec![west, east, outer]);
    assert_eq!(tag_at(&m, deg(0.0, -5.0)), Some(1));
    assert_eq!(tag_at(&m, deg(0.0, 5.0)), Some(2));
    assert_eq!(tag_at(&m, deg(30.0, 0.0)), Some(3));
    assert_eq!(border_tags(&m, 1, 2), vec![200, 201]);
    let want = spherical_distance(s_mid, c) + spherical_distance(c, n_mid);
    assert!((border_length(&m, 2, 1) - want).abs() < 1e-12);
    assert_eq!(border_tags(&m, 1, 3), vec![100, 104, 105]);
    assert_eq!(border_tags(&m, 2, 3), vec![101, 102, 103]);
}

#[test]
fn area_at_matches_a_full_scan_on_a_grid_with_polar_caps() {
    let m = lat_lon_grid(10.0);
    for p in scattered_points(1500) {
        assert_eq!(m.area_at(Point(p), OFFSET), area_at_by_scan(&m, p, OFFSET), "at {p:?}");
        assert!(m.area_at(Point(p), OFFSET).is_some(), "the grid covers the sphere, {p:?} is in no area");
    }
    assert_eq!(
        m.area_at(Point(DVec3::Y), OFFSET),
        Some(AreaId(m.area_count() as u32 - 1)),
        "the north pole is in the north cap"
    );
    assert_eq!(
        m.area_at(Point(-DVec3::Y), OFFSET),
        Some(AreaId(m.area_count() as u32 - 2)),
        "the south pole is in the south cap"
    );
}

//areas of mixed sizes, nested and with no usable cap: the index's two candidate lists must merge to the same answer
#[test]
fn area_at_matches_a_full_scan_on_nested_and_outer_areas() {
    let (nested, ..) = nested_squares();
    let (mut vertices, mut edges) = (Vec::new(), Vec::new());
    let mut sea = Vec::new();
    let mut islands = Vec::new();
    //islands crossing the antimeridian and around the map, plus one big enough to span a hemisphere
    for (i, (half, lon)) in [(5.0, 180.0), (5.0, -170.0), (40.0, 60.0), (2.0, -60.0), (12.0, -120.0)]
        .iter()
        .enumerate()
    {
        let sq = push_square(&mut vertices, &mut edges, *half, *lon, 100 * (i as u64 + 1));
        sea.push(outside(sq));
        islands.push(area(vec![inside(sq)], 2 + i as u64));
    }
    islands.insert(0, area(sea, 1));
    let archipelago = build(&vertices, edges, islands);
    for m in [&nested, &archipelago] {
        for p in scattered_points(1500) {
            assert_eq!(m.area_at(Point(p), OFFSET), area_at_by_scan(m, p, OFFSET), "at {p:?}");
        }
    }
}

//the prefilter is what makes a hovered-every-frame query cheap: on a uniform map a query tests a handful of areas, not all of them
#[test]
fn area_at_candidates_stay_local_on_a_uniform_map() {
    let m = lat_lon_grid(5.0);
    assert!(m.area_count() > 2000);
    m.area_at(Point(DVec3::X), OFFSET); //builds the index
    let index = m.area_index.get().unwrap();
    for p in scattered_points(2000) {
        let (near, unbounded) = index.candidates(p);
        assert!(near.len() <= 32, "{} candidates at {p:?}", near.len());
        assert!(unbounded.is_empty(), "every grid cell has a usable cap");
        let in_cap = near.iter().filter(|&&a| index.in_cap(a, p)).count();
        assert!(in_cap <= 8, "{in_cap} caps contain {p:?}");
    }
}

#[test]
fn area_at_does_not_allocate() {
    let m = lat_lon_grid(10.0);
    let points: Vec<DVec3> = scattered_points(200).collect();
    m.area_at(Point(DVec3::X), OFFSET); //the index is built on first use
    let before = ALLOCATIONS.with(Cell::get);
    let found = points.iter().filter(|&&p| m.area_at(Point(p), OFFSET).is_some()).count();
    assert_eq!(ALLOCATIONS.with(Cell::get), before, "area_at allocated");
    assert_eq!(found, points.len());
}

#[test]
fn indexes_are_built_lazily() {
    let (m, ..) = two_triangles();
    assert!(m.spatial.get().is_none() && m.area_index.get().is_none(), "a fresh map has built neither");
    m.area_at(Point(DVec3::X), OFFSET);
    assert!(
        m.area_index.get().is_some() && m.spatial.get().is_none(),
        "area_at builds only its own index"
    );
    m.nearest_vertex(Point(DVec3::X), 0.1);
    assert!(m.spatial.get().is_some());
}

#[test]
fn nearest_queries_on_an_empty_map_find_nothing() {
    let m = Map::default();
    assert!(m.nearest_vertex(Point(DVec3::X), PI).is_none());
    assert!(m.nearest_edge(Point(DVec3::X), PI).is_none());
}

#[test]
fn nearest_vertex_takes_the_closest_and_respects_the_radius() {
    let pts = [deg(0.0, 0.0), deg(0.0, 1.0), deg(1.0, 0.0)];
    let m = build(&pts, vec![], vec![]);
    let q = deg(0.1, 0.7); //closest to lon 1°
    let (id, d) = m.nearest_vertex(Point(q), 0.1).expect("within radius");
    assert_eq!(id, VertexId(1));
    assert!((d - spherical_distance(q, pts[1])).abs() < 1e-15, "returns the exact angular distance");
    //radius is inclusive of the nearest distance, exclusive just below it
    assert!(m.nearest_vertex(Point(q), d).is_some());
    assert!(m.nearest_vertex(Point(q), d * 0.999).is_none());
}

#[test]
fn nearest_edge_takes_the_closest_and_clamps_to_endpoints() {
    let vertices = [deg(0.0, 0.0), deg(0.0, 2.0), deg(1.0, 0.0), deg(1.0, 2.0)];
    let edges = vec![
        edge(0, 1, 100), //along the equator
        edge(2, 3, 101), //1° north of it
    ];
    let m = build(&vertices, edges, vec![]);
    let r = 1.0_f64.to_radians();
    let (id, _) = m.nearest_edge(Point(deg(0.3, 1.0)), r).expect("within radius");
    assert_eq!(id, EdgeId(0), "0.3° from the equator edge, 0.7° from the other");
    let (id, _) = m.nearest_edge(Point(deg(0.7, 1.0)), r).expect("within radius");
    assert_eq!(id, EdgeId(1));
    //past the east end of the equator edge: the nearest point is the endpoint itself
    let (id, np) = m.nearest_edge(Point(deg(0.0, 2.3)), r).expect("within radius of the endpoint");
    assert_eq!(id, EdgeId(0));
    assert!(spherical_distance(np.0, vertices[1]) < 1e-12, "clamped to the arc's endpoint");
    assert!(m.nearest_edge(Point(deg(0.0, 3.5)), r).is_none(), "too far past the endpoint");
}

#[test]
fn edges_within_lists_every_edge_in_the_radius_once() {
    let vertices = [deg(0.0, 0.0), deg(0.0, 2.0), deg(1.0, 0.0), deg(1.0, 2.0), deg(5.0, 0.0), deg(5.0, 2.0)];
    let m = build(&vertices, vec![edge(0, 1, 100), edge(2, 3, 101), edge(4, 5, 102)], vec![]);
    let q = deg(0.5, 1.0);
    let mut near: Vec<EdgeId> = m.edges_within(Point(q), 0.6_f64.to_radians()).into_iter().map(|(id, _)| id).collect();
    near.sort_unstable();
    assert_eq!(near, vec![EdgeId(0), EdgeId(1)], "the far edge stays out");
    for (id, on_arc) in m.edges_within(Point(q), 0.6_f64.to_radians()) {
        let e = &m.edges()[id.index()];
        let (a, b) = (m.vertices()[e.v0.index()].pos.0, m.vertices()[e.v1.index()].pos.0);
        assert!(spherical_distance(on_arc.0, nearest_point_on_arc(q, a, b)) < 1e-12);
    }
    assert!(m.edges_within(Point(q), 0.4_f64.to_radians()).is_empty());
    assert!(Map::default().edges_within(Point(q), PI).is_empty());
}

//long arcs are sampled densely, so a query near the end of a long arc, far from its midpoint, still finds it
#[test]
fn nearest_edge_finds_a_long_edge_away_from_its_midpoint() {
    let (a, b) = (deg(0.0, 0.0), deg(0.0, 57.0)); //~1 rad
    let m = build(&[a, b], vec![edge(0, 1, 7)], vec![]);
    let q = deg(0.5, 5.0); //~0.4 rad from the midpoint
    let (id, np) = m.nearest_edge(Point(q), 0.02).expect("long edge found near its end");
    assert_eq!(id, EdgeId(0));
    assert!(spherical_distance(np.0, nearest_point_on_arc(q, a, b)) < 1e-12);
}

//a query just off a 120° arc, near its ends, must find it however far it is from the arc's midpoint
#[test]
fn nearest_edge_finds_a_very_long_edge_near_its_ends() {
    let (a, b) = (deg(0.0, -60.0), deg(0.0, 60.0));
    let m = build(&[a, b], vec![edge(0, 1, 9)], vec![]);
    let snap = 0.5_f64.to_radians();
    for q in [deg(0.2, 54.0), deg(-0.2, -54.0)] {
        let (id, _) = m.nearest_edge(Point(q), snap).expect("found 6° from an end");
        assert_eq!(id, EdgeId(0));
    }
    //sweep the whole arc, including past both ends, just within the snap radius on either side
    for i in -20..=1220 {
        let lon = -61.0 + i as f64 * 0.1;
        for lat in [-0.49, 0.49] {
            let q = deg(lat, lon);
            let want = spherical_distance(q, nearest_point_on_arc(q, a, b)) <= snap;
            assert_eq!(m.nearest_edge(Point(q), snap).is_some(), want, "query at ({lat}°, {lon}°)");
        }
    }
}

#[test]
fn nearest_queries_pick_vertices_and_edges_by_id() {
    let (m, a, c) = two_triangles();
    //nearest vertex to a point just off a, within radius
    let (id, dist) = m.nearest_vertex(Point(lat_lon_to_unit(0.105, -0.1)), 0.05).expect("vertex within radius");
    assert_eq!(id, VertexId(0));
    assert!(dist < 0.05);
    assert!(
        m.nearest_vertex(Point(lat_lon_to_unit(0.5, 0.5)), 0.05).is_none(),
        "nothing within radius"
    );
    //nearest edge near the midpoint of the shared a-c diagonal (through the origin), snapped onto the arc
    let q = lat_lon_to_unit(0.0, 0.0);
    let (id, np) = m.nearest_edge(Point(q), 0.05).expect("edge within radius");
    assert_eq!(id, EdgeId(0));
    assert!(spherical_distance(np.0, nearest_point_on_arc(q, a, c)) < 1e-9);
}

//a game map's vertices commonly line up: a lat/lon grid has whole rows at one y and the equator at exactly y = 0
#[test]
fn nearest_queries_work_on_a_lat_lon_grid() {
    let m = lat_lon_grid(5.0);
    let (id, _) = m.nearest_vertex(Point(deg(0.4, 0.4)), 0.1).expect("vertex within radius");
    assert!(spherical_distance(m.vertices()[id.index()].pos.0, deg(0.0, 0.0)) < 1e-9);
    assert!(m.nearest_edge(Point(deg(0.4, 2.5)), 0.1).is_some());
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "not a unit vector")]
fn build_asserts_unit_vertices() {
    build(&[DVec3::X * 2.0, DVec3::Y], vec![edge(0, 1, 0)], vec![]);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "coincident or antipodal")]
fn build_asserts_well_defined_edges() {
    build(&[DVec3::X, -DVec3::X], vec![edge(0, 1, 0)], vec![]);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "isn't a closed chain")]
fn build_asserts_closed_cycles() {
    let (mut vertices, mut edges) = (Vec::new(), Vec::new());
    let sq = push_square(&mut vertices, &mut edges, 10.0, 0.0, 100);
    build(&vertices, edges, vec![area(vec![cycle(&[(sq, false), (sq + 2, false)])], 1)]);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "two areas share a tag")]
fn build_asserts_unique_tags() {
    let (mut vertices, mut edges) = (Vec::new(), Vec::new());
    let sq = push_square(&mut vertices, &mut edges, 10.0, 0.0, 100);
    build(&vertices, edges, vec![area(vec![inside(sq)], 1), area(vec![outside(sq)], 1)]);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "not a unit vector")]
fn area_at_asserts_a_unit_query() {
    let (m, ..) = two_triangles();
    m.area_at(Point(DVec3::new(1.0, 0.1, 0.0)), OFFSET);
}

//a square's anchor is its center, as far from each side as the square is half wide
#[test]
fn an_anchor_is_the_middle_of_a_square() {
    let (m, ..) = nested_squares();
    let island = m.area_by_tag(13).unwrap();
    let anchor = m.area_anchor(island);
    assert!(
        spherical_distance(anchor.pos.0, deg(0.0, 0.0)) < 0.1f64.to_radians(),
        "{:?}",
        unit_to_lat_lon(anchor.pos.0)
    );
    assert!(
        (anchor.clearance - 4f64.to_radians()).abs() < 0.1f64.to_radians(),
        "{}",
        anchor.clearance.to_degrees()
    );
    assert_eq!(m.area_anchor(island), anchor, "kept after the first query");
}

//an area with a hole anchors in its band where it is widest, in a corner: on the diagonal (x, x) the island's corner is (x - 4)√2 away and the hole's side 10 - x, equal at x = (10 + 4√2) / (1 + √2). the outer face anchors around the far side of the sphere
#[test]
fn anchors_avoid_holes_and_reach_around_the_sphere() {
    let (m, ..) = nested_squares();
    let band = m.area_by_tag(12).unwrap();
    let anchor = m.area_anchor(band);
    assert_eq!(m.area_at(anchor.pos, 1e-9), Some(band));
    let x = (10.0 + 4.0 * SQRT_2) / (1.0 + SQRT_2);
    assert!(
        (anchor.clearance - (10.0 - x).to_radians()).abs() < 0.05f64.to_radians(),
        "{}",
        anchor.clearance.to_degrees()
    );
    let (lat, lon) = unit_to_lat_lon(anchor.pos.0);
    assert!((lat.abs() - x.to_radians()).abs() < 0.3f64.to_radians() && (lon.abs() - x.to_radians()).abs() < 0.3f64.to_radians());
    let outer = m.area_by_tag(10).unwrap();
    let anchor = m.area_anchor(outer);
    assert_eq!(m.area_at(anchor.pos, 1e-9), Some(outer));
    assert!(anchor.clearance > 150f64.to_radians(), "{}", anchor.clearance.to_degrees());
    let whole = build(&[], vec![], vec![area(vec![], 1)]).area_anchor(AreaId(0));
    assert_eq!(whole.clearance, PI, "nothing bounds the whole sphere");
}

//a block of grid cells anchors in its middle cell, the clearance reaching to the block's edge; a block covering the sphere is unbounded
#[test]
fn a_region_anchors_deep_in_its_areas() {
    let m = lat_lon_grid(10.0);
    let cell = |lat: f64, lon: f64| m.area_at(Point(deg(lat, lon)), 1e-9).unwrap();
    let block: Vec<AreaId> = (0..3)
        .flat_map(|i| (0..3).map(move |j| (i, j)))
        .map(|(i, j)| cell(5.0 + 10.0 * i as f64, 5.0 + 10.0 * j as f64))
        .collect();
    let anchor = m.region_anchor(&block).unwrap();
    assert_eq!(m.area_at(anchor.pos, 1e-9), Some(cell(15.0, 15.0)));
    assert!(
        (anchor.clearance - 15f64.to_radians()).abs() < 1f64.to_radians(),
        "{}",
        anchor.clearance.to_degrees()
    );
    assert_eq!(
        m.region_anchor(&block[..1]).unwrap().pos,
        m.area_anchor(block[0]).pos,
        "one area anchors at its own pole"
    );
    let all: Vec<AreaId> = (0..m.area_count() as u32).map(AreaId).collect();
    assert_eq!(m.region_anchor(&all).unwrap().clearance, PI);
    assert!(m.region_anchor(&[]).is_none());
}

//the arc index finds the same nearest arc, nearest distance and arcs within a radius as a scan over every arc, for arcs far longer and far shorter than its sample spacing, and the nearest distance stops at the floor
#[test]
fn arc_index_matches_a_scan() {
    let mut arcs = vec![(deg(-60.0, 10.0), deg(70.0, 40.0)), (deg(0.0, -170.0), deg(5.0, 100.0))];
    for i in 0..200 {
        let (lat, lon) = (-80.0 + 0.8 * i as f64, -150.0 + 1.7 * i as f64);
        arcs.push((deg(lat, lon), deg(lat + 0.05, lon + 0.1)));
    }
    let index = spatial::ArcIndex::build(arcs.clone());
    let distances = |p: DVec3| -> Vec<f64> { arcs.iter().map(|&(u, v)| spherical_distance(p, nearest_point_on_arc(p, u, v))).collect() };
    for i in 0..500 {
        //a Fibonacci sphere: queries spread evenly over the whole sphere
        let z = 1.0 - (2 * i + 1) as f64 / 500.0;
        let lon = i as f64 * PI * (3.0 - 5f64.sqrt());
        let p = DVec3::new((1.0 - z * z).sqrt() * lon.cos(), z, (1.0 - z * z).sqrt() * lon.sin());
        let all = distances(p);
        let want = all.iter().copied().fold(f64::INFINITY, f64::min);
        assert!((index.nearest_distance(p, 0.0) - want).abs() < 1e-12, "query {i}");
        assert!(index.nearest_distance(p, want + 0.1) <= want + 0.1, "query {i} stops at the floor");
        let (arc, on_arc, d) = index.nearest(p, PI).expect("every arc is within π");
        assert!((d - want).abs() < 1e-12 && (all[arc as usize] - want).abs() < 1e-12, "query {i}");
        assert!((spherical_distance(p, on_arc) - d).abs() < 1e-12, "query {i}");
        assert!(index.nearest(p, want * 0.99).is_none(), "query {i}: nothing nearer than the nearest arc");
        let radius = want + 0.05;
        let mut found: Vec<u32> = index.within(p, radius).into_iter().map(|(arc, _, _)| arc).collect();
        found.sort_unstable();
        let expected: Vec<u32> = (0..arcs.len() as u32).filter(|&a| all[a as usize] <= radius).collect();
        assert_eq!(found, expected, "query {i}");
    }
    let empty = spatial::ArcIndex::build(vec![]);
    assert_eq!(empty.nearest_distance(DVec3::X, 0.0), f64::INFINITY);
    assert!(empty.nearest(DVec3::X, PI).is_none() && empty.within(DVec3::X, PI).is_empty());
}

//a star of three spokes and a separate ring: each spoke runs from the hub to its tip, given in any order, and the ring closes on its first point
#[test]
fn edge_chains_run_between_ends_and_junctions_and_close_rings() {
    let positions = [
        deg(0.0, 0.0),   //0: the hub
        deg(0.0, 5.0),   //1
        deg(0.0, 10.0),  //2: a tip
        deg(5.0, 0.0),   //3: a tip
        deg(-5.0, 0.0),  //4: a tip
        deg(30.0, 0.0),  //5..8: the ring
        deg(30.0, 10.0), //6
        deg(40.0, 5.0),  //7
    ];
    let edges = vec![
        edge(2, 1, 0),
        edge(0, 1, 1),
        edge(0, 3, 2),
        edge(4, 0, 3),
        edge(5, 6, 4),
        edge(6, 7, 5),
        edge(7, 5, 6),
    ];
    let m = build(&positions, edges, vec![area(Vec::new(), 0)]);
    let ids: Vec<EdgeId> = [1, 0, 2, 3, 4, 5, 6, 1].map(EdgeId).to_vec();
    let chains = m.edge_chains(&ids);
    assert_eq!(chains.len(), 4, "three spokes and the ring");
    let p = |i: usize| Point(positions[i]);
    assert!(
        chains.contains(&vec![p(0), p(1), p(2)]) || chains.contains(&vec![p(2), p(1), p(0)]),
        "the long spoke passes through 1"
    );
    for tip in [3, 4] {
        assert!(chains.iter().any(|c| c.len() == 2 && c.contains(&p(0)) && c.contains(&p(tip))));
    }
    let ring = chains.iter().find(|c| c.contains(&p(5))).unwrap();
    assert_eq!(
        (ring.len(), ring.first(), ring.last()),
        (4, ring.last(), ring.first()),
        "closed: {ring:?}"
    );
    assert!(m.edge_chains(&[]).is_empty());
}

//nested_squares' builder, with the island and the holed area as pieces of one id and the outer face as another
fn nested_squares_with_ids() -> MapBuilder {
    let (mut vertices, mut edges) = (Vec::new(), Vec::new());
    let big = push_square(&mut vertices, &mut edges, 20.0, 0.0, 100);
    let hole = push_square(&mut vertices, &mut edges, 10.0, 0.0, 200);
    let island = push_square(&mut vertices, &mut edges, 4.0, 0.0, 300);
    let with_id = |mut a: Area, id: Option<&str>| {
        a.id = id.map(str::to_owned);
        a
    };
    MapBuilder {
        vertices: verts(&vertices),
        edges,
        areas: vec![
            with_id(area(vec![outside(big)], 10), Some("sea")),
            with_id(area(vec![inside(big), outside(hole)], 11), Some("land")),
            area(vec![inside(hole), outside(island)], 12),
            with_id(area(vec![inside(island)], 13), Some("land")),
        ],
        ..MapBuilder::default()
    }
}

#[test]
fn ids_are_slugs() {
    for id in ["paris_basin", "FRA", "ile-de-france", "a", "0"] {
        assert!(is_valid_id(id), "{id}");
    }
    for id in ["", "Île-de-France", "two words", "a.b", "côte"] {
        assert!(!is_valid_id(id), "{id}");
    }
}

#[test]
fn areas_sharing_an_id_are_its_pieces() {
    let m = nested_squares_with_ids().build();
    let by_tag = |tag| m.area_by_tag(tag).unwrap();
    assert_eq!(m.areas_by_id("land"), [by_tag(11), by_tag(13)], "both pieces, ascending");
    assert_eq!(m.areas_by_id("sea"), [by_tag(10)]);
    assert!(m.areas_by_id("lake").is_empty(), "no area has it");
    assert_eq!(m.area_id(by_tag(13)), Some("land"));
    assert_eq!(m.area_id(by_tag(12)), None, "an area may have no id");
}

#[test]
fn validate_names_what_a_builder_breaks() {
    assert_eq!(nested_squares_with_ids().validate(), Ok(()));
    let broken = |f: &dyn Fn(&mut MapBuilder)| {
        let mut b = nested_squares_with_ids();
        f(&mut b);
        match b.validate() {
            Err(MapError::Invalid(msg)) => msg,
            other => panic!("expected Invalid, got {other:?}"),
        }
    };
    assert!(broken(&|b| b.areas[1].id = Some("Île".into())).contains("id"));
    assert!(broken(&|b| b.areas[3].cycles = b.areas[1].cycles.clone()).contains("same direction"));
    assert!(broken(&|b| b.areas[3].tag = 10).contains("share a tag"));
    for epsilon in [0.0, -1e-3, f64::NAN, 0.5] {
        assert!(broken(&|b| b.epsilon = epsilon).contains("minimum feature size"), "{epsilon}");
    }
    assert!(broken(&|b| b.areas[3].cycles[0].pop().map_or((), drop)).contains("closed chain"));
    assert!(broken(&|b| b.edges[0].v1 = VertexId(999)).contains("names a vertex"));
    assert!(broken(&|b| b.vertices[0].pos.0 *= 2.0).contains("unit vector"));
    assert!(broken(&|b| b.areas[2].cycles.clear()).contains("no enclosing cycle"));
}

//the start of a PNG file: enough for a .bruhl file, which doesn't decode its images
const PNG_HEAD: &[u8] = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR";

//the nested squares with a "terrain" layer grouping both land pieces and the sea (whose group has no color), a "realm" layer over it holding only the dry terrain, the sea's own color, a port and a lighthouse, and a Mercator background over part of the globe
fn nested_squares_data() -> MapData {
    let group = |id: &str, color, members: &[&str]| Group {
        id: id.to_owned(),
        color,
        members: members.iter().map(|a| a.to_string()).collect(),
    };
    let place = |id: &str, kind: &str, lat: f64, lon: f64| Place {
        id: id.to_owned(),
        kind: kind.to_owned(),
        lat,
        lon,
    };
    MapData {
        map: nested_squares_with_ids(),
        layers: vec![
            GroupLayer {
                id: "terrain".to_owned(),
                over: None,
                groups: vec![group("dry", Some(Color::rgb(0.5, 0.4, 0.2)), &["land"]), group("wet", None, &["sea"])],
            },
            GroupLayer {
                id: "realm".to_owned(),
                over: Some("terrain".to_owned()),
                groups: vec![group("kingdom", Some(Color::rgb(0.9, 0.1, 0.1)), &["dry"])],
            },
        ],
        area_colors: BTreeMap::from([("sea".to_owned(), Color::rgb(0.0, 0.0, 1.0))]),
        place_kinds: vec![
            PlaceKind {
                id: "city".to_owned(),
                color: Color::WHITE,
            },
            PlaceKind {
                id: "light".to_owned(),
                color: Color::rgb(1.0, 1.0, 0.0),
            },
        ],
        places: vec![place("port", "city", 0.03, 0.02), place("beacon", "light", -0.25, -1.5)],
        backgrounds: vec![Background {
            id: "relief".to_owned(),
            placement: ImagePlacement {
                projection: ImageProjection::Mercator,
                top_lat: 1.25,
                bottom_lat: -1.0,
                lon_offset: 0.5,
            },
            image: PNG_HEAD.to_vec().into(),
        }],
    }
}

#[test]
fn bruhl_files_round_trip_in_both_encodings() {
    let mut data = nested_squares_data();
    data.map.epsilon = 2.5e-4;
    let (binary, text) = (data.to_bruhl(Encoding::Binary), data.to_bruhl(Encoding::Text));
    assert!(binary.len() * 3 < text.len(), "binary {} bytes, text {}", binary.len(), text.len());
    for bytes in [&binary, &text] {
        let loaded = MapData::from_bruhl(bytes).unwrap();
        assert_eq!(loaded.to_bruhl(Encoding::Binary), binary, "a save of the load is the same file");
        assert_eq!(loaded.to_bruhl(Encoding::Text), text);
        assert_eq!(loaded.layers, data.layers);
        assert_eq!(loaded.area_colors, data.area_colors);
        assert_eq!((&loaded.place_kinds, &loaded.places), (&data.place_kinds, &data.places));
        assert_eq!(loaded.backgrounds, data.backgrounds);
        assert_eq!(loaded.map.areas[2].id, None);
        let file = MapFile::from_bruhl(bytes).unwrap();
        assert_eq!(file.map.areas_by_id("land").len(), 2);
        assert_eq!(file.map.vertices()[5].pos, data.map.vertices[5].pos, "positions are exact");
        assert_eq!(
            (loaded.map.epsilon, file.map.epsilon()),
            (2.5e-4, 2.5e-4),
            "the map's own minimum feature size"
        );
    }
    let text = String::from_utf8(text).unwrap();
    assert!(text.starts_with("//bruhl 5\n"), "{}", &text[..40]);
    assert!(
        text.contains("        image: \"iVBORw0KGgoAAAANSUhEUg==\",\n"),
        "an image in base64 on one line: {text}"
    );
    assert!(text.contains("    layers: {\n        \"terrain\": [\n"), "{text}");
    assert!(
        text.contains("    map: (\n        epsilon: 0.00025,\n"),
        "the minimum feature size first: {text}"
    );
    assert!(
        text.lines()
            .any(|l| l.trim() == r#"(id: "dry", color: (0.5, 0.4, 0.2, 1.0), members: ["land"]),"#),
        "one group per line: {text}"
    );
    assert!(
        text.lines().any(|l| l.trim() == r#"(id: "wet", color: None, members: ["sea"]),"#),
        "a group without a color: {text}"
    );
    assert!(text.contains("    over: {\n        \"realm\": \"terrain\",\n    },\n"), "{text}");
    assert!(
        text.lines().any(|l| l.trim() == r#"(id: "port", lat: 0.03, lon: 0.02),"#),
        "one place per line: {text}"
    );
}

#[test]
fn bruhl_headers_name_encoding_and_version() {
    assert_eq!(bruhl_header(b"BRUHLMAP\x01\x00\x00\x00rest"), Some((Encoding::Binary, 1, 12)));
    assert_eq!(bruhl_header(b"//bruhl 12\n("), Some((Encoding::Text, 12, 11)));
    for bad in [&b"//bruhl \n("[..], b"//bruhl 1", b"BRUHLMAP\x01", b"(map: ())", b""] {
        assert_eq!(bruhl_header(bad), None, "{bad:?}");
    }
}

#[test]
fn bruhl_files_reject_what_they_cannot_load() {
    let text = String::from_utf8(nested_squares_data().to_bruhl(Encoding::Text)).unwrap();
    let load = |s: &str| MapData::from_bruhl(s.as_bytes()).err();
    assert_eq!(load(&text.replacen("//bruhl 5", "//bruhl 99", 1)), Some(MapError::Version(99)));
    assert_eq!(
        load(&text.replacen("//bruhl 5", "//bruhl 3", 1)),
        Some(MapError::Version(3)),
        "the version before groups without a color"
    );
    assert!(matches!(load("not a map at all"), Some(MapError::Parse(_))));
    assert!(matches!(load("//bruhl 5\n(not: ron"), Some(MapError::Parse(_))));
    let mut binary = nested_squares_data().to_bruhl(Encoding::Binary);
    binary.truncate(binary.len() / 2);
    assert!(matches!(MapData::from_bruhl(&binary), Err(MapError::Parse(_))), "a cut-off binary file");
    for (from, to, why) in [
        ("\"land\"", "\"two words\"", "an area id that isn't one"),
        ("members: [\"land\"]", "members: [\"lake\"]", "a group naming an id no area has"),
        ("members: [\"sea\"]", "members: [\"land\"]", "an id in two groups of a layer"),
        ("members: [\"dry\"]", "members: [\"land\"]", "a nested layer's group holding an area id"),
        ("\"realm\": \"terrain\"", "\"realm\": \"realm\"", "a layer over itself"),
        ("\"realm\": \"terrain\"", "\"realm\": \"climate\"", "a layer over one that isn't there"),
        (
            "\"realm\": \"terrain\"",
            "\"empire\": \"terrain\"",
            "over naming a layer that isn't there",
        ),
        ("\"light\": (1.0", "\"city\": (1.0", "two place kinds sharing an id"),
        ("id: \"beacon\"", "id: \"port\"", "two places sharing an id"),
        ("\"light\": [", "\"tower\": [", "places of a kind the file hasn't"),
        ("lat: -0.25", "lat: -2.0", "a place past a pole"),
        ("id: \"wet\"", "id: \"dry\"", "two groups of a layer sharing an id"),
        ("\"terrain\": [", "\"two words\": [", "a layer id that isn't one"),
        ("(0.0, 0.0, 1.0, 1.0)", "(0.0, 0.0, 2.0, 1.0)", "a color past 1"),
        ("id: \"relief\"", "id: \"two words\"", "a background id that isn't one"),
        ("top_lat: 1.25", "top_lat: -1.25", "a background whose top is below its bottom"),
        ("top_lat: 1.25", "top_lat: 1.5707963267948966", "a Mercator background reaching a pole"),
        ("bottom_lat: -1.0", "bottom_lat: -2.0", "a background past a pole"),
        ("\"iVBORw0KGgoAAAANSUhEUg==\"", "\"R0lGODlh\"", "a background image that's a GIF"),
    ] {
        let broken = text.replacen(from, to, 1);
        assert_ne!(broken, text, "{why}: the edit applies");
        assert!(matches!(load(&broken), Some(MapError::Invalid(_))), "{why}: {:?}", load(&broken));
    }
}

#[test]
fn area_style_takes_id_colors_over_group_colors() {
    let file = nested_squares_data().build();
    let (colors, groups) = file.area_style(Some("terrain"));
    assert_eq!(
        colors,
        [
            Color::rgb(0.0, 0.0, 1.0),
            Color::rgb(0.5, 0.4, 0.2),
            Color::TRANSPARENT,
            Color::rgb(0.5, 0.4, 0.2)
        ],
        "sea, land, no id, land"
    );
    assert_eq!(groups, [2, 1, 0, 1], "group i is i + 1, no group is 0");
    assert_eq!(
        [
            file.group_number("terrain", "dry"),
            file.group_number("terrain", "wet"),
            file.group_number("realm", "kingdom")
        ],
        [Some(1), Some(2), Some(1)],
        "group_number names the groups area_style numbers"
    );
    assert_eq!((file.group_number("terrain", "kingdom"), file.group_number("nope", "dry")), (None, None));
    let (colors, groups) = file.area_style(None);
    assert_eq!(colors[0], Color::rgb(0.0, 0.0, 1.0), "an id's color needs no layer");
    assert_eq!((colors[1], groups), (Color::TRANSPARENT, vec![0; 4]));
    let mut data = nested_squares_data();
    data.area_colors.clear();
    let (colors, groups) = data.build().area_style(Some("terrain"));
    assert_eq!(
        (colors[0], groups[0]),
        (Color::TRANSPARENT, 2),
        "the sea's group has no color: grouped, and unfilled"
    );
}

//a nested layer groups areas through the layer it is over: the land is in the kingdom by its terrain, and the sea, whose terrain no realm holds, in none
#[test]
fn nested_layers_group_areas_through_the_layer_they_are_over() {
    let file = nested_squares_data().build();
    let (colors, groups) = file.area_style(Some("realm"));
    assert_eq!(
        colors,
        [
            Color::rgb(0.0, 0.0, 1.0),
            Color::rgb(0.9, 0.1, 0.1),
            Color::TRANSPARENT,
            Color::rgb(0.9, 0.1, 0.1)
        ],
        "sea (its own color), land, no id, land"
    );
    assert_eq!(groups, [0, 1, 0, 1]);
    assert_eq!(file.area_group("realm", "land").map(|g| g.id.as_str()), Some("kingdom"));
    assert_eq!(file.area_group("realm", "sea"), None);
    assert_eq!(file.area_group("terrain", "sea").map(|g| g.id.as_str()), Some("wet"));
    assert_eq!(area_groups(&file.layers, 1), HashMap::from([("land", 0)]));
    let port = file.place("port").unwrap();
    assert_eq!(
        (port.kind.as_str(), file.place_kind("city").map(|k| k.color)),
        ("city", Some(Color::WHITE))
    );
    assert_eq!(
        file.map.area_at(port.pos(), OFFSET).and_then(|a| file.map.area_id(a)),
        Some("land"),
        "a game finds a place's area"
    );
}

//bruhl's include_map! test embeds this fixture. BRUHL_WRITE_ASSETS=1 rewrites it
#[test]
fn the_nested_squares_fixture_is_current() {
    let want = nested_squares_data().to_bruhl(Encoding::Text);
    if std::env::var_os("BRUHL_WRITE_ASSETS").is_some() {
        std::fs::write(concat!(env!("CARGO_MANIFEST_DIR"), "/src/map/nested_squares.bruhl"), &want).unwrap();
    }
    assert_eq!(
        include_bytes!("nested_squares.bruhl").as_slice(),
        want.as_slice(),
        "the fixture is nested_squares_data's text: rewrite it when the format changes"
    );
}

//bytes as a baked map needs them: aligned, and alive for the program (leaked: a test's few)
fn leak_aligned(bytes: &[u8]) -> &'static [u8] {
    let words: &'static mut [u64] = vec![0u64; bytes.len().div_ceil(8)].leak();
    let all: &'static mut [u8] = bytemuck::cast_slice_mut(words);
    all[..bytes.len()].copy_from_slice(bytes);
    &all[..bytes.len()]
}

//every query answers the same on both maps
fn assert_same_map(built: &Map, baked: &Map) {
    assert_eq!(baked.epsilon(), built.epsilon());
    let n = built.area_count();
    assert_eq!(baked.area_count(), n);
    assert_eq!(baked.vertices().len(), built.vertices().len());
    assert!(
        baked
            .vertices()
            .iter()
            .zip(built.vertices())
            .all(|(a, b)| a.pos == b.pos && a.tag == b.tag)
    );
    assert!(
        baked
            .edges()
            .iter()
            .zip(built.edges())
            .all(|(a, b)| (a.v0, a.v1, a.tag) == (b.v0, b.v1, b.tag))
    );
    for t in built.vertices().iter().map(|v| v.tag).chain([u64::MAX]) {
        assert_eq!(baked.vertex_by_tag(t), built.vertex_by_tag(t));
    }
    for t in built.edges().iter().map(|e| e.tag).chain([u64::MAX]) {
        assert_eq!(baked.edge_by_tag(t), built.edge_by_tag(t));
    }
    for e in (0..built.edges().len() as u32).map(EdgeId) {
        assert_eq!(baked.edge_sides(e), built.edge_sides(e));
    }
    for a in (0..n as u32).map(AreaId) {
        assert_eq!(baked.area_tag(a), built.area_tag(a));
        assert_eq!(baked.area_by_tag(built.area_tag(a)), Some(a));
        assert_eq!(baked.area_id(a), built.area_id(a));
        if let Some(id) = built.area_id(a) {
            assert_eq!(baked.areas_by_id(id), built.areas_by_id(id));
        }
        assert!(baked.area_cycles(a).map(Vec::from_iter).eq(built.area_cycles(a).map(Vec::from_iter)));
        assert!(baked.area_rings(a).eq(built.area_rings(a)));
        assert_eq!(baked.area_bounds(a), built.area_bounds(a));
        assert_eq!(baked.neighbors(a), built.neighbors(a));
        for &b in built.neighbors(a) {
            assert_eq!(baked.border_edges(a, b), built.border_edges(a, b));
            assert_eq!(baked.border_length(a, b), built.border_length(a, b));
        }
        assert_eq!(baked.area_anchor(a), built.area_anchor(a));
    }
    for p in scattered_points(500) {
        assert_eq!(baked.area_at(Point(p), 1e-9), built.area_at(Point(p), 1e-9));
        assert_eq!(baked.nearest_edge(Point(p), 0.2), built.nearest_edge(Point(p), 0.2));
    }
    assert_ne!(baked.id(), built.id(), "a baked map is a map of its own");
}

//a baked map borrows its tables from the blob and answers as the map it was baked from: holes and islands, spurs and dropped filament cycles, ids shared by pieces, sparse and dense tags, an empty map, and the file's layers, colors and backgrounds
#[test]
fn a_baked_map_answers_as_the_built_one() {
    let spur = {
        let (a, b, c, tip) = (
            lat_lon_to_unit(0.1, -0.1),
            lat_lon_to_unit(0.1, 0.1),
            lat_lon_to_unit(-0.1, 0.0),
            lat_lon_to_unit(0.0, 0.5),
        );
        let edges = vec![edge(0, 1, 300), edge(1, 2, 301), edge(2, 0, 302), edge(0, 3, 303)];
        let pa = area(
            vec![
                cycle(&[(3, false), (3, true), (0, false), (1, false), (2, false)]),
                cycle(&[(3, false), (3, true)]),
            ],
            1,
        );
        let outside = area(vec![cycle(&[(2, true), (1, true), (0, true)])], 2);
        MapBuilder {
            vertices: verts(&[a, b, c, tip]),
            edges,
            areas: vec![pa, outside],
            ..MapBuilder::default()
        }
    };
    let grid = {
        let (vertices, edges, areas) = lat_lon_grid_parts(30.0);
        MapBuilder {
            epsilon: 1e-4, //not the default, so the blob is seen to keep it
            vertices: verts(&vertices),
            edges,
            areas,
        }
    };
    let files = [
        nested_squares_data(),
        MapData {
            map: spur,
            ..MapData::default()
        },
        MapData {
            map: grid,
            ..MapData::default()
        },
        MapData::default(),
    ];
    for data in files {
        let built = data.build();
        let blob = leak_aligned(&built.to_blob());
        let baked = MapFile::from_blob(blob).unwrap();
        assert_same_map(&built.map, &baked.map);
        assert_eq!((&baked.layers, &baked.area_colors), (&built.layers, &built.area_colors));
        assert_eq!(baked.backgrounds, built.backgrounds);
        for background in &baked.backgrounds {
            assert!(
                matches!(background.image, ImageBytes::Baked(image) if blob.as_ptr_range().contains(&image.as_ptr())),
                "an image is borrowed from the blob"
            );
        }
        if !built.map.vertices().is_empty() {
            let at = baked.map.vertices().as_ptr() as *const u8;
            assert!(blob.as_ptr_range().contains(&at), "borrowed from the blob, not copied");
        }
    }
}

//a blob that isn't one, is of another format version, is cut short, or isn't aligned is refused with an error, not a panic
#[test]
fn damaged_baked_maps_are_refused() {
    let blob = nested_squares_data().build().to_blob();
    let load = |bytes: &[u8]| MapFile::from_blob(leak_aligned(bytes)).err().map(|e| e.to_string());
    assert!(load(&blob).is_none());
    assert!(load(b"BRUHLMAP\x01\x00\x00\x00").unwrap().contains("no baked map header"));
    let mut other = blob.clone();
    other[8] = 99;
    assert!(load(&other).unwrap().contains("format version 99"));
    for cut in [12, 40, blob.len() / 2, blob.len() - 1] {
        assert!(load(&blob[..cut]).is_some(), "cut at {cut}");
    }
    let mut table = blob.clone();
    table[16 + 8] = 3; //the first section's element size
    assert!(load(&table).unwrap().contains("element"), "{:?}", load(&table));
    let shifted = leak_aligned(&[&[0u8][..], &blob].concat());
    assert!(MapFile::from_blob(&shifted[1..]).unwrap_err().to_string().contains("aligned"));
}
