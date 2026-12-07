//TopoJSON export: one GeometryCollection object, one geometry per label (Polygon or MultiPolygon), sharing a single global arc array
//arcs are built from the DCEL so a border between two faces is stored once and referenced (forward, or reversed via the one's-complement) by both sides. consecutive border edges separating the same face-pair are merged into one arc, cutting only at junctions (border-degree != 2). a border ring with no junction becomes a single closed arc
//TODO antimeridian/pole cutting

use super::export::{CommonExportOptions, face_border_he_rings, faces_by_label, project_deg, round_coord, shoelace};
use anyhow::Context;
use bruhl::__private::geo::arc_densify;
use bruhl_edit::topo::graph::{FaceId, Graph, HalfEdgeId, VertexId};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};

const OBJECT_NAME: &str = "faces"; //the single object name carrying every label's geometry

#[derive(Default)]
pub struct TopoJsonExportOptions {
    pub common: CommonExportOptions,
    pub quantize: Option<u32>, //None: plain float arcs; Some(q): integer-delta encoding with q steps per axis and a top-level transform
    pub spherical_winding: bool, //true: every ring keeps the graph's orientation, interior on the left on the sphere, so each border is referenced once each way and an importer can rebuild the areas exactly; false: rings are rewound by their area on the flat lon/lat map, which can't tell a face containing a pole, crossing the antimeridian or wrapping most of the sphere from its complement
}

//TopoJSON quantization transform: a quantized integer position q decodes to (q*scale + translate) in (lon, lat)
#[derive(Serialize)]
struct Transform {
    scale: [f64; 2],
    translate: [f64; 2],
}

#[derive(Serialize)]
pub struct Topology {
    #[serde(rename = "type")]
    kind: &'static str,
    objects: BTreeMap<String, ObjectCollection>,
    arcs: Vec<Vec<[f64; 2]>>, //each arc a list of [lon, lat] positions
}

#[derive(Serialize)]
struct ObjectCollection {
    #[serde(rename = "type")]
    kind: &'static str,
    geometries: Vec<Geometry>,
}

//a TopoJSON geometry. "arcs" carry arc indices (rings of indices), not coordinates
#[derive(Serialize)]
#[serde(tag = "type")]
enum Geometry {
    Polygon {
        arcs: Vec<Vec<i32>>,
        #[serde(skip_serializing_if = "serde_json::Map::is_empty")]
        properties: serde_json::Map<String, serde_json::Value>,
    },
    MultiPolygon {
        arcs: Vec<Vec<Vec<i32>>>,
        #[serde(skip_serializing_if = "serde_json::Map::is_empty")]
        properties: serde_json::Map<String, serde_json::Value>,
    },
}

pub fn export_topojson(graph: &Graph, opts: &TopoJsonExportOptions) -> anyhow::Result<String> {
    topology_json(&build_topology(graph, opts), opts).context("serializing TopoJSON")
}

//serialize a built topology, applying quantization when requested. quantization re-encodes only the shared arcs (integer deltas + a top-level transform); arc indices, geometries and winding are untouched, so it overwrites those two keys on the finished float topology
fn topology_json(topo: &Topology, opts: &TopoJsonExportOptions) -> serde_json::Result<String> {
    match opts.quantize {
        Some(q) => {
            let (transform, arcs) = quantize_arcs(&topo.arcs, q);
            let mut value = serde_json::to_value(topo)?;
            let obj = value.as_object_mut().expect("Topology serializes to a JSON object");
            obj.insert("transform".to_string(), serde_json::to_value(transform)?);
            obj.insert("arcs".to_string(), serde_json::to_value(arcs)?);
            if opts.common.pretty {
                serde_json::to_string_pretty(&value)
            } else {
                serde_json::to_string(&value)
            }
        }
        None if opts.common.pretty => serde_json::to_string_pretty(topo),
        None => serde_json::to_string(topo),
    }
}

//quantize the shared float arcs to a grid of q steps per axis: derive a transform from their bounding box, snap each position to integers, drop points that collapse onto their predecessor, then delta-encode within each arc (first position absolute, the rest differences)
//a flat or empty axis gets unit scale so every value maps to 0
fn quantize_arcs(arcs: &[Vec<[f64; 2]>], q: u32) -> (Transform, Vec<Vec<[i64; 2]>>) {
    let steps = (q.max(2) - 1) as f64;
    let mut min = [f64::INFINITY; 2];
    let mut max = [f64::NEG_INFINITY; 2];
    for arc in arcs {
        for p in arc {
            for k in 0..2 {
                min[k] = min[k].min(p[k]);
                max[k] = max[k].max(p[k]);
            }
        }
    }
    let scale = [
        if max[0] > min[0] { (max[0] - min[0]) / steps } else { 1.0 },
        if max[1] > min[1] { (max[1] - min[1]) / steps } else { 1.0 },
    ];
    let translate = [
        if min[0].is_finite() { min[0] } else { 0.0 },
        if min[1].is_finite() { min[1] } else { 0.0 },
    ];
    let quantize = |p: &[f64; 2]| {
        [
            ((p[0] - translate[0]) / scale[0]).round() as i64,
            ((p[1] - translate[1]) / scale[1]).round() as i64,
        ]
    };
    let out = arcs
        .iter()
        .map(|arc| {
            //snap, then drop consecutive duplicates so zero-length deltas do not bloat the arc
            let mut snapped: Vec<[i64; 2]> = Vec::with_capacity(arc.len());
            for p in arc {
                let qp = quantize(p);
                if snapped.last() != Some(&qp) {
                    snapped.push(qp);
                }
            }
            let mut prev = [0i64; 2];
            for qp in snapped.iter_mut() {
                let cur = *qp;
                *qp = [cur[0] - prev[0], cur[1] - prev[1]];
                prev = cur;
            }
            snapped
        })
        .collect();
    (Transform { scale, translate }, out)
}

//build the Topology: one geometry per label, sorted by name for determinism, then each unlabeled face as a null-label geometry when included. arcs accumulate as geometries reference them
pub fn build_topology(graph: &Graph, opts: &TopoJsonExportOptions) -> Topology {
    let mut builder = ArcBuilder {
        graph,
        densify: opts.common.densify_max_dev_rad,
        spherical_winding: opts.spherical_winding,
        junctions: border_junctions(graph),
        arcs: Vec::new(),
        arc_keys: HashMap::new(),
    };
    let (labeled, unlabeled) = faces_by_label(graph, opts.common.merge_same_labels);
    let mut geometries: Vec<Geometry> = Vec::new();
    for (name, faces) in labeled {
        if let Some(g) = builder.label_geometry(&faces, Some(&name), &opts.common) {
            geometries.push(g);
        }
    }
    if opts.common.include_unlabeled {
        for f in unlabeled {
            if let Some(g) = builder.label_geometry(&[f], None, &opts.common) {
                geometries.push(g);
            }
        }
    }
    //round the shared arcs
    let arcs = builder
        .arcs
        .into_iter()
        .map(|arc| {
            arc.into_iter()
                .map(|[lon, lat]| {
                    [
                        round_coord(lon, opts.common.coordinate_precision),
                        round_coord(lat, opts.common.coordinate_precision),
                    ]
                })
                .collect()
        })
        .collect();
    let mut objects = BTreeMap::new();
    objects.insert(
        OBJECT_NAME.to_string(),
        ObjectCollection {
            kind: "GeometryCollection",
            geometries,
        },
    );
    Topology {
        kind: "Topology",
        objects,
        arcs,
    }
}

//builds and deduplicates the shared arc array as faces reference it. arc_keys maps an arc's canonical vertex-id sequence to its index. since the graph forbids multi-edges, that sequence uniquely identifies the arc and the orientation each face references it in
struct ArcBuilder<'g> {
    graph: &'g Graph,
    densify: Option<f64>,
    spherical_winding: bool,
    junctions: HashSet<VertexId>,
    arcs: Vec<Vec<[f64; 2]>>,
    arc_keys: HashMap<Vec<VertexId>, usize>,
}

impl ArcBuilder<'_> {
    //build one geometry from faces sharing a label (Some(name)) or a single unlabeled face (None). returns None when no face yields geometry
    fn label_geometry(&mut self, faces: &[FaceId], name: Option<&str>, common: &CommonExportOptions) -> Option<Geometry> {
        let polygons: Vec<Vec<Vec<i32>>> = faces.iter().filter_map(|&f| self.face_polygon(f)).collect();
        if polygons.is_empty() {
            return None;
        }
        let mut properties = serde_json::Map::new();
        if common.emit_labels {
            let label_value = name.map_or(serde_json::Value::Null, |n| serde_json::Value::String(n.to_string()));
            properties.insert(common.label_property.clone(), label_value);
        }
        Some(if polygons.len() == 1 {
            Geometry::Polygon {
                arcs: polygons.into_iter().next().unwrap(),
                properties,
            }
        } else {
            Geometry::MultiPolygon { arcs: polygons, properties }
        })
    }

    //return one face's polygon: its border rings as arc-index rings, exterior first (largest |area|, forced CCW) then holes (forced CW). None for a face with no border rings
    fn face_polygon(&mut self, f: FaceId) -> Option<Vec<Vec<i32>>> {
        let he_rings = face_border_he_rings(self.graph, f);
        if he_rings.is_empty() {
            return None;
        }
        let mut rings: Vec<Vec<i32>> = Vec::new();
        for he_ring in &he_rings {
            rings.push(self.ring_arcs(he_ring));
        }
        Some(self.finalize_polygon(rings))
    }

    //decompose one border ring (ordered half-edges) into a sequence of arc references, splitting at junctions. a junction-free ring returns one closed arc
    fn ring_arcs(&mut self, he_ring: &[HalfEdgeId]) -> Vec<i32> {
        let g = self.graph;
        let vids: Vec<VertexId> = he_ring.iter().map(|&h| g.half_edges[h].origin).collect();
        let n = vids.len();
        let first_junction = (0..n).find(|&i| self.junctions.contains(&vids[i]));
        let Some(start) = first_junction else {
            return vec![self.closed_arc(&vids)];
        };
        //walk the n edges from the starting junction, cutting a new segment at each junction reached
        let mut refs: Vec<i32> = Vec::new();
        let mut seg: Vec<VertexId> = vec![vids[start]];
        let mut i = start;
        for _ in 0..n {
            let next = (i + 1) % n;
            seg.push(vids[next]);
            if self.junctions.contains(&vids[next]) {
                refs.push(self.open_arc(&seg));
                seg = vec![vids[next]];
            }
            i = next;
        }
        refs
    }

    //intern an open (junction-to-junction) arc by its vertex sequence; returns the forward index or its one's-complement when this traversal runs opposite the stored canonical orientation
    fn open_arc(&mut self, vids: &[VertexId]) -> i32 {
        let fwd = vids.to_vec();
        let mut rev = fwd.clone();
        rev.reverse();
        let forward = fwd <= rev;
        let canon = if forward { fwd } else { rev };
        let idx = self.intern(&canon, &canon);
        if forward { idx as i32 } else { !(idx as i32) }
    }

    //intern a closed (junction-free) ring arc and return index. canonicalized by rotating to its minimum vertex and choosing the lexicographically smaller direction, so both adjacent faces resolve the same arc with opposite orientation
    fn closed_arc(&mut self, ring_vids: &[VertexId]) -> i32 {
        let k = ring_vids.len();
        let m = (0..k).min_by_key(|&i| ring_vids[i]).unwrap();
        let fwd: Vec<VertexId> = (0..k).map(|j| ring_vids[(m + j) % k]).collect();
        let rev: Vec<VertexId> = (0..k).map(|j| ring_vids[(m + k - j) % k]).collect();
        let forward = fwd <= rev;
        let canon = if forward { fwd } else { rev };
        let mut closed = canon.clone(); //store the arc closed: first position repeated last
        closed.push(canon[0]);
        let idx = self.intern(&canon, &closed);
        if forward { idx as i32 } else { !(idx as i32) }
    }

    //look up an arc by its canonical key, or build its positions (over position_vids) and store it
    fn intern(&mut self, key: &[VertexId], position_vids: &[VertexId]) -> usize {
        if let Some(&i) = self.arc_keys.get(key) {
            return i;
        }
        let positions = self.arc_positions(position_vids);
        let i = self.arcs.len();
        self.arcs.push(positions);
        self.arc_keys.insert(key.to_vec(), i);
        i
    }

    //project a vertex sequence to (lon, lat), densifying each leg as a great-circle arc when enabled
    fn arc_positions(&self, vids: &[VertexId]) -> Vec<[f64; 2]> {
        let g = self.graph;
        match self.densify {
            Some(max_dev) => {
                let mut pts: Vec<glam::DVec3> = Vec::new();
                for w in vids.windows(2) {
                    let leg = arc_densify(g.vertex_position(w[0]), g.vertex_position(w[1]), max_dev);
                    if pts.is_empty() {
                        pts.extend_from_slice(&leg);
                    } else {
                        pts.extend_from_slice(&leg[1..]);
                    }
                }
                pts.iter().map(|&p| project_deg(p)).collect()
            }
            None => vids.iter().map(|&v| project_deg(g.vertex_position(v))).collect(),
        }
    }

    //order a face's rings as a polygon: the largest-|area| ring is the exterior (forced CCW), the rest are holes (forced CW). with spherical_winding the rings keep their interior-on-the-left orientation and only the order applies: a face small enough for the flat map to read gets the same winding either way
    fn finalize_polygon(&self, rings: Vec<Vec<i32>>) -> Vec<Vec<i32>> {
        let areas: Vec<f64> = rings.iter().map(|r| shoelace(&ring_positions(r, &self.arcs))).collect();
        let ext = (0..rings.len()).max_by(|&a, &b| areas[a].abs().total_cmp(&areas[b].abs())).unwrap();
        let mut out: Vec<Vec<i32>> = Vec::with_capacity(rings.len());
        for (i, mut ring) in rings.into_iter().enumerate() {
            let want_ccw = i == ext;
            let is_ccw = areas[i] > 0.0;
            if !self.spherical_winding && want_ccw != is_ccw {
                reverse_ring(&mut ring);
            }
            if i == ext {
                out.insert(0, ring);
            } else {
                out.push(ring);
            }
        }
        out
    }
}

//reverse a ring of arc references: flip the order and complement each index
fn reverse_ring(ring: &mut [i32]) {
    ring.reverse();
    for a in ring.iter_mut() {
        *a = !*a;
    }
}

//materialize a ring's (lon, lat) positions by following its arcs, reversing for complemented indices and dropping the shared joint between consecutive arcs. the closing duplicate is trimmed so shoelace sees an open ring
fn ring_positions(ring: &[i32], arcs: &[Vec<[f64; 2]>]) -> Vec<[f64; 2]> {
    let mut pts: Vec<[f64; 2]> = Vec::new();
    for &a in ring {
        let (idx, reversed) = if a < 0 { ((!a) as usize, true) } else { (a as usize, false) };
        let arc = &arcs[idx];
        let mut push = |p: [f64; 2]| {
            if pts.last() != Some(&p) {
                pts.push(p);
            }
        };
        if reversed {
            for &p in arc.iter().rev() {
                push(p);
            }
        } else {
            for &p in arc.iter() {
                push(p);
            }
        }
    }
    if pts.len() > 1 && pts.first() == pts.last() {
        pts.pop();
    }
    pts
}

//vertices where the border subgraph is not 2-regular: arc endpoints. a degree-2 border vertex always separates the same face-pair on both incident edges, so it is interior to an arc and never a junction
fn border_junctions(graph: &Graph) -> HashSet<VertexId> {
    let mut degree: HashMap<VertexId, u32> = HashMap::new();
    for (_eid, edge) in graph.edges.iter() {
        let [h0, h1] = edge.half_edges;
        if graph.half_edges[h0].face != graph.half_edges[h1].face {
            *degree.entry(graph.half_edges[h0].origin).or_default() += 1;
            *degree.entry(graph.half_edges[h1].origin).or_default() += 1;
        }
    }
    degree.into_iter().filter(|&(_, d)| d != 2).map(|(v, _)| v).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use bruhl::__private::geo::lat_lon_to_unit;
    use bruhl_edit::topo::graph::LabelId;
    use glam::DVec3;
    use std::f64::consts::PI;

    //helpers
    fn add_triangle(g: &mut Graph, clat: f64, clon: f64, size: f64) {
        let a = g.add_vertex(lat_lon_to_unit(clat + size, clon));
        let b = g.add_vertex(lat_lon_to_unit(clat - 0.5 * size, clon - 0.9 * size));
        let c = g.add_vertex(lat_lon_to_unit(clat - 0.5 * size, clon + 0.9 * size));
        g.add_edge(a, b).unwrap();
        g.add_edge(b, c).unwrap();
        g.add_edge(c, a).unwrap();
    }
    fn label_face_at(g: &mut Graph, p: DVec3, name: &str) -> LabelId {
        let f = g.face_at(p);
        let l = g.add_label(name);
        g.set_face_label(f, Some(l)).unwrap();
        l
    }
    fn labeled_only() -> TopoJsonExportOptions {
        TopoJsonExportOptions {
            common: CommonExportOptions {
                include_unlabeled: false,
                ..Default::default()
            },
            ..Default::default()
        }
    }
    fn geometries(topo: &Topology) -> &[Geometry] {
        &topo.objects[OBJECT_NAME].geometries
    }
    fn property<'a>(g: &'a Geometry, key: &str) -> &'a serde_json::Value {
        let props = match g {
            Geometry::Polygon { properties, .. } | Geometry::MultiPolygon { properties, .. } => properties,
        };
        &props[key]
    }
    fn polygon_rings(g: &Geometry) -> &Vec<Vec<i32>> {
        match g {
            Geometry::Polygon { arcs, .. } => arcs,
            Geometry::MultiPolygon { .. } => panic!("expected Polygon"),
        }
    }
    fn multipolygon(g: &Geometry) -> &Vec<Vec<Vec<i32>>> {
        match g {
            Geometry::MultiPolygon { arcs, .. } => arcs,
            Geometry::Polygon { .. } => panic!("expected MultiPolygon"),
        }
    }
    //signed area (positive => CCW) of a materialized ring
    fn ring_area(ring: &[i32], topo: &Topology) -> f64 {
        shoelace(&ring_positions(ring, &topo.arcs))
    }
    //every arc index a ring references must be in range
    fn assert_refs_valid(ring: &[i32], topo: &Topology) {
        for &a in ring {
            let idx = if a < 0 { (!a) as usize } else { a as usize };
            assert!(idx < topo.arcs.len(), "arc index out of range");
        }
    }
    fn quantized(steps: u32) -> TopoJsonExportOptions {
        TopoJsonExportOptions {
            common: CommonExportOptions {
                include_unlabeled: false,
                ..Default::default()
            },
            quantize: Some(steps),
            ..Default::default()
        }
    }

    #[test]
    fn empty_graph_and_unlabeled_excluded() {
        let g = Graph::new();
        assert!(geometries(&build_topology(&g, &labeled_only())).is_empty());
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        assert!(geometries(&build_topology(&g, &labeled_only())).is_empty(), "no labels => nothing");
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.0), "A");
        assert_eq!(geometries(&build_topology(&g, &labeled_only())).len(), 1);
    }

    #[test]
    fn single_triangle_is_a_ccw_polygon_with_label() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.0), "A");
        let topo = build_topology(&g, &labeled_only());
        let geom = &geometries(&topo)[0];
        assert_eq!(property(geom, "label"), "A");
        let rings = polygon_rings(geom);
        assert_eq!(rings.len(), 1);
        assert_refs_valid(&rings[0], &topo);
        assert!(ring_area(&rings[0], &topo) > 0.0, "exterior must be CCW");
        //three border edges, all between the triangle and the outer face, none shared with a third face => merged into one arc
        assert_eq!(topo.arcs.len(), 1, "the whole triangle is one closed arc");
    }

    #[test]
    fn adjacent_same_label_share_one_arc_with_opposite_orientation() {
        //a square split by a diagonal, both halves labeled A: a MultiPolygon whose two triangles reference the shared diagonal as the same arc, one forward, one complemented
        let mut g = Graph::new();
        let nw = g.add_vertex(lat_lon_to_unit(0.2, -0.2));
        let ne = g.add_vertex(lat_lon_to_unit(0.2, 0.2));
        let se = g.add_vertex(lat_lon_to_unit(-0.2, 0.2));
        let sw = g.add_vertex(lat_lon_to_unit(-0.2, -0.2));
        g.add_edge(nw, ne).unwrap();
        g.add_edge(ne, se).unwrap();
        g.add_edge(se, sw).unwrap();
        g.add_edge(sw, nw).unwrap();
        g.add_edge(nw, se).unwrap();
        let l = g.add_label("A");
        g.set_face_label(g.face_at(lat_lon_to_unit(0.1, 0.1)), Some(l)).unwrap();
        g.set_face_label(g.face_at(lat_lon_to_unit(-0.1, -0.1)), Some(l)).unwrap();
        let topo = build_topology(&g, &labeled_only());
        assert_eq!(geometries(&topo).len(), 1);
        let polys = multipolygon(&geometries(&topo)[0]);
        assert_eq!(polys.len(), 2, "the two halves stay separate polygons");
        //collect every arc index (normalized) each half references; the diagonal is the one they share
        let used: Vec<HashSet<usize>> = polys
            .iter()
            .map(|poly| poly[0].iter().map(|&a| if a < 0 { (!a) as usize } else { a as usize }).collect())
            .collect();
        let shared: Vec<&usize> = used[0].intersection(&used[1]).collect();
        assert_eq!(shared.len(), 1, "exactly the diagonal arc is shared");
        let diag = *shared[0] as i32;
        //one half references it forward, the other complemented
        let in0_fwd = polys[0][0].contains(&diag);
        let in1_fwd = polys[1][0].contains(&diag);
        assert_ne!(in0_fwd, in1_fwd, "the shared diagonal is referenced in opposite orientations");
    }

    #[test]
    fn shared_border_between_two_labels_is_one_arc() {
        //two triangles sharing edge b-c, labeled A and B: the border is a single arc referenced by both, in opposite orientations
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(0.2, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(-0.1, -0.2));
        let c = g.add_vertex(lat_lon_to_unit(-0.1, 0.2));
        let d = g.add_vertex(lat_lon_to_unit(-0.4, 0.0));
        g.add_edge(a, b).unwrap();
        g.add_edge(b, c).unwrap();
        g.add_edge(c, a).unwrap();
        g.add_edge(b, d).unwrap();
        g.add_edge(d, c).unwrap();
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.0), "A");
        label_face_at(&mut g, lat_lon_to_unit(-0.2, 0.0), "B");
        let topo = build_topology(&g, &labeled_only());
        assert_eq!(geometries(&topo).len(), 2);
        let ring_a = &polygon_rings(&geometries(&topo)[0])[0];
        let ring_b = &polygon_rings(&geometries(&topo)[1])[0];
        let norm = |a: i32| if a < 0 { (!a) as usize } else { a as usize };
        let set_a: HashSet<usize> = ring_a.iter().map(|&a| norm(a)).collect();
        let set_b: HashSet<usize> = ring_b.iter().map(|&a| norm(a)).collect();
        let shared: Vec<&usize> = set_a.intersection(&set_b).collect();
        assert_eq!(shared.len(), 1, "A and B share exactly the b-c border arc");
        let s = *shared[0] as i32;
        assert_ne!(
            ring_a.contains(&s),
            ring_b.contains(&s),
            "shared border referenced in opposite orientations"
        );
    }

    #[test]
    fn collinear_shared_border_merges_at_junctions_only() {
        //two faces share a vertical chain U-M-Lo; M has border-degree 2 so the chain is one merged arc of three vertices, not two
        let mut g = Graph::new();
        let u = g.add_vertex(lat_lon_to_unit(0.2, 0.0));
        let m = g.add_vertex(lat_lon_to_unit(0.0, 0.0));
        let lo = g.add_vertex(lat_lon_to_unit(-0.2, 0.0));
        let left = g.add_vertex(lat_lon_to_unit(0.0, -0.2));
        let right = g.add_vertex(lat_lon_to_unit(0.0, 0.2));
        g.add_edge(u, m).unwrap();
        g.add_edge(m, lo).unwrap();
        g.add_edge(u, left).unwrap();
        g.add_edge(left, lo).unwrap();
        g.add_edge(u, right).unwrap();
        g.add_edge(right, lo).unwrap();
        label_face_at(&mut g, lat_lon_to_unit(0.0, -0.05), "L");
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.05), "R");
        let topo = build_topology(&g, &labeled_only());
        //the shared chain arc must include the midpoint M: an arc with three positions
        let has_three = topo.arcs.iter().any(|arc| arc.len() == 3);
        assert!(
            has_three,
            "the U-M-Lo chain must merge into one 3-vertex arc, not split at the degree-2 midpoint M"
        );
    }

    #[test]
    fn annulus_exports_exterior_plus_cw_hole() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        add_triangle(&mut g, 0.0, 0.0, 0.05);
        label_face_at(&mut g, lat_lon_to_unit(0.1, 0.0), "annulus");
        let topo = build_topology(&g, &labeled_only());
        let rings = polygon_rings(&geometries(&topo)[0]);
        assert_eq!(rings.len(), 2, "exterior plus hole");
        assert!(ring_area(&rings[0], &topo) > 0.0, "exterior CCW");
        assert!(ring_area(&rings[1], &topo) < 0.0, "hole CW");
    }

    #[test]
    fn island_in_lake_nests_as_multipolygon() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.5);
        add_triangle(&mut g, 0.0, 0.0, 0.2);
        add_triangle(&mut g, 0.0, 0.0, 0.05);
        let l = g.add_label("A");
        g.set_face_label(g.face_at(lat_lon_to_unit(0.3, 0.0)), Some(l)).unwrap();
        g.set_face_label(g.face_at(lat_lon_to_unit(0.0, 0.0)), Some(l)).unwrap();
        let topo = build_topology(&g, &labeled_only());
        let polys = multipolygon(&geometries(&topo)[0]);
        assert_eq!(polys.len(), 2, "country (with lake hole) and island");
        let country = polys.iter().find(|p| p.len() == 2).expect("country has a hole");
        let island = polys.iter().find(|p| p.len() == 1).expect("island is plain");
        assert!(ring_area(&country[0], &topo) > 0.0);
        assert!(ring_area(&country[1], &topo) < 0.0, "the lake is a CW hole");
        assert!(ring_area(&island[0], &topo) > 0.0);
    }

    #[test]
    fn disjoint_same_label_is_multipolygon() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.1);
        add_triangle(&mut g, 0.0, 1.0, 0.1);
        let l = g.add_label("A");
        g.set_face_label(g.face_at(lat_lon_to_unit(0.0, 0.0)), Some(l)).unwrap();
        g.set_face_label(g.face_at(lat_lon_to_unit(0.0, 1.0)), Some(l)).unwrap();
        let topo = build_topology(&g, &labeled_only());
        assert_eq!(multipolygon(&geometries(&topo)[0]).len(), 2);
    }

    //two separately created labels with one name: one MultiPolygon geometry by default, two Polygons with merging off
    #[test]
    fn same_named_labels_export_as_one_geometry_unless_merging_is_off() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.1);
        add_triangle(&mut g, 0.0, 1.0, 0.1);
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.0), "France");
        label_face_at(&mut g, lat_lon_to_unit(0.0, 1.0), "France");
        let topo = build_topology(&g, &labeled_only());
        assert_eq!(geometries(&topo).len(), 1);
        assert_eq!(property(&geometries(&topo)[0], "label"), "France");
        assert_eq!(multipolygon(&geometries(&topo)[0]).len(), 2);
        let mut opts = labeled_only();
        opts.common.merge_same_labels = false;
        let topo = build_topology(&g, &opts);
        assert_eq!(geometries(&topo).len(), 2);
        assert!(geometries(&topo).iter().all(|g| property(g, "label") == "France"));
        polygon_rings(&geometries(&topo)[0]);
        polygon_rings(&geometries(&topo)[1]);
    }

    #[test]
    fn spur_is_excluded() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        let a = g.add_vertex(lat_lon_to_unit(-0.02, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(0.02, 0.0));
        g.add_edge(a, b).unwrap();
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.1), "A");
        let topo = build_topology(&g, &labeled_only());
        let rings = polygon_rings(&geometries(&topo)[0]);
        assert_eq!(rings.len(), 1, "the dangling edge contributes no ring");
        assert_eq!(topo.arcs.len(), 1, "and no extra arc");
    }

    #[test]
    fn bridged_hole_still_exports_as_a_hole() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        add_triangle(&mut g, 0.0, 0.0, 0.05);
        let verts: Vec<_> = g.vertices.keys().collect();
        let outer_apex = *verts
            .iter()
            .find(|&&v| (g.vertex_position(v) - lat_lon_to_unit(0.3, 0.0)).length() < 1e-9)
            .unwrap();
        let inner_apex = *verts
            .iter()
            .find(|&&v| (g.vertex_position(v) - lat_lon_to_unit(0.05, 0.0)).length() < 1e-9)
            .unwrap();
        g.add_edge(outer_apex, inner_apex).unwrap();
        let annulus = g.face_at(lat_lon_to_unit(0.0, -0.15));
        let l = g.add_label("A");
        g.set_face_label(annulus, Some(l)).unwrap();
        let topo = build_topology(&g, &labeled_only());
        let rings = polygon_rings(&geometries(&topo)[0]);
        assert_eq!(rings.len(), 2, "exterior plus hole, despite the keyhole cycle");
        assert!(ring_area(&rings[0], &topo) > 0.0);
        assert!(ring_area(&rings[1], &topo) < 0.0);
    }

    #[test]
    fn unlabeled_faces_export_by_default_with_null_label() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.0), "A");
        let topo = build_topology(&g, &TopoJsonExportOptions::default());
        let geoms = geometries(&topo);
        assert_eq!(geoms.len(), 2, "the triangle plus the surrounding unlabeled face");
        assert!(geoms.iter().any(|g| property(g, "label") == "A"));
        assert!(geoms.iter().any(|g| property(g, "label").is_null()));
    }

    #[test]
    fn densification_adds_arc_points() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.0), "A");
        let plain = build_topology(&g, &labeled_only());
        let dense = build_topology(
            &g,
            &TopoJsonExportOptions {
                common: CommonExportOptions {
                    densify_max_dev_rad: Some(1e-6),
                    include_unlabeled: false,
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        let plain_pts: usize = plain.arcs.iter().map(|a| a.len()).sum();
        let dense_pts: usize = dense.arcs.iter().map(|a| a.len()).sum();
        assert!(dense_pts > plain_pts, "densification must subdivide the arcs");
    }

    #[test]
    fn coordinate_precision_rounds_arcs() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.0), "A");
        let topo = build_topology(
            &g,
            &TopoJsonExportOptions {
                common: CommonExportOptions {
                    coordinate_precision: Some(2),
                    include_unlabeled: false,
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        for arc in &topo.arcs {
            for p in arc {
                for c in [p[0], p[1]] {
                    assert_eq!(c, (c * 100.0).round() / 100.0, "coordinate must round to 2 places");
                }
            }
        }
    }

    #[test]
    fn label_property_key_is_configurable() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.0), "A");
        let topo = build_topology(
            &g,
            &TopoJsonExportOptions {
                common: CommonExportOptions {
                    label_property: "name".to_string(),
                    include_unlabeled: false,
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        assert_eq!(property(&geometries(&topo)[0], "name"), "A");
    }

    #[test]
    fn emit_labels_off_omits_the_properties_object() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.0), "A");
        let opts = TopoJsonExportOptions {
            common: CommonExportOptions {
                emit_labels: false,
                include_unlabeled: false,
                ..Default::default()
            },
            ..Default::default()
        };
        let topo = build_topology(&g, &opts);
        let parsed: serde_json::Value = serde_json::from_str(&topology_json(&topo, &opts).unwrap()).unwrap();
        let geom = &parsed["objects"][OBJECT_NAME]["geometries"][0];
        assert!(geom.get("properties").is_none(), "no properties object when labels are off");
    }

    #[test]
    fn quantization_is_off_by_default() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.0), "A");
        let topo = build_topology(&g, &labeled_only());
        let parsed: serde_json::Value = serde_json::from_str(&topology_json(&topo, &labeled_only()).unwrap()).unwrap();
        assert!(parsed.get("transform").is_none(), "no transform without quantization");
        //arcs stay floating point
        assert!(parsed["arcs"][0][0][0].is_f64() || parsed["arcs"][0][0][0].is_i64());
    }

    #[test]
    fn quantization_emits_transform_and_integer_arcs() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.0), "A");
        let topo = build_topology(&g, &quantized(100_000));
        let parsed: serde_json::Value = serde_json::from_str(&topology_json(&topo, &quantized(100_000)).unwrap()).unwrap();
        let scale = parsed["transform"]["scale"].as_array().expect("transform.scale");
        let translate = parsed["transform"]["translate"].as_array().expect("transform.translate");
        assert_eq!(scale.len(), 2);
        assert_eq!(translate.len(), 2);
        for arc in parsed["arcs"].as_array().unwrap() {
            for pos in arc.as_array().unwrap() {
                for c in pos.as_array().unwrap() {
                    assert!(c.is_i64(), "quantized coordinates must be integers, got {c}");
                }
            }
        }
    }

    #[test]
    fn quantized_arcs_round_trip_within_one_grid_step() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        add_triangle(&mut g, 0.5, 0.5, 0.2);
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.0), "A");
        label_face_at(&mut g, lat_lon_to_unit(0.5, 0.5), "B");
        let topo = build_topology(&g, &labeled_only());
        let q = 100_000;
        let (t, arcs) = quantize_arcs(&topo.arcs, q);
        assert_eq!(arcs.len(), topo.arcs.len());
        for (orig, enc) in topo.arcs.iter().zip(&arcs) {
            //distinct vertices at this resolution: no point collapses onto its predecessor
            assert_eq!(orig.len(), enc.len(), "no points dropped at high q");
            let mut acc = [0i64; 2];
            for (o, d) in orig.iter().zip(enc) {
                acc = [acc[0] + d[0], acc[1] + d[1]];
                let dec = [acc[0] as f64 * t.scale[0] + t.translate[0], acc[1] as f64 * t.scale[1] + t.translate[1]];
                assert!((dec[0] - o[0]).abs() <= 0.5 * t.scale[0] + 1e-12, "lon within half a grid step");
                assert!((dec[1] - o[1]).abs() <= 0.5 * t.scale[1] + 1e-12, "lat within half a grid step");
            }
        }
    }

    #[test]
    fn coarse_quantization_drops_collapsed_points() {
        //a densified arc packs many near-identical points; a coarse grid snaps consecutive ones together and they are dropped
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.0), "A");
        let mut dense = quantized(50);
        dense.common.densify_max_dev_rad = Some(1e-7);
        let topo = build_topology(&g, &dense);
        let dense_pts: usize = topo.arcs.iter().map(|a| a.len()).sum();
        let (_t, arcs) = quantize_arcs(&topo.arcs, 50);
        let kept: usize = arcs.iter().map(|a| a.len()).sum();
        assert!(kept < dense_pts, "coarse quantization must collapse densified points");
        assert!(arcs.iter().all(|a| !a.is_empty()), "every arc keeps at least its first position");
    }

    #[test]
    fn output_serializes_as_a_topology() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        add_triangle(&mut g, 0.0, 0.0, 0.05);
        label_face_at(&mut g, lat_lon_to_unit(0.1, 0.0), "annulus");
        label_face_at(&mut g, lat_lon_to_unit(0.0, PI), "ocean");
        let topo = build_topology(&g, &labeled_only());
        let text = serde_json::to_string(&topo).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed["type"], "Topology");
        assert_eq!(parsed["objects"][OBJECT_NAME]["type"], "GeometryCollection");
        assert!(parsed["arcs"].as_array().unwrap().len() >= 2);
    }

    //every arc index each geometry ring references, as (index, reversed)
    fn arc_uses(topo: &Topology) -> Vec<(usize, bool)> {
        let rings: Vec<&Vec<i32>> = geometries(topo)
            .iter()
            .flat_map(|g| match g {
                Geometry::Polygon { arcs, .. } => arcs.iter().collect::<Vec<_>>(),
                Geometry::MultiPolygon { arcs, .. } => arcs.iter().flatten().collect(),
            })
            .collect();
        rings
            .into_iter()
            .flatten()
            .map(|&a| if a < 0 { ((!a) as usize, true) } else { (a as usize, false) })
            .collect()
    }

    //whether each arc is referenced exactly once forward and once reversed: a full partition with every border's two sides in their own faces, as interior-on-the-left rings give it
    fn each_arc_used_once_each_way(topo: &Topology) -> bool {
        let uses = arc_uses(topo);
        (0..topo.arcs.len()).all(|i| [false, true].iter().all(|&rev| uses.iter().filter(|&&u| u == (i, rev)).count() == 1))
    }

    fn spherical() -> TopoJsonExportOptions {
        TopoJsonExportOptions {
            spherical_winding: true,
            ..Default::default()
        }
    }

    //a small triangle and the rest of the sphere: flat winding writes both as the same ring, spherical winding as the two sides of one arc
    #[test]
    fn spherical_winding_tells_a_face_from_its_complement() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.1);
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.0), "A");
        label_face_at(&mut g, lat_lon_to_unit(0.0, PI), "ocean");
        let flat = build_topology(&g, &TopoJsonExportOptions::default());
        assert_eq!(arc_uses(&flat), [(0, false), (0, false)], "flat winding loses which side is inside");
        let sph = build_topology(&g, &spherical());
        assert!(each_arc_used_once_each_way(&sph));
        let a = geometries(&sph).iter().find(|g| property(g, "label") == "A").unwrap();
        assert!(
            ring_area(&polygon_rings(a)[0], &sph) > 0.0,
            "the small face is CCW, as flat winding has it"
        );
    }

    //faces the flat map misreads: a cap around the north pole, and a triangle straddling the antimeridian. every face is exported, unlabeled ones included, so the geometries partition the sphere
    #[test]
    fn spherical_winding_partitions_polar_and_antimeridian_faces() {
        let mut g = Graph::new();
        let cap: Vec<_> = [0.0, 2.1, 4.2].iter().map(|&lon| g.add_vertex(lat_lon_to_unit(1.2, lon))).collect();
        for i in 0..3 {
            g.add_edge(cap[i], cap[(i + 1) % 3]).unwrap();
        }
        add_triangle(&mut g, 0.0, PI, 0.1);
        label_face_at(&mut g, lat_lon_to_unit(1.5, 0.0), "cap");
        label_face_at(&mut g, lat_lon_to_unit(0.0, PI), "straddle");
        let topo = build_topology(&g, &spherical());
        assert_eq!(geometries(&topo).len(), 3, "the cap, the straddling triangle and the rest");
        assert!(each_arc_used_once_each_way(&topo));
        assert!(
            !each_arc_used_once_each_way(&build_topology(&g, &TopoJsonExportOptions::default())),
            "flat winding gets these wrong"
        );
    }

    //a face small enough for the flat map to read, holes included, exports identically either way
    #[test]
    fn spherical_winding_matches_flat_winding_on_small_faces() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        add_triangle(&mut g, 0.0, 0.0, 0.1);
        label_face_at(&mut g, lat_lon_to_unit(0.15, 0.0), "country");
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.0), "lake");
        let mut opts = labeled_only();
        let flat = serde_json::to_value(build_topology(&g, &opts)).unwrap();
        opts.spherical_winding = true;
        let sph = build_topology(&g, &opts);
        assert_eq!(serde_json::to_value(&sph).unwrap(), flat);
        let country = geometries(&sph).iter().find(|g| property(g, "label") == "country").unwrap();
        assert_eq!(polygon_rings(country).len(), 2, "an exterior and the lake's hole");
    }
}
