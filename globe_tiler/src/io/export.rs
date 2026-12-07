//GeoJSON export: one Feature per label, as a Polygon or MultiPolygon
//antimeridian and pole cutting is hand-rolled: crossings are computed exactly on the sphere, then each ring is cut into chains and re-stitched along the [-180,180]x[-90,90] rectangle boundary
//accepted degeneracies: a vertex exactly on the antimeridian or at a pole, an edge lying along the antimeridian, a pole exactly on a border

use anyhow::Context;
use bruhl::__private::geo::{arc_densify, point_in_spherical_polygon_eps, unit_to_lat_lon};
use bruhl_edit::topo::graph::{FaceId, Graph, HalfEdgeId, LabelId};
use geojson::{Feature, FeatureCollection, GeoJson, Geometry, GeometryValue, JsonObject, JsonValue, Position};
use glam::DVec3;
use std::{
    borrow::Cow,
    collections::{BTreeMap, HashSet},
};

//export options common to GeoJSON and TopoJSON; the format-specific option structs embed this so the shared knobs live in one place
pub struct CommonExportOptions {
    pub densify_max_dev_rad: Option<f64>, //None: emit ring vertices as-is; Some: subdivide arcs to this max angular deviation
    pub emit_labels: bool,                //true: carry each feature/geometry's label name in a property; false: omit the label property entirely
    pub label_property: String,           //the Feature/geometry property key carrying the label name (ignored when emit_labels is false)
    pub coordinate_precision: Option<u8>, //None: full precision; Some(n): round lon/lat to n decimal places
    pub pretty: bool,                     //true: pretty-print the JSON with indentation; false: compact single-line output
    pub include_unlabeled: bool,          //true: emit each unlabeled face as its own feature with a null label; false: omit unlabeled faces
    pub merge_same_labels: bool, //true: labels sharing a name export as one feature, so a province labeled in several pieces stays one; false: one feature per label, names repeating
}

impl Default for CommonExportOptions {
    fn default() -> Self {
        Self {
            densify_max_dev_rad: None,
            emit_labels: true,
            label_property: "label".to_string(),
            coordinate_precision: None,
            pretty: true,
            include_unlabeled: true,
            merge_same_labels: true,
        }
    }
}

pub struct GeoJsonExportOptions {
    pub common: CommonExportOptions,
    pub cut_antimeridian: bool, //true: split rings at the antimeridian/poles per RFC 7946; false: project rings as-is
}

impl Default for GeoJsonExportOptions {
    fn default() -> Self {
        Self {
            common: CommonExportOptions::default(),
            cut_antimeridian: true,
        }
    }
}

//round to "places" decimal digits, or pass through unchanged if "places" is None
pub(crate) fn round_coord(v: f64, places: Option<u8>) -> f64 {
    match places {
        Some(p) => {
            let f = 10f64.powi(p as i32);
            (v * f).round() / f
        }
        None => v,
    }
}

//a planar ring or chain in (lon, lat) degrees; rings are open (first point not repeated)
type Ring2 = Vec<[f64; 2]>;

pub fn export_geojson(graph: &Graph, opts: &GeoJsonExportOptions) -> anyhow::Result<String> {
    let geojson = GeoJson::from(build_feature_collection(graph, opts));
    Ok(if opts.common.pretty {
        serde_json::to_string_pretty(&geojson).context("serializing GeoJSON")?
    } else {
        geojson.to_string()
    })
}

//return FeatureCollection with one Feature per label (or per label name, with opts.merge_same_labels) that has faces, sorted by label name for deterministic output. when opts.include_unlabeled is set, each unlabeled face follows as its own Feature with a null label, in deterministic slot order
fn build_feature_collection(graph: &Graph, opts: &GeoJsonExportOptions) -> FeatureCollection {
    let (labeled, unlabeled) = faces_by_label(graph, opts.common.merge_same_labels);
    let mut features: Vec<Feature> = labeled
        .into_iter()
        .filter_map(|(name, faces)| faces_feature(graph, &faces, Some(&name), opts))
        .collect();
    if opts.common.include_unlabeled {
        features.extend(unlabeled.into_iter().filter_map(|f| faces_feature(graph, &[f], None, opts)));
    }
    FeatureCollection {
        bbox: None,
        features,
        foreign_members: None,
    }
}

//return the graph's faces grouped for export: each label that has faces as (its name, its faces), sorted by name, labels sharing a name in id order; then the unlabeled faces. merge joins the labels sharing a name into one group. faces are in slot order throughout, so the output is deterministic
pub(crate) fn faces_by_label(graph: &Graph, merge: bool) -> (Vec<(String, Vec<FaceId>)>, Vec<FaceId>) {
    let mut by_label: BTreeMap<LabelId, Vec<FaceId>> = BTreeMap::new();
    let mut unlabeled: Vec<FaceId> = Vec::new();
    for (fid, face) in graph.faces.iter() {
        match face.label {
            Some(l) => by_label.entry(l).or_default().push(fid),
            None => unlabeled.push(fid),
        }
    }
    let mut labeled: Vec<(String, Vec<FaceId>)> = by_label.into_iter().map(|(l, faces)| (graph.labels[l].name.clone(), faces)).collect();
    labeled.sort_by(|a, b| a.0.cmp(&b.0)); //stable, so labels sharing a name stay in id order
    if merge {
        labeled.dedup_by(|later, kept| {
            let same = later.0 == kept.0;
            if same {
                kept.1.append(&mut later.1);
                kept.1.sort(); //back to slot order across the merged labels
            }
            same
        });
    }
    (labeled, unlabeled)
}

//build one Feature from faces sharing a label (Some(name)) or a single unlabeled face (None). returns None for faces that yield no geometry
fn faces_feature(graph: &Graph, faces: &[FaceId], name: Option<&str>, opts: &GeoJsonExportOptions) -> Option<Feature> {
    let mut coords: Vec<Vec<Vec<Position>>> = polygons_for_label(graph, faces, opts.common.densify_max_dev_rad, opts.cut_antimeridian)
        .into_iter()
        .map(|(exterior, holes)| {
            let mut rings = vec![closed_coords(&exterior, opts.common.coordinate_precision)];
            rings.extend(holes.iter().map(|h| closed_coords(h, opts.common.coordinate_precision)));
            rings
        })
        .collect();
    if coords.is_empty() {
        return None;
    }
    let value = if coords.len() == 1 {
        GeometryValue::Polygon {
            coordinates: coords.pop().unwrap(),
        }
    } else {
        GeometryValue::MultiPolygon { coordinates: coords }
    };
    let mut properties = JsonObject::new();
    if opts.common.emit_labels {
        let label_value = name.map_or(JsonValue::Null, JsonValue::from);
        properties.insert(opts.common.label_property.clone(), label_value);
    }
    Some(Feature {
        bbox: None,
        geometry: Some(Geometry::new(value)),
        id: None,
        properties: Some(properties),
        foreign_members: None,
    })
}

//return the label's polyarea as planar polygons: one per face (or several, if the antimeridian cut splits it), each an exterior ring plus its holes
fn polygons_for_label(graph: &Graph, faces: &[FaceId], densify: Option<f64>, cut: bool) -> Vec<(Ring2, Vec<Ring2>)> {
    let probe = graph.probe_offset();
    let mut polygons: Vec<(Ring2, Vec<Ring2>)> = Vec::new();
    for &f in faces {
        let sphere_rings = face_border_rings(graph, f);
        let densified_rings: Cow<[Vec<DVec3>]> = match densify {
            Some(max_dev) => Cow::Owned(sphere_rings.iter().map(|r| densify_ring(r, max_dev)).collect()),
            None => Cow::Borrowed(&sphere_rings),
        };
        if !cut {
            //no antimeridian/pole handling: emit the face's rings as one polygon, projected as-is. orientation is normalized so coordinates survive even for rings that wrap in planar space (RFC 7946 compliance is the caller's responsibility when cutting is off)
            if let Some(polygon) = raw_polygon(&densified_rings) {
                polygons.push(polygon);
            }
            continue;
        }
        //cut every ring of the face at its antimeridian crossings
        let mut closed: Vec<Ring2> = Vec::new();
        let mut chains: Vec<Ring2> = Vec::new();
        for ring in densified_rings.iter() {
            cut_ring(ring, &mut closed, &mut chains);
        }
        //a crossing-free face never separates the poles, so it contains both or neither. with both inside, the planar exterior is the full-world rectangle and the actual borders are its holes: the representation for an "ocean" face or the whole sphere according to RFC 7946
        if chains.is_empty() && contains_both_poles(&sphere_rings, probe) {
            polygons.push((world_rectangle(), closed));
            continue;
        }
        let mut rings: Vec<Ring2> = closed;
        rings.extend(stitch_chains(chains));
        //after cutting, exteriors come out CCW and holes CW by construction
        let mut exteriors: Vec<(Ring2, Vec<Ring2>)> = Vec::new();
        let mut holes: Vec<Ring2> = Vec::new();
        for ring in rings {
            if shoelace(&ring) > 0.0 {
                exteriors.push((ring, Vec::new()));
            } else {
                holes.push(ring);
            }
        }
        for hole in holes {
            assign_hole(&mut exteriors, hole);
        }
        polygons.extend(exteriors);
    }
    polygons
}

//extract a face's boundary rings as ordered border half-edges, interior on the left: its half-edges whose twin belongs to a different face, chained into closed rings. half-edges with the same face on both sides are spurs (dangling filaments) or bridges (an edge joining a hole to the outer ring, which fuses the two into one keyhole next-cycle) and fail that test and are hopped by the successor rotation around the end vertex, so a spur never reaches the output and a bridged hole still comes out as its own clean ring rather than a keyhole
pub(crate) fn face_border_he_rings(graph: &Graph, f: FaceId) -> Vec<Vec<HalfEdgeId>> {
    let is_border = |h: HalfEdgeId| {
        let he = &graph.half_edges[h];
        he.face == f && graph.half_edges[he.twin].face != f
    };
    let mut visited: HashSet<HalfEdgeId> = HashSet::new();
    let mut rings = Vec::new();
    for &seed in &graph.faces[f].boundaries {
        for start in graph.cycle(seed) {
            if !is_border(start) || visited.contains(&start) {
                continue;
            }
            let mut ring = Vec::new();
            let mut h = start;
            loop {
                visited.insert(h);
                ring.push(h);
                //every rotation candidate stays on this face, and twin(h) is never a candidate, so this terminates at a border half-edge within the end vertex's degree
                let mut c = graph.half_edges[h].next;
                let mut steps = 0;
                while !is_border(c) {
                    c = graph.half_edges[graph.half_edges[c].twin].next;
                    steps += 1;
                    debug_assert!(steps <= graph.half_edges.len(), "border successor rotation did not terminate");
                }
                h = c;
                if h == start {
                    break;
                }
            }
            rings.push(ring);
        }
    }
    rings
}

//a face's boundary rings on the sphere (see face_border_he_rings), each half-edge contributing its origin
fn face_border_rings(graph: &Graph, f: FaceId) -> Vec<Vec<DVec3>> {
    face_border_he_rings(graph, f)
        .into_iter()
        .map(|ring| ring.into_iter().map(|h| graph.vertex_position(graph.half_edges[h].origin)).collect())
        .collect()
}

//return true iff both poles lie inside every ring of the face. each ring is a region boundary with the face's interior on the left, so the face is the intersection of the rings' left regions
fn contains_both_poles(rings: &[Vec<DVec3>], probe_offset: f64) -> bool {
    [DVec3::Y, DVec3::NEG_Y]
        .iter()
        .all(|&pole| rings.iter().all(|ring| point_in_spherical_polygon_eps(pole, ring, probe_offset)))
}

//densify every edge of a sphere ring, keeping one copy of each shared endpoint
fn densify_ring(ring: &[DVec3], max_dev_rad: f64) -> Vec<DVec3> {
    let mut out = Vec::new();
    for i in 0..ring.len() {
        let pts = arc_densify(ring[i], ring[(i + 1) % ring.len()], max_dev_rad);
        out.extend_from_slice(&pts[..pts.len() - 1]);
    }
    out
}

//project a unit vector to (lon, lat) in degrees
pub(crate) fn project_deg(p: DVec3) -> [f64; 2] {
    let (lat, lon) = unit_to_lat_lon(p);
    [lon.to_degrees(), lat.to_degrees()]
}

//if the short arc a->b crosses the antimeridian, return the crossing latitude in degrees and whether a is on the east side (lon > 0)
fn am_crossing(a: DVec3, b: DVec3) -> Option<(f64, bool)> {
    if a.z * b.z >= 0.0 {
        return None; //no strict crossing of the meridian plane, or a vertex exactly on it
    }
    let p = (a * b.z.abs() + b * a.z.abs()).normalize();
    if p.x >= 0.0 {
        return None;
    }
    Some((p.y.clamp(-1.0, 1.0).asin().to_degrees(), a.z < 0.0))
}

//project one sphere ring and split it at its antimeridian crossings: with none it is pushed to closed, else its pieces are pushed to chains with endpoints with lon +-180 at the crossing latitude
fn cut_ring(ring: &[DVec3], closed: &mut Vec<Ring2>, chains: &mut Vec<Ring2>) {
    let n = ring.len();
    let mut pieces: Vec<Ring2> = Vec::new();
    let mut current: Ring2 = vec![project_deg(ring[0])];
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        if let Some((lat_deg, a_east)) = am_crossing(a, b) {
            let pin = if a_east { 180.0 } else { -180.0 };
            current.push([pin, lat_deg]);
            pieces.push(std::mem::replace(&mut current, vec![[-pin, lat_deg]]));
        }
        if i + 1 < n {
            current.push(project_deg(b));
        }
    }
    if pieces.is_empty() {
        closed.push(current);
    } else {
        //the trailing piece runs back to ring[0], whose projection starts the first piece: join them into one chain
        let first = pieces.remove(0);
        current.extend(first);
        pieces.push(current);
        chains.append(&mut pieces);
    }
}

//the rectangle boundary [-180,180]x[-90,90] in degrees: two 360-long horizontal edges plus two 180-long vertical edges
const PERIMETER: f64 = 1080.0;
const CORNERS: [(f64, [f64; 2]); 4] = [
    (0.0, [180.0, -90.0]),
    (180.0, [180.0, 90.0]),
    (540.0, [-180.0, 90.0]),
    (720.0, [-180.0, -90.0]),
];

//CCW position of a boundary point along the rectangle perimeter, measured from (180,-90): up the right edge, west along the top, down the left edge, east along the bottom
fn boundary_param(p: [f64; 2]) -> f64 {
    let [lon, lat] = p;
    if lon >= 180.0 {
        lat + 90.0
    } else if lon <= -180.0 {
        540.0 + (90.0 - lat)
    } else if lat >= 90.0 {
        180.0 + (180.0 - lon)
    } else {
        720.0 + (lon + 180.0)
    }
}

//cyclic distance from t0 forward to t1; a zero hop counts as a full loop (coincident endpoints are degenerate)
fn ahead(t0: f64, t1: f64) -> f64 {
    let d = (t1 - t0).rem_euclid(PERIMETER);
    if d == 0.0 { PERIMETER } else { d }
}

//close the open chains into rings: from each chain's end, walk the rectangle boundary CCW to the nearest chain start ahead, splicing chains and inserting any corner passed, until the ring closes on its own start. pole corners are inserted exactly when the interior wraps over a pole
fn stitch_chains(mut chains: Vec<Ring2>) -> Vec<Ring2> {
    let mut rings = Vec::new();
    while !chains.is_empty() {
        let mut ring = chains.remove(0);
        let close_t = boundary_param(ring[0]);
        loop {
            let end_t = boundary_param(*ring.last().unwrap());
            //nearest start ahead among the remaining chains and this ring's own start
            let mut best_dist = ahead(end_t, close_t);
            let mut best_idx = None;
            for (i, c) in chains.iter().enumerate() {
                let d = ahead(end_t, boundary_param(c[0]));
                if d < best_dist {
                    best_dist = d;
                    best_idx = Some(i);
                }
            }
            //insert the corners passed on the way, in order
            let mut passed: Vec<(f64, [f64; 2])> = CORNERS
                .iter()
                .map(|&(t, p)| (ahead(end_t, t), p))
                .filter(|&(d, _)| d < best_dist)
                .collect();
            passed.sort_by(|x, y| x.0.total_cmp(&y.0));
            ring.extend(passed.into_iter().map(|(_, p)| p));
            match best_idx {
                Some(i) => ring.append(&mut chains.remove(i)),
                None => break,
            }
        }
        rings.push(ring);
    }
    rings
}

//return twice the signed area of a planar ring (open list); positive means counterclockwise. see https://en.wikipedia.org/wiki/Shoelace_formula
pub(crate) fn shoelace(ring: &Ring2) -> f64 {
    let n = ring.len();
    let mut sum = 0.0;
    for i in 0..n {
        let [x0, y0] = ring[i];
        let [x1, y1] = ring[(i + 1) % n];
        sum += x0 * y1 - x1 * y0;
    }
    sum
}

//planar even-odd point-in-ring test (half-open: counts edges crossing the rightward ray from p)
fn point_in_planar_ring(p: [f64; 2], ring: &Ring2) -> bool {
    let n = ring.len();
    let mut inside = false;
    for i in 0..n {
        let [x0, y0] = ring[i];
        let [x1, y1] = ring[(i + 1) % n];
        if (y0 > p[1]) != (y1 > p[1]) {
            let x_cross = x0 + (p[1] - y0) / (y1 - y0) * (x1 - x0);
            if x_cross > p[0] {
                inside = !inside;
            }
        }
    }
    inside
}

//attach a hole to the exterior that contains it, probing successive hole vertices past boundary-degenerate ones
fn assign_hole(exteriors: &mut [(Ring2, Vec<Ring2>)], hole: Ring2) {
    let idx = hole
        .iter()
        .find_map(|&v| exteriors.iter().position(|(ext, _)| point_in_planar_ring(v, ext)));
    match (idx, exteriors.first_mut()) {
        (Some(i), _) => exteriors[i].1.push(hole),
        (None, Some(first)) => {
            tracing::warn!("export: a hole ring matched no exterior; attaching it to the first");
            first.1.push(hole);
        }
        (None, None) => tracing::warn!("export: a hole ring found no exterior at all; dropping it"),
    }
}

//project a face's sphere rings into one planar polygon without cutting: the largest-area ring is the exterior, the rest are holes, with exteriors forced CCW and holes CW. returns None for a face with no border rings
fn raw_polygon(sphere_rings: &[Vec<DVec3>]) -> Option<(Ring2, Vec<Ring2>)> {
    let mut rings: Vec<Ring2> = sphere_rings.iter().map(|r| r.iter().map(|&p| project_deg(p)).collect()).collect();
    let ext_idx = (0..rings.len()).max_by(|&i, &j| shoelace(&rings[i]).abs().total_cmp(&shoelace(&rings[j]).abs()))?;
    let mut exterior = rings.remove(ext_idx);
    if shoelace(&exterior) < 0.0 {
        exterior.reverse();
    }
    let holes = rings
        .into_iter()
        .map(|mut h| {
            if shoelace(&h) > 0.0 {
                h.reverse();
            }
            h
        })
        .collect();
    Some((exterior, holes))
}

//return the full-world rectangle, CCW (an exterior)
fn world_rectangle() -> Ring2 {
    vec![[-180.0, -90.0], [180.0, -90.0], [180.0, 90.0], [-180.0, 90.0]]
}

//return a ring as closed GeoJSON coordinates (first position repeated last), rounded to "precision" decimal places if set
fn closed_coords(ring: &Ring2, precision: Option<u8>) -> Vec<Position> {
    let round = |[lon, lat]: [f64; 2]| Position::from([round_coord(lon, precision), round_coord(lat, precision)]);
    let mut out: Vec<Position> = ring.iter().map(|&p| round(p)).collect();
    out.push(round(ring[0]));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use bruhl::__private::geo::lat_lon_to_unit;
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_3, PI};

    //helper: add a small triangle of angular half-extent size centered on (clat, clon)
    fn add_triangle(g: &mut Graph, clat: f64, clon: f64, size: f64) {
        let a = g.add_vertex(lat_lon_to_unit(clat + size, clon));
        let b = g.add_vertex(lat_lon_to_unit(clat - 0.5 * size, clon - 0.9 * size));
        let c = g.add_vertex(lat_lon_to_unit(clat - 0.5 * size, clon + 0.9 * size));
        g.add_edge(a, b).unwrap();
        g.add_edge(b, c).unwrap();
        g.add_edge(c, a).unwrap();
    }

    //helper: label the face containing p
    fn label_face_at(g: &mut Graph, p: DVec3, name: &str) -> LabelId {
        let f = g.face_at(p);
        let l = g.add_label(name);
        g.set_face_label(f, Some(l)).unwrap();
        l
    }

    fn features(g: &Graph, opts: &GeoJsonExportOptions) -> Vec<Feature> {
        build_feature_collection(g, opts).features
    }

    //most tests exercise labeled faces only; unlabeled inclusion (the default) has its own tests below
    fn labeled_only() -> GeoJsonExportOptions {
        GeoJsonExportOptions {
            common: CommonExportOptions {
                include_unlabeled: false,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn polygon(f: &Feature) -> Vec<Vec<Position>> {
        match &f.geometry.as_ref().unwrap().value {
            GeometryValue::Polygon { coordinates } => coordinates.clone(),
            other => panic!("expected Polygon, got {other:?}"),
        }
    }

    fn multipolygon(f: &Feature) -> Vec<Vec<Vec<Position>>> {
        match &f.geometry.as_ref().unwrap().value {
            GeometryValue::MultiPolygon { coordinates } => coordinates.clone(),
            other => panic!("expected MultiPolygon, got {other:?}"),
        }
    }

    //shoelace over closed GeoJSON coordinates; positive means CCW
    fn closed_shoelace(ring: &[Position]) -> f64 {
        ring.windows(2).map(|w| w[0][0] * w[1][1] - w[1][0] * w[0][1]).sum()
    }

    fn contains_position(ring: &[Position], lon: f64, lat: f64) -> bool {
        ring.iter().any(|p| p[0] == lon && p[1] == lat)
    }

    //labels sharing a name export in id order: here, the order they were created in
    #[test]
    fn same_named_labels_export_in_id_order() {
        let mut g = Graph::new();
        let mut want = Vec::new();
        for i in 0..8 {
            let lon = -1.4 + 0.4 * i as f64;
            add_triangle(&mut g, 0.0, lon, 0.1);
            let p = lat_lon_to_unit(0.0, lon);
            label_face_at(&mut g, p, "same");
            want.push(vec![g.face_at(p)]);
        }
        let (labeled, unlabeled) = faces_by_label(&g, false);
        assert!(labeled.iter().all(|(name, _)| name == "same"));
        assert_eq!(labeled.into_iter().map(|(_, faces)| faces).collect::<Vec<_>>(), want);
        assert_eq!(unlabeled.len(), 1, "the face around the triangles");
    }

    //merging joins labels sharing a name into one group, its faces in slot order, and leaves differently named labels alone
    #[test]
    fn merging_groups_same_named_labels() {
        let mut g = Graph::new();
        let mut same = Vec::new();
        for i in 0..8 {
            let lon = -1.4 + 0.4 * i as f64;
            add_triangle(&mut g, 0.0, lon, 0.1);
            let p = lat_lon_to_unit(0.0, lon);
            label_face_at(&mut g, p, if i == 3 { "other" } else { "same" });
            if i != 3 {
                same.push(g.face_at(p));
            }
        }
        same.sort();
        let (labeled, _) = faces_by_label(&g, true);
        assert_eq!(
            labeled,
            [
                ("other".to_string(), vec![g.face_at(lat_lon_to_unit(0.0, -0.2))]),
                ("same".to_string(), same)
            ]
        );
    }

    //two separately created labels with one name, as the Label tool makes them: one MultiPolygon feature by default, two Polygon features with merging off
    #[test]
    fn same_named_labels_export_as_one_feature_unless_merging_is_off() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.1);
        add_triangle(&mut g, 0.0, 1.0, 0.1);
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.0), "France");
        label_face_at(&mut g, lat_lon_to_unit(0.0, 1.0), "France");
        let merged = features(&g, &labeled_only());
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].properties.as_ref().unwrap()["label"], "France");
        assert_eq!(multipolygon(&merged[0]).len(), 2, "one polygon per piece");
        let mut opts = labeled_only();
        opts.common.merge_same_labels = false;
        let separate = features(&g, &opts);
        assert_eq!(separate.len(), 2);
        assert!(separate.iter().all(|f| f.properties.as_ref().unwrap()["label"] == "France"));
        polygon(&separate[0]);
        polygon(&separate[1]);
    }

    #[test]
    fn empty_graph_exports_no_features() {
        let g = Graph::new();
        assert!(features(&g, &labeled_only()).is_empty());
    }

    #[test]
    fn unlabeled_faces_are_excluded() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        assert!(features(&g, &labeled_only()).is_empty());
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.0), "A");
        assert_eq!(features(&g, &labeled_only()).len(), 1, "only the labeled face exports");
    }

    #[test]
    fn single_triangle_is_a_ccw_polygon_with_label_property() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.0), "A");
        let fs = features(&g, &labeled_only());
        assert_eq!(fs.len(), 1);
        assert_eq!(fs[0].properties.as_ref().unwrap()["label"], "A");
        let rings = polygon(&fs[0]);
        assert_eq!(rings.len(), 1);
        assert_eq!(rings[0].len(), 4, "3 vertices, closed");
        assert_eq!(rings[0].first(), rings[0].last());
        assert!(closed_shoelace(&rings[0]) > 0.0, "exterior must be CCW");
    }

    #[test]
    fn emit_labels_off_omits_the_label_property() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.0), "A");
        let opts = GeoJsonExportOptions {
            common: CommonExportOptions {
                include_unlabeled: false,
                emit_labels: false,
                ..Default::default()
            },
            ..Default::default()
        };
        let fs = features(&g, &opts);
        assert_eq!(fs.len(), 1, "the geometry is still exported");
        assert!(fs[0].properties.as_ref().unwrap().is_empty(), "no label property when labels are off");
    }

    #[test]
    fn adjacent_same_label_faces_stay_separate_polygons() {
        //a square split by a diagonal, both halves labeled A: two polygons whose shared diagonal repeats in both
        let mut g = Graph::new();
        let nw = g.add_vertex(lat_lon_to_unit(0.2, -0.2));
        let ne = g.add_vertex(lat_lon_to_unit(0.2, 0.2));
        let se = g.add_vertex(lat_lon_to_unit(-0.2, 0.2));
        let sw = g.add_vertex(lat_lon_to_unit(-0.2, -0.2));
        g.add_edge(nw, ne).unwrap();
        g.add_edge(ne, se).unwrap();
        g.add_edge(se, sw).unwrap();
        g.add_edge(sw, nw).unwrap();
        g.add_edge(nw, se).unwrap(); //diagonal
        let l = g.add_label("A");
        let upper = g.face_at(lat_lon_to_unit(0.1, 0.1));
        let lower = g.face_at(lat_lon_to_unit(-0.1, -0.1));
        assert_ne!(upper, lower);
        g.set_face_label(upper, Some(l)).unwrap();
        g.set_face_label(lower, Some(l)).unwrap();
        let fs = features(&g, &labeled_only());
        assert_eq!(fs.len(), 1);
        let polys = multipolygon(&fs[0]);
        assert_eq!(polys.len(), 2, "the two halves stay separate polygons");
        for poly in &polys {
            assert_eq!(poly.len(), 1);
            assert_eq!(poly[0].len(), 4, "each half is a triangle, closed");
            assert!(closed_shoelace(&poly[0]) > 0.0);
            //the shared diagonal's endpoints appear in both polygons, vertex-for-vertex
            for v in [nw, se] {
                let [lon, lat] = project_deg(g.vertex_position(v));
                assert!(contains_position(&poly[0], lon, lat), "diagonal endpoint missing from a half");
            }
        }
    }

    #[test]
    fn a_hole_bridged_to_the_outer_ring_still_exports_as_a_hole() {
        //nested triangles whose rings are joined by a radial edge: the DCEL fuses the annulus boundary into one keyhole cycle, but the export must still produce a clean exterior plus a CW hole, with no bridges
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        add_triangle(&mut g, 0.0, 0.0, 0.05);
        //bridge the two apexes (lat 0.3 and lat 0.05, both at lon 0): a radial edge crossing nothing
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
        assert_eq!(
            g.faces[annulus].boundaries.len(),
            1,
            "the bridge fuses the annulus boundary into one cycle"
        );
        let l = g.add_label("A");
        g.set_face_label(annulus, Some(l)).unwrap();
        let fs = features(&g, &labeled_only());
        let rings = polygon(&fs[0]);
        assert_eq!(rings.len(), 2, "exterior plus hole, despite the keyhole cycle");
        assert_eq!(rings[0].len(), 4, "the outer triangle, closed, without the bridge");
        assert_eq!(rings[1].len(), 4, "the inner triangle, closed, without the bridge");
        assert!(closed_shoelace(&rings[0]) > 0.0);
        assert!(closed_shoelace(&rings[1]) < 0.0);
    }

    #[test]
    fn differently_labeled_inner_face_becomes_a_cw_hole() {
        //nested triangles; the annulus labeled, the inner disk not
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        add_triangle(&mut g, 0.0, 0.0, 0.05);
        label_face_at(&mut g, lat_lon_to_unit(0.1, 0.0), "annulus");
        let fs = features(&g, &labeled_only());
        assert_eq!(fs.len(), 1);
        let rings = polygon(&fs[0]);
        assert_eq!(rings.len(), 2, "an exterior plus one hole");
        assert!(closed_shoelace(&rings[0]) > 0.0, "exterior must be CCW");
        assert!(closed_shoelace(&rings[1]) < 0.0, "hole must be CW");
    }

    #[test]
    fn disjoint_faces_with_one_label_export_a_multipolygon() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.1);
        add_triangle(&mut g, 0.0, 1.0, 0.1);
        let l = g.add_label("A");
        let f1 = g.face_at(lat_lon_to_unit(0.0, 0.0));
        let f2 = g.face_at(lat_lon_to_unit(0.0, 1.0));
        g.set_face_label(f1, Some(l)).unwrap();
        g.set_face_label(f2, Some(l)).unwrap();
        let fs = features(&g, &labeled_only());
        assert_eq!(fs.len(), 1);
        let polys = multipolygon(&fs[0]);
        assert_eq!(polys.len(), 2, "two islands, one feature");
        for poly in &polys {
            assert_eq!(poly.len(), 1);
            assert!(closed_shoelace(&poly[0]) > 0.0);
        }
    }

    #[test]
    fn island_in_lake_in_country_nests_as_separate_polygons() {
        //country (big ring, labeled A) with a lake (middle ring, unlabeled) containing an island (small ring, labeled A)
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.5);
        add_triangle(&mut g, 0.0, 0.0, 0.2);
        add_triangle(&mut g, 0.0, 0.0, 0.05);
        let l = g.add_label("A");
        let country = g.face_at(lat_lon_to_unit(0.3, 0.0));
        let island = g.face_at(lat_lon_to_unit(0.0, 0.0));
        assert_ne!(country, island);
        g.set_face_label(country, Some(l)).unwrap();
        g.set_face_label(island, Some(l)).unwrap();
        let fs = features(&g, &labeled_only());
        assert_eq!(fs.len(), 1);
        let polys = multipolygon(&fs[0]);
        assert_eq!(polys.len(), 2, "country and island are separate components");
        let country_poly = polys.iter().find(|p| p.len() == 2).expect("the country has a lake hole");
        let island_poly = polys.iter().find(|p| p.len() == 1).expect("the island is a plain polygon");
        assert!(closed_shoelace(&country_poly[0]) > 0.0);
        assert!(closed_shoelace(&country_poly[1]) < 0.0, "the lake is a CW hole");
        assert!(closed_shoelace(&island_poly[0]) > 0.0);
    }

    #[test]
    fn filament_cycles_are_excluded_from_rings() {
        //a labeled triangle containing a dangling edge: the filament must not affect the exported ring
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        let a = g.add_vertex(lat_lon_to_unit(-0.02, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(0.02, 0.0));
        g.add_edge(a, b).unwrap();
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.1), "A");
        let fs = features(&g, &labeled_only());
        let rings = polygon(&fs[0]);
        assert_eq!(rings.len(), 1, "the dangling edge contributes no ring");
        assert_eq!(rings[0].len(), 4, "just the triangle corners, closed");
    }

    #[test]
    fn antimeridian_straddling_face_splits_into_two_pinned_polygons() {
        //a quad straddling the antimeridian at lat +-0.2 rad, lon +-(pi - 0.2) rad
        let mut g = Graph::new();
        let lon = PI - 0.2;
        let a = g.add_vertex(lat_lon_to_unit(0.2, lon));
        let b = g.add_vertex(lat_lon_to_unit(0.2, -lon));
        let c = g.add_vertex(lat_lon_to_unit(-0.2, -lon));
        let d = g.add_vertex(lat_lon_to_unit(-0.2, lon));
        g.add_edge(a, b).unwrap();
        g.add_edge(b, c).unwrap();
        g.add_edge(c, d).unwrap();
        g.add_edge(d, a).unwrap();
        label_face_at(&mut g, lat_lon_to_unit(0.0, PI), "A");
        let fs = features(&g, &labeled_only());
        assert_eq!(fs.len(), 1);
        let polys = multipolygon(&fs[0]);
        assert_eq!(polys.len(), 2, "the quad splits into an east and a west piece");
        for poly in &polys {
            assert_eq!(poly.len(), 1);
            let ring = &poly[0];
            assert!(closed_shoelace(ring) > 0.0, "each piece must be CCW");
            let pinned: Vec<&Position> = ring.iter().filter(|p| p[0].abs() == 180.0).collect();
            assert_eq!(pinned.len(), 3, "two crossings pinned at +-180, one repeated by closure");
            //the great-circle crossing latitude is the arc's apex, above the endpoints' 0.2 rad = 11.459 deg; a planar lon/lat interpolation would give exactly the endpoint latitude
            let top = pinned.iter().map(|p| p[1]).fold(f64::MIN, f64::max);
            assert!(
                top > 11.5 && top < 12.0,
                "crossing latitude {top} must be the great-circle apex, not interpolated"
            );
        }
    }

    #[test]
    fn antimeridian_cut_disabled_keeps_one_uncut_ring() {
        //the same antimeridian-straddling quad, but with cutting off: one polygon, no +-180 pins
        let mut g = Graph::new();
        let lon = PI - 0.2;
        let a = g.add_vertex(lat_lon_to_unit(0.2, lon));
        let b = g.add_vertex(lat_lon_to_unit(0.2, -lon));
        let c = g.add_vertex(lat_lon_to_unit(-0.2, -lon));
        let d = g.add_vertex(lat_lon_to_unit(-0.2, lon));
        g.add_edge(a, b).unwrap();
        g.add_edge(b, c).unwrap();
        g.add_edge(c, d).unwrap();
        g.add_edge(d, a).unwrap();
        label_face_at(&mut g, lat_lon_to_unit(0.0, PI), "A");
        let opts = GeoJsonExportOptions {
            common: CommonExportOptions {
                include_unlabeled: false,
                ..Default::default()
            },
            cut_antimeridian: false,
        };
        let fs = features(&g, &opts);
        assert_eq!(fs.len(), 1);
        let rings = polygon(&fs[0]);
        assert_eq!(rings.len(), 1, "uncut: a single ring, not split into two pieces");
        assert_eq!(rings[0].len(), 5, "the quad's four corners, closed");
        assert!(!rings[0].iter().any(|p| p[0].abs() == 180.0), "no antimeridian pins when cutting is off");
    }

    #[test]
    fn polar_cap_closes_across_the_pole_edge() {
        //a triangle of lat-1.2 vertices around the north pole; one edge crosses the antimeridian
        let mut g = Graph::new();
        let a = g.add_vertex(lat_lon_to_unit(1.2, 0.0));
        let b = g.add_vertex(lat_lon_to_unit(1.2, 2.0 * FRAC_PI_3));
        let c = g.add_vertex(lat_lon_to_unit(1.2, -2.0 * FRAC_PI_3));
        g.add_edge(a, b).unwrap();
        g.add_edge(b, c).unwrap();
        g.add_edge(c, a).unwrap();
        label_face_at(&mut g, lat_lon_to_unit(FRAC_PI_2, 0.0), "cap");
        let fs = features(&g, &labeled_only());
        assert_eq!(fs.len(), 1);
        let rings = polygon(&fs[0]);
        assert_eq!(rings.len(), 1);
        let ring = &rings[0];
        assert!(contains_position(ring, 180.0, 90.0), "the ring must walk across the pole edge");
        assert!(contains_position(ring, -180.0, 90.0));
        assert!(closed_shoelace(ring) > 0.0);
    }

    #[test]
    fn polar_band_stitches_two_rings_into_one_exterior() {
        //two pole-centered triangles at lat 0.8 and 1.2; the band between them is labeled. each of its two boundary rings crosses the antimeridian once; the two cut chains must stitch into a single exterior ring
        let mut g = Graph::new();
        for lat in [0.8, 1.2] {
            let a = g.add_vertex(lat_lon_to_unit(lat, 0.0));
            let b = g.add_vertex(lat_lon_to_unit(lat, 2.0 * FRAC_PI_3));
            let c = g.add_vertex(lat_lon_to_unit(lat, -2.0 * FRAC_PI_3));
            g.add_edge(a, b).unwrap();
            g.add_edge(b, c).unwrap();
            g.add_edge(c, a).unwrap();
        }
        label_face_at(&mut g, lat_lon_to_unit(1.25, FRAC_PI_3), "band");
        let fs = features(&g, &labeled_only());
        assert_eq!(fs.len(), 1);
        let rings = polygon(&fs[0]);
        assert_eq!(rings.len(), 1, "the band is a single ring, no holes");
        let ring = &rings[0];
        assert!(closed_shoelace(ring) > 0.0);
        assert!(!ring.iter().any(|p| p[1].abs() == 90.0), "the band contains no pole");
    }

    #[test]
    fn surrounding_label_gets_world_rectangle_exterior_with_island_hole() {
        //the exterior of a small triangle is labeled "ocean": it contains both poles and never crosses the antimeridian
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        label_face_at(&mut g, lat_lon_to_unit(0.0, PI), "ocean");
        let fs = features(&g, &labeled_only());
        assert_eq!(fs.len(), 1);
        let rings = polygon(&fs[0]);
        assert_eq!(rings.len(), 2, "the world rectangle plus the island hole");
        for (lon, lat) in [(-180.0, -90.0), (180.0, -90.0), (180.0, 90.0), (-180.0, 90.0)] {
            assert!(contains_position(&rings[0], lon, lat), "exterior must be the full-world rectangle");
        }
        assert!(closed_shoelace(&rings[0]) > 0.0);
        assert!(closed_shoelace(&rings[1]) < 0.0, "the island boundary is a CW hole");
    }

    #[test]
    fn whole_sphere_label_exports_the_world_rectangle() {
        let mut g = Graph::new();
        let f = g.faces.keys().next().unwrap();
        let l = g.add_label("all");
        g.set_face_label(f, Some(l)).unwrap();
        let fs = features(&g, &labeled_only());
        assert_eq!(fs.len(), 1);
        let rings = polygon(&fs[0]);
        assert_eq!(rings.len(), 1);
        assert_eq!(rings[0].len(), 5, "the world rectangle, closed");
    }

    #[test]
    fn densification_inserts_intermediate_points_only_when_enabled() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.0), "A");
        let plain = polygon(&features(&g, &labeled_only())[0]);
        let densified = polygon(
            &features(
                &g,
                &GeoJsonExportOptions {
                    common: CommonExportOptions {
                        densify_max_dev_rad: Some(1e-6),
                        include_unlabeled: false,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )[0],
        );
        assert_eq!(plain[0].len(), 4, "no extra points when densification is off");
        assert!(densified[0].len() > plain[0].len(), "densification must subdivide the arcs");
    }

    #[test]
    fn coordinate_precision_rounds_output() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.0), "A");
        let opts = GeoJsonExportOptions {
            common: CommonExportOptions {
                coordinate_precision: Some(2),
                include_unlabeled: false,
                ..Default::default()
            },
            ..Default::default()
        };
        let rings = polygon(&features(&g, &opts)[0]);
        for p in &rings[0] {
            for c in [p[0], p[1]] {
                assert_eq!(c, (c * 100.0).round() / 100.0, "coordinate must round to 2 decimal places");
            }
        }
    }

    #[test]
    fn label_property_key_is_configurable() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.0), "A");
        let opts = GeoJsonExportOptions {
            common: CommonExportOptions {
                label_property: "name".to_string(),
                include_unlabeled: false,
                ..Default::default()
            },
            ..Default::default()
        };
        let fs = features(&g, &opts);
        let props = fs[0].properties.as_ref().unwrap();
        assert_eq!(props["name"], "A");
        assert!(!props.contains_key("label"));
    }

    #[test]
    fn shared_border_between_two_labels_matches_vertex_for_vertex() {
        //two triangles sharing the edge b-c, labeled A and B: the shared border must appear identically in both rings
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
        let fs = features(&g, &labeled_only());
        assert_eq!(fs.len(), 2);
        assert_eq!(fs[0].properties.as_ref().unwrap()["label"], "A", "features are sorted by label name");
        let ring_a = polygon(&fs[0]).remove(0);
        let ring_b = polygon(&fs[1]).remove(0);
        for v in [b, c] {
            let [lon, lat] = project_deg(g.vertex_position(v));
            assert!(contains_position(&ring_a, lon, lat), "shared vertex missing from A");
            assert!(contains_position(&ring_b, lon, lat), "shared vertex missing from B");
        }
    }

    #[test]
    fn output_parses_as_valid_geojson() {
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        add_triangle(&mut g, 0.0, 0.0, 0.05);
        label_face_at(&mut g, lat_lon_to_unit(0.1, 0.0), "annulus");
        label_face_at(&mut g, lat_lon_to_unit(0.0, PI), "ocean");
        let text = export_geojson(&g, &labeled_only()).unwrap();
        let parsed: GeoJson = text.parse().unwrap();
        let GeoJson::FeatureCollection(fc) = parsed else {
            panic!("expected a FeatureCollection")
        };
        assert_eq!(fc.features.len(), 2);
    }

    #[test]
    fn unlabeled_faces_export_by_default_with_a_null_label() {
        //a labeled triangle leaves the surrounding face unlabeled: by default both export, the surrounding one with a null label
        let mut g = Graph::new();
        add_triangle(&mut g, 0.0, 0.0, 0.3);
        label_face_at(&mut g, lat_lon_to_unit(0.0, 0.0), "A");
        let fs = features(&g, &GeoJsonExportOptions::default());
        assert_eq!(fs.len(), 2, "the labeled triangle plus the surrounding unlabeled face");
        assert!(fs.iter().any(|f| f.properties.as_ref().unwrap()["label"] == "A"));
        assert!(
            fs.iter().any(|f| f.properties.as_ref().unwrap()["label"].is_null()),
            "the unlabeled face carries a null label"
        );
    }

    #[test]
    fn empty_graph_exports_the_whole_sphere_face_when_unlabeled_included() {
        //the lone whole-sphere face is unlabeled: by default it exports as the world rectangle
        let g = Graph::new();
        let fs = features(&g, &GeoJsonExportOptions::default());
        assert_eq!(fs.len(), 1, "the whole-sphere unlabeled face");
        assert!(fs[0].properties.as_ref().unwrap()["label"].is_null());
        let rings = polygon(&fs[0]);
        assert_eq!(rings[0].len(), 5, "the world rectangle, closed");
    }
}
