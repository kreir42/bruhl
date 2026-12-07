//GeoJSON and TopoJSON into a MapBuilder. every connected piece of a feature's polygons becomes an area, named by the feature's value in a chosen field
//points with equal coordinates become one vertex, and consecutive points one great-circle edge, so the arcs between points are bruhl's edges exactly: globe_tiler's TopoJSON, exported with spherical winding and without densifying, precision limits or quantization, comes back as it was drawn
//within one feature, a stretch walked once each way is a seam rather than a border: the cuts GeoJSON makes at the antimeridian and the poles, or a border between two faces merged under one label. it is removed and the pieces either side of it become one area
use anyhow::{Context, Result, bail};
use bruhl::{__private::geo::lat_lon_to_unit, Area, DEFAULT_EPSILON, Edge, EdgeId, MapBuilder, Vertex, VertexId, is_valid_id};
use glam::DVec3;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};

type Cycles = Vec<Vec<(EdgeId, bool)>>; //an area's cycles, as MapBuilder takes them

pub const DEFAULT_FIELD: &str = "label"; //the property globe_tiler's exports carry each face's label in
const NOTE_EXAMPLES: usize = 5; //how many cases a note spells out before summing up the rest

#[derive(Clone, Debug)]
pub struct ImportOptions {
    pub field: String, //the property (or, for "id", also the feature's id member) whose value becomes the id
    pub slugify: bool, //turn a value that isn't a valid id into one ("Île-de-France" -> "ile-de-france") rather than leave its areas without an id
    pub epsilon: f64,  //radians: the new map's minimum feature size (MapBuilder::epsilon); no two of its features may come closer
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self {
            field: DEFAULT_FIELD.to_owned(),
            slugify: false,
            epsilon: DEFAULT_EPSILON,
        }
    }
}

pub struct Imported {
    pub builder: MapBuilder,          //tags are the dense ids; ids filled in where the field gave a usable one
    pub sources: Vec<Option<String>>, //per area, its feature's value in the field, as read
    pub notes: Vec<String>,           //what the import skipped, changed or merged, for the user to check
}

type Ring = Vec<[f64; 2]>; //(lon, lat) degrees, open: the closing point is dropped

//one feature as read: its value in the field and its polygons, each an exterior ring and its holes
struct Feature {
    value: Option<String>,
    polygons: Vec<Vec<Ring>>,
}

pub fn import(data: &[u8], opts: &ImportOptions) -> Result<Imported> {
    let json: Value = serde_json::from_slice(data).context("the file isn't JSON")?;
    let mut notes = Vec::new();
    let features = match json.get("type").and_then(Value::as_str) {
        Some("Topology") => topojson_features(&json, &opts.field, &mut notes)?,
        Some(_) => geojson_features(&json, &opts.field, &mut notes)?,
        None => bail!("the file is neither GeoJSON nor TopoJSON: it has no \"type\""),
    };
    if features.iter().all(|f| f.polygons.is_empty()) {
        bail!("the file has no polygons to import");
    }
    let mut topo = Topology::default();
    let mut pieces: Vec<(usize, Cycles)> = Vec::new(); //(feature, cycles) per area
    let mut seamed = 0;
    for (fi, feature) in features.iter().enumerate() {
        let built = topo
            .feature_pieces(feature)
            .with_context(|| format!("feature {}{}", fi + 1, describe(&feature.value)))?;
        seamed += usize::from(built.seamed);
        pieces.extend(built.pieces.into_iter().map(|cycles| (fi, cycles)));
    }
    //an area bounded by nothing is the whole sphere, which only a lone area can be: anything else bounded by nothing was a sliver whose rings retraced themselves
    if pieces.len() > 1 {
        let before = pieces.len();
        pieces.retain(|(_, cycles)| !cycles.is_empty());
        if pieces.len() < before {
            notes.push(format!(
                "{} polygon(s) enclosed nothing, retracing their own rings, and were skipped",
                before - pieces.len()
            ));
        }
    }
    if seamed > 0 {
        notes.push(format!(
            "{seamed} feature(s) had seams, stretches walked once each way such as antimeridian or pole cuts; they were removed, joining the pieces either side"
        ));
    }
    check_sides(&pieces, &features)?;
    let ids = assign_ids(&features, opts, &mut notes);
    let (vertices, edges) = topo.into_used();
    let builder = MapBuilder {
        epsilon: opts.epsilon,
        vertices,
        edges,
        areas: pieces
            .iter()
            .enumerate()
            .map(|(a, (fi, cycles))| Area {
                cycles: cycles.clone(),
                tag: a as u64,
                id: ids[*fi].clone(),
            })
            .collect(),
    };
    builder.validate().context("the imported map isn't valid")?;
    let sources = pieces.iter().map(|(fi, _)| features[*fi].value.clone()).collect();
    Ok(Imported { builder, sources, notes })
}

//" (\"value\")", or nothing for a feature without one, to name a feature in a message
fn describe(value: &Option<String>) -> String {
    value.as_ref().map_or(String::new(), |v| format!(" ({v:?})"))
}

//a feature's value in the field: a string as is, a number or boolean as written; the feature's id member stands in for a missing "id" property. an empty string counts as no value
fn field_value(properties: Option<&Value>, id_member: Option<&Value>, field: &str) -> Option<String> {
    let value = properties.and_then(|p| p.get(field)).or(if field == "id" { id_member } else { None })?;
    let text = match value {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        _ => return None,
    };
    (!text.is_empty()).then_some(text)
}

//"Île-de-France" -> "ile-de-france", "Côte d'Ivoire" -> "cote_d_ivoire": transliterated to ASCII, lowercased, every run of anything but letters, digits and '-' made one '_', none at the ends. None when nothing is left
pub fn slugify(value: &str) -> Option<String> {
    let mut slug = String::new();
    for c in deunicode::deunicode(value).chars() {
        if c.is_ascii_alphanumeric() || c == '-' {
            slug.push(c.to_ascii_lowercase());
        } else if !slug.is_empty() && !slug.ends_with('_') {
            slug.push('_');
        }
    }
    let slug = slug.trim_end_matches('_');
    (!slug.is_empty()).then(|| slug.to_owned())
}

//each feature's id from its value, noting the values slugified, the ones left without an id, and slugs that merged different values
fn assign_ids(features: &[Feature], opts: &ImportOptions, notes: &mut Vec<String>) -> Vec<Option<String>> {
    let mut slugged: BTreeMap<String, BTreeSet<&str>> = BTreeMap::new(); //per slug, the different values that became it
    let mut invalid: BTreeSet<&str> = BTreeSet::new();
    let mut unnamed = 0;
    let ids = features
        .iter()
        .map(|f| match f.value.as_deref() {
            None => {
                unnamed += usize::from(!f.polygons.is_empty());
                None
            }
            Some(v) if is_valid_id(v) => Some(v.to_owned()),
            Some(v) => match slugify(v).filter(|_| opts.slugify) {
                Some(slug) => {
                    slugged.entry(slug.clone()).or_default().insert(v);
                    Some(slug)
                }
                None => {
                    invalid.insert(v);
                    None
                }
            },
        })
        .collect();
    let field = &opts.field;
    if unnamed > 0 {
        notes.push(format!("{unnamed} feature(s) have no {field:?} value, so their areas have no id"));
    }
    if !invalid.is_empty() {
        notes.push(format!(
            "{} value(s) aren't valid ids, so their areas have no id (import with \"Slugify\" to convert them): {}",
            invalid.len(),
            examples(invalid.iter().map(|v| format!("{v:?}")))
        ));
    }
    if !slugged.is_empty() {
        let changes = slugged
            .iter()
            .flat_map(|(slug, values)| values.iter().map(move |v| format!("{v:?} -> {slug}")));
        notes.push(format!("{} value(s) were slugified: {}", changes.clone().count(), examples(changes)));
    }
    let merged: Vec<String> = slugged
        .iter()
        .filter(|(_, values)| values.len() > 1)
        .map(|(slug, values)| format!("{slug} ({})", values.iter().map(|v| format!("{v:?}")).collect::<Vec<_>>().join(", ")))
        .collect();
    if !merged.is_empty() {
        notes.push(format!(
            "different values slugified to the same id, so their areas now share it: {}",
            examples(merged.into_iter())
        ));
    }
    ids
}

//the first few items, then how many more
fn examples(items: impl Iterator<Item = String>) -> String {
    let items: Vec<String> = items.collect();
    let shown = items.iter().take(NOTE_EXAMPLES).cloned().collect::<Vec<_>>().join(", ");
    match items.len().saturating_sub(NOTE_EXAMPLES) {
        0 => shown,
        more => format!("{shown} and {more} more"),
    }
}

//two areas walking an edge the same way both claim its left side: one of them is inside out. that's what a winding read on the flat map gives a face containing a pole, crossing the antimeridian or wrapping most of the sphere
fn check_sides(pieces: &[(usize, Cycles)], features: &[Feature]) -> Result<()> {
    let mut owner: HashMap<(EdgeId, bool), usize> = HashMap::new();
    let mut clashes: BTreeSet<(usize, usize)> = BTreeSet::new(); //feature pairs
    for (fi, cycles) in pieces {
        for &directed in cycles.iter().flatten() {
            match owner.get(&directed) {
                Some(&other) if other != *fi => {
                    clashes.insert((other.min(*fi), other.max(*fi)));
                }
                _ => {
                    owner.insert(directed, *fi);
                }
            }
        }
    }
    if clashes.is_empty() {
        return Ok(());
    }
    let pairs = clashes.iter().map(|&(a, b)| {
        let name = |f: usize| format!("feature {}{}", f + 1, describe(&features[f].value));
        format!("{} and {}", name(a), name(b))
    });
    bail!(
        "areas overlap: {}. each pair runs along a border in the same direction, so one of the two is inside out. \
         a winding read on the flat map does this to a face containing a pole, crossing the antimeridian or wrapping most of the sphere: \
         export TopoJSON from globe_tiler with \"Keep spherical winding\"",
        examples(pairs)
    )
}

//the vertices and edges shared by every feature: equal coordinates are one vertex, and one edge joins two vertices whichever way it is walked
#[derive(Default)]
struct Topology {
    positions: Vec<DVec3>,
    vertex_of: HashMap<(u64, u64), u32>, //per canonical (lat, lon) bit pattern
    edges: Vec<Edge>,
    edge_of: HashMap<(u32, u32), EdgeId>, //per sorted vertex pair
}

//a directed stretch between two vertices of one ring
#[derive(Clone, Copy)]
struct Segment {
    from: u32,
    to: u32,
    polygon: usize,
    next: usize, //the segment after it in its ring
}

struct FeaturePieces {
    pieces: Vec<Cycles>, //per area, its cycles
    seamed: bool,        //whether any seam was removed
}

impl Topology {
    //the vertex at (lon, lat) degrees. the poles are one point whatever the longitude, and longitude 180 is -180
    fn vertex(&mut self, [lon, lat]: [f64; 2]) -> Result<u32> {
        if !lon.is_finite() || !lat.is_finite() || lat.abs() > 90.0 {
            bail!("({lon}, {lat}) is not a longitude and latitude");
        }
        let (lat, lon) = if lat.abs() == 90.0 {
            (lat, 0.0)
        } else {
            (lat, (lon + 180.0).rem_euclid(360.0) - 180.0)
        };
        let key = ((lat + 0.0).to_bits(), (lon + 0.0).to_bits()); //+ 0.0 turns -0.0 into 0.0
        if let Some(&v) = self.vertex_of.get(&key) {
            return Ok(v);
        }
        let v = self.positions.len() as u32;
        self.positions.push(lat_lon_to_unit(lat.to_radians(), lon.to_radians()));
        self.vertex_of.insert(key, v);
        Ok(v)
    }

    //the vertices some edge uses, renumbered densely, and the edges on them. the points inside a removed seam (an antimeridian cut's, or the pole a rectangle's top collapses into) are left out, rather than stay behind as stray vertices
    fn into_used(self) -> (Vec<Vertex>, Vec<Edge>) {
        let mut index = vec![u32::MAX; self.positions.len()];
        let mut vertices = Vec::new();
        let mut renumber = |v: VertexId| {
            let i = &mut index[v.index()];
            if *i == u32::MAX {
                *i = vertices.len() as u32;
                vertices.push(Vertex {
                    pos: self.positions[v.index()].into(),
                    tag: *i as u64,
                });
            }
            VertexId(*i)
        };
        let edges = self
            .edges
            .into_iter()
            .map(|e| Edge {
                v0: renumber(e.v0),
                v1: renumber(e.v1),
                ..e
            })
            .collect();
        (vertices, edges)
    }

    //the edge between two distinct vertices and whether from -> to walks it backwards
    fn edge(&mut self, from: u32, to: u32) -> (EdgeId, bool) {
        let (v0, v1) = (from.min(to), from.max(to));
        let next = EdgeId(self.edges.len() as u32);
        let id = *self.edge_of.entry((v0, v1)).or_insert(next);
        if id == next {
            self.edges.push(Edge {
                v0: VertexId(v0),
                v1: VertexId(v1),
                tag: next.0 as u64,
            });
        }
        (id, from != v0)
    }

    //a feature's areas: its rings as segments, seams removed, the rest chained back into cycles, grouped into connected pieces. polygons joined by a seam are one piece
    fn feature_pieces(&mut self, feature: &Feature) -> Result<FeaturePieces> {
        let mut segments: Vec<Segment> = Vec::new();
        for (polygon, rings) in feature.polygons.iter().enumerate() {
            for ring in rings {
                let mut vertices: Vec<u32> = Vec::with_capacity(ring.len());
                for &p in ring {
                    let v = self.vertex(p)?;
                    if vertices.last() != Some(&v) {
                        vertices.push(v);
                    }
                }
                while vertices.len() > 1 && vertices.first() == vertices.last() {
                    vertices.pop();
                }
                if vertices.len() < 2 {
                    continue; //collapsed to a point, as a ring along a pole's latitude does
                }
                let first = segments.len();
                let n = vertices.len();
                segments.extend((0..n).map(|i| Segment {
                    from: vertices[i],
                    to: vertices[(i + 1) % n],
                    polygon,
                    next: first + (i + 1) % n,
                }));
            }
        }
        //cancel each stretch walked both ways, joining the polygons on either side
        let mut by_direction: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
        for (i, s) in segments.iter().enumerate() {
            by_direction.entry((s.from, s.to)).or_default().push(i);
        }
        let mut alive = vec![true; segments.len()];
        let mut joined = UnionFind::new(feature.polygons.len());
        let mut seamed = false;
        for (&(from, to), forward) in &by_direction {
            if from > to {
                continue; //each pair once, from its forward side
            }
            let Some(backward) = by_direction.get(&(to, from)) else { continue };
            for (&f, &b) in forward.iter().zip(backward) {
                alive[f] = false;
                alive[b] = false;
                joined.union(segments[f].polygon, segments[b].polygon);
                seamed = true;
            }
        }
        //chain what's left into cycles, following each ring's own order where it survives
        let mut outgoing: HashMap<u32, Vec<usize>> = HashMap::new();
        for (i, s) in segments.iter().enumerate() {
            if alive[i] {
                outgoing.entry(s.from).or_default().push(i);
            }
        }
        let mut used = vec![false; segments.len()];
        let mut by_piece: BTreeMap<usize, Cycles> = BTreeMap::new();
        for start in 0..segments.len() {
            if !alive[start] || used[start] {
                continue;
            }
            let mut cycle = Vec::new();
            let mut s = start;
            loop {
                used[s] = true;
                cycle.push(s);
                let at = segments[s].to;
                if at == segments[start].from {
                    break;
                }
                let successor = segments[s].next;
                let next = if alive[successor] && !used[successor] {
                    Some(successor)
                } else {
                    outgoing.get(&at).and_then(|out| out.iter().copied().find(|&t| !used[t]))
                };
                let Some(next) = next else {
                    bail!("a ring doesn't close");
                };
                s = next;
            }
            for &i in &cycle {
                let (a, b) = (self.positions[segments[i].from as usize], self.positions[segments[i].to as usize]);
                if a.cross(b).length_squared() <= f64::EPSILON * f64::EPSILON {
                    bail!("two consecutive points are antipodal, so no single great-circle arc joins them");
                }
            }
            let cycle = cycle.iter().map(|&i| self.edge(segments[i].from, segments[i].to)).collect();
            by_piece.entry(joined.find(segments[start].polygon)).or_default().push(cycle);
        }
        //a piece whose every ring was a seam (the whole sphere, cut into a rectangle) is an area bounded by nothing. a polygon with no segments at all collapsed to a point and is no piece
        let roots: BTreeSet<usize> = segments
            .iter()
            .map(|s| s.polygon)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|p| joined.find(p))
            .collect();
        let pieces = roots.into_iter().map(|r| by_piece.remove(&r).unwrap_or_default()).collect();
        Ok(FeaturePieces { pieces, seamed })
    }
}

struct UnionFind(Vec<usize>);

impl UnionFind {
    fn new(n: usize) -> Self {
        Self((0..n).collect())
    }

    fn find(&mut self, mut i: usize) -> usize {
        while self.0[i] != i {
            self.0[i] = self.0[self.0[i]];
            i = self.0[i];
        }
        i
    }

    fn union(&mut self, a: usize, b: usize) {
        let (a, b) = (self.find(a), self.find(b));
        self.0[a.max(b)] = a.min(b);
    }
}

//signed area of an open (lon, lat) ring on the flat map; positive means counterclockwise
fn shoelace(ring: &Ring) -> f64 {
    (0..ring.len())
        .map(|i| {
            let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
            a[0] * b[1] - b[0] * a[1]
        })
        .sum()
}

//the first two numbers of an array: a position's longitude and latitude, a quantized arc's integer step, a transform's scale or translate
fn xy(value: &Value) -> Option<[f64; 2]> {
    let v = value.as_array()?;
    Some([v.first()?.as_f64()?, v.get(1)?.as_f64()?])
}

//a position list as (x, y) pairs
fn positions(value: &Value) -> Result<Vec<[f64; 2]>> {
    value
        .as_array()
        .context("a ring or arc isn't an array of positions")?
        .iter()
        .map(|p| xy(p).context("a position isn't two numbers"))
        .collect()
}

//a closed position list as an open ring
fn open(mut ring: Ring) -> Ring {
    if ring.len() > 1 && ring.first() == ring.last() {
        ring.pop();
    }
    ring
}

fn geojson_features(json: &Value, field: &str, notes: &mut Vec<String>) -> Result<Vec<Feature>> {
    let mut features = Vec::new();
    let mut skipped = 0;
    let mut feature = |f: &Value, skipped: &mut usize| -> Result<()> {
        let mut polygons = Vec::new();
        if let Some(geometry) = f.get("geometry").filter(|g| !g.is_null()) {
            geojson_polygons(geometry, &mut polygons, skipped)?;
        }
        features.push(Feature {
            value: field_value(f.get("properties"), f.get("id"), field),
            polygons,
        });
        Ok(())
    };
    match json.get("type").and_then(Value::as_str) {
        Some("FeatureCollection") => {
            for f in json
                .get("features")
                .and_then(Value::as_array)
                .context("a FeatureCollection without features")?
            {
                feature(f, &mut skipped)?;
            }
        }
        Some("Feature") => feature(json, &mut skipped)?,
        _ => {
            let mut polygons = Vec::new();
            geojson_polygons(json, &mut polygons, &mut skipped)?;
            features.push(Feature { value: None, polygons });
        }
    }
    if skipped > 0 {
        notes.push(format!("{skipped} geometries that aren't polygons were skipped"));
    }
    notes.push(
        "GeoJSON rings are read with the exterior counterclockwise and holes clockwise on the flat map, as the spec has them: \
         check areas containing a pole or covering most of the sphere"
            .to_owned(),
    );
    Ok(features)
}

//a geometry's polygons, each rewound as GeoJSON specifies: exterior counterclockwise, holes clockwise
fn geojson_polygons(geometry: &Value, out: &mut Vec<Vec<Ring>>, skipped: &mut usize) -> Result<()> {
    let coordinates = || geometry.get("coordinates").context("a geometry without coordinates");
    let polygon = |rings: &Value| -> Result<Vec<Ring>> {
        let mut rings: Vec<Ring> = rings
            .as_array()
            .context("a polygon isn't an array of rings")?
            .iter()
            .map(|r| positions(r).map(open))
            .collect::<Result<_>>()?;
        for (i, ring) in rings.iter_mut().enumerate() {
            if (shoelace(ring) > 0.0) != (i == 0) {
                ring.reverse();
            }
        }
        Ok(rings)
    };
    match geometry.get("type").and_then(Value::as_str) {
        Some("Polygon") => out.push(polygon(coordinates()?)?),
        Some("MultiPolygon") => {
            for p in coordinates()?.as_array().context("a MultiPolygon isn't an array of polygons")? {
                out.push(polygon(p)?);
            }
        }
        Some("GeometryCollection") => {
            for g in geometry
                .get("geometries")
                .and_then(Value::as_array)
                .context("a GeometryCollection without geometries")?
            {
                geojson_polygons(g, out, skipped)?;
            }
        }
        _ => *skipped += 1,
    }
    Ok(())
}

//the arcs of a topology as (lon, lat) positions, decoding a quantized topology's delta-encoded steps
fn topojson_arcs(json: &Value) -> Result<Vec<Vec<[f64; 2]>>> {
    let transform = match json.get("transform") {
        None => None,
        Some(t) => {
            let pair = |key: &str| t.get(key).and_then(xy).with_context(|| format!("a transform's {key} isn't two numbers"));
            Some((pair("scale")?, pair("translate")?))
        }
    };
    json.get("arcs")
        .and_then(Value::as_array)
        .context("a Topology without arcs")?
        .iter()
        .map(|arc| {
            let mut points = positions(arc)?;
            if let Some((scale, translate)) = transform {
                let mut at = [0.0, 0.0];
                for p in &mut points {
                    at = [at[0] + p[0], at[1] + p[1]];
                    *p = [at[0] * scale[0] + translate[0], at[1] * scale[1] + translate[1]];
                }
            }
            Ok(points)
        })
        .collect()
}

fn topojson_features(json: &Value, field: &str, notes: &mut Vec<String>) -> Result<Vec<Feature>> {
    let arcs = topojson_arcs(json)?;
    let objects = json.get("objects").and_then(Value::as_object).context("a Topology without objects")?;
    let mut features = Vec::new();
    let mut skipped = 0;
    for object in objects.values() {
        topojson_geometry(object, &arcs, field, &mut features, &mut skipped)?;
    }
    if skipped > 0 {
        notes.push(format!("{skipped} geometries that aren't polygons were skipped"));
    }
    Ok(features)
}

//a geometry as a feature, or a collection's members as features each
fn topojson_geometry(geometry: &Value, arcs: &[Vec<[f64; 2]>], field: &str, out: &mut Vec<Feature>, skipped: &mut usize) -> Result<()> {
    let arc_refs = || geometry.get("arcs").context("a geometry without arcs");
    let polygon = |rings: &Value| -> Result<Vec<Ring>> {
        rings
            .as_array()
            .context("a polygon isn't an array of rings")?
            .iter()
            .map(|ring| topojson_ring(ring, arcs))
            .collect()
    };
    let polygons = match geometry.get("type").and_then(Value::as_str) {
        Some("GeometryCollection") => {
            for g in geometry
                .get("geometries")
                .and_then(Value::as_array)
                .context("a GeometryCollection without geometries")?
            {
                topojson_geometry(g, arcs, field, out, skipped)?;
            }
            return Ok(());
        }
        Some("Polygon") => vec![polygon(arc_refs()?)?],
        Some("MultiPolygon") => arc_refs()?
            .as_array()
            .context("a MultiPolygon isn't an array of polygons")?
            .iter()
            .map(polygon)
            .collect::<Result<_>>()?,
        _ => {
            *skipped += 1;
            return Ok(());
        }
    };
    out.push(Feature {
        value: field_value(geometry.get("properties"), geometry.get("id"), field),
        polygons,
    });
    Ok(())
}

//a ring of arc references as an open ring of positions: each arc forward, or reversed for a one's-complement index, joined at their shared ends
fn topojson_ring(refs: &Value, arcs: &[Vec<[f64; 2]>]) -> Result<Ring> {
    let mut ring: Ring = Vec::new();
    for r in refs.as_array().context("a ring isn't an array of arc indices")? {
        let r = r.as_i64().context("an arc index isn't an integer")?;
        let (index, reversed) = if r < 0 { (!r, true) } else { (r, false) };
        let arc = arcs.get(index as usize).with_context(|| format!("arc {index} doesn't exist"))?;
        let mut points: Vec<[f64; 2]> = arc.clone();
        if reversed {
            points.reverse();
        }
        let skip = usize::from(!ring.is_empty());
        ring.extend(points.into_iter().skip(skip));
    }
    Ok(open(ring))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bruhl::Map;

    fn options(field: &str, slugify: bool) -> ImportOptions {
        ImportOptions {
            field: field.to_owned(),
            slugify,
            ..ImportOptions::default()
        }
    }

    fn map_of(json: &str, opts: &ImportOptions) -> (Map, Imported) {
        let imported = import(json.as_bytes(), opts).unwrap();
        (imported.builder.clone().build(), imported)
    }

    //the id of the area at (lat, lon) degrees, or "-" for one without, or None off every area
    fn id_at(m: &Map, lat: f64, lon: f64) -> Option<String> {
        let a = m.area_at(bruhl::Point::from_lat_lon(lat.to_radians(), lon.to_radians()), 1e-6)?;
        Some(m.area_id(a).unwrap_or("-").to_owned())
    }

    //a triangle and the rest of the sphere, both ways round: spherical winding gives each side of the arc to one of them
    const COMPLEMENT: &str = r#"{"type":"Topology","objects":{"faces":{"type":"GeometryCollection","geometries":[
        {"type":"Polygon","arcs":[[0]],"properties":{"label":"A"}},
        {"type":"Polygon","arcs":[[-1]],"properties":{"label":"ocean"}}]}},
        "arcs":[[[0,5.73],[-5.16,-2.86],[5.16,-2.86],[0,5.73]]]}"#;

    #[test]
    fn spherical_topojson_tells_a_face_from_its_complement() {
        let (m, imported) = map_of(COMPLEMENT, &ImportOptions::default());
        assert_eq!(m.area_count(), 2);
        assert_eq!(id_at(&m, 0.0, 0.0).as_deref(), Some("A"));
        assert_eq!(id_at(&m, 0.0, 180.0).as_deref(), Some("ocean"));
        assert_eq!(id_at(&m, 90.0, 0.0).as_deref(), Some("ocean"));
        assert_eq!(m.edges().len(), 3, "the arc's three edges, shared");
        assert!(imported.notes.is_empty(), "{:?}", imported.notes);
    }

    #[test]
    fn flat_winding_that_loses_a_side_is_an_error_naming_the_fix() {
        let flat = COMPLEMENT.replace("[[-1]]", "[[0]]");
        let err = import(flat.as_bytes(), &ImportOptions::default()).err().unwrap();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("\"A\"") && msg.contains("\"ocean\"") && msg.contains("Keep spherical winding"),
            "{msg}"
        );
    }

    //a quantized topology decodes its delta-encoded arcs through the transform
    #[test]
    fn quantized_topojson_decodes_through_its_transform() {
        let quantized = r#"{"type":"Topology","transform":{"scale":[0.5,0.5],"translate":[-10,-10]},
            "objects":{"o":{"type":"Polygon","arcs":[[0]],"properties":{"label":"q"}}},
            "arcs":[[[20,20],[10,0],[-10,10],[0,-10]]]}"#;
        let (m, _) = map_of(quantized, &ImportOptions::default());
        assert_eq!(id_at(&m, 2.0, 2.0).as_deref(), Some("q"), "the square from (0,0) to (5,5) degrees");
        assert_eq!(id_at(&m, 7.0, 2.0), None);
    }

    //a feature crossing the antimeridian, cut into two polygons as GeoJSON wants it, is one area again
    #[test]
    fn geojson_antimeridian_seams_are_removed() {
        let json = r#"{"type":"FeatureCollection","features":[{"type":"Feature","properties":{"label":"fiji"},"geometry":{"type":"MultiPolygon","coordinates":[
            [[[170,-10],[180,-10],[180,0],[180,10],[170,10],[170,-10]]],
            [[[-180,-10],[-170,-10],[-170,10],[-180,10],[-180,0],[-180,-10]]]]}}]}"#;
        let (m, imported) = map_of(json, &ImportOptions::default());
        assert_eq!(m.area_count(), 1, "one piece once the seam is gone");
        assert_eq!(imported.builder.vertices.len(), 6, "the seam's middle point went with it");
        for lon in [175.0, 180.0, -175.0] {
            assert_eq!(id_at(&m, 0.0, lon).as_deref(), Some("fiji"), "lon {lon}");
        }
        assert_eq!(id_at(&m, 0.0, 0.0), None);
        assert!(imported.notes.iter().any(|n| n.contains("seams")), "{:?}", imported.notes);
    }

    //the sea around an island, as GeoJSON writes a face containing both poles: the whole map's rectangle with the island as a hole. the rectangle's sides are seams and its top and bottom collapse into the poles, leaving the island's ring
    #[test]
    fn geojson_world_rectangle_becomes_everything_but_its_holes() {
        let json = r#"{"type":"FeatureCollection","features":[
            {"type":"Feature","properties":{"label":"sea"},"geometry":{"type":"Polygon","coordinates":[
                [[-180,-90],[180,-90],[180,90],[-180,90],[-180,-90]],
                [[0,10],[-10,-5],[10,-5],[0,10]]]}},
            {"type":"Feature","properties":{"label":"island"},"geometry":{"type":"Polygon","coordinates":[
                [[0,10],[-10,-5],[10,-5],[0,10]]]}}]}"#;
        let (m, _) = map_of(json, &ImportOptions::default());
        assert_eq!(id_at(&m, 0.0, 0.0).as_deref(), Some("island"));
        for (lat, lon) in [(90.0, 0.0), (-90.0, 0.0), (0.0, 180.0), (40.0, -100.0)] {
            assert_eq!(id_at(&m, lat, lon).as_deref(), Some("sea"), "({lat}, {lon})");
        }
    }

    const NAMES: &str = r#"{"type":"FeatureCollection","features":[
        {"type":"Feature","id":7,"properties":{"label":"Île-de-France"},"geometry":{"type":"Polygon","coordinates":[[[0,0],[2,0],[2,2],[0,0]]]}},
        {"type":"Feature","id":"b","properties":{"label":"Ile de France"},"geometry":{"type":"Polygon","coordinates":[[[10,0],[12,0],[12,2],[10,0]]]}},
        {"type":"Feature","properties":{"label":"FRA"},"geometry":{"type":"Polygon","coordinates":[[[20,0],[22,0],[22,2],[20,0]]]}},
        {"type":"Feature","properties":{"label":"FRA"},"geometry":{"type":"Polygon","coordinates":[[[30,0],[32,0],[32,2],[30,0]]]}},
        {"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":[[[40,0],[42,0],[42,2],[40,0]]]}}]}"#;

    #[test]
    fn values_that_arent_ids_are_left_out_and_noted_unless_slugified() {
        let plain = import(NAMES.as_bytes(), &ImportOptions::default()).unwrap();
        let ids: Vec<Option<&str>> = plain.builder.areas.iter().map(|a| a.id.as_deref()).collect();
        assert_eq!(ids, [None, None, Some("FRA"), Some("FRA"), None], "a shared value is a shared id");
        assert_eq!(plain.sources[0].as_deref(), Some("Île-de-France"));
        assert!(
            plain
                .notes
                .iter()
                .any(|n| n.contains("aren't valid ids") && n.contains("\"Île-de-France\"")),
            "{:?}",
            plain.notes
        );
        assert!(
            plain.notes.iter().any(|n| n.contains("1 feature(s) have no \"label\" value")),
            "{:?}",
            plain.notes
        );

        let slugged = import(NAMES.as_bytes(), &options("label", true)).unwrap();
        let ids: Vec<Option<&str>> = slugged.builder.areas.iter().map(|a| a.id.as_deref()).collect();
        assert_eq!(ids, [Some("ile-de-france"), Some("ile_de_france"), Some("FRA"), Some("FRA"), None]);
        assert!(
            slugged.notes.iter().any(|n| n.contains("2 value(s) were slugified")),
            "{:?}",
            slugged.notes
        );
    }

    //different values that slugify alike end up sharing an id, which the import says
    #[test]
    fn values_merged_by_slugifying_are_noted() {
        let json = NAMES.replace("Ile de France", "ÎLE-DE-FRANCE");
        let slugged = import(json.as_bytes(), &options("label", true)).unwrap();
        assert_eq!(slugged.builder.areas[1].id.as_deref(), Some("ile-de-france"));
        assert!(
            slugged.notes.iter().any(|n| n.contains("share it") && n.contains("ile-de-france")),
            "{:?}",
            slugged.notes
        );
    }

    //"id" reads the feature's id member when no property has it; numbers are written out
    #[test]
    fn the_id_field_falls_back_to_the_id_member() {
        let imported = import(NAMES.as_bytes(), &options("id", false)).unwrap();
        let ids: Vec<Option<&str>> = imported.builder.areas.iter().map(|a| a.id.as_deref()).collect();
        assert_eq!(ids, [Some("7"), Some("b"), None, None, None]);
    }

    #[test]
    fn slugify_transliterates_and_joins_with_underscores() {
        assert_eq!(slugify("Côte d'Ivoire").as_deref(), Some("cote_d_ivoire"));
        assert_eq!(slugify("Île-de-France").as_deref(), Some("ile-de-france"));
        assert_eq!(slugify("  São Tomé & Príncipe ").as_deref(), Some("sao_tome_principe"));
        assert_eq!(slugify("Straße").as_deref(), Some("strasse"));
        assert_eq!(slugify("Москва").as_deref(), Some("moskva"));
        assert_eq!(slugify("!!").as_deref(), None);
    }

    #[test]
    fn files_that_arent_maps_are_errors() {
        for (json, want) in [
            ("not json", "isn't JSON"),
            ("{}", "no \"type\""),
            (r#"{"type":"FeatureCollection","features":[]}"#, "no polygons"),
            (
                r#"{"type":"Topology","objects":{"o":{"type":"Polygon","arcs":[[3]]}},"arcs":[]}"#,
                "arc 3 doesn't exist",
            ),
        ] {
            let err = format!("{:#}", import(json.as_bytes(), &ImportOptions::default()).err().unwrap());
            assert!(err.contains(want), "{json}: {err}");
        }
    }
}
