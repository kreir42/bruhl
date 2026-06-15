//per-fragment face fill: shade the real sphere surface, tinting fragments that lie inside a coloured polyarea
//membership uses point-in-spherical-polygon on the raw boundary vertices as great-circle arcs, so edges are exact and no densification is needed
//one instance per coloured face: its proxy (a sphere-cap fan on the globe, a lon/lat quad on the flat map) bounds where the membership test runs. faces partition the sphere, so a fragment passes at most one instance and the blend order is irrelevant

const EPS: f32 = 1e-10;   //degeneracy guard: an absolute floor on squared lengths for O(1) quantities, and a relative sin^2 floor where lengths scale with the feature size
const CAP_MARGIN: f32 = 0.02; //angular slack on a cap's proxy so the fan's straight chords still cover the cap rim
const GLOBE_FULL: u32 = 1u; //instance flag: cap too large (or whole-sphere face) -> use the full silhouette disk on the globe
const FLAT_FULL: u32 = 2u;  //instance flag: face wraps the antimeridian / a pole (or is whole-sphere) -> use the full map quad on the flat view

struct Uniforms {
    view_proj: mat4x4<f32>,
    eye: vec3<f32>, //camera world position
    reference_offset: f32, //angular offset of the exterior reference point off a boundary edge; same as graph.probe_offset() (epsilon/4), so the fill uses the same reference as the CPU picking test
    counts: vec4<u32>, //.x = view mode (0 = globe, 1 = equirectangular, 2 = Mercator); .y = bitcast f32 center longitude (flat mode)
    params: vec4<f32>, //.x = flat-mode projection tunable (see projection.wgsl flat_half_height)
};

@group(0) @binding(0) var<uniform> u: Uniforms;
//boundary geometry of every baked face, view-independent (the membership test runs on unit-sphere points in both views). instances index into these
@group(0) @binding(1) var<storage, read> points: array<vec4<f32>>; //.xyz = unit boundary vertex
@group(0) @binding(2) var<storage, read> cycles: array<vec2<u32>>;  //.x = start index into points, .y = vertex count

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) @interpolate(flat) rng: vec2<u32>, //.x = first cycle index, .y = cycle count for this instance
};

const SEGMENTS: u32 = 64u; //fan resolution, must match LIMB_SEGMENTS in globe.rs
const SAFETY: f32 = 1.01;  //enlarge the silhouette disk so its straight edges still cover the limb circle, must match LIMB_SAFETY in globe.rs

//a fan-disk vertex (triangle-list, SEGMENTS triangles) in the plane spanned by su,sv around hub, of the given in-plane radius. corner 0 is the hub
fn fan_vertex(vi: u32, hub: vec3<f32>, su: vec3<f32>, sv: vec3<f32>, radius: f32) -> vec3<f32> {
    let corner = vi % 3u;
    if corner == 0u {
        return hub;
    }
    let k = vi / 3u + corner - 1u; //corner 1 -> rim[tri], corner 2 -> rim[tri + 1]
    let ang = f32(k) / f32(SEGMENTS) * TAU;
    return hub + (su * cos(ang) + sv * sin(ang)) * radius;
}

//the full visible-silhouette disk (camera-facing), sized to the unit sphere's limb. used for whole-sphere / oversized faces
fn silhouette_vertex(vi: u32) -> vec3<f32> {
    let d = length(u.eye);
    let dir = u.eye / d; //unit, center -> eye; the disk's normal
    let center = dir * (1.0 / d);
    let radius = sqrt(max(0.0, 1.0 - 1.0 / (d * d))) * SAFETY;
    //orthonormal basis in the limb plane (swap the seed axis when dir is near +Y to avoid a degenerate cross product)
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(dir.y) > 0.9);
    let su = normalize(cross(up, dir));
    let sv = cross(dir, su);
    return fan_vertex(vi, center, su, sv, radius);
}

//a fan tracing the spherical cap (centre cc, angular radius cr) directly on the unit sphere, so the rasterised triangles cover exactly the cap's screen footprint; fs_main ray-casts the analytic sphere per fragment
fn cap_vertex(vi: u32, cc: vec3<f32>, cr: f32) -> vec3<f32> {
    let corner = vi % 3u;
    if corner == 0u {
        return cc;
    }
    let r = cr * SAFETY + CAP_MARGIN;
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(cc.y) > 0.9);
    let su = normalize(cross(up, cc));
    let sv = cross(cc, su);
    let k = vi / 3u + corner - 1u;
    let ang = f32(k) / f32(SEGMENTS) * TAU;
    let rim = su * cos(ang) + sv * sin(ang);
    return cc * cos(r) + rim * sin(r);
}

//flat-view quad over a face's [lon_min, lon_max] x [lat_min, lat_max] bbox, shifted to the map period nearest the camera. the first 6 vertices form the quad, the rest of the fan degenerates to a point
fn flat_face_vertex(vi: u32, bbox: vec4<f32>, mode: u32, p: f32, center_lon: f32) -> vec3<f32> {
    if vi >= 6u {
        return vec3<f32>(center_lon, 0.0, 0.0);
    }
    let mid = 0.5 * (bbox.x + bbox.y);
    let shift = round((center_lon - mid) / TAU) * TAU;
    let lon_min = bbox.x + shift;
    let lon_max = bbox.y + shift;
    let y_min = flat_lat_to_y(mode, bbox.z, p);
    let y_max = flat_lat_to_y(mode, bbox.w, p);
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    let c = corners[vi];
    let lon = select(lon_min, lon_max, c.x > 0.0);
    let y = select(y_min, y_max, c.y > 0.0);
    return vec3<f32>(lon, y, 0.0);
}

@vertex
fn vs_main(
    @builtin(vertex_index) vi: u32,
    @location(0) cap: vec4<f32>,  //.xyz = cap centre (unit), .w = cap angular radius (globe)
    @location(1) bbox: vec4<f32>, //lon_min, lon_max, lat_min, lat_max (flat)
    @location(2) color: vec4<f32>,
    @location(3) info: vec4<u32>, //.x = first cycle index, .y = cycle count, .z = flags
) -> VsOut {
    var out: VsOut;
    out.color = color;
    out.rng = info.xy;
    let flags = info.z;
    var pos: vec3<f32>;
    if u.counts.x != 0u {
        if (flags & FLAT_FULL) != 0u {
            pos = flat_map_vertex(vi, bitcast<f32>(u.counts.y), flat_half_height(u.counts.x, u.params.x));
        } else {
            pos = flat_face_vertex(vi, bbox, u.counts.x, u.params.x, bitcast<f32>(u.counts.y));
        }
    } else if (flags & GLOBE_FULL) != 0u {
        pos = silhouette_vertex(vi);
    } else {
        pos = cap_vertex(vi, cap.xyz, cap.w);
    }
    out.clip = u.view_proj * vec4<f32>(pos, 1.0);
    out.world_pos = pos; //point on the proxy, used to recover this pixel's view ray
    return out;
}

//true if the directed edge a->b has its reverse b->a also present in the cycle, i.e. it is a filament edge
fn edge_reverse_present(start: u32, count: u32, a: vec3<f32>, b: vec3<f32>) -> bool {
    for (var j = 0u; j < count; j = j + 1u) {
        let c = points[start + j].xyz;
        let d = points[start + (j + 1u) % count].xyz;
        if all(c == b) && all(d == a) {
            return true;
        }
    }
    return false;
}

//test whether p lies inside the cycle of count boundary vertices starting at start
//f32 version of sphere::primitives::point_in_spherical_polygon (parity ray-casting on great circles with half-open side rule), see rust code for more explanations
fn pip(p: vec3<f32>, start: u32, count: u32) -> bool {
    if count < 3u {
        return false;
    }
    //pick an exterior reference r
    var r = vec3<f32>(0.0, 0.0, 0.0);
    var best = EPS;
    for (var i = 0u; i < count; i = i + 1u) {
        let a = points[start + i].xyz;
        let b = points[start + (i + 1u) % count].xyz;
        if edge_reverse_present(start, count, a, b) {
            continue; //filament edge: both sides are interior, so its right-offset is not exterior
        }
        let cross_ab = cross(a, b);
        let cls = dot(cross_ab, cross_ab);
        let mid_un = a + b;
        let mls = dot(mid_un, mid_un);
        if cls <= EPS || mls <= EPS {
            //edge endpoints coincident or antipodal: edge ill-defined, skip
            continue;
        }
        let cand_r = mid_un / sqrt(mls) * cos(u.reference_offset) - cross_ab / sqrt(cls) * sin(u.reference_offset);
        let n_cand = cross(p, cand_r);
        let transversality = dot(n_cand, n_cand);
        if transversality > best {
            best = transversality;
            r = cand_r;
        }
    }
    if best <= EPS {
        return false; //no usable edge, or p coincides with every reference or its antipode
    }
    let n_ray = cross(p, r); //normal of the ray's great circle; sign tests below are scale-invariant
    //count number of crossings
    var crossings = 0u;
    for (var i = 0u; i < count; i = i + 1u) {
        let a = points[start + i].xyz;
        let b = points[start + (i + 1u) % count].xyz;
        //half-open side rule: a vertex on the ray's great circle counts as the negative side
        if (dot(a, n_ray) > 0.0) == (dot(b, n_ray) > 0.0) {
            continue;
        }
        let n_edge = cross(a, b);
        let i_raw = cross(n_ray, n_edge); //the two great circles meet at +-i_hat
        //relative degeneracy guard: |i_raw| = |n_ray|*|n_edge|*sin(angle between the two great circles), so it shrinks with the edge length. an absolute floor (EPS) wrongly discards real crossings of a tiny face's short edges. compare sin^2 of that angle instead, which is scale-invariant
        if dot(i_raw, i_raw) <= EPS * dot(n_ray, n_ray) * dot(n_edge, n_edge) {
            continue; //edge degenerate or collinear with the ray
        }
        let i_hat = normalize(i_raw);
        let cand = select(i_hat, -i_hat, dot(i_hat, a + b) < 0.0);
        if dot(cross(p, cand), n_ray) > 0.0 && dot(cross(cand, r), n_ray) > 0.0 {
            crossings = crossings + 1u;
        }
    }
    return (crossings & 1u) == 1u;
}

//true if the cycle retraces itself: a dangling chain (or tree of edges) that encloses no area, so every directed edge has its reverse also present in the cycle. mirrors sphere::primitives / Graph::cycle_is_filament
fn is_filament(start: u32, count: u32) -> bool {
    if count < 2u {
        return false;
    }
    for (var i = 0u; i < count; i = i + 1u) {
        let a = points[start + i].xyz;
        let b = points[start + (i + 1u) % count].xyz;
        if !edge_reverse_present(start, count, a, b) {
            return false;
        }
    }
    return true;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    var p: vec3<f32>;
    if u.counts.x != 0u {
        //flat map: the fragment's map-plane position is (lon, y); rebuild the unit-sphere point the membership test runs on
        p = lat_lon_to_unit(flat_y_to_lat(u.counts.x, in.world_pos.y, u.params.x), in.world_pos.x);
    } else {
        //the proxy is flat/chordal, so its rasterized position isn't on the true sphere
        //ray-cast the analytic unit sphere along this pixel's view ray instead, so the fill boundary lands at radius 1 exactly
        let rd = normalize(in.world_pos - u.eye);
        let b = dot(u.eye, rd);
        let c = dot(u.eye, u.eye) - 1.0;
        let disc = b * b - c;
        if disc < 0.0 {
            discard; //ray misses the sphere
        }
        p = u.eye - rd * (b + sqrt(disc)); //nearest intersection: the visible front-facing surface point, already unit length
    }
    //a point is inside the face iff inside every area-enclosing cycle; a whole-sphere face is always inside
    var inside = true;
    for (var c = 0u; c < in.rng.y; c = c + 1u) {
        let rng = cycles[in.rng.x + c];
        if is_filament(rng.x, rng.y) {
            continue; //dangling chain encloses no area: skip it, just as Graph::face_at does on the CPU
        }
        if !pip(p, rng.x, rng.y) {
            inside = false;
            break;
        }
    }
    if !inside {
        discard;
    }
    return in.color;
}
