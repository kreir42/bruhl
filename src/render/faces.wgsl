//per-fragment face highlight: shade the real sphere surface, tinting fragments that lie inside the selected face
//membership uses point-in-spherical-polygon on the raw boundary vertices as great-circle arcs, so edges are exact and no densification is needed

const MAX_POINTS: u32 = 1024u;
const MAX_CYCLES: u32 = 64u;
const EPS: f32 = 1e-10;   //degeneracy guard: an absolute floor on squared lengths for O(1) quantities, and a relative sin^2 floor where lengths scale with the feature size

struct Uniforms {
    view_proj: mat4x4<f32>,
    eye: vec3<f32>, //camera world position
    reference_offset: f32, //angular offset of the exterior reference point off a boundary edge; same as graph.probe_offset() (epsilon/4), so the highlight uses the same reference as the CPU picking test
    highlight: vec4<f32>,
    counts: vec4<u32>, //.x = number of cycles; .y = 1 if a face is selected (else 0); .z = view mode (0 = globe, 1 = equirectangular, 2 = Mercator); .w = bitcast f32 center longitude (flat mode)
    cycles: array<vec4<u32>, MAX_CYCLES>, //.x = start index into points, .y = vertex count
    points: array<vec4<f32>, MAX_POINTS>, //.xyz = unit boundary vertex
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
};

const SEGMENTS: u32 = 64u; //fan resolution, must match LIMB_SEGMENTS in globe.rs
const SAFETY: f32 = 1.01;  //enlarge the disk so its straight edges still cover the limb circle, must match LIMB_SAFETY in globe.rs
const TAU: f32 = 6.2831853;
const PI: f32 = 3.14159265;
const MERCATOR_Y_MAX: f32 = PI; //the Mercator map's top/bottom edge in map-y; see flat.rs

//flat map y half-extent for the view mode: PI/2 for equirectangular, MERCATOR_Y_MAX for Mercator
fn flat_half_height(mode: u32) -> f32 {
    if mode == 2u {
        return MERCATOR_Y_MAX;
    }
    return PI / 2.0;
}

//in flat mode the first 6 vertices form a quad covering one full map period centered on the camera; the rest of the fan degenerates to a point (see globe.wgsl)
fn flat_map_vertex(vi: u32, center_lon: f32, half_h: f32) -> vec3<f32> {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    if vi >= 6u {
        return vec3<f32>(center_lon, 0.0, 0.0);
    }
    let c = corners[vi];
    return vec3<f32>(center_lon + c.x * PI, c.y * half_h, 0.0);
}

//emit a camera-facing fan disk sized to the unit sphere's silhouette, so the rasterizer generates fragments exactly over the sphere's screen footprint. no vertex buffer: positions come from the vertex index. see globe.wgsl for the limb-circle derivation; fs_main ray-casts the analytic sphere, so only this disk's screen coverage matters

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    if u.counts.z != 0u {
        var out: VsOut;
        let pos = flat_map_vertex(vi, bitcast<f32>(u.counts.w), flat_half_height(u.counts.z));
        out.clip = u.view_proj * vec4<f32>(pos, 1.0);
        out.world_pos = pos;
        return out;
    }
    let d = length(u.eye);
    let dir = u.eye / d; //unit, center -> eye; the disk's normal
    let center = dir * (1.0 / d);
    let radius = sqrt(max(0.0, 1.0 - 1.0 / (d * d))) * SAFETY;
    //orthonormal basis in the limb plane (swap the seed axis when dir is near +Y to avoid a degenerate cross product)
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(dir.y) > 0.9);
    let su = normalize(cross(up, dir));
    let sv = cross(dir, su);

    let tri = vi / 3u;
    let corner = vi % 3u;
    var pos = center; //corner 0 is the fan hub
    if corner != 0u {
        let k = tri + corner - 1u; //corner 1 -> rim[tri], corner 2 -> rim[tri + 1]
        let ang = f32(k) / f32(SEGMENTS) * TAU;
        pos = center + (su * cos(ang) + sv * sin(ang)) * radius;
    }

    var out: VsOut;
    out.clip = u.view_proj * vec4<f32>(pos, 1.0);
    out.world_pos = pos; //point on the proxy disk, used to recover this pixel's view ray
    return out;
}

//true if the directed edge a->b has its reverse b->a also present in the cycle, i.e. it is a filament edge
fn edge_reverse_present(start: u32, count: u32, a: vec3<f32>, b: vec3<f32>) -> bool {
    for (var j = 0u; j < count; j = j + 1u) {
        let c = u.points[start + j].xyz;
        let d = u.points[start + (j + 1u) % count].xyz;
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
        let a = u.points[start + i].xyz;
        let b = u.points[start + (i + 1u) % count].xyz;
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
        let a = u.points[start + i].xyz;
        let b = u.points[start + (i + 1u) % count].xyz;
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
        let a = u.points[start + i].xyz;
        let b = u.points[start + (i + 1u) % count].xyz;
        if !edge_reverse_present(start, count, a, b) {
            return false;
        }
    }
    return true;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    var p: vec3<f32>;
    if u.counts.z != 0u {
        //flat map: the fragment's map-plane position is (lon, y); rebuild the unit-sphere point the membership test runs on
        //coordinate convention: +Y north, (lat=0,lon=0) at +X, east is -Z. Mercator stores y = asinh(tan(lat)), inverted by the Gudermannian (see https://en.wikipedia.org/wiki/Gudermannian_function)
        let lon = in.world_pos.x;
        var lat = in.world_pos.y;
        if u.counts.z == 2u {
            lat = atan(sinh(in.world_pos.y));
        }
        p = vec3<f32>(cos(lat) * cos(lon), sin(lat), -cos(lat) * sin(lon));
    } else {
        //the proxy disk is flat, so its rasterized position isn't on the true sphere
        //ray-cast the analytic unit sphere along this pixel's view ray instead, so the highlight boundary lands at radius 1 exactly
        let rd = normalize(in.world_pos - u.eye);
        let b = dot(u.eye, rd);
        let c = dot(u.eye, u.eye) - 1.0;
        let disc = b * b - c;
        if disc < 0.0 {
            discard; //ray misses the sphere
        }
        p = u.eye - rd * (b + sqrt(disc)); //nearest intersection: the visible front-facing surface point, already unit length
    }
    if u.counts.y == 0u {
        discard; //no face selected
    }
    var inside = true;
    for (var c = 0u; c < u.counts.x; c = c + 1u) {
        let rng = u.cycles[c];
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
    return u.highlight;
}
