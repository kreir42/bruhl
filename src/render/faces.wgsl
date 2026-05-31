//per-fragment face highlight: shade the real sphere surface, tinting fragments that lie inside the selected face
//membership uses point-in-spherical-polygon on the raw boundary vertices as great-circle arcs, so edges are exact and no densification is needed

const MAX_POINTS: u32 = 1024u;
const MAX_CYCLES: u32 = 64u;
const EPS: f32 = 1e-10;   //degeneracy guard on squared lengths (f32-safe)
const DELTA: f32 = 1e-3;  //angular offset of the exterior reference point off a boundary edge

struct Uniforms {
    view_proj: mat4x4<f32>,
    eye_dir: vec3<f32>,
    horizon: f32,
    highlight: vec4<f32>,
    counts: vec4<u32>, //.x = number of cycles; .y = 1 if a face is selected (else 0); rest is padding to 16 bytes
    cycles: array<vec4<u32>, MAX_CYCLES>, //.x = start index into points, .y = vertex count
    points: array<vec4<f32>, MAX_POINTS>, //.xyz = unit boundary vertex
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
};

@vertex
fn vs_main(@location(0) pos: vec3<f32>) -> VsOut {
    var out: VsOut;
    out.clip = u.view_proj * vec4<f32>(pos, 1.0);
    out.world_pos = pos; //unit sphere centered at origin
    return out;
}

//test whether p lies inside the cycle of count boundary vertices starting at start
//same as sphere::primitives::point_in_spherical_polygon (parity ray-casting on great circles)
fn pip(p: vec3<f32>, start: u32, count: u32) -> bool {
    if count < 3u {
        return false;
    }
    //exterior reference point r: a small step to the right of the first usable edge's midpoint
    var r = vec3<f32>(0.0, 0.0, 0.0);
    var found = false;
    for (var i = 0u; i < count; i = i + 1u) {
        let a = u.points[start + i].xyz;
        let b = u.points[start + (i + 1u) % count].xyz;
        let cross_ab = cross(a, b);
        let cls = dot(cross_ab, cross_ab);
        let mid_un = a + b;
        let mls = dot(mid_un, mid_un);
        if cls <= EPS || mls <= EPS {
            //edge endpoints coincident or antipodal: edge ill-defined, skip
            continue;
        }
        let mid = mid_un / sqrt(mls);
        let right_dir = -cross_ab / sqrt(cls);
        r = mid * cos(DELTA) + right_dir * sin(DELTA);
        found = true;
        break;
    }
    if !found {
        return false;
    }
    //cast a ray from p to r
    let n_ray = cross(p, r);
    if dot(n_ray, n_ray) <= EPS {
        return false; //p coincident with r or its antipode: the arc is undefined
    }
    //count number of crossings
    var crossings = 0u;
    for (var i = 0u; i < count; i = i + 1u) {
        let a = u.points[start + i].xyz;
        let b = u.points[start + (i + 1u) % count].xyz;
        let n_edge = cross(a, b); //normal to the edge's great circle
        if dot(n_edge, n_edge) <= EPS {
            continue;
        }
        let i_raw = cross(n_ray, n_edge); //intersection of the two great-circle planes
        if dot(i_raw, i_raw) <= EPS {
            continue;
        }
        let i_hat = normalize(i_raw); //+-i_hat are the two intersections
        let cos_edge = dot(a, b);
        for (var s = 0; s < 2; s = s + 1) {
            let cand = select(i_hat, -i_hat, s == 1);
            if dot(cand, a) < cos_edge || dot(cand, b) < cos_edge {
                continue; //not on the short arc of edge a->b
            }
            if dot(cross(p, cand), n_ray) <= 0.0 || dot(cross(cand, r), n_ray) <= 0.0 {
                continue; //not on the short arc of the ray p->r
            }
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
        var has_reverse = false;
        for (var j = 0u; j < count; j = j + 1u) {
            let c = u.points[start + j].xyz;
            let d = u.points[start + (j + 1u) % count].xyz;
            if all(c == b) && all(d == a) {
                has_reverse = true;
                break;
            }
        }
        if !has_reverse {
            return false;
        }
    }
    return true;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let p = normalize(in.world_pos);
    //occlude the far side
    if dot(p, u.eye_dir) - u.horizon <= 0.0 {
        discard;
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
