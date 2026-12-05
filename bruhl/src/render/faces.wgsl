//per-fragment face fill: shade the real sphere surface, tinting fragments that lie inside a colored polyarea, and drawing its pattern, if any, over the color
//membership uses point-in-spherical-polygon on the raw boundary vertices as great-circle arcs, so edges are exact and no densification is needed
//one instance per area, at instance index = its AreaId: its proxy (a sphere-cap fan on the globe, a lon/lat quad on the cylindrical flat maps, a box round its cap's image on the azimuthal map) bounds where the membership test runs, and an area with neither a visible color nor a visible pattern collapses its proxy before any fragment runs. faces partition the sphere, so a fragment passes at most one instance and the blend order is irrelevant

const EPS: f32 = 1e-10;   //degeneracy guard: an absolute floor on squared lengths for O(1) quantities, and a relative sin^2 floor where lengths scale with the feature size
const CAP_MARGIN: f32 = 0.02; //angular slack on a cap's proxy so the fan's straight chords still cover the cap rim
const SMALL_CAP: f32 = 0.2;   //cap angular radius under which the globe proxy is a SMALL_SEGMENTS fan (see cap_vertex). its hub, lifted by 1 / cos(r), stays under 1.03, short of the camera's near plane
const SMALL_SEGMENTS: u32 = 8u;
const FLAT_MARGIN: f32 = 1e-4; //slack in radians on each side of a flat proxy's bbox, so neighboring areas' quads overlap along their shared edges and the membership test alone settles which of them a pixel on one falls in
const GLOBE_FULL: u32 = 1u; //instance flag: cap too large (or whole-sphere face) -> use the full silhouette disk on the globe, the whole disk's square on the azimuthal map
const FLAT_WIDE: u32 = 2u;  //instance flag: face spans over half the globe in longitude (around a pole, or whole-sphere) -> the flat proxy spans the map's width, between the face's latitudes
//pattern ids, matching Pattern::shader_id in faces.rs; 0 is a plain fill
const STRIPES: u32 = 1u;
const BACK_STRIPES: u32 = 2u;
const CROSSHATCH: u32 = 3u;
const DOTS: u32 = 4u;
const DOT_RADIUS: f32 = 0.25; //in periods
const POLE_SIN: f32 = 0.99999; //|sin(lat)| the Mercator ordinate is clamped to, ~89.7 degrees: the marks have faded to their mean color well before
const TIE: vec3<f32> = vec3<f32>(0.5257, 0.3249, 0.7864); //the direction a point on the boundary is nudged along to settle which side it falls on: off every plane a map's edges are likely to lie in (the equator's, a meridian's)

struct Uniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>, //normalized device coordinates back to world, for rebuilding a pixel's surface point from its position on screen
    eye: vec3<f32>, //camera world position
    reference_offset: f32, //angular offset of the exterior reference point off a boundary edge; a quarter of the epsilon set on the Bruhl, so the fill uses the same reference as a Map::area_at pick given that offset
    counts: vec4<u32>, //.x = view mode (View::shader_mode); .y = bitcast f32 center longitude (flat mode)
    params: vec4<f32>, //.x = flat-mode projection tunable (see projection.wgsl flat_half_height); .y = pattern period in physical pixels; .zw = viewport size in physical pixels
    proj_rot: vec4<f32>, //the azimuthal map's rotation (see projection.wgsl)
};

//the per-view camera uniform, owned by each view's FacesLayer
@group(0) @binding(0) var<uniform> u: Uniforms;
//boundary geometry of every baked face, view-independent, shared across views by the FacesProgram. instances index into these
@group(1) @binding(0) var<storage, read> points: array<vec4<f32>>; //.xyz = unit boundary vertex
@group(1) @binding(1) var<storage, read> cycles: array<vec2<u32>>;  //.x = start index into points, .y = vertex count

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(linear) ndc: vec2<f32>, //normalized device coordinates, only to find where the viewport sits in the framebuffer

    @location(1) color: vec4<f32>,
    @location(2) @interpolate(flat) rng: vec2<u32>, //.x = first cycle index, .y = cycle count for this instance
    @location(3) @interpolate(flat) pattern_color: vec4<f32>,
    @location(4) @interpolate(flat) pattern: u32,
    @location(5) @interpolate(flat) cap: vec4<f32>, //.xyz = the face's bounding cap center, .w = the squared chord to its rim; 5, past the sphere's squared diameter, bounds nothing
};

//a fan over the spherical cap (center cc, angular radius cr), so the rasterized triangles cover the cap's screen footprint; fs_main ray-casts the analytic sphere per fragment. a large cap's fan traces it on the unit sphere. a small cap, only a few pixels across, gets a SMALL_SEGMENTS fan instead, as a full one's slivers rasterize poorly, which sits on or outside the sphere: its edges, as great-circle arcs, touch the circle of radius r, its rim is lifted so each straight edge touches the sphere at its midpoint, and its hub is lifted to where the rim's tangent planes meet the axis, so each spoke touches it at the rim. seen edge-on at the limb, a fan dipping under the sphere would fall short of the cap's outline
fn cap_vertex(vi: u32, cc: vec3<f32>, cr: f32) -> vec3<f32> {
    var r = cr * LIMB_SAFETY + CAP_MARGIN;
    var segments = LIMB_SEGMENTS;
    var hub = cc;
    var lift = 1.0;
    if cr < SMALL_CAP {
        segments = SMALL_SEGMENTS;
        r = atan(tan(r) / cos(PI / f32(SMALL_SEGMENTS)));
        let cos_edge = cos(r) * cos(r) + sin(r) * sin(r) * cos(TAU / f32(SMALL_SEGMENTS)); //cosine of the angle an edge spans
        lift = inverseSqrt(0.5 * (1.0 + cos_edge));
        hub = cc / cos(r);
    }
    let corner = vi % 3u;
    if corner == 0u || vi >= segments * 3u {
        return hub; //past a small fan's triangles, the vertices degenerate there
    }
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(cc.y) > 0.9);
    let su = normalize(cross(up, cc));
    let sv = cross(cc, su);
    let k = vi / 3u + corner - 1u;
    let ang = f32(k) / f32(segments) * TAU;
    let rim = su * cos(ang) + sv * sin(ang);
    return (cc * cos(r) + rim * sin(r)) * lift;
}

//flat-view quad over a face's [lon_min, lon_max] x [lat_min, lat_max] bbox, shifted to the map period nearest the camera, or for a wide face over the period centered on the camera. the first 6 vertices form the quad; the next 6 a second copy of a narrow face's one period away on the far side of the camera, so a face cut by the window's edge at full zoom-out shows on both edges; the rest of the fan degenerates to a point
fn flat_face_vertex(vi: u32, bbox: vec4<f32>, wide: bool, mode: u32, p: f32, center_lon: f32) -> vec3<f32> {
    if vi >= 12u || (wide && vi >= 6u) {
        return vec3<f32>(center_lon, 0.0, 0.0);
    }
    let mid = 0.5 * (bbox.x + bbox.y);
    var shift = round((center_lon - mid) / TAU) * TAU;
    if vi >= 6u {
        shift = shift + select(TAU, -TAU, mid + shift > center_lon);
    }
    let lon_min = select(bbox.x + shift - FLAT_MARGIN, center_lon - PI, wide);
    let lon_max = select(bbox.y + shift + FLAT_MARGIN, center_lon + PI, wide);
    let y_min = proxy_y(mode, bbox.z - FLAT_MARGIN, p);
    let y_max = proxy_y(mode, bbox.w + FLAT_MARGIN, p);
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    let c = corners[vi % 6u];
    let lon = select(lon_min, lon_max, c.x > 0.0);
    let y = select(y_min, y_max, c.y > 0.0);
    return vec3<f32>(lon, y, 0.0);
}

//azimuthal-view quad round the image of the face's cap (center cc, angular radius cr) in the disk of radius r_max: as far each way from the center's image as the radius stretched by the most the map stretches over the cap (rho / sin(rho) at its farthest from the map's center), cut to the disk's square, or the whole square for a full face or a cap reaching the antipode. the first 6 vertices form the quad; the rest degenerate to a point. mirrors Projection::azimuthal_cap_box in flat.rs
fn azimuthal_face_vertex(vi: u32, cc: vec3<f32>, cr: f32, full: bool, r_max: f32) -> vec3<f32> {
    if vi >= 6u {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    var lo = vec2<f32>(-r_max, -r_max);
    var hi = vec2<f32>(r_max, r_max);
    let c = azimuthal_forward(quat_rotate(u.proj_rot, cc));
    let reach = length(c) + cr;
    if !full && reach < PI - 1e-3 {
        var stretch = 1.0;
        if reach > 1e-3 {
            stretch = reach / sin(reach);
        }
        let half = cr * stretch + FLAT_MARGIN;
        lo = max(lo, c - half);
        hi = min(hi, c + half);
    }
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    let k = corners[vi];
    return vec3<f32>(select(lo.x, hi.x, k.x > 0.0), select(lo.y, hi.y, k.y > 0.0), 0.0);
}

//a bound's map y; a face reaching a pole has a bound of ±PI/2, which the map's edge stands in for, as Mercator's y is unbounded there
fn proxy_y(mode: u32, lat: f32, p: f32) -> f32 {
    if abs(lat) >= PI / 2.0 {
        return sign(lat) * flat_half_height(mode, p);
    }
    return flat_lat_to_y(mode, lat, p);
}

@vertex
fn vs_main(
    @builtin(vertex_index) vi: u32,
    @location(0) cap: vec4<f32>,  //.xyz = cap center (unit), .w = cap angular radius (globe)
    @location(1) bbox: vec4<f32>, //lon_min, lon_max, lat_min, lat_max (flat)
    @location(2) info: vec4<u32>, //.x = first cycle index, .y = cycle count, .z = flags
    @location(3) color: vec4<f32>, //from the view's color buffer
    @location(4) pattern_color: vec4<f32>, //from the view's pattern buffer
    @location(5) pattern: u32,
) -> VsOut {
    var out: VsOut;
    out.color = color;
    out.rng = info.xy;
    out.pattern_color = pattern_color;
    out.pattern = pattern;
    //below CAP_FULL_RADIUS (under PI / 2) the cap bounds the face's edges and interior alike (see AreaBounds), so fs_main can reject past it without the membership test. it is widened by the reference offset so rounding never rejects a pixel on its rim
    let chord = 2.0 * sin(0.5 * (cap.w + u.reference_offset));
    out.cap = vec4<f32>(cap.xyz, select(chord * chord, 5.0, (info.z & GLOBE_FULL) != 0u));
    if color.a <= 0.0 && (pattern == 0u || pattern_color.a <= 0.0) {
        out.clip = vec4<f32>(2.0, 2.0, 0.0, 1.0); //transparent: collapse the proxy so it rasterizes nothing
        return out;
    }
    let flags = info.z;
    var pos: vec3<f32>;
    if u.counts.x == AZIMUTHAL {
        pos = azimuthal_face_vertex(vi, cap.xyz, cap.w, (flags & GLOBE_FULL) != 0u, u.params.x);
    } else if u.counts.x != 0u {
        pos = flat_face_vertex(vi, bbox, (flags & FLAT_WIDE) != 0u, u.counts.x, u.params.x, bitcast<f32>(u.counts.y));
    } else if (flags & GLOBE_FULL) != 0u {
        pos = silhouette_vertex(vi, u.eye); //the full silhouette disk, for whole-sphere / oversized faces
    } else {
        //a cap wholly past the horizon shows nothing, yet its fan would rasterize over the near side, every fragment failing the membership test
        let d = length(u.eye);
        if acos(clamp(dot(cap.xyz, u.eye) / d, -1.0, 1.0)) > acos(1.0 / d) + cap.w + CAP_MARGIN {
            out.clip = vec4<f32>(2.0, 2.0, 0.0, 1.0);
            return out;
        }
        pos = cap_vertex(vi, cap.xyz, cap.w);
    }
    out.clip = u.view_proj * vec4<f32>(pos, 1.0);
    out.ndc = out.clip.xy / out.clip.w; //every proxy vertex lies in front of the eye, so w > 0
    return out;
}

//lexicographic order on vertices, so both areas along an edge name its endpoints in the same order
fn vertex_before(a: vec3<f32>, b: vec3<f32>) -> bool {
    if a.x != b.x {
        return a.x < b.x;
    }
    if a.y != b.y {
        return a.y < b.y;
    }
    return a.z < b.z;
}

//which side of edge a->b's great circle p is on, as the sign of a value that is positive on its left: dot(p, cross(a, b)) taken with the endpoints in vertex_before order and negated back, so the two areas along a shared edge, which run it in opposite directions, get exactly opposite signs, f32 rounding and all. p on the circle, or at an endpoint, takes the side of p nudged along TIE
fn edge_side(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> f32 {
    let flip = vertex_before(b, a);
    let lo = select(a, b, flip);
    let hi = select(b, a, flip);
    let n = cross(lo, hi);
    var s = dot(p, n);
    if s == 0.0 || all(p == lo) || all(p == hi) {
        s = dot(TIE, n);
    }
    return select(s, -s, flip);
}

//test whether p lies inside the cycle of count boundary vertices starting at start
//f32 version of sphere::primitives::point_in_spherical_polygon (parity ray-casting on great circles with half-open side rule), see rust code for more explanations
//on top of it, a p on the boundary is settled as if nudged along TIE, so of the areas meeting there exactly one holds it: a pixel center on a shared edge (on the flat map, every pixel center on a meridian or the equator) fills one side or the other, never neither
fn pip(p: vec3<f32>, start: u32, count: u32) -> bool {
    if count < 3u {
        return false;
    }
    //pick an exterior reference r
    var r = vec3<f32>(0.0, 0.0, 0.0);
    var best = EPS;
    for (var i = 0u; i < count; i = i + 1u) {
        if points[start + i].w != 0.0 {
            continue; //filament edge (flag baked by bake_faces in faces.rs): both sides are interior, so its right-offset is not exterior
        }
        let a = points[start + i].xyz;
        let b = points[start + (i + 1u) % count].xyz;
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
        if ray_side(a, p, n_ray) == ray_side(b, p, n_ray) {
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
        //cand lies on the arc p->r iff it is past p and short of r. a crossing near p (or its antipode) can't be told past p from p x cand, which vanishes there, so it is past p iff p and r are on opposite sides of the edge's great circle, which edge_side settles alike for both areas along the edge
        var past_p = dot(cross(p, cand), n_ray) > 0.0;
        if abs(dot(cand, p)) >= abs(dot(cand, r)) {
            past_p = (edge_side(p, a, b) > 0.0) != (dot(r, n_edge) > 0.0);
        }
        if past_p && dot(cross(cand, r), n_ray) > 0.0 {
            crossings = crossings + 1u;
        }
    }
    return (crossings & 1u) == 1u;
}

//the half-open rule's side of the ray's great circle for vertex v: the positive side iff v . n_ray > 0. a ray starting at a vertex starts from p nudged along TIE, which puts that vertex on the side of -TIE
fn ray_side(v: vec3<f32>, p: vec3<f32>, n_ray: vec3<f32>) -> bool {
    if all(v == p) {
        return dot(TIE, n_ray) < 0.0;
    }
    return dot(v, n_ray) > 0.0;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    //this pixel's place on the map, rebuilt from its position on screen so that every area's proxy covering the pixel tests the same point to the last bit; one interpolated over each proxy differs in the last bits from proxy to proxy, enough that on a pixel center on a shared edge neighboring areas could each see the point on the other's side
    let world = pixel_world(in.clip.xy, in.ndc);
    var p: vec3<f32>;
    var on_sphere = true;
    if u.counts.x != 0u {
        //flat map: rebuild the unit-sphere point drawn at the pixel's map-plane position, which the membership test runs on
        p = flat_to_unit(u.counts.x, world.xy, u.params.x, u.proj_rot);
        on_sphere = on_flat_map(u.counts.x, world.xy, u.params.x);
    } else {
        //ray-cast the analytic unit sphere along this pixel's view ray, so the fill boundary lands at radius 1 exactly
        let rd = normalize(world - u.eye);
        let b = dot(u.eye, rd);
        let c = dot(u.eye, u.eye) - 1.0;
        let disc = b * b - c;
        on_sphere = disc >= 0.0;
        p = u.eye - rd * (b + sqrt(max(disc, 0.0))); //nearest intersection: the visible front-facing surface point, already unit length
    }
    //the pattern coordinates and their change per pixel, taken before any fragment of the quad is discarded, which could leave the derivatives undefined, so whether or not the area has a pattern
    var lon = 0.0;
    if u.counts.x != 0u && flat_repeats(u.counts.x) {
        lon = world.x; //unwrapped across the map's period, so continuous
    } else if length(p.xz) > 0.0 {
        lon = atan2(-p.z, p.x);
    }
    let t = pattern_coords(p, lon);
    //on the globe and the azimuthal map longitude jumps by a turn at the antimeridian, so each derivative is also taken with longitude in [0, TAU), whose jump is on the prime meridian instead, and the smaller of the two kept
    let t_alt = t + select(0.0, 1.0, lon < 0.0);
    let dx = min(abs(dpdx(t)), abs(dpdx(t_alt)));
    let dy = min(abs(dpdy(t)), abs(dpdy(t_alt)));
    let g = sqrt(dx * dx + dy * dy); //turns per pixel, across each coordinate's lines
    if !on_sphere {
        discard; //ray misses the sphere, or the pixel lies past the azimuthal disk's rim
    }
    let off_center = p - in.cap.xyz;
    if dot(off_center, off_center) > in.cap.w {
        discard; //outside the face's bounding cap: the proxy's margin and corners, settled without the membership test
    }
    //a point is inside the face iff inside every cycle; a whole-sphere face is always inside. every stored cycle encloses an area
    var inside = true;
    for (var c = 0u; c < in.rng.y; c = c + 1u) {
        let rng = cycles[in.rng.x + c];
        if !pip(p, rng.x, rng.y) {
            inside = false;
            break;
        }
    }
    if !inside {
        discard;
    }
    var cover = 0.0;
    switch in.pattern {
        case STRIPES: {
            cover = stripes(t.y, g.y, 0.5);
        }
        case BACK_STRIPES: {
            cover = stripes(t.x, g.x, 0.5);
        }
        case CROSSHATCH: {
            cover = 1.0 - (1.0 - stripes(t.x, g.x, 0.25)) * (1.0 - stripes(t.y, g.y, 0.25));
        }
        case DOTS: {
            cover = dots(t, max(g.x, g.y));
        }
        default: {}
    }
    //premultiplied, so where the fill is transparent a mark's antialiased edge fades in its own color
    let fill = vec4<f32>(in.color.rgb * in.color.a, in.color.a);
    let mark = vec4<f32>(in.pattern_color.rgb * in.pattern_color.a, in.pattern_color.a);
    return mix(fill, mark, cover);
}

//the world point under the pixel at framebuffer position frag (a pixel center), given its interpolated normalized device coordinates ndc: on the map plane in the flat view, on the far plane on the globe, so the view ray from the eye through it is well conditioned. the viewport's origin in the framebuffer is a whole pixel, which ndc pins down despite its rounding, so the pixel's own coordinates, and with them the result, are the same whichever proxy covers it
fn pixel_world(frag: vec2<f32>, ndc: vec2<f32>) -> vec3<f32> {
    let half = 0.5 * u.params.zw;
    let origin = round(frag - vec2<f32>(ndc.x + 1.0, 1.0 - ndc.y) * half);
    let local = frag - origin;
    let h = u.inv_view_proj * vec4<f32>(local.x / half.x - 1.0, 1.0 - local.y / half.y, 1.0, 1.0);
    return h.xyz / h.w;
}

//the patterns' two surface coordinates, in turns: (lon + psi, lon - psi) / TAU, psi the Mercator ordinate, so each is constant along rhumb lines (bearings 135 and 45 degrees), and as Mercator is conformal the two families cross at right angles and are equally spaced everywhere. a turn of longitude is a whole number of every period a pattern uses, so the coordinates' jump at the antimeridian never shows
fn pattern_coords(p: vec3<f32>, lon: f32) -> vec2<f32> {
    let s = clamp(p.y, -POLE_SIN, POLE_SIN);
    let psi = 0.5 * log((1.0 + s) / (1.0 - s));
    return vec2<f32>(lon + psi, lon - psi) / TAU;
}

//the octave a coordinate changing by g turns per pixel is drawn at: .x its period on the surface, in turns, a power of two up to a whole turn, the coarser of the two that bracket the period asked for on screen; .y how far that period has come from the finer one (0) to it (1). over an octave each pattern morphs from its layout at half the period to its layout at the period, which match at the octave's ends, so the marks stay put on the surface, keep about the asked period apart on screen and change smoothly as the zoom or the projection's scale crosses an octave
fn octave(g: f32) -> vec2<f32> {
    let level = log2(max(u.params.y * g, 1e-30));
    let coarse = min(floor(level) + 1.0, 0.0);
    return vec2<f32>(exp2(coarse), clamp(level - coarse + 1.0, 0.0, 1.0));
}

//integral from 0 to x of the square wave that is 1 over the first duty of every period
fn square_integral(x: f32, duty: f32) -> f32 {
    return floor(x) * duty + min(fract(x), duty);
}

//the share of a pixel w periods wide around x covered by the band [start, start + width) of every period: the box-filtered square wave, so a band's edge antialiases over one pixel and bands finer than a pixel fade to their mean
fn band_cover(x: f32, w: f32, start: f32, width: f32) -> f32 {
    let ww = max(w, 1e-4);
    return (square_integral(x - start + 0.5 * ww, width) - square_integral(x - start - 0.5 * ww, width)) / ww;
}

//stripes a duty of the period wide along the lines of constant t. over an octave the stripe starting each period widens from half the duty to the duty, swallowing the one starting half a period on as it narrows to nothing, so their mean cover stays the duty
fn stripes(t: f32, g: f32, duty: f32) -> f32 {
    let o = octave(g);
    let x = t / o.x;
    let w = g / o.x;
    let half = 0.5 * duty;
    return band_cover(x, w, 0.0, half * (1.0 + o.y)) + band_cover(x, w, 0.5, half * (1.0 - o.y));
}

//the share of a pixel w periods wide covered by a disk of radius r (in periods) at every grid point offset by at from x's grid, antialiased over one pixel and thinning out as it shrinks under one
fn disk_cover(x: vec2<f32>, at: vec2<f32>, r: f32, w: f32) -> f32 {
    let d = length(fract(x - at + 0.5) - 0.5);
    return clamp((r - d) / w + 0.5, 0.0, 1.0) * clamp(2.0 * r / w, 0.0, 1.0);
}

//dots on the square grid of the two coordinates, DOT_RADIUS of the period in radius. over an octave the dots on the grid's corners grow from a dot on the half-period grid to a dot on the whole one, while the three half-period dots between each four shrink to nothing, keeping the dots' area, and dots on a period of only a few pixels fade to their mean
fn dots(t: vec2<f32>, g: f32) -> f32 {
    let o = octave(g);
    let x = t / o.x;
    let w = max(g / o.x, 1e-4);
    let small = 0.5 * DOT_RADIUS; //a dot of the half-period grid, in periods of this one
    let grown = disk_cover(x, vec2<f32>(0.0), small * sqrt(1.0 + 3.0 * o.y), w);
    let shrinking = small * sqrt(1.0 - o.y);
    let between = disk_cover(x, vec2<f32>(0.5, 0.0), shrinking, w) + disk_cover(x, vec2<f32>(0.0, 0.5), shrinking, w)
        + disk_cover(x, vec2<f32>(0.5, 0.5), shrinking, w);
    return mix(grown + between, PI * DOT_RADIUS * DOT_RADIUS, clamp(4.0 * w - 0.5, 0.0, 1.0));
}
