//per-fragment face fill: shade the real sphere surface, tinting fragments that lie inside a colored polyarea, and drawing its pattern, if any, over the color
//membership runs on the fill grid (fill_grid.rs): a fragment starts from its cell's anchor's area and flips in or out of its own area at each edge of that area the arc from the anchor crosses, the edges exact great-circle arcs between the raw boundary vertices. its cost follows the edges in its cell, not the length of its area's boundary
//one instance per area, at instance index = its AreaId: its proxy (a quad in the limb plane on the globe, a lon/lat quad on the cylindrical flat maps, a box round its cap's image on the azimuthal map) bounds where the membership test runs, and an area with neither a visible color nor a visible pattern collapses its proxy before any fragment runs. faces partition the sphere, so a fragment passes at most one instance and the blend order is irrelevant

const CAP_MARGIN: f32 = 0.02; //angular slack on a cap's globe proxy, so the rim it bounds lies outside the cap's own
const RIM_SAMPLES: u32 = 64u; //points of a cap's rim the globe proxy bounds; LIMB_SAFETY's slack covers the rim's image bulging between them
const FLAT_MARGIN: f32 = 1e-4; //slack in radians on each side of a flat proxy's bbox, so neighboring areas' quads overlap along their shared edges and the membership test alone settles which of them a pixel on one falls in
const GLOBE_FULL: u32 = 1u; //instance flag: cap too large (or whole-sphere face) -> use the silhouette disk's whole square on the globe and on the azimuthal map
const FLAT_WIDE: u32 = 2u;  //instance flag: face spans over half the globe in longitude (around a pole, or whole-sphere) -> the flat proxy spans the map's width, between the face's latitudes
//pattern ids, matching Pattern::shader_id in faces.rs; 0 is a plain fill
const STRIPES: u32 = 1u;
const BACK_STRIPES: u32 = 2u;
const CROSSHATCH: u32 = 3u;
const DOTS: u32 = 4u;
const DOT_RADIUS: f32 = 0.25; //in periods
const POLE_SIN: f32 = 0.99999; //|sin(lat)| the Mercator ordinate is clamped to, ~89.7 degrees: the marks have faded to their mean color well before

struct Uniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>, //normalized device coordinates back to world, for rebuilding a pixel's surface point from its position on screen
    eye: vec3<f32>, //camera world position
    reference_offset: f32, //a quarter of the epsilon set on the Bruhl, the slack on a face's bounding cap
    counts: vec4<u32>, //.x = view mode (View::shader_mode); .y = bitcast f32 center longitude (flat mode)
    params: vec4<f32>, //.x = flat-mode projection tunable (see projection.wgsl flat_half_height); .y = pattern period in physical pixels; .zw = viewport size in physical pixels
    proj_rot: vec4<f32>, //the azimuthal map's rotation (see projection.wgsl)
};

//the per-view camera uniform, owned by each view's FacesLayer
@group(0) @binding(0) var<uniform> u: Uniforms;
//the fill grid (fill_grid.rs), view-independent, shared across views by the FacesProgram. points are f32 bits
@group(1) @binding(0) var<storage, read> grid_edges: array<vec4<u32>>; //two per edge: (v0, left area), (v1, right area), looking along v0->v1; NO_AREA for none
@group(1) @binding(1) var<storage, read> grid_cells: array<vec4<u32>>; //two per cell: (first, count in cell_edges, the anchor's area, 0), (anchor, 0)
@group(1) @binding(2) var<storage, read> cell_edges: array<u32>;

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(linear) ndc: vec2<f32>, //normalized device coordinates, only to find where the viewport sits in the framebuffer

    @location(1) color: vec4<f32>,
    @location(2) @interpolate(flat) area: vec2<u32>, //.x = the area (the instance index), .y = the fill grid's side
    @location(3) @interpolate(flat) pattern_color: vec4<f32>,
    @location(4) @interpolate(flat) pattern: u32,
    @location(5) @interpolate(flat) cap: vec4<f32>, //.xyz = the face's bounding cap center, .w = the squared chord to its rim; 5, past the sphere's squared diameter, bounds nothing
};

//the globe proxy's box in the limb plane (see limb_plane), in its su, sv coordinates: round the image of the visible part of the cap (center cc, angular radius cr), or the silhouette disk's whole square for a full face. seen from the eye the plane maps onto the screen as the visible hemisphere does, so a quad over the box covers the cap's footprint out to the limb, in one layer. a fan on the sphere would not: its chords fall short of the surface where it curves away at the limb, and its far side, past the horizon, lands over its near side, blending there twice. the image's box is that of its outline: the visible rim, the rim's two meetings with the horizon, and the limb arc between those inside the cap, bounded by them and the limb circle's extremes inside the cap. a cap wholly past the horizon has none of these, and an empty box (.x > .z)
fn globe_cap_box(cc: vec3<f32>, cr: f32, full: bool, limb: LimbPlane) -> vec4<f32> {
    let edge = limb.radius * LIMB_SAFETY;
    let r = cr + CAP_MARGIN;
    if full || r >= PI {
        return vec4<f32>(-edge, -edge, edge, edge);
    }
    let d = length(u.eye);
    let dir = u.eye / d;
    let cos_r = cos(r);
    var lo = vec2<f32>(1e9);
    var hi = vec2<f32>(-1e9);
    //the visible rim, each point carried along its ray from the eye to the plane
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(cc.y) > 0.9);
    let su = normalize(cross(up, cc));
    let sv = cross(cc, su);
    for (var k = 0u; k < RIM_SAMPLES; k = k + 1u) {
        let ang = f32(k) / f32(RIM_SAMPLES) * TAU;
        let p = cc * cos_r + (su * cos(ang) + sv * sin(ang)) * sin(r);
        let h = dot(p, dir);
        if h >= 1.0 / d {
            let q = u.eye + (p - u.eye) * ((1.0 / d - d) / (h - d)) - limb.center;
            let x = vec2<f32>(dot(q, limb.su), dot(q, limb.sv));
            lo = min(lo, x);
            hi = max(hi, x);
        }
    }
    //where the rim meets the horizon, already in the plane: a * cc + b * dir on both circles' planes, plus as much along their normals' cross product as puts it on the sphere
    let k = dot(cc, dir);
    let n = cross(cc, dir);
    let nn = dot(n, n); //1 - k^2; under it the circles are about concentric and meet nowhere that matters
    if nn > 1e-6 {
        let a = (cos_r - k / d) / nn;
        let b = (1.0 / d - k * cos_r) / nn;
        let c2 = 1.0 - (a * a + b * b + 2.0 * a * b * k);
        if c2 >= 0.0 {
            let mid = cc * a + dir * b - limb.center;
            let off = n * sqrt(c2 / nn);
            for (var s = -1.0; s <= 1.0; s = s + 2.0) {
                let q = mid + off * s;
                let x = vec2<f32>(dot(q, limb.su), dot(q, limb.sv));
                lo = min(lo, x);
                hi = max(hi, x);
            }
        }
    }
    //the limb circle's extremes inside the cap
    var axes = array<vec2<f32>, 4>(vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0), vec2<f32>(-1.0, 0.0), vec2<f32>(0.0, -1.0));
    for (var e = 0u; e < 4u; e = e + 1u) {
        let x = axes[e] * limb.radius;
        if dot(limb.center + limb.su * x.x + limb.sv * x.y, cc) >= cos_r {
            lo = min(lo, x);
            hi = max(hi, x);
        }
    }
    let pad = limb.radius * (LIMB_SAFETY - 1.0);
    return vec4<f32>(max(lo - pad, vec2<f32>(-edge)), min(hi + pad, vec2<f32>(edge)));
}

//corner vi % 6 of a quad as two triangles, in [-1, 1]^2
fn quad_corner(vi: u32) -> vec2<f32> {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    return corners[vi % 6u];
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
    let c = quad_corner(vi);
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
    let k = quad_corner(vi);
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
    @builtin(instance_index) area: u32,
    @location(0) cap: vec4<f32>,  //.xyz = cap center (unit), .w = cap angular radius (globe)
    @location(1) bbox: vec4<f32>, //lon_min, lon_max, lat_min, lat_max (flat)
    @location(2) info: vec4<u32>, //.x = flags, .y = the fill grid's side
    @location(3) color: vec4<f32>, //from the view's color buffer
    @location(4) pattern_color: vec4<f32>, //from the view's pattern buffer
    @location(5) pattern: u32,
) -> VsOut {
    var out: VsOut;
    out.color = color;
    out.area = vec2<u32>(area, info.y);
    out.pattern_color = pattern_color;
    out.pattern = pattern;
    //below CAP_FULL_RADIUS (under PI / 2) the cap bounds the face's edges and interior alike (see AreaBounds), so fs_main can reject past it without the membership test. it is widened by the reference offset so rounding never rejects a pixel on its rim
    let chord = 2.0 * sin(0.5 * (cap.w + u.reference_offset));
    out.cap = vec4<f32>(cap.xyz, select(chord * chord, 5.0, (info.x & GLOBE_FULL) != 0u));
    if color.a <= 0.0 && (pattern == 0u || pattern_color.a <= 0.0) {
        out.clip = vec4<f32>(2.0, 2.0, 0.0, 1.0); //transparent: collapse the proxy so it rasterizes nothing
        return out;
    }
    let flags = info.x;
    var pos: vec3<f32>;
    if u.counts.x == AZIMUTHAL {
        pos = azimuthal_face_vertex(vi, cap.xyz, cap.w, (flags & GLOBE_FULL) != 0u, u.params.x);
    } else if u.counts.x != 0u {
        pos = flat_face_vertex(vi, bbox, (flags & FLAT_WIDE) != 0u, u.counts.x, u.params.x, bitcast<f32>(u.counts.y));
    } else {
        let limb = limb_plane(u.eye);
        let bounds = globe_cap_box(cap.xyz, cap.w, (flags & GLOBE_FULL) != 0u, limb);
        if bounds.x > bounds.z {
            out.clip = vec4<f32>(2.0, 2.0, 0.0, 1.0); //wholly past the horizon
            return out;
        }
        let c = select(bounds.xy, bounds.zw, quad_corner(vi) > vec2<f32>(0.0));
        pos = limb.center + limb.su * c.x + limb.sv * c.y;
    }
    out.clip = u.view_proj * vec4<f32>(pos, 1.0);
    out.ndc = out.clip.xy / out.clip.w; //every proxy vertex lies in front of the eye, so w > 0
    return out;
}

//the fill grid's cell holding p: the cube face of p's largest coordinate (ties to the earlier axis), then its row and column there in the gnomonic projection. mirrors cube_cell in fill_grid.rs
fn grid_cell(p: vec3<f32>, side: u32) -> u32 {
    let a = abs(p);
    var axis = 2u;
    var uv = vec2<f32>(p.x, p.y);
    if a.x >= a.y && a.x >= a.z {
        axis = 0u;
        uv = vec2<f32>(p.y, p.z);
    } else if a.y >= a.z {
        axis = 1u;
        uv = vec2<f32>(p.z, p.x);
    }
    let face = 2u * axis + select(0u, 1u, p[axis] < 0.0);
    let rc = clamp(floor((uv / a[axis] + 1.0) * 0.5 * f32(side)), vec2<f32>(0.0), vec2<f32>(f32(side - 1u)));
    return (face * side + u32(rc.y)) * side + u32(rc.x);
}

//whether the short arc q->p crosses edge a-b: q and p on opposite sides of the edge's great circle, its ends on opposite sides of the arc's (an end on it counting as the negative side, alike for every edge meeting there), and the two great circles meeting on both arcs rather than at the antipode. both areas along the edge run this on the same stored edge, so they agree on it to the last bit. each plane's normal crosses an end with the difference of the ends, which f32 holds exactly for near ends: cross(a, b) of two unit vectors under a kilometer apart cancels to a normal tilted enough to move the edge pixels off its own line at a county's zoom, and leave specks along the arcs from the anchor through its corners. mirrors crossed in fill_grid.rs
fn edge_crossed(q: vec3<f32>, p: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> bool {
    let n_qp = cross(q, p - q);
    let n_ab = cross(a, b - a);
    if (dot(p, n_ab) > 0.0) == (dot(q, n_ab) > 0.0) || (dot(a, n_qp) > 0.0) == (dot(b, n_qp) > 0.0) {
        return false;
    }
    let x = cross(n_qp, n_ab);
    return (dot(x, q + p) > 0.0) == (dot(x, a + b) > 0.0);
}

//whether p lies in the area: in it at its cell's anchor, flipped at each crossing of the area's boundary between there and p. an edge with the area on both sides (a spur) or neither doesn't count
fn in_area(p: vec3<f32>, area: u32, side: u32) -> bool {
    let c = grid_cell(p, side);
    let head = grid_cells[2u * c];
    let q = bitcast<vec3<f32>>(grid_cells[2u * c + 1u].xyz);
    var inside = head.z == area;
    for (var i = 0u; i < head.y; i = i + 1u) {
        let e = cell_edges[head.x + i];
        let e0 = grid_edges[2u * e];
        let e1 = grid_edges[2u * e + 1u];
        if (e0.w == area) == (e1.w == area) {
            continue;
        }
        if edge_crossed(q, p, bitcast<vec3<f32>>(e0.xyz), bitcast<vec3<f32>>(e1.xyz)) {
            inside = !inside;
        }
    }
    return inside;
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
    if !in_area(p, in.area.x, in.area.y) {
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
