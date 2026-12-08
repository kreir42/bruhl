//per-fragment face fill: shade the real sphere surface, tinting each pixel by the color of the area it lies in, and drawing that area's pattern, if any, over the color
//one draw per view and layer over the globe's or the map's whole footprint (the globe and background passes' proxy), each pixel resolving its own area on the fill grid (fill_grid.rs) once: the area of its cell's anchor, XORed with both sides' areas of each edge the arc from the anchor to the pixel crosses, the edges exact great-circle arcs between the raw boundary vertices. an area is in at the pixel when it has crossed an odd count of its own edges since the anchor (counting the anchor's own), and faces partition the sphere, so exactly one area is, and every other id XORed in cancels. its cost follows the edges in its cell, not the length of any area's boundary nor how many areas' bounds overlap at the pixel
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
    area_count: u32, //areas in the map; a pixel resolving to no area (NO_AREA) or past them draws nothing
    counts: vec4<u32>, //.x = view mode (View::shader_mode); .y = bitcast f32 center longitude (flat mode); .z = the fill grid's cells along a cube face's side; .w = bitcast f32 opacity of the layer, scaling everything it draws
    params: vec4<f32>, //.x = flat-mode projection tunable (see projection.wgsl flat_half_height); .y = pattern period in physical pixels; .zw = viewport size in physical pixels
    proj_rot: vec4<f32>, //the azimuthal map's rotation (see projection.wgsl)
};

//an area's pattern and the color its marks draw in; matches PatternInstance in faces.rs
struct AreaPattern {
    color: vec4<f32>,
    id: u32,
};

//the per-view camera uniform and the layer's mode's colors and patterns per area, in AreaId order, owned by each view's FacesLayer for that layer
@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> colors: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> patterns: array<AreaPattern>;
//the fill grid (fill_grid.rs), view-independent, shared across views by the FacesProgram. points are f32 bits
@group(1) @binding(0) var<storage, read> grid_edges: array<vec4<u32>>; //two per edge: (v0, left area), (v1, right area), looking along v0->v1; NO_AREA for none
@group(1) @binding(1) var<storage, read> grid_cells: array<vec4<u32>>; //two per cell: (first, count in cell_edges, the anchor's area, 0), (anchor, 0)
@group(1) @binding(2) var<storage, read> cell_edges: array<u32>;

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(linear) ndc: vec2<f32>, //normalized device coordinates, only to find where the viewport sits in the framebuffer
};

//the globe's silhouette disk, or the flat map's period centered on the camera (the azimuthal map's square), as the globe and background passes draw them
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    var pos: vec3<f32>;
    if u.counts.x != 0u {
        pos = flat_map_vertex(vi, bitcast<f32>(u.counts.y), flat_half_width(u.counts.x, u.params.x), flat_half_height(u.counts.x, u.params.x));
    } else {
        pos = silhouette_vertex(vi, u.eye);
    }
    var out: VsOut;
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

//whether the short arc q->p crosses edge a-b: q and p on opposite sides of the edge's great circle, its ends on opposite sides of the arc's (an end on it counting as the negative side, alike for every edge meeting there, so the arc passing through a vertex crosses an even or odd count of its edges as it passes by it or across), and the two great circles meeting on both arcs rather than at the antipode. each plane's normal crosses an end with the difference of the ends, which f32 holds exactly for near ends: cross(a, b) of two unit vectors under a kilometer apart cancels to a normal tilted enough to move the edge pixels off its own line at a county's zoom, and leave specks along the arcs from the anchor through its corners. mirrors crossed in fill_grid.rs
fn edge_crossed(q: vec3<f32>, p: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> bool {
    let n_qp = cross(q, p - q);
    let n_ab = cross(a, b - a);
    if (dot(p, n_ab) > 0.0) == (dot(q, n_ab) > 0.0) || (dot(a, n_qp) > 0.0) == (dot(b, n_qp) > 0.0) {
        return false;
    }
    let x = cross(n_qp, n_ab);
    return (dot(x, q + p) > 0.0) == (dot(x, a + b) > 0.0);
}

//the area p lies in, or NO_AREA: its cell's anchor's, XORed with both sides of each edge crossed on the way to p. a spur, its area on both sides, XORs in nothing, so it is skipped untested. mirrors FillGrid::area_at
fn area_at(p: vec3<f32>, side: u32) -> u32 {
    let c = grid_cell(p, side);
    let head = grid_cells[2u * c];
    let q = bitcast<vec3<f32>>(grid_cells[2u * c + 1u].xyz);
    var area = head.z;
    for (var i = 0u; i < head.y; i = i + 1u) {
        let e = cell_edges[head.x + i];
        let e0 = grid_edges[2u * e];
        let e1 = grid_edges[2u * e + 1u];
        let sides = e0.w ^ e1.w;
        if sides != 0u && edge_crossed(q, p, bitcast<vec3<f32>>(e0.xyz), bitcast<vec3<f32>>(e1.xyz)) {
            area = area ^ sides;
        }
    }
    return area;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    //this pixel's place on the map, rebuilt from its position on screen
    let world = pixel_world(in.clip.xy, in.ndc);
    var p: vec3<f32>;
    var on_sphere = true;
    if u.counts.x != 0u {
        //flat map: rebuild the unit-sphere point drawn at the pixel's map-plane position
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
    let area = area_at(p, u.counts.z);
    if area >= u.area_count {
        discard;
    }
    let color = colors[area];
    let pattern = patterns[area];
    if color.a <= 0.0 && (pattern.id == 0u || pattern.color.a <= 0.0) {
        discard;
    }
    var cover = 0.0;
    switch pattern.id {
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
    //premultiplied, so where the fill is transparent a mark's antialiased edge fades in its own color, and the layer's opacity scales it all over the layers below
    let fill = vec4<f32>(target_rgb(color.rgb) * color.a, color.a);
    let mark = vec4<f32>(target_rgb(pattern.color.rgb) * pattern.color.a, pattern.color.a);
    return mix(fill, mark, cover) * bitcast<f32>(u.counts.w);
}

//the world point under the pixel at framebuffer position frag (a pixel center), given its interpolated normalized device coordinates ndc: on the map plane in the flat view, on the far plane on the globe, so the view ray from the eye through it is well conditioned. the viewport's origin in the framebuffer is a whole pixel, which ndc pins down despite its rounding, so the pixel's own coordinates, and with them the result, are exact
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
