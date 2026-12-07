struct Uniforms {
    view_proj: mat4x4<f32>,
    eye_dir: vec3<f32>,
    horizon: f32,
    viewport: vec2<f32>, //render-target size in physical pixels
    center_lon: f32,     //flat mode: camera center longitude; segments wrap to the period nearest it
    mode: u32,           //View::shader_mode(): 0 = globe, 1/2 = the cylindrical flat maps, 3 = the azimuthal one
    px_scale: f32,       //physical pixels per logical pixel; widths and dash lengths arrive in logical pixels
    px_per_rad: f32,     //physical pixels per radian of arc at the view center; converts arc length to dash phase
    view_cap_cos: f32,   //globe: the cosine of view_cap; -1 = no cut
    view_cap: f32,       //globe: the radius round eye_dir past which nothing is on screen, in radians

};

@group(0) @binding(0) var<uniform> u: Uniforms;

const TAU: f32 = 6.2831853;
const FEATHER: f32 = 1.0; //quad margin past the line's half-width, in physical pixels, for the antialiased rim

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) @interpolate(linear) local: vec2<f32>, //(along, across) the segment from endpoint a, in physical pixels; screen-linear, so interpolation reproduces it exactly
    @location(1) @interpolate(flat) color: vec4<f32>,
    @location(2) @interpolate(flat) seg: vec4<f32>,     //(screen length, width) in physical pixels, then the arc length (radians) at a and at b
    @location(3) @interpolate(flat) vis: vec2<f32>,     //horizon visibility at a and b
    @location(4) @interpolate(flat) dash: vec2<f32>,    //(on, off) in physical pixels; 0 = solid
};

//an arc's piece within the view cap: the arc is a cos t + u sin t for t in [0, angle], and the piece is t in [t.x, t.y], empty when t.x > t.y
struct CapPiece {
    u: vec3<f32>, //in the arc's plane, a quarter turn from a toward b
    angle: f32,
    t: vec2<f32>,
};

//the arc a -> b's piece within the cap: its great circle passes delta from eye_dir, nearest at phi along it from a, and by the spherical Pythagoras cos(view_cap) = cos(delta) cos(half) it is within the cap half either side of there. written in sines of small angles, as f32 keeps those where it loses cosines near 1. the window can't wrap into [0, angle]: angle <= PI and half < PI / 2
fn cap_piece(a: vec3<f32>, b: vec3<f32>) -> CapPiece {
    var piece: CapPiece;
    let n = cross(a, b);
    piece.angle = atan2(length(n), dot(a, b));
    piece.t = vec2<f32>(1.0, 0.0);
    if (length(n) < 1e-12) {
        return piece;
    }
    piece.u = normalize(cross(n, a));
    let delta = asin(clamp(abs(dot(normalize(n), u.eye_dir)), 0.0, 1.0));
    if (delta >= u.view_cap) {
        return piece;
    }
    let phi = atan2(dot(piece.u, u.eye_dir), dot(a, u.eye_dir));
    let half = 2.0 * asin(sqrt(sin(0.5 * (u.view_cap + delta)) * sin(0.5 * (u.view_cap - delta)) / cos(delta)));
    piece.t = vec2<f32>(max(0.0, phi - half), min(piece.angle, phi + half));
    return piece;
}

//(end, side) of the quad corner: end 0 = a, 1 = b; side -1/+1 across the line
fn corner(i: u32) -> vec2<f32> {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
    );
    return corners[i];
}

//one instance per segment, expanded to a screen-aligned quad around the capsule of the line's width. a cylindrical flat view draws each instance twice (vertex_index 6..12 is the second copy), the second one period away on the far side of the camera, so a segment cut by the window's edge at full zoom-out shows on both edges; the azimuthal map is drawn once, where it lies
@vertex
fn vs_main(
    @builtin(vertex_index) vi: u32,
    @location(0) a_s0: vec4<f32>,
    @location(1) b_s1: vec4<f32>,
    @location(2) color: vec4<f32>,
    @location(3) style: vec4<f32>, //(width, dash on, dash off, anchor_x), logical pixels
) -> VsOut {
    var out: VsOut;
    var a = a_s0.xyz;
    var b = b_s1.xyz;
    var s = vec2<f32>(a_s0.w, b_s1.w);
    var cut = false;
    if (u.mode == 0u && min(dot(a, u.eye_dir), dot(b, u.eye_dir)) < u.view_cap_cos) {
        //zoomed in, the eye is so near the surface that a chord's sag below its arc moves it on screen: draw only the arc's piece on screen, short enough there for its chord to be the arc
        let piece = cap_piece(a, b);
        cut = piece.t.x > piece.t.y;
        s = mix(vec2<f32>(s.x), vec2<f32>(s.y), piece.t / max(piece.angle, 1e-9));
        let a0 = a;
        //normalized: WGSL's sin and cos may be off by 2^-11, which keeps the point in the arc's plane but takes it off the sphere, toward or away from an eye this near
        a = normalize(cos(piece.t.x) * a0 + sin(piece.t.x) * piece.u);
        b = normalize(cos(piece.t.y) * a0 + sin(piece.t.y) * piece.u);
    }
    let vis = vec2<f32>(dot(a, u.eye_dir) - u.horizon, dot(b, u.eye_dir) - u.horizon); //a point on a unit sphere is visible iff dot(p, eye_dir) > 1 / |eye|
    if (u.mode == 1u || u.mode == 2u) {
        //shift the whole segment (anchored by a shared longitude) into the period nearest the camera, so a single stored copy serves any pan position
        let anchor = style.w;
        var shift = round((anchor - u.center_lon) / TAU) * TAU;
        if (vi >= 6u) {
            shift = shift + select(-TAU, TAU, anchor - shift > u.center_lon);
        }
        a.x = a.x - shift;
        b.x = b.x - shift;
    }
    let ca = u.view_proj * vec4<f32>(a, 1.0);
    let cb = u.view_proj * vec4<f32>(b, 1.0);
    let half = 0.5 * u.viewport;
    let sa = ca.xy / ca.w * half;
    let sb = cb.xy / cb.w * half;
    let d = sb - sa;
    let len = length(d);
    var dir = vec2<f32>(1.0, 0.0);
    if (len > 1e-4) {
        dir = d / len;
    }
    let width = style.x * u.px_scale;
    let r = max(0.5 * width, 0.5) + FEATHER;
    let c = corner(vi % 6u);
    let along = select(-r, len + r, c.x > 0.5);
    let across = c.y * r;
    let p = sa + dir * along + vec2<f32>(-dir.y, dir.x) * across;
    let clip = select(ca, cb, c.x > 0.5);
    out.clip_pos = vec4<f32>(p / half * clip.w, clip.z, clip.w);
    if (color.a <= 0.0 || max(vis.x, vis.y) < 0.0 || cut) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0); //invisible or wholly behind the globe: collapse the quad so it rasterizes nothing
    }
    out.local = vec2<f32>(along, across);
    out.color = target_color(color);
    out.seg = vec4<f32>(len, width, s.x, s.y);
    out.vis = vis;
    out.dash = style.yz * u.px_scale;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let len = in.seg.x;
    let along = clamp(in.local.x, 0.0, len);
    var t = 0.0;
    if (len > 1e-4) {
        t = along / len;
    }
    if (mix(in.vis.x, in.vis.y, t) < 0.0) {
        discard; //occluded by the globe
    }
    //distance to the segment gives round caps and, where consecutive segments overlap, round joins
    let dist = length(vec2<f32>(in.local.x - along, in.local.y));
    let width = in.seg.y;
    let half_width = max(0.5 * width, 0.5);
    var coverage = clamp(half_width + 0.5 - dist, 0.0, 1.0) * min(width, 1.0); //a sub-pixel line draws one pixel wide at proportionally lower alpha
    let on = in.dash.x;
    let off = in.dash.y;
    if (on > 0.0 && off > 0.0) {
        //dash phase follows the arc length, so the pattern runs on unbroken from segment to segment
        let s = mix(in.seg.z, in.seg.w, t) * u.px_per_rad;
        let period = on + off;
        let phase = s - floor(s / period) * period;
        var inside = -min(phase - on, period - phase); //signed distance into the nearest dash, in pixels
        if (phase < on) {
            inside = min(phase, on - phase);
        }
        coverage = coverage * clamp(inside + 0.5, 0.0, 1.0);
    }
    if (coverage <= 0.0) {
        discard;
    }
    return vec4<f32>(in.color.rgb, in.color.a * coverage);
}
