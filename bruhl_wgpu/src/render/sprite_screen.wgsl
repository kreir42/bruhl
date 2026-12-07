//screen-space math the sprite and text passes place markers and labels with: a marker's on-screen bearing direction, the view's local scales around a point, and the way a turned glyph faces. prepended after projection.wgsl to sprites.wgsl and text.wgsl, and to the parity harness in projection_parity.rs; pick.rs mirrors local_scales on the CPU

const TANGENT_STEP: f32 = 1e-3; //radians stepped along the surface to read a direction or scale off the screen
const MIN_SCREEN_STEP: f32 = 1e-6; //physical pixels; a step foreshortened below this names no direction

//what places a sphere point on screen in one view
struct ScreenFrame {
    view_proj: mat4x4<f32>,
    viewport: vec2<f32>, //physical pixels
    mode: u32,           //View::shader_mode()
    proj_param: f32,
    proj_rot: vec4<f32>, //the azimuthal map's rotation (see projection.wgsl)
};

//where the unit point p lands, in physical pixels from the viewport's center, y up. in the repeating flat views its longitude is unwrapped to the period nearest near_lon, so two nearby points never straddle the seam
fn screen_point(f: ScreenFrame, p: vec3<f32>, near_lon: f32) -> vec2<f32> {
    var clip: vec4<f32>;
    if (f.mode == 0u) {
        clip = f.view_proj * vec4<f32>(p, 1.0);
    } else {
        let m = unit_to_flat(f.mode, p, f.proj_param, f.proj_rot);
        clip = f.view_proj * vec4<f32>(m.x - period_shift(f.mode, m.x, near_lon), m.y, 0.0, 1.0);
    }
    return clip.xy / clip.w * 0.5 * f.viewport;
}

//the on-screen displacement of a TANGENT_STEP step from p along the unit tangent t
fn screen_step(f: ScreenFrame, p: vec3<f32>, t: vec3<f32>) -> vec2<f32> {
    let lon = unit_to_flat(f.mode, p, f.proj_param, f.proj_rot).x;
    return screen_point(f, normalize(p + t * TANGENT_STEP), lon) - screen_point(f, p, lon);
}

//local east at p (east is -Z at lon 0); at a pole, where east is undefined, -Z
fn local_east(p: vec3<f32>) -> vec3<f32> {
    let e = cross(vec3<f32>(0.0, 1.0, 0.0), p);
    if (length(e) < 1e-6) {
        return vec3<f32>(0.0, 0.0, -1.0);
    }
    return normalize(e);
}

//physical pixels per radian of surface around p: north-south in x, east-west in y
fn local_scales(f: ScreenFrame, p: vec3<f32>) -> vec2<f32> {
    let east = local_east(p);
    let north = cross(p, east);
    return vec2<f32>(length(screen_step(f, p, north)), length(screen_step(f, p, east))) / TANGENT_STEP;
}

//the larger of the two local scales
fn local_px_per_rad(f: ScreenFrame, p: vec3<f32>) -> f32 {
    let s = local_scales(f, p);
    return max(s.x, s.y);
}

//the unit screen direction (y up) of bearing radians clockwise from north at p; screen up at a pole, where a bearing names no direction, and where the step foreshortens to nothing
fn bearing_dir(f: ScreenFrame, p: vec3<f32>, bearing: f32) -> vec2<f32> {
    let e = cross(vec3<f32>(0.0, 1.0, 0.0), p);
    if (length(e) < 1e-6) {
        return vec2<f32>(0.0, 1.0);
    }
    let east = normalize(e);
    let d = screen_step(f, p, cross(p, east) * cos(bearing) + east * sin(bearing));
    if (length(d) < MIN_SCREEN_STEP) {
        return vec2<f32>(0.0, 1.0);
    }
    return normalize(d);
}

//the unit screen direction (y up) a step from p along the unit tangent t runs, screen right where the step foreshortens to nothing. a turned glyph faces this way; pick.rs mirrors it as Screen::step_dir
fn step_dir(f: ScreenFrame, p: vec3<f32>, t: vec3<f32>) -> vec2<f32> {
    let d = screen_step(f, p, t);
    if (length(d) < MIN_SCREEN_STEP) {
        return vec2<f32>(1.0, 0.0);
    }
    return normalize(d);
}

//the exponential map at anchor: the unit point reached by walking length(plane) radians from anchor along the great circle leaving it in the direction plane of its tangent plane, x along the unit tangent x_axis and y along cross(anchor, x_axis). a warped glyph's or decal's grid runs through this, so it lies on the sphere as if painted there. mirrors sphere::primitives::exp_map
fn warp(anchor: vec3<f32>, x_axis: vec3<f32>, plane: vec2<f32>) -> vec3<f32> {
    let d = length(plane);
    if (d < 1e-7) {
        return anchor;
    }
    let dir = (x_axis * plane.x + cross(anchor, x_axis) * plane.y) / d;
    return normalize(anchor * cos(d) + dir * sin(d));
}

//the clip position of the unit point p of a shape warped around anchor. on the repeating flat views p's longitude is unwrapped to the anchor's, so a shape straddling the seam stays whole, and the shape goes to the anchor's period nearest center_lon, or with copy to the next one past the camera, as those views draw every sprite and glyph twice
fn warped_clip(f: ScreenFrame, center_lon: f32, anchor: vec3<f32>, p: vec3<f32>, copy: bool) -> vec4<f32> {
    if (f.mode == 0u) {
        return f.view_proj * vec4<f32>(p, 1.0);
    }
    let a = unit_to_flat(f.mode, anchor, f.proj_param, f.proj_rot).x;
    let m = unit_to_flat(f.mode, p, f.proj_param, f.proj_rot);
    var shift = period_shift(f.mode, a, center_lon);
    if (copy && flat_repeats(f.mode)) {
        shift = shift + select(-TAU, TAU, a - shift > center_lon);
    }
    let x = m.x - period_shift(f.mode, m.x, a) - shift;
    return f.view_proj * vec4<f32>(x, m.y, 0.0, 1.0);
}

//whether the unit point p of a warped shape lies on the drawn map: in front of the globe's horizon, or within the azimuthal map's radius of its center (eye_dir and horizon as the uniforms give them, see CameraFrame), or within the cylindrical flat map's band. a warped shape is cut here per fragment rather than culled whole, so one crossing the globe's limb or a flat map's edge draws up to it
fn on_map(mode: u32, p: vec3<f32>, eye_dir: vec3<f32>, horizon: f32, proj_param: f32) -> bool {
    if (mode == 0u || mode == AZIMUTHAL) {
        return dot(p, eye_dir) >= horizon;
    }
    return abs(unit_to_flat(mode, p, proj_param, vec4<f32>(0.0, 0.0, 0.0, 1.0)).y) <= flat_half_height(mode, proj_param);
}
