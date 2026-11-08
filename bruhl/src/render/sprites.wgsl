struct Uniforms {
    view_proj: mat4x4<f32>,
    eye_dir: vec3<f32>,
    horizon: f32,
    viewport: vec2<f32>, //render-target size in physical pixels
    center_lon: f32,     //flat mode: camera center longitude; sprites wrap to the period nearest it
    mode: u32,           //0 = globe, 1/2 = flat
    px_scale: f32,       //physical pixels per logical pixel; radii arrive in logical pixels
    proj_param: f32,     //the flat views' forward-projection parameter (see unit_to_flat)
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) uv: vec2<f32>, //local quad coords in [-1,1]
};

//two triangles covering [-1,1]
fn corner(i: u32) -> vec2<f32> {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    return corners[i];
}

//one instance per sprite, positioned by its unit-sphere point in every view. the flat view projects it here and draws each instance twice (vertex_index 6..12 is the second copy), the second one period away on the far side of the camera, so a sprite cut by the window's edge at full zoom-out shows on both edges
@vertex
fn vs_main(
    @builtin(vertex_index) vi: u32,
    @location(0) pos_radius: vec4<f32>,
    @location(1) color: vec4<f32>,
) -> VsOut {
    var out: VsOut;
    let unit = pos_radius.xyz;
    var pos = unit;
    if (u.mode != 0u) {
        let m = unit_to_flat(u.mode, unit, u.proj_param);
        //shift the sprite's longitude into the period nearest the camera, so a single stored copy serves any pan position
        var shift = round((m.x - u.center_lon) / TAU) * TAU;
        if (vi >= 6u) {
            shift = shift + select(-TAU, TAU, m.x - shift > u.center_lon);
        }
        pos = vec3<f32>(m.x - shift, m.y, 0.0);
    }
    let clip = u.view_proj * vec4<f32>(pos, 1.0);
    let c = corner(vi % 6u);
    //pixel radius -> NDC offset, then scale by w so the sprite keeps a constant pixel size under perspective
    let ndc_offset = c * pos_radius.w * u.px_scale / (0.5 * u.viewport);
    out.clip_pos = vec4<f32>(clip.xy + ndc_offset * clip.w, clip.z, clip.w);
    let visibility = dot(unit, u.eye_dir) - u.horizon; //a point on a unit sphere is visible iff dot(p, eye_dir) > 1 / |eye|
    if (color.a <= 0.0 || pos_radius.w <= 0.0 || visibility < 0.0) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0); //invisible or behind the globe: collapse the quad so it rasterizes nothing
    }
    out.color = color;
    out.uv = c;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let r = length(in.uv);
    if (r > 1.0) {
        discard; //outside the circular sprite
    }
    var rgb = in.color.rgb;
    if (r > 0.72) {
        rgb = rgb * 0.55; //darker rim for definition against the globe
    }
    let alpha = in.color.a * smoothstep(1.0, 0.82, r); //anti-aliased outer edge
    return vec4<f32>(rgb, alpha);
}
