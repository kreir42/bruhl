struct Uniforms {
    view_proj: mat4x4<f32>,
    eye_dir: vec3<f32>,
    horizon: f32,
    viewport: vec2<f32>, //render-target size in physical pixels
    center_lon: f32,     //flat mode: camera center longitude; sprites wrap to the period nearest it
    mode: u32,           //0 = globe, 1/2 = flat
    px_scale: f32,       //physical pixels per logical pixel; radii arrive in logical pixels
};

@group(0) @binding(0) var<uniform> u: Uniforms;

const TAU: f32 = 6.2831853;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) uv: vec2<f32>,      //local quad coords in [-1,1]
    @location(2) visibility: f32,
};

//two triangles covering [-1,1]
fn corner(i: u32) -> vec2<f32> {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    return corners[i];
}

@vertex
fn vs_main(
    @builtin(vertex_index) vi: u32,
    @location(0) center: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) radius: f32,
) -> VsOut {
    var out: VsOut;
    //flat mode: shift the sprite's longitude into the period nearest the camera, so a single stored copy serves any pan position
    var pos = center;
    if (u.mode != 0u) {
        pos.x = pos.x - round((pos.x - u.center_lon) / TAU) * TAU;
    }
    let clip = u.view_proj * vec4<f32>(pos, 1.0);
    let c = corner(vi);
    //pixel radius -> NDC offset, then scale by w so the sprite keeps a constant pixel size under perspective
    let ndc_offset = c * radius * u.px_scale / (0.5 * u.viewport);
    out.clip_pos = vec4<f32>(clip.xy + ndc_offset * clip.w, clip.z, clip.w);
    out.color = color;
    out.uv = c;
    out.visibility = dot(center, u.eye_dir) - u.horizon;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if (in.visibility < 0.0) {
        discard; //hidden by globe
    }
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
