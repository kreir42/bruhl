struct Uniforms {
    view_proj: mat4x4<f32>,
    eye_dir: vec3<f32>,
    horizon: f32,
    viewport: vec2<f32>, //render-target size in physical pixels
    center_lon: f32,     //flat mode: camera center longitude; sprites wrap to the period nearest it
    mode: u32,           //View::shader_mode()
    px_scale: f32,       //physical pixels per logical pixel; radii arrive in logical pixels
    proj_param: f32,     //the flat views' forward-projection parameter (see unit_to_flat)
    proj_rot: vec4<f32>, //the azimuthal map's rotation (see projection.wgsl)
};

//SpriteInstance::flags, mirrored in sprites.rs
const ROTATION_MASK: u32 = 3u;
const ROTATION_BEARING: u32 = 1u;
const ROTATION_SCREEN: u32 = 2u;
const SIZE_SURFACE: u32 = 4u;
const SIZE_DECAL: u32 = 8u;
const HIDDEN: u32 = 16u;
const DECAL_CELLS: u32 = 8u; //a decal's quad is cut into this many cells each way, mirrored in sprites.rs

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(1) @binding(0) var atlas: texture_2d<f32>; //premultiplied
@group(1) @binding(1) var atlas_sampler: sampler;
@group(1) @binding(2) var mask: texture_2d<f32>; //each icon's recolor weight, at its atlas rect

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) uv: vec2<f32>,                     //local quad coords in [-1,1]
    @location(2) tex: vec2<f32>,                    //the atlas coords under this corner, for an icon
    @location(3) @interpolate(flat) is_icon: u32,
    @location(4) secondary: vec4<f32>,
    @location(5) @interpolate(flat) is_decal: u32,
    @location(6) surface: vec3<f32>,                //a decal's point of the sphere, cut off the drawn map per fragment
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
    @location(0) pos_size: vec4<f32>, //xyz the unit point; w the radius, in logical pixels or (SIZE_SURFACE, SIZE_DECAL) radians
    @location(1) color: vec4<f32>,
    @location(2) secondary: vec4<f32>,
    @location(3) icon: vec4<u32>,     //atlas rect in texels (x, y, w, h); zero width draws a disk
    @location(4) angle: f32,          //radians clockwise, from north (ROTATION_BEARING) or from screen up (ROTATION_SCREEN)
    @location(5) flags: u32,
    @location(6) clamp_px: vec2<f32>, //SIZE_SURFACE: the radius's bounds in logical pixels; SIZE_DECAL: x the least radius drawn
) -> VsOut {
    var out: VsOut;
    let unit = pos_size.xyz;
    out.color = color;
    out.secondary = secondary;
    out.is_decal = 0u;
    out.surface = unit;
    if ((flags & HIDDEN) != 0u) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0); //hidden by placement: collapse the quad
        return out;
    }
    if ((flags & SIZE_DECAL) != 0u) {
        return decal_vertex(vi, unit, pos_size.w, color, icon, angle, clamp_px.x, out);
    }
    var pos = unit;
    if (u.mode != 0u) {
        let m = unit_to_flat(u.mode, unit, u.proj_param, u.proj_rot);
        //shift the sprite's longitude into the period nearest the camera, so a single stored copy serves any pan position
        var shift = period_shift(u.mode, m.x, u.center_lon);
        if (vi >= 6u) {
            shift = shift + select(-TAU, TAU, m.x - shift > u.center_lon);
        }
        pos = vec3<f32>(m.x - shift, m.y, 0.0);
    }
    let clip = u.view_proj * vec4<f32>(pos, 1.0);
    let c = corner(vi % 6u);
    let frame = ScreenFrame(u.view_proj, u.viewport, u.mode, u.proj_param, u.proj_rot);
    var radius = pos_size.w;
    if ((flags & SIZE_SURFACE) != 0u) {
        radius = clamp(pos_size.w * local_px_per_rad(frame, unit) / u.px_scale, clamp_px.x, clamp_px.y);
    }
    //an icon keeps its aspect, its longer side spanning the diameter, and turns its top toward up
    var extent = vec2<f32>(1.0, 1.0);
    var up = vec2<f32>(0.0, 1.0);
    out.is_icon = 0u;
    out.tex = vec2<f32>(0.0, 0.0);
    if (icon.z > 0u) {
        let size = vec2<f32>(icon.zw);
        extent = size / max(size.x, size.y);
        //the quad's +y is up on screen, the atlas's +y is down
        out.tex = (vec2<f32>(icon.xy) + (vec2<f32>(c.x, -c.y) * 0.5 + 0.5) * size) / vec2<f32>(textureDimensions(atlas));
        out.is_icon = 1u;
        let rotation = flags & ROTATION_MASK;
        if (rotation == ROTATION_BEARING) {
            up = bearing_dir(frame, unit, angle);
        } else if (rotation == ROTATION_SCREEN) {
            up = vec2<f32>(sin(angle), cos(angle));
        }
    }
    let local = c * extent * radius * u.px_scale;
    let offset_px = local.x * vec2<f32>(up.y, -up.x) + local.y * up;
    //pixel offset -> NDC offset, then scale by w so the sprite keeps a constant pixel size under perspective
    let ndc_offset = offset_px / (0.5 * u.viewport);
    out.clip_pos = vec4<f32>(clip.xy + ndc_offset * clip.w, clip.z, clip.w);
    let visibility = dot(unit, u.eye_dir) - u.horizon; //a point on a unit sphere is visible iff dot(p, eye_dir) > 1 / |eye|
    if (color.a <= 0.0 || radius <= 0.0 || visibility < 0.0) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0); //invisible or behind the globe: collapse the quad so it rasterizes nothing
    }
    out.uv = c;
    return out;
}

//a decal: its quad, DECAL_CELLS × DECAL_CELLS cells of 6 vertices (the second half of the vertices the flat view's copy one period over), laid out in the tangent plane at the marker in radians, its top along the bearing angle, and every vertex projected. hidden whole where it draws smaller than min_px, or lies wholly behind the globe
fn decal_vertex(vi: u32, unit: vec3<f32>, radius: f32, color: vec4<f32>, icon: vec4<u32>, angle: f32, min_px: f32, base: VsOut) -> VsOut {
    var out = base;
    let frame = ScreenFrame(u.view_proj, u.viewport, u.mode, u.proj_param, u.proj_rot);
    let per_copy = DECAL_CELLS * DECAL_CELLS * 6u;
    let k = vi % per_copy;
    let cell = k / 6u;
    let g = (vec2<f32>(f32(cell % DECAL_CELLS), f32(cell / DECAL_CELLS)) + (corner(k % 6u) * 0.5 + 0.5)) / f32(DECAL_CELLS);
    let c = g * 2.0 - 1.0;
    var extent = vec2<f32>(1.0, 1.0);
    out.is_icon = 0u;
    out.tex = vec2<f32>(0.0, 0.0);
    if (icon.z > 0u) {
        let size = vec2<f32>(icon.zw);
        extent = size / max(size.x, size.y);
        out.tex = (vec2<f32>(icon.xy) + vec2<f32>(g.x, 1.0 - g.y) * size) / vec2<f32>(textureDimensions(atlas));
        out.is_icon = 1u;
    }
    let east = local_east(unit);
    let north = cross(unit, east);
    let right = east * cos(angle) - north * sin(angle);
    let p = warp(unit, right, c * extent * radius);
    out.clip_pos = warped_clip(frame, u.center_lon, unit, p, vi >= per_copy);
    out.uv = c;
    out.is_decal = 1u;
    out.surface = p;
    let horizon = clamp(u.horizon, -1.0, 1.0);
    let behind = atan2(length(cross(unit, u.eye_dir)), dot(unit, u.eye_dir)) - radius > atan2(sqrt(1.0 - horizon * horizon), horizon);
    if (color.a <= 0.0 || radius <= 0.0 || radius * local_px_per_rad(frame, unit) / u.px_scale < min_px || (u.mode == 0u && behind)) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    }
    return out;
}

//premultiplied output, blended with PREMULTIPLIED_ALPHA_BLENDING. a decal's fragments off the drawn map are cut, and its disk's edge is antialiased over a pixel, as its size on screen varies
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let r = length(in.uv);
    let r_per_px = fwidth(r);
    if (in.is_decal != 0u && !on_map(u.mode, normalize(in.surface), u.eye_dir, u.horizon, u.proj_param)) {
        discard;
    }
    if (in.is_icon != 0u) {
        //explicit levels: this branch is not in uniform control flow
        let t = textureSampleLevel(atlas, atlas_sampler, in.tex, 0.0);
        let weight = textureSampleLevel(mask, atlas_sampler, in.tex, 0.0).r;
        let tint = target_color(mix(in.color, in.secondary, weight));
        return t * vec4<f32>(tint.rgb * tint.a, tint.a);
    }
    if (r > 1.0) {
        discard; //outside the circular sprite
    }
    var rgb = in.color.rgb;
    if (r > 0.72) {
        rgb = rgb * 0.55; //darker rim for definition against the globe
    }
    var alpha = in.color.a * smoothstep(1.0, 0.82, r); //anti-aliased outer edge
    if (in.is_decal != 0u) {
        alpha = in.color.a * clamp((1.0 - r) / max(r_per_px, 1e-6), 0.0, 1.0);
    }
    return vec4<f32>(target_rgb(rgb) * alpha, alpha);
}
