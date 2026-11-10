struct Uniforms {
    view_proj: mat4x4<f32>,
    eye_dir: vec3<f32>,
    horizon: f32,
    viewport: vec2<f32>, //render-target size in physical pixels
    center_lon: f32,     //flat mode: camera center longitude; labels wrap to the period nearest it
    mode: u32,           //0 = globe, 1/2 = flat
    px_scale: f32,       //physical pixels per logical pixel; sizes and offsets arrive in logical pixels
    proj_param: f32,     //the flat views' forward-projection parameter (see unit_to_flat)
};

//GlyphInstance::flags, mirrored in text.rs
const SIZE_FIT: u32 = 1u;
const HIDDEN: u32 = 2u;
const TURNED: u32 = 4u;
//the glyph atlas's distance fields, mirrored in fonts.rs
const SDF_EM: f32 = 32.0;
const SDF_SPREAD: f32 = 8.0;

@group(0) @binding(0) var<uniform> u: Uniforms; //the sprite pass's camera uniform
@group(1) @binding(0) var glyphs: texture_2d<f32>; //one signed distance field per glyph, 0.5 on the outline
@group(1) @binding(1) var glyph_sampler: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) tex: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) halo: vec4<f32>,
    @location(3) @interpolate(flat) px_per_texel: f32, //physical pixels per atlas texel at this label's size
    @location(4) @interpolate(flat) halo_px: f32,      //physical pixels
};

//two triangles covering [0,1]
fn corner(i: u32) -> vec2<f32> {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
    );
    return corners[i];
}

//one instance per glyph: a rigid quad placed around its label's anchor, which is projected here like a sprite's position: screen-aligned, or under TURNED centred on its anchor and turned to the screen direction of its tangent there. the flat view draws each instance twice (vertex_index 6..12 is the copy one period away), as the sprite pass does
@vertex
fn vs_main(
    @builtin(vertex_index) vi: u32,
    @location(0) anchor_size: vec4<f32>,  //xyz the anchor's unit point; w the em size, logical pixels or (SIZE_FIT) radians of surface
    @location(1) min_extent: vec4<f32>,   //the glyph quad's lower-left corner and size, em, from the text box's centre, y up
    @location(2) offset_clamp: vec4<f32>, //xy the label's shift off its anchor, logical pixels, y up (under TURNED along and across the glyph); zw (SIZE_FIT) the em size's bounds
    @location(3) color: vec4<f32>,
    @location(4) halo: vec4<f32>,
    @location(5) atlas: vec4<u32>,        //the glyph's field in the atlas, texels (x, y, w, h)
    @location(6) halo_px: f32,
    @location(7) flags: u32,
    @location(8) tangent: vec3<f32>,      //under TURNED, the unit tangent the glyph faces along
) -> VsOut {
    var out: VsOut;
    let f = ScreenFrame(u.view_proj, u.viewport, u.mode, u.proj_param);
    let unit = anchor_size.xyz;
    //a fitted label's em size follows the surface at the smaller of the two local scales, so it shrinks where the projection foreshortens the area
    var em = anchor_size.w;
    if ((flags & SIZE_FIT) != 0u) {
        let s = local_scales(f, unit);
        em = clamp(anchor_size.w * min(s.x, s.y) / u.px_scale, offset_clamp.z, offset_clamp.w);
    }
    let c = corner(vi % 6u);
    var glyph = (min_extent.xy + c * min_extent.zw) * em; //logical pixels from the text box's centre, y up
    var offset = offset_clamp.xy;
    if ((flags & TURNED) != 0u) {
        let dir = step_dir(f, unit, tangent);
        let up = vec2<f32>(-dir.y, dir.x);
        glyph = dir * glyph.x + up * glyph.y;
        offset = dir * offset.x + up * offset.y;
    }
    var pos = unit;
    if (u.mode != 0u) {
        let m = unit_to_flat(u.mode, unit, u.proj_param);
        var shift = round((m.x - u.center_lon) / TAU) * TAU;
        if (vi >= 6u) {
            shift = shift + select(-TAU, TAU, m.x - shift > u.center_lon);
        }
        pos = vec3<f32>(m.x - shift, m.y, 0.0);
    }
    let clip = u.view_proj * vec4<f32>(pos, 1.0);
    let offset_px = (glyph + offset) * u.px_scale;
    out.clip_pos = vec4<f32>(clip.xy + offset_px / (0.5 * u.viewport) * clip.w, clip.z, clip.w);
    //the quad's +y is up on screen, the atlas's +y is down
    out.tex = (vec2<f32>(atlas.xy) + vec2<f32>(c.x, 1.0 - c.y) * vec2<f32>(atlas.zw)) / vec2<f32>(textureDimensions(glyphs));
    out.px_per_texel = em * u.px_scale / SDF_EM;
    out.halo_px = min(halo_px * u.px_scale, SDF_SPREAD * out.px_per_texel); //the field ends SDF_SPREAD texels past the outline
    out.color = color;
    out.halo = halo;
    let visibility = dot(unit, u.eye_dir) - u.horizon;
    if ((flags & HIDDEN) != 0u || em <= 0.0 || visibility < 0.0) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0); //culled, empty or behind the globe: collapse the quad so it rasterizes nothing
    }
    return out;
}

//the text over its halo, both cut from the one distance field with a pixel of coverage antialiasing; premultiplied output, blended with PREMULTIPLIED_ALPHA_BLENDING
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let field = textureSample(glyphs, glyph_sampler, in.tex).r;
    let d = (field - 0.5) * 2.0 * SDF_SPREAD * in.px_per_texel; //physical pixels inside the outline
    let text_a = in.color.a * clamp(d + 0.5, 0.0, 1.0);
    let halo_a = in.halo.a * clamp(d + in.halo_px + 0.5, 0.0, 1.0) * (1.0 - text_a);
    return vec4<f32>(in.color.rgb * text_a + in.halo.rgb * halo_a, text_a + halo_a);
}
