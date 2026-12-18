struct Uniforms {
    view_proj: mat4x4<f32>,
    eye_dir: vec3<f32>,
    horizon: f32,
    viewport: vec2<f32>, //render-target size in physical pixels
    center_lon: f32,     //flat mode: camera center longitude; labels wrap to the period nearest it
    mode: u32,           //View::shader_mode()
    px_scale: f32,       //physical pixels per logical pixel; sizes and offsets arrive in logical pixels
    proj_param: f32,     //the flat views' forward-projection parameter (see unit_to_flat)
    proj_rot: vec4<f32>, //the azimuthal map's rotation (see projection.wgsl)
};

//GlyphInstance::flags, mirrored in text.rs
const SIZE_FIT: u32 = 1u;
const HIDDEN: u32 = 2u;
const TURNED: u32 = 4u;
const WARPED: u32 = 8u;
const GLYPH_CELLS: u32 = 4u; //a warped glyph's quad is cut into this many cells each way, mirrored in text.rs
//the glyph atlas's distance fields, mirrored in fonts.rs
const SDF_EM: f32 = 32.0;
const SDF_SPREAD: f32 = 8.0;
override HALO_PASS: bool = false; //each text run draws its halos first, then its fills over them, so a glyph's halo never obscures the glyph before it

@group(0) @binding(0) var<uniform> u: Uniforms; //the sprite pass's camera uniform
@group(1) @binding(0) var glyphs: texture_2d<f32>; //one signed distance field per glyph, 0.5 on the outline
@group(1) @binding(1) var glyph_sampler: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) tex: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) halo: vec4<f32>,
    @location(3) @interpolate(flat) px_per_texel: f32, //physical pixels per atlas texel at this label's size; negative for a warped glyph, whose scale varies across it and is found per fragment
    @location(4) @interpolate(flat) halo_px: f32,      //physical pixels, or for a warped glyph atlas texels
    @location(5) surface: vec3<f32>,                   //a warped glyph's point of the sphere, cut off the drawn map per fragment
};

//two triangles covering [0,1]
fn corner(i: u32) -> vec2<f32> {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
    );
    return corners[i];
}

//one instance per glyph: a rigid quad placed around its label's anchor, which is projected here like a sprite's position: screen-aligned, or under TURNED centered on its anchor and turned to the screen direction of its tangent there. under WARPED the glyph is painted on the map instead: its quad, GLYPH_CELLS × GLYPH_CELLS cells of 6 vertices, laid out in the tangent plane at its anchor (x along tangent) and every vertex projected. the flat view draws each instance twice (the second half of the vertices is the copy one period away), as the sprite pass does
@vertex
fn vs_main(
    @builtin(vertex_index) vi: u32,
    @location(0) anchor_size: vec4<f32>,  //xyz the anchor's unit point; w the em size, logical pixels or (SIZE_FIT, WARPED) radians of surface
    @location(1) min_extent: vec4<f32>,   //the glyph quad's lower-left corner and size, em, from the text box's center, y up
    @location(2) offset_clamp: vec4<f32>, //xy the label's shift off its anchor, logical pixels, y up (under TURNED along and across the glyph; under WARPED em, along and across tangent); zw (SIZE_FIT) the em size's bounds
    @location(3) color: vec4<f32>,
    @location(4) halo: vec4<f32>,
    @location(5) atlas: vec4<u32>,        //the glyph's field in the atlas, texels (x, y, w, h)
    @location(6) halo_px: f32,            //logical pixels, or under WARPED em
    @location(7) flags: u32,
    @location(8) tangent: vec3<f32>,      //under TURNED, the unit tangent the glyph faces along; under WARPED, the x axis of the plane it is laid out in
) -> VsOut {
    var out: VsOut;
    let f = ScreenFrame(u.view_proj, u.viewport, u.mode, u.proj_param, u.proj_rot);
    let unit = anchor_size.xyz;
    //a fitted label's em size follows the surface at the smaller of the two local scales, so it shrinks where the projection foreshortens the area
    var em = anchor_size.w;
    if ((flags & SIZE_FIT) != 0u) {
        let s = local_scales(f, unit);
        em = clamp(anchor_size.w * min(s.x, s.y) / u.px_scale, offset_clamp.z, offset_clamp.w);
    }
    out.color = target_color(color);
    out.halo = target_color(halo);
    if ((flags & WARPED) != 0u) {
        //a cell of the glyph's grid, laid out in the tangent plane at its anchor in radians (anchor_size.w per em, the offset in em) and walked onto the sphere
        let per_copy = GLYPH_CELLS * GLYPH_CELLS * 6u;
        let k = vi % per_copy;
        let cell = k / 6u;
        let g = (vec2<f32>(f32(cell % GLYPH_CELLS), f32(cell / GLYPH_CELLS)) + corner(k % 6u)) / f32(GLYPH_CELLS);
        let p = warp(unit, tangent, (min_extent.xy + g * min_extent.zw + offset_clamp.xy) * anchor_size.w);
        out.clip_pos = warped_clip(f, u.center_lon, unit, p, vi >= per_copy);
        out.tex = (vec2<f32>(atlas.xy) + vec2<f32>(g.x, 1.0 - g.y) * vec2<f32>(atlas.zw)) / vec2<f32>(textureDimensions(glyphs));
        out.px_per_texel = -1.0;
        out.halo_px = min(halo_px * SDF_EM, SDF_SPREAD);
        out.surface = p;
        if ((flags & HIDDEN) != 0u || anchor_size.w <= 0.0 || (HALO_PASS && (halo.a <= 0.0 || halo_px <= 0.0))) {
            out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
        }
        return out;
    }
    out.surface = unit;
    let c = corner(vi % 6u);
    var glyph = (min_extent.xy + c * min_extent.zw) * em; //logical pixels from the text box's center, y up
    var offset = offset_clamp.xy;
    if ((flags & TURNED) != 0u) {
        let dir = step_dir(f, unit, tangent);
        let up = vec2<f32>(-dir.y, dir.x);
        glyph = dir * glyph.x + up * glyph.y;
        offset = dir * offset.x + up * offset.y;
    }
    var pos = unit;
    if (u.mode != 0u) {
        let m = unit_to_flat(u.mode, unit, u.proj_param, u.proj_rot);
        var shift = period_shift(u.mode, m.x, u.center_lon);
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
    let visibility = dot(unit, u.eye_dir) - u.horizon;
    if ((flags & HIDDEN) != 0u || em <= 0.0 || visibility < 0.0 || (HALO_PASS && (halo.a <= 0.0 || halo_px <= 0.0))) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0); //culled, empty or behind the globe: collapse the quad so it rasterizes nothing
    }
    return out;
}

//the halo or the text fill, cut from the one distance field with a pixel of coverage antialiasing; premultiplied output, blended with PREMULTIPLIED_ALPHA_BLENDING (halos are drawn in their own pass before fills, so neighbouring glyphs' halos never paint over earlier fills). a warped glyph's scale varies across it, foreshortened at the limb, so its pixels per texel come from the field's own rate of change on screen, and its fragments off the drawn map are cut
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let field = textureSample(glyphs, glyph_sampler, in.tex).r;
    let texels = (field - 0.5) * 2.0 * SDF_SPREAD; //atlas texels inside the outline
    let rate = length(vec2<f32>(dpdx(texels), dpdy(texels))); //texels per physical pixel across the outline
    var px_per_texel = in.px_per_texel;
    var halo_px = in.halo_px;
    if (px_per_texel < 0.0) {
        if (!on_map(u.mode, normalize(in.surface), u.eye_dir, u.horizon, u.proj_param)) {
            discard;
        }
        px_per_texel = 1.0 / max(rate, 1e-4);
        halo_px = in.halo_px * px_per_texel;
    }
    let d = texels * px_per_texel; //physical pixels inside the outline
    if (HALO_PASS) {
        let halo_a = in.halo.a * clamp(d + halo_px + 0.5, 0.0, 1.0);
        return vec4<f32>(in.halo.rgb * halo_a, halo_a);
    }
    let text_a = in.color.a * clamp(d + 0.5, 0.0, 1.0);
    return vec4<f32>(in.color.rgb * text_a, text_a);
}
