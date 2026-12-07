//colors arrive as the embedder gave them (Color): sRGB-encoded, straight alpha. an sRGB target encodes what a fragment writes, so for one they are decoded to linear light first, and a color shows the same on any target. set per pipeline from its target's format (render::target_options)
override SRGB_TARGET: bool = false;

//an sRGB-encoded rgb as the target takes it
fn target_rgb(c: vec3<f32>) -> vec3<f32> {
    if !SRGB_TARGET {
        return c;
    }
    let lo = c / 12.92;
    let hi = pow((max(c, vec3<f32>(0.0)) + 0.055) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn target_color(c: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(target_rgb(c.rgb), c.a);
}
