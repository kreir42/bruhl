//shared flat-projection math, prepended to the three analytic-sphere shaders. "mode" is View::shader_mode(): 0 = 3D globe, 1 = equirectangular, 2 = Mercator.

const TAU: f32 = 6.2831853;
const PI: f32 = 3.14159265;

//flat map y half-extent for the projection. p is proj_param (ProjectionParams::shader_param): for Mercator it's the configurable map edge in map-y; for equirectangular it's a y-scale
fn flat_half_height(mode: u32, p: f32) -> f32 {
    if mode == 2u {
        return p;
    }
    return (PI / 2.0) * p;
}

//flat map y -> latitude: equirectangular divides out the standard-parallel scale p, Mercator uses the Gudermannian atan(sinh(y)) (Mercator stores y = asinh(tan(lat)), see https://en.wikipedia.org/wiki/Gudermannian_function). p is proj_param (the equirectangular y-scale)
fn flat_y_to_lat(mode: u32, y: f32, p: f32) -> f32 {
    if mode == 2u {
        return atan(sinh(y));
    }
    return y / p;
}

//latitude -> flat map y: equirectangular scales by the standard parallel p, Mercator is asinh(tan(lat)). inverse of flat_y_to_lat. mirrors Projection::lat_to_y in flat.rs
fn flat_lat_to_y(mode: u32, lat: f32, p: f32) -> f32 {
    if mode == 2u {
        return asinh(tan(lat));
    }
    return lat * p;
}

//(lat, lon) -> unit sphere point; coordinate convention: +Y north, (lat=0,lon=0) at +X, east is -Z
//mirrors sphere::primitives::lat_lon_to_unit; cos/sin are periodic, so out-of-domain longitudes wrap for free
fn lat_lon_to_unit(lat: f32, lon: f32) -> vec3<f32> {
    return vec3<f32>(cos(lat) * cos(lon), sin(lat), -cos(lat) * sin(lon));
}

//in flat mode the first 6 vertices form a quad covering one full map period centered on the camera; the visible width is capped at one period, so this always fills the window horizontally. the rest of the fan degenerates to a point
fn flat_map_vertex(vi: u32, center_lon: f32, half_h: f32) -> vec3<f32> {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    if vi >= 6u {
        return vec3<f32>(center_lon, 0.0, 0.0);
    }
    let c = corners[vi];
    return vec3<f32>(center_lon + c.x * PI, c.y * half_h, 0.0);
}
