//shared flat-projection math, prepended to the three analytic-sphere shaders. "mode" is View::shader_mode(): 0 = 3D globe, 1 = equirectangular, 2 = Mercator.

const TAU: f32 = 6.2831853;
const PI: f32 = 3.14159265;
const MERCATOR_Y_MAX: f32 = PI; //the Mercator map's top/bottom edge in map-y; see flat.rs

//flat map y half-extent for the projection: PI/2 for equirectangular, MERCATOR_Y_MAX for Mercator
fn flat_half_height(mode: u32) -> f32 {
    if mode == 2u {
        return MERCATOR_Y_MAX;
    }
    return PI / 2.0;
}

//flat map y -> latitude: the identity for equirectangular, the Gudermannian atan(sinh(y)) for Mercator (Mercator stores y = asinh(tan(lat)), see https://en.wikipedia.org/wiki/Gudermannian_function)
fn flat_y_to_lat(mode: u32, y: f32) -> f32 {
    if mode == 2u {
        return atan(sinh(y));
    }
    return y;
}

//latitude -> flat map y: the identity for equirectangular, asinh(tan(lat)) for Mercator. inverse of flat_y_to_lat. mirrors Projection::lat_to_y in flat.rs
fn flat_lat_to_y(mode: u32, lat: f32) -> f32 {
    if mode == 2u {
        return asinh(tan(lat));
    }
    return lat;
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
