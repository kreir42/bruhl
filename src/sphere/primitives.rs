use glam::DVec3;

//coordinate convention: unit sphere centered at origin
//+Y = north pole; (lat=0, lon=0) = +X; 90 deg west = +Z
//in the default orbit-camera view at yaw=pitch=0 and eye on +X, screen-right = world -Z: puts east on the right of the screen

//convert (latitude, longitude) in radians to a unit vector on the sphere
pub fn lat_lon_to_unit(lat_rad: f64, lon_rad: f64) -> DVec3 {
    let (sin_lat, cos_lat) = lat_rad.sin_cos();
    let (sin_lon, cos_lon) = lon_rad.sin_cos();
    DVec3::new(cos_lat * cos_lon, sin_lat, -cos_lat * sin_lon)
}

//inverse of lat_lon_to_unit, returns (lat, lon) in radians
pub fn unit_to_lat_lon(p: DVec3) -> (f64, f64) {
    let lat = p.y.clamp(-1.0, 1.0).asin();
    let lon = (-p.z).atan2(p.x);
    (lat, lon)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_PI_2;

    #[test]
    fn origin_round_trip() {
        let p = lat_lon_to_unit(0.0, 0.0);
        assert!((p - DVec3::new(1.0, 0.0, 0.0)).length() < 1e-12);
        let (lat, lon) = unit_to_lat_lon(p);
        assert!(lat.abs() < 1e-12);
        assert!(lon.abs() < 1e-12);
    }

    #[test]
    fn north_pole_round_trip() {
        let p = lat_lon_to_unit(FRAC_PI_2, 0.0);
        assert!((p - DVec3::new(0.0, 1.0, 0.0)).length() < 1e-12);
        let (lat, _lon) = unit_to_lat_lon(p);
        assert!((lat - FRAC_PI_2).abs() < 1e-12);
    }

    #[test]
    fn east_lies_in_minus_z() {
        let p = lat_lon_to_unit(0.0, FRAC_PI_2);
        assert!((p - DVec3::new(0.0, 0.0, -1.0)).length() < 1e-12);
        let (lat, lon) = unit_to_lat_lon(p);
        assert!(lat.abs() < 1e-12);
        assert!((lon - FRAC_PI_2).abs() < 1e-12);
    }

    #[test]
    fn west_lies_in_plus_z() {
        let p = lat_lon_to_unit(0.0, -FRAC_PI_2);
        assert!((p - DVec3::new(0.0, 0.0, 1.0)).length() < 1e-12);
        let (lat, lon) = unit_to_lat_lon(p);
        assert!(lat.abs() < 1e-12);
        assert!((lon + FRAC_PI_2).abs() < 1e-12);
    }
}
