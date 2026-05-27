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
//longitude at the poles is 0
pub fn unit_to_lat_lon(p: DVec3) -> (f64, f64) {
    let lat = p.y.clamp(-1.0, 1.0).asin();
    let lon = (-p.z).atan2(p.x);
    (lat, lon)
}

//great-circle distance in radians
pub fn spherical_distance(a: DVec3, b: DVec3) -> f64 {
    a.cross(b).length().atan2(a.dot(b))
}

//returns true if two points are antipodal
pub fn antipodal(a: DVec3, b: DVec3, eps: f64) -> bool {
    a.dot(b) < -1.0 + eps
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

    #[test]
    fn origin_round_trip() {
        let p = lat_lon_to_unit(0.0, 0.0);
        assert!((p - DVec3::new(1.0, 0.0, 0.0)).length() < 1e-12);
        let (lat, lon) = unit_to_lat_lon(p);
        assert!(lat.abs() < 1e-12);
        assert!(lon.abs() < 1e-12);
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

    //round-trip: poles, equator, arbitrary
    #[test]
    fn north_pole_round_trip() {
        let p = lat_lon_to_unit(FRAC_PI_2, 0.0);
        assert!((p - DVec3::new(0.0, 1.0, 0.0)).length() < 1e-12);
        let (lat, _lon) = unit_to_lat_lon(p);
        assert!((lat - FRAC_PI_2).abs() < 1e-12);
    }

    #[test]
    fn south_pole_round_trip() {
        let p = lat_lon_to_unit(-FRAC_PI_2, 0.7);
        assert!((p - DVec3::new(0.0, -1.0, 0.0)).length() < 1e-12);
        let (lat, _lon) = unit_to_lat_lon(p);
        assert!((lat + FRAC_PI_2).abs() < 1e-12);
    }

    #[test]
    fn equator_round_trips() {
        for lon in [
            -PI + 0.1,
            -3.0 * FRAC_PI_4,
            -FRAC_PI_2,
            -FRAC_PI_4,
            0.0,
            FRAC_PI_4,
            FRAC_PI_2,
            3.0 * FRAC_PI_4,
            PI - 0.1,
        ] {
            let p = lat_lon_to_unit(0.0, lon);
            assert!((p.length() - 1.0).abs() < 1e-12, "lon={lon}: not unit, length={}", p.length());
            assert!(p.y.abs() < 1e-12, "lon={lon}: y={}", p.y);
            let (lat, rlon) = unit_to_lat_lon(p);
            assert!(lat.abs() < 1e-12, "lon={lon}: recovered lat={lat}");
            assert!((rlon - lon).abs() < 1e-12, "lon={lon}: recovered lon={rlon}");
        }
    }

    #[test]
    fn arbitrary_points_round_trips() {
        for (lat, lon) in [
            (0.123, 0.456),
            (-0.789, 1.234),
            (FRAC_PI_4, -FRAC_PI_4),
            (1.0, -2.5),
            (-1.4, 3.0),
            (0.001, -0.001),
        ] {
            let p = lat_lon_to_unit(lat, lon);
            assert!((p.length() - 1.0).abs() < 1e-12, "(lat,lon)=({lat},{lon}): not unit");
            let (rlat, rlon) = unit_to_lat_lon(p);
            assert!((rlat - lat).abs() < 1e-12, "lat {lat} -> {rlat}");
            assert!((rlon - lon).abs() < 1e-12, "lon {lon} -> {rlon}");
        }
    }

    #[test]
    fn pole_y_overshoot_is_clamped() {
        let above = DVec3::new(0.0, 1.0 + 1e-15, 0.0);
        let (lat, _lon) = unit_to_lat_lon(above);
        assert!((lat - FRAC_PI_2).abs() < 1e-12);
        let below = DVec3::new(0.0, -1.0 - 1e-15, 0.0);
        let (lat, _lon) = unit_to_lat_lon(below);
        assert!((lat + FRAC_PI_2).abs() < 1e-12);
    }

    //spherical_distance
    #[test]
    fn distance_zero_for_identical() {
        let p = lat_lon_to_unit(0.3, 0.6);
        assert!(spherical_distance(p, p) < 1e-12);
    }

    #[test]
    fn distance_pi_for_antipodes() {
        let x = DVec3::new(1.0, 0.0, 0.0);
        let y = DVec3::new(0.0, 1.0, 0.0);
        let z = DVec3::new(0.0, 0.0, 1.0);
        assert!((spherical_distance(x, -x) - PI).abs() < 1e-12);
        assert!((spherical_distance(y, -y) - PI).abs() < 1e-12);
        assert!((spherical_distance(z, -z) - PI).abs() < 1e-12);
    }

    #[test]
    fn distance_half_pi_for_orthogonal() {
        let x = DVec3::new(1.0, 0.0, 0.0);
        let y = DVec3::new(0.0, 1.0, 0.0);
        let z = DVec3::new(0.0, 0.0, 1.0);
        assert!((spherical_distance(x, y) - FRAC_PI_2).abs() < 1e-12);
        assert!((spherical_distance(x, z) - FRAC_PI_2).abs() < 1e-12);
        assert!((spherical_distance(y, z) - FRAC_PI_2).abs() < 1e-12);
    }

    #[test]
    fn distance_symmetric() {
        let p = lat_lon_to_unit(0.3, 0.6);
        let q = lat_lon_to_unit(-0.5, 1.2);
        assert!((spherical_distance(p, q) - spherical_distance(q, p)).abs() < 1e-12);
    }

    #[test]
    fn distance_matches_constructed_angles() {
        let a = DVec3::new(1.0, 0.0, 0.0);
        for theta in [0.1, FRAC_PI_4, FRAC_PI_2, 1.5, PI - 0.1] {
            let b = DVec3::new(theta.cos(), theta.sin(), 0.0);
            assert!((spherical_distance(a, b) - theta).abs() < 1e-12, "theta={theta}");
        }
    }

    #[test]
    fn distance_precise_for_tiny_separation() {
        let theta = 1e-9_f64;
        let a = DVec3::new(1.0, 0.0, 0.0);
        let b = DVec3::new(theta.cos(), theta.sin(), 0.0);
        let d = spherical_distance(a, b);
        assert!((d - theta).abs() < 1e-15, "got {d}, expected {theta}");
    }

    #[test]
    fn distance_precise_near_pi() {
        let theta = PI - 1e-9;
        let a = DVec3::new(1.0, 0.0, 0.0);
        let b = DVec3::new(theta.cos(), theta.sin(), 0.0);
        let d = spherical_distance(a, b);
        assert!((d - theta).abs() < 1e-12, "got {d}, expected {theta}");
    }

    //antipodes
    #[test]
    fn antipodal_detects_exact_antipodes() {
        let x = DVec3::new(1.0, 0.0, 0.0);
        let y = DVec3::new(0.0, 1.0, 0.0);
        let z = DVec3::new(0.0, 0.0, 1.0);
        assert!(antipodal(x, -x, 1e-9));
        assert!(antipodal(y, -y, 1e-9));
        assert!(antipodal(z, -z, 1e-9));
    }

    #[test]
    fn antipodal_rejects_non_antipodal_pairs() {
        let x = DVec3::new(1.0, 0.0, 0.0);
        let y = DVec3::new(0.0, 1.0, 0.0);
        let z = DVec3::new(0.0, 0.0, 1.0);
        assert!(!antipodal(x, y, 1e-9));
        assert!(!antipodal(x, x, 1e-9));
        assert!(!antipodal(x, z, 1e-9));
    }

    #[test]
    fn antipodal_eps_threshold_in_dot_space() {
        //a known dot of -0.5
        let a = DVec3::new(1.0, 0.0, 0.0);
        let b = DVec3::new(-0.5, 0.75_f64.sqrt(), 0.0);
        assert!((a.dot(b) - (-0.5)).abs() < 1e-12);
        assert!(antipodal(a, b, 0.6));
        assert!(!antipodal(a, b, 0.4));
    }

    #[test]
    fn antipodal_near_antipode_threshold() {
        //a tiny angle theta shy of the true antipode of +X
        let theta = 1e-6_f64;
        let alpha = PI - theta;
        let a = DVec3::new(1.0, 0.0, 0.0);
        let b = DVec3::new(alpha.cos(), alpha.sin(), 0.0);
        let dot_plus_one = 1.0 + a.dot(b); //≈ θ²/2
        assert!(antipodal(a, b, dot_plus_one * 1.5));
        assert!(!antipodal(a, b, dot_plus_one * 0.5));
    }
}
