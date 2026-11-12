use crate::topo::graph::Graph;
use anyhow::{Context, Result, bail};
use bruhl::Projection;
use serde::{Deserialize, Serialize};
use std::{fs, path::Path};

const SCHEMA_VERSION: u32 = 1; //bump when the on-disk shape of a saved map changes incompatibly; older files are rejected

//wrapping configuration for the background image, edited live in the side panel
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BackgroundConfig {
    pub projection: Projection,
    pub top_lat_deg: f64,    //latitude of the image's top row
    pub bottom_lat_deg: f64, //latitude of the image's bottom row
    pub lon_offset_deg: f64, //central-meridian shift, positive rotates the map east
}

impl Default for BackgroundConfig {
    fn default() -> Self {
        Self {
            projection: Projection::Equirectangular,
            top_lat_deg: 90.0,
            bottom_lat_deg: -90.0,
            lon_offset_deg: 0.0,
        }
    }
}

//a background reference image saved inside the project: the original encoded file bytes plus its wrapping config
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BackgroundImage {
    #[serde(with = "base64_bytes")]
    pub data: Vec<u8>, //the original png/jpeg file bytes
    pub config: BackgroundConfig,
}

//the native project file. only the graph and background are saved
#[derive(Deserialize)]
pub struct ProjectFile {
    pub version: u32,
    pub graph: Graph,
    pub background: Option<BackgroundImage>,
}

//ProjectFile's borrowing twin, so saving serializes the graph and image bytes in place; its fields must match ProjectFile's
#[derive(Serialize)]
#[serde(rename = "ProjectFile")]
struct ProjectFileRef<'a> {
    version: u32,
    graph: &'a Graph,
    background: Option<&'a BackgroundImage>,
}

//serialize the graph and background to a .ron file at path. it is written to a sibling temp file and renamed over path, so a failed write leaves the previous save intact
pub fn save(path: &Path, graph: &Graph, background: Option<&BackgroundImage>) -> Result<()> {
    let project = ProjectFileRef {
        version: SCHEMA_VERSION,
        graph,
        background,
    };
    let ron = ron::ser::to_string_pretty(&project, ron::ser::PrettyConfig::default()).context("serializing project")?;
    let mut tmp_name = path.file_name().with_context(|| format!("{} names no file", path.display()))?.to_owned();
    tmp_name.push(".tmp");
    let tmp = path.with_file_name(tmp_name);
    let written = fs::write(&tmp, ron)
        .with_context(|| format!("writing {}", tmp.display()))
        .and_then(|()| fs::rename(&tmp, path).with_context(|| format!("replacing {}", path.display())));
    if written.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    written
}

//read and parse a .ron project file, rejecting an unrecognized schema version
pub fn load(path: &Path) -> Result<ProjectFile> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut project: ProjectFile = ron::from_str(&text).context("parsing project")?;
    if project.version != SCHEMA_VERSION {
        bail!(
            "unsupported project schema version {} (this build expects {SCHEMA_VERSION})",
            project.version
        );
    }
    project.graph.rebuild_vertex_index(); //the graph's spatial index is serde-skipped, so it deserializes empty
    Ok(project)
}

//serde adapter: store a byte buffer as a base64 string so embedded image data stays readable text in the .ron
mod base64_bytes {
    use base64::{Engine, engine::general_purpose::STANDARD};
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&STANDARD.encode(bytes))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<u8>, D::Error> {
        let s = String::deserialize(deserializer)?;
        STANDARD.decode(s.as_bytes()).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{editor::Editor, input::SnapTarget};
    use bruhl::geo::lat_lon_to_unit;

    //draw two crossing great-circle edges so the graph contains a derived vertex, label one resulting face, then assert a save/load round-trip preserves the topology
    #[test]
    fn round_trip_preserves_graph() {
        let mut editor = Editor::new();
        //a near-equatorial chain crossing a near-meridional chain
        let pts = [(0.0_f64, -30.0_f64), (0.0, 30.0), (-30.0, 0.0), (30.0, 0.0)];
        for (lat, lon) in pts {
            let p = lat_lon_to_unit(lat.to_radians(), lon.to_radians());
            editor.on_click(SnapTarget::Empty(p));
        }
        editor.escape(); //end the add chain
        let face = editor.graph.face_at(lat_lon_to_unit(0.0, 0.0));
        editor.selected_face = Some(face);
        editor.set_selected_face_label("Center");
        let g = &editor.graph;
        let (nv, nhe, ne, nf, nl) = (g.vertices.len(), g.half_edges.len(), g.edges.len(), g.faces.len(), g.labels.len());
        assert!(nl >= 1, "expected at least one label");
        let path = std::env::temp_dir().join(format!("globe_tiler_roundtrip_{}.ron", std::process::id()));
        save(&path, &editor.graph, None).unwrap();
        let loaded = load(&path).unwrap().graph;
        let _ = fs::remove_file(&path);
        assert_eq!(loaded.vertices.len(), nv);
        assert_eq!(loaded.half_edges.len(), nhe);
        assert_eq!(loaded.edges.len(), ne);
        assert_eq!(loaded.faces.len(), nf);
        assert_eq!(loaded.labels.len(), nl);
        assert!(loaded.labels.values().any(|l| l.name == "Center"));
    }

    //a background image and its non-default wrapping config survive a base64 save/load round-trip
    #[test]
    fn round_trip_preserves_background() {
        let editor = Editor::new();
        let bg = BackgroundImage {
            data: vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3], //arbitrary bytes, not a real image: io doesn't decode
            config: BackgroundConfig {
                projection: Projection::Equirectangular,
                top_lat_deg: 85.0,
                bottom_lat_deg: -85.0,
                lon_offset_deg: 12.5,
            },
        };
        let path = std::env::temp_dir().join(format!("globe_tiler_bg_roundtrip_{}.ron", std::process::id()));
        save(&path, &editor.graph, Some(&bg)).unwrap();
        let loaded = load(&path).unwrap().background.expect("background should survive");
        let _ = fs::remove_file(&path);
        assert_eq!(loaded.data, bg.data);
        assert_eq!(loaded.config, bg.config);
    }
}
