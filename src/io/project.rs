use crate::topo::graph::Graph;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::{fs, path::Path};

const SCHEMA_VERSION: u32 = 1; //bump when the on-disk shape of a saved map changes incompatibly; older files are rejected

//the native project file. only the graph is saved: camera/editor state is not saved
#[derive(Serialize, Deserialize)]
pub struct ProjectFile {
    pub version: u32,
    pub graph: Graph,
}

//serialize the graph to a .ron file at path
pub fn save(path: &Path, graph: &Graph) -> Result<()> {
    let project = ProjectFile {
        version: SCHEMA_VERSION,
        graph: graph.clone(),
    };
    let ron = ron::ser::to_string_pretty(&project, ron::ser::PrettyConfig::default()).context("serializing project")?;
    fs::write(path, ron).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

//read and parse a .ron project file, rejecting an unrecognized schema version
pub fn load(path: &Path) -> Result<ProjectFile> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let project: ProjectFile = ron::from_str(&text).context("parsing project")?;
    if project.version != SCHEMA_VERSION {
        bail!(
            "unsupported project schema version {} (this build expects {SCHEMA_VERSION})",
            project.version
        );
    }
    Ok(project)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{editor::Editor, input::SnapTarget, sphere::primitives::lat_lon_to_unit};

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
        save(&path, &editor.graph).unwrap();
        let loaded = load(&path).unwrap().graph;
        let _ = fs::remove_file(&path);
        assert_eq!(loaded.vertices.len(), nv);
        assert_eq!(loaded.half_edges.len(), nhe);
        assert_eq!(loaded.edges.len(), ne);
        assert_eq!(loaded.faces.len(), nf);
        assert_eq!(loaded.labels.len(), nl);
        assert!(loaded.labels.values().any(|l| l.name == "Center"));
    }
}
