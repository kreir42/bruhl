//the map editing core globe_tiler and bruhl_editor share: the editable topology (topo, a DCEL over the sphere), its spatial index, the editing tools with undo (editor, history), snapping (input), the graph baked into a bruhl Map with its overlays (scene) or into a MapBuilder and back (convert), and the egui canvas that draws and edits it (canvas)
pub mod canvas;
pub mod convert;
pub mod editor;
pub mod history;
pub mod input;
pub mod scene;
pub mod sphere;
pub mod topo;
