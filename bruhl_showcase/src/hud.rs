//what the organic showcases (Demo::NuclearExchange, Demo::CivilWar) share: their csv tables, an interactive main view with an inset that recenters it, the switches at the top of the main view, the readout and the tooltip
use bruhl::{Color, OverlayArc, Rect, Viewport, cursor_to_surface, geo::unit_to_lat_lon};
use eframe::egui;
use glam::{DVec3, Vec2};
use std::sync::Arc;

pub(super) const ZOOM_PER_SCROLL: f32 = 0.003; //the main view's zoom per logical pixel of scroll, as a power of e
const FRAME_SAMPLES: usize = 32; //per side of the main view
const FRAME_BISECTIONS: usize = 12; //finding the last point of a sample's ray that lands on the map
const FONT_PX: f32 = 14.0;
const SWITCH_PAD: f32 = 12.0;
const SWITCH_GAP: f32 = 8.0;

//a csv table without quoting, as the showcases' are written: its rows past the header, each split into exactly fields fields
pub(super) fn rows(csv: &'static str, fields: usize) -> impl Iterator<Item = Vec<&'static str>> {
    csv.lines().skip(1).filter(|l| !l.is_empty()).map(move |l| {
        let row: Vec<&str> = l.split(',').collect();
        assert_eq!(row.len(), fields, "a row of {fields} fields: {l}");
        row
    })
}

//an integer with its thousands grouped
pub(super) fn grouped(n: f64) -> String {
    let digits = format!("{:.0}", n.max(0.0));
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

//each channel of a toward b's by t, alpha too
pub(super) fn mix(a: Color, b: Color, t: f32) -> Color {
    let (a, b) = (a.to_array(), b.to_array());
    let [r, g, b, a] = std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t);
    Color::rgba(r, g, b, a)
}

pub(super) fn bruhl_rect(r: egui::Rect) -> Rect {
    Rect {
        min: Vec2::new(r.min.x, r.min.y),
        size: Vec2::new(r.width(), r.height()),
    }
}

//arcs joining consecutive points, skipping any two too close (or opposite) for an arc
pub(super) fn polyline(points: &[DVec3], style: bruhl::LineStyle, out: &mut Vec<OverlayArc>) {
    out.extend(
        points
            .windows(2)
            .filter(|w| (w[0] - w[1]).length() > 1e-9 && (w[0] + w[1]).length() > 1e-9)
            .map(|w| OverlayArc { a: w[0], b: w[1], style }),
    );
}

//the outline of what a view shows, as sphere points: along each ray from the rect's middle to a point on its border, the farthest point that lands on the map, so a globe whose limb fits inside the rect gives its limb
pub(super) fn view_frame(viewport: &Viewport, rect: Rect) -> Vec<DVec3> {
    let center = rect.min + rect.size * 0.5;
    let land = |p: Vec2| cursor_to_surface(p, rect, viewport).map(|h| h.point);
    if land(center).is_none() {
        return Vec::new();
    }
    let corners = [
        rect.min,
        rect.min + Vec2::new(rect.size.x, 0.0),
        rect.min + rect.size,
        rect.min + Vec2::new(0.0, rect.size.y),
    ];
    let inset = Vec2::splat(0.5); //the border's own pixels are the rect's last
    (0..4 * FRAME_SAMPLES + 1)
        .filter_map(|k| {
            let (side, t) = ((k / FRAME_SAMPLES) % 4, (k % FRAME_SAMPLES) as f32 / FRAME_SAMPLES as f32);
            let border = corners[side]
                .lerp(corners[(side + 1) % 4], t)
                .clamp(rect.min + inset, rect.min + rect.size - inset);
            if let Some(p) = land(border) {
                return Some(p);
            }
            let (mut lo, mut hi) = (0.0, 1.0);
            for _ in 0..FRAME_BISECTIONS {
                let mid = 0.5 * (lo + hi);
                if land(center.lerp(border, mid)).is_some() {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            land(center.lerp(border, lo))
        })
        .collect()
}

//a drag or scroll that starts in the main view (in_main) moves or zooms it, and a click or drag on the inset centers the main view on that point, keeping its zoom
pub(super) fn navigate(
    ui: &egui::Ui,
    response: &egui::Response,
    main: &mut Viewport,
    main_rect: egui::Rect,
    inset: (&Viewport, egui::Rect),
    in_main: impl Fn(egui::Pos2) -> bool,
) {
    let (inset_view, inset_rect) = inset;
    let (scroll, origin) = ui.input(|i| (i.smooth_scroll_delta.y, i.pointer.press_origin()));
    let rect = bruhl_rect(main_rect);
    if let (Some(origin), Some(pos)) = (origin.or(response.interact_pointer_pos()), response.interact_pointer_pos())
        && (response.dragged() || response.clicked())
    {
        if inset_rect.contains(origin) {
            let cursor = Vec2::new(pos.x, pos.y).clamp(
                Vec2::new(inset_rect.min.x, inset_rect.min.y),
                Vec2::new(inset_rect.max.x - 0.01, inset_rect.max.y - 0.01),
            );
            if let Some(hit) = cursor_to_surface(cursor, bruhl_rect(inset_rect), inset_view) {
                let (lat, lon) = unit_to_lat_lon(hit.point);
                let span = main.angular_span();
                main.set_anchor(lat, lon, span);
            }
        } else if in_main(origin) && response.dragged() {
            let delta = response.drag_delta();
            main.drag(Vec2::new(pos.x - delta.x, pos.y - delta.y), Vec2::new(pos.x, pos.y), rect);
        }
    }
    if scroll != 0.0
        && let Some(hover) = response.hover_pos()
        && in_main(hover)
    {
        main.zoom((-scroll * ZOOM_PER_SCROLL).exp() as f64, Some(Vec2::new(hover.x, hover.y)), rect);
    }
}

//a row of choices drawn as one button, the current one lit, fitted round its texts: clicking it or its key steps to the next choice
pub(super) struct Switch {
    pub(super) rect: egui::Rect,
    texts: Vec<Arc<egui::Galley>>, //the choices with a bar between each two
}

impl Switch {
    pub(super) fn new(painter: &egui::Painter, choices: &[&str], lit: usize, at: egui::Pos2, align: egui::Align2) -> Self {
        let color = |on: bool| egui::Color32::from_white_alpha(if on { 240 } else { 110 });
        let text = |s: &str, on: bool| painter.layout_no_wrap(s.to_owned(), egui::FontId::proportional(FONT_PX), color(on));
        let mut texts = Vec::with_capacity(2 * choices.len());
        for (i, choice) in choices.iter().enumerate() {
            if i > 0 {
                texts.push(text("|", true));
            }
            texts.push(text(choice, i == lit));
        }
        let width = 2.0 * SWITCH_PAD + SWITCH_GAP * (texts.len() - 1) as f32 + texts.iter().map(|t| t.size().x).sum::<f32>();
        Self {
            rect: align.anchor_size(at, egui::vec2(width, 26.0)),
            texts,
        }
    }

    pub(super) fn clicked(&self, response: &egui::Response) -> bool {
        response.clicked() && response.interact_pointer_pos().is_some_and(|p| self.rect.contains(p))
    }

    pub(super) fn draw(&self, painter: &egui::Painter, cursor: Option<egui::Pos2>) {
        let hovered = cursor.is_some_and(|c| self.rect.contains(c));
        painter.rect_filled(self.rect, 4.0, egui::Color32::from_black_alpha(if hovered { 230 } else { 170 }));
        let mut x = self.rect.min.x + SWITCH_PAD;
        for text in &self.texts {
            let width = text.size().x;
            painter.galley(
                egui::pos2(x, self.rect.center().y - text.size().y / 2.0),
                text.clone(),
                egui::Color32::WHITE,
            );
            x += width + SWITCH_GAP;
        }
    }
}

//text on a dark box: the readout in the main view's bottom left corner
pub(super) fn draw_readout(painter: &egui::Painter, main: egui::Rect, text: String) {
    let readout = painter.layout_no_wrap(text, egui::FontId::proportional(FONT_PX), egui::Color32::from_white_alpha(210));
    let at = main.left_bottom() + egui::vec2(12.0, -10.0 - readout.size().y);
    painter.rect_filled(
        egui::Rect::from_min_size(at, readout.size()).expand(6.0),
        4.0,
        egui::Color32::from_black_alpha(170),
    );
    painter.galley(at, readout, egui::Color32::WHITE);
}

//the tooltip beside the cursor, kept on screen: flipped to the cursor's other side near the right and bottom edges
pub(super) fn draw_tooltip(painter: &egui::Painter, cursor: egui::Pos2, text: &str) {
    let galley = painter.layout_no_wrap(text.to_owned(), egui::FontId::proportional(FONT_PX), egui::Color32::from_white_alpha(235));
    let mut at = cursor + egui::vec2(16.0, 16.0);
    if at.x + galley.size().x + 8.0 > painter.clip_rect().max.x {
        at.x = cursor.x - 16.0 - galley.size().x;
    }
    if at.y + galley.size().y + 8.0 > painter.clip_rect().max.y {
        at.y = cursor.y - 16.0 - galley.size().y;
    }
    painter.rect_filled(
        egui::Rect::from_min_size(at, galley.size()).expand(6.0),
        4.0,
        egui::Color32::from_black_alpha(220),
    );
    painter.galley(at, galley, egui::Color32::WHITE);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_read_grouped() {
        assert_eq!(grouped(1234567.4), "1,234,567");
        assert_eq!(grouped(999.0), "999");
    }
}
