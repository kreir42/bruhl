//opening and saving files, natively through rfd's dialogs and in the browser through a file input and a download. a native dialog blocks and answers at once, a browser's picker on a later frame, so both hand what was opened to an inbox the app drains every frame
use std::{cell::RefCell, rc::Rc};

//a file type a dialog offers; natively an "All files" filter is always added after it
pub struct Filter {
    pub name: &'static str,
    pub extensions: &'static [&'static str],
}

//what an opened file is for, so the app knows what to do with its bytes when they arrive
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Purpose {
    Project,
    Background,
}

pub struct Opened {
    pub purpose: Purpose,
    pub data: anyhow::Result<Vec<u8>>,
}

pub struct Files {
    inbox: Rc<RefCell<Vec<Opened>>>,
    #[cfg(target_arch = "wasm32")]
    ctx: eframe::egui::Context, //repaints once a picked file has been read
}

impl Files {
    pub fn new(_ctx: &eframe::egui::Context) -> Self {
        Self {
            inbox: Rc::default(),
            #[cfg(target_arch = "wasm32")]
            ctx: _ctx.clone(),
        }
    }

    //the files opened since the last call
    pub fn take_opened(&self) -> Vec<Opened> {
        std::mem::take(&mut self.inbox.borrow_mut())
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use super::*;
    use anyhow::Context;
    use std::path::Path;

    //a dialog pre-pointed at the directory the app was launched from
    fn dialog(filter: &Filter) -> rfd::FileDialog {
        let dialog = rfd::FileDialog::new()
            .add_filter(filter.name, filter.extensions)
            .add_filter("All files", &["*"]);
        match std::env::current_dir() {
            Ok(dir) => dialog.set_directory(dir),
            Err(_) => dialog,
        }
    }

    //write to a sibling temp file and rename it over path, so a failed write leaves the previous file intact
    fn write_replacing(path: &Path, data: &[u8]) -> anyhow::Result<()> {
        let mut tmp_name = path.file_name().with_context(|| format!("{} names no file", path.display()))?.to_owned();
        tmp_name.push(".tmp");
        let tmp = path.with_file_name(tmp_name);
        let written = std::fs::write(&tmp, data)
            .with_context(|| format!("writing {}", tmp.display()))
            .and_then(|()| std::fs::rename(&tmp, path).with_context(|| format!("replacing {}", path.display())));
        if written.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        written
    }

    impl Files {
        pub fn open(&self, purpose: Purpose, filter: &Filter) {
            if let Some(path) = dialog(filter).pick_file() {
                let data = std::fs::read(&path).with_context(|| format!("reading {}", path.display()));
                self.inbox.borrow_mut().push(Opened { purpose, data });
            }
        }

        //ask where to save data, suggesting name; false when the user canceled
        pub fn save(&self, name: &str, filter: &Filter, data: &[u8]) -> anyhow::Result<bool> {
            let Some(path) = dialog(filter).set_file_name(name).set_can_create_directories(true).save_file() else {
                return Ok(false);
            };
            write_replacing(&path, data)?;
            Ok(true)
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod web {
    use super::*;
    use eframe::{
        wasm_bindgen::{JsCast, JsValue, closure::Closure},
        web_sys,
    };

    fn js_error(e: JsValue) -> anyhow::Error {
        anyhow::anyhow!("{}", e.as_string().unwrap_or_else(|| format!("{e:?}")))
    }

    fn document() -> anyhow::Result<web_sys::Document> {
        web_sys::window().and_then(|w| w.document()).ok_or_else(|| anyhow::anyhow!("no document"))
    }

    impl Files {
        //click a detached file input. the browser shows its picker only during the transient activation the File menu click left, which lasts seconds
        pub fn open(&self, purpose: Purpose, filter: &Filter) {
            let input = match document().and_then(|d| d.create_element("input").map_err(js_error)) {
                Ok(el) => el.unchecked_into::<web_sys::HtmlInputElement>(),
                Err(e) => return self.inbox.borrow_mut().push(Opened { purpose, data: Err(e) }),
            };
            input.set_type("file");
            input.set_accept(&filter.extensions.iter().map(|e| format!(".{e}")).collect::<Vec<_>>().join(","));
            let (inbox, ctx, picked) = (self.inbox.clone(), self.ctx.clone(), input.clone());
            //once_into_js frees the closure when it runs; a canceled picker never fires change, leaking it
            let on_change = Closure::once_into_js(move || {
                let Some(file) = picked.files().and_then(|f| f.get(0)) else { return };
                wasm_bindgen_futures::spawn_local(async move {
                    let data = wasm_bindgen_futures::JsFuture::from(file.array_buffer())
                        .await
                        .map(|buf| js_sys::Uint8Array::new(&buf).to_vec())
                        .map_err(|e| js_error(e).context(format!("reading {}", file.name())));
                    inbox.borrow_mut().push(Opened { purpose, data });
                    ctx.request_repaint();
                });
            });
            input.set_onchange(Some(on_change.unchecked_ref()));
            input.click();
        }

        //download data as name. the browser picks where it goes (or asks), so it never reports a cancel
        pub fn save(&self, name: &str, _filter: &Filter, data: &[u8]) -> anyhow::Result<bool> {
            let blob = web_sys::Blob::new_with_u8_array_sequence(&js_sys::Array::of1(&js_sys::Uint8Array::from(data))).map_err(js_error)?;
            let url = web_sys::Url::create_object_url_with_blob(&blob).map_err(js_error)?;
            let link = document()?
                .create_element("a")
                .map_err(js_error)?
                .unchecked_into::<web_sys::HtmlAnchorElement>();
            link.set_href(&url);
            link.set_download(name);
            link.click();
            //revoking right away can cancel the download before the browser has read the blob
            let revoke = Closure::once_into_js(move || {
                let _ = web_sys::Url::revoke_object_url(&url);
            });
            if let Some(window) = web_sys::window() {
                let _ = window.set_timeout_with_callback_and_timeout_and_arguments_0(revoke.unchecked_ref(), 60_000);
            }
            Ok(true)
        }
    }
}
