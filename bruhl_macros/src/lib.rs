//include_map!, re-exported by bruhl. a proc macro rather than macro_rules so the map is parsed, validated and built at compile time, and the binary embeds it built
use bruhl_map::MapFile;
use proc_macro::{Delimiter, Span, TokenStream, TokenTree};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU32, Ordering},
};

//embed a .bruhl file (binary or text) in the binary: `let world: &'static MapFile = bruhl::include_map!("world.bruhl");`, the path relative to the calling file as include_bytes!'s is. the file is parsed, validated and built at compile time, so a damaged or invalid one fails the build, and the built map is embedded baked (MapFile::to_blob): its first use borrows the tables in place, with nothing parsed or built. bakes are cached by content, so recompiling the caller doesn't build an unchanged file's map again
#[proc_macro]
pub fn include_map(input: TokenStream) -> TokenStream {
    let code = expand(input).unwrap_or_else(|e| format!("::core::compile_error!({:?})", format!("include_map!: {e}")));
    code.parse().expect("include_map! expands to valid tokens")
}

fn expand(input: TokenStream) -> Result<String, String> {
    let path = path_literal(input)?;
    let shown = format!("{path:?}");
    //the calling file as rustc reads it, relative to rustc's working directory, which is the macro's too. some IDE tools give none: the file then loads on first use, unbaked
    let Some(caller) = Span::call_site().local_file() else {
        return Ok(loaded_on_first_use(&shown, &shown));
    };
    let source = caller.parent().unwrap_or(Path::new("")).join(&path);
    let source = fs::canonicalize(&source).map_err(|e| format!("{}: {e}", source.display()))?;
    let source_lit = format!("{:?}", source.to_str().ok_or("the file's path isn't UTF-8")?);
    //a blob is in the compiling machine's byte order, and a baked map only reads little-endian
    if cfg!(target_endian = "big") {
        return Ok(loaded_on_first_use(&source_lit, &shown));
    }
    let blob = bake(&source, &Path::new(env!("OUT_DIR")).join("baked"))?;
    let blob_lit = format!("{:?}", blob.to_str().ok_or("the cache's path isn't UTF-8")?);
    Ok(first_use(
        &shown,
        &format!(
            "#[cfg(target_endian = \"little\")]
        let file = {{
            const _: &[u8] = include_bytes!({source_lit}); //only so editing the file recompiles the caller
            static BLOB: &::bruhl::__private::Aligned<[u8]> = &::bruhl::__private::Aligned(*include_bytes!({blob_lit}));
            ::bruhl::MapFile::from_blob(&BLOB.0)
        }};
        #[cfg(not(target_endian = \"little\"))]
        let file = ::bruhl::MapFile::from_bruhl(include_bytes!({source_lit}));"
        ),
    ))
}

//a static MapFile made by load, which sets `file` to a Result
fn first_use(shown: &str, load: &str) -> String {
    format!(
        "{{
            static FILE: ::std::sync::LazyLock<::bruhl::MapFile> = ::std::sync::LazyLock::new(|| {{
                {load}
                file.unwrap_or_else(|e| ::core::panic!(\"include_map!({{}}): {{}}\", {shown}, e))
            }});
            &*FILE
        }}"
    )
}

fn loaded_on_first_use(source_lit: &str, shown: &str) -> String {
    first_use(shown, &format!("let file = ::bruhl::MapFile::from_bruhl(include_bytes!({source_lit}));"))
}

//the one string literal the macro takes, unescaped
fn path_literal(input: TokenStream) -> Result<String, String> {
    let mut tokens: Vec<TokenTree> = input.into_iter().collect();
    //a literal passed on by a macro_rules macro comes wrapped in an invisible group
    while let [TokenTree::Group(g)] = tokens.as_slice()
        && g.delimiter() == Delimiter::None
    {
        tokens = g.stream().into_iter().collect();
    }
    let usage = || "takes one string literal, the .bruhl file's path".to_owned();
    let [TokenTree::Literal(lit)] = tokens.as_slice() else {
        return Err(usage());
    };
    let text = lit.to_string();
    if let Some(raw) = text.strip_prefix('r') {
        let hashes = raw.len() - raw.trim_start_matches('#').len();
        return raw.get(hashes + 1..raw.len() - hashes - 1).map(str::to_owned).ok_or_else(usage);
    }
    let quoted = text.strip_prefix('"').and_then(|t| t.strip_suffix('"')).ok_or_else(usage)?;
    let mut path = String::new();
    let mut chars = quoted.chars();
    while let Some(c) = chars.next() {
        path.push(match c {
            '\\' => match chars.next() {
                Some(c @ ('\\' | '"' | '\'')) => c,
                _ => return Err("the path has an escape other than \\\\, \\\" or \\': use a raw string".to_owned()),
            },
            c => c,
        });
    }
    Ok(path)
}

fn fnv(parts: &[&[u8]]) -> u64 {
    parts
        .iter()
        .flat_map(|p| p.iter())
        .fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
}

//the path of the source's baked blob in cache, baking it first unless an earlier build did. keyed by the source's content and bruhl_map's own source, so any change to either bakes again
fn bake(source: &Path, cache: &Path) -> Result<PathBuf, String> {
    let shown = |e: &dyn std::fmt::Display| format!("{}: {e}", source.display());
    let data = fs::read(source).map_err(|e| shown(&e))?;
    let stem = format!("{:016x}", fnv(&[source.as_os_str().as_encoded_bytes()]));
    let name = format!("{stem}-{:016x}", fnv(&[bruhl_map::__private::SOURCE_HASH.as_bytes(), &data]));
    let blob = cache.join(format!("{name}.blob"));
    if blob.exists() {
        return Ok(blob);
    }
    let file = MapFile::from_bruhl(&data).map_err(|e| shown(&e))?;
    let io = |e: std::io::Error| format!("caching the baked map in {}: {e}", cache.display());
    fs::create_dir_all(cache).map_err(io)?;
    //written aside and renamed into place, so a build running alongside never reads half a blob
    static NEXT_TMP: AtomicU32 = AtomicU32::new(0); //bakes in one process (an IDE's macro server) are told apart by it, as processes are by their id
    let tmp = cache.join(format!("{name}.{}-{}.tmp", std::process::id(), NEXT_TMP.fetch_add(1, Ordering::Relaxed)));
    fs::write(&tmp, file.to_blob()).map_err(io)?;
    //dated as the source: cargo takes a dependency newer than the build's start for a change made during the build, and would recompile the caller again for nothing
    let modified = fs::metadata(source).and_then(|m| m.modified()).map_err(io)?;
    File::options()
        .write(true)
        .open(&tmp)
        .and_then(|f| f.set_modified(modified))
        .map_err(io)?;
    fs::rename(&tmp, &blob).map_err(io)?;
    //the file's earlier bakes are stale now. only once this one is in place, and never this one: builds running alongside (a crate's binary and its tests) bake the same file at once
    for entry in fs::read_dir(cache).map_err(io)?.flatten() {
        let other = entry.file_name().to_string_lossy().into_owned();
        if other.starts_with(&format!("{stem}-")) && other.ends_with(".blob") && other != format!("{name}.blob") {
            let _ = fs::remove_file(entry.path()); //another build may have removed it first
        }
    }
    Ok(blob)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bruhl_map::{__private::MapData, Encoding};

    //a bake is cached and reused, dated as its source; a changed file bakes again and drops the old bake; a broken one is an error naming it
    #[test]
    fn bakes_are_cached_by_content() {
        let dir = std::env::temp_dir().join(format!("bruhl_macros_test_{}", std::process::id()));
        let (source, cache) = (dir.join("map.bruhl"), dir.join("baked"));
        fs::create_dir_all(&dir).unwrap();
        fs::write(&source, MapData::default().to_bruhl(Encoding::Text)).unwrap();
        let first = bake(&source, &cache).unwrap();
        let modified = |p: &Path| fs::metadata(p).unwrap().modified().unwrap();
        assert_eq!(modified(&first), modified(&source));
        fs::write(&first, b"cached").unwrap();
        assert_eq!(bake(&source, &cache).unwrap(), first);
        assert_eq!(fs::read(&first).unwrap(), b"cached", "taken from the cache, not baked again");
        fs::write(&source, MapData::default().to_bruhl(Encoding::Binary)).unwrap();
        let second = bake(&source, &cache).unwrap();
        assert_ne!(second, first);
        assert!(!first.exists() && second.exists(), "the stale bake is gone");
        fs::write(&source, b"not a map").unwrap();
        let err = bake(&source, &cache).unwrap_err();
        assert!(err.contains("map.bruhl") && err.contains("not a .bruhl file"), "{err}");
        fs::remove_dir_all(&dir).unwrap();
    }

    //builds running alongside bake the same file at once: each gets a whole blob that stays in place, none removes another's
    #[test]
    fn simultaneous_bakes_keep_each_others_blob() {
        let dir = std::env::temp_dir().join(format!("bruhl_macros_race_{}", std::process::id()));
        let (source, cache) = (dir.join("map.bruhl"), dir.join("baked"));
        fs::create_dir_all(&dir).unwrap();
        fs::write(&source, MapData::default().to_bruhl(Encoding::Binary)).unwrap();
        let want = MapData::from_bruhl(&fs::read(&source).unwrap()).unwrap().build().to_blob();
        for _ in 0..20 {
            let _ = fs::remove_dir_all(&cache);
            std::thread::scope(|scope| {
                for _ in 0..8 {
                    scope.spawn(|| {
                        let blob = bake(&source, &cache).unwrap();
                        assert_eq!(fs::read(&blob).unwrap(), want);
                    });
                }
            });
            assert_eq!(fs::read_dir(&cache).unwrap().count(), 1, "one blob, no temp files left");
        }
        fs::remove_dir_all(&dir).unwrap();
    }
}
