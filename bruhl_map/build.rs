//fingerprints bruhl_map's own source, so a map include_map! baked and cached is rebaked after any change to how maps are built or laid out, not only after a BLOB_VERSION bump
use std::{fs, path::Path};

fn hash_dir(dir: &Path, h: &mut u64) {
    let mut entries: Vec<_> = fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            hash_dir(&path, h);
        } else {
            for b in path.file_name().unwrap().as_encoded_bytes().iter().chain(&fs::read(&path).unwrap()) {
                *h = (*h ^ *b as u64).wrapping_mul(0x0100_0000_01b3); //FNV-1a
            }
        }
    }
}

fn main() {
    println!("cargo::rerun-if-changed=src");
    let mut h = 0xcbf2_9ce4_8422_2325;
    hash_dir(Path::new("src"), &mut h);
    println!("cargo::rustc-env=BRUHL_MAP_SOURCE_HASH={h:016x}");
}
