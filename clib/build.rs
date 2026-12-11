// Copyright 2024 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

extern crate cbindgen;

use std::{env, fs, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=src/lib.rs");
    println!("cargo:rerun-if-changed=cbindgen.toml");
    println!("cargo:rerun-if-changed=rbrotli_enc.h");
    println!("cargo:rerun-if-env-changed=RBROTLI_UPDATE_HEADER");
    let crate_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let mut buf = Vec::new();
    cbindgen::generate(&crate_dir)
        .expect("Unable to generate bindings")
        .write(&mut buf);
    fs::write(out_dir.join("rbrotli_enc.h"), &buf).expect("Unable to write OUT_DIR/rbrotli_enc.h");
    if env::var_os("RBROTLI_UPDATE_HEADER").is_some() {
        let header_path = crate_dir.join("rbrotli_enc.h");
        if fs::read(&header_path).ok().as_deref() != Some(buf.as_slice()) {
            let tmp = crate_dir.join(format!(".rbrotli_enc.h.tmp.{}", std::process::id()));
            fs::write(&tmp, &buf).expect("Unable to write temporary rbrotli_enc.h");
            fs::rename(&tmp, &header_path).expect("Unable to atomically replace rbrotli_enc.h");
        }
    }
}
