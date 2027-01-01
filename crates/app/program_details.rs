//! What Windows shows of a program: its icon, and the name and version in notices, Task Manager and Startup apps.
//! Both `build.rs` files of the programs use it.

use std::path::{Path, PathBuf};

/// Give each program of this package its details and the manifest.
#[allow(dead_code)]
pub fn embed(programs: &[&str]) {
    println!("cargo:rustc-link-arg-bins=/MANIFEST:NO"); // the linker's own would be a second one
    for program in programs {
        embed_resource::compile_for(script(program), [program], embed_resource::NONE)
            .manifest_required()
            .expect("the Windows SDK's resource compiler is there");
    }
}

/// The same for what else this package builds, a library too.
#[allow(dead_code)]
pub fn embed_in_all() {
    println!("cargo:rustc-link-arg=/MANIFEST:NO");
    embed_resource::compile_for_everything(script("Skryb"), embed_resource::NONE)
        .manifest_required()
        .expect("the Windows SDK's resource compiler is there");
}

fn script(name: &str) -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let (icon, manifest) = (root.join("brand/skryb.ico"), root.join("crates/app/skryb.manifest"));
    for file in [&icon, &manifest, &root.join("crates/app/program_details.rs")] {
        println!("cargo:rerun-if-changed={}", file.display());
    }
    let out = std::env::var("OUT_DIR").expect("cargo sets OUT_DIR");
    let script = Path::new(&out).join(format!("{name}.rc"));
    std::fs::write(&script, details(name, &icon, &manifest)).expect("the build folder can be written to");
    script
}

fn details(name: &str, icon: &Path, manifest: &Path) -> String {
    let version = env!("CARGO_PKG_VERSION");
    let numbers =
        [env!("CARGO_PKG_VERSION_MAJOR"), env!("CARGO_PKG_VERSION_MINOR"), env!("CARGO_PKG_VERSION_PATCH"), "0"]
            .join(",");
    let quoted = |path: &Path| path.display().to_string().replace('\\', "\\\\");
    format!(
        r#"#pragma code_page(65001)
1 ICON "{icon}"
1 24 "{manifest}"
1 VERSIONINFO
FILEVERSION {numbers}
PRODUCTVERSION {numbers}
FILEOS 0x40004L
FILETYPE 1L
BEGIN
    BLOCK "StringFileInfo"
    BEGIN
        BLOCK "040904B0"
        BEGIN
            VALUE "CompanyName", "Skryb"
            VALUE "FileDescription", "Skryb"
            VALUE "FileVersion", "{version}"
            VALUE "InternalName", "{name}"
            VALUE "ProductName", "Skryb"
            VALUE "ProductVersion", "{version}"
        END
    END
    BLOCK "VarFileInfo"
    BEGIN
        VALUE "Translation", 0x409, 1200
    END
END
"#,
        icon = quoted(icon),
        manifest = quoted(manifest),
    )
}
