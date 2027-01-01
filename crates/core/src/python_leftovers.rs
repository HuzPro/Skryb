//! What only a Skryb in Python needed, and left among the models.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::downloads::{DELETED, delete_folder};
use crate::files::is_symlink_or_junction;
use crate::random;

/// PyTorch, one for each maker of graphics cards, and what a download of it that broke off has left.
const PYTORCH: &str = "pytorch";
const IN_PYTORCH: [&str; 3] = ["amd_rocm", "nvidia_cuda", "downloads"];
/// Phonon's weights as a Skryb up to 0.38 unpacked them beside the download.
const UNPACKED_PHONON: &str = ".phonon2";

/// Delete PyTorch and the unpacked Phonon from the folder `models`, and say how many bytes that freed.
///
/// It can take a while, so it is for the background. Only folders of exactly these names go, and nothing that lies behind
/// a link. One with a file that is still in use stays whole for the next time.
pub fn delete_what_python_left(models: &Path) -> u64 {
    let pytorch = models.join(PYTORCH);
    let mut freed = 0;
    if is_real_folder(&pytorch) {
        freed += IN_PYTORCH.iter().map(|name| delete(&pytorch.join(name), models)).sum::<u64>();
        // Windows refuses it while there is anything else in it.
        let _ = fs::remove_dir(&pytorch);
    }
    let is_model =
        |folder: &PathBuf| folder.file_name().is_some_and(|name| name.to_string_lossy().starts_with("models--"));
    for model in real_folders_in(models).filter(is_model) {
        for snapshot in real_folders_in(&model.join("snapshots")) {
            freed += delete(&snapshot.join(UNPACKED_PHONON), models);
        }
    }
    freed
}

/// Move `folder` aside in `models` first: Windows won't move one with an open file in it, where deleting it would stop
/// halfway. What a virus scanner still holds after that goes at the next start, as with a deleted model.
fn delete(folder: &Path, models: &Path) -> u64 {
    if !is_real_folder(folder) {
        return 0;
    }
    let moved = random::hex::<4>().and_then(|name| {
        let aside = models.join(format!("{DELETED}{name}"));
        fs::rename(folder, &aside).map(|()| aside)
    });
    let aside = match moved {
        Ok(aside) => aside,
        Err(error) => {
            log::info!("{} is still in use and stays for now: {error}", folder.display());
            return 0;
        }
    };
    let size = size_of(&aside);
    match delete_folder(&aside) {
        Ok(()) => size,
        Err(error) => {
            log::warn!("{} isn't all deleted yet: {error}", aside.display());
            size.saturating_sub(size_of(&aside))
        }
    }
}

fn is_real_folder(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|about| about.is_dir()) && !is_symlink_or_junction(path)
}

fn real_folders_in(folder: &Path) -> impl Iterator<Item = PathBuf> + use<> {
    let entries = if is_real_folder(folder) { fs::read_dir(folder) } else { Err(io::ErrorKind::NotFound.into()) };
    entries.into_iter().flatten().flatten().map(|entry| entry.path()).filter(|path| is_real_folder(path))
}

fn size_of(folder: &Path) -> u64 {
    let (mut size, mut folders) = (0, vec![folder.to_path_buf()]);
    while let Some(folder) = folders.pop() {
        for entry in fs::read_dir(folder).into_iter().flatten().flatten() {
            let path = entry.path();
            if is_real_folder(&path) {
                folders.push(path);
            } else if let Ok(about) = fs::symlink_metadata(&path) {
                size += about.len();
            }
        }
    }
    size
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    use super::*;
    use crate::files::testing::Scratch;

    fn lay(file: &Path) {
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(file, [7; 100]).unwrap();
    }

    fn link(from: &Path, to: &Path) {
        fs::create_dir_all(from.parent().unwrap()).unwrap();
        let from: PathBuf = from.components().collect(); // mklink takes a / for a switch
        let made = Command::new("cmd").args(["/C", "mklink", "/J"]).arg(from).arg(to).output().unwrap();
        assert!(made.status.success());
    }

    #[test]
    fn only_pytorch_and_the_unpacked_phonon_go() {
        let models = Scratch::new();
        let gone = [
            "pytorch/amd_rocm/torch/lib/torch_cpu.dll",
            "pytorch/nvidia_cuda/torch/__init__.py",
            "pytorch/downloads/torch.whl.part",
            "pytorch/downloads/unpacked/torch/__init__.py",
            "models--a--phonon/snapshots/1/.phonon2/weights.bin",
            "models--a--phonon/snapshots/2/.phonon2/deep/weights.bin",
        ];
        let kept = [
            "pytorch/mine.txt",
            "amd-runtime/bin/amdhip64_7.dll",
            "openvino/packages/openvino/__init__.py",
            "models--a--phonon/snapshots/1/model.safetensors",
            "models--a--phonon/snapshots/1/.phonon25/weights.bin",
            "models--a--phonon/.phonon2/weights.bin",
            "other/snapshots/1/.phonon2/weights.bin",
            ".phonon2/weights.bin",
            "amd_rocm/torch.dll",
        ];
        for file in gone.iter().chain(&kept) {
            lay(&models.join(file));
        }
        let read_only = models.join(gone[0]);
        let mut may = fs::metadata(&read_only).unwrap().permissions();
        may.set_readonly(true);
        fs::set_permissions(&read_only, may).unwrap();

        assert_eq!(delete_what_python_left(&models), 100 * gone.len() as u64);
        for file in gone {
            assert!(!models.join(file).exists(), "{file}");
        }
        for file in kept {
            assert!(models.join(file).exists(), "{file}");
        }
        assert_eq!(delete_what_python_left(&models), 0);

        fs::remove_file(models.join("pytorch/mine.txt")).unwrap();
        assert_eq!(delete_what_python_left(&models), 0);
        assert!(!models.join("pytorch").exists(), "an empty one is of no use");
        assert!(
            fs::read_dir(&*models)
                .unwrap()
                .flatten()
                .all(|one| !one.file_name().to_string_lossy().contains("deleting"))
        );
    }

    #[test]
    fn nothing_behind_a_link_goes() {
        let (models, elsewhere) = (Scratch::new(), Scratch::new());
        let behind =
            ["amd_rocm/torch.dll", "snapshots/1/.phonon2/weights.bin", "1/.phonon2/weights.bin", "weights.bin"];
        for file in behind {
            lay(&elsewhere.join(file));
        }
        link(&models.join("pytorch"), &elsewhere);
        link(&models.join("models--linked"), &elsewhere);
        link(&models.join("models--a/snapshots"), &elsewhere);
        link(&models.join("models--b/snapshots/1"), &elsewhere.join("1"));
        link(&models.join("models--c/snapshots/1/.phonon2"), &elsewhere);
        assert_eq!(delete_what_python_left(&models), 0);

        fs::remove_dir(models.join("pytorch")).unwrap();
        link(&models.join("pytorch/nvidia_cuda"), &elsewhere);
        lay(&models.join("pytorch/amd_rocm/torch.dll"));
        link(&models.join("pytorch/amd_rocm/inside"), &elsewhere);
        assert_eq!(delete_what_python_left(&models), 100);
        assert!(!models.join("pytorch/amd_rocm").exists());
        assert!(models.join("pytorch/nvidia_cuda/weights.bin").exists());
        for file in behind {
            assert!(elsewhere.join(file).exists(), "{file}");
        }
    }

    #[test]
    fn a_pytorch_that_is_still_in_use_stays_whole() {
        let models = Scratch::new();
        let files = ["pytorch/amd_rocm/torch/a.dll", "pytorch/amd_rocm/torch/b.dll"].map(|file| models.join(file));
        files.iter().for_each(|file| lay(file));
        let in_use = fs::File::open(&files[1]).unwrap();
        assert_eq!(delete_what_python_left(&models), 0);
        assert!(files.iter().all(|file| file.exists()));
        drop(in_use);
        assert_eq!(delete_what_python_left(&models), 200);
    }
}
