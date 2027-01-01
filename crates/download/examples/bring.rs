//! Bring a repository from Hugging Face: `bring <repository> <commit> <folder>`.

use std::path::PathBuf;
use std::time::Instant;

use skryb_download::{HUGGING_FACE, Wanted, Web, fetch, resolve};

fn main() {
    let mut arguments = std::env::args().skip(1);
    let mut next = || arguments.next().expect("bring <repository> <commit> <folder>");
    let (repo, commit, folder) = (next(), next(), PathBuf::from(next()));
    let web = Web::new("skryb").unwrap();
    for file in resolve(&web, HUGGING_FACE, &repo, &commit, "").unwrap().files {
        let (started, target) = (Instant::now(), folder.join(&file.name));
        fetch(&web, &Wanted { url: &file.url, target: &target, size: file.size }, &|_| (), &|| false).unwrap();
        println!("{} bytes in {:?}: {}", file.size, started.elapsed(), file.name);
    }
}
