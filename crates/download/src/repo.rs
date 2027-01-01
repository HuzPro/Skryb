//! What a repository on Hugging Face holds.

use std::path::{Component, Path};

use serde_json::Value;

use crate::{Failure, Web};

pub const HUGGING_FACE: &str = "https://huggingface.co";
const LONGEST_LIST: usize = 16 << 20;
/// Far more than any model has.
const MOST_BYTES: u64 = 1 << 40;
/// The same weights in other forms, and what is only for people to look at.
const LEFT_OUT_EXACT: [&str; 4] = ["pytorch_model.bin", "nemotron-3-diarization.nemo", ".gitattributes", ".gitignore"];
const LEFT_OUT_SUFFIXES: [&str; 10] =
    [".h5", ".msgpack", ".gguf", ".fsq", ".png", ".jpg", ".gif", ".mp4", ".wav", ".mp3"];

/// One commit of a repository.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Repo {
    pub commit: String,
    pub files: Vec<RepoFile>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepoFile {
    pub name: String,
    pub size: u64,
    pub url: String,
}

/// The files to bring of `repo` at `revision`, or of its newest commit without one. With `weights`, that is the only
/// file with weights among them.
pub fn resolve(web: &Web, hub: &str, repo: &str, revision: &str, weights: &str) -> Result<Repo, Failure> {
    resolve_until(web, hub, repo, revision, weights, &|| false)
}

/// Like [`resolve`], cancelling the HTTP request promptly if `stop()` becomes true.
pub fn resolve_until(
    web: &Web,
    hub: &str,
    repo: &str,
    revision: &str,
    weights: &str,
    stop: &dyn Fn() -> bool,
) -> Result<Repo, Failure> {
    let at = if revision.is_empty() { String::new() } else { format!("/revision/{revision}") };
    let list = web.read_until(&format!("{hub}/api/models/{repo}{at}?blobs=true"), LONGEST_LIST, stop)?;
    let list: Value = serde_json::from_slice(&list).map_err(|error| unusable(&error.to_string()))?;
    let commit = list["sha"].as_str().unwrap_or_default();
    if !is_commit(commit) || (is_commit(revision) && commit != revision) {
        return Err(unusable(&format!("{repo} is at {commit:?} where {revision:?} was asked for")));
    }
    let mut files = Vec::new();
    for file in list["siblings"].as_array().into_iter().flatten() {
        let (Some(name), Some(size)) = (file["rfilename"].as_str(), file["size"].as_u64()) else { continue };
        if !is_wanted(name, weights) {
            continue;
        }
        if !stays_inside(name) {
            return Err(unusable(&format!("{repo} has a file called {name:?}")));
        }
        let url = format!("{hub}/{repo}/resolve/{commit}/{}", for_an_address(name));
        files.push(RepoFile { name: name.to_owned(), size, url });
    }
    if files.is_empty() {
        return Err(unusable(&format!("{repo} is empty")));
    }
    if files.iter().map(|file| file.size).fold(0, u64::saturating_add) > MOST_BYTES {
        return Err(unusable(&format!("{repo} is too large to be true")));
    }
    Ok(Repo { commit: commit.to_owned(), files })
}

fn unusable(why: &str) -> Failure {
    log::warn!("The list of a model's files can't be used: {why}");
    Failure::Unfit("The server didn't send what Skryb asked for. Try again later.".into())
}

fn is_commit(text: &str) -> bool {
    text.len() == 40 && text.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_wanted(name: &str, weights: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if !weights.is_empty() {
        return lower == weights.to_ascii_lowercase() || lower.ends_with(".json");
    }
    let is_other_form = lower.contains(".fp32-") || lower.ends_with(".index.fp32.json") || lower.starts_with("readme");
    !is_other_form
        && !LEFT_OUT_EXACT.contains(&lower.as_str())
        && !LEFT_OUT_SUFFIXES.iter().any(|end| lower.ends_with(end))
}

/// The server names the files, so none of them may lie outside the model's folder.
fn stays_inside(name: &str) -> bool {
    !name.is_empty()
        && !name.contains(['\\', ':'])
        && Path::new(name).components().all(|part| matches!(part, Component::Normal(_)))
}

fn for_an_address(name: &str) -> String {
    let plain = |byte: u8| byte.is_ascii_alphanumeric() || b"-._~/".contains(&byte);
    let one = |byte| if plain(byte) { char::from(byte).to_string() } else { format!("%{byte:02X}") };
    name.bytes().map(one).collect()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::testing::Server;

    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

    fn listed(sha: &str, files: &[(&str, u64)]) -> Result<Repo, Failure> {
        let files: Vec<_> = files.iter().map(|(name, size)| json!({"rfilename": name, "size": size})).collect();
        let list = json!({"sha": sha, "siblings": files}).to_string();
        let server = Server::start();
        server.put(&format!("/api/models/some/model/revision/{COMMIT}?blobs=true"), list.as_bytes());
        resolve(&Web::new("test").unwrap(), &server.address(), "some/model", COMMIT, "")
    }

    #[test]
    fn a_repository_is_brought_without_what_nothing_reads() {
        let files = [("config.json", 5), ("README.md", 9), ("model.safetensors", 70), ("a b/ü.txt", 1), ("x.gguf", 8)];
        let repo = listed(COMMIT, &files).unwrap();
        let names: Vec<_> = repo.files.iter().map(|file| (file.name.as_str(), file.size)).collect();
        assert_eq!(names, [("config.json", 5), ("model.safetensors", 70), ("a b/ü.txt", 1)]);
        assert!(repo.files[2].url.ends_with(&format!("/some/model/resolve/{COMMIT}/a%20b/%C3%BC.txt")));
        assert!(is_wanted("one.nemo", "one.nemo") && is_wanted("config.json", "one.nemo"));
        assert!(!is_wanted("model.safetensors", "one.nemo"));
    }

    #[test]
    fn another_commit_than_the_one_asked_for_or_a_file_outside_the_folder_is_refused() {
        assert!(listed("f123456789abcdef0123456789abcdef01234567", &[("config.json", 5)]).is_err());
        assert!(listed("main", &[("config.json", 5)]).is_err());
        for name in
            ["", "../config.json", "/config.json", "a/../../b.json", "C:/b.json", "a\\..\\..\\b.json", "b.json:x"]
        {
            assert!(listed(COMMIT, &[(name, 5)]).is_err(), "{name}");
        }
        // Case-insensitive ignore matching on Windows.
        assert!(!is_wanted("MODEL.GGUF", ""));
        assert!(!is_wanted("readme.md", ""));
        assert!(is_wanted("sub/pytorch_model.bin", ""));
    }
}
