//! Hugging Face for one program and one model, for trying Skryb's setup where there is no internet:
//! `stand_in_hub <repo> <commit> <folder with the files> <milliseconds between pieces> <program>`

use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

use skryb_download::testing::Server;

fn main() {
    let given: Vec<String> = std::env::args().skip(1).collect();
    let [repo, commit, folder, wait, program] = given.as_slice() else {
        panic!("stand_in_hub <repo> <commit> <folder with the files> <milliseconds between pieces> <program>")
    };
    let server = Server::start();
    server.wait_between_pieces(Duration::from_millis(wait.parse().expect("the wait is a number")));
    let mut files = Vec::new();
    for file in PathBuf::from(folder).read_dir().expect("the folder is there").flatten() {
        let name = file.file_name().into_string().expect("the name is plain");
        let content = std::fs::read(file.path()).expect("the file can be read");
        files.push(serde_json::json!({"rfilename": name, "size": content.len()}));
        server.put(&format!("/{repo}/resolve/{commit}/{name}"), &content);
    }
    let list = serde_json::json!({"sha": commit, "siblings": files}).to_string();
    server.put(&format!("/api/models/{repo}/revision/{commit}?blobs=true"), list.as_bytes());
    let ended = Command::new(program).env("HF_ENDPOINT", server.address()).status();
    println!("{program}: {ended:?}");
}
