//! Where the draft head's frequent sub-vocabulary comes from (QWEN_DRAFT_VOCAB, default "65536"): a path, or a size N looked up
//! in the model directory, its parent, or the derived directory. QWEN_DRAFT_VOCAB_DIR
//! (or QWEN_ASSETS, e.g. assets/qwen4) overrides the search path. A missing vocabulary
//! falls back to the full output head.
use std::path::Path;

pub fn resolve(dir: &Path, v: &str) -> String {
    if v.is_empty() || !v.chars().all(|c| c.is_ascii_digit()) { return v.to_string(); }
    let name = format!("draft_vocab_{v}.json");
    let cands: Vec<std::path::PathBuf> = match std::env::var("QWEN_DRAFT_VOCAB_DIR").or_else(|_| std::env::var("QWEN_ASSETS")) {
        Ok(d) => vec![Path::new(&d).join(&name)],
        Err(_) => vec![dir.join(&name), dir.join("..").join(&name), dir.join("../../derived").join(&name)],
    };
    let pick = cands.iter().find(|p| p.exists()).unwrap_or(&cands[0]);
    let p = pick.canonicalize().unwrap_or_else(|_| pick.clone());
    p.to_string_lossy().into_owned()
}
