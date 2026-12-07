//! Where the draft head's frequent sub-vocabulary comes from (QWEN_DRAFT_VOCAB, default "65536"): a path, or a size N looked up
//! next to the model: `<model>/draft_vocab_N.json`, `<model>/../draft_vocab_N.json` (Qwen3.8,
//! where it always was), `<model>/../../derived/draft_vocab_N.json` (Qwen4: counted on Qwen4
//! text). QWEN_DRAFT_VOCAB_DIR, else QWEN_ASSETS (the release's assets/qwen38 or assets/qwen4), overrides the search with one directory. The first existing file
//! wins; none: the first candidate (Model::load then builds no draft head and the MTP uses the full output head).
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
