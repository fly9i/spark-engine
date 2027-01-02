//! DeepSeek-V4.1-Flash prompt renderer & DSML tool-call / thinking output parser.
//!
//! Strictly mirrors `/models/DeepSeek-V4.1-Flash-1214/encoding/encoding.py` + `serve/ds41_server.py`:
//! - Only template-emitted control tokens are encoded as special IDs; user/tool/assistant text
//!   is always encoded via `BpeTokenizer::encode_literal` (immune to control-token injection).
//! - Supports `thinking` / `reasoning_effort`, OpenAI `tools` / `tool_choice` (`auto`/`none`/
//!   `required`/named function), `role="tool"` merging, `prefix: true`, and `response_format`.

use super::bpe::{BpeTokenizer, StreamDecoder};
use super::mm::{self, CanvasItem, MediaLoader};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::sync::Arc;

pub const BOS: &str = "<｜begin▁of▁sentence｜>";
pub const EOS: &str = "<｜end▁of▁sentence｜>";
pub const SYS_SP: &str = "<｜System｜>";
pub const USER_SP: &str = "<｜User｜>";
pub const ASST_SP: &str = "<｜Assistant｜>";
pub const THINK_START: &str = "<think>";
pub const THINK_END: &str = "</think>";
pub const DSML_TOK: &str = "｜DSML｜";
pub const LATEST_REMINDER_SP: &str = "<｜latest_reminder｜>";

/// The 8 DeepSeek-V4.1-Flash-1214 visual grounding tokens preserved as special IDs in `assistant` turns
/// (while remaining ordinary literal text in `user` / `tool` / `system` turns, matching `encoding.py`).
const GROUNDING_TOKENS: [&str; 8] = [
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
];

pub struct SpecialIds {
    pub bos: i64,
    pub eos: i64,
    pub sys: i64,
    pub user: i64,
    pub asst: i64,
    pub think_start: i64,
    pub think_end: i64,
    pub dsml: i64,
    pub latest_reminder: Option<i64>,
    pub grounding: Vec<(&'static str, i64)>,
}

impl SpecialIds {
    pub fn resolve(tk: &BpeTokenizer) -> Result<Self, String> {
        let req = |s: &str| tk.special_id(s).ok_or_else(|| format!("missing special token {s}"));
        let grounding = GROUNDING_TOKENS
            .iter()
            .filter_map(|&tok| tk.special_id(tok).map(|id| (tok, id)))
            .collect();
        Ok(Self {
            bos: req(BOS)?,
            eos: req(EOS)?,
            sys: req(SYS_SP)?,
            user: req(USER_SP)?,
            asst: req(ASST_SP)?,
            think_start: req(THINK_START)?,
            think_end: req(THINK_END)?,
            dsml: req(DSML_TOK)?,
            latest_reminder: tk.special_id(LATEST_REMINDER_SP),
            grounding,
        })
    }
}

pub fn mm_strict() -> bool {
    std::env::var("SPARK_MM_STRICT").ok().as_deref() == Some("1")
}

fn omitted_media_text(kind: &str, reason: &str) -> String {
    let cleaned: Vec<&str> = reason.split_whitespace().collect();
    let msg = if cleaned.is_empty() {
        "unsupported media".to_string()
    } else {
        cleaned.join(" ")
    };
    format!("[{kind} omitted: {msg}]")
}

pub struct ChatPromptConfig {
    pub thinking: bool,
    pub effort: i64, // 1..=100 (default 75)
    pub default_max_tokens: usize,
    pub forced_tool_name: Option<String>, // tool_choice = function
    pub require_tool: bool,               // tool_choice = required
}

pub fn parse_thinking_and_effort(body: &Value) -> Result<ChatPromptConfig, (u16, String)> {
    let mut thinking = true;
    let mut effort: i64 = 75;
    let mut effort_set_none = false;

    // 1) reasoning_effort
    if let Some(re) = body.get("reasoning_effort").filter(|v| !v.is_null()) {
        if let Some(s) = re.as_str() {
            match s {
                "none" | "off" | "disabled" => {
                    thinking = false;
                    effort_set_none = true;
                }
                "minimal" | "low" => effort = 50,
                "medium" | "high" | "xhigh" => effort = 75,
                "max" | "ultra" => effort = 100,
                other => return Err((400, format!("unknown reasoning_effort: {other}"))),
            }
        } else if let Some(n) = re.as_i64() {
            if n == 0 {
                thinking = false;
                effort_set_none = true;
            } else if (1..=100).contains(&n) {
                effort = n;
            } else {
                return Err((400, format!("reasoning_effort integer out of range 1..=100: {n}")));
            }
        } else {
            return Err((400, "invalid reasoning_effort type".into()));
        }
    }

    // 2) top-level thinking: {"type": "disabled"|"enabled"} or bool
    if let Some(th) = body.get("thinking").filter(|v| !v.is_null()) {
        if let Some(b) = th.as_bool() {
            thinking = b;
        } else if let Some(t) = th.get("type").and_then(|v| v.as_str()) {
            match t {
                "disabled" => thinking = false,
                "enabled" | "adaptive" => thinking = true,
                other => return Err((400, format!("invalid thinking.type: {other}"))),
            }
        }
    }

    // 3) chat_template_kwargs.thinking / enable_thinking
    if let Some(kw) = body.get("chat_template_kwargs").and_then(|v| v.as_object()) {
        if let Some(b) = kw.get("thinking").or_else(|| kw.get("enable_thinking")).and_then(|v| v.as_bool()) {
            thinking = b;
        }
    }
    if let Some(b) = body.get("enable_thinking").and_then(|v| v.as_bool()) {
        thinking = b;
    }

    let _ = effort_set_none;
    let default_max_tokens = if !thinking {
        8192
    } else if effort >= 100 {
        262144
    } else {
        65536
    };

    // 4) tool_choice
    let mut forced_tool_name = None;
    let mut require_tool = false;
    if let Some(tc) = body.get("tool_choice").filter(|v| !v.is_null()) {
        if let Some(s) = tc.as_str() {
            match s {
                "auto" | "none" => {}
                "required" => {
                    if thinking {
                        return Err((400, "tool_choice='required' is not supported in thinking mode".into()));
                    }
                    require_tool = true;
                }
                other => return Err((400, format!("unsupported tool_choice: {other}"))),
            }
        } else if let Some(obj) = tc.as_object() {
            if let Some(name) = obj.get("function").and_then(|f| f.get("name")).and_then(|n| n.as_str()) {
                if thinking {
                    return Err((400, "named tool_choice is not supported in thinking mode".into()));
                }
                forced_tool_name = Some(name.to_string());
                require_tool = true;
            }
        }
    }

    Ok(ChatPromptConfig { thinking, effort, default_max_tokens, forced_tool_name, require_tool })
}

struct PromptBuf<'a> {
    tk: &'a BpeTokenizer,
    ids: Vec<i64>,
}

impl<'a> PromptBuf<'a> {
    fn new(tk: &'a BpeTokenizer) -> Self {
        Self { tk, ids: Vec::with_capacity(512) }
    }
    fn lit(&mut self, s: &str) {
        self.tk.encode_literal(s, &mut self.ids);
    }
    fn sp(&mut self, id: i64) {
        self.ids.push(id);
    }
    /// Encode assistant text preserving the 8 DS41-1214 grounding tags as special tokens while
    /// keeping all other text (including `</think>`, `<｜DSML｜>`, `<｜deepseek_image｜>`) literal.
    fn lit_assistant(&mut self, s: &str, sp: &SpecialIds) {
        if sp.grounding.is_empty() || !s.contains("<｜") {
            self.lit(s);
            return;
        }
        let mut rest = s;
        while !rest.is_empty() {
            let mut best: Option<(usize, usize, i64)> = None;
            for &(tok, id) in &sp.grounding {
                if let Some(pos) = rest.find(tok) {
                    if best.map_or(true, |(bpos, _, _)| pos < bpos) {
                        best = Some((pos, tok.len(), id));
                    }
                }
            }
            let Some((pos, len, id)) = best else {
                self.lit(rest);
                break;
            };
            if pos > 0 {
                self.lit(&rest[..pos]);
            }
            self.sp(id);
            rest = &rest[pos + len..];
        }
    }
}

pub struct EncodedPrompt {
    pub ids: Vec<i64>,
    pub mm_positions: Vec<(Arc<CanvasItem>, usize)>,
    pub mm_prep_ms: f64,
}

fn extract_text_content(v: Option<&Value>) -> String {
    let Some(val) = v else { return String::new() };
    if let Some(s) = val.as_str() {
        return s.to_string();
    }
    if let Some(arr) = val.as_array() {
        let mut parts = Vec::new();
        for item in arr {
            if let Some(s) = item.as_str() {
                parts.push(s.to_string());
            } else if matches!(item.get("type").and_then(|t| t.as_str()), Some("text" | "input_text")) {
                if let Some(t) = item.get("text").and_then(|x| x.as_str()) {
                    parts.push(t.to_string());
                }
            }
        }
        return parts.join("\n");
    }
    String::new()
}

enum LoadedMedia {
    Image(Arc<CanvasItem>),
    Omitted(String),
}

/// Normalize a message's `content` (string, single dict, or part array) into either a plain text
/// string (when text-only) or a JSON array of `{"type":"text","text":...}` and `{"type":"__mm_ref","idx":...}`
/// blocks, collecting raw image parts into `media_parts`.
/// Resilient media contract (PR #10): when `strict == false` (default), unsupported media parts
/// degrade to a compact text note so multi-turn sessions are never bricked; `SPARK_MM_STRICT=1`
/// restores strict HTTP 400 rejection.
fn parse_content_parts(
    val: Option<&Value>,
    vision_enabled: bool,
    strict: bool,
    media_parts: &mut Vec<Value>,
) -> Result<Value, (u16, String)> {
    let Some(v) = val else { return Ok(Value::String(String::new())); };
    if v.is_null() {
        return Ok(Value::String(String::new()));
    }
    if let Some(s) = v.as_str() {
        return Ok(Value::String(s.to_string()));
    }
    let slice_owned;
    let items: &[Value] = if let Some(arr) = v.as_array() {
        arr
    } else if v.is_object() {
        slice_owned = [v.clone()];
        &slice_owned
    } else {
        return Err((400, "message content must be a string or array of content parts".into()));
    };

    let mut blocks: Vec<Value> = Vec::with_capacity(items.len());
    let mut has_img = false;
    for part in items {
        if let Some(s) = part.as_str() {
            blocks.push(json!({"type": "text", "text": s}));
            continue;
        }
        let Some(obj) = part.as_object() else {
            return Err((400, "content part must be a string or object".into()));
        };
        let t = obj.get("type").and_then(|x| x.as_str()).unwrap_or("");
        match (t, mm::part_kind(part)) {
            ("text" | "input_text", _) => {
                let txt = obj.get("text").and_then(|x| x.as_str()).unwrap_or("");
                blocks.push(json!({"type": "text", "text": txt}));
            }
            (_, Some("image")) => {
                if !vision_enabled {
                    let reason = "image input is disabled on this server (--vision off)";
                    if strict {
                        return Err((400, reason.into()));
                    }
                    eprintln!("[mm] omitted Image: {reason}");
                    blocks.push(json!({"type": "text", "text": omitted_media_text("Image", reason)}));
                    continue;
                }
                let idx = media_parts.len();
                media_parts.push(part.clone());
                blocks.push(json!({"type": "__mm_ref", "idx": idx}));
                has_img = true;
            }
            (_, Some("video")) => {
                let reason = "DeepSeek-V4.1 takes images only; video input is not supported";
                if strict {
                    return Err((400, reason.into()));
                }
                eprintln!("[mm] omitted Video: {reason}");
                blocks.push(json!({"type": "text", "text": omitted_media_text("Video", reason)}));
            }
            (_, Some("audio")) => {
                let reason = "this model has no audio encoder; audio input is not supported";
                if strict {
                    return Err((400, reason.into()));
                }
                eprintln!("[mm] omitted Audio: {reason}");
                blocks.push(json!({"type": "text", "text": omitted_media_text("Audio", reason)}));
            }
            _ => {
                let reason = format!("unsupported content type '{t}'");
                if strict {
                    return Err((400, format!("content part type '{t}' is not supported")));
                }
                eprintln!("[mm] omitted Attachment: {reason}");
                blocks.push(json!({"type": "text", "text": omitted_media_text("Attachment", &reason)}));
            }
        }
    }

    if has_img {
        Ok(Value::Array(blocks))
    } else {
        let joined: Vec<&str> = blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(|x| x.as_str()))
            .collect();
        Ok(Value::String(joined.join("\n")))
    }
}

fn emit_content_value(
    pb: &mut PromptBuf,
    val: Option<&Value>,
    loaded_media: &[LoadedMedia],
    mm_positions: &mut Vec<(Arc<CanvasItem>, usize)>,
) {
    let Some(v) = val else { return };
    if let Some(s) = v.as_str() {
        pb.lit(s);
        return;
    }
    if let Some(arr) = v.as_array() {
        for (bi, b) in arr.iter().enumerate() {
            if bi > 0 {
                pb.lit("\n\n");
            }
            match b.get("type").and_then(|x| x.as_str()) {
                Some("text") => pb.lit(b.get("text").and_then(|x| x.as_str()).unwrap_or("")),
                Some("__mm_ref") => {
                    if let Some(idx) = b.get("idx").and_then(|x| x.as_u64()).map(|x| x as usize) {
                        match loaded_media.get(idx) {
                            Some(LoadedMedia::Image(it)) => {
                                let pos = pb.ids.len();
                                pb.ids.extend_from_slice(&mm::salted_ids(&it.digest, it.n_tokens));
                                mm_positions.push((it.clone(), pos));
                            }
                            Some(LoadedMedia::Omitted(note)) => {
                                pb.lit(note);
                            }
                            None => {}
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

fn normalize_tools(body: &Value) -> Result<Vec<Value>, (u16, String)> {
    if body.get("tool_choice").and_then(|v| v.as_str()) == Some("none") {
        return Ok(Vec::new());
    }
    let Some(arr) = body.get("tools").and_then(|v| v.as_array()) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for item in arr {
        if item.get("defer_loading").and_then(|v| v.as_bool()) == Some(true) {
            continue;
        }
        let f = item.get("function").unwrap_or(item);
        let Some(name) = f.get("name").and_then(|v| v.as_str()) else {
            return Err((400, "tool missing function.name".into()));
        };
        if !seen.insert(name.to_string()) {
            return Err((400, format!("duplicate tool name: {name}")));
        }
        let mut norm = Map::new();
        norm.insert("name".into(), json!(name));
        if let Some(desc) = f.get("description") {
            norm.insert("description".into(), desc.clone());
        }
        if let Some(params) = f.get("parameters") {
            norm.insert("parameters".into(), params.clone());
        }
        out.push(Value::Object(norm));
    }
    Ok(out)
}

fn emit_tools_section(pb: &mut PromptBuf, sp: &SpecialIds, tools: &[Value]) {
    pb.lit("\n\n## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<");
    pb.sp(sp.dsml);
    pb.lit(" calls>\" block like the following:\n\n<");
    pb.sp(sp.dsml);
    pb.lit(" calls>\n<");
    pb.sp(sp.dsml);
    pb.lit(" invoke name=\"$TOOL_NAME\">\n<");
    pb.sp(sp.dsml);
    pb.lit(" parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</");
    pb.sp(sp.dsml);
    pb.lit(" parameter>\n...\n</");
    pb.sp(sp.dsml);
    pb.lit(" invoke>\n<");
    pb.sp(sp.dsml);
    pb.lit(" invoke name=\"$TOOL_NAME2\">\n...\n</");
    pb.sp(sp.dsml);
    pb.lit(" invoke>\n</");
    pb.sp(sp.dsml);
    pb.lit(" calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by ");
    pb.sp(sp.think_start);
    pb.lit("), you MUST output your complete reasoning inside ");
    pb.sp(sp.think_start);
    pb.lit("...");
    pb.sp(sp.think_end);
    pb.lit(" BEFORE any tool calls or final response.\n\nOtherwise, output directly after ");
    pb.sp(sp.think_end);
    pb.lit(" with tool calls or final response.\n\n### Available Tool Schemas\n\n");
    for (i, t) in tools.iter().enumerate() {
        if i > 0 {
            pb.lit("\n");
        }
        pb.lit(&serde_json::to_string(t).unwrap_or_default());
    }
    pb.lit("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
}

fn emit_tool_calls(pb: &mut PromptBuf, sp: &SpecialIds, tcs: &[Value]) {
    pb.lit("\n\n<");
    pb.sp(sp.dsml);
    pb.lit(" calls>\n");
    for (idx, tc) in tcs.iter().enumerate() {
        if idx > 0 {
            pb.lit("\n");
        }
        let f = tc.get("function").unwrap_or(tc);
        let name = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
        let mut args_val = f.get("arguments").cloned().unwrap_or(Value::Object(Map::new()));
        for _ in 0..2 {
            if let Some(s) = args_val.as_str() {
                if let Ok(parsed) = serde_json::from_str::<Value>(s) {
                    args_val = parsed;
                    continue;
                }
            }
            break;
        }
        pb.lit("<");
        pb.sp(sp.dsml);
        pb.lit(" invoke name=\"");
        pb.lit(name);
        pb.lit("\">\n");
        if let Some(obj) = args_val.as_object() {
            for (pi, (k, v)) in obj.iter().enumerate() {
                if pi > 0 {
                    pb.lit("\n");
                }
                let (is_str, val_s) = match v.as_str() {
                    Some(s) => ("true", s.to_string()),
                    None => ("false", serde_json::to_string(v).unwrap_or_default()),
                };
                pb.lit("<");
                pb.sp(sp.dsml);
                pb.lit(" parameter name=\"");
                pb.lit(k);
                pb.lit("\" string=\"");
                pb.lit(is_str);
                pb.lit("\">");
                pb.lit(&val_s);
                pb.lit("</");
                pb.sp(sp.dsml);
                pb.lit(" parameter>");
            }
        }
        pb.lit("\n</");
        pb.sp(sp.dsml);
        pb.lit(" invoke>");
    }
    pb.lit("\n</");
    pb.sp(sp.dsml);
    pb.lit(" calls>");
}

/// Render OpenAI `/v1/chat/completions` request body into DeepSeek-V4.1 token IDs and multimodal canvases.
pub fn encode_chat_request(
    tk: &BpeTokenizer,
    sp: &SpecialIds,
    body: &Value,
    cfg: &ChatPromptConfig,
    media: Option<&MediaLoader>,
) -> Result<EncodedPrompt, (u16, String)> {
    encode_chat_request_with_strict(tk, sp, body, cfg, media, mm_strict())
}

pub fn encode_chat_request_with_strict(
    tk: &BpeTokenizer,
    sp: &SpecialIds,
    body: &Value,
    cfg: &ChatPromptConfig,
    media: Option<&MediaLoader>,
    strict: bool,
) -> Result<EncodedPrompt, (u16, String)> {
    let raw_msgs = body
        .get("messages")
        .and_then(|v| v.as_array())
        .ok_or_else(|| (400u16, "messages array is required".to_string()))?;
    if raw_msgs.is_empty() {
        return Err((400, "messages must not be empty".into()));
    }
    let tools = normalize_tools(body)?;
    let vision_enabled = media.is_some();

    // Normalize roles/content parts and collect image parts in prompt order.
    let mut media_parts: Vec<Value> = Vec::new();
    let mut norm_msgs: Vec<Value> = Vec::with_capacity(raw_msgs.len());
    for m in raw_msgs {
        let mut nm = m.clone();
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "developer" {
            nm["role"] = json!("system");
        }
        let parsed = parse_content_parts(m.get("content"), vision_enabled, strict, &mut media_parts)?;
        nm["content"] = parsed;
        norm_msgs.push(nm);
    }

    // Merge consecutive role="tool" messages into user tool_result blocks (sorted by preceding tool_calls id order)
    let mut msgs: Vec<Value> = Vec::with_capacity(norm_msgs.len() + 1);
    let mut i = 0usize;
    while i < norm_msgs.len() {
        let role = norm_msgs[i].get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "tool" {
            let mut group = Vec::new();
            while i < norm_msgs.len() && norm_msgs[i].get("role").and_then(|v| v.as_str()) == Some("tool") {
                group.push(&norm_msgs[i]);
                i += 1;
            }
            // Sort by previous assistant tool_calls id order when available
            if let Some(prev_tcs) = msgs.last().and_then(|m| m.get("tool_calls")).and_then(|v| v.as_array()) {
                let order: HashMap<&str, usize> = prev_tcs
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, tc)| tc.get("id").and_then(|v| v.as_str()).map(|id| (id, idx)))
                    .collect();
                group.sort_by_key(|m| {
                    m.get("tool_call_id")
                        .and_then(|v| v.as_str())
                        .and_then(|id| order.get(id).copied())
                        .unwrap_or(usize::MAX)
                });
            }
            let blocks: Vec<Value> = group
                .into_iter()
                .map(|m| json!({"type": "tool_result", "content": m.get("content").cloned().unwrap_or(json!(""))}))
                .collect();
            msgs.push(json!({"role": "user", "content_blocks": blocks}));
        } else {
            msgs.push(norm_msgs[i].clone());
            i += 1;
        }
    }

    // Load / decode / pad all referenced images into /dev/shm canvases before tokenizing.
    // Resilient default (PR #10): per-image failures degrade to `[Image omitted: ...]` while preserving
    // all valid images in the same request; `strict` (`SPARK_MM_STRICT=1`) returns HTTP 4xx immediately.
    let (loaded_media, mm_prep_ms) = if media_parts.is_empty() {
        (Vec::new(), 0.0)
    } else {
        let t0 = std::time::Instant::now();
        let loader = media.ok_or_else(|| (400u16, "image input is disabled on this server (--vision off)".to_string()))?;
        let req_kw = body.get("mm_processor_kwargs");
        let mut out = Vec::with_capacity(media_parts.len());
        for (idx, part) in media_parts.iter().enumerate() {
            match loader.load_image_part(part, req_kw) {
                Ok(it) => out.push(LoadedMedia::Image(it)),
                Err(e) => {
                    if strict {
                        return Err(e.into_pair());
                    }
                    eprintln!("[mm] omitted Image[{idx}]: {} (HTTP {})", e.message, e.status);
                    out.push(LoadedMedia::Omitted(omitted_media_text("Image", &e.message)));
                }
            }
        }
        (out, t0.elapsed().as_secs_f64() * 1e3)
    };

    // If tools or response_format exist and message 0 is not system, prepend an empty system message
    let rf = body.get("response_format").filter(|v| !v.is_null()).cloned();
    if (!tools.is_empty() || rf.is_some())
        && msgs.first().and_then(|m| m.get("role")).and_then(|v| v.as_str()) != Some("system")
    {
        msgs.insert(0, json!({"role": "system", "content": ""}));
    }

    // Find last user (or mid-conv system) index
    let mut last_user_idx: i64 = -1;
    for (idx, m) in msgs.iter().enumerate().rev() {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "user" || (role == "system" && idx > 0) {
            if let Some(cbs) = m.get("content_blocks").and_then(|v| v.as_array()) {
                if !cbs.iter().any(|b| matches!(b.get("type").and_then(|t| t.as_str()), Some("text" | "image" | "image_url" | "__mm_ref"))) {
                    continue;
                }
            }
            last_user_idx = idx as i64;
            break;
        }
    }

    let drop_thinking = tools.is_empty();
    let mut pb = PromptBuf::new(tk);
    let mut mm_positions: Vec<(Arc<CanvasItem>, usize)> = Vec::with_capacity(loaded_media.len());
    pb.sp(sp.bos);

    for (idx, m) in msgs.iter().enumerate() {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        let is_last = idx + 1 == msgs.len();
        let prefix_cont = is_last && role == "assistant" && m.get("prefix").and_then(|v| v.as_bool()) == Some(true);

        if idx == 0 && (cfg.thinking || role == "system") {
            pb.sp(sp.sys);
        }
        if idx == 0 && cfg.thinking {
            pb.lit(&format!(
                "Reasoning Effort: {} (range 1-100, the higher the value, the more thorough the reasoning)\n\n",
                cfg.effort
            ));
        }

        match role {
            "system" => {
                if idx > 0 {
                    pb.sp(sp.sys);
                }
                emit_content_value(&mut pb, m.get("content"), &loaded_media, &mut mm_positions);
                if idx == 0 && !tools.is_empty() {
                    emit_tools_section(&mut pb, sp, &tools);
                }
                if idx == 0 {
                    if let Some(rfv) = &rf {
                        let schema_s = serde_json::to_string(rfv).unwrap_or_default();
                        pb.lit(&format!(
                            "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{schema_s}"
                        ));
                    }
                }
            }
            "user" => {
                pb.sp(sp.user);
                if let Some(cbs) = m.get("content_blocks").and_then(|v| v.as_array()) {
                    for (bi, b) in cbs.iter().enumerate() {
                        if bi > 0 {
                            pb.lit("\n\n");
                        }
                        match b.get("type").and_then(|v| v.as_str()) {
                            Some("text") => pb.lit(b.get("text").and_then(|v| v.as_str()).unwrap_or("")),
                            Some("__mm_ref") => emit_content_value(&mut pb, Some(&json!([b])), &loaded_media, &mut mm_positions),
                            Some("tool_result") => {
                                pb.lit("<tool_result>");
                                emit_content_value(&mut pb, b.get("content"), &loaded_media, &mut mm_positions);
                                pb.lit("</tool_result>");
                            }
                            _ => {}
                        }
                    }
                } else {
                    emit_content_value(&mut pb, m.get("content"), &loaded_media, &mut mm_positions);
                }
            }
            "latest_reminder" => {
                if let Some(lr) = sp.latest_reminder {
                    pb.sp(lr);
                }
                emit_content_value(&mut pb, m.get("content"), &loaded_media, &mut mm_positions);
            }
            "assistant" => {
                let rc = m
                    .get("reasoning_content")
                    .or_else(|| m.get("reasoning"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if cfg.thinking && (!drop_thinking || (idx as i64) > last_user_idx) {
                    pb.lit(rc);
                    pb.sp(sp.think_end);
                }
                let content = extract_text_content(m.get("content"));
                pb.lit_assistant(&content, sp);
                if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                    if !tcs.is_empty() {
                        emit_tool_calls(&mut pb, sp, tcs);
                    }
                }
                if !prefix_cont {
                    pb.sp(sp.eos);
                }
            }
            other => return Err((400, format!("unsupported message role: {other}"))),
        }

        // Transition header into assistant turn
        let next_is_asst = idx + 1 < msgs.len()
            && msgs[idx + 1].get("role").and_then(|v| v.as_str()) == Some("assistant");
        if (role == "user" || (role == "system" && idx > 0)) && (is_last || next_is_asst) {
            pb.sp(sp.asst);
            if cfg.thinking && (!drop_thinking || (idx as i64) >= last_user_idx) {
                pb.sp(sp.think_start);
            } else {
                pb.sp(sp.think_end);
            }
        }
    }

    // Forced tool_choice prefill (non-thinking only)
    if cfg.require_tool {
        pb.lit("<");
        pb.sp(sp.dsml);
        pb.lit(" calls>\n");
        if let Some(name) = &cfg.forced_tool_name {
            pb.lit("<");
            pb.sp(sp.dsml);
            pb.lit(" invoke name=\"");
            pb.lit(name);
            pb.lit("\">\n");
        }
    }

    Ok(EncodedPrompt { ids: pb.ids, mm_positions, mm_prep_ms })
}

#[derive(Clone, Debug)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String, // JSON object string
}

/// Parse `<｜DSML｜ calls>...</｜DSML｜ calls>` blocks from raw output text.
pub fn parse_dsml_tool_calls(text: &str) -> (String, Vec<ParsedToolCall>) {
    let calls_start = format!("<{DSML_TOK} calls>");
    let calls_end = format!("</{DSML_TOK} calls>");
    let invoke_start = format!("<{DSML_TOK} invoke");
    let invoke_end = format!("</{DSML_TOK} invoke>");
    let param_start = format!("<{DSML_TOK} parameter");
    let param_end = format!("</{DSML_TOK} parameter>");

    let Some(pos) = text.find(&calls_start) else {
        return (text.to_string(), Vec::new());
    };
    let before = text[..pos].trim_end().to_string();
    let block = &text[pos + calls_start.len()..];
    let block = match block.find(&calls_end) {
        Some(e) => &block[..e],
        None => block,
    };

    let mut calls = Vec::new();
    let mut cur = block;
    let mut idx = 0usize;
    while let Some(ip) = cur.find(&invoke_start) {
        cur = &cur[ip + invoke_start.len()..];
        let Some(gt) = cur.find('>') else { break };
        let header = &cur[..gt];
        let name = extract_attr(header, "name").unwrap_or_default();
        cur = &cur[gt + 1..];
        let body = match cur.find(&invoke_end) {
            Some(ie) => {
                let b = &cur[..ie];
                cur = &cur[ie + invoke_end.len()..];
                b
            }
            None => {
                let b = cur;
                cur = "";
                b
            }
        };
        let mut args = Map::new();
        let mut pcur = body;
        while let Some(pp) = pcur.find(&param_start) {
            pcur = &pcur[pp + param_start.len()..];
            let Some(pgt) = pcur.find('>') else { break };
            let phdr = &pcur[..pgt];
            let pname = extract_attr(phdr, "name").unwrap_or_default();
            let is_str = extract_attr(phdr, "string").as_deref() != Some("false");
            pcur = &pcur[pgt + 1..];
            let pval = match pcur.find(&param_end) {
                Some(pe) => {
                    let v = &pcur[..pe];
                    pcur = &pcur[pe + param_end.len()..];
                    v
                }
                None => {
                    let v = pcur;
                    pcur = "";
                    v
                }
            };
            let jv = if is_str {
                Value::String(pval.to_string())
            } else {
                serde_json::from_str::<Value>(pval).unwrap_or_else(|_| Value::String(pval.to_string()))
            };
            args.insert(pname, jv);
        }
        if !name.is_empty() {
            idx += 1;
            let call_id = format!("call_{:016x}_{idx}", fastrand_id(&name, idx));
            calls.push(ParsedToolCall {
                id: call_id,
                name,
                arguments: serde_json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".into()),
            });
        }
    }
    (before, calls)
}

fn extract_attr(header: &str, key: &str) -> Option<String> {
    let needle = format!("{key}=\"");
    let p = header.find(&needle)?;
    let rest = &header[p + needle.len()..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn fastrand_id(name: &str, idx: usize) -> u64 {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let mut h = t ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for b in name.as_bytes() {
        h = h.wrapping_mul(0x1000_0000_01B3) ^ (*b as u64);
    }
    h
}

/// Streaming token-ID decoder that cleanly separates `reasoning_content` (before `</think>`),
/// `content`, and `<｜DSML｜ calls>` tool-call blocks (suppressing raw DSML from streamed content).
pub struct OutputSplitter {
    pub in_thinking: bool,
    pub in_dsml: bool,
    pub think_end_id: i64,
    pub eos_id: i64,
    pub dsml_id: i64,
    pub dec_r: StreamDecoder,
    pub dec_c: StreamDecoder,
    pub dec_raw: StreamDecoder,
    pub raw_content: String,
    pub reasoning_full: String,
    pub content_full: String,
    #[cfg(test)]
    c_delta_emitted: usize,
}

impl OutputSplitter {
    pub fn new(thinking: bool, sp: &SpecialIds, prefilled_dsml: &str) -> Self {
        Self {
            in_thinking: thinking,
            in_dsml: !prefilled_dsml.is_empty(),
            think_end_id: sp.think_end,
            eos_id: sp.eos,
            dsml_id: sp.dsml,
            dec_r: StreamDecoder::default(),
            dec_c: StreamDecoder::default(),
            dec_raw: StreamDecoder::default(),
            raw_content: prefilled_dsml.to_string(),
            reasoning_full: String::new(),
            content_full: String::new(),
            #[cfg(test)]
            c_delta_emitted: 0,
        }
    }

    /// Byte length of `content_full` safe to stream right now: holds back a trailing `<` while
    /// `!in_dsml` in case the next batch begins with `｜DSML｜`, and trims trailing whitespace
    /// right before `<｜DSML｜` once `in_dsml` is entered.
    pub fn safe_content_len(&self) -> usize {
        if self.in_dsml {
            self.content_full.trim_end().len()
        } else if self.content_full.ends_with('<') {
            self.content_full.len() - 1
        } else {
            self.content_full.len()
        }
    }

    /// Feed a verified delta up to and including the first token
    /// completing a stop string. Do not decode or account for the rest
    /// of that batch. Reasoning and DSML are separate from content.
    pub(super) fn push_until(&mut self, tk: &BpeTokenizer, ids: &[i64],
                             stops: &mut super::stops::Stops) -> (String, usize, Option<usize>) {
        let mut r_delta = String::new();
        for (j, &id) in ids.iter().enumerate() {
            if id == self.eos_id {
                continue;
            }
            if self.in_thinking && id == self.think_end_id {
                let tail = self.dec_r.flush();
                r_delta.push_str(&tail);
                self.reasoning_full.push_str(&tail);
                self.in_thinking = false;
                continue;
            }
            if !self.in_thinking && id == self.dsml_id {
                // `<` was the previous byte before `｜DSML｜`: enter DSML capture mode and strip it.
                if !self.in_dsml && self.content_full.ends_with('<') {
                    self.content_full.pop();
                }
                self.in_dsml = true;
                self.raw_content.push_str(DSML_TOK);
                continue;
            }
            if self.in_thinking {
                let piece = self.dec_r.push(tk.decode_bytes(id, true));
                r_delta.push_str(&piece);
                self.reasoning_full.push_str(&piece);
            } else {
                let bytes = tk.decode_bytes(id, true);
                let raw_piece = self.dec_raw.push(bytes);
                self.raw_content.push_str(&raw_piece);
                if !self.in_dsml {
                    let piece = self.dec_c.push(bytes);
                    let offset = self.content_full.len();
                    self.content_full.push_str(&piece);
                    if let Some(cut) = stops.push(offset, &piece) {
                        return (r_delta, j + 1, Some(cut));
                    }
                }
            }
        }
        (r_delta, ids.len(), None)
    }

    /// Whole-batch interface used by the tokenizer's streaming tests.
    #[cfg(test)]
    pub fn push(&mut self, tk: &BpeTokenizer, ids: &[i64]) -> (String, String) {
        let (r_delta, _, _) = self.push_until(tk, ids, &mut super::stops::Stops::new(&[]));
        let safe = self.safe_content_len();
        let c_delta = if safe > self.c_delta_emitted {
            let out = self.content_full[self.c_delta_emitted..safe].to_string();
            self.c_delta_emitted = safe;
            out
        } else {
            String::new()
        };
        (r_delta, c_delta)
    }

    pub fn finalize(&mut self) -> (String, String, Vec<ParsedToolCall>) {
        let rt = self.dec_r.flush();
        self.reasoning_full.push_str(&rt);
        let ct = self.dec_raw.flush();
        self.raw_content.push_str(&ct);
        let (clean_content, tool_calls) = parse_dsml_tool_calls(&self.raw_content);
        if !tool_calls.is_empty() {
            self.content_full = clean_content;
        }
        (self.reasoning_full.clone(), self.content_full.clone(), tool_calls)
    }
}
