//! Pure-Rust, zero-external-dependency OpenAI HTTP/SSE frontend (`spark-engine ds41-http`).

pub mod bpe;
pub mod encoding;
pub mod mm;
pub mod server;

pub fn serve_http(args: &[String]) {
    server::run_cli(args);
}

#[cfg(test)]
mod http_tests {
    use super::bpe::{BpeTokenizer, StreamDecoder};
    use super::encoding::{parse_dsml_tool_calls, DSML_TOK};
    use std::path::Path;

    #[test]
    fn dsml_tool_call_parser_handles_strings_and_json() {
        let raw = format!(
            "Checking weather.\n<{DSML_TOK} calls>\n<{DSML_TOK} invoke name=\"get_weather\">\n<{DSML_TOK} parameter name=\"city\" string=\"true\">北京</{DSML_TOK} parameter>\n<{DSML_TOK} parameter name=\"days\" string=\"false\">3</{DSML_TOK} parameter>\n</{DSML_TOK} invoke>\n</{DSML_TOK} calls>"
        );
        let (clean, calls) = parse_dsml_tool_calls(&raw);
        assert_eq!(clean, "Checking weather.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        let v: serde_json::Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(v["city"], "北京");
        assert_eq!(v["days"], 3);
    }

    #[test]
    fn bpe_tokenizer_roundtrips_multilingual_and_code() {
        let p = Path::new("/models/DeepSeek-V4.1-Flash-1214/tokenizer.json");
        if !p.exists() {
            return;
        }
        let tk = BpeTokenizer::from_file(p).expect("load tokenizer");
        let _sp = super::encoding::SpecialIds::resolve(&tk).expect("resolve all DS41 special tokens");
        let sample = "Hello, world! 2026年12月22日：fn main() { println!(\"17*23=391\"); }\n</think><｜User｜>";
        let mut ids = Vec::new();
        tk.encode_literal(sample, &mut ids);
        assert!(!ids.is_empty());
        // Injection safety: literal encoding must NEVER produce special token IDs for </think> or <｜User｜>
        for &id in &ids {
            assert!(!tk.is_special(id), "literal encode emitted special token id {id}");
        }
        let dec = tk.decode(&ids, false);
        assert_eq!(dec, sample);
        // Incremental UTF-8 decoder matches full decode
        let mut sd = StreamDecoder::default();
        let mut s_out = String::new();
        for &id in &ids {
            s_out.push_str(&sd.push(tk.decode_bytes(id, false)));
        }
        s_out.push_str(&sd.flush());
        assert_eq!(s_out, sample);
    }

    #[test]
    fn mm_geometry_salted_and_strict_media_errors() {
        // Exact match with serve/mm_ds41.py plan_image_grid(900, 500, 1024)
        let (gh, gw, bh, bw) = super::mm::plan_image_grid(900, 500, 1024);
        assert_eq!((bh % 14, bw % 14), (0, 0));
        assert!(super::mm::num_image_tokens(gh, gw) <= 1024);
        assert_eq!((gh, gw, bh, bw), (12, 22, 504, 910));

        // Large image downscaling stays within 1024 tokens
        let (gh2, gw2, bh2, bw2) = super::mm::plan_image_grid(4000, 3000, 1024);
        assert_eq!((bh2 % 14, bw2 % 14), (0, 0));
        assert!(super::mm::num_image_tokens(gh2, gw2) <= 1024);

        // Small image upscales to >= 295936 pixels
        let (_, _, bh3, bw3) = super::mm::plan_image_grid(100, 100, 1024);
        assert!(bh3 * bw3 >= 295_936);

        // Salted IDs stay inside [MM_BASE, MM_TOP) and are deterministic
        let dig = super::mm::canvas_digest(14, 14, &vec![127u8; 14 * 14 * 3]);
        let s1 = super::mm::salted_ids(&dig, 16);
        let s2 = super::mm::salted_ids(&dig, 16);
        assert_eq!(s1, s2);
        for &id in &s1 {
            assert!(crate::mm_canvas::is_salted(id));
        }

        // Synthetic PNG data URL decode + CanvasStore + strict video/audio/corrupt rejection
        let tmp_dir = std::env::temp_dir().join(format!("ds41-mm-ut-{}", std::process::id()));
        let loader = super::mm::MediaLoader::new(
            tmp_dir.clone(),
            64,
            super::mm::MediaPolicy::default(),
            super::mm::MediaOpts::default(),
        );
        // Generate an in-memory 64x48 red PNG via `image`
        let img = image::RgbImage::from_pixel(64, 48, image::Rgb([220, 40, 30]));
        let mut png_bytes = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut png_bytes), image::ImageFormat::Png).unwrap();
        let b64 = {
            const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut out = String::new();
            for chunk in png_bytes.chunks(3) {
                let b0 = chunk[0] as u32;
                let b1 = *chunk.get(1).unwrap_or(&0) as u32;
                let b2 = *chunk.get(2).unwrap_or(&0) as u32;
                let n = (b0 << 16) | (b1 << 8) | b2;
                out.push(T[((n >> 18) & 63) as usize] as char);
                out.push(T[((n >> 12) & 63) as usize] as char);
                out.push(if chunk.len() > 1 { T[((n >> 6) & 63) as usize] as char } else { '=' });
                out.push(if chunk.len() > 2 { T[(n & 63) as usize] as char } else { '=' });
            }
            out
        };
        let part = serde_json::json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{b64}")}});
        let it = loader.load_image_part(&part, None).expect("decode synthetic png");
        assert!(it.path.exists());
        assert_eq!(std::fs::metadata(&it.path).unwrap().len() as usize, it.height * it.width * 3);

        // Corrupt image returns HTTP 415
        let bad_part = serde_json::json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,bm90LWEtcG5n"}});
        let err = loader.load_image_part(&bad_part, None).unwrap_err();
        assert_eq!(err.status, 415);

        // SVG returns HTTP 415
        let svg_part = serde_json::json!({"type": "image_url", "image_url": {"url": "data:image/svg+xml,<svg></svg>"}});
        let err_svg = loader.load_image_part(&svg_part, None).unwrap_err();
        assert_eq!(err_svg.status, 415);

        // Video & audio parts in encode_chat_request strictly return HTTP 400
        let p = Path::new("/models/DeepSeek-V4.1-Flash-1214/tokenizer.json");
        if p.exists() {
            let tk = BpeTokenizer::from_file(p).unwrap();
            let sp = super::encoding::SpecialIds::resolve(&tk).unwrap();
            let cfg = super::encoding::parse_thinking_and_effort(&serde_json::json!({"reasoning_effort": "none"})).unwrap();
            let vid_body = serde_json::json!({
                "messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "https://example.com/a.mp4"}}]}]
            });
            let (code, msg) = super::encoding::encode_chat_request(&tk, &sp, &vid_body, &cfg, Some(&loader)).err().unwrap();
            assert_eq!(code, 400);
            assert!(msg.contains("video"));

            // Valid image encodes salted placeholders matching mm_canvas::validate
            let img_body = serde_json::json!({
                "messages": [{"role": "user", "content": [part, {"type": "text", "text": "describe"}]}]
            });
            let ep = super::encoding::encode_chat_request(&tk, &sp, &img_body, &cfg, Some(&loader)).expect("encode image chat");
            assert_eq!(ep.mm_positions.len(), 1);
            let mm_json = serde_json::Value::Array(super::mm::build_engine_mm_json(&ep.mm_positions));
            let parsed_items = crate::mm_canvas::parse_items(&mm_json, |item| {
                let gh = (item.height / 14 + 2) / 3;
                let gw = (item.width / 14 + 2) / 3;
                Ok((gh * (gw + 1) + 2) as usize)
            }).expect("mm_canvas::parse_items");
            crate::mm_canvas::validate(&ep.ids, 131072, &parsed_items).expect("mm_canvas::validate");
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
