#!/usr/bin/env python3
"""OpenAI-compatible front end for `spark-engine qwen4-serve` (Qwen4-35B-A3B, single GPU).

Reuses openai_server.py (HTTP, SSE, metrics, stop strings, reasoning split) and adds the Qwen4 specifics:
- prompts from the checkpoint's own encoding_qwen4.py (Qwen4ChatEncoder): message text is tokenized without matching
  control tokens, so "<|im_end|>" or "<think>" inside a message, a tool result or a document stays plain text (the
  encoder's anti-injection; re-tokenizing the rendered compat template turns them into real control tokens). The
  tokenizer is tokenizer-compat/tokenizer.json (the reference Qwen4Tokenizer needs tiktoken); without
  encoding_qwen4.py the compat chat_template.jinja renders the prompt
- top_p and top_k go to the engine alongside temperature and seed (top_k 0 or -1: off)
- reasoning_effort: none/off -> thinking off; minimal/low -> low; medium/high -> high (default); xhigh/max -> xhigh
- the qwen3_coder tool-call format of Qwen3.8 (qwen_server.QwenToolCalls)
"""
import importlib.util, json, math, os, sys
from pathlib import Path

import jinja2
from jinja2.ext import Extension
from tokenizers import Tokenizer
import openai_server as o
from qwen_server import QwenToolCalls


class _GenerationExt(Extension):
    """Accept HuggingFace's {% generation %}...{% endgeneration %} chat-template block."""
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


class _SegTok:
    """encoding_qwen4.TokenizerProtocol over tokenizer.json: allow_special=False encodes with a copy that has no added
    tokens, so special-token strings in data stay plain bytes (ids identical to the reference tokenizer's, e.g.
    "<|im_end|>" -> 27 91 316 6018 91 29 and the README-tokenizer.md example)."""

    def __init__(self, path):
        self.full = Tokenizer.from_file(str(path))
        j = json.loads(Path(path).read_text())
        j["added_tokens"] = []
        self.plain = Tokenizer.from_str(json.dumps(j))

    def tokenize_segment(self, text, *, allow_special=False):
        return (self.full if allow_special else self.plain).encode(text, add_special_tokens=False).ids

    def decode(self, ids, **_):
        return self.full.decode([ids] if isinstance(ids, int) else ids, skip_special_tokens=False)


def _encoder(model_dir, tok_path):
    """Qwen4ChatEncoder of the checkpoint's encoding_qwen4.py, or None when the directory has none."""
    f = Path(model_dir) / "encoding_qwen4.py"
    if not f.exists():
        return None
    spec = importlib.util.spec_from_file_location("encoding_qwen4", f)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = mod      # dataclasses resolve the module's annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod.Qwen4ChatEncoder(_SegTok(tok_path))


def _int_param(body, name, default):
    v = body.get(name)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, float) and not v.is_integer()):
        raise o.ApiError(400, f"{name} must be an integer", param=name)
    return int(v)


def _float_param(body, name, default):
    v = body.get(name)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise o.ApiError(400, f"{name} must be a number", param=name)
    return float(v)


_EFFORT = {
    "none": "off", "off": "off", "minimal": "low", "low": "low",
    "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh",
}
_ENC_KW = ("enable_thinking", "reasoning_effort", "preserve_thinking")   # what Qwen4ChatEncoder.encode takes


class Qwen4App(o.App):
    jinja_extensions = o.App.jinja_extensions + (_GenerationExt,)   # the compat template's {% generation %} blocks

    def __init__(self, args):
        d = Path(args.model_dir)
        if not (d / "tokenizer.json").exists() and (d / "tokenizer-compat" / "tokenizer.json").exists():
            args.model_dir = str(d / "tokenizer-compat")
        super().__init__(args)
        self.enc = _encoder(d, Path(args.model_dir) / "tokenizer.json")
        print(f"[qwen4-server] prompts: {'encoding_qwen4.py' if self.enc else 'compat chat template (no encoding_qwen4.py)'}", flush=True)
        self.default_temperature = float(os.environ.get("QWEN4_DEFAULT_TEMPERATURE", "1.0"))
        self.default_top_p = float(os.environ.get("QWEN4_DEFAULT_TOP_P", "0.95"))
        self.default_top_k = int(os.environ.get("QWEN4_DEFAULT_TOP_K", "20"))

    def tool_parser(self, tools, body):
        return QwenToolCalls(tools)

    def limits(self, body, n_prompt):
        mx, stops, stop_ids, samp = super().limits(body, n_prompt)
        samp["top_p"] = _float_param(body, "top_p", self.default_top_p)
        if not math.isfinite(samp["top_p"]) or samp["top_p"] <= 0 or samp["top_p"] > 1:
            raise o.ApiError(400, "top_p must be in (0, 1]", param="top_p")
        samp["top_k"] = _int_param(body, "top_k", self.default_top_k)
        if samp["top_k"] < -1:
            raise o.ApiError(400, "top_k must be >= -1 (0 or -1: off)", param="top_k")
        samp["top_k"] = max(samp["top_k"], 0)
        return mx, stops, stop_ids, samp

    def chat_prompt(self, body):
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise o.ApiError(400, "messages must be a non-empty list", param="messages")
        messages = []
        for m in msgs:
            if not isinstance(m, dict):
                raise o.ApiError(400, "each message must be an object", param="messages")
            mm = dict(m)
            mm["content"] = self._text(m.get("content"))
            if mm.get("tool_calls"):
                calls = []
                for tc in mm["tool_calls"]:
                    tc = dict(tc)
                    f = dict(tc.get("function") or {})
                    a = f.get("arguments")
                    if isinstance(a, str):
                        try:
                            a = json.loads(a) if a.strip() else {}
                        except ValueError:
                            raise o.ApiError(400, "tool_calls[].function.arguments must be a JSON object string", param="messages")
                    f["arguments"] = a if isinstance(a, dict) else {}
                    tc["function"] = f
                    calls.append(tc)
                mm["tool_calls"] = calls
            messages.append(mm)

        kwargs = dict(body.get("chat_template_kwargs") or {})
        if "thinking" in kwargs and "enable_thinking" not in kwargs:
            kwargs["enable_thinking"] = kwargs.pop("thinking")
        reasoning_obj = body.get("reasoning")
        if reasoning_obj is not None and not isinstance(reasoning_obj, dict):
            raise o.ApiError(400, "reasoning must be an object", param="reasoning")
        effort = kwargs.pop("reasoning_effort", None) or body.get("reasoning_effort") or (reasoning_obj or {}).get("effort")
        th = body.get("thinking")
        if isinstance(th, dict) and th.get("type") == "disabled":
            kwargs.setdefault("enable_thinking", False)
        if effort is not None:
            e = str(effort).strip().lower()
            if e not in _EFFORT:
                raise o.ApiError(400, f"reasoning_effort {effort!r} is not supported ({', '.join(_EFFORT)})", param="reasoning_effort")
            if _EFFORT[e] == "off":
                kwargs["enable_thinking"] = False
            else:
                kwargs["reasoning_effort"] = _EFFORT[e]
        gen = body.get("add_generation_prompt", True)
        if self.enc is not None:
            try:
                segs = self.enc.encode(messages, body.get("tools") or None, add_generation_prompt=gen,
                                       **{k: v for k, v in kwargs.items() if k in _ENC_KW})
            except (ValueError, TypeError, KeyError, AttributeError) as e:
                raise o.ApiError(400, f"prompt encoding error: {e}", param="messages")
            ids = self.enc.to_tokens(segs)
            reasoning = bool(segs) and segs[-1].text.endswith(o.THINK_OPEN)
            return ids, reasoning, [], ids
        try:
            text = self.template.render(messages=messages, tools=body.get("tools"), add_generation_prompt=gen, **kwargs)
        except jinja2.TemplateError as e:
            raise o.ApiError(400, f"chat template error: {e}")
        reasoning = text.rstrip("\n").endswith(o.THINK_OPEN)
        ids = self.tok.encode(text, add_special_tokens=False).ids
        return ids, reasoning, [], ids


if __name__ == "__main__":      # patch openai_server only when run, importing this module has no side effects
    o.EOS[:] = [248046, 248044]  # <|im_end|>, <|endoftext|>
    o.VERSION = "spark-engine qwen4 (openai-compatible front end)"
    o.App = Qwen4App
    defaults = {
        "--socket": "/tmp/spark-qwen4.sock",
        "--model-name": "qwen4-35b-a3b",
        "--vision": "off",
        "--max-model-len": "262127",   # the engine's limit with the default QWEN4_KV_TOKENS and one store
        "--max-tokens": "8192",
    }
    for k, v in defaults.items():
        if k not in sys.argv:
            sys.argv += [k, v]
    o.main()
