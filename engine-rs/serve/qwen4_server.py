#!/usr/bin/env python3
"""OpenAI-compatible front end for `spark-engine qwen-serve` with Qwen4 (Qwen4-35B-A3B, official FP8 weights).

Uses openai_server.py for HTTP, SSE, metrics and stop strings. Qwen4-specific behavior includes
  - prompts: the official chat encoder `encoding_qwen4.py` and the tiktoken vocabulary, both loaded at run time from the
    model directory (not bundled). Every request goes through Qwen4ChatEncoder.encode -> segments -> ids: only
    protocol delimiters may become control tokens, request text never does (anti-injection), and the ids are the ones
    the model was trained on. The Jinja template in tokenizer-compat/ is NOT used: its re-tokenized string differs
    from the encoder's ids, and the prefix cache needs one encoding throughout.
  - thinking: effort xhigh / high (default) / low / off, mapped from reasoning_effort, enable_thinking,
    chat_template_kwargs and Anthropic-style `thinking` (see _effort); unknown values fall back to high and are logged.
  - output: </think>, <tool_call>, </tool_call> are recognised by token id only (the same strings spelled with
    ordinary tokens stay text, as in the official parse_assistant_response_ids); other special tokens are not shown.
    Tool calls: qwen3_coder XML, arguments typed by the tool schema like the official qwen4_detector.py.
  - sampling: requests that omit a parameter get the official recommendation of their mode (thinking: T 1.0, top_p
    0.95, top_k 20; non-thinking: T 0.7, top_p 0.8, top_k 20, presence_penalty 1.5); top_p / top_k / min_p /
    penalties are sent to the engine as their own fields. A current engine applies all of them and lists them in its stats
    "sampling"; an older engine ignores them and the response's glm53_timing.qwen4.not_applied says which were set.
Images / videos (--vision on, the engine needs QWEN_VISION=1): OpenAI image_url / video_url and the other part shapes of
openai_server._content (input_image, image / video with url / path / frame lists, Anthropic base64 source), data URLs,
http(s) and allow-listed local files under mm.py's fetch policy. The official encoder renders each media part as
<|vision_start|><|image_pad|><|vision_end|> (video: <|video_pad|>), in the order of its own message view
(normalize_messages); the single pad becomes the salted run the engine fills from the canvas, a video's per 2-frame group
"<t seconds><|vision_start|>run<|vision_end|>" (mm_qwen4.expand, geometry mm_qwen4 = the official processors).

Usage (start-qwen4.sh):
  python3 qwen4_server.py --socket /tmp/qwen4-serve.sock --model-dir <Qwen4 dir> --port 8888 [--engine-log F --engine-pid P]
"""
import argparse, ast, collections, hashlib, importlib.util, json, math, os, re, sys, threading, time, uuid

import openai_server as o
o.EOS[:] = [248046, 248044]  # <|im_end|>, <|endoftext|>
if o.media_mod is not None:
    import mm_qwen4  # noqa: F401

o.VERSION = "spark-engine qwen4 (openai-compatible front end)"

# the README-tokenizer.md example (official encoder, effort high): checked at start-up
README_MSG = [{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}]
README_IDS = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 7734, 264,
              12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198,
              248068]
CONTROL_IDS = {"<|im_start|>": 248045, "<|im_end|>": 248046, "<|endoftext|>": 248044, "<think>": 248068,
               "</think>": 248069, "<tool_call>": 248058, "</tool_call>": 248059}


def _sha(path, n=12):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:n]


def _class_constants(path, cls, names):
    """Literal class attributes of `cls` in a Python source file, read without importing it (tokenization_qwen4.py
    imports transformers, which the front end does not need)."""
    tree = ast.parse(open(path, encoding="utf-8").read(), path)
    out = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for st in node.body:
                if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) \
                        and st.targets[0].id in names:
                    out[st.targets[0].id] = ast.literal_eval(st.value)
    missing = set(names) - set(out)
    if missing:
        raise SystemExit(f"[qwen4] {path}: {cls}.{'/'.join(sorted(missing))} not found")
    return out


class _Ids:
    __slots__ = ("ids",)

    def __init__(self, ids):
        self.ids = ids


class Qwen4Tok:
    """The official Qwen4 tokenizer's tiktoken core (tokenization_qwen4.Qwen4Tokenizer without its transformers shell):
    tiktoken.model ranks, its pat_str, 276 special slots from 248044 named by tokenizer_config.json. Offers what the
    official encoder needs (tokenize_segment, decode) and what the shared front end calls (encode(...).ids, decode,
    token_to_id)."""

    def __init__(self, model_dir):
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe
        src = os.path.join(model_dir, "tokenization_qwen4.py")
        c = _class_constants(src, "Qwen4Tokenizer", ("pat_str", "num_reserved_special_tokens"))
        cfg = json.load(open(os.path.join(model_dir, "tokenizer_config.json")))
        if cfg.get("pretokenize_regex") not in (None, c["pat_str"]):
            raise SystemExit("[qwen4] pat_str of tokenization_qwen4.py differs from tokenizer_config.json pretokenize_regex")
        vocab = os.path.join(model_dir, "tiktoken.model")
        ranks = load_tiktoken_bpe(vocab)
        known = {int(i): (t["content"] if isinstance(t, dict) else str(t)) for i, t in (cfg.get("added_tokens_decoder") or {}).items()}
        self.n_base = len(ranks)
        n_special = c["num_reserved_special_tokens"]
        self.special = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(self.n_base, self.n_base + n_special)}
        self.enc = tiktoken.Encoding(name="tiktoken.model", pat_str=c["pat_str"], mergeable_ranks=ranks, special_tokens=self.special)
        if self.enc.n_vocab != 248320:
            raise SystemExit(f"[qwen4] unexpected vocabulary size {self.enc.n_vocab} (248320)")
        self.source = (f"tiktoken {tiktoken.__version__}, {vocab} (sha256 {_sha(vocab)}), pat_str from {src}, "
                       f"{n_special} special ids {self.n_base}..{self.n_base + n_special - 1}")

    # the official encoder's TokenizerProtocol
    def tokenize_segment(self, text, *, allow_special=False):
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        return self.enc.encode(text, allowed_special="all") if allow_special else self.enc.encode(text, disallowed_special=())

    # HF tokenizers interface used by openai_server (raw /v1/completions text and /tokenize prompts: special-token strings
    # are recognised, as the HF tokenizer of the other models does)
    def encode(self, text, add_special_tokens=False):
        return _Ids(self.enc.encode(text, allowed_special="all"))

    def decode(self, ids, skip_special_tokens=False):
        ids = [ids] if isinstance(ids, int) else list(ids)
        if skip_special_tokens:
            ids = [t for t in ids if t < self.n_base]
        return self.enc.decode(ids)

    def token_to_id(self, s):
        if s in self.special:
            return self.special[s]
        ids = self.enc.encode(s, disallowed_special=())
        return ids[0] if len(ids) == 1 else None

    def get_vocab_size(self, with_added_tokens=True):
        return self.enc.n_vocab


def load_encoder_module(model_dir):
    path = os.path.join(model_dir, "encoding_qwen4.py")
    spec = importlib.util.spec_from_file_location("encoding_qwen4", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = mod
    spec.loader.exec_module(mod)
    return mod, path


# ----------------------------------------------------------------------------- thinking effort
# The encoder knows xhigh / high / low / off (default high) and raises on anything else (e.g. "medium").
EFFORTS = ("xhigh", "high", "low", "off")
_EFFORT_MAP = {"off": "off", "none": "off", "disabled": "off", "disable": "off", "false": "off", "no": "off",
               "minimal": "low", "min": "low", "low": "low",
               "medium": "high", "med": "high", "default": "high", "auto": "high", "adaptive": "high", "enabled": "high",
               "true": "high", "high": "high",
               "xhigh": "xhigh", "x-high": "xhigh", "extra-high": "xhigh", "very-high": "xhigh", "max": "xhigh",
               "maximum": "xhigh", "ultra": "xhigh"}


def map_effort(v):
    """-> (effort, recognised). Strings via _EFFORT_MAP; integers on DeepSeek's 0-100 scale (0 off, <=50 low, <=75 high,
    else xhigh); bools as enable_thinking; anything else (None excluded) -> (high, False)."""
    if isinstance(v, bool):
        return ("high" if v else "off"), True
    if isinstance(v, (int, float)) and math.isfinite(v):
        return ("off" if v <= 0 else "low" if v <= 50 else "high" if v <= 75 else "xhigh"), True
    if isinstance(v, str):
        s = v.strip().lower().replace("_", "-")
        if s in _EFFORT_MAP:
            return _EFFORT_MAP[s], True
        if re.fullmatch(r"-?\d+(\.\d+)?", s):
            return map_effort(float(s))
    return "high", False


def _switch(v):
    """A thinking on/off switch value -> True / False / None (unknown or absent)."""
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("true", "false", "on", "off", "enabled", "disabled", "1", "0"):
        return v.strip().lower() in ("true", "on", "enabled", "1")
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    return None


def resolve_effort(body, log=None):
    """The effective effort of a chat request -> (effort, notes). On / off comes from the switches (Anthropic-style
    top-level `thinking: {type}`, chat_template_kwargs enable_thinking / thinking, top-level enable_thinking); the level
    from reasoning_effort (chat_template_kwargs first, then top level, then `reasoning.effort`). A switch beats a
    conflicting level (the official encoder would raise): thinking on + effort off -> high, thinking off -> off.
    Nothing given -> high (the model's default). Unknown values -> high, noted."""
    notes = []
    kw = body.get("chat_template_kwargs") or {}
    if not isinstance(kw, dict):
        raise o.ApiError(400, "chat_template_kwargs must be an object", param="chat_template_kwargs")
    sw = None
    th = body.get("thinking")
    if isinstance(th, dict) and th.get("type") is not None:
        t = str(th["type"]).lower()
        sw = {"enabled": True, "adaptive": True, "disabled": False}.get(t)
        if sw is None:
            notes.append(f"unknown thinking.type {th['type']!r}")
    elif th is not None and not isinstance(th, dict):
        sw = _switch(th)
    for src, v in (("chat_template_kwargs.enable_thinking", kw.get("enable_thinking")),
                   ("chat_template_kwargs.thinking", kw.get("thinking")), ("enable_thinking", body.get("enable_thinking"))):
        if sw is None and v is not None:
            sw = _switch(v)
            if sw is None:
                notes.append(f"unknown {src} {v!r}")
    reasoning = body.get("reasoning")
    raw = kw.get("reasoning_effort")
    if raw is None:
        raw = body.get("reasoning_effort")
    if raw is None and isinstance(reasoning, dict):
        raw = reasoning.get("effort")
    level = None
    if raw is not None:
        level, ok = map_effort(raw)
        if not ok:
            notes.append(f"unknown reasoning_effort {raw!r} -> high")
    if sw is False:
        if level not in (None, "off"):
            notes.append(f"thinking disabled overrides reasoning_effort {raw!r}")
        eff = "off"
    elif sw is True:
        if level == "off":
            notes.append(f"thinking enabled overrides reasoning_effort {raw!r} -> high")
        eff = "high" if level in (None, "off") else level
    else:
        eff = level or "high"
    if notes and log is not None:
        log(f"[qwen4] effort {eff}: " + "; ".join(notes))
    return eff, notes


# ----------------------------------------------------------------------------- output parsing
# Control tokens in the output by id (DS41's scheme, ds41_server._ds_decode): stand-in characters from the
# supplementary private-use plane, so the same strings spelled with ordinary tokens stay literal text.
S_THINK, S_TOOL_O, S_TOOL_C = "\U000FFFE1", "\U000FFFE2", "\U000FFFE3"
_LITERAL = {S_THINK: "</think>", S_TOOL_O: "<tool_call>", S_TOOL_C: "</tool_call>"}


def _literal(text, drop_think=False):
    for s, t in _LITERAL.items():
        if s in text:
            text = text.replace(s, "" if (drop_think and s == S_THINK) else t)
    return text


class Qwen4TextStreamIncr(o.TextStreamIncr):
    """TextStream over control-token stand-ins: the reasoning ends at the </think> token only; reasoning and content
    (without a tool parser) are handed out with the tokens' text again; other special tokens decode to nothing."""

    def __init__(self, tok, reasoning, stops, stop_ids, ctrl, keep_tools):
        super().__init__(tok, reasoning, stops, stop_ids)
        self.ctrl, self.keep_tools = ctrl, keep_tools
        self.think_close = S_THINK

    def _decode(self, ids):
        return _ctrl_decode(self, ids)

    def _store(self, r, c):
        return _literal(r), (c if self.keep_tools else _literal(c, drop_think=True))


class Qwen4TextStreamFull(o.TextStreamFull):
    """Qwen4TextStreamIncr's reference: the full re-decode every feed (GLM53_TEXTSTREAM_FULL=1)."""

    def __init__(self, tok, reasoning, stops, stop_ids, ctrl, keep_tools):
        super().__init__(tok, reasoning, stops, stop_ids)
        self.ctrl, self.keep_tools = ctrl, keep_tools
        self.think_close = S_THINK

    def _decode(self, ids):
        return _ctrl_decode(self, ids)

    def feed(self, ids, final=False):       # as ds41_server.DsTextStreamFull
        r0, c0 = len(self.reasoning), len(self.content)
        r, c, stop = super().feed(ids, final)
        r = _literal(r)
        self.reasoning = self.reasoning[:r0] + r
        if not self.keep_tools:              # with a tool parser the content keeps the stand-ins until Qwen4ToolCalls
            c = _literal(c, drop_think=True)
            self.content = self.content[:c0] + c
        return r, c, stop


def _ctrl_decode(self, ids):
    parts, seg = [], []
    for t in ids:
        s = self.ctrl.get(t)
        if s is None:
            seg.append(t)
            continue
        if seg:
            parts.append(self.tok.decode(seg))
            seg = []
        parts.append(s)
    if seg:
        parts.append(self.tok.decode(seg))
    return "".join(parts)


_FN4 = re.compile(r"^\s*<function=([^>\n]*)>", re.S)
_PARAM4 = re.compile(r"<parameter=([^>\n]+)>\r?\n?(.*?)\r?\n?</parameter>", re.S)


def _schema_type(schema):
    """JSON-Schema type of a tool parameter, as qwen4_detector._schema_type infers it."""
    if not isinstance(schema, dict):
        return None
    d = schema.get("type")
    if isinstance(d, str):
        return d.lower()
    if isinstance(d, list):
        return next((str(x).lower() for x in d if x != "null"), "null")
    for k in ("anyOf", "oneOf"):
        ch = schema.get(k)
        if isinstance(ch, list):
            types = [_schema_type(c) for c in ch]
            return next((t for t in types if t and t != "null"), None)
    if "properties" in schema:
        return "object"
    if "items" in schema:
        return "array"
    if isinstance(schema.get("enum"), list):
        vals = [v for v in schema["enum"] if v is not None]
        if not vals:
            return "null"
        if all(isinstance(v, str) for v in vals):
            return "string"
        if all(isinstance(v, bool) for v in vals):
            return "boolean"
        if all(isinstance(v, int) and not isinstance(v, bool) for v in vals):
            return "integer"
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            return "number"
    return None


def _decode_value(raw, schema):
    """A parameter's text -> value by its schema type (qwen4_detector._decode_value): string stays text, other types
    JSON-decode when the result has that type, else the raw text; no schema: JSON if it parses."""
    kind = _schema_type(schema)
    if kind == "string":
        return raw
    try:
        v = json.loads(raw)
    except (TypeError, ValueError):
        return raw
    if kind == "integer":
        if isinstance(v, int) and not isinstance(v, bool):
            return v
        return int(v) if isinstance(v, float) and v.is_integer() else raw
    if kind == "number":
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) else raw
    if kind == "boolean":
        return v if isinstance(v, bool) else raw
    if kind == "object":
        return v if isinstance(v, dict) else raw
    if kind == "array":
        return v if isinstance(v, list) else raw
    if kind == "null":
        return None if v is None else raw
    return v


class Qwen4ToolCalls(o.ToolCalls):
    """qwen3_coder XML calls between the <tool_call> / </tool_call> tokens (stand-ins S_TOOL_O / S_TOOL_C):
    <tool_call>\\n<function=NAME>\\n<parameter=KEY>\\nVALUE\\n</parameter>\\n</function>\\n</tool_call>"""

    def __init__(self, tools):
        super().__init__(tools)
        self.props = {}
        for t in tools or []:
            f = t.get("function", t) if isinstance(t, dict) else {}
            if isinstance(f, dict):
                p = (f.get("parameters") or {}).get("properties") if isinstance(f.get("parameters"), dict) else None
                self.props[f.get("name")] = p if isinstance(p, dict) else {}

    def _parse(self, body):
        body = _literal(body).replace("\r\n", "\n")
        m = _FN4.search(body)
        name = m.group(1).strip() if m else body.strip()
        props = self.props.get(name, {})
        args = {p.group(1).strip(): _decode_value(p.group(2), props.get(p.group(1).strip())) for p in _PARAM4.finditer(body)}
        call = {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
        self.calls.append(call)
        return call

    def feed(self, text, final=False):
        self.buf += text
        out, new = "", []
        while True:
            if not self.in_call:
                i = self.buf.find(S_TOOL_O)
                if i >= 0:
                    out += self.buf[:i]
                    self.buf, self.in_call = self.buf[i + 1:], True
                    continue
                out += self.buf
                self.buf = ""
                break
            j = self.buf.find(S_TOOL_C)
            if j >= 0:
                new.append(self._parse(self.buf[:j]))
                self.buf, self.in_call = self.buf[j + 1:], False
                continue
            if final and self.buf.strip():         # output ended inside a call (length / stop): keep what parsed
                new.append(self._parse(self.buf))
                self.buf, self.in_call = "", False
            break
        out = _literal(out, drop_think=True)
        if (self.calls or self.in_call) and not out.strip():
            out = ""                                  # whitespace between / around calls
        return out, new


# ----------------------------------------------------------------------------- sampling
# Official recommendation (model README "API Usage"; generation_config.json holds the thinking set).
RECOMMENDED = {
    True: {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0},
    False: {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "frequency_penalty": 0.0, "repetition_penalty": 1.0},
}
NEUTRAL = {"top_p": 1.0, "top_k": 0, "min_p": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0}
SAMPLING_FIELDS = tuple(NEUTRAL)


def _num(body, k, lo, hi, lo_open=False, integer=False):
    v = body.get(k)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise o.ApiError(400, f"{k} must be a number", param=k)
    if integer:
        if float(v) != int(v):
            raise o.ApiError(400, f"{k} must be an integer", param=k)
        v = int(v)
    if v < lo or v > hi or (lo_open and v == lo):
        raise o.ApiError(400, f"{k} must be in {'(' if lo_open else '['}{lo}, {hi}]", param=k)
    return v


_tl = threading.local()


class Qwen4App(o.App):
    def load_tokenizer(self, model_dir):
        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
            if json.load(f).get("model_type") != "qwen4_moe":
                raise SystemExit("[qwen4] expected a qwen4_moe checkpoint")
        return Qwen4Tok(str(model_dir))

    def __init__(self, args):
        super().__init__(args)
        self.encmod, enc_path = load_encoder_module(args.model_dir)
        self.enc = self.encmod.Qwen4ChatEncoder(self.tok)
        self.official_sampling = os.environ.get("QWEN4_OFFICIAL_SAMPLING", "1") != "0"
        self.max_thinking = int(os.environ.get("QWEN4_DEFAULT_MAX_TOKENS_THINKING", "65536"))
        self.min_accept = float(os.environ.get("QWEN4_MIN_ACCEPT", "0.3"))
        self.spec_acc = {"rounds": 0, "accepted": 0, "warned": 0.0}
        self.ctrl = {CONTROL_IDS["</think>"]: S_THINK, CONTROL_IDS["<tool_call>"]: S_TOOL_O, CONTROL_IDS["</tool_call>"]: S_TOOL_C}
        for t in self.tok.special.values():          # other special tokens are not shown (EOS / stop ids are cut earlier)
            self.ctrl.setdefault(t, "")
        lines = [f"encoder: {enc_path} (sha256 {_sha(enc_path)}), Qwen4ChatEncoder; Jinja template not used",
                 f"tokenizer: {self.tok.source}"]
        # self-check: control ids, the README example id for id (it contains "<think>" as data: anti-injection)
        for s, i in CONTROL_IDS.items():
            got = self.tok.tokenize_segment(s, allow_special=True)
            if got != [i]:
                raise SystemExit(f"[qwen4] self-check: {s!r} -> {got}, expected [{i}]")
        ids = self.enc.render_tokens(README_MSG, [], add_generation_prompt=True, reasoning_effort="high")
        if ids != README_IDS:
            raise SystemExit(f"[qwen4] self-check: README-tokenizer example encodes to {ids}, expected {README_IDS}")
        lines.append(f"self-check: README-tokenizer example {len(ids)}/{len(README_IDS)} ids identical; control ids "
                     + ", ".join(f"{s}={i}" for s, i in CONTROL_IDS.items()))
        if self.official_sampling:
            lines.append("sampling defaults (fields the request omits): thinking " + json.dumps(RECOMMENDED[True]) +
                         "; non-thinking " + json.dumps(RECOMMENDED[False]))
        else:
            lines.append(f"sampling defaults: off (QWEN4_OFFICIAL_SAMPLING=0): temperature {self.default_temperature}, rest neutral")
        lines.append(f"max_tokens default: thinking {self.max_thinking}, non-thinking {self.default_max}")
        lines.append(f"vision: {'on' if self.media else 'off'}")
        for l in lines:
            print("[qwen4] " + l, flush=True)
        self.engine_caps = None
        self._probe_args = None
        if _EARGS is not None and not _EARGS.no_probe:
            if getattr(args, "ready_file", None):
                # started together with the engine (start-qwen4.sh QWEN_FRONT_EARLY): probe once it is ready (after_ready)
                self._probe_args = (_EARGS, args.model_dir)
            else:
                self.probe_engine(_EARGS, args.model_dir)

    def after_ready(self):
        """openai_server.main calls this once the --ready-file says the engine is up (before listening)."""
        if self._probe_args is not None:
            self.probe_engine(*self._probe_args)

    # --- engine capabilities / start-up configuration report
    def probe_engine(self, eargs, model_dir):
        """Print the engine's effective configuration (its log and environment) and check the key items; a mismatch
        exits (start-qwen4.sh then reports the failure) instead of serving a silently degraded setup."""
        st = self.engine.stats(timeout=10.0)
        caps = None
        cfg = None
        if st is None:
            print("[qwen4] engine: stats request unanswered", flush=True)
        else:
            caps = st.get("sampling")
            cap = st.get("capacity")
            if isinstance(cap, int) and cap > 0 and cap != self.max_len:
                print(f"[qwen4] max model length {self.max_len} -> {cap} (the engine's KV pool capacity)", flush=True)
                self.max_len = cap
            cfg = st.get("config")
            if cfg:
                print("[qwen4] engine config (stats): " + json.dumps(cfg, ensure_ascii=False), flush=True)
        self.engine_caps = set(caps) if isinstance(caps, list) else {"temperature", "seed"}
        ign = [k for k in SAMPLING_FIELDS if k not in self.engine_caps]
        print(f"[qwen4] engine sampling: applies {sorted(self.engine_caps)}"
              + (f"; NOT applied (sent, engine ignores): {ign}" if ign else ""), flush=True)
        errors = []
        if eargs.engine_log or cfg:
            errors += report_engine(eargs.engine_log, eargs.engine_pid, model_dir, self.media is not None, cfg)
        if errors:
            for e in errors:
                print("[qwen4] START-UP CHECK FAILED: " + e, flush=True)
            raise SystemExit(2)
        print("[qwen4] start-up checks passed", flush=True)

    def _content4(self, content, k, media):
        """Message content for the encoder: text as is, parts as {"type": "text"} (input_text too); media parts become
        {"type": "image" | "video", "_mm": i} (the encoder renders a pad for them; `_mm` survives its message normalization,
        which deep-copies, so the pads' media order can be read back) and are collected into `media`."""
        if isinstance(content, dict):
            content = [content]
        if content is None or isinstance(content, str) or not isinstance(content, list):
            return content
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append({"type": "text", "text": p})
                continue
            if not isinstance(p, dict):
                raise o.ApiError(400, f"messages[{k}]: content parts must be objects or strings", param="messages")
            t = p.get("type")
            if t in ("text", "input_text"):
                parts.append({"type": "text", "text": p.get("text", "")})
            elif o.media_mod is not None and o.media_mod.part_kind(p) in ("image", "video") or t in (
                    "image", "image_url", "video", "video_url", "input_image", "input_video"):
                if self.media is None:
                    if o.MM_STRICT:
                        raise o.ApiError(400, "image/video input is disabled on this server (--vision off; engine QWEN_VISION=0)", param="messages")
                    label = "Video" if (t and "video" in t) else "Image"
                    note = o._omitted_media_text(label, "vision is disabled on this server (--vision off)")
                    if parts and parts[-1].get("type") == "text" and parts[-1].get("text") and not parts[-1]["text"].endswith("\n"):
                        note = "\n" + note
                    parts.append({"type": "text", "text": note})
                    continue
                parts.append({"type": o.media_mod.part_kind(p), "_mm": len(media)})
                media.append(p)
            elif t in ("audio", "audio_url", "input_audio"):
                if o.MM_STRICT:
                    raise o.ApiError(400, "this model server has no audio encoder; audio input is not supported", param="messages")
                note = o._omitted_media_text("Audio", "this model server has no audio encoder")
                if parts and parts[-1].get("type") == "text" and parts[-1].get("text") and not parts[-1]["text"].endswith("\n"):
                    note = "\n" + note
                parts.append({"type": "text", "text": note})
            else:
                if o.MM_STRICT:
                    raise o.ApiError(400, f"content part type {t!r} is not supported", param="messages")
                note = o._omitted_media_text("Attachment", f"unsupported content type {t!r}")
                if parts and parts[-1].get("type") == "text" and parts[-1].get("text") and not parts[-1]["text"].endswith("\n"):
                    note = "\n" + note
                parts.append({"type": "text", "text": note})
        return parts

    def chat_prompt(self, body):
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise o.ApiError(400, "messages must be a non-empty list", param="messages")
        effort, notes = resolve_effort(body, log=lambda s: print(s, flush=True))
        kw = body.get("chat_template_kwargs") or {}
        preserve = kw.get("preserve_thinking", body.get("preserve_thinking", True))
        if preserve is not None and not isinstance(preserve, bool):
            raise o.ApiError(400, "preserve_thinking must be a boolean", param="chat_template_kwargs")
        messages, media = [], []
        for k, m in enumerate(msgs):
            if not isinstance(m, dict):
                raise o.ApiError(400, "each message must be an object", param="messages")
            role = m.get("role")
            if role not in ("system", "developer", "user", "assistant", "tool"):
                raise o.ApiError(400, f"messages[{k}]: unknown role {role!r}", param="messages")
            mm = {key: m[key] for key in ("role", "reasoning_content", "reasoning", "tool_calls", "tool_call_id", "name")
                  if m.get(key) is not None}
            mm["content"] = self._content4(m.get("content"), k, media)
            tcs = mm.get("tool_calls")
            if tcs is not None:
                if not isinstance(tcs, list):
                    raise o.ApiError(400, f"messages[{k}].tool_calls must be a list", param="messages")
                for tc in tcs:
                    f = tc.get("function", tc) if isinstance(tc, dict) else None
                    if not isinstance(f, dict) or not isinstance(f.get("name"), str):
                        raise o.ApiError(400, f"messages[{k}].tool_calls[] needs function.name", param="messages")
                    a = f.get("arguments")
                    if isinstance(a, str) and a.strip():
                        try:
                            json.loads(a)
                        except ValueError:
                            raise o.ApiError(400, "tool_calls[].function.arguments must be a JSON object string", param="messages")
            messages.append(mm)
        t0, good_items = time.time(), {}
        if media:
            loaded = self._load_media_safe(media, body)
            failed = {}
            for idx, (it, err) in enumerate(loaded):
                if it is not None:
                    good_items[idx] = it
                else:
                    failed[idx] = err
            if failed:
                for msg in messages:
                    c = msg.get("content")
                    if not isinstance(c, list):
                        continue
                    new_parts = []
                    for p in c:
                        if isinstance(p, dict) and "_mm" in p and p["_mm"] in failed:
                            label = "Video" if p.get("type") == "video" else "Image"
                            note = o._omitted_media_text(label, failed[p["_mm"]])
                            if new_parts and new_parts[-1].get("type") == "text" and new_parts[-1].get("text") and not new_parts[-1]["text"].endswith("\n"):
                                note = "\n" + note
                            new_parts.append({"type": "text", "text": note})
                            continue
                        new_parts.append(p)
                    msg["content"] = new_parts
        tools = body.get("tools") if body.get("tool_choice", "auto") != "none" else None
        if tools is not None and (not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools)):
            raise o.ApiError(400, "tools must be a list of objects", param="tools")
        agp = body.get("add_generation_prompt", True)
        try:
            segs = self.enc.encode(messages, tools or None, add_generation_prompt=bool(agp), reasoning_effort=effort,
                                   preserve_thinking=preserve)
            ids = self.enc.to_tokens(segs)
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            raise o.ApiError(400, f"prompt encoding error: {e}")
        reasoning = bool(agp) and bool(ids) and ids[-1] == CONTROL_IDS["<think>"]
        body["_qwen4"] = {"effort": effort, "thinking": effort != "off"}
        _tl.effort, _tl.notes = effort, notes
        if not good_items:
            return ids, reasoning, [], ids
        return self._media_prompt(ids, reasoning, messages, good_items, preserve, t0)

    def _media_prompt(self, ids, reasoning, messages, good_items, preserve, t0):
        """The encoder's ids with one pad per media part -> (engine ids with salted runs, reasoning, media specs, plain ids):
        media in the order of the encoder's own message view (as the official processor harvests them), already loaded /
        resized (mm.Media, mm_qwen4 geometry) and expanded (mm_qwen4.expand)."""
        order = [p["_mm"] for m in self.enc.normalize_messages(messages, preserve_thinking=preserve)
                 for p in (m.get("content") if isinstance(m.get("content"), list) else []) if isinstance(p, dict) and "_mm" in p]
        n_pads = sum(1 for t in ids if t in (o.media_mod.IMAGE_TOKEN, o.media_mod.VIDEO_TOKEN))
        if sorted(order) != sorted(good_items.keys()) or n_pads != len(good_items):
            raise o.ApiError(400, f"the encoder rendered {n_pads} media placeholders for {len(good_items)} media parts", param="messages")
        items = [good_items[i] for i in order]
        try:
            ids, specs, plain = o.media_mod.expand(ids, items, lambda t: self.tok.tokenize_segment(t, allow_special=True))
        except o.media_mod.MediaError as e:
            raise o.ApiError(e.code, e.message, param="messages")
        specs[0]["prep_ms"] = (time.time() - t0) * 1000     # fetch + decode + canvas (cached items: lookup only)
        return ids, reasoning, specs, plain

    def tool_parser(self, tools, body):
        return Qwen4ToolCalls(tools)

    def text_stream(self, reasoning, stops, stop_ids, tools_parsed=False):
        cls = Qwen4TextStreamFull if o.TEXTSTREAM_FULL else Qwen4TextStreamIncr
        return cls(self.tok, reasoning, stops, stop_ids, self.ctrl, tools_parsed)

    def limits(self, body, n_prompt):
        mode = body.get("_qwen4")              # chat requests; /v1/completions sample like thinking (generation_config.json)
        thinking = mode["thinking"] if mode else True
        rec = RECOMMENDED[thinking] if self.official_sampling else {}
        if mode and body.get("max_completion_tokens") is None and body.get("max_tokens") is None:
            body = dict(body, max_tokens=max(1, min(self.max_len - n_prompt, self.max_thinking if thinking else self.default_max)))
        if body.get("temperature") is None and "temperature" in rec:
            body = dict(body, temperature=rec["temperature"])
        mx, stops, stop_ids, samp = super().limits(body, n_prompt)
        given = {"top_p": _num(body, "top_p", 0.0, 1.0, lo_open=True),
                 "top_k": _num(body, "top_k", -1, 1 << 20, integer=True),
                 "min_p": _num(body, "min_p", 0.0, 1.0),
                 "presence_penalty": _num(body, "presence_penalty", -2.0, 2.0),
                 "frequency_penalty": _num(body, "frequency_penalty", -2.0, 2.0),
                 "repetition_penalty": _num(body, "repetition_penalty", 0.0, 2.0, lo_open=True)}
        for k in SAMPLING_FIELDS:
            v = given[k]
            if v is None:
                v = rec.get(k, NEUTRAL[k])
            if k == "top_k" and v < 0:
                v = 0                           # -1 (vLLM) = off
            samp[k] = v
        # sampling without a seed: a fresh one per request (the engine keys its noise by (seed, position))
        if samp["temperature"] > 0 and "seed" not in samp:
            samp["seed"] = int.from_bytes(os.urandom(3), "little")
        return mx, stops, stop_ids, samp

    def run(self, ids, max_new, stop_ids, stream_text, on_text=None, alive=None, mm=None):
        effort, notes = getattr(_tl, "effort", None), getattr(_tl, "notes", None) or []
        _tl.effort, _tl.notes = None, []
        out, finish, usage, timing = super().run(ids, max_new, stop_ids, stream_text, on_text, alive, mm)
        samp = stop_ids[1]
        info = {"sampling": {k: samp.get(k) for k in ("temperature", "seed") + SAMPLING_FIELDS}}
        if effort is not None:
            info["effort"] = effort
        if notes:
            info["notes"] = notes
        caps = self.engine_caps or {"temperature", "seed"}
        ign = [k for k in SAMPLING_FIELDS if k not in caps and samp.get(k) != NEUTRAL[k]]
        if ign:
            info["not_applied"] = ign
        timing["qwen4"] = info
        self._watch_acceptance(timing)
        return out, finish, usage, timing

    def _watch_acceptance(self, timing):
        """Speculative decoding that silently stops accepting (a draft head read in the wrong format: acceptance 0,
        tokens per round 1.00) is reported loudly: every 200 rounds below QWEN4_MIN_ACCEPT drafts accepted per round."""
        r, a = timing.get("rounds") or 0, timing.get("accepted_drafts") or 0
        if not r or not timing.get("drafted_tokens"):
            return
        s = self.spec_acc
        s["rounds"] += r
        s["accepted"] += a
        if s["rounds"] >= 200:
            rate = s["accepted"] / s["rounds"]
            if rate < self.min_accept:
                print(f"[qwen4] WARNING: speculative decoding accepts {rate:.3f} drafts per round over the last "
                      f"{s['rounds']} rounds (< QWEN4_MIN_ACCEPT {self.min_accept}): check the draft head / MTP", flush=True)
            s["rounds"] = s["accepted"] = 0


_REQLOG = os.environ.get("QWEN_REQLOG", "/tmp/qwen4-requests.jsonl")   # "" = off
_log_local = threading.local()
_REQLOG_MAX_SEEN_TOKENS = 16384


class _RequestLog:
    """Appends one JSON line per request to QWEN_REQLOG: sizes, prefix hit, queue / prefill / TTFT, and where the prompt
    first differs from the closest earlier sequence (its prompt + output), with the text on both sides of that point."""
    seen = collections.deque(maxlen=64)
    _log_lock = threading.Lock()

    def chat_prompt(self, body):
        r = super().chat_prompt(body)
        msgs = body.get("messages") or []
        _log_local.info = {"msgs": len(msgs), "roles": "".join((m.get("role") or "?")[0] for m in msgs if isinstance(m, dict))[-12:],
                    "tools": len(body.get("tools") or []), "effort": body.get("reasoning_effort") or (body.get("chat_template_kwargs") or {}).get("reasoning_effort"),
                    "thinking": (body.get("chat_template_kwargs") or {}).get("enable_thinking"),
                    "max_tokens": body.get("max_completion_tokens") or body.get("max_tokens"), "stream": bool(body.get("stream")),
                    "asst_reasoning_echoed": sum(1 for m in msgs if isinstance(m, dict) and m.get("role") == "assistant" and (m.get("reasoning_content") or m.get("reasoning"))),
                    "asst": sum(1 for m in msgs if isinstance(m, dict) and m.get("role") == "assistant")}
        return r

    def run(self, ids, max_new, stop_ids, stream_text, on_text=None, alive=None, mm=None):
        info = getattr(_log_local, "info", None) or {}
        _log_local.info = {}
        t0 = time.time()
        first = {}
        def wrap(r, c):
            first.setdefault("t", time.time())
            if on_text is not None:
                on_text(r, c)
        out, finish, usage, timing = super().run(ids, max_new, stop_ids, stream_text, wrap, alive, mm)
        if _REQLOG:
            try:
                best, best_prev = 0, None
                with self._log_lock:
                    snapshot = list(self.seen)
                for prev in snapshot:
                    n = 0
                    lim = min(len(prev), len(ids))
                    while n < lim and prev[n] == ids[n]:
                        n += 1
                    if n > best:
                        best, best_prev = n, prev
                rec = {"t": time.strftime("%H:%M:%S"), **info, "prompt": len(ids), "max_new": max_new, "out": len(out),
                       "finish": finish, "hit": timing.get("prefix_hit_tokens"), "queue_ms": round(timing.get("queue_ms") or 0),
                       "prefill_ms": round(timing.get("prefill_ms") or 0), "ttft_ms": round(((first.get("t") or time.time()) - t0) * 1000),
                       "lcp": best}
                if best_prev is not None and best < len(ids):
                    rec["lcp_prev_len"] = len(best_prev)
                    rec["diverge_prev"] = self.tok.decode(best_prev[max(0, best - 30):best + 50], skip_special_tokens=False)
                    rec["diverge_now"] = self.tok.decode(ids[max(0, best - 30):best + 50], skip_special_tokens=False)
                seq = (list(ids) + list(out))[:_REQLOG_MAX_SEEN_TOKENS]
                line = json.dumps(rec, ensure_ascii=False) + "\n"
                with self._log_lock:
                    self.seen.append(seq)
                    with open(_REQLOG, "a") as f:
                        f.write(line)
            except Exception as e:      # logging must never fail a request
                print("[reqlog]", e, flush=True)
        return out, finish, usage, timing


class Qwen4LoggedApp(_RequestLog, Qwen4App):
    """Log the resolved effort after Qwen4 request processing."""

    def chat_prompt(self, body):
        r = super().chat_prompt(body)
        info = getattr(_log_local, "info", None)
        if info is not None:
            info["effort"] = (body.get("_qwen4") or {}).get("effort")
        return r


# ----------------------------------------------------------------------------- start-up report
_ENGINE_ENV = re.compile(r"^(QWEN_|QWEN4_|GLM53_|SPARK_|CUDA_VISIBLE|PYTORCH_)")


def report_engine(log_path, pid_path, model_dir, vision_on, ecfg=None):
    """Print the engine's effective configuration and check it; returns the failed checks. An engine whose stats reply has
    "config" is checked on what it reports (model type, expert format, KV dtype, MTP / speculative decoding, graphs,
    vision, build); older engines from their log and environment. Expectations (env): QWEN4_EXPECT_SPEC 0|1 (default 0),
    QWEN4_EXPECT_KV (default f16), QWEN4_EXPECT_EXPERTS (default Fp8)."""
    errs = []
    log = ""
    if log_path:
        try:
            log = open(log_path, errors="replace").read()
        except OSError as e:
            if not ecfg:
                return [f"engine log {log_path}: {e}"]
    env = {}
    pid = None
    if pid_path:
        try:
            pid = int(open(pid_path).read().strip())
            for kv in open(f"/proc/{pid}/environ", "rb").read().split(b"\0"):
                k, _, v = kv.decode(errors="replace").partition("=")
                if _ENGINE_ENV.match(k):
                    env[k] = v
        except (OSError, ValueError) as e:
            print(f"[qwen4] engine environment unreadable ({e})", flush=True)
    cmd = ""
    if pid:
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode().strip()
            exe = os.readlink(f"/proc/{pid}/exe")
            print(f"[qwen4] engine: pid {pid}, {exe} (sha256 {_sha(exe)}), cmd: {cmd}", flush=True)
        except OSError:
            pass
    print("[qwen4] engine env: " + (" ".join(f"{k}={v}" for k, v in sorted(env.items())) or "(none of QWEN_* set)"), flush=True)
    if ecfg:
        return errs + _check_config(ecfg, model_dir, vision_on)

    def line(pat):
        m = re.search(pat, log, re.M)
        return m

    m = line(r"^\[qwen\] (\S+): (\S+) kernels \((.*)\), (\S+) projections, (\S+) routed experts")
    if m:
        print(f"[qwen4] model: {m.group(1)}, {m.group(2)} kernels ({m.group(3)}), projections {m.group(4)}, routed experts {m.group(5)}", flush=True)
        if m.group(1) != "qwen4_moe":
            errs.append(f"engine loaded model_type {m.group(1)}, expected qwen4_moe")
        want = _want_experts(model_dir)
        if want == "Fp8" and want not in m.group(5):   # (the log line has the config's format; EXL3 experts are checked in the stats form)
            errs.append(f"routed experts {m.group(5)}, expected {want}*")
    else:
        errs.append("engine log has no '[qwen] <model_type>: ... kernels' line (not a Qwen engine log?)")
    try:
        cfg = json.load(open(os.path.join(model_dir, "config.json")))
        q = cfg.get("quantization_config") or {}
        print(f"[qwen4] weights: {model_dir} ({cfg.get('model_type')}; quantization {q.get('quant_method')} "
              f"block {q.get('weight_block_size')}, activation {q.get('activation_scheme')})", flush=True)
    except (OSError, ValueError):
        pass
    for pat in (r"^\[qwen\] n-gram table: .*$", r"^\[qwen\] draft head.*$", r"^\[qwen\] weights loaded in .*$",
                r"^\[qwen-serve\] loaded in .*$", r"^\[qwen-serve\] captured decode graphs.*$"):
        mm = line(pat)
        if mm:
            print("[qwen4] engine log: " + mm.group(0).split("] ", 1)[1], flush=True)
    kv = env.get("QWEN_KV") or "f16 (engine default for Qwen4)"
    print(f"[qwen4] KV cache: {kv}", flush=True)
    want_kv = os.environ.get("QWEN4_EXPECT_KV", "f16")
    if want_kv and not kv.startswith(want_kv):
        errs.append(f"KV cache {kv}, expected {want_kv} (QWEN4_EXPECT_KV)")
    act = env.get("QWEN_FP8_ACT") or "a16 (engine default: W8A16)"
    print(f"[qwen4] FP8 expert activations: {act}; BF16 split terms: {env.get('QWEN_BF16_TERMS') or 'unreported'}; "
          f"prefill: {env.get('QWEN4_PREFILL') or 'gemm (engine default)'}", flush=True)
    graphs = "off (QWEN_SERVE_GRAPH=0, eager)" if env.get("QWEN_SERVE_GRAPH") == "0" else (
        "on" if line(r"^\[qwen-serve\] captured decode graphs") else "not captured")
    print(f"[qwen4] decode graphs: {graphs}", flush=True)
    mtp_env = env.get("QWEN_MTP")
    drafts = line(r"drafts (Policy \{.*\})\s*$")
    pol = drafts.group(1) if drafts else "?"
    km = re.search(r"\bk: (\d+)", pol)
    k = int(km.group(1)) if km else None
    spec_on = mtp_env not in (None, "0") and (k or 0) > 0 and graphs != "not captured"
    head = "loaded" if line(r"^\[qwen\] draft head") else "none"
    print(f"[qwen4] speculative decoding: {'on' if spec_on else 'off'} (QWEN_MTP={mtp_env or 'unset: engine default, off for Qwen4'}, "
          f"policy {pol}); draft head: {head}", flush=True)
    want_spec = os.environ.get("QWEN4_EXPECT_SPEC", "0") == "1"
    if want_spec != spec_on:
        errs.append(f"speculative decoding is {'on' if spec_on else 'off'}, expected {'on' if want_spec else 'off'} (QWEN4_EXPECT_SPEC)")
    ev = env.get("QWEN_VISION", "0")
    vt = line(r"^\[qwen-vision\] tower .*$")
    print(f"[qwen4] vision: engine QWEN_VISION={ev}, front end {'on' if vision_on else 'off'}"
          + (f"; engine: {vt.group(0).split('] ', 1)[1]}" if vt else ""), flush=True)
    if (ev == "1") != vision_on:
        errs.append(f"vision: engine QWEN_VISION={ev} but the front end has --vision {'on' if vision_on else 'off'}")
    elif vision_on and not vt:
        errs.append("vision is on but the engine log has no '[qwen-vision] tower ...' line (vision tower not loaded?)")
    return errs


def _want_experts(model_dir):
    """Expected routed-expert format: QWEN4_EXPECT_EXPERTS, else Exl3 for directories with EXL3 routed experts (config.json
    "spark_experts", X6 recipe directories), else Fp8."""
    w = os.environ.get("QWEN4_EXPECT_EXPERTS")
    if w:
        return w
    try:
        return "Exl3" if json.load(open(os.path.join(model_dir, "config.json"))).get("spark_experts") else "Fp8"
    except (OSError, ValueError):
        return "Fp8"


def _check_config(c, model_dir, vision_on):
    """The checks of report_engine on the engine's own report (stats "config")."""
    errs = []
    print(f"[qwen4] model: {c.get('model_type')} ({c.get('arch')} kernels, vocab {c.get('vocab')}, {c.get('layers')} layers), projections "
          f"{c.get('projections')}, routed experts {c.get('routed_experts')}, FP8 activations {c.get('fp8_activations')}, "
          f"BF16 split terms {c.get('bf16_terms', 'unreported')}; engine build {c.get('build')}", flush=True)
    if c.get("model_type") != "qwen4_moe":
        errs.append(f"engine loaded model_type {c.get('model_type')}, expected qwen4_moe")
    want = _want_experts(model_dir)
    if not str(c.get("routed_experts")).startswith(want):
        errs.append(f"routed experts {c.get('routed_experts')}, expected {want}*")
    try:
        mc = json.load(open(os.path.join(model_dir, "config.json")))
        q = mc.get("quantization_config") or {}
        print(f"[qwen4] weights: {model_dir} ({mc.get('model_type')}; quantization {q.get('quant_method')} "
              f"block {q.get('weight_block_size')}, activation {q.get('activation_scheme')})", flush=True)
    except (OSError, ValueError):
        pass
    kv = c.get("kv_cache")
    bb = c.get("backbone") or {}
    if bb.get("exl3_linears"):
        print(f"[qwen4] backbone: {bb.get('exl3_linears')} EXL3 linears, lm_head {bb.get('lm_head')}, prefill weights {bb.get('prefill_weights')}", flush=True)
    print(f"[qwen4] KV cache: {kv} (engine report)", flush=True)
    want_kv = os.environ.get("QWEN4_EXPECT_KV", "f16")
    if want_kv and kv != want_kv:
        errs.append(f"KV cache {kv}, expected {want_kv} (QWEN4_EXPECT_KV)")
    print(f"[qwen4] decode graphs: {'on' if c.get('decode_graphs') else 'off (eager)'}", flush=True)
    spec_on = bool(c.get("speculative"))
    dh = c.get("draft_head")
    print(f"[qwen4] speculative decoding: {'on' if spec_on else 'off (plain batched decode)'} (MTP head {'loaded' if c.get('mtp') else 'not loaded'}, "
          f"policy {json.dumps(c.get('spec_policy'))}); draft head: " + (f"{dh.get('tokens')} tokens {dh.get('format')} from {dh.get('vocab_file')}" if dh else "none"), flush=True)
    want_spec = os.environ.get("QWEN4_EXPECT_SPEC", "0") == "1"
    if want_spec != spec_on:
        errs.append(f"speculative decoding is {'on' if spec_on else 'off'}, expected {'on' if want_spec else 'off'} (QWEN4_EXPECT_SPEC)")
    print(f"[qwen4] vision: engine {'on (' + str(c.get('vision_tower')) + ')' if c.get('vision') else 'off'}, "
          f"front end {'on' if vision_on else 'off'}", flush=True)
    if bool(c.get("vision")) != vision_on:
        errs.append(f"vision: engine {'on' if c.get('vision') else 'off'} (QWEN_VISION) but the front end has --vision {'on' if vision_on else 'off'}")
    return errs


o.ToolCalls = Qwen4ToolCalls
o.App = Qwen4LoggedApp

_EARGS = None     # --engine-log / --engine-pid (main)


def main():
    global _EARGS
    # media limits: the official processors' (mm_qwen4: image <= 16384 tokens, video <= 12288 tokens over <= 768 frames)
    defaults = {"--socket": "/tmp/qwen4-serve.sock", "--model-name": "Qwen4-35B-A3B", "--vision": "off",
                "--max-model-len": "1048544", "--max-tokens": "8192", "--canvas-dir": "/dev/shm/qwen4-mm",
                "--max-image-tokens": "16384", "--max-video-tokens": "12288", "--video-max-frames": "768"}
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--engine-log", default=None, help="engine log to report the effective configuration from")
    extra.add_argument("--engine-pid", default=None, help="engine pid file (its environment and binary are reported)")
    extra.add_argument("--no-probe", action="store_true", help="skip the engine report / checks (offline tests)")
    _EARGS, rest = extra.parse_known_args(sys.argv[1:])
    for k, v in defaults.items():
        if k not in rest:
            rest += [k, v]
    sys.argv[1:] = rest
    o.main()


if __name__ == "__main__":
    main()
