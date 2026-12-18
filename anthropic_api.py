"""Anthropic Messages API (POST /v1/messages) on top of serve.py's OpenAI-style chat path.

Claude Code and other Anthropic clients speak this format. A request is translated to the
OpenAI chat body serve.py already handles (system, messages with tool calls and tool results,
pictures, tools, thinking, sampling), run through the same chat code, and the OpenAI chunks it
produces are translated back into Anthropic's server-sent events (or one message when not
streaming). Server tools (web search and the like), cache_control, metadata and beta fields are
accepted and ignored: the server caches prefixes on its own.
"""
import json
import time
import uuid


def _new_id(prefix):
    return prefix + uuid.uuid4().hex[:24]


def _image_url(block):
    src = block.get("source") or {}
    kind = src.get("type")
    if kind == "base64":
        return "data:%s;base64,%s" % (src.get("media_type") or "image/png", src.get("data") or "")
    if kind == "url" and src.get("url"):
        return src["url"]
    raise ValueError("unsupported image source type: %r" % kind)


def _document_text(block):
    src = block.get("source") or {}
    if src.get("type") == "text" and isinstance(src.get("data"), str):
        return src["data"]
    if src.get("type") == "content" and isinstance(src.get("content"), list):
        return "\n\n".join(b.get("text", "") for b in src["content"] if isinstance(b, dict) and b.get("type") == "text")
    title = block.get("title") or "document"
    return "[%s: this server cannot read %s documents]" % (title, src.get("media_type") or src.get("type") or "binary")


def _parts(blocks):
    """Anthropic content blocks (text, image, document) -> OpenAI content: a string, or parts when pictures come."""
    parts = []
    for b in blocks:
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "text":
            parts.append({"type": "text", "text": b.get("text", "")})
        elif t == "image":
            parts.append({"type": "image_url", "image_url": {"url": _image_url(b)}})
        elif t == "document":
            parts.append({"type": "text", "text": _document_text(b)})
    if not any(p["type"] == "image_url" for p in parts):
        return "\n\n".join(p["text"] for p in parts if p["text"])
    return parts


def _system_text(system):
    if isinstance(system, str):
        return system
    if not isinstance(system, list):
        return ""
    out = []
    for b in system:
        if not isinstance(b, dict) or b.get("type") != "text":
            continue
        text = b.get("text", "")
        # Claude Code's attribution line changes between requests; dropping it keeps the
        # prompt's first tokens identical, so the server's prefix cache holds.
        if text.startswith("x-anthropic-billing-header"):
            continue
        out.append(text)
    return "\n\n".join(t for t in out if t)


def to_openai(body):
    """Translate an Anthropic Messages request into serve.py's OpenAI chat body."""
    if not isinstance(body.get("messages"), list):
        raise ValueError("messages must be a list")
    msgs = []
    system = _system_text(body.get("system"))
    if system:
        msgs.append({"role": "system", "content": system})
    for msg in body["messages"]:
        role, content = msg.get("role"), msg.get("content")
        if role == "system":
            # A system message partway through (Claude Code sends its skills list and mode
            # notes this way). Qwen's template takes a system message only at the start, so it
            # goes in as a reminder in the user's turn, as Claude Code itself does without them.
            text = content if isinstance(content, str) else _system_text(content)
            if text:
                msgs.append({"role": "user", "content": "<system-reminder>\n%s\n</system-reminder>" % text})
            continue
        if role not in ("user", "assistant"):
            raise ValueError("unsupported role: %r" % role)
        if isinstance(content, str):
            msgs.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            raise ValueError("message content must be a string or a list of blocks")
        if role == "assistant":
            text, reasoning, calls = [], [], []
            for b in content:
                t = b.get("type") if isinstance(b, dict) else None
                if t == "text":
                    text.append(b.get("text", ""))
                elif t == "thinking":
                    reasoning.append(b.get("thinking", ""))
                elif t == "tool_use":
                    calls.append({"id": b.get("id") or _new_id("toolu_"), "type": "function",
                                  "function": {"name": b.get("name", ""),
                                               "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False)}})
            m = {"role": "assistant", "content": "".join(text)}
            if reasoning and any(reasoning):
                m["reasoning_content"] = "\n".join(r for r in reasoning if r)
            if calls:
                m["tool_calls"] = calls
            msgs.append(m)
            continue
        # user: tool results become tool messages (they answer the previous assistant turn's
        # calls, so they come first); the rest becomes one user message after them.
        rest = []
        for b in content:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "tool_result":
                c = b.get("content")
                if isinstance(c, list):
                    c = _parts(c)
                elif c is None:
                    c = ""
                if b.get("is_error") and isinstance(c, str) and not c.lower().startswith(("error", "<tool_use_error")):
                    c = "Error: " + c
                msgs.append({"role": "tool", "tool_call_id": b.get("tool_use_id", ""), "content": c})
            else:
                rest.append(b)
        if rest:
            c = _parts(rest)
            if c:
                msgs.append({"role": "user", "content": c})
    out = {"messages": msgs, "stream": bool(body.get("stream"))}
    tools = []
    for t in body.get("tools") or []:
        if isinstance(t, dict) and isinstance(t.get("input_schema"), dict) and t.get("name"):
            tools.append({"type": "function", "function": {
                "name": t["name"], "description": t.get("description", ""), "parameters": t["input_schema"]}})
    choice = body.get("tool_choice") or {}
    if tools and choice.get("type") != "none":
        out["tools"] = tools
    if body.get("max_tokens") is not None:
        out["max_tokens"] = int(body["max_tokens"])
    for k in ("temperature", "top_p", "top_k"):
        if body.get(k) is not None:
            out[k] = body[k]
    if body.get("stop_sequences"):
        out["stop"] = list(body["stop_sequences"])
    # As in Anthropic's API, no thinking field means no thinking: Claude Code's main loop asks
    # for it, and its side requests (auto mode's safety check, titles) leave it out and need
    # a quick answer.
    thinking = body.get("thinking")
    out["enable_thinking"] = isinstance(thinking, dict) and thinking.get("type") in ("enabled", "adaptive")
    return out


_STOP = {"stop": "end_turn", "tool_calls": "tool_use", "length": "max_tokens"}


def anthropic_error(code, message):
    kind = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
            404: "not_found_error", 413: "request_too_large", 429: "rate_limit_error",
            529: "overloaded_error"}.get(code, "api_error")
    return {"type": "error", "error": {"type": kind, "message": message}}


class Converter:
    """Stands in for the handler's start_stream / sse / end_stream / send_json while serve.py's
    chat code runs, and writes Anthropic events or one Anthropic message instead."""

    def __init__(self, handler, model, send_json):
        self.h = handler
        self.model = model
        self.raw_send_json = send_json
        self.id = _new_id("msg_")
        self.started = False      # headers sent
        self.opened = False       # message_start sent
        self.block = None         # ("text" | "thinking", index) of the open block
        self.index = 0
        self.output_tokens = 0
        self.finished = False
        self.log = {"text": "", "thinking": 0, "calls": [], "stop": None, "error": None}

    # ----- streaming -----
    def _write(self, event, data):
        raw = ("event: %s\ndata: %s\n\n" % (event, json.dumps(data, ensure_ascii=False))).encode()
        self.h.wfile.write(b"%x\r\n%s\r\n" % (len(raw), raw))
        self.h.wfile.flush()

    def start_stream(self):
        self.h.send_response(200)
        self.h.send_header("Content-Type", "text/event-stream")
        self.h.send_header("Cache-Control", "no-cache")
        self.h.send_header("Transfer-Encoding", "chunked")
        self.h.end_headers()
        self.started = True

    def _open(self):
        if self.opened:
            return
        self.opened = True
        n = int(getattr(self.h, "prompt_tokens_hint", 0) or 0)
        self._write("message_start", {"type": "message_start", "message": {
            "id": self.id, "type": "message", "role": "assistant", "model": self.model, "content": [],
            "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": n, "output_tokens": 0,
                      "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}}})

    def _close_block(self):
        if self.block is None:
            return
        kind, idx = self.block
        if kind == "thinking":
            self._write("content_block_delta", {"type": "content_block_delta", "index": idx,
                                                "delta": {"type": "signature_delta", "signature": "shifter"}})
        self._write("content_block_stop", {"type": "content_block_stop", "index": idx})
        self.block = None
        self.index += 1

    def _delta(self, kind, text):
        if self.block is None or self.block[0] != kind:
            self._close_block()
            self.block = (kind, self.index)
            start = {"type": "text", "text": ""} if kind == "text" else {"type": "thinking", "thinking": "", "signature": ""}
            self._write("content_block_start", {"type": "content_block_start", "index": self.index,
                                                "content_block": start})
        if kind == "text":
            self.log["text"] += text
        else:
            self.log["thinking"] += len(text)
        delta = {"type": "text_delta", "text": text} if kind == "text" else {"type": "thinking_delta", "thinking": text}
        self._write("content_block_delta", {"type": "content_block_delta", "index": self.block[1], "delta": delta})

    def sse(self, obj):
        self._open()
        if "prefill" in obj:
            self._write("ping", {"type": "ping"})  # keeps the client's idle timer quiet during a long read
            return
        choice = (obj.get("choices") or [{}])[0]
        delta = choice.get("delta") or {}
        if delta.get("reasoning_content"):
            self._delta("thinking", delta["reasoning_content"])
        if delta.get("content"):
            self._delta("text", delta["content"])
        for call in delta.get("tool_calls") or []:
            self._close_block()
            fn = call.get("function") or {}
            self.log["calls"].append([fn.get("name"), (fn.get("arguments") or "")[:2000]])
            self._write("content_block_start", {"type": "content_block_start", "index": self.index, "content_block": {
                "type": "tool_use", "id": _tool_id(call.get("id")), "name": fn.get("name", ""), "input": {}}})
            self._write("content_block_delta", {"type": "content_block_delta", "index": self.index, "delta": {
                "type": "input_json_delta", "partial_json": fn.get("arguments") or "{}"}})
            self._write("content_block_stop", {"type": "content_block_stop", "index": self.index})
            self.index += 1
        if choice.get("finish_reason"):
            self._close_block()
            usage = obj.get("usage") or {}
            self.output_tokens = int(usage.get("completion_tokens") or 0)
            self.log["stop"] = _STOP.get(choice["finish_reason"], "end_turn")
            self._write("message_delta", {"type": "message_delta",
                                          "delta": {"stop_reason": _STOP.get(choice["finish_reason"], "end_turn"),
                                                    "stop_sequence": None},
                                          "usage": {"output_tokens": self.output_tokens}})
            self._write("message_stop", {"type": "message_stop"})
            self.finished = True

    def end_stream(self):
        self.h.wfile.write(b"0\r\n\r\n")
        self.h.wfile.flush()

    # ----- one message, and errors -----
    def send_json(self, code, obj):
        if code != 200 or "choices" not in obj:
            msg = ((obj or {}).get("error") or {}).get("message") or "error"
            self.raw_send_json(code, anthropic_error(code, msg))
            return
        choice = obj["choices"][0]
        m = choice.get("message") or {}
        content = []
        if m.get("reasoning_content"):
            content.append({"type": "thinking", "thinking": m["reasoning_content"], "signature": "shifter"})
        if m.get("content"):
            content.append({"type": "text", "text": m["content"]})
        for call in m.get("tool_calls") or []:
            fn = call.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                args = {"raw": fn.get("arguments")}
            content.append({"type": "tool_use", "id": _tool_id(call.get("id")), "name": fn.get("name", ""), "input": args})
        usage = obj.get("usage") or {}
        self.log.update(text=m.get("content") or "", thinking=len(m.get("reasoning_content") or ""),
                        calls=[[c["name"], json.dumps(c["input"])[:2000]] for c in content if c["type"] == "tool_use"],
                        stop=_STOP.get(choice.get("finish_reason"), "end_turn"))
        self.raw_send_json(200, {
            "id": self.id, "type": "message", "role": "assistant", "model": self.model, "content": content,
            "stop_reason": _STOP.get(choice.get("finish_reason"), "end_turn"), "stop_sequence": None,
            "usage": {"input_tokens": int(getattr(self.h, "prompt_tokens_hint", 0) or usage.get("prompt_tokens") or 0),
                      "output_tokens": int(usage.get("completion_tokens") or 0),
                      "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}})

    def fail(self, code, message):
        """An error after the request was accepted: an error event mid-stream, else an error body."""
        self.log["error"] = "%d %s" % (code, message)
        if self.started:
            try:
                self._open()
                self._close_block()
                self._write("error", anthropic_error(code, message))
                self.end_stream()
            except OSError:
                pass
        else:
            self.raw_send_json(code, anthropic_error(code, message))


def _tool_id(cid):
    if isinstance(cid, str) and cid.startswith("toolu_"):
        return cid
    return "toolu_" + (cid[5:] if isinstance(cid, str) and cid.startswith("call_") else uuid.uuid4().hex[:24])


def models_list(name, capacity):
    """GET /v1/models in both shapes: OpenAI's (object/owned_by, plus vLLM's max_model_len) and Anthropic's."""
    entry = {"id": name, "object": "model", "owned_by": "local", "max_model_len": capacity,
             "type": "model", "display_name": name, "created_at": "2026-01-01T00:00:00Z"}
    return {"object": "list", "data": [entry], "has_more": False, "first_id": name, "last_id": name}
