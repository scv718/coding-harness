"""Model-provider abstraction plus an OpenRouter/OpenAI-compatible client."""
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
import uuid


class ProviderError(Exception):
    # The conversation did not fit the model's window; a shorter one may.
    overflow = False


class ContextOverflowError(ProviderError):
    overflow = True


# How servers say it: OpenAI, vLLM, llama.cpp, Anthropic-style, LM Studio,
# Ollama and gateways in front of them.
_OVERFLOW_RE = re.compile(
    r"context_length_exceeded|maximum context length|context (?:length|window|"
    r"size)[^.]{0,60}exceed|exceed[^.]{0,60}context (?:length|window|size)|"
    r"(?:prompt|input|request) (?:is )?too (?:long|large)|too many tokens in|"
    r"token count[^.]{0,60}exceed",
    re.IGNORECASE)
# Out of money or quota: a 429 that waiting does not cure.
_SPENT_RE = re.compile(
    r"insufficient_quota|exceeded your current quota|insufficient (?:credits|"
    r"balance|funds)|billing", re.IGNORECASE)


class RetriableProviderError(ProviderError):
    def __init__(self, message, status=None, retry_after=None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


class ChatResult:
    def __init__(self, content, tool_calls, finish_reason, usage,
                 raw_assistant_message):
        self.content = content
        self.tool_calls = tool_calls
        self.finish_reason = finish_reason
        self.usage = usage or {}
        self.raw_assistant_message = raw_assistant_message


class ToolCall:
    def __init__(self, call_id, name, arguments, parse_error=False, raw=None):
        self.id = call_id
        self.name = name
        self.arguments = arguments
        self.parse_error = parse_error
        self.raw = raw          # the arguments as sent, when unreadable


_THINK_OPEN_RE = re.compile(r"\s*<(think|thinking)>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"^[ \t]*</think(?:ing)?>[ \t]*$",
                             re.IGNORECASE | re.MULTILINE)


def split_thinking(text):
    """(answer, thinking) of a reply that carries its reasoning in tags.

    Only what stands in front of the answer is thinking. Some chat templates
    write the opening tag themselves, so a reply may have just the closing
    one, on a line of its own."""
    if not isinstance(text, str) or "think" not in text.lower():
        return text, ""
    thinking = []
    opened = _THINK_OPEN_RE.match(text)
    while opened:
        closing = re.compile("</{}>".format(opened.group(1)), re.IGNORECASE)
        closed = closing.search(text, opened.end())
        if closed is None:
            return "", "".join(thinking) + text[opened.end():]
        thinking.append(text[opened.end():closed.start()])
        text = text[closed.end():].lstrip()
        opened = _THINK_OPEN_RE.match(text)
    if not thinking:
        closed = _THINK_CLOSE_RE.search(text)
        before = text[:closed.start()] if closed else ""
        if closed and "<think" not in before.lower() and "```" not in before:
            return text[closed.end():].lstrip(), before
    return text, "".join(thinking)


class ProviderConfig:
    def __init__(self, base_url, api_key, extra_headers=None,
                 request_timeout=240.0, max_retries=6,
                 backoff_initial=1.5, backoff_max=30.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.extra_headers = dict(extra_headers or {})
        self.request_timeout = request_timeout
        self.max_retries = max_retries
        self.backoff_initial = backoff_initial
        self.backoff_max = backoff_max


def openrouter_config(api_key=None, request_timeout=240.0, max_retries=6):
    key = api_key or os.environ.get("OPENROUTER_API_KEY") or ""
    if not key:
        raise ProviderError(
            "OpenRouter API key not found. Set the OPENROUTER_API_KEY "
            "environment variable or pass --api-key.")
    base_url = os.environ.get("OPENROUTER_BASE_URL",
                              "https://openrouter.ai/api/v1")
    return ProviderConfig(
        base_url=base_url,
        api_key=key,
        extra_headers={
            "HTTP-Referer": "https://localhost/coding-harness",
            "X-Title": "coding-harness",
        },
        request_timeout=request_timeout,
        max_retries=max_retries,
    )


def custom_config(api_key=None, base_url=None, request_timeout=240.0,
                  max_retries=6):
    """Any OpenAI-compatible endpoint (Ollama, vLLM, LiteLLM, an in-house
    gateway). The key is optional: local servers usually need none."""
    url = base_url or os.environ.get("CUSTOM_BASE_URL") or ""
    if not url:
        raise ProviderError(
            "custom provider needs a base URL. Pass --base-url or set "
            "CUSTOM_BASE_URL (for example http://localhost:11434/v1).")
    return ProviderConfig(
        base_url=url,
        api_key=api_key or os.environ.get("CUSTOM_API_KEY") or "",
        request_timeout=request_timeout,
        max_retries=max_retries,
    )


def ollama_config(api_key=None, base_url=None, request_timeout=240.0,
                  max_retries=6):
    """An Ollama server reached through its own /api/chat route."""
    url = (base_url or os.environ.get("OLLAMA_HOST")
           or "http://localhost:11434").strip().rstrip("/")
    if "://" not in url:
        url = "http://" + url
    for suffix in ("/v1", "/api"):
        if url.endswith(suffix):
            url = url[:-len(suffix)]
    return ProviderConfig(
        base_url=url,
        api_key=api_key or os.environ.get("OLLAMA_API_KEY") or "",
        request_timeout=request_timeout,
        max_retries=max_retries,
    )


PROVIDER_FACTORIES = {
    "openrouter": openrouter_config,
    "custom": custom_config,
    "ollama": ollama_config,
}


def build_provider(name, **overrides):
    try:
        factory = PROVIDER_FACTORIES[name]
    except KeyError:
        raise ProviderError(
            "unknown provider {!r}; available: {}".format(
                name, ", ".join(sorted(PROVIDER_FACTORIES))))
    kwargs = {k: v for k, v in overrides.items()
              if k in ("api_key", "request_timeout", "max_retries")}
    if name in ("custom", "ollama"):
        kwargs["base_url"] = overrides.get("base_url")
    cfg = factory(**kwargs)
    if name == "ollama":
        return OllamaProvider(cfg)
    if overrides.get("base_url"):
        cfg.base_url = overrides["base_url"].rstrip("/")
    return OpenAICompatProvider(cfg)


class OpenAICompatProvider:
    """POSTs OpenAI chat-completions payloads; retries 429/5xx/network errors."""

    name = "openai-compatible"
    endpoint = "/chat/completions"

    def __init__(self, config):
        self.cfg = config

    def chat(self, *, model, messages, tools=None, temperature=None,
             max_tokens=None, extra_body=None, num_ctx=None):
        # num_ctx is accepted for a uniform interface; this API has no
        # per-request context length.
        payload = {"model": model, "messages": messages}
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens:
            payload["max_tokens"] = max_tokens
        if tools:
            payload["tools"] = [
                {"type": "function", "function": spec} for spec in tools]
            payload["tool_choice"] = "auto"
        if extra_body:
            payload.update(extra_body)
        data = self._post_with_retry(payload)
        return self._parse(data)

    def _post_with_retry(self, payload):
        body = json.dumps(payload).encode("utf-8")
        attempt = 0
        while True:
            attempt += 1
            try:
                return self._post(body)
            except RetriableProviderError as exc:
                if attempt > self.cfg.max_retries:
                    raise ProviderError(
                        "giving up after {} retries: {}".format(attempt - 1, exc))
                delay = exc.retry_after or min(
                    self.cfg.backoff_max,
                    self.cfg.backoff_initial * (2 ** (attempt - 1)))
                # A long Retry-After must not outlive the run's own budget.
                delay = min(delay, self.cfg.backoff_max * 2)
                delay *= 0.5 + random.random()
                print("[provider] HTTP {}; retrying in {:.1f}s "
                      "({}/{})".format(exc.status, delay, attempt,
                                       self.cfg.max_retries),
                      file=sys.stderr, flush=True)
                time.sleep(delay)

    def _post(self, body):
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = "Bearer " + self.cfg.api_key
        headers.update(self.cfg.extra_headers)
        req = urllib.request.Request(
            self.cfg.base_url + self.endpoint, data=body,
            headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.request_timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:2000]
            except OSError:
                pass
            if exc.code != 429 and _OVERFLOW_RE.search(detail):
                raise ContextOverflowError("HTTP {}: {}".format(
                    exc.code, detail))
            if exc.code == 429 and _SPENT_RE.search(detail):
                raise ProviderError("HTTP 429: {}".format(detail))
            if exc.code == 429 or 500 <= exc.code < 600:
                retry_after = None
                header_value = exc.headers.get("retry-after") if exc.headers else None
                if header_value:
                    try:
                        retry_after = float(header_value)
                    except ValueError:
                        retry_after = None
                raise RetriableProviderError(
                    "{}: {}".format(exc.code, detail),
                    status=exc.code, retry_after=retry_after)
            raise ProviderError("HTTP {}: {}".format(exc.code, detail))
        except json.JSONDecodeError as exc:
            raise ProviderError("invalid JSON from provider: {}".format(exc))
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            raise RetriableProviderError("network error: {}".format(exc), status=0)

    @staticmethod
    def _parse(data):
        choices = data.get("choices") or []
        if not choices:
            detail = json.dumps(data)[:500]     # gateways send errors as 200
            raise (ContextOverflowError if _OVERFLOW_RE.search(detail)
                   else ProviderError)(
                "provider returned no choices: {}".format(detail))
        choice = choices[0]
        msg = dict(choice.get("message") or {})
        msg["content"], thinking = split_thinking(msg.get("content"))
        tool_calls = []
        stored_calls = []
        for index, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments")
            args, parse_error = _parse_arguments(raw_args)
            call_id = tc.get("id") or "call_{}".format(index)
            tool_calls.append(ToolCall(call_id, fn.get("name") or "",
                                       args, parse_error, raw=raw_args))
            if parse_error or not raw_args:
                # The call goes back with every later request, and a server
                # that reads the arguments would refuse all of them.
                tc = dict(tc, function=dict(fn, arguments="{}"))
            stored_calls.append(tc)
        if stored_calls:
            msg["tool_calls"] = stored_calls
        usage = {}
        src_usage = data.get("usage")
        if isinstance(src_usage, dict):
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                if isinstance(src_usage.get(key), (int, float)):
                    usage[key] = src_usage[key]
        raw_msg = {"role": "assistant"}
        for key in ("role", "content", "tool_calls"):
            if key in msg and msg[key] is not None:
                raw_msg[key] = msg[key]
        result = ChatResult(
            content=msg.get("content"),
            tool_calls=tool_calls,
            finish_reason=choice.get("finish_reason"),
            usage=usage,
            raw_assistant_message=raw_msg,
        )
        if thinking:
            result.thinking_chars = len(thinking)
        return result


def _parse_arguments(raw_args):
    """Tool-call arguments as a dict; (dict, parse_error)."""
    if isinstance(raw_args, dict):
        return raw_args, False
    if raw_args is None:
        return {}, False
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args) if raw_args.strip() else {}
        except json.JSONDecodeError:
            return {}, True
        return (parsed, False) if isinstance(parsed, dict) else ({}, True)
    return {}, True


class OllamaProvider(OpenAICompatProvider):
    """Ollama's native chat route.

    Unlike its OpenAI-compatible route it takes the context length with each
    request (options.num_ctx) and reports how many prompt tokens the model
    actually read. Conversations stay in the OpenAI message shape inside the
    harness and are translated on the way in and out."""

    name = "ollama"
    endpoint = "/api/chat"

    def chat(self, *, model, messages, tools=None, temperature=None,
             max_tokens=None, extra_body=None, num_ctx=None):
        options = {}
        if num_ctx:
            options["num_ctx"] = int(num_ctx)
        if temperature is not None:
            options["temperature"] = temperature
        if max_tokens:
            options["num_predict"] = int(max_tokens)
        payload = {"model": model, "stream": False,
                   "messages": [self._to_native(m) for m in messages]}
        if tools:
            payload["tools"] = [
                {"type": "function", "function": spec} for spec in tools]
        for key, value in (extra_body or {}).items():
            if key == "options" and isinstance(value, dict):
                options.update(value)
            elif key == "reasoning":
                effort = value.get("effort") if isinstance(value, dict) else None
                if effort:
                    payload.setdefault("think", effort)
            else:
                payload[key] = value
        if options:
            payload["options"] = options
        return self._parse(self._post_with_retry(payload))

    @staticmethod
    def _to_native(message):
        role = message.get("role")
        content = message.get("content")
        out = {"role": role,
               "content": content if isinstance(content, str)
               else ("" if content is None else str(content))}
        if role == "assistant" and message.get("tool_calls"):
            out["tool_calls"] = [
                {"function": {
                    "name": (tc.get("function") or {}).get("name") or "",
                    "arguments": _parse_arguments(
                        (tc.get("function") or {}).get("arguments"))[0]}}
                for tc in message["tool_calls"]]
        elif role == "tool":
            out["tool_name"] = message.get("name") or ""
        return out

    @staticmethod
    def _parse(data):
        if isinstance(data, dict) and data.get("error"):
            raise ProviderError("ollama: {}".format(str(data["error"])[:500]))
        msg = data.get("message") if isinstance(data, dict) else None
        if not isinstance(msg, dict):
            raise ProviderError(
                "ollama returned no message: {}".format(json.dumps(data)[:500]))
        tool_calls = []
        stored_calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args, parse_error = _parse_arguments(fn.get("arguments"))
            # The native route gives calls no id; the transcript needs one to
            # pair each call with its result.
            call_id = tc.get("id") or "call_" + uuid.uuid4().hex[:12]
            name = fn.get("name") or ""
            tool_calls.append(ToolCall(call_id, name, args, parse_error,
                                       raw=fn.get("arguments")))
            stored_calls.append({
                "id": call_id, "type": "function",
                "function": {"name": name,
                             "arguments": json.dumps(args, ensure_ascii=False)}})
        usage = {}
        for key, source in (("prompt_tokens", "prompt_eval_count"),
                            ("completion_tokens", "eval_count")):
            if isinstance(data.get(source), (int, float)):
                usage[key] = data[source]
        if usage:
            usage["total_tokens"] = sum(usage.values())
        content, thinking = split_thinking(msg.get("content") or "")
        raw_msg = {"role": "assistant", "content": content}
        if stored_calls:
            raw_msg["tool_calls"] = stored_calls
        result = ChatResult(
            content=content,
            tool_calls=tool_calls,
            finish_reason=data.get("done_reason"),
            usage=usage,
            raw_assistant_message=raw_msg,
        )
        # Reasoning is not kept in the conversation; its size is, so a run
        # shows whether the model was thinking and how much.
        result.thinking_chars = len(msg.get("thinking") or "") + len(thinking)
        return result
