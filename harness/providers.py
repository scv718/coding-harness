"""Model-provider abstraction plus an OpenRouter/OpenAI-compatible client."""
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request


class ProviderError(Exception):
    pass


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
    def __init__(self, call_id, name, arguments, parse_error=False):
        self.id = call_id
        self.name = name
        self.arguments = arguments
        self.parse_error = parse_error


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


PROVIDER_FACTORIES = {
    "openrouter": openrouter_config,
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
    cfg = factory(**kwargs)
    if overrides.get("base_url"):
        cfg.base_url = overrides["base_url"].rstrip("/")
    return OpenAICompatProvider(cfg)


class OpenAICompatProvider:
    """POSTs OpenAI chat-completions payloads; retries 429/5xx/network errors."""

    name = "openai-compatible"

    def __init__(self, config):
        self.cfg = config

    def chat(self, *, model, messages, tools=None, temperature=None,
             max_tokens=None, extra_body=None):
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
                delay *= 0.5 + random.random()
                print("[provider] HTTP {}; retrying in {:.1f}s "
                      "({}/{})".format(exc.status, delay, attempt,
                                       self.cfg.max_retries),
                      file=sys.stderr, flush=True)
                time.sleep(delay)

    def _post(self, body):
        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + self.cfg.api_key,
        }
        headers.update(self.cfg.extra_headers)
        req = urllib.request.Request(
            self.cfg.base_url + "/chat/completions", data=body,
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
            raise ProviderError(
                "provider returned no choices: {}".format(json.dumps(data)[:500]))
        choice = choices[0]
        msg = choice.get("message") or {}
        tool_calls = []
        for index, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments")
            parse_error = False
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    args = {}
                    parse_error = True
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}
                parse_error = True
            call_id = tc.get("id") or "call_{}".format(index)
            tool_calls.append(ToolCall(call_id, fn.get("name") or "",
                                       args, parse_error))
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
        return ChatResult(
            content=msg.get("content"),
            tool_calls=tool_calls,
            finish_reason=choice.get("finish_reason"),
            usage=usage,
            raw_assistant_message=raw_msg,
        )
