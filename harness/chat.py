"""Minimal interactive chat: a vertical slice proving the runtime is not
coding-specific. No tools, no completion handshake - just conversation."""
import time

from .context import ContextMeter
from .runs import save_json


def run_chat(provider, *, model, system_prompt, input_fn=None, output_fn=None,
             checkpoint_path=None, extra_body=None, temperature=None,
             max_tokens=None, first_message=None, non_interactive=False,
             event_sink=None, num_ctx=None, resume_state=None):
    """Drive a conversation.

    first_message   - optional opening user turn (headless/UI one-shot mode)
    non_interactive - when True, end the session once queued messages are done
                      instead of waiting on stdin
    event_sink      - optional callable receiving structured events
    checkpoint_path - file, or list of files, the conversation is saved to
    resume_state    - checkpoint of an earlier chat to go on from
    Returns {"status","turns","usage","messages"}."""
    if input_fn is None:
        input_fn = input
    if output_fn is None:
        output_fn = print

    def emit(event):
        if event_sink is not None:
            try:
                event_sink(event)
            except Exception:
                pass

    history = [{"role": "system", "content": system_prompt}]
    meter = ContextMeter(num_ctx, max_tokens) if num_ctx else None
    options = {"num_ctx": int(num_ctx)} if num_ctx else {}
    usage = {}
    turns = 0
    if resume_state:
        history = list(resume_state["messages"])
        usage = dict(resume_state.get("usage") or {})
        turns = int(resume_state.get("turns") or 0)
    paths = ([checkpoint_path] if isinstance(checkpoint_path, str)
             else list(checkpoint_path or []))
    queue = [str(first_message)] if first_message else []

    def save(status):
        if not paths:
            return
        state = {
            "version": 2,
            "type": "chat",
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "status": status,
            "model": model,
            "provider": getattr(provider, "name", "?"),
            "turns": turns,
            "usage": dict(usage),
            "messages": history,
        }
        for path in paths:
            try:
                save_json(path, state)
            except OSError as exc:
                output_fn("[chat] checkpoint not saved: {}".format(exc))

    output_fn("[chat] type 'exit' (or Ctrl+C/Ctrl+Z) to end")
    save("running")
    try:
        while True:
            if queue:
                text = str(queue.pop(0)).strip()
            elif non_interactive:
                break
            else:
                try:
                    line = input_fn()
                except EOFError:
                    break
                text = (line or "").strip()
            if not text:
                continue
            if text.lower() in ("exit", "quit", ":q"):
                break
            history.append({"role": "user", "content": text})
            started = time.time()
            expected = meter.estimate(history) if meter else None
            result = provider.chat(
                model=model, messages=history, temperature=temperature,
                max_tokens=max_tokens, extra_body=extra_body, **options)
            elapsed = time.time() - started
            for key, value in (result.usage or {}).items():
                if isinstance(value, (int, float)):
                    usage[key] = usage.get(key, 0) + value
            model_used = getattr(result, "model_used", None) or model
            reply = (result.content or "").strip() or "(no content)"
            output_fn("\n[{} | {:.1f}s]\n{}\n".format(model_used, elapsed, reply))
            history.append({"role": "assistant",
                            "content": result.content or ""})
            turns += 1
            emit({"type": "llm_done", "turn": turns, "model": model_used,
                  "duration_ms": int(elapsed * 1000),
                  "prompt_tokens": (result.usage or {}).get("prompt_tokens")})
            emit({"type": "assistant_message", "turn": turns, "text": reply})
            if meter is not None:
                for warning in meter.observe(
                        expected, result.usage or {},
                        getattr(result, "finish_reason", None)):
                    output_fn("[context] WARNING: " + warning)
                    emit({"type": "context_warning", "turn": turns,
                          "message": warning, "num_ctx": int(num_ctx),
                          "prompt_tokens":
                              (result.usage or {}).get("prompt_tokens")})
            save("running")
        save("completed")
        return {"status": "completed", "turns": turns,
                "usage": usage, "messages": history}
    except KeyboardInterrupt:
        save("interrupted")
        return {"status": "interrupted", "turns": turns,
                "usage": usage, "messages": history}
