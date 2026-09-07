"""Minimal interactive chat: a vertical slice proving the runtime is not
coding-specific. No tools, no completion handshake - just conversation."""
import json
import os
import time


def run_chat(provider, *, model, system_prompt, input_fn=None, output_fn=None,
             checkpoint_path=None, extra_body=None, temperature=None,
             max_tokens=None, first_message=None, non_interactive=False,
             event_sink=None):
    """Drive a conversation.

    first_message   - optional opening user turn (headless/UI one-shot mode)
    non_interactive - when True, end the session once queued messages are done
                      instead of waiting on stdin
    event_sink      - optional callable receiving structured events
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
    usage = {}
    turns = 0
    queue = [str(first_message)] if first_message else []

    def save(status):
        if not checkpoint_path:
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
        try:
            directory = os.path.dirname(checkpoint_path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            tmp = checkpoint_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(state, fh, ensure_ascii=False)
            os.replace(tmp, checkpoint_path)
        except OSError:
            pass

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
            result = provider.chat(
                model=model, messages=history, temperature=temperature,
                max_tokens=max_tokens, extra_body=extra_body)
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
            save("running")
        save("completed")
        return {"status": "completed", "turns": turns,
                "usage": usage, "messages": history}
    except KeyboardInterrupt:
        save("interrupted")
        return {"status": "interrupted", "turns": turns,
                "usage": usage, "messages": history}
