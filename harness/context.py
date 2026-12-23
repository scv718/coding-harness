"""Context-window accounting for models with a known, limited window.

Without a tokenizer the size of a prompt is estimated from its text and then
corrected by what the model reports having read, so the loop can compact in
time and say when a prompt no longer fit.
"""
import json


def estimate_tokens(text):
    """Upper-leaning token estimate: about three ASCII characters per token
    and one token per other character (Hangul, CJK and the like)."""
    if not text:
        return 0
    text = str(text)
    wide = len(text) - len(text.encode("ascii", "ignore"))
    return (len(text) - wide + 2) // 3 + wide


def message_tokens(message):
    total = estimate_tokens(message.get("content")) + 6
    for call in message.get("tool_calls") or []:
        fn = call.get("function") or {}
        total += estimate_tokens(fn.get("name")) + 8
        total += estimate_tokens(fn.get("arguments"))
    return total


def cut_to_tokens(text, cap):
    """Longest prefix of text whose estimate stays within cap tokens."""
    if estimate_tokens(text) <= cap:
        return text
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if estimate_tokens(text[:mid]) <= cap:
            low = mid
        else:
            high = mid - 1
    return text[:low]


class ContextMeter:
    """Budget and overflow checks for one conversation.

    num_ctx is the window in tokens. A quarter of it (or max_tokens, when
    given) is held back for the reply; compaction starts at 85% of the rest.
    """

    def __init__(self, num_ctx, max_tokens=None, tools=None):
        self.num_ctx = int(num_ctx)
        reserve = int(max_tokens) if max_tokens else max(1024, self.num_ctx // 4)
        reserve = min(reserve, self.num_ctx // 2)
        self.compact_tokens = max(256, int((self.num_ctx - reserve) * 0.85))
        self.result_tokens = max(128, self.compact_tokens // 4)
        self.set_tools(tools)
        # Reported prompt tokens / estimated ones, learned from each reply.
        self.ratio = 1.0

    def set_tools(self, tools):
        """The tool definitions go out with every request and count against
        the window; call again when the set offered to the model changes."""
        self.overhead = estimate_tokens(
            json.dumps(tools, ensure_ascii=False)) if tools else 0

    def size(self, messages):
        """Expected tokens of these messages alone."""
        return int(sum(message_tokens(m) for m in messages) * self.ratio)

    def estimate(self, messages):
        """Tokens a request carrying these messages is expected to use
        (the messages plus the tool definitions sent along)."""
        raw = self.overhead + sum(message_tokens(m) for m in messages)
        return int(raw * self.ratio)

    def result_cap(self):
        """What estimate_tokens may say of one tool result."""
        return int(self.result_tokens / self.ratio)

    def fit_result(self, text):
        """Cut one tool result so it cannot crowd out the rest of the window."""
        cap = self.result_cap()
        if estimate_tokens(text) <= cap:
            return text
        kept = cut_to_tokens(text, cap)
        return (kept + "\n...[cut to fit the model's context window: {} of {} "
                "chars shown. Read less at a time (offset/limit) or narrow "
                "the search.]".format(len(kept), len(text)))

    def observe(self, estimate, usage, finish_reason=None):
        """Compare a reply's reported usage with the estimate made for its
        request. Returns warnings; learns the ratio when nothing overflowed."""
        warnings = []
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens") or 0
        if isinstance(prompt, (int, float)) and prompt > 0:
            used = prompt + completion
            raw = max(1.0, estimate / self.ratio)
            observed = prompt / raw
            # A server that drops old messages reports only what was left, so
            # a low count does not clear an over-size estimate by itself.
            if estimate > self.num_ctx and (used >= self.num_ctx * 0.75
                                            or observed < 0.4):
                warnings.append(
                    "prompt was about {} tokens but num_ctx is {} (the model "
                    "read {}): the oldest part of the conversation was cut "
                    "off without an error".format(
                        estimate, self.num_ctx, int(prompt)))
            elif used >= self.num_ctx * 0.97:
                warnings.append(
                    "context window is full: {} prompt + {} reply tokens of "
                    "num_ctx {}; anything beyond it is dropped".format(
                        int(prompt), int(completion), self.num_ctx))
            else:
                self.ratio = min(2.0, max(0.4, observed))
        if finish_reason == "length":
            warnings.append("the reply stopped at its length limit "
                            "(max tokens or a full context window)")
        return warnings
