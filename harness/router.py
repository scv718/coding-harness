"""Model routing with ordered fallback across models on one provider."""
import sys
import time

from .providers import ProviderError


class AllModelsFailedError(ProviderError):
    def __init__(self, attempts):
        lines = ["all candidate models failed:"]
        for model, error in attempts:
            lines.append("  - {}: {}".format(model, str(error)[:300]))
        super().__init__("\n".join(lines))
        self.attempts = attempts


class ModelRouter:
    """Duck-types the provider.chat() interface across an ordered model list."""

    name = "model-router"

    def __init__(self, provider, models, log=None, per_model_retries=1):
        if not models:
            raise ProviderError("ModelRouter requires at least one model id")
        seen = set()
        self.models = []
        for m in models:
            if m and m not in seen:
                seen.add(m)
                self.models.append(m)
        self.provider = provider
        self.log = log or (lambda msg: None)
        self.per_model_retries = max(1, int(per_model_retries))

    @property
    def cfg(self):
        return self.provider.cfg

    def chat(self, *, model=None, messages, tools=None, temperature=None,
             max_tokens=None, extra_body=None):
        candidates = [model] + [m for m in self.models if m != model] \
            if model else list(self.models)
        candidates = [c for c in candidates if c]
        attempts = []
        for index, candidate in enumerate(candidates):
            for retry in range(self.per_model_retries):
                try:
                    result = self.provider.chat(
                        model=candidate, messages=messages, tools=tools,
                        temperature=temperature, max_tokens=max_tokens,
                        extra_body=extra_body)
                    try:
                        result.model_used = candidate
                    except AttributeError:
                        pass
                    return result
                except Exception as exc:
                    attempts.append((candidate, exc))
                    last_index = index < len(candidates) - 1
                    will_fallback = last_index or retry < self.per_model_retries - 1
                    self.log("  [router] {} failed: {}{}".format(
                        candidate, str(exc)[:200],
                        " -> falling back" if will_fallback else ""))
                    time.sleep(min(2.0, 0.5 * (retry + 1)))
        raise AllModelsFailedError(attempts)
