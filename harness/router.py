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
        self.overflow = any(getattr(error, "overflow", False)
                            for _, error in attempts)


class ModelRouter:
    """Duck-types the provider.chat() interface across an ordered model list."""

    name = "model-router"

    def __init__(self, provider, models, log=None, per_model_retries=1,
                 cooldown=300.0):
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
        self.cooldown = float(cooldown)
        self._failed_at = {}

    @property
    def cfg(self):
        return self.provider.cfg

    def _candidates(self, model):
        """Preferred order, with recently failed models moved to the back so a
        dead primary is not retried (and waited on) at every turn."""
        ordered = [model] + [m for m in self.models if m != model] \
            if model else list(self.models)
        ordered = [c for c in ordered if c]
        now = time.time()
        resting = [c for c in ordered
                   if now - self._failed_at.get(c, float("-inf")) < self.cooldown]
        return [c for c in ordered if c not in resting] + resting

    def chat(self, *, model=None, messages, tools=None, temperature=None,
             max_tokens=None, extra_body=None, **options):
        candidates = self._candidates(model)
        attempts = []
        for index, candidate in enumerate(candidates):
            for retry in range(self.per_model_retries):
                try:
                    result = self.provider.chat(
                        model=candidate, messages=messages, tools=tools,
                        temperature=temperature, max_tokens=max_tokens,
                        extra_body=extra_body, **options)
                    try:
                        result.model_used = candidate
                    except AttributeError:
                        pass
                    self._failed_at.pop(candidate, None)
                    return result
                except Exception as exc:
                    attempts.append((candidate, exc))
                    if not getattr(exc, "overflow", False):
                        self._failed_at[candidate] = time.time()
                    last_index = index < len(candidates) - 1
                    will_fallback = last_index or retry < self.per_model_retries - 1
                    self.log("  [router] {} failed: {}{}".format(
                        candidate, str(exc)[:200],
                        " -> falling back" if will_fallback else ""))
                    time.sleep(min(2.0, 0.5 * (retry + 1)))
        raise AllModelsFailedError(attempts)
