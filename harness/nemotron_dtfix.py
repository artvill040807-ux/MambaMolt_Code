"""Removes the lower bound on dt in the transformers NemotronH prefill.|vLLM and the original model do not clip dt. Clipping makes long-memory heads forget."""

import transformers.models.nemotron_h.modeling_nemotron_h as _M

if not getattr(_M.NemotronHMamba2Mixer, "_dtfix", False):
    _orig_init = _M.NemotronHMamba2Mixer.__init__

    def _init(self, config, *a, **k):
        _orig_init(self, config, *a, **k)
        tsl = getattr(config, "time_step_limit", (0.0, float("inf")))
        self.time_step_limit = (float(tsl[0]), float(tsl[1]))

    _M.NemotronHMamba2Mixer.__init__ = _init
    _M.NemotronHMamba2Mixer._dtfix = True
