"""Memoryless single-frame deployment for the P2 + feedback residual prototype.

The dictionary contains independent feature/label rows in random order.
No demonstration timing, index, state history or previous match is retained.
The same clipped previous action already present in contract v2 is used.
"""
import numpy as np
from policy_io_v2 import Policy


class DifferenceFeedback:
    """Alternative 24-D state metric. Emphasize movement relative to base."""
    commands = staticmethod(Policy.commands)

    def __init__(self, base_folder, dictionary):
        self.base = Policy(base_folder)
        if self.base.sha256 != "76038ecbfe192c9d12a381d2cdc0e48baa3e01cf0c24aab1e8685b98b5a87690":
            raise ValueError("Use the original P2-500 deployment package.")
        with np.load(dictionary, allow_pickle=False) as model:
            self.bank = np.ascontiguousarray(model["bank"],dtype=np.float32)
            self.residual = np.ascontiguousarray(model["residual"],dtype=np.float32)
        if self.bank.shape != (7500,24) or self.residual.shape != (7500,12):
            raise ValueError("Unexpected dictionary shape.")
        self.bias = .5 * np.square(self.bank).sum(1)

    def match(self, obs, raw=None):
        if raw is None:
            raw=self.base.predict(obs)
        f=np.concatenate((obs[30:42]-raw, obs[18:30]))
        return int((self.bias-self.bank @ f).argmin())

    def predict(self, obs):
        raw=self.base.predict(obs)
        if obs[54] > 2.e-4:
            raw=raw+self.residual[self.match(obs,raw)]
        return raw
