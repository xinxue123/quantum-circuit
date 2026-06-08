"""
Common utility classes shared across training scripts.
Extracted from src/model/utils.py to avoid heavy dependencies.
"""

from __future__ import annotations

import numpy as np
import torch


class RunningMeanStd:
    """Welford online algorithm for mean and variance (used for obs normalisation)."""

    def __init__(self, shape=(), epsilon: float = 1e-4):
        self.mean    = np.zeros(shape, dtype=np.float64)
        self.var     = np.ones(shape,  dtype=np.float64)
        self.count   = epsilon

    def update(self, x: np.ndarray):
        batch_mean  = np.mean(x, axis=0)
        batch_var   = np.var(x,  axis=0)
        batch_count = x.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean, batch_var, batch_count):
        delta       = batch_mean - self.mean
        tot_count   = self.count + batch_count
        new_mean    = self.mean + delta * batch_count / tot_count
        m_a         = self.var  * self.count
        m_b         = batch_var * batch_count
        M2          = m_a + m_b + delta**2 * self.count * batch_count / tot_count
        new_var     = M2 / tot_count
        self.mean   = new_mean
        self.var    = new_var
        self.count  = tot_count

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -clip, clip)


class RunningMeanStdRew:
    """Running statistics for reward normalisation."""

    def __init__(self, gamma: float = 0.99, epsilon: float = 1e-4):
        self.ret_rms = RunningMeanStd(shape=())
        self.gamma   = gamma
        self.ret     = 0.0

    def update(self, reward: float, done: bool) -> float:
        self.ret = self.ret * self.gamma + reward
        self.ret_rms.update(np.array([self.ret]))
        if done:
            self.ret = 0.0
        return reward / np.sqrt(self.ret_rms.var + 1e-8)


class RewardScaling:
    """Affine reward scaling (subtract mean, divide by std)."""

    def __init__(self, shape=(), gamma: float = 0.99):
        self.shape = shape
        self.gamma = gamma
        self.running_ms = RunningMeanStd(shape=shape)
        self.R = np.zeros(shape)

    def __call__(self, x: float) -> float:
        self.R = self.R * self.gamma + x
        self.running_ms.update(self.R)
        x_normed = x / (np.sqrt(self.running_ms.var) + 1e-8)
        return float(np.asarray(x_normed).flat[0])

    def reset(self):
        self.R = np.zeros(self.shape)
