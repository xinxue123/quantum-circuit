import numpy as np
import torch
from torch.distributions import Beta
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import VonMises, Bernoulli
from torch.special import i0, i1, i0e, i1e  # Modified Bessel Iν
import math
from torch_geometric.data import HeteroData
from pennylane import qchem
import pennylane as qml
# from pyscf import gto, scf
class RewardTracker:
    def __init__(self, alpha=0.25, eps=1e-8, use_pct=False):
        self.ema = None
        self.alpha = alpha
        self.eps = eps
        self.use_pct = use_pct

    def step(self, eval_returns):  # list/np.array of episode returns at current cycle
        import numpy as np
        Rt = float(np.median(eval_returns))  # 或 np.mean(eval_returns)
        if self.ema is None:
            self.ema = Rt
            return 0.0  # 首次无增量
        ema_prev = self.ema
        self.ema = self.alpha * Rt + (1 - self.alpha) * self.ema
        delta = (self.ema - ema_prev)
        if self.use_pct:
            delta = delta / (abs(ema_prev) + self.eps)
        return float(delta)

def log_i0(kappa: Tensor) -> Tensor:
    # log I0(κ) = log(i0e(κ)) + |κ|
    return torch.log(i0e(kappa)) + kappa.abs()
def _log_i0(kappa: Tensor) -> Tensor:
    # 稳定近似 log I0(κ)
    return torch.log(torch.special.i0e(kappa)) + kappa
def kappa_for_sigma(delta_rad: torch.Tensor, kappa_max: float = 2000.0) -> torch.Tensor:
    # κ ≈ 1/Δ^2，带上限
    return torch.clamp(1.0 / (delta_rad**2 + 1e-12), max=kappa_max)

def tau_to_hit_sigma(kappa_base: torch.Tensor, delta_rad: torch.Tensor, kappa_max: float = 2000.0) -> torch.Tensor:
    # 目标 κ_target / 当前 κ_base = 需要的温度 tau
    k_target = kappa_for_sigma(delta_rad, kappa_max)
    tau = torch.clamp(k_target / (kappa_base + 1e-12), min=1.0, max=10.0)  # 给个合理范围
    return tau

def _wrap_to_pi(theta: Tensor) -> Tensor:
    # wrap 到 [-π, π)
    return torch.remainder(theta + math.pi, 2*math.pi) - math.pi

class WrappedNormalAngleRLCompat:
    """
    全域单峰包裹高斯（[-π,π)），方向证据版。
    - 同侧：均值几乎不动；异侧：沿最短弧朝 0 点移动
    - 若 sign_label=None → 完全退回基础分布
    - log_prob 用自适应包裹窗口；采样=log_prob，一致可用于 RL
    """

    def __init__(
        self,
        mu_rad: Tensor,
        kappa_raw: Tensor,
        tau: float | Tensor = 1.0,
        kappa_max: float = 12000.0,
        eps: float = 1e-6,
        sign_logit_base: Tensor | None = None,
        sigma_override: Tensor | float | None = None,
        K_wrap_terms: int = 1,   # 兼容占位（实际采用自适应窗口）
    ):
        self.eps = float(eps)
        self.kappa_max = float(kappa_max)
        self.sign_logit_base = sign_logit_base

        self.mu0 = _wrap_to_pi(mu_rad)

        if sigma_override is not None:
            sigma = sigma_override
            if not torch.is_tensor(sigma):
                sigma = torch.tensor(sigma, dtype=self.mu0.dtype, device=self.mu0.device)
            self.sigma0 = sigma.expand_as(self.mu0)
        else:
            k_base = F.softplus(kappa_raw) + 1e-6
            k_eff  = torch.clamp(k_base * tau, max=self.kappa_max)
            self.sigma0 = (1.0 / (k_eff + 1e-12)).sqrt()

        self.sigma0 = self.sigma0.clamp(min=1e-6)

        # 门控可调参数
        self.beta   = 4.0
        self.w_same = 0.05
        self.w_opp  = 1.00

    def _effective_sign(self, sign_label):
        if sign_label is None:
            return torch.zeros_like(self.mu0)
        if not torch.is_tensor(sign_label):
            return torch.tensor(sign_label, dtype=self.mu0.dtype, device=self.mu0.device).expand_as(self.mu0)
        return sign_label

    # 自适应包裹 log-pdf（就近项窗口）
    def _log_wrapped_normal(self, theta: Tensor, mu: Tensor, sigma: Tensor) -> Tensor:
        base = -0.5 * torch.log(2 * torch.pi * (sigma ** 2))
        two_pi = 2.0 * math.pi
        k0 = torch.round((theta - mu) / two_pi)
        W = torch.clamp(torch.ceil((3.0 * sigma) / two_pi), min=0, max=3).to(dtype=torch.long)
        W_max = int(W.max().item()) if W.numel() > 0 else 0
        if W_max == 0:
            return base - 0.5 * ((theta - mu) ** 2) / (sigma ** 2)
        ks_rel = torch.arange(-W_max, W_max + 1, device=theta.device, dtype=theta.dtype)
        ks = k0.unsqueeze(0) + ks_rel.view(-1, *([1] * theta.dim()))
        shifts = mu + two_pi * ks
        z = -0.5 * ((theta - shifts) ** 2) / (sigma ** 2)
        return base + torch.logsumexp(z, dim=0)

    # 融合：同侧小动，异侧朝 0 点；σ 保持不变（稳）
    def _fuse_evidence(self, sign_label: Tensor | None, prior_strength: float, hard_eps: float | None,
                        alpha_for_sigma: float = 4.0):
        mu0, sig0 = self.mu0, self.sigma0

        s_eff = self._effective_sign(sign_label)
        if self.sign_logit_base is not None:
            s_eff = s_eff + torch.tanh(self.sign_logit_base)

        s     = torch.tanh(s_eff)
        dsign = torch.sign(s)
        smag  = torch.abs(s)

        if hard_eps is not None:
            he = float(hard_eps)
            nz = (dsign != 0)
            smag = torch.where(nz, torch.clamp(smag, min=1.0 - he), smag)

        u      = dsign * torch.sin(mu0)
        g_opp  = torch.sigmoid(-self.beta * u)
        w_shift= smag * (self.w_same * (1 - g_opp) + self.w_opp * g_opp)

        delta0  = _wrap_to_pi(0.0 - mu0)
        mu_star = _wrap_to_pi(mu0 + w_shift * delta0)
        sig_star= sig0  # 保持不变；如需在异侧放宽，可按需调整

        return mu_star, sig_star

    # 接口
    def sample(self, sign_label: Tensor | None = None, prior_strength: float = 8.0, hard_eps: float | None = None):
        mu_star, sig_star = self._fuse_evidence(sign_label, prior_strength, hard_eps)
        eps = torch.randn_like(mu_star) * sig_star
        return _wrap_to_pi(mu_star + eps)

    def log_prob(self, theta: Tensor, sign_label: Tensor | None = None, prior_strength: float = 8.0, hard_eps: float | None = None):
        theta = _wrap_to_pi(theta)
        mu_star, sig_star = self._fuse_evidence(sign_label, prior_strength, hard_eps)
        return self._log_wrapped_normal(theta, mu_star, sig_star)

    def entropy(self, sign_label: Tensor | None = None, prior_strength: float = 8.0, S: int = 64, hard_eps: float | None = None):
        mu_star, sig_star = self._fuse_evidence(sign_label, prior_strength, hard_eps)
        eps = torch.randn((S, *mu_star.shape), device=mu_star.device, dtype=mu_star.dtype) * sig_star
        theta = _wrap_to_pi(mu_star.unsqueeze(0) + eps)
        logp = self._log_wrapped_normal(theta, mu_star.unsqueeze(0), sig_star.unsqueeze(0))
        return (-logp).mean(0)

class VonMisesAngleWithEvidence:
    """
    单峰 von Mises（[-π,π)），方向证据版。
    - 证据只给方向 sign_label∈[-1,1]；强度由 prior_strength 控制
    - 同侧：均值几乎不动；异侧：沿最短弧朝 0 点移动（幅度与 |sign| 和 prior_strength 门控相关）
    - 采样与 log_prob 一致，适合 RL；若 sign_label=None → 完全退回基础分布
    """

    def __init__(
        self,
        mu_rad: Tensor,
        kappa_raw: Tensor,
        tau: float | Tensor = 2.0,
        kappa_max: float = 2000.0,
        eps: float = 1e-6,
        sign_logit_base: Tensor | None = None,
    ):
        self.eps = float(eps)
        self.kappa_max = float(kappa_max)
        self.sign_logit_base = sign_logit_base

        self.mu0 = _wrap_to_pi(mu_rad)
        kappa_base = F.softplus(kappa_raw) + 1e-6
        self.kappa = torch.clamp(kappa_base * tau, max=self.kappa_max)

        # 门控可调参数（同侧/异侧移动比例 & 斜率）
        self.beta   = 4.0   # 侧向门控斜率
        self.w_same = 0.05  # 同侧最大移动比例（0~1）
        self.w_opp  = 1.00  # 异侧最大移动比例（1=可直接到目标）

    # --- 将 None/标量 处理成与 mu0 同形、同设备的张量 ---
    def _effective_sign(self, sign_label):
        if sign_label is None:
            return torch.zeros_like(self.mu0)
        if not torch.is_tensor(sign_label):
            return torch.tensor(sign_label, dtype=self.mu0.dtype, device=self.mu0.device).expand_as(self.mu0)
        return sign_label

    # --- 方向证据融合：同侧小动，异侧朝 0 点移动；κ 保持不变（更稳）---
    def _fuse(self, sign_label: Tensor | None, prior_strength: float, hard_eps: float | None):
        mu0, k0 = self.mu0, self.kappa

        s_eff = self._effective_sign(sign_label)
        if self.sign_logit_base is not None:
            s_eff = s_eff + torch.tanh(self.sign_logit_base)

        s     = torch.tanh(s_eff)      # 连续强度 ∈[-1,1]
        dsign = torch.sign(s)          # {-1,0,+1} 方向
        smag  = torch.abs(s)           # [0,1]

        if hard_eps is not None:
            he = float(hard_eps)
            nz = (dsign != 0)
            smag = torch.where(nz, torch.clamp(smag, min=1.0 - he), smag)

        # 侧向门控：u>0 同侧，u<0 异侧（正区 sin>0，负区 sin<0）
        u      = dsign * torch.sin(mu0)
        g_opp  = torch.sigmoid(-self.beta * u)  # 同侧≈0，异侧≈1
        w_shift= smag * (self.w_same * (1 - g_opp) + self.w_opp * g_opp)

        # 目标中心：0 点；沿最短弧从 μ0 → 0 的位移
        delta0  = _wrap_to_pi(0.0 - mu0)
        mu_star = _wrap_to_pi(mu0 + w_shift * delta0)

        # 保持 κ 不变（训练更稳；如需，在异侧可轻微调节）
        k_star = k0
        return mu_star, k_star

    # --- 接口：采样 / log_prob / 熵 ---
    def sample(self, sign_label: Tensor | None = None, prior_strength: float = 8.0, hard_eps: float | None = None):
        mu_star, k_star = self._fuse(sign_label, prior_strength, hard_eps)
        return _wrap_to_pi(VonMises(mu_star, k_star).sample())

    def log_prob(self, theta: Tensor, sign_label: Tensor | None = None, prior_strength: float = 8.0, hard_eps: float | None = None):
        theta = _wrap_to_pi(theta)
        mu_star, k_star = self._fuse(sign_label, prior_strength, hard_eps)
        return k_star * torch.cos(theta - mu_star) - math.log(2*math.pi) - _log_i0(k_star)

    def entropy(self, sign_label: Tensor | None = None, prior_strength: float = 8.0, S: int = 64, hard_eps: float | None = None):
        samples = [self.sample(sign_label, prior_strength, hard_eps) for _ in range(S)]
        theta = torch.stack(samples, dim=0)
        logp  = self.log_prob(theta, sign_label, prior_strength, hard_eps)
        return (-logp).mean(0)
class WrappedNormalMixtureAngle:
    """
    ±μ 的包裹高斯混合（角度域 [-π,π)）。
    - 仅外部证据：w = σ(λ * sign_label)
    - 模型+外部证据：w = σ(sign_logit_base + λ * sign_label)
    半径控制：
      - 默认：σ ≈ 1 / sqrt( clamp(softplus(kappa_raw)*tau, max=kappa_max) )
      - 也可传 sigma_override 直接指定目标 σ（逐样本或标量）
    """
    def __init__(
        self,
        mu_rad: Tensor,                  # |μ|∈(ε, π-ε)
        kappa_raw: Tensor,               # 原始 κ
        tau: float | Tensor = 1.0,       # 温度，可逐样本
        kappa_max: float = 12000.0,       # 上限（固定），影响 σ 最小值
        eps: float = 1e-6,
        sign_logit_base: Tensor | None = None,   # 不传=仅外部证据
        sigma_override: Tensor | float = 0.02,  # 若给，则直接用它做 σ
        K_wrap_terms: int = 1            # log_prob 的包裹项数：1→{-2π,0,2π}，足够小σ
    ):
        self.eps = float(eps)
        self.kappa_max = float(kappa_max)
        self.sign_logit_base = sign_logit_base
        self.K = int(K_wrap_terms)

        # μ
        self.mu = mu_rad.clamp(self.eps, math.pi - self.eps)

        # 计算 σ
        if sigma_override is not None:
            sigma = sigma_override
            if not torch.is_tensor(sigma):
                sigma = torch.tensor(sigma, dtype=mu_rad.dtype, device=mu_rad.device)
            self.sigma = sigma.expand_as(self.mu)
        else:
            k_base = F.softplus(kappa_raw) + 1e-6
            k_eff  = torch.clamp(k_base * tau, max=self.kappa_max)
            self.sigma = (1.0 / (k_eff + 1e-12)).sqrt()

        # 数值守卫
        self.sigma = self.sigma.clamp(min=1e-6)

    # ---- 权重（log 形式）----
    def _log_mix_weights(self, sign_label: Tensor, prior_strength: float, hard_eps: float | None):
        s = sign_label.detach()
        if hard_eps is not None:
            w = torch.where(s > 0,
                            torch.tensor(1.0 - hard_eps, dtype=self.mu.dtype, device=self.mu.device),
                            torch.tensor(hard_eps,       dtype=self.mu.dtype, device=self.mu.device))
            w = w.clamp(1e-6, 1-1e-6)
            return torch.log(w), torch.log1p(-w)
        a = float(prior_strength) * s
        if self.sign_logit_base is not None:
            a = self.sign_logit_base + a
        # 稳定：直接 logsigmoid
        log_w   = F.logsigmoid(a)
        log_1mw = F.logsigmoid(-a)
        return log_w, log_1mw

    # ---- 单侧包裹高斯的 log-pdf（log-sum-exp 近似）----
    def _log_wrapped_normal(self, theta: Tensor, mu: Tensor, sigma: Tensor) -> Tensor:
        # 只取 k ∈ {-K,...,+K}，小 σ 时 K=1 即可（-2π, 0, +2π）
        # log N(θ | μ+2πk, σ^2) = -0.5*((θ-(μ+2πk))^2/σ^2) - 0.5*log(2πσ^2)
        base = -0.5*torch.log(2*torch.pi*(sigma**2))
        if self.K == 0:
            z = -0.5*((theta - mu)**2)/(sigma**2)
            return base + z
        # 堆叠 k 项做 logsumexp
        ks = torch.arange(-self.K, self.K+1, device=theta.device, dtype=theta.dtype).view(-1, *([1]*theta.dim()))
        shifts = mu + (2*math.pi)*ks
        z = -0.5*((theta - shifts)**2)/(sigma**2)  # shape: [2K+1, ...]
        return base + torch.logsumexp(z, dim=0)

    # ---- 采样（角度域）----
    def sample(self, sign_label: Tensor, prior_strength: float = 8.0, hard_eps: float | None = None) -> Tensor:
        # 混合权
        if hard_eps is not None:
            w = torch.where(sign_label > 0,
                            torch.tensor(1.0 - hard_eps, dtype=self.mu.dtype, device=self.mu.device),
                            torch.tensor(hard_eps,       dtype=self.mu.dtype, device=self.mu.device))
        else:
            a = float(prior_strength) * sign_label.detach()
            if self.sign_logit_base is not None:
                a = self.sign_logit_base + a
            w = torch.sigmoid(a).clamp(1e-6, 1-1e-6)
        # 选择 ±μ，再高斯采样后 wrap
        choose_pos = torch.bernoulli(w).bool()
        mu_side = torch.where(choose_pos, +self.mu, -self.mu)
        eps = torch.randn_like(self.mu) * self.sigma
        theta = _wrap_to_pi(mu_side + eps)
        return theta

    # ---- log_prob（角度域）----
    def log_prob(self, theta: Tensor, sign_label: Tensor, prior_strength: float = 8.0, hard_eps: float | None = None) -> Tensor:
        theta = _wrap_to_pi(theta)
        log_w, log_1mw = self._log_mix_weights(sign_label, prior_strength, hard_eps)
        log_f_pos = self._log_wrapped_normal(theta, +self.mu, self.sigma)
        log_f_neg = self._log_wrapped_normal(theta, -self.mu, self.sigma)
        out = torch.logaddexp(log_w + log_f_pos, log_1mw + log_f_neg)
        return torch.nan_to_num(out, neginf=-1e30, posinf=1e30)

    # ---- MC 熵（混合/包裹后无闭式）----
    def entropy(self, sign_label: Tensor, prior_strength: float = 8.0, S: int = 64, hard_eps: float | None = None) -> Tensor:
        thetas = []
        for _ in range(S):
            thetas.append(self.sample(sign_label, prior_strength, hard_eps))
        theta = torch.stack(thetas, dim=0)   # [S, B, 1]
        logp  = self.log_prob(theta, sign_label, prior_strength, hard_eps)
        H = (-logp).mean(dim=0)
        return torch.nan_to_num(H)
    
class VonMisesMixtureUnifiedAngle:
    """
    对称 ±μ 的 von Mises 混合；既支持角度域 [-π,π) 也支持折叠幅值域 (0,π)。
    混合权:
      - 仅外部证据:          w = σ( λ * sign_label )
      - 模型 + 外部证据:     w = σ( sign_logit_base + λ * sign_label )
    其中 sign_label ∈ {+1,-1}（也可实数强度 in [-1,1]），λ=prior_strength。
    """
    def __init__(
        self,
        mu_rad: Tensor,                   # 目标 |μ|，会夹到 (eps, π-eps)
        kappa_raw: Tensor,                # 原始 κ（内部 softplus + 温度）
        tau: float | Tensor = 1.0,        # 温度：κ_eff = softplus(κ_raw)*tau (可逐样本)
        kappa_max: float = 2000.0,        # 建议 1000~2000；更大时采样可能不稳
        eps: float = 1e-6,
        sign_logit_base: Tensor | None = None,  # 不传=仅外部证据
    ):
        self.eps = float(eps)
        self.kappa_max = float(kappa_max)
        self.sign_logit_base = sign_logit_base  # None → 仅证据

        # μ、κ 预处理
        mu = mu_rad.clamp(self.eps, math.pi - self.eps)
        kappa_base = F.softplus(kappa_raw) + 1e-6
        kappa = torch.clamp(kappa_base * tau, max=self.kappa_max)

        self.mu, self.kappa = mu, kappa
        # 仅供采样（log_prob 自己实现更稳）
        self.vm_pos = VonMises(+self.mu, self.kappa)
        self.vm_neg = VonMises(-self.mu, self.kappa)

    # ---------- 权重（log 形式）：软先验 / 硬门控 ----------
    def _log_mix_weights(self, sign_label: Tensor, prior_strength: float, hard_eps: float | None):
        s = sign_label.detach()
        if hard_eps is not None:
            w = torch.where(s > 0,
                            torch.tensor(1.0 - hard_eps, dtype=self.mu.dtype, device=self.mu.device),
                            torch.tensor(hard_eps,       dtype=self.mu.dtype, device=self.mu.device))
            return torch.log(w.clamp(1e-6,1-1e-6)), torch.log1p(-w.clamp(1e-6,1-1e-6))
        a = float(prior_strength) * s
        if self.sign_logit_base is not None:
            a = self.sign_logit_base + a
        log_w   = F.logsigmoid(a)     # log(sigmoid(a))
        log_1mw = F.logsigmoid(-a)    # log(1 - sigmoid(a))
        return log_w, log_1mw

    # ---------- 单 VM log-pdf（稳） ----------
    @staticmethod
    def _log_vm_pdf(theta: Tensor, mu: Tensor, kappa: Tensor) -> Tensor:
        return kappa * torch.cos(theta - mu) - math.log(2*math.pi) - log_i0(kappa)

    # ===================== 角度域 [-π,π) =====================
    def sample(self, sign_label: Tensor, prior_strength: float = 8.0, hard_eps: float | None = None) -> Tensor:
        # 组件选择
        if hard_eps is not None:
            w = torch.where(sign_label > 0,
                            torch.tensor(1.0 - hard_eps, dtype=self.mu.dtype, device=self.mu.device),
                            torch.tensor(hard_eps,       dtype=self.mu.dtype, device=self.mu.device))
        else:
            a = float(prior_strength) * sign_label.detach()
            if self.sign_logit_base is not None:
                a = self.sign_logit_base + a
            w = torch.sigmoid(a).clamp(1e-6, 1-1e-6)

        comp  = Bernoulli(w).sample()
        theta = torch.where(comp.bool(), self.vm_pos.sample(), self.vm_neg.sample())
        return _wrap_to_pi(theta)

    def log_prob(self, theta: Tensor, sign_label: Tensor, prior_strength: float = 8.0, hard_eps: float | None = None) -> Tensor:
        theta = _wrap_to_pi(theta)
        log_w, log_1mw = self._log_mix_weights(sign_label, prior_strength, hard_eps)
        log_f_pos = self._log_vm_pdf(theta, +self.mu, self.kappa)
        log_f_neg = self._log_vm_pdf(theta, -self.mu, self.kappa)
        out = torch.logaddexp(log_w + log_f_pos, log_1mw + log_f_neg)
        return torch.nan_to_num(out, neginf=-1e30, posinf=1e30)

    def entropy(self, sign_label: Tensor, prior_strength: float = 8.0, S: int = 64, hard_eps: float | None = None) -> Tensor:
        theta = self.sample_theta(sign_label, prior_strength, hard_eps)  # [B,1]
        theta = theta.unsqueeze(0).expand(S, *theta.shape)               # 重采样 S 次更稳可改：逐次采样
        logp  = self.log_prob_theta(theta, sign_label, prior_strength, hard_eps)
        return torch.nan_to_num((-logp).mean(dim=0))

    # ===================== 幅值域 (0,π)（可选） =====================
    def sample_magnitude(self, sign_label: Tensor, prior_strength: float = 8.0, hard_eps: float | None = None) -> Tensor:
        theta = self.sample_theta(sign_label, prior_strength, hard_eps)
        return theta.abs().clamp(self.eps, math.pi - self.eps)

    def log_prob_magnitude(self, m: Tensor, sign_label: Tensor, prior_strength: float = 8.0, hard_eps: float | None = None) -> Tensor:
        m = m.clamp(self.eps, math.pi - self.eps)
        log_w, log_1mw = self._log_mix_weights(sign_label, prior_strength, hard_eps)
        # 折叠：log[f(m|μ)+f(-m|μ)]
        log_f_pos_p = self._log_vm_pdf(m,  +self.mu, self.kappa)
        log_f_pos_n = self._log_vm_pdf(-m, +self.mu, self.kappa)
        log_f_neg_p = self._log_vm_pdf(m,  -self.mu, self.kappa)
        log_f_neg_n = self._log_vm_pdf(-m, -self.mu, self.kappa)
        log_g_pos = torch.logaddexp(log_f_pos_p, log_f_pos_n)
        log_g_neg = torch.logaddexp(log_f_neg_p, log_f_neg_n)
        out = torch.logaddexp(log_w + log_g_pos, log_1mw + log_g_neg)
        return torch.nan_to_num(out, neginf=-1e30, posinf=1e30)
class VonMisesMixtureWithSoftPrior:
    """
    对称双峰 von Mises 混合（±μ），混合权 w=σ(sign_logit_base + λ*sign_label)
    - 软先验：sign_label ∈ {+1, -1} 表示高置信“正/负”证据，λ 是先验强度（log-odds 尺度）
    - 角度域：θ ∈ [-π, π)
    - 折叠幅值域：m=|θ| ∈ [0, π]（use_fold=True）

    提供：
      sample(sign_label, prior_strength)  -> 采样 θ 或 m
      log_prob(x, sign_label, prior_strength) -> 对数概率（数值稳定的 log-sum-exp）
      entropy_mc(sign_label, prior_strength, S=64) -> MC 熵（混合/折叠后）
      entropy_vm() -> 单个 VM 的解析熵（监控 κ，用于参考）

    用法（最小示例）：
      dist = VonMisesMixtureWithSoftPrior(mu_pred, kappa_pred, sign_logit_base, use_fold=True, tau=1.5)
      a = dist.sample(sign_label, prior_strength=8.0)         # 采样动作
      logp = dist.log_prob(a, sign_label, prior_strength=8.0) # PPO/BC 都用它
      H = dist.entropy_mc(sign_label, prior_strength=8.0, S=64).mean()
    """

    def __init__(
        self,
        mu_rad: Tensor,            # 目标主模态 |μ| ∈ (0, π)
        kappa_raw: Tensor,         # 原始 κ 参数（会经 softplus 稳定化）
        sign_logit_base: Tensor,   # 模型输出的基础对数几率（未融合证据）
        use_fold: bool = False,    # True: 输出幅值 m=|θ| ∈ [0, π]；False: 输出 θ ∈ [-π, π)
        tau: float = 2.0,          # 温度：实际 κ ← τ * softplus(kappa_raw)
        kappa_min: float = 1e-6,
        kappa_max: float = 2000.0, # 大 κ 时数值更敏感，建议设个上限
        eps: float = 1e-6,
    ):
        self.eps = float(eps)
        self.use_fold = bool(use_fold)
        self.tau = float(tau)
        self.kappa_min = float(kappa_min)
        self.kappa_max = float(kappa_max)

        # 规范 μ 到 (0, π)
        self.mu = mu_rad.clamp(self.eps, math.pi - self.eps)

        # κ 稳定化 + 温度 + 上限
        kappa = torch.nn.functional.softplus(kappa_raw) + self.kappa_min
        kappa = torch.clamp(kappa * self.tau, max=self.kappa_max)
        self.kappa = kappa

        # 基础混合权对数几率（未融合证据）
        self.sign_logit_base = sign_logit_base

        # 两个对称模态
        self.vm_pos = VonMises(+self.mu, self.kappa)  # +μ
        self.vm_neg = VonMises(-self.mu, self.kappa)  # -μ

    # ----------- 工具：von Mises log-pdf -----------
    @staticmethod
    def _log_vm_pdf(x: Tensor, mu: Tensor, kappa: Tensor) -> Tensor:
        # log f_VM(x | μ, κ) = κ*cos(x-μ) - log(2π I0(κ))
        return kappa * torch.cos(x - mu) - torch.log(2 * torch.pi * log_i0(kappa))

    # ----------- 软先验融合（log-odds 相加） -----------
    def _mixed_weight(self, sign_label: Tensor, prior_strength: float) -> Tensor:
        """
        返回融合后的混合权 w ∈ (0,1)：
          w = σ( sign_logit_base + prior_strength * sign_label )
        其中 sign_label ∈ {+1, -1}，prior_strength（λ）越大，越接近单侧。
        """
        return torch.sigmoid(self.sign_logit_base + float(prior_strength) * sign_label)

    # ----------- 采样 -----------
    def sample(self, sign_label: Tensor, prior_strength: float = 8.0) -> Tensor:
        """
        若 use_fold=False：返回 θ ∈ [-π, π)
        若 use_fold=True ：返回 m=|θ| ∈ [0, π]
        """
        w = self._mixed_weight(sign_label, prior_strength).clamp(1e-6, 1 - 1e-6)
        comp = Bernoulli(w).sample()  # 采样选择哪个模态
        theta_pos = self.vm_pos.sample()
        theta_neg = self.vm_neg.sample()
        theta = torch.where(comp.bool(), theta_pos, theta_neg)  # [-π, π)
        if self.use_fold:
            return torch.abs(theta).clamp(self.eps, math.pi - self.eps)
        return theta

    # ----------- 对数概率 -----------
    def log_prob(self, x: Tensor, sign_label: Tensor, prior_strength: float = 8.0) -> Tensor:
        """
        角度域： log p(θ) = logsumexp( log w + log f(θ|+μ), log(1-w) + log f(θ|-μ) )
        幅值域： log g(m) = logsumexp( log w + log[f(m|+μ)+f(-m|+μ)], log(1-w)+log[f(m|-μ)+f(-m|-μ)] )
        内部和使用 log-sum-exp 稳定化。
        """
        w = self._mixed_weight(sign_label, prior_strength).clamp(1e-6, 1 - 1e-6)

        if not self.use_fold:
            theta = x
            log_f_pos = self._log_vm_pdf(theta, +self.mu, self.kappa)
            log_f_neg = self._log_vm_pdf(theta, -self.mu, self.kappa)
            return torch.logaddexp(torch.log(w) + log_f_pos, torch.log1p(-w) + log_f_neg)

        # 折叠幅值域
        m = x.clamp(self.eps, math.pi - self.eps)
        log_f_pos_p = self._log_vm_pdf(m,  +self.mu, self.kappa)
        log_f_pos_n = self._log_vm_pdf(-m, +self.mu, self.kappa)
        log_f_neg_p = self._log_vm_pdf(m,  -self.mu, self.kappa)
        log_f_neg_n = self._log_vm_pdf(-m, -self.mu, self.kappa)

        log_g_pos = torch.logaddexp(log_f_pos_p, log_f_pos_n)  # log[f(m|+μ)+f(-m|+μ)]
        log_g_neg = torch.logaddexp(log_f_neg_p, log_f_neg_n)  # log[f(m|-μ)+f(-m|-μ)]
        return torch.logaddexp(torch.log(w) + log_g_pos, torch.log1p(-w) + log_g_neg)

    # ----------- 熵（MC） -----------
    def entropy(self, sign_label: Tensor, prior_strength: float = 8.0, S: int = 64) -> Tensor:
        """
        混合（或折叠混合）的 Monte Carlo 熵：H = -E[log p(x)]。
        与 log_prob 完全一致，训练期稳定。
        """
        w = self._mixed_weight(sign_label, prior_strength).clamp(1e-6, 1 - 1e-6)
        comp = Bernoulli(w).sample((S,))     # [S, ...]
        theta_pos = self.vm_pos.sample((S,))
        theta_neg = self.vm_neg.sample((S,))
        theta = torch.where(comp.bool(), theta_pos, theta_neg)  # [S, ...]

        if self.use_fold:
            x = torch.abs(theta).clamp(self.eps, math.pi - self.eps)
        else:
            x = theta

        logp = self.log_prob(x, sign_label, prior_strength)    # 广播到 [S, ...]
        return (-logp).mean(dim=0)

    # ----------- 单个 VM 的解析熵（参考/监控） -----------
    def entropy_vm(self) -> Tensor:
        """
        单个 von Mises(μ,κ) 的熵（非混合/非折叠），用于监控 κ：
          H = log(2π I0(κ)) - κ * I1(κ)/I0(κ)
        """
        k = self.kappa
        return torch.log(2 * torch.pi * i0(k)) - k * (i1(k) / i0(k))
class LogSigmoidStretch(torch.nn.Module):
    def forward(self, x):
        # 限制输入为非负，避免 log(负数) 报错
        x = torch.relu(x)
        return torch.log1p(x) / (1 + torch.log1p(x))
class PowerTailSmooth(torch.nn.Module):
    r"""
    平滑起跳的 PowerTail 激活：
        f(x) = π * [ 1 - (1 + a*(p-1)*T(x))^(-1/(p-1)) ],  a>0, p>1
    其中 T(x) = [softplus(γ*(x - x0)) - ln 2] / γ  经 ReLU 截到非负
    - 取值域: [0, π]（数值上通过 clamp_max(π) 保证）
    - 形状: df/dx ∝ (1 - f/π)^p * σ(γ*(x - x0)) ，随 f 单调凸降 → 先快后慢
    - 起跳: 在 x≈x0 右侧，初始斜率 ~ (π * a / 2)（因为 softplus'(0)=0.5）

    参数:
        a (float): 控制起始斜率强度（越大越陡）。x≈x0+ 处初始斜率 ~ π*a/2
        p (float): >1；越大尾段越“慢”（先快后慢更明显）
        x0 (float): 起跳位置
        gamma (float): 平滑强度，越大越接近硬 ReLU 起跳
        clamp_top (bool): 是否数值上 clamp 到 π（默认 True）
    """
    def __init__(self, a: float = 0.8, p: float = 12.0, x0: float = 0.0,
                 gamma: float = 10.0, clamp_top: bool = True):
        super().__init__()
        assert a > 0.0 and p > 1.0 and gamma > 0.0
        self.a = float(a)
        self.p = float(p)
        self.x0 = float(x0)
        self.gamma = float(gamma)
        self.clamp_top = bool(clamp_top)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.gamma * (x - self.x0)
        # 平滑起跳: 使 T(x0)=0 且可导；并截断到非负
        t = (F.softplus(z) - math.log(2.0)) / self.gamma
        t = F.relu(t)
        one_plus = 1.0 + self.a * (self.p - 1.0) * t
        y = 1.0 - torch.pow(one_plus, -1.0 / (self.p - 1.0))  # ∈ [0,1)
        f = math.pi * y
        if self.clamp_top:
            f = torch.clamp_max(f, math.pi)  # 数值严守 ≤ π
        return f

    @staticmethod
    def a_from_init_slope(g0: float) -> float:
        """
        根据期望的“起跳处”初始斜率 g0 (单位: rad/输入单位) 反推 a。
        平滑起跳下初始斜率 ~ π*a/2  =>  a ≈ 2*g0/π
        """
        return 2.0 * g0 / math.pi
def wrap_angle(x):
    # wrap 到 (-pi, pi]
    return (x + math.pi) % (2*math.pi) - math.pi
class ReparameterizedBeta:
    def __init__(self, mu_rad: torch.Tensor, K: torch.Tensor, eps: float = 1e-8):
        # mu_rad 是“幅值弧度”，外部已保证 >=0
        mu_norm = (mu_rad / math.pi).clamp(min=eps, max=1.0 - eps)
        self.mu = mu_norm
        self.K  = torch.clamp(K, min=2.0 + eps)
        self.alpha = self.mu * self.K
        self.beta  = (1.0 - self.mu) * self.K
        self.dist  = Beta(self.alpha, self.beta)

    def sample(self, action_range: tuple = (0.0, math.pi)):
        z = self.dist.sample()              # [0,1]
        lo, hi = action_range               # (0, π)
        return lo + z * (hi - lo)           # 返回“幅值弧度”

    def log_prob(self, value_rad: torch.Tensor, action_range: tuple = (0.0, math.pi)):
        # value_rad 是“幅值弧度”（调用者负责 abs）
        lo, hi = action_range
        w = hi - lo                         # = π
        v = value_rad.clamp(lo + 1e-6, hi - 1e-6)
        x = ((v - lo) / (w + 1e-12)).clamp(1e-6, 1 - 1e-6)
        return self.dist.log_prob(x)        # 可选减去常数 log w
    def entropy(self):
        return self.dist.entropy()
class WrappedNormalSmallSigma:
    """
    大 κ 情况下 von Mises 的正态近似（σ = 1/sqrt(κ)）。
    采样、log_prob 都用 wrap 后的最短角差，避免周期问题。
    """
    def __init__(self, mu: torch.Tensor, kappa: torch.Tensor, eps: float = 1e-8):
        self.mu = mu
        self.kappa = torch.clamp(kappa, min=eps)
        self.sigma = torch.clamp(torch.rsqrt(self.kappa), min=1e-6)  # σ = 1/sqrt(κ)

    def sample(self, trust_radius: float = None):
        # 正态采样 + wrap
        eps = torch.randn_like(self.mu) * self.sigma
        theta = wrap_angle(self.mu + eps)
        if trust_radius is not None:
            # 以 μ 为中心做“信任域”裁剪（±τ）
            delta = wrap_angle(theta - self.mu)
            delta = torch.clamp(delta, -trust_radius, trust_radius)
            theta = wrap_angle(self.mu + delta)
        return theta

    def log_prob(self, theta: torch.Tensor):
        # 用最短角差的正态对数密度（σ<<π 时等价于 wrapped normal 的主峰）
        delta = wrap_angle(theta - self.mu)
        return -0.5 * (delta**2) / (self.sigma**2 + 1e-12) \
               - torch.log(self.sigma + 1e-12) \
               - 0.5 * math.log(2 * math.pi)

    def entropy(self, mode: str = "approx", n_mc: int = 256):
        """
        mode="approx": 0.5*log(2πeσ^2)  —— 快速且在 σ<<π 时很准（推荐）
        mode="mc": Monte Carlo 估计 -E[log p(θ)]，更稳但更慢
        """
        if mode == "approx":
            return 0.5 * torch.log(2 * math.pi * math.e * (self.sigma**2) + 1e-12)
        elif mode == "mc":
            with torch.no_grad():
                # 多次采样并 wrap，然后用同一个 log_prob 计算平均
                # 形状广播：在样本维度上取均值
                mu = self.mu.unsqueeze(0)
                sigma = self.sigma.unsqueeze(0)
                eps = torch.randn((n_mc,) + self.mu.shape, device=self.mu.device) * sigma
                theta = wrap_angle(mu + eps)
                lp = -0.5 * (wrap_angle(theta - mu)**2) / (sigma**2 + 1e-12) \
                     - torch.log(sigma + 1e-12) - 0.5 * math.log(2 * math.pi)
                return (-lp).mean(dim=0)
        else:
            raise ValueError("mode must be 'approx' or 'mc'")
class TauScheduler:
    """
    动态信任域半径 τ 的调度器。
    支持：cosine / exp / step，并可叠加 kappa 自适应下界。
    """
    def __init__(self,
                 tau_max: float = 0.01,          # 初始/最大全局 τ（如 0.05~0.10 rad）
                 tau_min: float = 0.0001,          # 最小 τ（如 0.003~0.01 rad）
                 total_steps: int = None,        # 训练总步数或总 cycle 数
                 mode: str = "cosine",    # "cosine" | "exp" | "step"
                 exp_gamma: float = 0.97, # 指数衰减系数（每步乘以）
                 step_milestones=(0.5, 0.75),  # 阶梯在总进度的比例
                 step_scales=(0.5, 0.25),      # 对应缩放比例
                 kappa_adapt: bool = True,     # 是否启用 κ 自适应下界
                 kappa_floor: float = 1e2,     # κ 下限（防 1/sqrt(κ) 过大）
                 sigma_mult: float = 0.5       # τ ≥ sigma_mult * (1/sqrt(κ))
                 ):
        assert tau_max > tau_min > 0
        self.tau_max = float(tau_max)
        self.tau_min = float(tau_min)
        self.total_steps = int(total_steps)
        self.mode = mode
        self.exp_gamma = float(exp_gamma)
        self.milestones = tuple(step_milestones)
        self.scales = tuple(step_scales)
        self.kappa_adapt = kappa_adapt
        self.kappa_floor = float(kappa_floor)
        self.sigma_mult = float(sigma_mult)

    def base_tau(self, step: int) -> float:
        """不考虑 κ 下界时的 τ 调度值。"""
        t = max(0, min(step, self.total_steps))
        if self.mode == "cosine":
            # 0→total: 从 tau_max 余弦退火到 tau_min
            cos_term = 0.5 * (1 + math.cos(math.pi * t / self.total_steps))
            return self.tau_min + (self.tau_max - self.tau_min) * cos_term

        elif self.mode == "exp":
            # 指数衰减：tau = tau_min + (tau_max - tau_min) * gamma^t
            val = self.tau_min + (self.tau_max - self.tau_min) * (self.exp_gamma ** t)
            return max(self.tau_min, min(self.tau_max, val))

        elif self.mode == "step":
            # 按进度分段缩放
            progress = t / max(1, self.total_steps)
            tau = self.tau_max
            for p, s in zip(self.milestones, self.scales):
                if progress >= p:
                    tau = max(self.tau_min, self.tau_max * s)
            return tau

        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def __call__(self, step: int, kappa: torch.Tensor | None = None) -> float:
        """
        返回当前步的 τ。若开启 kappa_adapt，会保证：
            τ >= sigma_mult * (1 / sqrt(max(kappa, kappa_floor)))
        这样可避免 τ 比“模型自身的随机尺度 σ”还小太多。
        """
        tau = self.base_tau(step)

        if self.kappa_adapt and (kappa is not None):
            with torch.no_grad():
                kappa_eff = torch.clamp(kappa, min=self.kappa_floor)
                sigma = torch.rsqrt(kappa_eff)      # σ ≈ 1/sqrt(κ)
                # 取 batch 的代表值：如 P95，避免被少数异常样本主导
                sigma_rep = torch.quantile(sigma.flatten(), q=0.95).item()
                tau_floor = self.sigma_mult * sigma_rep
            tau = max(tau, tau_floor)

        return float(tau)
class RunningMeanStdRew:
    """
    一个稳健的、在线计算均值和标准差的类。
    """
    def __init__(self, shape=()):
        self.n = 0
        self.mean = np.zeros(shape, dtype=np.float64)
        self.S = np.zeros(shape, dtype=np.float64)
        self.var = np.zeros(shape, dtype=np.float64)
        self.std = np.zeros(shape, dtype=np.float64)
 
    def update(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        self.n += 1
        if self.n == 1:
            self.mean = x
            # S, var, std 在 n=1 时保持为 0
        else:
            old_mean = self.mean.copy()
            self.mean = old_mean + (x - old_mean) / self.n
            self.S = self.S + (x - old_mean) * (x - self.mean)
            self.var = self.S / self.n
            self.std = np.sqrt(self.var)

class RewardScaling:
    """
    一个带有“预热”和“安全网”的、健壮的奖励缩放类。
    """
    def __init__(self, shape, gamma=0, warmup_steps=20, min_std=1e-6, target_std=1.0):
        self.shape = shape
        self.gamma = gamma
        self.running_ms = RunningMeanStdRew(shape=self.shape)
        self.R = np.zeros(self.shape, dtype=np.float64)
        
        # --- 关键超参数 ---
        self.warmup_steps = warmup_steps # 在开始缩放前需要收集的最小样本数
        self.min_std = min_std           # 用于防止除以零的安全标准差下限
        self.target_std=target_std

    def __call__(self, x: float) -> float:
        x_np = np.array([x], dtype=np.float64) # 确保是 numpy 数组

        # 1. 更新内部的折扣回报估计值
        self.R = self.gamma * self.R + x_np
        
        # 2. 用回报估计值更新统计模型
        self.running_ms.update(self.R)
        
        # 3. 只有在统计数据足够可靠时才进行缩放
        if self.running_ms.n < self.warmup_steps:
            # 在预热阶段，直接返回原始奖励 (或一个小的裁剪值)
            # return x # 返回原始值
            return np.clip(x, -1.0, 1.0) * self.target_std# 或者返回一个裁剪后的值，更安全
            
        else:
            # 预热结束后，使用安全的标准差进行缩放
            current_std = self.running_ms.std
            safe_std = np.maximum(current_std, self.min_std)
            
            scaled_x = x / safe_std * self.target_std
            return scaled_x[0] # 返回标量

    def reset(self):
        self.R = np.zeros(self.shape, dtype=np.float64)


class RunningMeanStd:
    # ... (RunningMeanStd class remains unchanged) ...
    def __init__(self, epsilon=1e-4, shape=()):
        self.mean = np.zeros(shape, 'float64')
        self.var = np.ones(shape, 'float64')
        self.count = epsilon
    def update(self, x):
        if x.ndim == 0: x = x.reshape(1,1)
        elif x.ndim == 1: x = x.reshape(1, -1)
        batch_mean, batch_var = np.mean(x, axis=0), np.var(x, axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count; m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        self.mean, self.var, self.count = new_mean, M2 / tot_count, tot_count
    def normalize(self, x, clip_obs=5.0):
        normalized_x = (x - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(normalized_x, -clip_obs, clip_obs) if clip_obs is not None else normalized_x
    
def vqe(symbols, positions):
    basis_set = "sto-3g"
    molecule = qchem.Molecule(symbols, positions, charge=0, mult=1, basis_name=basis_set)
    # print("激活的分子：",molecule.n_electrons,molecule.n_orbitals)
    electron = min(int(molecule.n_orbitals/2), 6)#len(num_electrons_in_fvas)
    if electron%2 != 0: electron += 1 # 确保是偶数
    orbitals = electron#len(orbital_indices_fvas)#molecule.n_orbitals
    num_electrons_in_fvas, orbital_indices_fvas = qml.qchem.active_space(
        electrons=molecule.n_electrons,         # 分子总电子数
        orbitals=molecule.n_orbitals,         # 分子总轨道数
        mult=molecule.mult,                   # 分子多重态
        active_electrons=electron,           # 请求 FVAS 电子数
        active_orbitals=orbitals            # 请求 FVAS 轨道数
    )

    # print("激活的分子：",molecule.n_electrons,molecule.n_orbitals,num_electrons_in_fvas,orbital_indices_fvas)
    # 2. 构建哈密顿量

    # print("开始构建哈密顿量")
    hamiltonian, qubits = qchem.molecular_hamiltonian(
        symbols,
        positions,
        active_electrons=electron,
        active_orbitals=orbitals,
        basis=basis_set#'sto-3g', '6-31g', '6-311g' and 'cc-pvdz'
    )
    hamiltonian_sentence = qml.pauli.pauli_sentence(hamiltonian)
    # with open("fr.pkl", 'wb') as f:
    #     pickle.dump(hamiltonian_sentence, f) 
    # with open("fr.pkl", 'rb') as f:
    #     loaded_ps = pickle.load(f)
    # 3. 构建量子设备
    dev = qml.device('default.qubit', wires=qubits)

    # 4. 构建 Hartree-Fock 初始态
    # print("开始构建 Hartree-Fock 初始态")
    hf_state = qchem.hf_state(electrons=electron, orbitals=qubits)
    # print("HF BasisState:", hf_state)
    # 5. 构建 UCCSD Ansatz
    singles, doubles = qchem.excitations(electron, qubits)  # 2电子，4轨道
    s_wires, d_wires = qml.qchem.excitations_to_wires(singles, doubles)
    def circuit(params, wires=None):
        # qml.BasisState(hf_state, wires=range(qubits))
        qml.UCCSD(params, wires=range(qubits), s_wires=s_wires, d_wires=d_wires,init_state=hf_state)

    # 6. 变分量子本征求解器
    @qml.qnode(dev)
    def cost_fn(params):
        circuit(params)
        return qml.expval(hamiltonian)

    # 7. 优化器与参数初始化
    plnp.random.seed(42)
    num_params = len(singles) + len(doubles)
    params = plnp.zeros(len(singles) + len(doubles))

    opt = qml.optimize.GradientDescentOptimizer(stepsize=0.05)
    max_iter = 40
    convergence = []

    for n in range(max_iter):
        params, energy = opt.step_and_cost(cost_fn, params)
        convergence.append(energy)
        # if n % 10 == 0:
            # print("params",params)
            # print(f"Step {n:3d} - Energy: {energy:.8f} Ha")

    print("\nFinal ground state energy:", energy, "Hartree")
def to_device(data, device="cuda:0"):
    if isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, torch.Tensor):
                data[key] = value.to(device)
            if isinstance(value, HeteroData):
                data[key] = value.to(device)
            # elif isinstance(value, np.ndarray):
            #     data[key] = torch.tensor(value, device=device)
    elif isinstance(data, list):
        for i in range(len(data)):
            for key, value in data[i].items():
                if isinstance(value, torch.Tensor):
                    data[i][key] = value.to(device)
                # elif isinstance(value, np.ndarray):
                #     data[key] = torch.tensor(value, device=device)
    return data

def to_device_(data, device):
    """
    递归地将数据结构中的所有 PyTorch 张量移动到指定的设备。

    Args:
        data: 要处理的数据，可以是张量、字典、列表或它们的任意嵌套组合。
        device (str or torch.device): 目标设备，例如 "cuda:0" 或 "cpu"。

    Returns:
        与输入数据结构相同的对象，但所有张量都已移动到目标设备。
    """
    # 基本情况 (Base Case): 如果是张量，直接移动
    if isinstance(data, torch.Tensor):
        return data.to(device)
    
    # 递归步骤 (Recursive Step): 如果是字典
    if isinstance(data, dict):
        # 使用字典推导式创建一个新的字典，其中每个值都经过了递归处理
        return {key: to_device(value, device) for key, value in data.items()}
    
    # 递归步骤 (Recursive Step): 如果是列表或元组
    if isinstance(data, (list, tuple)):
        # 使用列表/元组推导式创建一个新的列表/元组，其中每个元素都经过了递归处理
        # data.__class__ 会保留原始类型 (list 或 tuple)
        return data.__class__(to_device(item, device) for item in data)
    
    # 其他所有类型 (int, float, str, np.ndarray, etc.) 保持原样
    return data

def get_hamiltonian_with_pyscf(symbols, positions, charge=0, active_electrons=None, active_orbitals=None, basis='sto-3g'):
    """
    使用 PySCF 显式地进行 RHF 计算，并从中构建 PennyLane 哈密顿量。
    这是 qml.qchem.molecular_hamiltonian 的一个功能等效实现。

    Args:
        symbols (list[str]): 原子符号列表, e.g., ["Li", "H"]
        positions (np.ndarray): 原子坐标数组
        charge (int): 分子总电荷
        active_electrons (int): 活动空间中的电子数
        active_orbitals (int): 活动空间中的轨道数
        basis (str): 基组名称

    Returns:
        tuple: (PennyLane.Hamiltonian, int), 哈密顿量和 qubit 数量
    """
    # 1. 将 symbols 和 positions 格式化为 PySCF 可接受的字符串
    atom_string = ""
    for sym, pos in zip(symbols, positions):
        # pos 已经是 numpy 数组，可以直接格式化
        atom_string += f"{sym} {pos[0]} {pos[1]} {pos[2]}; "
    atom_string = atom_string.strip()

    # 2. 定义 PySCF 分子对象
    mol = gto.Mole()
    mol.atom = atom_string
    mol.basis = basis
    mol.charge = charge
    mol.build()

    # 3. 运行 Hartree-Fock 计算
    # .run() 会自动计算所有必要的积分
    mf = scf.RHF(mol).run()
    
    # 4. 从 PySCF 计算结果中提取核心哈密顿量和双电子积分
    # mf.get_hcore() -> 单电子积分 (动能 + 核吸引)
    # mol.intor('int2e') -> 双电子积分
    # 这两个是构建哈密顿量的基础
    h_core = mf.get_hcore()
    two_electron_integrals = mol.intor('int2e')
    
    # 5. 定义活动空间
    if active_electrons is None or active_orbitals is None:
        # 如果没有定义活动空间，则使用所有轨道
        active_space_indices = list(range(mol.nao_nr())) # nao_nr() -> number of atomic orbitals
    else:
        # 否则，选择费米能级附近的轨道作为活动空间
        homo_idx = mol.nelectron // 2 - 1
        start_orb = homo_idx - (active_electrons // 2) + 1
        end_orb = start_orb + active_orbitals
        active_space_indices = list(range(start_orb, end_orb))

    # 6. 使用 PennyLane 的底层工具，从积分构建哈密顿量
    # qml.qchem.active_space_integrals 会自动处理坐标变换和活动空间的选择
    one_body_integrals, two_body_integrals = qml.qchem.active_space_integrals(
        mol,
        h_core,
        two_electron_integrals,
        active_electrons=active_electrons,
        active_orbitals=active_orbitals
    )
    
    # qml.qchem.fermionic_hamiltonian 将费米子哈密顿量转换为 OpenFermion 对象
    fermionic_hamiltonian = qml.qchem.fermionic_hamiltonian(one_body_integrals, two_body_integrals)
    
    # qml.qchem.jordan_wigner 将费米子算符映射为泡利算符
    pauli_hamiltonian = qml.qchem.jordan_wigner(fermionic_hamiltonian)
    
    # 7. 将 OpenFermion 格式的哈密顿量转换为 PennyLane 格式
    # 这就是最终我们需要的结果
    hamiltonian = qml.import_operator(pauli_hamiltonian)
    num_qubits = len(hamiltonian.wires)

    return hamiltonian, num_qubits

def get_pyscf_data(symbols, positions, charge=0, active_electrons=None, active_orbitals=None, basis='sto-3g'):
    """
    使用 PySCF 运行 RHF 计算，并提取哈密顿量和活动空间的轨道能量。

    Returns:
        tuple: 
            - H (PennyLane.Hamiltonian): 活动空间的泡利哈密顿量。
            - num_qubits (int): 哈密顿量所需的 qubit 数量。
            - orbital_energies (dict): 一个字典，键是活动空间中的轨道索引(从0开始)，
                                     值是对应的轨道能量 (单位: Hartrees)。
    """
    # 1. 将 symbols 和 positions 格式化为 PySCF 可接受的字符串
    atom_string = "".join([f"{s} {p[0]} {p[1]} {p[2]}; " for s, p in zip(symbols, positions)])

    # 2. 定义并运行 PySCF 计算
    mol = gto.Mole(atom=atom_string, basis=basis, charge=charge).build()
    mf = scf.RHF(mol).run()
    
    print(f"\n--- PySCF RHF 计算完成 ---")
    print(f"HF Energy: {mf.e_tot:.6f} Hartrees")
    print(f"总轨道数: {mf.mo_coeff.shape[1]}")

    # 3. 使用 PennyLane 的高级接口直接构建哈密顿量 (它在后台做同样的事)
    #    这样做可以确保与 PennyLane 的生态系统完美兼容
    H, num_qubits = qml.qchem.molecular_hamiltonian(
        symbols,
        positions,
        basis=basis,
        active_electrons=active_electrons,
        active_orbitals=active_orbitals
    )
    print(f"构建的活动空间哈密顿量有 {num_qubits} 个 qubit。")

    # 4. 提取活动空间的轨道能量 (这是新增的关键部分)
    if active_electrons is None or active_orbitals is None:
        # 如果没有定义活动空间，返回所有轨道的能量
        active_orbital_energies_hartree = mf.mo_energy
    else:
        # 否则，精确计算出活动空间的轨道索引
        homo_idx = mol.nelectron // 2 - 1
        start_orb = homo_idx - (active_electrons // 2) + 1
        end_orb = start_orb + active_orbitals
        active_space_indices = list(range(start_orb, end_orb))
        
        print(f"活动空间在原始轨道中的索引: {active_space_indices}")
        active_orbital_energies_hartree = mf.mo_energy[active_space_indices]
    
    # 5. 将轨道能量整理成我们需要的字典格式
    #    键是活动空间内的新索引 (0, 1, 2, ...)，值是能量
    orbital_energies_dict = {i: energy for i, energy in enumerate(active_orbital_energies_hartree)}
    
    # 6. 返回所有需要的信息
    return H, num_qubits, orbital_energies_dict

def _freeze_tensor(x):
    import torch
    return x.detach().clone() if torch.is_tensor(x) else x

def freeze_graph(g):
    # 假设 g 有 .clone() 且包含 edge_attr_dict（PyG/Data 风格）
    g2 = g.clone()
    if hasattr(g2, "edge_attr_dict"):
        for k, v in list(g2.edge_attr_dict.items()):
            g2.edge_attr_dict[k] = _freeze_tensor(v)
    # 如还有 x, edge_index, etc. 也建议 clone
    for attr in ("x", "edge_index", "pos"):
        if hasattr(g2, attr):
            setattr(g2, attr, _freeze_tensor(getattr(g2, attr)))
    return g2

def freeze_qubit_state(qs):
    import copy
    qs2 = dict(qs)  # 浅复制字典键
    if "graph" in qs2 and qs2["graph"] is not None:
        qs2["graph"] = freeze_graph(qs2["graph"])
    # 其它张量字段也做 clone
    for k, v in list(qs2.items()):
        if k != "graph":
            qs2[k] = _freeze_tensor(v)
    return qs2

# ===== 截断高斯 log-prob：区间 [0, π]，按维求和 =====
def theta_logprob_trunc_gauss(
    theta: torch.Tensor,      # (..., D) ∈ [0, π]
    mu: torch.Tensor,         # (..., D)
    log_std: torch.Tensor,    # (..., D) 或可广播
    a: float = 0.0,
    b: float = math.pi,
    reduce: str = None,      # "sum"|"mean"|None
    log_std_bounds = (-5.0, 2.0),
    eps: float = 1e-12,
) -> torch.Tensor:
    # 限幅，避免 σ 过小/过大导致数值不稳
    if log_std_bounds is not None:
        log_std = torch.clamp(log_std, *log_std_bounds)

    std = torch.exp(log_std)
    z   = (theta - mu) / (std + 1e-8)                       # (..., D)

    # 标准正态
    norm0  = torch.distributions.Normal(0.0, 1.0)
    log_pdf = -0.5*z*z - 0.5*math.log(2.0*math.pi) - log_std  # (..., D)

    za = (a - mu) / (std + 1e-8)
    zb = (b - mu) / (std + 1e-8)
    cdf_b = norm0.cdf(zb)
    cdf_a = norm0.cdf(za)
    Z = torch.clamp(cdf_b - cdf_a, min=eps)                 # 归一化常数
    logprob = log_pdf - torch.log(Z)                        # (..., D)

    if reduce is None:
        return logprob
    return logprob.sum(dim=-1) if reduce == "sum" else logprob.mean(dim=-1)

# ===== θ 的 BC（只作用于角度；Huber 更稳）=====
def theta_bc_loss_bounded(
    mu: torch.Tensor,              # (T,B,D)
    theta_target: torch.Tensor,    # (T,B,D) 教师/正确角度（或执行动作 a[2]）
    mask: torch.Tensor,            # (T,B,1)
    kind: str = "huber",           # "huber"|"mse"
    huber_delta: float = 0.1       # ≈5.7°，可调
) -> torch.Tensor:
    m = mask.squeeze(-1)
    if not m.any():
        return torch.tensor(0.0, device=mu.device)
    diff = (theta_target - mu)[m]          # 非周期：直接差值
    if kind == "mse":
        return (diff**2).mean()
    # Huber
    abs_d = diff.abs()
    quad = torch.clamp(abs_d, max=huber_delta)
    lin  = abs_d - quad
    return (0.5 * quad**2 + huber_delta * lin).mean()

# ===== BC 系数衰减（余弦/线性/指数 可选）=====
def bc_coeff_schedule(
    step: int,
    total_steps: int,
    base: float = 0.1,       # 初始 λ_BC
    mode: str = "cosine",    # "cosine"|"linear"|"exp"
    warmup_frac: float = 0.0,
    final: float = 0.0,
    exp_gamma: float = 0.97
) -> float:
    T = max(total_steps, 1)
    w = int(T * warmup_frac)
    t = max(0, step - w)
    rem = max(1, T - w)
    if mode == "cosine":
        return float(final + 0.5*(base - final)*(1.0 + math.cos(math.pi * t / rem)))
    if mode == "linear":
        return float(base + (final - base) * (t / rem))
    if mode == "exp":
        return float(max(final, base * (exp_gamma ** t)))
    return float(base)
def von_mises_entropy_from_kappa(kappa: torch.Tensor) -> torch.Tensor:
    """
    Returns H for Von Mises(loc=·, concentration=kappa) per-sample.
    Works with any shape, expects kappa >= 0.
    """
    kappa = torch.clamp(F.softplus(kappa), min=1e-8)  # ensure non-negative & numerically safe
    # scaled Bessels for stability
    i0e = torch.special.i0e(kappa)  # = exp(-kappa) * I0(kappa)
    i1e = torch.special.i1e(kappa)  # = exp(-kappa) * I1(kappa)

    log_I0 = torch.log(i0e) + kappa           # log I0(kappa)
    I1_over_I0 = i1e / (i0e + 1e-16)          # I1/I0 (stable ratio)

    H = math.log(2*math.pi) + log_I0 - kappa * I1_over_I0
    return H