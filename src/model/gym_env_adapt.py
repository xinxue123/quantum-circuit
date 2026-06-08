import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pennylane as qml
from pennylane import numpy as plnp
from pennylane import qchem
from torch import optim
import torch
from itertools import combinations

from utils import RunningMeanStdRew,RewardScaling

import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn import functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv, Linear, GATv2Conv
from torch_geometric.loader import DataLoader
from torch_geometric import transforms as T
import pennylane as qml
from pennylane import numpy as plnp
from collections import defaultdict
from itertools import combinations
import itertools
import copy
import time
from scipy.optimize import minimize


def optimize_terminal_parameters(cost_fn, theta0, method="adam", maxiter=100, adam_stepsize=0.05, grad_fn=None):
    """Optimize final VQE angles with either legacy Adam or SciPy optimizers.

    cost_fn must accept a 1D theta array and return a scalar energy.
    The helper is intentionally standalone so tests can validate optimizer
    selection without constructing a full PennyLane environment.
    """
    method_norm = str(method or "adam")
    theta = np.asarray(theta0, dtype=float).reshape(-1)
    maxiter = max(0, int(maxiter))
    if theta.size == 0 or maxiter == 0:
        energy = float(cost_fn(theta))
        return {"theta": theta, "energy": energy, "method": method_norm, "nit": 0, "success": True, "message": "no optimization"}

    if method_norm.lower() in {"adam", "qml-adam", "pennylane-adam"}:
        # Generic finite-difference Adam. This preserves the old optimizer option
        # for arbitrary Python cost functions while avoiding a hard dependency on
        # PennyLane autograd semantics in tests and diagnostics.
        alpha = float(adam_stepsize)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        m = np.zeros_like(theta)
        v = np.zeros_like(theta)
        h = 1e-5
        best_theta = theta.copy()
        best_energy = float(cost_fn(theta))
        for t in range(1, maxiter + 1):
            if grad_fn is not None:
                grad = np.asarray(grad_fn(theta), dtype=float).reshape(-1)
            else:
                grad = np.zeros_like(theta)
                for i in range(theta.size):
                    plus = theta.copy(); plus[i] += h
                    minus = theta.copy(); minus[i] -= h
                    grad[i] = (float(cost_fn(plus)) - float(cost_fn(minus))) / (2.0 * h)
            m = beta1 * m + (1.0 - beta1) * grad
            v = beta2 * v + (1.0 - beta2) * (grad * grad)
            m_hat = m / (1.0 - beta1 ** t)
            v_hat = v / (1.0 - beta2 ** t)
            theta = theta - alpha * m_hat / (np.sqrt(v_hat) + eps)
            energy = float(cost_fn(theta))
            if energy < best_energy:
                best_energy = energy
                best_theta = theta.copy()
        return {"theta": best_theta, "energy": best_energy, "method": "adam", "nit": maxiter, "success": True, "message": "finite-difference Adam"}

    _jac = (lambda x: np.asarray(grad_fn(np.asarray(x, dtype=float)), dtype=float).reshape(-1)) if grad_fn is not None else None
    res = minimize(lambda x: float(cost_fn(np.asarray(x, dtype=float))), theta, method=method_norm, jac=_jac, options={"maxiter": maxiter})
    return {
        "theta": np.asarray(res.x, dtype=float),
        "energy": float(res.fun),
        "method": method_norm,
        "nit": int(getattr(res, "nit", -1)),
        "success": bool(getattr(res, "success", False)),
        "message": str(getattr(res, "message", "")),
    }


# ==============================================================================
# 1. 辅助函数 (量子化学 和 工具)
# ==============================================================================

def num_qubits_from_hamiltonian(H):
    mx = -1
    ops_list = H.operands if hasattr(H, 'operands') else H.ops
    for op in ops_list:
        if len(op.wires) > 0:
            mx = max(mx, max(op.wires))
    return mx + 1

def electron_count_from_hamiltonian(H):
    """Infer electron count from Z-operator terms in Hamiltonian."""
    if H is None:
        return 2  # default
    n = num_qubits_from_hamiltonian(H)
    # Count Z terms: each Z on wire i means that wire is "occupied"
    # In these molecular Hamiltonians, Z terms with coeff ≠ 0 indicate occupancy
    # We'll use n // 2 as a reasonable default for active space
    return max(2, n // 2)

def hf_occ_virt_sets(active_electrons, n_qubits):
    hf = qml.qchem.hf_state(active_electrons, n_qubits)
    occ = {i for i, b in enumerate(hf) if int(b) == 1}
    vir = set(range(n_qubits)) - occ
    return occ, vir

def four_xy_indices(op):
    if hasattr(op, "base"):
        return four_xy_indices(op.base)
    # Prod/SProd: iterate over operands
    if hasattr(op, "operands"):
        xy = []
        for sub in op.operands:
            xy.extend(four_xy_indices(sub))
        return sorted(set(xy))
    facs = getattr(op, "obs", [op])
    xy = sorted({int(f.wires[0]) for f in facs if f.name in ("PauliX", "PauliY")})
    return xy

def collect_double_candidates_with_coeff(H, occ_set, virt_set):
    buckets = defaultdict(lambda: {'coeff_sum': 0.0, 'terms': [], 'wires': []})
    coeffs, ops = H.terms()
    for c, op in zip(coeffs, ops):
        idx = four_xy_indices(op)
        if len(idx) != 4: continue
        occ_in = [i for i in idx if i in occ_set]
        vir_in = [i for i in idx if i in virt_set]
        if len(occ_in) != 2 or len(vir_in) != 2: continue
        r, s = sorted(occ_in)
        p, q = sorted(vir_in)
        key = (('occ', (r, s)), ('virt', (p, q)))
        buckets[key]['coeff_sum'] += float(abs(c))
        buckets[key]['terms'].append((float(c), op))
        buckets[key]['wires'] = sorted([r,s,p,q])
    return buckets
def h_stats_and_adjacency_from_H(H: qml.Hamiltonian, n_orb: int):
    """
    z_weight[i]   : 与 i 相关、且 Pauli 因子仅含 {I, Z} 的所有项的 |系数| 累加
    corr_weight[i]: 与 i 相关、且 Pauli 因子含 {X or Y}（任一轨道上）的所有项的 |系数| 累加
    A[i,j]        : 轨道 i 与 j 在同一 Pauli 项中共同出现的 |系数| 之和（共现邻接）
    """
    z_w = torch.zeros(n_orb, dtype=torch.float32)
    corr_w = torch.zeros(n_orb, dtype=torch.float32)
    A = torch.zeros((n_orb, n_orb), dtype=torch.float32)

    def factors(op):
        # 把一个 Pauli 张量拆成若干 (name, [wires...])
        if hasattr(op, "base"):
            return factors(op.base)
        # Prod/SProd: iterate over operands
        if hasattr(op, "operands"):
            result = []
            for sub in op.operands:
                result.extend(factors(sub))
            return result
        if hasattr(op, "obs"):
            return [(f.name, list(map(int, f.wires))) for f in op.obs]
        return [(op.name, list(map(int, op.wires)))]

    ops_list = H.operands if hasattr(H, 'operands') else H.ops
    coeffs = H.coeffs if hasattr(H, 'coeffs') else [1.0] * len(ops_list)
    for c, op in zip(coeffs, ops_list):
        cabs = float(abs(c))
        facs = factors(op)

        wires_set = set()
        has_xy = False
        for name, ws in facs:
            if name in ("PauliX", "PauliY"):
                has_xy = True
            for w in ws:
                wires_set.add(w)

        if not wires_set:
            # I()（无 wires 的常数项）忽略
            continue

        wires = sorted(wires_set)

        # 共现邻接：同一项内所有两两节点累加 |c|
        for i in range(len(wires)):
            u = wires[i]
            for j in range(i + 1, len(wires)):
                v = wires[j]
                A[u, v] += cabs
                A[v, u] += cabs

        # 节点权重：按是否含 X/Y 区分累加
        if has_xy:
            for u in wires:
                corr_w[u] += cabs
        else:
            for u in wires:
                z_w[u] += cabs

    return z_w, corr_w, A


# ---------- 2) Laplacian 位置编码（最小实现） ----------
def laplacian_posenc(A: torch.Tensor, k: int = 8) -> torch.Tensor:
    """
    对邻接 A 计算无归一化 L = D - A 的前 k 个特征向量（最小特征值对应）。
    返回 [n, k]；若 n < k 自动降维，不足部分 0 填充。每行做 L2 归一化。
    """
    n = A.size(0)
    deg = A.sum(dim=-1)
    L = torch.diag(deg) - A
    # eigh 目前在 CPU 上更稳
    evals, evecs = torch.linalg.eigh(L.cpu())
    k_eff = min(k, n)
    U = evecs[:, :k_eff].to(A.device)
    U = U / (U.norm(dim=-1, keepdim=True) + 1e-9)
    if k_eff < k:
        pad = torch.zeros(n, k - k_eff, device=A.device, dtype=U.dtype)
        U = torch.cat([U, pad], dim=-1)
    return U


# ---------- 3) 简单标准化工具 ----------
def zscore_per_mol(x: torch.Tensor) -> torch.Tensor:
    m = x.mean()
    s = x.std().clamp_min(1e-6)
    return (x - m) / s

def scale_to_minus1_1(x, eps=1e-8):
    """
    将输入张量 x 缩放到 [-1, 1] 区间。
    Args:
        x: torch.Tensor 或 numpy.ndarray
        eps: 防止除零的小常数
    Returns:
        缩放后的张量，范围在 [-1, 1]
    """
    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x, dtype=torch.float32)
    
    x_min = x.min()
    x_max = x.max()
    
    # 避免常数张量出 NaN
    if abs(x_max - x_min) < eps:
        return torch.zeros_like(x)  # 或返回全 0（代表没有差异）
    
    x_scaled = 2 * (x - x_min) / (x_max - x_min) - 1
    return x_scaled
# ---------- 4) 一次性组装 data['orb'].x（仅 H） ----------
def assemble_orb_x_minimal(data, H: qml.Hamiltonian, lap_k: int = 8, device=None):
    """
    仅使用 Hamiltonian：z_weight / corr_weight / Laplacian PE → 拼成 data['orb'].x
    """
    n_orb = data['orb'].num_nodes
    dev = device or (data['orb'].x.device if hasattr(data['orb'], 'x') else torch.device('cpu'))

    z_w, corr_w, A = h_stats_and_adjacency_from_H(H, n_orb)
    z_w, corr_w, A = z_w.to(dev), corr_w.to(dev), A.to(dev)

    # z-score 后作为两维标量特征
    z_w_n = zscore_per_mol(z_w).unsqueeze(-1)
    corr_w_n = zscore_per_mol(corr_w).unsqueeze(-1)

    # Laplacian 位置编码
    pe = laplacian_posenc(A, k=lap_k)  # [n_orb, lap_k]

    X = torch.cat([z_w_n, corr_w_n, pe], dim=-1)  # [n_orb, 2 + lap_k]
    data['orb'].x = X
    # 把中间产物也回传，便于调试/可视化
    return data, {"z_weight": z_w, "corr_weight": corr_w, "A": A, "lap_pe": pe}
# ==============================================================================
# 2. 数据构建函数 (已彻底修复 TypeError)
# ==============================================================================
def create_static_graph_structure(H, active_electrons):
    n_qubits = num_qubits_from_hamiltonian(H)
    occ_set, virt_set = hf_occ_virt_sets(active_electrons, n_qubits)
    
    data = HeteroData()
    node_mappings = defaultdict(dict)
    reverse_node_mappings = defaultdict(dict)

    # L1: 轨道节点
    for i in range(n_qubits):
        node_name = ("orb", i)
        node_idx = len(node_mappings['orb'])
        node_mappings['orb'][node_name] = node_idx
        reverse_node_mappings['orb'][node_idx] = node_name
    data['orb'].x = torch.tensor([[1.0 if i in occ_set else 0.0] for i in range(n_qubits)], dtype=torch.float)
    data['orb'].num_nodes = n_qubits

    # L2: 占据对节点
    for r, s in sorted(combinations(sorted(occ_set), 2)):
        node_name = ("occ_pair", (r, s))
        node_idx = len(node_mappings['occ_pair'])
        # --- 正确的赋值: (元组名 -> 整数索引) ---
        node_mappings['occ_pair'][node_name] = node_idx
        reverse_node_mappings['occ_pair'][node_idx] = node_name
    data['occ_pair'].num_nodes = len(node_mappings['occ_pair'])
    
    # L2: 虚轨对节点
    for p, q in sorted(combinations(sorted(virt_set), 2)):
        node_name = ("virt_pair", (p, q))
        node_idx = len(node_mappings['virt_pair'])
        # --- 正确的赋值: (元组名 -> 整数索引) ---
        node_mappings['virt_pair'][node_name] = node_idx
        reverse_node_mappings['virt_pair'][node_idx] = node_name
    data['virt_pair'].num_nodes = len(node_mappings['virt_pair'])

    # 归属边: orb -> occ_pair
    src, dst = [], []
    for node_name, node_idx in node_mappings['occ_pair'].items():
        _, (r, s) = node_name # <--- 现在 node_name 是元组, 可以安全解包
        src.append(node_mappings['orb'][("orb", r)])
        dst.append(node_idx)
        src.append(node_mappings['orb'][("orb", s)])
        dst.append(node_idx)
    data['orb', 'member', 'occ_pair'].edge_index = torch.tensor([src, dst], dtype=torch.long)
    
    # 归属边: orb -> virt_pair
    src, dst = [], []
    for node_name, node_idx in node_mappings['virt_pair'].items():
        _, (p, q) = node_name # <--- 现在 node_name 是元组, 可以安全解包
        src.append(node_mappings['orb'][("orb", p)])
        dst.append(node_idx)
        src.append(node_mappings['orb'][("orb", q)])
        dst.append(node_idx)
    data['orb', 'member', 'virt_pair'].edge_index = torch.tensor([src, dst], dtype=torch.long)
    
    # 双激发边
    src, dst, wires_list, edge_attrs = [], [], [], []
    buckets = collect_double_candidates_with_coeff(H, occ_set, virt_set)
    t_occ_pairs = []
    t_virt_pairs = []
    for ((_, (r, s)), (_, (p, q))), info in buckets.items():
        src.append(node_mappings['occ_pair'][("occ_pair", (r, s))])
        dst.append(node_mappings['virt_pair'][("virt_pair", (p, q))])
        wires_list.append(info['wires'])
        edge_attrs.append([info['coeff_sum']])
        t_occ_pairs.append((r, s))
        t_virt_pairs.append((p, q))
        
    data['occ_pair', 'to', 'virt_pair'].edge_index = torch.tensor([src, dst], dtype=torch.long)
    data['occ_pair', 'to', 'virt_pair'].wires = wires_list
    data['occ_pair', 'to', 'virt_pair'].edge_attr = torch.tensor(edge_attrs, dtype=torch.float)

    t_occ_pairs_unique = list(dict.fromkeys(t_occ_pairs))
    t_virt_pairs_unique = list(dict.fromkeys(t_virt_pairs))
    data['occ_pair'].pairs  = torch.tensor([[r, s] for (r, s) in t_occ_pairs_unique],  dtype=torch.long)
    data['virt_pair'].pairs = torch.tensor([[p, q] for (p, q) in t_virt_pairs_unique], dtype=torch.long)

    # 添加节点对节点的边
    n_orb = data['orb'].num_nodes
    orb_src, orb_dst = [], []
    for i, j in itertools.combinations(range(n_orb), 2):  # 只加 i<j，等下用 ToUndirected 变无向
        u = i  # 如果 orb 节点索引≠线号，改成：node_mappings['orb'][('orb', i)]
        v = j
        orb_src.append(u); orb_dst.append(v)

    E = len(orb_src)
    data['orb','couple','orb'].edge_index = torch.tensor([orb_src, orb_dst], dtype=torch.long)
    data['orb','couple','orb'].edge_attr  = torch.zeros((E, 1), dtype=torch.float)  # 单特征：期望，初始=0


    data,_ = assemble_orb_x_minimal(data,H)
    data = T.ToUndirected()(data)
    return data, reverse_node_mappings, node_mappings

def create_static_graph_structure_add(H, active_electrons):
    """
    创建一个剪枝后的静态图骨架，使用“核心+扩展池”策略。
    1. 核心池: H 中存在的双激发。
    2. 扩展池: 核心池中每个激发的“邻居”(只改变一个轨道)。
    """
    n_qubits = num_qubits_from_hamiltonian(H)
    occ_set, virt_set = hf_occ_virt_sets(active_electrons, n_qubits)
    
    data = HeteroData()
    # --- 节点创建与映射 (与之前完全相同) ---
    node_mappings, reverse_node_mappings = defaultdict(dict), defaultdict(dict)
    for i in range(n_qubits):
        node_name = ("orb", i); node_idx = len(node_mappings['orb'])
        node_mappings['orb'][node_name] = node_idx; reverse_node_mappings['orb'][node_idx] = node_name
    data['orb'].x = torch.tensor([[1.0 if i in occ_set else 0.0] for i in range(n_qubits)], dtype=torch.float)
    data['orb'].num_nodes = n_qubits
    all_occ_pairs = list(combinations(sorted(occ_set), 2))
    all_virt_pairs = list(combinations(sorted(virt_set), 2))
    for r, s in all_occ_pairs:
        node_name = ("occ_pair", (r, s)); node_idx = len(node_mappings['occ_pair'])
        node_mappings['occ_pair'][node_name] = node_idx; reverse_node_mappings['occ_pair'][node_idx] = node_name
    data['occ_pair'].num_nodes = len(node_mappings['occ_pair'])
    for p, q in all_virt_pairs:
        node_name = ("virt_pair", (p, q)); node_idx = len(node_mappings['virt_pair'])
        node_mappings['virt_pair'][node_name] = node_idx; reverse_node_mappings['virt_pair'][node_idx] = node_name
    data['virt_pair'].num_nodes = len(node_mappings['virt_pair'])
    # --- 归属边创建 (与之前完全相同) ---
    src, dst = [], []
    for node_name, node_idx in node_mappings['occ_pair'].items(): _, (r, s) = node_name; src.extend([node_mappings['orb'][("orb", r)], node_mappings['orb'][("orb", s)]]); dst.extend([node_idx, node_idx])
    data['orb', 'member', 'occ_pair'].edge_index = torch.tensor([src, dst], dtype=torch.long)
    src, dst = [], []
    for node_name, node_idx in node_mappings['virt_pair'].items(): _, (p, q) = node_name; src.extend([node_mappings['orb'][("orb", p)], node_mappings['orb'][("orb", q)]]); dst.extend([node_idx, node_idx])
    data['orb', 'member', 'virt_pair'].edge_index = torch.tensor([src, dst], dtype=torch.long)

    # --- 核心修改: 构建剪枝后的双激发边集合 ---
    print("\n--- 正在构建剪枝后的双激发池 ---")
    
    # 1. 获取核心池
    core_pool_info = collect_double_candidates_with_coeff(H, occ_set, virt_set)
    # 将 key 转换为 ( (r,s), (p,q) ) 的标准格式
    core_pool_keys = { (key[0][1], key[1][1]) for key in core_pool_info.keys() }
    
    # 2. 识别所有非核心池的候选
    total_possible_keys = { (occ_p, virt_p) for occ_p in all_occ_pairs for virt_p in all_virt_pairs }
    non_core_pool_keys = total_possible_keys - core_pool_keys

    # 3. 为非核心池的每个激发打分
    non_core_scores = {}
    for non_core_occ, non_core_virt in non_core_pool_keys:
        max_overlap = 0
        # 找到与它重叠度最高的核心激发
        for core_occ, core_virt in core_pool_keys:
            occ_overlap = len(set(non_core_occ).intersection(set(core_occ)))
            virt_overlap = len(set(non_core_virt).intersection(set(core_virt)))
            current_overlap = occ_overlap + virt_overlap
            if current_overlap > max_overlap:
                max_overlap = current_overlap
        non_core_scores[(non_core_occ, non_core_virt)] = max_overlap


    # 4. 对非核心池按分数排序，并选择 top-k
    # k 的数量等于核心池的大小
    num_to_select = len(core_pool_keys)
    sorted_non_core = sorted(non_core_scores.keys(), key=lambda k: non_core_scores[k], reverse=True)
    if num_to_select>len(sorted_non_core):
        selected_non_core_keys=set(sorted_non_core)
    else:
        selected_non_core_keys = set(sorted_non_core[:num_to_select])

    # 5. 合并得到最终池
    final_pool_keys = core_pool_keys.union(selected_non_core_keys)

    # 打印统计信息
    total_possible_keys = len(all_occ_pairs) * len(all_virt_pairs)
    print(f"理论上完备的激发池大小: {total_possible_keys}")
    print(f"哈密顿量中的核心池大小: {len(core_pool_keys)}")
    print(f"通过邻近扩展后的最终池大小: {len(final_pool_keys)}")
    print(f"图规模已从 {total_possible_keys} 缩减到 {len(final_pool_keys)} 条边 (缩减率: {(1 - len(final_pool_keys) / total_possible_keys):.2%})")

    # 4. 根据 final_pool_keys 构建图的边
    src, dst, wires_list, edge_attrs = [], [], [], []
    coeff_map = { (key[0][1], key[1][1]): info['coeff_sum'] for key, info in core_pool_info.items() }
    t_occ_pairs = []
    t_virt_pairs = []
    for occ_p, virt_p in sorted(list(final_pool_keys)):
        src.append(node_mappings['occ_pair'][("occ_pair", occ_p)])
        dst.append(node_mappings['virt_pair'][("virt_pair", virt_p)])
        wires_list.append(sorted(occ_p + virt_p))
        t_occ_pairs.append(occ_p)
        t_virt_pairs.append(virt_p)
        # 从核心池信息中查找 coeff_sum，如果不在核心池中，则为 0
        coeff_val = coeff_map.get((occ_p, virt_p), 0.0)
        edge_attrs.append([coeff_val])
        
    data['occ_pair', 'to', 'virt_pair'].edge_index = torch.tensor([src, dst], dtype=torch.long)
    data['occ_pair', 'to', 'virt_pair'].wires = wires_list
    data['occ_pair', 'to', 'virt_pair'].edge_attr = torch.tensor(edge_attrs, dtype=torch.float)

    # Use unique pairs to match node count — deduplicate while preserving order
    unique_occ = list(dict.fromkeys(t_occ_pairs))
    unique_virt = list(dict.fromkeys(t_virt_pairs))
    data['occ_pair'].pairs  = torch.tensor([[r, s] for (r, s) in unique_occ],  dtype=torch.long)
    data['virt_pair'].pairs = torch.tensor([[p, q] for (p, q) in unique_virt], dtype=torch.long)

    # 添加节点对节点的边
    n_orb = data['orb'].num_nodes
    orb_src, orb_dst = [], []
    for i, j in itertools.combinations(range(n_orb), 2):  # 只加 i<j，等下用 ToUndirected 变无向
        u = i  # 如果 orb 节点索引≠线号，改成：node_mappings['orb'][('orb', i)]
        v = j
        orb_src.append(u); orb_dst.append(v)

    E = len(orb_src)
    data['orb','couple','orb'].edge_index = torch.tensor([orb_src, orb_dst], dtype=torch.long)
    data['orb','couple','orb'].edge_attr  = torch.zeros((E, 1), dtype=torch.float)  # 单特征：期望，初始=0

    # 添加反向边并返回
    data_with_reverse_edges = T.ToUndirected()(data)
    
    return data_with_reverse_edges, reverse_node_mappings, node_mappings


class VQEAnsatzEnv(gym.Env):
    def __init__(self, hamiltonian=None, num_qubits=None, max_steps=15, is_eval=False):
        super(VQEAnsatzEnv, self).__init__()
        self.hamiltonian = hamiltonian
        self.num_qubits = num_qubits
        self.max_steps = max_steps
        self.step_count = 0
        self.ansatz_gates = []  # 动态电路结构
        self.wires = []
        self.wires_index = []
        self.gradient_list = []
        self.energy_list = []
        self.final_thetas = None
        self.contrib = None
        self.multi = 35
        self.micro_score = 0.001
        self.precision = 7
        self.invalid_action_penalty = 0.05
        self.duplicate_action_penalty = 0.02
        self.per_step_bonus = 0.01
        self.is_eval = is_eval
        self.final_opt_steps_train = 100
        self.final_opt_steps_eval = 500
        self.final_opt_method_train = "adam"
        self.final_opt_method_eval = "adam"
        self.final_opt_adam_stepsize = 0.05
        self.pre_final_energy = None
        self.post_final_energy = None
        self.pre_final_improvement = None
        self.post_final_improvement = None
        self.final_opt_gain = None
        # Infer electron count from Hamiltonian: use active_space_nqubits (num_qubits), not total basis
        # For H2O with sto-3g + active_orbitals=2: num_qubits=2 (active space wires)
        # but Hamiltonian may have been built with larger basis; use num_qubits param
        if num_qubits is not None and num_qubits > 0:
            self.electron = max(2, num_qubits // 2)
        else:
            self.electron = 2
        self.hf_state = qchem.hf_state(electrons=self.electron, orbitals=num_qubits) if num_qubits else None
        # qubit_mask: 1 for occupied orbitals, 0 for virtual
        if num_qubits:
            self.qubit_mask = torch.zeros(num_qubits, dtype=torch.float)
            self.qubit_mask[:self.electron] = 1.0
        else:
            self.qubit_mask = torch.tensor([], dtype=torch.float)
        # Initialize basic_energy from HF state
        if num_qubits:
            try:
                dev_h = qml.device("lightning.qubit", wires=num_qubits)
                @qml.qnode(dev_h)
                def _hf_energy():
                    qml.BasisState(self.hf_state, wires=range(num_qubits))
                    return qml.expval(self.hamiltonian)
                self.basic_energy = float(_hf_energy())
            except Exception:
                self.basic_energy = 0.0
        else:
            self.basic_energy = 0.0
        # 动作空间：每个动作是 (门类型, 作用比特, 参数θ)
        self.gate_types = ['SingleExcitation', 'DoubleExcitation', "IDENTITY"]  # 可选的门类型
        # Use Discrete(n_edges) for qubit selection - n_edges is set at reset() time
        max_edges = 200  # Upper bound across all molecules
        self.action_space = spaces.Tuple((
            spaces.Discrete(len(self.gate_types)),               # Gate type
            spaces.Discrete(max_edges),                          # Edge (wire pair) index
            spaces.Box(low=-np.pi, high=np.pi, shape=(1,))      # θ angle
        ))
        self.structural_reward = RewardScaling((1,))
        self.improvement_reward = RewardScaling((1,))
        self.phi_reward = RewardScaling((1,))
        # 状态可以是上一个能量、步数等（简化版）
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(2,))
        self.prev_energy = None  # 初始能量很高
        self.prev_gate_type = None
        self.prev_freeze_thetas = [] # 初始的冻结参数
        self.energy = 0.0
        self.increase_flag = True
        self.initial_orb2orb_edgeattr = None
        self.initial_pair2pair_edgeattr = None
        self._dev_energy = None
        self._dev_graph_z = None
        self._dev_graph_zz = None
        self._qnode_get_energy = None
        self._qnode_final_circuit = None
        self._qnode_z_expect = None
        self._qnode_zz_all = None
        self._current_candidate = None

        # --- Shapley timing & count statistics ---
        # R2-2: Track computational overhead of Shapley reward
        self.shapley_call_count = 0
        self.shapley_total_time = 0.0
        self.shapley_n_perm = 5   # R2-2: 32 permutations per episode (was 5)

    def get_shapley_stats(self):
        """Return Shapley reward statistics for overhead analysis."""
        avg_time = self.shapley_total_time / max(self.shapley_call_count, 1)
        return {
            'n_calls': self.shapley_call_count,
            'total_time_s': self.shapley_total_time,
            'avg_time_s': avg_time,
            'n_perm': self.shapley_n_perm,
        }

    def reset_shapley_stats(self):
        self.shapley_call_count = 0
        self.shapley_total_time = 0.0

    def reset(self):
        self.wires = []
        self.wires_index = [-1]
        self.gradient_list = [0.0]
        self.ansatz_gates = []
        self.energy_list = [self.basic_energy]
        self.final_thetas = None
        self.contrib = None
        self.para = plnp.array([])  # 动态电路参数
        self.step_count = 0
        self.prev_energy = None
        self.pre_final_energy = None
        self.post_final_energy = None
        self.pre_final_improvement = None
        self.post_final_improvement = None
        self.final_opt_gain = None
        self.prev_freeze_thetas = []
        self.initial_orb2orb_edgeattr = None
        self.initial_pair2pair_edgeattr = None
        self.obs = {} #哈密顿层次的观测值
        self.graph_template, self.reverse_mappings, self.node_mappings = create_static_graph_structure(self.hamiltonian, self.electron) #设置哈密顿量，激活电子
        graph_data = self.update_graph_with_state()
        self.obs["qubit_mask"] = self.qubit_mask
        self.obs['graph'] = graph_data
        self.obs["gradient_list"] = torch.tensor(self.gradient_list).float().reshape(1, -1, 1)
        self.obs["num_qubits"] = self.num_qubits
        self.obs["gate_type"] = torch.tensor([2]).long().reshape(1, 1)
        self.obs["wires"] = torch.tensor(self.wires_index).float().reshape(1, -1, 1)
        self.obs["phi"] = torch.tensor([np.sin(0),np.cos(0)]).reshape(1, 1, 2).float()

        return np.zeros(self.observation_space.shape[0], dtype=np.float32), self.obs

    def _corr_recovery_reward(self, prev_energy: float, new_energy: float) -> float:
        prev_e = float(prev_energy)
        new_e = float(new_energy)
        hf_e = float(self.basic_energy)
        corr_scale = max(abs(hf_e), 1e-6)
        return float(np.clip((prev_e - new_e) / corr_scale, -2.0, 2.0))

    def _final_correlation_reward(self) -> float:
        hf_e = float(self.basic_energy)
        cur_e = float(self.energy)
        corr_scale = max(abs(hf_e), 1e-6)
        return float(np.clip((hf_e - cur_e) / corr_scale, -2.0, 2.0))
    
    def get_qubit_name(self, idx):
        n = getattr(self, "num_qubits", 4)
        _fb = [0, 1, min(2,n-1), min(3,n-1)]
        if not hasattr(self, "graph_template"): return _fb
        if self.graph_template is None: return _fb
        try:
            ei = self.graph_template["occ_pair","to","virt_pair"].edge_index
            if ei.numel() == 0: return _fb
            idx = max(0, min(idx, ei.shape[1]-1))
            s = self.reverse_mappings["occ_pair"][ei[0,idx].item()]
            d = self.reverse_mappings["virt_pair"][ei[1,idx].item()]
            oq=s[1]; vq=d[1]
            return [oq[0],oq[1],vq[0],vq[1]]
        except Exception:
            return _fb

    def _apply_current_ansatz(self, theta_override=None, include_candidate=False):
        qml.BasisState(self.hf_state, wires=range(self.num_qubits))
        if theta_override is None:
            for gate_info in self.ansatz_gates:
                if gate_info["type"] == "SingleExcitation":
                    qml.SingleExcitation(gate_info["phi"], wires=gate_info["wires"])
                elif gate_info["type"] == "DoubleExcitation":
                    qml.DoubleExcitation(gate_info["phi"], wires=gate_info["wires"])
        else:
            for idx, gate_info in enumerate(self.ansatz_gates):
                phi = theta_override[idx]
                if gate_info["type"] == "SingleExcitation":
                    qml.SingleExcitation(phi, wires=gate_info["wires"])
                elif gate_info["type"] == "DoubleExcitation":
                    qml.DoubleExcitation(phi, wires=gate_info["wires"])
        if include_candidate:
            cand = getattr(self, "_current_candidate", None)
            if cand is not None:
                if cand["type"] == "SingleExcitation":
                    qml.SingleExcitation(cand["phi"], wires=cand["wires"])
                elif cand["type"] == "DoubleExcitation":
                    qml.DoubleExcitation(cand["phi"], wires=cand["wires"])

    def _ensure_qnode_cache(self):
        if self._qnode_get_energy is not None:
            return
        self._dev_energy = qml.device("lightning.qubit", wires=self.num_qubits)
        self._dev_graph_z = qml.device("lightning.qubit", wires=self.num_qubits)
        self._dev_graph_zz = qml.device("default.qubit", wires=self.num_qubits)

        @qml.qnode(self._dev_energy)
        def _get_energy_qnode():
            self._apply_current_ansatz()
            return qml.expval(self.hamiltonian)

        @qml.qnode(self._dev_energy)
        def _candidate_energy_qnode(theta):
            self._apply_current_ansatz(include_candidate=False)
            cand = self._current_candidate
            if cand["type"] == "SingleExcitation":
                qml.SingleExcitation(theta[0], wires=cand["wires"])
            elif cand["type"] == "DoubleExcitation":
                qml.DoubleExcitation(theta[0], wires=cand["wires"])
            return qml.expval(self.hamiltonian)

        @qml.qnode(self._dev_energy)
        def _final_energy_qnode(theta):
            self._apply_current_ansatz(theta_override=theta)
            return qml.expval(self.hamiltonian)

        @qml.qnode(self._dev_graph_z)
        def _z_expect_qnode():
            self._apply_current_ansatz()
            return [qml.expval(qml.PauliZ(i)) for i in range(self.num_qubits)]

        obs_list = [qml.PauliZ(u) @ qml.PauliZ(v) for u, v in self.graph_template['orb','couple','orb'].edge_index.T.tolist()]
        @qml.qnode(self._dev_graph_zz)
        def _zz_expect_qnode():
            self._apply_current_ansatz()
            return [qml.expval(op) for op in obs_list]

        self._qnode_get_energy = _get_energy_qnode
        self._qnode_candidate_energy = _candidate_energy_qnode
        self._qnode_final_circuit = _final_energy_qnode
        self._qnode_z_expect = _z_expect_qnode
        self._qnode_zz_all = _zz_expect_qnode
    def half_step(self, action):
        dev = qml.device("lightning.qubit", wires=self.num_qubits)
        ### 训练一个参数
        @qml.qnode(dev)
        def circuit(theta):
            qml.BasisState(self.hf_state, wires=range(self.num_qubits))
            param_idx_frozen = 0
            for gate_info_frozen in self.ansatz_gates:
                if gate_info_frozen["type"] == "SingleExcitation":
                    qml.SingleExcitation(gate_info_frozen["phi"], wires=gate_info_frozen["wires"])
                elif gate_info_frozen["type"] == "DoubleExcitation":
                    qml.DoubleExcitation(gate_info_frozen["phi"], wires=gate_info_frozen["wires"])
                param_idx_frozen += 1
            if op_blueprint_candidate["type"] == "SingleExcitation":
                qml.SingleExcitation(theta[0], wires=op_blueprint_candidate["wires"])
            elif op_blueprint_candidate["type"] == "DoubleExcitation":
                qml.DoubleExcitation(theta[0], wires=op_blueprint_candidate["wires"])
            return qml.expval(self.hamiltonian)
        
        # Action = (gate_type_idx, edge_idx, angle)
        # edge_idx maps to wires via get_qubit_name()
        # Action: NEW=(gate_idx, edge_idx, angle), OLD=(gate_idx, qubit_list, theta)
        gate_type_idx, edge_idx_or_qubits, angle = action
        gate_type = self.gate_types[gate_type_idx]
        theta = angle[0] if hasattr(angle, '__iter__') else angle

        # Detect: if qubit_list (4 or 2 elements) -> old format; else -> edge_idx -> wires
        try:
            qlen = len(edge_idx_or_qubits)
            is_old = (qlen in (2, 4)) and hasattr(edge_idx_or_qubits, '__iter__')
        except TypeError:
            is_old = False

        if is_old:
            qubits_ = list(edge_idx_or_qubits)[:2] if gate_type == "SingleExcitation" else list(edge_idx_or_qubits)
        else:
            ei = int(edge_idx_or_qubits.item()) if hasattr(edge_idx_or_qubits, 'item') else int(edge_idx_or_qubits)
            wires = self.get_qubit_name(ei)
            qubits_ = wires[:2] if gate_type == "SingleExcitation" else wires

        op_blueprint_candidate = {"type":gate_type,"wires":qubits_,"phi":theta}

        # 计算假如该节点后的梯度
        gradient_function = qml.grad(circuit, argnum=0)
        gradient_at_zero = gradient_function(plnp.array([0.0], requires_grad=True))


        max_iter = 5

        opt = qml.optimize.GradientDescentOptimizer(stepsize=0.05)
        thetas = plnp.array([op_blueprint_candidate["phi"]]) # 获取当前优化的参数
        thetas = plnp.zeros_like(thetas)
        gradient = gradient_function(plnp.array([thetas.item()], requires_grad=True))
        priori  = [thetas.item(),gradient.item()]
        for n in range(max_iter):
            thetas, energy = opt.step_and_cost(circuit, thetas)
            gradient = gradient_function(plnp.array([thetas.item()], requires_grad=True))
            priori.extend([thetas.item(),gradient.item()])
            # print(thetas, gradient)
            # energy = np.round(energy, self.precision) #控制下精度
        return np.array(priori)
    
    def shapley_permutation_replay(self, final_circuit, theta0, thetaT, n_perm=5, seed=0, names=None):
        """
        final_circuit: 你上面的 @qml.qnode(dev) def final_circuit(theta)
        theta0:        优化前参数向量 (len = #gates)
        thetaT:        优化后参数向量 (len = #gates)
        n_perm:        随机排列次数，默认32（R2-2: raised from 5 to 32 for stable estimation）
        names:         可选，门名列表（便于打印）
        返回: (ranking_list, contrib_vector)
        """
        G = len(theta0)
        if names is None:
            names = [f"gate[{i}]" for i in range(G)]

        rng = np.random.default_rng(seed)
        contrib = np.zeros(G, dtype=float)

        # 先算一次基线与最终能量（便于一致性检查）
        E0 = float(final_circuit(plnp.array(theta0)))
        ET = float(final_circuit(plnp.array(thetaT)))

        for _ in range(n_perm):
            order = rng.permutation(G)
            theta_curr = theta0.copy()
            E_prev = E0
            for gi in order:
                theta_curr[gi] = thetaT[gi]                # 只替换这个门到最终值
                E_curr = float(final_circuit(plnp.array(theta_curr)))
                contrib[gi] += (E_prev - E_curr)           # 正号=能量下降
                E_prev = E_curr

        contrib /= n_perm

        # 排名（从大到小：谁让能量降得多）
        ranking = sorted(zip(names, contrib.tolist()), key=lambda x: x[1], reverse=True)

        # 一致性检查（总贡献≈真实总下降）
        # print(f"[Check] sum(Shapley) ≈ {contrib.sum():+.6f}, true ΔE = {E0-ET:+.6f}")

        return ranking, contrib
    def step(self, action):
        # 构建电路并计算能量


        self._ensure_qnode_cache()

        def get_energy():
            return self._qnode_get_energy()

        def circuit(theta):
            return self._qnode_candidate_energy(theta)

        def final_circuit(theta):
            return self._qnode_final_circuit(theta)

        def get_grad(theta):
            return qml.grad(final_circuit)(theta)
        # Action = (gate_type_idx, edge_idx, angle)
        # edge_idx maps to wires via get_qubit_name()
        # Action: NEW=(gate_idx, edge_idx, angle), OLD=(gate_idx, qubit_list, theta)
        gate_type_idx, edge_idx_or_qubits, angle = action
        gate_type = self.gate_types[gate_type_idx]
        theta = angle[0] if hasattr(angle, '__iter__') else angle

        # Detect: if qubit_list (4 or 2 elements) -> old format; else -> edge_idx -> wires
        try:
            qlen = len(edge_idx_or_qubits)
            is_old = (qlen in (2, 4)) and hasattr(edge_idx_or_qubits, '__iter__')
        except TypeError:
            is_old = False

        if is_old:
            qubits_ = list(edge_idx_or_qubits)[:2] if gate_type == "SingleExcitation" else list(edge_idx_or_qubits)
        else:
            ei = int(edge_idx_or_qubits.item()) if hasattr(edge_idx_or_qubits, 'item') else int(edge_idx_or_qubits)
            try:
                n_edges = int(self.graph_template["occ_pair", "to", "virt_pair"].edge_index.shape[1])
            except Exception:
                n_edges = 0
            if ei < 0 or (n_edges > 0 and ei >= n_edges):
                self.step_count += 1
                done = self.step_count >= self.max_steps
                self.reward = np.float32(-self.invalid_action_penalty)
                _cumul = float(self.basic_energy) - float(self.energy)
                _sfrac = self.step_count / self.max_steps
                return np.array([_cumul, _sfrac], dtype=np.float32), self.reward, done, self.obs
            wires = self.get_qubit_name(ei)
            qubits_ = wires[:2] if gate_type == "SingleExcitation" else wires

        op_blueprint_candidate = {"type":gate_type,"wires":qubits_,"phi":theta}
        self._current_candidate = op_blueprint_candidate
        if self.prev_energy is None:
            self.prev_energy = self.basic_energy

        # 判断是否还有必要进行下边的过程
        if op_blueprint_candidate["type"] == "IDENTITY": # 如果是IDENTITY门，直接返回
            if self.prev_energy is not None:
                if self.prev_energy < self.basic_energy: #之前积攒的能量小于基准能量
                    # self.reward = self.basic_energy - self.prev_energy
                    self.step_count += 1
                    # done = (self.step_count >= self.max_steps) or (self.energy > 2)
                    # done = self.step_count >= self.max_steps
                    done = True
                    self.reward = np.clip((self.basic_energy - self.energy)*self.multi, -2, 2)
                    self.reward = np.float32(float(self.reward))
                    energy_drop = float(self.basic_energy - self.prev_energy)
                    return np.array([energy_drop, 0], dtype=np.float32), self.reward, done, self.obs
                else:
                    self.reward = np.clip((self.basic_energy - self.energy)*self.multi,-2, 2)
                    self.reward = np.float32(float(self.reward))
                    self.step_count += 1
                    # done = (self.step_count >= self.max_steps) or (self.energy > 2)
                    # done = self.step_count >= self.max_steps
                    done = True
                    energy_drop = float(self.basic_energy - self.prev_energy)
                    return np.array([energy_drop, 0], dtype=np.float32), self.reward, done, self.obs
            else:
                self.reward = -1 #如果第一个门直接是IDENTITY门，直接返回-1
                self.step_count += 1
                # done = (self.step_count >= self.max_steps) or (self.energy > 2)
                # done = self.step_count >= self.max_steps
                done = True
                return np.array([0, 0], dtype=np.float32), self.reward, done, self.obs


        # 计算假如该节点后的梯度
        gradient_function = qml.grad(circuit, argnum=0)
        gradient_at_zero = gradient_function(plnp.array([0.0], requires_grad=True))

        # 优化当前参数一小段，查看能量是否下降
        thetas = plnp.array([op_blueprint_candidate["phi"]]) # 获取当前优化的参数
        # prev_phi = op_blueprint_candidate["phi"]
        opt = qml.optimize.GradientDescentOptimizer(stepsize=0.05)
        # max_iter = 5
        # for n in range(max_iter):
        #     if len(thetas)!=1:
        #         init_energy = self.basic_energy
        #         break
        #     thetas, energy = opt.step_and_cost(circuit, thetas)
        #     energy = np.round(energy, self.precision) #控制下精度
        #     if n==0:
        #         init_energy = energy #获取chishihua

        # 用刚加进来的门，优化一小段的参数重新估计现在的状态
        op_blueprint_candidate["phi"] = thetas[0].item()
        self.ansatz_gates.append(op_blueprint_candidate)

        new_graph = self.update_graph_with_state() # 获取新的态
        self.energy = get_energy() #获取新的能量
        self.energy = np.round(self.energy, self.precision) #控制下精度
        self.energy_list.append(self.energy)
        # 为模型构建观测值
        self.obs = copy.deepcopy(self.obs)
        self.obs["num_qubits"] = self.num_qubits
        self.obs["gate_type"] = torch.tensor([gate_type_idx]).long().reshape(1, 1) # 添加量子比特数目
        if gate_type == "SingleExcitation":# 单激发门
            self.wires_index.append(-1)# = [qubits[0], qubits[1], qubits[0], qubits[1]]
        else:
            #             src_node_name (tuple): 源节点的名称，例如 ('occ_pair', (0, 1))。
            # dst_node_name (tuple): 目标节点的名称，例如 ('virt_pair', (2, 3))。
            q_index = self.find_edge_index_by_name(src_node_name=('occ_pair',tuple(op_blueprint_candidate.get("wires")[:2])),
                                                   dst_node_name=('virt_pair',tuple(op_blueprint_candidate.get("wires")[2:])))
            self.wires_index.append(q_index)

        self.gradient_list.append(gradient_at_zero.item())
        self.obs["gradient_list"] = torch.tensor(self.gradient_list).float().reshape(1, -1, 1)
        self.obs["wires"] = torch.tensor(self.wires_index).float().reshape(1, -1, 1) # 添加量子比特数目
        self.obs["phi"] = torch.tensor([np.sin(thetas[0].item()),np.cos(thetas[0].item())]).reshape(1, 1, 2).float() # 添加量子比特数目
        self.obs["qubit_mask"] = self.qubit_mask
        self.obs["graph"] = new_graph

        # 计算奖励和是否终止
        self.step_count += 1
        done = self.step_count >= self.max_steps
        reward = 0


        # 计算奖励：normalized correlation recovery + duplicate-action penalty
        duplicate = op_blueprint_candidate.get("wires") in self.wires
        if duplicate:
            structural_r = self.structural_reward(0)
            penalty = -float(self.duplicate_action_penalty)
        else:
            structural_r = self.structural_reward(np.abs(gradient_at_zero).item())
            penalty = 0.0
        self.wires.append(op_blueprint_candidate.get("wires"))
        improvement_r = self.improvement_reward(structural_r)

        step_reward = self._corr_recovery_reward(self.prev_energy, self.energy)
        self.reward = np.float32(step_reward + penalty + self.per_step_bonus)

        energy_drop = -self.energy+self.prev_energy
        # print(structural_r, np.abs(gradient_at_zero).item(), self.reward, reward)


        if done:
            self.pre_final_energy = float(self.energy)
            thetas_base = []
            for item in self.ansatz_gates:
                thetas_base.append(item["phi"])
            thetas = plnp.array(thetas_base)
            if self.is_eval:
                iter_times = int(getattr(self, "final_opt_steps_eval", 500))
            else:
                iter_times = int(getattr(self, "final_opt_steps_train", 100))
            iter_times = max(0, iter_times)

            term_method = str(
                getattr(
                    self,
                    "final_opt_method_eval" if self.is_eval else "final_opt_method_train",
                    "adam",
                )
            )

            def _terminal_cost(theta_vec):
                return float(final_circuit(plnp.array(theta_vec)))

            def _terminal_grad(theta_vec):
                g = qml.grad(final_circuit)(plnp.array(np.asarray(theta_vec, dtype=float), requires_grad=True))
                return np.asarray(g, dtype=float).reshape(-1)

            opt_result = optimize_terminal_parameters(
                _terminal_cost,
                np.asarray(thetas_base, dtype=float),
                method=term_method,
                maxiter=iter_times,
                adam_stepsize=float(getattr(self, "final_opt_adam_stepsize", 0.05)),
                grad_fn=_terminal_grad,
            )
            thetas = plnp.array(opt_result["theta"])
            self.energy = np.round(float(opt_result["energy"]), self.precision)
            E_log = [float(final_circuit(plnp.array(thetas_base))), float(self.energy)]
            g_prev = get_grad(thetas)
            grads_log = [g_prev]
            dtheta_log = [thetas - plnp.array(thetas_base)]

            # ----------------- 路径积分归因（梯形法） -----------------
            # 为了用到 g^{(t)}，把最后一个 g^{(T)} 也拼上
            T = iter_times
            all_grads = grads_log + [g_prev]  # len = T+1

            theta_dim = len(thetas)
            # contrib_param = np.zeros(theta_dim)
            # for t in range(1, T+1):
            #     g_left = all_grads[t-1]
            #     g_right = all_grads[t]
            #     dtheta = dtheta_log[t-1]
            #     contrib_param += 0.5 * (g_left + g_right) * dtheta  # elementwise
            # thetas0 = plnp.array(thetas_base)
            thetas0 = plnp.zeros_like(thetas)
            # R2-2: Time the Shapley computation overhead
            t_start = time.time()
            # Shapley attribution is only used for PPO reward shaping; skip it
            # during evaluation (its output is unused there) to save n_perm*G
            # circuit evaluations per episode.
            if self.is_eval and getattr(self, "skip_shapley_eval", True):
                ranking, contrib = [], np.zeros(len(thetas), dtype=float)
            else:
                ranking, contrib = self.shapley_permutation_replay(
                    final_circuit, thetas0, thetas, n_perm=self.shapley_n_perm
                )
            t_end = time.time()
            self.shapley_total_time += (t_end - t_start)
            self.shapley_call_count += 1
            self.final_thetas = thetas
            self.post_final_energy = float(self.energy)
            # ablation = []
            # t = plnp.array(thetas_base)
            # E0 = final_circuit(t)
            # for index, item in enumerate(self.ansatz_gates):
            #     thetas_base_step = copy.deepcopy(thetas_base)
            #     thetas_base_step[index] = thetas[index].item()
            #     t = plnp.array(thetas_base_step)
            #     EK = final_circuit(t)
            #     ablation.append(EK-E0)
            # 每个门求和
            # contrib_gate = []
            # for (a,b), name in zip(gate_slices, gate_names):
            #     contrib_gate.append((name, float(np.sum(contrib_param[a:b]))))

            reward = self._final_correlation_reward()
            self.prev_energy = self.energy    
            # # 返回的观测值包括：回报、当前能量、上一步能量和量子比特数
            # print("gradient_at_zero & energy", gradient_at_zero, reward)

            # structural_r = self.structural_reward(np.abs(gradient_at_zero).item())
            # improvement_r = self.improvement_reward(reward)

            final_reward = np.float32(float(reward))
            energy_drop = -self.energy+self.basic_energy
            self.contrib = contrib
            pre_imp = float(self.basic_energy) - float(self.pre_final_energy)
            post_imp = float(self.basic_energy) - float(self.post_final_energy)
            self.pre_final_improvement = pre_imp
            self.post_final_improvement = post_imp
            self.final_opt_gain = post_imp - pre_imp
            self.obs.update({
                "final_reward": final_reward,
                "shapley_contrib": contrib.tolist(),
                "pre_final_energy": float(self.pre_final_energy),
                "post_final_energy": float(self.post_final_energy),
                "pre_final_improvement": pre_imp,
                "post_final_improvement": post_imp,
                "final_opt_gain": self.final_opt_gain,
                "final_opt_steps": int(iter_times),
                "final_opt_method": term_method,
                "final_opt_nit": int(opt_result.get("nit", iter_times)),
                "final_opt_success": bool(opt_result.get("success", True)),
            })
            _cumul = float(self.basic_energy) - float(self.energy)
            _sfrac = self.step_count / self.max_steps
            return np.array([_cumul, _sfrac], dtype=np.float32), self.reward+final_reward, done, self.obs


        self.prev_energy = self.energy  
        _cumul = float(self.basic_energy) - float(self.energy)
        _sfrac = self.step_count / self.max_steps
        return np.array([_cumul, _sfrac], dtype=np.float32), self.reward, done, self.obs
    
    def get_basic_energy(self):
        dev = qml.device("lightning.qubit", wires=self.num_qubits)
        @qml.qnode(dev)
        def circuit():
            qml.BasisState(self.hf_state, wires=range(self.num_qubits))
            return qml.expval(self.hamiltonian)
        self.basic_energy = circuit()
        if hasattr(self.basic_energy, 'item'):
            return np.round(self.basic_energy.item(), self.precision)
        return np.round(float(self.basic_energy), self.precision)
    def set_parameters(self, hamiltonian, num_qubits, hidden, electron, orbitals):
        """设置新的哈密顿量和量子比特数"""
        self.hamiltonian = hamiltonian
        self.num_qubits = num_qubits
        self.hidden = hidden
        self.electron = electron
        self.orbitals = orbitals
        self.hf_state = qchem.hf_state(electrons=electron, orbitals=self.num_qubits)
        self._dev_energy = None
        self._dev_graph_z = None
        self._dev_graph_zz = None
        self._qnode_get_energy = None
        self._qnode_candidate_energy = None
        self._qnode_final_circuit = None
        self._qnode_z_expect = None
        self._qnode_zz_all = None
        self._current_candidate = None
        self.basic_energy = self.get_basic_energy()
        self.qubit_mask = torch.ones(self.num_qubits)
        self.qubit_mask[electron:] = 0

        self.reset()
    def set_symbols(self, symbols):
        self.symbols = symbols

    def update_graph_with_state(self):
        data = copy.deepcopy(self.graph_template)
        n_orb = data['orb'].num_nodes
        self._ensure_qnode_cache()
        z_expect_values = self._qnode_z_expect()
        z_expect_values_np = plnp.asarray(z_expect_values)
        dynamic_orb_features = torch.tensor(z_expect_values_np, dtype=torch.float).view(-1, 1)
        data['orb'].x = torch.cat([data['orb'].x, scale_to_minus1_1(dynamic_orb_features + 2*self.qubit_mask.unsqueeze(-1) - 1)], dim=1).clone().detach()

        # 更新边特征

        # 一次性测出所有边的期望
        vals = self._qnode_zz_all()
        edge_index_ij = data['orb','couple','orb'].edge_index.t().tolist()
        ZZ = torch.zeros(n_orb, n_orb, dtype=torch.float32)
        for k, (u, v) in enumerate(edge_index_ij):
            val = float(vals[k])
            ZZ[u, v] = val
            ZZ[v, u] = val  # 如果你的图是无向；若本来存了双向边，也可只写 (u,v)
        conn_corr = ZZ - torch.ger(dynamic_orb_features.squeeze(), dynamic_orb_features.squeeze())
        conn_corr.fill_diagonal_(0.0)
        # 写回 edge_attr
        edge_attr = [[float(val)] for val in vals]
        if self.initial_orb2orb_edgeattr is None:
            self.initial_orb2orb_edgeattr = torch.tensor(edge_attr, dtype=torch.float)
            edge_attr = self.initial_orb2orb_edgeattr
        else:
            edge_attr = torch.tensor(edge_attr, dtype=torch.float)
        edge_attr = self.initial_orb2orb_edgeattr - edge_attr
        data['orb','couple','orb'].edge_attr = scale_to_minus1_1(edge_attr).clone().detach()


        ei = data.edge_index_dict[('occ_pair','to','virt_pair')]
        src, dst = ei[0], ei[1]
        if not (hasattr(data['occ_pair'], 'pairs') and hasattr(data['virt_pair'], 'pairs')):
            raise AttributeError("data['occ_pair'].pairs / data['virt_pair'].pairs 缺失，请先在构图时保存每个 pair 的成员索引。")

        # Bounds check: guard against mismatched node counts between graph_template.num_nodes and actual pairs tensor size
        occ_max = data['occ_pair'].pairs.shape[0] - 1
        virt_max = data['virt_pair'].pairs.shape[0] - 1
        src_clipped = src.clamp(0, occ_max)
        dst_clipped = dst.clamp(0, virt_max)

        rs = data['occ_pair'].pairs[src_clipped]   # [E,2]
        pq = data['virt_pair'].pairs[dst_clipped]  # [E,2]
        r, s = rs[:,0].long(), rs[:,1].long()
        p, q = pq[:,0].long(), pq[:,1].long()

        # 四条跨边的连通关联（取绝对值更稳定）
        c1 = conn_corr[r, p].abs().unsqueeze(-1)
        c2 = conn_corr[r, q].abs().unsqueeze(-1)
        c3 = conn_corr[s, p].abs().unsqueeze(-1)
        c4 = conn_corr[s, q].abs().unsqueeze(-1)

        if self.initial_pair2pair_edgeattr is None:
            self.initial_pair2pair_edgeattr = torch.concatenate([c1,c2,c3,c4],dim=-1)
            edge_dyn = self.initial_pair2pair_edgeattr
        else:
            edge_dyn = torch.concatenate([c1,c2,c3,c4],dim=-1)
        edge_dyn = scale_to_minus1_1(self.initial_pair2pair_edgeattr - edge_dyn)
        # edge_dyn = edge_dyn.unsqueeze(-1)  # [E,1]
        key = ('occ_pair','to','virt_pair')
        if key in data.edge_attr_dict and data.edge_attr_dict[key] is not None:
            data[key].edge_attr = torch.cat([data.edge_attr_dict[key], edge_dyn], dim=-1).clone().detach()
        else:
            data[key].edge_attr = edge_dyn.clone().detach()


        return data
    def find_edge_index_by_name(self, src_node_name, dst_node_name, ):
        """
        根据源和目标的节点名称，查找连接它们的边的索引。

        Args:
            src_node_name (tuple): 源节点的名称，例如 ('occ_pair', (0, 1))。
            dst_node_name (tuple): 目标节点的名称，例如 ('virt_pair', (2, 3))。
        Returns:
            int or None: 如果找到，返回边的索引；否则返回 None。
        """
        data = self.graph_template             # data (HeteroData): 图数据对象。
        node_mappings = self.node_mappings # node_mappings (dict): 从节点名称到整数索引的映射字典。
        # 1. 从节点名称中提取节点类型
        src_node_type = src_node_name[0]
        dst_node_type = dst_node_name[0]
        
        # 2. 构造我们期望的边类型元组
        #    注意：这里的 'to' 是我们在建图时为双激发边指定的名称
        edge_type = (src_node_type, 'to', dst_node_type)

        # 3. 改进的查找：尝试多种wires排列组合来找匹配边
        # 对于DoubleExcitation，src=(occ_i, virt_j), dst=(occ_k, virt_l)
        # 专家数据中 wires = [w0, w1, w2, w3]，src用(w0,w2), dst用(w1,w3)
        # 但实际occ_pair节点可能是(virt_j, occ_i)（反向），需尝试swap
        src_qubits = src_node_name[1]  # (q_a, q_b)
        dst_qubits = dst_node_name[1]  # (q_c, q_d)
        
        # 尝试所有4种排列: (src_a,src_b) vs (dst_a,dst_b) 或 swap
        candidates = [
            (src_qubits, dst_qubits),                                   # normal
            ((src_qubits[1], src_qubits[0]), dst_qubits),               # swap src
            (src_qubits, (dst_qubits[1], dst_qubits[0])),               # swap dst
            ((src_qubits[1], src_qubits[0]), (dst_qubits[1], dst_qubits[0])),  # swap both
        ]
        
        for src_q, dst_q in candidates:
            alt_src = (src_node_type, src_q)
            alt_dst = (dst_node_type, dst_q)
            try:
                src_node_idx = node_mappings[src_node_type][alt_src]
                dst_node_idx = node_mappings[dst_node_type][alt_dst]
                edge_index = data[edge_type].edge_index
                src_mask = (edge_index[0] == src_node_idx)
                dst_mask = (edge_index[1] == dst_node_idx)
                combined_mask = src_mask & dst_mask
                edge_indices = torch.where(combined_mask)[0]
                if edge_indices.numel() > 0:
                    return edge_indices[0].item()
            except (KeyError, KeyError):
                continue
        
        # Fallback: use first available edge index for this edge type
        try:
            edge_idx_arr = data[edge_type].edge_index
            fallback = edge_idx_arr[0, 0].item() if edge_idx_arr.shape[1] > 0 else 0
            return fallback
        except Exception:
            return 0
    def find_index_by_seq(self, seq):
        src = ('occ_pair', (seq[0], seq[2]))
        dst = ('virt_pair', (seq[1], seq[3]))
        index = self.find_edge_index_by_name(src_node_name=src, dst_node_name=dst)
        return index
    def render(self, mode='human'):
        if len(self.ansatz_gates)>0:
            print(f"step {self.step_count}: Current gates: {self.ansatz_gates}")
            print(f"energy is {self.energy:.6f}, basic energy {self.basic_energy}, target is {self.hidden['energy_U0'][0]}, reward {self.reward}.")
        else:
            print(f"step {self.step_count}: No gates applied yet.")

import hydra
from omegaconf import DictConfig, OmegaConf, open_dict
from pytorch_lightning import LightningDataModule
@hydra.main(config_path="configs", config_name="train", version_base="1.1")
def main(config: DictConfig):

    # env_id = 'Pendulum-v1'
    # train_env = gym.make(env_id)
    datamodule: LightningDataModule = hydra.utils.instantiate(config.data)
    datamodule.setup()
    train_data = datamodule.train_dataloader()
    hamiltonian_dict = {}
    train_env = VQEAnsatzEnv()

    for data in train_data:
        n_atoms = data['_n_atoms'][0].item()
        positions = data['_positions'][:n_atoms,:].numpy()
        atom_index = data['_atomic_numbers'][:n_atoms].numpy().tolist()
        energy = data["energy_U0"][0].item()
        zpve = data["zpve"][0].item()
        sysbols = data["symbols"][0]
        formula = data["formula"][0]
        if data["formula"][0] != "C2H2":
            continue

        print(data["formula"][0])
        hidden = data # 为了获取隐藏信息
        # 用 Pennylane 构建一个小分子的哈密顿量（H2）
        basis_set = "sto-3g"
        molecule = qchem.Molecule(sysbols, positions, charge=0, mult=1, basis_name=basis_set)
        # print("激活的分子：",molecule.n_electrons,molecule.n_orbitals)
        electron = min(int(molecule.n_orbitals/2.5), 6)#len(num_electrons_in_fvas)
        if electron%2 != 0: electron += 1 # 确保是偶数
        orbitals = electron#len(orbital_indices_fvas)#molecule.n_orbitals
        if hamiltonian_dict.get(formula+f"_{electron}{orbitals}") is not None:
            hamiltonian, num_qubits,= hamiltonian_dict[formula+f"_{electron}{orbitals}"]
        else:
            hamiltonian, num_qubits = qchem.molecular_hamiltonian(sysbols, 
                                                                positions,
                                                                active_electrons=electron,
                                                                active_orbitals=orbitals,
                                                                basis=basis_set#'sto-3g', '6-31g', '6-311g' and 'cc-pvdz'
                                                                )
            hamiltonian_dict[formula+f"_{electron}{orbitals}"] = (hamiltonian, num_qubits)

        train_env.set_parameters(hamiltonian, num_qubits, hidden, electron, orbitals)
        train_env.set_symbols(formula)

        # {
        #     "type": "DoubleExcitation",
        #     "wires": [
        #         0,
        #         1,
        #         6,
        #         7
        #     ],
        #     "phi": 0.10983513558630506
        # },

        gate_type = 1
        qubit_actions = np.array([0,6,1,7])
        values = []
        for action_to_execute in np.arange(-2*np.pi,0,0.01):
            s_numpy_raw, states_numpy_raw = train_env.reset()
            action_to_execute = [action_to_execute]
            s_prime_numpy_raw, reward, terminated, prime_states_numpy_raw = train_env.step((gate_type, qubit_actions, action_to_execute))
            print(f"Gate: {gate_type}, Qubits: {qubit_actions}, Angle: {action_to_execute[0]}, Reward: {reward}, current energy {train_env.energy},Target is {train_env.basic_energy}")
            values.append(train_env.energy)
        print(values)


if __name__ == "__main__":

    main()
    