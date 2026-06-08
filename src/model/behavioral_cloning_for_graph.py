import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pytorch_lightning import LightningDataModule
import numpy as np
import hydra
from omegaconf import DictConfig, OmegaConf
import pennylane as qml
from pennylane import qchem
from tqdm import tqdm
import os
import json
import copy
import torch.nn.functional as F
import matplotlib.pyplot as plt
import contextlib
import math
from torch_geometric.data import Data, Batch
from torch.optim.lr_scheduler import CosineAnnealingLR
# 从你原始的训练脚本中导入必要的类
# 确保 train_script.py 在 Python 路径中，或与此文件在同一目录
from ppo_lstm_model import Agent, RunningMeanStd, PPO_MLP
from gym_env_adapt import VQEAnsatzEnv

from utils import *
torch.manual_seed(42)
# --- 1. 定义专家动作序列 ---
# 这是你需要提供的地方。
# 这是一个示例，你应该用你自己的高质量动作序列替换它。
# 每个动作是一个字典，包含 type, wires, phi
# with open("/home/ps/workspace/GR03/src/model/C2H2_4e_4o.json", 'r') as f:
#     EXPERT_TRAJECTORY_C2H2 = json.load(f)
# EXPERT_TRAJECTORY_C2H2 = json.load("/home/ps/workspace/GR03/src/model/C2H2_4e_4o.json")
# EXPERT_TRAJECTORY_CH20 = json.load("/home/ps/workspace/GR03/src/model/CH2O_4e_4o.json")
# EXPERT_TRAJECTORY_CH4 = json.load("/home/ps/workspace/GR03/src/model/CH4_4e_4o.json")
# EXPERT_TRAJECTORY_CHN = json.load("/home/ps/workspace/GR03/src/model/CHN_4e_4o.json")
# EXPERT_TRAJECTORY_H2O = json.load("/home/ps/workspace/GR03/src/model/H2O_2e_2o.json")
# EXPERT_TRAJECTORY_H3N = json.load("/home/ps/workspace/GR03/src/model/H3N_4e_4o.json")
# ---------- helpers (可放在文件顶部) ----------

def _clean_hidden(x, cap=1e3):
    """轻清洗 hidden，避免极端值在 LSTM 放大；不改接口。"""
    if torch.is_tensor(x):
        y = torch.nan_to_num(x.float(), nan=0.0, posinf=cap, neginf=-cap).clamp_(-cap, cap)
        return y.to(x.dtype).to(x.device)
    elif isinstance(x, (list, tuple)):
        return type(x)(_clean_hidden(t, cap) for t in x)
    elif isinstance(x, dict):
        return {k: _clean_hidden(v, cap) for k, v in x.items()}
    return x

def oracle_ce_lower_bound(q_expert: torch.Tensor, combos_idx: torch.Tensor, num_classes: int):
    """
    在“4步独立 + 仅支持集归一”的模型族里，联合 CE(q, p) 的理论下界（可达最优）。
    q_expert: [B,K]（已归一）
    combos_idx: [B,K,4]（每个组合在四步中的类别索引，范围 [0, num_classes-1]）
    返回: [B] 每条样本的最优可达 CE
    """
    B, K = q_expert.shape
    device = q_expert.device
    C = num_classes

    # 1) 由 q_expert 聚合出每一步的边际 m_t[c]
    classes = torch.arange(C, device=device).view(1, 1, C)  # [1,1,C]
    m_list = []
    for t in range(4):
        M_t = (combos_idx[..., t].unsqueeze(-1) == classes).float()  # [B,K,C]
        m_t = (q_expert.unsqueeze(-1) * M_t).sum(dim=1)              # [B,C]
        m_t = m_t / (m_t.sum(dim=1, keepdim=True).clamp_min(1e-12))  # 边际归一
        m_list.append(m_t.clamp_min(1e-18))

    # 2) 构造支持集上的乘积分布（未归一），再在K个组合上归一
    log_score = 0.0
    for t in range(4):
        idx_t = combos_idx[..., t]  # [B,K]
        log_score = log_score + torch.log(m_list[t].gather(1, idx_t).clamp_min(1e-18))  # [B,K]
    logZ = torch.logsumexp(log_score, dim=1, keepdim=True)  # [B,1]
    log_p_tilde = log_score - logZ                          # [B,K]

    # 3) 交叉熵 CE(q, p_tilde)
    ce = (-(q_expert * log_p_tilde).sum(dim=1)).clamp_min(0.0)  # [B]
    return ce


def tstats(x: torch.Tensor, name: str):
    x32 = x.detach().float()
    finite = torch.isfinite(x32)
    ratio = float(finite.float().mean().item())
    if ratio > 0.0:
        vals = x32[finite]
        mn = float(vals.min().item())
        mx = float(vals.max().item())
        mean = float(vals.mean().item())
        std = float(vals.std(unbiased=False).item()) if vals.numel() > 1 else 0.0
    else:
        mn = mx = mean = std = float('nan')
    print(f"[{name}] shape={tuple(x.shape)} finite={ratio:.6f} min={mn:.6g} max={mx:.6g} mean={mean:.6g} std={std:.6g}", flush=True)

def assert_finite(x: torch.Tensor, name: str):
    if not torch.isfinite(x.detach()).all():
        tstats(x, name)
        raise RuntimeError(f"NaN/Inf detected at {name}")

def install_nan_hooks(model: torch.nn.Module):
    """在每个叶子层安装 forward/backward hook，首次出现 NaN 直接抛异常并打印模块名。"""
    handles = []

    def fwd_hook(mod, inp, out, modname):
        outs = []
        if torch.is_tensor(out):
            outs = [out]
        elif isinstance(out, (list, tuple)):
            outs = [o for o in out if torch.is_tensor(o)]
        for i, o in enumerate(outs):
            if not torch.isfinite(o).all():
                print(f"!!! NaN/Inf in FORWARD output of [{modname}]")
                tstats(o, f"{modname}.out{i}")
                raise RuntimeError(f"NaN forward at {modname}")

    def bwd_hook(mod, ginp, gout, modname):
        gs = gout if isinstance(gout, (list, tuple)) else (gout,)
        for i, g in enumerate(gs):
            if torch.is_tensor(g) and not torch.isfinite(g).all():
                print(f"!!! NaN/Inf in BACKWARD grad of [{modname}]")
                tstats(g, f"{modname}.grad{i}")
                raise RuntimeError(f"NaN backward at {modname}")

    for name, m in model.named_modules():
        if len(list(m.children())) == 0:  # 只给叶子层装 hook
            handles.append(m.register_forward_hook(lambda mod, inp, out, n=name: fwd_hook(mod, inp, out, n)))
            handles.append(m.register_full_backward_hook(lambda mod, ginp, gout, n=name: bwd_hook(mod, ginp, gout, n)))
    return handles

def remove_hooks(handles):
    for h in handles:
        h.remove()
@torch.no_grad()
def sanity_check_batch(agent, batch, device, expert_scale=1.0):
    hidden, states, static_infos, expert_gates, expert_qubits, expert_thetas, mask, _, distr = batch
    states = states.to(device)
    hidden = to_device(hidden, device)
    static_infos = to_device(static_infos, device)
    distr = to_device(distr, device)
    expert_gates = expert_gates.to(device)
    expert_thetas = expert_thetas.to(device)

    raw_scores = distr.get("prob").to(device)
    expert_gradients = distr.get("grad").to(device)

    print("\n=== Sanity check (inputs) ===")
    tstats(states, "states");                assert_finite(states, "states")
    tstats(raw_scores, "raw_expert_scores"); assert_finite(raw_scores, "raw_expert_scores")
    tstats(expert_gradients, "expert_grad"); assert_finite(expert_gradients, "expert_grad")
    tstats(expert_gates, "expert_gates")
    tstats(expert_thetas, "expert_thetas");  assert_finite(expert_thetas, "expert_thetas")

    q_expert = torch.softmax(raw_scores * expert_scale, dim=-1)
    tstats(q_expert, "q_expert");            assert_finite(q_expert, "q_expert")

    print("\n=== Forward pass (FP32 no AMP) ===")
    distr.update({"mode": "clone"})
    gate_out, qubit_logits_list, predictions, _, _ = agent.clone_pi(states, hidden, static_infos, forced_actions=distr)

    gate_logits = gate_out.get("gate_logits").float()
    tstats(gate_logits, "gate_logits");      assert_finite(gate_logits, "gate_logits")

    qubit_indices = qubit_logits_list.get("qubit_indices").long().to(device)
    qi = qubit_logits_list.get("qubit_probs")
    if isinstance(qi, torch.Tensor) and qi.ndim == 4 and qi.size(2) == 4:
        qubit_probs = [qi[:, :, i, :].float() for i in range(4)]
    else:
        qubit_probs = [q.float() for q in qi]
    for i, q in enumerate(qubit_probs):
        tstats(q, f"qubit_probs[{i}]");      assert_finite(q, f"qubit_probs[{i}]")

    pred_grad = predictions['gradient'].float()
    mu        = predictions['mu'].float()
    tstats(pred_grad, "pred_grad");          assert_finite(pred_grad, "pred_grad")
    tstats(mu, "mu");                        assert_finite(mu, "mu")

    print("\n=== Indices check ===")
    assert int(qubit_indices.min().item()) >= 0 and int(qubit_indices.max().item()) <= 7, \
        f"indices out of [0,7]: [{qubit_indices.min()}, {qubit_indices.max()}]"
    print("combos_idx ok in [0,7]")
    print("\nSanity check passed for forward tensors.\n")

def filter_vallid_decision(trajectory):
    valid_trajectory = []
    for qubit_combination,info in trajectory.items():
        combination = np.array(qubit_combination.split("_"),dtype=int).tolist()
        if len(combination) == 4:
            grad = info.get("grad", [])[0] # 取第一个梯度值
            energy_drop = info.get("energy", [])[0] - info.get("energy", [])[-1]
            combination = [combination[0], combination[2], combination[1], combination[3]]
            valid_trajectory.append((combination, grad, energy_drop))
    total_energy = np.sum([v[-1] for v in valid_trajectory])
    valid_trajectory_prob = []
    for k,v,each_energy_drop in valid_trajectory:
        valid_trajectory_prob.append((k, each_energy_drop/total_energy, v))    
    return valid_trajectory_prob
def load_expert_trajectories(base_path: str="/home/ucas/workspace/QC_base_graph/src/model") -> dict:
    """
    从指定的基础路径加载多个JSON格式的专家轨迹文件。

    Args:
        base_path (str): 存放JSON文件的目录路径。

    Returns:
        dict: 一个字典，键是分子式，值是加载的专家轨迹列表。
    """
    print("--- Loading Expert Trajectories from JSON files ---")
    
    # Adapt format trajectories (25 molecules)
    adapt_path = "/home/ucas/workspace/QC_base_graph/src/data/trajectories_adapt"
    trajectory_files = {}
    for fname in os.listdir(adapt_path):
        if fname.endswith('_adapt.json'):
            formula = fname.replace('_adapt.json', '')
            trajectory_files[formula] = os.path.join(adapt_path, fname)
    expert_trajectories_db = {}
    expert_decision_db = {}
    for formula, filename in trajectory_files.items():
        file_path = os.path.join(base_path, filename)
        try:
            # 使用 'with open' 结构来安全地打开和关闭文件
            with open(file_path, 'r', encoding='utf-8') as f:
                # json.load(f) 从文件对象 f 中读取并解析JSON数据
                expert_trajectories_db[formula] = json.load(f)
            print(f"Successfully loaded trajectory for {formula} from {file_path}")
        except FileNotFoundError:
            print(f"Warning: Expert trajectory file not found for {formula} at {file_path}. Skipping.")
        except json.JSONDecodeError:
            print(f"Error: Could not decode JSON from file for {formula} at {file_path}. Check file format.")
        except Exception as e:
            print(f"An unexpected error occurred while loading {file_path}: {e}")        
    
    # Adapt format has no separate distributed files - skip distributed loading
    return expert_trajectories_db

# 将所有专家轨迹放在一个字典里，以便按分子查找
# EXPERT_TRAJECTORIE_DATABASE = {
#     "C2H2": EXPERT_TRAJECTORY_C2H2,
#     "CH20": EXPERT_TRAJECTORY_CH20,
#     "CH4":EXPERT_TRAJECTORY_CH4,
#     "CHN":EXPERT_TRAJECTORY_CHN,
#     "H2O":EXPERT_TRAJECTORY_H2O,
#     "H3N":EXPERT_TRAJECTORY_H3N
# }
EXPERT_TRAJECTORIE_DATABASE = load_expert_trajectories()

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

# --- 2. 数据集生成函数 ---
def generate_expert_dataset(expert_trajectories_db, config: DictConfig):
    """
    使用环境和专家动作序列生成 (state, action) 数据集。
    使用 ASE 直接读取数据库，绕过 SchnetPack/ASE Python 3.12 兼容性问题。
    """
    print("--- Generating Expert Dataset ---")
    dataset = []
    eval_dataset = []
    hamiltonian_dict = {}

    # Use ASE db directly to avoid SchnetPack connection issue with Python 3.12
    import ase.db
    db_path = config.data.get('datapath', None)
    if db_path is None:
        raise ValueError("config.data.datapath must be set")
    db = ase.db.connect(db_path)
    db_rows = list(db.select())
    print(f"Loaded {len(db_rows)} molecules from {db_path}")

    train_env = VQEAnsatzEnv()
    state_dim = train_env.observation_space.shape[0]
    action_dim = [train_env.action_space[0].n, train_env.action_space[1].n, train_env.action_space[2].shape[0]] # [gate_type, edge_index, theta]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    obs_rms = RunningMeanStd(shape=(state_dim,))

    for row in db_rows:
        n_atoms = row.natoms
        positions = row.positions
        atom_index = row.numbers.tolist()
        energy = float(row.data['energy_U0'][0])
        zpve = float(row.data['zpve'][0])
        symbols = row.symbols
        formula = row.formula
        hidden = {'energy_U0': energy}
        sel_model = 0.5
        if formula == "CH4O" or formula == "C2H6" or formula == "H2O":
            continue
        if formula not in expert_trajectories_db:
            print(f"  Skipping {formula}: no trajectory found")
            continue
        basis_set = "sto-3g"
        molecule = qchem.Molecule(symbols, positions, charge=0, mult=1, basis_name=basis_set)
        electron = min(int(molecule.n_orbitals/2.5), 6)
        if electron%2 != 0: electron += 1
        orbitals = electron
        if hamiltonian_dict.get(formula+f"_{electron}{orbitals}") is not None:
            hamiltonian, num_qubits = hamiltonian_dict[formula+f"_{electron}{orbitals}"]
        else:
            hamiltonian, num_qubits = qchem.molecular_hamiltonian(symbols,
                                                                positions,
                                                                active_electrons=electron,
                                                                active_orbitals=orbitals,
                                                                basis=basis_set
                                                                )
            hamiltonian_dict[formula+f"_{electron}{orbitals}"] = (hamiltonian, num_qubits)

        train_env.set_parameters(hamiltonian, num_qubits, hidden, electron, orbitals)
        train_env.set_symbols(formula)

        trajectory = expert_trajectories_db[formula]

        for i in range(2):
            actions = []
            normal_state, qubit_state = train_env.reset()
            obs_rms.update(normal_state)
            for rec, expert_action_dict in enumerate(trajectory):
                try:
                    s_norm = obs_rms.normalize(normal_state)
                    gate_type_idx = train_env.gate_types.index(expert_action_dict['type'])
                    qubit_indices = expert_action_dict['wires']
                    qubit_index = [qubit_indices[0],qubit_indices[2],qubit_indices[1],qubit_indices[3]]
                    qubit_index = train_env.find_index_by_seq(qubit_index)
                    sorted_qubit_indices = []
                    half = len(qubit_indices)//2
                    qubit_indices_a = qubit_indices[:half]
                    qubit_indices_b = qubit_indices[half:]
                    for a, b in zip(qubit_indices_a, qubit_indices_b):
                        sorted_qubit_indices.append(a)
                        sorted_qubit_indices.append(b)
                    sorted_qubit_indices = np.array(sorted_qubit_indices)
                    if i == 0:
                        theta = np.clip(np.array([expert_action_dict['phi']]))
                    else:
                        theta = np.clip(np.array([expert_action_dict['phi']]) + np.random.uniform(-0.01, 0.01), -np.pi, np.pi)
                    _, edge_num = train_env.graph_template[('occ_pair','to','virt_pair')].edge_index.shape
                    edge_prob = np.zeros(edge_num)
                    qubit_indices = np.array([train_env.find_index_by_seq(item[0]) for item in expert_action_dict['decision']])
                    valid_mask = qubit_indices !=-1
                    prob = np.array([item[1] for item in expert_action_dict['decision']])
                    grad = np.array([item[2] for item in expert_action_dict['decision']])
                    prob = prob[valid_mask]
                    grad = grad[valid_mask]
                    qubit_indices = qubit_indices[valid_mask]
                    edge_prob[qubit_indices] = prob
                    qs_snapshot = freeze_qubit_state(qubit_state)
                    hidden_snapshot = _freeze_tensor(hidden)
                    s_norm_snapshot = np.array(s_norm, copy=True)
                    actions.append({
                        "hidden":hidden_snapshot,
                        "state": s_norm_snapshot,
                        "qubit_state_info": qs_snapshot,
                        "action_gate": gate_type_idx,
                        "action_qubits": qubit_index,
                        "action_theta": theta,
                        "prob":edge_prob,
                        "grad":grad,
                        "qubit_indices":qubit_indices,
                        "formula": formula
                    })
                    normal_state, reward, done, qubit_state_ = train_env.step((gate_type_idx, sorted_qubit_indices, theta))
                    qubit_state_["graph"] = freeze_graph(qubit_state_["graph"])
                    qubit_state = qubit_state_
                    if rec != 0 and reward <= 0.0:
                        reward = 0.0
                        break
                    obs_rms.update(normal_state)
                except Exception as e:
                    print(f"  Step {rec} failed for {formula}: {e} - skipping remaining steps")
                    break
            dataset.append(actions)

    print(f"--- Dataset Generated. Total samples: {len(dataset)} ---")
    return dataset, obs_rms, train_env



# --- 3. PyTorch Dataset 类 ---

class ExpertDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx] #是一个序列的动作
        state = [item["state"] for item in sample]
        action_gate = [item["action_gate"] for item in sample]
        action_qubits = [item["action_qubits"] for item in sample]
        action_theta = [item["action_theta"] for item in sample]

        qubit_indices = [item["qubit_indices"][0] for item in sample]
        dist_prob = [item["prob"] for item in sample]
        grad = [item["grad"][0] for item in sample]#只用第一个梯度
        grad_info = [item.get("grad_info") if item.get("grad_info") is not None else torch.zeros(1,1) for item in sample]
        formula = [item["formula"] for item in sample]

        # length = torch.concatenate([item["qubit_state_info"]["lengths"] for item in sample]) #量子轨道数
        graph = [item["qubit_state_info"]["graph"] for item in sample]

        # cum = copy.deepcopy(length)
        # all_lengths.insert(0, torch.tensor([0], dtype=torch.int64))
        # cum = torch.cumsum(torch.concat(all_lengths,dim=0), dim=0)

        # idx_i_list =  []
        # idx_j_list =  []
        # idx_i和idx_j需要增加隔离
        # qubits_number = torch.cumsum(torch.concatenate([torch.tensor([0])] + [item["qubit_state_info"]["lengths"] for item in sample]),dim=0)
        # for item, offset in zip(sample, qubits_number):
        #     idx_i_list.append(item["qubit_state_info"]["idx_i"] + offset)
        #     idx_j_list.append(item["qubit_state_info"]["idx_j"] + offset)
        # idx_i = torch.concatenate(idx_i_list)
        # idx_j = torch.concatenate(idx_j_list)

        # Z =  torch.concatenate([item["qubit_state_info"]["Z"] for item in sample])
        # Rij =  torch.concatenate([item["qubit_state_info"]["Rij"] for item in sample])

        gate_type =  [item["qubit_state_info"]["gate_type"] for item in sample]
        wires =  [item["qubit_state_info"]["wires"] for item in sample]
        wires_last = wires[-1]  # preserve original wires[-1] for backward compat
        gradient_list =  [item["qubit_state_info"]["gradient_list"] for item in sample]
        gradient_list = gradient_list[-1]
        phi =  [item["qubit_state_info"]["phi"] for item in sample]
        return {
            "hidden":sample[0]["hidden"], #由lstm从上一个决策传来的隐信息，只有决策开始，会不断变换
            "state":state, #常规观测信息
            "action_gate":action_gate, #决策序列中使用的门
            "action_qubits":action_qubits, #决策序列中量子轨道序号
            "action_theta":action_theta, #决策序列中每一个角度
            "dist_prob":dist_prob, #每一步决策对应的专家概率分布
            "grad":grad, #每一步决策对应的梯度信息
            "grad_info":grad_info,
            "qubit_indices":qubit_indices, #每一步决策对应的可选量子轨道组合
            "length":len(sample), #整个决策序列的长度
            "formula":formula[0], #分子式
            "qubit_state_info":{
                # "lengths":length,
                # "idx_i":idx_i,
                # "idx_j":idx_j,
                # "Z":Z,
                # "Rij":Rij,
                "gradient_list":gradient_list,
                "graph":graph,
                "gate_type":gate_type,
                "wires":wires_last,  # preserve original wires[-1] format
                "phi":phi,
                # "cum":cum
            }
        }
    def callable(self, datas):
        length = [item["length"] for item in datas] #每条轨迹的真实长度
        max_len = np.max(length) #获取最大长度，需要对不足的序列进行填充
        m_state = []
        m_hidden = []
        m_qubit_state_info = []
        m_action_gate = []
        m_action_qubits = []
        m_action_theta = []

        m_action_qubit_indices = []
        m_dist_prob = []
        m_grad = []
        m_grad_info = []

        batch_gatex_type_lst = []
        batch_qubitx_lst = []
        batch_phix_lst = []
        batch_graph_lst = []
        batch_gradient_lst = []

        mask = []
        m_formula = []
        for data in datas:
            pad_len = max_len - data["length"]
            m = np.ones(data["length"]).tolist()
            # 获取实际信息
            state = data["state"]
            action_gate = data["action_gate"] #决策序列中使用的门
            action_qubits = data["action_qubits"] #决策序列中量子轨道序号
            action_theta = data["action_theta"] #决策序列中每一个角度

            dist_prob = data["dist_prob"] #决策序列中量子轨道序号
            grad = data["grad"] #决策序列中每一个角度
            grad_info_raw = data.get("grad_info")
            grad_info = grad_info_raw if grad_info_raw is not None else [torch.zeros(1,1,1)]
            qubit_indices = data["qubit_indices"] #决策序列中每一个角度

            formula = data["formula"] #分子式
            m_formula.append(formula)
            # 获取实际信息，然后填补信息
            gatex_type_lst = data["qubit_state_info"]["gate_type"]
            wires = data["qubit_state_info"]["wires"]
            gradient_list = data["qubit_state_info"]["gradient_list"]
            phix_lst = data["qubit_state_info"]["phi"]
            graph_lst = data["qubit_state_info"]["graph"]
            m_hidden.append(data["hidden"])
            if pad_len > 0:
                state.extend([np.zeros_like(state[0])] * pad_len) #array
                action_gate.extend([2] * pad_len) #添加了IDENTITY int format
                action_qubits.extend([np.array([-100])] * pad_len) #添加了IDENTITY array
                action_theta.extend([np.array([0.0])] * pad_len) #添加了IDENTITY array

                # 下边的信息是观测到的，需要反馈到网络的信息，与上边的标注就差一个时间差
                gatex_type_lst.extend([torch.tensor([[2]]).to(gatex_type_lst[0].device)]*pad_len) #添加了IDENTITY
                # wires.extend([torch.tensor([[-1]]).unsqueeze(-1).to(gatex_type_lst[0].device)]*pad_len) #添加了IDENTITY
                
                pad_qubitx = torch.tensor([[-1]]).unsqueeze(-1).to(gatex_type_lst[0].device).expand((1, pad_len, 1))
                wires = torch.concatenate([wires, pad_qubitx], dim=1)

                pad_gradient = torch.tensor([[-1]]).unsqueeze(-1).to(gatex_type_lst[0].device).expand((1, pad_len, 1))
                gradient_list = torch.concatenate([gradient_list, pad_gradient], dim=1)
                
                phix_lst.extend([torch.tensor([[0.0, 1.0]]).unsqueeze(0).to(gatex_type_lst[0].device)]*pad_len) #添加了IDENTITY
                graph_lst.extend([graph_lst[-1]]*pad_len)
                m.extend([0]*pad_len)

                grad_info.extend(list(grad_info[-1].unsqueeze(0).expand(pad_len, -1, -1).unbind(0)))
            else:
                pass
            if grad_info and all(x is not None for x in grad_info):
                grad_info = torch.concatenate(grad_info, dim=0) # 在序列上合并
            else:
                grad_info = torch.zeros(1, 1)  # placeholder
            m_state.append(state)
            m_action_gate.append(action_gate) #添加了IDENTITY
            m_action_qubits.append(action_qubits) #添加了IDENTITY
            m_action_theta.append(action_theta) #添加了IDENTITY

            m_action_qubit_indices.append(qubit_indices) #添加了IDENTITY
            m_dist_prob.append(dist_prob) #添加了IDENTITY
            m_grad.append(grad) #添加了IDENTITY
            m_grad_info.append(grad_info)

            # 下边的信息是观测到的，需要反馈到网络的信息，与上边的标注就差一个时间差
            batch_gatex_type_lst.append(gatex_type_lst) #添加了IDENTITY
            batch_qubitx_lst.append(wires) #添加了IDENTITY
            batch_gradient_lst.append(gradient_list)
            batch_phix_lst.append(torch.concatenate(phix_lst,dim=1)) # 1, seq_len 2添加了IDENTITY
            batch_graph_lst.extend(graph_lst)

            mask.append(m)
        if len(m_grad_info) == 1:
            m_grad_info = m_grad_info[0]
        else:
            m_grad_info = torch.concatenate(m_grad_info, dim=1) #在batc上合并
        
        m_state = torch.from_numpy(np.array(m_state)).float().permute(1,0,2) # [seq_len, batch, n]-->
        m_action_gate = torch.from_numpy(np.array(m_action_gate)).unsqueeze(-1).long().permute(1,0,2) #[seq_len, batch, n]
        m_action_qubits = torch.from_numpy(np.array(m_action_qubits)).unsqueeze(-1).long().permute(1,0,2) #2 6 4[seq_len, batch, n]
        m_action_theta = torch.from_numpy(np.array(m_action_theta)).float().permute(1,0,2) #2 6 1[seq_len, batch, n]

        # 分布学习参数
        m_action_qubit_indices = torch.from_numpy(np.array(m_action_qubit_indices)).float().permute(1,0).unsqueeze(-1) # [seq_len, batch, n]
        m_dist_prob = torch.from_numpy(np.array(m_dist_prob)).float().permute(1,0,2) # [seq_len, batch, n]
        m_grad = torch.from_numpy(np.array(m_grad)).float().permute(1,0)
        distr = {
            "type":torch.ones_like(m_grad).long(),#全是1，表示选择专家动作
            "wires":m_action_qubit_indices,
            "prob":m_dist_prob,
            "grad":m_grad,
            "grad_info":m_grad_info
        }

        # qubit_length = torch.concatenate([item["qubit_state_info"]["lengths"] for item in datas])
        # Zs = torch.concat([item["qubit_state_info"]["Z"] for item in datas], dim=0)#之前的[312， 3]；
        # Rijs = torch.concat([item["qubit_state_info"]["Rij"] for item in datas], dim=0)#之前的【111】一维的；

        # cum = [sub_item for item in datas for sub_item in item["qubit_state_info"]["cum"]]
        # qubit_number = []
        # for item in datas:
        #     qubit_number.append(torch.sum(item.get("qubit_state_info").get("cum")).ravel())
        # qubit_number = torch.concatenate([torch.tensor([0])] + qubit_number)
        # qubit_number = torch.cumsum(qubit_number, dim=0)
        # cum.insert(0, torch.tensor([0], dtype=torch.int64))
        # cum = torch.cumsum(torch.tensor(cum), dim=0)  # 累加长度,一维的

        # idx_is_list = []
        # idx_js_list = []
        # for item, offset in zip(datas, qubit_number):
        #     idx_is_list.append(item["qubit_state_info"]["idx_i"]+offset)
        #     idx_js_list.append(item["qubit_state_info"]["idx_j"]+offset)
        # idx_is = torch.concat(idx_is_list, dim=0)#之前的【111】一维的；
        # idx_js = torch.concat(idx_js_list, dim=0)#之前的【111】一维的；

        gate_typex = torch.tensor(batch_gatex_type_lst)#之前的【8， 12】；之后的[2, 6]
        phix = torch.concat(batch_phix_lst, dim=0)#之前的【8， 12， 2】；
        print(f"[DEBUG wiresx] batch_qubitx_lst[0] type={type(batch_qubitx_lst[0])}, shape={batch_qubitx_lst[0].shape if hasattr(batch_qubitx_lst[0],'shape') else 'N/A'}")
        def _safe_tensor(x):
            """Convert to tensor. Handles: torch.Tensor (pass-through), nested list of tensors (stack), list/np.ndarray (as_tensor)."""
            if isinstance(x, torch.Tensor):
                return x
            if isinstance(x, np.ndarray):
                return torch.as_tensor(x)
            if isinstance(x, list) and len(x) > 0 and isinstance(x[0], torch.Tensor):
                # All elements should have same shape - use stack
                try:
                    return torch.stack(x, dim=0)
                except RuntimeError:
                    # If shapes differ, pad to max seq_len
                    max_seq = max(t.shape[1] for t in x)
                    padded = [torch.nn.functional.pad(t, (0,0,0,max_seq-t.shape[1],0,0)) if t.shape[1] < max_seq else t for t in x]
                    return torch.stack(padded, dim=0)
            return torch.as_tensor(x)
        wiresx = torch.concat([_safe_tensor(w) for w in batch_qubitx_lst], dim=0)
        batch_gradient_lst = torch.concat(batch_gradient_lst, dim=0)#之前的【96，4，1】；之后的[12, 4, 1] 将所有轨道i放到一起了
        new_batch_graph_lst = []
        for i in range(max_len):
            new_batch_graph_lst.extend(batch_graph_lst[i::max_len])
        new_batch_graph_lst = Batch.from_data_list(new_batch_graph_lst)
        data = {
            # "lengths": qubit_length,  # 每个分子量子比特的数量
            "steps":length,  # 每个分子构建电路时实际使用的步数
            "graph":new_batch_graph_lst,
            # "Z": Zs,  # 轨道属性
            # "Rij": Rijs,  # 每条量子比特线路的距离
            # "idx_i": idx_is,  # 索引i与索引j关联，每一个i与j对应
            # "idx_j": idx_js,  # 索引j与索引i关联，每一个j与i对应
            # "cum":cum,
            "gradient_list": batch_gradient_lst,  # 每个量子比特线路的梯度信息  
            "wires": wiresx,  # 量子比特位
            "gate_type": gate_typex,  # 量子门类型
            "phi": phix,  # 量子门角度
        }
        return m_hidden, m_state, data, m_action_gate, m_action_qubits, m_action_theta, torch.tensor(mask).permute(1, 0),m_formula,distr

# --- 4. 行为克隆训练函数 ---
def kl_with_mass_regularizer(
    logits_or_probs,   # list/tuple 长=4；每个 [B,K,8]（logits 或 概率）
    combos_idx,        # [B,K,4]  LongTensor
    q_expert,          # [B,K]    FloatTensor（可未归一）
    lambda_mass: float = 0.05,
    temperature: float = 1.5,
):
    assert isinstance(logits_or_probs, (list, tuple)) and len(logits_or_probs) == 4
    B, K, C = logits_or_probs[0].shape
    assert combos_idx.shape == (B, K, 4) and q_expert.shape == (B, K)

    device = logits_or_probs[0].device
    eps = 1e-18

    combos_idx = combos_idx.to(device).long().clamp_(0, C-1)  # 防越界
    # 规范化 q
    q = q_expert.to(device, dtype=torch.float32)
    q = q / (q.sum(dim=1, keepdim=True) + 1e-12)

    # 统一为 log 概率（每步 8 类），含非有限清理（不使用 nan*）
    logp_steps = []
    for t in range(4):
        x0 = logits_or_probs[t].to(device, dtype=torch.float32)

        # 先做“像概率”的粗判（把非有限当 0 参与判断）
        x_for_check = torch.where(torch.isfinite(x0), x0, torch.zeros_like(x0))
        within01 = ((x_for_check >= -1e-6) & (x_for_check <= 1.0 + 1e-6)).all().item()
        sum_close1 = ((x_for_check.sum(dim=-1) - 1.0).abs() <= 1e-3).all().item()
        looks_prob = within01 and sum_close1

        if looks_prob:
            # 概率路径：用“掩码均值”替换非有限（计数为0的退回均匀 1/C）
            finite_mask = torch.isfinite(x0)
            count = finite_mask.sum(dim=-1, keepdim=True)
            sum_vals = (torch.where(finite_mask, x0, torch.zeros_like(x0))).sum(dim=-1, keepdim=True)
            mean_vals = sum_vals / count.clamp_min(1)
            mean_vals = torch.where(count > 0, mean_vals, torch.full_like(mean_vals, 1.0 / C))
            x_prob = torch.where(finite_mask, x0, mean_vals)
            x_prob = x_prob.clamp(min=eps, max=1.0)
            logp = x_prob.log()
        else:
            # logits 路径：非有限清为 0，再 log_softmax
            x = torch.where(torch.isfinite(x0), x0, torch.zeros_like(x0))
            logp = F.log_softmax(x / temperature, dim=-1)

        logp_steps.append(logp)

    # joint_logp[b,k] = Σ_t log p_t( combos_idx[b,k,t] )
    joint_logp = 0.0
    for t in range(4):
        idx_t = combos_idx[..., t].unsqueeze(-1)                         # [B,K,1]
        picked_t = logp_steps[t].gather(dim=2, index=idx_t).squeeze(-1)  # [B,K]
        joint_logp = joint_logp + picked_t
    joint_logp = joint_logp.to(torch.float32)

    # 行级非有限清理，保证 logsumexp 可用
    finite = torch.isfinite(joint_logp)
    row_has_finite = finite.any(dim=1, keepdim=True)
    joint_logp = torch.where(finite, joint_logp, torch.full_like(joint_logp, -1e30))
    joint_logp = torch.where(row_has_finite, joint_logp, torch.zeros_like(joint_logp))

    # 支持集归一化
    denom = torch.logsumexp(joint_logp, dim=1, keepdim=True)             # [B,1]
    logp_support = joint_logp - denom                                    # [B,K]
    p_support = logp_support.exp().clamp_min(eps)

    # 组合 KL（主项）
    ce_main = (-(q * logp_support)).sum(dim=1)                           # [B]

    # 分步边际 KL
    ALPHA_MARG = 0.5
    classes = torch.arange(C, device=device).view(1, 1, C)
    marg_kl = 0.0
    for t in range(4):
        M_t = (combos_idx[..., t].unsqueeze(-1) == classes).float()      # [B,K,8]
        q_t = (q.unsqueeze(-1) * M_t).sum(dim=1)                         # [B,8]
        p_t = (p_support.unsqueeze(-1) * M_t).sum(dim=1).clamp_min(eps)  # [B,8]
        q_t = q_t / (q_t.sum(dim=1, keepdim=True) + 1e-12)
        marg_kl = marg_kl + (q_t * (torch.log(q_t + eps) - torch.log(p_t))).sum(dim=1)

    # 质量正则
    mass_logsum = denom.squeeze(1)
    mass_logsum = torch.where(torch.isfinite(mass_logsum), mass_logsum, torch.zeros_like(mass_logsum))
    mass_loss = -mass_logsum                                             # [B]

    # 动态缩放
    with torch.no_grad():
        scale_mass = (ce_main.mean() / (mass_loss.abs().mean() + 1e-12)).clamp(0.05, 20.0)

    loss = ce_main + ALPHA_MARG * marg_kl + (lambda_mass * scale_mass) * mass_loss
    return loss.mean()


import contextlib
import torch
import torch.nn.functional as F
from tqdm import tqdm

# ============================================================
# 0) 基础工具：张量统计(无 nan*) + NaN 断言 + Hook（定位到具体模块）
# ============================================================
def tstats(x: torch.Tensor, name: str):
    x32 = x.detach().float()
    finite = torch.isfinite(x32)
    ratio = float(finite.float().mean().item())
    if ratio > 0.0:
        vals = x32[finite]
        mn = float(vals.min().item())
        mx = float(vals.max().item())
        mean = float(vals.mean().item())
        std = float(vals.std(unbiased=False).item()) if vals.numel() > 1 else 0.0
    else:
        mn = mx = mean = std = float('nan')
    print(f"[{name}] shape={tuple(x.shape)} finite={ratio:.6f} min={mn:.6g} max={mx:.6g} mean={mean:.6g} std={std:.6g}", flush=True)

def assert_finite(x: torch.Tensor, name: str):
    if not torch.isfinite(x.detach()).all():
        tstats(x, name)
        raise RuntimeError(f"NaN/Inf detected at {name}")

def install_nan_hooks(model: torch.nn.Module):
    """在每个叶子层安装 forward/backward hook，首次出现 NaN 直接抛异常并打印模块名。"""
    handles = []

    def fwd_hook(mod, inp, out, modname):
        outs = []
        if torch.is_tensor(out):
            outs = [out]
        elif isinstance(out, (list, tuple)):
            outs = [o for o in out if torch.is_tensor(o)]
        for i, o in enumerate(outs):
            if not torch.isfinite(o).all():
                print(f"!!! NaN/Inf in FORWARD output of [{modname}]")
                tstats(o, f"{modname}.out{i}")
                raise RuntimeError(f"NaN forward at {modname}")

    def bwd_hook(mod, ginp, gout, modname):
        gs = gout if isinstance(gout, (list, tuple)) else (gout,)
        for i, g in enumerate(gs):
            if torch.is_tensor(g) and not torch.isfinite(g).all():
                print(f"!!! NaN/Inf in BACKWARD grad of [{modname}]")
                tstats(g, f"{modname}.grad{i}")
                raise RuntimeError(f"NaN backward at {modname}")

    for name, m in model.named_modules():
        if len(list(m.children())) == 0:  # 只给叶子层装 hook
            handles.append(m.register_forward_hook(lambda mod, inp, out, n=name: fwd_hook(mod, inp, out, n)))
            handles.append(m.register_full_backward_hook(lambda mod, ginp, gout, n=name: bwd_hook(mod, ginp, gout, n)))
    return handles

def remove_hooks(handles):
    for h in handles:
        h.remove()


# ============================================================
# 1) 稳健版 KL：组合 KL + 分步边际 KL + 质量正则（无 nan*；掩码统计）
# ============================================================
def kl_with_mass_regularizer(
    logits_or_probs,   # list/tuple 长=4；每个 [B,K,8]（logits 或 概率）
    combos_idx,        # [B,K,4]  LongTensor
    q_expert,          # [B,K]    FloatTensor（可未归一）
    lambda_mass: float = 0.05,
    temperature: float = 1.5,
):
    assert isinstance(logits_or_probs, (list, tuple)) and len(logits_or_probs) == 4
    B, K, C = logits_or_probs[0].shape
    assert combos_idx.shape == (B, K, 4) and q_expert.shape == (B, K)

    device = logits_or_probs[0].device
    eps = 1e-18

    combos_idx = combos_idx.to(device).long().clamp_(0, C-1)  # 防越界
    # 规范化 q
    q = q_expert.to(device, dtype=torch.float32)
    q = q / (q.sum(dim=1, keepdim=True) + 1e-12)

    # 统一为 log 概率（每步 8 类），含非有限清理（不使用 nan*）
    logp_steps = []
    for t in range(4):
        x0 = logits_or_probs[t].to(device, dtype=torch.float32)

        # 先做“像概率”的粗判（把非有限当 0 参与判断）
        x_for_check = torch.where(torch.isfinite(x0), x0, torch.zeros_like(x0))
        within01 = ((x_for_check >= -1e-6) & (x_for_check <= 1.0 + 1e-6)).all().item()
        sum_close1 = ((x_for_check.sum(dim=-1) - 1.0).abs() <= 1e-3).all().item()
        looks_prob = within01 and sum_close1

        if looks_prob:
            # 概率路径：用“掩码均值”替换非有限（计数为0的退回均匀 1/C）
            finite_mask = torch.isfinite(x0)
            count = finite_mask.sum(dim=-1, keepdim=True)
            sum_vals = (torch.where(finite_mask, x0, torch.zeros_like(x0))).sum(dim=-1, keepdim=True)
            mean_vals = sum_vals / count.clamp_min(1)
            mean_vals = torch.where(count > 0, mean_vals, torch.full_like(mean_vals, 1.0 / C))
            x_prob = torch.where(finite_mask, x0, mean_vals)
            x_prob = x_prob.clamp(min=eps, max=1.0)
            logp = x_prob.log()
        else:
            # logits 路径：非有限清为 0，再 log_softmax
            x = torch.where(torch.isfinite(x0), x0, torch.zeros_like(x0))
            logp = F.log_softmax(x / temperature, dim=-1)

        logp_steps.append(logp)

    # joint_logp[b,k] = Σ_t log p_t( combos_idx[b,k,t] )
    joint_logp = 0.0
    for t in range(4):
        idx_t = combos_idx[..., t].unsqueeze(-1)                         # [B,K,1]
        picked_t = logp_steps[t].gather(dim=2, index=idx_t).squeeze(-1)  # [B,K]
        joint_logp = joint_logp + picked_t
    joint_logp = joint_logp.to(torch.float32)

    # 行级非有限清理，保证 logsumexp 可用
    finite = torch.isfinite(joint_logp)
    row_has_finite = finite.any(dim=1, keepdim=True)
    joint_logp = torch.where(finite, joint_logp, torch.full_like(joint_logp, -1e30))
    joint_logp = torch.where(row_has_finite, joint_logp, torch.zeros_like(joint_logp))

    # 支持集归一化
    denom = torch.logsumexp(joint_logp, dim=1, keepdim=True)             # [B,1]
    logp_support = joint_logp - denom                                    # [B,K]
    p_support = logp_support.exp().clamp_min(eps)

    # 组合 KL（主项）
    ce_main = (-(q * logp_support)).sum(dim=1)                           # [B]

    # 分步边际 KL
    ALPHA_MARG = 0.5
    classes = torch.arange(C, device=device).view(1, 1, C)
    marg_kl = 0.0
    for t in range(4):
        M_t = (combos_idx[..., t].unsqueeze(-1) == classes).float()      # [B,K,8]
        q_t = (q.unsqueeze(-1) * M_t).sum(dim=1)                         # [B,8]
        p_t = (p_support.unsqueeze(-1) * M_t).sum(dim=1).clamp_min(eps)  # [B,8]
        q_t = q_t / (q_t.sum(dim=1, keepdim=True) + 1e-12)
        marg_kl = marg_kl + (q_t * (torch.log(q_t + eps) - torch.log(p_t))).sum(dim=1)

    # 质量正则
    mass_logsum = denom.squeeze(1)
    mass_logsum = torch.where(torch.isfinite(mass_logsum), mass_logsum, torch.zeros_like(mass_logsum))
    mass_loss = -mass_logsum                                             # [B]

    # 动态缩放
    with torch.no_grad():
        scale_mass = (ce_main.mean() / (mass_loss.abs().mean() + 1e-12)).clamp(0.05, 20.0)

    loss = ce_main + ALPHA_MARG * marg_kl + (lambda_mass * scale_mass) * mass_loss
    return loss.mean()


# ============================================================
# 2) 单批体检：逐项检查输入 + 前向输出（不反传）
# ============================================================
@torch.no_grad()
def sanity_check_batch(agent, batch, device, expert_scale=1.0):
    hidden, states, static_infos, expert_gates, expert_qubits, expert_thetas, mask, _, distr = batch
    states = states.to(device)
    hidden = to_device(hidden, device)
    static_infos = to_device(static_infos, device)
    distr = to_device(distr, device)
    expert_gates = expert_gates.to(device)
    expert_thetas = expert_thetas.to(device)

    raw_scores = distr.get("prob").to(device)
    expert_gradients = distr.get("grad").to(device)

    print("\n=== Sanity check (inputs) ===")
    tstats(states, "states");                assert_finite(states, "states")
    tstats(raw_scores, "raw_expert_scores"); assert_finite(raw_scores, "raw_expert_scores")
    tstats(expert_gradients, "expert_grad"); assert_finite(expert_gradients, "expert_grad")
    tstats(expert_gates, "expert_gates")
    tstats(expert_thetas, "expert_thetas");  assert_finite(expert_thetas, "expert_thetas")

    q_expert = torch.softmax(raw_scores * expert_scale, dim=-1)
    tstats(q_expert, "q_expert");            assert_finite(q_expert, "q_expert")

    print("\n=== Forward pass (FP32 no AMP) ===")
    distr.update({"mode": "clone"})
    gate_out, qubit_logits_list, predictions, _, _ = agent.clone_pi(states, hidden, static_infos, forced_actions=distr)

    gate_logits = gate_out.get("gate_logits").float()
    tstats(gate_logits, "gate_logits");      assert_finite(gate_logits, "gate_logits")

    qubit_indices = qubit_logits_list.get("qubit_indices").long().to(device)
    qi = qubit_logits_list.get("qubit_probs")
    if isinstance(qi, torch.Tensor) and qi.ndim == 4 and qi.size(2) == 4:
        qubit_probs = [qi[:, :, i, :].float() for i in range(4)]
    else:
        qubit_probs = [q.float() for q in qi]
    for i, q in enumerate(qubit_probs):
        tstats(q, f"qubit_probs[{i}]");      assert_finite(q, f"qubit_probs[{i}]")

    pred_grad = predictions['gradient'].float()
    mu        = predictions['mu'].float()
    tstats(pred_grad, "pred_grad");          assert_finite(pred_grad, "pred_grad")
    tstats(mu, "mu");                        assert_finite(mu, "mu")

    print("\n=== Indices check ===")
    assert int(qubit_indices.min().item()) >= 0 and int(qubit_indices.max().item()) <= 7, \
        f"indices out of [0,7]: [{qubit_indices.min()}, {qubit_indices.max()}]"
    print("combos_idx ok in [0,7]")
    print("\nSanity check passed for forward tensors.\n")


# ============================================================
# 3) 训练主循环（诊断版：NaN/梯度尖峰定位；可只跑一个 batch）
# ============================================================

def tstats(x: torch.Tensor, name: str):
    x32 = x.detach().float()
    finite = torch.isfinite(x32)
    r = float(finite.float().mean().item())
    if r > 0:
        vals = x32[finite]
        mn = float(vals.min().item()); mx = float(vals.max().item())
        mean = float(vals.mean().item())
        std = float(vals.std(unbiased=False).item()) if vals.numel() > 1 else 0.0
    else:
        mn = mx = mean = std = float('nan')
    print(f"[{name}] shape={tuple(x.shape)} finite={r:.6f} min={mn:.6g} max={mx:.6g} mean={mean:.6g} std={std:.6g}", flush=True)

def assert_finite(x: torch.Tensor, name: str):
    if not torch.isfinite(x.detach()).all():
        tstats(x, name)
        raise RuntimeError(f"NaN/Inf detected at {name}")
    
def _teacher_conditionals_from_prefix(q: torch.Tensor,
                                      combos_idx: torch.Tensor,
                                      num_classes: int):
    """
    基于支持集前缀，构造老师的条件分布 q(k_t | k_<t) 以及对应权重 w_prefix=∑_{同前缀} q。
    输入:
      q:           [B,K]  老师在 K 个组合上的联合分布（已归一）
      combos_idx:  [B,K,4] 每个组合的四步类别索引（0..C-1）
      num_classes: C
    返回:
      q_cond:  长度为4的列表，每个元素形状 [B,K,C]，第 t 步在“该样本第 k 个前缀”下老师的条件分布
      w_pref:  长度为4的列表，每个元素形状 [B,K]，该前缀下的老师质量（做样本权重）
    """
    B, K = q.shape
    device = q.device
    C = num_classes

    # 每步的 one-hot: [B,K,C]
    onehot = []
    for t in range(4):
        xt = combos_idx[..., t]                        # [B,K]
        oh = torch.zeros(B, K, C, device=device)
        oh.scatter_(2, xt.unsqueeze(-1), 1.0)
        onehot.append(oh)

    q_cond = []
    w_pref = []

    for t in range(4):
        if t == 0:
            # 空前缀：所有组合属于同一前缀
            prefix_eq = torch.ones(B, K, K, device=device, dtype=torch.bool)
        else:
            # 逐位比较前缀是否相同
            prefix_eq = torch.ones(B, K, K, device=device, dtype=torch.bool)
            for u in range(t):
                xu = combos_idx[..., u]                 # [B,K]
                prefix_eq &= (xu.unsqueeze(2) == xu.unsqueeze(1))

        # 该前缀的总质量 w_k = ∑_{j:同前缀} q_j
        w_k = (prefix_eq * q.unsqueeze(1)).sum(dim=2).clamp_min(1e-12)  # [B,K]

        # 该前缀、给定类别 c 的质量 m_kc = ∑_{j:同前缀且 j_t=c} q_j
        # 用 onehot[t][:, j, :] 选择第 t 步的类别
        q_expand = (q.unsqueeze(-1) * onehot[t])        # [B,K,C]
        m_kc = (prefix_eq.unsqueeze(-1) * q_expand.unsqueeze(1)).sum(dim=2)  # [B,K,C]

        # 条件分布 q(k_t|prefix) = m_kc / w_k
        q_t = (m_kc / w_k.unsqueeze(-1).clamp_min(1e-12)).clamp_min(1e-18)  # [B,K,C]
        q_cond.append(q_t)
        w_pref.append(w_k)

    return q_cond, w_pref
def _apply_no_repeat_mask_logp(logp_steps, combos_idx):
    """
    对每步 logp 施加“前缀已选的类别不可再选”的掩码，并重新归一化。
    输入:
      logp_steps:  长度4的列表，每个元素 [B,K,C]，表示每步的 log 概率（未施加掩码）
      combos_idx:  [B,K,4]，每个组合的类别索引（0..C-1）
    返回:
      masked_logp_steps: 施加掩码后并重新归一化的 log 概率列表（长度4）
      masked_p_steps:    对应的概率列表（长度4）
    """
    device = logp_steps[0].device
    B, K, C = logp_steps[0].shape
    masked_logp_steps, masked_p_steps = [], []

    for t in range(4):
        # 构造“前缀已选”的禁止集合
        if t == 0:
            forbid = torch.zeros(B, K, C, dtype=torch.bool, device=device)
        else:
            forbid = torch.zeros(B, K, C, dtype=torch.bool, device=device)
            for u in range(t):
                idx_u = combos_idx[..., u].unsqueeze(-1)     # [B,K,1]
                forbid.scatter_(2, idx_u, True)

        logp = logp_steps[t]
        # 把禁止类的 logp 置为极小，再重新 softmax 归一化
        logp_masked = torch.where(forbid, torch.full_like(logp, -1e9), logp)
        p_masked = F.softmax(logp_masked, dim=-1)
        logp_masked = torch.log(p_masked.clamp_min(1e-18))

        masked_logp_steps.append(logp_masked)
        masked_p_steps.append(p_masked)

    return masked_logp_steps, masked_p_steps
# ---------- main training ----------

def train_behavioral_cloning(
    agent, dataloader, optimizer, num_epochs, device, 
    accumulation_steps=5,  # 梯度累积步数，你可以根据需要调整
    grad_norm_clip=1.0
):
    print(f"\n--- Starting BC with LR Scheduler & Grad Accumulation (eff. batch size ~{accumulation_steps * dataloader.batch_size}) ---")
    agent.train()
    
    # 1. 初始化标准损失函数
    ce_loss_fn = nn.CrossEntropyLoss()
    mse_loss_fn = nn.MSELoss()

    # 2. 【新增】初始化学习率调度器
    # T_max 是学习率下降一个周期的总步数，这里我们设为总的 epoch 数
    # eta_min 是学习率的最小值
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

    history = {'total_loss': [], 'gate_loss': [], 'qubit_loss': [], 'gradient_loss': [], 'angle_loss': [],"direction_loss":[], 'lr': []}

    for epoch in range(num_epochs):
        tot_loss = tot_qubit_loss = tot_grad_loss = tot_angle_loss = tot_direction_loss = 0.0
        num_samples = 0
        
        # 将 optimizer.zero_grad() 移到 epoch 循环的开始，
        # 因为我们的更新是基于整个 epoch 的
        optimizer.zero_grad()
        
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
        # x = []
        # y = []
        for i, batch in enumerate(progress_bar):
            # --- 数据加载与准备 ---
            hidden, states, static_infos, expert_gates, expert_qubits, expert_thetas, mask, _, distr = batch
            
            states = states.to(device)
            hidden = to_device(hidden, device)
            static_infos = to_device(static_infos, device)
            distr["sign"] = -torch.sign(distr["grad"])
            distr = to_device(distr, device)
            
            target_qubit_indices = distr.get("prob").argmax(dim=-1).to(device)
            target_grad = distr.get("grad").to(device).float()
            target_phi = expert_thetas.to(device).float()
            # distr["grad"] = torch.abs(distr["grad"])
            distr["grad"] = distr["grad_info"] #使用更丰富的信息替代原来的
            # x.extend(target_grad.squeeze().cpu().numpy().tolist())
            # y.extend(target_phi.squeeze().cpu().numpy().tolist())
            # --- 模型前向传播 ---
            distr.update({"mode": "clone"})
            gate_out, qubit_logits_list, predictions, _, _ = agent.pi(
                states, hidden, static_infos, forced_actions=distr
            )
            qubit_logits = qubit_logits_list.get("qubit_probs")
            logp    = F.log_softmax(qubit_logits, dim=-1)
            entropy_qubit = -(logp.exp() * logp).sum(dim=-1).mean()
            # --- 计算损失 ---
            loss_qubits = ce_loss_fn(
                qubit_logits.reshape(-1, qubit_logits.shape[-1]),
                target_qubit_indices.reshape(-1)
            )
            # pred_grad = predictions['gradient'].squeeze(-1).float()
            pred_phi = predictions['predict_phi'].float()# 缩放到正常范围
            pred_kappa = predictions['kappa'].float()
            print("pred_kappa", pred_kappa.squeeze())
            print(pred_phi.squeeze(),target_phi.squeeze())

            # pred_dir = predictions['direction']
            target_direction = torch.ones_like(target_grad)
            target_direction[target_grad<0] = 0

            # loss_direction = ce_loss_fn(
            #     pred_dir.reshape(-1, pred_dir.shape[-1]),
            #     target_direction.reshape(-1).long()
            # )

            # loss_gradient = mse_loss_fn(pred_grad, target_grad)
            loss_phi =  F.smooth_l1_loss(predictions['mu'].float()*100, target_phi.squeeze(-1)*100)
            loss_gradient = loss_phi
            # loss_angle = mse_loss_fn(pred_phi, torch.abs(target_phi.squeeze()))
            # dist = ReparameterizedBeta(pred_phi, pred_kappa)
            sign_label = -torch.sign(target_grad)
            dist  = VonMisesAngleWithEvidence(pred_phi, pred_kappa)
            # entropy = dist.entropy().mean()
            # dist = torch.distributions.VonMises(loc=pred_phi, concentration=pred_kappa)
            # entropy = von_mises_entropy_from_kappa(pred_kappa).mean()
            # Hmc  = dist.entropy(sign_label).mean()
            loss_angle =  -dist.log_prob(target_phi.squeeze(-1)).mean()
            beta = 0
            # loss_angle_entropy = loss_angle - beta * entropy   # beta > 0
            loss_angle_entropy = loss_angle   + loss_phi# beta > 0

            total_loss = loss_qubits + loss_angle_entropy - entropy_qubit *0.5
            
            # 【修改】梯度累积的损失缩放
            # 我们将在整个 epoch 结束后进行一次更新，所以这里按批次总数进行缩放
            # 一个更简单的做法是，如果 accumulation_steps 是固定的，就除以它
            total_loss = total_loss / accumulation_steps
            
            # --- 反向传播 ---
            total_loss.backward()

            # --- 累加损失用于日志 ---
            # 乘以 accumulation_steps 还原损失的真实大小
            batch_size = states.shape[1] # 获取真实的 batch size
            tot_loss += total_loss.item() * accumulation_steps
            tot_qubit_loss += loss_qubits.item()
            tot_grad_loss += loss_gradient.item()
            tot_angle_loss += loss_angle.item()
            # tot_direction_loss += loss_direction.item()
            num_samples += batch_size

            # 【修改】在累积了足够步数后才更新
            if (i + 1) % accumulation_steps == 0:
                if grad_norm_clip > 0:
                    torch.nn.utils.clip_grad_norm_(agent.parameters(), max_norm=grad_norm_clip)
                optimizer.step()
                optimizer.zero_grad() # 为下一轮累积清空梯度
        
        # --- Epoch 结束 ---
        # 处理 epoch 末尾剩余的梯度
        if (len(dataloader)) % accumulation_steps != 0:
            if grad_norm_clip > 0:
                torch.nn.utils.clip_grad_norm_(agent.parameters(), max_norm=grad_norm_clip)
            optimizer.step()
            optimizer.zero_grad()
            
        # 3. 【新增】在每个 epoch 结束后，更新学习率
        current_lr = optimizer.param_groups[0]['lr'] # 获取当前学习率用于日志
        scheduler.step()
        
        # --- 打印日志 ---
        avg_total = tot_loss / len(dataloader) # 注意这里除以批次数
        avg_qubit = tot_qubit_loss / len(dataloader)
        avg_grad = tot_grad_loss / len(dataloader)
        avg_angle = tot_angle_loss / len(dataloader)
        # avg_direction = tot_direction_loss / len(dataloader)
        
        print(f"Epoch {epoch+1}/{num_epochs} | "
              f"Loss={avg_total:.4f}  ("
              f"Qubit_CE={avg_qubit:.4f}, "
              f"Grad_MSE={avg_grad:.4f}, "
              f"Angle_MSE={avg_angle:.4f}, "
            #   f"Direction_CE={avg_direction:.4f}) | "
              f"LR={current_lr:.6f}") # 打印当前学习率
              
        history['total_loss'].append(avg_total)
        history['gate_loss'].append(0)
        history['qubit_loss'].append(avg_qubit)
        history['gradient_loss'].append(avg_grad)
        history['angle_loss'].append(avg_angle)
        # history['direction_loss'].append(avg_direction)
        history['lr'].append(current_lr) # 记录学习率变化

    print("--- Behavioral Cloning Finished ---")
    return history

def train_behavioral_cloning_v2(
    agent, dataloader, optimizer, num_epochs, device, grad_norm_clip=1.0
):
    print("\n--- Starting Behavioral Cloning (Fixed Pointwise Loss) ---")
    agent.train()
    
    # 1. 初始化标准损失函数
    # CrossEntropyLoss 用于分类任务 (选择最优组合)
    # 它内部包含了 log_softmax，所以输入应该是原始 logits
    ce_loss_fn = nn.CrossEntropyLoss()
    # MSELoss 用于回归任务
    mse_loss_fn = nn.MSELoss()

    history = {'total_loss': [],'gate_loss':[], 'qubit_loss': [], 'gradient_loss': [], 'angle_loss': []}

    for epoch in range(num_epochs):
        tot_loss = tot_qubit_loss = tot_grad_loss = tot_angle_loss = 0.0
        num_batches = 0
        optimizer.zero_grad()
        for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            # --- 数据加载与准备 ---
            hidden, states, static_infos, expert_gates, expert_qubits, expert_thetas, mask, _, distr = batch
            
            # 将必要数据移动到 device
            states = states.to(device)
            hidden = to_device(hidden, device)
            static_infos = to_device(static_infos, device)
            distr = to_device(distr, device)
            
            # 关键：我们需要的是最优组合的“索引”，而不是整个分布的概率
            # 假设 distr["prob"] 形状为 [Seq, Batch, K], 存的是每个组合的概率
            # 我们需要找到概率最高的那个组合的索引
            # .argmax(dim=-1) 会在 K 个组合中找到概率最高的那个的 index
            target_qubit_indices = distr.get("prob").argmax(dim=-1).to(device) # Shape: [Seq, Batch]
            
            # 同样，回归目标也应该是最优组合对应的目标
            target_grad = distr.get("grad").to(device).float() # Shape: [Seq, Batch]
            target_phi = expert_thetas.to(device).float()     # 假设 expert_thetas 是最优组合的phi
            
            # --- 模型前向传播 ---
            # 使用教师强制，让模型沿着最优路径进行预测
            # distr 字典中应包含教师强制所需的索引信息
            # 假设 agent.pi 内部可以处理 distr 字典
            distr.update({"mode": "clone"}) # 确保是教师强制模式
            gate_out, qubit_logits_list, predictions, _, _ = agent.pi(
                states, hidden, static_infos, forced_actions=distr
            )
            
            # agent.pi 的输出 qubit_logits_list 应该是一个 logits 张量
            # 形状应为 [Seq, Batch, K]，代表在每一步对 K 个组合的选择倾向
            qubit_logits = qubit_logits_list.get("qubit_probs") # 名字可能有点误导，我们假设这是logits
            
            # --- 计算损失 ---
            
            # 1. Qubit Loss (Cross Entropy)
            # 我们要让模型在每一步都选择正确的（最优的）组合
            # CrossEntropyLoss 需要的输入形状: Logits -> (N, C), Target -> (N)
            # N = Seq * Batch, C = K (候选组合数)
            loss_qubits = ce_loss_fn(
                qubit_logits.reshape(-1, qubit_logits.shape[-1]), # (S*B, K)
                target_qubit_indices.reshape(-1)                   # (S*B)
            )

            # 2. 回归损失 (MSE)
            # predictions 是沿着最优路径得到的预测
            pred_grad = predictions['gradient'].squeeze(-1).float() # Shape: [Seq, Batch]
            pred_phi = predictions['mu'].squeeze(-1).float()       # Shape: [Seq, Batch]
            
            loss_gradient = mse_loss_fn(pred_grad*10, target_grad*10)
            loss_angle = mse_loss_fn(pred_phi*10, target_phi.squeeze()*10)
            
            # 3. 总损失 (加权求和)
            # 权重可以调整，这里先简单相加
            total_loss = loss_qubits + loss_gradient + loss_angle
            total_loss = total_loss / 5 # 误差缩放
            # --- 反向传播与优化 ---

            total_loss.backward()

            # --- 累加损失用于日志 ---
            tot_loss += total_loss.item() * 5
            tot_qubit_loss += loss_qubits.item()
            tot_grad_loss += loss_gradient.item()
            tot_angle_loss += loss_angle.item()
            num_batches += 1
        if grad_norm_clip > 0:
            torch.nn.utils.clip_grad_norm_(agent.parameters(), max_norm=grad_norm_clip)
        optimizer.step()
        # --- Epoch 结束，打印日志 ---
        avg_total = tot_loss / num_batches
        avg_qubit = tot_qubit_loss / num_batches
        avg_grad = tot_grad_loss / num_batches
        avg_angle = tot_angle_loss / num_batches
        
        print(f"Epoch {epoch+1}/{num_epochs} | "
              f"Loss={avg_total:.4f}  ("
              f"Qubit_CE={avg_qubit:.4f}, "
              f"Grad_MSE={avg_grad:.4f}, "
              f"Angle_MSE={avg_angle:.4f})")
        history['gate_loss'].append(0.0)
        history['total_loss'].append(avg_total)
        history['qubit_loss'].append(avg_qubit)
        history['gradient_loss'].append(avg_grad)
        history['angle_loss'].append(avg_angle)
    agent.value(states, hidden, static_infos)
    print("--- Behavioral Cloning Finished ---")
    return history

def train_behavioral_cloning_v1(
    agent, dataloader, optimizer, num_epochs, device, eval_dataset=None,
    *,
    # —— 温度课程（学生/教师）
    student_temp_begin=1.2, student_temp_end=0.9,
    teacher_tau_begin=1.6, teacher_tau_end=2.0,
    q_smooth=0.03,
    # 冲刺段（前段更尖锐、更快进入难样本）
    sprint_ratio=0.15, sprint_boost=1.10,

    # —— 老师分布 top-p 精简（剪尾）
    teacher_top_p=0.90,

    # —— 支持集质量正则
    lambda_mass=0.003,

    # —— 条件 CE 增强
    gamma_cond_max=1.0,         # focal γ 上限（warmup 到此）
    focal_warmup_epochs=50,
    balance_cap_factor=1.0,     # 前缀权重上限：cap=balance_cap_factor/K

    # —— 联合(listwise) CE
    joint_ce_weight=0.30,       # 默认稍强，配合两阶段
    joint_ce_warmup_ratio=0.40,

    # —— 轻量 rank margin（拉开 top1 与 runner-up）
    rank_weight=0.10,
    rank_margin=0.15,

    # —— 两阶段 + 可选交替
    two_phase=True,
    ce_phase_min_epochs=30,
    ce_phase_max_epochs=1000,
    ce_phase_target_gap=0.10,   # 纯口径 gap_pure/H(q) ≤ 10% 即切到 Phase-2
    ce_phase_target_ce=None,    # 或者 AR_pure ≤ 此阈值即切阶段；None 表示不用
    alt_update_k=3,             # Phase-2 交替：每 k 步只训 CE，第 (k+1) 步只训回归；None 关闭

    # —— 稳定性
    grad_norm_clip=1.0, grad_value_clip=0.20,
    print_oracle_every=1
):
    print("\n--- Starting Behavioral Cloning (KL softened teacher + learnable student scale + diagnostics) ---")
    agent.train()
    try:
        import torch.backends.cudnn as cudnn
        cudnn.enabled = False
        print(">> cudnn.enabled = False")
    except Exception:
        pass

    history = {'total_loss': [], 'gate_loss': [], 'qubit_loss': [], 'gradient_loss': [], 'angle_loss': [],
               'kl': [], 'kl_over_Hq': [], 'Hq': [], 'top1_acc': [], 'logit_scale': []}

    # 两阶段状态
    phase = 1 if two_phase else 2
    global_step = 0

    # 可学习的学生 logit 缩放（一次性挂到 agent 上）
    if not hasattr(agent, "logit_scale"):
        agent.logit_scale = torch.nn.Parameter(torch.tensor(1.0, device=device))

    for epoch in range(num_epochs):
        # === 温度课程：线性 + 冲刺回落 ===
        tlin = epoch / max(1, num_epochs - 1)
        if sprint_ratio > 0 and tlin < sprint_ratio:
            k = tlin / max(1e-6, sprint_ratio)
            tau_q_eff = teacher_tau_begin + (teacher_tau_end * sprint_boost - teacher_tau_begin) * k
            temp_student_eff = student_temp_begin + (student_temp_end * (1.0 / sprint_boost) - student_temp_begin) * k
        else:
            k = (tlin - sprint_ratio) / max(1e-6, (1.0 - sprint_ratio))
            tau_q_eff = teacher_tau_end * sprint_boost + (teacher_tau_end - teacher_tau_end * sprint_boost) * k
            temp_student_eff = student_temp_end * (1.0 / sprint_boost) + (student_temp_end - student_temp_end * (1.0 / sprint_boost)) * k

        # 累积器
        tot=tot_gate=tot_qubit=tot_grad=tot_angle=0.0
        sum_KL = sum_Hq = sum_top1 = 0.0
        nb = 0

        for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            hidden, states, static_infos, expert_gates, expert_qubits, expert_thetas, mask, _, distr = batch
            states = states.to(device)
            static_infos = to_device(static_infos, device)
            hidden = _clean_hidden(to_device(hidden, device))
            expert_gates = expert_gates.to(device)
            expert_qubits = expert_qubits.to(device)
            expert_thetas = expert_thetas.to(device)
            distr = to_device(distr, device)
            distr.update({"mode":"clone"})

            # —— 老师分布原始概率 —— #
            raw_scores = distr.get("prob").to(device).float()    # [seq,B,K]
            expert_grad = distr.get("grad").to(device).float()

            # —— 前向 —— #
            gate_out, qubit_logits_list, predictions, _, _ = agent.pi(
                states, hidden, static_infos, forced_actions=distr
            )

            # ========================
            # KL 段（关键修改在这里）
            # ========================
            eps = 1e-18
            x = qubit_logits_list.get("qubit_probs")             # [seq,B,K]
            x = x.to(device).float()

            # 老师：先归一化 -> 温度软化
            q = raw_scores.clamp_min(eps)
            q = q / q.sum(dim=-1, keepdim=True).clamp_min(eps)
            q = F.softmax(q.log() / max(1e-6, tau_q_eff), dim=-1)

            # 学生：判断是 logits 还是概率；加可学习缩放 + 学生温度
            with torch.no_grad():
                is_prob_like = bool(((x >= -1e-6).all() and (x.sum(dim=-1) - 1.0).abs().mean() < 1e-3))
            if is_prob_like:
                # 已是概率：直接取 log，仍然用可学习缩放来“校准温度”
                # 用温度等价：log_softmax(scale * logit) ~ log((prob)^scale) + const
                log_p = torch.log(x.clamp_min(eps))
                log_p = (agent.logit_scale / max(1e-6, temp_student_eff)) * log_p
                # 重新归一化到 log-softmax 口径
                log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)
            else:
                # 是 logits：标准 log-softmax（带缩放&温度）
                log_p = F.log_softmax((agent.logit_scale * x) / max(1e-6, temp_student_eff), dim=-1)

            # KL(Q||P) 与诊断
            kl_tb = (q * (q.log() - log_p)).sum(dim=-1)          # [T,B]
            loss_qubits = kl_tb.mean()

            Hq_tb = (-(q * q.clamp_min(eps).log())).sum(dim=-1)  # [T,B]
            Hq = Hq_tb.mean()
            KL = loss_qubits
            with torch.no_grad():
                top1_q = q.argmax(dim=-1)
                top1_p = log_p.argmax(dim=-1)
                top1_acc = (top1_q == top1_p).float().mean()

            # ====== 回归：梯度 & 角度 —— #
            pred_grad = predictions['gradient'].float()
            loss_gradient = F.mse_loss(pred_grad.squeeze(-1), expert_grad)

            mu_pred = torch.nan_to_num(predictions['mu'].float().squeeze(), nan=0.0, posinf=1e4, neginf=-1e4)
            phi_tgt = torch.nan_to_num(expert_thetas.float().squeeze(),     nan=0.0, posinf=1e4, neginf=-1e4)
            loss_angle = F.mse_loss(mu_pred, phi_tgt)

            # 总损失
            total = loss_qubits + loss_gradient + loss_angle

            optimizer.zero_grad(set_to_none=True)
            total.backward()
            if grad_value_clip and grad_value_clip > 0:
                for p in agent.parameters():
                    if p.grad is not None:
                        p.grad.data.clamp_(-grad_value_clip, grad_value_clip)
            if grad_norm_clip and grad_norm_clip > 0:
                torch.nn.utils.clip_grad_norm_(agent.parameters(), max_norm=grad_norm_clip)
            optimizer.step()

            # 累计（转标量）
            tot        += float(total.item())
            tot_qubit  += float(loss_qubits.item())
            tot_grad   += float(loss_gradient.item())
            tot_angle  += float(loss_angle.item())
            sum_KL     += float(KL.item())
            sum_Hq     += float(Hq.item())
            sum_top1   += float(top1_acc.item())
            nb += 1

        # —— epoch 平均 —— #
        nb = max(1, nb)
        avg_total = tot/nb
        avg_qubit = tot_qubit/nb
        avg_grad  = tot_grad/nb
        avg_angle = tot_angle/nb
        avg_KL    = sum_KL/nb
        avg_Hq    = sum_Hq/nb
        avg_KLn   = avg_KL / max(avg_Hq, 1e-6)
        avg_top1  = sum_top1/nb

        print(f"Epoch {epoch+1}/{num_epochs} | "
              f"Loss={avg_total:.6f}  (KL={avg_qubit:.6f}, Grad={avg_grad:.6f}, Angle={avg_angle:.6f}) | "
              f"[Diag] KL={avg_KL:.4f}  KL/H(q)={avg_KLn:.3f}  H(q)={avg_Hq:.3f}  "
              f"top1_acc={avg_top1:.3f}  logit_scale={float(agent.logit_scale.data):.3f}")

        history['total_loss'].append(avg_total)
        history['gate_loss'].append(0.0)
        history['qubit_loss'].append(avg_qubit)
        history['gradient_loss'].append(avg_grad)
        history['angle_loss'].append(avg_angle)
        history['kl'].append(avg_KL)
        history['kl_over_Hq'].append(avg_KLn)
        history['Hq'].append(avg_Hq)
        history['top1_acc'].append(avg_top1)
        history['logit_scale'].append(float(agent.logit_scale.data))

    print("--- Behavioral Cloning Finished ---")
    return history
@hydra.main(config_path="configs", config_name="train", version_base="1.1")
def main(config: DictConfig):
    
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {DEVICE}")
    mode = "train"
    # --- 1. 生成或加载数据集 ---
    if mode == "train":
        expert_dataset, obs_rms, train_env = generate_expert_dataset(EXPERT_TRAJECTORIE_DATABASE, config)
        eval_dataset = expert_dataset  # Use same dataset for eval in this path
    else:
        train_env = VQEAnsatzEnv()
                
        state_dim = train_env.observation_space.shape[0]
        obs_rms = RunningMeanStd(shape=(state_dim,))
        obs_rms_path = config.globals.obs_stats_path_behav # 从配置中获取路径
        obs_rms_stats = np.load(obs_rms_path)
        obs_rms.mean = obs_rms_stats['mean']
        obs_rms.var = obs_rms_stats['var']
        obs_rms.count = obs_rms_stats['count']

        expert_dataset, obs_rms, train_env = generate_expert_dataset(EXPERT_TRAJECTORIE_DATABASE, config)
        eval_dataset = expert_dataset


    if mode == "train":
        # 保存 obs_rms 以便将来在 PPO 微调或推理时使用
        obs_rms_save_path = config.globals.obs_stats_path_behav
        np.savez(obs_rms_save_path, mean=obs_rms.mean, var=obs_rms.var, count=obs_rms.count)
        print(f"Observation normalization stats saved to: {obs_rms_save_path}")

    pytorch_dataset = ExpertDataset(expert_dataset)
    eval_pytorch_dataset = ExpertDataset(eval_dataset)
    # 注意：这里的 collate_fn 是默认的，对于复杂的 static_info 可能需要自定义
    dataloader = DataLoader(pytorch_dataset, batch_size=1, shuffle=False, collate_fn=pytorch_dataset.callable)
    eval_dataset = DataLoader(eval_pytorch_dataset, batch_size=1, shuffle=False, collate_fn=pytorch_dataset.callable)
    # --- 2. 初始化模型和优化器 ---
    state_dim = train_env.observation_space.shape[0]
    action_dim = [train_env.action_space[0].n, train_env.action_space[1].n, train_env.action_space[2].shape[0]] # [gate_type, edge_index, theta]
    hidden_dim = 256
    
    # 我们只需要 Agent 部分，所以只初始化它
    _train_cfg = config.training
    if not hasattr(_train_cfg, 'agent_learning_rate'):
        _train_cfg = config
    hetero_mode = getattr(_train_cfg, 'hetero_mode', False)
    hetero_mode = hetero_mode if hetero_mode is not None else False
    agent = PPO_MLP(state_dim, action_dim, hidden_dim, hetero_mode=hetero_mode).to(DEVICE)
    print(f"[DEBUG main] hetero_mode={hetero_mode}, hetero_mode type={type(hetero_mode)}")

    # m = torch.load(config.globals.agent_path, weights_only=False)
    if mode == "train":
        pass
    else:
        m = torch.load(config.globals.agent_path)
        agent.load_state_dict(m, strict=False)
    
    # Guard: ensure config.training is a proper config object, not a string "train_homo_26mol"
    # This happens when Hydra override 'training=train_homo_26mol' collapses the nested key into a string
    _train_cfg = config.training
    if not hasattr(_train_cfg, 'agent_learning_rate'):
        # Fallback: training params are at config root when overrides collapse
        _train_cfg = config
        print(f"[WARN] config.training was string '{config.training}', using config root for training params")
    optimizer = optim.Adam(agent.agent.parameters(), lr=_train_cfg.agent_learning_rate)

    # --- 3. 运行训练 ---
    if mode == "train":
        loss_history = train_behavioral_cloning(agent, dataloader, optimizer, num_epochs=_train_cfg.num_epochs, device=DEVICE)
    # eval_behavioral_cloning(agent, eval_dataset, DEVICE)

    if mode == "train":

        print("--- Checking for uninitialized parameters before saving ---")
        uninitialized_params = []
        for name, param in agent.named_parameters():
            # 检查参数是否是 UninitializedParameter 的实例
            if isinstance(param, torch.nn.parameter.UninitializedParameter):
                uninitialized_params.append(name)

        if uninitialized_params:
            print("ERROR: Found uninitialized parameters:")
            for name in uninitialized_params:
                print(f"  - {name}")
            # 在这里可以决定是抛出错误还是尝试修复
            # raise RuntimeError("Cannot save model with uninitialized parameters.")
        else:
            print("All parameters are initialized. Proceeding to save.")
        # --- 4. 保存预训练好的 Agent ---
        agent_save_path = config.globals.agent_path
        torch.save(agent.state_dict(), agent_save_path)
        print(f"Pre-trained Agent saved to: {agent_save_path}")

        # --- 4. 绘制并保存损失图 ---
        output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
        plot_save_path = os.path.join(output_dir, "bc_loss_curve.png")
        plot_bc_losses(loss_history, save_path=plot_save_path)
        with open(os.path.join(config.globals.root_path, "bc_loss_history.json"), 'w') as f:
            json.dump(loss_history, f, indent=4)
def eval_behavioral_cloning(agent, dataloader, device):
    agent.eval()  # 设置模型为评估模式
    for batch in dataloader:
        hidden, states, static_infos, expert_gates, expert_qubits, expert_thetas, mask, formula = batch
        print("eval formula:",formula   )
        
        # 将数据移动到设备
        states = states.to(device)
        # static_infos 是一个字典列表，我们需要处理它
        # 在这个简化的例子中，我们假设批次中的 static_info 是一样的
        # 或者我们需要一个自定义的 collate_fn 来处理它。
        # 为简单起见，我们只取第一个样本的 static_info 并假设它适用于整个批次。
        # 这是一个简化，在实际应用中需要更复杂的批处理。
        static_info_batch = to_device(static_infos, device)
        hidden = to_device(hidden, device)
        expert_gates = expert_gates.to(device)
        expert_qubits = expert_qubits.to(device)
        expert_thetas = expert_thetas.to(device)
        mask = mask.to(device)

        # --- Forward Pass ---
        # 模型的输入需要 (seq_len, batch_size, dim)
        # DataLoader 默认 batch_first=True
        # states = states.unsqueeze(0) # 添加 seq_len 维度

        gate_logits, qubit_logits_list, [mu, _], _, _ = agent.pi(states, hidden, static_info_batch)
        
        # --- Calculate Loss ---
        # Squeeze dimensions for loss calculation: (seq_len, batch_size, ...) -> (batch_size, ...)
        gate_logits = gate_logits
        mu = mu.squeeze().cpu().detach().numpy()
        gate = np.c_[torch.argmax(F.softmax(gate_logits, dim=-1), -1).ravel().cpu().numpy(),expert_gates.ravel().cpu().numpy()]
        print(gate)
        ac = []
        for i in range(len(qubit_logits_list)):
            qubit_logits = qubit_logits_list[i]
            ac.append(torch.argmax(F.softmax(qubit_logits, dim=-1), -1).ravel().cpu().numpy())
        ac = np.c_[ac]
        print(ac, )
        print(expert_qubits.squeeze().cpu().numpy().T)
        print(np.c_[mu, expert_thetas.squeeze().cpu().numpy()])
def plot_bc_losses(history: dict, save_path: str = None):
    """
    绘制行为克隆训练过程中的损失曲线。

    Args:
        history (dict): 包含损失历史的字典。
        save_path (str, optional): 保存图像的文件路径。如果为 None，则只显示图像。
    """
    epochs = range(1, len(history['total_loss']) + 1)

    plt.figure(figsize=(12, 8))
    
    # 绘制总损失
    plt.plot(epochs, history['total_loss'], 'b', label='Total Loss', linewidth=2)
    
    # 绘制各个子损失
    plt.plot(epochs, history['gate_loss'], 'r--', label='Gate Loss')
    plt.plot(epochs, history['qubit_loss'], 'g--', label='Qubit Loss')
    plt.plot(epochs, history['angle_loss'], 'm--', label='Angle Loss')
    
    plt.title('Behavioral Cloning Training Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"Loss plot saved to: {save_path}")
        
    # plt.show()
    plt.close()    
if __name__ == '__main__':
    main()