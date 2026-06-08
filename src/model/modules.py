# import gymnasium as gym
from typing import Callable, Dict, Optional, Union, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from schnetpack.data.datamodule import AtomsDataModule
from schnetpack.representation import PaiNN
from schnetpack.nn.cutoff import CosineCutoff
from schnetpack.nn.radial import GaussianRBF
from schnetpack.atomistic import PairwiseDistances
import schnetpack.nn as snn
from schnetpack.representation import PaiNNInteraction, PaiNNMixing,SchNetInteraction
from torch.nn.utils.rnn import pack_padded_sequence
from torch.nn.utils.rnn import pad_packed_sequence
from torch.nn.utils.rnn import pad_sequence
import copy
from torch.distributions import Categorical, Normal
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv, Linear, GATv2Conv
import torch_geometric.nn as gnn
from torch_geometric.data import Data, Batch
from torch_geometric.utils import to_dense_batch
from typing import List, Tuple
from torch.nn.parameter import UninitializedParameter
import math
from utils import *
from training.state_features import GRAPH_DYN_DIM


# --------- 你的工具函数（保持不变） ----------
def _split_xy_interleaved_mono(batch_10: torch.Tensor):
    xs = batch_10[:, 0::2]
    ys = batch_10[:, 1::2]
    dec = xs[:, -1] < xs[:, 0]
    xs = torch.where(dec.unsqueeze(1), torch.flip(xs, [1]), xs)
    ys = torch.where(dec.unsqueeze(1), torch.flip(ys, [1]), ys)
    return xs, ys

def _normalize_xy(xs, ys, eps=1e-12):
    x_min = xs.min(1, keepdim=True).values
    x_max = xs.max(1, keepdim=True).values
    x_rng = (x_max - x_min).clamp_min(eps)
    x_s = (xs - x_min) / x_rng
    y_scale = ys.abs().mean(1, keepdim=True).clamp_min(eps)
    y_s = ys / y_scale
    return x_s, y_s, x_min, x_rng

def _lin_root(xs, ys, eps=1e-12):
    N = xs.size(0)
    X  = torch.stack([xs, torch.ones_like(xs)], -1)   # (N,5,2)
    Xt = X.transpose(1, 2)
    XtX = Xt @ X
    XtY = Xt @ ys.unsqueeze(-1)
    reg = 1e-12 * torch.eye(2, device=xs.device).expand(N,2,2)
    beta = torch.linalg.solve(XtX + reg, XtY)
    a = beta[:,0,0]; b = beta[:,1,0]
    x0 = -b / (a + eps)
    bad = a.abs() < 1e-10
    if bad.any():
        x2, y2 = xs[:, -2], ys[:, -2]
        x3, y3 = xs[:, -1], ys[:, -1]
        a2 = (y3 - y2) / (x3 - x2 + eps)
        b2 = y3 - a2 * x3
        x0_fb = -b2 / (a2 + eps)
        x0 = torch.where(bad, x0_fb, x0)
    return x0  # (N,)

def _quad_root(xs, ys, eps=1e-12):
    N = xs.size(0)
    X  = torch.stack([xs**2, xs, torch.ones_like(xs)], -1)  # (N,5,3)
    Xt = X.transpose(1, 2)
    XtX = Xt @ X
    XtY = Xt @ ys.unsqueeze(-1)
    reg = 1e-12 * torch.eye(3, device=xs.device).expand(N,3,3)
    beta = torch.linalg.solve(XtX + reg, XtY)
    A, B, C = beta[:,0,0], beta[:,1,0], beta[:,2,0]
    disc = B*B - 4*A*C
    sqrt_disc = torch.sqrt(torch.clamp(disc, min=0.0))
    r1 = (-B + sqrt_disc) / (2*A + eps)
    r2 = (-B - sqrt_disc) / (2*A + eps)
    mid = 0.5*(xs.min(1).values + xs.max(1).values)
    d1 = (r1 - mid).abs()
    d2 = (r2 - mid).abs()
    xq = torch.where(d1 <= d2, r1, r2)
    use_lin = (A.abs() < 1e-10) | (disc < 0)
    xl = _lin_root(xs, ys, eps)
    xq = torch.where(use_lin, xl, xq)
    return xq  # (N,)

# --------- 仅真值监督的极简头（无 clamp/无惩罚） ----------
class ZeroPointPredictorSupervised(nn.Module):
    """
    输入: (N,10) 交错 [x1,y1,...,x5,y5]
    输出: (N,1)  x_pred（原始坐标）
    训练: 只用真值 x_true 做 Huber/MSE；无辅助损失、无边界挤压/裁剪。
    思路: x_pred = 混合先验(softmax) + 线性残差(原域)
    """
    def __init__(self, hidden=64, delta=0.2, temp=2.0):
        super().__init__()
        self.delta = float(delta)  # 残差尺度（相对区间宽度，乘 x_rng → 原域）
        self.temp  = float(temp)   # softmax 温度（越大越接近平均）

        # 特征 = 原始10维 + 两个先验根(域内) = 12
        self.mlp = nn.Sequential(
            nn.Linear(14, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3),  # [alpha_lin, alpha_quad, r_raw]
        )
        # 让初始输出≈先验均值 & 残差≈0（稳）
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, batch_10: torch.Tensor):
        # 统一 shape
        if batch_10.dim() == 0:
            return torch.tensor(0.0, device=batch_10.device)
        if batch_10.dim() != 2 or batch_10.size(1) not in (10, 12):
            total = batch_10.numel()
            if total == 3:
                return torch.zeros(1, device=batch_10.device)
            target = 12
            if total % target == 0:
                batch_10 = batch_10.view(-1, target)
            else:
                pad_len = target - (total % target)
                batch_10 = torch.cat([batch_10, torch.zeros(pad_len, device=batch_10.device)]).view(-1, target)

        # 先验与归一化
        xs, ys = _split_xy_interleaved_mono(batch_10)
        _, _, x_min, x_rng = _normalize_xy(xs, ys)

        x_lin  = _lin_root(xs, ys)     # (N,)
        x_quad = _quad_root(xs, ys)    # (N,)
        x_lin_hat  = (x_lin  - x_min.squeeze(1)) / x_rng.squeeze(1)   # (N,)
        x_quad_hat = (x_quad - x_min.squeeze(1)) / x_rng.squeeze(1)   # (N,)

        # 特征拼接
        feat = torch.cat([batch_10,
                          x_lin_hat.unsqueeze(1),
                          x_quad_hat.unsqueeze(1)], dim=1)            # (N,12)
        alpha_lin, alpha_quad, r_raw = self.mlp(feat).split(1, dim=1) # (N,1)x3

        # 先验混合（仅靠主损失学习，不做门控损失）
        w = F.softmax(torch.cat([alpha_lin, alpha_quad], 1) / self.temp, dim=1)  # (N,2)
        x_prior_hat = (w[:,0:1]*x_lin_hat.unsqueeze(1) +
                       w[:,1:2]*x_quad_hat.unsqueeze(1))                        # (N,1)

        # 残差（原域），不 tanh、不 clamp
        dx_abs = r_raw * (self.delta * x_rng)                                    # (N,1)

        # 反归一化得到最终预测
        x_pred = x_min + x_prior_hat * x_rng + dx_abs                            # (N,1)
        return x_pred

class AttentionPooling(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        # 创建一个可学习的查询向量 (query vector)
        self.query = nn.Parameter(torch.randn(1, 1, hidden_dim))
        # Multi-head Attention 层
        self.attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=False)

    def forward(self, seq_tensor):
        # seq_tensor shape: (S, B, D)
        # self.query shape: (1, 1, D)
        
        # 将 query 扩展到与 batch size 匹配
        # query shape: (1, B, D)
        query_expanded = self.query.expand(-1, seq_tensor.size(1), -1)
        
        # MultiheadAttention 输入: query, key, value
        # 在自注意力池化中，key 和 value 都是输入序列本身
        # attn_output shape: (1, B, D)
        # attn_weights shape: (B, 1, S) - 每个序列元素的权重
        attn_output, attn_weights = self.attention(
            query=query_expanded, 
            key=seq_tensor, 
            value=seq_tensor
        )
        return attn_output  # 返回 shape: (B, D)

class QubitEmbedding(nn.Module):
    """
    Create an embedding layer for qubit indices.
    Args:
        qubit_dim (int): Number of qubits.
        hidden_dim (int): Dimension of the hidden layer.
    Returns:
        nn.Embedding: Embedding layer for qubit indices.
    """
    def __init__(self, 
                 n_atom_basis, 
                 n_interactions, 
                 radial_basis, 
                 cutoff_fn,
                 n_filters = None,
                 activation = F.silu,
                 shared_interactions: bool = False,
                 shared_filters: bool = False,
                 epsilon: float = 1e-8,
                 ):
        super(QubitEmbedding, self).__init__()
        self.n_atom_basis = n_atom_basis
        self.n_filters = n_filters if n_filters is not None else self.n_atom_basis
        self.n_interactions = n_interactions
        self.cutoff_fn = cutoff_fn
        self.cutoff = cutoff_fn.cutoff
        self.radial_basis = radial_basis

        self.embedding = nn.Linear(3, n_atom_basis, bias=False)  # Embedding for atomic numbers
        # initialize filter layers
        self.share_filters = shared_filters
        self.filter_net = snn.Dense(
            self.radial_basis.n_rbf,
            self.n_interactions * n_atom_basis * 3,
            activation=None,
        )
        # # initialize interaction blocks
        # self.interactions = snn.replicate_module(
        #     lambda: PaiNNInteraction(
        #         n_atom_basis=self.n_atom_basis, activation=activation
        #     ),
        #     self.n_interactions,
        #     shared_interactions,
        # )
        # self.mixing = snn.replicate_module(
        #     lambda: PaiNNMixing(
        #         n_atom_basis=self.n_atom_basis, activation=activation, epsilon=epsilon
        #     ),
        #     self.n_interactions,
        #     shared_interactions,
        # )
                # initialize interaction blocks
        self.interactions = snn.replicate_module(
            lambda: SchNetInteraction(
                n_atom_basis=self.n_atom_basis,
                n_rbf=self.radial_basis.n_rbf,
                n_filters=self.n_filters,
                activation=activation,
            ),
            n_interactions,
            shared_interactions,
        )
        self.extract = nn.LSTM(input_size=n_atom_basis, hidden_size=n_atom_basis, batch_first=False)

    def forward(self, inputs: Dict[str, torch.Tensor]
    ):
        # get tensors from input dictionary
        lengths = inputs["lengths"]  # 每一个分子的量子轨道数目
        steps = copy.copy(inputs.get("steps"))  # 每一个分子的量子轨道数目
        atomic_numbers = inputs["Z"]#qubit 的属性
        r_ij = inputs["Rij"]# 每条量子比特线路的距离
        idx_i = inputs["idx_i"]# 索引i与索引j关联，每一个i与j对应
        idx_j = inputs["idx_j"]
        n_atoms = atomic_numbers.shape[0]# 表示总共有多少量子比特
        if steps is not None:
            steps.insert(0, 0)  # 
            steps = torch.cumsum(torch.tensor(steps), dim=0).to(r_ij.device)  # 累加每个分子的量子比特数目
        # compute atom and pair features
        # d_ij = torch.norm(r_ij, dim=1, keepdim=True)
        # dir_ij = r_ij / d_ij
        # phi_ij = self.radial_basis(d_ij)
        # fcut = self.cutoff_fn(d_ij)

        # compute pair features
        d_ij = r_ij
        f_ij = self.radial_basis(d_ij)
        rcut_ij = self.cutoff_fn(d_ij)

        # compute initial embeddings
        x = self.embedding(atomic_numbers)
        # x = x.unsqueeze(1)

        # compute interaction blocks and update atomic embeddings
        for interaction in self.interactions:
            v = interaction(x, f_ij, idx_i, idx_j, rcut_ij)
            x = x + v
        x = x.unsqueeze(1)
        pad_length = None
        # split to every molecule, need to use lstm
        if len(lengths) == 1:
            # predict or collect statge
            output, (h_n, c_n) = self.extract(x)# output shape [8,1,128]
            # output = output[-1,:,:].unsqueeze(0)  # [batch_size, n_atom_basis]
            mask = None
        else:
            cum = inputs["cum"]
            seqs = []
            x = x.squeeze(1)
            for index in range(len(lengths)):
                seqs.append(x[cum[index]:cum[index+1]])
            padded_seqs = pad_sequence(seqs, batch_first=False)
            packed_input = pack_padded_sequence(padded_seqs, lengths.cpu(), batch_first=False, enforce_sorted=False)
            packed_output, (h_n, c_n) = self.extract(packed_input)
            output, output_lengths = pad_packed_sequence(packed_output, batch_first=False)# output shape[轨道数,未填充数据的step,隐变量维度]
            step_seqs = []
            length_seq = []
            for index in range(len(steps)-1):
                step_seqs.append(output[:,steps[index]:steps[index+1],:].permute(1, 0, 2))  # [batch_size, n_atom_basis, seq_len]
                length_seq.append(output_lengths[steps[index]:steps[index+1]])  # [batch_size, seq_len]
            output = pad_sequence(step_seqs, batch_first=True).permute(1,0,2,3).reshape(-1, output.shape[0], output.shape[2]).permute(1,0,2)  #把seq len放到前边，然后压缩
            output_lengths = pad_sequence(length_seq, batch_first=True).permute(1, 0).ravel()
            output = output.to(r_ij.device)  # [batch_size, n_atom_basis, seq_len]
            output_lengths = output_lengths.to(r_ij.device)  # [batch_size, seq_len]
            # row_index = torch.arange(output.shape[1])
            # output = output[output_lengths-1, row_index, :]  # 取最后的元素，得到每个分子的输出
            # output = output.reshape(20, 16, self.n_atom_basis)  # [batch_size, n_atom_basis]
            orbitals = torch.arange(output.shape[0]).to(output.device) # 轨道数目
            mask = orbitals.unsqueeze(1) < output_lengths.unsqueeze(0).to(output.device)  # [n_orbitals, batch_size*steps]
            output_lengths[output_lengths == 0] = 1  # 将长度为0的轨道长度设置为1   
            pad_length = output_lengths
            # output[~mask] = -1e9 # 只保留有效的轨道输出,

        # collect results
        return output,mask,pad_length

class EdgeAttrAdapterV1(nn.Module):
    def __init__(self, out_dim):
        super().__init__()
        self.out_dim = out_dim
        self._lin = None  # 懒初始化

    def forward(self, x):  # x: [E, d_in]
        if x is None:
            return None
        E, d_in = x.shape
        if (self._lin is None) or (self._lin.in_features != d_in):
            self._lin = nn.Linear(d_in, self.out_dim).to(x.device)
            nn.init.xavier_uniform_(self._lin.weight); nn.init.zeros_(self._lin.bias)
        return self._lin(x)
class EdgeAttrAdapterV2(nn.Module):
    def __init__(self, out_dim):
        super().__init__()
        self.out_dim = out_dim
        # 1. 注册一个未初始化的权重和偏置
        # UninitializedParameter 告诉 PyTorch: "这里未来会有一个参数，
        # 但我现在不知道它的形状，请先占个位"。
        self.weight = UninitializedParameter()
        self.bias = UninitializedParameter()

    def forward(self, x):
        if x is None:
            return None
        
        # 2. 检查参数是否已初始化
        # isinstance 检查是必须的，因为初始化后它们会变成 nn.Parameter
        if isinstance(self.weight, UninitializedParameter):
            d_in = x.shape[-1]
            # 3. 实例化真正的参数
            # .materialize() 方法会用给定的形状创建一个真正的 nn.Parameter
            # 并替换掉 UninitializedParameter 占位符。
            # 这个过程对于 PyTorch 的参数管理系统是透明的。
            self.weight.materialize((self.out_dim, d_in))
            self.bias.materialize((self.out_dim,))
            
            # 4. 手动初始化
            with torch.no_grad():
                nn.init.xavier_uniform_(self.weight)
                nn.init.zeros_(self.bias)

        # 5. 使用 F.linear 进行计算
        return F.linear(x, self.weight, self.bias)

    # (可选但推荐) 添加一个 extra_repr 来显示参数状态
    def extra_repr(self) -> str:
        if isinstance(self.weight, UninitializedParameter):
            return f"out_dim={self.out_dim}, in_dim=UNINITIALIZED"
        else:
            return f"out_dim={self.out_dim}, in_dim={self.weight.shape[1]}"

class EdgeAttrAdapter(nn.Module):
    # 在 __init__ 中增加 in_dim 参数
    def __init__(self, in_dim, out_dim):
        super().__init__()
        # 不再懒惰，直接创建线性层
        self._lin = nn.Linear(in_dim, out_dim)
        nn.init.xavier_uniform_(self._lin.weight)
        nn.init.zeros_(self._lin.bias)

    def forward(self, x):
        if x is None:
            return None
        return self._lin(x)

class AttentionGNNScorer(nn.Module):
    def __init__(self, hidden_channels, num_edge_features, heads, EDGE_DIM_UNIFIED=5, pool_node_type="orb"):
        super().__init__()
        self.pool_node_type = pool_node_type
        self.hidden_channels = hidden_channels
        self.heads = heads

        # 初始特征嵌入层
        self.orb_lin = Linear(-1, hidden_channels * heads)
        
        # 用于初始化 'pair' 类型节点特征的聚合层
        self.occ_pair_aggregator = SAGEConv(-1, hidden_channels * heads, aggr='mean')
        self.virt_pair_aggregator = SAGEConv(-1, hidden_channels * heads, aggr='mean')

        # self.edge_adapters = nn.ModuleDict({
        #     "occ2virt": EdgeAttrAdapter(out_dim=num_edge_features),  # 你希望喂给 GAT 的固定维
        #     "orb2orb":  EdgeAttrAdapter(out_dim=1),                  # orb-couple 固定 1 维
        # })

        self.edge_adapters = nn.ModuleDict({
            "occ2virt": EdgeAttrAdapter(in_dim=5, out_dim=EDGE_DIM_UNIFIED),#注意变更参数时需要修改
            "orb2orb":  EdgeAttrAdapter(in_dim=1, out_dim=EDGE_DIM_UNIFIED),#注意变更参数时需要修改
        })

        # === GNN Block 1 ===
        conv1_layers = {
            ('occ_pair', 'to', 'virt_pair'): GATv2Conv(
                in_channels=-1, out_channels=hidden_channels, heads=heads,
                add_self_loops=False, edge_dim=EDGE_DIM_UNIFIED
            ),
            ('orb', 'couple', 'orb'): GATv2Conv(
                in_channels=-1, out_channels=hidden_channels, heads=heads,
                add_self_loops=False, edge_dim=EDGE_DIM_UNIFIED
            ),
        }
        # 添加反向边和无边特征的关系
        # conv1_layers[('orb', 'rev_couple', 'orb')] = GATv2Conv(
        #     in_channels=-1, out_channels=hidden_channels, heads=heads,
        #     add_self_loops=False, edge_dim=EDGE_DIM_UNIFIED
        # )
        relations_no_edge_features = [
            ('orb', 'member', 'occ_pair'), ('orb', 'member', 'virt_pair'),
            ('occ_pair', 'rev_member', 'orb'), ('virt_pair', 'rev_member', 'orb')
        ]
        for rel in relations_no_edge_features:
            conv1_layers[rel] = GATv2Conv(-1, hidden_channels, heads=heads, add_self_loops=False)
        self.conv1 = HeteroConv(conv1_layers, aggr='sum')
        
        # 第一层后的归一化层
        self.norm1 = nn.ModuleDict({
            'orb': nn.LayerNorm(hidden_channels * heads),
            'occ_pair': nn.LayerNorm(hidden_channels * heads),
            'virt_pair': nn.LayerNorm(hidden_channels * heads),
        })

        # === GNN Block 2 ===
        # 注意：为了让残差连接更容易，我们将第二层的输出维度保持为 hidden_channels * heads
        # 最后的维度投影将在 GNN 块之后进行。
        conv2_layers = {
            ('occ_pair', 'to', 'virt_pair'): GATv2Conv(
                in_channels=hidden_channels * heads, out_channels=hidden_channels, heads=heads,
                add_self_loops=False, edge_dim=EDGE_DIM_UNIFIED
            ),
            ('orb', 'couple', 'orb'): GATv2Conv(
                in_channels=hidden_channels * heads, out_channels=hidden_channels, heads=heads,
                add_self_loops=False, edge_dim=EDGE_DIM_UNIFIED
            ),
        }
        # conv2_layers[('orb', 'rev_couple', 'orb')] = GATv2Conv(
        #     in_channels=hidden_channels * heads, out_channels=hidden_channels, heads=heads,
        #     add_self_loops=False, edge_dim=EDGE_DIM_UNIFIED
        # )
        for rel in relations_no_edge_features:
            conv2_layers[rel] = GATv2Conv(hidden_channels * heads, hidden_channels, heads=heads, add_self_loops=False)
        self.conv2 = HeteroConv(conv2_layers, aggr='sum')
        
        # 第二层后的归一化层
        self.norm2 = nn.ModuleDict({
            'orb': nn.LayerNorm(hidden_channels * heads),
            'occ_pair': nn.LayerNorm(hidden_channels * heads),
            'virt_pair': nn.LayerNorm(hidden_channels * heads),
        })

        # === GNN 输出投影层 ===
        # GNN 最终输出的维度是 hidden_channels * heads, 投影回 hidden_channels
        self.out_proj = nn.ModuleDict({
            'orb': nn.Linear(hidden_channels * heads, hidden_channels),
            'occ_pair': nn.Linear(hidden_channels * heads, hidden_channels),
            'virt_pair': nn.Linear(hidden_channels * heads, hidden_channels),
        })
        
        # === Decoder ===
        decoder_input_dim = 2 * hidden_channels + EDGE_DIM_UNIFIED + 4
        self.decoder = nn.Sequential(
            nn.LayerNorm(decoder_input_dim),
            nn.Linear(decoder_input_dim, hidden_channels),
            # 可以在这里添加更多的层和激活函数
        )

    def forward(self, data: HeteroData):
        x_dict, edge_index_dict, edge_attr_dict = data.x_dict, data.edge_index_dict, data.edge_attr_dict


        key_cv = ('occ_pair','to','virt_pair')
        if key_cv in edge_attr_dict and edge_attr_dict[key_cv] is not None:
            edge_attr_dict[key_cv] = self.edge_adapters["occ2virt"](edge_attr_dict[key_cv])

        for key in [('orb','couple','orb')]:
            if key in edge_attr_dict and edge_attr_dict[key] is not None:
                edge_attr_dict[key] = self.edge_adapters["orb2orb"](edge_attr_dict[key])

        # --- 1. 初始特征构建 ---
        orb_emb_initial = self.orb_lin(x_dict['orb'])
        
        occ_pair_target_features = torch.zeros(
            data['occ_pair'].num_nodes, orb_emb_initial.size(1), device=orb_emb_initial.device
        )
        occ_pair_emb_initial = self.occ_pair_aggregator(
             (orb_emb_initial, occ_pair_target_features),
             edge_index_dict[('orb', 'member', 'occ_pair')]
        )
        
        virt_pair_target_features = torch.zeros(
            data['virt_pair'].num_nodes, orb_emb_initial.size(1), device=orb_emb_initial.device
        )
        virt_pair_emb_initial = self.virt_pair_aggregator(
             (orb_emb_initial, virt_pair_target_features),
             edge_index_dict[('orb', 'member', 'virt_pair')]
        )

        x_dict = {
            'orb': orb_emb_initial,
            'occ_pair': occ_pair_emb_initial,
            'virt_pair': virt_pair_emb_initial,
        }
        
        # --- 2. GNN Block 1: Conv -> Residual -> Norm -> Activation ---
        x_conv1 = self.conv1(x_dict, edge_index_dict, edge_attr_dict)
        x_res1 = {}
        for key, value in x_conv1.items():
            value = value + x_dict[key]          # 残差连接
            value = self.norm1[key](value)       # 层归一化
            x_res1[key] = value.relu()           # 激活

        # --- 3. GNN Block 2: Conv -> Residual -> Norm -> Activation ---
        x_conv2 = self.conv2(x_res1, edge_index_dict, edge_attr_dict)
        x_res2 = {}
        for key, value in x_conv2.items():
            value = value + x_res1[key]          # 残差连接
            value = self.norm2[key](value)       # 层归一化
            x_res2[key] = value.relu()           # 激活

        # --- 4. GNN 输出投影 ---
        x_dict_out = {}
        for key, value in x_res2.items():
            x_dict_out[key] = self.out_proj[key](value)

        # --- 5. Decoder 部分 (保持不变) ---
        src, dst = edge_index_dict[('occ_pair', 'to', 'virt_pair')]
        target_edge_attr = edge_attr_dict.get(('occ_pair', 'to', 'virt_pair'))
        
        def _ordered(i, j):
            return (int(i), int(j)) if int(i) < int(j) else (int(j), int(i))

        oo_ei = edge_index_dict[('orb', 'couple', 'orb')]
        oo_attr = edge_attr_dict[('orb', 'couple', 'orb')]
        oo_map = {}
        oo_src, oo_dst = oo_ei[0].tolist(), oo_ei[1].tolist()
        for k, (i, j) in enumerate(zip(oo_src, oo_dst)):
            oo_map[_ordered(i, j)] = k

        rs = data['occ_pair'].pairs[src]
        pq = data['virt_pair'].pairs[dst]

        E = src.size(0)
        four_feats = torch.zeros(E, 4, device=target_edge_attr.device)
        for e in range(E):
            r, s = int(rs[e,0]), int(rs[e,1])
            p, q = int(pq[e,0]), int(pq[e,1])
            for t, (i, j) in enumerate([(r,p), (r,q), (s,p), (s,q)]):
                k = oo_map.get(_ordered(i, j), None)
                if k is not None:
                    four_feats[e, t] = oo_attr[k, 0]

        features_to_decode = torch.cat([
            x_dict_out['occ_pair'][src],
            x_dict_out['virt_pair'][dst],
            target_edge_attr,
            four_feats,
        ], dim=-1)

        # --- 6. Graph Pooling (保持不变) ---
        nodes_to_pool = x_dict_out[self.pool_node_type]
        if hasattr(data[self.pool_node_type], 'batch'):
            batch_vector = data[self.pool_node_type].batch
        else:
            num_nodes = nodes_to_pool.size(0)
            batch_vector = torch.zeros(num_nodes, dtype=torch.long, device=nodes_to_pool.device)
        
        # gnn.global_mean_pool 返回 [batch_size, hidden_channels], unsqueeze(0) 可能不再需要
        # 取决于你的 batching 方式，我们先保持原样，如果报错再调整
        graph_embedding = gnn.global_mean_pool(nodes_to_pool, batch_vector).unsqueeze(0)

        src_nodes = edge_index_dict[('occ_pair', 'to', 'virt_pair')][0]
        if hasattr(data['occ_pair'], 'batch'):
            batch_vector_for_edges = data['occ_pair'].batch[src_nodes]
        else:
            batch_vector_for_edges = torch.zeros(src_nodes.size(0), dtype=torch.long, device=src_nodes.device)

        return features_to_decode, graph_embedding, batch_vector_for_edges
class AttentionGNNScorer_V1(nn.Module):
    def __init__(self, hidden_channels, num_edge_features, heads, pool_node_type = "orb"):
        super().__init__()
        self.pool_node_type = pool_node_type
        self.orb_lin = Linear(-1, hidden_channels * heads)
        
        # --- FIX: 在 __init__ 中定义用于初始化的聚合层 ---
        # 这些层将作为模型的持久部分，并随 model.to(device) 一起移动到 GPU
        self.occ_pair_aggregator = SAGEConv(-1, hidden_channels * heads)
        self.virt_pair_aggregator = SAGEConv(-1, hidden_channels * heads)
        # --------------------------------------------------

        # 为第一层卷积正确地构建层字典
        conv1_layers = {
            ('occ_pair', 'to', 'virt_pair'): GATv2Conv(
                in_channels=-1, out_channels=hidden_channels, heads=heads,
                add_self_loops=False, edge_dim=num_edge_features
            ),
            ('orb', 'couple', 'orb'): GATv2Conv(
                in_channels=-1, out_channels=hidden_channels, heads=heads,
                add_self_loops=False, edge_dim=1
            ),
        }
        # 如果建图时用了 ToUndirected，会有反向关系：
        conv1_layers[('orb', 'rev_couple', 'orb')] = GATv2Conv(
            in_channels=-1, out_channels=hidden_channels, heads=heads,
            add_self_loops=False, edge_dim=1
        )

        relations_no_edge_features = [
            ('orb', 'member', 'occ_pair'), ('orb', 'member', 'virt_pair'),
            ('occ_pair', 'rev_member', 'orb'), ('virt_pair', 'rev_member', 'orb')
        ]
        for rel in relations_no_edge_features:
            conv1_layers[rel] = GATv2Conv(-1, hidden_channels, heads=heads, add_self_loops=False)
        self.conv1 = HeteroConv(conv1_layers, aggr='sum')

        # 为第二层卷积正确地构建层字典
        conv2_layers = {
            ('occ_pair', 'to', 'virt_pair'): GATv2Conv(
                in_channels=hidden_channels * heads, out_channels=hidden_channels, heads=1,
                concat=False, add_self_loops=False, edge_dim=num_edge_features
            ),
            ('orb', 'couple', 'orb'): GATv2Conv(
                in_channels=hidden_channels * heads, out_channels=hidden_channels, heads=1,
                concat=False, add_self_loops=False, edge_dim=1
            ),
            ('orb', 'rev_couple', 'orb'): GATv2Conv(
                in_channels=hidden_channels * heads, out_channels=hidden_channels, heads=1,
                concat=False, add_self_loops=False, edge_dim=1
            ),
        }
        for rel in relations_no_edge_features:
            conv2_layers[rel] = GATv2Conv(hidden_channels * heads, hidden_channels, heads=1, concat=False, add_self_loops=False)
        self.conv2 = HeteroConv(conv2_layers, aggr='sum')
        
        decoder_input_dim = 2 * hidden_channels + num_edge_features + 4
        self.decoder = nn.Sequential(
            nn.LayerNorm(decoder_input_dim),
            nn.Linear(decoder_input_dim, hidden_channels),
        )

    def forward(self, data: HeteroData):

        x_dict, edge_index_dict, edge_attr_dict = data.x_dict, data.edge_index_dict, data.edge_attr_dict
        orb_emb_initial = self.orb_lin(x_dict['orb'])
        
        # --- FIX: 使用在 __init__ 中定义的持久层 ---
        # 目标节点 ('pair' 类型) 没有初始特征，所以我们传入一个正确形状和设备的零张量
        occ_pair_target_features = torch.zeros(
            data['occ_pair'].num_nodes, orb_emb_initial.size(1), device=orb_emb_initial.device
        )
        occ_pair_emb = self.occ_pair_aggregator(
             (orb_emb_initial, occ_pair_target_features),
             edge_index_dict[('orb', 'member', 'occ_pair')]
        )
        
        virt_pair_target_features = torch.zeros(
            data['virt_pair'].num_nodes, orb_emb_initial.size(1), device=orb_emb_initial.device
        )
        virt_pair_emb = self.virt_pair_aggregator(
             (orb_emb_initial, virt_pair_target_features),
             edge_index_dict[('orb', 'member', 'virt_pair')]
        )
        # -----------------------------------------------

        x_dict_in = {
            'orb': orb_emb_initial.relu(),
            'occ_pair': occ_pair_emb.relu(),
            'virt_pair': virt_pair_emb.relu(),
        }
        
        x_dict_out = self.conv1(x_dict_in, edge_index_dict, edge_attr_dict)
        x_dict_out = {key: x.relu() for key, x in x_dict_out.items()}
        x_dict_out = self.conv2(x_dict_out, edge_index_dict, edge_attr_dict)
        
        src, dst = edge_index_dict[('occ_pair', 'to', 'virt_pair')]
        target_edge_attr = edge_attr_dict.get(('occ_pair', 'to', 'virt_pair'))
        

        def _ordered(i, j):
            return (int(i), int(j)) if int(i) < int(j) else (int(j), int(i))

        oo_ei = edge_index_dict[('orb', 'couple', 'orb')]
        oo_attr = edge_attr_dict[('orb', 'couple', 'orb')]  # [Eoo, 1]
        oo_map = {}
        oo_src, oo_dst = oo_ei[0].tolist(), oo_ei[1].tolist()
        for k, (i, j) in enumerate(zip(oo_src, oo_dst)):
            oo_map[_ordered(i, j)] = k

        # 2) 从结点还原 (r,s)/(p,q) —— 需要你在建图时存好：
        # data['occ_pair'].pairs: [N_occ, 2]；data['virt_pair'].pairs: [N_virt, 2]
        rs = data['occ_pair'].pairs[src]  # [E,2]
        pq = data['virt_pair'].pairs[dst]  # [E,2]

        # 3) 取四条期望：(r,p),(r,q),(s,p),(s,q)
        E = src.size(0)
        four_feats = torch.zeros(E, 4, device=target_edge_attr.device)
        for e in range(E):
            r, s = int(rs[e,0]), int(rs[e,1])
            p, q = int(pq[e,0]), int(pq[e,1])
            for t, (i, j) in enumerate([(r,p), (r,q), (s,p), (s,q)]):
                k = oo_map.get(_ordered(i, j), None)
                if k is not None:
                    four_feats[e, t] = oo_attr[k, 0]  # 一维期望

        # 4) 组装 decoder 输入
        features_to_decode = torch.cat([
            x_dict_out['occ_pair'][src],         # [E, H]
            x_dict_out['virt_pair'][dst],        # [E, H]
            target_edge_attr,                    # [E, Fe]
            four_feats,                          # [E, 4]  ← 显式注入 orb–orb 期望
        ], dim=-1)

        # features_to_decode = torch.cat([x_dict_out['occ_pair'][src], x_dict_out['virt_pair'][dst], target_edge_attr], dim=-1)
        
        nodes_to_pool = x_dict_out[self.pool_node_type]
        if hasattr(data[self.pool_node_type], 'batch'):
            # 如果存在 (即数据经过了 DataLoader 且 batch_size > 1)，直接使用
            batch_vector = data[self.pool_node_type].batch
        else:
            # 如果不存在 (即处理单个图或 batch_size=1)，手动创建
            # 所有节点都属于图 0
            num_nodes = nodes_to_pool.size(0)
            batch_vector = torch.zeros(num_nodes, dtype=torch.long, device=nodes_to_pool.device)

        graph_embedding = gnn.global_mean_pool(nodes_to_pool, batch_vector).unsqueeze(0) #针对非batch扩展成【1，1，128】

        # 找到每条目标边所属的图
        src_nodes = edge_index_dict[('occ_pair', 'to', 'virt_pair')][0]
        if hasattr(data['occ_pair'], 'batch'):
            batch_vector_for_edges = data['occ_pair'].batch[src_nodes]
        else:
            batch_vector_for_edges = torch.zeros(src_nodes.size(0), dtype=torch.long, device=src_nodes.device)

        return features_to_decode, graph_embedding, batch_vector_for_edges

class GNNExtractor(nn.Module):
    def __init__(self, hidden_channels, num_edge_features, heads, EDGE_DIM_UNIFIED=8,
                 hetero_mode: bool = True):
        super().__init__()
        self.hetero_mode = hetero_mode

        if hetero_mode:
            # Heterogeneous encoder (full model, 3 node types)
            self.encoder = AttentionGNNScorer(hidden_channels, num_edge_features, heads, EDGE_DIM_UNIFIED)
        else:
            # Homogeneous ablation encoder (single node type, GATv2Conv)
            import sys, os
            _src = os.path.join(os.path.dirname(__file__), '..', 'models')
            if _src not in sys.path:
                sys.path.insert(0, _src)
            from gnn import HomoGNN
            self.encoder = HomoGNN(hidden=hidden_channels, heads=heads, edge_dim=EDGE_DIM_UNIFIED)

        # 解码器
        encoder_edge_output_dim = 2 * hidden_channels + EDGE_DIM_UNIFIED + 4
        self.decoder = nn.Sequential(
            nn.LayerNorm(encoder_edge_output_dim),
            nn.Linear(encoder_edge_output_dim, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels) # 输出维度是 hidden_channels
        )

    def forward(self, data: Batch) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        # 1. 从编码器获取拼接的边特征、图嵌入和边的 batch 索引
        edge_features_flat, graph_embeddings, edge_batch_vector = self.encoder(data)

        if self.hetero_mode:
            # 2. 对拼接的边特征进行解码 (hetero encoder returns raw concat features)
            decoded_edges_flat = self.decoder(edge_features_flat)
        else:
            # homo encoder already applies its own decoder; features are [E, hidden]
            decoded_edges_flat = edge_features_flat

        # a) 使用 to_dense_batch 得到填充过的密集张量
        decoded_edges_dense, edge_mask = to_dense_batch(
            decoded_edges_flat,
            edge_batch_vector,
        )
        # shape: [batch_size, max_num_edges, hidden_channels]

        return decoded_edges_dense, graph_embeddings, edge_mask

# class TransBias(nn.Module):
#     def __init__(self, dim_in=256, dim_h=256, use_ln=True, tau_init=2.0, gate_init=0.2):
#         super().__init__()
#         self.q_proj = nn.Linear(dim_in, dim_h)
#         self.k_proj = nn.Linear(dim_in, dim_h)
#         self.ln_q = nn.LayerNorm(dim_h) if use_ln else nn.Identity()
#         self.ln_k = nn.LayerNorm(dim_h) if use_ln else nn.Identity()
#         self.tau = nn.Parameter(torch.tensor(float(tau_init)))
#         # 门控，防止偏置一开始过强；也可去掉
#         self.gate = nn.Sequential(nn.Linear(dim_h, dim_h), nn.Tanh(),
#                                   nn.Linear(dim_h, 1), nn.Sigmoid())
#         self._gate_init = gate_init
#         self.ban_gate = nn.Sequential(nn.Linear(dim_h, dim_h), nn.Tanh(),
#                                       nn.Linear(dim_h, 1), nn.Sigmoid())
        
#         # ====== 新增：把 gate / ban_gate 初始化到你想要的初始概率 p0 ======
#         self._init_gate(self.gate, p0=self._gate_init)      # 例如 p0=0.2
#         self._init_gate(self.ban_gate, p0=0.5)  # 如需不同，传别的 p0
#     @staticmethod
#     def _init_gate(g, p0=0.2):
#         """
#         g: nn.Sequential([Linear, Tanh, Linear, Sigmoid])
#         把最后一层 bias 设为 logit(p0)，权重小尺度，避免一开始触发 clamp。
#         """
#         assert isinstance(g, nn.Sequential) and len(g) == 4
#         lin1: nn.Linear = g[0]
#         lin2: nn.Linear = g[2]
#         with torch.no_grad():
#             # 第一层：小尺度 xavier，避免 tanh 输出太大
#             nn.init.xavier_uniform_(lin1.weight, gain=0.1)
#             nn.init.zeros_(lin1.bias)
#             # 第二层：小尺度 xavier（不要全 0，否则第一层初期几乎没梯度）
#             nn.init.xavier_uniform_(lin2.weight, gain=0.01)
#             # 设定期望初始门值 p0 ∈ (0,1)：bias = logit(p0)
#             p0 = float(min(max(p0, 1e-3), 1-1e-3))
#             lin2.bias.fill_(math.log(p0/(1.0-p0)))
#     # 修正：对非负输入做 log1p，避免 0，保证数值稳定
#     def log1p_act(self, x, T=0.05, eps=1e-6):
#         return torch.log1p((x.clamp_min(0.0)) / T).clamp_min(eps)

#     def forward(self, query_tbh, cand_tbkd, base_logits_tbk, prev_idx_tb=None, prev_grad_tb=None, valid_mask_tbk=None):
#         """
#         query_tbh      : [T,B,H]       LSTM（动作历史）隐藏向量
#         cand_tbkd      : [T,B,K,D]     候选图特征
#         base_logits_tbk: [T,B,K]       你已有的 base logits
#         valid_mask_tbk : [T,B,K] or None   pad 掩码(无效=0)
#         """

#         # 投影+归一化
#         Q    = self.ln_q(self.q_proj(query_tbh))      # [T,B,H]
#         Kemb = self.ln_k(self.k_proj(cand_tbkd))      # [T,B,K,H]

#         # 注意力式转移偏置：<Q, K>
#         bias_tbk = torch.einsum("tbh,tbkh->tbk", Q, Kemb) / self.tau.clamp_min(1e-3)

#         # 门控融合（可选）
#         gate_tb1 = self.gate(Q).clamp(0.05, 0.95)    # [T,B,1]
#         # if self._gate_init is not None:
#         #     with torch.no_grad():
#         #         gate_tb1.mul_(0).add_(self._gate_init)

#         # 先在 logits 域做 pad 掩码（防止概率域出现负数后再取 log 造成 NaN）
#         if valid_mask_tbk is not None:
#             very_neg_logits = torch.finfo(base_logits_tbk.dtype).min
#             base_logits_masked = torch.where(valid_mask_tbk.bool(), base_logits_tbk,
#                                              torch.full_like(base_logits_tbk, very_neg_logits))
#             bias_logits_masked = torch.where(valid_mask_tbk.bool(), bias_tbk,
#                                              torch.full_like(bias_tbk, very_neg_logits))
#         else:
#             base_logits_masked = base_logits_tbk
#             bias_logits_masked = bias_tbk

#         # 在概率域做门控混合（避免尺度主导）
#         p_base = F.softmax(base_logits_masked, dim=-1)  # [T,B,K]
#         p_bias = F.softmax(bias_logits_masked, dim=-1)  # [T,B,K]
#         logits_tbk = (1 - gate_tb1) * p_base + gate_tb1 * p_bias  # 此处实际上是概率 [T,B,K]

#         # 相似抑制分支（仅当提供 prev_* 时启用）
#         if (prev_idx_tb is not None) and (prev_grad_tb is not None):
#             T, B, K, H = Kemb.shape
#             device, dtype = Kemb.device, Kemb.dtype

#             # 用索引从 Kemb 取前置门向量；t=0 或无效索引(-1)置 0
#             # 掩掉无效候选 
#             if valid_mask_tbk is not None: 
#                 very_neg = torch.finfo(logits_tbk.dtype).min 
#                 logits_tbk = torch.where(valid_mask_tbk.bool(), logits_tbk, torch.full_like(logits_tbk, very_neg)) 
#             prev_query = self.ln_k(self.k_proj(prev_idx_tb)) 
#             simlar = torch.einsum("tbh,tbkh->tbk", prev_query, Kemb)                     # [T,B,K]
#             simlar_gate = self.ban_gate(prev_query).clamp(0.05, 0.95)                    # [T,B,1]
#             # if self._gate_init is not None:
#             #     with torch.no_grad():
#             #         gate_tb1.mul_(0).add_(self._gate_init)
#             # 分母数值稳定：log1p_act(prev_grad_tb) >= eps
#             denom = self.log1p_act(prev_grad_tb).expand_as(simlar)         # [T,B,K]
#             sim_logits = -simlar / denom                                                 # [T,B,K]

#             # 若有 mask，再在 logits 域屏蔽无效项
#             if valid_mask_tbk is not None:
#                 very_neg_sim = torch.finfo(sim_logits.dtype).min
#                 sim_logits = torch.where(valid_mask_tbk.bool(), sim_logits,
#                                          torch.full_like(sim_logits, very_neg_sim))

#             logits_simlar = F.softmax(sim_logits, dim=-1)                                 # [T,B,K]

#             # 概率域 convex 组合
#             logits_tbk = (1 - 0.5) * logits_tbk + 0.5 * logits_simlar     # [T,B,K]

#         # 返回 log-prob，避免 log(0)
#         return torch.log(logits_tbk.clamp_min(1e-20))


class TransBias(nn.Module):
    def __init__(self, dim_in=256, dim_h=256, use_ln=True, tau_init=2.0, gate_init=0.2):
        super().__init__()
        self.q_proj = nn.Linear(dim_in, dim_h)
        self.k_proj = nn.Linear(dim_in, dim_h)
        self.ln_q = nn.LayerNorm(dim_h) if use_ln else nn.Identity()
        self.ln_k = nn.LayerNorm(dim_h) if use_ln else nn.Identity()
        self.tau = nn.Parameter(torch.tensor(float(tau_init)))
        self.gate = nn.Sequential(nn.Linear(dim_h, dim_h), nn.Tanh(),
                                  nn.Linear(dim_h, 1), nn.Sigmoid())
        self._gate_init = gate_init

    def forward(self, query_tbh, cand_tbkd, base_logits_tbk,
                valid_mask_tbk=None,
                hist_idx_tbn=None,         # [T,B,1]  历史索引，-1 为 padding
                ):
        """
        query_tbh      : [T,B,H]
        cand_tbkd      : [T,B,K,D]
        base_logits_tbk: [T,B,K]
        valid_mask_tbk : [T,B,K] 或 None
        hist_idx_tbn   : [T,B,1] 或 None（-1 padding 即可）
        """
        # 投影+归一化
        Q    = self.ln_q(self.q_proj(query_tbh))      # [T,B,H]
        Kemb = self.ln_k(self.k_proj(cand_tbkd))      # [T,B,K,H]

        # 注意力式偏置
        bias_tbk = torch.einsum("tbh,tbkh->tbk", Q, Kemb) / self.tau.clamp_min(1e-3)

        # 门控融合（保持你的逻辑）
        gate_tb1 = self.gate(Q).clamp(0.05, 0.95)    # [T,B,1]
        if self._gate_init is not None:
            with torch.no_grad():
                gate_tb1.mul_(0).add_(self._gate_init)

        logits_tbk = (1 - gate_tb1) * base_logits_tbk + gate_tb1 * bias_tbk  # [T,B,K]

        # 先在 logits 域应用候选有效性掩码
        if valid_mask_tbk is not None:
            very_neg = torch.finfo(logits_tbk.dtype).min
            logits_tbk = torch.where(valid_mask_tbk.bool(), logits_tbk,
                                     torch.full_like(logits_tbk, very_neg))


        if hist_idx_tbn is not None:
            T, B, K = logits_tbk.shape
            device  = logits_tbk.device

            # 以 valid_mask 作为“合法集合”初始化 keep_mask（没有就全 True）
            if valid_mask_tbk is not None:
                keep_mask_tbk = valid_mask_tbk.bool().clone()   # [T,B,K]
            else:
                keep_mask_tbk = torch.ones(T, B, K, dtype=torch.bool, device=device)
            hist_idx_tbn = hist_idx_tbn.long()  # [T,B]    
            if self.training:
                # 训练时，屏蔽所有历史动作,克隆学习不能屏蔽
                # pass
                for b in range(B):
                    hist_row = hist_idx_tbn[:, b]
                    valid_indices = hist_row[hist_row >= 0]
                    valid_indices_list = valid_indices.tolist()
                    for t in range(T):
                        valid_i = valid_indices_list[:t]
                        if len(valid_i) > 0:
                            keep_mask_tbk[t, b, valid_i] = False  # 屏蔽：历史动作
            else:
                # 推理时，只屏蔽最后一步动作
                for b in range(B):
                    hist_row = hist_idx_tbn[:, b]
                    valid_indices = hist_row[hist_row >= 0]
                    valid_indices_list = valid_indices.tolist()
                    if len(valid_indices_list) > 0:
                        keep_mask_tbk[:, b, valid_indices_list] = False  # 屏蔽：最后一步动作

            # 统一一次在 logits 域应用掩码（保留=True，屏蔽=False）
            logits_tbk = logits_tbk.masked_fill(~keep_mask_tbk, -1e9)

        return logits_tbk

class SetNormEdges(nn.Module):
    """x: [K,T,B,H] 或 [T,B,K,H]; mask: [T,B,K]"""
    def __init__(self, eps=1e-5): 
        super().__init__(); self.eps = eps
    def forward(self, x_KTBH, mask_TBK):
        # 统一到 [T,B,K,H]
        x_TBKH = x_KTBH.permute(1, 2, 0, 3)
        m = mask_TBK.float().unsqueeze(-1)                  # [T,B,K,1]
        denom = m.sum(dim=2, keepdim=True).clamp_min(1.0)   # [T,B,1,1]
        mean  = (x_TBKH * m).sum(2, keepdim=True) / denom
        var   = ((x_TBKH - mean)**2 * m).sum(2, keepdim=True) / denom
        x_TBKH = (x_TBKH - mean) / (var.sqrt() + self.eps)
        return x_TBKH.permute(2, 0, 1, 3)                   # 还原回 [K,T,B,H]
class CardinalityTemp(nn.Module):
    """τ(E,g) = exp(log_tau0) * (E/E_ref)^gamma + softplus(Linear(g))"""
    def __init__(self, graph_dim):
        super().__init__()
        self.log_tau0 = nn.Parameter(torch.tensor(0.0))  # ≈ ln(1)
        self.gamma_E  = nn.Parameter(torch.tensor(0.0))  # E 缩放
        self.g2tau    = nn.Linear(graph_dim, 1, bias=False)
        self.softplus = nn.Softplus()
    def forward(self, E_TB, g_TBH):
        # E_TB: [T,B], g_TBH: [T,B,H]
        E = E_TB.clamp_min(1.).float()
        E_ref = E.mean()  # 也可用 EMA，全局更稳
        tau_base = torch.exp(self.log_tau0) * (E / E_ref).pow(self.gamma_E)      # [T,B]
        tau_graph = self.softplus(self.g2tau(g_TBH)).squeeze(-1)                 # [T,B]
        tau = (tau_base + tau_graph).clamp_min(1e-3)
        return tau
class Agent(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256, hetero_mode=True):
        super(Agent, self).__init__()
        self.hetero_mode = hetero_mode
        self.state_dim = state_dim  # store for forward truncation logic
        gate_dim, qubit_dim, theta_dim = action_dim  # 三个维度，门类型[需要给出几个门]、量子比特、角度
        hidden_channels, num_edge_features, heads = hidden_dim, 16, 4
        self.hidden_dim = hidden_dim
        # --- GNN encoder layers 获取分子层面的信息---
        cutoff = 5.0
        gRBF = GaussianRBF(20, cutoff=cutoff)
        cCutoff = CosineCutoff(cutoff)
        self.fdistance = PairwiseDistances()
        self.paiNN = PaiNN(n_atom_basis=hidden_dim, n_interactions=3, radial_basis=gRBF, cutoff_fn=cCutoff)
        self.priori_embed = nn.LSTM(hidden_dim, hidden_dim, batch_first=False)

        # --- Actor MLP Layers 获取简单的观测信息---
        self.normal_state_encoder = nn.Linear(state_dim, hidden_dim)
        self.gate_encoder = nn.Embedding(gate_dim, hidden_dim) # 用于编码门类型
        self.qubit_encoder = nn.Linear(1, hidden_dim)
        self.qubit_pipe = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.phi = nn.Linear(2, hidden_dim)
        self.x_down_proj = nn.Sequential(
            nn.LeakyReLU(),
            nn.Linear(hidden_dim * 4, hidden_dim*2)
        )

        # --- 处理当前图信息 (hetero_mode controls hetero vs homo GNN) ---
        self.current_graph_encoder = GNNExtractor(
            hidden_channels, num_edge_features, heads,
            hetero_mode=hetero_mode
        )

        self.history_encoder = nn.LSTM(hidden_dim, hidden_dim, batch_first=False) # 联合历史信息编码，当前图的embed,之前图作为隐状态
        self.history_down = nn.Linear(hidden_dim, hidden_dim)
        self.graph_proj = nn.Linear(hidden_dim, hidden_dim)  # project to same dim for hetero mode compatibility
        self.graph_info_norm = nn.LayerNorm(hidden_dim)
        # 轨道对预测
        self.setnorm_edges = SetNormEdges()
        self.card_temp = CardinalityTemp(hidden_dim)
        self.edge_norm = nn.LayerNorm(hidden_dim)
        self.qubit_project = nn.Linear(hidden_dim, 1)
        self.trans = TransBias(hidden_dim, hidden_dim)
        self.gate_head = nn.Linear(hidden_dim * 2, gate_dim)  # gate projection head
        
        # 梯度预测头
        self.normal_info_norm = nn.LayerNorm(hidden_dim)
        self.qubit_info_norm = nn.LayerNorm(hidden_dim)
        self.gradient_predictor = nn.Linear(hidden_dim*2, 12)
        self.gradient_predictor = nn.Linear(hidden_dim*2, 12)

        self.phi_head = ZeroPointPredictorSupervised(hidden_dim)
        self.gradient_encoder = nn.Sequential(
            nn.Linear(12, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )#nn.Linear(1, hidden_dim // 2)
        # self.gradient_direction_head = nn.Linear(hidden_dim*3, 2)
        # self.gradient_encoder = nn.Sequential(
        #     nn.Linear(1, hidden_dim // 2),
        #     nn.LayerNorm(hidden_dim // 2),
        #     nn.SiLU(),
        # )#nn.Linear(1, hidden_dim // 2)
        # self.combinded_down = nn.Sequential(
        #     nn.Linear(hidden_dim*3, hidden_dim // 2),
        #     # nn.Linear(hidden_dim // 2, 1),
        #     # nn.LeakyReLU(),
        #     nn.LayerNorm(hidden_dim // 2),
        #     nn.SiLU(),

        # )#nn.Seq(hidden_dim*3, hidden_dim // 2)

        # Phi 预测头
        phi_head_input_dim = hidden_dim
        # self.phi_head = nn.Sequential(
        #     nn.Linear(phi_head_input_dim, hidden_dim),
        #     nn.LeakyReLU(),
        #     nn.Linear(hidden_dim, 1)
        # )
        self.kappa_head = nn.Sequential(
            nn.Linear(phi_head_input_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.mu_eps_frac = 1e-4
        # with torch.no_grad():
        #     # 例如用 0.03 rad 作为先验均值（请换成你数据的均值）
        #     mu_bar = 0.05
        #     eps = self.mu_eps_frac * torch.pi
        #     p = (mu_bar / torch.pi - self.mu_eps_frac) / max(1 - 2*self.mu_eps_frac, 1e-8)
        #     p = min(max(p, 1e-4), 1 - 1e-4)
        #     b_mu = math.log(p) - math.log(1 - p)
        #     nn.init.constant_(self.phi_head[-1].bias, b_mu)
        # self.log_std = nn.Parameter(torch.ones(1))  # 可学习的 log_std 参数,*-0.5太小，一些新情况接不住

    def gate_info_process(self, gate_info, x):
        gate_type = gate_info.get("gate_type", None)  # 添加量子门类型[1,1]
        wires =  gate_info.get("wires", None)  # 添加量子门类型
        phi = gate_info.get("phi", None)  # 添加量子门类型
        seq = x.shape[0]  # circuit_steps (defined early for both branches)
        if gate_type is None:
            return x, None
        if gate_type.numel() == 0:  # empty tensor, B=0 edge case
            batch_size = x.shape[1]
            gate_info_empty = torch.zeros(1, batch_size, 256, device=x.device, dtype=x.dtype)
            hx_empty = torch.zeros(1, batch_size, 256, device=x.device, dtype=x.dtype)
            phi_info_empty = torch.zeros(1, batch_size, 256, device=x.device, dtype=x.dtype)
            # Expand to [seq, batch, D] via repeat
            gate_info_empty = gate_info_empty.repeat(seq, 1, 1)  # [1, batch, D] -> [seq, batch, D]
            hx_empty = hx_empty.repeat(seq, 1, 1)
            phi_info_empty = phi_info_empty.repeat(seq, 1, 1)
            x = torch.concatenate([x, gate_info_empty, hx_empty, phi_info_empty], dim=-1)
            return x, hx_empty  # [1, batch, D] - kept as 3D for shape[1] batch access
        else:
            gate_info = self.gate_encoder(gate_type)# 1,1,128 ->512
            gate_info = gate_info.squeeze(2)  # [1, B, 1, 256] -> [1, B, 256]
            wiresx, (hx, cx) = self.qubit_pipe(F.tanh(self.qubit_encoder(wires.float())))
            # wiresx is [seq, B_wires, hidden]; hx is [num_layers, B_wires, hidden]
            # Keep B at dim=1: use wiresx (seq outputs) or expand hx to match wires batch
            hx_expanded = hx  # [1, B, hidden] — use hx which matches wires B
            if hx_expanded.shape[1] != wires.shape[1]:
                hx_expanded = hx_expanded.repeat(1, wires.shape[1], 1)  # [1, 1, 256] -> [1, B, 256]
            phi_info = self.phi(phi)
            # homo mode: expand gate_type/wires/phi to match wires B for multi-wire gates.
            # Check gate_type.shape[1] == 3 (DoubleExcitation) or wires.shape[1] > 1 for expansion.
            if not self.hetero_mode and gate_type.shape[1] == 3:
                # homo mode with DoubleExcitation: gate_type B=3 indicates multi-wire gate
                # phi_info already has B=3 from phi(Linear)(phi with B=3)
                phi_info = phi_info  # already B=3
                gate_info = gate_info.repeat(1, wires.shape[1], 1)  # [1,1,D] -> [1,3,D]
                hx_expanded = hx_expanded.repeat(1, wires.shape[1], 1)  # [1,1,D] -> [1,3,D]
            elif not self.hetero_mode and phi_info.shape[1] == 1 and wires.shape[1] > 1:
                # SingleExcitation with wires B>1
                phi_info = phi_info.repeat(1, wires.shape[1], 1)  # [1,1,D] -> [1,B,D]
                gate_info = gate_info.repeat(1, wires.shape[1], 1)  # [1,1,D] -> [1,B,D]
                hx_expanded = hx_expanded.repeat(1, wires.shape[1], 1)  # [1,1,D] -> [1,B,D]
            # In hetero mode with B=1 homo data: replicate gate_type/wires/phi to B=3
            import sys
            print(f"DBG hetero_block ENTRY: x_B={x.shape[1]}, gate_type={gate_type.shape}, wires_B={wires.shape[1]}, seq={seq}, hetero_mode={self.hetero_mode}", file=sys.stderr)
            print(f"DBG hetero_block: hetero={self.hetero_mode} gate_type={gate_type.shape} wires={wires.shape}", file=sys.stderr)
            # hetero_block: handle last_idx assignment for all cases
            # - hetero_mode + B=1 homo data: expand wires to B=3
            # - homo mode with DoubleExcitation (gate_type B=3): use wires directly
            # - homo mode with SingleExcitation (gate_type B=1): use wires directly
            last_idx = None
            last_idx_set = False
            if self.hetero_mode and gate_type.shape[1] == 3:
                # hetero mode with DoubleExcitation: gate_type B=3 is wire pairs count, NOT batch.
                # x has B=20 (hetero encoder output). Expand gate_info/hx/phi to B=x.shape[1] to match x.
                import sys
                print(f"DBG DoubleExcite START: gate_info={gate_info.shape}, phi_info={phi_info.shape}, hx_expanded={hx_expanded.shape}, x={x.shape}", file=sys.stderr)
                wires_expanded = wires  # [1, 3, 1]
                w = wires.squeeze(0)  # [3, 1]
                last_idx = w[:1, :].transpose(0, 1)  # [1, 1] - first wire only for B=1
                last_idx_set = True
                # hetero DoubleExcitation: phi_info has [1, 3, 256] = 3 wire pairs. Cycle wire pairs to B=20.
                print(f"DBG DoubleExcite PRE-expand: phi_info.shape={phi_info.shape}, phi_info[:,:,0]={phi_info[0,:,0]}", file=sys.stderr)
                phi_info = phi_info.permute(0, 2, 1)  # [1, 3, 256] -> [1, 256, 3]
                phi_repeats = (x.shape[1] + phi_info.shape[2] - 1) // phi_info.shape[2]
                phi_info = phi_info.repeat(1, phi_repeats, 1)[:, :, :x.shape[1]]
                phi_info = phi_info.permute(0, 2, 1)  # [1, 256, target_B] -> [1, target_B, 256]
                print(f"DBG DoubleExcite POST-expand: phi_info.shape={phi_info.shape}", file=sys.stderr)
                # gate_info: cycle wire pairs to expand B=3 to B=20
                gate_info = gate_info.permute(0, 2, 1)  # [1, 3, 256] -> [1, 256, 3]
                gate_repeats = (x.shape[1] + gate_info.shape[2] - 1) // gate_info.shape[2]
                gate_info = gate_info.repeat(1, gate_repeats, 1)[:, :, :x.shape[1]]
                gate_info = gate_info.permute(0, 2, 1)  # [1, 256, target_B] -> [1, target_B, 256]
                # hx_expanded: cycle wire pairs to expand B=3 to B=20
                hx_expanded = hx_expanded.permute(0, 2, 1)  # [1, 3, 256] -> [1, 256, 3]
                hx_repeats = (x.shape[1] + hx_expanded.shape[2] - 1) // hx_expanded.shape[2]
                hx_expanded = hx_expanded.repeat(1, hx_repeats, 1)[:, :, :x.shape[1]]
                hx_expanded = hx_expanded.permute(0, 2, 1)  # [1, 256, target_B] -> [1, target_B, 256]
                print(f"DBG DoubleExcite END: gate_info={gate_info.shape}, phi_info={phi_info.shape}, hx_expanded={hx_expanded.shape}", file=sys.stderr)
                # Expand last_idx from [1,1] to [T, x.shape[1]]:
                if last_idx.shape[1] != x.shape[1]:
                    last_factor = x.shape[1] // max(1, last_idx.shape[1])
                    last_idx = last_idx.repeat(1, last_factor if last_factor > 0 else 1)
                    if last_idx.shape[1] < x.shape[1]:
                        reps = (x.shape[1] - 1) // max(1, last_idx.shape[1]) + 1
                        last_idx = last_idx.repeat(1, reps)[:, :x.shape[1]]
                if last_idx.shape[0] == 1 and seq > 1:
                    last_idx = last_idx.repeat(seq, 1)  # [1, x_B] -> [T, x_B]
            elif self.hetero_mode and gate_type.shape[1] == 1 and wires.shape[1] > 1:
                # hetero mode with B=1 homo data: expand to wires B (hetero encoder B from hetero trajectory's graph).
                # last_idx from hetero encoder needs to match x's B. Expand to x.shape[1] (graph batch).
                # ORIGINAL EXPANSION CODE:
                gate_type_expanded = gate_type.repeat(1, wires.shape[1], 1)
                gate_info = self.gate_encoder(gate_type_expanded)
                gate_info = gate_info.squeeze(2)
                wires_expanded = wires.repeat(1, 1, 1)
                wiresx, (hx, _) = self.qubit_pipe(F.tanh(self.qubit_encoder(wires_expanded.float())))
                hx_expanded = hx
                phi_info = self.phi(phi.repeat(1, wires.shape[1], 1))
                last_idx = wires_expanded.squeeze(0).transpose(0, 1)
                last_idx_set = True
                # B expansion for last_idx to match x's batch:
                if last_idx.shape[1] != x.shape[1]:
                    last_factor = x.shape[1] // max(1, last_idx.shape[1])
                    last_idx = last_idx.repeat(1, last_factor if last_factor > 0 else 1)
                    if last_idx.shape[1] < x.shape[1]:
                        reps = (x.shape[1] - 1) // max(1, last_idx.shape[1]) + 1
                        last_idx = last_idx.repeat(1, reps)[:, :x.shape[1]]
                if last_idx.shape[0] == 1 and seq > 1:
                    last_idx = last_idx.repeat(seq, 1)  # [1, x_B] -> [T, x_B]
                last_idx = wires_expanded.squeeze(0).transpose(0, 1)
                last_idx_set = True
            elif not self.hetero_mode and gate_type.shape[1] == 3:
                # homo mode with DoubleExcitation: gate_type B=3 is the number of wire pairs in DoubleExcitation, NOT batch size.
                # wires.shape[1] = 3 (DoubleExcitation has 3 wire pairs). target_B = wires.shape[1] = 3.
                wires_expanded = wires  # [1, 3, 1] - this is per-step wire list, not batch
                w = wires.squeeze(0)  # [3, 1]
                last_idx = w[:1, :].transpose(0, 1)  # [1, 1] - first wire only for B=1
                last_idx_set = True
                # homo DoubleExcitation: expand last_idx from [1,1] to [T,B] where B=target_B=wires.shape[1]=3
                # hetero_block uses target_B = wires.B; homo needs same.
                target_B = wires.shape[1]  # B=3 for DoubleExcitation
                if last_idx.shape[1] != target_B:
                    last_factor = target_B // max(1, last_idx.shape[1])
                    last_idx = last_idx.repeat(1, last_factor if last_factor > 0 else 1)
                    if last_idx.shape[1] < target_B:
                        reps = (target_B - 1) // max(1, last_idx.shape[1]) + 1
                        last_idx = last_idx.repeat(1, reps)[:, :target_B]
                if last_idx.shape[0] == 1 and seq > 1:
                    last_idx = last_idx.repeat(seq, 1)  # [1, target_B] -> [T, target_B]
                # homo DoubleExcitation: gate_info, hx_expanded, phi_info also expanded to B=wires.shape[1] by hetero_block entrance expansion
            elif not self.hetero_mode and gate_type.shape[1] == 1 and wires.shape[1] == 1:
                # homo mode with SingleExcitation (B=1 wires): use directly
                wires_expanded = wires
                w = wires.squeeze(0)  # [1, 1]
                last_idx = w.transpose(0, 1)  # [1, 1]
                last_idx_set = True
            else:
                wires_expanded = wires
                w = wires.squeeze(0)
                last_idx = w[:1, :].transpose(0, 1) if w.shape[0] >= 1 else w.transpose(0, 1)
                last_idx_set = True
            if not last_idx_set:
                # DEFENSIVE fallback: use first wire only (B=1)
                wires_expanded = wires
                w = wires.squeeze(0)  # [B_wires, 1]
                w = w[:1, :] if w.shape[0] > 1 else w  # [:1, :] = first wire → [1, 1]
                last_idx = w.transpose(0, 1)  # [1, 1]
                last_idx_set = True

            # CRITICAL FIX: hx_expanded batch dimension must match the original graph encoder's batch (B),
            # NOT the wires' batch dimension. hetero_block path (line 1140) may return hx_expanded with
            # B < original B. Expand hx_expanded to match x's batch dimension B.
            if hx_expanded.shape[1] == 0:
                # Defensive: B=0 means hx was never properly set. Use zero tensor.
                hx_expanded = torch.zeros(1, max(1, x.shape[1]), hx_expanded.shape[2], device=hx_expanded.device, dtype=hx_expanded.dtype)
            if hx_expanded.shape[1] != x.shape[1]:
                factor = x.shape[1] // hx_expanded.shape[1]
                hx_expanded = hx_expanded.repeat(1, factor if factor > 0 else 1, 1)
                if factor == 0 or hx_expanded.shape[1] < x.shape[1]:
                    # Tile to reach exact B, then slice to target
                    reps = (x.shape[1] - 1) // max(1, hx_expanded.shape[1]) + 1
                    hx_expanded = hx_expanded.repeat(1, reps, 1)[:, :x.shape[1], :]
            # hetero_mode=False: gate_type/wires/phi expanded to B=wires.B but x has original graph encoder B.
            # Fix: expand x, gate_info, hx_expanded, phi_info to target_B = wires.B (the larger batch).
            target_B = wires.shape[1]
            if x.shape[1] == 1 and target_B > 1:
                x = x.repeat(1, target_B, 1)  # [seq, 1, D] -> [seq, target_B, D]
            if gate_info.shape[1] != target_B:
                g_factor = target_B // max(1, gate_info.shape[1])
                gate_info = gate_info.repeat(1, g_factor if g_factor > 0 else 1, 1)
                if gate_info.shape[1] < target_B:
                    reps = (target_B - 1) // max(1, gate_info.shape[1]) + 1
                    gate_info = gate_info.repeat(1, reps, 1)[:, :target_B, :]
            if hx_expanded.shape[1] != target_B:
                hx_factor = target_B // max(1, hx_expanded.shape[1])
                hx_expanded = hx_expanded.repeat(1, hx_factor if hx_factor > 0 else 1, 1)
                if hx_expanded.shape[1] < target_B:
                    reps = (target_B - 1) // max(1, hx_expanded.shape[1]) + 1
                    hx_expanded = hx_expanded.repeat(1, reps, 1)[:, :target_B, :]
            if phi_info.shape[1] != target_B:
                phi_factor = target_B // max(1, phi_info.shape[1])
                phi_info = phi_info.repeat(1, phi_factor if phi_factor > 0 else 1, 1)
                if phi_info.shape[1] < target_B:
                    reps = (target_B - 1) // max(1, phi_info.shape[1]) + 1
                    phi_info = phi_info.repeat(1, reps, 1)[:, :target_B, :]
            # SKIP if hetero_block already handled DoubleExcitation and set last_idx properly.
            # In hetero_block DoubleExcitation branch, last_idx was already expanded to [T, target_B]=[seq,3].
            # Only recompute last_idx here if it wasn't already properly set by hetero_block.
            if not last_idx_set:
                last_idx = w[:1, :].transpose(0, 1)  # [1, 1] from homo DoubleExcitation
                if last_idx.shape[1] != target_B:
                    last_factor = target_B // max(1, last_idx.shape[1])
                    last_idx = last_idx.repeat(1, last_factor if last_factor > 0 else 1)
                    if last_idx.shape[1] < target_B:
                        reps = (target_B - 1) // max(1, last_idx.shape[1]) + 1
                        last_idx = last_idx.repeat(1, reps)[:, :target_B]
                if last_idx.shape[0] == 1 and seq > 1:
                    last_idx = last_idx.repeat(seq, 1)  # [1, B] -> [T, B]
            print(f"DBG after hetero_block: last_idx={last_idx.shape}", file=sys.stderr)
            # gate_info/hx/phi_info are [1, batch, D] per-step and need to be repeated to [seq, batch, D] to match x's shape
            if gate_info.shape[0] == 1 and seq > 1:
                gate_info = gate_info.repeat(seq, 1, 1)  # [1, B, D] -> [seq, B, D]
            if hx_expanded.shape[0] == 1 and seq > 1:
                hx_expanded = hx_expanded.repeat(seq, 1, 1)  # [1, B, D] -> [seq, B, D]
            if phi_info.shape[0] == 1 and seq > 1:
                phi_info = phi_info.repeat(seq, 1, 1)  # [1, B, D] -> [seq, B, D]
            # In hetero mode: if gate_info B=1 but wires B=3, replicate gate_type across wires B
            if self.hetero_mode and gate_info.shape[1] == 1 and wires.shape[1] > 1:
                # Only expand gate_info here. phi_info and hx_expanded are handled by hetero_block or kept at B=1 for DoubleExcitation.
                gate_info = gate_info.repeat(1, wires.shape[1], 1)  # [1,1,D] -> [1,B_wires,D]
                if gate_info.shape[0] == 1 and seq > 1:
                    gate_info = gate_info.repeat(seq, 1, 1)  # [1,B,D] -> [seq,B,D]
            if hx_expanded.shape[1] != target_B:
                factor = target_B // hx_expanded.shape[1] if hx_expanded.shape[1] > 0 else 0
                hx_expanded = hx_expanded.repeat(1, factor if factor > 0 else 1, 1)
                if factor == 0:
                    hx_expanded = hx_expanded[:, :target_B, :]
            if gate_info.shape[1] != target_B:
                factor = target_B // gate_info.shape[1] if gate_info.shape[1] > 0 else 0
                gate_info = gate_info.repeat(1, factor if factor > 0 else 1, 1)
                if factor == 0:
                    gate_info = gate_info[:, :target_B, :]
                # Extra repeat to reach exact target_B (e.g., factor=6 gives B=18, need 2 more)
                if gate_info.shape[1] < target_B and gate_info.shape[1] > 0:
                    repeats_needed = target_B // gate_info.shape[1]
                    if target_B % gate_info.shape[1] != 0:
                        gate_info = gate_info.repeat(1, repeats_needed + 1, 1)[:, :target_B, :]
            if phi_info.shape[1] != target_B:
                factor = target_B // phi_info.shape[1] if phi_info.shape[1] > 0 else 0
                phi_info = phi_info.repeat(1, factor if factor > 0 else 1, 1)
                if factor == 0:
                    phi_info = phi_info[:, :target_B, :]
                # Extra repeat to reach exact target_B (e.g., factor=6 gives B=18, need 2 more)
                if phi_info.shape[1] < target_B and phi_info.shape[1] > 0:
                    repeats_needed = target_B // phi_info.shape[1]
                    if target_B % phi_info.shape[1] != 0:
                        phi_info = phi_info.repeat(1, repeats_needed + 1, 1)[:, :target_B, :]
            # hx_expanded B alignment
            if hx_expanded.shape[1] != target_B:
                hx_factor = target_B // hx_expanded.shape[1] if hx_expanded.shape[1] > 0 else 0
                hx_expanded = hx_expanded.repeat(1, hx_factor if hx_factor > 0 else 1, 1)
                if hx_factor == 0:
                    hx_expanded = hx_expanded[:, :target_B, :]
                if hx_expanded.shape[1] < target_B and hx_expanded.shape[1] > 0:
                    hx_repeats = target_B // hx_expanded.shape[1]
                    if target_B % hx_expanded.shape[1] != 0:
                        hx_expanded = hx_expanded.repeat(1, hx_repeats + 1, 1)[:, :target_B, :]
            print(f"[DEBUG concat] x={x.shape}, gate_info={gate_info.shape}, hx_expanded={hx_expanded.shape}, phi_info={phi_info.shape}, target_B={target_B}", file=sys.stderr)
            print(f"[DEBUG concat2] hetero={self.hetero_mode}, gate_type.shape={gate_type.shape}, wires.shape={wires.shape}, phi.shape={phi.shape}, x.shape={x.shape}", file=sys.stderr)
            import sys as _sys
            print(f"[DEBUG concat3] x_B={x.shape[1]}, g_B={gate_info.shape[1]}, hx_B={hx_expanded.shape[1]}, phi_B={phi_info.shape[1]}", file=_sys.stderr)
            print(f"[DEBUG concat4] BEFORE concatenate: gate_info_B={gate_info.shape[1]}, x_B={x.shape[1]}, hx_B={hx_expanded.shape[1]}, phi_B={phi_info.shape[1]}", file=_sys.stderr)
            print(f"[DEBUG concat5] phi_info full shape: {phi_info.shape}, phi_info_B0_sample={phi_info[0,0,0].item() if phi_info.shape[1]>0 and phi_info.shape[0]>0 else -999}, phi_info_B1_sample={phi_info[0,1,0].item() if phi_info.shape[1]>1 and phi_info.shape[0]>0 else -999}", file=_sys.stderr)
            x = torch.concatenate([x, gate_info, hx_expanded, phi_info], dim=-1)
            # Return hx_expanded for use in history_encoder hidden state expansion
            return x, hx_expanded

    def forward(self, normal_state, hidden_state_data=None, qubit_state_dict=None, forced_actions: Dict = {}):
        """
        normal_state:普通观测信息
        hidden_state:上一次传来的隐藏状态
        qubit_state_dict：量子比特的状态信息
        """

        if normal_state.ndim == 1: 
            normal_state = normal_state.unsqueeze(0).unsqueeze(0)
        elif normal_state.ndim == 2: 
            normal_state = normal_state.unsqueeze(0)
        else:
            pass
        # Detect and handle extended state (8D base + graph dynamics).
        # Truncate to state_dim so the existing linear encoder stays compatible.
        # Future work: replace normal_state_encoder with a larger layer to use graph dynamics.
        if normal_state.shape[-1] > self.state_dim:
            normal_state = normal_state[..., :self.state_dim]
        seq_len, batch, _ = normal_state.shape
        # --- 常规观测编码 ---
        x = F.leaky_relu(self.normal_state_encoder(normal_state))
        x, qubit_history = self.gate_info_process(qubit_state_dict, x) # 之前门的信息128
        # In hetero mode, qubit_history (hx_expanded) has B = wires B (grows with actions)
        # Hetero mode: wires accumulate action history, so actual_B may differ from initial batch.
        # Update batch to actual_B and adjust hidden_state_data accordingly.
        actual_B = qubit_history.shape[1]
        # hetero_mode: wires accumulate action history, so actual_B may differ from initial batch.
        # hetero mode only: use actual_B for hetero B expansion. In homo mode, batch stays at
        # initial value (should be 1 for batch_size=1 training), and graph_embed_batch stays at 1.
        if self.hetero_mode and actual_B != batch:
            batch = actual_B
        if hidden_state_data is not None:
            # hidden_state_data can be a tensor, tuple (h0,h1), or other structure
            # Defensively handle any shape
            if isinstance(hidden_state_data, tuple) and len(hidden_state_data) == 2:
                h0, h1 = hidden_state_data
            elif isinstance(hidden_state_data, torch.Tensor):
                # Single tensor: treat as h0, create zero h1
                h0 = hidden_state_data
                h1 = torch.zeros_like(h0)
            else:
                # Unknown structure: replace with None (Agent will init hidden state)
                hidden_state_data = None
                h0 = h1 = None
            if hidden_state_data is not None:
                print(f"[DEBUG hetero] actual_B={actual_B}, h0.shape[1]={h0.shape[1]}")
                if h0.shape[1] > actual_B:
                    hidden_state_data = (h0[:, -actual_B:, :], h1[:, -actual_B:, :])
                elif h0.shape[1] < actual_B:
                    repeats = (actual_B + h0.shape[1] - 1) // h0.shape[1]
                    hidden_state_data = (h0.repeat(1, repeats, 1)[:, :actual_B, :], h1.repeat(1, repeats, 1)[:, :actual_B, :])
                print(f"[DEBUG hetero] AFTER expand: h0.shape={h0.shape}, actual_B={actual_B}, graph_embed.shape={graph_embed.shape if graph_embed is not None else 'N/A'}")
                print(f"[DEBUG hetero] x_B before hetero_block: x.shape={x.shape}", file=sys.stderr)
        x = self.x_down_proj(x)
        # --- 分子层面的信息编码，初始化隐藏状态 ---
        if isinstance(hidden_state_data, dict):
            data = self.fdistance(hidden_state_data) # 准备数据集
            embed = self.paiNN(data)["scalar_representation"].unsqueeze(1) # 得到一个embedding [3, 128]原子数量，编码维度【3，1，128】 
            _, hidden_state_now = self.priori_embed(embed) #分子先验信息的编码
        elif isinstance(hidden_state_data, list):
            hx = []; cx = []
            for item in hidden_state_data:
                data = self.fdistance(item) # 准备数据集
                embed = self.paiNN(data)["scalar_representation"].unsqueeze(1) # 得到一个embedding [3, 128]原子数量，编码维度【3，1，128】 
                _, (h, c) = self.priori_embed(embed) #分子先验信息的编码
                hx.append(h)
                cx.append(c)
            hx = torch.concatenate(hx, dim=1)
            cx = torch.concatenate(cx, dim=1)
            hidden_state_now = (hx, cx)
        else:
            hidden_state_now = hidden_state_data
        
        # ---- 处理当前图 ----
        graph_data = qubit_state_dict.get("graph")
        # In hetero mode, graph_embed from current_graph_encoder has B=1 (single graph per step)
        # But other tensors (x from gate_info_process) may have hetero B > 1
        # Use graph_embed's own B for graph processing, not the hetero B
        if graph_data is None:
            edge_feature = torch.zeros(seq_len, 1, 1, self.hidden_dim, device=x.device, dtype=x.dtype)
            graph_embed = torch.zeros(seq_len, 1, self.hidden_dim, device=x.device, dtype=x.dtype)
            mask = torch.ones(seq_len, 1, 1, dtype=torch.bool, device=x.device)
        else:
            edge_feature, graph_embed, mask = self.current_graph_encoder(graph_data)
        print(f"[DEBUG graph] hetero={self.hetero_mode}, graph_embed.shape={graph_embed.shape}, graph_embed_batch={graph_embed.shape[1]}, actual_B={actual_B}, GNN_hetero={self.current_graph_encoder.hetero_mode}")
        # graph_embed is [1, 1, 256] for single-graph step, NOT the hetero B from action history
        # Use graph_embed's batch for reshape operations
        graph_embed_batch = graph_embed.shape[1]  # should be 1 for single-graph step
        print(f"[DEBUG before_expand] hetero={self.hetero_mode}, graph_embed_batch={graph_embed_batch}, actual_B={actual_B}, x.shape[1]={x.shape[1]}")
        # In homo mode, graph_embed_batch should always be 1 (single graph per forward pass).
        # actual_B from wires (multi-wire gate B=3) does NOT affect graph batching.
        # Force graph_embed_batch=1 for homo mode to match the single-graph-per-forward-pass design.
        if not self.hetero_mode:
            graph_embed_batch = 1
            if graph_embed.shape[1] > 1:
                graph_embed = graph_embed[:, :1, :]
                if edge_feature.ndim == 4:  # [seq, B, E, H] from GNN
                    edge_feature = edge_feature[:, :, :1, :]
                elif edge_feature.ndim == 3:  # [B, E, H] from GNN
                    edge_feature = edge_feature[:, :1, :]
                if mask.ndim == 3:
                    mask = mask[:, :, :1]
                else:
                    mask = mask[:, :1]
        elif graph_embed_batch == 1 and actual_B > graph_embed_batch:
                graph_embed = graph_embed.repeat(1, actual_B, 1)
                edge_feature = edge_feature.repeat(1, actual_B, 1, 1)
                mask = mask.repeat(1, actual_B, 1)
                graph_embed_batch = actual_B

        # Project graph_embed to same dim as x for hetero mode compatibility
        graph_embed_proj = self.graph_proj(graph_embed)  # [1, B, 256] -> [1, B, 256]
        # For homo mode (single graph B=1, seq_len steps): expand to [seq_len, B, 256]
        # so each circuit step gets the same graph embedding
        if not self.hetero_mode and graph_embed_proj.shape[0] == 1 and seq_len > 1:
            graph_embed_proj = graph_embed_proj.repeat(seq_len, 1, 1)  # [1, 1, 256] -> [seq_len, 1, 256]
        print(f"[DEBUG reshape] graph_embed_proj.shape={graph_embed_proj.shape}, seq_len={seq_len}, graph_embed_batch={graph_embed_batch}, total_elems={graph_embed_proj.numel()}")

        # ---- 历史编码
        graph_embed_proj_rs = graph_embed_proj.reshape(graph_embed_proj.shape[0], graph_embed_batch, -1)
        alpha, beta = x.chunk(2, dim=-1)
        graph_embed_proj_rs = graph_embed_proj_rs * alpha + beta
        graph_info, hidden = self.history_encoder(graph_embed_proj_rs, hidden_state_now) # 联合历史信息编码，当前图的embed,之前图作为隐状态
        # DEBUG: check hidden mismatch
        debug_str = f"[DEBUG] hetero={self.hetero_mode} actual_B={actual_B} hidden_state_now_type={type(hidden_state_now).__name__} hidden[0].shape={hidden[0].shape} graph_B={graph_embed_proj_rs.shape[1]}"
        print(debug_str)
        # print("正常观测状态：",normal_state.squeeze())
        # print("隐状态：",hidden_state_now[0].squeeze())
        graph_info = self.history_down(graph_info)
        graph_info = self.graph_info_norm(graph_info)



        # --- 量子轨道对预测 ---
        # edge_feature and mask were already expanded to actual_B above if needed
        print(f"[DEBUG edge] edge_feature.ndim={edge_feature.ndim}, edge_feature.shape={edge_feature.shape}, hetero={self.hetero_mode}, seq_len={seq_len}, edge_feature.numel={edge_feature.numel()}")
        edge_feature_rs = edge_feature.reshape(seq_len, edge_feature.shape[1], -1, self.hidden_dim)
        print(f"[DEBUG edge_after] edge_feature_rs.shape={edge_feature_rs.shape}")
        edge_feature_c = edge_feature_rs.permute(2,0,1,3) #把轨道移到前面
        mask = mask.reshape(seq_len, edge_feature.shape[1], -1)
        # edge_feature_c = self.edge_norm(edge_feature_c)
        edge_feature_c = self.setnorm_edges(edge_feature_c, mask)  # [K,T,B,H]
        
        E_TB   = mask.sum(-1).float()                            # [T,B]
        tau_TB = self.card_temp(E_TB, graph_info)                # [T,B], 用你学到的 τ(E,g)

        combined_qubit_info = graph_info.unsqueeze(0) + edge_feature_c  # [1, batch, hidden]
        qubit_probs = self.qubit_project(combined_qubit_info).squeeze(-1)
        qubit_probs = qubit_probs.permute(1,2,0)

        # 创建一个位置索引
        T, B, K, _ = edge_feature_rs.shape  # B = graph_embed_batch
        seq_k = torch.arange(K, device=edge_feature.device).float()      # [K]
        cand_tbkd = seq_k.view(1, 1, K, 1).expand(T, graph_embed_batch, K, 1)          # [T,B,K,1]
        cand_tbkd = self.qubit_encoder(cand_tbkd)

        if self.training:
            # last_idx was set in hetero_block above (lines ~1157-1186), which covers all hetero_mode/gate_type cases.
            # Ensure it's defined by using a defensive fallback.
            if 'last_idx' not in dir() or last_idx is None:
                last_idx = qubit_state_dict['wires'].squeeze(0).transpose(0, 1)  # [1,B] fallback
        else:
            last_idx = qubit_state_dict['wires'].squeeze(0).transpose(0, 1)  # [1,B]
        # last_idx = self.qubit_encoder(last_idx.float())

        # DEBUG: print shapes before trans call
        import sys
        print(f"DBG trans PRE: T={T} B={B} K={K} g_b={graph_embed_batch} last_idx={last_idx.shape if 'last_idx' in dir() and last_idx is not None else None}", file=sys.stderr)
        qubit_probs = self.trans(qubit_history, cand_tbkd, qubit_probs, hist_idx_tbn=last_idx, valid_mask_tbk=mask)  # [T,B,K]
        qubit_probs = qubit_probs * tau_TB.unsqueeze(-1)        # [T,B,K]

        qubit_probs = torch.where(mask, qubit_probs, torch.tensor(float('-inf')))
        # If edge_B < actual_B, expand edge_feature so gather works correctly
        # (happens when graph_data=None but hetero mode expanded x/batch to actual_B)
        edge_B = edge_feature.shape[1]
        if self.hetero_mode and edge_B < actual_B:
            # Only in hetero mode: expand to actual_B
            if edge_feature.ndim == 4:
                edge_feature = edge_feature.repeat(1, actual_B, 1, 1)
            elif edge_feature.ndim == 3:  # [seq, E, H] for homo
                edge_feature = edge_feature.unsqueeze(1).repeat(1, actual_B, 1, 1)
            mask = mask.repeat(1, actual_B, 1) if mask.shape[1] > 0 else mask
            edge_B = actual_B
        if forced_actions.get("mode") == "train":
            idx = forced_actions["wires"]
            # Handle extra leading dimensions [1, seq, batch, 1] -> [seq, batch]
            while idx.ndim > 3 and idx.shape[0] == 1:
                idx = idx.squeeze(0)
            idx = idx.squeeze(-1).long()
            # unsqueeze twice: [seq,batch] -> [seq,batch,1] -> [seq,batch,1,1] for 4D expand
            idx_expand = idx.unsqueeze(-1).unsqueeze(-1).expand(-1, edge_B, 1, self.hidden_dim).long()
            qubit_feature = torch.gather(edge_feature_rs,dim=2,index=idx_expand).squeeze(2) # 获取了seq,batch，dim
        elif forced_actions.get("mode") == "teaching":
            idx = forced_actions["wires"]
            # Handle extra leading dimensions
            while idx.ndim > 3 and idx.shape[0] == 1:
                idx = idx.squeeze(0)
            qubit_feature = edge_feature_rs[:, :, idx, :]
        elif forced_actions.get("mode") == "sample":
            if forced_actions.get("grad") is None:
                qubit_probs_softmax = torch.softmax(qubit_probs, dim=-1)
                qubit_model = Categorical(probs=qubit_probs_softmax)
                idx = qubit_model.sample()
                idx_expand = idx.unsqueeze(-1).unsqueeze(-1).expand(-1, edge_B, 1, self.hidden_dim)
                qubit_feature = torch.gather(edge_feature_rs,dim=2,index=idx_expand).squeeze(2)
            else:
                idx = forced_actions["wires"]
                # Handle extra leading dimensions
                while idx.ndim > 3 and idx.shape[0] == 1:
                    idx = idx.squeeze(0)
                qubit_feature = edge_feature_rs[:, :, idx, :]
        elif forced_actions.get("mode") == "clone":
            idx = forced_actions["wires"]
            # Handle extra leading dimensions [1, seq, batch, 1] -> [seq, batch]
            while idx.ndim > 3 and idx.shape[0] == 1:
                idx = idx.squeeze(0)
            idx = idx.squeeze(-1).long()
            idx_expand = idx.unsqueeze(-1).unsqueeze(-1).expand(-1, edge_B, 1, self.hidden_dim).long()
            qubit_feature = torch.gather(edge_feature_rs,dim=2,index=idx_expand).squeeze(2) # 获取了seq,batch，dim
        else:
            if forced_actions.get("grad") is None:
                # 预测时，正常取最大的
                idx = torch.argmax(qubit_probs, dim=-1)
                K = edge_feature.shape[2]
                # Clip to valid wire range [0, K-1] for K=1 edge cases
                idx = idx.clamp(max=K-1)
                idx_expand = idx.unsqueeze(-1).unsqueeze(-1).expand(-1, edge_B, K, self.hidden_dim)
                qubit_feature = torch.gather(edge_feature_rs,dim=2,index=idx_expand).squeeze(2)
            else:
                idx = forced_actions["wires"]
                # Handle extra leading dimensions
                while idx.ndim > 3 and idx.shape[0] == 1:
                    idx = idx.squeeze(0)
                qubit_feature = edge_feature_rs[:, :, idx, :]

        # layer norm

        # x = self.normal_info_norm(x)
        qubit_feature = self.qubit_info_norm(qubit_feature)

        combined_phi_info = torch.concatenate([graph_info, qubit_feature], dim=-1)  # [1, batch, hidden*2]
        
        # --- 梯度和角度预测 ---
        # predicted_gradient = F.relu(self.gradient_head(combined_phi_info))
        gradient = forced_actions.get("grad") #grad 的梯度是二维的
        if gradient is None:
            # 说明是sample阶段，这时可以随便给一下
            gradient = self.gradient_predictor(combined_phi_info) #[1,1,10]
        else:
            gradient = forced_actions.get("grad").to(combined_phi_info.device)
        # predicted_direction = self.gradient_direction_head(combined_phi_info)
        # gradient_embedding = self.gradient_encoder(gradient)
        # gradient_embedding = gradient
        # combined_phi_info = self.combinded_down(combined_phi_info)
        # Reshape to flat [N, D] for phi_head; if grad has wrong shape (e.g., [3,1] from homo), skip phi_head
        print(f"[DEBUG phi] gradient.shape={gradient.shape}, gradient.ndim={gradient.ndim}, seq_len={seq_len}, batch={batch}")
        cond_result = gradient.ndim == 2 and gradient.shape[0] == seq_len and gradient.shape[1] == batch
        print(f"[DEBUG phi] condition={cond_result}, ndim==2={gradient.ndim==2}, shape[0]==seq={gradient.shape[0]==seq_len}, shape[1]==batch={gradient.shape[1]==batch}")
        if cond_result:
            # Scalar grad [seq, batch] - cannot feed to ZeroPointPredictorSupervised which expects 10D input
            # Use zeros as placeholder in homo mode
            phi_out = torch.zeros(seq_len, batch, device=gradient.device)
            gradient_embedding = torch.zeros(seq_len, batch, self.hidden_dim, device=gradient.device)
        else:
            gradient_flat = gradient.reshape(-1, gradient.shape[-1])  # [N, D]
            phi_out = self.phi_head(gradient_flat).reshape(seq_len, batch)
            # gradient_encoder expects [seq, batch, 12]; if grad is wrong shape, use zeros
            grad_3d = gradient.reshape(seq_len, batch, -1)
            if grad_3d.shape[-1] == 12:
                gradient_embedding = self.gradient_encoder(grad_3d)
            else:
                gradient_embedding = torch.zeros(seq_len, batch, self.hidden_dim, device=gradient.device)
        # phi_head_input = torch.cat([combined_phi_info, gradient_embedding], dim=-1)
        # phi_out = self.phi_head(phi_head_input)
        # phi_out = F.sigmoid(phi_out) 
        # phi_out = (torch.tanh(phi_out) + 1.0) * (torch.pi / 2)
        # phi_out = F.hardsigmoid(phi_out) * torch.pi
        # phi_out = (self.mu_eps_frac + (1 - 2*self.mu_eps_frac) * phi_out) * torch.pi
        pred_kappa = self.kappa_head(gradient_embedding.reshape(-1, gradient_embedding.shape[-1])).reshape(seq_len, batch)
        predict_phi_out = phi_out.reshape(seq_len, batch)  # [1, 1]
        # log_std_expanded = self.log_std.expand_as(predict_phi_out)
        if forced_actions.get("mode") == "train":
            phi_out = forced_actions["phi"].detach().clone().to(predict_phi_out.device).squeeze(-1)
            sign_label = forced_actions["sign"].detach().clone().to(predict_phi_out.device)
            # predicted_direction_index = torch.ones_like(torch.argmax(predicted_direction, dim=-1)).to(predict_phi_out.device)
            # predicted_direction_index[phi_out>0] = 0
            # phi_out = torch.abs(phi_out) #真实的phi
        elif forced_actions.get("mode") == "teaching":
            phi_out = torch.tensor([[forced_actions["phi"]]]).to(predict_phi_out.device)
            # predicted_direction_index = torch.ones_like(torch.argmax(predicted_direction, dim=-1)).to(predict_phi_out.device)
            # if phi_out > 0:
            #     predicted_direction_index[:] = 0
            # phi_out = torch.abs(phi_out) #真实的phi
        elif forced_actions.get("mode") == "sample":
            # std = torch.exp(log_std_expanded).to(predict_phi_out.device)
            # std_clamped = torch.clamp(std, 1e-3, 2.0)
            # dist = Normal(predict_phi_out, std_clamped)
            # dist = torch.distributions.VonMises(loc=predict_phi_out, concentration=pred_kappa)
            # phi_out = dist.sample().to(predict_phi_out.device) #随机抽取的
            # dist = WrappedNormalSmallSigma(predict_phi_out, pred_kappa)
            # dist = ReparameterizedBeta(predict_phi_out, pred_kappa)
            sign_label = forced_actions.get("sign")
            if sign_label is None:
                # 当没有传参数时，默认使用1
                sign_label = torch.ones_like(predict_phi_out).to(predict_phi_out.device)
            else:
                sign_label = forced_actions.get("sign").to(predict_phi_out.device)
            # target_sigma = torch.full_like(pred_kappa, 0.01)
            # tau = tau_to_hit_sigma(pred_kappa, target_sigma, kappa_max=2000.0)
            # dist = WrappedNormalAngleRLCompat(predict_phi_out, pred_kappa, tau=2)
            # tau = forced_actions.get("tau",0.02)
            # phi_out = dist.sample(tau).to(predict_phi_out.device) # 两维的
            # phi_out = dist.sample().to(predict_phi_out.device) # 两维的
            # phi_out = phi_out.squeeze(-1) # 转成二维
            # tau = 0.02
            # sigma = 1.0 / torch.sqrt(pred_kappa + 1e-8)
            # phi_raw = torch.normal(mean=predict_phi_out, std=sigma)
            # phi_out = torch.clamp(phi_raw, min=predict_phi_out - tau, max=predict_phi_out + tau)

            # phi_out = torch.clamp(phi_out, 1e-5, torch.pi)
            # predicted_direction_index = torch.argmax(predicted_direction, dim=-1)
            phi_out = predict_phi_out
        elif forced_actions.get("mode") == "clone":
            predicted_direction_index = None
            sign_label = forced_actions.get("sign")
            phi_out = predict_phi_out
        else:
            # 这是预测阶段
            sign_label = forced_actions.get("sign")
            if sign_label is None:
                # 当没有传参数时，默认使用1
                sign_label = torch.ones_like(predict_phi_out).to(predict_phi_out.device)
            else:
                sign_label = forced_actions.get("sign").to(predict_phi_out.device)
            phi_out = predict_phi_out
            # predicted_direction_index = torch.argmax(predicted_direction, dim=-1)
            #phi_out = torch.tensor(forced_actions["phi"]).unsqueeze(-1).unsqueeze(-1).to(phi_out.device) 

        
        # --- 封装结果 ---
        predictions = {'gradient': gradient, 'mu': phi_out, "predict_phi":predict_phi_out,'kappa': pred_kappa,"sign_label":sign_label}# mu是真实在外边用的值，缩放了[*pi]，predict_phi是预测的位置缩放了[*pi]
        qubit_action = {'qubit_indices': idx, 'qubit_probs': qubit_probs}
        gate_logits = self.gate_head(combined_phi_info.squeeze(0))  # [B, gate_dim]
        gate_action = {'gate_logits': gate_logits, 'gate_idx': torch.argmax(gate_logits, dim=-1)}
        return gate_action, qubit_action, predictions, hidden, hidden_state_now

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128, hetero_mode=False):
        super(Critic, self).__init__()
        self.hetero_mode = hetero_mode
        gate_dim, qubit_dim, theta_dim = action_dim
        hidden_channels, num_edge_features, heads = hidden_dim, 16, 4
        self.hidden_dim = hidden_dim

        # --- GNN encoder layers ---
        cutoff = 5.0
        gRBF = GaussianRBF(20, cutoff=cutoff)
        cCutoff = CosineCutoff(cutoff)
        self.fdistance = PairwiseDistances()
        self.paiNN = PaiNN(n_atom_basis=hidden_dim, n_interactions=3, radial_basis=gRBF, cutoff_fn=cCutoff)
        self.priori_embed = nn.LSTM(hidden_dim, hidden_dim, batch_first=False)


        # --- MLP Layers 获取简单的观测信息---
        self.normal_state_encoder = nn.Linear(state_dim, hidden_dim)
        self.gate_encoder = nn.Embedding(gate_dim, hidden_dim) # 用于编码门类型
        self.qubit_encoder = nn.Linear(1, hidden_dim)
        self.qubit_pipe = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)  
        self.phi = nn.Linear(2, hidden_dim)
        self.x_down_proj = nn.Sequential(
            nn.LeakyReLU(),
            nn.Linear(hidden_dim * 4, hidden_dim*2)
        )

        # --- 处理当前图信息 ---
        self.current_graph_encoder = GNNExtractor(hidden_channels, num_edge_features, heads)

        self.history_encoder = nn.LSTM(hidden_dim, hidden_dim, batch_first=False) # 联合历史信息编码，当前图的embed,之前图作为隐状态
        self.history_down = nn.Linear(hidden_dim, hidden_dim)
        self.graph_proj = nn.Linear(hidden_dim, hidden_dim)  # project to same dim for hetero mode compatibility
        self.graph_info_norm = nn.LayerNorm(hidden_dim)
        self.proj = nn.Sequential(
            nn.LeakyReLU(),
            nn.Linear(hidden_dim,1)
        )

    def gate_info_process(self, gate_info, x):
        gate_type = gate_info.get("gate_type", None)  # 添加量子门类型[1,1]
        wires =  gate_info.get("wires", None)  # 添加量子门类型
        phi = gate_info.get("phi", None)  # 添加量子门类型
        if gate_type is None:
            return x
        else:
            gate_info = self.gate_encoder(gate_type)# 1,1,128
            wiresx, (hx, cx) = self.qubit_pipe(F.tanh(self.qubit_encoder(wires.float())))
            hx = wiresx
            # hx = hx.reshape(gate_info.shape[0], gate_info.shape[1], -1)  # [1,1,128]
            phi_info = self.phi(phi)
            gate_info = gate_info.permute(1, 0, 2)  # [1,1,128]
            hx = hx.permute(1, 0, 2)  # [1,1,128]
            phi_info = phi_info.permute(1, 0, 2)  # [1,1,128]
            # x = x + gate_info + hx + phi_info  # gate_info [1,1,128]; wires [1,1,128]; phi_info [1,1,128]
            x = torch.concatenate([x, gate_info, hx, phi_info],dim=-1)
            return x
    def forward(self, normal_state, hidden_state_data=None, qubit_state_dict=None):
        
        if normal_state.ndim == 1: 
            normal_state = normal_state.unsqueeze(0).unsqueeze(0)
        elif normal_state.ndim == 2: 
            normal_state = normal_state.unsqueeze(0)
        else:
            pass
        # Truncate extended state to state_dim for homo-mode compatibility
        if normal_state.shape[-1] > state_dim:
            normal_state = normal_state[..., :state_dim]
        seq_len, batch, _ = normal_state.shape


        # --- 常规观测编码 ---
        x = F.leaky_relu(self.normal_state_encoder(normal_state))
        x = self.gate_info_process(qubit_state_dict, x) # 之前门的信息128
        x = self.x_down_proj(x)

        # --- 分子层面的信息编码，初始化隐藏状态 ---
        if isinstance(hidden_state_data, dict):
            data = self.fdistance(hidden_state_data) # 准备数据集
            embed = self.paiNN(data)["scalar_representation"].unsqueeze(1) # 得到一个embedding [3, 128]原子数量，编码维度【3，1，128】 
            _, hidden_state_now = self.priori_embed(embed) #分子先验信息的编码
        elif isinstance(hidden_state_data, list):
            hx = []; cx = []
            for item in hidden_state_data:
                data = self.fdistance(item) # 准备数据集
                embed = self.paiNN(data)["scalar_representation"].unsqueeze(1) # 得到一个embedding [3, 128]原子数量，编码维度【3，1，128】 
                _, (h, c) = self.priori_embed(embed) #分子先验信息的编码
                hx.append(h)
                cx.append(c)
            hx = torch.concatenate(hx, dim=1)
            cx = torch.concatenate(cx, dim=1)
            hidden_state_now = (hx, cx)
        else:
            hidden_state_now = hidden_state_data
        
        # ---- 处理当前图 ----
        edge_feature, graph_embed, mask = self.current_graph_encoder(qubit_state_dict.get("graph")) # 处理当前图信息128

        # ---- 历史编码
        graph_embed = graph_embed.reshape(seq_len, batch, -1)
        alpha, beta = x.chunk(2, dim=-1)
        graph_embed = graph_embed * alpha + beta
        graph_info, hidden = self.history_encoder(graph_embed, hidden_state_now) # 联合历史信息编码，当前图的embed,之前图作为隐状态
        graph_info = self.history_down(graph_info)
        value = self.proj(graph_info)
        
        return value
    
@torch.no_grad()
def qubit_beam_search_decode(agent:Agent, initial_s, initial_hidden, initial_static_info, beam_width=2, num_qubits=4, device=None):
    agent.eval()

    # --- 1. 执行预计算，并贪心选择最佳的门 ---
    pre_qubit_info = agent._forward_pre_qubit(
        initial_s.to(device), initial_hidden, initial_static_info
    )
    qubit_context = pre_qubit_info["qubit_context"]
    initial_gate_log_prob = pre_qubit_info["gate_log_prob"].item()
    qubit_mask = pre_qubit_info.get("qubit_mask", None)
    # --- 2. 在固定的门上下文下，对量子比特进行 Beam Search ---
    # Beam 结构: (cumulative_log_prob, qubit_sequence, last_lstm_hidden)
    qubit_beams = [(0.0, [], None, qubit_context)] 
    
    for i in range(num_qubits):
        candidates = []
        for log_prob, seq, hidden, qubit_context in qubit_beams:
            # 准备上一步的动作嵌入
            if not seq:
                # 初始动作嵌入为0
                last_action_emb = -torch.ones((1, 1, 1)).to(device) 
                last_action_emb = agent.qubit_encoder(last_action_emb).reshape(1, -1, agent.hidden_dim)
            else:
                last_action_idx = torch.tensor([[[seq[-1]]]], dtype=torch.float32, device=device)
                last_action_emb = agent.qubit_encoder(last_action_idx).view(1, -1, agent.hidden_dim)
            
            # 调用单步预测函数
            next_q_logits, next_q_hidden, qubit_context = agent._predict_next_qubit_for_beam_search(
                qubit_context, last_action_emb, hidden
            )
            
            # 应用“无重复”约束
            if qubit_mask is not None:
                if i % 2 == 0:
                    next_q_logits[:,:, qubit_mask==0] = -float('inf')
                else:
                    next_q_logits[:,:, qubit_mask==1] = -float('inf')
            for selected_idx in seq:
                next_q_logits[:,:, selected_idx] = -float('inf')

            next_q_log_probs = F.log_softmax(next_q_logits, dim=-1)
            
            # 扩展 beam
            top_k_log_probs, top_k_indices = torch.topk(next_q_log_probs, beam_width)
            top_k_log_probs = top_k_log_probs.ravel()
            top_k_indices = top_k_indices.ravel()
            for i in range(beam_width):
                new_seq = seq + [top_k_indices[i].item()]
                new_log_prob = log_prob + top_k_log_probs[i].item()
                candidates.append((new_log_prob, new_seq, next_q_hidden, qubit_context))
        
        # 修剪 beams，只保留最好的 beam_width 个
        ordered_candidates = sorted(candidates, key=lambda x: x[0], reverse=True)
        qubit_beams = ordered_candidates[:beam_width]

    # --- 3. 组装最终结果 ---
    final_results = []

    for qubit_log_prob, qubit_seq, _, _ in qubit_beams:
        # 使用找到的最佳 qubit 序列来预测连续值
        continuous_predictions = agent._forward_post_qubit(
            pre_qubit_info,
            qubit_seq # 传递 qubit 序列
        )
        
        # 总分 = 门的分数 + qubit 序列的分数
        total_log_prob = initial_gate_log_prob + qubit_log_prob
        
        final_sequence = {
            "gate": pre_qubit_info["gate_idx"].item(),
            "qubits": qubit_seq,
            "angle": continuous_predictions['mu'],
            "gradient": continuous_predictions['gradient']
        }
        final_results.append((total_log_prob, final_sequence))
    final_results = sorted(final_results, key=lambda x: x[0], reverse=True)
    result = final_results[0][-1]
    result = {"type": result.get("gate"), "wires": result.get("qubits"),"phi": result.get("angle")}
    return result

