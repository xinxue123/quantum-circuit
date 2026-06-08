# import gymnasium as gym
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ['CUDA_VISIBLE_DEVICES'] = "1"
from typing import Callable, Dict, Optional, Union, List
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical,Normal, Poisson
import time
import numpy as np
from pytorch_lightning import LightningDataModule
import hydra
from omegaconf import DictConfig, OmegaConf, open_dict
from pennylane import qchem
import pennylane as qml
from pennylane import numpy as plnp
import matplotlib.pyplot as plt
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
from torch_geometric.data import HeteroData, Batch
from master_agent import master_select_action, master_select_action_random
import copy
import logging
log = logging.getLogger(__name__)
import warnings
warnings.filterwarnings("ignore")
# torch.autograd.set_detect_anomaly(True)
# os.environ['CUDA_LAUNCH_BLOCKING'] = "1"


from modules import Agent, Critic
from utils import *
from gym_env_adapt import VQEAnsatzEnv
torch.manual_seed(42)
#Hyperparameters
# We will define actor_lr and critic_lr inside __init__ or main
# learning_rate (global) is removed from here.
gamma         = 1
lmbda         = 0
eps_clip      = 0.1
K_epoch       = 8 # 一次数据训练的次数
BATCH_SIZE    = 30 #训练批次的大小
ENTROPY_COEF  = 0.005

best_score = -1e9
score = {}
best_ansatz = {}

log_interval_eps = BATCH_SIZE
max_training_cycles = 50 # Number of train_net calls
EVAL_INTERVAL_CYCLES = 2 # eval的次数
EVAL_EPISODES = 2
RENDER_EVALUATION = True
EVAL_RENDER_DELAY = 0.01

def init_weights_orthogonal(m, gain=1.0):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight.data, gain=gain)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0)
def get_initial_hidden(batch_size=1, lstm_layers=1, hidden_dim=32, device='cpu'):
    h_0 = torch.zeros([lstm_layers, batch_size, hidden_dim], dtype=torch.float).to(device)
    c_0 = torch.zeros([lstm_layers, batch_size, hidden_dim], dtype=torch.float).to(device)
    return (h_0, c_0)

class PPO_MLP(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256, actor_lr=5e-5, critic_lr=1e-3, hetero_mode=True): # Pass LRs
        super(PPO_MLP, self).__init__()
        self.data_buffer = []
        self.energy_redistri = []
        self.hidden_dim = hidden_dim
        self.hetero_mode = hetero_mode
        self.agent = Agent(state_dim, action_dim, hidden_dim, hetero_mode=hetero_mode)# 智能体
        self.value = Critic(state_dim, action_dim, hidden_dim, hetero_mode=hetero_mode)# 
        # Define parameter groups for optimizer
        actor_params = self.agent.parameters()
        critic_params = self.value.parameters()
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr
        self.min_lr = 1e-7
        self.BETA_KL = 0.01  # KL penalty coefficient
        self.actor_optimizer = optim.Adam(self.agent.parameters(), lr=actor_lr, eps=1e-5)
        self.critic_optimizer = optim.Adam(self.value.parameters(), lr=critic_lr, eps=1e-5)

        self.action_dim = action_dim
        # self.apply_initialization()
    def lr_decay(self, current_step, total_steps):
        """
        合并优化器的学习率线性衰减
        Args:
            current_step: 当前训练步数
            total_steps: 总训练步数
        """
        start_beta_kl = 10
        end_beta_kl = 0.1
        # 计算当前进度
        progress = min(current_step / total_steps, 1.0)  # 确保不超过1.0
        # 计算当前 BETA_KL
        cosine_decay = 0.5 * (1.0 + np.cos(np.pi * progress))
        self.BETA_KL = end_beta_kl + (start_beta_kl - end_beta_kl) * cosine_decay

        decay_factor = 1.0 - progress
        self.critic_optimizer.param_groups[0]['lr'] = max(self.critic_lr * decay_factor, self.min_lr)

        # 可选：记录学习率
        if current_step % 50 == 0:
            print(f"Step {current_step}: Critic LR={self.critic_optimizer.param_groups[0]['lr']:.2e}")
                
    def apply_initialization(self):
        init_weights_orthogonal(self.fc1_actor, gain=np.sqrt(2))
        init_weights_orthogonal(self.pi_hidden_mlp_actor, gain=np.sqrt(2))
        init_weights_orthogonal(self.fc_pi_mu, gain=0.01)
        init_weights_orthogonal(self.fc1_critic, gain=np.sqrt(2))
        init_weights_orthogonal(self.v_hidden_critic, gain=np.sqrt(2))
        init_weights_orthogonal(self.fc_v_critic, gain=1.0)

    def pi(self, s, hidden_state_ignored=None, qubit_state_dict=None,forced_actions=None):
        return self.agent(s, hidden_state_ignored, qubit_state_dict,forced_actions)

    def get_dist(self, mu, log_std):
        std = torch.exp(log_std)
        std_clamped = torch.clamp(std, 1e-3, 2.0)
        dist = Normal(mu, std_clamped)
        return dist
    def get_prob(self, prob):
        return Categorical(probs=prob)
    def get_poisson(self, prob):
        return Poisson(rate=prob)
    def large_poisson_entropy(self,lam):
        return 0.5 * torch.log(2 * torch.pi * torch.e * lam)

    def get_action(self, gate_action, qubit_action, phi_action, env:VQEAnsatzEnv, deterministic=False, mode=None):
        if not deterministic:
            # 获取门
            # gate_prob = gate_action.get("gate_logits")
            # gate_prob = F.softmax(gate_prob, dim=-1)
            # gate_type = gate_action.get("gate_idx")
            # prob = torch.log(gate_prob.gather(dim=2,index=gate_type.unsqueeze(-1)))

            # 获取量子轨道
            qubit_actions = qubit_action.get("qubit_indices") # list of tensor
            if isinstance(qubit_actions, torch.Tensor):
                qubit_actions = qubit_actions.item()
            else:
                qubit_actions = qubit_actions
            qubit_index = env.get_qubit_name(qubit_actions)
            qubit_probs = qubit_action.get("qubit_probs") # list of tensor
            q_prob = F.softmax(qubit_probs, dim=-1)
            qubit_actions = torch.tensor([qubit_actions]).to(q_prob.device)
            prob = torch.log(q_prob.gather(dim=2,index=qubit_actions.unsqueeze(-1).unsqueeze(-1))) #使用原始的logits

            # 获取旋转角度
            predict_phi = phi_action.get("predict_phi") #预测的phi
            # mu = phi_action.get("mu") #实际使用的phi
            predict_kappa = phi_action.get("kappa")
            sign_label = phi_action.get("sign_label")
            # logging.info(f"目前的kappa{predict_kappa.squeeze().detach().cpu().numpy()}")
            # dist = torch.distributions.VonMises(loc=predict_phi, concentration=predict_kappa)
            # dist = WrappedNormalSmallSigma(predict_phi, predict_kappa)
            # dist = ReparameterizedBeta(predict_phi, predict_kappa)
            dist = WrappedNormalAngleRLCompat(predict_phi, predict_kappa)
            # phi_entropy = von_mises_entropy_from_kappa(predict_kappa).mean()
            # direction = phi_action.get("direction") # 方向
            # direction_prob = F.softmax(direction, dim=-1)
            # direction_index = torch.argmax(direction_prob, -1)
            # direction_index = phi_action.get("direction_index")

            # direction_log_prob = torch.log(direction_prob.gather(dim=2,index=direction_index.unsqueeze(-1))) #使用原始的logits
            # log_std = phi_action.get("log_std")

            # dist = self.get_dist(predict_phi, log_std)
            theta = phi_action.get("mu")#实际使用的phi,二维的
            # theta = torch.clamp(theta,1e-5,np.pi)
            #### 旧版log prob计算
            log_prob_of_phi = dist.log_prob(theta).sum(dim=-1) # 真实使用的phi
            # log_prob_of_phi = theta_logprob_trunc_gauss(phi_action.get("mu"),predict_phi,log_std).unsqueeze(-1)

            # direction_index[direction_index==1] = -1 #梯度是正的就乘以负值
            # direction_index[direction_index==0] = 1
            # theta = theta * direction_index
            theta = theta.cpu().numpy()
            # log_prob_to_store = log_prob_of_action_taken.item()
            log_prob_to_store = prob # + log_prob_of_phi  #所有的log_prob相加，是不是
            # print(log_prob_of_phi.squeeze())
            # print(prob.squeeze())
            # print(phi_action.get("predict_phi").squeeze(),theta.squeeze(), log_prob_of_phi)
            return 1,np.array(qubit_index), theta, log_prob_to_store
        else:
            qubit_actions = qubit_action.get("qubit_indices") # list of tensor
            if isinstance(qubit_actions, torch.Tensor):
                qubit_actions = qubit_actions.item()
            elif isinstance(qubit_actions, np.array):
                qubit_actions = qubit_actions.item()
            else:
                qubit_actions = qubit_actions
            qubit_index = env.get_qubit_name(qubit_actions)
            return 1, np.array(qubit_index), mu.cpu().numpy(), None
    def get_action_prob(self, actions, gate_prob, qubit_prob,phi_action, mask=None):
        # gate_prob = gate_prob.get("gate_logits")
        # gate_prob = F.softmax(gate_prob, dim=-1)
        # pi = torch.log(gate_prob.gather(dim=2, index=actions[0])) # 门类型
        # entropy = Categorical(probs=gate_prob).entropy()
        
        qubit_prob = qubit_prob.get("qubit_probs")
        q = F.softmax(qubit_prob, dim=-1)
        pi = torch.log(q.gather(dim=2, index=actions[1])+1e-9)
        entropy = Categorical(probs=q).entropy()

        predict_phi = phi_action.get("predict_phi")
        predict_kappa = phi_action.get("kappa")
        sign_label = phi_action.get("sign_label")
        # log_std = phi_action.get("log_std")
        # dist = self.get_dist(predict_phi, log_std)
        # dist = torch.distributions.VonMises(loc=predict_phi, concentration=predict_kappa)
        # phi_entropy = von_mises_entropy_from_kappa(predict_kappa)
        # dist = WrappedNormalSmallSigma(predict_phi, predict_kappa)
        # dist = ReparameterizedBeta(predict_phi, predict_kappa)
        dist = WrappedNormalAngleRLCompat(predict_phi, predict_kappa)
        phi_entropy = dist.entropy()

        # direction = phi_action.get("direction") # 方向
        # direction_prob = F.softmax(direction, dim=-1)
        # direction_index = torch.argmax(direction_prob, -1)
        # direction_index = phi_action.get("direction_index")
        # direction_log_prob = torch.log(direction_prob.gather(dim=2,index=direction_index.unsqueeze(-1))) #使用原始的logits
        # driection_entropy = Categorical(probs=direction_prob).entropy()

        # log_prob_of_phi = theta_logprob_trunc_gauss(phi_action.get("mu"),predict_phi,log_std)

        pi = pi# + dist.log_prob(phi_action.get("mu")).unsqueeze(-1) # 需要做成二维的跟外边维度
        # pi = pi.squeeze() + log_prob_of_phi + direction_log_prob.squeeze()
        entropy = entropy# + phi_entropy
        return pi.squeeze(-1), entropy
    def v(self, s, hidden_state_ignored=None, qubit_state_dict=None):
        return self.value(s, hidden_state_ignored, qubit_state_dict)

    def put_data(self, trajectory_segment, energy=None):
        if trajectory_segment: 
            self.data_buffer.append(trajectory_segment)
            self.energy_redistri.append(energy)
    def reward_redistri(self, energy, reward):
        final_reward = energy.get("final_reward")
        contrib = energy.get("contrib")
        distri = copy.deepcopy(energy.get("energy_distri"))
        basic_energy = distri.pop()
        distri = np.array(distri)
        reward = np.array(reward).ravel()
        reward[-1] = reward[-1] - final_reward #最后一个的奖励需要减去最终的全局奖励
        coef = 0.1
        if final_reward > 0:
            # 最终受益是正的，那么需要给能量高值重新分配收益
            # mask = np.logical_and(distri < basic_energy,reward > 0)# mask = contrib > 0
            # values = reward[mask] # values = contrib[mask]
            # weight = values / np.sum(values)
            # reward[mask] = reward[mask] + final_reward * weight

            mask = contrib > 0
            values = contrib[mask]
            weight = values / np.sum(values)
            reward[mask] = reward[mask] + final_reward * weight * (1 + coef)

            mask = contrib < 0
            values = contrib[mask]
            weight = values / np.sum(values)
            reward[mask] = reward[mask] - final_reward * weight * coef #惩罚

        else:
            mask = contrib < 0
            values = contrib[mask]
            weight = values / np.sum(values)
            reward[mask] = reward[mask] - np.abs(final_reward) * weight * (1 + coef)

            mask = contrib > 0
            values = contrib[mask]
            weight = values / np.sum(values)
            reward[mask] = reward[mask] + np.abs(final_reward) * weight * coef #惩罚


            # 最终收益是负的，那么需要找到背锅的
            # reward = np.array(reward).ravel()
            # mask_type1 = distri > basic_energy
            # mask_type2 = reward < 0

            # values_type1 = reward[mask_type1] #高于基准能量的
            # values_type2 = reward[mask_type2] # 能量降了的
            # total_num = len(values_type1) + len(values_type2)
            # if len(values_type1)>0:
            #     weight = 1 / len(values_type1)
            #     reward[mask_type1] = reward[mask_type1] + final_reward * weight * len(values_type1) / total_num
            # if len(values_type2)>0:
            #     weight = np.abs(values_type2) / np.sum(np.abs(values_type2))
            #     reward[mask_type2] = reward[mask_type2] + final_reward * weight * len(values_type2) / total_num
        # reward = reward / np.max(np.abs(reward) + 1e-8)
        reward = reward.reshape(-1, 1).tolist()
        return reward

    def make_batch(self, obs_rms_current):
        # ... (make_batch method remains unchanged from previous MLP version) ...
        model_device = next(self.parameters()).device
        batch_s_norm_list, batch_a_list, batch_r_list, batch_s_prime_norm_list, \
        batch_done_list, batch_log_p_list = [], [], [], [], [], []
        batch_hidden_state_list = []
        batch_hidden_hx_list = []
        batch_hidden_cx_list = []
        actual_seq_lengths = []
        batch_qubit0_list = []
        batch_qubit1_list = []
        batch_qubit2_list = []
        batch_qubit3_list = []
        batch_gate_type_list = []
        batch_grad_list = []# 这个是运行了前半段得到的梯度，主要是解决theta的问题

        
        batch_gatex_type_lst = []
        batch_qubitx_lst = []
        batch_phix_lst = []
        batch_theta_lst = [] #重新优化后的theta参数,相当于比较优质的参数
        batch_gradient_lst = []# 这个是运行了之前环境的观测信息，主要是解决量子门的选择问题
        
        max_len = 0
        if not self.data_buffer: return None
        for traj in self.data_buffer: max_len = max(max_len, len(traj))
        if max_len == 0: return None

        graph_lst = [] # 收集所有的图数据
        for index, traj in enumerate(self.data_buffer):
            s_raw_lst, a_lst, r_lst, s_p_raw_lst, log_p_lst, done_lst = [],[],[],[],[],[]
            qubit0_lst = []

            gate_type_lst = []

            gatex_type_lst = []

            phix_lst = []

            grad_lst  = []
            cur_len = len(traj); actual_seq_lengths.append(cur_len)
            for trans in traj:
                s_r, a, r, s_p_r, d, lp, _, states = trans  #[3, array([3, 2]), -0.34360445]
                s_raw_lst.append(s_r); a_lst.append([a[2]]); r_lst.append([r])
                qubit0_lst.append([a[1]])#两个量子比特位
                grad_lst.append(a[3])
                gate_type_lst.append([a[0]]) #量子门类型
                s_p_raw_lst.append(s_p_r); log_p_lst.append([lp])
                done_lst.append([0.0 if d else 1.0])
                gatex_type_lst.append(states["gate_type"]) #量子门类型
                # batch_qubitx_lst.append(states["wires"]) #量子比特位
                phix_lst.append(states["phi"]) #量子门角度
                graph_lst.append(states["graph"]) #tuxin
            qubitx_lst = traj[-1][-1]["wires"] #最后一个包含了所有信息，直接区最后一个即可
            gradient_lst = traj[-1][-1]["gradient_list"] #最后一个包含了所有信息，直接区最后一个即可
            r_lst = self.reward_redistri(self.energy_redistri[index], r_lst)
            thetas = torch.tensor(self.energy_redistri[index]["final_thetas"]).to(model_device).reshape(-1, 1)
            pad_len = max_len - cur_len
            if pad_len > 0:
                s_raw_lst.extend([np.zeros_like(s_raw_lst[0])] * pad_len)
                a_lst.extend([[0.0]]*pad_len); r_lst.extend([[0.0]]*pad_len)
                s_p_raw_lst.extend([np.zeros_like(s_p_raw_lst[0])] * pad_len)
                log_p_lst.extend([[0.0]]*pad_len); done_lst.extend([[0.0]]*pad_len)
                qubit0_lst.extend([[0.0]]*pad_len); gate_type_lst.extend([[0.0]]*pad_len)
                grad_lst.extend([grad_lst[-1]]*pad_len)

                gatex_type_lst.extend([torch.tensor([[2]]).to(model_device)]*pad_len) #添加了IDENTITY
                # batch_qubitx_lst.extend([torch.tensor([[-1]]).unsqueeze(-1).to(model_device)]*pad_len) #添加了IDENTITY
                pad_qubitx = torch.tensor([[-1]]).unsqueeze(-1).to(model_device).expand((1, pad_len, 1))
                qubitx_lst = torch.concatenate([qubitx_lst, pad_qubitx], dim=1)

                pad_grad = torch.tensor([[0]]).unsqueeze(-1).to(model_device).expand((1, pad_len, 1))
                gradient_lst = torch.concatenate([gradient_lst, pad_grad], dim=1)# 这个是环境的观测变量，与另外一个梯度不同
                
                pad_theta = torch.tensor([0.0]).to(model_device).expand((pad_len, 1))
                thetas = torch.concatenate([thetas, pad_theta], dim=0)
                
                phix_lst.extend([torch.tensor([[0.0, 1.0]]).unsqueeze(0).to(model_device)]*pad_len) #添加了IDENTITY
                graph_lst.extend([graph_lst[-1]]*pad_len)
            grad_lst = torch.concatenate(grad_lst, dim=0) #seq 连接
            s_norm_np = np.array(s_raw_lst)#obs_rms_current.normalize(np.array(s_raw_lst))
            s_p_norm_np = np.array(s_p_raw_lst)#obs_rms_current.normalize(np.array(s_p_raw_lst))
            batch_s_norm_list.append(s_norm_np.tolist())
            batch_a_list.append(a_lst); batch_r_list.append(r_lst)
            batch_qubit0_list.append(qubit0_lst); batch_gate_type_list.append(gate_type_lst)
            batch_grad_list.append(grad_lst)

            batch_s_prime_norm_list.append(s_p_norm_np.tolist())
            batch_done_list.append(done_lst); batch_log_p_list.append(log_p_lst)

            batch_hidden_state_list.append(traj[0][-2])
            
            batch_qubitx_lst.append(qubitx_lst)
            batch_gatex_type_lst.append(torch.concat(gatex_type_lst,dim=-1)) #量子门类型
            batch_phix_lst.append(torch.concat(phix_lst, dim=1)) #量子门角度

            batch_theta_lst.append(thetas) #重新优化后的theta参数
            batch_gradient_lst.append(gradient_lst) # 这个是环境的观测变量，与另外一个梯度不同

        batch_grad_list = torch.concatenate(batch_grad_list, dim=1) #batch合并
        new_graph_lst = []

        for i in range(max_len):
            new_graph_lst.extend(graph_lst[i::max_len])
        batch_graph = Batch.from_data_list(new_graph_lst)

        gate_typex = torch.concat(batch_gatex_type_lst, dim=0).to(model_device) # [
        phix = torch.concat(batch_phix_lst, dim=0).to(model_device) # [
        wiresx = torch.concat(batch_qubitx_lst, dim=0).to(model_device) # [
        # all_lengths = [s_raw[-1]["lengths"] for traj in self.data_buffer for s_raw in traj]
        # lengths = torch.concat(all_lengths, dim=0)  # 每个分子量子比特的数量
        # all_lengths.insert(0, torch.tensor([0], dtype=torch.int64).to(model_device))  # 添加起始长度
        # cum = torch.cumsum(torch.concat(all_lengths,dim=0), dim=0)  # 累加长度
        batch_theta_lst = torch.concat(batch_theta_lst, dim=1).to(model_device) # [B*T, num_qubits, 1]
        batch_gradient_lst = torch.concat(batch_gradient_lst, dim=0).to(model_device) # [B*T, num_qubits, 1]
        # num_qubits = [traj[-1][-1]["num_qubits"] for traj in self.data_buffer]
        data = {
            # "lengths": lengths,  # 每个分子量子比特的数量
            "steps":actual_seq_lengths,  # 每个分子构建电路时实际使用的步数
            # "cum":cum,
            "wires": wiresx,  # 量子比特位
            "gate_type": gate_typex,  # 量子门类型
            "phi": phix,  # 量子门角度
            # "num_qubits":num_qubits, #真实的轨道数
            "graph":batch_graph,
            "thetas": batch_theta_lst, # 重新优化后的theta参数,用于mse的损失计算
            "gradient_list": batch_gradient_lst # 这个是环境的观测变量，与另外一个梯度不同
        }

        s_t = torch.tensor(np.array(batch_s_norm_list),dtype=torch.float).permute(1,0,2).to(model_device)
        a_t = torch.tensor(np.array(batch_a_list),dtype=torch.float).permute(1,0,2).to(model_device) #角度
        qubit0_t = torch.tensor(np.array(batch_qubit0_list),dtype=torch.long).permute(1,0,2).to(model_device) #量子比特位0
        grad_t = torch.tensor(batch_grad_list,dtype=torch.float).to(model_device) #梯度信息
        gate_type_t = torch.tensor(np.array(batch_gate_type_list),dtype=torch.long).permute(1,0,2).to(model_device) #量子门类型
        r_t = torch.tensor(np.array(batch_r_list),dtype=torch.float).permute(1,0,2).to(model_device)
        s_p_t = torch.tensor(np.array(batch_s_prime_norm_list),dtype=torch.float).permute(1,0,2).to(model_device)
        done_t = torch.tensor(np.array(batch_done_list),dtype=torch.float).permute(1,0,2).to(model_device)
        log_p_t = torch.tensor(np.array(batch_log_p_list),dtype=torch.float).permute(1,0,2).to(model_device)
        # hidden_state = torch.tensor(np.array(batch_hidden_state_list),dtype=torch.float).permute(1,0,2).to(model_device)
        # batch_hidden_hx = torch.concat(batch_hidden_hx_list).permute(1,0,2).to(model_device)
        # batch_hidden_cx = torch.concat(batch_hidden_cx_list).permute(1,0,2).to(model_device)
        # hidden_state = (batch_hidden_hx, batch_hidden_cx)
        hidden_state = batch_hidden_state_list
        self.clearn_buffer()
        return s_t, [gate_type_t, qubit0_t, a_t, grad_t], r_t, s_p_t, done_t, log_p_t, actual_seq_lengths, hidden_state, data
    def clearn_buffer(self):
        self.data_buffer = []
        self.energy_redistri = []
    def _explained_variance_t(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
        # y_true = returns/targets, y_pred = value(s)
        # 两者 shape 已经用 mask 过滤到 1D
        if y_true.numel() < 2:
            return float('nan')
        var_y = torch.var(y_true)
        if var_y <= 1e-12:
            return float('nan')
        return (1.0 - torch.var(y_true - y_pred) / (var_y + 1e-8)).item()

    def _safe_corrcoef(self, x: torch.Tensor, y: torch.Tensor) -> float:
        # 在样本过少或方差≈0时返回 nan
        x = x.flatten()
        y = y.flatten()
        if x.numel() < 3 or y.numel() < 3:
            return float('nan')
        if torch.std(x) < 1e-8 or torch.std(y) < 1e-8:
            return float('nan')
        c = torch.corrcoef(torch.stack([x, y]))[0, 1]
        return c.item()

    @torch.no_grad()
    def _diag_metrics(
        self,
        s, a, old_log_p,  # 输入 batch
        v_s_now, td_target, adv_padded_norm,
        mask,             # (T,B,1) bool
        eps_clip,
        pi_outputs=None,  # (gate_action, qubit_action, predictions, _, _) - 来自 self.pi(...)
        curr_log_p=None,  # 当前策略对 a 的 log prob（未裁剪）
        entropy_unmasked=None,  # 每步熵（与 get_action_prob 对齐）
        grad_refs: dict = None  # 可选：传入需要观测的模块以统计梯度范数
    ):
        """
        返回一个 dict，含关键诊断指标。所有统计都只在 mask 为 True 的步上进行。
        """
        diag = {}
        # ---- 展开 mask ----
        m = mask.squeeze(-1)  # (T,B)
        old_log_p = old_log_p.squeeze(-1) # (T,B)
        if m.any():
            # 展平到 1D
            def _flat(x):
                return x[m].reshape(-1)

            # 1) 策略侧
            if curr_log_p is not None:
                # 注意：这里的 ratio_raw 不做 clamp，用于真实 clipfrac 统计
                ratio_raw = torch.exp(curr_log_p - old_log_p)
                clipped = torch.logical_or(ratio_raw > (1 + eps_clip), ratio_raw < (1 - eps_clip))
                diag["clipfrac"] = clipped[m].float().mean().item()

                # PPO 常用近似 KL: E_old[logπ_old - logπ_new]
                approx_kl = (old_log_p[m] - curr_log_p[m])#.abs().mean().item()

                kl_signed = (-approx_kl).mean()
                kl_quad = 0.5 * (approx_kl**2).mean()
                approx_kl = torch.max(kl_quad, kl_signed.abs())
                diag["approx_kl"] = max(approx_kl, 0.0)  # 理论应为非负，数值上可能略负

                # ratio 统计（帮助观察是否爆炸/崩塌）
                rr = ratio_raw[m]
                diag["ratio_mean"] = rr.mean().item()
                diag["ratio_std"]  = rr.std().item()
                diag["ratio_p95"]  = torch.quantile(rr, 0.95).item()
                diag["ratio_p05"]  = torch.quantile(rr, 0.05).item()
            else:
                diag["clipfrac"] = float('nan')
                diag["approx_kl"] = float('nan')

            if entropy_unmasked is not None:
                ent = entropy_unmasked[m]
                diag["entropy"] = ent.mean().item()
            else:
                diag["entropy"] = float('nan')

            # 若 predictions 含 (mu, log_std)，给出连续动作 std 均值
            diag["action_std_mean"] = float('nan')
            if pi_outputs is not None and len(pi_outputs) >= 3 and isinstance(pi_outputs[2], (tuple, list)):
                preds = pi_outputs[2]
                if len(preds) >= 2 and preds[1] is not None:
                    log_std = preds[1]
                    try:
                        # 若形状含时间维，按 mask 取
                        if log_std.shape[:2] == mask.shape[:2]:
                            std_flat = torch.exp(log_std)[m]
                        else:
                            std_flat = torch.exp(log_std).reshape(-1, log_std.shape[-1])
                            std_flat = std_flat.mean(dim=0)  # 无法对齐 mask 时取均值
                        diag["action_std_mean"] = std_flat.mean().item()
                    except Exception:
                        pass

            # 2) 价值/优势侧
            v_flat   = _flat(v_s_now.detach())
            tgt_flat = _flat(td_target.detach())
            adv_flat = _flat(adv_padded_norm.detach())

            diag["value_ev"]  = self._explained_variance_t(v_flat, tgt_flat)
            diag["adv_mean"]  = adv_flat.mean().item()
            diag["adv_std"]   = adv_flat.std().item()
            # 一阶 MC advantage 近似：delta = td_target - V(s)
            delta_flat = tgt_flat - v_flat
            diag["adv_mc_corr"] = self._safe_corrcoef(adv_flat, delta_flat)

            # 3) 梯度范数（可选）
            if grad_refs:
                for name, module in grad_refs.items():
                    total = 0.0
                    count = 0
                    for p in module.parameters():
                        if p.grad is not None:
                            total += p.grad.data.norm(2).item()
                            count += 1
                    diag[f"grad_norm_{name}"] = total / max(count, 1)
        else:
            # 无有效样本
            diag = {
                "clipfrac": float('nan'),
                "approx_kl": float('nan'),
                "entropy": float('nan'),
                "action_std_mean": float('nan'),
                "value_ev": float('nan'),
                "adv_mean": float('nan'),
                "adv_std": float('nan'),
                "adv_mc_corr": float('nan'),
            }
        return diag

    ### ----- KL 崩塌检测代码  -----
    @torch.no_grad()
    def _flatten_mask(self, x, mask):
        """把 (T,B,...) 的张量按 mask(True)拉平成 (N,...)；mask: (T,B,1)"""
        m = mask.squeeze(-1)
        return x[m]

    @torch.no_grad()
    def _sanity_check_logp_core(self, a, old_log_p, pi_outputs, mask):
        """
        基础一致性：用“当前策略”对缓冲区动作 a 重算 logp，与 old_log_p 比较。
        要求：self.get_action_prob(a, ...) 与训练时的定义完全一致（逐时刻、按维求和）。
        """
        gate_action, qubit_action, predictions, _, _ = pi_outputs
        curr_log_p_now, _ = self.get_action_prob(a, gate_action, qubit_action, predictions)  # (T,B)
        curr_log_p_now = curr_log_p_now.unsqueeze(-1)  # -> (T,B,1)

        ol = self._flatten_mask(old_log_p,        mask).float()
        cu = self._flatten_mask(curr_log_p_now,   mask).float()

        stats = {
            "old_abs_mean":  ol.abs().mean().item() if ol.numel() else float('nan'),
            "cur_abs_mean":  cu.abs().mean().item() if cu.numel() else float('nan'),
            "diff_mean":     (ol - cu).mean().item() if ol.numel() else float('nan'),
            "diff_std":      (ol - cu).std().item()  if ol.numel() else float('nan'),
            "approx_kl_diff": (ol - cu).mean().item() if ol.numel() else float('nan'),
        }
        return stats, curr_log_p_now

    @torch.no_grad()
    def _sanity_check_components(self, a, old_parts, new_parts, mask):
        """
        分量级一致性：离散(门/比特)与连续(角度)的 old/new logp 按相同聚合方式比较。
        - old_parts/new_parts：dict，比如 {"gate": logp, "qubit": [logp1, logp2...], "theta": logp}
        注：这些需要你在 rollout 时保存 old 分量 logp（或 old 参数），并在 get_action_prob 中能分别返回分量 logp
        """
        out = {}
        def _cmp(name, old_t, new_t):
            if old_t is None or new_t is None: 
                out[f"{name}_present"] = False
                return
            # 形状对齐到 (T,B,1)
            if new_t.dim() == 2: new_t = new_t.unsqueeze(-1)
            if old_t.dim() == 2: old_t = old_t.unsqueeze(-1)
            o = self._flatten_mask(old_t, mask).float()
            n = self._flatten_mask(new_t, mask).float()
            if o.numel() == 0:
                out[f"{name}_present"] = False
                return
            out[f"{name}_present"]  = True
            out[f"{name}_old_mean"] = o.mean().item()
            out[f"{name}_new_mean"] = n.mean().item()
            out[f"{name}_diff_mean"]= (o-n).mean().item()
            out[f"{name}_diff_std"] = (o-n).std().item()

        # gate
        _cmp("gate",  old_parts.get("gate"),  new_parts.get("gate"))
        # qubit（可能多路，逐个比）
        if isinstance(old_parts.get("qubit"), (list, tuple)) and isinstance(new_parts.get("qubit"), (list, tuple)):
            for i,(oq,nq) in enumerate(zip(old_parts["qubit"], new_parts["qubit"])):
                _cmp(f"qubit{i}", oq, nq)
        else:
            _cmp("qubit", old_parts.get("qubit"), new_parts.get("qubit"))
        # theta（连续角度）
        _cmp("theta", old_parts.get("theta"), new_parts.get("theta"))

        return out

    @torch.no_grad()
    def _true_kl_if_available(self, old_dist, new_dist, mask):
        """
        可选：若能构造 old/new 分布对象（来自旧参数与当前参数），直接用 torch 的 KL。
        返回 mean true KL（只在有效步上）。
        """
        if old_dist is None or new_dist is None:
            return float('nan')
        # 允许分布返回( T,B,Dim )的 kl，各时刻各维求和到 (T,B)
        kl = torch.distributions.kl.kl_divergence(old_dist, new_dist)
        if kl.dim() == 3:
            kl = kl.sum(dim=-1, keepdim=True)  # 按维求和
        elif kl.dim() == 2:
            kl = kl.unsqueeze(-1)
        kl_valid = self._flatten_mask(kl, mask)
        return kl_valid.mean().item() if kl_valid.numel() else float('nan')

    @torch.no_grad()
    def debug_kl_block(self, a, old_log_p, mask, pi_outputs,
                    old_parts=None, new_parts=None,
                    old_dist=None, new_dist=None,
                    tag=""):
        """
        综合打印：量纲/对齐 + 分量 + 真KL（若可用）
        - old_parts/new_parts：若 get_action_prob 能返回各分量 logp，可传入用于逐分量比对
        - old_dist/new_dist：若 rollout 缓存了旧参数，可构造分布做真 KL
        """
        stats, curr_log_p_now = self._sanity_check_logp_core(a, old_log_p, pi_outputs, mask)
        msg = [f"[LOGP-CHECK]{(' '+tag) if tag else ''} ",
            f"|old|={stats['old_abs_mean']:.4g} |cur|={stats['cur_abs_mean']:.4g} ",
            f"mean(old-cur)={stats['diff_mean']:.4g} std(old-cur)={stats['diff_std']:.4g} ",
            f"approxKL(old||cur)~{stats['approx_kl_diff']:.4g}"]

        if old_parts is not None and new_parts is not None:
            comp = self._sanity_check_components(a, old_parts, new_parts, mask)
            # 只打印存在的分量的均值差
            for k,v in comp.items():
                if k.endswith("_diff_mean"):
                    msg.append(f" {k}={v:.4g}")

        true_kl = self._true_kl_if_available(old_dist, new_dist, mask)
        if true_kl == true_kl:  # 非 NaN
            msg.append(f" trueKL={true_kl:.4g}")

        # logging.info("".join(msg))
        return stats  # 可用于阈值判断
    def train_net_v(self, obs_rms_for_batch, cycle_num, max_training_cycles_arg, ref_agent):
        # ... (train_net structure remains largely the same) ...
        # Key is that the optimizer now uses different LRs for actor/critic params

        batch_data = self.make_batch(obs_rms_for_batch)
        if batch_data is None: return 0.0, 0.0, 0.0
        s, a, r, s_p, done_mask, old_log_p, actual_seq_lengths,initial_hidden,data = batch_data
        # a[1] = torch.concat(a[1], dim=-1)  # Concatenate qubit0 and qubit1 actions
        seq_len_pad = s.size(0); batch_s_size = s.size(1)
        tot_actor_loss, tot_critic_loss, tot_entropy = 0,0,0
        first_epoch_printed = False
        
        with torch.no_grad():
            v_s_prime = self.v(s_p, initial_hidden, data)
            v_s = self.v(s, initial_hidden, data)
            # r = r + gamma * v_s_prime - v_s #去掉塑形
            td_target = r + gamma * v_s_prime * done_mask
            delta = td_target - v_s
            adv_padded = torch.zeros_like(delta)
            for b_idx in range(batch_s_size):
                adv=0.0; act_len=actual_seq_lengths[b_idx]
                for t_idx in reversed(range(min(act_len, delta.size(0)))):
                    if t_idx < delta.shape[0] and t_idx < done_mask.shape[0]:
                        adv = delta[t_idx,b_idx,0]+gamma*lmbda*adv*done_mask[t_idx,b_idx,0]
                        adv_padded[t_idx,b_idx,0]=adv
            mask = torch.zeros((seq_len_pad,batch_s_size,1),dtype=torch.bool,device=s.device)
            for b_idx in range(batch_s_size):
                if actual_seq_lengths[b_idx]>0 : mask[:actual_seq_lengths[b_idx],b_idx,:]=True
            critic_target = (adv_padded + v_s).detach()
            adv_valid = adv_padded[mask]
            if adv_valid.numel()>1:
                adv_mean,adv_std=adv_valid.mean(),adv_valid.std()
                adv_norm_flat=(adv_valid-adv_mean)/(adv_std+1e-8)
                adv_padded_norm=torch.zeros_like(adv_padded); adv_padded_norm[mask]=adv_norm_flat
            elif adv_valid.numel()==1: 
                adv_padded_norm=adv_padded-adv_valid.mean()
            else: 
                adv_padded_norm=torch.zeros_like(adv_padded)
            # adv_padded_norm = adv_padded
            adv_padded_norm = adv_padded_norm.squeeze(-1)
        
        # 为了在 cycle 级别汇总，准备一个容器
        cycle_diag_collector = []

        for i_k_epoch in range(K_epoch):
            v_s = self.v(s, initial_hidden, data)
            critic_l_unmasked = F.smooth_l1_loss(v_s, critic_target,reduction='none')
            critic_l = critic_l_unmasked[mask].mean() if mask.any() else torch.tensor(0.0,device=s.device)
            self.critic_optimizer.zero_grad(); critic_l.backward(); 
            torch.nn.utils.clip_grad_norm_(self.value.parameters(), 1.0); self.critic_optimizer.step()
            if i_k_epoch >= K_epoch//4: #0:#
                self.actor_optimizer.zero_grad() #先清理一次防止残留
                # if cycle_num/max_training_cycles_arg > 0.1:
                # a[3] 是三维，修改成2维
                grad = a[3].squeeze(-1)
                sign_label = -torch.sign(grad)
                forced_actions = {"type":a[0], "wires":a[1], "phi":a[2],"grad":a[3].squeeze(-1),"mode":"train","sign":sign_label}
                pi_outputs = self.pi(s, initial_hidden,data,forced_actions)
                gate_action, qubit_action, predictions, _, _ = pi_outputs
    
                loss_kl = torch.tensor(0.0, device=s.device)
                # if ref_agent is not None:
                #     with torch.no_grad():
                #         ref_gate_logits, ref_qubit_logits_list, expert_theta_prob, _, _ = ref_agent.pi(s, initial_hidden,data)
                #         ref_mu, ref_log_std = expert_theta_prob  
                #     # a) 门类型的 KL 散度
                #     # KL(p||q) = sum(p * (log(p) - log(q)))
                #     p_gate = F.softmax(ref_gate_logits, dim=-1)
                #     q_gate_log = F.log_softmax(max_prob_gate, dim=-1) # 当前策略的 log_softmax
                #     kl_gate = torch.sum(p_gate * (torch.log(p_gate + 1e-8) - q_gate_log), dim=-1, keepdim=True)
                    
                #     # b) 量子比特的 KL 散度
                #     kl_qubits = torch.tensor(0.0, device=s.device)
                #     for i in range(len(max_qubit_prob)):
                #         p_qubit = F.softmax(ref_qubit_logits_list[i], dim=-1)
                #         q_qubit_log = F.log_softmax(max_qubit_prob[i], dim=-1)
                #         kl_qubits = kl_qubits + torch.sum(p_qubit * (torch.log(p_qubit + 1e-8) - q_qubit_log), dim=-1, keepdim=True)
                    
                #     # c) 角度（连续）的 KL 散度
                #     # KL( N(mu1, std1) || N(mu2, std2) )
                #     dist_ref = self.get_dist(ref_mu, ref_log_std)
                #     dist_curr = self.get_dist(mu_curr, log_std_curr)
                #     kl_angle = torch.distributions.kl.kl_divergence(dist_ref, dist_curr)

                #     # 将所有 KL 散度相加，并在有效步骤上取平均
                #     total_kl_unmasked = (kl_gate + kl_qubits + kl_angle) * self.BETA_KL
                #     print("kl_gate:", kl_gate[mask].mean().item(), "kl_qubits:", kl_qubits[mask].mean().item(), "kl_angle:", kl_angle[mask].mean().item())
                #     loss_kl = total_kl_unmasked[mask].mean() if mask.any() else torch.tensor(0.0, device=s.device)
                # else:
                #     loss_kl = torch.tensor(0.0, device=s.device)

                curr_log_p, entropy_unmasked = self.get_action_prob(a, gate_action, qubit_action, predictions,)#entropy_unmasked需要二维的, curr_log_p是二维的
                # curr_log_p = curr_log_p.unsqueeze(-1)
                entropy_unmasked = entropy_unmasked.unsqueeze(-1)

                #### kl 检查
                old_parts = None
                new_parts = None
                # 例如：
                # old_parts = {"gate": old_gate_logp, "qubit": old_qubit_logps, "theta": old_theta_logp}
                # new_parts = {"gate": gate_logp,     "qubit": qubit_logps,     "theta": theta_logp}

                # 如果 rollout 里缓存了 old 参数，可构造分布（可选）
                old_dist = None  # e.g., self.build_dist_from_old_params(batch_old_params)
                new_dist = None  # e.g., self.build_dist_from_new_params(predictions)

                # 打印一次综合诊断（tag 帮你区分在哪个 K-epoch）
                self.debug_kl_block(
                    a=a,
                    old_log_p=old_log_p,       # (T,B,1) 或 (T,B)；内部会适配
                    mask=mask,                 # (T,B,1)
                    pi_outputs=(gate_action, qubit_action, predictions, None, None),
                    old_parts=old_parts,       # 可选
                    new_parts=new_parts,       # 可选
                    old_dist=old_dist,         # 可选
                    new_dist=new_dist,         # 可选
                    tag=f"Cycle{cycle_num}/K{i_k_epoch+1}"
                )

                # # 2) 本轮的 BC 系数（随训练衰减到 0）
                # lambda_bc = bc_coeff_schedule(
                #     step=cycle_num,
                #     total_steps=max_training_cycles_arg,
                #     base=0.1,        # 起步强度（可先 0.05~0.1）
                #     final=0.0,
                #     mode="cosine",
                #     warmup_frac=0.05
                # )

                # # 3) 只对 θ 加一个温和的 BC（建议 Huber）
                # bc_loss_theta = theta_bc_loss_bounded(
                #     mu=mu_curr,
                #     theta_target=theta_teacher,
                #     mask=mask,
                #     kind="huber",
                #     huber_delta=0.1
                # )
                # old_log_p 是一个三维的，需要压缩维度,这里的pi都转成二维计算
                entropy = entropy_unmasked[mask].mean() if mask.any() else torch.tensor(0.0,device=s.device)
                log_ratio = curr_log_p - old_log_p.detach().squeeze(-1)  # 阈值可调, torch.clamp(curr_log_p - old_log_p.detach())min=-2.0, max=2.0
                ratio = torch.exp(log_ratio)
                surr1 = ratio * adv_padded_norm
                surr2 = torch.clamp(ratio,1-eps_clip,1+eps_clip) * adv_padded_norm
                actor_l_unmasked = -torch.min(surr1, surr2).unsqueeze(-1)
                actor_l = actor_l_unmasked[mask].mean() if mask.any() else torch.tensor(0.0,device=s.device)
                loss = actor_l - ENTROPY_COEF * entropy + loss_kl

                # ======= 诊断：收集一次（每个 K-epoch 都可以收，也可只在最后一个 K-epoch 收）=======
                diag = self._diag_metrics(
                    s=s, a=a, old_log_p=old_log_p.detach(),
                    v_s_now=v_s, td_target=critic_target,
                    adv_padded_norm=adv_padded_norm.detach(),
                    mask=mask, eps_clip=eps_clip,
                    pi_outputs=pi_outputs,
                    curr_log_p=curr_log_p.detach(),
                    entropy_unmasked=entropy_unmasked.detach(),
                    grad_refs={"actor": self.agent, "critic": self.value}
                )
                cycle_diag_collector.append(diag)
                logging.info(f"Cycle {cycle_num}, K_Epoch {i_k_epoch+1}, "
                            f"Actor {actor_l.item():.4f}, Critic {critic_l.item():.4f}, "
                            f"Entropy {diag['entropy']:.4f}, KL~ {diag['approx_kl']:.4g}, "
                            f"clipfrac {diag['clipfrac']:.2f}, EV {diag['value_ev']:.3f}, "
                            f"A(mean/std) {diag['adv_mean']:.3g}/{diag['adv_std']:.3g}, "
                            f"corr(GAE,MC) {diag['adv_mc_corr']:.3f}")


                # —— 在得到 curr_log_p 之后，先算 Δlogp（不要用裁剪后的 ratio）——
                dlogp = (curr_log_p.detach() - old_log_p.detach().squeeze(-1))  # [T,B]
                kl_signed = ( -dlogp ).mean()              # mean(old - new)
                kl_sq     = 0.5 * (dlogp ** 2).mean()      # 二阶近似
                kl_safe   = torch.max(kl_sq, kl_signed.abs())
                if kl_safe>0.03 or diag['clipfrac']>0.2:
                    K_epoch = i_k_epoch + 1
                    break


                print(f"Cycle {cycle_num}, K_Epoch {i_k_epoch+1}, Actor Loss: {actor_l.item():.4f}, Critic Loss: {critic_l.item():.4f}, KL Loss: {loss_kl.item():.4f}, Entropy: {entropy.item():.4f}")
                self.actor_optimizer.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.agent.parameters(), 1.0)
                self.actor_optimizer.step()
                # else:
                #     with torch.no_grad():
                #         max_prob_gate, max_qubit_prob, theta_prob, _, _ = self.pi(s, initial_hidden,data)
                #         mu_curr, log_std_curr = theta_prob
                #         curr_log_p, entropy_unmasked = self.get_action_prob(a, max_prob_gate, max_qubit_prob, mu_curr, log_std_curr,)
                #         entropy = entropy_unmasked[mask].mean() if mask.any() else torch.tensor(0.0,device=s.device)
                #         ratio = torch.exp(curr_log_p - old_log_p.detach())
                #         surr1 = ratio * adv_padded_norm
                #         surr2 = torch.clamp(ratio,1-eps_clip,1+eps_clip) * adv_padded_norm
                #         actor_l_unmasked = -torch.min(surr1, surr2)
                #         actor_l = actor_l_unmasked[mask].mean() if mask.any() else torch.tensor(0.0,device=s.device)
                #         loss = actor_l - ENTROPY_COEF * entropy

                


                # Print parameter sum changes AFTER step for EACH K_epoch if detailed logging enabled
                if not first_epoch_printed and (cycle_num % 10 == 0 or cycle_num < 5 or cycle_num == max_training_cycles_arg -1) :
                    if i_k_epoch == K_epoch -1 : # After last K_epoch step
                        log.info(f"K_Epoch {i_k_epoch+1} FINAL POST-STEP: fc1_actor_w_sum={self.fc1_actor.weight.data.sum().item():.7f}, log_std={self.log_std.data.cpu().numpy()}")

                tot_actor_loss+=actor_l.item(); tot_critic_loss+=critic_l.item(); tot_entropy+=entropy.item()
                if not first_epoch_printed and (cycle_num%10==0 or cycle_num<5 or cycle_num == max_training_cycles_arg-1): first_epoch_printed=True
        
        # ======= 每个 cycle 末尾汇总一次诊断（对 K-epoch 做平均）=======
        if len(cycle_diag_collector) > 0:
            keys = cycle_diag_collector[0].keys()
            cycle_diag = {k: float(torch.tensor([d[k] for d in cycle_diag_collector if (not math.isnan(d[k]))]).mean().item()
                                    if any((not math.isnan(d[k])) for d in cycle_diag_collector) else float('nan'))
                          for k in keys}
            # 控制台/日志打印（或写 TensorBoard：self.tb.add_scalar(...)）
            logging.info(f"[DIAG][Cycle {cycle_num}] "
                        f"Entropy {cycle_diag.get('entropy', float('nan')):.4f}, "
                        f"KL~ {cycle_diag.get('approx_kl', float('nan')):.4g}, "
                        f"clipfrac {cycle_diag.get('clipfrac', float('nan')):.2f}, "
                        f"EV {cycle_diag.get('value_ev', float('nan')):.3f}, "
                        f"Aμ {cycle_diag.get('adv_mean', float('nan')):.3g}, "
                        f"Aσ {cycle_diag.get('adv_std', float('nan')):.3g}, "
                        f"corr {cycle_diag.get('adv_mc_corr', float('nan')):.3f}, "
                        f"ratio μ/σ {cycle_diag.get('ratio_mean', float('nan')):.3g}/{cycle_diag.get('ratio_std', float('nan')):.3g}")
        
        
        self.lr_decay(cycle_num, max_training_cycles_arg)
        return tot_actor_loss/K_epoch, tot_critic_loss/K_epoch, tot_entropy/K_epoch

    def train_net(self, obs_rms_for_batch, cycle_num, max_training_cycles_arg, ref_agent):
        # =========[MC-ONLY] 开关与参数 =========
        use_mc_only      = False          # ← 实验1：只用纯MC优势。验证完改回 False
        gamma_mc         = 1.0           # ← 你的 reward 已“重新分配且守恒”，避免二次折扣 → 取1.0
        use_positive_adv = False          # ← 短期止跌，先只用正优势；验证完可关

        # 小工具：MC 回报（T,B 或 T,B,1 都支持）
        def _compute_mc_returns(r, done_mask, gamma):
            # r, done_mask: shape [T,B] or [T,B,1]; done_mask=1表示未终止，0表示终止（与你代码一致）
            if r.dim() == 3: r = r.squeeze(-1)
            if done_mask.dim() == 3: done_mask = done_mask.squeeze(-1)
            T, B = r.shape
            G = r.new_zeros(T, B)
            running = r.new_zeros(B)
            for t in range(T-1, -1, -1):
                running = r[t] + gamma * running * done_mask[t]
                G[t] = running
            return G  # [T,B]

        # ========= 原始你的代码 =========
        batch_data = self.make_batch(obs_rms_for_batch)
        if batch_data is None: return 0.0, 0.0, 0.0
        s, a, r, s_p, done_mask, old_log_p, actual_seq_lengths, initial_hidden, data = batch_data
        seq_len_pad = s.size(0); batch_s_size = s.size(1)
        tot_actor_loss, tot_critic_loss, tot_entropy = 0, 0, 0
        first_epoch_printed = False

        # =========[MC-ONLY] 分支：优势构造 =========
        with torch.no_grad():
            if use_mc_only:
                # 1) 冻结 Critic 参数，避免反向传播 & 更新
                # for p in self.value.parameters():
                #     p.requires_grad_(False)

                # 2) 纯 MC 回报作为优势（不再用 GAE / V(s), V(s')）
                G = _compute_mc_returns(r, done_mask, gamma_mc)    # [T,B]
                # 按实际有效步构造 mask（你原代码已有）
                mask = torch.zeros((seq_len_pad, batch_s_size, 1), dtype=torch.bool, device=s.device)
                for b_idx in range(batch_s_size):
                    if actual_seq_lengths[b_idx] > 0:
                        mask[:actual_seq_lengths[b_idx], b_idx, :] = True

                # 标准化（仅 batch 级；不要先按每条轨迹再按 batch 二次归一化）
                G_valid = G[mask.squeeze(-1)]
                if G_valid.numel() > 1:
                    G_mean, G_std = G_valid.mean(), G_valid.std()
                    adv_padded_norm = (G - G_mean) / (G_std + 1e-8)   # [T,B]
                else:
                    adv_padded_norm = G - G_valid.mean() if G_valid.numel() == 1 else G.new_zeros(G.shape)

                if use_positive_adv:
                    adv_padded_norm = torch.relu(adv_padded_norm)

                # 与后续计算保持一致的形状（你的 actor 处用的是 [T,B]）
                adv_padded_norm = adv_padded_norm  # [T,B]
                critic_target = None               # MC-only 不需要
            else:
                # ========= 走你原先的 GAE 路径 =========
                mask = torch.zeros((seq_len_pad, batch_s_size, 1), dtype=torch.bool, device=s.device)
                for b_idx in range(batch_s_size):
                    if actual_seq_lengths[b_idx] > 0:
                        mask[:actual_seq_lengths[b_idx], b_idx, :] = True
                
                r_valid = r[mask]
                if r_valid.numel() > 1:
                    r_norm = torch.zeros_like(r)
                    # adv_mean, adv_std = r_valid.mean(), r_valid.std()
                    # adv_norm_flat = (r_valid -adv_mean) / (adv_std + 1e-8)
                    # r_norm[mask] = adv_norm_flat
                    for i in range(5):  # 有5个环境需要分组归一化,这段代码有针对性了，需要注意修改
                        # mask_env = mask.detach().clone()
                        mask_env = torch.zeros_like(mask, dtype=torch.bool).to(mask.device)
                        mask_env[:,i::5,:] = True
                        mask_env_ = torch.logical_and(mask_env, mask)
                        r_valid = r[mask_env_]
                        adv_mean, adv_std = r_valid.mean(), r_valid.std()
                        adv_norm_flat = (r_valid -adv_mean) / (adv_std + 1e-8)
                        r_norm[mask_env_] = adv_norm_flat
                elif r_valid.numel() == 1:
                    r_norm = r - r_valid.mean()
                else:
                    r_norm = torch.zeros_like(r)



                v_s_prime = self.v(s_p, initial_hidden, data)
                v_s = self.v(s, initial_hidden, data)
                td_target = r_norm# + gamma * v_s_prime * done_mask
                delta = td_target - v_s
                adv_padded = torch.zeros_like(delta)
                for b_idx in range(batch_s_size):
                    adv = 0.0; act_len = actual_seq_lengths[b_idx]
                    for t_idx in reversed(range(min(act_len, delta.size(0)))):
                        if t_idx < delta.shape[0] and t_idx < done_mask.shape[0]:
                            adv = delta[t_idx, b_idx, 0] + gamma * lmbda * adv * done_mask[t_idx, b_idx, 0]
                            adv_padded[t_idx, b_idx, 0] = adv


                critic_target = (adv_padded + v_s).detach()
                adv_valid = adv_padded[mask]
                if adv_valid.numel() > 1:
                    adv_padded_norm = torch.zeros_like(adv_padded)
                    for i in range(5):  # 有5个环境需要分组归一化,这段代码有针对性了，需要注意修改
                        # mask_env = mask.detach().clone()
                        mask_env = torch.zeros_like(mask, dtype=torch.bool).to(mask.device)
                        mask_env[:,i::5,:] = True
                        mask_env_ = torch.logical_and(mask_env, mask)
                        adv_valid = adv_padded[mask_env_]
                        adv_mean, adv_std = adv_valid.mean(), adv_valid.std()
                        adv_norm_flat = (adv_valid - adv_mean) / (adv_std + 1e-8)
                        adv_padded_norm[mask_env_] = adv_norm_flat
                    # adv_mean, adv_std = adv_valid.mean(), adv_valid.std()
                    # adv_norm_flat = (adv_valid - adv_mean) / (adv_std + 1e-8)
                    # adv_padded_norm[mask] = adv_norm_flat

                elif adv_valid.numel() == 1:
                    adv_padded_norm = adv_padded - adv_valid.mean()
                else:
                    adv_padded_norm = torch.zeros_like(adv_padded)
                adv_padded_norm = adv_padded_norm.squeeze(-1)  # [T,B]

        # ========= K-epoch 更新循环 =========
        cycle_diag_collector = []
        K_epoch = 32
        for i_k_epoch in range(K_epoch):

            # -------- Critic 更新：MC-only 直接跳过 --------
            if use_mc_only:
                critic_l = torch.tensor(0.0, device=s.device)
            else:
                v_s_now = self.v(s, initial_hidden, data)
                # critic_l_unmasked = F.smooth_l1_loss(v_s_now, critic_target, reduction='none')
                critic_l_unmasked = F.huber_loss(v_s_now, critic_target, reduction='none')
                critic_l = critic_l_unmasked[mask].mean() if mask.any() else torch.tensor(0.0, device=s.device)
                self.critic_optimizer.zero_grad()
                critic_l.backward()
                torch.nn.utils.clip_grad_norm_(self.value.parameters(), 1.0)
                self.critic_optimizer.step()

            # -------- Actor 更新（保留你 PPO 的流程）--------
            if i_k_epoch > (K_epoch // 4) * 3:#K_epoch // 4:,前5回合不更新
                self.actor_optimizer.zero_grad()

                # 你的策略前向（保持不变）
                grad = a[3].squeeze(-1)  # a[3] 三维→二维
                sign_label = -torch.sign(grad)
                forced_actions = {"type": a[0], "wires": a[1], "phi": a[2], "grad": grad, "mode": "train", "sign": sign_label}
                pi_outputs = self.pi(s, initial_hidden, data, forced_actions)
                gate_action, qubit_action, predictions, _, _ = pi_outputs


                loss_kl = torch.tensor(0.0, device=s.device)
                if ref_agent is not None:
                    with torch.no_grad():
                        ref_gate_action, ref_qubit_action, predictions, _, _ = ref_agent.pi(s, initial_hidden, data, forced_actions)
                    # a) 门类型的 KL 散度
                    # KL(p||q) = sum(p * (log(p) - log(q)))

                    # b) 量子比特的 KL 散度
                    # kl_qubits = torch.tensor(0.0, device=s.device)

                    p_qubit = F.softmax(ref_qubit_action["qubit_probs"], dim=-1)
                    q_qubit_log = F.log_softmax(qubit_action["qubit_probs"], dim=-1)
                    invalid_mask = qubit_action["qubit_probs"].isinf()
                    _kl = p_qubit * (torch.log(p_qubit + 1e-8) - q_qubit_log)
                    _kl[invalid_mask] = 0.0  # 避免 NaN
                    kl_qubits = torch.sum(_kl, dim=-1, keepdim=True)
                    
                    # c) 角度（连续）的 KL 散度
                    # KL( N(mu1, std1) || N(mu2, std2) )

                    # 将所有 KL 散度相加，并在有效步骤上取平均
                    total_kl_unmasked = kl_qubits * self.BETA_KL
                    loss_kl = total_kl_unmasked[mask].mean() if mask.any() else torch.tensor(0.0, device=s.device)
                else:
                    loss_kl = torch.tensor(0.0, device=s.device)

                thesas_loss = F.smooth_l1_loss(predictions["predict_phi"],data["thetas"], reduction='none')
                thesas_loss = thesas_loss[mask.squeeze(-1)].mean() if mask.any() else torch.tensor(0.0, device=s.device)
                # 计算 logp / 熵（保持你原逻辑）
                curr_log_p, entropy_unmasked = self.get_action_prob(a, gate_action, qubit_action, predictions)
                entropy_unmasked = entropy_unmasked.unsqueeze(-1)

                # PPO 核心（保持）：ratio / clip
                entropy = entropy_unmasked[mask].mean() if mask.any() else torch.tensor(0.0, device=s.device)
                log_ratio = curr_log_p - old_log_p.detach().squeeze(-1)          # [T,B]
                ratio = torch.exp(log_ratio)
                surr1 = ratio * adv_padded_norm                                   # [T,B]
                surr2 = torch.clamp(ratio, 1 - eps_clip, 1 + eps_clip) * adv_padded_norm
                actor_l_unmasked = -torch.min(surr1, surr2).unsqueeze(-1)         # [T,B,1]
                actor_l = actor_l_unmasked[mask].mean() if mask.any() else torch.tensor(0.0, device=s.device)

                # # 打印梯度范数比例
                # util_grad = torch.autograd.grad(actor_l, self.agent.parameters(), retain_graph=True, allow_unused=True)
                # ent_grad  = torch.autograd.grad(entropy, self.agent.parameters(),allow_unused=True)

                # norm_util = torch.sqrt(sum((g.norm()**2 for g in util_grad if g is not None)))
                # norm_ent  = torch.sqrt(sum((g.norm()**2 for g in ent_grad if g is not None)))
                # print(f"[diag] grad ratio util/ent = {norm_util.item():.3e} / {norm_ent.item():.3e}")

                # 可选：KL 早停（保持你原来的）
                dlogp = (curr_log_p.detach() - old_log_p.detach().squeeze(-1))
                kl_signed = (-dlogp).mean()
                kl_quad = 0.5 * (dlogp**2).mean()
                kl_safe = torch.max(kl_quad, kl_signed.abs())
                # 诊断/日志：如果你 _diag_metrics 依赖 v_s/td_target，在 MC-only 下传 None/占位
                if use_mc_only:
                    v_s_for_diag = torch.zeros_like(r)           # 占位，不参与度量
                    td_target_for_diag = torch.zeros_like(r)     # 占位
                else:
                    v_s_for_diag = v_s_now
                    td_target_for_diag = critic_target
                diag = self._diag_metrics(
                    s=s, a=a, old_log_p=old_log_p.detach(),
                    v_s_now=v_s_for_diag, td_target=td_target_for_diag,
                    adv_padded_norm=adv_padded_norm.detach(),
                    mask=mask, eps_clip=eps_clip,
                    pi_outputs=pi_outputs,
                    curr_log_p=curr_log_p.detach(),
                    entropy_unmasked=entropy_unmasked.detach(),
                    grad_refs={"actor": self.agent, "critic": self.value}
                )
                if kl_safe > 0.03 or diag.get("clipfrac", 1)>0.2:  # 你原来的阈值
                    K_epoch = i_k_epoch + 1  # 提前结束本周期的 K-epoch
                    continue

                # 总损失（无显式 KL-penalty；保留熵正则）
                loss = actor_l - ENTROPY_COEF * entropy + thesas_loss + loss_kl

                # 反传与更新
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.agent.parameters(), 1.0)
                self.actor_optimizer.step()


                cycle_diag_collector.append(diag)

                # 汇总/打印（保持你原有）
                logging.info(
                    f"Cycle {cycle_num}, K_Epoch {i_k_epoch+1}, "
                    f"Actor {actor_l.item():.4f}, Critic {critic_l.item():.4f}, "
                    f"Entropy {diag.get('entropy', float('nan')):.4f}, "
                    f"KL~ {diag.get('approx_kl', float('nan')):.4g}, "
                    f"clipfrac {diag.get('clipfrac', float('nan')):.2f}, "
                    f"EV {diag.get('value_ev', float('nan')):.3f}, "
                    f"A(mean/std) {diag.get('adv_mean', float('nan')):.3g}/{diag.get('adv_std', float('nan')):.3g}, "
                    f"corr(GAE,MC) {diag.get('adv_mc_corr', float('nan')):.3f},kl {loss_kl.detach().item():.6f} thesas_loss {thesas_loss.item():.6f}"
                )

                tot_actor_loss += actor_l.item()
                tot_critic_loss += critic_l.item()
                tot_entropy += float(entropy.item())
            else:
                logging.info(f"Cycle {cycle_num}, K_Epoch {i_k_epoch+1},Critic {critic_l.item():.4f}")

        # ========= 周期汇总（保持你原有）=========
        if len(cycle_diag_collector) > 0:
            keys = cycle_diag_collector[0].keys()
            cycle_diag = {k: float(torch.tensor([d[k] for d in cycle_diag_collector if (not math.isnan(d[k]))]).mean().item()
                                    if any((not math.isnan(d[k])) for d in cycle_diag_collector) else float('nan'))
                        for k in keys}
            logging.info(
                f"[DIAG][Cycle {cycle_num}] "
                f"Entropy {cycle_diag.get('entropy', float('nan')):.4f}, "
                f"KL~ {cycle_diag.get('approx_kl', float('nan')):.4g}, "
                f"clipfrac {cycle_diag.get('clipfrac', float('nan')):.2f}, "
                f"EV {cycle_diag.get('value_ev', float('nan')):.3f}, "
                f"Aμ {cycle_diag.get('adv_mean', float('nan')):.3g}, "
                f"Aσ {cycle_diag.get('adv_std', float('nan')):.3g}, "
                f"corr {cycle_diag.get('adv_mc_corr', float('nan')):.3f}"
            )

        # self.lr_decay(cycle_num, max_training_cycles_arg)
        return tot_actor_loss/K_epoch, tot_critic_loss/K_epoch, tot_entropy/K_epoch

def evaluate_model(eval_env, model: PPO_MLP, obs_rms_eval: RunningMeanStd,
                   n_episodes=EVAL_EPISODES, max_steps=200, render=True, delay=0.03,train_data=None,hamiltonian_dict=None, config=None):
    # ... (evaluate_model remains unchanged from previous MLP version) ...
    # eval_env = gym.make(env_id, render_mode="human" if render else None)
    # eval_env = gym.make(eval_env)
    # obs_rms_path = config.globals.obs_stats_path_behav # 从配置中获取路径
    # obs_rms_stats = np.load(obs_rms_path)
    # obs_rms_eval.mean = obs_rms_stats['mean']
    # obs_rms_eval.var = obs_rms_stats['var']
    # obs_rms_eval.count = obs_rms_stats['count']

    # m = torch.load(config.globals.agent_path)
    # model.load_state_dict(m, strict=False)
    model.eval(); device = next(model.parameters()).device; tot_rewards = 0.0
    steps = 0
    global best_score
    global score
    temp_score = {}
    for data in train_data:
        step = 0
        n_atoms = data['_n_atoms'][0].item()
        positions = data['_positions'][:n_atoms,:].cpu().numpy()
        atom_index = data['_atomic_numbers'][:n_atoms].cpu().numpy().tolist()
        energy = data["energy_U0"][0].item()
        zpve = data["zpve"][0].item()
        sysbols = data["symbols"][0]
        formula = data["formula"][0]
        log.info(f"分子:{data["formula"]},基态能量{energy}")
        # if formula != "CH4O":
        #     continue
        # if data["formula"][0] == "CH4O" or data["formula"][0]=="C2H6":
        #     continue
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

        eval_env.set_parameters(hamiltonian, num_qubits, hidden, electron, orbitals)
        eval_env.set_symbols(formula)

        hidden = eval_env.hidden
        n_atoms = eval_env.hidden['_n_atoms'][0].item()
        positions = eval_env.hidden['_positions'][:n_atoms,:].cpu().numpy()
        # vqe(eval_env.hidden["symbols"][0], positions)
        
        s_raw, states = eval_env.reset()
        states = to_device(states, device=device)
        ep_r = 0.0
        hidden = to_device(hidden, device=device)
        start = time.time()
        while True:
            s_norm = obs_rms_eval.normalize(s_raw)
            s_t = torch.from_numpy(s_norm).float().unsqueeze(0).to(device)
            with torch.no_grad():
                # result = qubit_beam_search_decode(model.agent, s_t, hidden, states, 2, 4, device)
                gate_type, qubit_actions, phi_to_execute, log_prob_to_store, next_hidden, hidden, grad = select_action(model, s_t, hidden, states,eval_env, device=device)
                # max_prob_gate, qubit_prob, theta_prob, hidden, _ = model.pi(s_t, hidden, states)
                # mu, log_std = theta_prob
                # mu_sq = mu[0].squeeze(0); log_std_sq = log_std[0].squeeze(0) # 调整了squeeze
                # gate_type = result.get("type"); qubit_actions = np.array(result.get("wires")); phi_to_execute = [result.get("phi")]
                # gate_type,qubit_actions,action_to_execute,log_prob_to_store = model.get_action(max_prob_gate, qubit_prob, mu_sq, log_std_sq, train_env=eval_env, deterministic=True)

            s_p_raw, r, term, states = eval_env.step([gate_type,qubit_actions,phi_to_execute])
            # if render: eval_env.render(); 
            log.info(f"Step: {step}, Gate: {gate_type}, Qubits: {qubit_actions}, Angle: {phi_to_execute[0]}, Reward: {r}, grad:{grad.squeeze()[1].item():.5f}, energy {eval_env.energy}, basic energy {eval_env.basic_energy}",)
            states = to_device(states, device=device)
            s_p_raw = s_p_raw.ravel()
            ep_r += r; 
            steps += 1
            step += 1
            s_raw = s_p_raw
            if term: 
                log.info(f"Step: {step},final Reward: {states.get("final_reward").item()}, grad:{grad.squeeze()[1].item():.5f}, energy {eval_env.energy}, basic energy {eval_env.basic_energy}",)
                # if data["formula"][0] == "CH4O" or data["formula"][0]=="C2H6":
                if formula == "CH4O" or formula == "C2H6":
                    temp_score[formula] = states.get("final_reward").item()
                break
        logging.info(f"{formula}: {time.time()-start} second elapse")
        tot_rewards += ep_r
    score_sum = temp_score.get("CH4O",0) + temp_score.get("C2H6", 0)
    if best_score < score_sum:
        # torch.save(model.state_dict(), config.globals.best_model_path)   
        # np.savez(
        #         config.globals.best_obs_stats_path,
        #         mean=obs_rms_eval.mean,
        #         var=obs_rms_eval.var,
        #         count=obs_rms_eval.count
        #     )
        score = temp_score
        best_score = score_sum   
    log.info(f"best score is {score}")

    eval_env.close()
    model.train()
    return tot_rewards / steps


def select_action(agent:PPO_MLP, normal_state, hidden_state_data, qubit_state_dict, train_env, mode=None, tau=0.02, device="cuda:0"):
    if mode is None:
        gate_action, qubit_action, phi_action, next_hidden, hidden = agent.pi(normal_state.unsqueeze(0), hidden_state_data, qubit_state_dict,{})
    else:
        gate_action, qubit_action, phi_action, next_hidden, hidden = agent.pi(normal_state.unsqueeze(0), hidden_state_data, qubit_state_dict,{"mode":"sample"})

    gate_type,qubit_actions,phi_to_execute,log_prob_to_store = agent.get_action(gate_action, qubit_action, phi_action, train_env)
    grad = train_env.half_step((gate_type, qubit_actions, phi_to_execute))
    grad = torch.from_numpy(grad).float().unsqueeze(0).unsqueeze(0)
    sign = -torch.sign(grad[:,:,1]).unsqueeze(0).unsqueeze(0)
    if mode is None:
        gate_action, qubit_action, phi_action, next_hidden, hidden = agent.pi(normal_state.unsqueeze(0), hidden_state_data, qubit_state_dict,{"wires":qubit_action.get("qubit_indices").item(),"grad":grad,"sign":sign})
    else:
        gate_action, qubit_action, phi_action, next_hidden, hidden = agent.pi(normal_state.unsqueeze(0), hidden_state_data, qubit_state_dict,{"mode":"sample","wires":qubit_action.get("qubit_indices").item(),"grad":grad, "tau":tau,"sign":sign})
    # 根据环境反馈的信息重新计算角度
    gate_type,qubit_actions,phi_to_execute,log_prob_to_store = agent.get_action(gate_action, qubit_action, phi_action, train_env)
    # 返回的的轨道动作是a,b,a,b的形式，需要转换为实际的量子比特编号
    return gate_type, qubit_actions, phi_to_execute, log_prob_to_store, next_hidden, hidden, grad
def schedule_hyperparameters_old(cycle_num: int, max_cycles: int, model: PPO_MLP):
    """
    根据当前训练周期动态调整 actor_lr 和 ENTROPY_COEF。

    Args:
        cycle_num (int): 当前的训练周期数 (i_training_cycle)。
        max_cycles (int): 总的训练周期数 (max_training_cycles)。
        model (PPO_MLP): PPO 模型实例，用于修改优化器参数。
    """
    # --- 定义调度的阶段和参数 ---
    
    # 阶段1: 稳定阶段 (例如，前 20% 的训练)
    stabilization_phase_end = int(max_cycles * 0.2)
    
    # 阶段2: 学习阶段 (例如，接下来的 60% 的训练)
    learning_phase_end = int(max_cycles * 0.7)
    
    # 阶段3: 微调阶段 (最后 20% 的训练)

    # --- 定义每个阶段的超参数值 ---
    
    # 学习率 (Actor LR)
    lr_start = 1e-6       # 稳定阶段的极低学习率
    lr_peak = 5e-6       # 学习阶段的目标学习率 
    lr_end = 1e-6        # 微调阶段的最终学习率

    # 熵系数 (Entropy Coefficient)
    entropy_start = 0.001  # 稳定阶段的高熵，鼓励探索
    entropy_end = 0.0001   # 学习/微调阶段的低熵，鼓励利用
    
    # --- 根据当前周期计算超参数 ---
    
    progress = cycle_num / max_cycles
    
    if cycle_num <= stabilization_phase_end:
        # 阶段1: 从 lr_start 线性增加到 lr_peak
        phase_progress = cycle_num / stabilization_phase_end
        current_actor_lr = lr_start + (lr_peak - lr_start) * phase_progress
        # 在此阶段保持高熵
        current_entropy_coef = entropy_start

    elif cycle_num <= learning_phase_end:
        # 阶段2: 保持 lr_peak，并开始线性降低熵
        phase_progress = (cycle_num - stabilization_phase_end) / (learning_phase_end - stabilization_phase_end)
        current_actor_lr = lr_peak
        current_entropy_coef = entropy_start + (entropy_end - entropy_start) * phase_progress
    
    else: # 阶段 3
        # 阶段3: 从 lr_peak 线性降低到 lr_end，保持低熵
        phase_progress = (cycle_num - learning_phase_end) / (max_cycles - learning_phase_end)
        current_actor_lr = lr_peak + (lr_end - lr_peak) * phase_progress
        current_entropy_coef = entropy_end
        
    # --- 将计算出的值应用到模型和全局变量 ---
    
    # 1. 更新优化器中的学习率
    model.actor_optimizer.param_groups[0]['lr'] = current_actor_lr  # 更新 Actor 优化器的学习率
    # 如果你的优化器结构固定是第一个，也可以用 index
    # model.optimizer.param_groups[0]['lr'] = current_actor_lr
    
    # 2. 更新全局的 ENTROPY_COEF
    # ENTROPY_COEF 需要是一个全局变量才能被 train_net 访问
    global ENTROPY_COEF 
    ENTROPY_COEF = current_entropy_coef
    
    # (可选) 打印日志，以便跟踪变化
    if cycle_num % 20 == 0 or cycle_num < 10:
        log.info(f"  [Scheduler] Cycle {cycle_num}: Actor LR set to {current_actor_lr:.2e}, ENTROPY_COEF set to {ENTROPY_COEF:.4f}")

def schedule_hyperparameters(
    cycle_num: int,
    max_cycles: int,
    model: "PPO_MLP",
    # 可选：传入与 BC 的 KL，便于β自适应微调；不传也能用固定退火
    kl_to_bc: float | None = None,
    recent_reward_delta: float | None = None
):
    """
    动态调整：
      - Actor 学习率（沿用你原三阶段）
      - Critic 学习率（新增的三阶段）
      - ENTROPY_COEF（沿用）
      - β(t): KL(πθ || π_BC) 的退火权重（新增，含可选自适应伺服）
    """
    import math, logging
    log = logging.getLogger(__name__)

    # ===== 阶段边界 =====
    stabilization_phase_end = int(max_cycles * 0.2)  # 前 20%
    learning_phase_end      = int(max_cycles * 0.75)  # 到 70%
    progress = cycle_num / max(1, max_cycles)

    # ===== Actor LR（原方案）=====
    lr_start = 1e-6
    lr_peak  = 5e-6
    lr_end   = 8e-7

    # ===== Critic LR（仅新增，不动别的超参）=====
    # 前期 < actor → 避免压制；中期拉高跟上；后期降温
    critic_lr_start = 1e-5
    critic_lr_mid   = 3e-5
    critic_lr_end   = 3e-6

    # ===== 熵系数（原方案）=====
    entropy_start = 6e-4
    entropy_end   = 1e-7

    # ===== β(t) 退火参数（新增）=====
    # 退火区间：从训练开始到 30%（可改），类型：'linear' 或 'cosine'
    beta_start = 1e-1     # 初期对齐 BC，束缚稍强（按你的 loss 量级可调小/大）
    beta_end   = 0.0      # 退场
    beta_anneal_end_pct = 0.30
    beta_schedule = "cosine"  # 'linear' | 'cosine'
    # 自适应伺服：把 KL_BC 引导到目标附近（很轻）
    kl_bc_target = 0.02
    kl_servo_gain = 0.25      # 越大反应越强，0.2~0.5 较稳
    kl_servo_clip = 0.5       # 上下限（log/exp 裁剪）

    # ===== 计算三阶段基础（actor/critic/entropy）=====
    if cycle_num <= stabilization_phase_end:
        p = cycle_num / max(1, stabilization_phase_end)
        current_actor_lr  = lr_start + (lr_peak - lr_start) * p
        current_entropy_coef = entropy_start
        # critic：从很小爬到 mid 的 50%
        current_critic_lr = critic_lr_start + (0.5 * critic_lr_mid - critic_lr_start) * p

    elif cycle_num <= learning_phase_end:
        p = (cycle_num - stabilization_phase_end) / max(1, (learning_phase_end - stabilization_phase_end))
        current_actor_lr  = lr_peak
        current_entropy_coef = entropy_start + (entropy_end - entropy_start) * p
        current_critic_lr = critic_lr_mid  # 中期持平（必要时你可以设得略高）

    else:
        p = (cycle_num - learning_phase_end) / max(1, (max_cycles - learning_phase_end))
        current_actor_lr  = lr_peak + (lr_end  - lr_peak)  * p
        current_entropy_coef = entropy_end
        current_critic_lr = critic_lr_mid + (critic_lr_end - critic_lr_mid) * p

    # ===== β(t) 基础退火（新增）=====
    if progress <= beta_anneal_end_pct:
        t = progress / beta_anneal_end_pct
        if beta_schedule == "linear":
            beta_bc = beta_start + (beta_end - beta_start) * t
        else:  # cosine
            # 余弦从 1→0 更平滑
            w = 0.5 * (1 + math.cos(math.pi * t))  # t=0→1 : 1→0
            beta_bc = beta_end + (beta_start - beta_end) * w
    else:
        beta_bc = beta_end  # 退场

    # ===== 基于 KL_BC 的微量伺服（可选，新增）=====
    if kl_to_bc is not None and beta_bc > 0.0:
        # err>0 说明偏离小于目标 → 可以更放开（β略减）
        # err<0 说明偏离超过目标 → 略增 β 拉回
        err = (kl_bc_target - kl_to_bc) / max(kl_bc_target, 1e-8)
        err = max(-kl_servo_clip, min(kl_servo_clip, err))
        servo = math.exp(kl_servo_gain * (-err))  # 偏离大(kl_to_bc>target) → servo>1 → β增
        # 限幅避免抖动
        servo = max(0.7, min(1.4, servo))
        beta_bc *= servo

    # （可选）若最近回合 reward 明显下降，暂时稍微收紧 β（别让策略乱离 BC）
    if recent_reward_delta is not None and recent_reward_delta < 0 and beta_bc > 0:
        beta_bc *= 1.1  # 轻微增大牵引

    # ===== 应用到优化器 / 超参容器 =====
    # Actor LR
    model.actor_optimizer.param_groups[0]['lr'] = float(current_actor_lr)
    # Critic LR
    if hasattr(model, "critic_optimizer"):
        model.critic_optimizer.param_groups[0]['lr'] = float(current_critic_lr)
    # ENTROPY
    global ENTROPY_COEF
    ENTROPY_COEF = float(current_entropy_coef)
    # β 写到 model 里，供 loss 使用
    model.BETA_KL = float(beta_bc)

    # ===== 日志 =====
    if cycle_num % 20 == 0 or cycle_num < 10:
        log.info(
            f"[Scheduler] Cycle {cycle_num}: "
            f"ActLR={current_actor_lr:.2e}, CriLR={current_critic_lr:.2e}, "
            f"Entropy={ENTROPY_COEF:.4g}, Beta_BC={beta_bc:.3g}, KL_BC={kl_to_bc}"
        )


@hydra.main(config_path="configs", config_name="train", version_base="1.1")
def main(config: DictConfig):

    # env_id = 'Pendulum-v1'
    # train_env = gym.make(env_id)
    datamodule: LightningDataModule = hydra.utils.instantiate(config.data)
    datamodule.setup()
    train_data = datamodule.train_dataloader()
    train_data = [data for data in train_data]
    hamiltonian_dict = {}


    train_env = VQEAnsatzEnv()
    eval_env = VQEAnsatzEnv(is_eval=True)

    state_dim = train_env.observation_space.shape[0]
    action_dim = [train_env.action_space[0].n, train_env.action_space[1].nvec, train_env.action_space[2].shape[0]] # [gate_type, qubit0, qubit1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    obs_rms = RunningMeanStd(shape=(state_dim,))
    obs_rms_path = config.globals.obs_stats_path_behav # 从配置中获取路径
    obs_rms_stats = np.load(obs_rms_path)
    obs_rms.mean = obs_rms_stats['mean']
    obs_rms.var = obs_rms_stats['var']
    obs_rms.count = obs_rms_stats['count']
    reward_scaling = RewardScaling(shape=1, gamma=0.99)
    # Define actor and critic learning rates here
    actor_learning_rate = 1e-6  # Example: Higher LR for Actor
    critic_learning_rate = 1e-5 # Example: Lower LR for Critic 3e-5 

    # 加载参数
    model = PPO_MLP(state_dim, action_dim, hidden_dim=256, 
                    actor_lr=actor_learning_rate, 
                    critic_lr=critic_learning_rate).to(device) 
    m = torch.load(config.globals.agent_path, weights_only=False, map_location=torch.device('cpu'))# cloned from best model
    # m = torch.load(config.globals.model_path, weights_only=False)# train base 
    model.load_state_dict(m, strict=False)
    # log_std = torch.ones_like(model.agent.log_std).to(model.agent.log_std.device) * -1.2
    # with torch.no_grad(): # 使用 no_grad() 是一个好习惯，可以防止不必要的梯度计算
    #     model.agent.log_std.copy_(log_std)
    model.to(device)
    expert_model = PPO_MLP(state_dim, action_dim, hidden_dim=256, 
                    actor_lr=actor_learning_rate, 
                    critic_lr=critic_learning_rate).to(device)
    expert_model.load_state_dict(m, strict=False) 
    train_rews, eval_rews, eval_cycles = [], [], []
    actor_ls, critic_ls, entropies = [], [], []
    tot_steps_overall, ep_rew_acc, tot_eps_done = 0, [], 0
    current_episode_reward = 0.0
    tau_sche = TauScheduler(total_steps=max_training_cycles)
    reward_tracker = RewardTracker()
    delta = 0
    for i_training_cycle in range(max_training_cycles):
        # epsilon = max(0.1, 1.0 - (i_training_cycle / max_training_cycles))

        # change_prob = 1 - i_training_cycle / max_training_cycles * 0.5
        if i_training_cycle / max_training_cycles < 0.2:
            change_prob = 1
        elif i_training_cycle / max_training_cycles < 0.6:
            change_prob = 0.8
        else:
            change_prob = 1
        action_prob = 0.75 - i_training_cycle / max_training_cycles * 0.25
        model.eval()
        tau = tau_sche(step=i_training_cycle)
        schedule_hyperparameters(i_training_cycle, max_training_cycles, model, recent_reward_delta=delta)  # 调整超参数
        # --- Data Collection (MLP Actor, no hidden states) ---
        # ... (Data collection loop remains unchanged from previous MLP version) ...
        action_mode_probs = []
        # import sys
        # if i_training_cycle == 0:
            # evaluate_model(eval_env, model, obs_rms, EVAL_EPISODES, render=RENDER_EVALUATION, train_data=train_data, hamiltonian_dict=hamiltonian_dict, config=config)
        # sys.exit()
        decision_mode = ""
        while len(model.data_buffer) < BATCH_SIZE:
            for data in train_data:
                n_atoms = data['_n_atoms'][0].item()
                positions = data['_positions'][:n_atoms,:].cpu().numpy()
                atom_index = data['_atomic_numbers'][:n_atoms].cpu().numpy().tolist()
                energy = data["energy_U0"][0].item()
                zpve = data["zpve"][0].item()
                sysbols = data["symbols"][0]
                formula = data["formula"][0]
                # if data["formula"][0] != "CH4O":
                #     continue
                if data["formula"][0] == "CH4O" or data["formula"][0]=="C2H6" or data["formula"][0]=="H2O":
                    continue
                action_mode = np.random.uniform(0, 1)
                if np.sum(np.array(action_mode_probs) < action_prob)/BATCH_SIZE>action_prob:
                    action_mode = action_prob # 强制指定
                action_mode_probs.append(action_mode)
                # print("基态能量:", energy-zpve)
                logging.info(f"{data["formula"][0]}:{action_mode}",)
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
                eval_env.set_parameters(hamiltonian, num_qubits, hidden, electron, orbitals)
                train_env.set_symbols(formula)
                eval_env.set_symbols(formula)

                s_numpy_raw, states_numpy_raw = train_env.reset(); obs_rms.update(s_numpy_raw)
                current_episode_trajectory_buffer = []
                
                while True:
                    s_numpy_raw = obs_rms.normalize(s_numpy_raw)
                    s_tensor = torch.from_numpy(s_numpy_raw).float().to(device) #状态1
                    data = to_device(data, device=device)
                    states_numpy_raw = to_device(states_numpy_raw, device=device)   #状态2
                    with torch.no_grad():
                        if action_mode <= 1: #action_prob: #随着越往后越不要去探索了 
                            epsilon = np.random.rand()
                            if  epsilon <= 1: #change_prob:  # Epsilon-greedy exploration
                                # normal process
                                decision_mode = "By Search"
                                gate_type, qubit_actions, action_to_execute, log_prob_to_store, next_hidden, hidden, grad = select_action(model, s_tensor, hidden, states_numpy_raw,  train_env, mode="sample",tau=tau, device=device)
                                # states_numpy_raw 将梯度信息更新一下
                                # max_prob_gate, qubit_prob, theta_prob, next_hidden, hidden = model.pi(s_tensor.unsqueeze(0), hidden, states_numpy_raw)# 
                                # mu, log_std = theta_prob
                                # mu_sq = mu[0].squeeze(0); log_std_sq = log_std[0].squeeze(0) # 调整了squeeze
                                # gate_type,qubit_actions,action_to_execute,log_prob_to_store = model.get_action(max_prob_gate, qubit_prob, mu_sq, log_std_sq, train_env=train_env)
                            else:
                                # 不能使用，策略崩溃
                                decision_mode = "By Master"
                                result = master_select_action_random(model, s_tensor, states_numpy_raw, hidden, train_env, electron, num_qubits,hamiltonian)
                                gate_type, qubit_actions, action_to_execute, log_prob_to_store, next_hidden, hidden = result
                        else:
                            decision_mode = "ALL Master"
                            gate_type, qubit_actions, action_to_execute, log_prob_to_store, next_hidden, hidden = master_select_action(model, s_tensor, states_numpy_raw, hidden, train_env, electron, num_qubits,hamiltonian, best_ansatz=best_ansatz)
                        # 这里的action_to_execute是一个张量，包含了角度值
                        # dist = model.get_dist(mu_sq, log_std_sq)
                        # action_tensor_original_sample = dist.sample()
                        # action_tensor_clamped = torch.clamp(action_tensor_original_sample,
                        #                                     train_env.action_space.low[0],
                        #                                     train_env.action_space.high[0])
                        # log_prob_of_action_taken = dist.log_prob(action_tensor_clamped).sum(dim=-1)
                        # action_to_execute = action_tensor_clamped.cpu().numpy()
                        # log_prob_to_store = log_prob_of_action_taken.item()
                    # print(gate_type, qubit_actions, action_to_execute)
                    s_prime_numpy_raw, reward, terminated, prime_states_numpy_raw = train_env.step((gate_type, qubit_actions, action_to_execute))
                    prime_states_numpy_raw = to_device(prime_states_numpy_raw, device=device)
                    log.info(f"{decision_mode} || Step: {tot_steps_overall}, Gate: {gate_type}, Qubits: {qubit_actions}, Angle: {action_to_execute[0].item():.6f}, Grad: {grad.squeeze()[1].item():.5f}, Reward: {reward.item():.6f}, current energy {train_env.energy.item():.6f},Target is {train_env.basic_energy.item():.6f}")
                    # train_env.render()
                    scaled_reward = reward#reward_scaling(reward)[0]
                    done_episode_this_step = terminated 
                    obs_rms.update(s_prime_numpy_raw)
                    qubit_actions = train_env.find_index_by_seq(qubit_actions)
                    qs_snapshot = freeze_qubit_state(states_numpy_raw) #冻结包含图的数据
                    qs_snapshot = to_device(qs_snapshot,device)
                    prime_states_numpy_raw = freeze_qubit_state(prime_states_numpy_raw) #冻结包含图的数据
                    current_episode_trajectory_buffer.append((
                        s_numpy_raw.copy(), [gate_type, qubit_actions, action_to_execute[0][0], grad], scaled_reward, s_prime_numpy_raw.copy(),
                        done_episode_this_step, log_prob_to_store.item(), data, qs_snapshot))
                    s_numpy_raw = s_prime_numpy_raw
                    states_numpy_raw = prime_states_numpy_raw
                    tot_steps_overall += 1; current_episode_reward += reward
                    hidden = next_hidden # 更新下一个状态

                    if done_episode_this_step:
                        tot_steps_overall = 0
                        reward_scaling.reset()
                        if current_episode_trajectory_buffer: 
                            print(train_env.contrib)
                            final_reward = states_numpy_raw.get("final_reward")
                            model.put_data(current_episode_trajectory_buffer, {"final_reward":final_reward,"energy_distri":train_env.energy_list, "contrib":train_env.contrib,"final_thetas":train_env.final_thetas})
                        ep_rew_acc.append(current_episode_reward)
                        if len(ep_rew_acc) > log_interval_eps*2: 
                            ep_rew_acc.pop(0)
                        tot_eps_done += 1
                        if tot_eps_done > 0 and tot_eps_done % log_interval_eps == 0:
                            avg_r = np.mean(ep_rew_acc[-log_interval_eps:]) if len(ep_rew_acc)>=log_interval_eps else np.mean(ep_rew_acc) if ep_rew_acc else 0
                            train_rews.append(avg_r)
                            log.info(f"Cycle:{i_training_cycle}, Eps:{tot_eps_done}, AvgTrainR({log_interval_eps}):{avg_r:.5f}, Steps:{tot_steps_overall}")
                            delta  = reward_tracker.step(avg_r)
                        # 保存能量最低的线路
                        if best_ansatz.get(formula) is None:
                            best_ansatz[formula] = (train_env.energy, train_env.ansatz_gates)
                        else:
                            # 如果当前能量低于已保存的最优线路能量，则更新
                            if train_env.energy <= best_ansatz[formula][0]:
                                best_ansatz[formula] = (train_env.energy, train_env.ansatz_gates)

                        s_numpy_raw,_ = train_env.reset(); obs_rms.update(s_numpy_raw)
                        current_episode_reward = 0.0
                        break
                # print("目前获取的数据组数：",len(model.data_buffer))
                if len(model.data_buffer) >= BATCH_SIZE: break
            
            if len(model.data_buffer) >= BATCH_SIZE:
                model.train()
                avg_actor_l, avg_critic_l, avg_entr = model.train_net(obs_rms, i_training_cycle, max_training_cycles, ref_agent=None)
                actor_ls.append(avg_actor_l)
                critic_ls.append(avg_critic_l)
                entropies.append(avg_entr)
                torch.save(model.state_dict(), config.globals.model_path)   
                np.savez(
                        config.globals.obs_stats_path,
                        mean=obs_rms.mean,
                        var=obs_rms.var,
                        count=obs_rms.count
                    )
                if actor_ls:
                    log.info(f"  Recent Avg Losses: Actor={np.mean(actor_ls[-EVAL_INTERVAL_CYCLES:]):.4f}, Critic={np.mean(critic_ls[-EVAL_INTERVAL_CYCLES:]):.4f}, Entropy={np.mean(entropies[-EVAL_INTERVAL_CYCLES:]):.4f}")
                    print(f"--------------------------------------")
                if (i_training_cycle + 1) % EVAL_INTERVAL_CYCLES == 0 or i_training_cycle == max_training_cycles -1 :
                    log.info("start eval")
                    avg_eval_r = evaluate_model(eval_env, model, obs_rms, EVAL_EPISODES, render=RENDER_EVALUATION, train_data=train_data, hamiltonian_dict=hamiltonian_dict, config=config)
                    eval_rews.append(avg_eval_r); eval_cycles.append(i_training_cycle+1)
                    log.info(f"--- Eval Cycle {i_training_cycle+1}: AvgEvalR={avg_eval_r:.5f} ---")

                break

        train_env.close()
    # ... (Plotting code remains unchanged) ...
    plt.figure(figsize=(18, 6))
    plt.subplot(1,3,1); plt.plot([i*log_interval_eps for i in range(len(train_rews))], train_rews, label=f'AvgTrainR ({log_interval_eps}eps)'); plt.xlabel('Total Eps'); plt.ylabel('Avg Reward'); plt.title('Train Reward'); plt.legend(); plt.grid(True)
    plt.subplot(1,3,2); plt.plot(list(range(len(actor_ls))), actor_ls, label='ActorL'); plt.plot(list(range(len(critic_ls))), critic_ls, label='CriticL'); plt.xlabel('Train Cycle'); plt.ylabel('Avg Loss'); plt.title('Losses'); plt.legend(); plt.grid(True)
    plt.subplot(1,3,3); plt.plot(eval_cycles, eval_rews, label='AvgEvalR', marker='o'); plt.xlabel('Train Cycle'); plt.ylabel('Avg Reward'); plt.title('Eval Reward'); plt.legend(); plt.grid(True)
    plt.tight_layout(); plt.savefig(f'ppo_mlp_separated_lrs_plot.png'); plt.close()
    import json
    train_rews = [value.item() for value in train_rews]
    eval_rews = [value.item() for value in eval_rews]
    data = {
        "train_rews": train_rews,
        "eval_rews": eval_rews,
        "actor_ls": actor_ls,
    }
    with open(os.path.join(config.globals.root_path,"loss.json"), 'w') as f:
        json.dump(data, f, indent=4)


if __name__ == '__main__':
    main()