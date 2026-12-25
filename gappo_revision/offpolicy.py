"""Explicit adaptations of the four historical feed-forward off-policy baselines.

Qlearning is neural Q-learning (DQN), not tabular Q-learning. R-DQN contains
dueling, double-Q targets and proportional prioritized replay, not full Rainbow.
SAC/TD3 retain continuous action preferences followed by legal masked argmax.
Unlike the old one-hot/continuous mismatch, their replay, targets and policy
gradients all use the actual continuous preference action. These are adapted
baselines, not claims of exact historical or original-paper reproduction.
All bootstrap targets obey the same physical action mask as execution.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal

from .learning import capture_rng, restore_rng


METHODS = {"qlearning": "Qlearning", "q-learning": "Qlearning", "dqn": "Qlearning",
           "r-dqn": "R-DQN", "rdqn": "R-DQN", "sac": "SAC", "td3": "TD3"}


def canonical_method(method):
    try:
        return METHODS[str(method).lower()]
    except KeyError as exc:
        raise ValueError(f"Unknown off-policy method {method}") from exc


class Replay:
    """Lazily allocated replay; proportional PER uses a binary sum tree."""
    def __init__(self, capacity, prioritized=False, alpha=.7983):
        self.capacity, self.prioritized, self.alpha = int(capacity), bool(prioritized), float(alpha)
        if self.capacity < 1:
            raise ValueError("Replay capacity must be positive")
        self.items, self.position, self.max_priority = [], 0, 1.0
        self.leaf_count = 1 << (self.capacity - 1).bit_length()
        self.tree = np.zeros(2*self.leaf_count, dtype=np.float64) if prioritized else None

    def __len__(self):
        return len(self.items)

    def priority(self, index, raw_priority):
        raw_priority = float(raw_priority)
        if not np.isfinite(raw_priority) or raw_priority < 0:
            raise ValueError("Nonfinite/negative replay priority")
        self.max_priority = max(self.max_priority, raw_priority)
        node = int(index) + self.leaf_count
        self.tree[node] = (raw_priority + 1e-5)**self.alpha
        while node > 1:
            node //= 2
            self.tree[node] = self.tree[node*2] + self.tree[node*2+1]

    def add(self, transition):
        index = self.position
        if len(self.items) < self.capacity:
            self.items.append(transition)
        else:
            self.items[index] = transition
        if self.prioritized:
            self.priority(index, self.max_priority)
        self.position = (index+1) % self.capacity

    def sample(self, count, beta=.4):
        if not self.items:
            raise ValueError("Cannot sample empty replay")
        if not self.prioritized:
            indices = np.random.randint(0, len(self.items), size=count)
            weights = np.ones(count, dtype=np.float32)
        else:
            total = self.tree[1]
            masses = (np.arange(count) + np.random.random(count)) * total / count
            indices=[]
            for mass in masses:
                node=1
                while node < self.leaf_count:
                    left=node*2
                    if mass < self.tree[left]:
                        node=left
                    else:
                        mass-=self.tree[left]
                        node=left+1
                indices.append(node-self.leaf_count)
            indices=np.asarray(indices, dtype=np.int64)
            prob=self.tree[indices+self.leaf_count]/total
            weights=(len(self.items)*prob)**(-float(beta))
            weights=(weights/weights.max()).astype(np.float32)
        columns=tuple(np.stack(values) for values in zip(*(self.items[i] for i in indices)))
        return columns, indices, weights

    def state_dict(self, *, copy_state=True):
        state = dict(capacity=self.capacity, prioritized=self.prioritized,
            alpha=self.alpha, items=self.items, position=self.position,
            max_priority=self.max_priority, tree=self.tree)
        return copy.deepcopy(state) if copy_state else state

    def load_state_dict(self, state):
        if state["capacity"] != self.capacity or state["prioritized"] != self.prioritized:
            raise ValueError("Replay contract changed")
        for key in ("items", "position", "max_priority", "tree"):
            setattr(self,key,copy.deepcopy(state[key]))


class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim, dueling=False):
        super().__init__()
        self.dueling=dueling
        self.features=nn.Sequential(nn.Linear(state_dim,hidden_dim),nn.ReLU(),
                                    nn.Linear(hidden_dim,hidden_dim),nn.ReLU())
        if dueling:
            self.value=nn.Sequential(nn.Linear(hidden_dim,hidden_dim),nn.ReLU(),nn.Linear(hidden_dim,1))
            self.advantage=nn.Sequential(nn.Linear(hidden_dim,hidden_dim),nn.ReLU(),nn.Linear(hidden_dim,action_dim))
        else:
            self.head=nn.Linear(hidden_dim,action_dim)

    def forward(self,x):
        z=self.features(x)
        if not self.dueling:
            return self.head(z)
        advantage=self.advantage(z)
        return self.value(z)+advantage-advantage.mean(-1,keepdim=True)


class PreferenceActor(nn.Module):
    def __init__(self,state_dim,action_dim,hidden_dim,gaussian=False):
        super().__init__()
        self.gaussian=gaussian
        first=hidden_dim if gaussian else 4*hidden_dim
        self.features=nn.Sequential(nn.Linear(state_dim,first),nn.ReLU(),
                                    nn.Linear(first,hidden_dim),nn.ReLU())
        self.mean=nn.Linear(hidden_dim,action_dim)
        if gaussian:
            self.log_std=nn.Linear(hidden_dim,action_dim)

    def forward(self,x):
        z=self.features(x)
        mean=self.mean(z)
        if self.gaussian:
            return mean,self.log_std(z).clamp(-20,2)
        return torch.tanh(mean)

    def sample(self,x,mask,deterministic=False):
        mean,log_std=self(x)
        normal=Normal(mean,log_std.exp())
        raw=mean if deterministic else normal.rsample()
        action=torch.tanh(raw)
        # Inactive coordinates have no physical effect and no entropy target.
        logp=((normal.log_prob(raw)-torch.log(1-action.square()+1e-6))*mask).sum(-1,keepdim=True)
        return action*mask,logp


class TwinCritic(nn.Module):
    def __init__(self,state_dim,action_dim,hidden_dim,wide=False):
        super().__init__()
        first=hidden_dim*4 if wide else hidden_dim
        def net():
            return nn.Sequential(nn.Linear(state_dim+action_dim,first),nn.ReLU(),
                                 nn.Linear(first,hidden_dim),nn.ReLU(),nn.Linear(hidden_dim,1))
        self.q1,self.q2=net(),net()

    def forward(self,x,a):
        z=torch.cat((x,a),dim=-1)
        return self.q1(z),self.q2(z)


def _soft_update(target,source,tau):
    with torch.no_grad():
        for t,s in zip(target.parameters(),source.parameters()):
            t.mul_(1-tau).add_(s,alpha=tau)


LEGACY_OFFPOLICY_CONTRACT = "offpolicy-preference-consistent-v1"
TD3_RANK_CONTRACT = "td3-legal-preference-rank-v2"


def scale_td3_preferences(preferences, mask):
    """Use one positive divisor per legal action vector and zero illegal entries."""
    if isinstance(preferences, torch.Tensor):
        legal = preferences.masked_fill(~mask, 0.)
        return legal / legal.abs().amax(dim=-1, keepdim=True).clamp_min(1.)
    legal = np.where(mask, preferences, 0.)
    return legal / np.maximum(1., np.max(np.abs(legal), axis=-1, keepdims=True))


class OffPolicyAgent:
    contract = LEGACY_OFFPOLICY_CONTRACT
    def __init__(self,method,n_nodes,n_features,n_actions,config=None,model_config=None,device="cpu"):
        self.method=canonical_method(method)
        if self.method == "TD3":
            self.contract = TD3_RANK_CONTRACT
        self.device=torch.device(device)
        if self.device.type=="cuda" and not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA is unavailable")
        self.n_nodes,self.n_features,self.n_actions=int(n_nodes),int(n_features),int(n_actions)
        defaults=dict(learning_rate=1e-4,gamma=.99,tau=.005,batch_size=256,
            replay_capacity=500000,learning_starts=10000,epsilon_start=1.,epsilon_end=.05,
            epsilon_decay=.99995,epsilon_decay_steps=91269,per_alpha=.7983,
            per_beta_start=.5352,per_beta_steps=100000,target_update_freq=1000,
            policy_noise=.2,noise_clip=.5,policy_freq=2,exploration_noise=.1,
            alpha=.2,target_entropy_multiplier=1.5,reward_scale=1.,gradient_clip=None)
        if self.method=="Qlearning":
            defaults.update(learning_rate=.00044931806983653866,gamma=.9287855346689098,
                            tau=.004672822980556631)
        elif self.method=="R-DQN":
            defaults.update(epsilon_end=.2)
        elif self.method=="SAC":
            defaults.update(learning_rate=1.0165811113070628e-5,gamma=.9357699703844357,
                tau=.0011297953287389747,alpha=.15260128512062207,batch_size=128,replay_capacity=1000000)
        elif self.method=="TD3":
            defaults.update(learning_starts=25000,replay_capacity=1000000)
        unknown=set(config or {})-set(defaults)
        if unknown:
            raise ValueError(f"Unsupported off-policy settings: {sorted(unknown)}")
        defaults.update(config or {})
        self.config=defaults
        model_config=dict(model_config or {})
        default_hidden=512 if self.method in {"Qlearning","SAC"} else 256
        self.hidden_dim=int(model_config.pop("hidden_dim",default_hidden))
        if model_config:
            raise ValueError(f"Unsupported off-policy model settings: {sorted(model_config)}")
        self.steps=self.updates=self.gradient_steps=self.network_calls=0
        self.epsilon=float(defaults["epsilon_start"])
        self.pending=None
        self.replay=Replay(defaults["replay_capacity"],self.method=="R-DQN",defaults["per_alpha"])
        state_dim=self.n_nodes*self.n_features
        self.networks={}
        self.optimizers={}
        lr=defaults["learning_rate"]
        if self.method in {"Qlearning","R-DQN"}:
            self.q=QNetwork(state_dim,self.n_actions,self.hidden_dim,self.method=="R-DQN").to(self.device)
            self.q_target=copy.deepcopy(self.q)
            self.q_opt=torch.optim.Adam(self.q.parameters(),lr=lr)
            self.networks.update(q=self.q,q_target=self.q_target)
            self.optimizers["q"]=self.q_opt
        else:
            self.actor=PreferenceActor(state_dim,self.n_actions,self.hidden_dim,self.method=="SAC").to(self.device)
            self.critic=TwinCritic(state_dim,self.n_actions,self.hidden_dim,self.method=="TD3").to(self.device)
            self.critic_target=copy.deepcopy(self.critic)
            self.actor_opt=torch.optim.Adam(self.actor.parameters(),lr=lr)
            self.critic_opt=torch.optim.Adam(self.critic.parameters(),lr=lr)
            self.networks.update(actor=self.actor,critic=self.critic,critic_target=self.critic_target)
            self.optimizers.update(actor=self.actor_opt,critic=self.critic_opt)
            if self.method=="TD3":
                self.actor_target=copy.deepcopy(self.actor)
                self.networks["actor_target"]=self.actor_target
            else:
                self.log_alpha=torch.tensor(math.log(defaults["alpha"]),device=self.device,requires_grad=True)
                self.alpha_opt=torch.optim.Adam([self.log_alpha],lr=lr)
                self.optimizers["alpha"]=self.alpha_opt

    def _tensor(self,value,dtype=torch.float32):
        return torch.as_tensor(value,dtype=dtype,device=self.device)

    @torch.no_grad()
    def act(self,obs,training=True,deterministic=None):
        if deterministic is None:
            deterministic=not training
        x=np.asarray(obs["x"],dtype=np.float32).reshape(-1)
        mask=np.asarray(obs["mask"],dtype=bool)
        if x.size!=self.n_nodes*self.n_features or mask.shape!=(self.n_actions,) or not mask.any():
            raise ValueError("Invalid observation/no legal action")
        valid=np.flatnonzero(mask)
        warmup=training and self.steps < int(self.config["learning_starts"])
        pref=None
        if self.method in {"Qlearning","R-DQN"}:
            if self.method=="R-DQN":
                self.epsilon=self.config["epsilon_end"]+(self.config["epsilon_start"]-self.config["epsilon_end"])*math.exp(-self.steps/self.config["epsilon_decay_steps"])
            explore=not deterministic and (warmup or np.random.random()<self.epsilon)
            if explore:
                action=int(np.random.choice(valid))
            else:
                scores=self.q(self._tensor(x)[None]).cpu().numpy()[0]
                self.network_calls+=1
                action=int(valid[np.argmax(scores[valid])])
        else:
            if warmup:
                pref=np.random.uniform(-1,1,self.n_actions).astype(np.float32)
            else:
                xt=self._tensor(x)[None]
                mt=self._tensor(mask)[None]
                if self.method=="SAC":
                    pref=self.actor.sample(xt,mt,deterministic=deterministic)[0].cpu().numpy()[0]
                else:
                    pref=self.actor(xt).cpu().numpy()[0]
                    if not deterministic:
                        pref=pref+np.random.normal(0,self.config["exploration_noise"],self.n_actions)
                self.network_calls+=1
            if self.method == "TD3":
                pref = scale_td3_preferences(pref, mask)
            else:
                pref=np.clip(pref,-1,1).astype(np.float32)
                pref[~mask]=0
            action=int(valid[np.argmax(pref[valid])])
        if training:
            self.pending=(x.copy(),mask.copy(),action,None if pref is None else pref.copy())
        return action

    def observe(self,obs,action,reward,next_obs,done):
        x=np.asarray(obs["x"],dtype=np.float32).reshape(-1)
        mask=np.asarray(obs["mask"],dtype=bool)
        nx=np.asarray(next_obs["x"],dtype=np.float32).reshape(-1)
        nm=np.asarray(next_obs["mask"],dtype=bool)
        if not np.isfinite(reward) or not mask[int(action)]:
            raise ValueError("Invalid recorded action/reward")
        if not done and not nm.any():
            raise ValueError("Nonterminal transition has no legal next action")
        if self.method in {"SAC","TD3"}:
            if self.pending is None or self.pending[2]!=action or not np.array_equal(self.pending[0],x) or not np.array_equal(self.pending[1],mask):
                raise ValueError("Continuous-preference replay requires the actual preceding act() decision")
            stored_action=self.pending[3].copy()
        else:
            stored_action=np.asarray(action,dtype=np.int64)
        self.replay.add((x.copy(),mask.copy(),stored_action,float(reward),nx.copy(),nm.copy(),bool(done)))
        self.steps+=1
        self.pending=None

    def _optimize(self,optimizer,loss,parameters):
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite off-policy loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.config["gradient_clip"] is not None:
            nn.utils.clip_grad_norm_(parameters,self.config["gradient_clip"])
        optimizer.step()
        self.gradient_steps+=1

    def update(self):
        c=self.config
        batch=int(c["batch_size"])
        if self.steps < int(c["learning_starts"]) or len(self.replay)<batch:
            return {"updated":False,"updates":self.updates}
        beta=min(1.,c["per_beta_start"]+self.steps*(1-c["per_beta_start"])/c["per_beta_steps"])
        data,indices,weights=self.replay.sample(batch,beta)
        x,mask,action,reward,nx,nmask,done=data
        xt,nxt=self._tensor(x),self._tensor(nx)
        mt,nmt=self._tensor(mask),self._tensor(nmask)
        rt=self._tensor(reward)[:,None]*c["reward_scale"]
        dt=self._tensor(done)[:,None]
        valid=nmt.bool()
        self.updates+=1
        metrics={"updated":True,"updates":self.updates}
        if self.method in {"Qlearning","R-DQN"}:
            with torch.no_grad():
                next_scores=self.q_target(nxt)
                self.network_calls+=1
                if self.method=="R-DQN":
                    selector=self.q(nxt).masked_fill(~valid,-1e9).argmax(-1,keepdim=True)
                    self.network_calls+=1
                    next_q=next_scores.gather(1,selector)
                else:
                    next_q=next_scores.masked_fill(~valid,-1e9).max(-1,keepdim=True).values
                next_q=next_q.masked_fill(dt.bool(),0)
                target=rt+c["gamma"]*(1-dt)*next_q
            prediction=self.q(xt).gather(1,self._tensor(action,torch.long)[:,None])
            self.network_calls+=1
            error=prediction-target
            loss=(error.square()*self._tensor(weights)[:,None]).mean()
            self._optimize(self.q_opt,loss,self.q.parameters())
            if self.method=="R-DQN":
                for i,e in zip(indices,error.detach().abs().cpu().numpy().ravel()):
                    self.replay.priority(i,e)
                if self.steps % int(c["target_update_freq"])==0:
                    _soft_update(self.q_target,self.q,c["tau"])
            else:
                self.epsilon=max(c["epsilon_end"],self.epsilon*c["epsilon_decay"])
                _soft_update(self.q_target,self.q,c["tau"])
            metrics.update(critic_loss=float(loss.detach()),epsilon=float(self.epsilon))
        else:
            at=self._tensor(action)
            with torch.no_grad():
                if self.method=="SAC":
                    na,nlog=self.actor.sample(nxt,nmt)
                    tq1,tq2=self.critic_target(nxt,na)
                    next_value=torch.minimum(tq1,tq2)-self.log_alpha.exp()*nlog
                else:
                    noise=(torch.randn_like(at)*c["policy_noise"]).clamp(-c["noise_clip"],c["noise_clip"])
                    active = ~dt.bool()
                    na = scale_td3_preferences(self.actor_target(nxt) + noise, valid & active)
                    tq1,tq2=self.critic_target(nxt,na)
                    next_value=torch.minimum(tq1,tq2).masked_fill(~active, 0.)
                self.network_calls+=2
                target=rt+c["gamma"]*(1-dt)*next_value
            q1,q2=self.critic(xt,at)
            self.network_calls+=1
            critic_loss=F.mse_loss(q1,target)+F.mse_loss(q2,target)
            self._optimize(self.critic_opt,critic_loss,self.critic.parameters())
            metrics["critic_loss"]=float(critic_loss.detach())
            actor_update=self.method=="SAC" or self.updates % int(c["policy_freq"])==0
            if actor_update:
                for p in self.critic.parameters():
                    p.requires_grad_(False)
                if self.method=="SAC":
                    a,logp=self.actor.sample(xt,mt)
                    aq1,aq2=self.critic(xt,a)
                    actor_loss=(self.log_alpha.exp().detach()*logp-torch.minimum(aq1,aq2)).mean()
                else:
                    a=scale_td3_preferences(self.actor(xt), mt.bool())
                    actor_loss=-self.critic(xt,a)[0].mean()
                self.network_calls+=2
                self._optimize(self.actor_opt,actor_loss,self.actor.parameters())
                for p in self.critic.parameters():
                    p.requires_grad_(True)
                metrics["actor_loss"]=float(actor_loss.detach())
                if self.method=="SAC":
                    target_entropy=-c["target_entropy_multiplier"]*mt.sum(-1,keepdim=True)
                    alpha_loss=-(self.log_alpha*(logp+target_entropy).detach()).mean()
                    self._optimize(self.alpha_opt,alpha_loss,[self.log_alpha])
                    metrics["alpha"]=float(self.log_alpha.exp().detach())
                else:
                    _soft_update(self.actor_target,self.actor,c["tau"])
                _soft_update(self.critic_target,self.critic,c["tau"])
        metrics["gradient_steps"]=self.gradient_steps
        return metrics

    def state_dict(self, *, copy_state=True):
        state = {"contract":self.contract,"method":self.method,"config":self.config,
            "shape":(self.n_nodes,self.n_features,self.n_actions),"hidden_dim":self.hidden_dim,
            "networks":{k:v.state_dict() for k,v in self.networks.items()},
            "optimizers":{k:v.state_dict() for k,v in self.optimizers.items()},
            "log_alpha":self.log_alpha.detach().cpu() if self.method=="SAC" else None,
            "steps":self.steps,"updates":self.updates,"gradient_steps":self.gradient_steps,
            "network_calls":self.network_calls,"epsilon":self.epsilon,"pending":self.pending,
            "replay":self.replay.state_dict(copy_state=False),"rng":capture_rng()}
        # A single outer copy preserves the independent in-memory checkpoint
        # contract without first duplicating the replay inside Replay.state_dict.
        return copy.deepcopy(state) if copy_state else state

    def serialization_state(self):
        """Borrow live arrays/tensors for synchronous serialization only.

        The caller must finish torch.save before any model/replay mutation.
        This is not an independent in-memory snapshot or an async-save API.
        """
        return self.state_dict(copy_state=False)

    def load_state_dict(self,state,restore_random_state=True):
        if (state["contract"]!=self.contract or state["method"]!=self.method
                or tuple(state["shape"])!=(self.n_nodes,self.n_features,self.n_actions)
                or state["config"]!=self.config or state["hidden_dim"]!=self.hidden_dim):
            raise ValueError("Off-policy checkpoint contract/config changed")
        for k,v in self.networks.items():
            v.load_state_dict(state["networks"][k])
        for k,v in self.optimizers.items():
            v.load_state_dict(state["optimizers"][k])
        if self.method=="SAC":
            with torch.no_grad():
                self.log_alpha.copy_(state["log_alpha"].to(self.device))
        for k in ("steps","updates","gradient_steps","network_calls","epsilon","pending"):
            setattr(self,k,copy.deepcopy(state[k]))
        self.replay.load_state_dict(state["replay"])
        if restore_random_state:
            restore_rng(state["rng"])
