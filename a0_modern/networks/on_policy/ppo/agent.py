import os
import numpy as np

import torch
import torch.nn as nn
from encoder_init import EncodeState
from networks.on_policy.ppo.ppo import ActorCritic
from parameters import  *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Buffer:
    def __init__(self):
         # Batch data
        self.observation = []  
        self.actions = []         
        self.log_probs = []     
        self.rewards = []         
        self.dones = []
        self.risk_severity = []

    def clear(self):
        del self.observation[:]    
        del self.actions[:]        
        del self.log_probs[:]      
        del self.rewards[:]
        del self.dones[:]
        del self.risk_severity[:]

class PPOAgent(object):
    def __init__(
        self,
        town,
        action_std_init=0.4,
        enable_adaptive_kl=False,
        beta_kl=0.5,
        lambda_curv=2.0,
    ):
        
        #self.env = env
        self.obs_dim = 100
        self.action_dim = 2
        self.clip = POLICY_CLIP
        self.gamma = GAMMA
        self.n_updates_per_iteration = 7
        self.lr = PPO_LEARNING_RATE
        self.action_std = action_std_init
        self.encode = EncodeState(LATENT_DIM)
        self.memory = Buffer()
        self.town = town

        self.enable_adaptive_kl = enable_adaptive_kl
        self.beta_kl = beta_kl
        self.lambda_curv = lambda_curv
        self.ref_policy = None

        self.checkpoint_file_no = 0
        
        self.policy = ActorCritic(self.obs_dim, self.action_dim, self.action_std).to(device)
        self.optimizer = torch.optim.Adam([
                        {'params': self.policy.actor.parameters(), 'lr': self.lr},
                        {'params': self.policy.critic.parameters(), 'lr': self.lr}])

        self.old_policy = ActorCritic(self.obs_dim, self.action_dim, self.action_std).to(device)
        self.old_policy.load_state_dict(self.policy.state_dict())
        self.MseLoss = nn.MSELoss()

    def set_reference_policy(self, ref_actor_critic_or_state_dict):
        """Set frozen reference policy for adaptive KL constraint."""
        if self.ref_policy is None:
            self.ref_policy = ActorCritic(self.obs_dim, self.action_dim, self.action_std).to(device)
        if isinstance(ref_actor_critic_or_state_dict, dict):
            if "policy_state_dict" in ref_actor_critic_or_state_dict:
                st = ref_actor_critic_or_state_dict["policy_state_dict"]
            else:
                st = ref_actor_critic_or_state_dict
            self.ref_policy.load_state_dict(st, strict=False)
        elif isinstance(ref_actor_critic_or_state_dict, ActorCritic):
            self.ref_policy.load_state_dict(ref_actor_critic_or_state_dict.state_dict())
        self.ref_policy.eval()
        for p in self.ref_policy.parameters():
            p.requires_grad = False


    def get_action(self, obs, train=True, deterministic=False, risk_severity=0.0):
        with torch.no_grad():
            if isinstance(obs, np.ndarray):
                obs = torch.tensor(obs, dtype=torch.float, device=device)
            else:
                obs = obs.to(device)
            if deterministic:
                action = self.old_policy.actor(obs)
                logprob = torch.zeros(1, device=device)
            else:
                action, logprob = self.old_policy.get_action_and_log_prob(obs)
        if train:
            risk = float(risk_severity)
            if not np.isfinite(risk):
                raise ValueError("risk severity must be finite")
            self.memory.observation.append(obs)
            self.memory.actions.append(action)
            self.memory.log_probs.append(logprob)
            self.memory.risk_severity.append(float(np.clip(risk, 0.0, 1.0)))

        return action.detach().cpu().numpy().flatten()

    def adaptive_beta(self, risk_severity):
        """Strengthen the BC prior as measured scene risk increases."""
        risk = torch.clamp(risk_severity, 0.0, 1.0)
        return self.beta_kl * (1.0 + self.lambda_curv * risk)
    
    def set_action_std(self, new_action_std):
        self.action_std = new_action_std
        self.policy.set_action_std(new_action_std)
        self.old_policy.set_action_std(new_action_std)

    
    def decay_action_std(self, action_std_decay_rate, min_action_std):
        self.action_std = self.action_std - action_std_decay_rate
        if (self.action_std <= min_action_std):
            self.action_std = min_action_std
        self.set_action_std(self.action_std)
        return self.action_std


    def learn(self):

        # Monte Carlo estimate of returns
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(self.memory.rewards), reversed(self.memory.dones)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)
            
        # Normalizing the rewards
        rewards = torch.tensor(rewards, dtype=torch.float32).to(device)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)

        # convert list to tensor
        old_states = torch.squeeze(torch.stack(self.memory.observation, dim=0)).detach().to(device)
        old_actions = torch.squeeze(torch.stack(self.memory.actions, dim=0)).detach().to(device)
        old_logprobs = torch.squeeze(torch.stack(self.memory.log_probs, dim=0)).detach().to(device)

        
        # Optimize policy for K epochs
        for _ in range(self.n_updates_per_iteration):

            # Evaluating old actions and values
            logprobs, values, dist_entropy = self.policy.evaluate(old_states, old_actions)

            # match values tensor dimensions with rewards tensor
            values = torch.squeeze(values)
            
            # Finding the ratio (pi_theta / pi_theta__old)
            ratios = torch.exp(logprobs - old_logprobs.detach())

            # Finding Surrogate Loss
            advantages = rewards - values.detach()   
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1-self.clip, 1+self.clip) * advantages

            # base loss of clipped objective PPO
            loss = -torch.min(surr1, surr2) + 0.5*self.MseLoss(values, rewards) - 0.01*dist_entropy

            # Branch A: Curvature-Adaptive KL divergence policy constraint
            if self.enable_adaptive_kl and self.ref_policy is not None:
                mu_curr = self.policy.actor(old_states)
                var_curr = self.policy.cov_var.expand_as(mu_curr)
                with torch.no_grad():
                    mu_ref = self.ref_policy.actor(old_states)
                    var_ref = self.ref_policy.cov_var.expand_as(mu_ref)

                term1 = var_curr / (var_ref + 1e-8)
                term2 = (mu_curr - mu_ref).pow(2) / (var_ref + 1e-8)
                term3 = torch.log(var_curr / (var_ref + 1e-8) + 1e-8)
                kl_div = 0.5 * torch.sum(term1 + term2 - 1.0 - term3, dim=-1)

                if len(self.memory.risk_severity) != len(self.memory.observation):
                    raise RuntimeError("risk buffer length differs from PPO rollout")
                scene_risk = torch.tensor(
                    self.memory.risk_severity, dtype=torch.float32, device=device
                )
                beta_adaptive = self.adaptive_beta(scene_risk)
                kl_loss = beta_adaptive * kl_div
                if _ == 0:
                    print(
                        f"ADAPTIVE_KL_UPDATE mean_risk={scene_risk.mean().item():.4f} "
                        f"mean_beta={beta_adaptive.mean().item():.4f} [min={beta_adaptive.min().item():.4f}, "
                        f"max={beta_adaptive.max().item():.4f}] mean_kl={kl_div.mean().item():.4f} "
                        f"kl_loss={kl_loss.mean().item():.4f}",
                        flush=True,
                    )
                loss = loss + kl_loss
            
            # take gradient step
            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()

        self.old_policy.load_state_dict(self.policy.state_dict())
        self.memory.clear()

    
    def save(self):
        self.checkpoint_file_no = len(next(os.walk(PPO_CHECKPOINT_DIR+self.town))[2])
        checkpoint_file = PPO_CHECKPOINT_DIR+self.town+"/ppo_policy_" + str(self.checkpoint_file_no)+"_.pth"
        torch.save(self.old_policy.state_dict(), checkpoint_file)

    def chkpt_save(self):
        self.checkpoint_file_no = len(next(os.walk(PPO_CHECKPOINT_DIR+self.town))[2])
        if self.checkpoint_file_no !=0:
            self.checkpoint_file_no -=1
        checkpoint_file = PPO_CHECKPOINT_DIR+self.town+"/ppo_policy_" + str(self.checkpoint_file_no)+"_.pth"
        torch.save(self.old_policy.state_dict(), checkpoint_file)
   
    def load(self):
        self.checkpoint_file_no = len(next(os.walk(PPO_CHECKPOINT_DIR+self.town))[2]) - 1
        checkpoint_file = PPO_CHECKPOINT_DIR+self.town+"/ppo_policy_" + str(self.checkpoint_file_no)+"_.pth"
        self.old_policy.load_state_dict(torch.load(checkpoint_file))
        self.policy.load_state_dict(torch.load(checkpoint_file))
            
