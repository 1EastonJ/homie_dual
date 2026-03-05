# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

import torch
import torch.nn as nn
import torch.optim as optim

from .him_actor_critic import HIMActorCritic
from .him_rollout_storage import HIMRolloutStorage

class HIMPPO:
    actor_critic: HIMActorCritic
    def __init__(self,
                 actor_critic,
                 use_flip = True,
                 num_learning_epochs=1,
                 num_mini_batches=1,
                 clip_param=0.2,
                 gamma=0.998,
                 lam=0.95,
                 value_loss_coef=1.0,
                 entropy_coef=0.0,
                 learning_rate=1e-3,
                 max_grad_norm=1.0,
                 use_clipped_value_loss=True,
                 schedule="fixed",
                 desired_kl=0.01,
                 device='cpu',
                 symmetry_scale=1e-3,
                 joint_mirror_indices=None,
                 joint_mirror_signs=None,
                 action_mirror_indices=None,
                 action_mirror_signs=None,
                 ):

        self.device = device
        self.use_flip = use_flip

        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate

        # PPO components
        self.actor_critic = actor_critic
        self.actor_critic.to(self.device)
        self.storage = None # initialized later
        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=learning_rate)
        self.transition = HIMRolloutStorage.Transition()
        self.transition_sym = HIMRolloutStorage.Transition()
        self.symmetry_scale = symmetry_scale
        self.joint_mirror_indices = None
        self.joint_mirror_signs = None
        self.action_mirror_indices = None
        self.action_mirror_signs = None
        if joint_mirror_indices is not None:
            self.joint_mirror_indices = torch.tensor(joint_mirror_indices, dtype=torch.long, device=self.device)
        if joint_mirror_signs is not None:
            self.joint_mirror_signs = torch.tensor(joint_mirror_signs, dtype=torch.float, device=self.device)
        if action_mirror_indices is not None:
            self.action_mirror_indices = torch.tensor(action_mirror_indices, dtype=torch.long, device=self.device)
        if action_mirror_signs is not None:
            self.action_mirror_signs = torch.tensor(action_mirror_signs, dtype=torch.float, device=self.device)
        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape):
        self.storage = HIMRolloutStorage(num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape, self.device)

    def test_mode(self):
        self.actor_critic.test()
    
    def train_mode(self):
        self.actor_critic.train()

    def act(self, obs, critic_obs):
        # Compute the actions and values
        self.transition.actions = self.actor_critic.act(obs).detach()
        self.transition.values = self.actor_critic.evaluate(critic_obs).detach()
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        # need to record obs and critic_obs before env.step()
        self.transition.observations = obs
        self.transition.critic_observations = critic_obs
        
        obs_sym = self.flip_g1_actor_obs(obs)
        critic_obs_sym = self.flip_g1_critic_obs(critic_obs)
        self.transition_sym.actions = self.actor_critic.act(obs_sym).detach()
        self.transition_sym.values = self.actor_critic.evaluate(critic_obs_sym).detach()
        self.transition_sym.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition_sym.actions).detach()
        self.transition_sym.action_mean = self.actor_critic.action_mean.detach()
        self.transition_sym.action_sigma = self.actor_critic.action_std.detach()
        # need to record obs and critic_obs before env.step()
        self.transition_sym.observations = obs_sym
        self.transition_sym.critic_observations = critic_obs_sym
        return self.transition.actions
    
    def process_env_step(self, rewards, dones, infos, next_critic_obs):
        self.transition.next_critic_observations = next_critic_obs.clone()
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        
        next_critic_obs_sym = self.flip_g1_critic_obs(next_critic_obs)
        self.transition_sym.next_critic_observations = next_critic_obs_sym.clone()
        self.transition_sym.rewards = rewards.clone()
        self.transition_sym.dones = dones
        # Bootstrapping on time outs
        if 'time_outs' in infos:
            self.transition.rewards += self.gamma * torch.squeeze(self.transition.values * infos['time_outs'].unsqueeze(1).to(self.device), 1)
            self.transition_sym.rewards += self.gamma * torch.squeeze(self.transition_sym.values * infos['time_outs'].unsqueeze(1).to(self.device), 1)
        # Record the transition
        self.storage.add_transitions(self.transition)
        self.storage.add_transitions(self.transition_sym)
        self.transition.clear()
        self.transition_sym.clear()
        self.actor_critic.reset(dones)
    
    def compute_returns(self, last_critic_obs):
        last_values= self.actor_critic.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def update(self):
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_estimation_loss = 0
        mean_swap_loss = 0
        mean_actor_sym_loss = 0
        mean_critic_sym_loss = 0
        
        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for obs_batch, critic_obs_batch, actions_batch, next_critic_obs_batch, target_values_batch, advantages_batch, returns_batch, old_actions_log_prob_batch, \
            old_mu_batch, old_sigma_batch in generator:
                self.actor_critic.act(obs_batch)
                actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
                value_batch = self.actor_critic.evaluate(critic_obs_batch)
                mu_batch = self.actor_critic.action_mean
                sigma_batch = self.actor_critic.action_std
                entropy_batch = self.actor_critic.entropy

                # KL
                if self.desired_kl != None and self.schedule == 'adaptive':
                    with torch.inference_mode():
                        kl = torch.sum(
                            torch.log(sigma_batch / old_sigma_batch + 1.e-5) + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch)) / (2.0 * torch.square(sigma_batch)) - 0.5, axis=-1)
                        kl_mean = torch.mean(kl)

                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                        
                        for param_group in self.optimizer.param_groups:
                            param_group['lr'] = self.learning_rate

                #Estimator Update
                if self.use_flip:
                    flipped_obs_batch = self.flip_g1_actor_obs(obs_batch)
                    flipped_next_critic_obs_batch = self.flip_g1_critic_obs(next_critic_obs_batch)
                    estimator_update_obs_batch =  torch.cat((obs_batch, flipped_obs_batch), dim=0)
                    estimator_update_next_critic_obs_batch = torch.cat((next_critic_obs_batch, flipped_next_critic_obs_batch), dim=0)
                else:
                    estimator_update_obs_batch = obs_batch
                    estimator_update_next_critic_obs_batch = next_critic_obs_batch
                estimation_loss, swap_loss = self.actor_critic.update_estimator(estimator_update_obs_batch, estimator_update_next_critic_obs_batch, lr=self.learning_rate)
                
                # Surrogate loss
                ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
                surrogate = -torch.squeeze(advantages_batch) * ratio
                surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
                surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

                # Value function loss
                if self.use_clipped_value_loss:
                    value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(-self.clip_param, self.clip_param)
                    value_losses = (value_batch - returns_batch).pow(2)
                    value_losses_clipped = (value_clipped - returns_batch).pow(2)
                    value_loss = torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = (returns_batch - value_batch).pow(2).mean()
                    
                if self.use_flip:
                    flipped_critic_obs_batch = self.flip_g1_critic_obs(critic_obs_batch)
                    actor_sym_loss = self.symmetry_scale * torch.mean(torch.sum(torch.square(self.actor_critic.act_inference(flipped_obs_batch) - self.flip_g1_actions(self.actor_critic.act_inference(obs_batch))), dim=-1))
                    critic_sym_loss = self.symmetry_scale * torch.mean(torch.square(self.actor_critic.evaluate(flipped_critic_obs_batch) - self.actor_critic.evaluate(critic_obs_batch).detach()))
                    loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean() + actor_sym_loss + critic_sym_loss
                else:
                    loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()

                # Gradient step
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                self.optimizer.step()

                mean_value_loss += value_loss.item()
                mean_surrogate_loss += surrogate_loss.item()
                mean_estimation_loss += estimation_loss
                mean_swap_loss += swap_loss
                if self.use_flip:
                    mean_actor_sym_loss += actor_sym_loss.item()
                    mean_critic_sym_loss += critic_sym_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_estimation_loss /= num_updates
        mean_swap_loss /= num_updates
        if self.use_flip:
            mean_actor_sym_loss /= num_updates
            mean_critic_sym_loss /= num_updates
        self.storage.clear()

        if self.use_flip:
            return mean_value_loss, mean_surrogate_loss, mean_estimation_loss, mean_swap_loss, mean_actor_sym_loss, mean_critic_sym_loss
        else:
            return mean_value_loss, mean_surrogate_loss, estimation_loss, swap_loss, 0, 0
    
    def _obs_joint_count(self):
        return max(0, (self.actor_critic.num_one_step_obs - 10 - self.actor_critic.num_actions) // 2)

    def _critic_joint_count(self):
        return max(0, (self.actor_critic.num_one_step_critic_obs - 13 - self.actor_critic.num_actions) // 2)

    def _get_joint_mirror(self, num_joints):
        if self.joint_mirror_indices is None or self.joint_mirror_indices.numel() != num_joints:
            indices = torch.arange(num_joints, device=self.device, dtype=torch.long)
            signs = torch.ones(num_joints, device=self.device)
        else:
            indices = self.joint_mirror_indices
            signs = self.joint_mirror_signs if self.joint_mirror_signs is not None else torch.ones(num_joints, device=self.device)
        return indices, signs.view(1, 1, num_joints)

    def _get_action_mirror(self, num_actions):
        if self.action_mirror_indices is None or self.action_mirror_indices.numel() != num_actions:
            indices = torch.arange(num_actions, device=self.device, dtype=torch.long)
            signs = torch.ones(num_actions, device=self.device)
        else:
            indices = self.action_mirror_indices
            signs = (
                self.action_mirror_signs
                if self.action_mirror_signs is not None
                else torch.ones(num_actions, device=self.device)
            )
        return indices, signs.view(1, 1, num_actions)

    def _flip_homie_one_step(self, obs_step, num_joints, include_base_lin=False):
        flipped = torch.zeros_like(obs_step)
        # cmd + imu + gravity
        flipped[:, :, 0] = obs_step[:, :, 0]
        flipped[:, :, 1] = -obs_step[:, :, 1]
        flipped[:, :, 2] = -obs_step[:, :, 2]
        flipped[:, :, 3] = obs_step[:, :, 3]
        flipped[:, :, 4] = -obs_step[:, :, 4]
        flipped[:, :, 5] = obs_step[:, :, 5]
        flipped[:, :, 6] = -obs_step[:, :, 6]
        flipped[:, :, 7] = obs_step[:, :, 7]
        flipped[:, :, 8] = -obs_step[:, :, 8]
        flipped[:, :, 9] = obs_step[:, :, 9]

        joint_indices, joint_signs = self._get_joint_mirror(num_joints)
        pos_start = 10
        vel_start = pos_start + num_joints
        act_start = vel_start + num_joints
        act_dim = self.actor_critic.num_actions

        pos = obs_step[:, :, pos_start:vel_start]
        vel = obs_step[:, :, vel_start:act_start]
        flipped[:, :, pos_start:vel_start] = pos[:, :, joint_indices] * joint_signs
        flipped[:, :, vel_start:act_start] = vel[:, :, joint_indices] * joint_signs

        act_indices, act_signs = self._get_action_mirror(act_dim)
        actions = obs_step[:, :, act_start : act_start + act_dim]
        flipped[:, :, act_start : act_start + act_dim] = actions[:, :, act_indices] * act_signs

        tail_start = act_start + act_dim
        if include_base_lin:
            flipped[:, :, tail_start] = obs_step[:, :, tail_start]
            flipped[:, :, tail_start + 1] = -obs_step[:, :, tail_start + 1]
            flipped[:, :, tail_start + 2] = obs_step[:, :, tail_start + 2]
            tail_start += 3
        if tail_start < obs_step.shape[-1]:
            flipped[:, :, tail_start:] = obs_step[:, :, tail_start:]
        return flipped

    def flip_g1_actor_obs(self, obs):
        obs_view = torch.clone(
            obs[:, : self.actor_critic.num_one_step_obs * self.actor_critic.actor_history_length]
        ).view(-1, self.actor_critic.actor_history_length, self.actor_critic.num_one_step_obs)
        num_joints = self._obs_joint_count()
        flipped = self._flip_homie_one_step(obs_view, num_joints, include_base_lin=False)
        return flipped.view(-1, self.actor_critic.num_one_step_obs * self.actor_critic.actor_history_length).detach()

    def flip_g1_critic_obs(self, critic_obs):
        obs_view = torch.clone(
            critic_obs[:, : self.actor_critic.num_one_step_critic_obs * self.actor_critic.critic_history_length]
        ).view(-1, self.actor_critic.critic_history_length, self.actor_critic.num_one_step_critic_obs)
        num_joints = self._critic_joint_count()
        flipped = self._flip_homie_one_step(obs_view, num_joints, include_base_lin=True)
        return flipped.view(-1, self.actor_critic.num_one_step_critic_obs * self.actor_critic.critic_history_length).detach()

    def flip_g1_actions(self, actions):
        indices, signs = self._get_action_mirror(actions.shape[-1])
        return (actions[:, indices] * signs.view(1, -1)).detach()
