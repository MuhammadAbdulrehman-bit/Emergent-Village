"""PPO training for the observer/worker pair.

Both villages share one observer policy and one worker policy. Each village
is a separate sample stream with the shared village reward. The observer is
only trained on steps where a message is actually accepted (every
MESSAGE_INTERVAL steps); its reward for a message is the village reward
summed until the next message. The worker is trained every step.
"""
import numpy as np
import torch
import torch.nn as nn

import config
from villages.env.environment import VillagesEnv
from villages.training.networks import ObserverPolicy, WorkerPolicy

GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP = 0.2
ENTROPY_COEF = 0.01
VALUE_COEF = 0.5
MAX_GRAD_NORM = 0.5


def potential_shaping(distance, next_distance, gamma=GAMMA):
    """F = gamma*Phi(s') - Phi(s), Phi = -distance to own resource."""
    return gamma * (-next_distance) - (-distance)


def _batch_obs(obs_list, device):
    return {key: torch.as_tensor(np.stack([o[key] for o in obs_list]),
                                 device=device)
            for key in obs_list[0]}


class _Buffer:
    def __init__(self):
        self.obs, self.actions, self.logprobs = [], [], []
        self.observer_obs = []
        self.rewards, self.dones, self.values, self.streams = [], [], [], []

    def add(self, obs, action, logprob, reward, done, value, stream=0,
            observer_obs=None):
        self.obs.append(obs)
        self.actions.append(action)
        self.logprobs.append(logprob)
        self.rewards.append(reward)
        self.dones.append(done)
        self.values.append(value)
        self.streams.append(stream)
        self.observer_obs.append(observer_obs)

    def __len__(self):
        return len(self.rewards)


class Trainer:
    def __init__(self, device="cpu", n_envs=16, rollout_steps=128,
                 lr=3e-4, seed=config.SEED, training_layout=True,
                 entropy_coef=ENTROPY_COEF, stage=None,
                 spawn_min=None, spawn_max=None, entropy_coef_obs=None,
                 msg_len=None, vocab_size=None, oracle_observer=False,
                 shaping_coef=0.0, channel="rl", gumbel_tau=1.0,
                 message_pathway=False, no_message=False,
                 oracle_codebook_seed=None):
        self.entropy_coef = entropy_coef
        self.entropy_coef_obs = (entropy_coef if entropy_coef_obs is None
                                 else entropy_coef_obs)
        self.msg_len = config.MSG_LEN if msg_len is None else msg_len
        self.vocab_size = (config.VOCAB_SIZE if vocab_size is None
                           else vocab_size)
        self.oracle_observer = oracle_observer
        self.shaping_coef = shaping_coef
        self.channel = channel
        self.gumbel_tau = gumbel_tau
        # Gumbel channel needs the differentiable message pathway.
        self.message_pathway = message_pathway or channel == "gumbel"
        self.no_message = no_message
        self.oracle_codebook_seed = oracle_codebook_seed
        if oracle_codebook_seed is not None:
            self.oracle_observer = True
        self.total_steps_target = None
        self.listener_kl = 0.0
        self.spawn_min = spawn_min
        self.spawn_max = spawn_max
        # Curriculum stages: start = spawn near resource, harvest reward
        # only; harvest = fixed layout; full = randomised layout.
        if stage == "start":
            env_kwargs = {"training": False,
                          "spawn_radius": config.START_SPAWN_RADIUS,
                          "harvest_only": True}
        elif stage == "harvest":
            env_kwargs = {"training": False}
        elif stage == "full":
            env_kwargs = {"training": True}
        else:
            env_kwargs = {"training": training_layout}
        if spawn_min is not None or spawn_max is not None:
            if spawn_min is None or spawn_max is None:
                raise ValueError("spawn_min and spawn_max go together")
            env_kwargs["spawn_min"] = spawn_min
            env_kwargs["spawn_max"] = spawn_max
        env_kwargs["msg_len"] = self.msg_len
        env_kwargs["vocab_size"] = self.vocab_size
        if oracle_codebook_seed is not None:
            # Designed protocol: fresh direction token every step.
            env_kwargs["message_interval"] = 1
        self.device = torch.device(device)
        self.n_envs = n_envs
        self.rollout_steps = rollout_steps
        self.seed = seed
        torch.manual_seed(seed)
        self.observer = ObserverPolicy(self.msg_len, self.vocab_size).to(self.device)
        self.worker = WorkerPolicy(
            self.msg_len, self.vocab_size,
            message_pathway=self.message_pathway,
            no_message=self.no_message).to(self.device)
        self.observer_opt = torch.optim.Adam(self.observer.parameters(), lr=lr)
        self.worker_opt = torch.optim.Adam(self.worker.parameters(), lr=lr)
        self.envs = [VillagesEnv(**env_kwargs) for _ in range(n_envs)]
        self._episode_seed = seed
        self.obs = [env.reset(seed=self._next_seed()) for env in self.envs]
        self.global_step = 0
        self.episode_stats = []   # finished episodes: reward/stock/walls/...
        self._ep_reward = [[0.0] * config.N_VILLAGES for _ in range(n_envs)]
        self._ep_shaping = [[0.0] * config.N_VILLAGES for _ in range(n_envs)]

    def _next_seed(self):
        self._episode_seed += 1
        return self._episode_seed

    @torch.no_grad()
    def _act(self, policy, obs_list):
        logits, values = policy(_batch_obs(obs_list, self.device))
        if logits.dim() == 3:   # observer: one categorical per token
            dist = torch.distributions.Categorical(logits=logits)
            actions = dist.sample()
            logprobs = dist.log_prob(actions).sum(1)
        else:                   # worker: one categorical
            dist = torch.distributions.Categorical(logits=logits)
            actions = dist.sample()
            logprobs = dist.log_prob(actions)
        return actions.cpu().numpy(), logprobs.cpu().numpy(), values.cpu().numpy()

    @property
    def shaping_coef_current(self):
        """Linear anneal to 0 by the end of the run."""
        if not self.shaping_coef:
            return 0.0
        if not self.total_steps_target:
            return self.shaping_coef
        frac = min(1.0, self.global_step / self.total_steps_target)
        return self.shaping_coef * (1.0 - frac)

    @staticmethod
    def _distance(env, village):
        for agent in env.agents:
            if agent.role == "worker" and agent.village == village:
                rx, ry = env.resources.position_of(village)
                return max(abs(agent.x - rx), abs(agent.y - ry))
        return 0

    @torch.no_grad()
    def _listener_kl(self, flat):
        """Mean KL(worker dist | true msg || worker dist | shuffled msg)."""
        obs_list = [dict(self.obs[i][f"v{v}_worker"]) for i, v in flat]
        if len(obs_list) < 2:
            return 0.0
        logits, _ = self.worker(_batch_obs(obs_list, self.device))
        shuffled = [dict(o) for o in obs_list]
        msgs = [o["message"] for o in obs_list]
        for j, o in enumerate(shuffled):
            o["message"] = msgs[(j + 1) % len(msgs)]
        slogits, _ = self.worker(_batch_obs(shuffled, self.device))
        p = torch.softmax(logits, dim=-1)
        q = torch.softmax(slogits, dim=-1)
        kl = (p * (torch.log(p + 1e-9) - torch.log(q + 1e-9))).sum(-1)
        return float(kl.mean())

    def collect(self):
        """Run rollout_steps in every env; return (observer_buf, worker_buf)."""
        obs_buf, work_buf = _Buffer(), _Buffer()
        # Pending observer transitions awaiting their interval reward.
        pending = [[None] * config.N_VILLAGES for _ in range(self.n_envs)]
        pending_reward = [[0.0] * config.N_VILLAGES
                          for _ in range(self.n_envs)]
        self.listener_kl = self._listener_kl(
            [(i, v) for i in range(self.n_envs)
             for v in range(config.N_VILLAGES)])
        for _ in range(self.rollout_steps):
            flat = [(i, v) for i in range(self.n_envs)
                    for v in range(config.N_VILLAGES)]
            o_actions, o_logp, o_values = self._act(
                self.observer, [self.obs[i][f"v{v}_observer"] for i, v in flat])
            w_actions, w_logp, w_values = self._act(
                self.worker, [self.obs[i][f"v{v}_worker"] for i, v in flat])
            if self.oracle_observer:
                from villages.training.oracle import (codebook_message,
                                                      oracle_message)
                for k, (i, v) in enumerate(flat):
                    if self.oracle_codebook_seed is not None:
                        o_actions[k] = codebook_message(
                            self.envs[i], v, self.oracle_codebook_seed,
                            self.msg_len, self.vocab_size)
                    else:
                        o_actions[k] = oracle_message(self.envs[i], v,
                                                      self.msg_len)
            for k, (i, v) in enumerate(flat):
                if self.oracle_observer:
                    continue
                if self.envs[i].channels[v].can_send(self.envs[i].step_count):
                    if pending[i][v] is not None:
                        o, a, lp, val = pending[i][v]
                        obs_buf.add(o, a, lp, pending_reward[i][v], False, val, stream=i * config.N_VILLAGES + v)
                    pending[i][v] = (self.obs[i][f"v{v}_observer"],
                                     o_actions[k], o_logp[k], o_values[k])
                    pending_reward[i][v] = 0.0
            for i, env in enumerate(self.envs):
                dist_before = [self._distance(env, v)
                               for v in range(config.N_VILLAGES)]
                actions = {}
                for v in range(config.N_VILLAGES):
                    k = i * config.N_VILLAGES + v
                    actions[f"v{v}_observer"] = o_actions[k]
                    actions[f"v{v}_worker"] = int(w_actions[k])
                next_obs, rewards, done, info = env.step(actions)
                for v in range(config.N_VILLAGES):
                    k = i * config.N_VILLAGES + v
                    true_reward = rewards[f"v{v}_worker"]
                    shaping = self.shaping_coef_current * potential_shaping(
                        dist_before[v], self._distance(env, v))
                    reward = true_reward + shaping
                    work_buf.add(self.obs[i][f"v{v}_worker"], w_actions[k],
                                 w_logp[k], reward, done, w_values[k],
                                 stream=k,
                                 observer_obs=self.obs[i][f"v{v}_observer"])
                    pending_reward[i][v] += reward
                    self._ep_reward[i][v] += true_reward
                    self._ep_shaping[i][v] += shaping
                self.global_step += 1
                if done:
                    for v in range(config.N_VILLAGES):
                        if pending[i][v] is not None:
                            o, a, lp, val = pending[i][v]
                            obs_buf.add(o, a, lp, pending_reward[i][v],
                                        True, val,
                                        stream=i * config.N_VILLAGES + v)
                            pending[i][v] = None
                            pending_reward[i][v] = 0.0
                        self.episode_stats.append({
                            "reward": self._ep_reward[i][v],
                            "stock": info["village_stock"][v],
                            "walls": info["wall_count"][v],
                            "enclosed": info["enclosed_count"][v],
                            "shaping": self._ep_shaping[i][v],
                        })
                        self._ep_reward[i][v] = 0.0
                        self._ep_shaping[i][v] = 0.0
                    next_obs = env.reset(seed=self._next_seed())
                self.obs[i] = next_obs
        # Flush pending observer transitions at the rollout boundary.
        for i in range(self.n_envs):
            for v in range(config.N_VILLAGES):
                if pending[i][v] is not None:
                    o, a, lp, val = pending[i][v]
                    obs_buf.add(o, a, lp, pending_reward[i][v], False, val, stream=i * config.N_VILLAGES + v)
        return obs_buf, work_buf

    def _advantages(self, buf):
        rewards = np.asarray(buf.rewards, dtype=np.float32)
        dones = np.asarray(buf.dones, dtype=np.float32)
        values = np.asarray(buf.values, dtype=np.float32)
        advantages = np.zeros_like(rewards)
        streams = np.asarray(buf.streams)
        for stream in np.unique(streams):
            idx = np.nonzero(streams == stream)[0]
            gae = 0.0
            for pos in reversed(range(len(idx))):
                t = idx[pos]
                next_value = values[idx[pos + 1]] if pos + 1 < len(idx) else 0.0
                delta = (rewards[t] + GAMMA * next_value * (1 - dones[t])
                         - values[t])
                gae = delta + GAMMA * GAE_LAMBDA * (1 - dones[t]) * gae
                advantages[t] = gae
        return advantages, advantages + values

    def _update_policy(self, policy, optimizer, buf, epochs=4,
                       minibatch=1024, entropy_coef=None):
        if len(buf) == 0:
            return {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0,
                    "entropy": 0.0}
        advantages, returns = self._advantages(buf)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        actions = torch.as_tensor(np.stack(buf.actions), device=self.device)
        old_logp = torch.as_tensor(np.asarray(buf.logprobs, dtype=np.float32),
                                   device=self.device)
        adv = torch.as_tensor(advantages, device=self.device)
        ret = torch.as_tensor(returns, device=self.device)
        totals = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0,
                  "entropy": 0.0}
        batches = 0
        for _ in range(epochs):
            order = np.random.permutation(len(buf))
            for start in range(0, len(buf), minibatch):
                idx = order[start:start + minibatch]
                obs = _batch_obs([buf.obs[j] for j in idx], self.device)
                logits, values = policy(obs)
                dist = torch.distributions.Categorical(logits=logits)
                if logits.dim() == 3:
                    logp = dist.log_prob(actions[idx]).sum(1)
                    entropy = dist.entropy().sum(1).mean()
                else:
                    logp = dist.log_prob(actions[idx])
                    entropy = dist.entropy().mean()
                ratio = torch.exp(logp - old_logp[idx])
                clipped = torch.clamp(ratio, 1 - CLIP, 1 + CLIP)
                policy_loss = -torch.min(ratio * adv[idx],
                                         clipped * adv[idx]).mean()
                value_loss = ((values - ret[idx]) ** 2).mean()
                loss = (policy_loss + VALUE_COEF * value_loss
                        - (self.entropy_coef if entropy_coef is None else entropy_coef)
                        * entropy)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD_NORM)
                optimizer.step()
                totals["loss"] += float(loss)
                totals["policy_loss"] += float(policy_loss)
                totals["value_loss"] += float(value_loss)
                totals["entropy"] += float(entropy)
                batches += 1
        return {k: v / max(batches, 1) for k, v in totals.items()}

    def _update_gumbel(self, work_buf, epochs=4, minibatch=1024):
        """Joint update: worker PPO loss backpropagates through the
        Gumbel-softmax straight-through message into the observer."""
        advantages, returns = self._advantages(work_buf)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        actions = torch.as_tensor(np.stack(work_buf.actions),
                                  device=self.device)
        old_logp = torch.as_tensor(
            np.asarray(work_buf.logprobs, dtype=np.float32),
            device=self.device)
        adv = torch.as_tensor(advantages, device=self.device)
        ret = torch.as_tensor(returns, device=self.device)
        totals = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0,
                  "entropy": 0.0, "observer_entropy": 0.0}
        batches = 0
        for _ in range(epochs):
            order = np.random.permutation(len(work_buf))
            for start in range(0, len(work_buf), minibatch):
                idx = order[start:start + minibatch]
                o_obs = _batch_obs([work_buf.observer_obs[j] for j in idx],
                                   self.device)
                o_logits, _ = self.observer(o_obs)
                soft = torch.nn.functional.gumbel_softmax(
                    o_logits, tau=self.gumbel_tau, hard=True, dim=-1)
                w_obs = _batch_obs([work_buf.obs[j] for j in idx],
                                   self.device)
                w_obs["message_soft"] = soft
                logits, values = self.worker(w_obs)
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(actions[idx])
                entropy = dist.entropy().mean()
                o_entropy = torch.distributions.Categorical(
                    logits=o_logits).entropy().sum(1).mean()
                ratio = torch.exp(logp - old_logp[idx])
                clipped = torch.clamp(ratio, 1 - CLIP, 1 + CLIP)
                policy_loss = -torch.min(ratio * adv[idx],
                                         clipped * adv[idx]).mean()
                value_loss = ((values - ret[idx]) ** 2).mean()
                loss = (policy_loss + VALUE_COEF * value_loss
                        - self.entropy_coef * entropy
                        - self.entropy_coef_obs * o_entropy)
                self.observer_opt.zero_grad()
                self.worker_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.observer.parameters(),
                                         MAX_GRAD_NORM)
                nn.utils.clip_grad_norm_(self.worker.parameters(),
                                         MAX_GRAD_NORM)
                self.observer_opt.step()
                self.worker_opt.step()
                totals["loss"] += float(loss.detach())
                totals["policy_loss"] += float(policy_loss.detach())
                totals["value_loss"] += float(value_loss.detach())
                totals["entropy"] += float(entropy.detach())
                totals["observer_entropy"] += float(o_entropy.detach())
                batches += 1
        out = {k: v / max(batches, 1) for k, v in totals.items()}
        observer = {"loss": out["loss"], "policy_loss": out["policy_loss"],
                    "value_loss": out["value_loss"],
                    "entropy": out["observer_entropy"]}
        worker = {"loss": out["loss"], "policy_loss": out["policy_loss"],
                  "value_loss": out["value_loss"], "entropy": out["entropy"]}
        return observer, worker

    def train_iteration(self):
        obs_buf, work_buf = self.collect()
        if self.channel == "gumbel" and not self.oracle_observer:
            observer_losses, worker_losses = self._update_gumbel(work_buf)
        else:
            observer_losses = self._update_policy(
                self.observer, self.observer_opt, obs_buf,
                entropy_coef=self.entropy_coef_obs)
            worker_losses = self._update_policy(
                self.worker, self.worker_opt, work_buf,
                entropy_coef=self.entropy_coef)
        return {"observer": observer_losses, "worker": worker_losses,
                "global_step": self.global_step,
                "listener_kl": self.listener_kl,
                "shaping_coef": self.shaping_coef_current}
