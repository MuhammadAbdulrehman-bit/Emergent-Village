"""Observer and worker policies. Parameters are shared across villages;
own/other channels in the observations tell a policy which village it is.

Observer: CNN over the full map -> MSG_LEN token heads + value.
Worker: CNN over the 5x5 patch + message embedding -> 10 action logits
+ value. The message enters only as learned embeddings; nothing in the
environment or here assigns tokens any meaning.
"""
import torch
import torch.nn as nn

import config
from villages.env.agents import N_WORKER_ACTIONS

HIDDEN = 256
EMBED = 16


class ObserverPolicy(nn.Module):
    def __init__(self, msg_len=None, vocab_size=None):
        super().__init__()
        self.msg_len = config.MSG_LEN if msg_len is None else msg_len
        self.vocab_size = (config.VOCAB_SIZE if vocab_size is None
                           else vocab_size)
        self.cnn = nn.Sequential(
            nn.Conv2d(5, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        flat = 32 * (config.GRID_H // 8) * (config.GRID_W // 8)
        self.msg_embed = nn.Embedding(self.vocab_size, EMBED)
        self.body = nn.Sequential(
            nn.Linear(flat + EMBED * self.msg_len + 1, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
        )
        self.token_head = nn.Linear(HIDDEN, self.msg_len * self.vocab_size)
        self.value_head = nn.Linear(HIDDEN, 1)

    def forward(self, obs):
        x = self.cnn(obs["map"])
        msg = self.msg_embed(obs["last_message"]).flatten(1)
        x = self.body(torch.cat([x, msg, obs["step"]], dim=1))
        logits = self.token_head(x).view(-1, self.msg_len, self.vocab_size)
        return logits, self.value_head(x).squeeze(-1)


class WorkerPolicy(nn.Module):
    """Legacy (default) or dedicated message pathway (--message-pathway).

    Pathway: CNN over patch, then a dedicated message embedding layer
    concatenated after the CNN, plus position, stock and
    steps-since-last-message. Supports soft messages (Gumbel-softmax
    straight-through) via obs["message_soft"] and --no-message zeroing
    via self.no_message.
    """
    def __init__(self, msg_len=None, vocab_size=None, message_pathway=False,
                 no_message=False):
        super().__init__()
        self.msg_len = config.MSG_LEN if msg_len is None else msg_len
        self.vocab_size = (config.VOCAB_SIZE if vocab_size is None
                           else vocab_size)
        self.message_pathway = message_pathway
        self.no_message = no_message
        patch = 2 * config.WORKER_VIEW_RADIUS + 1
        self.cnn = nn.Sequential(
            nn.Conv2d(6, 16, 3), nn.ReLU(),
            nn.Flatten(),
        )
        flat = 16 * (patch - 2) * (patch - 2)
        if message_pathway:
            self.message_embedding = nn.Embedding(self.vocab_size, EMBED)
            extra_dim = 4   # position(2) + stock + steps-since-message
        else:
            self.msg_embed = nn.Embedding(self.vocab_size, EMBED)
            extra_dim = 3   # position(2) + stock
        self.body = nn.Sequential(
            nn.Linear(flat + EMBED * self.msg_len + extra_dim, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
        )
        self.action_head = nn.Linear(HIDDEN, N_WORKER_ACTIONS)
        self.value_head = nn.Linear(HIDDEN, 1)

    @property
    def _embedding(self):
        return (self.message_embedding if self.message_pathway
                else self.msg_embed)

    def message_vectors(self, obs):
        """(B, msg_len*EMBED) message embedding; soft or hard, or zero."""
        if self.no_message:
            batch = obs["patch"].shape[0]
            return torch.zeros(batch, EMBED * self.msg_len,
                               device=obs["patch"].device)
        if "message_soft" in obs and obs["message_soft"] is not None:
            soft = obs["message_soft"]          # (B, msg_len, vocab)
            vec = torch.einsum("blv,ve->ble", soft,
                               self._embedding.weight)
            return vec.flatten(1)
        return self._embedding(obs["message"]).flatten(1)

    def forward(self, obs):
        x = self.cnn(obs["patch"])
        msg = self.message_vectors(obs)
        extra = [obs["position"], obs["village_stock"]]
        if self.message_pathway:
            extra.append(obs.get(
                "steps_since_message",
                torch.zeros(obs["patch"].shape[0], 1,
                            device=obs["patch"].device)))
        x = self.body(torch.cat([x, msg, *extra], dim=1))
        return self.action_head(x), self.value_head(x).squeeze(-1)
