"""
The network: a shared convolutional trunk that feeds two heads, a value head
(how good is this position) and a policy head (which move to play).

Two PyTorch things worth remembering, because both cause silent wrong
answers rather than loud crashes:
  - PyTorch convs are channels-first, (N, C, H, W). Our board tensors come
    out of chess_env as (8, 8, 13), so they get permuted to (13, 8, 8)
    wherever a batch is built (actor, tree_search, server). Not here.
  - BatchNorm behaves differently in train vs eval mode and PyTorch does not
    switch automatically. Call model.train() before a gradient step and
    model.eval() before inference, or your batch-of-one inference will use
    the wrong statistics.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from chess_env import NUM_MOVE_INDICES


class ConvBlock(nn.Module):
    # A standard residual block: two convs with a skip connection so deeper
    # stacks still train nicely.
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        skip = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + skip)


class TDChessNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        channels = config["conv_filters"]
        num_blocks = config["num_conv_blocks"]

        self.stem = nn.Sequential(
            nn.Conv2d(13, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.blocks = nn.ModuleList(ConvBlock(channels) for _ in range(num_blocks))
        self.flat_dim = channels * 8 * 8

        # Value head: squash to a single number in [-1, 1] via tanh, which
        # matches our reward range exactly.
        self.value_fc1 = nn.Linear(self.flat_dim, 64)
        self.value_fc2 = nn.Linear(64, 1)

        # Policy head: one logit per possible move slot. Masking and softmax
        # happen in forward so illegal moves come out at ~0 probability.
        self.policy_fc = nn.Linear(self.flat_dim, NUM_MOVE_INDICES)

    def forward(self, board, mask):
        x = self.stem(board)
        for block in self.blocks:
            x = block(x)
        flat = x.reshape(x.size(0), -1)

        value_hidden = F.relu(self.value_fc1(flat))
        value = torch.tanh(self.value_fc2(value_hidden))

        logits = self.policy_fc(flat)
        # Push illegal moves to a huge negative logit before softmax. Doing it
        # here (rather than zeroing probabilities afterwards) keeps the
        # distribution clean and normalised over just the legal moves.
        masked_logits = logits.masked_fill(mask == 0, -1e9)
        policy = F.softmax(masked_logits, dim=-1)

        return value, policy


def build_model(config):
    return TDChessNet(config)
