"""
Serialization helpers shared by the actor and the learner.

A finished game now travels as four parallel lists: the board tensors, the
legal-move masks, the tree's improved policy per move (pi), and the tree's
value target per move (z). PyTorch save/load work straight off in-memory
byte buffers, so shipping weights needs no temp files.
"""

import io
import numpy as np
import torch


def trajectory_to_json(states, masks, policies, values):
    return {
        "states": [s.astype(np.float32).tolist() for s in states],
        "masks": [m.astype(np.float32).tolist() for m in masks],
        "policies": [p.astype(np.float32).tolist() for p in policies],
        "values": [float(v) for v in values],
    }


def trajectory_from_json(payload):
    states = np.array(payload["states"], dtype=np.float32)
    masks = np.array(payload["masks"], dtype=np.float32)
    policies = np.array(payload["policies"], dtype=np.float32)
    values = np.array(payload["values"], dtype=np.float32)
    return states, masks, policies, values


def weights_to_bytes(model):
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    buffer = io.BytesIO()
    torch.save(cpu_state, buffer)
    return buffer.getvalue()


def load_weights_from_bytes(model, blob, map_location="cpu"):
    buffer = io.BytesIO(blob)
    state_dict = torch.load(buffer, map_location=map_location)
    model.load_state_dict(state_dict)
