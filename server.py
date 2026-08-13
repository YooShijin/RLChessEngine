"""
The learner.

One process owns the only network that gets trained. Actors never train,
they just play games and post them here. A background thread pulls games
from a replay buffer and updates the network.

Because the tree search already did the hard thinking, the learner's job is
simple distillation: make the network match the tree. So the loss is

    value  head : mean squared error between its value and the tree's z
    policy head : cross entropy between its move probabilities and the
                  tree's visit-count policy pi

Weights are versioned and served back to actors on request. Checkpoints go
to disk and the latest one loads automatically on startup, so a Colab
disconnect does not throw away progress.

Every request must carry the shared secret in X-Auth-Token or it is turned
away. The server refuses to boot without a token so that attaching a public
ngrok tunnel never leaves an open door.
"""

import glob
import os
import re
import threading
import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
from flask import Flask, request, jsonify, Response

from config import CONFIG
from model import build_model
from utils import trajectory_from_json, weights_to_bytes

app = Flask(__name__)

AUTH_TOKEN = os.environ.get("AUTH_TOKEN") or CONFIG.get("auth_token")
if not AUTH_TOKEN:
    raise SystemExit(
        "Refusing to start without an auth token. Set AUTH_TOKEN in the "
        "environment before launching the learner."
    )


@app.before_request
def require_token():
    # Runs before every route. One gate, no per-route boilerplate.
    if request.headers.get("X-Auth-Token") != AUTH_TOKEN:
        return jsonify({"error": "unauthorized"}), 401


# The training thread and the request handlers both touch these, so every
# access is wrapped in this lock. Skip it somewhere and you get rare, ugly,
# impossible-to-reproduce bugs.
STATE_LOCK = threading.Lock()

DEVICE = torch.device(
    "cuda" if (CONFIG["learner_device"] == "auto" and torch.cuda.is_available())
    else ("cpu" if CONFIG["learner_device"] == "auto" else CONFIG["learner_device"])
)
print(f"[learner] using device: {DEVICE}")

MODEL = build_model(CONFIG).to(DEVICE)
OPTIMIZER = torch.optim.Adam(MODEL.parameters(), lr=CONFIG["learning_rate"])
BUFFER = deque(maxlen=CONFIG["replay_buffer_capacity"])
VERSION = 0
NEW_GAMES_SINCE_TRAIN = 0


def resume_from_latest_checkpoint():
    global VERSION
    os.makedirs(CONFIG["checkpoint_dir"], exist_ok=True)
    checkpoints = glob.glob(os.path.join(CONFIG["checkpoint_dir"], "model_v*.pt"))
    if not checkpoints:
        print("[learner] no checkpoint found, starting fresh")
        return
    versions = [int(re.search(r"model_v(\d+)\.pt", p).group(1)) for p in checkpoints]
    latest = checkpoints[int(np.argmax(versions))]
    MODEL.load_state_dict(torch.load(latest, map_location=DEVICE))
    VERSION = max(versions)
    print(f"[learner] resumed from {latest} (version {VERSION})")


def save_checkpoint(model, checkpoint_dir, version):
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, f"model_v{version}.pt")
    torch.save(model.state_dict(), path)
    print(f"[learner] checkpoint saved: {path}")


@app.route("/version", methods=["GET"])
def get_version():
    with STATE_LOCK:
        return jsonify({"version": VERSION})


@app.route("/weights", methods=["GET"])
def get_weights():
    with STATE_LOCK:
        MODEL.eval()
        blob = weights_to_bytes(MODEL)
        version = VERSION
    response = Response(blob, mimetype="application/octet-stream")
    response.headers["X-Model-Version"] = str(version)
    return response


@app.route("/submit-game", methods=["POST"])
def submit_game():
    global NEW_GAMES_SINCE_TRAIN
    payload = request.get_json()
    states, masks, policies, values = trajectory_from_json(payload)
    with STATE_LOCK:
        BUFFER.append((states, masks, policies, values))
        NEW_GAMES_SINCE_TRAIN += 1
        buffer_size = len(BUFFER)
    return jsonify({"buffer_size": buffer_size}), 200


def sample_batch(buffer, n_games):
    indices = np.random.choice(len(buffer), size=min(n_games, len(buffer)), replace=True)
    return [buffer[i] for i in indices]


def train_on_batch(model, optimizer, batch_games, config, device):
    # Flatten every sampled game into one big pile of positions, then do a
    # single gradient step over the lot. Each position is a (state, mask,
    # pi, z) example produced by the tree search.
    model.train()

    states_list, masks_list, policies_list, values_list = [], [], [], []
    for states, masks, policies, values in batch_games:
        states_list.append(states)
        masks_list.append(masks)
        policies_list.append(policies)
        values_list.append(values)

    states = np.concatenate(states_list, axis=0)
    masks = np.concatenate(masks_list, axis=0)
    policies = np.concatenate(policies_list, axis=0)
    values = np.concatenate(values_list, axis=0)

    states_t = torch.from_numpy(states).permute(0, 3, 1, 2).float().to(device)
    masks_t = torch.from_numpy(masks).float().to(device)
    target_pi = torch.from_numpy(policies).float().to(device)
    target_z = torch.from_numpy(values).float().to(device)

    pred_value, pred_policy = model(states_t, masks_t)
    pred_value = pred_value.squeeze(-1)

    value_loss = F.mse_loss(pred_value, target_z)

    # Cross entropy between the network policy and the tree's visit policy.
    # Both are already probability distributions, so this is just
    # -sum(target * log(pred)) averaged over positions.
    log_pred = torch.log(pred_policy + 1e-8)
    policy_loss = -(target_pi * log_pred).sum(dim=1).mean()

    loss = config["value_coef"] * value_loss + config["policy_coef"] * policy_loss

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return {
        "value_loss": round(float(value_loss.item()), 4),
        "policy_loss": round(float(policy_loss.item()), 4),
        "positions": int(states.shape[0]),
    }


def training_loop():
    global VERSION, NEW_GAMES_SINCE_TRAIN
    while True:
        time.sleep(2)
        with STATE_LOCK:
            ready = (
                len(BUFFER) >= CONFIG["min_games_before_training"]
                and NEW_GAMES_SINCE_TRAIN >= CONFIG["train_every_n_new_games"]
            )
        if not ready:
            continue

        with STATE_LOCK:
            batch_games = sample_batch(BUFFER, CONFIG["games_per_train_step"])

        loss_info = train_on_batch(MODEL, OPTIMIZER, batch_games, CONFIG, DEVICE)

        with STATE_LOCK:
            VERSION += 1
            NEW_GAMES_SINCE_TRAIN = 0
            version_now = VERSION
        print(f"[learner] trained to version {version_now}, {loss_info}")

        if version_now % 10 == 0:
            with STATE_LOCK:
                save_checkpoint(MODEL, CONFIG["checkpoint_dir"], version_now)


def start_ngrok_tunnel(port):
    # Opens a public URL that points at our local Flask port, so actors on
    # other Colab accounts can reach us. Needs a free ngrok authtoken in the
    # NGROK_AUTHTOKEN env var. If pyngrok is missing we just stay local.
    try:
        from pyngrok import ngrok, conf
    except ImportError:
        print("[learner] pyngrok not installed, server is local only")
        return None
    ngrok_token = os.environ.get("NGROK_AUTHTOKEN")
    if ngrok_token:
        conf.get_default().auth_token = ngrok_token
    return ngrok.connect(port, "http").public_url


if __name__ == "__main__":
    resume_from_latest_checkpoint()

    public_url = start_ngrok_tunnel(CONFIG["server_port"])
    if public_url:
        print("=" * 70)
        print(f"[learner] PUBLIC URL:  {public_url}")
        print(f"[learner] AUTH TOKEN:  {AUTH_TOKEN}")
        print("[learner] Paste both into every actor Colab:")
        print(f"    os.environ['SERVER_URL'] = '{public_url}'")
        print(f"    os.environ['AUTH_TOKEN'] = '{AUTH_TOKEN}'")
        print("=" * 70)

    threading.Thread(target=training_loop, daemon=True).start()
    app.run(host=CONFIG["server_host"], port=CONFIG["server_port"], threaded=True)
