"""
A self-play worker.

Each actor keeps its own local copy of the network and plays whole games.
For every move it runs a tree search (see tree_search.py) to work out a
strong move plus the training targets for that position, then plays the
move and moves on. Finished games are shipped to the learner. Weights get
refreshed every few games, never once per move, so we are not constantly
downloading the model.

Inference runs on CPU by default. The tree does a lot of tiny forward
passes and Colab only hands out one shared GPU, so many CPU actors beat one
GPU-contended actor.

The learner is reached at its public URL (SERVER_URL env var) and every
request carries the shared secret (AUTH_TOKEN env var). HTTP calls retry a
few times so a brief network wobble does not kill a worker.
"""

import os
import time

import numpy as np
import requests
import torch

import chess
from chess_env import ChessEnv, board_to_tensor, legal_move_mask
from model import build_model
from tree_search import TDTreeSearch
from utils import trajectory_to_json, load_weights_from_bytes


def auth_headers(config):
    token = os.environ.get("AUTH_TOKEN") or config.get("auth_token")
    return {"X-Auth-Token": token}


def request_with_retry(method, url, config, **kwargs):
    last_error = None
    for attempt in range(config["http_max_retries"]):
        try:
            response = requests.request(method, url, timeout=120, **kwargs)
            if response.status_code == 401:
                # A bad token never fixes itself, so do not waste retries.
                raise RuntimeError(
                    "401 unauthorized. AUTH_TOKEN does not match the learner. "
                    "Fix the token, retrying will not help."
                )
            response.raise_for_status()
            return response
        except RuntimeError:
            raise
        except Exception as error:
            last_error = error
            wait = config["http_retry_backoff"] * (attempt + 1)
            print(f"[actor] {method} {url} failed ({error}); retry {attempt + 1} in {wait:.0f}s")
            time.sleep(wait)
    raise last_error


def fetch_weights(model, server_url, device, config):
    response = request_with_retry("GET", f"{server_url}/weights", config,
                                  headers=auth_headers(config))
    load_weights_from_bytes(model, response.content, map_location=device)
    model.eval()
    version = int(response.headers.get("X-Model-Version", -1))
    return version


def submit_game(server_url, states, masks, policies, values, config):
    payload = trajectory_to_json(states, masks, policies, values)
    headers = auth_headers(config)
    headers["Content-Type"] = "application/json"
    response = request_with_retry("POST", f"{server_url}/submit-game", config,
                                  json=payload, headers=headers)
    return response.json()


def play_one_game(model, config, rand_gen, device):
    """Play a full self-play game, returning the per-move training targets.

    For each move we record the board tensor, the legal mask, the tree's
    visit-count policy pi, and the tree's value target z. That tuple is
    exactly what the learner needs.
    """
    env = ChessEnv()
    search = TDTreeSearch(model, config, device, rand_gen)

    states, masks, policies, values = [], [], [], []

    for _ in range(config["max_moves_per_game"]):
        board = env.board
        if board.is_game_over(claim_draw=True):
            break

        pi, root_value, move = search.run(board)

        states.append(board_to_tensor(board))
        masks.append(legal_move_mask(board))
        policies.append(pi)
        values.append(root_value)

        env.step(move)

    return states, masks, policies, values


def resolve_server_url(config):
    url = os.environ.get("SERVER_URL") or config.get("server_url")
    if url:
        return url.rstrip("/")
    return f"http://127.0.0.1:{config['server_port']}"


def run_actor(actor_id, seed, config):
    server_url = resolve_server_url(config)
    rand_gen = np.random.default_rng(seed)
    device = torch.device(config["actor_device"])

    model = build_model(config).to(device)
    model.eval()
    version = fetch_weights(model, server_url, device, config)
    print(f"[actor {actor_id}] started on {device}, reached {server_url}, weights v{version}")

    game_count = 0
    while True:
        states, masks, policies, values = play_one_game(model, config, rand_gen, device)
        if len(states) == 0:
            continue
        info = submit_game(server_url, states, masks, policies, values, config)
        game_count += 1
        print(f"[actor {actor_id}] game {game_count} done, {len(states)} moves, buffer {info.get('buffer_size')}")

        if game_count % config["sync_every_n_games"] == 0:
            version = fetch_weights(model, server_url, device, config)
            print(f"[actor {actor_id}] synced to weights v{version}")
