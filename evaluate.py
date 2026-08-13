"""
Measure playing strength of a checkpoint against a random mover.

Loss curves alone will not tell you if the agent is getting better, so this
plays a set of games where our agent controls one side and a uniform random
player controls the other, then reports win / draw / loss. A win rate that
climbs across checkpoints is the real signal of learning.

By default the agent uses the tree search to pick moves, which is how it
actually plays. Pass --no-tree to use the raw network policy instead, which
is much faster if you only want a rough read.

Usage:
    python evaluate.py checkpoints/model_v50.pt --games 20
    python evaluate.py checkpoints/model_v50.pt --games 40 --no-tree
"""

import argparse

import numpy as np
import torch
import chess

from config import CONFIG
from model import build_model
from tree_search import TDTreeSearch
from chess_env import board_to_tensor, legal_move_mask, index_to_move


def agent_move_raw(model, board, device):
    # Just take the network's favourite legal move, no search.
    state = board_to_tensor(board)
    mask = legal_move_mask(board)
    state_t = torch.from_numpy(state).permute(2, 0, 1).float().unsqueeze(0).to(device)
    mask_t = torch.from_numpy(mask).float().unsqueeze(0).to(device)
    with torch.no_grad():
        _, policy = model(state_t, mask_t)
    index = int(np.argmax(policy.squeeze(0).cpu().numpy()))
    move = index_to_move(index, board)
    if move not in board.legal_moves:
        move = list(board.legal_moves)[0]
    return move


def play_game(model, config, device, agent_is_white, rng, use_tree, move_cap=200):
    board = chess.Board()
    search = TDTreeSearch(model, config, device, rng) if use_tree else None

    for _ in range(move_cap):
        if board.is_game_over(claim_draw=True):
            break
        agent_turn = (board.turn == chess.WHITE) == agent_is_white
        if agent_turn:
            if use_tree:
                _, _, move = search.run(board)
            else:
                move = agent_move_raw(model, board, device)
        else:
            legal = list(board.legal_moves)
            move = legal[rng.integers(len(legal))]
        board.push(move)

    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return "draw"
    return "win" if outcome.winner == agent_is_white else "loss"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-tree", action="store_true", help="use raw policy instead of tree search")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(CONFIG).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    rng = np.random.default_rng(args.seed)
    tally = {"win": 0, "draw": 0, "loss": 0}
    for i in range(args.games):
        agent_is_white = (i % 2 == 0)
        result = play_game(model, CONFIG, device, agent_is_white, rng, use_tree=not args.no_tree)
        tally[result] += 1

    total = sum(tally.values())
    win_rate = 100.0 * tally["win"] / total
    print(f"checkpoint: {args.checkpoint}")
    print(f"games: {total}   wins: {tally['win']}   draws: {tally['draw']}   losses: {tally['loss']}")
    print(f"win rate vs random: {win_rate:.1f} percent")


if __name__ == "__main__":
    main()
