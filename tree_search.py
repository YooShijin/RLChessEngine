"""
Temporal Difference Lambda Tree Search (TDTS).

This is the part that makes the agent more than a plain policy network. For
every real move we grow a small search tree over possible continuations.
Each simulation does four things, exactly like the original repo:

  1. Selection  - walk down the existing tree, at each step picking a child
                  guided by what we have learned so far (with a little random
                  exploration so we do not tunnel-vision).
  2. Expansion  - when we reach a position we have not tried a move from yet,
                  add one new child node and ask the network to score it.
  3. Rollout    - from that new node, play random moves to the end of the
                  game (or until a cap), to get a cheap sense of how the line
                  tends to turn out.
  4. Backup     - fold the rollout result back up the path using TD lambda,
                  updating the value estimate stored at every node we passed.

After all the simulations, the tree gives us two things to train on:
  - a better policy, taken from how often each root move got visited
  - a better value for the root, taken from the backed-up estimates

Perspective convention: every value we store on a node is from the point of
view of the side to move at that node. That flips every ply. To keep the TD
maths sane we convert everything to White's perspective for the backup and
convert back when we write values onto nodes. The two tiny helpers
to_white / from_white do that conversion in one place.
"""

import numpy as np
import chess

from chess_env import board_to_tensor, legal_move_mask, move_to_index
from td_lambda import lambda_returns


def to_white(value, is_white_to_move):
    # Turn a "side to move" value into a fixed White-perspective value.
    return value if is_white_to_move else -value


def from_white(value_white, is_white_to_move):
    # Inverse of to_white.
    return value_white if is_white_to_move else -value_white


def terminal_reward_white(board):
    # Result of a finished game from White's point of view.
    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return 0.0
    return 1.0 if outcome.winner == chess.WHITE else -1.0


class TreeNode:
    def __init__(self, board, parent=None):
        self.board = board
        self.parent = parent
        self.is_white = (board.turn == chess.WHITE)
        self.is_terminal = board.is_game_over(claim_draw=True)

        # children keyed by move uci string, and the moves we have not yet
        # expanded from this node.
        self.children = {}
        self.untried_moves = [] if self.is_terminal else list(board.legal_moves)

        # nn_value is the raw network estimate for this node, cached so we do
        # not keep re-evaluating it. value_sum / visits is the running,
        # TD-refined estimate that the backups keep improving.
        self.nn_value = 0.0
        self.value_sum = 0.0
        self.visits = 0

    @property
    def value(self):
        if self.visits == 0:
            return self.nn_value
        return self.value_sum / self.visits

    def is_fully_expanded(self):
        return len(self.untried_moves) == 0


class TDTreeSearch:
    def __init__(self, model, config, device, rand_gen):
        self.model = model
        self.config = config
        self.device = device
        self.rng = rand_gen

    def run(self, root_board):
        """Grow a tree from root_board and return (pi, root_value, best_move).

        pi is a length-4096 visit-count policy over the root's legal moves.
        root_value is the backed-up value at the root, side-to-move view.
        best_move is a python-chess Move sampled from the visit counts.
        """
        root = TreeNode(root_board.copy())
        root.nn_value, _ = self._evaluate(root.board)

        for _ in range(self.config["num_simulations"]):
            self._simulate(root)

        pi = self._visit_policy(root)
        best_move = self._sample_move(root, pi)
        return pi, float(root.value), best_move

    def _simulate(self, root):
        # 1 and 2: walk down to a leaf we can expand, remembering the path.
        path = [root]
        node = root
        while not node.is_terminal and node.is_fully_expanded():
            node = self._select_child(node)
            path.append(node)

        if not node.is_terminal:
            node = self._expand(node)
            path.append(node)

        # 3: random rollout from the leaf, collecting the positions we see.
        rollout_boards, hit_terminal = self._rollout(node.board)

        # 4: build one trajectory (path + rollout) in White's perspective and
        # back the TD lambda returns up onto the tree nodes in the path.
        self._backup(path, rollout_boards, hit_terminal)

    def _select_child(self, node):
        moves = list(node.children.keys())
        # Mostly exploit: pick the child that looks best for the side to move.
        # A child's stored value is from the child's own perspective (the
        # opponent), so the move that is best for us is the one leading to the
        # lowest child value. Sometimes explore a random child instead.
        if self.rng.random() < self.config["tree_epsilon"]:
            chosen = moves[self.rng.integers(len(moves))]
        else:
            chosen = min(moves, key=lambda m: node.children[m].value)
        return node.children[chosen]

    def _expand(self, node):
        move = node.untried_moves.pop(self.rng.integers(len(node.untried_moves)))
        child_board = node.board.copy()
        child_board.push(move)
        child = TreeNode(child_board, parent=node)
        child.nn_value, _ = self._evaluate(child.board)
        node.children[move.uci()] = child
        return child

    def _rollout(self, board):
        # Play uniformly random legal moves from here. This is intentionally
        # dumb and cheap; its only job is to give the backup something more
        # informative than a single network guess.
        rollout = board.copy()
        boards = []
        for _ in range(self.config["rollout_cap"]):
            if rollout.is_game_over(claim_draw=True):
                return boards, True
            legal = list(rollout.legal_moves)
            rollout.push(legal[self.rng.integers(len(legal))])
            boards.append(rollout.copy())
        # Cap reached without the game ending: not a terminal line.
        return boards, rollout.is_game_over(claim_draw=True)

    def _backup(self, path, rollout_boards, hit_terminal):
        # Assemble the full trajectory of positions: the tree path we
        # descended plus the random rollout that followed it.
        boards = [n.board for n in path] + rollout_boards
        if len(boards) == 1 and path[0].is_terminal:
            # Degenerate case: root itself is terminal. Just set its value.
            r = terminal_reward_white(path[0].board)
            path[0].visits += 1
            path[0].value_sum += from_white(r, path[0].is_white)
            return

        # Value estimates for every position, in White's perspective. Path
        # nodes already carry a cached nn_value; rollout positions we score
        # in one batched network call.
        values_white = []
        for n in path:
            values_white.append(to_white(n.nn_value, n.is_white))
        if rollout_boards:
            rollout_values = self._evaluate_batch(rollout_boards)
            for b, v in zip(rollout_boards, rollout_values):
                values_white.append(to_white(v, b.turn == chess.WHITE))

        # Per-step rewards, also in White's perspective. Everything is zero
        # except the final step, which is the game result if the line ended,
        # or the network bootstrap value if the rollout was cut off early.
        rewards = [0.0 for _ in boards]
        last_board = boards[-1]
        if hit_terminal and last_board.is_game_over(claim_draw=True):
            rewards[-1] = terminal_reward_white(last_board)
        else:
            rewards[-1] = values_white[-1]

        # TD lambda return for every step, then write the returns for the
        # tree-path steps back onto their nodes (rollout steps are throwaway).
        returns_white = lambda_returns(rewards, values_white, self.config["gamma"], self.config["lambda_"])
        for t, n in enumerate(path):
            n.visits += 1
            n.value_sum += from_white(float(returns_white[t]), n.is_white)

    def _visit_policy(self, root):
        pi = np.zeros(legal_move_mask(root.board).shape, dtype=np.float32)
        total = 0
        for move_uci, child in root.children.items():
            move = chess.Move.from_uci(move_uci)
            pi[move_to_index(move)] = child.visits
            total += child.visits
        if total > 0:
            pi /= total
        else:
            # No child got visited (num_simulations too small); fall back to
            # a uniform distribution over legal moves so training still has a
            # valid target.
            mask = legal_move_mask(root.board)
            if mask.sum() > 0:
                pi = mask / mask.sum()
        return pi

    def _sample_move(self, root, pi):
        legal = list(root.board.legal_moves)
        probs = np.array([pi[move_to_index(m)] for m in legal], dtype=np.float64)
        if probs.sum() <= 0:
            return legal[self.rng.integers(len(legal))]
        probs = probs / probs.sum()
        idx = self.rng.choice(len(legal), p=probs)
        return legal[idx]

    def _evaluate(self, board):
        # Single-position network call. Returns (value, policy) with value in
        # the side-to-move perspective.
        import torch
        state = board_to_tensor(board)
        mask = legal_move_mask(board)
        state_t = torch.from_numpy(state).permute(2, 0, 1).float().unsqueeze(0).to(self.device)
        mask_t = torch.from_numpy(mask).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            value_t, policy_t = self.model(state_t, mask_t)
        return float(value_t.item()), policy_t.squeeze(0).cpu().numpy()

    def _evaluate_batch(self, boards):
        # Batched value-only call for a list of rollout positions.
        import torch
        states = np.stack([board_to_tensor(b) for b in boards])
        masks = np.stack([legal_move_mask(b) for b in boards])
        states_t = torch.from_numpy(states).permute(0, 3, 1, 2).float().to(self.device)
        masks_t = torch.from_numpy(masks).float().to(self.device)
        with torch.no_grad():
            values_t, _ = self.model(states_t, masks_t)
        return values_t.squeeze(-1).cpu().numpy().tolist()
