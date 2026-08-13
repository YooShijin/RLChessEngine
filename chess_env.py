"""
Board wrapper and the encoding functions that turn a chess position into
tensors the network can read, built on top of python-chess.

Encoding choices, kept deliberately simple so they are easy to explain:
  - A board becomes an 8 x 8 x 13 tensor. Twelve planes for the piece types
    (six white, then six black) and one plane that is all ones when it is
    White to move. One-hot per square.
  - A move becomes a single flat index: from_square * 64 + to_square, giving
    4096 possible slots. Promotions always resolve to a queen, which keeps
    the move space small. That is the one thing this simplified scheme gives
    up versus a full encoding.
"""

import numpy as np
import chess

NUM_SQUARES = 64
NUM_MOVE_INDICES = NUM_SQUARES * NUM_SQUARES

# Fixed ordering so a given piece type always lands on the same plane.
PIECE_ORDER = [
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
]


class ChessEnv:
    """A tiny single-game wrapper around a python-chess board."""

    def __init__(self):
        self.board = chess.Board()

    def reset(self):
        self.board = chess.Board()
        return self.board

    def legal_moves(self):
        return list(self.board.legal_moves)

    def step(self, move):
        # Push the move and report whether the game just ended.
        self.board.push(move)
        if self.board.is_game_over(claim_draw=True):
            return True, self._terminal_reward()
        return False, None

    def _terminal_reward(self):
        # Reward from the point of view of the side that just moved.
        outcome = self.board.outcome(claim_draw=True)
        if outcome is None or outcome.winner is None:
            return 0.0
        just_moved_was_white = not self.board.turn
        return 1.0 if outcome.winner == just_moved_was_white else -1.0


def board_to_tensor(board):
    tensor = np.zeros((8, 8, 13), dtype=np.float32)
    for square, piece in board.piece_map().items():
        rank = square // 8
        file = square % 8
        piece_offset = PIECE_ORDER.index(piece.piece_type)
        color_offset = 0 if piece.color == chess.WHITE else 6
        tensor[rank, file, color_offset + piece_offset] = 1.0
    if board.turn == chess.WHITE:
        tensor[:, :, 12] = 1.0
    return tensor


def move_to_index(move):
    return move.from_square * NUM_SQUARES + move.to_square


def index_to_move(index, board):
    # Turn a flat index back into a real, legal move for this board. We match
    # on from/to squares and let python-chess supply the queen promotion when
    # the move needs one.
    from_square = index // NUM_SQUARES
    to_square = index % NUM_SQUARES
    for move in board.legal_moves:
        if move.from_square == from_square and move.to_square == to_square:
            return move
    return chess.Move(from_square, to_square)


def legal_move_mask(board):
    mask = np.zeros((NUM_MOVE_INDICES,), dtype=np.float32)
    for move in board.legal_moves:
        mask[move_to_index(move)] = 1.0
    return mask
