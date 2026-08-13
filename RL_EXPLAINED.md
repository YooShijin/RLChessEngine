# The Reinforcement Learning Behind This Project

This explains, in plain terms, how the agent represents a chess position,
what the network predicts, how the tree search works, and exactly what the
two loss terms are. It is written so you can defend the project in a viva.

## 1. The big picture

The agent teaches itself chess by playing against itself. It starts from
random weights. The only ground-truth signal in the whole system is the game
result: plus one for a win, minus one for a loss, zero for a draw. Everything
else is the agent's own estimates being pulled toward that signal over many
games.

There are two ingredients that make this work, and they are the two things to
be able to explain:

1. A neural network with two heads, a value head and a policy head. This is
   the actor-critic part.
2. A tree search that runs before every move, uses the network to think
   ahead, and produces better targets than the network gives on its own.
   This is the heart of the agent, the same idea AlphaGo used.

## 2. How chess pieces are encoded

A network cannot read a board, so a position becomes stacked eight by eight
grids called planes, like colour channels in an image.

Here a position is an eight by eight by thirteen tensor:

- Twelve piece planes. Six for white piece types in the order pawn, knight,
  bishop, rook, queen, king, then six for black in the same order. A plane
  holds one where that piece stands and zero elsewhere.
- One side-to-move plane, all ones when it is White to move, zeros when it is
  Black.

A move is encoded as a single flat index, from_square times sixty four plus
to_square, giving four thousand and ninety six slots. A legal-move mask marks
which slots are legal in the current position. Promotions always resolve to a
queen, which keeps the move space small and easy to reason about.

The original project also stacked the last four positions, which is why it
was called non-Markovian, meaning the network could see recent history and
not just the current snapshot. Adding that history back here is a clean later
extension.

## 3. What the network outputs

Both heads sit on top of a shared convolutional trunk, so features useful for
judging a position also help pick a move.

- Value head, the critic. One number through tanh, which squeezes any input
  into the range minus one to plus one, matching the reward range. It answers
  "how likely is the side to move to win from here".
- Policy head, the actor. A probability over legal moves. Illegal moves are
  pushed to a huge negative logit before the softmax, so they come out at
  almost zero probability.

Perspective convention, which matters a lot: value is always from the point
of view of the side to move. A position great for White is a losing position
when it is Black to move. This flips every ply and is the single most common
source of sign bugs. The code handles it by converting every value to White's
point of view before doing the TD maths, then converting back.

## 4. The tree search (TDTS), step by step

This is the core loop. For every real move, the agent grows a search tree by
running many simulations. A node in the tree is a board position. Each
simulation does four things.

**Selection.** Start at the root and walk down the tree. At each node, pick
the child that looks best for the side to move. Because a child's stored value
is from the child's own point of view, which is the opponent, the best move
for us is the one that leads to the lowest child value. With a small
probability we instead pick a random child, so the search explores and does
not commit to one line too early. Keep walking until we reach a node that
still has a move we have never tried.

**Expansion.** Take one untried move from that node, create the resulting
child position as a new node, and ask the network for its value. That value is
the node's first, rough estimate.

**Rollout.** From the new node, play uniformly random legal moves until the
game ends or a move cap is reached. This is deliberately cheap and dumb. Its
only job is to give the backup something more informative than a single
network guess about how this line tends to turn out.

**Backup.** Now we have a trajectory: the path we descended, plus the random
rollout that followed. We fold the result back up this trajectory using TD
lambda (next section), which updates the value estimate stored at every tree
node along the path. Nodes that lead to good outcomes drift up, nodes that
lead to bad outcomes drift down.

After all the simulations, the tree gives us two things:

- A better policy for the root position, read off from how many times each
  root move got visited. Good moves get searched more, so visit counts are a
  sharpened version of the raw network policy.
- A better value for the root, the backed-up estimate after all those
  simulations.

The agent then plays a move sampled from the visit counts and moves to the
next position.

## 5. TD lambda, the backup rule

The problem TD lambda solves: partway through a line, was that a good move?
You do not know for sure until the line ends. Judging only by the very next
position is stable but biased by a possibly wrong estimate. Waiting for the
end is accurate but noisy. TD lambda blends the two with a knob lambda
between zero and one. Lambda zero is pure one-step, lambda one is the full
return, values in between mix them. This project uses lambda around zero
point eight five.

For a trajectory the target at each step, called the lambda return, is built
backward from the end:

```
G_last = r_last
G_t    = r_t + gamma * ( (1 - lambda) * V(next) + lambda * G_{t+1} )
```

- r_t is the reward at step t, which is zero everywhere except the final
  step. The final reward is the game result if the line ended, or the
  network's own value if the rollout was cut off early by the cap.
- gamma, around zero point nine nine, is a discount that keeps values finite
  and slightly prefers sooner wins.
- V(next) is the value estimate of the following position, the bootstrap.
- lambda decides how much to trust the full return over the one-step estimate.

In the code every value is first converted to White's point of view, the
lambda return is computed in that single consistent frame with no sign
flipping, and then each result is converted back to its node's own
perspective before being written down. Keeping the perspective handling in
one place is what avoids the classic sign bug where the value head trains
happily while learning the opposite of who is winning.

## 6. The two losses

The tree already did the hard thinking, so the network's job is simple: copy
the tree. This is distillation, and it gives two clean loss terms.

Value loss, the critic, is mean squared error between the network value and
the tree's backed-up value z:

```
value_loss = mean( ( V_network(s) - z )^2 )
```

Policy loss, the actor, is cross entropy between the network policy and the
tree's visit-count policy pi:

```
policy_loss = - mean over positions of  sum_moves  pi(move) * log P_network(move)
```

Both pi and the network policy are probability distributions, so this term
simply rewards the network for putting probability where the tree put its
visits.

Total loss:

```
total_loss = value_coef * value_loss + policy_coef * policy_loss
```

One gradient step then nudges the shared trunk and both heads to match the
tree a little better. Over many games, the network gets good enough that even
its raw output is strong, and the tree search on top of a strong network is
stronger still. This is the same virtuous loop AlphaGo Zero used: search makes
the network better, and a better network makes the search better.

Note how this differs from a plain policy gradient. In an actor-critic without
search, you would push up the probability of moves that beat the value
baseline. Here, because the tree gives us a full improved policy pi, we can
train the policy head to imitate that whole distribution directly, which is a
cleaner and lower-variance target.

## 7. How training happens across machines

1. Actors play games. For every move an actor runs the tree search with its
   local copy of the network and records the position, the tree policy pi,
   and the tree value z.
2. When a game finishes the actor sends the whole list of (position, pi, z)
   to the learner.
3. The learner stores games in a replay buffer and, in a background thread,
   samples a batch, runs the two-term loss, takes a gradient step, and bumps
   the model version.
4. Actors periodically download the updated weights, every few games rather
   than every move, so their search keeps getting stronger.
5. Checkpoints are saved to Drive and the learner auto-resumes from the
   latest one after a disconnect.

The key systems idea is that actors and the learner run at the same time and
never block each other, and all the tree search happens locally on each
actor. That is what lets many parallel Colab sessions actually add up, instead
of drowning in per-move network calls the way a naive design would.

## 8. One paragraph for an abstract

A convolutional network with a shared trunk and two heads, a value head that
predicts win probability in the range minus one to plus one and a policy head
over legal moves, teaches itself chess by self-play. Positions are encoded as
stacked eight by eight binary planes, one per piece type and colour, plus a
side-to-move plane. Before every move the agent runs a Temporal Difference
Lambda Tree Search: it selects promising lines guided by the network, expands
new positions, rolls out random continuations, and backs the results up the
tree using the TD lambda return, which blends one-step bootstraps with the
full rollout through a decay factor lambda. The search yields an improved
policy from visit counts and an improved value from the backed-up estimates.
The network is then trained to match the search, value head by mean squared
error and policy head by cross entropy. Training is distributed in an
actor-and-learner architecture: parallel actors run the search locally and
stream finished games to a central learner that owns the network, trains
continuously from a replay buffer, and periodically publishes updated weights
back to the actors.
