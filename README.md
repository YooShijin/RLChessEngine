# TD Lambda Tree Search Chess (PyTorch, Actor and Learner)

A working self-play chess trainer built around **Temporal Difference Lambda
Tree Search (TDTS)**, the same idea behind AlphaGo-style agents. One learner
owns the network and trains it. Many actors play games in parallel, each
running a tree search per move, and stream the results to the learner. It is
built to run across several Google Colab sessions at once and to survive
disconnects.

This code is complete and runnable. Nothing is left as a stub, and the whole
pipeline was tested end to end before shipping.

## What is in each file

| File | Role |
|---|---|
| `config.py` | All knobs: network size, tree search, TD lambda, comms |
| `chess_env.py` | Board wrapper and the board/move encoding |
| `model.py` | The CNN with a value head and a policy head |
| `tree_search.py` | The TDTS search: select, expand, rollout, TD lambda backup |
| `td_lambda.py` | The forward-view lambda return used inside the backup |
| `utils.py` | JSON and weight serialization for the wire |
| `server.py` | The learner: Flask API, replay buffer, training, checkpoints |
| `actor.py` | A self-play worker: tree search per move, ships finished games |
| `run_actors.py` | Launches several actor processes at once |
| `evaluate.py` | Plays a checkpoint against a random mover, reports win rate |

## How it works, end to end

For every move in a self-play game, an actor runs a tree search:

1. **Selection.** Walk down the current tree, at each step picking the child
   that looks best for the side to move, with a little random exploration.
2. **Expansion.** At the first position we have not tried a move from, add
   one new child and score it with the network.
3. **Rollout.** From that new node, play random moves to the end of the game
   (or until a cap), to get a cheap read on how the line tends to go.
4. **Backup.** Fold the rollout result back up the path with TD lambda,
   improving the value estimate stored at every node on the way.

After all the simulations, the tree hands back two training targets for that
position: an improved policy (how often each root move was visited) and an
improved value (the backed-up root estimate). The actor plays a move sampled
from the visit counts and moves on.

The learner then does simple distillation: it trains the network to match
the tree. Value head toward the tree's value with mean squared error, policy
head toward the tree's visit policy with cross entropy. See `RL_EXPLAINED.md`
for the full theory and the exact formulas.

## Why the learner uses the GPU and actors use the CPU

The learner does the heavy batched training, which is where a GPU helps. Each
actor does many tiny forward passes inside the tree, one position at a time,
where a GPU barely helps and often hurts because of transfer overhead. Colab
also only gives one shared GPU and CUDA does not mix well with forked
multiprocessing, so actors stay on CPU. This is set by `actor_device` in
`config.py` and is already the default.

---

## Quick local test (single machine, no Colab, no ngrok)

Use this first to confirm everything runs on your own machine.

Install dependencies:

```
pip install -r requirements.txt
```

Open two terminals in the project folder.

Terminal 1, start the learner:

```
export AUTH_TOKEN=localtest
python server.py
```

If `pyngrok` has no authtoken it will still try to open a tunnel and may
warn. For a purely local test that is fine, just ignore any printed public
URL and point actors at localhost below. If you would rather skip the tunnel
entirely, do not install `pyngrok`.

Terminal 2, start two actors pointed at localhost:

```
export AUTH_TOKEN=localtest
export SERVER_URL=http://127.0.0.1:8000
python run_actors.py --num-actors 2
```

You should see actors finishing games and, once enough have arrived, the
learner printing lines like `trained to version 1`. Checkpoints appear in
the `checkpoints` folder.

Tree search is not free, so with the default `num_simulations` each move
takes a moment. For a fast smoke test, lower `num_simulations` and
`rollout_cap` in `config.py` first.

---

## Running across multiple Colab accounts

One account is the learner. The other four or five accounts are actors.

```
   ACCOUNT A (GPU)                    ACCOUNTS B, C, D, E, F (CPU is fine)
  +-------------------+              +--------------+  +--------------+
  |  LEARNER          |  ngrok URL   |  ACTORS      |  |  ACTORS      |
  |  server.py        |<---public----|  run_actors  |  |  run_actors  |
  |  trains network   |  + token     |  tree search |  |  tree search |
  |  replay buffer    |---weights--->|  per move    |  |  per move    |
  |  checkpoints to   |<--submit-----|  local CPU   |  |  local CPU   |
  |  its Drive        |    game      +--------------+  +--------------+
  +-------------------+
```

### Learner account, do this first

1. Runtime, Change runtime type, GPU.

2. Upload the zip, extract, enter the folder:

```python
from google.colab import files
files.upload()
!unzip -oq chess-td-tree.zip
%cd chess-td-tree
```

3. Install dependencies (Colab already has torch):

```python
!pip install -q python-chess flask requests pyngrok
```

4. Set the three values before launching. Make a free ngrok account, copy
its authtoken, and pick any long random string as the shared secret. You
paste the same secret into every actor.

```python
import os, secrets
os.environ["NGROK_AUTHTOKEN"] = "your-ngrok-authtoken"
os.environ["AUTH_TOKEN"] = secrets.token_urlsafe(24)
print("SHARED SECRET, copy this to actors:", os.environ["AUTH_TOKEN"])
```

5. Mount Drive and point checkpoints there so a disconnect does not lose
progress:

```python
from google.colab import drive
drive.mount('/content/drive')
import config
config.CONFIG["checkpoint_dir"] = "/content/drive/MyDrive/chess-td-checkpoints"
```

6. Start the learner. It prints a public URL and the token. Copy both.

```python
!python server.py
```

Banner looks like:

```
[learner] PUBLIC URL:  https://xxxx-xx-xx.ngrok-free.app
[learner] AUTH TOKEN:  your-secret
```

Leave this cell running. It is your learner.

### Each actor account

1. Upload the zip, extract, enter the folder, install deps (no pyngrok
needed on actors):

```python
from google.colab import files
files.upload()
!unzip -oq chess-td-tree.zip
%cd chess-td-tree
!pip install -q python-chess flask requests
```

2. Paste the learner URL and the same secret, then launch two workers:

```python
import os
os.environ["SERVER_URL"] = "https://xxxx-xx-xx.ngrok-free.app"
os.environ["AUTH_TOKEN"] = "same-secret-as-learner"
!python run_actors.py --num-actors 2
```

You should see `started ... weights v0` and then finished games. Five actor
accounts times two workers gives ten self-play workers feeding one learner.

If you see `401 unauthorized`, the token does not match. Fix it. Retrying a
bad token never helps.

### Surviving disconnects

- Learner drops: its ngrok URL dies and a new one is issued on restart.
Because checkpoints live on Drive and the server auto-resumes from the latest
one, rerun the learner cell, copy the new URL, and update `SERVER_URL` in
each actor. Only a few in-flight games are lost.

- An actor drops: nothing breaks on the learner. It just gets fewer games
until you restart that actor cell. No single worker is load bearing.

- Only the learner needs Drive. Actors hold a temporary copy of the weights
and are otherwise stateless.

### Note on the free ngrok tier

The free tier gives one tunnel and a URL that changes on every restart, which
is why you update `SERVER_URL` in the actors after a learner restart. A free
static domain from ngrok, or Cloudflare Tunnel, removes that step.

---

## The knobs you will actually touch (config.py)

- `num_simulations`, `rollout_cap`: how hard the tree thinks per move. Higher
is stronger and slower. This is the main speed/strength dial.
- `tree_epsilon`: exploration inside the search.
- `gamma`, `lambda_`: the TD lambda discount and blend.
- `conv_filters`, `num_conv_blocks`: network size.
- `value_coef`, `policy_coef`: balance between the two loss terms.
- `min_games_before_training`, `train_every_n_new_games`,
`games_per_train_step`: how often and how much the learner trains.
- `sync_every_n_games`: how often actors refresh their weights.

## Checking strength

```
python evaluate.py checkpoints/model_v50.pt --games 20
```

Plays with the tree search by default. Add `--no-tree` for a quick read using
the raw policy. A rising win rate versus random across checkpoints is the
signal that matters, more than the loss values.
