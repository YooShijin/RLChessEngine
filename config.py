"""
Central config for the whole trainer. Tweak values here rather than
digging through the other files. The defaults are deliberately small so
the thing actually runs on a laptop or a free Colab CPU while you are
still checking that everything works end to end. Scale them up once you
trust it.
"""

CONFIG = {
    # Network size. conv_filters is the width of every conv layer and
    # num_conv_blocks is how many residual blocks sit in the trunk.
    # Bigger means stronger but slower. 64 x 3 is a sane starting point.
    "conv_filters": 64,
    "num_conv_blocks": 3,

    # The learner does the heavy batched training, so it wants the GPU.
    # Actors run one small forward pass at a time inside the tree search,
    # so they stay on CPU (a GPU barely helps there and Colab only gives
    # you one shared GPU anyway).
    "learner_device": "auto",
    "actor_device": "cpu",

    # --- Tree search (TDTS) ---
    # This is the heart of the agent. For every real move we run this many
    # simulations to build a search tree and work out a better move and a
    # better value than the raw network gives on its own.
    "num_simulations": 120,
    # During a simulation, once we expand a new leaf we play random moves
    # from it to see how the game tends to turn out. This caps how long
    # that random rollout can run before we bootstrap on the network value
    # instead. The original repo used 256; smaller is much faster.
    "rollout_cap": 40,
    # Exploration inside the tree. With this probability the selection step
    # picks a random child instead of the current best one, so the search
    # does not tunnel-vision on one line too early.
    "tree_epsilon": 0.25,

    # --- TD lambda (used inside the tree backup) ---
    "gamma": 0.99,      # discount, keeps values finite and prefers sooner wins
    "lambda_": 0.85,    # how much to trust the full rollout vs one step bootstrap

    # --- Learner loss weights ---
    # We optimise value MSE plus policy cross entropy. These let you tilt
    # the balance between the two heads if one starts dominating.
    "value_coef": 1.0,
    "policy_coef": 1.0,
    "learning_rate": 1e-3,

    # Safety cap so one weird self-play game cannot run forever.
    "max_moves_per_game": 160,

    "checkpoint_dir": "checkpoints",

    # --- Actor to learner communication ---
    # The learner binds here inside its own Colab VM. 0.0.0.0 so the ngrok
    # tunnel can reach it.
    "server_host": "0.0.0.0",
    "server_port": 8000,

    # Actors read the public URL from the SERVER_URL env var (it changes
    # every time the learner restarts) and the shared secret from
    # AUTH_TOKEN. Leaving these None means "look in the environment".
    "server_url": None,
    "auth_token": None,

    # Actors talk to the learner over the public internet, so a single
    # dropped request must not kill a worker. Retry a few times with
    # growing backoff before giving up.
    "http_max_retries": 5,
    "http_retry_backoff": 3.0,

    # How often an actor pulls fresh weights. Every few games, not every
    # move, so we are not shipping the whole model constantly.
    "sync_every_n_games": 3,

    # --- Learner replay buffer ---
    "replay_buffer_capacity": 2000,   # max games kept around
    "min_games_before_training": 10,  # wait for this many before training
    "games_per_train_step": 8,        # games sampled per gradient step
    "train_every_n_new_games": 3,     # train once this many new games land
}
