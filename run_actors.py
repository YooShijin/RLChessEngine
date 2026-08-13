"""
Launches several actor processes at once.

Run the learner separately with `python server.py`, then start workers here.
Each process is an independent self-play worker with its own random seed,
all talking to the same learner.
"""

import argparse
import multiprocessing as mp

from config import CONFIG
from actor import run_actor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-actors", type=int, default=mp.cpu_count())
    parser.add_argument("--base-seed", type=int, default=1000)
    args = parser.parse_args()

    processes = []
    for i in range(args.num_actors):
        # Distinct seed per worker so they explore differently.
        p = mp.Process(target=run_actor, args=(i, args.base_seed + i, CONFIG), daemon=False)
        p.start()
        processes.append(p)

    try:
        for p in processes:
            p.join()
    except KeyboardInterrupt:
        print("Shutting down actors")
        for p in processes:
            p.terminate()


if __name__ == "__main__":
    main()
