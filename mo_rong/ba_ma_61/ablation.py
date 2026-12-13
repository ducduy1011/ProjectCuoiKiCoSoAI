"""Navigation-only baseline: isolates learning from the supplied BFS feature."""
import argparse
import random
from pathlib import Path
from experiment import csv_save, dump, ENV_SEEDS
from scenario import episode, initial_state, load_worlds


def run(folder):
    rows = []
    for seed_label in (17,):
        for world in load_worlds(folder):
            start, goal = world.queries[0]
            def choose(state):
                distances = state.world.distances(state.goal)
                candidates = state.world.neighbors(state.position, True)
                # Same wall-aware guidance and terrain information as ApproxQ;
                # no learned weights and no explicit ghost avoidance.
                best = max((distances[state.position]-distances[n],
                            -state.world.cost(state.position,n,observed=True))
                           for _,n in candidates)
                return random.choice([a for a,n in candidates
                    if (distances[state.position]-distances[n],
                        -state.world.cost(state.position,n,observed=True)) == best])
            for env_seed in ENV_SEEDS:
                random.seed(1000*seed_label+env_seed)
                result = episode(initial_state(world,start,goal),choose,env_seed,noise=0)
                rows.append(dict(map=world.name,size=world.width,ghosts=3,controller="BFS_guidance",
                    seed_label=seed_label,env_seed=env_seed,**result))
    csv_save(folder/"rl_baseline.csv",rows)
    dump(folder/"ablation_metadata.json",dict(
        purpose="Measure BFS-guidance contribution separately from learned ghost/cost weights",
        games=len(rows),ghosts=3,action_noise=0,learning=False,
        seed_labels=[17],environment_seeds=list(ENV_SEEDS),
        note="Baseline seed labels control random tie breaking; they are not training runs."))
    print("BFS-guidance baseline completed:",len(rows),"games")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,required=True)
    run(parser.parse_args().folder)
