"""Four-project extension: run workers in separate Python processes.

Educational reuse of UC Berkeley CS188 SP26 Projects 1,2,3,5.
No original project file is edited. See README.txt for scope and limitations.
"""
import argparse
from collections import defaultdict
import csv
from dataclasses import replace
from datetime import datetime
import hashlib
import gzip
import json
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time

from scenario import (COSTS, MOVES, State, World, episode, initial_state, load_worlds, risk_features)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
ENV_SEEDS=tuple(range(1001,1051))


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def csv_save(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def import_project(number):
    path = ROOT / ("project1/search" if number == 1 else f"project {number}")
    sys.path.insert(0, str(path))


def texture_data(count_per_class, seed, noise=0.22):
    import numpy as np
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:28, 0:28]
    images, labels = [], []
    for label in range(3):
        for _ in range(count_per_class):
            shift_x, shift_y = rng.uniform(0, 6, 2)
            period = rng.uniform(5, 9)
            a = (np.sin((x + shift_x) * 2 * np.pi / period) > 0).astype(float)
            b = (np.sin((y + shift_y) * 2 * np.pi / period) > 0).astype(float)
            if label == 0:
                pattern = ((a + b) == 2) * 0.6
            elif label == 1:
                pattern = (np.sin((x + y + shift_x) * 2 * np.pi / period) > 0) * 0.6
            else:
                pattern = ((a + b) > 0) * 0.6
            image = 0.15 + rng.uniform(0.7, 1.1) * pattern + rng.normal(0, noise, (28, 28))
            images.append(image.clip(0, 1).astype("float32").reshape(-1))
            labels.append(label)
    return np.stack(images), np.array(labels, dtype=np.int64)


def vision(folder):
    import_project(5)
    import numpy as np
    import torch
    import models
    import train
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = models.DigitClassificationModel()
    model.output = torch.nn.Linear(128, 3)
    train_x, train_y = texture_data(600, 101)
    dev_x, dev_y = texture_data(150, 202)
    test_x, test_y = texture_data(300, 303)

    class Dataset(torch.utils.data.Dataset):
        def __len__(self):
            return len(train_x)
        def __getitem__(self, index):
            return dict(x=torch.tensor(train_x[index]),
                        label=torch.nn.functional.one_hot(torch.tensor(train_y[index]), 3).float())
        def get_validation_accuracy(self):
            return (model(torch.tensor(dev_x)).argmax(1).numpy() == dev_y).mean().item()

    before = time.perf_counter()
    train.train_digitclassifier(model, Dataset())
    training_s = time.perf_counter() - before
    model.eval()
    with torch.no_grad():
        begin = time.perf_counter_ns()
        predicted = model(torch.tensor(test_x)).argmax(1).numpy()
        infer_ms = (time.perf_counter_ns() - begin) / 1e6
    confusion = [[int(((test_y == i) & (predicted == j)).sum()) for j in range(3)] for i in range(3)]
    predicted_maps, map_rows = {}, []
    # Independent image seeds; map textures never enter training/model selection.
    for index, world in enumerate(load_worlds(folder)):
        samples, labels = texture_data(len(world.cells), 5000 + index)
        # Assign one independently generated sample with the true terrain class per cell.
        keys = sorted(world.cells)
        counts = defaultdict(int)
        x = []
        for key in keys:
            label = COSTS.index(world.cells[key])
            sample_index = label * len(keys) + counts[label]
            counts[label] += 1
            x.append(samples[sample_index])
        with torch.no_grad():
            p = model(torch.tensor(np.stack(x))).argmax(1).tolist()
        grid = [[0] * world.width for _ in range(world.height)]
        correct = 0
        for key, label in zip(keys, p):
            grid[world.height - 1 - key[1]][key[0]] = COSTS[label]
            correct += COSTS[label] == world.cells[key]
        predicted_maps[world.name] = grid
        map_rows.append(dict(map=world.name, cells=len(keys), correct=correct, accuracy=correct / len(keys)))
    dump(folder / "vision_maps.json", predicted_maps)
    csv_save(folder / "vision_map_accuracy.csv", map_rows)
    dump(folder / "vision.json", dict(train=1800, development=450, test=900,
         train_seed=101, dev_seed=202, test_seed=303, model_seed=0,
         test_accuracy=float((predicted == test_y).mean()), majority_accuracy=1/3,
         confusion=confusion, train_seconds=training_s, inference_ms_900=infer_ms,
         synthetic_only=True, architecture="784-256-128-3; adapted Project 5 model and training"))
    torch.save(model.state_dict(), folder / "terrain_model.pt")
    examples = [0, 99, 299, 300, 399, 599, 600, 699, 899]
    np.savez_compressed(folder / "texture_test.npz", x=test_x[examples], y=test_y[examples])
    print("VISION completed:", float((predicted == test_y).mean()), flush=True)


def search_perception(folder):
    import_project(1)
    import search
    rows, plans = [], {}
    perceived = {w.name: w for w in load_worlds(folder, vision=True)}
    for truth in load_worlds(folder):
        start, goal = truth.queries[0]
        optimal = truth.optimal(start, goal)
        for mode in ("true", "vision", "corrupted_10pct"):
            world = truth if mode == "true" else perceived[truth.name]
            observations = dict(world.observed)
            if mode == "corrupted_10pct":
                rng = random.Random(9000 + truth.width + int(truth.name.split("seed")[1].split(".")[0]))
                for position in rng.sample(sorted(observations), round(.1 * len(observations))):
                    observations[position] = rng.choice([c for c in COSTS if c != observations[position]])
            class Problem:
                expanded = 0
                def getStartState(self):
                    return start
                def isGoalState(self, state):
                    return state == goal
                def getSuccessors(self, state):
                    self.expanded += 1
                    return [(n, a, max(observations[state], observations[n]))
                            for a, n in truth.neighbors(state)]
                def getCostOfActions(self, actions):
                    p, cost = start, 0
                    for a in actions:
                        n = truth.move(p, a)
                        cost += max(observations[p], observations[n])
                        p = n
                    return cost
            p = Problem()
            begin = time.perf_counter_ns()
            actions = search.aStarSearch(p, lambda n, problem: abs(n[0]-goal[0])+abs(n[1]-goal[1]))
            duration = (time.perf_counter_ns()-begin)/1e6
            state, cost = start, 0
            for a in actions:
                n = truth.move(state, a)
                cost += truth.cost(state, n)
                state = n
            assert state == goal and cost >= optimal
            if mode == "true":
                assert cost == optimal
                plans[truth.name] = actions
            rows.append(dict(map=truth.name, size=truth.width, observation=mode,
                             steps=len(actions), actual_cost=cost, optimal_cost=optimal,
                             stretch=cost/optimal, expanded=p.expanded, search_ms=duration))
    csv_save(folder / "perception_planning.csv", rows)
    dump(folder / "p1_plans.json", plans)


def dynamic(folder):
    import_project(2)
    import multiAgents
    plans = json.loads((folder / "p1_plans.json").read_text())
    rows = []
    for world in load_worlds(folder):
        start, goal = world.queries[0]
        initial = initial_state(world, start, goal)
        for seed in ENV_SEEDS:
            for name, cls in (("P1_fixed_route", None), ("Minimax", multiAgents.MinimaxAgent),
                              ("AlphaBeta", multiAgents.AlphaBetaAgent),
                              ("Expectimax", multiAgents.ExpectimaxAgent)):
                random.seed(seed)
                if cls:
                    agent = cls(depth="2")
                    choose = agent.getAction
                else:
                    route = iter(plans[world.name])
                    choose = lambda state: next(route, "Stop")
                result, trace = episode(initial, choose, seed, trace=True)
                row = dict(map=world.name, size=world.width, ghosts=3, controller=name, env_seed=seed, **result)
                rows.append(row)
                if name == "Expectimax":
                    dump(folder / f"trace_{world.name}_{seed}.json", trace)
                if (seed-1000)%10==0: print("P2",name,seed,flush=True)
        print("DYNAMIC", world.name, flush=True)
    csv_save(folder / "dynamic.csv", rows)


def reinforcement(folder, episodes=4000):
    import_project(3)
    from qlearningAgents import QLearningAgent, ApproximateQAgent
    import util

    class Features:
        def getFeatures(self, state, action):
            return util.Counter(risk_features(state,action))

    test_worlds = load_worlds(folder)
    vision_worlds = load_worlds(folder, vision=True)
    training_worlds = test_worlds  # SAME known map instance, essential for tabular state keys
    training_rows, test_rows, weights = [], [], {}
    for training_seed in (17, 29, 43):
        for label, cls in (("TabularQ", QLearningAgent), ("ApproxQ", ApproximateQAgent)):
            random.seed(training_seed)
            rng = random.Random(training_seed)
            agent = cls(actionFn=lambda s: s.getLegalActions(), epsilon=.25,
                        alpha=.03 if label == "ApproxQ" else .3, gamma=.9,
                        numTraining=episodes)
            if label == "ApproxQ":
                agent.featExtractor = Features()
            chunk = []
            begin = time.perf_counter()
            for index in range(episodes):
                world = training_worlds[index % len(training_worlds)]
                goal = world.queries[0][1]
                distances = world.distances(goal)
                radius = 30 if index < episodes // 4 else max(distances.values())
                options = [p for p, d in distances.items() if 12 <= d <= radius]
                start = world.queries[0][0] if index>=episodes//4 and index%3==0 else rng.choice(options)
                state = initial_state(world, start, goal)
                agent.epsilon = .25 if index < episodes * .75 else .1
                agent.startEpisode()
                result = episode(state, agent.getAction, rng.randrange(10**8),
                                 noise=0, update=agent.observeTransition)
                agent.stopEpisode()
                chunk.append(result)
                if (index+1)%1000==0: print("TRAIN",label,training_seed,index+1,flush=True)
                if (index + 1) % 200 == 0:
                    training_rows.append(dict(controller=label, train_seed=training_seed,
                        episodes=index+1, win_rate=statistics.mean(r["success"] for r in chunk),
                        mean_return=statistics.mean(r["reward"] for r in chunk)))
                    chunk.clear()
            train_s = time.perf_counter() - begin
            agent.epsilon = agent.alpha = 0
            if label == "ApproxQ":
                weights[str(training_seed)] = dict(agent.weights)
                assert all(abs(v) < 1e6 for v in agent.weights.values())
            else:
                with gzip.open(folder/f"tabular_{training_seed}.json.gz","wt",encoding="utf-8") as stream:
                    json.dump([[st.position,st.ghosts,st.goal,st.terminal,action,value]
                               for (st,action),value in agent.qValues.items() if value],stream)
            frozen=dict(agent.weights) if label=="ApproxQ" else dict(agent.qValues)
            for split, worlds in (("known_map", test_worlds),
                                  ("vision", vision_worlds if label == "ApproxQ" else [])):
                for world in worlds:
                    start, goal = world.queries[0]
                    for seed in ENV_SEEDS:
                        random.seed(1000 * training_seed + seed)
                        result = episode(initial_state(world, start, goal), agent.getAction, seed, noise=0)
                        test_rows.append(dict(map=world.name, size=world.width, ghosts=3, controller=label,
                            split=split, train_seed=training_seed, env_seed=seed, train_seconds=train_s, **result))
            if label=="ApproxQ": assert dict(agent.weights)==frozen
            else: assert all(agent.qValues[k]==v for k,v in frozen.items())
            print("RL", label, training_seed, "completed", flush=True)
    csv_save(folder / "rl_training.csv", training_rows)
    csv_save(folder / "rl_testing.csv", test_rows)
    dump(folder / "rl_weights.json", weights)


def summarize(folder):
    groups = defaultdict(list)
    for filename, stage in (("dynamic.csv", "P2"), ("rl_testing.csv", "P3")):
        with (folder / filename).open(encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                key = stage, row.get("split", "dynamic"), row["size"], row["controller"]
                groups[key].append(row)
    result = []
    for (stage, split, size, name), rows in sorted(groups.items()):
        wins = [r for r in rows if r["success"] == "1"]
        result.append(dict(stage=stage, split=split, size=size, controller=name,
            games=len(rows), win_pct=100*len(wins)/len(rows),
            death_pct=100*sum(r["outcome"]=="death" for r in rows)/len(rows),
            timeout_pct=100*sum(r["outcome"]=="timeout" for r in rows)/len(rows),
            mean_return=statistics.mean(float(r["reward"]) for r in rows),
            median_cost_wins=statistics.median(float(r["cost"]) for r in wins) if wins else "",
            median_steps_wins=statistics.median(float(r["steps"]) for r in wins) if wins else "",
            mean_decision_ms=statistics.mean(float(r["decision_ms"]) for r in rows),
            mean_generated_per_move=statistics.mean(float(r["generated_per_move"]) for r in rows)))
    csv_save(folder / "summary.csv", result)


def full_run(episodes):
    folder=ROOT/"mo_rong/ket_qua_ba_ma_61"/datetime.now().strftime("%Y%m%d_%H%M%S")
    (folder/"maps").mkdir(parents=True)
    data=json.loads((HERE/"map_61.json").read_text())
    assert data["width"]==data["height"]==61
    name="maze_61x61_seed113.json";dump(folder/"maps"/name,data)
    dump(folder/"maps/manifest.json",[dict(file=name,split="scenario")])
    sources=[ROOT/"project1/search/search.py",ROOT/"project 2/multiAgents.py",
        ROOT/"project 3/qlearningAgents.py",ROOT/"project 5/models.py",
        ROOT/"project 5/train.py",ROOT/"project 5/losses.py"]
    sources += [HERE/n for n in ("scenario.py","experiment.py","static_search.py","ablation.py","test_scenario.py","verify.py")]
    metadata=dict(status="running",scenario="one fixed known 61x61 map; three random ghosts",
        ghosts=3,size=61,map_seed=113,action_noise=0,spawn_path_distances=[28,70,112],
        spawn_rule="20%, 50%, 80% of unweighted BFS route; rounded down, distinct interior cells",
        episodes_per_seed=episodes,training_seeds=[17,29,43],environment_seeds=list(ENV_SEEDS),
        features=9,progress_reward=3,gamma=.9,alpha_tabular=.3,alpha_approx=.03,
        curriculum="first quarter starts at BFS distance 12..30; later uniform distance>=12, every third episode uses task start",
        evaluation="same known map and goal; held-out ghost seeds; no unseen-map generalization claim",
        static_repeats=10,memory_repeats=3,python=sys.version,platform=platform.platform(),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        map_sha256={name:hashlib.sha256((folder/"maps"/name).read_bytes()).hexdigest()})
    dump(folder/"metadata.json",metadata);dump(HERE/"protocol.json",metadata)
    print("RUN",folder,flush=True)
    for stage in ("vision","search","dynamic","rl","static","baseline"):
        print("STAGE",stage,flush=True)
        target={"static":"static_search.py","baseline":"ablation.py"}.get(stage,"experiment.py")
        args=[sys.executable,"-B","-u",str(HERE/target)]
        if target=="experiment.py":args+=[stage,"--episodes",str(episodes)]
        args += ["--folder",str(folder)]
        with (folder/f"{stage}.log").open("w",encoding="utf-8") as log:
            subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
    summarize(folder)
    metadata["status"]="complete";dump(folder/"metadata.json",metadata)
    subprocess.run([sys.executable,"-B","-u",str(HERE/"verify.py"),"--folder",str(folder)],check=True)
    (HERE/"current_run.txt").write_text(str(folder.relative_to(ROOT)),encoding="utf-8")
    print("COMPLETED",folder,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", "vision", "search", "dynamic", "rl", "summary"))
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--episodes", type=int, default=4000)
    args = parser.parse_args()
    if args.stage == "all":
        full_run(args.episodes)
    else:
        assert args.folder and args.folder.is_dir()
        {"vision":vision, "search":search_perception, "dynamic":dynamic,
         "rl":lambda f:reinforcement(f,args.episodes), "summary":summarize}[args.stage](args.folder)
