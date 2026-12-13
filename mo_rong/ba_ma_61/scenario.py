"""Small shared grid environment; Berkeley agents are imported only by workers."""
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
import heapq
import json
import math
import random
import time

MOVES = (("North", (0, 1)), ("South", (0, -1)),
         ("East", (1, 0)), ("West", (-1, 0)))
COSTS = (1, 5, 10)


class World:
    def __init__(self, data, name, observed=None):
        self.name = name
        self.width, self.height = data["width"], data["height"]
        self.terrain = data["terrain"]
        self.cells = {(x, self.height - 1 - y): c
                      for y, row in enumerate(self.terrain)
                      for x, c in enumerate(row) if c}
        self.queries = [(tuple(s), tuple(g)) for s, g in data["queries"]]
        self.observed = self.cells if observed is None else {
            (x, self.height - 1 - y): c for y, row in enumerate(observed)
            for x, c in enumerate(row) if c}
        assert self.cells.keys() == self.observed.keys()
        self.generated = 0
        self._distances = {}

    def neighbors(self, position, stop=False):
        x, y = position
        actions = [(a, (x + dx, y + dy)) for a, (dx, dy) in MOVES
                   if (x + dx, y + dy) in self.cells]
        return actions + ([("Stop", position)] if stop else [])

    def move(self, position, action):
        return dict(self.neighbors(position, True))[action]

    def cost(self, position, neighbor, observed=False):
        cells = self.observed if observed else self.cells
        return 1 if position == neighbor else max(cells[position], cells[neighbor])

    def distances(self, goal):
        """Wall-aware, UNWEIGHTED navigation feature, available to all controllers."""
        if goal not in self._distances:
            values, queue = {goal: 0}, deque([goal])
            while queue:
                position = queue.popleft()
                for _, neighbor in self.neighbors(position):
                    if neighbor not in values:
                        values[neighbor] = values[position] + 1
                        queue.append(neighbor)
            assert len(values) == len(self.cells)
            self._distances[goal] = values
        return self._distances[goal]

    def optimal(self, start, goal):
        distances, queue = {start: 0}, [(0, start)]
        while queue:
            value, position = heapq.heappop(queue)
            if value != distances[position]:
                continue
            if position == goal:
                return value
            for _, neighbor in self.neighbors(position):
                candidate = value + self.cost(position, neighbor)
                if candidate < distances.get(neighbor, math.inf):
                    distances[neighbor] = candidate
                    heapq.heappush(queue, (candidate, neighbor))
        raise ValueError("Disconnected map")


@dataclass(frozen=True)
class State:
    world: World
    position: tuple
    ghosts: tuple
    goal: tuple
    terminal: str = ""
    spent: float = field(default=0, compare=False)
    moves: int = field(default=0, compare=False)

    def getNumAgents(self):
        return 1 + len(self.ghosts)

    def isWin(self):
        return self.terminal == "win"

    def isLose(self):
        return self.terminal in ("death", "timeout")

    def getLegalActions(self, agentIndex=0):
        if self.terminal:
            return []
        position = self.position if agentIndex == 0 else self.ghosts[agentIndex-1]
        return [a for a, _ in self.world.neighbors(position, agentIndex == 0)]

    def pacman_move(self, action):
        neighbor = self.world.move(self.position, action)
        outcome = "death" if neighbor in self.ghosts else (
            "win" if neighbor == self.goal else "")
        return replace(self, position=neighbor, terminal=outcome,
                       spent=self.spent + self.world.cost(self.position, neighbor),
                       moves=self.moves + 1)

    def ghost_move(self, agentIndex, action):
        assert 1 <= agentIndex <= len(self.ghosts)
        neighbor = self.world.move(self.ghosts[agentIndex-1], action)
        positions=list(self.ghosts);positions[agentIndex-1]=neighbor
        return replace(self, ghosts=tuple(positions),
                       terminal="death" if neighbor == self.position else "")

    def generateSuccessor(self, agentIndex, action):
        assert action in self.getLegalActions(agentIndex)
        self.world.generated += 1
        return self.pacman_move(action) if agentIndex == 0 else self.ghost_move(agentIndex,action)

    def getScore(self):
        """Same leaf evaluation for all three Project 2 agents."""
        distance = self.world.distances(self.goal)[self.position]
        risk = sum(1/(abs(self.position[0]-g[0])+abs(self.position[1]-g[1])+.5) for g in self.ghosts)
        return (-0.1 * self.spent - 1.5 * distance - 7 * risk
                + 1000 * self.isWin() - 1000 * self.isLose())


def initial_state(world, start, goal):
    distances = world.distances(goal)
    path, position = [start], start
    while position != goal:
        position = min((n for _, n in world.neighbors(position)),
                       key=lambda n: distances[n])
        path.append(position)
    assert len(path)>=5,"Need three distinct ghost positions outside start/goal"
    # Spread ghosts across the route, independent of controller outcomes.
    # On the fixed 140-step task this gives offsets 28, 70, 112.
    length=len(path)-1
    targets=(length//5,length//2,4*length//5)
    indices=[]
    for i,target in enumerate(targets):
        lower=1 if not indices else indices[-1]+1
        indices.append(max(lower,min(target,length-3+i)))
    ghosts=tuple(path[i] for i in indices)
    assert len(set(ghosts))==3 and start not in ghosts and goal not in ghosts
    return State(world, start, ghosts, goal)


def transition(state, action, ghost_rng, noise_rng, noise):
    actions = state.getLegalActions()
    assert action in actions
    if noise_rng.random() < noise:
        alternatives = [a for a in actions if a != action]
        if alternatives:
            action = noise_rng.choice(alternatives)
    result = state.pacman_move(action)
    for agentIndex in range(1,result.getNumAgents()):
        if result.terminal:break
        result = result.ghost_move(agentIndex,ghost_rng.choice(result.getLegalActions(agentIndex)))
    return result


def reward(before, after):
    progress = (before.world.distances(before.goal)[before.position]
                - after.world.distances(after.goal)[after.position])
    return (-0.1 * (after.spent - before.spent) + 3 * progress
            + 20 * after.isWin() - 40 * (after.terminal == "death")
            - 10 * (after.terminal == "timeout"))


def episode(initial, choose, seed, noise=0, cap=None, update=None, trace=False):
    state = initial
    cap = cap or min(800, max(80, 3 * state.world.distances(state.goal)[state.position] + 20))
    ghost_rng, noise_rng = random.Random(seed), random.Random(seed + 100000)
    total_reward = elapsed = generated = maximum_ms = 0
    route = []
    for turn in range(cap):
        before = state.world.generated
        begin = time.perf_counter_ns()
        action = choose(state)
        duration = (time.perf_counter_ns() - begin) / 1e6
        elapsed += duration
        maximum_ms = max(maximum_ms, duration)
        generated += state.world.generated - before
        next_state = transition(state, action, ghost_rng, noise_rng, noise)
        if not next_state.terminal and turn + 1 == cap:
            next_state = replace(next_state, terminal="timeout")
        r = reward(state, next_state)
        if update:
            update(state, action, next_state, r)
        total_reward += r
        if trace:
            route.append(dict(pacman=state.position, ghosts=state.ghosts,
                              action=action, next_pacman=next_state.position,
                              next_ghosts=next_state.ghosts,outcome=next_state.terminal))
        state = next_state
        if state.terminal:
            break
    result = dict(outcome=state.terminal, success=int(state.isWin()), steps=state.moves,
                  cost=state.spent, reward=total_reward, decision_ms=elapsed / state.moves,
                  max_decision_ms=maximum_ms, generated=generated,
                  generated_per_move=generated / state.moves)
    if state.isWin():
        result["cost_over_static_opt"] = state.spent / state.world.optimal(initial.position, initial.goal)
    else:
        result["cost_over_static_opt"] = ""
    return (result, route) if trace else result


def load_worlds(folder, split="test", vision=False):
    manifest = json.loads((Path(folder) / "maps/manifest.json").read_text(encoding="utf-8"))
    predicted = (json.loads((Path(folder) / "vision_maps.json").read_text(encoding="utf-8"))
                 if vision else {})
    result = []
    for item in manifest:
        if item["split"] == split or item["split"] == "scenario":
            data = json.loads((Path(folder) / "maps" / item["file"]).read_text(encoding="utf-8"))
            result.append(World(data, item["file"], predicted.get(item["file"])))
    return result


def risk_features(state,action):
    """Nine shared features; all three ghosts contribute to capture risk."""
    w=state.world;n=w.move(state.position,action);d=w.distances(state.goal)
    probabilities=[]
    for ghost in state.ghosts:
        neighbors=[p for _,p in w.neighbors(ghost)]
        probabilities.append(sum(p==n for p in neighbors)/len(neighbors))
    return dict(bias=1.,progress=d[state.position]-d[n],
        terrain=w.cost(state.position,n,observed=True)/10,
        collision=float(n in state.ghosts),risk_sum=sum(probabilities),
        risk_max=max(probabilities),risk_union=1-math.prod(1-p for p in probabilities),
        goal=float(n==state.goal),stop=float(action=="Stop"))
