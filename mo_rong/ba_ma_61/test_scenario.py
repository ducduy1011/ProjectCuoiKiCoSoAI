"""Known-answer fixtures and isolated checks of the actual Berkeley agents."""
from dataclasses import replace
from pathlib import Path
import random
import subprocess
import sys
import unittest

from scenario import State, World, episode, initial_state, transition
from experiment import texture_data

ROOT = Path(__file__).resolve().parents[2]


class Checks(unittest.TestCase):
    def setUp(self):
        grid = [[0] * 9] + [[0] + [1] * 7 + [0] for _ in range(5)] + [[0] * 9]
        self.world = World(dict(width=9, height=7, terrain=grid,
                               queries=[[[1, 1], [7, 5]]]), "fixture")

    def isolated(self, project, source):
        prefix = f"import sys;sys.path.insert(0,{str(ROOT / project)!r});"
        result = subprocess.run([sys.executable, "-B", "-c", prefix + source],
            cwd=Path(__file__).parent, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_known_cost_and_navigation(self):
        self.assertEqual(self.world.optimal((1, 1), (7, 5)), 10)
        self.assertEqual(self.world.distances((7, 5))[(1, 1)], 10)
        s = initial_state(self.world, (1, 1), (7, 5))
        self.assertNotIn(s.position, s.ghosts)
        self.assertEqual(s.getNumAgents(),4)

    def test_collision_and_goal_terminal(self):
        s = State(self.world, (1, 1), ((6,5),(2,1)), (7, 5))
        self.assertTrue(s.pacman_move("East").isLose())
        s = State(self.world, (6, 5), ((1,1),(2,2)), (7, 5))
        self.assertTrue(s.pacman_move("East").isWin())
        self.assertEqual(s.pacman_move("East").getLegalActions(1), [])
        self.assertEqual(s, replace(s, spent=99, moves=5))

    def test_reproducible_transitions_and_action_noise(self):
        s = State(self.world, (1, 1), ((6,5),(5,4)), (7, 5))
        a = transition(s, "East", random.Random(5), random.Random(9), .1)
        b = transition(s, "East", random.Random(5), random.Random(9), .1)
        self.assertEqual(a, b)
        changed = transition(s, "East", random.Random(5), random.Random(9), 1)
        self.assertNotEqual(changed.position, (2, 1))

    def test_second_ghost_turn_and_early_stop(self):
        s=State(self.world,(1,1),((1,2),(7,5)),(6,5))
        moved=s.generateSuccessor(2,"West")
        self.assertEqual(moved.ghosts,((1,2),(6,5)))
        self.assertEqual(moved.position,s.position)
        class South:
            calls=0
            def choice(self,actions):
                self.calls+=1
                assert "South" in actions
                return "South"
        rng=South()
        end=transition(s,"Stop",rng,random.Random(0),0)
        self.assertTrue(end.isLose())
        self.assertEqual(end.ghosts[1],s.ghosts[1])
        self.assertEqual(rng.calls,1)

    def test_three_ghost_initial_positions(self):
        s=initial_state(self.world,(1,1),(7,5))
        self.assertEqual(len(set(s.ghosts)),3)
        self.assertNotIn(s.goal,s.ghosts)
        self.assertEqual(s.getLegalActions(2),[a for a,_ in self.world.neighbors(s.ghosts[1])])

    def test_fixed_map_ghost_spacing(self):
        import json
        data=json.loads((Path(__file__).parent/'map_61.json').read_text())
        world=World(data,'fixed')
        start,goal=world.queries[0]
        s=initial_state(world,start,goal)
        self.assertEqual([world.distances(start)[g] for g in s.ghosts],[28,70,112])
        self.assertGreaterEqual(min(world.distances(a)[b]
            for i,a in enumerate(s.ghosts) for b in s.ghosts[i+1:]),42)

    def test_third_ghost_collision_and_risk(self):
        from scenario import risk_features
        s=State(self.world,(1,1),((6,5),(5,5),(2,2)),(7,5))
        f=risk_features(s,"East")
        self.assertEqual(len(f),9)
        self.assertGreater(f["risk_union"],0)
        moved=s.generateSuccessor(3,"South")
        self.assertEqual(moved.ghosts[2],(2,1))
        self.assertTrue(moved.pacman_move("East").isLose())

    def test_texture_split_and_shape(self):
        import numpy as np
        a, y = texture_data(5, 101)
        b, _ = texture_data(5, 202)
        self.assertEqual(a.shape, (15, 784))
        self.assertEqual(np.bincount(y).tolist(), [5, 5, 5])
        self.assertTrue(np.all((a >= 0) & (a <= 1)))
        self.assertFalse(np.array_equal(a, b))

    def test_actual_p2_agents_and_pruning(self):
        self.isolated("project 2", """
from scenario import State,World
from multiAgents import MinimaxAgent,AlphaBetaAgent,ExpectimaxAgent
g=[[0]*7]+[[0]+[1]*5+[0] for _ in range(5)]+[[0]*7]
w=World(dict(width=7,height=7,terrain=g,queries=[[[1,1],[5,5]]]),'fixture')
s=State(w,(1,1),((3,3),(4,4),(5,3)),(5,5))
a=MinimaxAgent(depth='2').getAction(s);n=w.generated;w.generated=0
b=AlphaBetaAgent(depth='2').getAction(s);m=w.generated
assert a==b and m<=n,(a,b,m,n)
assert ExpectimaxAgent(depth='2').getAction(s) in s.getLegalActions()
# Independent reference completes BOTH ghost turns before increasing depth.
def value(t,i,depth,chance):
    if t.isWin() or t.isLose() or depth==1:return t.getScore()
    next_i=(i+1)%4;next_depth=depth+(next_i==0)
    values=[value(t.generateSuccessor(i,a),next_i,next_depth,chance) for a in t.getLegalActions(i)]
    return max(values) if i==0 else (sum(values)/len(values) if chance else min(values))
for cls,chance in ((MinimaxAgent,False),(AlphaBetaAgent,False),(ExpectimaxAgent,True)):
    values={a:value(s.generateSuccessor(0,a),1,0,chance) for a in s.getLegalActions()}
    chosen=cls(depth='1').getAction(s)
    assert abs(values[chosen]-max(values.values()))<1e-9,(cls.__name__,values,chosen)
""")

    def test_actual_p3_unseen_actions_and_terminal_td(self):
        self.isolated("project 3", """
from qlearningAgents import QLearningAgent,ApproximateQAgent
q=QLearningAgent(actionFn=lambda s:[] if s=='end' else ['a','b'],alpha=.5,gamma=.9,epsilon=0)
q.update('s','a','end',-2)
assert q.getQValue('s','a')==-1 and q.getPolicy('s')=='b'
a=ApproximateQAgent(actionFn=lambda s:[] if s=='end' else ['a'],alpha=.5,gamma=.9,epsilon=0)
a.update('s','a','end',2)
assert a.getQValue('s','a')==1
""")


if __name__ == "__main__":
    unittest.main(verbosity=2)
