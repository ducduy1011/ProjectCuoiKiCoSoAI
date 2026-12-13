"""Reconstruct the actual P1 A* expansion order for the Pacman display."""
import argparse
import csv
import json
from pathlib import Path
import sys
from scenario import load_worlds


def compute(folder,map_name="maze_61x61_seed113.json"):
    world=next(w for w in load_worlds(folder) if w.name==map_name)
    start,goal=world.queries[0]
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"project1/search"))
    import search
    class Problem:
        def __init__(self):self.expanded=[]
        def getStartState(self):return start
        def isGoalState(self,p):return p==goal
        def getSuccessors(self,p):
            self.expanded.append(p)
            return [(n,a,world.cost(p,n)) for a,n in world.neighbors(p)]
        def getCostOfActions(self,actions):
            p,c=start,0
            for a in actions:
                n=world.move(p,a);c+=world.cost(p,n);p=n
            return c
    problem=Problem()
    actions=search.aStarSearch(problem,lambda p,_:abs(p[0]-goal[0])+abs(p[1]-goal[1]))
    cost=problem.getCostOfActions(actions)
    with (folder/"perception_planning.csv").open(encoding="utf-8-sig") as stream:
        recorded=next(r for r in csv.DictReader(stream) if r["map"]==world.name and r["observation"]=="true")
    assert cost==int(recorded["actual_cost"])
    assert len(actions)==int(recorded["steps"])
    assert len(problem.expanded)==int(recorded["expanded"])
    assert actions==json.loads((folder/"p1_plans.json").read_text())[world.name]
    return dict(map=world.name,algorithm="P1 A* Manhattan weighted",actions=actions,
                cost=cost,expanded=problem.expanded,expanded_count=len(problem.expanded),
                matches_frozen_result=True,overlay="Actual getSuccessors call order; Berkeley red gradient")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--folder",type=Path,required=True)
    parser.add_argument("--map",default="maze_61x61_seed113.json")
    args=parser.parse_args();print(json.dumps(compute(args.folder,args.map)))
