"""P1 benchmark on the FINAL maps: timing and memory measured separately."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import random
import sys
import time
import tracemalloc
from scenario import load_worlds
from experiment import csv_save,dump

ROOT=Path(__file__).resolve().parents[2]


def run(folder):
    sys.path.insert(0,str(ROOT/"mo_rong"))
    import run as original
    rows,memory_rows=[],[]
    for w in load_worlds(folder):
        seed=int(w.name.split("seed")[1].split(".")[0])
        maze=original.Maze(w.width,w.height,seed,w.terrain,w.queries)
        start,goal=w.queries[0]
        for mode in ("uniform","weighted"):
            optimal=original.reference_distances(maze,start,mode)[goal]
            original.build_landmarks(maze,mode)
            banks,prep_times=[],[]
            for _ in range(10):
                gc.collect();begin=time.perf_counter_ns()
                banks.append(original.build_landmarks(maze,mode))
                prep_times.append((time.perf_counter_ns()-begin)/1e6)
            for algorithm in original.ALGORITHMS:
                original.solve(original.MazeProblem(maze,start,goal,mode),algorithm,banks[0])
            samples={a:[] for a in original.ALGORITHMS}
            for repeat in range(10):
                order=list(original.ALGORITHMS);random.Random(seed*100+repeat).shuffle(order)
                for algorithm in order:
                    problem=original.MazeProblem(maze,start,goal,mode)
                    gc.collect();begin=time.perf_counter_ns()
                    actions=original.solve(problem,algorithm,banks[repeat])
                    elapsed=(time.perf_counter_ns()-begin)/1e6
                    success,cost=original.validate_path(maze,start,goal,mode,actions)
                    assert success
                    if algorithm in ("ucs","astar_manhattan","astar_landmark") or (algorithm=="bfs" and mode=="uniform"):
                        assert cost==optimal
                    prep=prep_times[repeat] if algorithm=="astar_landmark" else 0
                    samples[algorithm].append(dict(size=w.width,seed=seed,query=0,mode=mode,
                        algorithm=algorithm,repeat=repeat+1,success=1,steps=len(actions),cost=cost,
                        optimal_cost=optimal,stretch=cost/optimal,expanded=problem._expanded,
                        search_ms=elapsed,preprocess_ms=prep,total_ms=elapsed+prep))
            for algorithm in original.ALGORITHMS:
                peaks=[]
                for memory_repeat in range(3):
                    gc.collect();tracemalloc.start()
                    bank=original.build_landmarks(maze,mode) if algorithm=="astar_landmark" else None
                    p=original.MazeProblem(maze,start,goal,mode)
                    actions=original.solve(p,algorithm,bank)
                    peak=tracemalloc.get_traced_memory()[1]/1024**2;tracemalloc.stop();peaks.append(peak)
                    memory_rows.append(dict(size=w.width,seed=seed,mode=mode,algorithm=algorithm,repeat=memory_repeat+1,peak_mib=peak))
                    del p,actions,bank
                import statistics
                for r in samples[algorithm]:r["peak_mib"]=statistics.median(peaks);rows.append(r)

        print("STATIC",w.name,flush=True)
    csv_save(folder/"static.csv",rows)
    csv_save(folder/"static_memory.csv",memory_rows)
    csv_save(folder/"static_summary.csv",original.summary_rows(rows))
    sources=[Path(__file__),ROOT/"mo_rong/run.py",ROOT/"project1/search/search.py"]
    dump(folder/"static_metadata.json",dict(status="complete",timed_runs=len(rows),memory_runs=len(memory_rows),
        repeats=10,queries_per_map=1,warmup_runs=1,
        timing_excludes_memory_instrumentation=True,landmark_preprocessing_in_total_and_peak=True,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}))
    print("STATIC COMPLETE:",len(rows),"timed;",len(memory_rows),"memory runs",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--folder",type=Path,required=True)
    run(p.parse_args().folder)
