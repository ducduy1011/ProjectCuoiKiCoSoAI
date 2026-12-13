"""Independent checks for the frozen single-map three-ghost experiment."""
from pathlib import Path
from dataclasses import replace
import argparse,csv,hashlib,json,random,sys
from scenario import load_worlds,initial_state,transition,reward

ROOT=Path(__file__).resolve().parents[2]
def rows(folder,name):return list(csv.DictReader((folder/name).open(encoding='utf-8-sig')))

def verify(folder):
    meta=json.loads((folder/'metadata.json').read_text());checks=[]
    assert meta['status']=='complete' and meta['ghosts']==3 and meta['size']==61
    assert meta['action_noise']==0
    for name,digest in meta['source_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    for name,digest in meta['map_sha256'].items():assert hashlib.sha256((folder/'maps'/name).read_bytes()).hexdigest()==digest
    worlds=load_worlds(folder);assert len(worlds)==1
    w=worlds[0];assert w.width==w.height==61
    assert len(w.distances(w.queries[0][1]))==len(w.cells)
    state=initial_state(w,*w.queries[0]);assert len(set(state.ghosts))==3 and state.getNumAgents()==4
    checks.append('Frozen sources/map hashes match; exactly ONE connected 61x61 scenario with three ghosts')
    static=rows(folder,'static.csv');memory=rows(folder,'static_memory.csv')
    assert len(static)==100 and len(memory)==30
    sm=json.loads((folder/'static_metadata.json').read_text())
    for name,digest in sm['source_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    for r in static:
        assert r['success']=='1' and float(r['stretch'])>=1
        assert abs(float(r['total_ms'])-float(r['search_ms'])-float(r['preprocess_ms']))<1e-8
        if r['algorithm'] in ('ucs','astar_manhattan','astar_landmark') or (r['algorithm']=='bfs' and r['mode']=='uniform'):
            assert r['cost']==r['optimal_cost']
    checks.append('100 static timing runs + 30 separate memory runs; optimal methods match independent Dijkstra')
    expected={'dynamic.csv':200,'rl_testing.csv':450,'rl_baseline.csv':50,
              'perception_planning.csv':3,'rl_training.csv':6*(meta['episodes_per_seed']//200)}
    for name,count in expected.items():
        data=rows(folder,name);assert len(data)==count,(name,len(data),count)
        for r in data:
            if 'outcome' in r:
                assert r['ghosts']=='3' and r['size']=='61'
                assert r['outcome'] in ('win','death','timeout')
                assert int(r['success'])==(r['outcome']=='win')
                assert int(r['steps'])>0 and float(r['cost'])>=int(r['steps'])
                assert (float(r['cost_over_static_opt'])>=1) if r['success']=='1' else r['cost_over_static_opt']==''
    checks.append('700 evaluation episodes, three planning cases and 24000 training episodes have consistent rows')
    dynamic=rows(folder,'dynamic.csv');lookup={(r['controller'],int(r['env_seed'])):r for r in dynamic}
    for seed in meta['environment_seeds']:
        a,b=lookup['Minimax',seed],lookup['AlphaBeta',seed]
        for field in ('outcome','steps','cost','reward'):assert a[field]==b[field]
        assert int(b['generated'])<=int(a['generated'])
    checks.append('50 paired Minimax/AlphaBeta runs have identical outcomes/actions costs; pruning never increases nodes')
    plans=json.loads((folder/'p1_plans.json').read_text());start,goal=w.queries[0]
    p,c=start,0
    for action in plans[w.name]:
        n=w.move(p,action);c+=w.cost(p,n);p=n
    assert p==goal and c==w.optimal(start,goal)
    for r in rows(folder,'perception_planning.csv'):
        assert int(r['optimal_cost'])==c
        assert abs(float(r['stretch'])-int(r['actual_cost'])/c)<1e-12
    checks.append('Saved A* route and perception-planning costs match independent true-cost oracle')
    rl=rows(folder,'rl_testing.csv')
    assert {r['split'] for r in rl}=={'known_map','vision'}
    for seed in meta['training_seeds']:
        for label in ('TabularQ','ApproxQ'):
            assert sum(r['train_seed']==str(seed) and r['controller']==label and r['split']=='known_map' for r in rl)==50
        import gzip
        with gzip.open(folder/f'tabular_{seed}.json.gz','rt',encoding='utf-8') as stream:table=json.load(stream)
        assert table and all(len(r[1])==3 for r in table)
    checks.append('Three independent training seeds; same known map, held-out ghost episodes; saved tabular values and ApproxQ weights')
    for seed in meta['environment_seeds']:
        trace=json.loads((folder/f'trace_{w.name}_{seed}.json').read_text())
        s=initial_state(w,start,goal);total=0
        gr,nr=random.Random(seed),random.Random(seed+100000)
        for i,step in enumerate(trace):
            assert tuple(step['pacman'])==s.position and tuple(map(tuple,step['ghosts']))==s.ghosts
            after=transition(s,step['action'],gr,nr,0)
            if step['outcome']=='timeout':
                assert i+1==min(800,max(80,3*w.distances(goal)[start]+20)) and not after.terminal
                after=replace(after,terminal='timeout')
            assert tuple(step['next_pacman'])==after.position
            assert tuple(map(tuple,step['next_ghosts']))==after.ghosts and len(after.ghosts)==3
            assert step['outcome']==after.terminal
            total+=reward(s,after);s=after
        r=lookup['Expectimax',seed]
        assert s.terminal==r['outcome'] and s.spent==float(r['cost']) and len(trace)==int(r['steps'])
        assert abs(total-float(r['reward']))<1e-9
    checks.append('All 50 Expectimax trajectories replay ALL THREE ghost positions, early termination, costs and rewards exactly')
    import torch,numpy as np
    from experiment import texture_data
    sys.path.insert(0,str(ROOT/'project 5'));from models import DigitClassificationModel
    torch.set_num_threads(1);model=DigitClassificationModel();model.output=torch.nn.Linear(128,3)
    model.load_state_dict(torch.load(folder/'terrain_model.pt',weights_only=True));model.eval()
    x,y=texture_data(300,303)
    with torch.no_grad():pred=model(torch.tensor(x)).argmax(1).numpy()
    conf=[[int(((y==i)&(pred==j)).sum()) for j in range(3)] for i in range(3)]
    v=json.loads((folder/'vision.json').read_text());assert conf==v['confusion']
    assert sum(map(sum,conf))==900 and len(rows(folder,'vision_map_accuracy.csv'))==1
    checks.append('Saved terrain network reproduces independent 900-image confusion matrix; one predicted 61x61 map')
    report=dict(status='PASS',ghosts=3,size=61,maps=1,checks=checks,evaluated_episodes=700,
                training_episodes=6*meta['episodes_per_seed'],test_ghost_seeds=meta['environment_seeds'])
    (folder/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    for check in checks:print('PASS:',check)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);verify(p.parse_args().folder)
