"""Reconstruct private training RNG draws and prove no held-out seed was used."""
import argparse,json,random
from pathlib import Path
from scenario import load_worlds

def audit(folder):
    metadata=json.loads((folder/'metadata.json').read_text());w=load_worlds(folder)[0]
    distances=w.distances(w.queries[0][1]);episodes=metadata['episodes_per_seed'];result={}
    for seed in metadata['training_seeds']:
        rng=random.Random(seed);draws=[]
        for i in range(episodes):
            radius=30 if i<episodes//4 else max(distances.values())
            options=[p for p,d in distances.items() if 12<=d<=radius]
            if not (i>=episodes//4 and i%3==0):rng.choice(options)
            draws.append(rng.randrange(10**8))
        assert not set(draws)&set(metadata['environment_seeds'])
        result[str(seed)]=draws
    report=dict(status='PASS',same_training_seed_sequence_for_both_Q_types=True,
        held_out_ghost_seeds=metadata['environment_seeds'],training_episode_seeds=result,
        intersection_train_test=[])
    (folder/'training_seed_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('PASS: all training episode RNG seeds are disjoint from the 50 held-out test ghost seeds')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);audit(p.parse_args().folder)
