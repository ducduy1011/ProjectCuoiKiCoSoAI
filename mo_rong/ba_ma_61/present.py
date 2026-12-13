"""Read-only native demo and plots from ONE 61x61 / THREE-ghost run."""
from pathlib import Path
import argparse,csv,json,statistics
ROOT=Path(__file__).resolve().parents[2]
def read(folder,name):return list(csv.DictReader((folder/name).open(encoding='utf-8-sig')))
def wins(rows):return sum(int(r['success']) for r in rows)

def figures(folder):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=ROOT/'anh_chup';out.mkdir(exist_ok=True)
    names=['dfs','bfs','ucs','astar_manhattan','astar_landmark'];labels=['DFS','BFS','UCS','A* Manhattan','A* Landmark']
    data=[r for r in read(folder,'static_summary.csv') if r['mode']=='weighted'];lookup={r['algorithm']:r for r in data}
    fig,axes=plt.subplots(1,3,figsize=(13,4.4),layout='constrained')
    for ax,field,title in zip(axes,['expanded','total_ms','stretch'],['Expanded states','Total ms incl. preprocessing','True cost / optimum']):
        values=[float(lookup[n][field]) for n in names];ax.barh(labels,values,color=['#888','#bc8056','#4677a9','#41a37a','#8b65a8'])
        for i,v in enumerate(values):ax.text(v,i,f' {v:.3f}' if field!='expanded' else f' {v:.0f}',va='center',fontsize=8)
        ax.set(title=title,xlim=(0,max(values)*1.25));ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    fig.suptitle('P1 | One frozen 61 x 61 weighted maze | median of 10 timing repeats')
    fig.savefig(out/'mr3_tim_kiem.png',dpi=170);plt.close(fig)
    data=read(folder,'dynamic.csv');controllers=['P1_fixed_route','Minimax','AlphaBeta','Expectimax']
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
    values=[100*wins([r for r in data if r['controller']==n])/50 for n in controllers]
    axes[0].bar(controllers,values,color=['#888','#4677a9','#41a37a','#d39144'])
    for i,v in enumerate(values):axes[0].text(i,v+1,f'{int(v/2)}/50',ha='center')
    axes[0].set(title='Three random ghosts | depth 2 | 50 common seeds',ylabel='Success (%)',ylim=(0,110))
    names=controllers[1:];values=[statistics.mean(float(r['generated_per_move']) for r in data if r['controller']==n) for n in names]
    axes[1].bar(names,values,color=['#4677a9','#41a37a','#d39144'])
    for i,v in enumerate(values):axes[1].text(i,v,f'{v:.1f}',ha='center',va='bottom')
    axes[1].set(title='Actual generated successors / decision',ylim=(0,max(values)*1.15))
    fig.savefig(out/'mr3_p2.png',dpi=170);plt.close(fig)
    rl=read(folder,'rl_testing.csv');train=read(folder,'rl_training.csv');baseline=read(folder,'rl_baseline.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
    groups=[('Tabular Q','TabularQ','known_map'),('Approx Q','ApproxQ','known_map'),('Approx Q + vision','ApproxQ','vision')]
    for i,(label,name,split) in enumerate(groups):
        vals=[2*wins([r for r in rl if r['controller']==name and r['split']==split and r['train_seed']==str(seed)]) for seed in (17,29,43)]
        axes[0].bar(i,statistics.mean(vals),color=['#888','#41a37a','#d39144'][i]);axes[0].scatter([i]*3,vals,c='black',s=22,zorder=4)
    axes[0].axhline(2*wins(baseline),ls='--',color='#4677a9',label='BFS guidance, no learning')
    axes[0].set(xticks=range(3),xticklabels=[g[0] for g in groups],ylim=(0,106),ylabel='Test success (%)',title='Same known 61x61 map; held-out ghost episodes')
    axes[0].legend(fontsize=8)
    for name in ('TabularQ','ApproxQ'):
        x=sorted({int(r['episodes']) for r in train});y=[100*statistics.mean(float(r['win_rate']) for r in train if r['controller']==name and int(r['episodes'])==n) for n in x]
        axes[1].plot(x,y,'o-',label=name)
    axes[1].set(title='Training: mean over 3 independent training seeds',xlabel='Episodes per seed',ylabel='Wins in previous 200 episodes (%)',ylim=(0,100));axes[1].legend();axes[1].grid(alpha=.2)
    fig.savefig(out/'mr3_p3.png',dpi=170);plt.close(fig)
    v=json.loads((folder/'vision.json').read_text());examples=np.load(folder/'texture_test.npz')
    fig=plt.figure(figsize=(11,4.4),layout='constrained');gs=fig.add_gridspec(3,6)
    for i in range(9):
        ax=fig.add_subplot(gs[i//3,i%3]);ax.imshow(examples['x'][i].reshape(28,28),cmap='gray',vmin=0,vmax=1);ax.set_title(f'True cost: {(1,5,10)[examples["y"][i]]}',fontsize=9);ax.axis('off')
    ax=fig.add_subplot(gs[:,3:]);c=np.array(v['confusion']);ax.imshow(c,cmap='Blues',vmin=0,vmax=300)
    for i in range(3):
        for j in range(3):ax.text(j,i,str(c[i,j]),ha='center',va='center',color='white' if c[i,j]>150 else 'black',fontsize=14)
    ax.set(xticks=range(3),xticklabels=[1,5,10],yticks=range(3),yticklabels=[1,5,10],xlabel='Predicted cost',ylabel='True cost',title=f'Independent synthetic test: {v["test_accuracy"]:.2%}')
    fig.savefig(out/'mr3_p5.png',dpi=170);plt.close(fig)
    data=read(folder,'perception_planning.csv');names=['true','vision','corrupted_10pct'];label=['True costs','P5 vision','Vision + 10% faults']
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
    values=[float(next(r for r in data if r['observation']==n)['stretch']) for n in names]
    axes[0].bar(label,values,color=['#4677a9','#41a37a','#d39144'])
    for i,v in enumerate(values):axes[0].text(i,v,f'{v:.4f}',ha='center',va='bottom')
    axes[0].set(title='One 61x61 query: actual path cost / static optimum',ylim=(.95,max(values)+.08))
    for i,split in enumerate(['known_map','vision']):
        vals=[2*wins([r for r in rl if r['controller']=='ApproxQ' and r['split']==split and r['train_seed']==str(seed)]) for seed in (17,29,43)]
        axes[1].bar(i,statistics.mean(vals),color=['#41a37a','#d39144'][i]);axes[1].scatter([i]*3,vals,c='black',zorder=4)
    axes[1].set(xticks=[0,1],xticklabels=['True terrain cost','P5 predicted cost'],ylim=(0,106),ylabel='Success (%)',title='Same frozen ApproxQ weights; 3 training seeds')
    fig.savefig(out/'mr3_tich_hop.png',dpi=170);plt.close(fig)
    print('Exported five figures from actual CSV/NPZ data')

def viewer(folder,mode):
    if mode in ('demo','replay','astar'):
        from classic_view import display
        return display(folder,'astar' if mode=='astar' else 'expectimax')
    import tkinter as tk
    root=tk.Tk();root.title('Extension | 61x61 | THREE GHOSTS | Saved actual results');root.geometry('1080x850+20+20')
    box=tk.Text(root,font=('Consolas',11),bg='#101d2c',fg='#edf3fa',wrap='word',padx=16,pady=12);box.pack(fill='both',expand=True)
    v=json.loads((folder/'verification.json').read_text());text='ONE 61 x 61 SCENARIO / THREE RANDOM GHOSTS / ACTUAL RESULTS\nRun: '+folder.name+'\n\n'
    text+='P1: 100 timed runs + 30 separate memory runs; true-cost Dijkstra reference\n'
    for file,label in [('dynamic.csv','P2, depth 2'),('rl_testing.csv','P3, known map, held-out ghost seeds'),('rl_baseline.csv','BFS guidance only')]:
        text+='\n'+label+'\n';data=read(folder,file)
        for name,split in sorted({(r['controller'],r.get('split','')) for r in data}):
            rows=[r for r in data if r['controller']==name and r.get('split','')==split]
            text+=f'  {name:17s} {split:10s} {wins(rows):3d}/{len(rows):3d} wins\n'
    vision=json.loads((folder/'vision.json').read_text());text+=f'\nP5: independent synthetic test {vision["test_accuracy"]:.2%}; 3 planning conditions\n'
    text+='\nVerification: '+v['status']+'\n'+'\n'.join('PASS: '+x for x in v['checks'])
    text+='\n\nRead-only CSV/JSON viewer, not an autograder console.';box.insert('1.0',text);box.configure(state='disabled');root.mainloop()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('figures','viewer','demo','replay','astar'));p.add_argument('--folder',type=Path,required=True)
    a=p.parse_args();figures(a.folder) if a.mode=='figures' else viewer(a.folder,a.mode)
