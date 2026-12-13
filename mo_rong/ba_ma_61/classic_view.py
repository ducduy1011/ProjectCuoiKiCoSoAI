"""Actual A* search / Expectimax replay in the original Berkeley graphics.

Educational renderer attribution: https://inst.eecs.berkeley.edu/~cs188/sp26/projects/proj2/
All original renderer licenses remain intact in project 2 source files.
Draw wall geometry at native grid size before scaling fixed-pixel arc offsets.
"""
import csv
import json
from pathlib import Path
import subprocess
import sys
from scenario import load_worlds


def display(folder,mode="expectimax"):
    import tkinter as tk
    folder=Path(folder)
    with (folder/"dynamic.csv").open(encoding="utf-8-sig") as stream:
        candidates=[r for r in csv.DictReader(stream) if r["size"]=="61" and r["controller"]=="Expectimax"]
    # Deterministic illustrative episode selection; aggregate rates use ALL rows.
    row=candidates[0]  # first predeclared environment seed, no cherry-picking
    map_name="maze_61x61_seed113.json" if mode=="astar" else row["map"]
    world=next(w for w in load_worlds(folder) if w.name==map_name)
    start,goal=world.queries[0]
    process=subprocess.run([sys.executable,"-B",str(Path(__file__).with_name("search_overlay.py")),
                            "--folder",str(folder),"--map",world.name],capture_output=True,text=True,check=True)
    overlay=json.loads(process.stdout)
    (folder/f"astar_display_{world.name}").write_text(json.dumps(overlay,indent=2),encoding="utf-8")
    trace=[] if mode=="astar" else json.loads((folder/f"trace_{world.name}_{row['env_seed']}.json").read_text())
    if mode=="astar":
        actions=overlay["actions"]
        positions=[start]
        for a in actions:positions.append(world.move(positions[-1],a))
        name="A* Manhattan weighted"
    else:
        actions=[t["action"] for t in trace]
        positions=[start]+[tuple(t["next_pacman"]) for t in trace]
        name="Expectimax depth=2 | 3 ma"
    costs=[0]
    for i,action in enumerate(actions):
        assert world.move(positions[i],action)==positions[i+1]
        costs.append(costs[-1]+world.cost(positions[i],positions[i+1]))
    if mode=="astar" or row["success"]=="1":assert positions[-1]==goal
    if mode=="expectimax":
        assert len(actions)==int(row["steps"]) and costs[-1]==float(row["cost"])

    # P1 search runs in its worker; this viewer process imports only P2 graphics.
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"project 2"))
    import graphicsDisplay as gd
    import graphicsUtils as gu
    import layout
    from pacman import GameState
    from game import Configuration,Directions,Actions
    gd.GHOST_COLORS[1]=gd.formatColor(.9,0,0)
    gd.GHOST_COLORS[2]=gd.formatColor(0,.3,.95)
    gd.GHOST_COLORS[3]=gd.formatColor(0,.85,.3)

    factor=.38
    class NativeGeometry(gd.PacmanGraphics):
        def make_window(self,width,height):
            gu.begin_graphics((width+1)*30*factor,(height+1)*30*factor+gd.INFO_PANE_HEIGHT,
                              gd.BACKGROUND_COLOR,"Mở rộng Pacman")
            gu._root_window.withdraw()
    chars=[["%" if not c else " " for c in line] for line in world.terrain]
    def put(p,ch):chars[world.height-1-p[1]][p[0]]=ch
    put(goal,".");put(start,"P")
    if mode=="expectimax":
        for ghost in trace[0]["ghosts"]:put(tuple(ghost),"G")
    game=GameState();game.initialize(layout.Layout(["".join(r) for r in chars]),3 if mode=="expectimax" else 0)
    # Layout sorts positions; restore identities to the recorded ghost order.
    if mode=="expectimax":
        for i,g in enumerate(trace[0]["ghosts"],1):
            game.data.agentStates[i].configuration=Configuration(tuple(g),Directions.STOP)
    game_states=[game]
    if mode=="astar":
        for a in actions:game_states.append(game_states[-1].generateSuccessor(0,a))
        assert game_states[-1].isWin()
    renderer=NativeGeometry(zoom=1,frameTime=0);renderer.initialize(game.data)
    renderer.drawExpandedCells([tuple(p) for p in overlay["expanded"]])
    root=gu._root_window;canvas=gu._canvas
    canvas.configure(bg="black",highlightthickness=0)
    canvas.scale("all",0,0,factor,factor)
    for item in canvas.find_all():
        if canvas.type(item) in ("line","arc","polygon","oval","rectangle"):
            canvas.itemconfigure(item,width=max(.65,float(canvas.itemcget(item,"width"))*factor))
    renderer.gridSize=30*factor;renderer.infoPane.gridSize=renderer.gridSize
    root.geometry("+35+20")
    footer=tk.Frame(root,bg="black");footer.pack(fill="x")
    status=tk.Label(footer,bg="black",fg="white",font=("Consolas",10));status.pack(fill="x",padx=4)
    tk.Label(footer,text="Đỏ → xám: vùng A* tĩnh tham chiếu; Pacman vàng, ba ma đỏ, xanh dương và xanh lá" if mode=="expectimax" else
             "Đỏ → xám: các ô A* đã mở rộng (thứ tự thật); không có ma ở phép thử tĩnh",
             bg="black",fg="#c9c9c9",font=("Segoe UI",9)).pack(fill="x")
    buttons=tk.Frame(footer,bg="#171717");buttons.pack(fill="x")
    state={"index":0 if mode=="expectimax" else len(actions),"playing":False,"pending":None}

    def render(index):
        index=max(0,min(len(actions),index));state["index"]=index
        direction=Directions.EAST if index==0 else actions[index-1]
        if direction==Directions.STOP:direction=Directions.EAST
        pacman=game.data.agentStates[0].copy();pacman.configuration=Configuration(positions[index],direction)
        renderer.movePacman(positions[index],direction,renderer.agentImages[0][1])
        renderer.agentImages[0]=(pacman,renderer.agentImages[0][1])
        if mode=="expectimax":
            for ghost_id in (1,2,3):
                g=tuple(trace[0]["ghosts"][ghost_id-1]) if index==0 else tuple(trace[index-1]["next_ghosts"][ghost_id-1])
                old=tuple(trace[0]["ghosts"][ghost_id-1]) if index==0 else tuple(trace[index-1]["ghosts"][ghost_id-1])
                ghost=game.data.agentStates[ghost_id].copy()
                ghost.configuration=Configuration(g,Actions.vectorToDirection((g[0]-old[0],g[1]-old[1])))
                renderer.moveGhost(ghost,ghost_id,renderer.agentImages[ghost_id][0],renderer.agentImages[ghost_id][1])
                renderer.agentImages[ghost_id]=(ghost,renderer.agentImages[ghost_id][1])
        canvas.itemconfigure(renderer.food[goal[0]][goal[1]],state="hidden" if positions[index]==goal else "normal")
        if mode=="astar":renderer.infoPane.updateScore(game_states[index].getScore())
        else:gu.changeText(renderer.infoPane.scoreText,f"PATH COST: {costs[index]:.0f}")
        completed=index==len(actions)
        expanded=f" | A* expanded: {overlay['expanded_count']}"
        status.configure(text=f"Path cost: {costs[index]:.0f} | steps: {index}/{len(actions)}{expanded}")
        for _,items in renderer.agentImages:
            for item in items:canvas.tag_raise(item)
        outcome="WIN" if mode=="astar" else row["outcome"].upper()
        root.title(f"Mở rộng 3 ma | 61x61 | {name} | {outcome if completed else 'REPLAY'} | cost={costs[index]:.0f}")
    def pause():
        state["playing"]=False
        if state["pending"] is not None:root.after_cancel(state["pending"]);state["pending"]=None
    def tick():
        state["pending"]=None
        if not state["playing"]:return
        render(state["index"]+1)
        if state["index"]<len(actions):state["pending"]=root.after(75,tick)
        else:state["playing"]=False
    def play():
        pause()
        if state["index"]==len(actions):render(0)
        state["playing"]=True;tick()
    def jump(index):pause();render(index)
    for label,command in (("Phát lại",play),("Tạm dừng",pause),("Về đầu",lambda:jump(0)),("Tới đích",lambda:jump(len(actions)))):
        tk.Button(buttons,text=label,command=command,font=("Segoe UI",9),padx=9).pack(side="left",padx=3,pady=3)
    if overlay:
        show=tk.BooleanVar(value=True)
        tk.Checkbutton(buttons,text="Vùng đã tìm",variable=show,
                       command=lambda:[canvas.itemconfigure(i,state="normal" if show.get() else "hidden") for i in renderer.expandedCells],
                       bg="#171717",fg="white",selectcolor="black",activebackground="#171717",activeforeground="white").pack(side="right",padx=6)
    root.bind("<space>",lambda e:pause() if state["playing"] else play())
    render(state["index"]);root.deiconify();root.mainloop()
