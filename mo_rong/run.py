"""Large-maze extension. Reuses Berkeley Project 1 without changing its files.

UC Berkeley Pacman: https://inst.eecs.berkeley.edu/~cs188/sp26/projects/proj1/
Landmark heuristic: Goldberg & Harrelson, SODA 2005 (see THUYET_MINH.txt).
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import time
import tracemalloc
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from tempfile import gettempdir

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'project1' / 'search'
os.environ.setdefault('MPLCONFIGDIR', str(Path(gettempdir()) / 'cuoiki-extension-matplotlib'))
sys.dont_write_bytecode = True
sys.path.insert(0, str(SOURCE))
import search

SIZES = (41, 61, 81)
SEEDS = (11, 23, 37, 51, 79)
ALGORITHMS = ('dfs', 'bfs', 'ucs', 'astar_manhattan', 'astar_landmark')
LABELS = dict(zip(ALGORITHMS, ('DFS', 'BFS', 'UCS', 'A*-Manhattan', 'A*-Landmark')))
MOVES = (('North', (0, 1)), ('South', (0, -1)),
         ('East', (1, 0)), ('West', (-1, 0)))


@dataclass
class Maze:
    width: int
    height: int
    seed: int
    terrain: list[list[int]]   # Row 0 is the top; zero denotes a wall.
    queries: list[tuple[tuple[int, int], tuple[int, int]]]

    @cached_property
    def cells(self):
        return {(x, self.height - 1 - row): value
                for row, line in enumerate(self.terrain)
                for x, value in enumerate(line) if value}

    def neighbors(self, state):
        x, y = state
        return [(action, (x + dx, y + dy)) for action, (dx, dy) in MOVES
                if (x + dx, y + dy) in self.cells]

    def cost(self, start, end, mode):
        return 1 if mode == 'uniform' else max(self.cells[start], self.cells[end])

    def layout(self, query=0):
        start, goal = self.queries[query]
        rows = [[' ' if value else '%' for value in line] for line in self.terrain]
        for position, symbol in ((start, 'P'), (goal, '.')):
            rows[self.height - 1 - position[1]][position[0]] = symbol
        return [''.join(row) for row in rows]

    def validate(self):
        if len(self.terrain) != self.height or any(len(row) != self.width for row in self.terrain):
            raise ValueError('Sai kích thước ma trận.')
        if any(value not in (0, 1, 5, 10) for row in self.terrain for value in row):
            raise ValueError('Chi phí địa hình phải là 0, 1, 5 hoặc 10.')
        if any(x in (0, self.width - 1) or y in (0, self.height - 1) for x, y in self.cells):
            raise ValueError('Biên phải kín.')
        first = next(iter(self.cells))
        reached, queue = {first}, deque([first])
        while queue:
            for _, neighbor in self.neighbors(queue.popleft()):
                if neighbor not in reached:
                    reached.add(neighbor)
                    queue.append(neighbor)
        if reached != self.cells.keys():
            raise ValueError('Các ô đi được phải liên thông.')
        for start, goal in self.queries:
            if start not in reached or goal not in reached or start == goal:
                raise ValueError('Điểm xuất phát/đích không hợp lệ.')


def generate(width, height, seed):
    if width < 9 or height < 9 or width % 2 == 0 or height % 2 == 0:
        raise ValueError('Chiều rộng/cao phải lẻ và ít nhất 9.')
    rng = random.Random(seed)
    grid = [[0] * width for _ in range(height)]
    grid[1][1] = 1
    stack = [(1, 1)]
    while stack:
        x, y = stack[-1]
        choices = [(x + dx, y + dy) for dx, dy in ((0, 2), (0, -2), (2, 0), (-2, 0))
                   if 0 < x + dx < width - 1 and 0 < y + dy < height - 1
                   and grid[y + dy][x + dx] == 0]
        if not choices:
            stack.pop()
            continue
        nx, ny = rng.choice(choices)
        grid[(y + ny) // 2][(x + nx) // 2] = grid[ny][nx] = 1
        stack.append((nx, ny))
    # Open 12% of eligible corridor walls to create genuine route choices.
    candidates = [(x, y) for y in range(1, height - 1) for x in range(1, width - 1)
                  if not grid[y][x] and (x + y) % 2 == 1
                  and ((grid[y][x - 1] and grid[y][x + 1])
                       or (grid[y - 1][x] and grid[y + 1][x]))]
    rng.shuffle(candidates)
    for x, y in candidates[:max(1, round(len(candidates) * 0.12))]:
        grid[y][x] = 1
    cells = [(x, y) for y in range(1, height - 1) for x in range(1, width - 1) if grid[y][x]]
    for x, y in cells:
        if rng.random() < 0.14:
            grid[y][x] = rng.choice((5, 10))
    for cx, cy in rng.sample(cells, 5):
        for x, y in cells:
            if abs(x - cx) <= 3 and abs(y - cy) <= 3:
                grid[y][x] = 10 if abs(x - cx) + abs(y - cy) <= 2 else 5
    queries = [((width - 2, height - 2), (1, 1))]
    while len(queries) < 3:
        start, goal = rng.sample(cells, 2)
        if abs(start[0] - goal[0]) + abs(start[1] - goal[1]) >= (width + height) // 2:
            if (start, goal) not in queries:
                queries.append((start, goal))
    maze = Maze(width, height, seed, list(reversed(grid)), queries)
    maze.validate()
    return maze


def map_path(size, seed):
    return HERE / 'maps' / f'maze_{size}x{size}_seed{seed}.json'


def save_map(maze):
    path = map_path(maze.width, maze.seed)
    path.parent.mkdir(exist_ok=True)
    data = dict(width=maze.width, height=maze.height, seed=maze.seed,
                terrain=maze.terrain, queries=maze.queries)
    content = json.dumps(data, ensure_ascii=False, separators=(',', ':')) + '\n'
    if path.exists() and path.read_text(encoding='utf-8') != content:
        raise ValueError(f'{path.name} đã thay đổi. Dùng lại bản đồ đã lưu hoặc đổi seed; không ghi đè.')
    path.write_text(content, encoding='utf-8')
    path.with_suffix('.lay').write_text('\n'.join(maze.layout()) + '\n', encoding='ascii')


def load_map(size, seed):
    path = map_path(size, seed)
    if not path.exists():
        save_map(generate(size, size, seed))
    data = json.loads(path.read_text(encoding='utf-8'))
    data['queries'] = [(tuple(start), tuple(goal)) for start, goal in data['queries']]
    maze = Maze(**data)
    if maze.width != size or maze.height != size or maze.seed != seed:
        raise ValueError(f'Metadata không khớp: {path}')
    maze.validate()
    return maze


class MazeProblem(search.SearchProblem):
    def __init__(self, maze, start, goal, mode):
        self.maze, self.start, self.goal, self.mode = maze, start, goal, mode
        self._expanded = 0

    def getStartState(self):
        return self.start

    def isGoalState(self, state):
        return state == self.goal

    def getSuccessors(self, state):
        self._expanded += 1
        return [(neighbor, action, self.maze.cost(state, neighbor, self.mode))
                for action, neighbor in self.maze.neighbors(state)]

    def getCostOfActions(self, actions):
        return validate_path(self.maze, self.start, self.goal, self.mode, actions)[1]


def validate_path(maze, start, goal, mode, actions):
    moves = dict(MOVES)
    state, cost = start, 0
    for action in actions:
        if action not in moves:
            return False, math.inf
        dx, dy = moves[action]
        neighbor = state[0] + dx, state[1] + dy
        if neighbor not in maze.cells:
            return False, math.inf
        cost += maze.cost(state, neighbor, mode)
        state = neighbor
    return state == goal, cost


def reference_distances(maze, source, mode):
    """Independent heap-based Dijkstra; never calls the submitted search.py."""
    distances, queue = {source: 0}, [(0, source)]
    while queue:
        distance, state = heapq.heappop(queue)
        if distance != distances[state]:
            continue
        for _, neighbor in maze.neighbors(state):
            candidate = distance + maze.cost(state, neighbor, mode)
            if candidate < distances.get(neighbor, math.inf):
                distances[neighbor] = candidate
                heapq.heappush(queue, (candidate, neighbor))
    return distances


def manhattan(state, problem):
    return abs(state[0] - problem.goal[0]) + abs(state[1] - problem.goal[1])


def build_landmarks(maze, mode):
    # Geometry-only anchors: independent of query endpoints and their solutions.
    anchors = [(maze.width * x // 4, maze.height * y // 4)
               for x, y in ((1, 1), (3, 1), (1, 3), (3, 3))]
    chosen = []
    for x, y in anchors:
        position = min((p for p in maze.cells if p not in chosen),
                       key=lambda p: (abs(p[0] - x) + abs(p[1] - y), p))
        chosen.append(position)
    return [reference_distances(maze, position, mode) for position in chosen]


def landmark_heuristic(distances):
    def heuristic(state, problem):
        return max(manhattan(state, problem),
                   max(abs(table[problem.goal] - table[state]) for table in distances))
    return heuristic


def solve(problem, algorithm, landmarks=None):
    if algorithm == 'dfs':
        return search.depthFirstSearch(problem)
    if algorithm == 'bfs':
        return search.breadthFirstSearch(problem)
    if algorithm == 'ucs':
        return search.uniformCostSearch(problem)
    heuristic = manhattan if algorithm == 'astar_manhattan' else landmark_heuristic(landmarks)
    return search.aStarSearch(problem, heuristic)


def write_svg(maze, path, routes=None):
    cell, margin = 11, 12
    width, height = maze.width * cell, maze.height * cell
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height + 58}">',
             '<rect width="100%" height="100%" fill="#f8fafc"/>']
    colors = {0: '#152238', 1: '#f8fafc', 5: '#f6d66b', 10: '#e69565'}
    for row, line in enumerate(maze.terrain):
        for x, value in enumerate(line):
            if value != 1:
                parts.append(f'<rect x="{x*cell}" y="{row*cell}" width="{cell}" height="{cell}" fill="{colors[value]}"/>')
    if routes:
        points = ' '.join(f'{(x+.5)*cell},{(maze.height-y-.5)*cell}' for x, y in routes)
        parts.append(f'<polyline points="{points}" fill="none" stroke="#1677cc" stroke-width="3"/>')
    for position, color, label in ((maze.queries[0][0], '#18a46e', 'S'),
                                   (maze.queries[0][1], '#d3224b', 'G')):
        x, y = position[0] * cell, (maze.height - 1 - position[1]) * cell
        parts.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{color}"/>')
    parts.append(f'<g font-family="Arial,sans-serif" font-size="13" fill="#152238"><text x="{margin}" y="{height+22}">Maze {maze.width} x {maze.height}; seed {maze.seed}; S=start, G=goal</text>')
    parts.append(f'<text x="{margin}" y="{height+43}">White=1; yellow=5; orange=10; blue=route. Edge cost=max(two cells).</text></g></svg>')
    path.write_text('\n'.join(parts), encoding='utf-8')


def prepare():
    manifest = []
    for size in SIZES:
        for seed in SEEDS:
            maze = generate(size, size, seed)
            save_map(maze)
            edges = sum(len(maze.neighbors(p)) for p in maze.cells) // 2
            manifest.append(dict(size=size, seed=seed, total_cells=size*size,
                                 walkable_cells=len(maze.cells), cycles=edges-len(maze.cells)+1,
                                 dead_ends=sum(len(maze.neighbors(p)) == 1 for p in maze.cells),
                                 expensive_cells=sum(c > 1 for c in maze.cells.values())))
    (HERE / 'maps' / 'thong_tin.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    maze = load_map(81, 11)
    write_svg(maze, HERE / 'maps' / 'xem_me_cung_81x81.svg')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        palette = ListedColormap(['#152238', '#f8fafc', '#f6d66b', '#e69565'])
        image = [[{0: 0, 1: 1, 5: 2, 10: 3}[c] for c in row] for row in maze.terrain]
        fig, ax = plt.subplots(figsize=(10, 10), constrained_layout=True)
        ax.imshow(image, cmap=palette, vmin=0, vmax=3, interpolation='nearest')
        for position, label, color in ((maze.queries[0][0], 'S', '#18a46e'),
                                       (maze.queries[0][1], 'G', '#d3224b')):
            ax.scatter(position[0], maze.height-1-position[1], s=45, color=color)
            ax.annotate(label, (position[0], maze.height-1-position[1]), xytext=(6, 0),
                        textcoords='offset points', color=color, fontsize=12, weight='bold')
        ax.set_title('81 x 81 | seed 11 | White: 1, yellow: 5, orange: 10\nS: start, G: goal; weighted edge cost = max(two cells)')
        ax.set_axis_off()
        fig.savefig(HERE / 'maps' / 'xem_me_cung_81x81.png', dpi=160)
        plt.close(fig)
    except ImportError:
        pass
    print('Đã chuẩn bị 15 mê cung liên thông; chưa chạy thí nghiệm hiệu năng.')


def percentile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


FIELDS = ('size', 'seed', 'query', 'mode', 'algorithm', 'repeat', 'success',
          'steps', 'cost', 'optimal_cost', 'stretch', 'expanded', 'search_ms',
          'preprocess_ms', 'total_ms', 'peak_mib')


def summary_rows(raw):
    groups = defaultdict(lambda: defaultdict(list))
    for row in raw:
        groups[row['size'], row['mode'], row['algorithm']][row['seed'], row['query']].append(row)
    result = []
    for (size, mode, algorithm), cases in groups.items():
        case_values = [{field: statistics.median(r[field] for r in trials)
                        for field in FIELDS[6:]} for trials in cases.values()]
        item = dict(size=size, mode=mode, algorithm=algorithm, cases=len(cases))
        item['success_pct'] = 100 * sum(r['success'] for r in case_values) / len(case_values)
        item['optimal_pct'] = 100 * sum(abs(r['stretch'] - 1) < 1e-9 for r in case_values) / len(case_values)
        for field in ('steps', 'cost', 'stretch', 'expanded', 'search_ms', 'preprocess_ms', 'total_ms', 'peak_mib'):
            item[field] = statistics.median(r[field] for r in case_values)
        item['search_q1_ms'] = percentile([r['search_ms'] for r in case_values], .25)
        item['search_q3_ms'] = percentile([r['search_ms'] for r in case_values], .75)
        result.append(item)
    return sorted(result, key=lambda r: (r['size'], r['mode'], ALGORITHMS.index(r['algorithm'])))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_report(folder, raw, summary, metadata):
    largest = max(r['size'] for r in summary)
    map_count = len(metadata['sizes']) * len(metadata['seeds'])
    lines = ['BÁO CÁO MỞ RỘNG: TÌM ĐƯỜNG TRONG MÊ CUNG LỚN',
             f"Lần chạy: {metadata['started_at']}; Python {platform.python_version()}.",
             f"Số cấu hình: {len(raw)} lượt đo thời gian; {metadata['queries']} truy vấn/bản đồ; {metadata['repeats']} lần lặp.",
             'Dữ liệu thô: du_lieu_tho.csv. Bảng tổng hợp: tong_hop.csv.', '',
             '1. KỊCH BẢN VÀ PHƯƠNG PHÁP',
             f"{map_count} mê cung; kích thước {metadata['sizes']}; seed {metadata['seeds']}. Không có ma.",
             'Mê cung có ngõ cụt, chu trình và vùng địa hình tốn chi phí; mọi ô đi được liên thông.',
             'Bản 81x81 có 6.561 ô, gấp 4,79 lần diện tích bigMaze gốc (37x37).',
             'Uniform: mọi bước giá 1. Weighted: c(u,v)=max(terrain[u],terrain[v]), giá 1/5/10.',
             'Cùng bản đồ, start-goal và thứ tự sinh láng giềng cho cả năm phương pháp.',
             'Thuật toán DFS/BFS/UCS/A* gọi trực tiếp mã Project 1; chuẩn C* từ Dijkstra độc lập.',
             'Mỗi ca lấy median các lần lặp. Bảng tiếp tục lấy median trên các ca (seed,query).',
             'C/T là median tổng thời gian tiền xử lý + tìm kiếm cho một truy vấn.',
             'Bộ nhớ là đỉnh cấp phát Python đo riêng bằng tracemalloc; không phải RAM toàn tiến trình.',
             'Các phép đo không gồm dựng/đọc bản đồ, oracle C*, kiểm tra đường đi, vẽ hoặc ghi tệp.',
             'Landmark có bốn Dijkstra tiền xử lý; chi phí và bộ nhớ này được tính vào C/T và Peak.', '',
             '2. KẾT QUẢ THỰC NGHIỆM',
             f'Bảng chính cho cỡ lớn nhất đã đo: {largest}x{largest}. Các cỡ khác có trong tong_hop.csv.',
             'Size | Mode | Method | OK% | Opt% | C/C* | Expanded | Search ms | C/T ms | Peak MiB']
    for row in summary:
        if row['size'] != largest:
            continue
        lines.append(f"{row['size']} | {row['mode']} | {LABELS[row['algorithm']]} | "
                     f"{row['success_pct']:.0f} | {row['optimal_pct']:.0f} | {row['stretch']:.3f} | "
                     f"{row['expanded']:.0f} | {row['search_ms']:.3f} | {row['total_ms']:.3f} | {row['peak_mib']:.3f}")
    lines += ['', 'Xu hướng theo kích thước (median số nút):',
              'Size | Mode | UCS | A*-Manhattan | A*-Landmark']
    for size in sorted({r['size'] for r in summary}):
        for mode in ('uniform', 'weighted'):
            items = {r['algorithm']: r for r in summary if r['size'] == size and r['mode'] == mode}
            lines.append(f"{size} | {mode} | {items['ucs']['expanded']:.0f} | "
                         f"{items['astar_manhattan']['expanded']:.0f} | {items['astar_landmark']['expanded']:.0f}")
    lines += ['', '3. NHẬN XÉT TỪ SỐ LIỆU']
    for mode in ('uniform', 'weighted'):
        items = {r['algorithm']: r for r in summary if r['size'] == largest and r['mode'] == mode}
        a, b = items['astar_landmark'], items['astar_manhattan']
        reduction = 100 * (1 - a['expanded'] / b['expanded']) if b['expanded'] else 0
        best = min((r for r in items.values() if r['optimal_pct'] == 100), key=lambda r: r['total_ms'])
        lines.append(f"- {largest}x{largest}, {mode}: Landmark thay đổi median số nút so với Manhattan "
                     f"theo mức giảm {reduction:.1f}%; trong nhóm đạt tối ưu mọi ca đo, median C/T nhỏ nhất thuộc {LABELS[best['algorithm']]}. "
                     'Các median là thống kê mô tả, không phải kiểm định ý nghĩa thống kê.')
        lines.append(f"  BFS đạt tối ưu {items['bfs']['optimal_pct']:.1f}% ca; UCS "
                     f"{items['ucs']['optimal_pct']:.1f}%; A*-Manhattan {b['optimal_pct']:.1f}%; "
                     f"A*-Landmark {a['optimal_pct']:.1f}%.")
    # Pair comparisons first, then summarize: do not divide unrelated medians.
    per_case = defaultdict(dict)
    for row in raw:
        key = row['size'], row['seed'], row['query'], row['mode'], row['repeat']
        per_case[key][row['algorithm']] = row
    ratios = [v['astar_landmark']['search_ms'] / v['astar_manhattan']['search_ms']
              for v in per_case.values() if v['astar_manhattan']['search_ms'] > 0]
    lines.append(f"- Median tỉ số thời gian tìm kiếm Landmark/Manhattan trên từng lượt ghép cặp: {statistics.median(ratios):.3f}.")
    batch = defaultdict(dict)
    for row in raw:
        key = row['size'], row['seed'], row['mode'], row['repeat'], row['algorithm']
        batch[key][row['query']] = row
    reuse = defaultdict(list)
    for (size, seed, mode, repeat, algorithm), queries in batch.items():
        total = sum(r['search_ms'] for r in queries.values()) + next(iter(queries.values()))['preprocess_ms']
        reuse[size, mode, algorithm].append(total)
    lines += [f"- Tái sử dụng: thời gian cho {metadata['queries']} truy vấn/bản đồ, chỉ cộng tiền xử lý một lần:",
              '  Size | Mode | Method | Median batch ms']
    for (size, mode, algorithm), values in sorted(reuse.items()):
        if size != largest:
            continue
        lines.append(f'  {size} | {mode} | {LABELS[algorithm]} | {statistics.median(values):.3f}')
    lines += ['', '4. GIỚI HẠN VÀ KẾT LUẬN',
              'DFS không đảm bảo tối ưu. BFS tối ưu số bước, nhưng không đảm bảo chi phí ở chế độ weighted.',
              'UCS và hai A* phải có C/C*=1 trên mọi ca; chương trình dừng nếu kiểm tra này sai.',
              'Landmark mạnh hơn về cận dưới nhưng có thêm tiền xử lý/bộ nhớ; ít nút hơn không suy ra luôn nhanh hơn.',
              'Kết quả chỉ áp dụng cho bản đồ sinh ở đây và máy đo; seed/query trên cùng bản đồ có liên hệ.',
              'Đây là mở rộng các kỹ thuật tìm kiếm Project 1; không suy rộng kết luận sang đa tác nhân/RL/phân loại.',
              'Không dùng Score của game Pacman thay cho chi phí đường đi.', '',
              'Nguồn: Berkeley CS188 Project 1 (Spring 2026); Goldberg & Harrelson, SODA 2005.',
              'Xem THUYET_MINH.txt để biết công thức heuristic và cách tái lập.']
    (folder / 'bao_cao.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8-sig')


def plot_results(folder, summary):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('Chưa có matplotlib: vẫn có đầy đủ CSV và báo cáo; bỏ qua biểu đồ PNG.')
        return
    largest = max(row['size'] for row in summary)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for row_index, mode in enumerate(('uniform', 'weighted')):
        rows = [r for r in summary if r['size'] == largest and r['mode'] == mode]
        labels = [LABELS[r['algorithm']] for r in rows]
        for column, (field, title) in enumerate((('expanded', 'Expanded nodes'), ('total_ms', 'Preprocessing + search (ms)'))):
            axis = axes[row_index, column]
            axis.bar(labels, [r[field] for r in rows], color=['#64748b', '#06b6d4', '#8b5cf6', '#2563eb', '#16a34a'])
            axis.set_title(f'{mode}: {title}')
            axis.tick_params(axis='x', labelrotation=20)
            axis.set_ylim(bottom=0)
            axis.grid(axis='y', alpha=.2)
            axis.set_axisbelow(True)
    fig.suptitle(f'{largest} x {largest}: medians over map/query cases')
    fig.savefig(folder / 'bieu_do.png', dpi=180)
    plt.close(fig)


def benchmark(args):
    started = datetime.now().astimezone()
    folder = HERE / 'ket_qua' / started.strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    metadata = dict(started_at=started.isoformat(), python=sys.version, executable=sys.executable,
                    platform=platform.platform(), processor=platform.processor(),
                    sizes=list(args.sizes), seeds=list(args.seeds), queries=args.queries,
                    repeats=args.repeats, warmup_runs=1, source_sha256={}, map_sha256={}, status='running')
    for path in (Path(__file__), SOURCE / 'search.py'):
        metadata['source_sha256'][str(path.relative_to(HERE.parent))] = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata_path = folder / 'moi_truong.json'
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    raw = []
    with (folder / 'du_lieu_tho.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for size in args.sizes:
            for seed in args.seeds:
                maze = load_map(size, seed)
                metadata['map_sha256'][map_path(size, seed).name] = hashlib.sha256(map_path(size, seed).read_bytes()).hexdigest()
                metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
                for mode in ('uniform', 'weighted'):
                    print(f'Đang đo {size}x{size}, seed={seed}, {mode}...', flush=True)
                    # Warm-up is discarded. No timing includes tracemalloc.
                    build_landmarks(maze, mode)
                    banks, prep_times = [], []
                    for _ in range(args.repeats):
                        gc.collect()
                        before = time.perf_counter_ns()
                        bank = build_landmarks(maze, mode)
                        elapsed = (time.perf_counter_ns() - before) / 1e6
                        banks.append(bank)
                        prep_times.append(elapsed)
                    for query, (start, goal) in enumerate(maze.queries[:args.queries]):
                        optimal = reference_distances(maze, start, mode)[goal]
                        for algorithm in ALGORITHMS:
                            solve(MazeProblem(maze, start, goal, mode), algorithm, banks[0])
                        samples = defaultdict(list)
                        for repeat in range(args.repeats):
                            order = list(ALGORITHMS)
                            random.Random(seed * 10000 + query * 100 + repeat).shuffle(order)
                            for algorithm in order:
                                problem = MazeProblem(maze, start, goal, mode)
                                gc.collect()
                                before = time.perf_counter_ns()
                                actions = solve(problem, algorithm, banks[repeat])
                                elapsed = (time.perf_counter_ns() - before) / 1e6
                                success, cost = validate_path(maze, start, goal, mode, actions)
                                if not success:
                                    raise RuntimeError(f'Đường đi không hợp lệ: {algorithm}, {size}, {seed}, {query}')
                                if algorithm in ('ucs', 'astar_manhattan', 'astar_landmark') or (algorithm == 'bfs' and mode == 'uniform'):
                                    if cost != optimal:
                                        raise RuntimeError(f'Sai chi phí tối ưu: {algorithm}: {cost} != {optimal}')
                                prep = prep_times[repeat] if algorithm == 'astar_landmark' else 0
                                samples[algorithm].append(dict(size=size, seed=seed, query=query, mode=mode,
                                    algorithm=algorithm, repeat=repeat + 1, success=1, steps=len(actions),
                                    cost=cost, optimal_cost=optimal, stretch=cost/optimal, expanded=problem._expanded,
                                    search_ms=elapsed, preprocess_ms=prep, total_ms=elapsed + prep))
                        for algorithm in ALGORITHMS:
                            gc.collect()
                            tracemalloc.start()
                            memory_bank = build_landmarks(maze, mode) if algorithm == 'astar_landmark' else None
                            problem = MazeProblem(maze, start, goal, mode)
                            actions = solve(problem, algorithm, memory_bank)
                            peak = tracemalloc.get_traced_memory()[1] / (1024 * 1024)
                            tracemalloc.stop()
                            del memory_bank, problem, actions
                            for sample in samples[algorithm]:
                                sample['peak_mib'] = peak
                                raw.append(sample)
                                writer.writerow(sample)
                            handle.flush()
    summary = summary_rows(raw)
    write_csv(folder / 'tong_hop.csv', summary)
    metadata['status'] = 'complete'
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    make_report(folder, raw, summary, metadata)
    plot_results(folder, summary)
    print(f'Hoàn tất. Mở: {folder / "bao_cao.txt"}')


def demo(args):
    import pacman
    import layout
    from game import Agent, Directions
    import graphicsDisplay
    maze = load_map(args.size, args.seed)
    start, goal = maze.queries[0]
    class ExtensionAgent(Agent):
        def registerInitialState(self, state):
            bank = build_landmarks(maze, args.mode) if args.algorithm == 'astar_landmark' else None
            problem = MazeProblem(maze, start, goal, args.mode)
            self.actions = solve(problem, args.algorithm, bank)
            self.index = 0
            valid, cost = validate_path(maze, start, goal, args.mode, self.actions)
            if not valid:
                raise RuntimeError('Đường đi không hợp lệ.')
            positions = [start]
            for action in self.actions:
                dx, dy = dict(MOVES)[action]
                positions.append((positions[-1][0]+dx, positions[-1][1]+dy))
            write_svg(maze, HERE / 'maps' / 'duong_di_demo.svg', positions)
            print(f'{LABELS[args.algorithm]}: {len(self.actions)} bước; chi phí {cost}; {problem._expanded} nút.')
            print('Màu địa hình và đường đi: maps/duong_di_demo.svg. Score Pacman không phải chi phí này.')
        def getAction(self, state):
            if self.index >= len(self.actions):
                return Directions.STOP
            action = self.actions[self.index]
            self.index += 1
            return action
    pacman.runGames(layout.Layout(maze.layout()), ExtensionAgent(), [],
                    graphicsDisplay.PacmanGraphics(zoom=args.zoom, frameTime=.03),
                    numGames=1, record=False)


def main():
    parser = argparse.ArgumentParser(description='Mở rộng Pacman: mê cung lớn, so sánh tìm kiếm có thể tái lập.')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('prepare', help='Tạo bản đồ; không chạy đo hiệu năng.')
    sub.add_parser('check', help='Kiểm thử tính đúng trên ví dụ nhỏ; không chạy benchmark.')
    run = sub.add_parser('benchmark', help='Bạn chạy để thu số liệu thật, xuất CSV/báo cáo/biểu đồ.')
    run.add_argument('--sizes', type=int, nargs='+', choices=SIZES, default=list(SIZES))
    run.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    run.add_argument('--queries', type=int, choices=(1, 2, 3), default=3)
    run.add_argument('--repeats', type=int, default=5)
    view = sub.add_parser('demo', help='Mở Pacman đồ họa trên bản đồ mở rộng.')
    view.add_argument('--size', type=int, choices=SIZES, default=81)
    view.add_argument('--seed', type=int, default=11)
    view.add_argument('--algorithm', choices=ALGORITHMS, default='astar_landmark')
    view.add_argument('--mode', choices=('uniform', 'weighted'), default='weighted')
    view.add_argument('--zoom', type=float, default=.35)
    args = parser.parse_args()
    if not (SOURCE / 'search.py').is_file():
        parser.error(f'Không tìm thấy Project 1: {SOURCE}')
    if args.command == 'prepare':
        prepare()
    elif args.command == 'check':
        import unittest
        from test_extension import ExtensionTests
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ExtensionTests))
        raise SystemExit(not result.wasSuccessful())
    elif args.command == 'benchmark':
        if args.repeats < 3:
            parser.error('--repeats cần ít nhất 3 để hạn chế nhiễu thời gian.')
        benchmark(args)
    else:
        demo(args)


if __name__ == '__main__':
    main()
