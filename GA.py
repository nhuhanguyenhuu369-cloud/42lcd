"""
仓储优化集成实验 - 四种情景对比 (v4-IGA - 改进遗传算法版)
完整集成 GWO 多目标入库优化 + GA 出库优化

情景一（基准组）：入库随机 + 出库随机
情景二（仅入库优化）：入库GWO优化 + 出库随机
情景三（仅出库优化）：入库随机 + 出库GA优化
情景四（双重优化）：入库GWO优化 + 出库GA优化

坐标格式：(x, z, y) = (列, 层, 排)
GWO优化策略：严格按照GWO10.17_modified.py的多目标优化策略

v4-IGA 改进遗传算法版本：
基于v3-chained的链式四点坐标修复版，新增：

[IGA特性]
• 编码：任务排序编码（整数序列）
• 适应度：基于ONNX模型运行时间预测的倒数
• 选择：锦标赛选择（Tournament Selection）
• 交叉：Uniform交叉 + 可行性修复
• 变异：Index Shuffle（片段洗牌）
• 局部改进：自适应逆转（若优则留）
• 精英保留：Top 10%直接传递
• 早停机制：连续N代无改进自动停止

[v3-chained基础]
A. 统一链式起点 - 本任务的 Pickup_Start = 上一任务的 Dropoff_End
B. 去除双计 - calculate_features 不再二次叠加 approach_delta
C. 四点坐标规则严格遵守：
   - 入库：pickup_end=入库台, dropoff_end=库位, dropoff_start=pickup_end
   - 出库：pickup_end=库位, dropoff_end=出库台, dropoff_start=pickup_end
   - 链式：任务i的pickup_start = 任务i-1的dropoff_end
D. 完整验证机制 - validate_coordinates函数验证所有规则
E. 调试日志 - 可选的坐标打印和验证统计

基于补丁方案：链式四点坐标_补丁方案_v1.txt
"""

import time
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 无GUI环境支持
import matplotlib.pyplot as plt
import onnxruntime as ort
from deap import base, creator, tools
import random
from datetime import datetime
from collections import deque
import pandas as pd
import os
import warnings

# 设置随机种子（支持环境变量覆盖）
RANDOM_SEED = int(os.getenv('RANDOM_SEED', '42'))
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# 设置中文字体（用于matplotlib）
try:
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
except Exception as e:
    warnings.warn(f"中文字体设置失败，使用默认字体: {e}")

# ==================== 配置参数（外部化）====================
CONFIG = {
    # 路径配置
    'paths': {
        'model': os.getenv('MODEL_PATH', 'C:/Users/qwmind/xgb_model_no.onnx'),
        'output_dir': os.getenv('OUTPUT_DIR', 'C:/Users/qwmind/Desktop/GA')
    },

    # 归一化参数
    'normalization': {
        'mean': np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        'std': np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    },

    # 仓库参数
    'warehouse': {
        'cols': 38,
        'rows': 1,
        'levels': 16
    },

    # GWO区域定义
    'zones': {
        'EFF_BOX_B': {'x': (0, 4), 'y': (0, 1), 'z': (7, 10)},
        'EFF_BOX_C': {'x': (33, 37), 'y': (0, 1), 'z': (0, 3)},
        'PREF_ZONE_A': {'x': (0, 4), 'y': (0, 1), 'z': (0, 3)}
    },

    # 惩罚系数
    'penalties': {
        'typeA_adjacent': 3e4,
        'typeB_adjacent': 2e4,
        'typeB_dispersion': 3000.0,
        'center_bias_A': 10.0,
        'center_bias_B': 8.0,
        'center_bias_C': 7.0,
        'level_mismatch_A': 8.0,
        'level_mismatch_B': 5.0,
        'level_mismatch_C': 6.0,
        'compact_C': 2.0,
        'out_of_box': 1e5
    },

    # GA参数
    'ga': {
        'pop_size': 40,
        'max_gen': 15,
        'cx_prob': 0.7,
        'mut_prob': 0.2,
        'mut_indpb': 0.1,
        'tournament_size': 3
    },

    # GWO参数
    'gwo': {
        'pop_size': 30,
        'max_iter': 100
    },

    # 链式起点配置
    'chain': {
        'enable': True,
        'home_origin': (0, 0, 0)  # 设备驻位/初始位置
    },

    # 实验参数
    'experiment': {
        'total_tasks': 200,
        'inbound_history_size': 200
    },

    # 调试配置
    'debug': {
        'print_coords': False,  # 是否打印坐标调试信息
        'validate_coords': True,  # 是否验证四点坐标规则
        'validate_ga_batches': False,  # 是否验证GA中间批次（会很吵）
        'print_validation_stats': True  # 是否打印验证统计
    },

    # IGA配置（改进遗传算法）
    'iga': {
        'pop_size': 120,                # 种群规模
        'max_gen': 200,                 # 最大代数
        'no_improve_patience': 25,      # 早停阈值
        'pc': 0.9,                      # 交叉概率
        'pm': 0.2,                      # 变异概率
        'tournament_k': 3,              # 锦标赛参赛数
        'elite_ratio': 0.10,            # 精英比例
        'inversion_prob': 0.5           # 自适应逆转概率
    },

    # 优化器选择
    'optimizer': 'iga'  # 'ga' 或 'iga'
}

# 从配置中提取常用参数
MODEL_PATH = CONFIG['paths']['model']
OUTPUT_DIR = CONFIG['paths']['output_dir']
W_COLS = CONFIG['warehouse']['cols']
W_ROWS = CONFIG['warehouse']['rows']
W_LEVELS = CONFIG['warehouse']['levels']
TOTAL_SLOTS = W_COLS * W_ROWS * W_LEVELS
MID_COL = (W_COLS - 1) / 2.0
TOTAL_TASKS_TARGET = CONFIG['experiment']['total_tasks']
MAX_GEN = CONFIG['ga']['max_gen']
CURRENT_GEN = 0

# 货物类型定义
PALLET_TYPES = [
    {'id': 1, 'name': 'TypeA', 'color': 'red',    'weight': 100, 'risk_level': '高风险', 'outbound_freq': '低频率'},
    {'id': 2, 'name': 'TypeB', 'color': 'green',  'weight': 60,  'risk_level': '中风险', 'outbound_freq': '高频率'},
    {'id': 3, 'name': 'TypeC', 'color': 'yellow', 'weight': 30,  'risk_level': '低风险', 'outbound_freq': '高频率'},
]
RISK_LEVEL_MAP = {'高风险': 0.9, '中风险': 0.5, '低风险': 0.2}

# 仓库站点坐标
WAREHOUSE_STATIONS = {
    '入库': [
        np.array([-1, 2, -1]),      # A 入库台
        np.array([-1, 9, -1]),      # B 入库台
        np.array([W_COLS, 0, -1])   # C 入库台（右侧）
    ],
    '出库': [
        np.array([-1, 0, -1]),      # A 出库台
        np.array([-1, 7, -1]),      # B 出库台
        np.array([W_COLS, 2, -1])   # C 出库台
    ]
}

# GA对接用的坐标（x, z, y格式）
WAREHOUSE_COORDS = {
    'Inbound': [
        (-1, 2, -1),   # A 入库台
        (-1, 9, -1),   # B 入库台
        (W_COLS, 0, -1)  # C 入库台（右侧）
    ],
    'Outbound': [
        (-1, 0, -1),   # A 出库台
        (-1, 7, -1),   # B 出库台
        (W_COLS, 2, -1)  # C 出库台
    ]
}

# 入库历史队列
INBOUND_HISTORY = deque(maxlen=CONFIG['experiment']['inbound_history_size'])

# 统计数据收集器
STATS = {
    'onnx_cache_hits': 0,
    'onnx_cache_misses': 0,
    'onnx_batch_sizes': [],
    'ga_generations': [],
    'chain_approach_distances': [],
    'validation_passed': 0,
    'validation_failed': 0,
    'validation_errors': []
}

# ==================== DEAP 初始化 ====================
if hasattr(creator, 'FitnessMin'):
    del creator.FitnessMin
if hasattr(creator, 'Individual'):
    del creator.Individual

creator.create('FitnessMin', base.Fitness, weights=(-1.0,))
creator.create('Individual', list, fitness=creator.FitnessMin)

# ==================== ONNX 模型初始化 ====================
try:
    ort_session = ort.InferenceSession(MODEL_PATH)
    print(f"[OK] ONNX模型加载成功: {MODEL_PATH}")
except Exception as e:
    raise RuntimeError(f"ONNX模型加载失败: {MODEL_PATH}\n错误: {e}")

# ONNX推理缓存
_ONNX_CACHE = {}

def _feature_key(features):
    """生成特征向量的缓存键"""
    return tuple(round(float(v), 6) for v in features)


# ==================== B. ONNX批推理 + 结果缓存 ====================
def predict_times_batch(features_list):
    """
    批量推理并缓存结果

    Args:
        features_list: 特征向量列表

    Returns:
        np.ndarray: 预测时间数组
    """
    if not features_list:
        return np.array([])

    keys = [_feature_key(f) for f in features_list]
    hit_vals = [None] * len(keys)
    miss_idx = []
    miss_feats = []

    # 检查缓存
    for i, k in enumerate(keys):
        if k in _ONNX_CACHE:
            hit_vals[i] = _ONNX_CACHE[k]
            STATS['onnx_cache_hits'] += 1
        else:
            miss_idx.append(i)
            miss_feats.append(features_list[i])
            STATS['onnx_cache_misses'] += 1

    # 批量推理未命中的特征
    if miss_feats:
        try:
            X = np.asarray(miss_feats, dtype=np.float32)
            input_name = ort_session.get_inputs()[0].name
            output_name = ort_session.get_outputs()[0].name
            Y = ort_session.run([output_name], {input_name: X})[0].reshape(-1)

            # 更新缓存
            for i, y in zip(miss_idx, Y):
                pred_value = max(float(y), 0)  # 确保非负
                _ONNX_CACHE[keys[i]] = pred_value
                hit_vals[i] = pred_value

            STATS['onnx_batch_sizes'].append(len(miss_feats))
        except Exception as e:
            raise RuntimeError(f"ONNX批推理失败: {e}")

    return np.array(hit_vals, dtype=float)


def predict_time_single(features):
    """单个特征预测（向后兼容）"""
    return predict_times_batch([features])[0]




# ==================== IGA (Improved Genetic Algorithm) 模块 ====================
"""
改进遗传算法 (IGA) 实现（使用ONNX模型进行时间预测）
- 编码：任务排序编码
- 适应度：基于ONNX模型运行时间预测的倒数
- 选择：锦标赛选择
- 交叉：Uniform交叉+修复
- 变异：Index Shuffle
- 局部改进：自适应逆转
- 精英保留：Top 10%
"""

def build_task_features_iga(order: list, tasks: list, prev_end=None) -> list:
    """
    构造任务特征（用于IGA适应度评估）- 使用与GA相同的特征格式和ONNX模型

    Args:
        order: 任务执行顺序
        tasks: 任务列表
        prev_end: 上一批次终点坐标

    Returns:
        特征列表 [N, 4]: [x_pickup, x_dropoff, y_pickup, y_dropoff] (与GA相同格式，用于ONNX模型)
    """
    # 使用GA的坐标计算函数生成四点坐标
    coordinates = calculate_coordinates(order, tasks, prev_end, chain_aware=CONFIG['chain']['enable'])

    # 使用GA的特征计算函数转换为ONNX模型所需的特征
    features = calculate_features(coordinates)

    return features


def eval_total_time_iga(order: list, tasks: list, prev_end=None) -> float:
    """评估总运行时间（使用ONNX模型）"""
    feats = build_task_features_iga(order, tasks, prev_end)
    pred = predict_times_batch(feats)  # 使用ONNX批推理
    return float(np.sum(pred))


def fitness_iga(order: list, tasks: list, prev_end=None) -> tuple:
    """
    IGA适应度函数（使用ONNX模型）

    Returns:
        (fitness, total_time): fitness = 1/total_time
    """
    total_t = eval_total_time_iga(order, tasks, prev_end)
    fitness_val = 1.0 / max(total_t, 1e-6)
    return fitness_val, total_t


def tournament_select_iga(pop: list, fits: list, k: int) -> list:
    """锦标赛选择"""
    cand_idx = random.sample(range(len(pop)), k)
    best = max(cand_idx, key=lambda i: fits[i])
    return pop[best][:]


def uniform_crossover_repair_iga(p1: list, p2: list, pc: float) -> tuple:
    """Uniform交叉 + 可行性修复"""
    if random.random() > pc:
        return p1[:], p2[:]

    n = len(p1)
    mask = [random.randint(0, 1) for _ in range(n)]

    def make_child(a, b):
        take = set()
        child = [-1] * n

        # 按照mask从a中取基因
        for i, m in enumerate(mask):
            if m == 0:
                child[i] = a[i]
                take.add(a[i])

        # 按b的顺序补全缺失基因
        ptr = 0
        for i in range(n):
            if child[i] == -1:
                while b[ptr] in take:
                    ptr += 1
                child[i] = b[ptr]
                take.add(b[ptr])
                ptr += 1

        return child

    c1 = make_child(p1, p2)
    c2 = make_child(p2, p1)
    return c1, c2


def index_shuffle_mutation_iga(ind: list, pm: float) -> list:
    """Index Shuffle变异（片段洗牌）"""
    if random.random() > pm or len(ind) < 2:
        return ind

    n = len(ind)
    i, j = sorted(random.sample(range(n), 2))
    seg = ind[i:j+1]
    random.shuffle(seg)
    return ind[:i] + seg + ind[j+1:]


def adaptive_inversion_iga(ind: list, tasks: list, prev_end, prob: float) -> list:
    """自适应逆转（若优则留）- 使用ONNX模型"""
    if random.random() > prob or len(ind) < 3:
        return ind

    n = len(ind)
    i, j = sorted(random.sample(range(n), 2))
    cand = ind[:i] + ind[i:j+1][::-1] + ind[j+1:]

    fit_old, _ = fitness_iga(ind, tasks, prev_end)
    fit_new, _ = fitness_iga(cand, tasks, prev_end)

    return cand if fit_new > fit_old else ind


def improved_genetic_algorithm(tasks, prev_end=None, seed=None):
    """
    改进遗传算法（IGA）主流程

    Args:
        tasks: 任务列表
        prev_end: 上一批次终点（用于链式）
        seed: 随机种子

    Returns:
        (best_order, best_time, log)
    """
    # 参数
    cfg = CONFIG['iga']
    pop_size = cfg['pop_size']
    max_gen = cfg['max_gen']
    no_improve_patience = cfg['no_improve_patience']
    pc = cfg['pc']
    pm = cfg['pm']
    tournament_k = cfg['tournament_k']
    elite_ratio = cfg['elite_ratio']
    inversion_prob = cfg['inversion_prob']

    # 设置随机种子
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    # 设置prev_end默认值
    if prev_end is None:
        prev_end = tuple(CONFIG['chain']['home_origin'])

    n = len(tasks)
    base = list(range(n))

    # 初始化种群（随机排列）
    pop = [random.sample(base, n) for _ in range(pop_size)]

    # 跟踪最优解
    best_fit, best_time, best_ind = -1.0, float('inf'), None
    stagnate = 0
    log = {'best_time': [], 'best_fit': [], 'avg_time': [], 'stagnate': 0}

    print(f"[IGA] 开始优化（使用ONNX模型），种群={pop_size}, 最大代数={max_gen}, 早停={no_improve_patience}")

    for gen in range(max_gen):
        # 评估适应度（使用ONNX模型）
        fits, times = [], []
        for ind in pop:
            f, t = fitness_iga(ind, tasks, prev_end)
            fits.append(f)
            times.append(t)

        # 精英保留
        elite_num = max(1, int(elite_ratio * pop_size))
        elite_idx = sorted(range(pop_size), key=lambda i: fits[i], reverse=True)[:elite_num]
        elites = [pop[i][:] for i in elite_idx]

        # 更新最优解
        gen_best_i = elite_idx[0]
        if times[gen_best_i] + 1e-9 < best_time:
            best_time = times[gen_best_i]
            best_fit = fits[gen_best_i]
            best_ind = pop[gen_best_i][:]
            stagnate = 0
        else:
            stagnate += 1

        log['best_time'].append(best_time)
        log['best_fit'].append(best_fit)
        log['avg_time'].append(np.mean(times))

        # 每10代打印一次
        if (gen + 1) % 10 == 0 or gen == 0:
            print(f"  代{gen+1}/{max_gen}: 最优={best_time:.2f}秒, 平均={np.mean(times):.2f}秒, "
                  f"停滞={stagnate}/{no_improve_patience}")

        # 早停
        if stagnate >= no_improve_patience:
            print(f"  [早停] {no_improve_patience}代无改进，停止优化")
            log['stagnate'] = gen + 1
            break

        # 生成新一代（选择+交叉）
        new_pop = []
        while len(new_pop) < pop_size - elite_num:
            p1 = tournament_select_iga(pop, fits, tournament_k)
            p2 = tournament_select_iga(pop, fits, tournament_k)
            c1, c2 = uniform_crossover_repair_iga(p1, p2, pc)
            new_pop.extend([c1, c2])

        new_pop = new_pop[:(pop_size - elite_num)]

        # 变异
        new_pop = [index_shuffle_mutation_iga(ind, pm) for ind in new_pop]

        # 自适应逆转（局部改进）
        new_pop = [adaptive_inversion_iga(ind, tasks, prev_end, inversion_prob)
                   for ind in new_pop]

        # 合并精英
        pop = elites + new_pop

    print(f"[IGA] 优化完成，最优时间={best_time:.2f}秒")

    return best_ind, best_time, log


# ==================== IGA结束 ====================


# ==================== 坐标转换工具函数 ====================
def to_xzy(xyz):
    """将内部坐标(x,y,z)转换为显示坐标(x,z,y)=(列,层,排)"""
    x, y, z = xyz
    return (x, z, y)

def from_xzy(xzy):
    """将显示坐标(x,z,y)=(列,层,排)转换为内部坐标(x,y,z)"""
    x, z, y = xzy
    return (x, y, z)


# ==================== GWO 工具函数 ====================
def get_slot_coords(slot_index: int) -> np.ndarray:
    """将slot索引转换为(x,y,z)坐标"""
    z = slot_index % W_LEVELS
    y = (slot_index // W_LEVELS) % W_ROWS
    x = slot_index // (W_LEVELS * W_ROWS)
    return np.array([x, y, z])

def decode_inbound_solution(position_vector: np.ndarray, num_tasks: int, current_warehouse_state: np.ndarray) -> np.ndarray:
    """将GWO的位置向量解码为实际的slot索引"""
    empty_slot_indices = np.where(current_warehouse_state.flatten() == 0)[0]
    if len(empty_slot_indices) < num_tasks:
        num_tasks = len(empty_slot_indices)
    empty_slot_preferences = position_vector[empty_slot_indices]
    sorted_indices_in_empty_list = np.argsort(empty_slot_preferences)
    assigned_slot_indices = empty_slot_indices[sorted_indices_in_empty_list[:num_tasks]]
    return assigned_slot_indices

def in_box(c: np.ndarray, box: dict) -> bool:
    """检查坐标是否在指定box内"""
    bx, by, bz = box['x'], box['y'], box['z']
    return (bx[0] <= c[0] <= bx[1]) and (by[0] <= c[1] <= by[1]) and (bz[0] <= c[2] <= bz[1])


# ==================== GWO 评分函数 ====================
def calculate_efficiency_score(position_vector: np.ndarray, inbound_tasks: list, current_warehouse_state: np.ndarray) -> float:
    """效率评分"""
    assigned_indices = decode_inbound_solution(position_vector, len(inbound_tasks), current_warehouse_state)
    if assigned_indices.size == 0:
        return float('inf')
    coords_list = [get_slot_coords(idx) for idx in assigned_indices]

    tA = [(i,t) for i,t in enumerate(inbound_tasks) if t['pallet_type_info']['name']=='TypeA']
    tB = [(i,t) for i,t in enumerate(inbound_tasks) if t['pallet_type_info']['name']=='TypeB']
    tC = [(i,t) for i,t in enumerate(inbound_tasks) if t['pallet_type_info']['name']=='TypeC']

    remain = coords_list.copy()
    penalty_outbox = 0.0

    def take_from_remain(cands):
        nonlocal remain
        new_remain = []
        for c in remain:
            used = any(np.array_equal(c, x) for x in cands)
            if not used:
                new_remain.append(c)
        remain = new_remain

    EFF_BOX_B = CONFIG['zones']['EFF_BOX_B']
    EFF_BOX_C = CONFIG['zones']['EFF_BOX_C']
    PREF_ZONE_A = CONFIG['zones']['PREF_ZONE_A']

    prefB = lambda c: abs(c[2]-10)*10 + abs(c[1])*8 + abs(c[0]-0)
    prefC = lambda c: abs(c[2]-1)*10  + abs(c[1])*8 + abs(c[0]-(W_COLS-1))
    prefA_zone = lambda c: c[2]*5 + c[1]*3 + c[0]*1
    prefA_fallback = lambda c: -(np.sum(np.abs(c - np.array([0,0,3]))))

    legalB = [c for c in remain if in_box(c, EFF_BOX_B)]
    legalB = sorted(legalB, key=prefB)
    B_coords = legalB[:len(tB)]
    if len(B_coords) < len(tB):
        others = [c for c in remain if not any(np.array_equal(c, x) for x in B_coords)]
        supplement = others[:(len(tB)-len(B_coords))]
        penalty_outbox += CONFIG['penalties']['out_of_box'] * (len(tB)-len(B_coords))
        B_coords += supplement
    take_from_remain(B_coords)

    legalC = [c for c in remain if in_box(c, EFF_BOX_C)]
    legalC = sorted(legalC, key=prefC)
    C_coords = legalC[:len(tC)]
    if len(C_coords) < len(tC):
        others = [c for c in remain if not any(np.array_equal(c, x) for x in C_coords)]
        supplement = others[:(len(tC)-len(C_coords))]
        penalty_outbox += CONFIG['penalties']['out_of_box'] * (len(tC)-len(C_coords))
        C_coords += supplement
    take_from_remain(C_coords)

    zoneA = [c for c in remain if in_box(c, PREF_ZONE_A)]
    if len(zoneA) >= len(tA):
        A_coords = sorted(zoneA, key=prefA_zone)[:len(tA)]
        take_from_remain(A_coords)
    else:
        A_take = sorted(zoneA, key=prefA_zone)
        take_from_remain(A_take)
        still_need = len(tA) - len(A_take)
        if still_need > 0:
            others = sorted(remain, key=prefA_fallback)[:still_need]
            A_take += others
            take_from_remain(others)
        A_coords = A_take

    total = 0.0
    for i,(_,task) in enumerate(tB):
        coords = B_coords[i]; station = task['initial_station']
        dist = np.sum(np.abs(coords - station))
        total += 0.7*dist + 0.3*prefB(coords)
    for i,(_,task) in enumerate(tC):
        coords = C_coords[i]; station = task['initial_station']
        dist = np.sum(np.abs(coords - station))
        total += 0.7*dist + 0.3*prefC(coords)
    for i,(_,task) in enumerate(tA):
        coords = A_coords[i]; station = task['initial_station']
        dist = np.sum(np.abs(coords - station))
        total += 0.3*dist + 0.7*(prefA_zone(coords) if in_box(coords, PREF_ZONE_A) else -prefA_fallback(coords))

    num = len(tA)+len(tB)+len(tC)
    return total/num + penalty_outbox


def calculate_safety_score(position_vector: np.ndarray, inbound_tasks: list, current_warehouse_state: np.ndarray) -> float:
    """安全评分"""
    assigned_indices = decode_inbound_solution(position_vector, len(inbound_tasks), current_warehouse_state)
    if assigned_indices.size == 0:
        return float('inf')

    tasks_sorted = sorted(inbound_tasks, key=lambda x: x['pallet_type_info']['weight'], reverse=True)
    coords = [get_slot_coords(idx) for idx in assigned_indices]
    coords.sort(key=lambda c: c[2])
    n = min(len(tasks_sorted), len(coords))
    tasks_sorted = tasks_sorted[:n]
    coords = np.array(coords[:n])

    names = np.array([t['pallet_type_info']['name'] for t in tasks_sorted])
    riskv = np.array([RISK_LEVEL_MAP[t['pallet_type_info']['risk_level']] for t in tasks_sorted])

    # 垂直风险分层
    level_pen = 0.0
    for i in range(n):
        if names[i] == 'TypeA':
            ideal_z = 1.5
            level_pen += riskv[i] * ((coords[i,2] - ideal_z) ** 2) * CONFIG['penalties']['level_mismatch_A']
        elif names[i] == 'TypeB':
            ideal_z = 8.5
            level_pen += riskv[i] * ((coords[i,2] - ideal_z) ** 2) * CONFIG['penalties']['level_mismatch_B']
        elif names[i] == 'TypeC':
            ideal_z = 13.5
            level_pen += riskv[i] * ((coords[i,2] - ideal_z) ** 2) * CONFIG['penalties']['level_mismatch_C']

    # 往中间靠
    center_pen = 0.0
    for i in range(n):
        dist_to_center = abs(coords[i,0] - MID_COL)
        if names[i] == 'TypeA':
            center_pen += riskv[i] * dist_to_center * CONFIG['penalties']['center_bias_A']
        elif names[i] == 'TypeB':
            center_pen += riskv[i] * dist_to_center * CONFIG['penalties']['center_bias_B']
        elif names[i] == 'TypeC':
            center_pen += riskv[i] * dist_to_center * CONFIG['penalties']['center_bias_C']

    # TypeA 26邻禁止相邻
    def count_cheby_violations(points):
        if len(points) <= 1:
            return 0
        pts = [tuple(map(int, p)) for p in points]
        violations = 0
        for i in range(len(pts)):
            for j in range(i+1, len(pts)):
                cheby_dist = max(abs(pts[i][0]-pts[j][0]),
                                abs(pts[i][1]-pts[j][1]),
                                abs(pts[i][2]-pts[j][2]))
                if cheby_dist < 2:
                    violations += 1
        return violations

    A_pts = coords[names=='TypeA']
    adj_pen_A = count_cheby_violations(A_pts) * CONFIG['penalties']['typeA_adjacent']

    # TypeB 6邻禁止相邻 + 分散惩罚
    def count_manhattan_violations(points):
        if len(points) <= 1:
            return 0
        pts = [tuple(map(int, p)) for p in points]
        violations = 0
        for i in range(len(pts)):
            for j in range(i+1, len(pts)):
                manhattan_dist = abs(pts[i][0]-pts[j][0]) + abs(pts[i][1]-pts[j][1]) + abs(pts[i][2]-pts[j][2])
                if manhattan_dist < 2:
                    violations += 1
        return violations

    B_pts = coords[names=='TypeB']
    adj_pen_B = count_manhattan_violations(B_pts) * CONFIG['penalties']['typeB_adjacent']

    disper_pen_B = 0.0
    if len(B_pts) > 1:
        for i in range(len(B_pts)):
            for j in range(i+1, len(B_pts)):
                d = np.sum(np.abs(B_pts[i]-B_pts[j]))
                if d < 2:
                    disper_pen_B += (2 - d) * CONFIG['penalties']['typeB_dispersion']

    # TypeC 关联性强（紧凑）
    compact_pen_C = 0.0
    C_pts = coords[names=='TypeC']
    if len(C_pts) > 1:
        centroid = C_pts.mean(axis=0)
        for pt in C_pts:
            compact_pen_C += np.sum(np.abs(pt - centroid)) * CONFIG['penalties']['compact_C']

    total = level_pen + center_pen + adj_pen_A + adj_pen_B + disper_pen_B + compact_pen_C
    return total / n if n > 0 else total


# ==================== GWO 算法 ====================
def enhanced_gccgwo(obj_func, dim, pop_size=30, max_iterations=100):
    """增强的GCC-GWO算法"""
    lb, ub = 0.0, 1.0
    alpha_pos = np.zeros(dim); beta_pos = np.zeros(dim); delta_pos = np.zeros(dim)
    alpha_score = beta_score = delta_score = float('inf')
    positions = np.random.rand(pop_size, dim) * (ub - lb) + lb

    for i in range(pop_size // 2):
        for j in range(dim):
            x = np.random.rand()
            positions[i, j] = x + 0.2 - (0.5/np.pi) * np.sin(2*np.pi*x)
            positions[i, j] = np.clip(positions[i, j], lb, ub)

    convergence_curve = np.zeros(max_iterations)

    for t in range(max_iterations):
        fitness = np.array([obj_func(p) for p in positions])
        for i in range(pop_size):
            fit = fitness[i]
            if fit < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score,  beta_pos  = alpha_score, alpha_pos.copy()
                alpha_score, alpha_pos = fit, positions[i, :].copy()
            elif fit < beta_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score,  beta_pos  = fit, positions[i, :].copy()
            elif fit < delta_score:
                delta_score, delta_pos = fit, positions[i, :].copy()

        a = 2 * np.exp(-((t / max_iterations) ** 2) * 4)
        G = np.exp(-20 * t / max_iterations)

        for i in range(pop_size):
            X_list = []
            for leader_pos in [alpha_pos, beta_pos, delta_pos]:
                A = 2 * a * np.random.rand(dim) - a
                C = 2 * np.random.rand(dim)
                D = abs(C * leader_pos - positions[i, :])
                X_list.append(leader_pos - A * D)
            X_GWO = np.mean(X_list, axis=0)
            dist_sq = np.sum((alpha_pos - positions[i, :])**2)
            force = G * (alpha_pos - positions[i, :]) / (dist_sq + 1e-10)
            if np.random.rand() < 0.1:
                noise = 0.01 * np.random.randn(dim)
                positions[i, :] = np.clip(X_GWO + force + noise, lb, ub)
            else:
                positions[i, :] = np.clip(X_GWO + force, lb, ub)

        convergence_curve[t] = alpha_score

    return alpha_score, alpha_pos, convergence_curve


# ==================== 完整的GWO优化器类 ====================
class GWOStorageOptimizer:
    """完整的GWO入库优化器"""

    def __init__(self):
        self.warehouse_state = np.zeros((W_COLS, W_ROWS, W_LEVELS), dtype=int)
        self.reference_layouts = {}

    def perform_single_objective_optimization(self, tasks: list, objective: str):
        """单目标优化"""
        if objective == "效率":
            obj_func = lambda x: calculate_efficiency_score(x, tasks, self.warehouse_state)
        elif objective == "安全":
            obj_func = lambda x: calculate_safety_score(x, tasks, self.warehouse_state)
        else:
            raise ValueError(f"Unknown objective: {objective}")

        best_score, best_vec, _ = enhanced_gccgwo(
            obj_func, TOTAL_SLOTS,
            CONFIG['gwo']['pop_size'],
            CONFIG['gwo']['max_iter']
        )
        warehouse_copy = self.warehouse_state.copy()
        assigned_indices = decode_inbound_solution(best_vec, len(tasks), self.warehouse_state)
        coords = [get_slot_coords(idx) for idx in assigned_indices]

        # 落位逻辑
        import numpy as _np
        assigned_slots = {}

        def _array_equal(a, b): return _np.array_equal(_np.array(a), _np.array(b))
        def _take_from(remain, chosen):
            return [c for c in remain if not any(_array_equal(c, x) for x in chosen)]
        def _manhattan(a, b): return int(_np.sum(_np.abs(_np.array(a) - _np.array(b))))
        def _cheby(a, b): return int(_np.max(_np.abs(_np.array(a) - _np.array(b))))

        tasksA = [t for t in tasks if t['pallet_type_info']['name'] == 'TypeA']
        tasksB = [t for t in tasks if t['pallet_type_info']['name'] == 'TypeB']
        tasksC = [t for t in tasks if t['pallet_type_info']['name'] == 'TypeC']

        A_station = _np.array(WAREHOUSE_STATIONS['入库'][0])
        B_station = _np.array(WAREHOUSE_STATIONS['入库'][1])
        C_station = _np.array(WAREHOUSE_STATIONS['入库'][2])

        EFF_BOX_B = CONFIG['zones']['EFF_BOX_B']
        EFF_BOX_C = CONFIG['zones']['EFF_BOX_C']
        PREF_ZONE_A = CONFIG['zones']['PREF_ZONE_A']

        prefB = lambda c: abs(c[2]-10)*10 + abs(c[1])*8 + abs(c[0]-0)
        prefC = lambda c: abs(c[2]-1)*10  + abs(c[1])*8 + abs(c[0]-(W_COLS-1))
        prefA_zone = lambda c: c[2]*5 + c[1]*3 + c[0]*1
        prefA_fallback = lambda c: -(_np.sum(_np.abs(_np.array(c) - A_station)))

        if objective == "效率":
            def _free_in_box(box):
                free = [tuple(p) for p in _np.argwhere(warehouse_copy == 0)]
                return [list(c) for c in free if in_box(c, box)]

            # TypeB
            B_coords = sorted(_free_in_box(EFF_BOX_B), key=prefB)[:len(tasksB)]
            if len(B_coords) < len(tasksB):
                remain = coords[:]
                others = [c for c in remain if not any(_array_equal(c, x) for x in B_coords)]
                others.sort(key=prefB)
                need = len(tasksB) - len(B_coords)
                B_coords += others[:need]
                if len(B_coords) < len(tasksB):
                    free_all = [list(p) for p in _np.argwhere(warehouse_copy == 0)]
                    others2 = [c for c in free_all if not any(_array_equal(c, x) for x in B_coords)]
                    others2.sort(key=prefB)
                    B_coords += others2[:(len(tasksB)-len(B_coords))]
            for t, c in zip(tasksB, B_coords):
                warehouse_copy[tuple(c)] = t['pallet_type_info']['id']
                assigned_slots[t['id']] = c

            # TypeC
            C_coords = sorted(_free_in_box(EFF_BOX_C), key=prefC)[:len(tasksC)]
            if len(C_coords) < len(tasksC):
                remain2 = [c for c in coords if not any(_array_equal(c, x) for x in B_coords)]
                others = [c for c in remain2 if not any(_array_equal(c, x) for x in C_coords)]
                others.sort(key=prefC)
                need = len(tasksC) - len(C_coords)
                C_coords += others[:need]
                if len(C_coords) < len(tasksC):
                    free_all2 = [list(p) for p in _np.argwhere(warehouse_copy == 0)]
                    others2 = [c for c in free_all2 if not any(_array_equal(c, x) for x in C_coords)]
                    others2.sort(key=prefC)
                    C_coords += others2[:(len(tasksC)-len(C_coords))]
            for t, c in zip(tasksC, C_coords):
                warehouse_copy[tuple(c)] = t['pallet_type_info']['id']
                assigned_slots[t['id']] = c

            # TypeA
            free_all = [tuple(p) for p in _np.argwhere(warehouse_copy == 0)]
            zoneA_all = [list(c) for c in free_all if in_box(c, PREF_ZONE_A)]
            if len(zoneA_all) >= len(tasksA):
                A_coords = sorted(zoneA_all, key=prefA_zone)[:len(tasksA)]
            else:
                remain3 = [c for c in coords if not any(_array_equal(c, x) for x in (B_coords + C_coords))]
                zoneA_from_remain = [c for c in remain3 if in_box(c, PREF_ZONE_A)]
                A_take = sorted(zoneA_from_remain, key=prefA_zone)
                need = len(tasksA) - len(A_take)
                if need > 0:
                    free_all2 = [list(p) for p in _np.argwhere(warehouse_copy == 0)]
                    others = sorted([c for c in free_all2 if not any(_array_equal(c, x) for x in A_take)], key=prefA_fallback)
                    A_take += others[:need]
                A_coords = A_take
            for t, c in zip(tasksA, A_coords):
                warehouse_copy[tuple(c)] = t['pallet_type_info']['id']
                assigned_slots[t['id']] = c

        elif objective == "安全":
            remain = coords[:]
            midx = (W_COLS - 1) / 2.0
            zA_target = 1.5
            zB_target = 8.5
            zC_target = 13.5

            def center_cost(c):
                return abs(c[0] - midx)
            def z_cost(c, zt):
                return (c[2] - zt) ** 2
            def centroid(points):
                if not points:
                    return None
                arr = _np.array(points, dtype=float)
                return arr.mean(axis=0)
            def compact_cost(c, C_pts):
                cen = centroid(C_pts)
                if cen is None:
                    return 0.0
                return float(_np.linalg.norm(_np.array(c) - cen))

            A_pos, B_pos, C_pos = [], [], []

            def feas_A(c):
                return all(_cheby(c, p) >= 2 for p in A_pos)
            def feas_B(c):
                return all(_manhattan(c, p) >= 2 for p in B_pos)

            # TypeA
            A_coords = []
            for t in tasksA:
                feas = [c for c in remain if feas_A(c)]
                if not feas:
                    if A_pos:
                        c = max(remain, key=lambda x: min([_cheby(x, p) for p in A_pos]))
                    else:
                        c = remain[0] if remain else coords[0]
                else:
                    c = min(feas, key=lambda x: 1.5 * z_cost(x, zA_target) + 1.2 * center_cost(x))
                A_coords.append(c)
                A_pos.append(c)
                remain = _take_from(remain, [c])
                warehouse_copy[tuple(c)] = t['pallet_type_info']['id']
                assigned_slots[t['id']] = c

            # TypeB
            B_coords = []
            def b_spread_cost(c):
                if not B_pos:
                    return 0.0
                nearest = min(_manhattan(c, p) for p in B_pos)
                if nearest >= 2:
                    return 0.0
                return (2 - nearest) * 15.0

            for t in tasksB:
                feas = [c for c in remain if feas_B(c)]
                if not feas:
                    if B_pos and remain:
                        c = max(remain, key=lambda x: min([_manhattan(x, p) for p in B_pos]))
                    else:
                        c = remain[0] if remain else coords[0]
                else:
                    c = min(feas, key=lambda x:
                            1.0 * z_cost(x, zB_target) +
                            1.2 * center_cost(x) +
                            0.8 * b_spread_cost(x))
                B_coords.append(c)
                B_pos.append(c)
                remain = _take_from(remain, [c])
                warehouse_copy[tuple(c)] = t['pallet_type_info']['id']
                assigned_slots[t['id']] = c

            # TypeC
            for t in tasksC:
                if not remain:
                    break
                c = min(remain, key=lambda x:
                        1.5 * z_cost(x, zC_target) +
                        1.2 * center_cost(x) +
                        2.0 * compact_cost(x, C_pos))
                C_pos.append(c)
                remain = _take_from(remain, [c])
                warehouse_copy[tuple(c)] = t['pallet_type_info']['id']
                assigned_slots[t['id']] = c

        return warehouse_copy, assigned_slots

    def get_single_objective_layout(self, tasks: list, objective: str):
        """获取单目标优化结果（带缓存）"""
        if objective not in self.reference_layouts:
            state, mapping = self.perform_single_objective_optimization(tasks, objective)
            cached_state = state.copy()
            cached_mapping = {tid: np.array(coords, dtype=int) for tid, coords in mapping.items()}
            self.reference_layouts[objective] = (cached_state, cached_mapping)
        state, mapping = self.reference_layouts[objective]
        state_copy = state.copy()
        mapping_copy = {tid: coords.copy() for tid, coords in mapping.items()}
        return state_copy, mapping_copy

    def perform_multi_objective_placement(self, tasks: list):
        """多目标混合策略"""
        warehouse_copy = self.warehouse_state.copy()
        assigned_slots = {}

        tasksA = [t for t in tasks if t['pallet_type_info']['name'] == 'TypeA']
        tasksB = [t for t in tasks if t['pallet_type_info']['name'] == 'TypeB']
        tasksC = [t for t in tasks if t['pallet_type_info']['name'] == 'TypeC']

        # 获取单目标优化结果
        _, eff_mapping = self.get_single_objective_layout(tasks, "效率")
        _, safe_mapping = self.get_single_objective_layout(tasks, "安全")

        occupied = set()

        # TypeC使用效率优化
        for t in tasksC:
            if t['id'] in eff_mapping:
                coord = tuple(eff_mapping[t['id']])
                warehouse_copy[coord] = t['pallet_type_info']['id']
                assigned_slots[t['id']] = list(coord)
                occupied.add(coord)

        # TypeA使用安全优化
        for t in tasksA:
            if t['id'] in safe_mapping:
                coord = tuple(safe_mapping[t['id']])
                if coord in occupied:
                    free = [tuple(p) for p in np.argwhere(warehouse_copy == 0)]
                    if free:
                        coord = min(free, key=lambda c: np.sum(np.abs(np.array(c) - np.array(coord))))
                warehouse_copy[coord] = t['pallet_type_info']['id']
                assigned_slots[t['id']] = list(coord)
                occupied.add(coord)

        # TypeB使用效率优化+安全约束
        B_pos = []
        def _manhattan(a, b):
            return int(np.sum(np.abs(np.array(a) - np.array(b))))
        def check_safety(c):
            return all(_manhattan(c, p) >= 2 for p in B_pos)
        def spread_penalty(c):
            if not B_pos:
                return 0.0
            nearest = min(_manhattan(c, p) for p in B_pos)
            gap = 4
            if nearest >= gap:
                return 0.0
            return (gap - nearest) * 3.0

        for t in tasksB:
            if t['id'] in eff_mapping:
                coord = tuple(eff_mapping[t['id']])
                if coord in occupied:
                    free = [tuple(p) for p in np.argwhere(warehouse_copy == 0)]
                    safe_free = [c for c in free if check_safety(c)]
                    if safe_free:
                        coord = min(safe_free, key=lambda c:
                                   np.sum(np.abs(np.array(c) - np.array(coord))) + 0.5 * spread_penalty(c))
                    else:
                        if free:
                            coord = min(free, key=lambda c: np.sum(np.abs(np.array(c) - np.array(coord))))
                else:
                    if not check_safety(coord):
                        free = [tuple(p) for p in np.argwhere(warehouse_copy == 0)]
                        safe_free = [c for c in free if check_safety(c)]
                        if safe_free:
                            coord = min(safe_free, key=lambda c:
                                       np.sum(np.abs(np.array(c) - np.array(coord))) + 0.5 * spread_penalty(c))
                warehouse_copy[coord] = t['pallet_type_info']['id']
                assigned_slots[t['id']] = list(coord)
                occupied.add(coord)
                B_pos.append(coord)

        return warehouse_copy, assigned_slots

    def get_optimized_inbound_locations(self, num_tasks, pallet_types_sequence):
        """使用GWO多目标优化生成入库坐标（C. 写回状态）"""
        # 构建任务列表
        tasks = []
        for i, ptype in enumerate(pallet_types_sequence):
            type_info = next(pt for pt in PALLET_TYPES if pt['name'] == ptype)
            # 根据类型选择入库台
            if ptype == 'TypeA':
                initial_station = WAREHOUSE_STATIONS['入库'][0]
            elif ptype == 'TypeB':
                initial_station = WAREHOUSE_STATIONS['入库'][1]
            else:
                initial_station = WAREHOUSE_STATIONS['入库'][2]

            tasks.append({
                'id': i + 1,
                'pallet_type_info': type_info,
                'initial_station': initial_station
            })

        # 执行多目标优化
        _, assigned_slots = self.perform_multi_objective_placement(tasks)

        # 转换为(x,z,y)格式并写回状态
        optimized_coords = []
        for i in range(1, len(tasks) + 1):
            if i in assigned_slots:
                coord = assigned_slots[i]
                x, y, z = coord

                # C. 写回warehouse_state
                if self.warehouse_state[x, y, z] != 0:
                    print(f"[WARNING] Slot {coord} already occupied, finding alternative...")
                    # 寻找替代位置
                    empty_positions = np.argwhere(self.warehouse_state == 0)
                    if len(empty_positions) > 0:
                        alt_pos = empty_positions[0]
                        x, y, z = alt_pos
                        coord = [int(x), int(y), int(z)]

                self.warehouse_state[x, y, z] = tasks[i-1]['pallet_type_info']['id']
                optimized_coords.append((int(x), int(z), int(y)))  # (列, 层, 排)
            else:
                # 回退到随机坐标
                empty_positions = np.argwhere(self.warehouse_state == 0)
                if len(empty_positions) > 0:
                    pos = empty_positions[0]
                    x, y, z = pos
                    self.warehouse_state[x, y, z] = tasks[i-1]['pallet_type_info']['id']
                    optimized_coords.append((int(x), int(z), int(y)))

        return optimized_coords

    def get_random_inbound_locations(self, num_tasks, pallet_types_sequence):
        """随机生成入库坐标"""
        empty_positions = np.argwhere(self.warehouse_state == 0)

        if len(empty_positions) < num_tasks:
            num_tasks = len(empty_positions)

        random_coords = []
        selected_indices = np.random.choice(len(empty_positions), num_tasks, replace=False)

        for i, ptype in enumerate(pallet_types_sequence[:num_tasks]):
            pos = empty_positions[selected_indices[i]]
            x, y, z = pos
            coord = (int(x), int(z), int(y))  # (列, 层, 排)
            random_coords.append(coord)
            # 更新仓库状态
            self.warehouse_state[x, y, z] = next(pt['id'] for pt in PALLET_TYPES if pt['name'] == ptype)

        return random_coords


# ==================== 任务生成 ====================
def generate_task_sequence(num_tasks, imported_count, use_gwo_inbound=False, gwo_optimizer=None):
    """生成任务序列"""
    tasks = []
    remaining_import = max(10 - imported_count, 0)

    task_plan = []
    pallet_types_for_inbound = []

    for _ in range(num_tasks):
        if remaining_import > 0 or not INBOUND_HISTORY:
            task_type = 'Inbound'
            remaining_import = max(remaining_import - 1, 0)
            imported_count += 1
            pallet_type = random.choice(['TypeA', 'TypeB', 'TypeC'])
            pallet_types_for_inbound.append(pallet_type)
        else:
            task_type = random.choice(['Inbound', 'Outbound'])
            if task_type == 'Inbound':
                pallet_type = random.choice(['TypeA', 'TypeB', 'TypeC'])
                pallet_types_for_inbound.append(pallet_type)
                imported_count += 1
        task_plan.append(task_type)

    # 生成入库坐标
    inbound_coords = []
    if pallet_types_for_inbound:
        if use_gwo_inbound and gwo_optimizer is not None:
            inbound_coords = gwo_optimizer.get_optimized_inbound_locations(
                len(pallet_types_for_inbound), pallet_types_for_inbound
            )
        else:
            inbound_coords = gwo_optimizer.get_random_inbound_locations(
                len(pallet_types_for_inbound), pallet_types_for_inbound
            ) if gwo_optimizer else []

    # 组装任务
    inbound_idx = 0
    for i, task_type in enumerate(task_plan):
        if task_type == 'Inbound':
            pickup_end = random.choice(WAREHOUSE_COORDS['Inbound'])
            if inbound_idx < len(inbound_coords):
                dropoff_end = inbound_coords[inbound_idx]
                inbound_idx += 1
            else:
                dropoff_end = (random.randint(0, 37), random.randint(0, 15), 0)

            INBOUND_HISTORY.append({
                'location': dropoff_end,
                'timestamp': datetime.now(),
                'pallet_type': pallet_types_for_inbound[inbound_idx - 1] if inbound_idx > 0 else 'Unknown'
            })

            tasks.append({
                'pickup_end': pickup_end,
                'dropoff_end': dropoff_end,
                'type': task_type,
                'pallet_type': pallet_types_for_inbound[inbound_idx - 1] if inbound_idx > 0 else 'Unknown'
            })
        else:  # Outbound
            try:
                used_record = INBOUND_HISTORY.popleft()
                pickup_end = used_record['location']
                dropoff_end = random.choice(WAREHOUSE_COORDS['Outbound'])
                pallet_type = used_record.get('pallet_type', 'Unknown')
            except IndexError:
                task_type = 'Inbound'
                pickup_end = random.choice(WAREHOUSE_COORDS['Inbound'])
                dropoff_end = (random.randint(0, 37), random.randint(0, 15), 0)
                pallet_type = random.choice(['TypeA', 'TypeB', 'TypeC'])

            tasks.append({
                'pickup_end': pickup_end,
                'dropoff_end': dropoff_end,
                'type': task_type,
                'pallet_type': pallet_type
            })

    return tasks, imported_count


# ==================== A. GA部分（链式起点修复版）====================
def calculate_coordinates(task_sequence, tasks, prev_end=None, chain_aware=True):
    """
    A. 链式起点：严格按任务语义生成四点坐标，支持链式起点

    Args:
        task_sequence: 任务序列索引
        tasks: 任务列表
        prev_end: 上一任务的终点坐标
        chain_aware: 是否启用链式起点逻辑

    Returns:
        coordinates: 包含approach_delta的坐标字典列表
    """
    if prev_end is None:
        prev_end = tuple(CONFIG['chain']['home_origin'])

    coordinates = []
    current_end = prev_end

    for idx in task_sequence:
        t = tasks[idx]

        # 统一链式起点：本任务的 Pickup_Start = 上一任务的 Dropoff_End
        pickup_start_chain = current_end

        if t['type'] == 'Inbound':
            # 入库：从入库台取货 → 送到库位
            pickup_end    = tuple(t['pickup_end'])      # 入库台
            dropoff_start = pickup_end                  # 规则②：dropoff_start = pickup_end
            dropoff_end   = tuple(t['dropoff_end'])     # 库位
        else:  # Outbound
            # 出库：从库位取货 → 送到出库台
            pickup_end    = tuple(t['pickup_end'])      # 库位
            dropoff_start = pickup_end                  # 规则③：dropoff_start = pickup_end
            dropoff_end   = tuple(t['dropoff_end'])     # 出库台

        # 应用链式起点
        pickup_start = tuple(pickup_start_chain)

        # 计算approach_delta（仅用于统计，不再叠加到特征）
        if chain_aware and CONFIG['chain']['enable']:
            approach_delta = tuple(
                pickup_end[i] - pickup_start[i] for i in range(3)
            )
            # 统计链式移动距离
            approach_dist = sum(abs(d) for d in approach_delta)
            STATS['chain_approach_distances'].append(approach_dist)
        else:
            approach_delta = (0, 0, 0)


        coordinates.append({
            'type': t['type'],
            'pallet_type': t.get('pallet_type', 'Unknown'),
            'pickup_start': pickup_start,
            'pickup_end': pickup_end,
            'dropoff_start': dropoff_start,
            'dropoff_end': dropoff_end,
            'approach_delta': approach_delta  # 新增：链式起点增量
        })

        current_end = dropoff_end

    # 调试日志：打印首条和末条四点坐标
    if coordinates and CONFIG.get('debug', {}).get('print_coords', False):
        print(f"[DBG] 批次任务数: {len(coordinates)}")
        print(f"[DBG] #1 {coordinates[0]}")
        if len(coordinates) > 1:
            print(f"[DBG] #{len(coordinates)} {coordinates[-1]}")

    return coordinates




def validate_coordinates(coordinates):
    """
    验证四点坐标规则
    
    验证清单：
    1) 第一条任务的 Pickup_Start 是否为 (0,0,0)？
    2) 入库任务验证
    3) 出库任务验证
    4) 任务 i 的 Pickup_Start == 任务 i-1 的 Dropoff_End
    """
    if not coordinates:
        return True, []
    
    errors = []
    
    # 规则1：第一条任务的 Pickup_Start 检查（可选）
    # 注意：在批次处理中，只有整个scenario的第一批次第一任务才应从home_origin开始
    # 此处不强制检查，由调用者决定是否验证
    
    # 规则2和3：验证每个任务的坐标规则
    for i, coord in enumerate(coordinates):
        # 验证 dropoff_start == pickup_end
        if tuple(coord['dropoff_start']) != tuple(coord['pickup_end']):
            errors.append(f"任务{i+1} dropoff_start != pickup_end")
        
        # 验证入库任务
        if coord['type'] == 'Inbound':
            # pickup_end 应该是入库台坐标
            if tuple(coord['pickup_end']) not in [tuple(c) for c in WAREHOUSE_COORDS['Inbound']]:
                errors.append(f"任务{i+1} 入库任务的 pickup_end 不在入库台列表中")
            
            # dropoff_end 应该是库内坐标
            x, z, y = coord['dropoff_end']
            if not (0 <= x < W_COLS and 0 <= z < W_LEVELS and y == 0):
                errors.append(f"任务{i+1} 入库任务的 dropoff_end {coord['dropoff_end']} 不在库内")
        
        # 验证出库任务
        elif coord['type'] == 'Outbound':
            # pickup_end 应该是库内坐标
            x, z, y = coord['pickup_end']
            if not (0 <= x < W_COLS and 0 <= z < W_LEVELS and y == 0):
                errors.append(f"任务{i+1} 出库任务的 pickup_end {coord['pickup_end']} 不在库内")
            
            # dropoff_end 应该是出库台坐标
            if tuple(coord['dropoff_end']) not in [tuple(c) for c in WAREHOUSE_COORDS['Outbound']]:
                errors.append(f"任务{i+1} 出库任务的 dropoff_end 不在出库台列表中")
    
    # 规则4：验证链式连接
    for i in range(1, len(coordinates)):
        prev_dropoff_end = tuple(coordinates[i-1]['dropoff_end'])
        curr_pickup_start = tuple(coordinates[i]['pickup_start'])
        if prev_dropoff_end != curr_pickup_start:
            errors.append(f"任务{i+1} pickup_start {curr_pickup_start} != 任务{i} dropoff_end {prev_dropoff_end}")
    
    return len(errors) == 0, errors


def calculate_features(coordinates):
    """
    A. 将坐标转换为模型特征，合并approach_delta到首段

    Args:
        coordinates: 包含approach_delta的坐标字典列表

    Returns:
        features: 特征向量列表
    """
    features = []
    for coord in coordinates:
        # 基础移动计算
        pickup_delta = tuple(
            coord['pickup_end'][i] - coord['pickup_start'][i] for i in range(3)
        )
        dropoff_delta = tuple(
            coord['dropoff_end'][i] - coord['dropoff_start'][i] for i in range(3)
        )

        # 已用链式起点：pickup_delta = pickup_end - pickup_start 已包含从上一次Dropoff_End到本次Pickup_End的全程
        # 不再二次叠加 approach_delta，避免双计
        combined_pickup_delta = pickup_delta

        # 转换为物理距离特征（简化版，保持原模型兼容性）
        x_pickup = round(abs(2.34 + (combined_pickup_delta[0] - 1) * (0.85 + 0.08)), 2)
        x_dropoff = round(abs(2.34 + (dropoff_delta[0] - 1) * (0.85 + 0.08)), 2)
        y_pickup = round(abs(-0.35 + (combined_pickup_delta[1] - 1) * (0.75 + 0.02)), 2)
        y_dropoff = round(abs(-0.35 + (dropoff_delta[1] - 1) * (0.75 + 0.02)), 2)

        features.append([x_pickup, x_dropoff, y_pickup, y_dropoff])

    return features


def setup_ga(tasks, prev_end):
    """配置GA工具箱（支持链式起点）"""
    toolbox = base.Toolbox()
    toolbox.register('indices', random.sample, range(len(tasks)), len(tasks))
    toolbox.register('individual', tools.initIterate, creator.Individual, toolbox.indices)
    toolbox.register('population', tools.initRepeat, list, toolbox.individual)

    def evaluate(individual):
        """A. 链式起点的适应度函数"""
        coords = calculate_coordinates(
            individual, tasks, prev_end,
            chain_aware=CONFIG['chain']['enable']
        )
        features = calculate_features(coords)
        # B. 使用批量推理
        times = predict_times_batch(features)
        return (float(times.sum()),)

    toolbox.register('evaluate', evaluate)
    toolbox.register('mate', full_crossover)
    toolbox.register('mutate', adaptive_inversion, indpb=CONFIG['ga']['mut_indpb'])
    toolbox.register('select', tools.selTournament, tournsize=CONFIG['ga']['tournament_size'])
    return toolbox


def full_crossover(ind1, ind2):
    """完全交叉算子"""
    size = len(ind1)
    child1 = [None] * size
    child2 = [None] * size

    for i in range(size):
        if random.random() < 0.5:
            child1[i], child2[i] = ind1[i], ind2[i]
        else:
            child1[i], child2[i] = ind2[i], ind1[i]

    def repair(child, parent):
        missing = [gene for gene in parent if gene not in child]
        duplicates = [gene for gene in child if child.count(gene) > 1]
        repair_indices = [i for i, gene in enumerate(child) if gene is None or gene in duplicates]
        for i in repair_indices:
            if missing:
                child[i] = missing.pop(0)
        seen = set()
        final_child = []
        for item in child:
            if item not in seen:
                final_child.append(item)
                seen.add(item)
        missing = [gene for gene in parent if gene not in final_child]
        final_child.extend(missing)
        return final_child

    ind1[:] = repair(child1, ind1)
    ind2[:] = repair(child2, ind1)
    return ind1, ind2


def adaptive_inversion(individual, indpb):
    """自适应反转变异"""
    global CURRENT_GEN, MAX_GEN
    adaptive_prob = indpb * (1 - CURRENT_GEN / MAX_GEN)
    if random.random() < adaptive_prob:
        size = len(individual)
        if size > 1:
            i, j = sorted(random.sample(range(size), 2))
            individual[i:j+1] = reversed(individual[i:j+1])
    return (individual,)


def run_ga_optimization(tasks, prev_end, verbose=False):
    """运行GA/IGA优化（支持链式起点和批推理）"""
    
    # 根据配置选择优化器
    optimizer = CONFIG.get('optimizer', 'ga')
    
    if optimizer == 'iga':
        # 使用IGA
        try:
            best_individual, best_time, log = improved_genetic_algorithm(
                tasks, prev_end=prev_end, seed=None
            )
            # 将IGA日志转换为GA格式以便统计
            STATS['ga_generations'].append(log.get('best_time', []))
            return best_individual, best_time
        except Exception as e:
            print(f"[ERROR] IGA运行失败: {e}")
            print("[INFO] 回退到标准GA")
            optimizer = 'ga'
    
    # 使用标准GA
    if optimizer == 'ga':
        global CURRENT_GEN
        toolbox = setup_ga(tasks, prev_end)
        population = toolbox.population(n=CONFIG['ga']['pop_size'])
        hof = tools.HallOfFame(1)

        invalid_ind = [ind for ind in population if not ind.fitness.valid]
        fitnesses = list(map(toolbox.evaluate, invalid_ind))
        for ind, fit in zip(invalid_ind, fitnesses):
            ind.fitness.values = fit
        hof.update(population)

        gen_stats = []
        for gen in range(1, MAX_GEN + 1):
            CURRENT_GEN = gen
            offspring = toolbox.select(population, len(population))
            offspring = list(map(toolbox.clone, offspring))

            for child1, child2 in zip(offspring[::2], offspring[1::2]):
                if random.random() < CONFIG['ga']['cx_prob']:
                    toolbox.mate(child1, child2)
                    del child1.fitness.values
                    del child2.fitness.values

            for mutant in offspring:
                if random.random() < CONFIG['ga']['mut_prob']:
                    toolbox.mutate(mutant)
                    del mutant.fitness.values

            invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
            fitnesses = list(map(toolbox.evaluate, invalid_ind))
            for ind, fit in zip(invalid_ind, fitnesses):
                ind.fitness.values = fit

            population[:] = offspring
            hof.update(population)

            # F. 统计信息收集
            fits = [ind.fitness.values[0] for ind in population]
            gen_stats.append({
                'gen': gen,
                'best': min(fits),
                'mean': np.mean(fits),
                'std': np.std(fits)
            })

        STATS['ga_generations'].append(gen_stats)

        best_individual = hof[0]
        best_time = hof[0].fitness.values[0]
        
        # 验证最优解的坐标规则（批次内验证，不检查首任务起点）
        if CONFIG['debug']['validate_coords'] and CONFIG['debug'].get('validate_ga_batches', False):
            best_coords = calculate_coordinates(
                best_individual, tasks, prev_end,
                chain_aware=CONFIG['chain']['enable']
            )
            is_valid, errors = validate_coordinates(best_coords)
            if not is_valid and CONFIG['debug']['print_validation_stats']:
                print(f"[WARN] GA批次坐标验证发现问题:")
                for err in errors[:3]:  # 只打印前3个错误
                    print(f"  - {err}")
        
        return best_individual, best_time


# ==================== 补丁新增：中文入库货位坐标表导出 ====================
def _type_meta(pt_name):
    """获取货物类型元数据"""
    for x in PALLET_TYPES:
        if x['name'] == pt_name:
            return x.get('weight'), x.get('risk_level'), x.get('outbound_freq')
    return None, None, None


def save_inbound_table_cn(scenario_results, out_path=None):
    """导出中文入库货位坐标表"""
    s4 = scenario_results.get('Scenario4_GWO_GA') or \
         scenario_results.get('Scenario_4') or \
         list(scenario_results.values())[-1]
    tasks = s4['tasks']
    rows, gid = [], 1
    for t in tasks:
        if t.get('Task_Type') != 'Inbound' and t.get('type') != 'Inbound':
            continue
        pt = t.get('Pallet_Type') or t.get('pallet_type', 'Unknown')
        w, r, f = _type_meta(pt)
        init_station = tuple(t.get('Pickup_Start') or t.get('pickup_start') or t.get('pickup_end'))
        gwo_slot     = tuple(t.get('Dropoff_End') or t.get('dropoff_end'))
        rows.append({
            '货物ID': gid,
            '货物类型': pt,
            '货物重量': w,
            '货物风险': r,
            '出库频率': f,
            '初始入库台位置': init_station,
            'GWO优化货位坐标': gwo_slot,
        })
        gid += 1
    df = pd.DataFrame(rows)
    if out_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(OUTPUT_DIR, f'GWO_Inbound_Locations_CN_{timestamp}.csv')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f'  [OK] 已生成中文入库货位坐标表: {out_path}')


# ==================== 四种情景实验 ====================
def run_scenario_experiment():
    """运行四种情景对比实验"""
    print("=" * 80)
    print("仓储优化集成实验 - 四种情景对比（v3-chained 链式四点坐标修复版）")
    print("=" * 80)
    print("情景一（基准组）：入库随机 + 出库随机")
    print("情景二（仅入库优化）：入库GWO优化 + 出库随机")
    print("情景三（仅出库优化）：入库随机 + 出库GA优化")
    print("情景四（双重优化）：入库GWO优化 + 出库GA优化")
    print("=" * 80)

    scenario_results = {
        'Scenario1_Random_Random': {'time': 0, 'tasks': []},
        'Scenario2_GWO_Random': {'time': 0, 'tasks': []},
        'Scenario3_Random_GA': {'time': 0, 'tasks': []},
        'Scenario4_GWO_GA': {'time': 0, 'tasks': []}
    }

    scenarios = [
        ('Scenario1_Random_Random', False, False, '情景一：入库随机 + 出库随机'),
        ('Scenario2_GWO_Random', True, False, '情景二：入库GWO优化 + 出库随机'),
        ('Scenario3_Random_GA', False, True, '情景三：入库随机 + 出库GA优化'),
        ('Scenario4_GWO_GA', True, True, '情景四：入库GWO优化 + 出库GA优化')
    ]

    for scenario_name, use_gwo, use_ga, description in scenarios:
        print(f"\n{'=' * 80}")
        print(f"正在运行：{description}")
        print(f"{'=' * 80}")

        # 重置全局状态
        INBOUND_HISTORY.clear()
        global _ONNX_CACHE
        _ONNX_CACHE.clear()

        gwo_optimizer = GWOStorageOptimizer()
        total_tasks_processed = 0
        imported_count = 0
        prev_end = tuple(CONFIG['chain']['home_origin'])
        total_time = 0.0
        cycle_count = 0
        all_tasks_data = []

        while total_tasks_processed < TOTAL_TASKS_TARGET:
            remaining = TOTAL_TASKS_TARGET - total_tasks_processed
            batch_size = min(random.randint(5, 20), remaining)

            tasks, imported_count = generate_task_sequence(
                batch_size, imported_count, use_gwo, gwo_optimizer
            )

            if not tasks:
                continue

            total_tasks_processed += len(tasks)

            if use_ga:
                best_sequence, batch_time = run_ga_optimization(tasks, prev_end)
            else:
                best_sequence = list(range(len(tasks)))
                coords = calculate_coordinates(
                    best_sequence, tasks, prev_end,
                    chain_aware=CONFIG['chain']['enable']
                )
                features = calculate_features(coords)
                times = predict_times_batch(features)
                batch_time = float(times.sum())

            total_time += batch_time

            best_coords = calculate_coordinates(
                best_sequence, tasks, prev_end,
                chain_aware=CONFIG['chain']['enable']
            )
            for coord in best_coords:
                all_tasks_data.append({
                    'Task_Type': coord['type'],
                    'Pallet_Type': coord['pallet_type'],
                    'Pickup_Start': coord['pickup_start'],
                    'Pickup_End': coord['pickup_end'],
                    'Dropoff_Start': coord['dropoff_start'],
                    'Dropoff_End': coord['dropoff_end']
                })

            prev_end = best_coords[-1]['dropoff_end']
            cycle_count += 1

            if cycle_count % 5 == 0 or total_tasks_processed >= TOTAL_TASKS_TARGET:
                print(f"  周期 {cycle_count}: 批次{len(tasks)}任务, 批次时间{batch_time/60:.2f}min, "
                      f"累计{total_tasks_processed}/{TOTAL_TASKS_TARGET}, 总时间{total_time/60:.2f}min")

        scenario_results[scenario_name]['time'] = total_time
        scenario_results[scenario_name]['tasks'] = all_tasks_data

        print(f"\n{description} 完成!")
        print(f"总运行时间: {total_time/60:.2f} 分钟 ({total_time:.2f} 秒)")
        print(f"总任务数: {total_tasks_processed}")
        print(f"总周期数: {cycle_count}")

    # 输出对比结果
    print("\n" + "=" * 80)
    print("四种情景运行时间对比")
    print("=" * 80)

    for scenario_name, use_gwo, use_ga, description in scenarios:
        time_sec = scenario_results[scenario_name]['time']
        time_min = time_sec / 60
        print(f"{description}: {time_min:.2f} 分钟 ({time_sec:.2f} 秒)")

    baseline_time = scenario_results['Scenario1_Random_Random']['time']
    print(f"\n相对于基准组（情景一）的改进:")
    for scenario_name, _, _, description in scenarios[1:]:
        time_sec = scenario_results[scenario_name]['time']
        improvement = (baseline_time - time_sec) / baseline_time * 100
        print(f"{description}: {improvement:+.2f}%")

    # F. 输出统计信息
    print_statistics()

    # 保存结果
    save_results_to_csv(scenario_results)
    save_inbound_table_cn(scenario_results)
    plot_scenario_comparison(scenario_results, scenarios)

    return scenario_results


# ==================== F. 统计信息输出 ====================
def print_statistics():
    """输出可观测性统计信息"""
    print("\n" + "=" * 80)
    print("性能统计信息")
    # 验证统计
    if STATS['validation_passed'] + STATS['validation_failed'] > 0:
        total_validations = STATS['validation_passed'] + STATS['validation_failed']
        pass_rate = STATS['validation_passed'] / total_validations * 100
        print(f"四点坐标规则验证:")
        print(f"  通过: {STATS['validation_passed']}/{total_validations} ({pass_rate:.1f}%)")
        if STATS['validation_failed'] > 0:
            print(f"  失败: {STATS['validation_failed']}")
        print()

    print("=" * 80)

    # ONNX缓存统计
    total_requests = STATS['onnx_cache_hits'] + STATS['onnx_cache_misses']
    if total_requests > 0:
        hit_rate = STATS['onnx_cache_hits'] / total_requests * 100
        print(f"ONNX推理缓存命中率: {hit_rate:.2f}%")
        print(f"  命中次数: {STATS['onnx_cache_hits']}")
        print(f"  未命中次数: {STATS['onnx_cache_misses']}")

    # 批次大小统计
    if STATS['onnx_batch_sizes']:
        avg_batch = np.mean(STATS['onnx_batch_sizes'])
        print(f"平均批推理大小: {avg_batch:.2f}")
        print(f"  最大批次: {max(STATS['onnx_batch_sizes'])}")
        print(f"  总批次数: {len(STATS['onnx_batch_sizes'])}")

    # 链式移动统计
    if STATS['chain_approach_distances']:
        avg_approach = np.mean(STATS['chain_approach_distances'])
        total_approach = np.sum(STATS['chain_approach_distances'])
        print(f"链式起点平均移动距离: {avg_approach:.2f}")
        print(f"  总移动距离: {total_approach:.2f}")
        print(f"  任务数: {len(STATS['chain_approach_distances'])}")

    print("=" * 80)


# ==================== CSV 输出 ====================
def save_results_to_csv(scenario_results):
    """D. 保存实验结果到CSV文件（健壮化版）"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"\n正在保存CSV文件到: {OUTPUT_DIR}")

    scenario1_data = scenario_results['Scenario1_Random_Random']['tasks']
    df1 = pd.DataFrame(scenario1_data)
    csv1_path = os.path.join(OUTPUT_DIR, f'Scenario1_Unoptimized_Tasks_{timestamp}.csv')
    df1.to_csv(csv1_path, index=False, encoding='utf-8-sig')
    print(f"  [OK] 情景一（未优化）任务总表已保存: {csv1_path}")

    scenario4_data = scenario_results['Scenario4_GWO_GA']['tasks']
    df4 = pd.DataFrame(scenario4_data)
    csv4_path = os.path.join(OUTPUT_DIR, f'Scenario4_Fully_Optimized_Tasks_{timestamp}.csv')
    df4.to_csv(csv4_path, index=False, encoding='utf-8-sig')
    print(f"  [OK] 情景四（全优化）任务总表已保存: {csv4_path}")

    inbound_only = [task for task in scenario4_data if task['Task_Type'] == 'Inbound']
    df_inbound = pd.DataFrame(inbound_only)
    csv_inbound_path = os.path.join(OUTPUT_DIR, f'GWO_Inbound_Locations_{timestamp}.csv')
    df_inbound.to_csv(csv_inbound_path, index=False, encoding='utf-8-sig')
    print(f"  [OK] GWO入库货位表已保存: {csv_inbound_path}")

    summary_data = []
    for scenario_name, result in scenario_results.items():
        summary_data.append({
            'Scenario': scenario_name,
            'Total_Time_Seconds': result['time'],
            'Total_Time_Minutes': result['time'] / 60,
            'Total_Tasks': len(result['tasks'])
        })

    df_summary = pd.DataFrame(summary_data)
    csv_summary_path = os.path.join(OUTPUT_DIR, f'Scenarios_Comparison_Summary_{timestamp}.csv')
    df_summary.to_csv(csv_summary_path, index=False, encoding='utf-8-sig')
    print(f"  [OK] 四种情景对比汇总已保存: {csv_summary_path}")
    print("\n所有CSV文件已成功保存!")


# ==================== 可视化（D. 健壮化）====================
def plot_scenario_comparison(scenario_results, scenarios):
    """绘制四种情景的对比图表（健壮化版）"""
    try:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        scenario_labels = [desc.split('：')[0] for _, _, _, desc in scenarios]
        times_minutes = [scenario_results[name]['time'] / 60 for name, _, _, _ in scenarios]

        colors = ['red', 'orange', 'lightblue', 'green']
        bars = ax1.bar(scenario_labels, times_minutes, color=colors, alpha=0.7, edgecolor='black')

        ax1.set_xlabel('情景', fontweight='bold', fontsize=12)
        ax1.set_ylabel('总运行时间（分钟）', fontweight='bold', fontsize=12)
        ax1.set_title('四种情景运行时间对比', fontweight='bold', fontsize=14)
        ax1.grid(axis='y', alpha=0.3)
        ax1.tick_params(axis='x', labelrotation=0)

        for bar, time_val in zip(bars, times_minutes):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2., height,
                    f'{time_val:.2f}', ha='center', va='bottom', fontsize=10)

        baseline_time = scenario_results['Scenario1_Random_Random']['time']
        improvements = [
            (baseline_time - scenario_results[name]['time']) / baseline_time * 100
            for name, _, _, _ in scenarios
        ]

        bar_colors = ['gray' if imp <= 0 else 'green' for imp in improvements]
        bars2 = ax2.bar(scenario_labels, improvements, color=bar_colors, alpha=0.7, edgecolor='black')
        ax2.axhline(0, color='black', linewidth=0.8, linestyle='--')

        ax2.set_xlabel('情景', fontweight='bold', fontsize=12)
        ax2.set_ylabel('相对基准改进率（%）', fontweight='bold', fontsize=12)
        ax2.set_title('优化改进分析', fontweight='bold', fontsize=14)
        ax2.grid(axis='y', alpha=0.3)
        ax2.tick_params(axis='x', labelrotation=0)

        for bar, imp_val in zip(bars2, improvements):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2., height,
                    f'{imp_val:+.2f}%', ha='center', va='bottom' if imp_val > 0 else 'top', fontsize=10)

        plt.tight_layout()

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        plot_path = os.path.join(OUTPUT_DIR, f'Scenario_Comparison_{timestamp}.png')
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"\n对比图表已保存: {plot_path}")
        plt.close()  # 无GUI环境安全关闭
    except Exception as e:
        print(f"[WARNING] 图表生成失败: {e}")


# ==================== 主程序 ====================
def main():
    """主程序入口"""
    print("\n" + "=" * 80)
    print("启动仓储优化集成实验系统 - v4-IGA改进遗传算法版")
    print("=" * 80)
    print(f"随机种子: {RANDOM_SEED}")
    print(f"目标任务总数: {TOTAL_TASKS_TARGET}")
    print(f"仓库规模: {W_COLS} 列 × {W_ROWS} 排 × {W_LEVELS} 层 = {TOTAL_SLOTS} 个货位")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"\n优化参数配置:")
    print(f"  GWO 参数: 种群={CONFIG['gwo']['pop_size']}, 迭代={CONFIG['gwo']['max_iter']}")
    print(f"  GA 参数: 种群={CONFIG['ga']['pop_size']}, 代数={MAX_GEN}, 交叉率={CONFIG['ga']['cx_prob']}, 变异率={CONFIG['ga']['mut_prob']}")
    print(f"  链式起点: {'启用' if CONFIG['chain']['enable'] else '禁用'}")
    print(f"\nv3补丁改进:")
    print(f"  A. 链式起点逻辑 - 任务间衔接成本纳入优化")
    print(f"  B. ONNX批推理+缓存 - 显著提升推理性能")
    print(f"  C. 入库优化写回状态 - GWO结果同步到warehouse_state")
    print(f"  D. 路径健壮化 - 参数化配置，自动创建目录")
    print(f"  F. 参数外化+可观测性 - 配置外部化，统计信息完善")
    print(f"  G. 代码清理 - 统一随机种子，改进错误处理")
    print("=" * 80)

    start_time = time.time()
    try:
        results = run_scenario_experiment()
        end_time = time.time()
        elapsed_time = end_time - start_time

        print(f"\n{'=' * 80}")
        print(f"实验完成！总耗时: {elapsed_time/60:.2f} 分钟 ({elapsed_time/3600:.2f} 小时)")
        print(f"{'=' * 80}")

        return results
    except Exception as e:
        print(f"\n[ERROR] 实验执行失败: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
