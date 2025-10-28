import time
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import onnxruntime as ort
from deap import base, creator, tools
import random
from datetime import datetime
from collections import deque

# --- 常量与配置 ---
# ONNX 模型文件路径。
MODEL_PATH = 'C:/Users/qwmind/xgb_model_no.onnx' 

# 重要：这些归一化数值必须与训练模型时使用的数值一致。
# 当前为占位值，请用训练数据的真实均值与标准差替换。
NORMALIZATION_MEAN = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
NORMALIZATION_STD = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)

# 仓库入库与出库站点坐标。
WAREHOUSE_COORDS = {
    'Inbound': [(-1, 2, -1), (-1, 9, -1), (38, 0, -1)],
    'Outbound': [(-1, 0, -1), (-1, 7, -1), (38, 2, -1)]
}

# 用于存储最近 100 条入库任务历史的双端队列（用于出库的 FIFO 逻辑）。
INBOUND_HISTORY = deque(maxlen=100)

# 用于自适应变异算子的全局变量。
CURRENT_GEN = 0
MAX_GEN = 20  # 应与 GA 的迭代代数一致。

# --- DEAP 初始化 ---
# 为最小化问题创建 FitnessMin 类，权重 -1.0 表示最小化。
creator.create('FitnessMin', base.Fitness, weights=(-1.0,))
# 创建 Individual 类，其为表示任务序列的列表，并带有 FitnessMin 属性。
creator.create('Individual', list, fitness=creator.FitnessMin)


# --- 任务生成 ---
def generate_tasks(num_tasks, imported_count):
    """
    生成任务列表，确保入库与出库作业的平衡；
    出库任务遵循基于入库历史的 FIFO 逻辑。
    """
    tasks = []
    # 确保初始至少有 10 个入库任务以填充仓库。
    remaining_import = 10 - imported_count
    
    for _ in range(num_tasks):
        # 若未满足初始入库配额或无可用历史，则强制生成入库任务。
        if remaining_import > 0 or not INBOUND_HISTORY:
            task_type = 'Inbound'
            remaining_import = max(remaining_import - 1, 0)
            imported_count += 1
        else:
            # 在可能情况下，在入库与出库间随机选择。
            task_type = random.choice(['Inbound', 'Outbound'])

        # 根据任务类型生成坐标。
        if task_type == 'Inbound':
            pickup_end = random.choice(WAREHOUSE_COORDS['Inbound'])
            dropoff_end = (random.randint(0, 37), random.randint(0, 15), 1)
            # 记录入库任务的位置和时间戳，以供后续出库任务使用。
            INBOUND_HISTORY.append({
                'location': dropoff_end,
                'timestamp': datetime.now()
            })
        else:  # 出库任务
            try:
                # 取出最早的入库记录（FIFO）。
                used_record = INBOUND_HISTORY.popleft()
                pickup_end = used_record['location']
                dropoff_end = random.choice(WAREHOUSE_COORDS['Outbound'])
            except IndexError:
                # 回退：若队列为空，则改为生成入库任务。
                task_type = 'Inbound'
                pickup_end = random.choice(WAREHOUSE_COORDS['Inbound'])
                dropoff_end = (random.randint(0, 38), random.randint(0, 14), 1)

        tasks.append({
            'pickup_end': pickup_end,
            'dropoff_end': dropoff_end,
            'type': task_type
        })
    
    return tasks, imported_count


# --- 特征计算与预测 ---
def calculate_coordinates(task_sequence, tasks, prev_end):
    """计算序列中每个任务的起点与终点坐标。"""
    coordinates = []
    for idx in task_sequence:
        task = tasks[idx]
        pickup_start = prev_end
        pickup_end = task['pickup_end']
        dropoff_start = pickup_end
        dropoff_end = task['dropoff_end']
        coordinates.append({
            'type': task['type'],
            'pickup_start': pickup_start,
            'pickup_end': pickup_end,
            'dropoff_start': dropoff_start,
            'dropoff_end': dropoff_end
        })
        prev_end = dropoff_end
    return coordinates

def calculate_features(coordinates):
    """将坐标数据转换为预测模型所需的特征。"""
    features = []
    for coord in coordinates:
        # 这些计算与仓库布局和机器人运动方式相关。
        x_pickup = round(abs(2.34 + ((coord['pickup_end'][0] - coord['pickup_start'][0]) - 1) * (0.85 + 0.08)), 2)
        x_dropoff = round(abs(2.34 + ((coord['dropoff_end'][0] - coord['dropoff_start'][0]) - 1) * (0.85 + 0.08)), 2)
        y_pickup = round(abs(-0.35 + ((coord['pickup_end'][1] - coord['pickup_start'][1]) - 1) * (0.75 + 0.02)), 2)
        y_dropoff = round(abs(-0.35 + ((coord['dropoff_end'][1] - coord['dropoff_start'][1]) - 1) * (0.75 + 0.02)), 2)
        features.append([x_pickup, x_dropoff, y_pickup, y_dropoff])
    return features

# 初始化 ONNX 模型推理会话。
ort_session = ort.InferenceSession(MODEL_PATH)
'''
def predict_time(features):
    """使用 ONNX 模型预测一组任务的总耗时。"""
    # 将特征转换为 NumPy 数组并进行归一化。
    features_np = (np.array(features).astype(np.float32) - NORMALIZATION_MEAN) / NORMALIZATION_STD
    total_time = 0
    
    # 动态获取模型输入/输出名称。
    input_name = ort_session.get_inputs()[0].name
    output_name = ort_session.get_outputs()[0].name
    
    for feat in features_np:
        # 重塑为单条预测输入并执行推理。
        pred = ort_session.run([output_name], {input_name: feat.reshape(1, -1)})[0]
        # 从预测张量/数组中提取标量值。
        pred_value = pred.item() if isinstance(pred, np.ndarray) else float(pred)
        # 确保时间非负。
        total_time += max(pred_value, 0)
    
    return round(total_time, 2)
'''
def predict_time(features):
    # features = (np.array(features).astype(np.float32) - NORMALIZATION_MEAN) / NORMALIZATION_STD
    #np.array(features)：将输入数据 features（可能是列表、元组或其他可迭代对象）转换为 NumPy 数组。
    #.astype(np.float32)：将数组元素的数据类型强制转换为 32 位浮点数（float32）。
    features = np.array(features).astype(np.float32)
    total_time = 0
    for feat in features:
        #动态获取模型的输入/输出节点名称
        input_name = ort_session.get_inputs()[0].name
        output_name = ort_session.get_outputs()[0].name
        #feat.reshape(1, -1)：将特征重塑为二维数组；ort_session.run：执行推理，返回输出张量
        pred = ort_session.run([output_name], {input_name: feat.reshape(1, -1)})[0]
        #isinstance(pred, np.ndarray)：判断 pred 是否为 NumPy 数组类型；.item()：从 单元素 的 NumPy 数组或张量中提取标量值
        pred_value = pred.item() if isinstance(pred, np.ndarray) else float(pred)
        total_time += max(pred_value, 0)
    return round(total_time, 2)

# --- 遗传算法算子 ---
def full_crossover(ind1, ind2):
    """
    对两个个体（排列）执行均匀交叉；
    对每个位置随机从任一父代选择基因；
    通过修复机制确保子代为有效排列。
    """
    size = len(ind1)
    child1 = [None] * size
    child2 = [None] * size

    # 步骤 1：对每个位置从父代均匀随机选择基因。
    for i in range(size):
        if random.random() < 0.5:
            child1[i], child2[i] = ind1[i], ind2[i]
        else:
            child1[i], child2[i] = ind2[i], ind1[i]

    # 步骤 2：修复子代以保证为有效的排列。
    def repair(child, parent):
        missing = [gene for gene in parent if gene not in child]
        duplicates = [gene for gene in child if child.count(gene) > 1]
        
        # 收集出现重复或 None 的索引位置
        repair_indices = [i for i, gene in enumerate(child) if gene is None or gene in duplicates]
        
        # 在待修复位置填入缺失基因
        for i in repair_indices:
             if missing:
                child[i] = missing.pop(0)
        
        # 最终检查以移除剩余的重复项
        seen = set()
        final_child = []
        for item in child:
            if item not in seen:
                final_child.append(item)
                seen.add(item)
        
        # 若有元素被移除，则用剩余缺失项填充
        missing = [gene for gene in parent if gene not in final_child]
        final_child.extend(missing)
        
        return final_child

    # 修复两个子代，并原地更新个体。
    ind1[:] = repair(child1, ind1)
    ind2[:] = repair(child2, ind1) # 使用 ind1 或 ind2 作为父代均可，它们包含相同任务集合
    
    return ind1, ind2

def adaptive_inversion(individual, indpb):
    """
    执行区段反转变异，变异概率随代数递减；
    以促进前期探索、后期收敛利用。
    """
    global CURRENT_GEN, MAX_GEN
    # 变异概率随迭代进程线性下降。
    adaptive_prob = indpb * (1 - CURRENT_GEN / MAX_GEN)
    
    if random.random() < adaptive_prob:
        size = len(individual)
        if size > 1:
            # 选择两个不同索引并反转其区间。
            i, j = sorted(random.sample(range(size), 2))
            individual[i:j+1] = reversed(individual[i:j+1])
            
    return (individual,)


# --- GA 设置 ---
def setup_ga(tasks, prev_end):
    """配置 DEAP 工具箱所需的算子与函数。"""
    toolbox = base.Toolbox()
    
    # 属性生成器：创建任务索引的随机排列。
    toolbox.register('indices', random.sample, range(len(tasks)), len(tasks))
    
    # 结构初始化：创建个体与种群。
    toolbox.register('individual', tools.initIterate, creator.Individual, toolbox.indices)
    toolbox.register('population', tools.initRepeat, list, toolbox.individual)

    # 评估函数。
    def evaluate(individual):
        coords = calculate_coordinates(individual, tasks, prev_end)
        features = calculate_features(coords)
        return (predict_time(features),)

    toolbox.register('evaluate', evaluate)
    
    # 核心遗传算子。
    toolbox.register('mate', full_crossover)
    toolbox.register('mutate', adaptive_inversion, indpb=0.1)
    toolbox.register('select', tools.selTournament, tournsize=3)
    
    return toolbox


# --- 可视化与日志 ---
def plot_unoptimized_results(task_sequence, tasks, cycle, total_tasks, prev_end):
    """绘制未优化任务序列的三维路径。"""
    fig = plt.figure(figsize=(7, 7))
    fig.suptitle(f'Unoptimized Task Sequence - Cycle: {cycle+1} | Total Tasks: {total_tasks}')
    ax = fig.add_subplot(111, projection='3d')
    
    coordinates = calculate_coordinates(task_sequence, tasks, prev_end)
    
    for coord in coordinates:
        # 绘制取货路径（红色）
        ax.plot([coord['pickup_start'][0], coord['pickup_end'][0]], 
                [coord['pickup_start'][1], coord['pickup_end'][1]], 
                [coord['pickup_start'][2], coord['pickup_end'][2]], 
                'r-', marker='o', markersize=5)

        # 绘制放货路径（蓝色）
        ax.plot([coord['dropoff_start'][0], coord['dropoff_end'][0]], 
                [coord['dropoff_start'][1], coord['dropoff_end'][1]], 
                [coord['dropoff_start'][2], coord['dropoff_end'][2]], 
                'b-', marker='s', markersize=5)
    
    ax.set_xlabel('X Axis')
    ax.set_ylabel('Y Axis') # 修正后的标签
    ax.set_zlabel('Z Axis') # 修正后的标签
    plt.tight_layout()
    plt.show()

def plot_optimized_results(best_individual, tasks, logbook, cycle, total_tasks, prev_end):
    """绘制优化后的三维路径与跨代的适应度变化。"""
    fig = plt.figure(figsize=(14, 6))
    fig.suptitle(f'Optimized Task Sequence - Cycle: {cycle+1} | Total Tasks: {total_tasks}')
    
    # 子图 1：三维优化路径
    ax1 = fig.add_subplot(121, projection='3d')
    coordinates = calculate_coordinates(best_individual, tasks, prev_end)
    
    for coord in coordinates:
        ax1.plot([coord['pickup_start'][0], coord['pickup_end'][0]], 
                 [coord['pickup_start'][1], coord['pickup_end'][1]], 
                 [coord['pickup_start'][2], coord['pickup_end'][2]], 
                 'r-', marker='o', markersize=5)
        
        ax1.plot([coord['dropoff_start'][0], coord['dropoff_end'][0]], 
                 [coord['dropoff_start'][1], coord['dropoff_end'][1]], 
                 [coord['dropoff_start'][2], coord['dropoff_end'][2]], 
                 'b-', marker='s', markersize=5)
    
    ax1.set_xlabel('X Axis')
    ax1.set_ylabel('Y Axis') # 修正后的标签
    ax1.set_zlabel('Z Axis') # 修正后的标签
    ax1.set_title('Optimized Path')
    
    # 子图 2：适应度变化曲线
    ax2 = fig.add_subplot(122)
    generations = logbook.select('gen')
    min_fitness = logbook.select('min')
    ax2.plot(generations, min_fitness, 'g-', linewidth=2)
    ax2.set_xlabel('Generation')
    ax2.set_ylabel('Total Time (seconds)')
    ax2.set_title('Fitness Progression')
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()

def print_coordinates(coordinates, cycle, is_optimized=True):
    """打印任务序列的坐标细节。"""
    title = "Optimized" if is_optimized else "Unoptimized"
    print(f"\n=== Cycle {cycle} - {title} Path Coordinates ===")
    for i, coord in enumerate(coordinates, 1):
        print(f"Task {i}: {coord['type']}")
        print(f"  Pickup: {coord['pickup_start']} -> {coord['pickup_end']}")
        print(f"  Dropoff: {coord['dropoff_start']} -> {coord['dropoff_end']}")
    print("=" * 50 + "\n")


# --- 自定义进化算法循环 ---
def eaAdaptive(population, toolbox, cxpb, mutpb, ngen, stats=None, halloffame=None, verbose=False):
    """
    自定义的进化算法循环，类似 DEAP 的 eaSimple，
    但允许更新全局 CURRENT_GEN 以实现自适应变异。
    """
    global CURRENT_GEN
    logbook = tools.Logbook()
    logbook.header = ['gen', 'nevals'] + (stats.fields if stats else [])
    
    # 初始评估
    invalid_ind = [ind for ind in population if not ind.fitness.valid]
    fitnesses = list(map(toolbox.evaluate, invalid_ind))
    for ind, fit in zip(invalid_ind, fitnesses):
        ind.fitness.values = fit
        
    if halloffame is not None:
        halloffame.update(population)
        
    record = stats.compile(population) if stats else {}
    logbook.record(gen=0, nevals=len(invalid_ind), **record)
    if verbose:
        print(logbook.stream)
        
    # 主迭代循环
    for gen in range(1, ngen + 1):
        CURRENT_GEN = gen
        
        # 选择与克隆
        offspring = toolbox.select(population, len(population))
        offspring = list(map(toolbox.clone, offspring))
        
        # 交叉
        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < cxpb:
                toolbox.mate(child1, child2)
                del child1.fitness.values
                del child2.fitness.values
        
        # 变异
        for mutant in offspring:
            if random.random() < mutpb:
                toolbox.mutate(mutant)
                del mutant.fitness.values
        
        # 重新评估适应度无效的个体
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        fitnesses = list(map(toolbox.evaluate, invalid_ind))
        for ind, fit in zip(invalid_ind, fitnesses):
            ind.fitness.values = fit
            
        # 更新种群、名人堂与统计
        population[:] = offspring
        if halloffame is not None:
            halloffame.update(population)
        record = stats.compile(population) if stats else {}
        logbook.record(gen=gen, nevals=len(invalid_ind), **record)
        if verbose:
            print(logbook.stream)
            
    return population, logbook


# --- 主程序执行 ---
def main():
    """运行仿真的主函数。"""
    total_tasks_processed = 0
    cycle_count = 0
    imported_count = 0
    prev_end = (0, 0, 1)  # 机器人/叉车的初始位置。
    total_optimized_runtime_min = 0.0
    
    while total_tasks_processed < 200:
        remaining_to_generate = 200 - total_tasks_processed
        # 生成随机批量规模，确保不超过剩余总量。
        batch_size = random.randint(3, 30) if remaining_to_generate > 30 else remaining_to_generate
        
        new_tasks, imported_count = generate_tasks(batch_size, imported_count)
        
        if not new_tasks:
            continue
            
        total_tasks_processed += len(new_tasks)
        
        print(f"\n--- Processing Cycle {cycle_count+1} ({len(new_tasks)} new tasks, Total: {total_tasks_processed}) ---")
        
        # 1. 处理并展示未优化序列。
        unoptimized_sequence = list(range(len(new_tasks)))
        unoptimized_coords = calculate_coordinates(unoptimized_sequence, new_tasks, prev_end)
        unoptimized_time = predict_time(calculate_features(unoptimized_coords))
        print(f"=== Cycle {cycle_count+1} - Unoptimized ===")
        print(f"Estimated batch time: {unoptimized_time/60:.2f} minutes")
        print_coordinates(unoptimized_coords, cycle_count+1, is_optimized=False)
        plot_unoptimized_results(unoptimized_sequence, new_tasks, cycle_count, total_tasks_processed, prev_end)
        
        # 2. 运行遗传算法以寻找优化序列。
        toolbox = setup_ga(new_tasks, prev_end)
        population = toolbox.population(n=50)
        hof = tools.HallOfFame(1)
        stats = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register('avg', np.mean)
        stats.register('min', np.min)
        stats.register('max', np.max)
        
        # 运行自定义 GA 循环。
        population, logbook = eaAdaptive(
            population, toolbox,
            cxpb=0.7,   # 交叉概率
            mutpb=0.2,  # 变异概率
            ngen=MAX_GEN,
            stats=stats,
            halloffame=hof,
            verbose=False # 设为 True 可查看逐代统计信息
        )
        
        # 3. 处理并展示优化结果。
        best_individual = hof[0]
        best_coords = calculate_coordinates(best_individual, new_tasks, prev_end)
        optimized_time = hof[0].fitness.values[0]
        total_optimized_runtime_min += optimized_time / 60
        
        print(f"\n=== Cycle {cycle_count+1} - Optimized ===")
        print(f"Optimized batch time: {optimized_time/60:.2f} minutes")
        print(f"Accumulated total optimized time: {total_optimized_runtime_min:.2f} minutes")
        print(f"Optimization Improvement: {100 * (unoptimized_time - optimized_time) / unoptimized_time:.2f}%")
        print_coordinates(best_coords, cycle_count+1, is_optimized=True)
        plot_optimized_results(best_individual, new_tasks, logbook, cycle_count, total_tasks_processed, prev_end)
        
        # 更新下一轮的末端位置。
        prev_end = best_coords[-1]['dropoff_end']
        cycle_count += 1

    # 整个仿真的最终汇总。
    print("\n" + "=" * 20 + " Final Summary " + "=" * 20)
    print(f"Total tasks processed: {total_tasks_processed}")
    print(f"Total optimized runtime: {total_optimized_runtime_min:.2f} minutes")
    print(f"Total cycles executed: {cycle_count}")
    print("=" * 55)


if __name__ == "__main__":
    main()
