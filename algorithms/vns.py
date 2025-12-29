"""
VNS 变邻域搜索算法模块
Variable Neighborhood Search Algorithm

实现三层邻域结构进行局部搜索优化：
1. 操作级邻域 (N1): 机器变更、速度变更、工人变更、序列微调
2. 工件级邻域 (N2): 路径重规划、模式调整
3. 机器序列邻域 (N3): 交换、块插入
"""

import numpy as np
from typing import List, Tuple, Optional, Callable
import random
from copy import deepcopy

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.problem import SchedulingProblem
from models.solution import Solution
from models.decoder import Decoder


class VNS:
    """
    VNS 变邻域搜索算法 (带多目标模拟退火接受准则)
    
    用于对单个解进行局部优化。支持三层邻域结构：
    - N1: 操作级邻域 (机器变更、速度变更、工人变更)
    - N2: 工件级邻域 (路径重规划)
    - N3: 机器序列邻域 (交换、块插入)
    
    接受准则基于Pareto支配关系和模拟退火概率。
    """
    
    def __init__(self,
                 problem: SchedulingProblem,
                 max_iterations: int = 50,
                 neighbors_per_structure: int = 3,
                 weights: Tuple[float, float, float] = (1.0, 1.0, 1.0),
                 initial_temp: float = 100.0,
                 cooling_rate: float = 0.95,
                 final_temp: float = 1.0,
                 epsilon: float = 0.1,  # ε-greedy epsilon
                 seed: Optional[int] = None):
        """
        初始化VNS算法
        
        Args:
            problem: 调度问题实例
            max_iterations: 最大迭代次数
            neighbors_per_structure: 每个邻域结构生成的邻居数量
            weights: 目标函数权重 (用于标量化比较)
            initial_temp: 模拟退火初始温度
            cooling_rate: 温度冷却率
            final_temp: 最终温度
            epsilon: ε-greedy选择的探索概率
            seed: 随机种子
        """
        self.problem = problem
        self.max_iterations = max_iterations
        self.neighbors_per_structure = neighbors_per_structure
        self.weights = weights
        self.epsilon = epsilon  # ε-greedy参数
        
        # 模拟退火参数
        self.initial_temp = initial_temp
        self.cooling_rate = cooling_rate
        self.final_temp = final_temp
        
        self.decoder = Decoder(problem)
        
        # 归一化参数 (在搜索过程中动态更新)
        self.obj_min = np.array([0.0, 0.0, 0.0])
        self.obj_max = np.array([1.0, 1.0, 1.0])
        
        # 收敛历史
        self.convergence_history = {
            'iteration': [],
            'best_weighted_sum': [],
            'makespan': [],
            'labor_cost': [],
            'energy': [],
            'temperature': [],
            'accepted_worse': []
        }
        
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
    
    def set_normalization_params(self, solutions: List[Solution]):
        """
        根据解集设置归一化参数
        
        Args:
            solutions: 解集合
        """
        if not solutions:
            return
        
        objectives = np.array([s.objectives for s in solutions if s.objectives is not None])
        if len(objectives) == 0:
            return
        
        self.obj_min = objectives.min(axis=0)
        self.obj_max = objectives.max(axis=0)
        
        # 避免除零
        ranges = self.obj_max - self.obj_min
        ranges[ranges == 0] = 1.0
        self.obj_max = self.obj_min + ranges
    
    def weighted_sum(self, solution: Solution) -> float:
        """
        计算归一化加权和
        
        Args:
            solution: 解
            
        Returns:
            加权和值
        """
        if solution.objectives is None:
            return float('inf')
        
        # 归一化目标值
        normalized = (np.array(solution.objectives) - self.obj_min) / (self.obj_max - self.obj_min + 1e-10)
        
        # 加权求和
        return sum(w * n for w, n in zip(self.weights, normalized))
    
    def dominates(self, sol1: Solution, sol2: Solution) -> bool:
        """
        判断sol1是否Pareto支配sol2
        
        sol1支配sol2当且仅当：sol1在所有目标上不差于sol2，且至少一个目标严格更优。
        (目标均为最小化)
        
        Args:
            sol1: 解1
            sol2: 解2
            
        Returns:
            True if sol1 dominates sol2
        """
        if sol1.objectives is None or sol2.objectives is None:
            return False
        
        obj1 = np.array(sol1.objectives)
        obj2 = np.array(sol2.objectives)
        
        # sol1在所有目标上 <= sol2，且至少一个 <
        all_leq = np.all(obj1 <= obj2)
        any_less = np.any(obj1 < obj2)
        
        return all_leq and any_less
    
    def compute_loss(self, current: Solution, neighbor: Solution) -> float:
        """
        计算从current移动到neighbor的"损失"值
        
        用于SA接受概率计算。损失 = 目标退化的加权和。
        
        Args:
            current: 当前解
            neighbor: 邻居解
            
        Returns:
            损失值 (正值表示退化，负值表示改进)
        """
        if current.objectives is None or neighbor.objectives is None:
            return float('inf')
        
        cur_obj = np.array(current.objectives)
        nei_obj = np.array(neighbor.objectives)
        
        # 归一化后计算差异
        ranges = self.obj_max - self.obj_min + 1e-10
        cur_norm = (cur_obj - self.obj_min) / ranges
        nei_norm = (nei_obj - self.obj_min) / ranges
        
        # 加权差异 (正值=邻居更差)
        diff = nei_norm - cur_norm
        loss = np.dot(self.weights, diff)
        
        return loss
    
    def mosa_accept(self, current: Solution, neighbor: Solution, temperature: float) -> Tuple[bool, str]:
        """
        多目标模拟退火接受准则
        
        接受逻辑：
        1. 如果neighbor支配current → 立即接受 (改进)
        2. 如果current支配neighbor → 以概率exp(-Δ/T)接受 (退步)
        3. 如果互不支配 → 以较高概率接受 (探索多样性)
        
        Args:
            current: 当前解
            neighbor: 邻居解
            temperature: 当前温度
            
        Returns:
            (是否接受, 原因描述)
        """
        import math
        
        # 情况1: neighbor支配current (改进)
        if self.dominates(neighbor, current):
            return True, "邻居支配当前解"
        
        # 情况2: current支配neighbor (退步)
        if self.dominates(current, neighbor):
            loss = self.compute_loss(current, neighbor)
            if temperature > 0 and loss > 0:
                prob = math.exp(-loss / temperature)
                if random.random() < prob:
                    return True, f"退步接受(概率={prob:.3f})"
                else:
                    return False, f"退步拒绝(概率={prob:.3f})"
            return False, "温度过低或无损失"
        
        # 情况3: 互不支配 (权衡解)
        loss = self.compute_loss(current, neighbor)
        if loss <= 0:
            # 加权和实际改进
            return True, "加权和改进"
        else:
            # 以较高概率接受 (鼓励探索)
            prob = min(0.7, math.exp(-loss / (temperature * 2)))
            if random.random() < prob:
                return True, f"非支配探索(概率={prob:.3f})"
            else:
                return False, f"非支配拒绝(概率={prob:.3f})"
    
    # ==================== 操作级邻域 (N1) ====================
    
    def neighbor_N1_machine_change(self, solution: Solution) -> Solution:
        """
        N1-M: 机器变更邻域
        随机选择一个操作，更改其机器分配。
        """
        neighbor = solution.copy()
        
        job = random.randint(0, self.problem.n_jobs - 1)
        stage = random.randint(0, self.problem.n_stages - 1)
        
        n_machines = self.problem.machines_per_stage[stage]
        if n_machines <= 1:
            return neighbor
        
        current_machine = neighbor.machine_assign[job, stage]
        new_machine = current_machine
        
        # 选择不同的机器
        attempts = 0
        while new_machine == current_machine and attempts < 10:
            new_machine = random.randint(0, n_machines - 1)
            attempts += 1
        
        neighbor.machine_assign[job, stage] = new_machine
        neighbor.objectives = None
        
        return neighbor
    
    def neighbor_N1_speed_change(self, solution: Solution) -> Solution:
        """
        N1-E: 速度变更邻域
        随机选择一个操作，更改其速度等级。
        """
        neighbor = solution.copy()
        
        job = random.randint(0, self.problem.n_jobs - 1)
        stage = random.randint(0, self.problem.n_stages - 1)
        
        current_speed = neighbor.speed_level[job, stage]
        
        # 选择不同的速度
        n_speeds = self.problem.n_speed_levels
        if n_speeds <= 1:
            return neighbor
        
        new_speed = current_speed
        attempts = 0
        while new_speed == current_speed and attempts < 10:
            new_speed = random.randint(0, n_speeds - 1)
            attempts += 1
        
        neighbor.speed_level[job, stage] = new_speed
        
        # 调整工人技能以匹配新速度
        if neighbor.worker_skill[job, stage] < new_speed:
            neighbor.worker_skill[job, stage] = new_speed
        
        neighbor.objectives = None
        return neighbor
    
    def neighbor_N1_worker_change(self, solution: Solution) -> Solution:
        """
        N1-W: 工人变更邻域
        随机选择一个操作，更改其工人技能等级。
        """
        neighbor = solution.copy()
        
        job = random.randint(0, self.problem.n_jobs - 1)
        stage = random.randint(0, self.problem.n_stages - 1)
        
        current_skill = neighbor.worker_skill[job, stage]
        speed = neighbor.speed_level[job, stage]
        
        # 技能等级必须 >= 速度等级
        min_skill = speed
        max_skill = self.problem.n_skill_levels - 1
        
        if max_skill <= min_skill:
            return neighbor
        
        new_skill = random.randint(min_skill, max_skill)
        neighbor.worker_skill[job, stage] = new_skill
        neighbor.objectives = None
        
        return neighbor
    
    def neighbor_N1_sequence_tweak(self, solution: Solution) -> Solution:
        """
        N1-Q: 序列微调邻域
        在同一机器上交换两个操作的优先级。
        """
        neighbor = solution.copy()
        
        stage = random.randint(0, self.problem.n_stages - 1)
        
        if self.problem.n_jobs < 2:
            return neighbor
        
        job1, job2 = random.sample(range(self.problem.n_jobs), 2)
        
        # 交换优先级
        neighbor.sequence_priority[job1, stage], neighbor.sequence_priority[job2, stage] = \
            neighbor.sequence_priority[job2, stage], neighbor.sequence_priority[job1, stage]
        
        neighbor.objectives = None
        return neighbor
    
    # ==================== 工件级邻域 (N2) ====================
    
    def neighbor_N2_path_rerouting(self, solution: Solution) -> Solution:
        """
        N2-path: 路径重规划邻域
        为一个工件的所有阶段重新选择机器。
        """
        neighbor = solution.copy()
        
        job = random.randint(0, self.problem.n_jobs - 1)
        
        for stage in range(self.problem.n_stages):
            n_machines = self.problem.machines_per_stage[stage]
            neighbor.machine_assign[job, stage] = random.randint(0, n_machines - 1)
            # 随机新的序列优先级
            neighbor.sequence_priority[job, stage] = random.randint(0, 1000)
        
        neighbor.objectives = None
        return neighbor
    
    def neighbor_N2_mode_adjustment(self, solution: Solution) -> Solution:
        """
        N2-mode: 模式调整邻域
        调整一个工件所有阶段的速度和工人 (加速或减速策略)。
        """
        neighbor = solution.copy()
        
        job = random.randint(0, self.problem.n_jobs - 1)
        
        # 随机选择策略: 加速(+1)或减速(-1)
        direction = random.choice([-1, 1])
        
        for stage in range(self.problem.n_stages):
            current_speed = neighbor.speed_level[job, stage]
            new_speed = current_speed + direction
            
            # 边界检查
            new_speed = max(0, min(new_speed, self.problem.n_speed_levels - 1))
            neighbor.speed_level[job, stage] = new_speed
            
            # 调整工人技能
            if neighbor.worker_skill[job, stage] < new_speed:
                neighbor.worker_skill[job, stage] = new_speed
        
        neighbor.objectives = None
        return neighbor
    
    # ==================== 机器序列邻域 (N3) ====================
    
    def neighbor_N3_swap(self, solution: Solution) -> Solution:
        """
        N3-swap: 机器内交换邻域
        在同一机器上交换两个操作的位置。
        """
        neighbor = solution.copy()
        
        stage = random.randint(0, self.problem.n_stages - 1)
        machine = random.randint(0, self.problem.machines_per_stage[stage] - 1)
        
        # 找到分配到该机器的所有工件
        jobs_on_machine = [j for j in range(self.problem.n_jobs) 
                          if neighbor.machine_assign[j, stage] == machine]
        
        if len(jobs_on_machine) < 2:
            return neighbor
        
        job1, job2 = random.sample(jobs_on_machine, 2)
        
        # 交换优先级
        neighbor.sequence_priority[job1, stage], neighbor.sequence_priority[job2, stage] = \
            neighbor.sequence_priority[job2, stage], neighbor.sequence_priority[job1, stage]
        
        neighbor.objectives = None
        return neighbor
    
    def neighbor_N3_block_insert(self, solution: Solution) -> Solution:
        """
        N3-block: 块插入邻域
        将一个工件移动到同一机器队列的不同位置。
        """
        neighbor = solution.copy()
        
        stage = random.randint(0, self.problem.n_stages - 1)
        machine = random.randint(0, self.problem.machines_per_stage[stage] - 1)
        
        # 找到分配到该机器的所有工件
        jobs_on_machine = [j for j in range(self.problem.n_jobs) 
                          if neighbor.machine_assign[j, stage] == machine]
        
        if len(jobs_on_machine) < 2:
            return neighbor
        
        # 选择一个工件
        job = random.choice(jobs_on_machine)
        
        # 给它一个新的优先级 (在现有范围内随机)
        priorities = [neighbor.sequence_priority[j, stage] for j in jobs_on_machine]
        min_p, max_p = min(priorities), max(priorities)
        neighbor.sequence_priority[job, stage] = random.randint(min_p, max_p)
        
        neighbor.objectives = None
        return neighbor
    
    def generate_neighbors(self, solution: Solution, neighborhood_type: str) -> List[Solution]:
        """
        生成指定邻域类型的邻居解
        
        Args:
            solution: 当前解
            neighborhood_type: 邻域类型 ('N1', 'N2', 'N3')
            
        Returns:
            邻居解列表
        """
        neighbors = []
        
        neighbor_functions = {
            'N1': [
                self.neighbor_N1_machine_change,
                self.neighbor_N1_speed_change,
                self.neighbor_N1_worker_change,
                self.neighbor_N1_sequence_tweak
            ],
            'N2': [
                self.neighbor_N2_path_rerouting,
                self.neighbor_N2_mode_adjustment
            ],
            'N3': [
                self.neighbor_N3_swap,
                self.neighbor_N3_block_insert
            ]
        }
        
        funcs = neighbor_functions.get(neighborhood_type, [])
        
        for _ in range(self.neighbors_per_structure):
            # 随机选择一个邻域操作
            func = random.choice(funcs) if funcs else None
            if func:
                neighbor = func(solution)
                neighbor.repair(self.problem)
                self.decoder.decode(neighbor)
                neighbors.append(neighbor)
        
        return neighbors
    
    def search(self, initial_solution: Solution) -> Solution:
        """
        执行VNS-MOSA搜索 (带多目标模拟退火接受准则)
        
        搜索流程：
        1. 按N1→N2→N3顺序遍历邻域
        2. 对每个邻域生成邻居解
        3. 使用MOSA接受准则决定是否接受邻居
        4. 温度随迭代递减
        
        Args:
            initial_solution: 初始解
            
        Returns:
            优化后的解
        """
        current = initial_solution.copy()
        
        if current.objectives is None:
            self.decoder.decode(current)
        
        # 最佳解追踪 (基于加权和)
        best = current.copy()
        best_value = self.weighted_sum(best)
        
        # SA温度
        temperature = self.initial_temp
        
        # 邻域遍历顺序
        neighborhood_order = ['N1', 'N2', 'N3']
        
        iteration = 0
        accepted_worse_count = 0
        
        while iteration < self.max_iterations and temperature > self.final_temp:
            
            for neighborhood in neighborhood_order:
                neighbors = self.generate_neighbors(current, neighborhood)
                
                for neighbor in neighbors:
                    # 使用MOSA接受准则
                    accepted, reason = self.mosa_accept(current, neighbor, temperature)
                    
                    if accepted:
                        current = neighbor.copy()
                        
                        # 检查是否是新的最优解
                        neighbor_value = self.weighted_sum(neighbor)
                        if neighbor_value < best_value:
                            best = neighbor.copy()
                            best_value = neighbor_value
                        
                        # 统计退步接受
                        if "退步" in reason or "非支配探索" in reason:
                            accepted_worse_count += 1
                        
                        break  # 接受后跳出当前邻域
                
            # 温度冷却
            temperature *= self.cooling_rate
            
            # 记录收敛历史
            self.convergence_history['iteration'].append(iteration)
            self.convergence_history['best_weighted_sum'].append(best_value)
            self.convergence_history['makespan'].append(best.objectives[0])
            self.convergence_history['labor_cost'].append(best.objectives[1])
            self.convergence_history['energy'].append(best.objectives[2])
            self.convergence_history['temperature'].append(temperature)
            self.convergence_history['accepted_worse'].append(accepted_worse_count)
            
            iteration += 1
        
        return best
    
    def epsilon_greedy_select(self, candidates: List[Solution]) -> Solution:
        """
        ε-greedy选择: 从候选集中选择解
        
        选择逻辑 (论文规范):
        - 以概率(1-ε): 选择Φ值最小的解 (贪婪)
        - 以概率ε: 随机选择一个候选解 (探索)
        
        Args:
            candidates: 候选解列表 (已评估)
            
        Returns:
            选中的解
        """
        if not candidates:
            return None
        
        if random.random() < self.epsilon:
            # 探索: 随机选择
            return random.choice(candidates)
        else:
            # 贪婪: 选择Φ值最小的解
            best_candidate = min(candidates, key=lambda s: self.weighted_sum(s))
            return best_candidate
    
    def search_for_mosa(self, initial_solution: Solution, 
                        ap_solutions: List[Solution] = None,
                        rp_solutions: List[Solution] = None) -> Solution:
        """
        为MOSA调用的VNS搜索 (论文规范)
        
        流程:
        1. 按N1→N2→N3顺序生成候选解集C
        2. 对所有候选进行修复和评估
        3. 使用ε-greedy选择返回解
        
        Args:
            initial_solution: 初始解
            ap_solutions: Archive Pareto解集 (用于归一化)
            rp_solutions: Representative解集 (用于归一化)
            
        Returns:
            VNS输出的解
        """
        # 更新归一化参数 (使用Ψ = AP ∪ RP)
        ref_solutions = []
        if ap_solutions:
            ref_solutions.extend(ap_solutions)
        if rp_solutions:
            ref_solutions.extend(rp_solutions)
        if ref_solutions:
            self.set_normalization_params(ref_solutions)
        
        # 确保初始解已评估
        if initial_solution.objectives is None:
            self.decoder.decode(initial_solution)
        
        # 生成候选解集 C (所有邻域)
        all_candidates = []
        for neighborhood in ['N1', 'N2', 'N3']:
            neighbors = self.generate_neighbors(initial_solution, neighborhood)
            # 过滤可行解
            for n in neighbors:
                if n.is_feasible and n.objectives is not None:
                    all_candidates.append(n)
        
        # 如果没有可行候选，返回原解
        if not all_candidates:
            return initial_solution.copy()
        
        # ε-greedy选择
        selected = self.epsilon_greedy_select(all_candidates)
        
        return selected if selected else initial_solution.copy()
    
    def get_convergence_data(self) -> dict:
        """
        获取收敛历史数据
        
        Returns:
            收敛历史字典
        """
        return self.convergence_history
