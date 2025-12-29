"""
MOSA 多目标模拟退火算法模块
Multi-Objective Simulated Annealing Algorithm

将NSGA-II的输出作为初始解集，结合VNS进行局部优化。
使用退火策略控制搜索过程，寻找更优的Pareto前沿。
"""

import numpy as np
from typing import List, Tuple, Optional, Callable
import random
from copy import deepcopy
import math

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.problem import SchedulingProblem
from models.solution import Solution
from models.decoder import Decoder
from algorithms.vns import VNS


class MOSA:
    """
    MOSA 多目标模拟退火算法
    
    结合VNS局部搜索和模拟退火策略，优化Pareto前沿。
    """
    
    def __init__(self,
                 problem: SchedulingProblem,
                 initial_temp: float = 100.0,
                 cooling_rate: float = 0.95,
                 final_temp: float = 1.0,
                 max_iterations: int = 50,
                 vns_iterations: int = 10,
                 n_representative: int = 10,
                 weights: Tuple[float, float, float] = (1.0, 1.0, 1.0),
                 seed: Optional[int] = None,
                 use_vns: bool = True):
        """
        初始化MOSA算法
        
        Args:
            problem: 调度问题实例
            initial_temp: 初始温度
            cooling_rate: 冷却系数 (0 < alpha < 1)
            final_temp: 终止温度
            max_iterations: 最大迭代次数
            vns_iterations: 每次VNS的迭代次数
            n_representative: 代表解数量
            weights: 目标函数权重
            seed: 随机种子
            use_vns: 是否使用VNS生成候选（False时使用简单邻域）
        """
        self.problem = problem
        self.initial_temp = initial_temp
        self.cooling_rate = cooling_rate
        self.final_temp = final_temp
        self.max_iterations = max_iterations
        self.vns_iterations = vns_iterations
        self.n_representative = n_representative
        self.weights = weights
        self.use_vns = use_vns
        
        self.decoder = Decoder(problem)
        self.vns = VNS(problem, max_iterations=vns_iterations, weights=weights, seed=seed)
        
        # 随机数生成器（用于 simple_neighbor）
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        else:
            self.rng = np.random.default_rng()
        
        # Pareto档案
        self.archive: List[Solution] = []
        
        # 代表解集
        self.representative: List[Solution] = []
        
        # 收敛历史
        self.convergence_history = {
            'iteration': [],
            'temperature': [],
            'archive_size': [],
            'best_makespan': [],
            'best_labor_cost': [],
            'best_energy': [],
            'min_phi': [],  # 档案中最小Φ值
            'accepted_worse': []  # 接受较差解的次数
        }
        
        # 回调函数
        self.progress_callback: Optional[Callable[[int, int, str], None]] = None
        
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
    
    def set_progress_callback(self, callback: Callable[[int, int, str], None]):
        """设置进度回调函数"""
        self.progress_callback = callback
    
    def initialize_from_nsga2(self, pareto_solutions: List[Solution]):
        """
        从NSGA-II结果初始化
        
        Args:
            pareto_solutions: NSGA-II输出的Pareto解集
        """
        # 复制到档案
        self.archive = [s.copy() for s in pareto_solutions]
        
        # 确保所有解都有目标值
        for sol in self.archive:
            if sol.objectives is None:
                self.decoder.decode(sol)
        
        # 设置VNS的归一化参数
        self.vns.set_normalization_params(self.archive)
        
        # 选择代表解
        self.select_representative()
    
    def select_representative(self):
        """
        从档案中选择代表解
        
        使用拥挤度距离选择分散的代表解。
        """
        if len(self.archive) <= self.n_representative:
            self.representative = [s.copy() for s in self.archive]
            return
        
        # 计算拥挤度距离
        self._calculate_crowding_distance(self.archive)
        
        # 按拥挤度排序，选择最分散的解
        sorted_archive = sorted(self.archive, 
                               key=lambda x: x.crowding_distance, 
                               reverse=True)
        
        self.representative = [s.copy() for s in sorted_archive[:self.n_representative]]
    
    def _calculate_crowding_distance(self, solutions: List[Solution]):
        """
        计算解集的拥挤度距离
        """
        n = len(solutions)
        if n <= 2:
            for s in solutions:
                s.crowding_distance = float('inf')
            return
        
        for s in solutions:
            s.crowding_distance = 0.0
        
        for obj_idx in range(3):
            sorted_solutions = sorted(solutions, key=lambda x: x.objectives[obj_idx])
            
            sorted_solutions[0].crowding_distance = float('inf')
            sorted_solutions[-1].crowding_distance = float('inf')
            
            obj_min = sorted_solutions[0].objectives[obj_idx]
            obj_max = sorted_solutions[-1].objectives[obj_idx]
            obj_range = obj_max - obj_min
            
            if obj_range == 0:
                continue
            
            for k in range(1, n - 1):
                distance = (sorted_solutions[k + 1].objectives[obj_idx] - 
                           sorted_solutions[k - 1].objectives[obj_idx]) / obj_range
                sorted_solutions[k].crowding_distance += distance
    
    def weighted_sum(self, solution: Solution) -> float:
        """
        计算归一化加权和
        """
        return self.vns.weighted_sum(solution)
    
    def dominates(self, sol1: Solution, sol2: Solution) -> bool:
        """
        检查sol1是否支配sol2
        """
        return sol1.dominates(sol2)
    
    def update_archive(self, new_solution: Solution):
        """
        更新Pareto档案
        
        Args:
            new_solution: 新解
        """
        if new_solution.objectives is None:
            self.decoder.decode(new_solution)
        
        # 检查是否被档案中任何解支配
        is_dominated = False
        dominated_indices = []
        
        for i, archived in enumerate(self.archive):
            if archived.dominates(new_solution):
                is_dominated = True
                break
            elif new_solution.dominates(archived):
                dominated_indices.append(i)
        
        if is_dominated:
            return
        
        # 移除被新解支配的解
        for i in reversed(dominated_indices):
            self.archive.pop(i)
        
        # 添加新解到档案
        self.archive.append(new_solution.copy())
    
    def metropolis_acceptance(self, delta: float, temperature: float) -> bool:
        """
        Metropolis准则判断是否接受较差解
        
        Args:
            delta: 目标差值 (正值表示新解较差)
            temperature: 当前温度
            
        Returns:
            是否接受
        """
        if delta <= 0:
            return True
        
        probability = math.exp(-delta / temperature)
        return random.random() < probability
    
    def run(self, initial_archive: Optional[List[Solution]] = None) -> List[Solution]:
        """
        运行MOSA算法 (论文规范)
        
        流程:
        1. 初始化: AP(0) = P_NS, RP(0) = Select(AP, N_RP)
        2. 温度循环:
           - 遍历RP中每个代表解
           - VNS生成候选 S_new
           - Pareto优先 + Metropolis接受准则
           - 更新RP和AP
           - 冷却温度
        
        Args:
            initial_archive: 初始Pareto解集 (来自NSGA-II)
            
        Returns:
            优化后的Pareto解集
        """
        # 初始化
        if initial_archive:
            self.initialize_from_nsga2(initial_archive)
        
        if not self.archive:
            raise ValueError("MOSA需要初始解集，请先运行NSGA-II或提供initial_archive")
        
        temperature = self.initial_temp
        iteration = 0
        accepted_worse_count = 0
        
        # 档案容量
        N_AP = max(100, len(self.archive) * 2)
        
        if self.progress_callback:
            self.progress_callback(0, self.max_iterations, "MOSA 初始化完成")
        
        # 退火循环
        while temperature > self.final_temp and iteration < self.max_iterations:
            if self.progress_callback:
                self.progress_callback(iteration + 1, self.max_iterations,
                                       f"MOSA 迭代 {iteration + 1}/{self.max_iterations}, 温度: {temperature:.2f}")
            
            accepted_this_iter = 0
            
            # 对每个代表解进行VNS优化 (论文规范: scan RP)
            new_representative = []
            
            for r, rep_sol in enumerate(self.representative):
                # 根据 use_vns 选择候选生成方式
                if self.use_vns:
                    # 使用VNS生成候选 (ε-greedy选择)
                    S_new = self.vns.search_for_mosa(
                        rep_sol, 
                        ap_solutions=self.archive,
                        rp_solutions=self.representative
                    )
                else:
                    # 使用简单邻域生成候选
                    from algorithms.operators import simple_neighbor
                    S_new = simple_neighbor(rep_sol, self.rng, self.problem)
                    self.decoder.decode(S_new)
                
                # ===== Pareto优先 + Metropolis 接受准则 (论文规范) =====
                phi_cur = self.weighted_sum(rep_sol)
                phi_new = self.weighted_sum(S_new)
                delta = phi_new - phi_cur
                
                accepted = False
                
                # Case 1: S_new 支配 S_cur → 接受
                if self.dominates(S_new, rep_sol):
                    accepted = True
                else:
                    # Case 2 & 3: 按Φ的Metropolis准则
                    if self.metropolis_acceptance(delta, temperature):
                        accepted = True
                        if delta > 0:
                            accepted_worse_count += 1
                            accepted_this_iter += 1
                
                if accepted:
                    new_representative.append(S_new.copy())
                else:
                    new_representative.append(rep_sol.copy())
                
                # 更新档案 (论文: AP := AP ∪ {S_new}, 移除被支配解)
                self.update_archive(S_new)
            
            self.representative = new_representative
            
            # 截断档案到N_AP (按拥挤度移除)
            if len(self.archive) > N_AP:
                self._calculate_crowding_distance(self.archive)
                self.archive = sorted(self.archive, key=lambda x: x.crowding_distance, reverse=True)[:N_AP]
            
            # 记录收敛历史
            self._record_convergence(iteration, temperature, accepted_this_iter)
            
            # 温度冷却 (几何冷却: T = β*T)
            temperature *= self.cooling_rate
            iteration += 1
            
            # 重建RP (论文: RP(t+1) = Select(AP, N_RP))
            self.select_representative()
        
        if self.progress_callback:
            self.progress_callback(self.max_iterations, self.max_iterations,
                                   f"MOSA 完成，档案包含 {len(self.archive)} 个Pareto解")
        
        return self.archive
    
    def _record_convergence(self, iteration: int, temperature: float, accepted_worse: int):
        """
        记录收敛历史
        """
        objectives = np.array([s.objectives for s in self.archive])
        
        # 计算档案中的最小Φ值
        min_phi = min(self.weighted_sum(s) for s in self.archive) if self.archive else float('inf')
        
        self.convergence_history['iteration'].append(iteration)
        self.convergence_history['temperature'].append(temperature)
        self.convergence_history['archive_size'].append(len(self.archive))
        self.convergence_history['min_phi'].append(min_phi)
        self.convergence_history['best_makespan'].append(objectives[:, 0].min())
        self.convergence_history['best_labor_cost'].append(objectives[:, 1].min())
        self.convergence_history['best_energy'].append(objectives[:, 2].min())
        self.convergence_history['accepted_worse'].append(accepted_worse)
    
    def get_pareto_front(self) -> List[Solution]:
        """
        获取当前Pareto档案
        
        Returns:
            Pareto解列表
        """
        return self.archive
    
    def get_convergence_data(self) -> dict:
        """
        获取收敛历史数据
        
        Returns:
            收敛历史字典
        """
        return self.convergence_history
    
    def get_best_solutions(self) -> Tuple[Solution, Solution, Solution]:
        """
        获取各目标的最优解
        
        Returns:
            (best_makespan_sol, best_cost_sol, best_energy_sol)
        """
        if not self.archive:
            return None, None, None
        
        best_makespan = min(self.archive, key=lambda x: x.objectives[0])
        best_cost = min(self.archive, key=lambda x: x.objectives[1])
        best_energy = min(self.archive, key=lambda x: x.objectives[2])
        
        return best_makespan, best_cost, best_energy
