# -*- coding: utf-8 -*-
"""
混合算法变体
Hybrid Algorithm Variants

包含三种混合算法消融/完整版本：
1. NSGA2_VNS: NSGA-II + VNS（无 SA 接受准则）
2. NSGA2_MOSA: NSGA-II + MOSA（无 VNS）
3. NSGA2_VNS_MOSA: 完整混合算法
"""

import numpy as np
from typing import List, Tuple, Optional, Callable, Dict
from copy import deepcopy

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.problem import SchedulingProblem
from models.solution import Solution
from models.decoder import Decoder
from algorithms.nsga2 import NSGAII
from algorithms.vns import VNS
from algorithms.mosa import MOSA


class NSGA2_VNS:
    """
    NSGA-II + VNS 混合算法（消融 SA 接受准则）
    
    流程：
    1. 运行 NSGA-II 得到 Pareto 前沿
    2. 对 PF 中每个解使用 VNS 局部搜索增强
    3. 接受准则：仅接受支配改进或归一化加权和更优的解
    
    用于消融实验：验证 VNS 局部搜索的贡献（不使用 SA 概率接受）
    """
    
    def __init__(self,
                 problem: SchedulingProblem,
                 # NSGA-II 参数
                 pop_size: int = 50,
                 n_generations: int = 100,
                 crossover_prob: float = 0.9,
                 mutation_prob: float = 0.1,
                 # VNS 参数
                 vns_iterations: int = 10,
                 weights: Tuple[float, float, float] = (1.0, 1.0, 1.0),
                 seed: Optional[int] = None):
        """
        初始化 NSGA2-VNS 混合算法
        """
        self.problem = problem
        self.pop_size = pop_size
        self.n_generations = n_generations
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.vns_iterations = vns_iterations
        self.weights = weights
        self.seed = seed
        
        self.decoder = Decoder(problem)
        
        # 算法组件
        self.nsga2 = NSGAII(
            problem, pop_size, n_generations,
            crossover_prob, mutation_prob, seed
        )
        self.vns = VNS(
            problem, max_iterations=vns_iterations,
            weights=weights, seed=seed
        )
        
        # Pareto 档案
        self.archive: List[Solution] = []
        
        # 收敛历史
        self.convergence_history = {
            'phase': [],
            'iteration': [],
            'best_makespan': [],
            'best_labor_cost': [],
            'best_energy': [],
            'n_pareto': []
        }
        
        # 回调
        self.progress_callback: Optional[Callable[[int, int, str], None]] = None
    
    def set_progress_callback(self, callback: Callable[[int, int, str], None]):
        """设置进度回调"""
        self.progress_callback = callback
        self.nsga2.set_progress_callback(callback)
    
    def _update_archive(self, new_solution: Solution):
        """更新 Pareto 档案"""
        if new_solution.objectives is None:
            self.decoder.decode(new_solution)
        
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
        
        for i in reversed(dominated_indices):
            self.archive.pop(i)
        
        self.archive.append(new_solution.copy())
    
    def _vns_improve(self, solution: Solution) -> Solution:
        """
        使用 VNS 改进解（不使用 SA 接受准则）
        
        接受规则：仅接受支配改进或加权和更优
        """
        current = solution.copy()
        if current.objectives is None:
            self.decoder.decode(current)
        
        best = current.copy()
        best_value = self.vns.weighted_sum(best)
        
        for _ in range(self.vns_iterations):
            for neighborhood in ['N1', 'N2', 'N3']:
                neighbors = self.vns.generate_neighbors(current, neighborhood)
                
                for neighbor in neighbors:
                    # 仅接受支配改进或加权和更优
                    if neighbor.dominates(current):
                        current = neighbor.copy()
                        neighbor_value = self.vns.weighted_sum(neighbor)
                        if neighbor_value < best_value:
                            best = neighbor.copy()
                            best_value = neighbor_value
                        break
                    
                    neighbor_value = self.vns.weighted_sum(neighbor)
                    if neighbor_value < self.vns.weighted_sum(current):
                        current = neighbor.copy()
                        if neighbor_value < best_value:
                            best = neighbor.copy()
                            best_value = neighbor_value
                        break
        
        return best
    
    def run(self) -> List[Solution]:
        """
        运行 NSGA2-VNS 算法
        
        Returns:
            Pareto 最优解集
        """
        # Phase 1: NSGA-II
        if self.progress_callback:
            self.progress_callback(0, 100, "NSGA2-VNS: 运行 NSGA-II 阶段...")
        
        pf_nsga2 = self.nsga2.run()
        
        # 初始化档案
        for sol in pf_nsga2:
            self._update_archive(sol)
        
        # 设置 VNS 归一化参数
        self.vns.set_normalization_params(self.archive)
        
        # Phase 2: VNS 改进
        total_vns = len(self.archive)
        improved_solutions = []
        
        for i, sol in enumerate(self.archive):
            if self.progress_callback:
                self.progress_callback(i + 1, total_vns,
                                       f"NSGA2-VNS: VNS 改进 {i + 1}/{total_vns}")
            
            improved = self._vns_improve(sol)
            improved_solutions.append(improved)
        
        # 重建档案
        self.archive = []
        for sol in improved_solutions:
            self._update_archive(sol)
        
        if self.progress_callback:
            self.progress_callback(100, 100,
                                   f"NSGA2-VNS 完成，找到 {len(self.archive)} 个 Pareto 解")
        
        return self.archive
    
    def get_convergence_data(self) -> Dict[str, List]:
        """获取收敛历史"""
        return self.nsga2.get_convergence_data()


class NSGA2_MOSA:
    """
    NSGA-II + MOSA 混合算法（消融 VNS）
    
    流程：
    1. 运行 NSGA-II 得到 Pareto 前沿
    2. 运行 MOSA（use_vns=False），使用简单邻域生成候选
    
    用于消融实验：验证 VNS 组件的贡献
    """
    
    def __init__(self,
                 problem: SchedulingProblem,
                 # NSGA-II 参数
                 pop_size: int = 50,
                 n_generations: int = 100,
                 crossover_prob: float = 0.9,
                 mutation_prob: float = 0.1,
                 # MOSA 参数
                 initial_temp: float = 100.0,
                 cooling_rate: float = 0.95,
                 final_temp: float = 1.0,
                 max_iterations: int = 200,
                 n_representative: int = 5,
                 weights: Tuple[float, float, float] = (1.0, 1.0, 1.0),
                 seed: Optional[int] = None):
        """
        初始化 NSGA2-MOSA 混合算法
        """
        self.problem = problem
        self.seed = seed
        
        # NSGA-II
        self.nsga2 = NSGAII(
            problem, pop_size, n_generations,
            crossover_prob, mutation_prob, seed
        )
        
        # MOSA (use_vns=False)
        self.mosa = MOSA(
            problem,
            initial_temp=initial_temp,
            cooling_rate=cooling_rate,
            final_temp=final_temp,
            max_iterations=max_iterations,
            vns_iterations=1,  # 不使用 VNS
            n_representative=n_representative,
            weights=weights,
            seed=seed,
            use_vns=False  # 关键：禁用 VNS
        )
        
        # 回调
        self.progress_callback: Optional[Callable[[int, int, str], None]] = None
    
    def set_progress_callback(self, callback: Callable[[int, int, str], None]):
        """设置进度回调"""
        self.progress_callback = callback
        self.nsga2.set_progress_callback(callback)
        self.mosa.set_progress_callback(callback)
    
    def run(self) -> List[Solution]:
        """
        运行 NSGA2-MOSA 算法
        
        Returns:
            Pareto 最优解集
        """
        # Phase 1: NSGA-II
        if self.progress_callback:
            self.progress_callback(0, 100, "NSGA2-MOSA: 运行 NSGA-II 阶段...")
        
        pf_nsga2 = self.nsga2.run()
        
        # Phase 2: MOSA (use_vns=False)
        if self.progress_callback:
            self.progress_callback(0, 100, "NSGA2-MOSA: 运行 MOSA 阶段...")
        
        pf_final = self.mosa.run(initial_archive=pf_nsga2)
        
        if self.progress_callback:
            self.progress_callback(100, 100,
                                   f"NSGA2-MOSA 完成，找到 {len(pf_final)} 个 Pareto 解")
        
        return pf_final
    
    def get_convergence_data(self) -> Dict[str, List]:
        """获取收敛历史"""
        nsga2_data = self.nsga2.get_convergence_data()
        mosa_data = self.mosa.get_convergence_data()
        return {
            'nsga2': nsga2_data,
            'mosa': mosa_data
        }


class NSGA2_VNS_MOSA:
    """
    NSGA-II + VNS + MOSA 完整混合算法
    
    流程：
    1. 运行 NSGA-II 得到 Pareto 前沿
    2. 运行 MOSA（use_vns=True），使用 VNS 生成候选
    
    这是论文提出的完整混合算法。
    """
    
    def __init__(self,
                 problem: SchedulingProblem,
                 # NSGA-II 参数
                 pop_size: int = 50,
                 n_generations: int = 100,
                 crossover_prob: float = 0.9,
                 mutation_prob: float = 0.1,
                 # MOSA 参数
                 initial_temp: float = 100.0,
                 cooling_rate: float = 0.95,
                 final_temp: float = 1.0,
                 max_iterations: int = 200,
                 vns_iterations: int = 10,
                 n_representative: int = 5,
                 weights: Tuple[float, float, float] = (1.0, 1.0, 1.0),
                 seed: Optional[int] = None):
        """
        初始化 NSGA2-VNS-MOSA 完整混合算法
        """
        self.problem = problem
        self.seed = seed
        
        # NSGA-II
        self.nsga2 = NSGAII(
            problem, pop_size, n_generations,
            crossover_prob, mutation_prob, seed
        )
        
        # MOSA (use_vns=True)
        self.mosa = MOSA(
            problem,
            initial_temp=initial_temp,
            cooling_rate=cooling_rate,
            final_temp=final_temp,
            max_iterations=max_iterations,
            vns_iterations=vns_iterations,
            n_representative=n_representative,
            weights=weights,
            seed=seed,
            use_vns=True  # 使用 VNS
        )
        
        # 回调
        self.progress_callback: Optional[Callable[[int, int, str], None]] = None
    
    def set_progress_callback(self, callback: Callable[[int, int, str], None]):
        """设置进度回调"""
        self.progress_callback = callback
        self.nsga2.set_progress_callback(callback)
        self.mosa.set_progress_callback(callback)
    
    def run(self) -> List[Solution]:
        """
        运行 NSGA2-VNS-MOSA 算法
        
        Returns:
            Pareto 最优解集
        """
        # Phase 1: NSGA-II
        if self.progress_callback:
            self.progress_callback(0, 100, "HYBRID: 运行 NSGA-II 阶段...")
        
        pf_nsga2 = self.nsga2.run()
        
        # Phase 2: MOSA with VNS
        if self.progress_callback:
            self.progress_callback(0, 100, "HYBRID: 运行 VNS-MOSA 阶段...")
        
        pf_final = self.mosa.run(initial_archive=pf_nsga2)
        
        if self.progress_callback:
            self.progress_callback(100, 100,
                                   f"HYBRID 完成，找到 {len(pf_final)} 个 Pareto 解")
        
        return pf_final
    
    def get_convergence_data(self) -> Dict[str, List]:
        """获取收敛历史"""
        nsga2_data = self.nsga2.get_convergence_data()
        mosa_data = self.mosa.get_convergence_data()
        return {
            'nsga2': nsga2_data,
            'mosa': mosa_data
        }
