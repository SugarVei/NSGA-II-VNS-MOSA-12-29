# -*- coding: utf-8 -*-
"""
算法对比试验后台工作线程
Comparison Worker Thread

在后台执行算法对比实验，避免阻塞 UI。
"""

import numpy as np
from typing import Dict, List, Optional, Callable, Any
from PyQt5.QtCore import QThread, pyqtSignal

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.problem import SchedulingProblem
from models.solution import Solution
from models.decoder import Decoder
from algorithms.nsga2 import NSGAII
from algorithms.mosa import MOSA
from algorithms.moead import MOEAD
from algorithms.spea2 import SPEA2
from algorithms.mopso import MOPSO
from algorithms.hybrid_variants import NSGA2_VNS, NSGA2_MOSA, NSGA2_VNS_MOSA
from experiments.taguchi.pareto import build_pf_ref
from experiments.taguchi.metrics import compute_all_metrics, get_normalization_info


class ComparisonWorker(QThread):
    """
    算法对比试验工作线程
    
    Signals:
        progress: (current, total, message) - 进度更新
        log: (message) - 日志消息
        finished_result: (results_dict) - 完成时发射结果
        error: (error_message) - 错误消息
    """
    
    progress = pyqtSignal(int, int, str)
    log = pyqtSignal(str)
    finished_result = pyqtSignal(dict)
    error = pyqtSignal(str)
    
    # 算法类映射
    ALGORITHM_CLASSES = {
        'NSGA-II': NSGAII,
        'MOSA': None,  # 特殊处理：需要先运行 NSGA-II
        'MOEA/D': MOEAD,
        'SPEA2': SPEA2,
        'MOPSO': MOPSO,
        'NSGA2-VNS': NSGA2_VNS,
        'NSGA2-MOSA': NSGA2_MOSA,
        'NSGA2-VNS-MOSA': NSGA2_VNS_MOSA,
    }
    
    # 问题规模配置
    PROBLEM_SCALES = {
        '20×7': {'n_jobs': 20, 'machines_per_stage': [2, 3, 2]},
        '40×7': {'n_jobs': 40, 'machines_per_stage': [2, 3, 2]},
        '80×7': {'n_jobs': 80, 'machines_per_stage': [2, 3, 2]},
        '160×14': {'n_jobs': 160, 'machines_per_stage': [4, 6, 4]},
        '280×14': {'n_jobs': 280, 'machines_per_stage': [4, 6, 4]},
        '10×6': {'n_jobs': 10, 'machines_per_stage': [2, 2, 2]},  # 测试用
    }
    
    def __init__(self,
                 selected_algorithms: List[str],
                 params_dict: Dict[str, Dict[str, Any]],
                 problem_scale: str,
                 runs: int = 10,
                 base_seed: int = 42):
        """
        初始化工作线程
        
        Args:
            selected_algorithms: 选中的算法名称列表
            params_dict: 每个算法的参数字典
            problem_scale: 问题规模（如 '20×7'）
            runs: 重复次数
            base_seed: 基准随机种子
        """
        super().__init__()
        self.selected_algorithms = selected_algorithms
        self.params_dict = params_dict
        self.problem_scale = problem_scale
        self.runs = runs
        self.base_seed = base_seed
        self._is_cancelled = False
    
    def cancel(self):
        """取消执行"""
        self._is_cancelled = True
    
    def _create_problem(self, seed: int) -> SchedulingProblem:
        """创建问题实例"""
        scale_config = self.PROBLEM_SCALES.get(self.problem_scale, self.PROBLEM_SCALES['10×6'])
        
        problem = SchedulingProblem.generate_random(
            n_jobs=scale_config['n_jobs'],
            n_stages=3,
            machines_per_stage=scale_config['machines_per_stage'],
            n_speed_levels=3,
            n_skill_levels=3,
            seed=seed
        )
        return problem
    
    def _run_algorithm(self, alg_name: str, problem: SchedulingProblem, 
                       params: Dict[str, Any], seed: int) -> List[Solution]:
        """运行单个算法"""
        
        if alg_name == 'NSGA-II':
            alg = NSGAII(
                problem,
                pop_size=params.get('pop_size', 50),
                n_generations=params.get('n_generations', 100),
                crossover_prob=params.get('crossover_prob', 0.9),
                mutation_prob=params.get('mutation_prob', 0.1),
                seed=seed
            )
            return alg.run()
        
        elif alg_name == 'MOSA':
            # MOSA 需要先运行 NSGA-II
            nsga2_params = self.params_dict.get('NSGA-II', {})
            nsga2 = NSGAII(
                problem,
                pop_size=nsga2_params.get('pop_size', 50),
                n_generations=nsga2_params.get('n_generations', 100),
                crossover_prob=nsga2_params.get('crossover_prob', 0.9),
                mutation_prob=nsga2_params.get('mutation_prob', 0.1),
                seed=seed
            )
            pf_nsga2 = nsga2.run()
            
            mosa = MOSA(
                problem,
                initial_temp=params.get('initial_temp', 100.0),
                cooling_rate=params.get('cooling_rate', 0.95),
                final_temp=params.get('final_temp', 1.0),
                max_iterations=params.get('max_iterations', 200),
                vns_iterations=params.get('vns_iterations', 10),
                n_representative=params.get('n_representative', 5),
                seed=seed,
                use_vns=True
            )
            return mosa.run(initial_archive=pf_nsga2)
        
        elif alg_name == 'MOEA/D':
            alg = MOEAD(
                problem,
                pop_size=params.get('pop_size', 50),
                n_generations=params.get('n_generations', 100),
                neighborhood_size=params.get('neighborhood_size', 40),
                crossover_prob=params.get('crossover_prob', 0.8),
                mutation_prob=params.get('mutation_prob', 0.15),
                seed=seed
            )
            return alg.run()
        
        elif alg_name == 'SPEA2':
            alg = SPEA2(
                problem,
                pop_size=params.get('pop_size', 50),
                archive_size=params.get('archive_size', 100),
                n_generations=params.get('n_generations', 100),
                crossover_prob=params.get('crossover_prob', 0.8),
                mutation_prob=params.get('mutation_prob', 0.15),
                seed=seed
            )
            return alg.run()
        
        elif alg_name == 'MOPSO':
            alg = MOPSO(
                problem,
                swarm_size=params.get('swarm_size', 50),
                max_iterations=params.get('max_iterations', 100),
                w=params.get('w', 0.5),
                c1=params.get('c1', 1.5),
                c2=params.get('c2', 1.5),
                repository_size=params.get('repository_size', 100),
                mutation_prob=params.get('mutation_prob', 0.1),
                seed=seed
            )
            return alg.run()
        
        elif alg_name == 'NSGA2-VNS':
            alg = NSGA2_VNS(
                problem,
                pop_size=params.get('pop_size', 50),
                n_generations=params.get('n_generations', 100),
                crossover_prob=params.get('crossover_prob', 0.9),
                mutation_prob=params.get('mutation_prob', 0.1),
                vns_iterations=params.get('vns_iterations', 10),
                seed=seed
            )
            return alg.run()
        
        elif alg_name == 'NSGA2-MOSA':
            alg = NSGA2_MOSA(
                problem,
                pop_size=params.get('pop_size', 50),
                n_generations=params.get('n_generations', 100),
                crossover_prob=params.get('crossover_prob', 0.9),
                mutation_prob=params.get('mutation_prob', 0.1),
                initial_temp=params.get('initial_temp', 100.0),
                cooling_rate=params.get('cooling_rate', 0.95),
                max_iterations=params.get('mosa_iterations', 200),
                seed=seed
            )
            return alg.run()
        
        elif alg_name == 'NSGA2-VNS-MOSA':
            alg = NSGA2_VNS_MOSA(
                problem,
                pop_size=params.get('pop_size', 50),
                n_generations=params.get('n_generations', 100),
                crossover_prob=params.get('crossover_prob', 0.9),
                mutation_prob=params.get('mutation_prob', 0.1),
                initial_temp=params.get('initial_temp', 100.0),
                cooling_rate=params.get('cooling_rate', 0.95),
                max_iterations=params.get('mosa_iterations', 200),
                vns_iterations=params.get('vns_iterations', 10),
                seed=seed
            )
            return alg.run()
        
        else:
            raise ValueError(f"未知算法: {alg_name}")
    
    def run(self):
        """执行对比试验"""
        try:
            n_algorithms = len(self.selected_algorithms)
            total_tasks = n_algorithms * self.runs
            current_task = 0
            
            # 存储所有运行结果
            all_results = {alg: [] for alg in self.selected_algorithms}  # alg -> list of objectives arrays
            
            self.log.emit(f"开始对比试验: {n_algorithms} 个算法, {self.runs} 次重复")
            self.log.emit(f"问题规模: {self.problem_scale}")
            
            # 对每次运行
            for run_idx in range(self.runs):
                if self._is_cancelled:
                    self.log.emit("试验已取消")
                    return
                
                # 生成问题实例（每次运行使用不同的问题实例）
                problem_seed = self.base_seed + run_idx * 1000
                problem = self._create_problem(problem_seed)
                
                self.log.emit(f"\n=== Run {run_idx + 1}/{self.runs} ===")
                
                # 对每个算法
                for alg_name in self.selected_algorithms:
                    if self._is_cancelled:
                        return
                    
                    current_task += 1
                    self.progress.emit(current_task, total_tasks, 
                                       f"Run {run_idx + 1}: {alg_name}")
                    
                    alg_seed = self.base_seed + run_idx
                    params = self.params_dict.get(alg_name, {})
                    
                    try:
                        self.log.emit(f"  运行 {alg_name}...")
                        pf = self._run_algorithm(alg_name, problem, params, alg_seed)
                        
                        # 提取目标值
                        objectives = np.array([s.objectives for s in pf if s.objectives is not None])
                        all_results[alg_name].append(objectives)
                        
                        self.log.emit(f"    完成: {len(pf)} 个 Pareto 解")
                        
                    except Exception as e:
                        self.log.emit(f"    错误: {str(e)}")
                        all_results[alg_name].append(np.array([]).reshape(0, 3))
            
            # 计算指标
            self.log.emit("\n=== 计算性能指标 ===")
            
            # 构建全局参考前沿
            all_objectives = []
            for alg_name, results_list in all_results.items():
                for obj_array in results_list:
                    if len(obj_array) > 0:
                        all_objectives.append(obj_array)
            
            if not all_objectives:
                self.error.emit("没有有效的 Pareto 解，无法计算指标")
                return
            
            pf_ref = build_pf_ref(all_objectives)
            norm_info = get_normalization_info(pf_ref)
            
            f_min = np.array(norm_info['f_min'])
            f_max = np.array(norm_info['f_max'])
            hv_ref_point = np.array(norm_info['hv_ref_point'])
            
            self.log.emit(f"参考前沿大小: {len(pf_ref)}")
            
            # 计算每个算法的指标
            metrics_results = {}
            
            for alg_name in self.selected_algorithms:
                igd_values = []
                hv_values = []
                gd_values = []
                
                for obj_array in all_results[alg_name]:
                    if len(obj_array) == 0:
                        continue
                    
                    metrics = compute_all_metrics(obj_array, pf_ref, f_min, f_max, hv_ref_point)
                    igd_values.append(metrics['igd'])
                    hv_values.append(metrics['hv'])
                    gd_values.append(metrics['gd'])
                
                if igd_values:
                    metrics_results[alg_name] = {
                        'igd_mean': np.mean(igd_values),
                        'igd_std': np.std(igd_values, ddof=1) if len(igd_values) > 1 else 0.0,
                        'hv_mean': np.mean(hv_values),
                        'hv_std': np.std(hv_values, ddof=1) if len(hv_values) > 1 else 0.0,
                        'gd_mean': np.mean(gd_values),
                        'gd_std': np.std(gd_values, ddof=1) if len(gd_values) > 1 else 0.0,
                        'n_valid_runs': len(igd_values),
                    }
                else:
                    metrics_results[alg_name] = {
                        'igd_mean': float('inf'),
                        'igd_std': 0.0,
                        'hv_mean': 0.0,
                        'hv_std': 0.0,
                        'gd_mean': float('inf'),
                        'gd_std': 0.0,
                        'n_valid_runs': 0,
                    }
                
                self.log.emit(f"{alg_name}: IGD={metrics_results[alg_name]['igd_mean']:.4f}, "
                             f"HV={metrics_results[alg_name]['hv_mean']:.4f}, "
                             f"GD={metrics_results[alg_name]['gd_mean']:.4f}")
            
            self.log.emit("\n=== 对比试验完成 ===")
            self.finished_result.emit(metrics_results)
            
        except Exception as e:
            import traceback
            self.error.emit(f"执行错误: {str(e)}\n{traceback.format_exc()}")
