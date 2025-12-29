# -*- coding: utf-8 -*-
"""
算法对比试验窗口
Algorithm Comparison Window

提供算法选择、参数配置、运行对比试验和结果展示功能。
"""

import sys
import os
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QCheckBox, QSpinBox, QDoubleSpinBox,
    QComboBox, QTableWidget, QTableWidgetItem, QTextEdit,
    QProgressBar, QGroupBox, QScrollArea, QWidget,
    QHeaderView, QMessageBox, QFileDialog
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ui.comparison_worker import ComparisonWorker


# 样式定义
COMPARISON_STYLE = """
QDialog {
    background-color: #F1F8E9;
    font-family: "Microsoft YaHei", sans-serif;
}
QGroupBox {
    font-size: 16px;
    font-weight: bold;
    color: #1B5E20;
    border: 2px solid #A5D6A7;
    border-radius: 8px;
    margin-top: 10px;
    padding-top: 15px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 15px;
    padding: 0 5px;
}
QLabel {
    color: #1B5E20;
    font-size: 14px;
}
QCheckBox {
    color: #1B5E20;
    font-size: 14px;
    spacing: 8px;
}
QCheckBox::indicator {
    width: 20px;
    height: 20px;
}
QPushButton {
    background-color: #43A047;
    color: white;
    border: none;
    padding: 10px 20px;
    border-radius: 6px;
    font-size: 14px;
    font-weight: bold;
}
QPushButton:hover {
    background-color: #388E3C;
}
QPushButton:disabled {
    background-color: #A5D6A7;
}
QComboBox, QSpinBox, QDoubleSpinBox {
    padding: 8px;
    border: 2px solid #A5D6A7;
    border-radius: 6px;
    background-color: white;
    font-size: 14px;
}
QTableWidget {
    background-color: white;
    border: 2px solid #A5D6A7;
    border-radius: 6px;
    gridline-color: #E8F5E9;
}
QTableWidget::item {
    padding: 8px;
}
QHeaderView::section {
    background-color: #43A047;
    color: white;
    padding: 8px;
    border: none;
    font-weight: bold;
}
QTextEdit {
    background-color: #263238;
    color: #B0BEC5;
    border: 2px solid #A5D6A7;
    border-radius: 6px;
    font-family: Consolas, monospace;
    font-size: 12px;
}
QProgressBar {
    border: 2px solid #A5D6A7;
    border-radius: 6px;
    text-align: center;
    background-color: #E8F5E9;
}
QProgressBar::chunk {
    background-color: #43A047;
    border-radius: 4px;
}
"""


class ParameterDialog(QDialog):
    """算法参数编辑对话框"""
    
    def __init__(self, parent, alg_name: str, current_params: dict):
        super().__init__(parent)
        self.alg_name = alg_name
        self.params = current_params.copy()
        self.setup_ui()
    
    def setup_ui(self):
        self.setWindowTitle(f"{self.alg_name} 参数设置")
        self.setMinimumWidth(400)
        
        layout = QVBoxLayout(self)
        
        # 参数输入区
        grid = QGridLayout()
        self.inputs = {}
        
        row = 0
        for param_name, value in self.params.items():
            label = QLabel(param_name)
            grid.addWidget(label, row, 0)
            
            if isinstance(value, float):
                spinner = QDoubleSpinBox()
                spinner.setRange(0.0, 10000.0)
                spinner.setDecimals(3)
                spinner.setValue(value)
                self.inputs[param_name] = spinner
            else:
                spinner = QSpinBox()
                spinner.setRange(1, 10000)
                spinner.setValue(int(value))
                self.inputs[param_name] = spinner
            
            grid.addWidget(spinner, row, 1)
            row += 1
        
        layout.addLayout(grid)
        
        # 按钮
        btn_layout = QHBoxLayout()
        ok_btn = QPushButton("确定")
        ok_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(ok_btn)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)
    
    def get_params(self) -> dict:
        """获取修改后的参数"""
        result = {}
        for param_name, spinner in self.inputs.items():
            result[param_name] = spinner.value()
        return result


class AlgorithmComparisonWindow(QDialog):
    """
    算法对比试验窗口
    
    功能：
    - 选择问题规模
    - 选择要对比的算法
    - 配置每个算法的参数
    - 运行对比试验
    - 展示 IGD/HV/GD 的 Mean±Std 结果
    """
    
    # 默认参数配置
    DEFAULT_PARAMS = {
        'NSGA-II': {
            'pop_size': 50,
            'n_generations': 100,
            'crossover_prob': 0.9,
            'mutation_prob': 0.1,
        },
        'MOSA': {
            'initial_temp': 100.0,
            'cooling_rate': 0.95,
            'final_temp': 1.0,
            'max_iterations': 200,
            'vns_iterations': 10,
            'n_representative': 5,
        },
        'MOEA/D': {
            'pop_size': 50,
            'n_generations': 100,
            'neighborhood_size': 40,
            'crossover_prob': 0.8,
            'mutation_prob': 0.15,
        },
        'SPEA2': {
            'pop_size': 50,
            'n_generations': 100,
            'archive_size': 100,
            'crossover_prob': 0.8,
            'mutation_prob': 0.15,
        },
        'MOPSO': {
            'swarm_size': 50,
            'max_iterations': 100,
            'w': 0.5,
            'c1': 1.5,
            'c2': 1.5,
            'repository_size': 100,
            'mutation_prob': 0.1,
        },
        'NSGA2-VNS': {
            'pop_size': 50,
            'n_generations': 100,
            'crossover_prob': 0.9,
            'mutation_prob': 0.1,
            'vns_iterations': 10,
        },
        'NSGA2-MOSA': {
            'pop_size': 50,
            'n_generations': 100,
            'crossover_prob': 0.9,
            'mutation_prob': 0.1,
            'initial_temp': 100.0,
            'cooling_rate': 0.95,
            'mosa_iterations': 200,
        },
        'NSGA2-VNS-MOSA': {
            'pop_size': 50,
            'n_generations': 100,
            'crossover_prob': 0.9,
            'mutation_prob': 0.1,
            'initial_temp': 100.0,
            'cooling_rate': 0.95,
            'mosa_iterations': 200,
            'vns_iterations': 10,
        },
    }
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.params_dict = {k: v.copy() for k, v in self.DEFAULT_PARAMS.items()}
        self.worker = None
        self.results = None
        self.setup_ui()
        self.setStyleSheet(COMPARISON_STYLE)
    
    def setup_ui(self):
        self.setWindowTitle("算法对比试验")
        self.setMinimumSize(1000, 800)
        
        main_layout = QVBoxLayout(self)
        
        # ===== 顶部：问题规模选择 =====
        scale_group = QGroupBox("问题规模")
        scale_layout = QHBoxLayout(scale_group)
        
        scale_layout.addWidget(QLabel("选择问题规模:"))
        self.scale_combo = QComboBox()
        self.scale_combo.addItems(['10×6 (测试)', '20×7', '40×7', '80×7', '160×14', '280×14'])
        self.scale_combo.setCurrentIndex(1)
        scale_layout.addWidget(self.scale_combo)
        scale_layout.addStretch()
        
        main_layout.addWidget(scale_group)
        
        # ===== 中部：算法选择和参数 =====
        alg_group = QGroupBox("算法选择")
        alg_layout = QVBoxLayout(alg_group)
        
        self.alg_checkboxes = {}
        self.param_buttons = {}
        
        algorithms = [
            'NSGA-II', 'MOSA', 'MOEA/D', 'SPEA2', 'MOPSO',
            'NSGA2-VNS', 'NSGA2-MOSA', 'NSGA2-VNS-MOSA'
        ]
        
        grid = QGridLayout()
        for i, alg in enumerate(algorithms):
            row = i // 2
            col = (i % 2) * 3
            
            cb = QCheckBox(alg)
            cb.setChecked(alg in ['NSGA-II', 'NSGA2-VNS-MOSA'])  # 默认选中
            self.alg_checkboxes[alg] = cb
            grid.addWidget(cb, row, col)
            
            param_btn = QPushButton("参数")
            param_btn.setFixedWidth(60)
            param_btn.clicked.connect(lambda checked, a=alg: self.edit_params(a))
            self.param_buttons[alg] = param_btn
            grid.addWidget(param_btn, row, col + 1)
        
        alg_layout.addLayout(grid)
        main_layout.addWidget(alg_group)
        
        # ===== 运行参数 =====
        run_group = QGroupBox("运行参数")
        run_layout = QHBoxLayout(run_group)
        
        run_layout.addWidget(QLabel("重复次数:"))
        self.runs_spin = QSpinBox()
        self.runs_spin.setRange(1, 30)
        self.runs_spin.setValue(10)
        run_layout.addWidget(self.runs_spin)
        
        run_layout.addWidget(QLabel("随机种子:"))
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 99999)
        self.seed_spin.setValue(42)
        run_layout.addWidget(self.seed_spin)
        
        run_layout.addStretch()
        
        self.start_btn = QPushButton("开始对比")
        self.start_btn.setFixedWidth(120)
        self.start_btn.clicked.connect(self.start_comparison)
        run_layout.addWidget(self.start_btn)
        
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.setFixedWidth(80)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_comparison)
        run_layout.addWidget(self.cancel_btn)
        
        main_layout.addWidget(run_group)
        
        # ===== 进度条 =====
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(True)
        main_layout.addWidget(self.progress_bar)
        
        # ===== 日志区 =====
        log_group = QGroupBox("运行日志")
        log_layout = QVBoxLayout(log_group)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(150)
        log_layout.addWidget(self.log_text)
        main_layout.addWidget(log_group)
        
        # ===== 结果表格 =====
        result_group = QGroupBox("对比结果")
        result_layout = QVBoxLayout(result_group)
        
        self.result_table = QTableWidget()
        self.result_table.setColumnCount(7)
        self.result_table.setHorizontalHeaderLabels([
            '算法', 'IGD Mean', 'IGD Std', 'HV Mean', 'HV Std', 'GD Mean', 'GD Std'
        ])
        self.result_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        result_layout.addWidget(self.result_table)
        
        # 导出按钮
        export_layout = QHBoxLayout()
        export_layout.addStretch()
        self.export_btn = QPushButton("导出 CSV")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self.export_results)
        export_layout.addWidget(self.export_btn)
        result_layout.addLayout(export_layout)
        
        main_layout.addWidget(result_group)
    
    def edit_params(self, alg_name: str):
        """打开参数编辑对话框"""
        dialog = ParameterDialog(self, alg_name, self.params_dict[alg_name])
        if dialog.exec_() == QDialog.Accepted:
            self.params_dict[alg_name] = dialog.get_params()
            self.log_text.append(f"已更新 {alg_name} 参数")
    
    def get_selected_algorithms(self) -> list:
        """获取选中的算法列表"""
        selected = []
        for alg, cb in self.alg_checkboxes.items():
            if cb.isChecked():
                selected.append(alg)
        return selected
    
    def start_comparison(self):
        """开始对比试验"""
        selected = self.get_selected_algorithms()
        if not selected:
            QMessageBox.warning(self, "警告", "请至少选择一个算法")
            return
        
        # 获取问题规模
        scale_text = self.scale_combo.currentText()
        if '10×6' in scale_text:
            problem_scale = '10×6'
        elif '20×7' in scale_text:
            problem_scale = '20×7'
        elif '40×7' in scale_text:
            problem_scale = '40×7'
        elif '80×7' in scale_text:
            problem_scale = '80×7'
        elif '160×14' in scale_text:
            problem_scale = '160×14'
        else:
            problem_scale = '280×14'
        
        runs = self.runs_spin.value()
        seed = self.seed_spin.value()
        
        self.log_text.clear()
        self.log_text.append(f"选中算法: {', '.join(selected)}")
        self.log_text.append(f"问题规模: {problem_scale}, 重复次数: {runs}, 种子: {seed}")
        
        # 禁用开始按钮
        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.export_btn.setEnabled(False)
        
        # 创建并启动工作线程
        self.worker = ComparisonWorker(
            selected_algorithms=selected,
            params_dict=self.params_dict,
            problem_scale=problem_scale,
            runs=runs,
            base_seed=seed
        )
        
        self.worker.progress.connect(self.on_progress)
        self.worker.log.connect(self.on_log)
        self.worker.finished_result.connect(self.on_finished)
        self.worker.error.connect(self.on_error)
        
        self.worker.start()
    
    def cancel_comparison(self):
        """取消对比试验"""
        if self.worker:
            self.worker.cancel()
            self.log_text.append("正在取消...")
    
    def on_progress(self, current: int, total: int, message: str):
        """进度更新"""
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(current)
        self.progress_bar.setFormat(f"{message} ({current}/{total})")
    
    def on_log(self, message: str):
        """日志更新"""
        self.log_text.append(message)
        # 滚动到底部
        self.log_text.verticalScrollBar().setValue(
            self.log_text.verticalScrollBar().maximum()
        )
    
    def on_finished(self, results: dict):
        """试验完成"""
        self.results = results
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.export_btn.setEnabled(True)
        
        # 填充结果表格
        self.result_table.setRowCount(len(results))
        
        for row, (alg, metrics) in enumerate(results.items()):
            self.result_table.setItem(row, 0, QTableWidgetItem(alg))
            self.result_table.setItem(row, 1, QTableWidgetItem(f"{metrics['igd_mean']:.4f}"))
            self.result_table.setItem(row, 2, QTableWidgetItem(f"{metrics['igd_std']:.4f}"))
            self.result_table.setItem(row, 3, QTableWidgetItem(f"{metrics['hv_mean']:.4f}"))
            self.result_table.setItem(row, 4, QTableWidgetItem(f"{metrics['hv_std']:.4f}"))
            self.result_table.setItem(row, 5, QTableWidgetItem(f"{metrics['gd_mean']:.4f}"))
            self.result_table.setItem(row, 6, QTableWidgetItem(f"{metrics['gd_std']:.4f}"))
        
        # 高亮最优值
        self._highlight_best_values()
        
        self.log_text.append("\n结果表格已更新")
        self.progress_bar.setValue(self.progress_bar.maximum())
    
    def _highlight_best_values(self):
        """高亮表格中的最优值"""
        if not self.results:
            return
        
        n_rows = self.result_table.rowCount()
        if n_rows == 0:
            return
        
        # IGD/GD 越小越好（列 1, 5），HV 越大越好（列 3）
        for col, best_is_min in [(1, True), (3, False), (5, True)]:
            values = []
            for row in range(n_rows):
                item = self.result_table.item(row, col)
                if item:
                    try:
                        values.append((row, float(item.text())))
                    except:
                        pass
            
            if values:
                if best_is_min:
                    best_row = min(values, key=lambda x: x[1])[0]
                else:
                    best_row = max(values, key=lambda x: x[1])[0]
                
                item = self.result_table.item(best_row, col)
                if item:
                    item.setBackground(Qt.green)
    
    def on_error(self, error_message: str):
        """错误处理"""
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.log_text.append(f"错误: {error_message}")
        QMessageBox.critical(self, "错误", error_message)
    
    def export_results(self):
        """导出结果到 CSV"""
        if not self.results:
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "保存结果", "algorithm_comparison.csv", "CSV Files (*.csv)"
        )
        
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write("Algorithm,IGD_Mean,IGD_Std,HV_Mean,HV_Std,GD_Mean,GD_Std\n")
                    for alg, metrics in self.results.items():
                        f.write(f"{alg},{metrics['igd_mean']:.6f},{metrics['igd_std']:.6f},"
                               f"{metrics['hv_mean']:.6f},{metrics['hv_std']:.6f},"
                               f"{metrics['gd_mean']:.6f},{metrics['gd_std']:.6f}\n")
                
                QMessageBox.information(self, "成功", f"结果已导出到:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"导出失败: {str(e)}")
