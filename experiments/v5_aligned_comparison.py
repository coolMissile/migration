#!/usr/bin/env python3
"""
V5 Fixed Instance: Baseline vs Progressive 对齐对比图
- 渐进 25 代全画出来（分三阶段）
- 基线第 1 代对齐到渐进第 11 代（Phase 3 开始）
- 使用累积最佳 fitness
"""
import re
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams['font.size'] = 11

RESULTS_DIR = Path("results/v5_fixed")
OUTPUT_DIR = Path("results/v5_charts")
OUTPUT_DIR.mkdir(exist_ok=True)

def extract_fitness_from_log(log_path):
    """Extract per-generation best fitness from log file"""
    fitness_per_gen = {}
    
    with open(log_path, 'r') as f:
        lines = f.readlines()
    
    current_gen = None
    for line in lines:
        if 'Gen ' in line and '---' in line:
            match = re.search(r'Gen (\d+)', line)
            if match:
                current_gen = int(match.group(1))
                continue
        
        if current_gen is not None:
            if line.strip().startswith('[') and ']' in line:
                # Skip inf values
                if 'inf' in line.lower():
                    continue
                
                # Try to find any number (fitness value) at end of line
                match = re.search(r'([\d.]+)\s*$', line.strip())
                if match:
                    try:
                        fitness = float(match.group(1))
                    except:
                        continue
                    
                    # Keep the best (minimum) for this generation
                    if current_gen not in fitness_per_gen or fitness < fitness_per_gen[current_gen]:
                        fitness_per_gen[current_gen] = fitness
    
    # Convert to list (per-gen values)
    if not fitness_per_gen:
        return [], []
    max_gen = max(fitness_per_gen.keys())
    per_gen = []
    for g in range(1, max_gen + 1):
        per_gen.append(fitness_per_gen.get(g, None))
    
    # Compute cumulative best
    cumulative = []
    best_so_far = float('inf')
    for v in per_gen:
        if v is not None:
            best_so_far = min(best_so_far, v)
        cumulative.append(best_so_far if best_so_far < float('inf') else None)
    
    return per_gen, cumulative

def plot_aligned_comparison(problem_key, problem_name):
    """Generate aligned comparison chart for a problem"""
    baseline_log = RESULTS_DIR / f"{problem_key}_baseline.log"
    prog_log = RESULTS_DIR / f"{problem_key}_progressive.log"
    
    if not baseline_log.exists() or not prog_log.exists():
        print(f"  Skipping {problem_key}: logs not found")
        return None
    
    baseline_per_gen, baseline_cum = extract_fitness_from_log(baseline_log)
    prog_per_gen, prog_cum = extract_fitness_from_log(prog_log)
    
    if not baseline_per_gen or not prog_per_gen:
        print(f"  Skipping {problem_key}: no fitness data")
        return None
    
    # 创建图表
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # =============================================
    # 图1: 完整进化曲线 - Baseline 从 Gen 11 开始
    # =============================================
    ax1 = axes[0]
    
    # Phase 1 (Gen 1-5): Easy - 用 per_gen 显示
    p1_vals = prog_per_gen[:5]
    p1_x = [i+1 for i, v in enumerate(p1_vals) if v is not None]
    p1_y = [v for v in p1_vals if v is not None]
    if p1_y:
        ax1.plot(p1_x, p1_y, 's-', label='Progressive P1 (Easy)', 
                 color='lightgreen', linewidth=2, markersize=6)
    
    # Phase 2 (Gen 6-10): Mid
    p2_vals = prog_per_gen[5:10]
    p2_x = [i+6 for i, v in enumerate(p2_vals) if v is not None]
    p2_y = [v for v in p2_vals if v is not None]
    if p2_y:
        ax1.plot(p2_x, p2_y, 's-', label='Progressive P2 (Mid)', 
                 color='gold', linewidth=2, markersize=6)
    
    # Phase 3 (Gen 11-25): Hard - 用累积最佳
    # 但是 Phase 3 需要从 Hard 的第一代开始重新计算累积
    p3_vals = prog_per_gen[10:25]
    p3_cum = []
    best = float('inf')
    for v in p3_vals:
        if v is not None:
            best = min(best, v)
        p3_cum.append(best if best < float('inf') else None)
    
    p3_x = [i+11 for i, v in enumerate(p3_cum) if v is not None]
    p3_y = [v for v in p3_cum if v is not None]
    if p3_y:
        ax1.plot(p3_x, p3_y, 's-', label='Progressive P3 (Hard)', 
                 color='steelblue', linewidth=2, markersize=6)
    
    # Baseline: 累积最佳，平移到从 Gen 11 开始
    # 注意：Baseline 可能前几轮是 inf，需要过滤
    baseline_valid = [(i, v) for i, v in enumerate(baseline_cum[:15]) if v is not None and v < float('inf')]
    baseline_x = [i+11 for i, v in baseline_valid]
    baseline_y = [v for i, v in baseline_valid]
    if baseline_y:
        ax1.plot(baseline_x, baseline_y, 'o-', label=f'Baseline (Hard, shifted; {len(baseline_y)}/15 valid)', 
                 color='coral', linewidth=2, markersize=6)
    
    # 阶段分隔线
    ax1.axvline(x=5.5, color='gray', linestyle='--', alpha=0.5)
    ax1.axvline(x=10.5, color='gray', linestyle='--', alpha=0.5)
    
    # 获取 y 轴范围来放置标签
    ax1.autoscale()
    y_min, y_max = ax1.get_ylim()
    label_y = y_min + (y_max - y_min) * 0.05
    ax1.text(3, label_y, 'P1\nEasy', ha='center', fontsize=9, color='gray')
    ax1.text(8, label_y, 'P2\nMid', ha='center', fontsize=9, color='gray')
    ax1.text(18, label_y, 'P3 Hard\n& Baseline', ha='center', fontsize=9, color='gray')
    
    ax1.set_xlabel('Generation')
    ax1.set_ylabel('Best Fitness')
    ax1.set_title(f'{problem_name}: Baseline Shifted to Align with Progressive P3')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 26)
    
    # =============================================
    # 图2: HARD 阶段对齐对比 (1-15 对齐)
    # =============================================
    ax2 = axes[1]
    
    # Baseline: 重新计算累积最佳（只用有效值）
    baseline_per_gen_valid = [v for v in baseline_per_gen[:15] if v is not None and v < float('inf')]
    baseline_hard_cum = []
    best = float('inf')
    for v in baseline_per_gen_valid:
        best = min(best, v)
        baseline_hard_cum.append(best)
    
    baseline_hard_x = list(range(1, len(baseline_hard_cum) + 1))
    baseline_hard_y = baseline_hard_cum
    
    # Progressive Phase 3: 累积最佳
    progressive_hard_x = list(range(1, len(p3_y) + 1)) if p3_y else []
    progressive_hard_y = p3_y
    
    if baseline_hard_y:
        ax2.plot(baseline_hard_x, baseline_hard_y, 'o-', 
                 label=f'Baseline ({len(baseline_hard_y)} valid) - Final: {baseline_hard_y[-1]:,.2f}', 
                 color='coral', linewidth=2.5, markersize=8)
    
    if progressive_hard_y:
        ax2.plot(progressive_hard_x, progressive_hard_y, 's-', 
                 label=f'Progressive P3 ({len(progressive_hard_y)} gens) - Final: {progressive_hard_y[-1]:,.2f}', 
                 color='steelblue', linewidth=2.5, markersize=8)
    
    ax2.set_xlabel('Generations on HARD instances (aligned, valid only)')
    ax2.set_ylabel('Cumulative Best Fitness')
    ax2.set_title(f'{problem_name}: Baseline vs Progressive P3 (Aligned)')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    # 改进百分比
    if baseline_hard_y and progressive_hard_y:
        improvement = (baseline_hard_y[-1] - progressive_hard_y[-1]) / baseline_hard_y[-1] * 100
        color = 'green' if improvement > 0 else 'red'
        sign = '+' if improvement > 0 else ''
        ax2.text(0.5, 0.95, f'Progressive {sign}{improvement:.1f}% vs Baseline', 
                 transform=ax2.transAxes, fontsize=12, fontweight='bold',
                 ha='center', va='top', color=color,
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    output_path = OUTPUT_DIR / f"{problem_key}_aligned.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # 打印对比数据
    if baseline_hard_y and progressive_hard_y:
        improvement = (baseline_hard_y[-1] - progressive_hard_y[-1]) / baseline_hard_y[-1] * 100
        print(f"  {problem_key.upper()}: Baseline={baseline_hard_y[-1]:.2f}, Progressive={progressive_hard_y[-1]:.2f} ({improvement:+.1f}%)")
    
    return output_path

def main():
    print("=" * 60)
    print("V5 Fixed Instance: Aligned Comparison Charts")
    print("=" * 60)
    
    problems = {
        'bpp': 'Bin Packing Problem',
        'tsp': 'Traveling Salesman Problem',
        'fssp': 'Flow Shop Scheduling',
        'cvrp': 'Capacitated VRP',
    }
    
    print("\nGenerating aligned comparison charts...")
    for problem_key, problem_name in problems.items():
        plot_aligned_comparison(problem_key, problem_name)
    
    print("\n" + "=" * 60)
    print(f"Charts saved to: {OUTPUT_DIR.absolute()}")
    print("=" * 60)

if __name__ == "__main__":
    main()
