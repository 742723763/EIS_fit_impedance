"""
EIS 拟合增强脚本 (impedance.py) - v2 修正版
修复: Wo2 参数缺失导致 circuit length 不匹配
"""

import os
import re
import json
import shutil
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from datetime import datetime
from impedance.models.circuits import CustomCircuit
from impedance.visualization import plot_nyquist, plot_bode

warnings.filterwarnings('ignore', category=RuntimeWarning)

# ===================== 用户配置区 =====================
DATA_PATH = r'F:\PythonProject\EIS\fit_eis_impedance\SiC_UC25MPa_0.5C_30cycle_EIS.txt'

# 模型 B: 带末端 Wo2 (两个 Warburg)
CIRCUIT_STR = 'L0-R0-p(R1,CPE1)-p(R2-Wo1,CPE2)-Wo2'

# 修正: Wo2 需要 2 个参数 (Wo2_R, Wo2_T)，共 12 个
INITIAL_GUESS = [
    1e-7,      # 0  L0      [H]
    0.032,     # 1  R0      [Ω]
    0.015,     # 2  R1      [Ω]  SEI
    1e-3,      # 3  CPE1_T  [S·s^a]
    0.8,       # 4  CPE1_P  []
    0.05,      # 5  R2      [Ω]  Rct
    0.1,       # 6  Wo1_R   [Ω]
    1.0,       # 7  Wo1_T   [s]
    0.1,       # 8  CPE2_T  [S·s^a]
    0.8,       # 9  CPE2_P  []
    0.5,       # 10 Wo2_R   [Ω]  <-- 补上的第1个参数
    10.0       # 11 Wo2_T   [s]  <-- 补上的第2个参数
]

OUTPUT_ROOT = r'F:\PythonProject\EIS\fit_eis_impedance\results'
F_MIN = None
F_MAX = None
# ======================================================


def parse_circuit_parts(circuit_str):
    s = circuit_str.replace(" ", "")
    parts = []
    current = ""
    depth = 0
    for char in s:
        if char == '(':
            depth += 1
            current += char
        elif char == ')':
            depth -= 1
            current += char
        elif char == '-' and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += char
    if current:
        parts.append(current)
    return parts


def draw_element_symbol(ax, x, y, elem_name, width=1.0, height=0.6):
    if elem_name.startswith('R'):
        rect = patches.Rectangle((x, y - height / 2), width, height,
                                 linewidth=1.5, edgecolor='black', facecolor='#FFF8DC')
        ax.add_patch(rect)
        ax.text(x + width / 2, y, elem_name, ha='center', va='center',
                fontsize=10, fontweight='bold')
    elif elem_name.startswith('C') and not elem_name.startswith('CP'):
        ax.plot([x + width * 0.35, x + width * 0.35], [y - height / 2, y + height / 2], 'k-', linewidth=2.2)
        ax.plot([x + width * 0.65, x + width * 0.65], [y - height / 2, y + height / 2], 'k-', linewidth=2.2)
        ax.text(x + width / 2, y + height / 2 + 0.12, elem_name,
                ha='center', va='bottom', fontsize=9)
    elif elem_name.startswith('L'):
        t = np.linspace(0, 1, 100)
        spiral_x = x + width * t
        spiral_y = y + 0.12 * np.sin(5 * np.pi * t)
        ax.plot(spiral_x, spiral_y, 'k-', linewidth=1.8)
        ax.text(x + width / 2, y + height / 2 + 0.15, elem_name,
                ha='center', va='bottom', fontsize=9)
    elif elem_name.startswith('CPE'):
        rect = patches.Rectangle((x, y - height / 2), width, height,
                                 linewidth=1.5, edgecolor='#1f77b4', facecolor='#dbe9f4',
                                 linestyle='--', alpha=0.9)
        ax.add_patch(rect)
        ax.text(x + width / 2, y, elem_name, ha='center', va='center',
                fontsize=9, color='#1f77b4', fontweight='bold')
    elif elem_name.startswith('Wo') or elem_name.startswith('W') or elem_name.startswith('Ws'):
        rect = patches.Rectangle((x, y - height / 2), width, height,
                                 linewidth=1.5, edgecolor='#2ca02c', facecolor='#d4edda', alpha=0.9)
        ax.add_patch(rect)
        for i in range(4):
            offset = 0.15 + i * width / 4.5
            ax.plot([x + offset, x + offset + 0.18],
                   [y - height / 2 + 0.05, y + height / 2 - 0.05],
                   '#2ca02c', linewidth=0.9, alpha=0.6)
        ax.text(x + width / 2, y, elem_name, ha='center', va='center',
                fontsize=9, color='#2ca02c', fontweight='bold')
    else:
        rect = patches.Rectangle((x, y - height / 2), width, height,
                                 linewidth=1, edgecolor='gray', facecolor='lightgray')
        ax.add_patch(rect)
        ax.text(x + width / 2, y, elem_name, ha='center', va='center', fontsize=9)
    return x + width


def draw_circuit_diagram(circuit_str, save_path=None, figsize=(14, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis('off')

    parts = parse_circuit_parts(circuit_str)
    start_x = 0.6
    y_center = 2.0
    elem_width = 1.1
    gap = 0.45

    x = start_x
    for i, part in enumerate(parts):
        if i > 0:
            ax.plot([prev_end, x], [y_center, y_center], 'k-', linewidth=1.5)

        if part.startswith('p(') and part.endswith(')'):
            inner = part[2:-1]
            inner_parts = parse_circuit_parts(inner)
            n_branch = len(inner_parts)
            branch_h = 1.0
            total_h = (n_branch - 1) * branch_h
            y_positions = [y_center + total_h / 2 - j * branch_h for j in range(n_branch)]

            box_left = x
            box_right = x + elem_width

            ax.plot([box_left, box_left], [y_positions[-1], y_positions[0]], 'k-', linewidth=1.5)
            ax.plot([box_right, box_right], [y_positions[-1], y_positions[0]], 'k-', linewidth=1.5)

            ax.plot([x - gap / 2, box_left], [y_center, y_center], 'k-', linewidth=1.5)
            ax.plot([box_left, box_left], [y_center, y_positions[0]], 'k-', linewidth=1.5)
            ax.plot([box_left, box_left], [y_center, y_positions[-1]], 'k-', linewidth=1.5)

            for j, (branch, branch_y) in enumerate(zip(inner_parts, y_positions)):
                branch_clean = branch.replace(' ', '')
                sub_parts = parse_circuit_parts(branch_clean)

                if len(sub_parts) == 1:
                    ex = draw_element_symbol(ax, box_left + 0.08, branch_y, sub_parts[0],
                                            width=elem_width - 0.16, height=0.45)
                    ax.plot([box_left, box_left + 0.08], [branch_y, branch_y], 'k-', linewidth=1.5)
                    ax.plot([ex, box_right], [branch_y, branch_y], 'k-', linewidth=1.5)
                else:
                    sub_x = box_left + 0.05
                    sub_width = (elem_width - 0.1) / len(sub_parts)
                    for k, sub_elem in enumerate(sub_parts):
                        ex = draw_element_symbol(ax, sub_x, branch_y, sub_elem,
                                                width=sub_width * 0.85, height=0.4)
                        if k < len(sub_parts) - 1:
                            ax.plot([ex, ex + sub_width * 0.15], [branch_y, branch_y], 'k-', linewidth=1.5)
                        sub_x = ex + sub_width * 0.15
                    ax.plot([box_left, box_left + 0.05], [branch_y, branch_y], 'k-', linewidth=1.5)
                    ax.plot([sub_x - sub_width * 0.15, box_right], [branch_y, branch_y], 'k-', linewidth=1.5)

            ax.plot([box_right, box_right + gap / 2], [y_center, y_center], 'k-', linewidth=1.5)
            ax.plot([box_right, box_right], [y_center, y_positions[0]], 'k-', linewidth=1.5)
            ax.plot([box_right, box_right], [y_center, y_positions[-1]], 'k-', linewidth=1.5)

            x = box_right + gap
        else:
            ex = draw_element_symbol(ax, x, y_center, part, width=elem_width)
            x = ex + gap

        prev_end = x - gap

    ax.text((start_x + prev_end) / 2, 3.4,
            f'Equivalent Circuit: {circuit_str}',
            ha='center', va='center', fontsize=13, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#f0f0f0', edgecolor='black', alpha=0.9))

    ax.set_xlim(0, prev_end + 0.8)
    ax.set_ylim(0.3, 3.7)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
        print(f"[Saved] Circuit diagram -> {save_path}")
    plt.show()
    return fig, ax


def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sample_name = os.path.splitext(os.path.basename(DATA_PATH))[0]
    out_dir = os.path.join(OUTPUT_ROOT, f"{sample_name}_{timestamp}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"[Output Dir] {out_dir}")

    shutil.copy2(DATA_PATH, os.path.join(out_dir, "raw_data.txt"))

    data = np.loadtxt(DATA_PATH)
    f = data[:, 0]
    Z = data[:, 1] + 1j * data[:, 2]

    if F_MIN is not None:
        mask = f >= F_MIN
        f, Z = f[mask], Z[mask]
    if F_MAX is not None:
        mask = f <= F_MAX
        f, Z = f[mask], Z[mask]

    print(f"[Data] Points: {len(f)}, Freq: {f.min():.2e} ~ {f.max():.2e} Hz")

    # 1. 电路图
    circuit_fig_path = os.path.join(out_dir, "00_equivalent_circuit.png")
    draw_circuit_diagram(CIRCUIT_STR, save_path=circuit_fig_path)

    # 2. 拟合
    circuit = CustomCircuit(circuit=CIRCUIT_STR, initial_guess=INITIAL_GUESS)
    print(f"\n[Circuit] {CIRCUIT_STR}")
    circuit.fit(f, Z)
    print(circuit)

    # 3. 预测
    f_pred = np.logspace(np.log10(f.min()), np.log10(f.max()), 300)
    Z_fit = circuit.predict(f_pred)
    Z_fit_data = circuit.predict(f)

    # 4. Nyquist
    fig, ax = plt.subplots(figsize=(7, 7))
    plot_nyquist(Z, ax=ax, fmt='o', markersize=4, label='Experimental')
    plot_nyquist(Z_fit, ax=ax, fmt='-', linewidth=2, label='Fitted')
    ax.set_title(f'Nyquist Plot\n{CIRCUIT_STR}', fontsize=12)
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    nyq_path = os.path.join(out_dir, "01_nyquist.png")
    plt.savefig(nyq_path, dpi=200)
    plt.show()
    print(f"[Saved] {nyq_path}")

    # 5. Zoom
    fig, ax = plt.subplots(figsize=(6, 6))
    plot_nyquist(Z, ax=ax, fmt='o', markersize=4, label='Experimental')
    plot_nyquist(Z_fit, ax=ax, fmt='-', linewidth=2, label='Fitted')
    z_re_mid = np.median(Z.real)
    ax.set_xlim(z_re_mid * 0.5, z_re_mid * 2.5)
    ax.set_ylim(-0.03, 0.03)
    ax.set_title('Nyquist - High Frequency Zoom', fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    nyq_zoom_path = os.path.join(out_dir, "02_nyquist_zoom.png")
    plt.savefig(nyq_zoom_path, dpi=200)
    plt.show()
    print(f"[Saved] {nyq_zoom_path}")

    # 6. Bode
    fig, axes = plt.subplots(nrows=2, figsize=(8, 6))
    plot_bode(f, Z, axes=axes, fmt='o', markersize=3, label='Experimental')
    plot_bode(f_pred, Z_fit, axes=axes, fmt='-', linewidth=2, label='Fitted')
    axes[0].legend(); axes[1].legend()
    axes[0].grid(True, alpha=0.3); axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    bode_path = os.path.join(out_dir, "03_bode.png")
    plt.savefig(bode_path, dpi=200)
    plt.show()
    print(f"[Saved] {bode_path}")

    # 7. Residuals
    res_re = Z.real - Z_fit_data.real
    res_im = Z.imag - Z_fit_data.imag
    fig, axes = plt.subplots(nrows=2, figsize=(8, 6), sharex=True)
    axes[0].semilogx(f, res_re, 'o-', color='blue', markersize=3)
    axes[0].axhline(0, color='red', linestyle='--', alpha=0.5)
    axes[0].set_ylabel("ΔZ' (Ω)", fontsize=11)
    axes[0].set_title('Residuals - Real Part', fontsize=12)
    axes[0].grid(True, alpha=0.3, which='both')

    axes[1].semilogx(f, res_im, 'o-', color='green', markersize=3)
    axes[1].axhline(0, color='red', linestyle='--', alpha=0.5)
    axes[1].set_ylabel("ΔZ'' (Ω)", fontsize=11)
    axes[1].set_xlabel('Frequency (Hz)', fontsize=11)
    axes[1].set_title('Residuals - Imaginary Part', fontsize=12)
    axes[1].grid(True, alpha=0.3, which='both')
    plt.tight_layout()
    res_path = os.path.join(out_dir, "04_residuals.png")
    plt.savefig(res_path, dpi=200)
    plt.show()
    print(f"[Saved] {res_path}")

    # 8. CSV data
    df_exp = pd.DataFrame({
        'freq_Hz': f,
        'Z_re_exp_Ohm': Z.real,
        'Z_im_exp_Ohm': Z.imag,
        'Z_mag_exp_Ohm': np.abs(Z),
        'Z_phase_exp_deg': np.angle(Z, deg=True)
    })
    df_fit = pd.DataFrame({
        'freq_Hz': f_pred,
        'Z_re_fit_Ohm': Z_fit.real,
        'Z_im_fit_Ohm': Z_fit.imag,
        'Z_mag_fit_Ohm': np.abs(Z_fit),
        'Z_phase_fit_deg': np.angle(Z_fit, deg=True)
    })
    df_exp.to_csv(os.path.join(out_dir, "data_experimental.csv"), index=False)
    df_fit.to_csv(os.path.join(out_dir, "data_fitted.csv"), index=False)
    print("[Saved] data_experimental.csv & data_fitted.csv")

    # 9. 参数汇总
    params = circuit.parameters_
    conf = circuit.conf_

    # 修正: 12 个参数的显式命名
    raw_names = ['L0', 'R0', 'R1', 'CPE1_0', 'CPE1_1',
                 'R2', 'Wo1_0', 'Wo1_1', 'CPE2_0', 'CPE2_1',
                 'Wo2_0', 'Wo2_1']
    units = ['H', 'Ohm', 'Ohm', 'S·s^a', '',
             'Ohm', 'Ohm', 's', 'S·s^a', '',
             'Ohm', 's']

    rmse = float(np.sqrt(np.mean(res_re ** 2 + res_im ** 2)))
    rel_err = float(rmse / np.mean(np.abs(Z)) * 100)

    result_dict = {
        "sample": sample_name,
        "circuit_string": CIRCUIT_STR,
        "timestamp": timestamp,
        "data_points": len(f),
        "freq_range_Hz": [float(f.min()), float(f.max())],
        "fit_quality": {"RMSE_Ohm": rmse, "relative_error_percent": rel_err},
        "parameters": {}
    }

    rows = []
    for name, val, err, unit in zip(raw_names, params, conf, units):
        result_dict["parameters"][name] = {
            "value": float(val), "error": float(err), "unit": unit
        }
        rows.append({"Parameter": name, "Value": val, "Error": err, "Unit": unit})

    with open(os.path.join(out_dir, "fit_results.json"), 'w', encoding='utf-8') as fj:
        json.dump(result_dict, fj, indent=2, ensure_ascii=False)
    print("[Saved] fit_results.json")

    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "fit_parameters.csv"), index=False)
    print("[Saved] fit_parameters.csv")

    # 10. TXT report
    with open(os.path.join(out_dir, "fit_report.txt"), 'w', encoding='utf-8') as ft:
        ft.write("=" * 70 + "\n")
        ft.write(f"EIS Fitting Report - {sample_name}\n")
        ft.write(f"Timestamp: {timestamp}\n")
        ft.write(f"Circuit: {CIRCUIT_STR}\n")
        ft.write("=" * 70 + "\n\n")
        ft.write(f"Data Points: {len(f)}\n")
        ft.write(f"Frequency Range: {f.min():.2e} ~ {f.max():.2e} Hz\n")
        ft.write(f"RMSE: {rmse:.4e} Ω\n")
        ft.write(f"Relative Error: {rel_err:.2f}%\n\n")
        ft.write("Fitted Parameters:\n")
        ft.write("-" * 70 + "\n")
        ft.write(f"{'Parameter':<<12} {'Value':<<16} {'Error':<<14} {'Unit':<<10}\n")
        ft.write("-" * 70 + "\n")
        for r in rows:
            ft.write(f"{r['Parameter']:<12} {r['Value']:<16.4e} {r['Error']:<14.4e} {r['Unit']:<10}\n")
        ft.write("=" * 70 + "\n")

        # 关键电阻 (索引不变: R0=1, R1=2, R2=5)
        try:
            R0, R1, R2 = params[1], params[2], params[5]
            ft.write("\n[Key Resistances]\n")
            ft.write(f"  R0 (Ohmic):         {R0:.4f} Ω\n")
            ft.write(f"  R1 (SEI):           {R1:.4f} Ω\n")
            ft.write(f"  R2 (Rct):           {R2:.4f} Ω\n")
            ft.write(f"  Total Polarization: {R1 + R2:.4f} Ω\n")
            ft.write(f"  Total Resistance:   {R0 + R1 + R2:.4f} Ω\n")

            # CPE 等效电容 (索引: CPE1=3,4; CPE2=8,9)
            C1T, C1P = params[3], params[4]
            C2T, C2P = params[8], params[9]
            C_sei = (C1T * R1 ** (1 - C1P)) ** (1 / C1P)
            C_dl = (C2T * R2 ** (1 - C2P)) ** (1 / C2P)
            ft.write(f"\n[Equivalent Capacitance (Brug)]\n")
            ft.write(f"  C_SEI: {C_sei:.4e} F\n")
            ft.write(f"  C_dl:  {C_dl:.4e} F\n")

            # Warburg 参数
            Wo1_R, Wo1_T = params[6], params[7]
            Wo2_R, Wo2_T = params[10], params[11]
            ft.write(f"\n[Warburg Parameters]\n")
            ft.write(f"  Wo1 (interface):  Z0={Wo1_R:.4f} Ω, τ={Wo1_T:.2f} s\n")
            ft.write(f"  Wo2 (bulk):       Z0={Wo2_R:.4f} Ω, τ={Wo2_T:.2f} s\n")
        except Exception as e:
            ft.write(f"\n[Note] Auto-extraction skipped: {e}\n")
    print("[Saved] fit_report.txt")

    print(f"\n{'='*70}")
    print(f"✅ ALL RESULTS SAVED TO: {out_dir}")
    print(f"{'='*70}")
    return out_dir


if __name__ == '__main__':
    main()