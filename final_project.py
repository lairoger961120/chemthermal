"""
ChemThermo 2.0：多重平行反應與吸放熱動態模擬
安裝：pip install numpy matplotlib

模型：A -> B（反應1）、A -> C（反應2）
假設：定容、充分混合、絕熱批次反應器；兩反應皆對 A 為一級反應；
      Arrhenius 速率常數；ΔH 與體積熱容量固定；Euler 數值積分。

單位：濃度 mol/L、時間 s、溫度 K、Ea 與 ΔH J/mol、
      速率 mol/(L s)、體積熱容量 J/(L K)。
"""

import csv
import math
import numpy as np
import matplotlib.pyplot as plt

R = 8.314462618


def get_number(prompt, default, minimum=None):
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        if not raw:
            return float(default)
        try:
            value = float(raw)
            if not math.isfinite(value) or (minimum is not None and value < minimum):
                print("數值不合法，請重新輸入。")
                continue
            return value
        except ValueError:
            print("請輸入數字。")


def get_parameters():
    print("\n直接按 Enter 使用預設值。")
    p = {}

    print("\n【初始條件】")
    p["CA0"] = get_number("A 初始濃度 (mol/L)", 1.0, 0)
    p["T0"] = get_number("初始溫度 (K)", 330.0, 1)
    p["duration"] = get_number("模擬總時間 (s)", 1500.0, 0.001)
    p["dt"] = get_number("時間步長 dt (s)", 0.1, 0.000001)

    print("\n【反應一：A -> B】")
    p["A1"] = get_number("指前因子 A1 (1/s)", 1.0e7, 0)
    p["Ea1"] = get_number("活化能 Ea1 (J/mol)", 55000.0, 0)
    p["dH1"] = get_number("反應焓 ΔH1 (J/mol；放熱為負)", -80000.0)

    print("\n【反應二：A -> C】")
    p["A2"] = get_number("指前因子 A2 (1/s)", 5.0e7, 0)
    p["Ea2"] = get_number("活化能 Ea2 (J/mol)", 65000.0, 0)
    p["dH2"] = get_number("反應焓 ΔH2 (J/mol；吸熱為正)", 40000.0)

    print("\n【系統熱性質】")
    p["Cv"] = get_number("體積熱容量 (J/(L K))", 4000.0, 0.000001)

    if p["dt"] >= p["duration"]:
        raise ValueError("dt 必須小於模擬總時間。")

    if math.ceil(p["duration"] / p["dt"]) > 2_000_000:
        raise ValueError("時間步數超過 2,000,000，請增加 dt 或縮短總時間。")

    return p


def arrhenius(A, Ea, T):
    """Arrhenius equation: k = A exp(-Ea / RT)。"""
    exponent = max(-Ea / (R * T), -700)
    return A * math.exp(exponent)


def calculate_rates(CA, T, p):
    k1 = arrhenius(p["A1"], p["Ea1"], T)
    k2 = arrhenius(p["A2"], p["Ea2"], T)

    return k1 * CA, k2 * CA


def simulate(p):
    n = int(math.ceil(p["duration"] / p["dt"]))

    time = np.zeros(n + 1)
    CA = np.zeros(n + 1)
    CB = np.zeros(n + 1)
    CC = np.zeros(n + 1)
    T = np.zeros(n + 1)
    rate1 = np.zeros(n + 1)
    rate2 = np.zeros(n + 1)
    heat = np.zeros(n + 1)

    ca = p["CA0"]
    cb = 0.0
    cc = 0.0
    temp = p["T0"]
    total_heat = 0.0

    CA[0] = ca
    CB[0] = cb
    CC[0] = cc
    T[0] = temp

    rate1[0], rate2[0] = calculate_rates(ca, temp, p)

    for i in range(n):

        step = min(p["dt"], p["duration"] - i * p["dt"])

        r1, r2 = calculate_rates(ca, temp, p)

        # 此時間步的反應進度；按比例限制，避免 A 濃度成為負值。
        extent1 = r1 * step
        extent2 = r2 * step

        total_extent = extent1 + extent2

        if total_extent > ca and total_extent > 0:
            scale = ca / total_extent
            extent1 *= scale
            extent2 *= scale

        ca = max(0.0, ca - extent1 - extent2)

        cb += extent1
        cc += extent2

        # 放熱反應 ΔH < 0，因此 -ΔH * extent > 0，系統溫度上升。
        heat_step = -(p["dH1"] * extent1 + p["dH2"] * extent2)

        total_heat += heat_step

        temp += heat_step / p["Cv"]

        if temp <= 0:
            raise ValueError("計算得到非正溫度，請檢查參數或縮小 dt。")

        time[i + 1] = min((i + 1) * p["dt"], p["duration"])

        CA[i + 1] = ca
        CB[i + 1] = cb
        CC[i + 1] = cc
        T[i + 1] = temp

        heat[i + 1] = total_heat

        rate1[i + 1], rate2[i + 1] = calculate_rates(ca, temp, p)

    return {
        "time": time,
        "CA": CA,
        "CB": CB,
        "CC": CC,
        "T": T,
        "rate1": rate1,
        "rate2": rate2,
        "heat": heat
    }


def show_summary(p, data):

    print("\n========== 模擬結果 ==========")

    print(f"最終 [A]：{data['CA'][-1]:.5f} mol/L")
    print(f"最終 [B]：{data['CB'][-1]:.5f} mol/L")
    print(f"最終 [C]：{data['CC'][-1]:.5f} mol/L")

    print(f"初始溫度：{data['T'][0]:.3f} K")
    print(f"最終溫度：{data['T'][-1]:.3f} K")

    print(f"溫度變化：{data['T'][-1] - data['T'][0]:.3f} K")

    print(f"累積反應熱：{data['heat'][-1]:.3f} J/L")

    products = data["CB"][-1] + data["CC"][-1]

    if products > 0:
        print(f"B 生成物比例：{100 * data['CB'][-1] / products:.2f}%")
        print(f"C 生成物比例：{100 * data['CC'][-1] / products:.2f}%")

    balance = data["CA"] + data["CB"] + data["CC"]

    print(
        f"最大物料衡算誤差："
        f"{np.max(np.abs(balance - p['CA0'])):.3e} mol/L"
    )


def plot_results(data):

    t = data["time"]

    fig, ax = plt.subplots(2, 2, figsize=(12, 8))

    # 第一張圖：濃度變化
    ax[0, 0].plot(t, data["CA"], label="A")
    ax[0, 0].plot(t, data["CB"], label="B")
    ax[0, 0].plot(t, data["CC"], label="C")

    ax[0, 0].set(
        title="Concentration vs Time",
        xlabel="Time (s)",
        ylabel="Concentration (mol/L)"
    )

    ax[0, 0].legend()
    ax[0, 0].grid(True)

    # 第二張圖：溫度變化
    ax[0, 1].plot(t, data["T"], label="Temperature")

    ax[0, 1].set(
        title="Temperature vs Time",
        xlabel="Time (s)",
        ylabel="Temperature (K)"
    )

    ax[0, 1].legend()
    ax[0, 1].grid(True)

    # 第三張圖：反應速率變化
    ax[1, 0].plot(t, data["rate1"], label="R1: A -> B")
    ax[1, 0].plot(t, data["rate2"], label="R2: A -> C")

    ax[1, 0].set(
        title="Reaction Rate vs Time",
        xlabel="Time (s)",
        ylabel="Rate (mol/(L s))"
    )

    ax[1, 0].legend()
    ax[1, 0].grid(True)

    # 第四張圖：累積反應熱
    ax[1, 1].plot(t, data["heat"], label="Cumulative heat")

    ax[1, 1].set(
        title="Cumulative Reaction Heat vs Time",
        xlabel="Time (s)",
        ylabel="Heat (J/L)"
    )

    ax[1, 1].legend()
    ax[1, 1].grid(True)

    fig.suptitle(
        "ChemThermo 2.0: Parallel Reactions with Thermal Feedback"
    )

    plt.tight_layout()
    plt.show()


def save_csv(data):

    filename = input(
        "CSV 檔名 [chemthermo2_results.csv]："
    ).strip()

    if not filename:
        filename = "chemthermo2_results.csv"

    if not filename.lower().endswith(".csv"):
        filename += ".csv"

    with open(filename, "w", newline="", encoding="utf-8-sig") as f:

        writer = csv.writer(f)

        writer.writerow([
            "time_s",
            "CA_mol_L",
            "CB_mol_L",
            "CC_mol_L",
            "temperature_K",
            "rate1_mol_L_s",
            "rate2_mol_L_s",
            "cumulative_heat_J_L"
        ])

        for i in range(len(data["time"])):

            writer.writerow([
                data[key][i]
                for key in (
                    "time",
                    "CA",
                    "CB",
                    "CC",
                    "T",
                    "rate1",
                    "rate2",
                    "heat"
                )
            ])

    print(f"已儲存至 {filename}")


def main():

    print("=" * 58)
    print("                  ChemThermo 2.0")
    print(" Parallel Reactions & Thermal Feedback Simulation")
    print("=" * 58)

    print("反應模型：R1: A -> B（預設放熱）；R2: A -> C（預設吸熱）")
    print("預設為絕熱批次反應器。可直接按 Enter 使用預設參數。")

    while True:

        try:
            parameters = get_parameters()

            results = simulate(parameters)

            show_summary(parameters, results)

            plot_results(results)

            if input("\n是否儲存模擬數據？(y/n)：").strip().lower() == "y":
                save_csv(results)

            if input("\n是否再執行一次？(y/n)：").strip().lower() != "y":

                print("感謝使用 ChemThermo 2.0！")
                break

        except (
            ValueError,
            OverflowError,
            FloatingPointError
        ) as error:

            print(f"模擬無法完成：{error}")
            print("請檢查輸入參數，或縮小時間步長。")

        except KeyboardInterrupt:

            print("\n程式已中止。")


if __name__ == "__main__":
    main()