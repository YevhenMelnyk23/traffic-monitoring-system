import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from src.optimizer.config import PLATFORMS
from src.optimizer.ahp import SCENARIOS

TEAL, BLUE, RUST, GREY = "#12695e", "#30568c", "#ad481f", "#a9b4bb"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#263236",
        "axes.edgecolor": "#849294",
        "axes.titlelocation": "left",
        "axes.titlesize": 11,
        "axes.titleweight": "semibold",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def save(fig, directory, name, footer):
    fig.text(0.09, 0.025, footer, ha="left", va="bottom", fontsize=8, color="#425055")
    fig.savefig(directory / name, dpi=300, facecolor="white")
    plt.close(fig)


def plot_front(table, directory):
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.15))
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.32, top=0.90, wspace=0.34)
    for ax, platform, color in zip(axes, PLATFORMS, (TEAL, BLUE)):
        sub = table[(table.platform == platform) & table.feasible]
        front = sub[sub.pareto]
        ax.scatter(
            sub.cycle_ms, sub.k1, s=22, facecolors="white", edgecolors=GREY, lw=0.9
        )
        ax.scatter(front.cycle_ms, front.k1, s=28, color=color, marker="o")
        best = front[front.selected]
        ax.scatter(
            best.cycle_ms,
            best.k1,
            s=140,
            marker="*",
            color=RUST,
            edgecolor="white",
            linewidth=0.6,
            zorder=5,
        )
        ax.set(title=platform, xlabel="Середній час циклу, мс")
        digits = 2 if sub.k1.max() - sub.k1.min() > 0.1 else 3
        ax.yaxis.set_major_formatter(
            lambda value, pos, n=digits: f"{value:.{n}f}".replace(".", ",")
        )
        ax.grid(alpha=0.22, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Інтегральна якість k₁")
    handles = [
        Line2D([], [], ls="", marker="o", color=GREY, mfc="white", label="Допустимі"),
        Line2D([], [], ls="", marker="o", color=TEAL, label="Фронт за 4 критеріями"),
        Line2D([], [], ls="", marker="*", ms=12, color=RUST, label="Вибір МАІ"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.129),
        ncol=3,
        frameon=False,
    )
    save(
        fig,
        directory,
        "fig_4_3_pareto_front.png",
        "Шкалу якості підібрано окремо для кожної платформи.\nЯкість обчислено з вимірювань на ПК. Час циклу — розрахункова оцінка.",
    )


def plot_skip(pc, directory):
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.6))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.27, top=0.88, wspace=0.49)
    for ax, key, title, factor, color in zip(
        axes,
        ("fps", "cycle_ms", "idf1"),
        ("Продуктивність", "Час циклу", "Ідентифікація"),
        (1, 1, 100),
        (TEAL, BLUE, RUST),
    ):
        med, lo, hi = [], [], []
        for i in range(3):
            raw = pc.loc[pc.interval == i, key].dropna().to_numpy() * factor
            med.append(np.median(raw) if len(raw) else np.nan)
            lo.append(min(raw, default=np.nan))
            hi.append(max(raw, default=np.nan))
        x = np.arange(3)
        med = np.array(med)
        if np.isfinite(med).any():
            ax.errorbar(
                x,
                med,
                yerr=np.array([med - lo, hi - med]),
                fmt="o-",
                color=color,
                capsize=4,
                lw=1.5,
            )
            ax.set_ylim(0, 105 if key == "idf1" else max(hi) * 1.20)
        else:
            ax.text(0.5, 0.5, "Немає еталона", transform=ax.transAxes, ha="center")
        ax.set(
            xticks=x,
            xlabel="Інтервал I$_{PGIE}$",
            title=title,
            ylabel={"fps": "кадрів/с", "cycle_ms": "мс", "idf1": "IDF1, %"}[key],
        )
        ax.set_xlim(-0.25, 2.25)
        ax.grid(axis="y", alpha=0.24)
    save(
        fig,
        directory,
        "fig_4_4_skip_interval.png",
        "Вимірювання на ПК, YOLOv8n + ByteTrack. Точка — медіана, вуса — діапазон повторів.",
    )


def plot_sensitivity(ranks, directory):
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 5.7))
    fig.subplots_adjust(left=0.39, right=0.97, bottom=0.18, top=0.92, hspace=0.65)
    for ax, platform in zip(axes, PLATFORMS):
        group = ranks[ranks.platform == platform]
        winners = list(dict.fromkeys(group[group["rank"] == 1].config_id))
        balanced = group[group.scenario == "Збалансований"].drop_duplicates(
            subset=["k1", "cycle_ms", "ram_mib", "power_w"]
        )
        ids = list(dict.fromkeys(winners + list(balanced.config_id[:3])))
        if not ids:
            ax.text(
                0.5,
                0.5,
                "Немає допустимих конфігурацій",
                ha="center",
                transform=ax.transAxes,
            )
            continue
        values = (
            group.pivot(index="config_id", columns="scenario", values="score")
            .loc[ids, list(SCENARIOS)]
            .to_numpy()
        )
        ax.imshow(values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_yticks(range(len(ids)), [k.replace("/", " · ") for k in ids], fontsize=8)
        ax.set_xticks([0, 1, 2], ["Збалансований", "Якість", "Ресурси"])
        ax.set_title(platform, pad=6)
        ax.tick_params(length=0, pad=5)
        for i, row in enumerate(ids):
            for j, scenario in enumerate(SCENARIOS):
                winner = (
                    group[(group.scenario == scenario) & (group["rank"] == 1)]
                    .iloc[0]
                    .config_id
                    == row
                )
                text = f"{values[i, j]:.3f}" + (" ★" if winner else "")
                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    color="white" if values[i, j] > 0.55 else "#192f40",
                    weight="bold" if winner else "normal",
                )
        for spine in ax.spines.values():
            spine.set_visible(False)
    save(
        fig,
        directory,
        "fig_4_5_ahp_sensitivity.png",
        "Зважена сума нормованих критеріїв (0–1). Зірка позначає вибір x* у відповідному сценарії.\nЯкість виміряно на ПК. Час, RAM і потужність цільових платформ оцінено розрахунком.",
    )


def plot_ram(docker, directory):
    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.32, top=0.87)
    names = ["Edge-Low", "Edge-Mid"]
    all_values = []
    for x, (name, color) in enumerate(zip(names, (TEAL, BLUE))):
        vals = (
            docker.loc[docker.profile == name, "ram_mib"].to_numpy()
            if not docker.empty
            else np.array([])
        )
        if len(vals):
            med = np.median(vals)
            ax.bar(x, med, width=0.48, color=color, alpha=0.85)
            ax.scatter(
                x + np.linspace(-0.09, 0.09, len(vals)),
                vals,
                s=24,
                edgecolor=color,
                facecolor="white",
                zorder=3,
            )
            ax.text(
                x,
                max(vals) + max(vals) * 0.045,
                f"{med:.1f}",
                ha="center",
                weight="bold",
            )
            all_values.extend(vals)
        else:
            ax.text(x, 0.2, "Немає вимірювання", ha="center", fontsize=8)
    ax.set(
        xlim=(-0.7, 1.7),
        ylim=(0, max(all_values, default=1) * 1.22),
        ylabel="Піковий RSS процесу, МіБ",
        title="Пам’ять процесу під час однакового відеоаналізу",
    )
    ax.set_xticks([0, 1], ["Edge-Low\n2 CPU · 2 ГіБ", "Edge-Mid\n4 CPU · 4 ГіБ"])
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    if docker.empty:
        note = "Контейнери не запускалися в цьому прогоні."
    elif not docker.limits_verified.all():
        note = "Задані ліміти в підписах. Середовище не підтвердило їх застосування до обох контейнерів."
    else:
        note = (
            "Ліміти контейнерів перевірено за cgroups. Точки показують окремі прогони."
        )
    save(
        fig,
        directory,
        "fig_4_6_ram_profiles.png",
        "Вимірювання на ПК в Docker. Стовпчик — медіана пікового RSS.\n" + note,
    )
