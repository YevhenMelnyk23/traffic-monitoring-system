"""Summarize measured trials and compare lane totals with independent visual counts."""

import pandas as pd
import matplotlib.pyplot as plt

from experiments.plots import BLUE, TEAL, RUST, save
from src.common import DATA, PC, read_json


def write_road_results(pc, meta, calibration, out):
    root = DATA / "road"
    bundled = read_json(root / "calibration.json")
    actual = read_json(calibration) if calibration else {}
    scene_matches = all(
        actual.get(k) == bundled[k] for k in ("line", "lanes", "source_id")
    )
    manual = pd.read_csv(root / "manual_crossings.csv").groupby("lane").size()
    compare = scene_matches and pc.frames.eq(meta["video_frames"]).all()
    summary = pc.groupby("interval", as_index=False).agg(
        repeats=("repeat", "size"),
        frames=("frames", "median"),
        detector_calls=("detector_calls", "median"),
        fps=("fps", "median"),
        cycle_ms=("cycle_ms", "median"),
        p95_ms=("p95_ms", "median"),
        peak_rss_mib=("ram_mib", "median"),
        crossings=("crossings", "median"),
        min_fps=("fps", "min"),
        max_fps=("fps", "max"),
    )
    summary["origin"] = PC
    for key in ("frames", "detector_calls", "crossings"):
        summary[key] = summary[key].astype("Int64")
    rows = []
    for trial in pc.itertuples():
        for lane, count in (trial.lane_counts or {}).items():
            reference = int(manual.get(lane, 0)) if compare else None
            rows.append(
                dict(
                    interval=trial.interval,
                    repeat=trial.repeat,
                    lane=lane,
                    automatic=count,
                    manual=reference,
                    difference=count - reference if compare else None,
                )
            )
    counts = pd.DataFrame(
        rows,
        columns=["interval", "repeat", "lane", "automatic", "manual", "difference"],
    )
    tables = out / "tables"
    summary.to_csv(
        tables / "vehicle_summary.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.5f",
    )
    counts.sort_values(["interval", "repeat", "lane"]).to_csv(
        tables / "vehicle_counts.csv", index=False, encoding="utf-8-sig"
    )

    def fmt(x):
        return f"{x:.2f}".replace(".", ",")

    lines = [
        "Результати тесту на vehicle.mp4",
        "",
        f"{meta['frame_size'][0]} × {meta['frame_size'][1]} пікселів · {meta['video_fps']:g} кадрів/с · {meta['video_frames']} кадрів у файлі.",
        f"SHA-256 відео — {meta['video_sha256']}",
        f"Процесор — {meta['cpu_model']}. YOLOv8n FP32, вхід 512 × 512, ByteTrack, поріг 0,55, ONNX Runtime CPU.",
        f"Походження — {PC}. Для кожного інтервалу виконано {meta['repeats']} повтори в окремих процесах, три прогрівальні виклики детектора до кожного повтору.",
        f"Потоків ONNX Runtime — {int(pc.iloc[0].threads)}. Параметри cgroup середовища — cpu.max {pc.iloc[0].cpu_max}, memory.max {pc.iloc[0].memory_max} байтів.",
        "Час циклу охоплює декодування з 4K, детекцію або прогноз, трекінг та геометрію. Анотування, оцінювання і виведення в браузер виключено з цього вимірювання.",
        "Таблиця подає медіани повторів. FPS = 1000 / середній час циклу. p95 обчислено за кадрами кожного повтору. RSS — пікова пам’ять процесу, МіБ.",
        "",
        "I_PGIE | кадри | виклики детектора | кадрів/с | цикл, мс | p95, мс | RSS, МіБ | перетини",
    ]
    for r in summary.itertuples():
        lines.append(
            f"{r.interval} | {r.frames} | {r.detector_calls} | {fmt(r.fps)} | {fmt(r.cycle_ms)} | {fmt(r.p95_ms)} | {fmt(r.peak_rss_mib)} | {r.crossings}"
        )
    if compare:
        lines += [
            "",
            "Перетини в напрямку камери",
            "Смуга 1 прилягає до узбіччя. Смуга 2 прилягає до центрального бар’єра.",
            "Ручний контроль охоплює всі 538 кадрів. Вікна семи подій збережено у data/road/manual_crossings.csv.",
        ]
        for (i, lane), trials in counts.groupby(["interval", "lane"]):
            values = ", ".join(str(v) for v in sorted(trials.automatic.unique()))
            lines.append(
                f"I={i} · {lane} · автоматичний підрахунок {values} · ручний {int(trials.manual.iloc[0])}"
            )
    lines += [
        "",
        "Масштаб сцени запозичено з прикладу Roboflow. Швидкості на відео є оцінками за гомографією.",
        (
            "Для цього запису відсутні покадрові еталонні рамки, ID й незалежні швидкості. mAP50, IDF1 та MAPE швидкості залишено невизначеними."
            if not meta["truth_sha256"]
            else "Метрики за наданою покадровою розміткою наведено у pc_runs.csv."
        ),
        "Показники Парето для Jetson та RPi використовують збережений профіль якості із синтетичної сцени. Випробування на vehicle.mp4 виконано на ПК.",
        f"Час експорту звіту UTC — {meta['utc']}",
    ]
    (tables / "vehicle_report.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.7))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.89, bottom=0.27, wspace=0.34)
    x = summary.interval.to_numpy()
    axes[0].bar(x, summary.fps, width=0.48, color=TEAL)
    axes[0].axhline(
        meta["video_fps"], color=RUST, ls="--", lw=1.1, label="Частота запису"
    )
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set(title="Продуктивність конвеєра", ylabel="Кадрів/с")
    axes[1].bar(x, summary.crossings.astype(float), width=0.48, color=BLUE)
    if compare:
        axes[1].axhline(manual.sum(), color=RUST, ls="--", label="Ручний підрахунок")
        axes[1].legend(frameon=False, fontsize=8)
    axes[1].set(title="Перетини на двох смугах", ylabel="Транспортні засоби")
    for ax in axes:
        ax.set(xticks=x, xlabel="Інтервал детекції  I$_{PGIE}$")
        ax.grid(axis="y", alpha=0.19)
        ax.set_axisbelow(True)
        ax.set_ylim(0, max(ax.get_ylim()[1] * 1.15, 1))
    save(
        fig,
        out / "plots",
        "vehicle_results.png",
        f"vehicle.mp4 · Вимірювання на ПК · YOLOv8n + ByteTrack · медіани {meta['repeats']} повторів",
    )


def check_recorded_crossings(out, meta, calibration):
    """Match time windows by lane for the separately rendered I=1 replay."""
    root = DATA / "road"
    original = read_json(root / "calibration.json")
    actual = read_json(calibration) if calibration else {}
    if (
        any(actual.get(k) != original[k] for k in ("line", "lanes", "source_id"))
        or meta["frames"] < meta["video_frames"]
    ):
        return
    manual = pd.read_csv(root / "manual_crossings.csv")
    events = pd.read_csv(out / "vehicle_events.csv")
    used = set()
    for ref in manual.itertuples():
        found = events[
            (events.lane == ref.lane)
            & events.frame.between(ref.frame_from, ref.frame_to)
        ]
        found = [idx for idx in found.index if idx not in used]
        if found:
            used.add(found[0])
    text = [
        "",
        "Перевірка анотованого відео для I_PGIE = 1",
        f"Збіг за смугою та часовим вікном — {len(used)} з {len(manual)} ручних подій. Автоматичних подій у журналі — {len(events)}.",
    ]
    speed = events.dropna(subset=["speed_kmh"])
    if not speed.empty:
        peak = speed.loc[speed.speed_kmh.idxmax()]
        value = f"{peak.speed_kmh:.1f}".replace(".", ",")
        text.append(
            f"Найбільша миттєва оцінка на лінії — {value} км/год на кадрі {int(peak.frame)} (відлік з 0). Зміщення нижнього краю рамки між двома кадрами прямо впливає на оцінку. Еталонної швидкості для перевірки цього значення немає."
        )
    with (out / "tables/vehicle_report.txt").open("a", encoding="utf-8") as report:
        report.write("\n".join(text) + "\n")
