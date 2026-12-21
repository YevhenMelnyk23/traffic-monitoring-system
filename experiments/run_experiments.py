"""Run independent PC and Docker trials and regenerate the four chapter figures."""

import argparse
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.batch import run_one
from experiments.plots import plot_front, plot_ram, plot_sensitivity, plot_skip
from src.common import CONFIG, ESTIMATE, OUTPUT, ROOT, read_json, write_json
from src.optimizer.ahp import AHPSolver, CRITERIA, SCENARIOS
from src.optimizer.config import Limits, PipelineConfig, PLATFORMS
from src.optimizer.pareto import ParetoOptimizer, config_from_row
from src.vision.video import (
    ROAD,
    CONTROL,
    VideoSource,
    bundled_calibration,
    bundled_truth,
    source_id,
)


def design(save_config=False):
    tables, rankings = [], []
    for platform_name in PLATFORMS:
        opt = ParetoOptimizer(platform_name)
        table = opt.evaluate()
        table["selected"] = False
        table["score"] = float("nan")
        table["score_origin"] = None
        for scenario, priorities in SCENARIOS.items():
            matrix = AHPSolver.matrix(priorities)
            ranked, weights, cr = opt.rank(table, matrix)
            ranked["scenario"], ranked["cr"], ranked["rank"] = (
                scenario,
                cr,
                range(1, len(ranked) + 1),
            )
            ranked["weights"] = json.dumps(weights.tolist())
            ranked["score_origin"], ranked["cr_origin"] = ESTIMATE, ESTIMATE
            rankings.append(ranked)
            if scenario == "Збалансований" and not ranked.empty:
                table.loc[ranked.index, "score"] = ranked.score
                table.loc[ranked.index, "score_origin"] = ESTIMATE
                best = ranked.iloc[0]
                table.at[ranked.index[0], "selected"] = True
                if save_config and platform_name == PLATFORMS[0]:
                    config_from_row(best).save(
                        platform=platform_name,
                        limits=asdict(opt.limits),
                        criteria=list(CRITERIA),
                        ahp_matrix=matrix.tolist(),
                        weights=weights.tolist(),
                        cr=cr,
                        score=float(best.score),
                        score_origin=ESTIMATE,
                        metrics={
                            k: {"value": float(best[k]), "origin": best[k + "_origin"]}
                            for k in (
                                "cycle_ms",
                                "map50",
                                "mape_v",
                                "idf1",
                                "ram_mib",
                                "power_w",
                                "k1",
                            )
                        },
                    )
        tables.append(table)
    return pd.concat(tables, ignore_index=True), pd.concat(rankings, ignore_index=True)


def docker_status(mode):
    if mode == "skip":
        return False, "Docker пропущено параметром запуску"
    message = "Docker CLI або Compose недоступні"
    if shutil.which("docker"):
        try:
            info = subprocess.run(
                ["docker", "info", "--format", "{{.CgroupDriver}}"],
                capture_output=True,
                text=True,
                timeout=12,
            )
            compose = subprocess.run(
                ["docker", "compose", "version"], capture_output=True, timeout=12
            )
            if info.returncode == compose.returncode == 0:
                return True, "Драйвер cgroups Docker — " + info.stdout.strip()
        except (OSError, subprocess.TimeoutExpired) as exc:
            message = str(exc)
    if mode == "required":
        raise RuntimeError(message)
    return False, message


def validate_limits(row, cores):
    try:
        quota, period = map(int, row["cpu_max"].split())
        return quota / period == cores and int(row["memory_max"]) == cores * 2**30
    except (AttributeError, ValueError, TypeError):
        return False


def make_report(table, rank, pc, containers, meta):
    lines = [
        "КОНТРОЛЬНИЙ ПРИКЛАД · АНАЛІЗ ТРАНСПОРТНОГО ПОТОКУ",
        "",
        f"UTC {meta['utc']} | Python {meta['python']} | {meta['os']}",
        f"Процесор — {meta['cpu_model']}. Потоки ONNX Runtime — {int(pc.iloc[0].threads)}.",
        f"Відео SHA-256  {meta['video_sha256']}",
        f"Відео для повторів — {meta['source_label']}. Прогрів — 3 виклики детектора до початку вимірювання.",
        f"Задано {meta['frames']} кадрів, {meta['repeats']} повтори. Порядок інтервалів перемішано з seed 21.",
        "Час охоплює декодування, детекцію, трекінг і геометрію. Відображення, оцінювання за еталоном і доставку MQTT виключено.",
        "RSS — максимум процесу в окремому запуску, включно із завантаженням моделі. FPS = 1000 / середній час циклу у мс.",
        "",
        "ВИМІРЮВАННЯ НА ПК · МЕДІАНИ ПОВТОРІВ",
        pc[
            [
                "interval",
                "frames",
                "detector_calls",
                "fps",
                "cycle_ms",
                "p95_ms",
                "ram_mib",
                "map50",
                "idf1",
                "mape_v",
                "mae_kmh",
                "crossings",
            ]
        ]
        .apply(pd.to_numeric, errors="coerce")
        .groupby("interval")
        .median()
        .round(5)
        .to_string(na_rep="—"),
        "",
        "mAP50 обчислено на кадрах детекції для наявних класів, IDF1 — на всіх кадрах за глобальною відповідністю ID при IoU ≥ 0,50.",
        "MAPE_v — частка середньої абсолютної відносної похибки для додатних еталонних швидкостей. Пропущені або відсутні еталони дають порожнє значення.",
        "",
        "ПРОЄКТНИЙ ВИБІР · ПАРЕТО І МАІ",
        "X = 3 архітектури × 3 роздільності × 2 формати × 3 інтервали × (2 трекери × 3 пороги) = 324.",
        "Критерії: k1 = (mAP50 + IDF1 + 1 − MAPE_v)/3 (макс.), T_cycle, RAM, P (мін.).",
        "Межі: 33,3 мс, 4096 МіБ, 15 Вт, mAP50 ≥ 0,85, MAPE_v ≤ 0,05. Нормування min–max на фронті платформи.",
        "Модель використовує вимірювання якості на контрольному ролику. Перенесення якості на прискорювач є припущенням.",
        "Оцінки затримки, RAM і потужності цільових платформ потребують перевірки на фізичному обладнанні.",
        "Ізольовані FPS мереж узято з Rey et al., табл. 4 (Orin Nano), і Hailo Model Zoo v2.14 (Hailo-8L, batch=1).",
        "Джерела й початкові припущення наведено у configs/platform_model.json. Для YOLOv10n час екстрапольовано з YOLOv8n.",
    ]
    for name in PLATFORMS:
        sub = table[table.platform == name]
        lines += [
            "",
            f"{name} · сумісних {sub.compatible.sum()} · допустимих {sub.feasible.sum()} · на фронті {sub.pareto.sum()}",
        ]
        for _, r in rank[(rank.platform == name) & (rank["rank"] == 1)].iterrows():
            lines.append(
                f"{r.scenario} | {r.config_id} | S={r.score:.4f} | CR={r.cr:.6f} | ваги {r.weights}"
            )
    lines += ["", "ПРОФІЛІ DOCKER", meta["docker_status"]]
    if not containers.empty:
        lines += [
            containers.groupby("profile")[["ram_mib", "cycle_ms", "fps"]]
            .median()
            .round(3)
            .to_string(),
            "Задано Edge-Low 2 CPU / 2 ГіБ, Edge-Mid 4 CPU / 4 ГіБ.",
        ]
        for name, r in containers.groupby("profile"):
            first = r.iloc[0]
            lines.append(
                f"{name} · cpu.max={first.cpu_max} · memory.max={first.memory_max} · ліміти підтверджено: {bool(r.limits_verified.all())}"
            )
        if not containers.limits_verified.all():
            lines += [
                "Хост не підтвердив задані cgroup-ліміти. RSS виміряно в контейнерах. Вплив ізоляції на RAM з цих даних встановити неможливо."
            ]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", type=Path, default=ROAD)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--truth", type=Path)
    p.add_argument(
        "--frames", type=int, help="maximum frame count, defaults to the full file"
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--docker", choices=("auto", "required", "skip"), default="auto")
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--video-preview",
        action="store_true",
        help="export the annotated I=1 run (requires ffmpeg)",
    )
    p.add_argument(
        "--save-config",
        action="store_true",
        help="save the balanced Jetson choice to configs/config.json",
    )
    args = p.parse_args()
    identity = source_id(args.video)
    supplied_scene = bundled_calibration(identity)
    road = supplied_scene == ROAD.with_name("calibration.json")
    control = supplied_scene == CONTROL.with_name("calibration.json")
    with VideoSource(args.video) as vid:
        file_frames, fps, size = vid.frame_count, vid.fps, vid.size
    if args.frames is None:
        if not file_frames:
            p.error("Вкажіть --frames для джерела з невідомою довжиною")
        args.frames = file_frames
    if min(args.frames, args.repeats) < 1:
        p.error("--frames і --repeats мають бути додатними")
    calibration = args.calibration or supplied_scene
    truth = args.truth or bundled_truth(identity)
    args.out = args.out or (
        OUTPUT / "road" if road else OUTPUT if control else OUTPUT / "custom"
    )
    available, status = docker_status(args.docker)
    if available:
        image = subprocess.run(
            ["docker", "image", "inspect", "traffic-lab:local"], capture_output=True
        )
        if image.returncode:
            built = subprocess.run(["docker", "compose", "build", "edge-low"], cwd=ROOT)
            if built.returncode:
                if args.docker == "required":
                    built.check_returncode()
                available = False
                status += f". Збірка образу завершилася з кодом {built.returncode}."
    pc, containers = [], []
    base = PipelineConfig()
    rng = random.Random(21)
    for repeat in range(1, args.repeats + 1):
        intervals = list(range(3))
        rng.shuffle(intervals)
        for i in intervals:
            print(f"ПК · повтор {repeat} · I={i}", flush=True)
            row = run_one(
                args.video, replace(base, interval=i), args.frames, calibration, truth
            )
            pc.append(dict(row, repeat=repeat))
        if available:
            for service, cpu in (("edge-low", 2), ("edge-mid", 4)):
                print(f"Docker · {service} · повтор {repeat}", flush=True)
                try:
                    row = run_one(
                        args.video, base, args.frames, calibration, truth, service
                    )
                except (OSError, RuntimeError) as exc:
                    if args.docker == "required":
                        raise
                    available = False
                    status += f". {service}, повтор {repeat}: {exc}"
                    break
                containers.append(
                    dict(
                        row,
                        repeat=repeat,
                        requested_cpu=cpu,
                        requested_memory_gib=cpu,
                        limits_verified=validate_limits(row, cpu),
                    )
                )
    pc = pd.DataFrame(pc)
    docker = pd.DataFrame(containers)
    cpu = platform.processor() or platform.machine()
    cpu_info = Path("/proc/cpuinfo")
    if cpu_info.is_file():
        cpu = next(
            (
                line.partition(":")[2].strip()
                for line in cpu_info.read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    meta = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        python=platform.python_version(),
        os=platform.platform(),
        machine=platform.machine(),
        cpu_model=cpu,
        logical_cpus=os.cpu_count(),
        cpu_affinity=sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        frames=args.frames,
        repeats=args.repeats,
        seed=21,
        source_label="синтетична калібрована сцена з двома автомобілями"
        if control
        else args.video.name,
        video_sha256=identity,
        video_frames=file_frames,
        video_fps=fps,
        frame_size=size,
        annotated_video=args.video_preview,
        model_sha256=source_id(ROOT / "models" / "yolov8n-fp32.onnx"),
        truth_sha256=source_id(truth) if truth else None,
        calibration_sha256=source_id(calibration) if calibration else None,
        docker_status=status,
        limits=asdict(Limits()),
        quality_evidence=read_json(CONFIG / "quality_control_meta.json"),
        versions={
            name: version(name)
            for name in (
                "onnxruntime",
                "opencv-python-headless",
                "numpy",
                "pandas",
                "scipy",
            )
        },
    )
    design_table, rank = design(args.save_config)
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out, prefix=".series-") as temp:
        stage = Path(temp)
        tables, plots = stage / "tables", stage / "plots"
        tables.mkdir()
        plots.mkdir()
        design_table.to_csv(
            tables / "pareto_results.csv", index=False, encoding="utf-8-sig"
        )
        rank.to_csv(tables / "ahp_sensitivity.csv", index=False, encoding="utf-8-sig")
        pc.to_csv(tables / "pc_runs.csv", index=False, encoding="utf-8-sig")
        docker.reindex(
            columns=docker.columns
            if not docker.empty
            else ["profile", "ram_mib", "limits_verified"]
        ).to_csv(tables / "docker_runs.csv", index=False, encoding="utf-8-sig")
        write_json(tables / "run_manifest.json", meta)
        (tables / "control_example_report.txt").write_text(
            make_report(design_table, rank, pc, docker, meta), encoding="utf-8"
        )
        plot_front(design_table, plots)
        plot_skip(pc, plots)
        plot_sensitivity(rank, plots)
        plot_ram(docker, plots)
        if road:
            from experiments.road_report import write_road_results

            write_road_results(pc, meta, calibration, stage)
        if args.video_preview:
            from experiments.render_video import render

            render(
                args.video,
                calibration,
                replace(base, interval=1),
                args.frames,
                stage / "vehicle_annotated.mp4",
            )
            if road:
                from experiments.road_report import check_recorded_crossings

                check_recorded_crossings(stage, meta, calibration)
        # Publish only after the entire series and all figures have been produced.
        for dest in ("tables", "plots"):
            (args.out / dest).mkdir(exist_ok=True)
            for item in (stage / dest).iterdir():
                os.replace(item, args.out / dest / item.name)
        for item in stage.iterdir():
            if item.is_file():
                os.replace(item, args.out / item.name)
    print(f"Результати збережено у {args.out}", flush=True)


if __name__ == "__main__":
    main()
