import tempfile
from dataclasses import replace
from pathlib import Path

import pandas as pd
import streamlit as st

from experiments.batch import run_one
from src.common import OUTPUT, PC, read_json, write_json
from src.optimizer.config import PipelineConfig
from src.vision.video import BRNO, ROAD, UA_DETRAC, bundled_calibration, bundled_truth

COLUMNS = {
    "config_id": "Конфігурація",
    "frames": "Кадри",
    "cycle_ms": "Цикл, мс",
    "fps": "FPS",
    "p95_ms": "p95, мс",
    "ram_mib": "RSS, МіБ",
    "map50": "mAP50",
    "idf1": "IDF1",
    "mae_kmh": "MAE, км/год",
    "mape_percent": "MAPE, %",
    "crossings": "Перетини",
}


def show_results(df):
    display = df.copy()
    display["mape_percent"] = pd.to_numeric(display["mape_v"], errors="coerce") * 100
    st.dataframe(
        display[list(COLUMNS)].rename(columns=COLUMNS), hide_index=True, width="stretch"
    )
    if display["crossings"].isna().any():
        st.caption("Для підрахунку перетинів потрібне калібрування.")
    st.caption(
        f"Походження — {PC}. Пропуск у клітинці означає відсутність відповідного еталона або зіставлення."
    )


def published_road():
    root = OUTPUT / "road"
    table = root / "tables/vehicle_summary.csv"
    if not table.exists():
        return
    st.subheader("Результати на vehicle.mp4")
    meta = read_json(root / "tables/run_manifest.json")
    st.caption(
        f"Вимірювання на ПК · {meta['video_frames']} кадрів · {meta['repeats']} повтори для кожного інтервалу · YOLOv8n + ByteTrack"
    )
    df = pd.read_csv(table)
    subset = {
        "interval": "I_PGIE",
        "detector_calls": "Виклики YOLO",
        "fps": "Кадрів/с",
        "cycle_ms": "Цикл, мс",
        "p95_ms": "p95, мс",
        "peak_rss_mib": "RSS, МіБ",
        "crossings": "Перетини",
    }
    st.dataframe(
        df[list(subset)].rename(columns=subset).round(2),
        hide_index=True,
        width="stretch",
    )
    counts = pd.read_csv(root / "tables/vehicle_counts.csv")
    if not counts.empty and counts.manual.notna().all():
        with st.expander("Підрахунок за смугами та ручна перевірка"):
            st.dataframe(
                counts.rename(
                    columns={
                        "interval": "I_PGIE",
                        "repeat": "Повтор",
                        "lane": "Смуга",
                        "automatic": "Автоматично",
                        "manual": "Вручну",
                        "difference": "Різниця",
                    }
                ),
                hide_index=True,
                width="stretch",
            )
    left, right = st.columns(2)
    left.download_button(
        "Завантажити звіт vehicle.mp4",
        (root / "tables/vehicle_report.txt").read_bytes(),
        file_name="vehicle_report.txt",
        mime="text/plain",
    )
    right.download_button(
        "Завантажити результати CSV",
        table.read_bytes(),
        file_name=table.name,
        mime="text/csv",
    )
    clip = root / "vehicle_annotated.mp4"
    if clip.exists() and meta.get("annotated_video", False):
        with st.expander("Переглянути запис із рамками та лічильниками"):
            st.video(str(clip))
    st.divider()


def panel(source, identity, calibration, frame_count):
    if source in (UA_DETRAC, BRNO):
        brno = source == BRNO
        name = "BrnoCompSpeed" if brno else "UA-DETRAC"
        report = (
            OUTPUT / "academic" / ("brno_summary.csv" if brno else "ua_summary.csv")
        )
        if report.is_file():
            st.subheader(f"Результати на {name}")
            frame = pd.read_csv(report)
            keys = {"interval": "Інтервал", "fps": "Кадрів/с"}
            if brno:
                keys.update(
                    matched="Зіставлено",
                    eligible="Еталонних проїздів",
                    instant_mae_kmh="Миттєва MAE, км/год",
                    instant_mape_pct="Миттєва MAPE, %",
                    section_mae_kmh="Секційна MAE, км/год",
                    section_mape_pct="Секційна MAPE, %",
                )
            else:
                keys.update(ap50="AP50", idf1="IDF1", gt_ids="Еталонних ID")
            st.dataframe(
                frame[list(keys)].rename(columns=keys).round(3),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "Збережена серія на ПК з комплектними параметрами. Опис методики та журнал прогонів містяться у outputs/academic."
            )
            st.download_button(
                "Завантажити таблицю вимірювань",
                report.read_bytes(),
                file_name=report.name,
                mime="text/csv",
            )
    if bundled_calibration(identity) == ROAD.with_name("calibration.json"):
        published_road()
    st.subheader("Порівняння на одному записі")
    valid = source is not None and not str(source).lower().startswith(
        ("rtsp://", "rtsps://")
    )
    configs = {c.key: c for c in PipelineConfig.space()}
    defaults = [replace(PipelineConfig(), interval=i).key for i in range(3)]
    keys = st.multiselect("Конфігурації", list(configs), default=defaults)
    count = st.number_input(
        "Кадрів від початку запису",
        min_value=1,
        max_value=frame_count or 100000,
        value=frame_count or 500,
        key=f"comparison_frames_{identity}",
    )
    truth = st.file_uploader(
        "Еталонна розмітка CSV", type="csv", key=f"ground_truth_{identity}"
    )
    built_in = bundled_truth(identity) if valid else None
    if built_in and truth is None:
        st.caption(
            "Для контрольного запису додано еталон рамок, ID і швидкостей двох автомобілів."
        )
    elif not valid:
        st.info("Оберіть запис або завантажте MP4 для повторюваного порівняння.")
    elif truth is None:
        st.caption("Без еталона доступні затримка, FPS, RAM і підрахунок перетинів.")
    if st.button(
        "Порівняти конфігурації", type="primary", disabled=not valid or not keys
    ):
        rows = []
        bar = st.progress(0.0)
        try:
            with tempfile.TemporaryDirectory(prefix="traffic-ui-") as temp:
                truth_path = built_in
                if truth is not None:
                    truth_path = Path(temp) / "truth.csv"
                    truth_path.write_bytes(truth.getvalue())
                cal_path = None
                if calibration:
                    cal_path = Path(temp) / "scene.json"
                    write_json(cal_path, calibration)
                for i, key in enumerate(keys):
                    bar.progress(i / len(keys), text=f"{i + 1} із {len(keys)} · {key}")
                    rows.append(
                        run_one(source, configs[key], count, cal_path, truth_path)
                    )
            st.session_state.comparison = (identity, pd.DataFrame(rows))
            bar.progress(1.0, text="Порівняння завершено")
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(str(exc))
    saved = st.session_state.get("comparison")
    if saved is not None and saved[0] == identity:
        show_results(saved[1])
        st.download_button(
            "Завантажити порівняння CSV",
            saved[1].to_csv(index=False).encode("utf-8-sig"),
            file_name="comparison.csv",
            mime="text/csv",
        )
    report = OUTPUT / "tables/control_example_report.txt"
    if report.exists():
        with st.expander("Синтетична контрольна сцена та рисунки Розділу 4"):
            st.download_button(
                "Завантажити звіт", report.read_bytes(), file_name=report.name
            )
            labels = [
                "Фронт Парето",
                "Вплив інтервалу детекції",
                "Чутливість МАІ",
                "RAM у Docker",
            ]
            figures = sorted((OUTPUT / "plots").glob("fig_4_*.png"))
            if figures:
                chosen = st.selectbox(
                    "Рисунок",
                    range(len(figures)),
                    format_func=lambda i: labels[i]
                    if i < len(labels)
                    else figures[i].stem,
                )
                st.image(str(figures[chosen]), width="stretch")
