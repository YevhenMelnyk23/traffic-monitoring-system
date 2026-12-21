import base64

import streamlit as st

from src.optimizer.config import (
    ARCHS,
    PRECISIONS,
    SIZES,
    THRESHOLDS,
    TRACKERS,
    PipelineConfig,
)
from src.telemetry.datex import build_measured_data_publication
from src.telemetry.store import EventStore
from src.vision.live import LiveRun
from src.vision.video import ROAD, bundled_calibration


def close_run():
    run = st.session_state.pop("active_run", None)
    if run:
        run.close()


def controls(identity):
    try:
        default = PipelineConfig.load()
    except (FileNotFoundError, KeyError, ValueError):
        default = PipelineConfig()
    modes = ["З config.json", "Вручну"]
    if bundled_calibration(identity) == ROAD.with_name("calibration.json"):
        modes.insert(0, "Як у тесті vehicle.mp4")
    mode = st.radio("Конфігурація аналізу", modes, horizontal=True)
    if mode == "Як у тесті vehicle.mp4":
        trial = PipelineConfig(interval=1)
        st.caption("YOLOv8n · 512 × 512 · FP32 · ByteTrack · I_PGIE = 1 · поріг 0,55")
        return trial
    if mode == "З config.json":
        st.caption(default.key)
        return default
    cols = st.columns(3)
    arch = cols[0].selectbox("Детектор", ARCHS, index=ARCHS.index(default.arch))
    side = cols[1].selectbox(
        "Роздільність", SIZES, index=SIZES.index(default.resolution)
    )
    prec = cols[2].selectbox(
        "Формат обчислень", PRECISIONS, index=PRECISIONS.index(default.precision)
    )
    cols = st.columns(3)
    interval = cols[0].selectbox("Інтервал детекції", [0, 1, 2], index=default.interval)
    tracker = cols[1].selectbox(
        "Трекер", TRACKERS, index=TRACKERS.index(default.tracker)
    )
    threshold = cols[2].selectbox(
        "Поріг трекера", THRESHOLDS, index=THRESHOLDS.index(default.threshold)
    )
    return PipelineConfig(arch, side, prec, interval, tracker, threshold)


def panel(source, identity, calibration, frame_count, preview_bytes):
    st.subheader("Відеоаналіз")
    cfg = controls(identity)
    if not calibration:
        st.info("Для швидкості та підрахунку за смугами збережіть калібрування сцени.")
    active = st.session_state.get("active_run")
    options = st.columns([1.2, 1, 1.1])
    limit = options[0].number_input(
        "Кадрів за сеанс",
        min_value=1,
        max_value=frame_count or 100000,
        value=frame_count or 500,
        key=f"limit_{identity}",
        disabled=bool(active),
    )
    start = options[1].button(
        "Запустити аналіз",
        type="primary",
        disabled=source is None or active is not None,
    )
    if start:
        try:
            st.session_state.active_run = LiveRun(
                source, cfg, calibration, identity, limit
            )
            for key in ("last_analysis", "finish_message", "finish_error"):
                st.session_state.pop(key, None)
            st.rerun()
        except (OSError, ValueError, RuntimeError) as exc:
            st.error(str(exc))
    if active and options[2].button("Зупинити аналіз"):
        active.stop()

    @st.fragment(run_every=0.28 if active else None)
    def playback():
        run = st.session_state.get("active_run")
        if run:
            snap, status = run.poll()
            if snap is not None:
                st.session_state.last_analysis = snap
            if status:
                close_run()
                st.session_state.finish_message = status["message"]
                st.session_state.finish_error = status["state"] == "error"
                st.rerun()
        result = st.session_state.get("last_analysis")
        if not run and st.session_state.get("finish_message"):
            (st.error if st.session_state.get("finish_error") else st.success)(
                st.session_state.finish_message
            )
        canvas, stats = st.columns([2.4, 1], gap="medium")
        if result:
            encoded = base64.b64encode(result["image"]).decode("ascii")
            canvas.html(
                f'<img alt="Анотований кадр {result["frame"] + 1}" '
                f'style="width:100%;height:auto;display:block;border-radius:.5rem" '
                f'src="data:image/jpeg;base64,{encoded}">'
            )
            kind = "детекція" if result["detect"] else "прогноз Калмана"
            canvas.caption(
                f"{result['config']} · {result['ts']:.2f} с · {kind}. Зелені рамки — спостереження, жовті — прогноз. Швидкість оцінено за гомографією."
            )
            stats.metric("Оброблено кадрів", f"{result['frame'] + 1} / {limit}")
            stats.metric("Продуктивність конвеєра", f"{result['fps']:.1f} кадрів/с")
            stats.caption(
                f"Останній цикл {result['cycle']:.1f} мс · Викликів детектора {result['calls']}"
            )
            stats.markdown("**Перетини за смугами**")
            if result["counts"] is not None:
                stats.table(
                    [{"Смуга": k, "Перетини": v} for k, v in result["counts"].items()]
                )
            else:
                stats.caption("Потрібне калібрування.")
            with st.expander("Транспорт у кадрі", expanded=True):
                if result["vehicles"]:
                    st.dataframe(result["vehicles"], hide_index=True, width="stretch")
                else:
                    st.caption("На цьому кадрі активних треків немає.")
            if not run:
                with st.expander("Події телеметрії"):
                    events = [
                        e
                        for e in EventStore().recent()
                        if e.get("run_id") == result["run_id"]
                    ]
                    st.caption(
                        f"SQLite · Пропущено через переповнення черги {result['dropped']}"
                    )
                    if events:
                        st.dataframe(events, hide_index=True, width="stretch")
                        pub = build_measured_data_publication(
                            "LVIV-EDGE-01",
                            events,
                            period_s=max(1.0, float(result["ts"])),
                        )
                        st.caption("Агрегований пакет ДСТУ EN 16157 (DATEX II) та ДСТУ 8824:2019")
                        st.json(pub)
        elif preview_bytes:
            canvas.image(preview_bytes, width="stretch")
            stats.markdown("**Сцена перед запуском**")
            if frame_count:
                stats.metric("Кадри запису", frame_count)
            if calibration:
                stats.caption("Смуги для підрахунку")
                stats.write(" · ".join(lane["name"] for lane in calibration["lanes"]))
            if run:
                stats.info("Завантаження моделі та першого кадру…")

    playback()
