from dataclasses import asdict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.common import CONFIG, ESTIMATE
from src.optimizer.ahp import AHPSolver, CRITERIA
from src.optimizer.config import Limits, PLATFORMS
from src.optimizer.pareto import METRICS, ParetoOptimizer, config_from_row

LABELS = {
    "k1": "Інтегральна якість k₁",
    "cycle_ms": "Час циклу, мс",
    "ram_mib": "RAM, МіБ",
    "power_w": "Потужність, Вт",
    "map50": "mAP50",
    "idf1": "IDF1",
    "mape_v": "MAPE швидкості, частка",
}


@st.cache_data(show_spinner=False)
def evaluate(platform, limits, stamp, allow_relaxation=False):
    optimizer = ParetoOptimizer(platform, limits)
    if allow_relaxation:
        return optimizer.evaluate_with_relaxation(max_steps=2)
    return optimizer.evaluate(), 0


def judgment():
    mode = st.radio(
        "Спосіб задання", ["Ваги критеріїв", "Попарні судження"], horizontal=True
    )
    names = ("Якість", "Час", "RAM", "Потужність")
    if mode == "Ваги критеріїв":
        cols = st.columns(4)
        priorities = [
            col.slider(title, 1, 9, val, key=f"weight_{i}")
            for i, (col, title, val) in enumerate(zip(cols, names, (4, 3, 2, 1)))
        ]
        return AHPSolver.matrix(priorities)
    a = np.eye(4)
    cols = st.columns(3)
    for k, (i, j) in enumerate(zip(*np.triu_indices(4, 1))):
        ratio = cols[k % 3].select_slider(
            f"{names[i]} / {names[j]}",
            options=["1/9", "1/7", "1/5", "1/3", "1", "3", "5", "7", "9"],
            value="1",
            key=f"pair_{i}_{j}",
        )
        a[i, j] = 1 / int(ratio[2:]) if "/" in ratio else int(ratio)
        a[j, i] = 1 / a[i, j]
    return a


def panel():
    platform = st.selectbox("Цільова платформа", PLATFORMS)
    with st.expander("Обмеження та пріоритети МАІ"):
        fields = st.columns(5)
        limits = Limits(
            fields[0].number_input("T_cycle ≤, мс", min_value=0.1, value=33.3),
            fields[1].number_input("RAM ≤, МіБ", min_value=1, value=4096),
            fields[2].number_input("P ≤, Вт", min_value=0.1, value=15.0),
            fields[3].number_input(
                "mAP50 ≥", min_value=0.0, max_value=1.0, value=0.85, step=0.01
            ),
            fields[4].number_input("MAPE_v ≤, %", min_value=0.0, value=5.0, step=0.5)
            / 100,
        )
        allow_relaxation = st.checkbox(
            "Ітеративна релаксація обмежень при порожній S (k_rel ≤ 2)",
            value=False,
        )
        matrix = judgment()
    stamp = tuple(
        (CONFIG / p).stat().st_mtime_ns
        for p in ("quality_control.csv", "platform_model.json")
    )
    table, relax_steps = evaluate(platform, limits, stamp, allow_relaxation)
    if relax_steps > 0 and table.pareto.any():
        st.info(
            f"Застосовано ітеративну релаксацію обмежень (k_rel = {relax_steps}): "
            "ліміт часу циклу послаблено на +15%/крок, поріг mAP50 — на −0,02/крок."
        )
    for col, title, val in zip(
        st.columns(4),
        ("Простір X", "Сумісні", "Допустимі", "Фронт Парето"),
        (len(table), table.compatible.sum(), table.feasible.sum(), table.pareto.sum()),
    ):
        col.metric(title, int(val))
    try:
        ranked, weights, cr = ParetoOptimizer.rank(table, matrix)
    except ValueError as exc:
        st.error(str(exc))
        return
    if ranked.empty:
        st.info("За заданих обмежень допустимих конфігурацій немає.")
        return
    best = ranked.iloc[0]
    fig = go.Figure()
    for name, sub, color, size in (
        ("Допустимі", table[table.feasible & ~table.pareto], "#abb9b9", 7),
        ("Фронт за 4 критеріями", ranked, "#13655c", 9),
    ):
        fig.add_trace(
            go.Scatter(
                x=sub.cycle_ms,
                y=sub.k1,
                mode="markers",
                name=name,
                marker=dict(color=color, size=size),
                customdata=sub[["config_id", "ram_mib", "power_w"]],
                hovertemplate="%{customdata[0]}<br>Цикл %{x:.2f} мс · k₁ %{y:.4f}<br>RAM %{customdata[1]:.0f} МіБ · %{customdata[2]:.2f} Вт<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[best.cycle_ms],
            y=[best.k1],
            mode="markers",
            name="Вибір МАІ",
            marker=dict(symbol="star", color="#ad481f", size=16),
            text=[best.config_id],
            hovertemplate="%{text}<extra></extra>",
        )
    )
    fig.update_layout(
        height=325,
        margin=dict(l=12, r=12, b=32, t=12),
        xaxis_title="Розрахунковий час циклу, мс",
        yaxis_title="Інтегральна якість k₁",
        legend=dict(orientation="h", y=1.13),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Рекомендована конфігурація")
    st.code(best.config_id, language=None)
    st.caption(
        f"Бал {best.score:.4f} · CR {cr:.4f} · Ваги якості, часу, RAM і потужності "
        + ", ".join(f"{v:.3f}" for v in weights)
    )
    if st.button("Зберегти config.json", type="primary"):
        config_from_row(best).save(
            platform=platform,
            limits=asdict(limits),
            criteria=list(CRITERIA),
            ahp_matrix=matrix.tolist(),
            weights=weights.tolist(),
            cr=cr,
            score=float(best.score),
            score_origin=ESTIMATE,
            metrics={
                k: dict(value=float(best[k]), origin=best[k + "_origin"])
                for k in METRICS
            },
        )
        st.success(
            "Конфігурацію збережено. Її можна запустити у вкладці «Відеоаналіз»."
        )
    with st.expander("Показники й походження даних"):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Показник": LABELS[k],
                        "Значення": best[k],
                        "Походження": best[k + "_origin"],
                    }
                    for k in METRICS
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Для Парето якість виміряно на синтетичній сцені traffic.mp4 з двома автомобілями. Вимірювання для vehicle.mp4 доступні у вкладці «Експерименти». Джерела FPS стосуються ізольованого детектора. Цикл, RAM і потужність платформи отримано розрахунком."
        )
        st.markdown(
            f"Вихідний орієнтир — {best.anchor_arch}, 640 × 640, {best.anchor_fps:g} FPS. [Джерело бенчмарку]({best.anchor_source})"
        )
    st.dataframe(
        ranked[
            ["config_id", "k1", "cycle_ms", "ram_mib", "power_w", "score"]
        ].rename(columns=LABELS),
        hide_index=True,
        width="stretch",
    )
