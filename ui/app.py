"""Launch from the project root with streamlit run ui/app.py."""

import base64
import hashlib
import os
import sys
import tempfile
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, RUNTIME
from src.vision.video import ROAD, CONTROL, UA_DETRAC, BRNO, source_id
from ui import analysis, configurator, experiments
from ui.calibration import calibration_for, editor_panel, snapshot

st.set_page_config(
    page_title="Аналіз транспортного потоку",
    menu_items={"Get help": None, "Report a bug": None, "About": None},
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.title("Аналіз транспортного потоку")
tabs = st.tabs(["Відео та калібрування", "Конфігуратор", "Відеоаналіз", "Експерименти"])


@st.cache_data(show_spinner=False)
def demo_hash(path, mtime):
    return source_id(path)


def uploaded(file):
    if st.session_state.get("uploaded_file_id") == file.file_id:
        cached = st.session_state.get("uploaded_file")
        if cached and cached[0].is_file():
            return cached
    data = file.getbuffer()
    identity = hashlib.sha256(data).hexdigest()
    dest = RUNTIME / "uploads" / (identity + ".mp4")
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
            f.write(data)
        os.replace(f.name, dest)
    st.session_state.uploaded_file_id = file.file_id
    st.session_state.uploaded_file = (dest, identity)
    return dest, identity


with tabs[0]:
    recordings = {
        "vehicle.mp4": ROAD,
        "UA-DETRAC": UA_DETRAC,
        "BrnoCompSpeed": BRNO,
        "Синтетична сцена": CONTROL,
    }
    choice = st.radio(
        "Джерело відео",
        [*recordings, "Завантажити MP4", "RTSP-камера"],
        horizontal=True,
    )
    source = identity = None
    refresh = False
    if choice in recordings:
        candidate = recordings[choice]
        if candidate.is_file():
            source = candidate
            identity = demo_hash(source, source.stat().st_mtime_ns)
        else:
            st.warning(
                f"Файл `{candidate.relative_to(ROOT)}` відсутній у проєкті. "
                "Перевірте папку `data/academic/` або оберіть інше джерело."
            )
    elif choice == "Завантажити MP4":
        file = st.file_uploader("Дорожнє відео MP4", type="mp4")
        if file is not None:
            source, identity = uploaded(file)
    else:
        with st.form("rtsp_connection"):
            address = st.text_input(
                "Адреса RTSP", type="password", placeholder="rtsp://…"
            )
            submit = st.form_submit_button("Підключити та отримати кадр")
        if submit:
            if address.strip().lower().startswith(("rtsp://", "rtsps://")):
                st.session_state.rtsp_source = address.strip()
                refresh = True
            else:
                st.error("Адреса має починатися з rtsp:// або rtsps://")
        source = st.session_state.get("rtsp_source")
        identity = source_id(source) if source else None
    if identity != st.session_state.get("source_key") or refresh:
        analysis.close_run()
        for key in (
            "last_analysis",
            "finish_message",
            "finish_error",
            "preview",
            "calibration_notice",
            "comparison",
            "preview_error",
        ):
            st.session_state.pop(key, None)
        st.session_state.source_key = identity
        st.session_state.snap_revision = st.session_state.get("snap_revision", 0) + 1
    if (
        source is not None
        and "preview" not in st.session_state
        and "preview_error" not in st.session_state
    ):
        try:
            st.session_state.preview = snapshot(source)
        except (OSError, ValueError) as exc:
            st.session_state.preview_error = str(exc)
    if st.session_state.get("preview_error"):
        st.error(st.session_state.preview_error)
        source = None
    if source is not None and st.session_state.get("preview"):
        preview = st.session_state.preview
        _, w, h, fps, frame_count = preview
        name = (
            file.name
            if choice == "Завантажити MP4"
            else "RTSP-камера"
            if choice == "RTSP-камера"
            else source.name
        )
        duration = (
            f" · {frame_count} кадрів · {frame_count / fps:.2f} с"
            if frame_count
            else ""
        )
        st.subheader(name)
        st.caption(f"{w} × {h} · {fps:g} кадрів/с{duration}".replace(".", ","))
        if choice == "vehicle.mp4":
            st.write(
                "Дві смуги в напрямку камери. Смуга 1 проходить біля узбіччя, смуга 2 — біля центрального бар’єра."
            )
        if choice == "UA-DETRAC":
            st.write(
                "MVI_40905 · Перші 250 кадрів дощової сцени. Розмітка містить рамки та ID."
            )
        elif choice == "BrnoCompSpeed":
            st.write(
                "session2_center · 30 с. Лінія на кадрі відповідає виходу з вимірювальної ділянки. Еталонні швидкості та результати зіставлення доступні у вкладці «Експерименти»."
            )
        editor_panel(source, identity, preview)

calibration = calibration_for(source, identity)[0] if source else None
with tabs[1]:
    configurator.panel()
with tabs[2]:
    snap = st.session_state.get("preview") if source else None
    analysis.panel(
        source,
        identity,
        calibration,
        snap[4] if snap else None,
        base64.b64decode(snap[0]) if snap else None,
    )
with tabs[3]:
    experiments.panel(source, identity, calibration, snap[4] if snap else None)
