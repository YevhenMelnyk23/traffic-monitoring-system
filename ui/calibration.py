import base64
from pathlib import Path

import cv2
import streamlit as st
import streamlit.components.v1 as components

from src.common import CONFIG, read_json, write_json
from src.vision.geometry import Scene
from src.vision.video import VideoSource, bundled_calibration

_editor = components.declare_component(
    "road_calibration", path=str(Path(__file__).with_name("calibration_widget"))
)


def calibration_for(source, identity):
    paths = [CONFIG / "calibration.json"]
    bundled = bundled_calibration(identity)
    if bundled:
        paths.append(bundled)
    for path in paths:
        if path.is_file():
            data = read_json(path)
            if data["source_id"] == identity:
                return data, path
    return None, None


def snapshot(source):
    with VideoSource(source) as video:
        item = video.read()
        if item is None:
            raise ValueError("Джерело не містить доступного кадру")
        frame = item[2]
        w, h = video.size
        scale = min(1.0, 1280 / w)
        thumb = (
            cv2.resize(
                frame,
                (round(w * scale), round(h * scale)),
                interpolation=cv2.INTER_AREA,
            )
            if scale < 1
            else frame
        )
        ok, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise ValueError("Не вдалося підготувати кадр")
        return base64.b64encode(buf).decode(), w, h, video.fps, video.frame_count


def editor_panel(source, identity, preview):
    img, w, h, _, _ = preview
    saved, _ = calibration_for(source, identity)
    draft = saved or dict(
        schema=1,
        source_id=identity,
        frame_size=[w, h],
        image_points=[],
        world_points_m=[[None, None] for _ in range(4)],
        line=[],
        lanes=[dict(name="Смуга 1", points=[])],
    )
    value = _editor(
        image=img,
        width=w,
        height=h,
        scene=draft,
        source_id=identity,
        identity=identity + str(st.session_state.get("snap_revision", 0)),
        key="scene_" + identity,
        default=None,
    )
    if (
        value
        and value.get("source") == identity
        and value["id"] != st.session_state.get("last_scene_edit")
    ):
        st.session_state.last_scene_edit = value["id"]
        updated = dict(value["scene"], schema=1, source_id=identity, frame_size=[w, h])
        try:
            if saved and any(
                updated.get(k) != saved.get(k)
                for k in ("image_points", "world_points_m")
            ):
                updated.pop("calibration_source", None)
            scene = Scene(updated)
            updated["H"] = scene.homography.H.tolist()
            write_json(CONFIG / "calibration.json", updated)
            keys = ("image_points", "world_points_m", "line", "lanes")
            if not saved or any(updated[k] != saved[k] for k in keys):
                from ui.analysis import close_run

                close_run()
                for key in (
                    "last_analysis",
                    "finish_message",
                    "finish_error",
                    "comparison",
                ):
                    st.session_state.pop(key, None)
            st.session_state["calibration_notice"] = (
                identity,
                True,
                "Калібрування збережено у configs/calibration.json",
            )
        except (ValueError, TypeError, KeyError) as exc:
            st.session_state["calibration_notice"] = (identity, False, str(exc))
    notice = st.session_state.get("calibration_notice")
    if notice and notice[0] == identity:
        (st.success if notice[1] else st.error)(notice[2])
    elif saved:
        st.caption(
            f"Кадр {w} × {h} пікселів · Калібровано · Смуг {len(saved['lanes'])}"
        )
    else:
        st.caption(
            f"Кадр {w} × {h} пікселів · Позначте опорні точки, лінію та смуги перед вимірюванням швидкості."
        )
