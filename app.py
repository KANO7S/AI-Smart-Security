from datetime import datetime
import atexit
from html import escape
import time

import cv2
import streamlit as st

from security_core import (
    COSINE_THRESHOLD,
    ArduinoController,
    CameraController,
    FaceRecognizer,
    HandDetector,
    RegisteredUser,
    UserRegistry,
    HAND_MODEL,
    FACE_DETECTION_MODEL,
    FACE_RECOGNITION_MODEL,
    authorized_led_count,
)


st.set_page_config(
    page_title="AI Smart Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root { --green:#078b57; --deep:#056b46; --mint:#e8f7ef; --ink:#142923; --muted:#6d7b76; }
    html, body, [class*="css"] { font-family:'Segoe UI',sans-serif; color:var(--ink); }
    .stApp { color-scheme:light; background:radial-gradient(ellipse at 93% 16%,#e0f5eb 0,transparent 25%),#f8fbf9; }
    .stApp h1, .stApp h2, .stApp h3 { color:#142923 !important; }
    .stApp [data-testid="stMarkdownContainer"] p { color:#344b40 !important; }
    .stApp [data-testid="stWidgetLabel"] p, .stApp label { color:#263f34 !important; }
    .stApp [data-testid="stCaptionContainer"] p { color:#53675d !important; }
    [data-testid="stHeader"] { display:none; }
    [data-testid="stMainBlockContainer"] { max-width:1480px; padding-top:.7rem; padding-bottom:.7rem !important; }
    [data-testid="stMainBlockContainer"]:has(.metric-card) { padding-top:.25rem; }
    [data-testid="stMainBlockContainer"]:has(.topbar-brand) { padding-top:.25rem !important; }
    [data-testid="stMainBlockContainer"]:has(.metric-card) div[data-testid="stVerticalBlockBorderWrapper"] { border-radius:16px; padding:.9rem !important; }
    div[data-testid="stVerticalBlockBorderWrapper"] { border-color:#e8efeb; border-radius:18px; box-shadow:0 6px 20px rgba(20,65,43,.07); background:rgba(255,255,255,.96); padding:.7rem !important; }
    .stApp [data-testid="stVerticalBlock"] { gap:.65rem !important; }
    [data-testid="stMainBlockContainer"]:has(.metric-card) > [data-testid="stVerticalBlock"] { gap:clamp(1rem,1.4vw,1.25rem) !important; }
    [data-testid="stMainBlockContainer"]:has(.metric-card) [data-testid="stHorizontalBlock"]:not(:has(.topbar-brand)) { gap:clamp(1rem,1.5vw,1.5rem) !important; }
    .topbar-brand { display:flex; align-items:center; gap:10px; white-space:nowrap; font-weight:800; font-size:19px; color:#102820; }
    .brand-mark { width:36px; height:36px; display:grid; place-items:center; color:#fff; background:linear-gradient(145deg,#11a46a,#056b46); border-radius:12px; font-size:20px; }
    [data-testid="stMarkdown"]:has(.topbar-brand) { min-height:36px; }
    [data-testid="stMarkdownContainer"]:has(.topbar-brand) { display:flex; align-items:center; min-height:36px; }
    [data-testid="stHorizontalBlock"]:has(.topbar-brand) { align-items:center; gap:1rem; padding-bottom:.4rem; border-bottom:1px solid #e8efeb; }
    [data-testid="stHorizontalBlock"]:has(.topbar-brand) > [data-testid="stColumn"]:first-child { flex:0 0 auto !important; width:auto !important; }
    [data-testid="stHorizontalBlock"]:has(.topbar-brand) > [data-testid="stColumn"]:last-child { flex:1 1 auto !important; min-width:0; }
    [data-testid="stHorizontalBlock"]:has(.topbar-brand) > [data-testid="stColumn"]:last-child > [data-testid="stVerticalBlock"] { align-items:flex-end; }
    [data-testid="stHorizontalBlock"]:has(.topbar-brand) [data-testid="stButtonGroup"] { width:100%; max-width:100%; }
    [data-testid="stButtonGroup"] [role="radiogroup"] { display:flex; flex-wrap:wrap; justify-content:flex-end; gap:3px; background:transparent; }
    [data-testid="stButtonGroup"] button[data-variant="segmented_control"] { white-space:nowrap; border:1px solid transparent; border-radius:10px; padding:7px 9px; font-size:12px; font-weight:650; color:#53685d; background:transparent; }
    [data-testid="stButtonGroup"] button[data-variant="segmented_control"] p { color:inherit !important; }
    [data-testid="stButtonGroup"] button[data-variant="segmented_control"][data-selected="true"] { background:#e8f7ef; color:#056b46; border-color:#d6eee0; }
    label:has(input[role="switch"]) { color:var(--ink) !important; }
    label:has(input[role="switch"]) [data-testid="stWidgetLabel"] p { color:var(--ink) !important; }
    label:has(input[role="switch"]) > div:nth-child(2) { background:#dce7e0 !important; }
    label:has(input[role="switch"]:checked) > div:nth-child(2) { background:#078b57 !important; }
    [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input { background:#fff; color:#18372b; border-color:#d5e5db; }
    [data-testid="stTextInput"] input:focus, [data-testid="stNumberInput"] input:focus { border-color:#078b57; box-shadow:0 0 0 1px #078b57; }
    .page-intro { display:flex; align-items:center; gap:16px; background:linear-gradient(110deg,#fff,#f0faf4); border:1px solid #e5f1e9; border-radius:18px; padding:17px 22px; margin:5px 0 16px; }
    .page-intro-icon { display:grid; place-items:center; flex:0 0 46px; width:46px; height:46px; border-radius:14px; background:#e8f7ef; color:#078b57; font-size:23px; }
    .page-intro h1 { font-size:clamp(23px,2.5vw,31px); letter-spacing:-.5px; line-height:1.2; margin:0 0 4px; }
    .stApp .page-intro p { color:#556d61 !important; margin:0; font-size:14px; }
    .metric-card { display:flex; align-items:center; gap:12px; min-height:90px; box-sizing:border-box; background:#fff; border:1px solid #e8efeb; border-radius:16px; padding:14px; box-shadow:0 6px 18px rgba(20,65,43,.06); }
    [data-testid="stMainBlockContainer"]:has(.metric-card) [data-testid="stMarkdownContainer"]:has(.metric-card) { margin-bottom:0 !important; }
    .metric-label { color:#52675d; font-size:12px; margin:1px 0 5px; }
    .metric-value { color:#102820; font-size:clamp(14px,1.35vw,19px); font-weight:800; line-height:1.15; overflow-wrap:anywhere; }
    .metric-card > div:last-child { min-width:0; }
    .metric-icon { flex:0 0 38px; width:38px; height:38px; display:grid; place-items:center; background:#eaf8f0; border-radius:50%; color:#078b57; font-size:19px; }
    .section-title { font-size:16px; font-weight:750; line-height:1.2; margin:0 0 8px; color:#17382d; }
    .camera-frame img { border-radius:16px; }
    .camera-live-label { display:flex; justify-content:flex-end; margin:-5px 0 5px; }
    .camera-placeholder { min-height:200px; aspect-ratio:16 / 9; max-height:min(46vh,520px); display:flex; flex-direction:column; align-items:center; justify-content:center; gap:10px; color:#d5eee0; background:linear-gradient(145deg,#17392c,#0d241a); border-radius:16px; }
    .camera-placeholder span { color:#52c58c; font-size:36px; }
    .camera-placeholder strong { color:#fff; font-size:16px; }
    .camera-placeholder small { color:#d0dfd6; }
    .status-row { display:flex; justify-content:space-between; align-items:center; padding:8px 0; border-bottom:1px solid #edf2ef; gap:12px; }
    .status-row:last-child { border-bottom:0; padding-bottom:0; }
    .pill { border-radius:999px; padding:5px 11px; font-weight:700; font-size:12px; white-space:nowrap; }
    .pill-ok { color:#067446; background:#e3f7e9; }
    .pill-warn { color:#95620b; background:#fff4d8; }
    .pill-danger { color:#9b2c2c; background:#fdeaea; }
    .pill-off { color:#63716b; background:#edf2ef; }
    .led-card { background:#f3f9f5; border:1px solid #e6f0e9; padding:12px 8px; border-radius:14px; text-align:center; }
    .led-light { font-size:26px; line-height:1.2; color:#b6c3ba; }
    .led-on { color:#24c83c; text-shadow:0 0 14px #7ef38b; }
    .led-name { margin-top:5px; font-size:13px; font-weight:650; }
    .hint { color:var(--muted); font-size:13px; }
    .recent-event { display:flex; align-items:center; gap:10px; padding:5px 0; border-bottom:1px solid #edf2ef; min-width:0; }
    .recent-event:last-child { border-bottom:0; }
    .recent-event span { flex:0 0 auto; color:#078b57; font-size:11px; font-weight:700; }
    .recent-event strong { color:#344b40; font-size:11px; font-weight:550; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
    .led-disconnected { display:flex; align-items:center; gap:12px; padding:13px 15px; background:#f3f7f4; border:1px solid #e4ece7; border-radius:14px; }
    div.stButton > button { border-radius:11px; font-weight:650; min-height:42px; width:100%; color:#24513d; background:#fff; border:1px solid #dfece4; }
    .stApp div.stButton > button p { color:inherit !important; }
    div.stButton > button[kind="primary"] { background:#078b57; color:#fff; border-color:#078b57; }
    .stApp div.stButton > button[kind="primary"] p { color:#fff !important; }
    div.stButton > button:not([kind="primary"]):hover { background:#f0faf4; border-color:#b9ddc7; color:#056b46; }
    div.stButton > button:disabled { background:#f3f7f4 !important; color:#899a90 !important; border-color:#e4ece7 !important; }
    .stApp div.stButton > button:disabled p { color:#899a90 !important; }
    .st-key-dashboard_add_user_button div.stButton > button { width:auto; min-height:36px; padding:0 16px; }
    div[data-testid="stImage"] { display:flex; align-items:center; justify-content:center; width:100%; aspect-ratio:16 / 9; max-height:520px; max-height:min(46vh,520px); overflow:hidden; background:#10251c; border-radius:16px; }
    div[data-testid="stImage"] img { width:100%; height:100%; max-height:520px; max-height:min(46vh,520px); object-fit:contain; border-radius:16px; }
    div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) { background:#e8f7ef !important; border:1px solid #d6eee0; border-radius:14px; }
    div[data-testid="stAlertContentInfo"] { background:transparent !important; }
    .stApp [data-testid="stAlertContentInfo"] p { color:#24513d !important; }
    .stApp [data-testid="stAlertContentError"] p { color:#8d2d2d !important; }
    .stApp [data-testid="stAlertContentWarning"] p { color:#805b09 !important; }
    .stApp [data-testid="stAlertContentSuccess"] p { color:#126b43 !important; }
    @media (max-width: 850px) {
      .topbar-brand { font-size:16px; }
      [data-testid="stMainBlockContainer"] { padding-left:1rem; padding-right:1rem; }
      .page-intro { padding:15px 17px; }
    }
    @media (max-width: 700px) {
      [data-testid="stHorizontalBlock"]:has(.topbar-brand) { flex-direction:column; align-items:stretch; gap:.25rem; }
      [data-testid="stHorizontalBlock"]:has(.topbar-brand) > [data-testid="stColumn"] { flex:0 0 auto !important; width:100% !important; min-width:0; }
      [data-testid="stHorizontalBlock"]:has(.topbar-brand) > [data-testid="stColumn"]:last-child > [data-testid="stVerticalBlock"] { align-items:flex-end; }
    }
    @media (max-width: 620px) {
      .page-intro { align-items:flex-start; gap:12px; padding:14px; }
      .page-intro-icon { flex-basis:40px; width:40px; height:40px; }
      div[data-testid="stImage"] { max-height:45vh; }
      div[data-testid="stImage"] img { max-height:45vh; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def log_event(message: str) -> None:
    events = st.session_state.setdefault("events", [])
    events.insert(0, {"Heure": datetime.now().strftime("%d/%m/%Y %H:%M:%S"), "Événement": message})
    del events[200:]


def ensure_resources() -> None:
    if "camera" not in st.session_state:
        st.session_state.camera = CameraController()
        atexit.register(st.session_state.camera.close)
    if "arduino" not in st.session_state:
        st.session_state.arduino = ArduinoController()
        atexit.register(st.session_state.arduino.disconnect)
    st.session_state.setdefault("camera_index", 0)
    st.session_state.setdefault("serial_port", "COM3")
    st.session_state.setdefault("baud_rate", 9600)
    st.session_state.setdefault("face_status", None)
    st.session_state.setdefault("face_enabled", False)
    st.session_state.setdefault("hand_count", 0)
    st.session_state.setdefault("hand_detected", False)
    st.session_state.setdefault("hand_enabled", False)
    st.session_state.setdefault("face_toggle", False)
    st.session_state.setdefault("hand_toggle", False)
    st.session_state.setdefault("arduino_toggle", False)
    st.session_state.setdefault("face_error", "")
    st.session_state.setdefault("hand_error", "")
    st.session_state.setdefault("arduino_error", "")
    st.session_state.face_toggle = st.session_state.face_enabled
    st.session_state.hand_toggle = st.session_state.hand_enabled
    st.session_state.arduino_toggle = st.session_state.arduino.is_connected
    st.session_state.setdefault("last_face_event", None)
    st.session_state.setdefault("last_hand_event", None)
    st.session_state.setdefault("last_arduino_count", -1)
    st.session_state.setdefault("last_frame_time", None)
    st.session_state.setdefault("face_match_name", None)
    st.session_state.setdefault("recognition_threshold", COSINE_THRESHOLD)
    st.session_state.setdefault("registration_name", "")
    st.session_state.setdefault("registration_form_open", False)
    st.session_state.setdefault("registration_camera_started", False)
    st.session_state.setdefault("registration_captured_frame", None)
    st.session_state.setdefault("capture_message", "")
    st.session_state.setdefault("capture_error", "")
    st.session_state.setdefault("pending_delete_user_id", None)
    st.session_state.setdefault("user_management_message", "")
    st.session_state.setdefault("user_management_error", "")


ensure_resources()
camera: CameraController = st.session_state.camera
arduino: ArduinoController = st.session_state.arduino


def camera_is_active() -> bool:
    last_frame_time = st.session_state.get("last_frame_time")
    return (
        camera.is_open
        and isinstance(last_frame_time, (int, float))
        and time.monotonic() - last_frame_time < 2
    )


def send_led_count(count: int) -> None:
    arduino.send_led_count(count)
    st.session_state.last_arduino_count = count
    log_event(f"Commande DEL envoyée : {count}")


def controls_out_of_sync() -> bool:
    return (
        st.session_state.face_toggle != st.session_state.face_enabled
        or st.session_state.hand_toggle != st.session_state.hand_enabled
        or st.session_state.arduino_toggle != arduino.is_connected
    )


def camera_error(error: Exception) -> None:
    camera.close()
    st.session_state.camera_error = str(error)
    st.session_state.latest_frame = None
    st.session_state.last_frame_time = None
    st.session_state.face_status = None
    st.session_state.face_match_name = None
    st.session_state.hand_count = 0
    st.session_state.hand_detected = False
    if arduino.is_connected and st.session_state.last_arduino_count != 0:
        try:
            send_led_count(0)
        except (OSError, RuntimeError) as serial_error:
            st.session_state.last_arduino_count = -1
            st.session_state.arduino_error = str(serial_error)
            log_event("Communication Arduino interrompue")


def start_camera() -> None:
    try:
        st.session_state.latest_frame = None
        st.session_state.last_frame_time = None
        st.session_state.face_status = None
        st.session_state.face_match_name = None
        st.session_state.last_face_event = None
        st.session_state.last_hand_event = None
        camera.open(int(st.session_state.camera_index))
        st.session_state.pop("camera_error", None)
        log_event("Caméra démarrée")
    except (RuntimeError, ValueError, cv2.error) as error:
        st.session_state.camera_error = str(error)


def release_registration_camera(clear_captured_frame: bool = True) -> str | None:
    close_error = None
    if st.session_state.registration_camera_started and camera.is_open:
        try:
            camera.close()
        except (OSError, RuntimeError, cv2.error) as error:
            close_error = f"Impossible de libérer la caméra : {error}"
    st.session_state.registration_camera_started = False
    st.session_state.latest_frame = None
    st.session_state.last_frame_time = None
    if clear_captured_frame:
        st.session_state.registration_captured_frame = None
    return close_error


def close_hand_detector() -> None:
    detector = st.session_state.pop("hand_detector", None)
    if detector is not None:
        detector.close()


def stop_camera() -> None:
    camera.close()
    st.session_state.hand_enabled = False
    st.session_state.hand_toggle = False
    st.session_state.latest_frame = None
    st.session_state.last_frame_time = None
    st.session_state.face_status = None
    st.session_state.face_match_name = None
    st.session_state.last_face_event = None
    st.session_state.last_hand_event = None
    st.session_state.hand_count = 0
    st.session_state.hand_detected = False
    errors = []
    try:
        close_hand_detector()
    except (RuntimeError, OSError) as error:
        errors.append(f"Détecteur de main : {error}")
    if arduino.is_connected:
        try:
            if st.session_state.last_arduino_count != 0:
                send_led_count(0)
        except (OSError, RuntimeError) as error:
            errors.append(f"Arduino : {error}")
    log_event("Caméra arrêtée")
    if errors:
        raise RuntimeError(" · ".join(errors))


def disable_leds() -> None:
    if arduino.is_connected and st.session_state.last_arduino_count != 0:
        send_led_count(0)


def toggle_face_recognition() -> None:
    if st.session_state.face_enabled:
        st.session_state.face_enabled = False
        st.session_state.face_toggle = False
        st.session_state.face_status = None
        st.session_state.face_match_name = None
        st.session_state.pop("face_engine", None)
        try:
            disable_leds()
        finally:
            log_event("Reconnaissance faciale désactivée")
        return
    users = UserRegistry().list_users()
    engine = FaceRecognizer(
        users=users,
        threshold=float(st.session_state.recognition_threshold),
    )
    st.session_state.face_engine = engine
    st.session_state.face_enabled = True
    st.session_state.face_toggle = True
    st.session_state.face_status = None
    st.session_state.face_match_name = None
    st.session_state.last_face_event = None
    log_event("Reconnaissance faciale activée")


def toggle_hand_detection() -> None:
    if st.session_state.hand_enabled:
        st.session_state.hand_enabled = False
        st.session_state.hand_toggle = False
        st.session_state.hand_detected = False
        st.session_state.hand_count = 0
        try:
            disable_leds()
        finally:
            try:
                close_hand_detector()
            finally:
                log_event("Détection de main désactivée")
        return
    detector = HandDetector()
    st.session_state.hand_detector = detector
    st.session_state.hand_enabled = True
    st.session_state.hand_toggle = True
    st.session_state.last_hand_event = None
    log_event("Détection de main activée")


def connect_arduino() -> None:
    arduino.connect(
        str(st.session_state.serial_port),
        int(st.session_state.baud_rate),
    )
    st.session_state.last_arduino_count = -1
    st.session_state.arduino_toggle = True
    st.session_state.pop("arduino_error", None)
    log_event(
        f"Arduino connecté sur {st.session_state.serial_port} "
        f"à {int(st.session_state.baud_rate)} bauds"
    )


def disconnect_arduino() -> None:
    was_connected = arduino.is_connected
    try:
        arduino.disconnect()
    except (OSError, RuntimeError):
        st.session_state.last_arduino_count = -1
        st.session_state.arduino_toggle = False
        if was_connected:
            log_event("Arduino déconnecté après une erreur de liaison")
        raise
    else:
        if was_connected:
            log_event("Commande DEL envoyée : 0 (déconnexion)")
        st.session_state.last_arduino_count = -1
        st.session_state.arduino_toggle = False
        log_event("Arduino déconnecté")


def reset_system() -> list[str]:
    errors = []
    try:
        camera.close()
    except (RuntimeError, cv2.error) as error:
        errors.append(f"Caméra : {error}")
    try:
        close_hand_detector()
    except (RuntimeError, OSError) as error:
        errors.append(f"Détection de main : {error}")
    if arduino.is_connected:
        try:
            disconnect_arduino()
        except (OSError, RuntimeError) as error:
            errors.append(f"Arduino : {error}")

    st.session_state.face_enabled = False
    st.session_state.hand_enabled = False
    st.session_state.face_toggle = False
    st.session_state.hand_toggle = False
    st.session_state.arduino_toggle = False
    st.session_state.face_status = None
    st.session_state.face_match_name = None
    st.session_state.hand_count = 0
    st.session_state.hand_detected = False
    st.session_state.last_arduino_count = -1
    st.session_state.latest_frame = None
    st.session_state.last_frame_time = None
    st.session_state.pop("face_engine", None)
    st.session_state.pop("arduino_error", None)
    st.session_state.pop("camera_error", None)
    st.session_state.last_face_event = None
    st.session_state.last_hand_event = None
    log_event("Système réinitialisé")
    return errors


def register_latest_face(name: str) -> RegisteredUser:
    frame = st.session_state.get("registration_captured_frame")
    if frame is None:
        raise RuntimeError("Capturez une photo avant l’enregistrement.")
    user = UserRegistry().register(name, frame.copy())
    st.session_state.face_status = None
    st.session_state.face_match_name = None
    if st.session_state.face_enabled:
        st.session_state.pop("face_engine", None)
        try:
            st.session_state.face_engine = FaceRecognizer(
                users=UserRegistry().list_users(),
                threshold=float(st.session_state.recognition_threshold),
            )
        except (FileNotFoundError, RuntimeError, cv2.error) as error:
            st.session_state.face_enabled = False
            st.session_state.face_toggle = False
            st.session_state.face_error = (
                f"Utilisateur enregistré, mais le moteur n’a pas pu être rechargé : {error}"
            )
    log_event(f"Utilisateur enregistré : {user.name}")
    return user


def refresh_face_recognition_after_user_change() -> None:
    if not st.session_state.face_enabled:
        return
    try:
        users = UserRegistry().list_users()
        if not users:
            st.session_state.face_enabled = False
            st.session_state.face_toggle = False
            st.session_state.pop("face_engine", None)
            st.session_state.face_status = None
            st.session_state.face_match_name = None
            disable_leds()
            return
        st.session_state.face_engine = FaceRecognizer(
            users=users,
            threshold=float(st.session_state.recognition_threshold),
        )
        st.session_state.face_status = None
        st.session_state.face_match_name = None
    except (FileNotFoundError, RuntimeError, ValueError, cv2.error, OSError) as error:
        st.session_state.face_enabled = False
        st.session_state.face_toggle = False
        st.session_state.pop("face_engine", None)
        st.session_state.face_status = None
        st.session_state.face_match_name = None
        st.session_state.face_error = (
            f"Reconnaissance désactivée après la modification des utilisateurs : {error}"
        )
        try:
            disable_leds()
        except (OSError, RuntimeError) as serial_error:
            st.session_state.arduino_error = str(serial_error)


def on_open_registration() -> None:
    st.session_state.page_navigation = "Gestion des utilisateurs"
    st.session_state.registration_form_open = True
    st.session_state.registration_camera_started = False
    st.session_state.registration_captured_frame = None
    st.session_state.latest_frame = None
    st.session_state.last_frame_time = None
    st.session_state.registration_name = ""
    st.session_state.capture_message = ""
    st.session_state.capture_error = ""


def on_start_registration_camera() -> None:
    st.session_state.capture_error = ""
    st.session_state.capture_message = ""
    st.session_state.registration_captured_frame = None
    st.session_state.latest_frame = None
    st.session_state.last_frame_time = None
    if not camera.is_open:
        start_camera()
    st.session_state.registration_camera_started = camera.is_open
    if not camera.is_open:
        st.session_state.capture_error = st.session_state.get(
            "camera_error",
            "Impossible de démarrer la caméra.",
        )


def on_capture_registration_photo() -> None:
    st.session_state.capture_error = ""
    st.session_state.capture_message = ""
    frame = st.session_state.get("latest_frame")
    if (
        not st.session_state.registration_camera_started
        or frame is None
        or not camera_is_active()
    ):
        st.session_state.capture_error = (
            "Démarrez la caméra et attendez une image avant de capturer."
        )
        return
    st.session_state.registration_captured_frame = frame.copy()


def on_retake_registration_photo() -> None:
    st.session_state.registration_captured_frame = None
    st.session_state.capture_error = ""
    st.session_state.capture_message = ""


def on_cancel_registration() -> None:
    st.session_state.registration_form_open = False
    st.session_state.registration_name = ""
    st.session_state.capture_message = ""
    st.session_state.capture_error = release_registration_camera()


def on_rename_user(user_id: str, widget_key: str) -> None:
    st.session_state.user_management_message = ""
    st.session_state.user_management_error = ""
    try:
        user = UserRegistry().rename(
            user_id,
            str(st.session_state.get(widget_key, "")),
        )
        st.session_state[widget_key] = user.name
        refresh_face_recognition_after_user_change()
        st.session_state.user_management_message = f"Nom mis à jour : {user.name}."
        log_event(f"Nom d’utilisateur modifié : {user.name}")
    except (OSError, RuntimeError, ValueError) as error:
        st.session_state.user_management_error = str(error)


def on_request_delete_user(user_id: str) -> None:
    st.session_state.pending_delete_user_id = user_id
    st.session_state.user_management_message = ""
    st.session_state.user_management_error = ""


def on_cancel_delete_user() -> None:
    st.session_state.pending_delete_user_id = None
    st.session_state.user_management_error = ""


def on_confirm_delete_user(user_id: str) -> None:
    st.session_state.user_management_message = ""
    st.session_state.user_management_error = ""
    try:
        try:
            UserRegistry().delete(user_id)
        finally:
            refresh_face_recognition_after_user_change()
        st.session_state.pending_delete_user_id = None
        st.session_state.user_management_message = "Utilisateur supprimé."
        log_event("Utilisateur supprimé")
    except (OSError, RuntimeError, ValueError) as error:
        st.session_state.user_management_error = str(error)


def on_face_toggle() -> None:
    try:
        if st.session_state.face_toggle != st.session_state.face_enabled:
            toggle_face_recognition()
        st.session_state.face_error = ""
    except (FileNotFoundError, RuntimeError, ValueError, cv2.error, OSError) as error:
        st.session_state.face_toggle = st.session_state.face_enabled
        st.session_state.face_error = str(error)


def on_hand_toggle() -> None:
    try:
        if st.session_state.hand_toggle != st.session_state.hand_enabled:
            toggle_hand_detection()
        st.session_state.hand_error = ""
    except (FileNotFoundError, RuntimeError, ValueError, OSError, ImportError) as error:
        st.session_state.hand_toggle = st.session_state.hand_enabled
        st.session_state.hand_error = str(error)


def on_arduino_toggle() -> None:
    try:
        if st.session_state.arduino_toggle:
            connect_arduino()
        else:
            disconnect_arduino()
        st.session_state.arduino_error = ""
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        st.session_state.arduino_toggle = arduino.is_connected
        st.session_state.arduino_error = str(error)


def on_stop_camera() -> None:
    try:
        stop_camera()
        st.session_state.camera_error = ""
    except (OSError, RuntimeError) as error:
        st.session_state.camera_error = f"Caméra arrêtée, erreur de fermeture : {error}"


def on_reset_system() -> None:
    st.session_state.reset_errors = reset_system()


def on_threshold_change() -> None:
    engine = st.session_state.get("face_engine")
    if engine is not None:
        try:
            engine.set_threshold(float(st.session_state.recognition_threshold))
            st.session_state.face_error = ""
        except ValueError as error:
            st.session_state.face_error = str(error)


def on_register_face() -> None:
    st.session_state.capture_error = ""
    st.session_state.capture_message = ""
    try:
        user = register_latest_face(st.session_state.registration_name)
        st.session_state.capture_message = f"Visage enregistré : {user.name}."
        st.session_state.registration_form_open = False
        st.session_state.registration_name = ""
        st.session_state.capture_error = release_registration_camera()
    except (FileNotFoundError, RuntimeError, ValueError, OSError, cv2.error) as error:
        st.session_state.capture_error = str(error)


def on_leave_user_management() -> None:
    if st.session_state.registration_form_open:
        on_cancel_registration()


def face_status_label() -> str:
    if not st.session_state.face_enabled:
        return "Désactivée"
    if not camera.is_open:
        return "Caméra arrêtée"
    if not camera_is_active():
        return "En attente"
    if st.session_state.face_status is True:
        name = st.session_state.get("face_match_name")
        return f"Visage autorisé : {name}" if name else "Visage autorisé"
    if st.session_state.face_status is False:
        return "Visage non reconnu · accès refusé"
    return "Aucun visage détecté"


def face_status_class() -> str:
    if not st.session_state.face_enabled:
        return "pill-off"
    if not camera_is_active():
        return "pill-warn"
    if st.session_state.face_status is True:
        return "pill-ok"
    if st.session_state.face_status is False:
        return "pill-danger"
    return "pill-warn"


def hand_status_label() -> str:
    if not st.session_state.hand_enabled:
        return "Désactivée"
    if not st.session_state.face_enabled or st.session_state.face_status is not True:
        return "En attente d’un visage autorisé"
    if not camera.is_open:
        return "Caméra arrêtée"
    if not camera_is_active():
        return "En attente"
    if not st.session_state.hand_detected:
        return "Aucune main détectée"
    return f"Main détectée · {st.session_state.hand_count} doigt(s)"


def hand_status_class() -> str:
    if not st.session_state.hand_enabled:
        return "pill-off"
    if not camera_is_active():
        return "pill-warn"
    return "pill-ok" if st.session_state.hand_detected else "pill-warn"


@st.fragment(run_every="300ms")
def dashboard_status() -> None:
    status_column, led_column, event_column = st.columns(3, gap="medium")
    with status_column, st.container(border=True, height="stretch"):
        st.markdown('<div class="section-title">Résultats</div>', unsafe_allow_html=True)
        for label, value, css_class in (
            ("Visage", face_status_label(), face_status_class()),
            ("Main", hand_status_label(), hand_status_class()),
        ):
            st.markdown(
                f'<div class="status-row"><span>{label}</span><span class="pill {css_class}">{escape(value)}</span></div>',
                unsafe_allow_html=True,
            )
    with led_column, st.container(border=True, height="stretch"):
        st.markdown('<div class="section-title">Arduino · DEL</div>', unsafe_allow_html=True)
        render_leds(
            arduino.led_states if arduino.is_connected else None,
            arduino.is_connected and st.session_state.last_arduino_count >= 0,
        )
    with event_column, st.container(border=True, height="stretch"):
        st.markdown('<div class="section-title">Événements récents</div>', unsafe_allow_html=True)
        recent_events = st.session_state.get("events", [])[:3]
        if not recent_events:
            st.caption("Aucun événement pour le moment.")
        else:
            event_markup = "".join(
                '<div class="recent-event"><span>'
                + escape(entry["Heure"].split(" ", 1)[-1])
                + "</span><strong>"
                + escape(entry["Événement"])
                + "</strong></div>"
                for entry in recent_events
            )
            st.markdown(event_markup, unsafe_allow_html=True)


@st.fragment(run_every="150ms")
def live_camera(show_preview: bool = True) -> None:
    try:
        frame = camera.read()
    except RuntimeError as error:
        camera_error(error)
        st.error(str(error))
        st.rerun()
        return

    st.session_state.latest_frame = frame.copy()
    st.session_state.last_frame_time = time.monotonic()
    face_authorized = None
    face_score = None
    if st.session_state.face_enabled:
        try:
            frame, face_authorized, face_score = st.session_state.face_engine.process(frame)
            st.session_state.face_match_name = (
                st.session_state.face_engine.last_match_name
            )
        except (RuntimeError, cv2.error) as error:
            st.session_state.face_enabled = False
            st.session_state.face_status = None
            st.session_state.face_match_name = None
            st.session_state.pop("face_engine", None)
            st.session_state.face_error = str(error)
            st.error(f"Reconnaissance interrompue : {error}")
            log_event("Erreur de reconnaissance faciale")
    else:
        st.session_state.face_status = None
        st.session_state.face_match_name = None

    detected = False
    count = 0
    if st.session_state.hand_enabled and face_authorized is True:
        try:
            frame, count, detected = st.session_state.hand_detector.process(frame)
        except (RuntimeError, cv2.error, OSError, ValueError) as error:
            st.session_state.hand_enabled = False
            st.session_state.hand_error = str(error)
            try:
                close_hand_detector()
            except (RuntimeError, OSError) as close_error:
                st.error(f"Fermeture du détecteur impossible : {close_error}")
            st.error(f"Détection de main interrompue : {error}")
            log_event("Erreur de détection de main")

    st.session_state.face_status = face_authorized
    st.session_state.hand_count = count
    st.session_state.hand_detected = detected
    current_face_event = (
        "Aucun visage détecté" if face_authorized is None
        else f"Visage autorisé : {st.session_state.face_match_name}"
        if face_authorized
        else "Visage non reconnu détecté"
    )
    current_hand_event = (
        f"Main détectée : {count} doigt(s) levé(s)" if detected
        else "Aucune main détectée"
    )
    if st.session_state.face_enabled and current_face_event != st.session_state.last_face_event:
        log_event(current_face_event)
        st.session_state.last_face_event = current_face_event
    if st.session_state.hand_enabled and current_hand_event != st.session_state.last_hand_event:
        log_event(current_hand_event)
        st.session_state.last_hand_event = current_hand_event

    authorized_hand_count = authorized_led_count(
        st.session_state.face_enabled,
        face_authorized is True,
        st.session_state.hand_enabled,
        detected,
        count,
    )
    if arduino.is_connected and authorized_hand_count != st.session_state.last_arduino_count:
        try:
            send_led_count(authorized_hand_count)
            st.session_state.pop("arduino_error", None)
        except (OSError, RuntimeError) as error:
            st.session_state.last_arduino_count = -1
            st.session_state.arduino_error = str(error)
            log_event("Communication Arduino interrompue")

    if not show_preview:
        if st.session_state.get("arduino_error"):
            st.error(f"Erreur Arduino : {st.session_state.arduino_error}")
        if controls_out_of_sync():
            st.rerun()
        return

    camera_label = "Flux actif" if camera_is_active() else "Réception des images…"
    camera_class = "pill-ok" if camera_is_active() else "pill-warn"
    st.markdown(
        f'<div class="camera-live-label"><span class="pill {camera_class}">● {camera_label}</span></div>',
        unsafe_allow_html=True,
    )
    st.image(frame, channels="BGR", width="stretch")
    status_columns = st.columns(3)
    face_label = (
        "Désactivée" if not st.session_state.face_enabled
        else f"Visage autorisé : {st.session_state.face_match_name} · {face_score:.2f}"
        if face_authorized is True and face_score is not None
        else f"Visage autorisé : {st.session_state.face_match_name}"
        if face_authorized is True
        else "Visage non reconnu · accès refusé" if face_authorized is False
        else "Aucun visage détecté"
    )
    face_css = (
        "pill-off" if not st.session_state.face_enabled
        else "pill-ok" if face_authorized is True
        else "pill-danger" if face_authorized is False
        else "pill-warn"
    )
    hand_label = (
        f"Main détectée · {count} doigt(s) levé(s)" if detected
        else "En attente d’un visage autorisé"
        if st.session_state.hand_enabled and face_authorized is not True
        else "Aucune main détectée" if st.session_state.hand_enabled
        else "Désactivée"
    )
    hand_css = (
        "pill-ok" if detected
        else "pill-warn" if st.session_state.hand_enabled
        else "pill-off"
    )
    if not arduino.is_connected:
        gate_label = "Arduino non connecté"
    elif not st.session_state.face_enabled:
        gate_label = "Reconnaissance faciale désactivée"
    elif face_authorized is False:
        gate_label = "Visage non autorisé · commande bloquée"
    elif face_authorized is None:
        gate_label = "Aucun visage autorisé détecté"
    elif not st.session_state.hand_enabled:
        gate_label = "Détection de main désactivée"
    elif not detected:
        gate_label = "En attente d’une main détectée"
    else:
        gate_label = "Commande autorisée"
    with status_columns[0]:
        st.markdown(
            f'<div class="status-row"><span>Visage</span><span class="pill {face_css}">{escape(face_label)}</span></div>',
            unsafe_allow_html=True,
        )
    with status_columns[1]:
        st.markdown(
            f'<div class="status-row"><span>Main</span><span class="pill {hand_css}">{hand_label}</span></div>',
            unsafe_allow_html=True,
        )
    with status_columns[2]:
        st.caption(gate_label)
    if st.session_state.get("arduino_error"):
        st.error(f"Erreur Arduino : {st.session_state.arduino_error}")
    if controls_out_of_sync():
        st.rerun()


@st.fragment(run_every="250ms")
def registration_camera_preview() -> None:
    if not st.session_state.registration_camera_started:
        return
    try:
        frame = camera.read()
    except (RuntimeError, cv2.error) as error:
        close_error = release_registration_camera(clear_captured_frame=False)
        error_message = str(error)
        if close_error:
            error_message = f"{error_message} · {close_error}"
        st.session_state.capture_error = error_message
        st.rerun()
        return
    st.session_state.latest_frame = frame.copy()
    st.session_state.last_frame_time = time.monotonic()
    st.image(
        frame,
        channels="BGR",
        width=320,
        alt="Aperçu de la caméra d’enregistrement",
    )


def render_camera_toggle(key: str) -> None:
    start_column, stop_column = st.columns(2)
    with start_column:
        st.button(
            "▶ Démarrer la caméra",
            key=f"{key}_start",
            type="primary",
            disabled=camera.is_open,
            on_click=start_camera,
        )
    with stop_column:
        st.button(
            "■ Arrêter la caméra",
            key=f"{key}_stop",
            disabled=not camera.is_open,
            on_click=on_stop_camera,
        )
    if st.session_state.get("camera_error"):
        st.error(st.session_state.camera_error)


def render_dashboard_controls(
    registered_users: list[RegisteredUser] | None,
    registry_error: str | None,
) -> None:
    with st.container(border=True):
        st.markdown('<div class="section-title">Contrôle du système</div>', unsafe_allow_html=True)
        render_camera_toggle("dashboard_camera")
        face_column, hand_column = st.columns(2)
        with face_column:
            st.toggle(
                "Reconnaissance faciale",
                key="face_toggle",
                on_change=on_face_toggle,
                disabled=registered_users is None,
            )
        with hand_column:
            st.toggle("Détection de main", key="hand_toggle", on_change=on_hand_toggle)
        st.toggle(
            f"Arduino · {st.session_state.serial_port}",
            key="arduino_toggle",
            on_change=on_arduino_toggle,
        )
        if registry_error:
            st.error(f"Registre indisponible : {registry_error}")
        if st.session_state.get("face_error"):
            st.error(f"Reconnaissance faciale : {st.session_state.face_error}")
        if st.session_state.get("hand_error"):
            st.error(f"Détection de main : {st.session_state.hand_error}")
        if st.session_state.get("arduino_error"):
            st.error(f"Erreur Arduino : {st.session_state.arduino_error}")
        st.button(
            "Réinitialiser le système",
            key="dashboard_reset",
            on_click=on_reset_system,
        )
        errors = st.session_state.get("reset_errors")
        if errors:
            st.error("Réinitialisation incomplète : " + " · ".join(errors))
        elif errors == []:
            st.success("Système réinitialisé. Le visage enregistré et les paramètres sont conservés.")


def render_user_management(
    registered_users: list[RegisteredUser] | None,
    registry_error: str | None,
) -> None:
    with st.container(border=True):
        st.markdown(
            '<div class="section-title">Gestion des utilisateurs</div>',
            unsafe_allow_html=True,
        )
        if not st.session_state.registration_form_open:
            st.button(
                "+ Ajouter un utilisateur",
                key="add_user_button",
                type="primary",
                disabled=registered_users is None,
                on_click=on_open_registration,
            )
        else:
            with st.container(border=True):
                st.text_input(
                    "Nom de l’utilisateur",
                    key="registration_name",
                    placeholder="Ex. Camille Martin",
                    max_chars=80,
                    disabled=registered_users is None,
                )
                preview_column, verification_column = st.columns(2, gap="medium")
                with preview_column:
                    st.markdown(
                        '<div class="section-title">Aperçu de la caméra</div>',
                        unsafe_allow_html=True,
                    )
                    if st.session_state.registration_camera_started:
                        registration_camera_preview()
                        if st.session_state.registration_captured_frame is None:
                            st.button(
                                "Capturer",
                                key="registration_capture_button",
                                type="primary",
                                on_click=on_capture_registration_photo,
                            )
                    else:
                        st.info("La caméra est arrêtée.")
                        st.button(
                            "Démarrer la caméra",
                            key="registration_start_camera_button",
                            type="primary",
                            on_click=on_start_registration_camera,
                        )
                with verification_column:
                    st.markdown(
                        '<div class="section-title">Vérification de la photo</div>',
                        unsafe_allow_html=True,
                    )
                    captured_frame = st.session_state.registration_captured_frame
                    if captured_frame is None:
                        st.caption("La photo capturée apparaîtra ici.")
                    else:
                        st.image(
                            captured_frame,
                            channels="BGR",
                            width=320,
                            alt="Photo capturée pour l’enregistrement",
                        )
                        st.button(
                            "Reprendre la photo",
                            key="registration_retake_button",
                            on_click=on_retake_registration_photo,
                        )
                if st.session_state.capture_error:
                    st.error(st.session_state.capture_error)
                save_column, cancel_column = st.columns(2, gap="medium")
                with save_column:
                    st.button(
                        "Enregistrer l’utilisateur",
                        key="registration_save_button",
                        type="primary",
                        disabled=(
                            st.session_state.registration_captured_frame is None
                            or not st.session_state.registration_name.strip()
                            or registered_users is None
                        ),
                        on_click=on_register_face,
                    )
                with cancel_column:
                    st.button(
                        "Annuler",
                        key="registration_cancel_button",
                        on_click=on_cancel_registration,
                    )
        if st.session_state.capture_message:
            st.success(st.session_state.capture_message)
        if st.session_state.capture_error:
            st.error(st.session_state.capture_error)
        if st.session_state.user_management_message:
            st.success(st.session_state.user_management_message)
        if st.session_state.user_management_error:
            st.error(st.session_state.user_management_error)
        if registry_error:
            st.error(f"Registre indisponible : {registry_error}")
            return
        if not registered_users:
            st.caption("Aucun utilisateur enregistré.")
            return

        for user in registered_users:
            with st.container(border=True):
                image_column, edit_column, action_column = st.columns([1, 3.2, 1.5])
                with image_column:
                    st.image(
                        str(user.image_path),
                        width=120,
                        alt=f"Photo enregistrée de {user.name}",
                    )
                with edit_column:
                    widget_key = f"rename_user_{user.user_id}"
                    with st.form(f"rename_user_form_{user.user_id}"):
                        st.text_input(
                            "Nom",
                            value=user.name,
                            key=widget_key,
                            max_chars=80,
                        )
                        st.form_submit_button(
                            "Enregistrer le nom",
                            on_click=on_rename_user,
                            args=(user.user_id, widget_key),
                        )
                with action_column:
                    if st.session_state.pending_delete_user_id == user.user_id:
                        st.warning(f"Supprimer {user.name} ?")
                        st.button(
                            "Confirmer la suppression",
                            key=f"confirm_delete_{user.user_id}",
                            type="primary",
                            on_click=on_confirm_delete_user,
                            args=(user.user_id,),
                        )
                        st.button(
                            "Annuler",
                            key=f"cancel_delete_{user.user_id}",
                            on_click=on_cancel_delete_user,
                        )
                    else:
                        st.button(
                            "Supprimer",
                            key=f"request_delete_{user.user_id}",
                            on_click=on_request_delete_user,
                            args=(user.user_id,),
                        )


def render_live_panel() -> None:
    if camera.is_open:
        live_camera(show_preview=True)
    else:
        st.markdown(
            '<div class="camera-placeholder"><span>◉</span><strong>Caméra arrêtée</strong>'
            '<small>Démarrez la caméra pour afficher le flux en direct.</small></div>',
            unsafe_allow_html=True,
        )
        if st.session_state.get("camera_error"):
            st.error(f"Erreur caméra : {st.session_state.camera_error}")


def render_leds(
    states: tuple[bool, bool, bool, bool] | None,
    command_sent: bool,
) -> None:
    if states is None:
        st.markdown(
            '<div class="led-disconnected"><span class="pill pill-off">Non connecté</span>'
            '<span class="hint">Les états des DEL sont indisponibles.</span></div>',
            unsafe_allow_html=True,
        )
        return
    if not command_sent:
        st.caption("Aucune commande DEL envoyée sur cette connexion.")
        return

    columns = st.columns(4)
    for index, column in enumerate(columns, start=1):
        is_on = states[index - 1]
        with column:
            light_class = "led-light led-on" if is_on else "led-light"
            st.markdown(
                f'<div class="led-card"><div class="{light_class}">●</div>'
                f'<div class="led-name">DEL {index}</div>'
                f'<div class="hint">Commande : {"ON" if is_on else "OFF"}</div></div>',
                unsafe_allow_html=True,
            )
    st.caption("État demandé par la dernière commande ; aucun retour matériel n’est fourni.")


def render_page_intro(icon: str, title: str, description: str) -> None:
    st.markdown(
        f'<div class="page-intro"><div class="page-intro-icon">{icon}</div><div>'
        f'<h1>{title}</h1><p>{description}</p></div></div>',
        unsafe_allow_html=True,
    )


registry = UserRegistry()
try:
    registered_users: list[RegisteredUser] | None = registry.list_users()
    registry_error: str | None = None
except (OSError, RuntimeError) as error:
    registered_users = None
    registry_error = str(error)

navigation_labels = {
    "Tableau de bord": "⌂  Tableau de bord",
    "Gestion des utilisateurs": "♙  Gestion des utilisateurs",
    "Arduino": "▦  Arduino",
    "Historique": "◷  Historique",
    "Paramètres": "⚙  Paramètres",
}
if st.session_state.get("page_navigation") not in navigation_labels:
    st.session_state.pop("page_navigation", None)
st.session_state.setdefault("page_navigation", "Tableau de bord")

brand_column, navigation_column = st.columns(
    [1, 4],
    gap="small",
    vertical_alignment="center",
)
with brand_column:
    st.markdown(
        '<div class="topbar-brand"><span class="brand-mark">⬟</span>AI Smart Security</div>',
        unsafe_allow_html=True,
    )
with navigation_column, st.container(horizontal_alignment="right"):
    page = st.segmented_control(
        "Navigation",
        tuple(navigation_labels),
        format_func=lambda label: navigation_labels[label],
        selection_mode="single",
        label_visibility="collapsed",
        key="page_navigation",
        width="stretch",
    )

if page != "Gestion des utilisateurs":
    on_leave_user_management()

if page not in ("Tableau de bord", "Gestion des utilisateurs") and camera.is_open:
    live_camera(show_preview=False)

if page == "Tableau de bord":
    user_count = "—" if registered_users is None else str(len(registered_users))
    metric_data = (
        ("♙", "Utilisateurs", user_count),
        ("◎", "Reconnaissance faciale", "Activée" if st.session_state.face_enabled else "Désactivée"),
        ("☝", "Détection de main", "Activée" if st.session_state.hand_enabled else "Désactivée"),
        ("▦", "Connexion Arduino", f"Connecté · {st.session_state.serial_port}" if arduino.is_connected else "Déconnecté"),
    )
    metrics = st.columns(4, gap="medium")
    for column, (icon, label, value) in zip(metrics, metric_data):
        with column:
            st.markdown(
                f'<div class="metric-card"><div class="metric-icon">{icon}</div><div>'
                f'<div class="metric-label">{label}</div><div class="metric-value">{escape(value)}</div></div></div>',
                unsafe_allow_html=True,
            )
    left, right = st.columns([1.45, 1], gap="medium")
    with left, st.container(border=True, height="stretch"):
        st.markdown(
            '<div class="section-title">Surveillance en temps réel</div>',
            unsafe_allow_html=True,
        )
        render_live_panel()
        if st.session_state.get("arduino_error"):
            st.error(f"Erreur Arduino : {st.session_state.arduino_error}")
    with right:
        render_dashboard_controls(registered_users, registry_error)
        with st.container(horizontal_alignment="left"):
            st.button(
                "+ Ajouter un utilisateur",
                key="dashboard_add_user_button",
                type="primary",
                disabled=registered_users is None,
                on_click=on_open_registration,
                width="content",
            )
    dashboard_status()

elif page == "Gestion des utilisateurs":
    render_page_intro(
        "♙",
        "Gestion des utilisateurs",
        "Inscrivez des visages et gérez les utilisateurs autorisés.",
    )
    render_user_management(registered_users, registry_error)

elif page == "Arduino":
    render_page_intro(
        "▦",
        "Arduino & DEL",
        "Liaison série et commandes DEL déclenchées uniquement par un geste autorisé.",
    )
    settings, connection = st.columns([1, 1.4])
    with settings, st.container(border=True):
        st.markdown('<div class="section-title">Configuration série</div>', unsafe_allow_html=True)
        st.text_input("Port série", key="serial_port", disabled=arduino.is_connected)
        st.number_input(
            "Débit (bauds)",
            min_value=300,
            max_value=115200,
            step=300,
            key="baud_rate",
            disabled=arduino.is_connected,
        )
    with connection, st.container(border=True):
        st.markdown('<div class="section-title">Connexion Arduino</div>', unsafe_allow_html=True)
        st.toggle(
            f"Connexion · {st.session_state.serial_port}",
            key="arduino_toggle",
            on_change=on_arduino_toggle,
        )
        if arduino.is_connected:
            st.success(f"Connecté sur {st.session_state.serial_port} à {st.session_state.baud_rate} bauds.")
        else:
            st.info("Arduino non connecté. Aucune commande matérielle n’est envoyée.")
        if st.session_state.get("arduino_error"):
            st.error(st.session_state.arduino_error)
        st.caption("Les DEL reflètent la dernière commande envoyée, sans retour d’état matériel.")
    st.subheader("Commandes DEL")
    render_leds(
        arduino.led_states if arduino.is_connected else None,
        arduino.is_connected and st.session_state.last_arduino_count >= 0,
    )
    if not (
        st.session_state.face_enabled
        and st.session_state.hand_enabled
        and arduino.is_connected
    ):
        st.warning(
            "Pour envoyer des commandes : connectez l’Arduino, activez les deux détections "
            "sur le Tableau et reconnaissez un visage autorisé."
        )

elif page == "Historique":
    render_page_intro(
        "◷",
        "Historique",
        "Événements et résultats réellement observés pendant cette session.",
    )
    events = st.session_state.get("events", [])
    if events:
        st.dataframe(events, width="stretch", hide_index=True)
        if st.button("Effacer l’historique"):
            st.session_state.events = []
            st.rerun()
    else:
        st.info("Aucun événement enregistré pour le moment.")

elif page == "Paramètres":
    render_page_intro(
        "⚙",
        "Paramètres",
        "Configurez la caméra, la liaison série et le seuil de reconnaissance.",
    )
    camera_settings, recognition_settings = st.columns(2)
    with camera_settings, st.container(border=True):
        st.markdown('<div class="section-title">Caméra et Arduino</div>', unsafe_allow_html=True)
        st.number_input(
            "Index de la caméra",
            min_value=0,
            max_value=10,
            step=1,
            key="camera_index",
            disabled=camera.is_open,
        )
        st.text_input("Port Arduino", key="serial_port", disabled=arduino.is_connected)
        st.number_input(
            "Débit série (bauds)",
            min_value=300,
            max_value=115200,
            step=300,
            key="baud_rate",
            disabled=arduino.is_connected,
        )
        st.caption("Valeurs par défaut : caméra 0 · COM3 · 9600 bauds.")
    with recognition_settings, st.container(border=True):
        st.markdown('<div class="section-title">Reconnaissance faciale</div>', unsafe_allow_html=True)
        st.slider(
            "Seuil de similarité YuNet / SFace",
            min_value=0.0,
            max_value=1.0,
            step=0.01,
            key="recognition_threshold",
            on_change=on_threshold_change,
        )
        st.caption("Une valeur plus élevée exige une correspondance plus stricte.")
        if st.session_state.get("face_error"):
            st.error(st.session_state.face_error)
    model_names = [
        path.name
        for path in (FACE_DETECTION_MODEL, FACE_RECOGNITION_MODEL, HAND_MODEL)
        if path.is_file()
    ]
    st.caption("Modèles détectés : " + (", ".join(model_names) or "aucun modèle trouvé"))
