from datetime import datetime
from threading import Lock
import time
from typing import Any, Dict, Optional

import av
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer

from detector import MargKavachDetector
from priority_engine import ROAD_CLASS_WEIGHTS, compute_rmpi


st.set_page_config(
    page_title="MARG KAVACH - Real-Time Pothole Detection & Priority Shield",
    page_icon="🛡️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b1120;
        color: #e2e8f0;
    }
    [data-testid="stMetric"] {
        background-color: #151f32;
        border: 1px solid #26354d;
        padding: 16px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    "<div style='font-size:2rem;font-weight:700'>"
    "🛡️ MARG KAVACH (Road Shield)</div>",
    unsafe_allow_html=True,
)
st.markdown(
    "<div>Real-Time Mobile Pothole Detection & Road Department "
    "Maintenance Priority System</div>",
    unsafe_allow_html=True,
)

if "work_orders" not in st.session_state:
    st.session_state.work_orders = []

st.sidebar.image("marg_kavach_logo.png", use_container_width=True)
st.sidebar.header("⚙️ Telemetry & Road Configuration")
road_type = st.sidebar.selectbox(
    "Road Category / Jurisdiction",
    list(ROAD_CLASS_WEIGHTS.keys()),
    index=0,
)
vehicle_speed = st.sidebar.slider(
    "Vehicle Speed (km/h)",
    min_value=10,
    max_value=120,
    value=40,
)
confidence_thresh = st.sidebar.slider(
    "AI Detection Confidence",
    min_value=0.1,
    max_value=0.9,
    value=0.35,
)
st.sidebar.markdown("---")
st.sidebar.subheader("📱 Camera Input Mode")
input_mode = st.sidebar.radio(
    "Select Video Feed Mode",
    [
        "WebRTC Mobile Camera (Online)",
        "Local Webcam / Video File",
        "Simulated Demo Stream",
    ],
)


@st.cache_resource
def load_detector(conf: float) -> MargKavachDetector:
    return MargKavachDetector(conf_thresh=conf)


use_webrtc = input_mode == "WebRTC Mobile Camera (Online)"
use_detector = input_mode != "Simulated Demo Stream"
detector = load_detector(confidence_thresh) if use_detector else None


class PotholeVideoProcessor(VideoProcessorBase):
    def __init__(self) -> None:
        if detector is None:
            raise RuntimeError("The pothole detector was not initialized.")
        self.detector = detector
        self.road_type = road_type
        self.speed = vehicle_speed
        self._metrics_lock = Lock()
        self._latest_metrics: Optional[Dict[str, Any]] = None

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="bgr24")
        processed_frame, metrics = self.detector.process_frame(
            image,
            road_type=self.road_type,
            current_speed=self.speed,
        )
        with self._metrics_lock:
            self._latest_metrics = metrics
        return av.VideoFrame.from_ndarray(processed_frame, format="bgr24")

    def get_latest_metrics(self) -> Optional[Dict[str, Any]]:
        with self._metrics_lock:
            return self._latest_metrics

col1, col2, col3, col4 = st.columns(4)
with col1:
    kpi_count = st.empty()
with col2:
    kpi_psi = st.empty()
with col3:
    kpi_rmpi = st.empty()
with col4:
    kpi_sla = st.empty()


def render_metrics(metrics: Dict[str, Any]) -> None:
    kpi_count.markdown(
        f"<div><div>Defects Detected</div>"
        f"<div>{metrics['defect_count']}</div></div>",
        unsafe_allow_html=True,
    )
    kpi_psi.markdown(
        f"<div><div>Severity Index (PSI)</div>"
        f"<div>{metrics['psi']}</div></div>",
        unsafe_allow_html=True,
    )
    kpi_rmpi.markdown(
        f"<div><div>Priority Score (RMPI)</div>"
        f"<div>{metrics['rmpi_score']}</div></div>",
        unsafe_allow_html=True,
    )
    kpi_sla.markdown(
        f"<div><div>Urgency SLA</div>"
        f"<div>{metrics['priority_level']}</div></div>",
        unsafe_allow_html=True,
    )


render_metrics(
    compute_rmpi(
        road_type,
        defect_count=0,
        total_area_ratio=0.0,
        speed_kmh=vehicle_speed,
    )
)

st.markdown("---")
col_feed, col_queue = st.columns([1.3, 1])

start_btn = False
with col_feed:
    st.subheader("📹 Real-Time Inspection Feed")
    if use_webrtc:
        st.info(
            "🌐 WebRTC Active: Allow camera access on your mobile device "
            "to stream its rear camera."
        )
        ctx = webrtc_streamer(
            key="marg-kavach-camera",
            video_processor_factory=PotholeVideoProcessor,
            rtc_configuration=RTCConfiguration(
                {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
            ),
            media_stream_constraints={
                "video": {"facingMode": "environment"},
                "audio": False,
            },
        )
        if ctx.video_processor is not None:
            ctx.video_processor.road_type = road_type
            ctx.video_processor.speed = vehicle_speed
            latest_metrics = ctx.video_processor.get_latest_metrics()
            if latest_metrics is not None:
                render_metrics(latest_metrics)
    else:
        frame_window = st.image([])
        start_btn = st.button(
            "▶️ Start Live Inspection Monitoring",
            use_container_width=True,
        )

with col_queue:
    st.subheader("📋 Priority Dispatch Queue")
    order_table = st.empty()

if not use_webrtc and start_btn:
    cap = (
        cv2.VideoCapture(0)
        if input_mode == "Local Webcam / Video File"
        else None
    )
    try:
        for frame_idx in range(120):
            ret, frame = cap.read() if cap is not None else (False, None)

            if not ret or frame is None:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(
                    frame,
                    "SIMULATED MOBILE STREAM",
                    (180, 220),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                )
                has_simulated_defects = frame_idx % 12 > 4
                if has_simulated_defects:
                    cv2.rectangle(
                        frame,
                        (180, 160),
                        (360, 300),
                        (0, 215, 255),
                        2,
                    )
                    cv2.putText(
                        frame,
                        "POTHOLE 0.85",
                        (180, 150),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 255),
                        2,
                    )

                metrics = compute_rmpi(
                    road_type,
                    defect_count=2 if has_simulated_defects else 0,
                    total_area_ratio=0.08 if has_simulated_defects else 0.0,
                    speed_kmh=vehicle_speed,
                )
                annotated_frame = frame
            else:
                if detector is None:
                    raise RuntimeError("The webcam detector was not initialized.")
                annotated_frame, metrics = detector.process_frame(
                    frame,
                    road_type=road_type,
                    current_speed=vehicle_speed,
                )

            render_metrics(metrics)

            frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            frame_window.image(
                frame_rgb,
                channels="RGB",
                use_container_width=True,
            )

            if (
                metrics["priority_level"] in ["CRITICAL", "HIGH"]
                and frame_idx % 20 == 0
            ):
                st.session_state.work_orders.append(
                    {
                        "Timestamp": datetime.now().strftime("%H:%M:%S"),
                        "Road Category": road_type,
                        "Defects": metrics["defect_count"],
                        "RMPI": metrics["rmpi_score"],
                        "Priority": metrics["priority_level"],
                        "SLA Target": metrics["recommended_sla"],
                    }
                )

            if st.session_state.work_orders:
                df_queue = pd.DataFrame(st.session_state.work_orders).tail(6)
                order_table.dataframe(
                    df_queue,
                    use_container_width=True,
                )

            time.sleep(0.04)
    finally:
        if cap is not None:
            cap.release()