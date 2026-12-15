
import streamlit as st
import cv2
import os
import tempfile
import threading
import av
import pandas as pd
import numpy as np

from ultralytics import YOLO
from collections import Counter
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="SmartVision AI",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. SESSION STATE
# ==================================================

if "analytics" not in st.session_state:
    st.session_state.analytics = {
        "frames": 0,
        "total": 0,
        "unique": 0,
        "counts": {},
        "confidence": [],
        "screenshot": None,
        "video": None,
        "video_name": None
    }


# ==================================================
# 3. DARK NAVY + ELECTRIC BLUE DESIGN
# ==================================================

st.markdown("""
<style>

.stApp {
    background: #0b1425;
    color: #eaf2ff;
}

header[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #101e34;
    border-right: 1px solid #294665;
}

[data-testid="stSidebar"] * {
    color: #eaf2ff;
}

h1, h2, h3 {
    color: #f0f6ff !important;
}

p, label {
    color: #b9cbe2;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.stButton button,
.stDownloadButton button {
    background: linear-gradient(90deg, #087cf0, #16b9ef);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    min-height: 42px;
}

.stButton button:hover,
.stDownloadButton button:hover {
    background: #1599ff;
    color: white;
}

[data-testid="stMetric"] {
    background: #142742;
    border: 1px solid #274568;
    border-radius: 14px;
    padding: 17px;
}

[data-testid="stMetricValue"] {
    color: #39c8ff;
}

[data-testid="stMetricLabel"] {
    color: #b9cbe2;
}

div[data-testid="stFileUploader"] {
    background: #142742;
    border: 1px dashed #249fff;
    border-radius: 14px;
    padding: 15px;
}

hr {
    border-color: #29425f;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 4. LOAD YOLO MODEL
# ==================================================

@st.cache_resource
def load_model():
    return YOLO("yolo26n.pt")


# ==================================================
# 5. DETECTION SUMMARY
# ==================================================

def get_detection_summary(result):

    counts = Counter()
    confidence_values = []
    unique_objects = set()

    boxes = result.boxes

    if boxes is not None and len(boxes) > 0:

        for i in range(len(boxes)):

            class_id = int(boxes.cls[i])
            class_name = result.names[class_id]

            counts[class_name] += 1

            confidence_values.append(
                float(boxes.conf[i])
            )

            if boxes.id is not None:

                track_id = int(boxes.id[i])

                unique_objects.add(
                    (track_id, class_name)
                )

    return counts, confidence_values, unique_objects


# ==================================================
# 6. ANALYTICS METRIC CARDS
# ==================================================

def display_analytics_cards(data):

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Detections",
        data["total"]
    )

    c2.metric(
        "Unique Tracked Objects",
        data["unique"]
    )

    c3.metric(
        "Frames Processed",
        data["frames"]
    )

    avg = (
        np.mean(data["confidence"]) * 100
        if data["confidence"] else 0
    )

    c4.metric(
        "Average Confidence",
        f"{avg:.1f}%"
    )


# ==================================================
# 7. LIVE WEBCAM PROCESSOR
# ==================================================

class WebcamProcessor(VideoProcessorBase):

    def __init__(self):

        self.model = load_model()
        self.lock = threading.Lock()

        self.frames = 0
        self.total = 0

        self.unique_objects = set()
        self.object_counts = Counter()

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        with self.lock:

            results = self.model.track(
                image,
                persist=True,
                tracker="bytetrack.yaml",
                verbose=False
            )

            result = results[0]

            counts, confidence, tracked = (
                get_detection_summary(result)
            )

            self.frames += 1
            self.total += sum(counts.values())

            self.object_counts.update(counts)
            self.unique_objects.update(tracked)

            annotated = result.plot()

        return av.VideoFrame.from_ndarray(
            annotated,
            format="bgr24"
        )


# ==================================================
# 8. NAVIGATION STATE FIX
# ==================================================

# IMPORTANT:
# Apply pending navigation BEFORE creating st.radio.

if "next_page" in st.session_state:

    st.session_state.navigation = (
        st.session_state.pop("next_page")
    )

if "navigation" not in st.session_state:
    st.session_state.navigation = "Home"


# ==================================================
# 9. SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown(
        "<h1 style='color:#38c9ff;'>◈ SMARTVISION AI</h1>",
        unsafe_allow_html=True
    )

    st.caption("INTELLIGENT VISION PLATFORM")

    st.markdown("---")

    page_options = [
        "Home",
        "Live Detection",
        "Video Intelligence",
        "Analytics",
        "About"
    ]

    page = st.radio(
        "NAVIGATION",
        page_options,
        key="navigation"
    )

    st.markdown("---")

    st.markdown("### SYSTEM INFORMATION")

    st.markdown(
        "<p style='color:#38d99b;'>● APPLICATION READY</p>",
        unsafe_allow_html=True
    )

    st.caption("YOLO26 | OpenCV | ByteTrack")

    st.markdown("---")

    st.caption("SmartVision AI | Project Edition")


# ==================================================
# 10. HOME DASHBOARD
# ==================================================

if page == "Home":

    st.markdown(
        "<p style='color:#38c9ff;font-weight:bold;'>"
        "ARTIFICIAL INTELLIGENCE / COMPUTER VISION"
        "</p>",
        unsafe_allow_html=True
    )

    st.title("See More. Understand Better.")

    st.write(
        "An intelligent platform for real-time object "
        "detection, tracking and video analytics."
    )

    st.markdown("---")

    st.image(
        "https://images.unsplash.com/photo-1518770660439-4636190af475"
        "?auto=format&fit=crop&w=1600&q=85",
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Your Vision Intelligence Center")

    st.write(
        "Explore the technologies that power SmartVision AI."
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown("### 🧠 YOLO26")

        st.write(
            "The AI detection engine identifies objects "
            "and locates them in images and video frames."
        )

    with c2:

        st.markdown("### 🎯 ByteTrack")

        st.write(
            "The tracking engine follows objects across "
            "video frames using tracking IDs."
        )

    with c3:

        st.markdown("### 📊 Analytics")

        st.write(
            "Transforms detection data into statistics, "
            "object counts and charts."
        )

    st.markdown("---")

    st.subheader("Explore SmartVision AI")

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("### 📷 Live Object Detection")

        st.write(
            "Detect and track objects continuously "
            "using your webcam."
        )

        if st.button(
            "Open Live Detection",
            use_container_width=True
        ):

            st.session_state.next_page = "Live Detection"
            st.rerun()

        st.markdown("### 🎥 Video Intelligence")

        st.write(
            "Upload a video, detect objects and "
            "download the processed result."
        )

        if st.button(
            "Open Video Intelligence",
            use_container_width=True
        ):

            st.session_state.next_page = "Video Intelligence"
            st.rerun()

    with c2:

        st.markdown("### 📈 Analytics Center")

        st.write(
            "View actual detection statistics, "
            "confidence charts and tracking information."
        )

        if st.button(
            "Open Analytics",
            use_container_width=True
        ):

            st.session_state.next_page = "Analytics"
            st.rerun()

        st.markdown("### ℹ️ About the Project")

        st.write(
            "Learn about the project architecture "
            "and technologies."
        )

        if st.button(
            "About SmartVision",
            use_container_width=True
        ):

            st.session_state.next_page = "About"
            st.rerun()

    st.markdown("---")

    st.subheader("Latest Detection Screenshot")

    if st.session_state.analytics["screenshot"] is not None:

        st.image(
            st.session_state.analytics["screenshot"],
            caption="Actual YOLO detection output",
            use_container_width=True
        )

    else:

        st.info(
            "Process a video to display your actual "
            "detection screenshot here."
        )

    st.caption(
        "SmartVision AI | Intelligent Object Detection System"
    )


# ==================================================
# 11. LIVE DETECTION
# ==================================================

elif page == "Live Detection":

    st.title("📷 Live Object Detection")

    st.write(
        "Detect and track objects continuously "
        "using your webcam."
    )

    st.info(
        "Allow camera access when your browser asks."
    )

    ctx = webrtc_streamer(
        key="smartvision-live-camera",
        video_processor_factory=WebcamProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )

    st.markdown("---")

    st.subheader("Live Tracking Information")

    processor = ctx.video_processor

    if processor is not None:

        with processor.lock:

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Frames Processed",
                processor.frames
            )

            c2.metric(
                "Total Detections",
                processor.total
            )

            c3.metric(
                "Unique Tracked Objects",
                len(processor.unique_objects)
            )

            if processor.object_counts:

                df = pd.DataFrame(
                    list(processor.object_counts.items()),
                    columns=["Object", "Detections"]
                )

                st.subheader("Object Detection Counts")

                st.bar_chart(
                    df.set_index("Object")
                )

    st.caption(
        "The webcam video updates continuously. "
        "Statistics are refreshed when Streamlit reruns."
    )


# ==================================================
# 12. VIDEO INTELLIGENCE
# ==================================================

elif page == "Video Intelligence":

    st.title("🎥 Video Intelligence Center")

    st.write(
        "Upload a video and let SmartVision AI "
        "detect and track objects."
    )

    uploaded_file = st.file_uploader(
        "Upload your video",
        type=["mp4", "avi", "mov", "mkv"]
    )

    if uploaded_file is not None:

        video_bytes = uploaded_file.getvalue()

        st.success(
            f"Video uploaded: {uploaded_file.name}"
        )

        st.subheader("Original Video")

        st.video(video_bytes)

        if st.button(
            "🚀 Start AI Detection",
            use_container_width=True
        ):

            input_path = None
            cap = None
            writer = None

            try:

                model = load_model()

                os.makedirs("outputs", exist_ok=True)

                suffix = os.path.splitext(
                    uploaded_file.name
                )[1] or ".mp4"

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp_file:

                    temp_file.write(video_bytes)
                    input_path = temp_file.name

                cap = cv2.VideoCapture(input_path)

                if not cap.isOpened():

                    st.error(
                        "Unable to open this video. "
                        "Please try another video."
                    )

                else:

                    width = int(
                        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                    )

                    height = int(
                        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                    )

                    fps = cap.get(cv2.CAP_PROP_FPS)

                    total_frames = int(
                        cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    )

                    if fps <= 0:
                        fps = 25

                    if width <= 0 or height <= 0:

                        st.error("Invalid video dimensions.")

                    else:

                        output_path = os.path.abspath(
                            "outputs/processed_video.mp4"
                        )

                        writer = cv2.VideoWriter(
                            output_path,
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            fps,
                            (width, height)
                        )

                        if not writer.isOpened():

                            st.error(
                                "Unable to create processed video."
                            )

                        else:

                            st.subheader("AI Processing")

                            progress = st.progress(0)
                            status = st.empty()

                            counts = Counter()
                            confidence_values = []
                            unique_objects = set()

                            processed_frames = 0

                            max_frames = (
                                min(total_frames, 300)
                                if total_frames > 0
                                else 300
                            )

                            preview_image = None

                            while processed_frames < max_frames:

                                ret, frame = cap.read()

                                if not ret:
                                    break

                                results = model.track(
                                    frame,
                                    persist=True,
                                    tracker="bytetrack.yaml",
                                    verbose=False
                                )

                                result = results[0]

                                annotated = result.plot()

                                writer.write(annotated)

                                (
                                    frame_counts,
                                    frame_confidence,
                                    tracked
                                ) = get_detection_summary(result)

                                counts.update(frame_counts)

                                confidence_values.extend(
                                    frame_confidence
                                )

                                unique_objects.update(tracked)

                                if preview_image is None:

                                    preview_image = cv2.cvtColor(
                                        annotated,
                                        cv2.COLOR_BGR2RGB
                                    )

                                processed_frames += 1

                                progress.progress(
                                    min(
                                        processed_frames / max_frames,
                                        1.0
                                    )
                                )

                                status.write(
                                    f"Processing frame "
                                    f"{processed_frames}/{max_frames}"
                                )

                            cap.release()
                            cap = None

                            writer.release()
                            writer = None

                            if processed_frames > 0:

                                with open(output_path, "rb") as file:
                                    processed_video = file.read()

                                st.session_state.analytics = {
                                    "frames": processed_frames,
                                    "total": sum(counts.values()),
                                    "unique": len(unique_objects),
                                    "counts": dict(counts),
                                    "confidence": confidence_values,
                                    "screenshot": preview_image,
                                    "video": processed_video,
                                    "video_name": uploaded_file.name
                                }

                                st.success(
                                    "AI processing completed successfully!"
                                )

                                st.markdown("---")

                                st.subheader("Detection Overview")

                                display_analytics_cards(
                                    st.session_state.analytics
                                )

                                st.markdown("---")

                                st.subheader("Detection Screenshot")

                                if preview_image is not None:

                                    st.image(
                                        preview_image,
                                        caption="Actual YOLO detection output",
                                        use_container_width=True
                                    )

                                st.markdown("---")

                                st.subheader("Processed Video")

                                st.video(processed_video)

                                st.download_button(
                                    "⬇️ Download Processed Video",
                                    data=processed_video,
                                    file_name="smartvision_output.mp4",
                                    mime="video/mp4",
                                    use_container_width=True
                                )

                                st.markdown("---")

                                st.subheader("Detected Objects")

                                if counts:

                                    df = pd.DataFrame(
                                        list(counts.items()),
                                        columns=[
                                            "Object",
                                            "Detections"
                                        ]
                                    )

                                    st.dataframe(
                                        df,
                                        use_container_width=True,
                                        hide_index=True
                                    )

                                    st.bar_chart(
                                        df.set_index("Object")
                                    )

                                    st.caption(
                                        "Detection counts represent "
                                        "detections across frames, "
                                        "not unique objects."
                                    )

                                else:

                                    st.info(
                                        "No objects were detected."
                                    )

                                if total_frames > 300:

                                    st.warning(
                                        "Only the first 300 frames "
                                        "were processed."
                                    )

                            else:

                                st.error(
                                    "No video frames were processed."
                                )

            except Exception as error:

                st.error(
                    f"Processing error: {error}"
                )

            finally:

                if cap is not None:
                    cap.release()

                if writer is not None:
                    writer.release()

                if input_path and os.path.exists(input_path):
                    os.remove(input_path)


# ==================================================
# 13. ADVANCED ANALYTICS
# ==================================================

elif page == "Analytics":

    st.title("📊 Intelligence & Analytics Center")

    st.write(
        "Explore your actual object detection "
        "and tracking results."
    )

    data = st.session_state.analytics

    if data["frames"] == 0:

        st.info(
            "No analytics available yet. "
            "Go to Video Intelligence and process a video first."
        )

    else:

        st.success(
            f"Showing results for: {data['video_name']}"
        )

        st.markdown("---")

        st.subheader("Performance Overview")

        display_analytics_cards(data)

        st.markdown("---")

        c1, c2 = st.columns(2)

        with c1:

            st.subheader("Object Distribution")

            if data["counts"]:

                object_df = pd.DataFrame(
                    list(data["counts"].items()),
                    columns=["Object", "Detections"]
                )

                st.bar_chart(
                    object_df.set_index("Object")
                )

            else:

                st.info("No objects detected.")

        with c2:

            st.subheader("Detection Confidence")

            if data["confidence"]:

                confidence_df = pd.DataFrame({
                    "Confidence (%)": [
                        value * 100
                        for value in data["confidence"]
                    ]
                })

                st.line_chart(confidence_df)

                st.metric(
                    "Average Confidence",
                    f"{np.mean(data['confidence']) * 100:.2f}%"
                )

            else:

                st.info("No confidence data available.")

        st.markdown("---")

        st.subheader("Object Detection Report")

        if data["counts"]:

            report_df = pd.DataFrame(
                list(data["counts"].items()),
                columns=["Object Class", "Frame Detections"]
            )

            st.dataframe(
                report_df,
                use_container_width=True,
                hide_index=True
            )

        st.markdown("---")

        st.subheader("Latest Detection Screenshot")

        if data["screenshot"] is not None:

            st.image(
                data["screenshot"],
                caption="Actual YOLO detection output",
                use_container_width=True
            )

        if data["video"] is not None:

            st.download_button(
                "Download Latest Processed Video",
                data=data["video"],
                file_name="smartvision_output.mp4",
                mime="video/mp4"
            )

        st.caption(
            "Analytics are retained during the current "
            "Streamlit session, not permanently stored."
        )


# ==================================================
# 14. ABOUT PAGE
# ==================================================

elif page == "About":

    st.title("ℹ️ About SmartVision AI")

    st.markdown(
        "### Intelligent Object Detection and Tracking System"
    )

    st.write(
        "SmartVision AI is a computer vision application "
        "that detects and tracks objects in images, "
        "webcam streams and uploaded videos."
    )

    st.markdown("---")

    st.subheader("Technology Architecture")

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("### 🧠 YOLO26")

        st.write(
            "Performs object detection and estimates "
            "object locations and confidence scores."
        )

        st.markdown("### 🎯 ByteTrack")

        st.write(
            "Associates detections across video frames "
            "to maintain tracking identities."
        )

        st.markdown("### 👁️ OpenCV")

        st.write(
            "Captures, reads, processes and writes video frames."
        )

    with c2:

        st.markdown("### 🐍 Python")

        st.write(
            "Main programming language used in the application."
        )

        st.markdown("### 🌐 Streamlit")

        st.write(
            "Builds the interactive web dashboard."
        )

        st.markdown("### 📡 Streamlit-WebRTC")

        st.write(
            "Provides continuous webcam streaming in the browser."
        )

    st.markdown("---")

    st.subheader("Project Features")

    features = [
        "YOLO-based object detection",
        "Continuous webcam detection",
        "Video upload and processing",
        "ByteTrack object tracking",
        "Object tracking IDs",
        "Detection statistics",
        "Confidence charts",
        "Processed video download"
    ]

    for feature in features:

        st.markdown(f"✓ {feature}")

    st.markdown("---")

    st.success(
        "SmartVision AI | Built with Python and Computer Vision"
    )
