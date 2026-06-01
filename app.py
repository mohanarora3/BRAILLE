"""
app.py
Streamlit Frontend for Real-Time Braille Reader.
Integrates live WebRTC video tracking, visual metric card readouts, and Audio TTS.
"""

import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
import cv2
import av
import os
from gtts import gTTS
import base64

# Import our fixed, cleanly modularized function from mohan.py
from mohan import detect_frame

st.set_page_config(
    page_title="Braille Insight Engine",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📖 Real-Time Braille Translation Portal")
st.markdown("---")

if "shared_transcript" not in st.session_state:
    st.session_state["shared_transcript"] = []
if "last_spoken_text" not in st.session_state:
    st.session_state["last_spoken_text"] = ""

st.sidebar.header("🛠️ Extraction Settings")
conf_threshold = st.sidebar.slider("YOLO Confidence Target", 0.10, 1.00, 0.30, 0.05)

st.sidebar.markdown("""
### 💡 Operational Usage:
1. Allow browser camera permissions when prompted.
2. Present physical or embossed Braille textures squarely to your camera feed.
3. Keep the target text line parallel with the lens horizontal alignment plane.
""")

def play_audio_string(text_line: str):
    """Generates an in-memory browser-playable audio snippet using Google TTS."""
    try:
        tts = gTTS(text=text_line, lang='en', slow=False)
        audio_path = os.path.join(os.path.dirname(__file__), "temp_speech.mp3")
        tts.save(audio_path)
        
        with open(audio_path, "rb") as f:
            audio_bytes = f.read()
        b64_audio = base64.b64encode(audio_bytes).decode()
        
        audio_html = f'<audio autoplay src="data:audio/mp3;base64,{b64_audio}">'
        st.markdown(audio_html, unsafe_allow_html=True)
        os.remove(audio_path)
    except Exception as e:
        st.sidebar.error(f"Audio Engine Interruption: {e}")

class BrailleVideoProcessor(VideoProcessorBase):
    def __init__(self, confidence):
        self.conf = confidence

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        
        # Call the modularized function safely
        detection_output = detect_frame(img, conf=self.conf)
        
        # Store layout structures safely back inside global states
        st.session_state["shared_transcript"] = detection_output["lines"]
        
        return av.VideoFrame.from_ndarray(detection_output["annotated_frame"], format="bgr24")

col1, col2 = st.columns([3, 2])

with col1:
    st.subheader("🎥 Live Analysis Stream")
    ctx = webrtc_streamer(
        key="braille-reader-stream",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=lambda: BrailleVideoProcessor(confidence=conf_threshold),
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True
    )

with col2:
    st.subheader("📝 Live Transcription Output")
    current_lines = st.session_state.get("shared_transcript", [])
    
    if not current_lines:
        st.info("Awaiting structural targets... Present text inside the video container window.")
    else:
        full_compiled_text = []
        
        for line_data in current_lines:
            line_idx = line_data["line"]
            sentence_text = line_data["text"]
            full_compiled_text.append(sentence_text)
            
            with st.expander(f"📋 Line {line_idx} Breakdown Structure", expanded=True):
                st.markdown(f"**Translated Output:** `{sentence_text}`")
                
                cell_cols = st.columns(max(len(line_data["chars"]), 1))
                for idx, char_info in enumerate(line_data["chars"]):
                    with cell_cols[idx]:
                        st.metric(
                            label=f"Cell {idx+1}", 
                            value=char_info["char"], 
                            delta=f"{int(char_info['conf'] * 100)}%"
                        )
        
        unified_speech_target = " ".join(full_compiled_text).strip()
        
        if unified_speech_target and (unified_speech_target != st.session_state["last_spoken_text"]):
            st.success(f"**Final Sentence Context:** {unified_speech_target}")
            with st.spinner("Synthesizing voice playback..."):
                play_audio_string(unified_speech_target)
                st.session_state["last_spoken_text"] = unified_speech_target

    if st.button("🔊 Re-read Active Context String"):
        current_playback = " ".join([l["text"] for l in st.session_state.get("shared_transcript", [])])
        if current_playback:
            play_audio_string(current_playback)