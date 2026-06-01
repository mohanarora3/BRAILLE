"""
mohan.py
Core detection logic for the Braille Reader.
Handles YOLO inference, row clustering, and sentence formation.
"""

import os
import cv2
import numpy as np
from ultralytics import YOLO

# ── Model Loading ──────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(SCRIPT_DIR, "best.pt")

_model = None  # Lazy singleton placeholder

def get_model() -> YOLO:
    global _model
    if _model is None:
        print(f"[BrailleDetector] Loading weights from: {WEIGHTS_PATH}")
        # task="detect" explicitly removes guessing warnings
        _model = YOLO(WEIGHTS_PATH, task="detect")
    return _model


# ── Sentence Formation Engine ──────────────────────────────────────────────────
BRAILLE_NUMBERS = {
    "a": "1", "b": "2", "c": "3", "d": "4", "e": "5",
    "f": "6", "g": "7", "h": "8", "i": "9", "j": "0",
}

CORRECTIONS = {
    "uttsp":  "whatsapp",
    "otos":   "photos",
    "genn":   "general",
    "ytr":    "your",
}

def form_sentences(raw_chars: list[str]) -> str:
    """
    Convert a list of raw YOLO class-name characters into a readable sentence.
    Handles Braille number-sign prefixes and common dataset artefacts.
    """
    processed: list[str] = []
    i = 0
    while i < len(raw_chars):
        char = raw_chars[i]
        # Number-sign logic
        if char in ("#", "number"):
            if i + 1 < len(raw_chars):
                nxt = raw_chars[i + 1].lower()
                if nxt in BRAILLE_NUMBERS:
                    processed.append(BRAILLE_NUMBERS[nxt])
                    i += 2
                    continue
            processed.append("#")
        else:
            processed.append(char)
        i += 1

    raw_sentence = "".join(processed).lower()
    words = raw_sentence.split()
    fixed = [CORRECTIONS.get(w, w) for w in words]
    sentence = " ".join(fixed).strip()

    if sentence:
        sentence = sentence.capitalize() + "."
    return sentence


# ── Core Inference Hook for Streamlit ──────────────────────────────────────────
def detect_frame(frame: np.ndarray, conf: float = 0.30) -> dict:
    """
    Run YOLO on a single BGR frame matrix.
    Returns tracking coordinates, cell breakdowns, and annotated imagery.
    """
    model = get_model()
    results = model.predict(source=frame, conf=conf, verbose=False)
    result  = results[0]
    annotated = result.plot()

    lines_out: list[dict] = []

    if len(result.boxes) == 0:
        return {"lines": lines_out, "annotated_frame": annotated}

    # ── Collect live frame detections ──────────────────────────────────────────
    raw: list[dict] = []
    for box in result.boxes:
        x_min, y_min, x_max, y_max = [b.item() for b in box.xyxy[0]]
        h = y_max - y_min
        raw.append({
            "x":        x_min,
            "y":        y_min,
            "y_center": y_min + h / 2,
            "h":        h,
            "char":     model.names[int(box.cls[0].item())],
            "conf":     round(float(box.conf[0].item()), 3),
        })

    # ── Row clustering ─────────────────────────────────────────────────────────
    raw.sort(key=lambda d: d["y_center"])
    rows: list[list[dict]] = []
    if raw:
        current_row = [raw[0]]
        for item in raw[1:]:
            dist = abs(item["y_center"] - current_row[-1]["y_center"])
            thresh = item["h"] * 0.75
            if dist < thresh:
                current_row.append(item)
            else:
                rows.append(current_row)
                current_row = [item]
        rows.append(current_row)

    # ── Build structured data arrays ──────────────────────────────────────────
    y_offset = 40
    for idx, row in enumerate(rows):
        row.sort(key=lambda d: d["x"])

        chars_raw = []
        chars_detail = []
        for d in row:
            raw_val  = d["char"]
            clean    = "#" if "number" in raw_val else raw_val
            chars_raw.append(clean)
            chars_detail.append({"char": clean, "conf": d["conf"], "x": round(d["x"])})

        sentence = form_sentences(chars_raw)
        lines_out.append({
            "line":  idx + 1,
            "chars": chars_detail,
            "text":  sentence,
        })

        cv2.putText(
            annotated, sentence, (20, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA
        )
        y_offset += 35

    return {"lines": lines_out, "annotated_frame": annotated}

# Local script fallback tester loop (Runs ONLY if you execute python m伝an.py directly)
if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    print("Running standalone local test loop. Press 'q' to quit...")
    while True:
        ret, frame = cap.read()
        if not ret: break
        output = detect_frame(frame)
        cv2.imshow("Local Test Loop Window", output["annotated_frame"])
        if cv2.waitKey(1) & 0xFF == ord('q'): break
    cap.release()
    cv2.destroyAllWindows()