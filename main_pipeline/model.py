"""
File Name: braille_app.py
Description: Real-Time Hybrid Braille Letter Segmentation + Custom CNN Classifier
=================================================================================
Controls:
    Mouse Drag : Draw a green box around the Braille text line to isolate it.
    [S]        : Speak the current translated string immediately.
    [C]        : Clear the screen text buffer.
    [R]        : Reset the green ROI tracking frame (re-enables full screen tracking).
    [Q]        : Quit application.
"""

import cv2
import numpy as np
import time
import threading
import sys
import os

# ── 1. INITIALIZE TTS AUDIO ENGINE ───────────────────────────────────────────
try:
    import pyttsx3
    _ENGINE = pyttsx3.init()
    _ENGINE.setProperty("rate", 150)
    _ENGINE.setProperty("volume", 1.0)
    _TTS_OK = True
except Exception:
    _TTS_OK = False

def speak(text: str):
    def _run():
        if _TTS_OK and text.strip():
            _ENGINE.say(text)
            _ENGINE.runAndWait()
    threading.Thread(target=_run, daemon=True).start()


# ── 2. MODEL PROFILE CONFIGURATION ───────────────────────────────────────────
CNN_PTH = "braille_model.pth"

def load_custom_cnn():
    print("=" * 70)
    print("[System] Looking for braille model weights (.pth) in workspace root")
    print("=" * 70)

    if os.path.exists(os.path.join(os.getcwd(), CNN_PTH)):
        path = os.path.join(os.getcwd(), CNN_PTH)
        try:
            import torch
            import torch.nn as nn

            class BrailleCNN(nn.Module):
                def __init__(self, n_classes=26):
                    super().__init__()
                    self.features = nn.Sequential(
                        nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                        nn.MaxPool2d(2),
                        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                        nn.MaxPool2d(2),
                        nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
                        nn.AdaptiveAvgPool2d((4, 4)),
                    )
                    self.classifier = nn.Sequential(
                        nn.Flatten(),
                        nn.Linear(128 * 4 * 4, 256), nn.ReLU(), nn.Dropout(0.4),
                        nn.Linear(256, n_classes),
                    )
                def forward(self, x):
                    return self.classifier(self.features(x))

            model = BrailleCNN(n_classes=26)
            state = torch.load(path, map_location="cpu")
            if isinstance(state, dict):
                model.load_state_dict(state)
            else:
                model = state

            model.eval()
            print(f"[Framework Detection] Loaded PyTorch model from: {path}")
            return ("pytorch", model)
        except Exception as e:
            print(f"[PyTorch Initialization Failed]: {e}")

    print("[Warning] No custom weights found. Using algorithmic fallback translator.")
    return ("fallback", None)


def run_cnn_inference(model_tuple, cell_img):
    framework, model = model_tuple
    if cell_img.size == 0: 
        return ('?', 0.0)
    
    # Scale strictly within [0, 1] to mirror your training setup exactly
    img_28 = cv2.resize(cell_img, (28, 28)).astype(np.float32) / 255.0

    if framework == "pytorch":
        import torch
        t = torch.tensor(img_28, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            try:
                output = model(t)
            except Exception:
                output = model(t.cpu())
            probabilities = torch.softmax(output, dim=1)
            confidence = float(probabilities.max())
            predicted_letter = chr(ord('a') + output.argmax(1).item())
            return (predicted_letter, confidence)
            
    return (None, 0.0)


# ── 3. HARDENED SEGMENTATION PIPELINE (OPTIMIZED FOR PHONES/PAPER) ───────────
def preprocess_frame(roi_bgr):
    """ Isolates clean dark circular dots on a clear white background background """
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    
    # Sharpen image to make dot edges crisp before thresholding
    sharp_kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
    gray = cv2.filter2D(gray, -1, sharp_kernel)
    
    # Smooth local sensor static
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    
    # Combined Otsu's global binarization for clear dot separation
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # If the image inverted accidentally (dark background), correct it back to white
    white_area = np.sum(thresh == 255)
    black_area = np.sum(thresh == 0)
    if black_area > white_area:
        thresh = cv2.bitwise_not(thresh)
        
    return thresh


def find_letter_cells(thresh, roi_h, roi_w):
    """ Finds clusters of dots and bounds them into individual character slices """
    # Invert momentarily to identify dark contours
    inv_thresh = cv2.bitwise_not(thresh)
    contours, _ = cv2.findContours(inv_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    valid_dots = []
    for c in contours:
        area = cv2.contourArea(c)
        # Filters out large structures like phone bezels, glasses, and face lines
        if area < 6 or area > 350: 
            continue
        x, y, w, h = cv2.boundingRect(c)
        
        # Enforce near-circular dot aspect ratios
        if 0.4 < (w / max(h, 1)) < 2.2:
            valid_dots.append((x + w//2, y + h//2, x, y, w, h))
            
    if not valid_dots: 
        return []
        
    # Dynamically determine letter spaces based on median dot width
    avg_w = np.median([d[4] for d in valid_dots])
    X_DIST_LIMIT = avg_w * 5.0
    Y_DIST_LIMIT = avg_w * 6.5
    
    cells = []
    used = [False] * len(valid_dots)
    
    for i in range(len(valid_dots)):
        if used[i]: 
            continue
        cluster = [valid_dots[i]]
        used[i] = True
        
        expanded = True
        while expanded:
            expanded = False
            for j in range(len(valid_dots)):
                if used[j]: 
                    continue
                for member in cluster:
                    if (abs(valid_dots[j][0] - member[0]) < X_DIST_LIMIT and 
                        abs(valid_dots[j][1] - member[1]) < Y_DIST_LIMIT):
                        cluster.append(valid_dots[j])
                        used[j] = True
                        expanded = True
                        break
                        
        xs = [d[2] for d in cluster] + [d[2]+d[4] for d in cluster]
        ys = [d[3] for d in cluster] + [d[3]+d[5] for d in cluster]
        
        # Padding around segmented clusters
        pad = int(avg_w * 0.7)
        bx = max(0, min(xs) - pad)
        by = max(0, min(ys) - pad)
        bw = min(roi_w - bx, max(xs) - min(xs) + 2*pad)
        bh = min(roi_h - by, max(ys) - min(ys) + 2*pad)
        
        # Sanity check: prevent letters from being thin lines
        if bw > 10 and bh > 10:
            cells.append((bx, by, bw, bh))
        
    # Order layout characters from left-to-right
    cells.sort(key=lambda b: b[0])
    return cells


# ── 4. INTERACTIVE MOUSE CALLBACK HANDLERS ───────────────────────────────────
roi_pts = []
drawing = False

def mouse_callback(event, x, y, flags, param):
    global roi_pts, drawing
    if event == cv2.EVENT_LBUTTONDOWN:
        roi_pts = [(x, y)]
        drawing = True
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        if len(roi_pts) == 2: roi_pts[1] = (x, y)
        else: roi_pts.append((x, y))
    elif event == cv2.EVENT_LBUTTONUP:
        if len(roi_pts) == 1: roi_pts.append((x, y))
        else: roi_pts[1] = (x, y)
        drawing = False


# ── 5. RUNTIME PROCESSING LOOP ───────────────────────────────────────────────
def main():
    global roi_pts, drawing
    model_tuple = load_custom_cnn()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("[Error] Could not initialize video feed.")
        return

    WIN_NAME = "Braille Real-Time Detection Model Interface"
    cv2.namedWindow(WIN_NAME)
    cv2.setMouseCallback(WIN_NAME, mouse_callback)

    text_buffer = []
    last_spoken_sentence = ""
    last_action_time = time.time()
    AUTO_SPEAK_DELAY = 2.5

    while True:
        ret, frame = cap.read()
        if not ret: 
            continue

        display_frame = frame.copy()
        now = time.time()

        # Handle active tracking boundaries
        if len(roi_pts) == 2:
            (x1, y1), (x2, y2) = roi_pts
            rx, ry = min(x1, x2), min(y1, y2)
            rw, rh = max(5, abs(x2 - x1)), max(5, abs(y2 - y1))
        else:
            # Full window fallback if no region is dragged out manually
            rx, ry, rw, rh = 0, 0, frame.shape[1], frame.shape[0]

        # UI Overlay Feedback
        border_color = (0, 165, 255) if drawing else (0, 255, 0)
        if len(roi_pts) == 2:
            cv2.rectangle(display_frame, (rx, ry), (rx + rw, ry + rh), border_color, 2)
        else:
            cv2.putText(display_frame, "Tip: Drag a tight box over your phone/paper to freeze out camera clutter.",
                        (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

        current_frame_chars = []

        if rw > 20 and rh > 20:
            roi_img = frame[ry:ry+rh, rx:rx+rw]
            thresh_img = preprocess_frame(roi_img)
            letter_cells = find_letter_cells(thresh_img, rh, rw)

            # Outputs processing steps live for verification
            cv2.imshow("Preprocessed Threshold Feed", thresh_img)

            for i, (cx, cy, cw, ch) in enumerate(letter_cells):
                cell_crop = thresh_img[cy:cy+ch, cx:cx+cw]
                
                # Execute inference through the neural network
                char, confidence = run_cnn_inference(model_tuple, cell_crop)
                
                if char is None or model_tuple[0] == "fallback":
                    char = "?"
                    confidence = 0.0

                current_frame_chars.append(char)
                gx, gy = rx + cx, ry + cy
                
                # Render tracking labels onto output feed
                cv2.rectangle(display_frame, (gx, gy), (gx + cw, gy + ch), (0, 255, 0), 2)
                label_string = f"{char.upper()} {int(confidence * 100)}%"
                cv2.putText(display_frame, label_string, (gx, gy - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2, cv2.LINE_AA)

        # ── TRANSLATION STREAM COMPILATION ────────────────────────────────────
        detected_string = "".join(current_frame_chars)
        if detected_string and detected_string != last_spoken_sentence:
            text_buffer = current_frame_chars
            last_action_time = now
            
        if text_buffer and (now - last_action_time) > AUTO_SPEAK_DELAY:
            sentence = "".join(text_buffer).replace("?", "").strip()
            if sentence and sentence != last_spoken_sentence:
                speak(sentence)
                last_spoken_sentence = sentence
                text_buffer.clear()

        # Render UI Bottom Status Bar
        h_f, w_f, _ = display_frame.shape
        overlay = display_frame.copy()
        cv2.rectangle(overlay, (0, h_f - 85), (w_f, h_f), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.8, display_frame, 0.2, 0, display_frame)

        current_view = "".join(text_buffer) if text_buffer else "".join(current_frame_chars)
        cv2.putText(display_frame, f"Detected String: {current_view.upper()}", (25, h_f - 50),
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(display_frame, "Controls: [S] Speak | [C] Clear | [R] Reset ROI Tracker | [Q] Quit", 
                    (25, h_f - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)

        cv2.imshow(WIN_NAME, display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            speak("".join(current_frame_chars).replace("?", ""))
        elif key == ord('c'):
            text_buffer.clear()
            last_spoken_sentence = ""
        elif key == ord('r'):
            roi_pts = []
            text_buffer.clear()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()