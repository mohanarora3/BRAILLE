import os
import cv2
import numpy as np
import torch
import torch.nn as nn

# --- 1. ARCHITECTURE MATCHING YOUR TRAINED WEIGHTS ---
class BrailleCNN(nn.Module):
    def __init__(self, num_classes=26):
        super(BrailleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),             # features.0
            nn.BatchNorm2d(32),                                      # features.1
            nn.ReLU(),                                               # features.2
            nn.MaxPool2d(2, 2),                                      # features.3
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),            # features.4
            nn.BatchNorm2d(64),                                      # features.5
            nn.ReLU(),                                               # features.6
            nn.MaxPool2d(2, 2),                                      # features.7
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),           # features.8
            nn.BatchNorm2d(128),                                     # features.9
            nn.ReLU(),                                               # features.10
            nn.MaxPool2d(2, 2)                                       # features.11
        )
        
        self.classifier = nn.Sequential(
            nn.ReLU(),                                               # classifier.0
            nn.Linear(128 * 4 * 4, 256),                            # classifier.1
            nn.ReLU(),                                               # classifier.2
            nn.Dropout(0.5),                                         # classifier.3
            nn.Linear(256, num_classes)                              # classifier.4
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# --- 2. TRANSCRIPTION PIPELINE CLASS ---
class BrailleImageUploaderTranscriber:
    def __init__(self, weights_path, num_classes=26, labels_dict=None):
        print("[INFO] Initializing PyTorch upload parser engine...")
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        print(f"[INFO] Using processing hardware device: {self.device}")
        
        self.model = BrailleCNN(num_classes=num_classes)
        self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        self.input_height = 32
        self.input_width = 32

        if labels_dict:
            self.labels = labels_dict
        else:
            self.labels = {i: chr(97 + i) for i in range(num_classes)}

    def preprocess_uploaded_image(self, img_path):
        raw_frame = cv2.imread(img_path)
        if raw_frame is None:
            raise ValueError(f"[ERROR] Selected file is not a valid image: {img_path}")
            
        # FIXED: Normalize the image size to 1000px width so high-res screenshots don't break our pixel metrics
        target_width = 1000
        h_orig, w_orig = raw_frame.shape[:2]
        scale_ratio = target_width / float(w_orig)
        target_height = int(h_orig * scale_ratio)
        frame = cv2.resize(raw_frame, (target_width, target_height))
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Sobel edge extraction
        grad_x = cv2.Sobel(blurred, cv2.CV_16S, 1, 0, ksize=3)
        grad_y = cv2.Sobel(blurred, cv2.CV_16S, 0, 1, ksize=3)
        
        abs_grad_x = cv2.convertScaleAbs(grad_x)
        abs_grad_y = cv2.convertScaleAbs(grad_y)
        grad_magnitude = cv2.addWeighted(abs_grad_x, 0.5, abs_grad_y, 0.5, 0)
        
        # FIXED: Increased threshold limit to 45 to cut off glowing/bleeding pixel borders
        _, thresh = cv2.threshold(grad_magnitude, 45, 255, cv2.THRESH_BINARY)
        return frame, gray, thresh

    def segment_and_sort_cells(self, thresh_img, row_threshold=30):
        img_h, img_w = thresh_img.shape[:2]
        
        # Cut off the lower alphabet labels cleanly
        mask_height = int(img_h * 0.65)
        masked_thresh = thresh_img.copy()
        masked_thresh[mask_height:, :] = 0 
        
        # FIXED: Ultra-narrow kernel (3 pixels wide, 35 pixels tall)
        # This prevents any horizontal bleeding while forcing vertical dot grouping
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 35))
        dilated = cv2.dilate(masked_thresh, kernel, iterations=1)
        
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        raw_boxes = []
        for ctr in contours:
            x, y, w, h = cv2.boundingRect(ctr)
            area = w * h
            aspect_ratio = h / float(w) if w > 0 else 0
            
            # FIXED: Lowered minimum area requirements so single-dot or dual-dot characters (like 'A' and 'C') don't get skipped
            if area > 40 and h > 15:
                raw_boxes.append([x, y, w, h])
                
        if not raw_boxes:
            return []

        # Row grouping alignment sequence
        raw_boxes = sorted(raw_boxes, key=lambda b: b[1])
        structured_lines = []
        current_line = [raw_boxes[0]]
        
        for box in raw_boxes[1:]:
            if abs(box[1] - current_line[-1][1]) < row_threshold:
                current_line.append(box)
            else:
                structured_lines.append(sorted(current_line, key=lambda b: b[0]))
                current_line = [box]
        structured_lines.append(sorted(current_line, key=lambda b: b[0]))
        
        return structured_lines

    def prepare_crop_for_model(self, cropped_gray):
        _, cell_thresh = cv2.threshold(cropped_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        resized = cv2.resize(cell_thresh, (self.input_width, self.input_height))
        normalized = resized.astype("float32") / 255.0
        return normalized

    def transcribe_uploaded_file(self, img_path):
        original_frame, gray_img, thresh_img = self.preprocess_uploaded_image(img_path)
        structured_lines = self.segment_and_sort_cells(thresh_img)
        
        final_paragraph = []
        img_h, img_w = gray_img.shape[:2]
        print(f"\n[INFO] Identified {len(structured_lines)} lines of text. Segmenting individual characters...")

        for idx, line in enumerate(structured_lines):
            line_text = ""
            for i in range(len(line)):
                x, y, w, h = line[i]
                
                # Apply balanced padding around the isolated characters
                pad_w = int(w * 0.15)
                pad_h = int(h * 0.10)
                
                x1 = max(0, x - pad_w)
                y1 = max(0, y - pad_h)
                x2 = min(img_w, x + w + pad_w)
                y2 = min(img_h, y + h + pad_h)
                
                # Draw green feedback squares
                cv2.rectangle(original_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                cropped_cell = gray_img[y1:y2, x1:x2]
                model_ready_tensor = self.prepare_crop_for_model(cropped_cell)
                
                tensor_img = torch.from_numpy(model_ready_tensor).unsqueeze(0).unsqueeze(0).to(self.device).float()
                
                with torch.no_grad():
                    outputs = self.model(tensor_img)
                    _, predicted_idx = torch.max(outputs, 1)
                
                char = self.labels.get(predicted_idx.item(), "?")
                line_text += char
                
                # Spacing gap divider logic
                if i < len(line) - 1:
                    next_x = line[i+1][0]
                    space_gap = next_x - (x + w)
                    if space_gap > (w * 1.5):
                        line_text += " "
            
            print(f"  -> Row {idx + 1}: {line_text}")
            final_paragraph.append(line_text)
            
        output_name = "transcription_visualized.jpg"
        cv2.imwrite(output_name, original_frame)
        print(f"\n[INFO] Layout blueprint saved locally to: {output_name}")
        
        cv2.imshow("Processed Output Blueprint (Press any key to close)", cv2.resize(original_frame, (900, 650)))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        return "\n".join(final_paragraph)


# --- 3. APPLICATION INITIALIZATION ---
if __name__ == "__main__":
    WEIGHTS = "/Users/mohanaarora/Desktop/brallie/braille_model.pth"
    MY_LABELS = {i: chr(97 + i) for i in range(26)}
    
    print("\n" + "="*80)
    print("                 PRECISION BRAILLE SEGMENTATION SYSTEM")
    print("="*80)
    
    SELECTED_FILE = input("Please paste or type the absolute path of your Braille image file:\n>>> ").strip()
    SELECTED_FILE = SELECTED_FILE.replace("'", "").replace('"', '')

    if SELECTED_FILE and os.path.exists(SELECTED_FILE):
        transcriber = BrailleImageUploaderTranscriber(weights_path=WEIGHTS, num_classes=26, labels_dict=MY_LABELS)
        result = transcriber.transcribe_uploaded_file(SELECTED_FILE)
        print("\nFINAL TRANSLATED OUTPUT:\n" + result + "\n" + "="*80)
    else:
        print(f"\n[ERROR] Path invalid: '{SELECTED_FILE}'")