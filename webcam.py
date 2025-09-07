import cv2
import time
import torch
import numpy as np
import json
from collections import deque
from cvzone.PoseModule import PoseDetector
from cvzone.HandTrackingModule import HandDetector
import torch.nn as nn

# 1) MODEL DEFINITION
class TransformerClassifier(nn.Module):
    def __init__(self, d_model=128, nhead=4, num_layers=3, num_classes=350):
        super(TransformerClassifier, self).__init__()
        # Input layer to map 168 -> d_model
        self.input_layer = nn.Linear(168, d_model)

        # Positional encoding as a learnable parameter for up to 500 frames
        self.positional_encoding = nn.Parameter(torch.zeros(500, d_model))

        # Standard Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Classification head
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        """
        x: [batch_size, seq_len, 168]
        """
        batch_size, seq_len, _ = x.size()           # [B, T, 168]
        x = self.input_layer(x)                     # [B, T, d_model]

        # Add positional encoding (broadcast up to seq_len)
        x = x + self.positional_encoding[:seq_len, :]

        # Transformer wants [seq_len, batch_size, d_model], so swap axes
        x = x.transpose(0, 1)                       # [T, B, d_model]

        # Pass through the Transformer
        x = self.transformer_encoder(x)             # [T, B, d_model]

        # Pool across time (mean-pool) -> [B, d_model]
        x = x.mean(dim=0)

        # Final classification
        x = self.fc(x)                              # [B, num_classes]
        return x

# 2) LOAD MODEL
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = TransformerClassifier(d_model=128, nhead=4, num_layers=3, num_classes=350).to(device)
model.load_state_dict(torch.load('vision.pth'))
model.eval()

# 3) LOAD idx2word
with open('idx_to_word.json', 'r') as f:
    idx2word = json.load(f)

# 4) INIT DETECTORS

pose_detector = PoseDetector()
hand_detector = HandDetector(detectionCon=0.8, maxHands=2)

# 5) WEBCAM SETUP
cap = cv2.VideoCapture(0)

# We'll store frames in the deque as tuples: (timestamp, flattened_vector)
frames = deque()

# Time-based logic
last_inference_time = time.time()
INFERENCE_INTERVAL = 0.5  # every 0.5 seconds
WINDOW_DURATION = 3.0     # 3 seconds for our sliding window

# Pose/Hand indexing
POSE_IDX = [2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 23, 24]
NUM_POSE = len(POSE_IDX)   # number of pose landmarks to keep
NUM_HAND = 21              # each hand has 21 landmarks
NUM_COORDS = 3             # (x, y, z)

# Calculate how many total points we expect each frame to have
total_keypoints = NUM_POSE + 2 * NUM_HAND  # pose + left hand + right hand

confidence_threshold = 0.01  # adjust as needed

# List of connections between hand landmarks for drawing the finger lines
# This list assumes a Mediapipe-like hand indexing:
# 0: Wrist, 1–4: Thumb, 5–8: Index, 9–12: Middle, 13–16: Ring, 17–20: Pinky
HAND_CONNECTIONS = [
    (0,1), (1,2), (2,3), (3,4),    # Thumb
    (0,5), (5,6), (6,7), (7,8),    # Index
    (5,9), (9,10), (10,11), (11,12),  # Middle
    (9,13), (13,14), (14,15), (15,16),# Ring
    (13,17), (17,18), (18,19), (19,20)# Pinky
]

while True:
    success, img = cap.read()
    if not success:
        break

    current_time = time.time()
    
    # ------------------- Pose detection -------------------
    img = pose_detector.findPose(img, draw=False)
    pose_lmList, _ = pose_detector.findPosition(img, draw=False)

    # ------------------- Hand detection -------------------
    hands, img = hand_detector.findHands(img, draw=False)

    # Build a matrix [total_keypoints, 3] = [ (x,y,z) for each point ]
    frame_matrix = np.zeros((total_keypoints, NUM_COORDS), dtype=np.float32)

    # --- Fill POSE keypoints ---
    if len(pose_lmList) > 0:
        for i, pid in enumerate(POSE_IDX):
            if pid < len(pose_lmList):
                x, y, z = pose_lmList[pid]
                frame_matrix[i, 0] = x
                frame_matrix[i, 1] = y
                frame_matrix[i, 2] = z

    # --- Fill HAND keypoints ---
    left_start  = NUM_POSE
    right_start = NUM_POSE + NUM_HAND

    if hands:
        for hand_info in hands:
            lmList = hand_info["lmList"]  # each item: [x_h, y_h, z_h]
            handType = hand_info["type"]  # "Left" or "Right"

            if handType == "Left":
                for i_lm, (x_h, y_h, z_h) in enumerate(lmList):
                    frame_matrix[left_start + i_lm, 0] = x_h
                    frame_matrix[left_start + i_lm, 1] = y_h
                    frame_matrix[left_start + i_lm, 2] = z_h
            else:  # "Right"
                for i_lm, (x_h, y_h, z_h) in enumerate(lmList):
                    frame_matrix[right_start + i_lm, 0] = x_h
                    frame_matrix[right_start + i_lm, 1] = y_h
                    frame_matrix[right_start + i_lm, 2] = z_h

    # Flatten for model input
    flattened_vector = frame_matrix.flatten()  # shape => (3 * total_keypoints,)

    # ------------------- UPDATE DEQUE -------------------
    # Append (timestamp, data)
    frames.append((current_time, flattened_vector))

    # Pop from the left any frame older than WINDOW_DURATION
    while frames and (current_time - frames[0][0] > WINDOW_DURATION):
        frames.popleft()

    # ------------------- INFERENCE LOGIC -------------------
    if (current_time - last_inference_time) >= INFERENCE_INTERVAL:
        last_inference_time = current_time  # reset timer

        # Only run if we have ~3s of data
        if frames and (frames[-1][0] - frames[0][0]) >= (WINDOW_DURATION - 0.01):
            sequence_data = [f[1] for f in frames]  # list of flattened_vectors
            input_tensor = torch.tensor(sequence_data).unsqueeze(0).to(device)  # [1, seq_len, features]

            with torch.no_grad():
                output = model(input_tensor)   # [1, num_classes]
                # Convert logits to probabilities
                probs = torch.softmax(output, dim=1)  # [1, num_classes]
                top_prob, top_idx = torch.max(probs, dim=1)

            # If confidence is high, display it
            # if top_prob.item() >= confidence_threshold:
            predicted_class = top_idx.item()
            print(f"Predicted: {idx2word[str(predicted_class)]} (conf: {top_prob.item():.2f})")
            cv2.putText(
                img,
                f"Pred: {idx2word[str(predicted_class)]} (conf: {top_prob.item():.2f})",
                (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

    # ------------------- DRAW LANDMARKS ON FRAME -------------------
    # Pose landmarks
    if pose_lmList:
        for x, y, z in pose_lmList:
            cv2.circle(img, (int(x), int(y)), 5, (255, 0, 0), thickness=-1)

    # Hand landmarks
    if hands:
        for hand in hands:
            lmList = hand["lmList"]  # [[x,y,z], ..., [x,y,z]]
            bbox = hand["bbox"]      # [x, y, w, h]
            center = hand["center"]  # [cx, cy]
            handType = hand["type"]  # 'Left' or 'Right'

            # Choose color based on hand type
            if handType == "Left":
                color = (0, 255, 0)  # Green
            else:
                color = (0, 0, 255)  # Red

            # 1) Draw each landmark
            for (x_h, y_h, z_h) in lmList:
                cv2.circle(img, (int(x_h), int(y_h)), 5, color, thickness=-1)

            # 2) Draw the connecting lines (fingers)
            for connection in HAND_CONNECTIONS:
                # connection is a tuple like (start_idx, end_idx)
                start_idx, end_idx = connection
                if start_idx < len(lmList) and end_idx < len(lmList):
                    x1, y1, _ = lmList[start_idx]
                    x2, y2, _ = lmList[end_idx]
                    cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

            # (Optional) Draw bounding box
            x_box, y_box, w_box, h_box = bbox
            cv2.rectangle(img, (x_box, y_box), (x_box + w_box, y_box + h_box), color, 2)

            # (Optional) Draw center point
            cx, cy = center
            cv2.circle(img, (cx, cy), 6, color, thickness=-1)

    # ------------------- SHOW IMAGE -------------------
    cv2.imshow("Pose and Hand Detection", img)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
