import numpy as np
import cv2
from cvzone.PoseModule import PoseDetector
from cvzone.HandTrackingModule import HandDetector

pose_detector = PoseDetector()
hand_detector = HandDetector(detectionCon=0.8, maxHands=2)

# Define the Pose landmark indices you want
POSE_IDX = [2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 23, 24]
NUM_POSE = len(POSE_IDX)             # How many pose landmarks we keep
NUM_HAND = 21                        # Each hand has 21 landmarks
NUM_COORDS = 2                       # (x, y) per landmark

test_data = np.load('video_metadata/test_data.npy', allow_pickle=True)
train_data = np.load('video_metadata/train_data.npy', allow_pickle=True)
val_data = np.load('video_metadata/val_data.npy', allow_pickle=True)

def numerize_data(data):
    """
    data: list/array of (video_name, frame_count, frame_start, frame_end)
    new_data: list that will be populated with the processed coordinates
    """
    new_data = []

    root_url = 'data/videos/'

    for video_idx, (video_name, frame_count, frame_start, frame_end) in enumerate(data):
        frame_count = int(frame_count)
        frame_start = int(frame_start)
        frame_end = int(frame_end)

        video_path = video_name
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print(f"Unable to open video file: {video_path}")
            raise ValueError("Unable to open video file", video_path)

        # Move the capture to the start frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_start)

        if frame_end == -1:
            frame_end = frame_count

        frames_landmarks = []  # will be a list of per-frame 2D arrays

        for frame_num in range(frame_start, frame_end + 1):
            success, img = cap.read()
            if not success:
                # If we fail to read, break (or pad the rest if you want)
                break

            # Detect pose
            img = pose_detector.findPose(img, draw=False)
            pose_lmList, _ = pose_detector.findPosition(img, draw=False)  # returns (list of landmarks), bboxInfo

            # Detect hands
            hands, img = hand_detector.findHands(img, draw=False)

            #-------------------------------------------------------------
            # Build a 2D matrix of shape (NUM_POSE + 2*NUM_HAND, 2)
            #   First part: pose (NUM_POSE x 2)
            #   Second part: left hand (21 x 2)
            #   Third part: right hand (21 x 2)
            #-------------------------------------------------------------
            total_keypoints = NUM_POSE + 2 * NUM_HAND
            frame_matrix = np.zeros((total_keypoints, NUM_COORDS), dtype=np.float32)

            # ============= Pose Landmarks =============
            # Each pose landmark in pose_lmList is in the form: [id, x, y].
            # We only keep indices in POSE_IDX. If missing => zeros remain.
            if len(pose_lmList) > 0:
                # Create a dict for quick index lookup
                idx_map = {lm[0]: (lm[1], lm[2]) for lm in pose_lmList}
                for i, pid in enumerate(POSE_IDX):
                    if pid in idx_map:
                        x_val, y_val = idx_map[pid]
                        frame_matrix[i, 0] = x_val
                        frame_matrix[i, 1] = y_val
                    # else keep zero if not found
            # else no pose => remains all zeros

            # ============= Hand Landmarks =============
            # For the hands, we store 21 points for left, then 21 points for right.
            # Each hand landmark is [x, y].
            # Indices for the hands in the final matrix:
            #  left hand => row indices [NUM_POSE : NUM_POSE+21)
            #  right hand => row indices [NUM_POSE+21 : NUM_POSE+42)

            left_start = NUM_POSE
            left_end   = NUM_POSE + NUM_HAND
            right_start= NUM_POSE + NUM_HAND
            right_end  = NUM_POSE + 2 * NUM_HAND

            if hands:
                for hand_info in hands:
                    lmList = hand_info["lmList"]  # list of 21 landmarks => each is [x, y]
                    handType = hand_info["type"]  # 'Left' or 'Right'

                    # If it's the left hand
                    if handType == "Left":
                        for i_lm, (x_h, y_h, z_h) in enumerate(lmList):
                            frame_matrix[left_start + i_lm, 0] = x_h
                            frame_matrix[left_start + i_lm, 1] = y_h

                    # If it's the right hand
                    else:
                        for i_lm, (x_h, y_h, z_h) in enumerate(lmList):
                            frame_matrix[right_start + i_lm, 0] = x_h
                            frame_matrix[right_start + i_lm, 1] = y_h

            #-------------------------------------------------------------
            # frame_matrix is a 2D array shape (NUM_POSE + 2*NUM_HAND, 2)
            #-------------------------------------------------------------
            frames_landmarks.append(frame_matrix)

        # Done reading the video
        cap.release()

        # frames_landmarks is a list of length: (frame_end - frame_start + 1)
        # Each element is shape ( total_keypoints, 2 ).

        print(f"Video {video_idx}: {video_name} => {len(frames_landmarks)} frames")

        # Convert to a 3D numpy array:
        # shape = (num_frames, total_keypoints, 2)
        frames_landmarks = np.stack(frames_landmarks, axis=0)

        # Finally, append this 3D array to new_data
        # so new_data[i] is shape (num_frames, total_keypoints, 2)
        new_data.append(frames_landmarks)
    
    return new_data

    

dest_folder = 'video_coords/'
train_data_cords = numerize_data(train_data)
assert len(train_data_cords) == len(train_data)

np.save(dest_folder + 'train_coords.npy', train_data_cords)

test_data_cords = numerize_data(test_data)
assert len(test_data_cords) == len(test_data)
np.save(dest_folder + 'test_coords.npy', test_data_cords)
val_data_cords = numerize_data(val_data)
assert len(val_data_cords) == len(val_data)
np.save(dest_folder + 'val_coords.npy', val_data_cords)
