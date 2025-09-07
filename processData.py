import json
import cv2
import numpy as np
import os

def read_data(filename):
    with open(filename, 'r') as file:
        data = json.load(file)

        base_path = 'data/videos/'

        for vid in data:
            video_label = vid["gloss"]

            for video_meta in vid["instances"]:
                video_metadata = []
                video_path = base_path + video_meta["video_id"] + '.mp4'
                video_metadata.append(video_path)
                
                video = cv2.VideoCapture(video_path)

                if not video.isOpened():
                    print(f"Unable to open video file: {video_path}")
                    continue

                frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
                video.release()
                video_metadata.append(frame_count)
                video_metadata.append(video_meta["frame_start"])
                video_metadata.append(video_meta["frame_end"])

                # check if video name folder exists in 'video_metadata' folder
                if not os.path.exists('video_metadata/' + video_label):
                    os.makedirs('video_metadata/' + video_label)
                    os.makedirs('video_metadata/' + video_label + '/train')
                    os.makedirs('video_metadata/' + video_label + '/test')
                    os.makedirs('video_metadata/' + video_label + '/val')

                if video_meta["split"] == "train":
                    np.save('video_metadata/' + video_label + '/train/' + video_meta["video_id"] + '.npy', video_metadata)
                elif video_meta["split"] == "test":
                    np.save('video_metadata/' + video_label + '/test/' + video_meta["video_id"] + '.npy', video_metadata)
                elif video_meta["split"] == "val":
                    np.save('video_metadata/' + video_label + '/val/' + video_meta["video_id"] + '.npy', video_metadata)

    return data

read_data('data/WLASL_v0.3.json')
