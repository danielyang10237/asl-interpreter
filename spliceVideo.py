from moviepy.video.io.VideoFileClip import VideoFileClip
import math
import os

def split_middle_moviepy(input_path, export_path, segment_length=5, discard=1):
    clip = VideoFileClip(input_path)
    total_duration = clip.duration
    num_segments = math.floor(total_duration / segment_length)

    word = input_path.split('.')[0]
    if not os.path.exists(export_path + word):
        os.makedirs(export_path + word)
    
    for i in range(num_segments):
        start_5sec = i * segment_length
        # Middle portion: discard first 1s and last 1s
        keep_start = start_5sec + discard
        keep_end   = start_5sec + segment_length - discard

        # If keep_end goes beyond total_duration, break or adjust
        if keep_end > total_duration:
            break
        
        subclip = clip.subclipped(keep_start, keep_end)
        subclip.write_videofile(export_path + word + "/" + f"segment_{i}.mp4")

split_middle_moviepy("a.mp4", "additional_data/", segment_length=5, discard=1)
split_middle_moviepy("adult.mp4", "additional_data/", segment_length=5, discard=1)
split_middle_moviepy("afternoon.mp4", "additional_data/", segment_length=5, discard=1)
split_middle_moviepy("all day.mp4", "additional_data/", segment_length=5, discard=1)
split_middle_moviepy("basketball.mp4", "additional_data/", segment_length=5, discard=1)
split_middle_moviepy("bath.mp4", "additional_data/", segment_length=5, discard=1)
split_middle_moviepy("breakfast.mp4", "additional_data/", segment_length=5, discard=1)
split_middle_moviepy("california.mp4", "additional_data/", segment_length=5, discard=1)
split_middle_moviepy("cook.mp4", "additional_data/", segment_length=5, discard=1)
split_middle_moviepy("for.mp4", "additional_data/", segment_length=5, discard=1)
split_middle_moviepy("i.mp4", "additional_data/", segment_length=5, discard=1)
split_middle_moviepy("in.mp4", "additional_data/", segment_length=5, discard=1)
split_middle_moviepy("like.mp4", "additional_data/", segment_length=5, discard=1)
split_middle_moviepy("need.mp4", "additional_data/", segment_length=5, discard=1)
split_middle_moviepy("play.mp4", "additional_data/", segment_length=5, discard=1)
split_middle_moviepy("restroom.mp4", "additional_data/", segment_length=5, discard=1)
split_middle_moviepy("school.mp4", "additional_data/", segment_length=5, discard=1)
split_middle_moviepy("will.mp4", "additional_data/", segment_length=5, discard=1)
split_middle_moviepy("you.mp4", "additional_data/", segment_length=5, discard=1)
