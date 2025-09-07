import os
import shutil
import numpy as np

path = 'video_metadata/'
destination_folder = 'video_finder/'

# prompt the user for a word
word = input("Enter a word: ")

# clear the destination folder
for file in os.listdir(destination_folder):
    os.remove(destination_folder + file)

# check if word exists in path directory
if word in os.listdir(path):
    # load first numpy file in train
    for file in os.listdir(path + word + '/train'):
        data = np.load(path + word + '/train/' + file, allow_pickle=True)
        video_path = data[0]
        # move video to destination folder
        shutil.copy(video_path, destination_folder + word + '_train.mp4')
        break