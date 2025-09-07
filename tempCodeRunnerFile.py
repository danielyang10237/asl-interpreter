alize the Pose Detector and Hand Detector
# pose_detector = PoseDetector()
# hand_detector = HandDetector(detectionCon=0.8, maxHands=2)

# # Open the webcam
# cap = cv2.VideoCapture(0)

# while True:
#     success, img = cap.read()
#     if not success:
#         break

#     # Detect pose
#     img = pose_detector.findPose(img)
#     pose_lmList = pose_detector.findPosition(img, draw=False)

#     # Detect hands
#     hands, img = hand_detector.findHands(img)

#     # Process pose landmarks
#     if pose_lmList:
#         print("Pose landmarks:", pose_lmList[0])  # Example: First landmark of the pose

#     # Process hand landmarks
#     if hands:
#         for hand in hands:
#             lmList = hand["lmList"]  # List of 21 hand landmarks
#             bbox = hand["bbox"]      # Bounding box [x, y, w, h]
#             center = hand["center"]  # Center of the hand [x, y]
#             handType = hand["type"]  # 'Left' or 'Right'

#             print(f"{handType} Hand Landmarks:", lmList)
#             print(f"Bounding Box:", bbox)
#             print(f"Center Point:", center)

#     # Display the result
#     cv2.imshow("Pose and Hand Detection", img)

#     # Break the loop on 'q'
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()