import cv2
import os


VIDEO_URL= "https://commondatastorage.googleapis.com/gtv-videos-bucket/sample/ElephantsDream.mp4"

cap = cv2.VideoCapture(VIDEO_URL)

if not cap.isOpened():
    print("Unable to open url....")
    exit()



frame_count = 0
frames_dir = r"<ADD_DIR_URL_TO_STORE_FRAMES>"

if not os.path.exists(frames_dir):
    os.makedirs(frames_dir)

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to Fetch Frame....")
        break

    cv2.imshow('Playback',frame)
    if frame_count < 200:
        frame_filename = os.path.join(frames_dir,f"frame_{frame_count:04d}.jpg")
        frame = cv2.imwrite(frame_filename,frame)
        print(f"saved {frame_filename}")
        frame_count += 1

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Stream released and window closed...")