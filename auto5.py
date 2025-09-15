import cv2
import face_recognition
import os
import numpy as np
from datetime import datetime
from PIL import Image

# ========== SESSION SETUP ==========
recordings_dir = "recordings"
os.makedirs(recordings_dir, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
session_folder = os.path.join(recordings_dir, f"recording_{timestamp}")
os.makedirs(session_folder)

session_dataset = os.path.join(session_folder, "dataset")
os.makedirs(session_dataset)

# ========== INITIALIZE VIDEO ==========
video = cv2.VideoCapture(1)  # Use 0 or 1 depending on your webcam
if not video.isOpened():
    print("Error: Could not open video device")
    exit()

frame_width = 1280  # Set your desired resolution here
frame_height = 720
video.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
video.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
output_video_path = os.path.join(session_folder, "recording.mp4")
out_video = cv2.VideoWriter(output_video_path, fourcc, 20.0, (frame_width, frame_height))

# ========== WINDOW SETUP ==========
window_name = "Real-Time Face Recognition (Session Isolated)"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
is_fullscreen = False  # Toggle state

# ========== SESSION VARIABLES ==========
known_encodings = []
known_names = []
collected_counts = {}
images_per_person = 20

print(f"🔵 New session started: {session_folder}")
print("🔴 Press ESC to stop recording.")
print("🔁 Press 'f' to toggle fullscreen.\n")

# ========== MAIN LOOP ==========
while True:
    ret, frame = video.read()
    if not ret or frame is None:
        print("⚠️ Failed to grab frame")
        continue

    # Ensure frame format is valid
    if frame.dtype != np.uint8:
        frame = frame.astype(np.uint8)
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.ndim == 3 and frame.shape[2] != 3:
        print(f"⚠️ Unexpected channels: {frame.shape[2]}, skipping frame")
        continue

    # Convert for face_recognition
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    try:
        pil_image = Image.fromarray(rgb_frame).convert("RGB")
        rgb_frame = np.array(pil_image, dtype=np.uint8)
    except Exception as e:
        print(f"⚠️ PIL conversion failed: {e}")
        continue

    # Face detection
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    live_persons_count = len(face_locations)

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        name = "Unknown"

        # Compare only with session faces
        if known_encodings:
            distances = face_recognition.face_distance(known_encodings, face_encoding)
            best_match_index = np.argmin(distances)
            if distances[best_match_index] < 0.55:
                name = known_names[best_match_index]

        if name == "Unknown":
            new_person_id = len(set(known_names)) + 1
            name = f"person_{new_person_id:02d}"
            known_names.append(name)
            known_encodings.append(face_encoding)
            person_folder = os.path.join(session_dataset, name)
            os.makedirs(person_folder, exist_ok=True)
            collected_counts[name] = 0

        # Save face image
        if collected_counts.get(name, 0) < images_per_person:
            face_image = frame[top:bottom, left:right]
            if face_image.size != 0:
                img_path = os.path.join(person_folder, f"{collected_counts[name]+1}.jpg")
                cv2.imwrite(img_path, face_image)
                collected_counts[name] += 1

        # Draw rectangle and label
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    # Overlay info
    cv2.putText(frame, f"Live Persons: {live_persons_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(frame, f"Total Visitors: {len(set(known_names))}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    # Timestamp
    timestamp_display = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    cv2.putText(frame, timestamp_display, (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Show window
    cv2.imshow(window_name, frame)
    out_video.write(frame)

    # Key handling
    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        break
    elif key == ord('f'):  # Toggle fullscreen
        if is_fullscreen:
            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
        else:
            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        is_fullscreen = not is_fullscreen

# ========== CLEANUP ==========
video.release()
out_video.release()
cv2.destroyAllWindows()

print("\n✅ Session ended.")
print(f"📁 Video saved at: {output_video_path}")
print(f"📁 Dataset saved at: {session_dataset}")
