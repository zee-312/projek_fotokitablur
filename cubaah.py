# foto_blur_app.py
import os

import cv2
import numpy as np
import pygame
import mediapipe as mp

mp_hands = mp.solutions.hands

# --- 1. INISIALISASI AUDIO (PYGAME) ---
audio_loaded = False
try:
    pygame.mixer.init()
    AUDIO_FILE = os.path.join(os.path.dirname(__file__), "lagu.mp3")
    pygame.mixer.music.load(AUDIO_FILE)
    audio_loaded = True
except Exception as e:
    print(f"[Peringatan] Gagal memuat audio: {e}. Program tetap berjalan tanpa suara.")
    audio_loaded = False

# --- 2. INISIALISASI MEDIAPIPE ---
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# --- 3. PARAMETER EFEK VISUAL & STATE ---
is_triggered = False
blur_intensity = 0.0
BLUR_SPEED = 0.12
MAX_KERNEL_SIZE = 51
PEACE_DETECT_FRAMES = 4
PEACE_RELEASE_FRAMES = 7


def is_peace_sign(hand_landmarks):
    """Deteksi peace sign yang lebih toleran dan stabil."""
    landmarks = hand_landmarks.landmark

    index_tip = landmarks[8]
    index_pip = landmarks[6]
    middle_tip = landmarks[12]
    middle_pip = landmarks[10]
    ring_tip = landmarks[16]
    ring_pip = landmarks[14]
    pinky_tip = landmarks[20]
    pinky_pip = landmarks[18]
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    thumb_mcp = landmarks[2]

    index_extended = index_tip.y < index_pip.y
    middle_extended = middle_tip.y < middle_pip.y
    ring_closed = ring_tip.y > ring_pip.y + 0.02
    pinky_closed = pinky_tip.y > pinky_pip.y + 0.02
    thumb_ok = thumb_tip.x < thumb_mcp.x + 0.18 and thumb_tip.y > thumb_ip.y - 0.05
    spread_ok = abs(index_tip.x - pinky_tip.x) > 0.10

    # lebih aman: telunjuk dan tengah harus naik, sedangkan ring + kelingking turun
    return index_extended and middle_extended and ring_closed and pinky_closed and thumb_ok and spread_ok


def is_camera_frame_gesture(landmarks_list):
    """Trigger bila ada satu tangan yang membentuk peace sign."""
    if not landmarks_list:
        return False

    for hand_landmarks in landmarks_list:
        if is_peace_sign(hand_landmarks):
            return True
    return False

# --- 4. MAIN LOOP ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[Error] Kamera tidak dapat dibuka. Pastikan webcam terhubung dan tidak dipakai aplikasi lain.")
    raise SystemExit

print("Aplikasi berjalan. Tekan 'q' untuk keluar.")

trigger_counter = 0
release_counter = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    gesture_detected = False
    if results.multi_hand_landmarks:
        gesture_detected = is_camera_frame_gesture(results.multi_hand_landmarks)

        for hand_lms in results.multi_hand_landmarks:
            for idx, landmark in enumerate(hand_lms.landmark):
                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])
                cv2.circle(frame, (x, y), 3, (0, 255, 255), -1)

            connections = mp_hands.HAND_CONNECTIONS
            for start_idx, end_idx in connections:
                start = hand_lms.landmark[start_idx]
                end = hand_lms.landmark[end_idx]
                start_pt = (int(start.x * frame.shape[1]), int(start.y * frame.shape[0]))
                end_pt = (int(end.x * frame.shape[1]), int(end.y * frame.shape[0]))
                cv2.line(frame, start_pt, end_pt, (255, 0, 255), 2)

    if gesture_detected:
        trigger_counter += 1
        release_counter = 0
    else:
        trigger_counter = max(0, trigger_counter - 1)
        release_counter += 1

    if trigger_counter >= PEACE_DETECT_FRAMES:
        is_triggered = True
    if is_triggered and release_counter >= PEACE_RELEASE_FRAMES:
        is_triggered = False

    if is_triggered:
        if audio_loaded and not pygame.mixer.music.get_busy():
            pygame.mixer.music.play(-1)
        blur_intensity = 1.0
    else:
        if audio_loaded and pygame.mixer.music.get_busy():
            pygame.mixer.music.stop()
        blur_intensity = 0.0

    display_frame = frame.copy()
    if blur_intensity > 0.01:
        k_size = MAX_KERNEL_SIZE
        blurred_layer = cv2.GaussianBlur(frame, (k_size, k_size), 0)
        display_frame = cv2.addWeighted(frame, 1.0 - blur_intensity, blurred_layer, blur_intensity, 0)

    cv2.imshow("Foto Kita Blur Experience", display_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

if audio_loaded:
    pygame.mixer.music.stop()
cap.release()
cv2.destroyAllWindows()