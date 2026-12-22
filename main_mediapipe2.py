import atexit
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import wave

import cv2
import serial
from serial.tools import list_ports
import numpy as np
from scipy.spatial import distance
import mediapipe as mp
import torch
import time

THRES_TIDUR = 2.0
THRES_NGANTUK = 0.8
THRES_EAR = 0.23

WINDOW_NAME = "Deteksi Ngantuk Pengemudi Mobil"
TRACKBAR_KONTRAS = "Kontras x100"
TRACKBAR_CERAH = "Cerah +100"

LEFT_EYE_COORDINATE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_COORDINATE = [362, 385, 387, 263, 373, 380]

class Alarm:
    """Bunyi lewat speaker laptop selama status TIDUR."""

    def __init__(self):
        self.proses = None
        self.player = shutil.which("paplay") or shutil.which("aplay")
        if not self.player:
            print("[INFO] paplay/aplay tidak ditemukan, tidak ada suara.")
        fd, self.file = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        with wave.open(self.file, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(8000)
            f.writeframes(b"".join(
                struct.pack("<h", int(28000 * math.sin(2 * math.pi * 1000 * i / 8000)))
                for i in range(8000 * 3)))
        atexit.register(self.hapus)

    def atur(self, nyala):
        if nyala:
            if self.player and (self.proses is None or self.proses.poll() is not None):
                self.proses = subprocess.Popen([self.player, self.file])
        elif self.proses is not None:
            if self.proses.poll() is None:
                self.proses.terminate()
            self.proses.wait()
            self.proses = None

    def hapus(self):
        self.atur(False)
        if os.path.exists(self.file):
            os.remove(self.file)


def cari_arduino():
    port = sys.argv[1] if len(sys.argv) > 1 else None
    if port is None:
        for p in list_ports.comports():
            if "ttyUSB" in p.device or "ttyACM" in p.device:
                port = p.device
                break
    if port is None:
        print("[INFO] Arduino tidak ditemukan, jalan tanpa buzzer.")
        return None
    try:
        s = serial.Serial(port, 9600, timeout=0, write_timeout=0.2)
        time.sleep(2)  # Arduino reset saat port dibuka
        print(f"[INFO] Arduino terhubung di {port}")
        return s
    except serial.SerialException as e:
        print(f"[INFO] Gagal buka {port}: {e}\n[INFO] Jalan tanpa buzzer.")
        return None


def select_device():
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print(f"[INFO] Running on device: {device.upper()}")
    return device

def calculate_ear(eye_points):
    point_a = distance.euclidean(eye_points[1], eye_points[5])
    point_b = distance.euclidean(eye_points[2], eye_points[4])
    point_c = distance.euclidean(eye_points[0], eye_points[3])
    if point_c == 0:
        return 0.0
    return (point_a + point_b) / (2.0 * point_c)

def draw_eye_contours(frame, eye_points, color):
    pts = np.array(eye_points, dtype=np.int32)
    cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)

def draw_face_box(frame, landmarks, w, h, color, pad=10):
    xs = [p.x * w for p in landmarks]
    ys = [p.y * h for p in landmarks]
    x1 = max(int(min(xs)) - pad, 0)
    y1 = max(int(min(ys)) - pad, 0)
    x2 = min(int(max(xs)) + pad, w - 1)
    y2 = min(int(max(ys)) + pad, h - 1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    return x1, y1

def eye_pts(landmarks, idx, w, h):
    return [(landmarks[i].x * w, landmarks[i].y * h) for i in idx]

def setup_controls():
    cv2.namedWindow(WINDOW_NAME)
    cv2.createTrackbar(TRACKBAR_KONTRAS, WINDOW_NAME, 100, 300, lambda _: None)
    cv2.createTrackbar(TRACKBAR_CERAH, WINDOW_NAME, 100, 200, lambda _: None)

def adjust_frame(frame):
    alpha = cv2.getTrackbarPos(TRACKBAR_KONTRAS, WINDOW_NAME) / 100.0
    beta = cv2.getTrackbarPos(TRACKBAR_CERAH, WINDOW_NAME) - 100
    # addWeighted memotong hasil ke 0-255
    return cv2.addWeighted(frame, alpha, frame, 0, beta)

def run_drowsiness_detector(camera_index=0):
    device = select_device()
    arduino = cari_arduino()
    alarm = Alarm()
    terakhir_kirim = 0.0
    face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=5,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(camera_index)
    closed_start_times = {}
    setup_controls()

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        frame = adjust_frame(frame)
        h, w = frame.shape[:2]
        result = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        now = time.monotonic()
        faces = result.multi_face_landmarks or []
        active_face_ids = set()
        kode = 0  # 0 = bangun, 1 = ngantuk, 2 = tidur

        for idx, face in enumerate(faces):
            active_face_ids.add(idx)

            landmarks = face.landmark
            left = eye_pts(landmarks, LEFT_EYE_COORDINATE, w, h)
            right = eye_pts(landmarks, RIGHT_EYE_COORDINATE, w, h)
            ear = (calculate_ear(left) + calculate_ear(right)) / 2.0

            if ear < THRES_EAR:
                closed_start_times.setdefault(idx, now)
                dur = now - closed_start_times[idx]
            else:
                closed_start_times.pop(idx, None)
                dur = 0.0

            if dur >= THRES_TIDUR:
                status, color = "TIDUR", (0, 0, 255)
                kode = 2
            elif dur >= THRES_NGANTUK:
                status, color = "NGANTUK", (0, 165, 255)
                kode = max(kode, 1)
            else:
                status, color = "BANGUN", (0, 255, 0)

            draw_eye_contours(frame, left, color)
            draw_eye_contours(frame, right, color)

            x1, y1 = draw_face_box(frame, landmarks, w, h, color)
            cv2.putText(frame, f"Wajah #{idx+1}: {status} - EAR:{ear:.2f}", (x1, max(10, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        for old_id in list(closed_start_times):
            if old_id not in active_face_ids:
                closed_start_times.pop(old_id)

        alarm.atur(kode == 2)
        if arduino and now - terakhir_kirim > 0.2:
            try:
                arduino.write(str(kode).encode())
            except serial.SerialException as e:
                print(f"[INFO] Arduino terputus: {e}")
                arduino = None
            terakhir_kirim = now

        cv2.imshow(WINDOW_NAME, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    alarm.atur(False)
    if arduino:
        try:
            arduino.write(b"0")
            arduino.close()
        except serial.SerialException:
            pass
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_drowsiness_detector(camera_index=0)