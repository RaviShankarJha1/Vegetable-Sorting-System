import cv2
import serial
import time
import threading
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
from ultralytics import YOLO

# ===== FIREBASE =====
import firebase_admin
from firebase_admin import firestore

import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description="Vegetable sorter dashboard")
parser.add_argument("--weights", type=Path, default=Path("best.pt"))
parser.add_argument("--firebase", action="store_true", help="Enable Firestore via Application Default Credentials")
args = parser.parse_args()
if not args.weights.is_file():
    parser.error(f"Missing local checkpoint: {args.weights}")
db = None
if args.firebase:
    firebase_admin.initialize_app()
    db = firestore.client()

model = YOLO(str(args.weights))
names = model.names

# ===== GLOBALS =====
cap = None
frame = None
running = False
ser = None
current_class = None
current_conf = 0

# ===== CAMERA THREAD =====
def camera_loop():
    global frame, running
    while running:
        ret, img = cap.read()
        if ret:
            frame = (img, time.monotonic())
        else:
            frame = None
            time.sleep(0.05)

# ===== FIREBASE LOG =====
def log_to_firebase(label, confidence):
    try:
        db.collection("logs").add({
            "label": label,
            "confidence": round(float(confidence), 3),
            "timestamp": firestore.SERVER_TIMESTAMP
        })
        log_status.config(text=f"Saved {label} ({confidence:.2f})")
    except Exception as exc:
        log_status.config(text=f"Log failed: {type(exc).__name__}")

# ===== SERIAL =====
def connect_serial(port):
    global ser
    if ser:
        ser.close()
    try:
        ser = serial.Serial(port, 115200, timeout=1, write_timeout=0.1)
        status_label.config(text=f"ESP Connected: {port}", fg="green")
    except serial.SerialException:
        ser = None
        status_label.config(text="No ESP Connected", fg="red")

# ===== CAMERA START =====
def start_camera():
    global cap, running
    if running:
        return
    cam_index = int(cam_var.get())
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        cap.release()
        cam_label.config(text="Camera unavailable")
        return
    running = True
    threading.Thread(target=camera_loop, daemon=True).start()
    update_frame()

# ===== MAIN LOOP =====
def update_frame():
    global frame, current_class, current_conf

    latest = frame
    if latest is None or time.monotonic() - latest[1] > 2:
        current_class = None
        update_bars({})
        cam_label.configure(image="", text="Waiting for camera")
    else:
        img = latest[0].copy()

        results = model(img, imgsz=640, conf=0.25, verbose=False)

        top_class, top_conf, top_box = None, 0, None
        class_conf = {name: 0 for name in names.values()}

        for r in results:
            if r.boxes:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    label = names[cls_id]

                    class_conf[label] = max(class_conf[label], conf)

                    if conf > top_conf:
                        top_conf = conf
                        top_class = label
                        top_box = list(map(int, box.xyxy[0]))

        current_class = top_class
        current_conf = top_conf

        # ===== DRAW =====
        if top_box:
            x1, y1, x2, y2 = top_box
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        if top_class:
            cv2.putText(img, f"{top_class} ({top_conf:.2f})",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 255, 0), 2)

        # ===== SERIAL SEND =====
        if ser and ser.is_open and top_class:
            try:
                ser.write(f"{top_class},{top_conf:.2f}\n".encode())
            except serial.SerialException:
                ser.close()
                status_label.config(text="Serial disconnected", fg="red")

        # ===== TKINTER DISPLAY =====
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (720, int(720 * img.shape[0] / img.shape[1])))
        imgtk = ImageTk.PhotoImage(Image.fromarray(rgb))
        cam_label.imgtk = imgtk
        cam_label.configure(image=imgtk)

        update_bars(class_conf)

    root.after(10, update_frame)

# ===== CONFIDENCE BARS =====
bars = {}

def update_bars(class_conf):
    for label in names.values():
        val = class_conf.get(label, 0)
        bars[label]["value"] = val * 100

# ===== BUTTONS =====
def log_current():
    if current_class and db is not None:
        log_to_firebase(current_class, current_conf)

def exit_app():
    global running
    running = False
    if cap:
        cap.release()
    if ser:
        ser.close()
    root.destroy()

# ===== UI =====
root = tk.Tk()
root.title("ISKCON AI Sorter")
root.geometry("1200x760")
root.protocol("WM_DELETE_WINDOW", exit_app)
bottom = tk.Frame(root)
bottom.pack(side="bottom", fill="x")
log_status = tk.Label(bottom, text="Firestore enabled" if db is not None else "Local preview")
log_status.pack(side="left", padx=12)


# LEFT: CAMERA
cam_label = tk.Label(root, text="Select a camera to start")
cam_label.pack(side="left", padx=10, pady=10)

# RIGHT PANEL
right = tk.Frame(root)
right.pack(side="right", fill="y")

# CAMERA SELECT
tk.Label(right, text="Camera").pack()
cam_var = tk.StringVar(value="0")
cam_menu = ttk.Combobox(right, textvariable=cam_var, values=["0","1","2"], state="readonly")
cam_menu.pack()

tk.Button(right, text="Start Camera", command=start_camera).pack(pady=5)

# SERIAL SELECT
tk.Label(right, text="COM Port").pack()
com_var = tk.StringVar()
com_menu = ttk.Combobox(right, textvariable=com_var,
                        values=["COM1","COM2","COM3","COM4","COM5"])
com_menu.pack()

tk.Button(right, text="Connect ESP",
          command=lambda: connect_serial(com_var.get())).pack(pady=5)

status_label = tk.Label(right, text="No ESP Connected", fg="red")
status_label.pack()

# CONFIDENCE BARS
bars_frame = tk.Frame(right)
bars_frame.pack(fill="both", expand=True)

for i, label in enumerate(names.values()):
    row, col = divmod(i, 2)
    tk.Label(bars_frame, text=label).grid(row=row * 2, column=col, sticky="w")
    pb = ttk.Progressbar(bars_frame, length=180)
    pb.grid(row=row * 2 + 1, column=col, padx=4)
    bars[label] = pb

tk.Button(bottom, text="Log detection", command=log_current,
          state="normal" if db is not None else "disabled").pack(side="left", padx=20, pady=10)
tk.Button(bottom, text="Exit", command=exit_app).pack(side="right", padx=20)
root.mainloop()
