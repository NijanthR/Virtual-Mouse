import cv2
import mediapipe as mp
import pyautogui
import math
import time
import gradio as gr
import threading

# =========================
# GLOBAL FLAGS
# =========================
running = False

# =========================
# MOUSE SETTINGS (FAST)
# =========================
SCREEN_W, SCREEN_H = pyautogui.size()
pyautogui.FAILSAFE = False

SCALE = 1.0        # 🔥 speed (increase if needed)
SMOOTHING = 0.5    # 🔥 responsiveness
DEAD_ZONE = 3      # 🔥 detect small moves

prev_x, prev_y = SCREEN_W // 2, SCREEN_H // 2
last_click_time = 0

# =========================
# MEDIAPIPE SETUP
# =========================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8
)
mp_draw = mp.solutions.drawing_utils

# =========================
# FIST DETECTION
# =========================
def is_fist(lm):
    if lm[8].y < lm[6].y: return False
    if lm[12].y < lm[10].y: return False
    if lm[16].y < lm[14].y: return False
    if lm[20].y < lm[18].y: return False
    return True

# =========================
# CAMERA LOOP
# =========================
def camera_loop():
    global running, prev_x, prev_y, last_click_time

    cap = cv2.VideoCapture(0)

    while running:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]
            lm = hand.landmark

            if is_fist(lm):
                cv2.putText(frame, "FIST - MOUSE LOCKED",
                            (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 0, 255),
                            3)
            else:
                ix, iy = int(lm[8].x * w), int(lm[8].y * h)
                tx, ty = int(lm[4].x * w), int(lm[4].y * h)
                mx, my = int(lm[12].x * w), int(lm[12].y * h)

                target_x = int((ix / w) * SCREEN_W * SCALE)
                target_y = int((iy / h) * SCREEN_H * SCALE)

                dx, dy = target_x - prev_x, target_y - prev_y

                if abs(dx) > DEAD_ZONE or abs(dy) > DEAD_ZONE:
                    smooth_x = prev_x + dx * SMOOTHING
                    smooth_y = prev_y + dy * SMOOTHING
                    pyautogui.moveTo(smooth_x, smooth_y)
                    prev_x, prev_y = smooth_x, smooth_y

                # CLICK
                if math.hypot(ix - tx, iy - ty) < 25:
                    if time.time() - last_click_time > 0.8:
                        pyautogui.click()
                        last_click_time = time.time()

                # SCROLL
                if math.hypot(ix - mx, iy - my) < 30:
                    pyautogui.scroll(-40)

            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        cv2.imshow("Hand Gesture Mouse (ESC to exit)", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

# =========================
# GRADIO CONTROLS
# =========================
def start_camera():
    global running
    if not running:
        running = True
        threading.Thread(target=camera_loop).start()
    return "🟢 Camera Started"

def stop_camera():
    global running
    running = False
    return "🔴 Camera Stopped"

# =========================
# GRADIO UI
# =========================
with gr.Blocks() as app:
    gr.Markdown("## ✋ Hand Gesture Mouse Controller (Fast Mode)")
    gr.Markdown("""
    **Gestures**
    - 👉 Index finger → Move mouse  
    - 🤏 Thumb + Index → Click  
    - ✌️ Index + Middle → Scroll  
    - ✊ Fist → Stop mouse  
    """)

    status = gr.Textbox(label="Status", interactive=False)

    with gr.Row():
        start_btn = gr.Button("Start Camera")
        stop_btn = gr.Button("Stop Camera")

    start_btn.click(start_camera, outputs=status)
    stop_btn.click(stop_camera, outputs=status)

app.launch()
