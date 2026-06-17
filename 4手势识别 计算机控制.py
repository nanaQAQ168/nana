import cv2
import numpy as np
import pyautogui
import mediapipe as mp
from collections import deque

# 1. 初始化核心组件
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,  # 只检测1只手（避免干扰）
    min_detection_confidence=0.7,  # 检测置信度（可微调）
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils

# 摄像头初始化
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)
pyautogui.FAILSAFE = False

# 手势稳定队列（存储最近3帧的手势结果）
gesture_queue = deque(maxlen=3)
# 握拳检测阈值（可根据手型微调）
FIST_THRESHOLD = 0.15
# 上一次确认的手势（用于防止重复触发）
last_confirmed_gesture = None


# 2. 核心函数：基于mediapipe的手势识别
def recognize_gesture(hand_landmarks, frame_shape):
    h, w, _ = frame_shape
    landmarks = []
    for landmark in hand_landmarks.landmark:
        # 转换关键点坐标（相对坐标→像素坐标）
        x = int(landmark.x * w)
        y = int(landmark.y * h)
        landmarks.append((x, y))

        # 指尖关键点索引（0-手腕，4-拇指尖，8-食指尖，12-中指尖，16-无名指尖，20-小指尖）
    finger_tips = [4, 8, 12, 16, 20]
    finger_count = 0

    # 拇指判断（特殊：需与手掌中心比较）
    thumb_tip = landmarks[4]
    thumb_mcp = landmarks[2]  # 拇指掌指关节
    if thumb_tip[0] < thumb_mcp[0] - 20:  # 拇指张开（左右方向判断）
        finger_count += 1

        # 其他四指判断（指尖高于掌指关节则为张开）
    for tip_idx in finger_tips[1:]:
        tip = landmarks[tip_idx]
        mcp = landmarks[tip_idx - 2]  # 掌指关节
        if tip[1] < mcp[1] - 15:  # 指尖高于关节（上下方向判断）
            finger_count += 1

            # 握拳检测（所有指尖与手掌中心距离小于阈值）
    palm_center = np.mean([landmarks[9], landmarks[10], landmarks[11]], axis=0)  # 手掌中心（中间三个掌骨点）
    tip_distances = [np.linalg.norm(np.array(tip) - palm_center) for tip in [landmarks[i] for i in finger_tips]]
    if all(d < FIST_THRESHOLD * h for d in tip_distances):
        return "FIST"

    return str(finger_count)


# 3. 主循环：实时交互（优化版）
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # mediapipe需要RGB图像

    # 手部检测
    results = hands.process(rgb_frame)
    current_gesture = "0"  # 默认无手势

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # 绘制手部关键点（可视化）
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2)
            )
            # 识别当前手势
            current_gesture = recognize_gesture(hand_landmarks, frame.shape)

            # 手势稳定判断（连续3帧一致才确认）
    gesture_queue.append(current_gesture)
    if len(gesture_queue) == 3 and all(g == gesture_queue[0] for g in gesture_queue):
        confirmed_gesture = gesture_queue[0]

        # 只有当手势发生变化时才执行操作（防止重复触发）
        if confirmed_gesture != last_confirmed_gesture:
            # 3. 手势映射（优化版：防止重复触发）
            if confirmed_gesture == "1":  # 1指：音量+
                pyautogui.press("volumeup")
                cv2.putText(frame, "Volume Up", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            elif confirmed_gesture == "2":  # 2指：音量-
                pyautogui.press("volumedown")
                cv2.putText(frame, "Volume Down", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            elif confirmed_gesture == "3":  # 3指：PPT下一页
                pyautogui.press("right")
                cv2.putText(frame, "PPT Next", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            elif confirmed_gesture == "4":  # 4指：PPT上一页
                pyautogui.press("left")
                cv2.putText(frame, "PPT Prev", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            elif confirmed_gesture == "5":  # 5指：暂停/播放
                pyautogui.press("space")
                cv2.putText(frame, "Play/Pause", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            elif confirmed_gesture == "FIST":  # 握拳：关闭当前窗口
                pyautogui.hotkey("alt", "f4")
                cv2.putText(frame, "Close Window", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            elif confirmed_gesture == "0":  # 无手势：不执行操作
                pass
            else:
                cv2.putText(frame, f"Gesture: {confirmed_gesture}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0),
                            2)

            # 更新上一次确认的手势
            last_confirmed_gesture = confirmed_gesture
        else:
            # 手势未变化，只显示不执行操作
            if confirmed_gesture == "0":
                cv2.putText(frame, "No Gesture", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            else:
                gesture_texts = {
                    "1": "Volume Up",
                    "2": "Volume Down",
                    "3": "PPT Next",
                    "4": "PPT Prev",
                    "5": "Play/Pause",
                    "FIST": "Close Window"
                }
                text = gesture_texts.get(confirmed_gesture, f"Gesture: {confirmed_gesture}")
                cv2.putText(frame, text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    else:
        cv2.putText(frame, "Detecting...", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        # 显示画面
    cv2.imshow("Gesture Control (Optimized)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

        # 释放资源
cap.release()
cv2.destroyAllWindows()