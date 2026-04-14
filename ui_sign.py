import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

gesture_data = []
labels = []

mode = "Predict"
current_label = ""

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame,1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    h, w, _ = frame.shape

    # UI Panel
    cv2.rectangle(frame,(0,0),(w,100),(50,50,50),-1)
    cv2.putText(frame,"SIGN LANGUAGE SYSTEM",(20,40),
                cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)

    cv2.putText(frame,"C: Collect",(20,80),
                cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)

    cv2.putText(frame,"P: Predict",(200,80),
                cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2)

    cv2.putText(frame,"Q: Quit",(380,80),
                cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2)

    cv2.putText(frame,f"Mode: {mode}",(550,80),
                cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:

            mp_draw.draw_landmarks(frame,handLms,
                                   mp_hands.HAND_CONNECTIONS)

            landmarks = []
            for lm in handLms.landmark:
                landmarks.append(lm.x)
                landmarks.append(lm.y)

            if mode=="Collect":
                gesture_data.append(landmarks)
                labels.append(current_label)

            if mode=="Predict" and len(gesture_data)>0:
                dists = [np.linalg.norm(np.array(landmarks)-np.array(g))
                         for g in gesture_data]

                idx = np.argmin(dists)
                pred = labels[idx]

                cv2.putText(frame,f"Output: {pred}",
                            (20,150),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,(0,255,0),3)

    cv2.imshow("Sign UI",frame)

    key = cv2.waitKey(1)

    if key==ord('c'):
        current_label = input("Enter Gesture Name: ")
        mode="Collect"

    if key==ord('p'):
        mode="Predict"

    if key==ord('q'):
        break

cap.release()
cv2.destroyAllWindows()