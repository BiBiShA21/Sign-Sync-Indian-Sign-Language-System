import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import os
import pickle
import pyttsx3
from sklearn.neighbors import KNeighborsClassifier

st.set_page_config(page_title="Sign-Sync", layout="centered")

st.title("Sign-Sync🤟 Real-Time Indian Sign Language Recognition System")

DATA_PATH = "gesture_data"

if not os.path.exists(DATA_PATH):
    os.makedirs(DATA_PATH)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()

def speak(text):
    pass

def get_landmarks(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    
    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            lm_list = []
            for lm in hand.landmark:
                lm_list.append(lm.x)
                lm_list.append(lm.y)
            return lm_list
    return None

# -------- SIDEBAR --------
st.sidebar.header("Controls")

run_predict = st.sidebar.button("▶ Start Prediction")
stop = st.sidebar.button("⛔ Stop Camera")

st.sidebar.header("Add New Gesture")

new_gesture = st.sidebar.text_input("Gesture Name")
collect = st.sidebar.button("📸 Collect Gesture")

retrain = st.sidebar.button("🧠 Retrain Model")

frame_placeholder = st.empty()

# -------- COLLECT DATA --------
if collect:
    
    if new_gesture == "":
        st.warning("Enter gesture name")
    else:
        cap = cv2.VideoCapture(0)
        count = 0
        
        save_dir = os.path.join(DATA_PATH, new_gesture)
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        while count < 100:
            ret, frame = cap.read()
            landmarks = get_landmarks(frame)
            
            if landmarks:
                np.save(f"{save_dir}/{count}.npy", landmarks)
                count += 1
            
            cv2.putText(frame, f"Collecting {count}", (20,50),
                        cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
            
            frame_placeholder.image(frame, channels="BGR")
        
        cap.release()
        st.success("Gesture Collected")

# -------- TRAIN MODEL --------
if retrain:
    
    X = []
    y = []
    
    for gesture in os.listdir(DATA_PATH):
        path = os.path.join(DATA_PATH, gesture)
        
        for file in os.listdir(path):
            data = np.load(os.path.join(path, file))
            X.append(data)
            y.append(gesture)
    
    model = KNeighborsClassifier(n_neighbors=3)
    model.fit(X, y)
    
    pickle.dump(model, open("model.pkl","wb"))
    
    st.success("Model Trained Successfully")

# -------- PREDICTION --------
if run_predict:
    
    if not os.path.exists("model.pkl"):
        st.warning("No trained model found")
    else:
        model = pickle.load(open("model.pkl","rb"))
        
        cap = cv2.VideoCapture(0)
        
        while True:
            ret, frame = cap.read()
            landmarks = get_landmarks(frame)
            
            if landmarks:
                pred = model.predict([landmarks])
                
                cv2.putText(frame, pred[0], (50,60),
                            cv2.FONT_HERSHEY_SIMPLEX,1.5,(0,255,0),3)
                
                # speak(pred[0])
            
            frame_placeholder.image(frame, channels="BGR")
            
            if stop:
                break
        
        cap.release()