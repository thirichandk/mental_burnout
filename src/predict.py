import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import csv
import os
from datetime import datetime
from pynput import keyboard, mouse
from plyer import notification
from collections import deque

model = joblib.load("models/burnout_model.pkl")
scaler = joblib.load("models/scaler.pkl")


key_count = 0
mouse_moves = 0

start_time = time.time()
session_start = time.time()
last_activity_time = time.time()

break_count = 0

history = deque(maxlen=5)
fatigue_history = deque(maxlen=5)

report_data = []
report_features = []

report_start = time.time()
report_start_time = datetime.now()

os.makedirs("logs", exist_ok=True)


def send_alert(title, message):
    notification.notify(title=title, message=message, timeout=5)

def on_press(key):
    global key_count, last_activity_time
    key_count += 1
    last_activity_time = time.time()

def on_move(x, y):
    global mouse_moves, last_activity_time
    mouse_moves += 1
    last_activity_time = time.time()

keyboard.Listener(on_press=on_press).start()
mouse.Listener(on_move=on_move).start()


while True:
    time.sleep(30)

    current_time = time.time()
    screen_time = (current_time - start_time) / 3600
    session_length = (current_time - session_start) / 60

    activity = key_count + mouse_moves
    activity_ratio = min(activity / 500, 1)

    typing_speed = key_count * 2

    if current_time - last_activity_time > 30:
        break_count += 1
        last_activity_time = current_time

    data = pd.DataFrame([{
        "screen_time": screen_time,
        "typing_speed": typing_speed,
        "break_count": break_count,
        "session_length": session_length,
        "activity_ratio": activity_ratio
    }])

    data_scaled = scaler.transform(data)
    prediction = model.predict(data_scaled)[0]

    history.append(prediction)
    final_prediction = round(sum(history) / len(history))

    fatigue_score = (
        screen_time * 0.3 +
        session_length * 0.3 +
        typing_speed * 0.1 +
        (1 - activity_ratio) * 50 +
        (5 - break_count) * 2
    )

    fatigue_history.append(fatigue_score)
    fatigue_score = round(sum(fatigue_history) / len(fatigue_history), 2)

    if fatigue_score > 60:
        final_prediction = 2
    elif fatigue_score > 35:
        final_prediction = max(final_prediction, 1)

    if activity_ratio < 0.2:
        final_prediction = 0

    
    productivity = (
        activity_ratio * 0.5 +
        (1 - fatigue_score / 80) * 0.5
    ) * 100

    productivity = max(0, min(100, round(productivity, 2)))

    report_data.append(final_prediction)
    report_features.append([
        screen_time,
        typing_speed,
        break_count,
        session_length,
        activity_ratio,
        fatigue_score,
        productivity
    ])

    print("\n--- STATUS UPDATE ---")

    if activity_ratio < 0.2:
        print("📺 Idle (Watching/Passive)")
    else:
        if final_prediction == 0:
            print("🟢 Low Burnout")
        elif final_prediction == 1:
            print("🟡 Medium Burnout")
        else:
            print("🔴 High Burnout")

    print(f"🧠 Fatigue Score: {fatigue_score}")
    print(f"📈 Productivity: {productivity}%")


    if history.count(2) >= 3:
        send_alert("High Burnout Alert", "Take a break immediately!")

    
    if time.time() - report_start >= 60:

        report_end_time = datetime.now()
        start_str = report_start_time.strftime("%H:%M")
        end_str = report_end_time.strftime("%H:%M")

        avg_burnout = sum(report_data) / len(report_data)

        if avg_burnout < 0.5:
            level = "LOW"
            insight = "User is in a healthy working condition"
        elif avg_burnout < 1.5:
            level = "MEDIUM"
            insight = "User showing signs of fatigue"
        else:
            level = "HIGH"
            insight = "User at high risk of burnout"

        avg_screen = sum(f[0] for f in report_features) / len(report_features)
        avg_typing = sum(f[1] for f in report_features) / len(report_features)
        avg_breaks = sum(f[2] for f in report_features) / len(report_features)
        avg_session = sum(f[3] for f in report_features) / len(report_features)
        avg_activity = sum(f[4] for f in report_features) / len(report_features)
        avg_fatigue = sum(f[5] for f in report_features) / len(report_features)
        avg_productivity = sum(f[6] for f in report_features) / len(report_features)

        if report_data[-1] > report_data[0]:
            trend = "Increasing"
        elif report_data[-1] < report_data[0]:
            trend = "Decreasing"
        else:
            trend = "Stable"

    
        print("\n📊 ===== BURNOUT REPORT =====")
        print(f"Time Window       : {start_str} - {end_str}")
        print(f"Burnout Level     : {level}")
        print(f"Trend             : {trend}")
        print(f"Insight           : {insight}")

        print("\n-----------------------------------------------------")
        print("| Metric             | Value                        |")
        print("-----------------------------------------------------")
        print(f"| Avg Screen Time    | {avg_screen:.2f} hrs                 |")
        print(f"| Avg Typing Speed   | {avg_typing:.2f}                     |")
        print(f"| Total Breaks       | {int(avg_breaks)}                       |")
        print(f"| Avg Session Length | {avg_session:.2f} min                 |")
        print(f"| Activity Ratio     | {avg_activity:.2f}                    |")
        print(f"| Fatigue Score      | {avg_fatigue:.2f}                    |")
        print(f"| Productivity       | {avg_productivity:.2f}%                   |")
        print("-----------------------------------------------------")

        filename = f"logs/report_{start_str.replace(':','_')}.png"

        plt.figure()
        plt.plot(report_data)
        plt.title(f"Burnout Trend ({start_str}-{end_str})")
        plt.xlabel("Intervals")
        plt.ylabel("Burnout Level")
        plt.savefig(filename)
        plt.close()

        print(f"📉 Graph saved: {filename}")

        file_path = "logs/burnout_log.csv"
        file_exists = os.path.isfile(file_path)

        with open(file_path, "a", newline="") as f:
            writer = csv.writer(f)

            if not file_exists:
                writer.writerow(["Time Window", "Metric", "Value"])

            time_range = f"{start_str}-{end_str}"

            writer.writerow([time_range, "Burnout Level", level])
            writer.writerow([time_range, "Trend", trend])
            writer.writerow([time_range, "Insight", insight])
            writer.writerow([time_range, "Avg Screen Time", f"{avg_screen:.2f} hrs"])
            writer.writerow([time_range, "Avg Typing Speed", f"{avg_typing:.2f}"])
            writer.writerow([time_range, "Total Breaks", int(avg_breaks)])
            writer.writerow([time_range, "Avg Session Length", f"{avg_session:.2f} min"])
            writer.writerow([time_range, "Activity Ratio", f"{avg_activity:.2f}"])
            writer.writerow([time_range, "Fatigue Score", f"{avg_fatigue:.2f}"])
            writer.writerow([time_range, "Productivity", f"{avg_productivity:.2f}%"])
            writer.writerow([])

        print("📄 CSV report saved (table format)")

    
        if level == "HIGH":
            print("🔴 Recommendation: Take a 10-minute break!")
        elif level == "MEDIUM":
            print("🟡 Recommendation: Take a 5-minute break.")
        else:
            print("🟢 Good condition, keep going!")

        print("========================================\n")

        report_data.clear()
        report_features.clear()
        report_start = time.time()
        report_start_time = datetime.now()

    # Reset counters
    key_count = 0
    mouse_moves = 0