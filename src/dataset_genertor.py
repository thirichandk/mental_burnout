import random
import csv
import os

def generate_data(n=1500):
    rows = []

    for _ in range(n):
        screen_time = round(random.uniform(1, 10), 2) 
        typing_speed = random.randint(0, 300)
        break_count = random.randint(0, 5)
        session_length = random.randint(10, 180)     
        activity_ratio = round(random.uniform(0, 1), 2)

        S = screen_time / 10
        T = typing_speed / 300
        L = session_length / 180
        B = break_count / 5
        A = activity_ratio

        #BALANCED FATIGUE SCORE
        fatigue_score = (
            0.25 * S +
            0.25 * L +
            0.15 * T +
            0.20 * (1 - A) +
            0.15 * (1 - B)
        )

        #LABELING
        if fatigue_score < 0.35:
            burnout = 0  
        elif fatigue_score < 0.65:
            burnout = 1  
        else:
            burnout = 2

        # REAL CONDITION 

        # Idle case
        if activity_ratio < 0.2:
            burnout = 0

        # Extreme burnout
        if session_length > 90 and break_count == 0:
            burnout = 2

        # Healthy productive case
        if activity_ratio > 0.7 and break_count >= 2:
            burnout = 0

        rows.append([
            screen_time,
            typing_speed,
            break_count,
            session_length,
            activity_ratio,
            burnout
        ])

    return rows


def save_csv(data, filename="dataset/burnout_dataset.csv"):

    os.makedirs("dataset", exist_ok=True)

    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "screen_time",
            "typing_speed",
            "break_count",
            "session_length",
            "activity_ratio",
            "burnout_level"
        ])

        writer.writerows(data)


if __name__ == "__main__":
    dataset = generate_data()
    save_csv(dataset)
    print("✅ Improved dataset generated successfully!")