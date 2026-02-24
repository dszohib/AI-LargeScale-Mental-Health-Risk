import pandas as pd
import numpy as np
import random
import os
from faker import Faker

fake = Faker()
os.makedirs("data", exist_ok=True)

N = 100000  # change to 500000 or 1000000

regions = ["North", "South", "East", "West", "Central"]
employment_status = ["Employed", "Unemployed", "Student"]
therapy_history = [0, 1]
medication = [0, 1]

data = []

for _ in range(N):
    age = random.randint(15, 65)
    region = random.choice(regions)
    employment = random.choice(employment_status)
    income = random.randint(5000, 150000)
    sleep_hours = random.randint(3, 9)
    exercise_freq = random.randint(0, 7)
    social_support_score = random.randint(0, 10)
    anxiety_score = random.randint(0, 21)
    depression_score = random.randint(0, 27)
    therapy = random.choice(therapy_history)
    meds = random.choice(medication)
    crisis_history = random.choice([0, 1])

    # Risk logic
    risk = (
        0.02 * anxiety_score +
        0.03 * depression_score +
        (1 - sleep_hours/10) +
        (1 - social_support_score/10) +
        (0.5 if crisis_history else 0) +
        (0.3 if employment == "Unemployed" else 0)
    )

    risk = min(risk / 5, 1.0)

    data.append([
        age, region, employment, income, sleep_hours,
        exercise_freq, social_support_score,
        anxiety_score, depression_score,
        therapy, meds, crisis_history, risk
    ])

columns = [
    "age", "region", "employment_status", "income",
    "sleep_hours", "exercise_frequency",
    "social_support_score", "anxiety_score",
    "depression_score", "therapy_history",
    "medication", "crisis_history", "risk_score"
]

df = pd.DataFrame(data, columns=columns)
df.to_csv("data/national_mental_health_dataset.csv", index=False)

print(f"{N} records generated successfully.")