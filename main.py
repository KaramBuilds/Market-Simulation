import os
import kagglehub
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

path = kagglehub.dataset_download("gauravmalik26/food-delivery-dataset")
data = pd.read_csv(os.path.join(path, "train.csv"))

print("Path to dataset files:", path)

data = data.replace("NaN", np.nan, regex=True).dropna()
data["Time_taken(min)"] = (
    data["Time_taken(min)"].str.replace("(min) ", "", regex=False).astype(int)
)
data["Weatherconditions"] = (
    data["Weatherconditions"]
    .str.replace("conditions ", "", regex=False)
    .str.strip()
)
data["Road_traffic_density"] = data["Road_traffic_density"].str.strip()

traffic_map = {"Low": 1, "Medium": 2, "High": 3, "Jam": 4}
data["traffic_score"] = data["Road_traffic_density"].map(traffic_map)

lat1, lon1 = np.radians(data["Restaurant_latitude"].abs()), np.radians(
    data["Restaurant_longitude"].abs()
)
lat2, lon2 = np.radians(data["Delivery_location_latitude"].abs()), np.radians(
    data["Delivery_location_longitude"].abs()
)
a = (
    np.sin((lat2 - lat1) / 2) ** 2
    + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
)
data["distance_km"] = 6371 * 2 * np.arcsin(np.sqrt(a))

normal_data = data[
    (data["Weatherconditions"] == "Sunny") & (data["distance_km"] <= 30)
].copy()

features = normal_data[[
    "distance_km",
    "traffic_score",
    "Delivery_person_Age",
    "Delivery_person_Ratings",
    "multiple_deliveries",
]].astype(float)
target = normal_data["Time_taken(min)"]

model = LinearRegression()
X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, random_state=42
)
model.fit(X_train, y_train)

test_predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, test_predictions)
r2 = r2_score(y_test, test_predictions)

print("Model Testing Results:")
print(f"Average error: {round(mae, 1)} minutes")
print(f"Accuracy: {r2:.2f}\n")

base_times = model.predict(features)
residuals = target.values - base_times
noise_std = np.std(residuals)


def simulate_business(base_times, noise_std, p_shock, buffer_mins, surge_fee=0):
  np.random.seed(42)
  N = len(base_times)

  daily_noise = np.random.normal(0, noise_std, size=N)
  jump_occurs = (np.random.rand(N) < p_shock).astype(int)
  shock_delay = np.random.normal(18.0, 5.0, size=N)
  actual_time = base_times + daily_noise + (jump_occurs * shock_delay)

  promised_time = base_times + buffer_mins
  cancel_prob = min((0.015 * buffer_mins) + (0.008 * surge_fee), 1.0)
  is_canceled = np.random.rand(N) < cancel_prob

  payouts = np.where(actual_time <= promised_time, 60 + surge_fee, -100)
  net_payouts = np.where(is_canceled, 0, payouts)
  total_profit = np.sum(net_payouts)

  active_orders = ~is_canceled
  late_rate = (
      np.mean(actual_time[active_orders] > promised_time[active_orders]) * 100
      if np.any(active_orders)
      else 0.0
  )
  canceled_pct = np.mean(is_canceled) * 100

  return total_profit, late_rate, canceled_pct


for fee in [0, 50, 100, 150]:
  print(f"\n--- Rain Surge Fee: ₹{fee} ---")
  for buf in [5, 10, 15, 20, 25]:
    profit, late, canceled = simulate_business(
        base_times, noise_std, p_shock=0.25, buffer_mins=buf, surge_fee=fee
    )
    print(
        f"Buffer +{buf:2d}m | Said No: {canceled:5.1f}% | Late: {late:5.1f}% |"
        f" Profit: ₹{profit:,.0f}"
    )

storm_levels = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

naive_profits = []
hyper_profits = []
smart_profits = []

# 1. NAIVE APP (Trusts raw ML average)
print("\n=== 1. NAIVE APP TEST (Buffer = 0m, Surge = ₹0) ===")
for p in storm_levels:
  profit, late, canceled = simulate_business(
      base_times, noise_std, p_shock=p, buffer_mins=0, surge_fee=0
  )
  naive_profits.append(profit)
  print(
      f"Storm {p*100:4.0f}% | Said No: {canceled:5.1f}% | Late: {late:5.1f}% |"
      f" Net Profit: ₹{profit:,.0f}"
  )

# 2. HYPER-REACTIVE APP (Panics: +30m buffer & ₹100 surge whenever rain > 0%)
print("\n=== 2. HYPER-REACTIVE APP TEST (Panics at Rain > 0%) ===")
for p in storm_levels:
  hyper_buf = 30 if p > 0 else 0
  hyper_fee = 100 if p > 0 else 0
  profit, late, canceled = simulate_business(
      base_times,
      noise_std,
      p_shock=p,
      buffer_mins=hyper_buf,
      surge_fee=hyper_fee,
  )
  hyper_profits.append(profit)
  print(
      f"Storm {p*100:4.0f}% | Buf +{hyper_buf:2d}m | Fee ₹{hyper_fee:3d} | Said"
      f" No: {canceled:5.1f}% | Late: {late:5.1f}% | Net Profit: ₹{profit:,.0f}"
  )

# 3. SMART DYNAMIC APP
print("\n=== 3. SMART DYNAMIC APP TEST (Adaptive Buffer + Moderate Surge) ===")
for p in storm_levels:
  smart_buf = int(12 + (p * 45))
  smart_fee = 25 if p >= 0.15 else 0
  profit, late, canceled = simulate_business(
      base_times,
      noise_std,
      p_shock=p,
      buffer_mins=smart_buf,
      surge_fee=smart_fee,
  )
  smart_profits.append(profit)
  print(
      f"Storm {p*100:4.0f}% | Buf +{smart_buf:2d}m | Fee ₹{smart_fee:3d} | Said"
      f" No: {canceled:5.1f}% | Late: {late:5.1f}% | Net Profit: ₹{profit:,.0f}"
  )