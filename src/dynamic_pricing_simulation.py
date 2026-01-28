import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error
import random

np.random.seed(42)

# =========================
# 1. CONFIGURATION
# =========================
DAYS = 90
BASE_PRICE = 2000
COST_PRICE = 1200
INITIAL_INVENTORY = 500
PRICE_STEP = 50
MIN_MARGIN = 0.15

# =========================
# 2. SYNTHETIC DATA GENERATOR
# =========================
def simulate_demand(price, competitor_price, elasticity, seasonality):
    price_delta = (price - competitor_price) / competitor_price
    base_demand = 40 * seasonality
    demand = base_demand * np.exp(-elasticity * price_delta)
    return max(0, int(np.random.poisson(demand)))

def generate_training_data(n=1000):
    data = []
    for _ in range(n):
        price = random.randrange(1500, 2600, 50)
        competitor_price = random.randrange(1500, 2600, 50)
        elasticity = np.random.uniform(1.2, 2.5)
        seasonality = np.random.uniform(0.8, 1.2)
        demand = simulate_demand(price, competitor_price, elasticity, seasonality)

        data.append([
            price,
            competitor_price,
            price - competitor_price,
            seasonality,
            demand
        ])

    return pd.DataFrame(data, columns=[
        "price", "competitor_price", "price_diff", "seasonality", "demand"
    ])

# =========================
# 3. TRAIN ML DEMAND MODEL
# =========================
train_df = generate_training_data()

X = train_df.drop("demand", axis=1)
y = train_df["demand"]

model = GradientBoostingRegressor()
model.fit(X, y)

print("Demand model trained. RMSE:",
      mean_squared_error(y, model.predict(X), squared=False))

# =========================
# 4. PRICING AGENTS
# =========================
class PricingAgent:
    def __init__(self, name, weight):
        self.name = name
        self.weight = weight

    def propose_price(self, state):
        raise NotImplementedError

class DemandAgent(PricingAgent):
    def propose_price(self, state):
        return state["price"] - PRICE_STEP

class InventoryAgent(PricingAgent):
    def propose_price(self, state):
        if state["inventory"] < 100:
            return state["price"] + PRICE_STEP
        return state["price"] - PRICE_STEP

class CompetitionAgent(PricingAgent):
    def propose_price(self, state):
        return state["competitor_price"] - PRICE_STEP

class MarginAgent(PricingAgent):
    def propose_price(self, state):
        min_price = COST_PRICE * (1 + MIN_MARGIN)
        return max(state["price"], min_price)

class BrandAgent(PricingAgent):
    def propose_price(self, state):
        return state["price"]

agents = [
    DemandAgent("Demand", 0.25),
    InventoryAgent("Inventory", 0.25),
    CompetitionAgent("Competition", 0.20),
    MarginAgent("Margin", 0.20),
    BrandAgent("Brand", 0.10)
]

# =========================
# 5. PRICE NEGOTIATION ENGINE
# =========================
def negotiate_price(state):
    proposals = []

    for agent in agents:
        price = agent.propose_price(state)
        proposals.append((price, agent.weight))

    weighted_price = sum(p * w for p, w in proposals)
    final_price = int(round(weighted_price / PRICE_STEP) * PRICE_STEP)

    # Constraints
    floor_price = COST_PRICE * (1 + MIN_MARGIN)
    return max(final_price, int(floor_price))

# =========================
# 6. SIMULATION LOOP
# =========================
price = BASE_PRICE
inventory = INITIAL_INVENTORY
elasticity = 1.8

logs = []

for day in range(1, DAYS + 1):
    competitor_price = random.randrange(1700, 2300, 50)
    seasonality = 1.2 if day % 30 < 7 else 1.0

    features = pd.DataFrame([[
        price,
        competitor_price,
        price - competitor_price,
        seasonality
    ]], columns=X.columns)

    predicted_demand = int(model.predict(features)[0])

    state = {
        "price": price,
        "inventory": inventory,
        "competitor_price": competitor_price,
        "predicted_demand": predicted_demand
    }

    new_price = negotiate_price(state)

    actual_demand = simulate_demand(
        new_price, competitor_price, elasticity, seasonality
    )

    sales = min(actual_demand, inventory)
    revenue = sales * new_price
    profit = sales * (new_price - COST_PRICE)

    inventory -= sales

    logs.append([
        day, new_price, competitor_price, sales,
        revenue, profit, inventory
    ])

    price = new_price

    if inventory <= 0:
        break

# =========================
# 7. RESULTS & KPIs
# =========================
results = pd.DataFrame(logs, columns=[
    "day", "price", "competitor_price", "sales",
    "revenue", "profit", "inventory"
])

print("\n=== Simulation Summary ===")
print("Total Revenue:", results.revenue.sum())
print("Total Profit:", results.profit.sum())
print("Avg Price:", results.price.mean())
print("Final Inventory:", inventory)

# Optional: Save results
results.to_csv("pricing_simulation_results.csv", index=False)
