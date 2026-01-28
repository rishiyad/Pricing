# Dynamic Retail Pricing System

A sophisticated Python project for implementing dynamic retail pricing strategies using machine learning, multi-agent systems, and demand prediction models.

## Overview

This system simulates real-world retail pricing dynamics by incorporating multiple pricing agents that negotiate prices based on demand, inventory levels, competitor pricing, profit margins, and brand positioning. The demand prediction model uses Gradient Boosting to forecast customer demand based on market conditions.

## Project Structure

```
Pricing/
├── main.py                          # Entry point for the simulation
├── requirements.txt                 # Python dependencies
├── README.md                        # Project documentation
├── pricing_simulation_results.csv   # Output results from simulation
├── src/
│   ├── __init__.py                  # Package initialization
│   ├── pricing_engine.py            # Core pricing engine and agents
│   ├── simulation_utils.py          # Utility functions for simulations
│   └── __pycache__/                 # Python cache directory
├── data/                            # Input data directory
└── models/                          # Saved ML models directory
```

## Modules & Classes

### 1. `src/pricing_engine.py` - Core Pricing Engine

#### **DemandPredictor**
Predicts customer demand using machine learning based on market conditions.

**Key Methods:**
- `__init__(random_state=42)` - Initialize with random seed for reproducibility
- `train(X, y)` - Train the Gradient Boosting model on historical data
  - Parameters: X (features), y (demand values)
  - Returns: RMSE (Root Mean Squared Error) for model validation
- `predict(X)` - Forecast demand for given market conditions
  - Parameters: X (DataFrame with price, competitor_price, price_diff, seasonality)
  - Returns: Array of predicted demand values

**Features:**
- Uses scikit-learn's `GradientBoostingRegressor` for accurate demand forecasting
- Automatically tracks training status to prevent prediction before training

---

#### **PricingAgent** (Base Class)
Abstract base class for all pricing strategy agents in the negotiation system.

**Attributes:**
- `name` (str) - Agent identifier (e.g., "Demand", "Inventory")
- `weight` (float) - Influence weight in price negotiation (0.0-1.0)

**Methods:**
- `propose_price(state)` - Abstract method; each agent implements its own pricing strategy

---

#### **DemandAgent**
Proposes lower prices to maximize customer demand.

**Strategy:** Reduces price by one price step to increase sales volume
- `propose_price(state)` - Returns: `current_price - price_step`

**Use Case:** Maximizes revenue through volume when inventory allows

---

#### **InventoryAgent**
Adjusts prices based on current inventory levels.

**Strategy:**
- If inventory < threshold (default: 100): Increase price to reduce demand and preserve stock
- Otherwise: Lower price to move inventory

**Parameters:**
- `inventory_threshold` - Inventory level that triggers price increase

---

#### **CompetitionAgent**
Prices competitively relative to competitor pricing.

**Strategy:** Undercuts competitor prices to maintain market share
- `propose_price(state)` - Returns: `competitor_price - price_step`

**Use Case:** Maintains competitive advantage in price-sensitive markets

---

#### **MarginAgent**
Enforces minimum profit margin constraints.

**Strategy:** Ensures price never falls below cost-plus-margin threshold
- `propose_price(state)` - Returns: `max(current_price, cost * (1 + margin))`

**Parameters:**
- `cost_price` - Cost to produce the product
- `min_margin` - Minimum profit margin (e.g., 0.15 for 15%)

**Use Case:** Protects profitability and ensures business viability

---

#### **BrandAgent**
Maintains brand positioning through price stability.

**Strategy:** Keeps price stable to preserve brand perception
- `propose_price(state)` - Returns: `current_price` (unchanged)

**Use Case:** Protects brand equity in luxury/premium products

---

#### **DynamicPricingEngine**
Main orchestrator that coordinates all pricing agents and negotiates final prices.

**Initialization Parameters:**
- `base_price` (default: 2000) - Initial product price
- `cost_price` (default: 1200) - Production cost per unit
- `min_margin` (default: 0.15) - Minimum 15% profit margin
- `price_step` (default: 50) - Price granularity for discretization

**Key Methods:**

`setup_agents()`
- Initializes all 5 pricing agents with configured parameters
- Weights: Demand (0.25), Inventory (0.25), Competition (0.20), Margin (0.20), Brand (0.10)

`negotiate_price(state)`
- Collects price proposals from all agents
- Calculates weighted average of proposed prices
- Applies minimum margin constraint
- Returns final negotiated price rounded to price_step

**State Dictionary Expected:**
```python
state = {
    "price": float,                    # Current price
    "inventory": int,                  # Available units
    "competitor_price": float,         # Market competitor price
    "predicted_demand": int            # Forecasted demand
}
```

---

### 2. `src/simulation_utils.py` - Simulation Utilities

#### **simulate_demand(price, competitor_price, elasticity, seasonality)**
Simulates realistic customer demand based on pricing and market factors.

**Parameters:**
- `price` (float) - Current product price
- `competitor_price` (float) - Competitor's asking price
- `elasticity` (float) - Price elasticity (1.2-2.5 typical range)
- `seasonality` (float) - Seasonal multiplier (0.8-1.2)

**Formula:**
```
price_delta = (price - competitor_price) / competitor_price
base_demand = 40 * seasonality
demand = base_demand * e^(-elasticity * price_delta)
```

**Returns:** Integer demand quantity (Poisson-sampled for randomness)

**Use Case:** Realistic demand simulation accounting for price sensitivity and seasonal variations

---

#### **generate_training_data(n=1000, seed=42)**
Generates synthetic historical data for training the demand prediction model.

**Parameters:**
- `n` (int) - Number of training samples to generate
- `seed` (int) - Random seed for reproducibility

**Generated Features:**
- `price` - Random prices (1500-2600, step 50)
- `competitor_price` - Random competitor prices (1500-2600)
- `price_diff` - Price difference (price - competitor_price)
- `seasonality` - Seasonal factor (0.8-1.2)
- `demand` - Simulated demand (target variable)

**Returns:** Pandas DataFrame with 1000 rows of training data

**Use Case:** Creates realistic training dataset without need for historical data

---

### 3. `main.py` - Simulation Orchestrator

Main entry point that runs the complete 90-day pricing simulation.

**Workflow:**
1. **Generate Training Data** - Creates 1000 synthetic samples
2. **Train Demand Model** - Trains GradientBoostingRegressor with RMSE validation
3. **Setup Agents** - Initializes 5 pricing agents with weights
4. **Run Simulation** - 90-day loop with:
   - Daily competitor price randomization
   - Seasonality effects every 7 days per month
   - Price negotiation using all agents
   - Demand simulation and sales calculation
   - Inventory tracking
5. **Output Results** - Displays KPIs and exports to CSV

**Key Metrics Calculated:**
- Total Revenue - Sum of all sales
- Total Profit - Revenue minus cost of goods sold
- Average Price - Mean selling price across simulation
- Total Units Sold - Cumulative sales volume
- Final Inventory - Remaining stock

---

## Installation

### Prerequisites
- Python 3.8+
- pip package manager

### Setup Steps

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Verify installation:**
```bash
python -c "import numpy, pandas, sklearn, matplotlib; print('All dependencies installed!')"
```

## Dependencies

| Package | Purpose |
|---------|---------|
| numpy | Numerical computing and array operations |
| pandas | Data manipulation, DataFrames, and analysis |
| scikit-learn | Machine learning (GradientBoostingRegressor, metrics) |
| matplotlib | Data visualization (for future plotting) |

## Usage

### Run Complete Simulation
```bash
python main.py
```

### Expected Output
```
============================================================
 Dynamic Retail Pricing Simulation System
============================================================

[1] Generating training data...
[2] Training demand prediction model...
   ✓ Model RMSE: 6.28

[3] Setting up pricing agents...
   ✓ Demand       (weight: 0.25)
   ✓ Inventory    (weight: 0.25)
   ✓ Competition  (weight: 0.2)
   ✓ Margin       (weight: 0.2)
   ✓ Brand        (weight: 0.1)

[4] Running 90-day pricing simulation...
   ℹ Inventory depleted on day 11

[5] Simulation Results
------------------------------------------------------------
   Total Revenue:     $991,150.00
   Total Profit:      $391,150.00
   Average Price:     $1,977.27
   Total Units Sold:  500
   Final Inventory:   0
   Days Simulated:    11

   ✓ Results saved to: pricing_simulation_results.csv
```

## Output Files

### `pricing_simulation_results.csv`
Daily simulation log with columns:
- `day` - Simulation day (1-90)
- `price` - Negotiated selling price
- `competitor_price` - Market competitor price
- `sales` - Units sold that day
- `revenue` - Daily revenue
- `profit` - Daily profit
- `inventory` - Remaining inventory
- `predicted_demand` - ML-forecasted demand

## Configuration

To customize the simulation, modify these constants in `main.py`:

```python
DAYS = 90                      # Simulation duration
BASE_PRICE = 2000              # Starting price
COST_PRICE = 1200              # Production cost
INITIAL_INVENTORY = 500        # Starting stock
PRICE_STEP = 50                # Price discretization
MIN_MARGIN = 0.15              # Min 15% margin
```

## How the Multi-Agent System Works

1. **Each agent proposes a price** based on its specific strategy
2. **Prices are weighted** according to agent importance (Demand 25%, Inventory 25%, etc.)
3. **Weighted average is calculated** to get the consensus price
4. **Minimum margin constraint** is enforced to ensure profitability
5. **Final price** is rounded to the nearest price_step

**Example:**
- Demand Agent: $1,950 (weight 0.25) = $487.50
- Inventory Agent: $2,000 (weight 0.25) = $500.00
- Competition Agent: $1,900 (weight 0.20) = $380.00
- Margin Agent: $1,980 (weight 0.20) = $396.00
- Brand Agent: $2,000 (weight 0.10) = $200.00
- **Final Price:** $1,963.50 → $1,950 (rounded to step)
