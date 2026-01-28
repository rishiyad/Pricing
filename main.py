"""
Main entry point for the Dynamic Retail Pricing System
"""

import random
import numpy as np
import pandas as pd
from src.pricing_engine import DynamicPricingEngine
from src.simulation_utils import simulate_demand, generate_training_data


def main():
    """Main function to demonstrate the dynamic pricing system."""
    print("\n" + "="*60)
    print(" Dynamic Retail Pricing Simulation System")
    print("="*60)
    
    # Configuration
    DAYS = 90
    BASE_PRICE = 2000
    COST_PRICE = 1200
    INITIAL_INVENTORY = 500
    PRICE_STEP = 50
    MIN_MARGIN = 0.15
    
    print("\n[1] Generating training data...")
    train_df = generate_training_data(n=1000)
    
    # Train demand predictor
    print("[2] Training demand prediction model...")
    engine = DynamicPricingEngine(
        base_price=BASE_PRICE,
        cost_price=COST_PRICE,
        min_margin=MIN_MARGIN,
        price_step=PRICE_STEP
    )
    
    X = train_df.drop("demand", axis=1)
    y = train_df["demand"]
    rmse = engine.demand_predictor.train(X, y)
    print(f"   ✓ Model RMSE: {rmse:.2f}")
    
    # Setup pricing agents
    print("\n[3] Setting up pricing agents...")
    engine.setup_agents()
    for agent in engine.agents:
        print(f"   ✓ {agent.name:12} (weight: {agent.weight})")
    
    # Run simulation
    print(f"\n[4] Running {DAYS}-day pricing simulation...")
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
        
        predicted_demand = int(engine.demand_predictor.predict(features)[0])
        
        state = {
            "price": price,
            "inventory": inventory,
            "competitor_price": competitor_price,
            "predicted_demand": predicted_demand
        }
        
        new_price = engine.negotiate_price(state)
        
        actual_demand = simulate_demand(
            new_price, competitor_price, elasticity, seasonality
        )
        
        sales = min(actual_demand, inventory)
        revenue = sales * new_price
        profit = sales * (new_price - COST_PRICE)
        
        inventory -= sales
        
        logs.append([
            day, new_price, competitor_price, sales,
            revenue, profit, inventory, predicted_demand
        ])
        
        price = new_price
        
        if inventory <= 0:
            print(f"   ℹ Inventory depleted on day {day}")
            break
    
    # Display results
    print("\n[5] Simulation Results")
    print("-" * 60)
    
    results = pd.DataFrame(logs, columns=[
        "day", "price", "competitor_price", "sales",
        "revenue", "profit", "inventory", "predicted_demand"
    ])
    
    print(f"   Total Revenue:     ${results.revenue.sum():,.2f}")
    print(f"   Total Profit:      ${results.profit.sum():,.2f}")
    print(f"   Average Price:     ${results.price.mean():,.2f}")
    print(f"   Total Units Sold:  {results.sales.sum():.0f}")
    print(f"   Final Inventory:   {inventory}")
    print(f"   Days Simulated:    {len(results)}")
    
    # Save results
    results.to_csv("pricing_simulation_results.csv", index=False)
    print(f"\n   ✓ Results saved to: pricing_simulation_results.csv")
    
    print("\n" + "="*60)
    print(" Simulation Complete")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
