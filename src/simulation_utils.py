"""
Utility functions for pricing simulations.
"""

import numpy as np
import pandas as pd
import random


def simulate_demand(price, competitor_price, elasticity, seasonality):
    """
    Simulate customer demand based on price and market conditions.
    
    Parameters:
    -----------
    price : float
        Current product price
    competitor_price : float
        Competitor's price
    elasticity : float
        Price elasticity of demand
    seasonality : float
        Seasonality factor (1.0 is baseline)
    
    Returns:
    --------
    demand : int
        Simulated demand quantity
    """
    price_delta = (price - competitor_price) / competitor_price
    base_demand = 40 * seasonality
    demand = base_demand * np.exp(-elasticity * price_delta)
    return max(0, int(np.random.poisson(demand)))


def generate_training_data(n=1000, seed=42):
    """
    Generate synthetic training data for demand modeling.
    
    Parameters:
    -----------
    n : int
        Number of samples to generate
    seed : int
        Random seed for reproducibility
    
    Returns:
    --------
    df : DataFrame
        Training data with columns: price, competitor_price, price_diff, seasonality, demand
    """
    np.random.seed(seed)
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
