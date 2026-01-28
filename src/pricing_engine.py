"""
Dynamic Retail Pricing Engine

This module implements the core pricing logic for dynamic retail pricing strategies.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error
import random


class DemandPredictor:
    """
    Predicts demand based on price, competitor price, and market conditions.
    """
    
    def __init__(self, random_state=42):
        """Initialize the demand predictor."""
        np.random.seed(random_state)
        self.model = GradientBoostingRegressor(random_state=random_state)
        self.is_trained = False
    
    def train(self, X, y):
        """
        Train the demand model.
        
        Parameters:
        -----------
        X : DataFrame with columns [price, competitor_price, price_diff, seasonality]
        y : Series of demand values
        """
        self.model.fit(X, y)
        predictions = self.model.predict(X)
        mse = mean_squared_error(y, predictions)
        rmse = np.sqrt(mse)
        self.is_trained = True
        return rmse
    
    def predict(self, X):
        """
        Predict demand for given features.
        
        Parameters:
        -----------
        X : DataFrame with features
        
        Returns:
        --------
        predictions : array of predicted demand
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict(X)


class PricingAgent:
    """
    Base class for pricing agents that propose prices based on different strategies.
    """
    
    def __init__(self, name, weight):
        """
        Initialize the pricing agent.
        
        Parameters:
        -----------
        name : str
            Agent name
        weight : float
            Weight in the negotiation process
        """
        self.name = name
        self.weight = weight
    
    def propose_price(self, state):
        """Propose a price based on current state."""
        raise NotImplementedError


class DemandAgent(PricingAgent):
    """Proposes prices to maximize demand."""
    
    def __init__(self, weight, price_step):
        super().__init__("Demand", weight)
        self.price_step = price_step
    
    def propose_price(self, state):
        return state["price"] - self.price_step


class InventoryAgent(PricingAgent):
    """Proposes prices based on inventory levels."""
    
    def __init__(self, weight, price_step, inventory_threshold=100):
        super().__init__("Inventory", weight)
        self.price_step = price_step
        self.inventory_threshold = inventory_threshold
    
    def propose_price(self, state):
        if state["inventory"] < self.inventory_threshold:
            return state["price"] + self.price_step
        return state["price"] - self.price_step


class CompetitionAgent(PricingAgent):
    """Proposes prices relative to competitor prices."""
    
    def __init__(self, weight, price_step):
        super().__init__("Competition", weight)
        self.price_step = price_step
    
    def propose_price(self, state):
        return state["competitor_price"] - self.price_step


class MarginAgent(PricingAgent):
    """Ensures minimum profit margin."""
    
    def __init__(self, weight, cost_price, min_margin):
        super().__init__("Margin", weight)
        self.cost_price = cost_price
        self.min_margin = min_margin
    
    def propose_price(self, state):
        min_price = self.cost_price * (1 + self.min_margin)
        return max(state["price"], min_price)


class BrandAgent(PricingAgent):
    """Maintains brand positioning by holding price stable."""
    
    def __init__(self, weight):
        super().__init__("Brand", weight)
    
    def propose_price(self, state):
        return state["price"]


class DynamicPricingEngine:
    """
    Engine for negotiated dynamic pricing using multiple agents.
    """
    
    def __init__(self, base_price=2000, cost_price=1200, min_margin=0.15, price_step=50):
        """
        Initialize the pricing engine.
        
        Parameters:
        -----------
        base_price : float
            Initial price for products
        cost_price : float
            Cost to produce the product
        min_margin : float
            Minimum profit margin (e.g., 0.15 for 15%)
        price_step : int
            Discretization step for prices
        """
        self.base_price = base_price
        self.cost_price = cost_price
        self.min_margin = min_margin
        self.price_step = price_step
        self.demand_predictor = DemandPredictor()
        self.agents = []
    
    def setup_agents(self):
        """Configure the pricing agents."""
        self.agents = [
            DemandAgent(0.25, self.price_step),
            InventoryAgent(0.25, self.price_step),
            CompetitionAgent(0.20, self.price_step),
            MarginAgent(0.20, self.cost_price, self.min_margin),
            BrandAgent(0.10)
        ]
    
    def negotiate_price(self, state):
        """
        Negotiate final price based on agent proposals.
        
        Parameters:
        -----------
        state : dict
            Current market state with keys: price, inventory, competitor_price
        
        Returns:
        --------
        final_price : int
            Negotiated final price
        """
        proposals = []
        
        for agent in self.agents:
            price = agent.propose_price(state)
            proposals.append((price, agent.weight))
        
        weighted_price = sum(p * w for p, w in proposals)
        final_price = int(round(weighted_price / self.price_step) * self.price_step)
        
        # Apply minimum margin constraint
        floor_price = self.cost_price * (1 + self.min_margin)
        return max(final_price, int(floor_price))
