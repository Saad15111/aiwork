"""
Probabilistic Agent - RoboMind Project
SE444 - Artificial Intelligence Course Project

Implements a probabilistic reasoning agent that uses:
- Bayesian belief updates for handling sensor uncertainty
- Belief maps for tracking obstacle probabilities
- Risk-aware navigation decisions

The agent navigates with noisy sensors and must reason
about uncertainty to make safe decisions.

Author: SE444 Student
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment import GridWorld
from ai_core.bayes_reasoning import (
    bayes_update, compute_evidence, update_belief_map,
    initialize_belief_map, get_safest_cells, get_uncertain_cells,
    expected_information_gain, belief_map_to_array, entropy
)
from typing import Tuple, List, Optional, Dict
import random
import numpy as np


class ProbabilisticAgent:
    """
    An agent that uses Bayesian reasoning to handle uncertainty.
    
    The agent maintains a belief map of obstacle probabilities for
    each cell and uses noisy sensor readings to update these beliefs.
    It makes navigation decisions based on risk assessment.
    
    Attributes:
        env: The GridWorld environment
        beliefs: Probability map for obstacles
        sensor_accuracy: Probability sensor is correct
        risk_threshold: Maximum acceptable obstacle probability
        current_pos: Agent's current position
    
    Features:
        - Bayesian belief updates from sensor readings
        - Risk-based path planning
        - Information-theoretic exploration
        - Sensor noise simulation
    """
    
    def __init__(self, environment: GridWorld, 
                 sensor_accuracy: float = 0.85,
                 prior_obstacle_prob: float = 0.2,
                 risk_threshold: float = 0.3):
        """
        Initialize the probabilistic agent.
        
        Args:
            environment: The GridWorld environment
            sensor_accuracy: Probability sensor reading is correct (0-1)
            prior_obstacle_prob: Initial belief about obstacle probability
            risk_threshold: Maximum acceptable P(obstacle) for traversal
        """
        self.env = environment
        self.sensor_accuracy = sensor_accuracy
        self.risk_threshold = risk_threshold
        self.prior = prior_obstacle_prob
        
        # Initialize belief map
        self.beliefs = initialize_belief_map(
            environment.width, 
            environment.height,
            prior=prior_obstacle_prob
        )
        
        # Mark start and goal as definitely free
        self.beliefs[environment.start] = 0.0
        self.beliefs[environment.goal] = 0.0
        
        # Agent state
        self.current_pos = environment.start
        self.path_history: List[Tuple[int, int]] = [environment.start]
        self.sensor_readings: List[Tuple[Tuple[int, int], bool, bool]] = []
        self.goal_reached = False
        
        # Statistics
        self.total_entropy_history: List[float] = []
        self.correct_predictions = 0
        self.total_predictions = 0
    
    def sense(self, position: Tuple[int, int]) -> bool:
        """
        Take a sensor reading at a position.
        
        The sensor has some probability of error, simulating
        real-world sensor noise.
        
        Args:
            position: (row, col) to sense
        
        Returns:
            sensor_reading: True if sensor detects obstacle, False otherwise
        """
        row, col = position
        
        # Ground truth: is there actually an obstacle?
        actual_obstacle = self.env.grid[row][col] == 1
        
        # Simulate noisy sensor
        if random.random() < self.sensor_accuracy:
            # Sensor is correct
            sensor_reading = actual_obstacle
        else:
            # Sensor is wrong
            sensor_reading = not actual_obstacle
        
        # Track for accuracy statistics
        self.total_predictions += 1
        predicted_obstacle = self.beliefs[position] > 0.5
        if predicted_obstacle == actual_obstacle:
            self.correct_predictions += 1
        
        # Store reading
        self.sensor_readings.append((position, sensor_reading, actual_obstacle))
        
        return sensor_reading
    
    def update_beliefs(self, position: Tuple[int, int], sensor_reading: bool):
        """
        Update beliefs using Bayes' rule after a sensor reading.
        
        Args:
            position: Where the reading was taken
            sensor_reading: Whether sensor detected obstacle
        """
        self.beliefs = update_belief_map(
            self.beliefs,
            sensor_reading,
            position,
            self.sensor_accuracy
        )
        
        # Track entropy
        self.total_entropy_history.append(entropy(self.beliefs))
    
    def perceive(self) -> Dict:
        """
        Perceive the environment around current position.
        
        Takes sensor readings for all neighboring cells and
        updates beliefs accordingly.
        
        Returns:
            Dictionary of perceptions and updated beliefs
        """
        perceptions = {
            'position': self.current_pos,
            'readings': {},
            'safe_neighbors': [],
            'risky_neighbors': [],
            'uncertain_neighbors': []
        }
        
        # Sense all neighbors
        for neighbor in self.env.get_neighbors(self.current_pos):
            reading = self.sense(neighbor)
            self.update_beliefs(neighbor, reading)
            perceptions['readings'][neighbor] = reading
            
            # Categorize by risk
            prob = self.beliefs[neighbor]
            if prob < self.risk_threshold:
                perceptions['safe_neighbors'].append((neighbor, prob))
            elif prob > 0.7:
                perceptions['risky_neighbors'].append((neighbor, prob))
            else:
                perceptions['uncertain_neighbors'].append((neighbor, prob))
        
        # Sort safe neighbors by probability (safest first)
        perceptions['safe_neighbors'].sort(key=lambda x: x[1])
        
        return perceptions
    
    def choose_action(self) -> Optional[Tuple[int, int]]:
        """
        Choose the best action based on probabilistic reasoning.
        
        Strategy:
        1. If goal is a safe neighbor, go there
        2. Otherwise, choose the safest unexplored cell toward goal
        3. If uncertain, sense the most informative cell
        4. Avoid high-risk cells
        
        Returns:
            Next position to move to, or None if stuck
        """
        perceptions = self.perceive()
        
        # Priority 1: Goal is reachable and safe
        for neighbor, prob in perceptions['safe_neighbors']:
            if neighbor == self.env.goal:
                return neighbor
        
        # Priority 2: Move toward goal through safe cells
        safe_moves = perceptions['safe_neighbors']
        
        if safe_moves:
            # Choose the safe cell closest to goal
            goal = self.env.goal
            safe_moves_with_dist = [
                (pos, prob, abs(pos[0]-goal[0]) + abs(pos[1]-goal[1]))
                for pos, prob in safe_moves
            ]
            safe_moves_with_dist.sort(key=lambda x: (x[2], x[1]))
            
            # Avoid immediate loops
            for pos, prob, dist in safe_moves_with_dist:
                if pos not in self.path_history[-5:]:
                    return pos
            
            # If all safe moves are recent, pick the safest
            return safe_moves[0][0]
        
        # Priority 3: Explore uncertain cells (information gathering)
        if perceptions['uncertain_neighbors']:
            # Choose cell with highest expected information gain
            best_info_gain = -1
            best_cell = None
            
            for neighbor, prob in perceptions['uncertain_neighbors']:
                if neighbor not in self.path_history[-3:]:
                    info_gain = expected_information_gain(
                        self.beliefs, neighbor, self.sensor_accuracy
                    )
                    if info_gain > best_info_gain:
                        best_info_gain = info_gain
                        best_cell = neighbor
            
            if best_cell:
                return best_cell
        
        # Priority 4: Backtrack if stuck
        if len(self.path_history) > 1:
            return self.path_history[-2]
        
        return None
    
    def act(self) -> bool:
        """
        Execute one action based on probabilistic reasoning.
        
        Returns:
            True if action was taken, False if stuck or goal reached
        """
        if self.current_pos == self.env.goal:
            self.goal_reached = True
            return False
        
        next_pos = self.choose_action()
        
        if next_pos is None:
            return False
        
        # Check if move is actually valid (ground truth)
        if self.env.is_valid(next_pos):
            self.move_to(next_pos)
            return True
        else:
            # We hit an obstacle! Update beliefs strongly
            self.beliefs[next_pos] = 0.99
            return self.act()  # Try again with updated beliefs
    
    def move_to(self, position: Tuple[int, int]):
        """
        Move agent to a new position.
        
        Args:
            position: Target (row, col) position
        """
        self.current_pos = position
        self.env.agent_pos = position
        self.path_history.append(position)
        
        # We know this cell is free now (we're standing on it)
        self.beliefs[position] = 0.0
        
        if position == self.env.goal:
            self.goal_reached = True
    
    def run(self, max_steps: int = 500) -> Tuple[bool, List[Tuple[int, int]]]:
        """
        Run the agent until it reaches the goal or gets stuck.
        
        Args:
            max_steps: Maximum number of steps
        
        Returns:
            (success, path): Whether goal was reached and path taken
        """
        steps = 0
        
        while steps < max_steps and not self.goal_reached:
            if not self.act():
                if not self.goal_reached:
                    break
            steps += 1
        
        return self.goal_reached, self.path_history
    
    def get_belief_array(self) -> np.ndarray:
        """Get belief map as 2D numpy array for visualization."""
        return belief_map_to_array(
            self.beliefs,
            self.env.width,
            self.env.height
        )
    
    def get_safe_cells(self) -> List[Tuple[int, int]]:
        """Get cells believed to be safe."""
        return get_safest_cells(self.beliefs, self.risk_threshold)
    
    def get_prediction_accuracy(self) -> float:
        """Get accuracy of predictions so far."""
        if self.total_predictions == 0:
            return 0.0
        return self.correct_predictions / self.total_predictions
    
    def get_statistics(self) -> Dict:
        """Get agent statistics."""
        return {
            'steps_taken': len(self.path_history) - 1,
            'sensor_readings': len(self.sensor_readings),
            'prediction_accuracy': self.get_prediction_accuracy(),
            'current_entropy': entropy(self.beliefs) if self.beliefs else 0,
            'risk_threshold': self.risk_threshold,
            'sensor_accuracy': self.sensor_accuracy,
            'goal_reached': self.goal_reached
        }
    
    def reset(self):
        """Reset agent to initial state."""
        self.beliefs = initialize_belief_map(
            self.env.width,
            self.env.height,
            prior=self.prior
        )
        self.beliefs[self.env.start] = 0.0
        self.beliefs[self.env.goal] = 0.0
        
        self.current_pos = self.env.start
        self.env.agent_pos = self.env.start
        self.path_history = [self.env.start]
        self.sensor_readings = []
        self.goal_reached = False
        self.total_entropy_history = []
        self.correct_predictions = 0
        self.total_predictions = 0
    
    def __str__(self) -> str:
        return f"ProbabilisticAgent(pos={self.current_pos}, accuracy={self.sensor_accuracy})"


# ============================================================================
# Testing Code
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  🎲 Probabilistic Agent Demo")
    print("=" * 60 + "\n")
    
    # Create test environment
    env = GridWorld(width=10, height=10, cell_size=50)
    
    # Add obstacles
    obstacles = [
        (2, 2), (2, 3), (2, 4),
        (5, 5), (5, 6), (6, 5), (6, 6),
        (3, 7), (4, 7), (7, 3), (8, 3)
    ]
    for obs in obstacles:
        env.add_obstacle(*obs)
    
    env.start = (0, 0)
    env.goal = (9, 9)
    env.agent_pos = env.start
    
    print(f"📍 Grid: {env.width}x{env.height}")
    print(f"🟢 Start: {env.start}")
    print(f"🔴 Goal: {env.goal}")
    print(f"⬛ Obstacles: {len(obstacles)}")
    print(f"🎯 Sensor Accuracy: 85%\n")
    
    # Create agent
    agent = ProbabilisticAgent(env, sensor_accuracy=0.85)
    
    print("🤖 Running Probabilistic Agent...")
    print("-" * 60)
    
    # Run agent
    success, path = agent.run(max_steps=200)
    
    # Get statistics
    stats = agent.get_statistics()
    
    print(f"\n📊 Results:")
    print(f"   Goal Reached: {'✅ Yes' if success else '❌ No'}")
    print(f"   Steps Taken: {stats['steps_taken']}")
    print(f"   Sensor Readings: {stats['sensor_readings']}")
    print(f"   Prediction Accuracy: {stats['prediction_accuracy']:.1%}")
    print(f"   Final Entropy: {stats['current_entropy']:.2f} bits")
    
    # Show belief map sample
    print("\n📈 Sample Belief Values:")
    belief_array = agent.get_belief_array()
    print(f"   Start {env.start}: {agent.beliefs[env.start]:.2%}")
    print(f"   Goal {env.goal}: {agent.beliefs[env.goal]:.2%}")
    
    # Show some obstacle beliefs
    print("\n   Known obstacles (after sensing):")
    for obs in obstacles[:3]:
        if obs in agent.beliefs:
            print(f"   {obs}: {agent.beliefs[obs]:.2%}")
    
    # Show safe cells
    safe_cells = agent.get_safe_cells()
    print(f"\n   Cells believed safe (P<0.3): {len(safe_cells)}")
    
    print("\n✨ Probabilistic Agent implementation complete!")
