"""
Hybrid Agent - RoboMind Project
SE444 - Artificial Intelligence Course Project

Implements a rational agent that integrates:
- Search Algorithms (BFS, UCS, A*) for path planning
- Logical Reasoning (Knowledge Base) for inference
- Probabilistic Reasoning (Bayes) for uncertainty handling

The hybrid agent dynamically selects the most appropriate
reasoning technique based on the current situation.

Author: SE444 Student
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment import GridWorld
from agents.search_agent import SearchAgent
from ai_core.knowledge_base import GridWorldKB
from ai_core.bayes_reasoning import (
    initialize_belief_map, update_belief_map, bayes_update,
    compute_evidence, get_safest_cells, entropy
)
from ai_core.search_algorithms import astar, bfs
from typing import Tuple, List, Optional, Dict, Set
import random


class HybridAgent:
    """
    A rational agent integrating search, logic, and probabilistic reasoning.
    
    The agent uses a sophisticated decision-making process:
    
    1. PERCEPTION: Gather sensor readings (may be noisy)
    2. BELIEF UPDATE: Use Bayes' rule to update obstacle probabilities
    3. KNOWLEDGE UPDATE: Add facts to knowledge base
    4. INFERENCE: Apply forward chaining to derive safety info
    5. PLANNING: Use A* to plan path through believed-safe cells
    6. ACTION: Execute the best action
    
    Strategy Selection:
    - High confidence (entropy < threshold): Use pure search
    - Medium confidence: Use logic-based reasoning
    - Low confidence (uncertainty): Use probabilistic reasoning
    
    Attributes:
        env: The GridWorld environment
        kb: Knowledge base for logical reasoning
        beliefs: Probability map for Bayesian updates
        search_agent: Search algorithm component
        mode: Current reasoning mode (search/logic/probability)
    """
    
    # Reasoning modes
    MODE_SEARCH = "search"
    MODE_LOGIC = "logic"
    MODE_PROBABILITY = "probability"
    MODE_HYBRID = "hybrid"
    
    def __init__(self, environment: GridWorld,
                 sensor_accuracy: float = 0.9,
                 risk_threshold: float = 0.3,
                 entropy_threshold: float = 5.0):
        """
        Initialize the hybrid agent.
        
        Args:
            environment: The GridWorld environment
            sensor_accuracy: Probability sensor is correct
            risk_threshold: Max P(obstacle) for considering a cell safe
            entropy_threshold: Below this, use deterministic methods
        """
        self.env = environment
        self.sensor_accuracy = sensor_accuracy
        self.risk_threshold = risk_threshold
        self.entropy_threshold = entropy_threshold
        
        # Initialize all reasoning components
        
        # 1. Search component
        self.search_agent = SearchAgent(environment)
        
        # 2. Logic component
        self.kb = GridWorldKB(environment.width, environment.height)
        self.kb.add_safety_rules()
        
        # 3. Probabilistic component
        self.beliefs = initialize_belief_map(
            environment.width,
            environment.height,
            prior=0.3
        )
        self.beliefs[environment.start] = 0.0
        self.beliefs[environment.goal] = 0.0
        
        # Agent state
        self.current_pos = environment.start
        self.path_history: List[Tuple[int, int]] = [environment.start]
        self.planned_path: Optional[List[Tuple[int, int]]] = None
        self.goal_reached = False
        self.current_mode = self.MODE_HYBRID
        
        # Statistics
        self.stats = {
            'search_decisions': 0,
            'logic_decisions': 0,
            'probability_decisions': 0,
            'replanning_count': 0,
            'sensor_readings': 0,
            'inference_count': 0
        }
        
        # Initialize knowledge about start
        row, col = environment.start
        self.kb.mark_safe(row, col)
        self.kb.mark_free(row, col)
        self.kb.mark_explored(row, col)
    
    def perceive(self) -> Dict:
        """
        Get sensor readings from environment.
        
        Simulates noisy sensors and updates both beliefs and knowledge.
        
        Returns:
            Dictionary of perceptions
        """
        perceptions = {
            'position': self.current_pos,
            'neighbors': [],
            'readings': {}
        }
        
        for neighbor in self.env.get_neighbors(self.current_pos):
            row, col = neighbor
            perceptions['neighbors'].append(neighbor)
            
            # Take sensor reading (simulated noise)
            actual = self.env.grid[row][col] == 1
            if random.random() < self.sensor_accuracy:
                reading = actual
            else:
                reading = not actual
            
            perceptions['readings'][neighbor] = reading
            self.stats['sensor_readings'] += 1
            
            # Update beliefs
            self.beliefs = update_belief_map(
                self.beliefs, reading, neighbor, self.sensor_accuracy
            )
            
            # Update knowledge base based on high-confidence beliefs
            if self.beliefs[neighbor] > 0.8:
                self.kb.mark_obstacle(row, col)
            elif self.beliefs[neighbor] < 0.2:
                self.kb.mark_free(row, col)
                self.kb.mark_safe(row, col)
        
        # Mark current position as explored
        r, c = self.current_pos
        self.kb.mark_explored(r, c)
        self.kb.mark_safe(r, c)
        
        return perceptions
    
    def plan(self, use_beliefs: bool = True) -> Optional[List[Tuple[int, int]]]:
        """
        Use search algorithms to plan path to goal.
        
        If use_beliefs is True, creates a modified environment that
        treats high-probability obstacle cells as blocked.
        
        Args:
            use_beliefs: Whether to incorporate belief map into planning
        
        Returns:
            Planned path or None if no path found
        """
        self.stats['replanning_count'] += 1
        
        if use_beliefs:
            # Create a temporary copy of environment for planning
            # Block cells with high obstacle probability
            original_grid = self.env.grid.copy()
            
            for pos, prob in self.beliefs.items():
                row, col = pos
                if prob > self.risk_threshold:
                    self.env.grid[row][col] = 1  # Treat as obstacle
            
            # Plan path
            path, cost, expanded = astar(
                self.env, self.current_pos, self.env.goal, 'manhattan'
            )
            
            # Restore original grid
            self.env.grid = original_grid
        else:
            # Plan using actual grid
            path, cost, expanded = astar(
                self.env, self.current_pos, self.env.goal, 'manhattan'
            )
        
        self.planned_path = path
        return path
    
    def reason(self) -> Set[Tuple[int, int]]:
        """
        Use logic to infer safe moves.
        
        Applies forward chaining to derive which cells are
        safe to move to based on current knowledge.
        
        Returns:
            Set of positions known to be safe
        """
        # Run inference
        new_facts = self.kb.infer()
        self.stats['inference_count'] += len(new_facts)
        
        # Get safe neighbors
        safe_moves = set()
        for neighbor in self.env.get_neighbors(self.current_pos):
            r, c = neighbor
            if self.kb.can_move_to(r, c) or self.kb.is_safe(r, c):
                safe_moves.add(neighbor)
            elif not self.kb.is_obstacle(r, c):
                # Unknown but not known to be obstacle
                safe_moves.add(neighbor)
        
        return safe_moves
    
    def update_beliefs_from_path(self):
        """
        Update beliefs strongly for cells we've actually traversed.
        """
        for pos in self.path_history:
            self.beliefs[pos] = 0.0  # We know these are free
    
    def select_reasoning_mode(self) -> str:
        """
        Dynamically select the best reasoning mode based on current state.
        
        Returns:
            Selected mode: 'search', 'logic', 'probability', or 'hybrid'
        """
        current_entropy = entropy(self.beliefs)
        
        # If very certain about the world, use pure search
        if current_entropy < self.entropy_threshold:
            return self.MODE_SEARCH
        
        # If close to goal and path seems clear, use search
        dist_to_goal = (abs(self.current_pos[0] - self.env.goal[0]) + 
                       abs(self.current_pos[1] - self.env.goal[1]))
        if dist_to_goal < 5 and self.beliefs[self.env.goal] < 0.1:
            return self.MODE_SEARCH
        
        # Check how many neighbors are uncertain
        uncertain_count = 0
        for neighbor in self.env.get_neighbors(self.current_pos):
            if 0.3 < self.beliefs[neighbor] < 0.7:
                uncertain_count += 1
        
        if uncertain_count >= 2:
            return self.MODE_PROBABILITY
        
        # Default to hybrid
        return self.MODE_HYBRID
    
    def choose_action(self) -> Optional[Tuple[int, int]]:
        """
        Integrate all reasoning techniques to decide next action.
        
        Returns:
            Next position to move to, or None if stuck
        """
        # Perceive environment
        perceptions = self.perceive()
        
        # Select reasoning mode
        self.current_mode = self.select_reasoning_mode()
        
        # Check if we have a valid planned path
        if self.planned_path and len(self.planned_path) > 1:
            next_in_plan = self.planned_path[1]  # Next step in plan
            
            # Validate the planned move is still safe
            if self.beliefs[next_in_plan] < self.risk_threshold:
                return next_in_plan
            else:
                # Path is blocked, need to replan
                self.planned_path = None
        
        # Decision based on mode
        if self.current_mode == self.MODE_SEARCH:
            self.stats['search_decisions'] += 1
            path = self.plan(use_beliefs=True)
            if path and len(path) > 1:
                return path[1]
        
        elif self.current_mode == self.MODE_LOGIC:
            self.stats['logic_decisions'] += 1
            safe_moves = self.reason()
            
            if safe_moves:
                # Choose the safe move closest to goal
                goal = self.env.goal
                moves_with_dist = [
                    (pos, abs(pos[0]-goal[0]) + abs(pos[1]-goal[1]))
                    for pos in safe_moves
                    if pos not in self.path_history[-5:]
                ]
                if moves_with_dist:
                    moves_with_dist.sort(key=lambda x: x[1])
                    return moves_with_dist[0][0]
        
        elif self.current_mode == self.MODE_PROBABILITY:
            self.stats['probability_decisions'] += 1
            
            # Choose the safest neighbor (lowest P(obstacle))
            neighbors = list(perceptions['neighbors'])
            neighbors_with_prob = [
                (pos, self.beliefs[pos]) 
                for pos in neighbors
                if pos not in self.path_history[-3:]
            ]
            
            if neighbors_with_prob:
                # Weight by both safety and distance to goal
                goal = self.env.goal
                scored = [
                    (pos, prob * 10 + abs(pos[0]-goal[0]) + abs(pos[1]-goal[1]))
                    for pos, prob in neighbors_with_prob
                ]
                scored.sort(key=lambda x: x[1])
                return scored[0][0]
        
        # Hybrid mode: combine all techniques
        else:
            self.stats['search_decisions'] += 1
            self.stats['logic_decisions'] += 1
            self.stats['probability_decisions'] += 1
            
            # Get safe moves from logic
            safe_moves = self.reason()
            
            # Filter by probability beliefs
            safe_and_likely = [
                (pos, self.beliefs[pos])
                for pos in safe_moves
                if self.beliefs[pos] < self.risk_threshold
            ]
            
            if safe_and_likely:
                # Sort by distance to goal, then by probability
                goal = self.env.goal
                scored = [
                    (pos, abs(pos[0]-goal[0]) + abs(pos[1]-goal[1]) + prob * 5)
                    for pos, prob in safe_and_likely
                ]
                scored.sort(key=lambda x: x[1])
                return scored[0][0]
            
            # Fallback: try to plan a path
            path = self.plan(use_beliefs=True)
            if path and len(path) > 1:
                return path[1]
        
        # Last resort: backtrack
        if len(self.path_history) > 1:
            return self.path_history[-2]
        
        return None
    
    def act(self) -> bool:
        """
        Execute one action using hybrid reasoning.
        
        Returns:
            True if action was taken, False if stuck or done
        """
        if self.current_pos == self.env.goal:
            self.goal_reached = True
            return False
        
        next_pos = self.choose_action()
        
        if next_pos is None:
            return False
        
        # Attempt to move
        if self.env.is_valid(next_pos):
            self.move_to(next_pos)
            return True
        else:
            # Hit an obstacle - update beliefs and knowledge
            r, c = next_pos
            self.beliefs[next_pos] = 0.99
            self.kb.mark_obstacle(r, c)
            
            # Invalidate current plan
            self.planned_path = None
            
            # Try again
            return self.act()
    
    def move_to(self, position: Tuple[int, int]):
        """Move agent to a new position."""
        self.current_pos = position
        self.env.agent_pos = position
        self.path_history.append(position)
        
        # Update knowledge and beliefs
        self.beliefs[position] = 0.0
        r, c = position
        self.kb.mark_explored(r, c)
        self.kb.mark_safe(r, c)
        self.kb.mark_free(r, c)
        
        # Update planned path
        if self.planned_path and position in self.planned_path:
            idx = self.planned_path.index(position)
            self.planned_path = self.planned_path[idx:]
        
        if position == self.env.goal:
            self.goal_reached = True
    
    def run(self, max_steps: int = 500) -> Tuple[bool, List[Tuple[int, int]]]:
        """
        Run the agent until goal reached or stuck.
        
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
    
    def get_statistics(self) -> Dict:
        """Get comprehensive agent statistics."""
        return {
            'goal_reached': self.goal_reached,
            'steps_taken': len(self.path_history) - 1,
            'search_decisions': self.stats['search_decisions'],
            'logic_decisions': self.stats['logic_decisions'],
            'probability_decisions': self.stats['probability_decisions'],
            'replanning_count': self.stats['replanning_count'],
            'sensor_readings': self.stats['sensor_readings'],
            'inference_count': self.stats['inference_count'],
            'current_entropy': entropy(self.beliefs),
            'facts_known': len(self.kb.facts),
            'current_mode': self.current_mode
        }
    
    def reset(self):
        """Reset agent to initial state."""
        self.beliefs = initialize_belief_map(
            self.env.width,
            self.env.height,
            prior=0.3
        )
        self.beliefs[self.env.start] = 0.0
        self.beliefs[self.env.goal] = 0.0
        
        self.kb.clear()
        self.kb = GridWorldKB(self.env.width, self.env.height)
        self.kb.add_safety_rules()
        
        r, c = self.env.start
        self.kb.mark_safe(r, c)
        self.kb.mark_free(r, c)
        self.kb.mark_explored(r, c)
        
        self.current_pos = self.env.start
        self.env.agent_pos = self.env.start
        self.path_history = [self.env.start]
        self.planned_path = None
        self.goal_reached = False
        
        self.stats = {
            'search_decisions': 0,
            'logic_decisions': 0,
            'probability_decisions': 0,
            'replanning_count': 0,
            'sensor_readings': 0,
            'inference_count': 0
        }
    
    def __str__(self) -> str:
        return f"HybridAgent(pos={self.current_pos}, mode={self.current_mode})"


# ============================================================================
# Testing Code
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  🤖 Hybrid Agent Demo")
    print("=" * 60 + "\n")
    
    # Create test environment
    env = GridWorld(width=12, height=12, cell_size=50)
    
    # Add obstacles to create an interesting maze
    obstacles = [
        (2, 2), (2, 3), (2, 4), (2, 5),
        (4, 6), (5, 6), (6, 6), (7, 6),
        (5, 2), (5, 3), (5, 4),
        (8, 8), (8, 9), (9, 8),
        (3, 9), (4, 9), (5, 9),
    ]
    for obs in obstacles:
        env.add_obstacle(*obs)
    
    env.start = (0, 0)
    env.goal = (11, 11)
    env.agent_pos = env.start
    
    print(f"📍 Grid: {env.width}x{env.height}")
    print(f"🟢 Start: {env.start}")
    print(f"🔴 Goal: {env.goal}")
    print(f"⬛ Obstacles: {len(obstacles)}")
    print(f"🎯 Sensor Accuracy: 90%\n")
    
    # Create agent
    agent = HybridAgent(env, sensor_accuracy=0.9)
    
    print("🤖 Running Hybrid Agent...")
    print("-" * 60)
    
    # Run agent
    success, path = agent.run(max_steps=300)
    
    # Get statistics
    stats = agent.get_statistics()
    
    print(f"\n📊 Results:")
    print(f"   Goal Reached: {'✅ Yes' if success else '❌ No'}")
    print(f"   Steps Taken: {stats['steps_taken']}")
    
    print(f"\n🧠 Reasoning Breakdown:")
    print(f"   Search Decisions: {stats['search_decisions']}")
    print(f"   Logic Decisions: {stats['logic_decisions']}")
    print(f"   Probability Decisions: {stats['probability_decisions']}")
    print(f"   Replanning Count: {stats['replanning_count']}")
    
    print(f"\n📡 Sensing & Inference:")
    print(f"   Sensor Readings: {stats['sensor_readings']}")
    print(f"   Facts Inferred: {stats['inference_count']}")
    print(f"   Knowledge Base Facts: {stats['facts_known']}")
    print(f"   Final Entropy: {stats['current_entropy']:.2f} bits")
    
    # Compare with pure search
    print("\n" + "-" * 60)
    print("📊 Comparison with Pure Search:")
    
    search_agent = SearchAgent(env)
    env.agent_pos = env.start
    try:
        search_path, search_cost, search_expanded = search_agent.search('astar')
        print(f"   A* Path Length: {len(search_path)} steps")
        print(f"   A* Nodes Expanded: {search_expanded}")
        print(f"   Hybrid Path Length: {len(path)} steps")
        
        if search_path:
            efficiency = (len(search_path) / len(path)) * 100
            print(f"   Hybrid Efficiency: {efficiency:.1f}% of optimal")
    except Exception as e:
        print(f"   A* failed: {e}")
    
    print("\n✨ Hybrid Agent implementation complete!")
    print("   Integrates: Search + Logic + Probability")
