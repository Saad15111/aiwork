"""
Logic Agent - RoboMind Project
SE444 - Artificial Intelligence Course Project

Implements a logic-based reasoning agent that uses:
- Knowledge Base for storing facts about the world
- Forward chaining inference for deriving new facts
- Rule-based decision making for safe navigation

The agent explores the grid world while maintaining knowledge
about which cells are safe, explored, or contain obstacles.

Author: SE444 Student
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment import GridWorld
from ai_core.knowledge_base import KnowledgeBase, GridWorldKB
from typing import Tuple, List, Optional, Set
import random


class LogicAgent:
    """
    An agent that uses propositional logic to reason about the world.
    
    The agent maintains a knowledge base of facts about the grid world
    and uses forward chaining inference to determine safe moves.
    
    Strategy:
        1. Perceive current cell and neighbors
        2. Update knowledge base with observations
        3. Apply inference rules to derive safety information
        4. Choose the safest unexplored neighbor to visit
        5. If no safe moves, backtrack to last known safe position
    
    Attributes:
        env: The GridWorld environment
        kb: Knowledge base for logical reasoning
        current_pos: Agent's current position
        path_history: Stack of visited positions for backtracking
        exploration_order: List of cells in order of exploration
    """
    
    def __init__(self, environment: GridWorld):
        """
        Initialize the logic agent.
        
        Args:
            environment: The GridWorld environment
        """
        self.env = environment
        self.kb = GridWorldKB(environment.width, environment.height)
        self.current_pos = environment.start
        self.path_history: List[Tuple[int, int]] = [environment.start]
        self.exploration_order: List[Tuple[int, int]] = []
        self.goal_reached = False
        
        # Setup initial knowledge and rules
        self._initialize_knowledge()
    
    def _initialize_knowledge(self):
        """Set up initial facts and inference rules."""
        # Mark start as safe and explored
        row, col = self.env.start
        self.kb.mark_safe(row, col)
        self.kb.mark_free(row, col)
        self.kb.mark_explored(row, col)
        
        # Add safety inference rules
        self.kb.add_safety_rules()
        
        # Add custom rules for navigation
        self._add_navigation_rules()
    
    def _add_navigation_rules(self):
        """Add rules for navigation logic."""
        # For each cell, add rules about movement safety
        for row in range(self.env.height):
            for col in range(self.env.width):
                # Rule: If cell is safe and we're adjacent, we can reach it
                # This is handled by GridWorldKB.add_safety_rules()
                pass
    
    def perceive(self) -> dict:
        """
        Perceive the environment and update knowledge base.
        
        Gathers information about:
        - Current position
        - Neighboring cells (free/obstacle)
        - Goal visibility
        
        Returns:
            Dictionary of perceptions
        """
        row, col = self.current_pos
        perceptions = {
            'position': self.current_pos,
            'neighbors': [],
            'obstacles': [],
            'free_cells': [],
            'goal_visible': False
        }
        
        # Check all neighbors
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        for dr, dc in directions:
            nr, nc = row + dr, col + dc
            
            # Check bounds
            if 0 <= nr < self.env.height and 0 <= nc < self.env.width:
                neighbor = (nr, nc)
                perceptions['neighbors'].append(neighbor)
                
                # Check if obstacle or free
                if self.env.grid[nr][nc] == 1:  # OBSTACLE
                    perceptions['obstacles'].append(neighbor)
                    self.kb.mark_obstacle(nr, nc)
                else:
                    perceptions['free_cells'].append(neighbor)
                    self.kb.mark_free(nr, nc)
                
                # Check if goal is visible
                if neighbor == self.env.goal:
                    perceptions['goal_visible'] = True
        
        # Mark current position as explored
        self.kb.mark_explored(row, col)
        self.kb.mark_safe(row, col)
        
        # Run inference to derive new facts
        self.kb.infer()
        
        return perceptions
    
    def reason(self) -> List[Tuple[int, int]]:
        """
        Use logic inference to determine safe moves.
        
        Analyzes the knowledge base to find:
        1. Cells that are known to be safe
        2. Cells that are unexplored but potentially safe
        3. Prioritizes moves toward the goal
        
        Returns:
            List of safe moves, prioritized by desirability
        """
        row, col = self.current_pos
        safe_moves = []
        uncertain_moves = []
        
        # Check all neighbors
        for neighbor in self.env.get_neighbors(self.current_pos):
            nr, nc = neighbor
            
            # Skip if already in path (avoid loops)
            if neighbor in self.path_history[-10:]:  # Check last 10 positions
                continue
            
            # Check what we know about this cell
            is_safe = self.kb.is_safe(nr, nc)
            is_obstacle = self.kb.is_obstacle(nr, nc)
            is_explored = self.kb.is_explored(nr, nc)
            can_move = self.kb.can_move_to(nr, nc)
            
            # If it's an obstacle, skip
            if is_obstacle:
                continue
            
            # Calculate priority (distance to goal, prefer unexplored)
            goal_dist = abs(nr - self.env.goal[0]) + abs(nc - self.env.goal[1])
            
            if is_safe or can_move:
                # Prioritize unexplored safe cells
                priority = goal_dist + (0 if not is_explored else 5)
                safe_moves.append((priority, neighbor))
            elif not is_explored:
                # Unknown cell - might be safe
                priority = goal_dist + 10
                uncertain_moves.append((priority, neighbor))
        
        # Sort by priority (lower is better)
        safe_moves.sort(key=lambda x: x[0])
        uncertain_moves.sort(key=lambda x: x[0])
        
        # Return safe moves first, then uncertain moves
        result = [m[1] for m in safe_moves] + [m[1] for m in uncertain_moves]
        
        return result
    
    def choose_action(self) -> Optional[Tuple[int, int]]:
        """
        Choose the best action based on logical reasoning.
        
        Returns:
            Next position to move to, or None if stuck
        """
        # First perceive the environment
        perceptions = self.perceive()
        
        # If goal is a neighbor, go there immediately
        if perceptions['goal_visible']:
            return self.env.goal
        
        # Get safe moves through reasoning
        safe_moves = self.reason()
        
        if safe_moves:
            return safe_moves[0]
        
        # No safe moves - try backtracking
        if len(self.path_history) > 1:
            return self.path_history[-2]  # Go back one step
        
        return None
    
    def act(self) -> bool:
        """
        Decide and execute next action.
        
        Returns:
            True if action was taken, False if stuck
        """
        # Check if already at goal
        if self.current_pos == self.env.goal:
            self.goal_reached = True
            return False
        
        # Choose next action
        next_pos = self.choose_action()
        
        if next_pos is None:
            print("❌ No valid moves available - agent is stuck!")
            return False
        
        # Execute the move
        self.move_to(next_pos)
        return True
    
    def move_to(self, position: Tuple[int, int]):
        """
        Move agent to a new position.
        
        Args:
            position: Target (row, col) position
        """
        # Validate move
        if not self.env.is_valid(position):
            print(f"⚠️ Invalid move to {position}")
            return
        
        # Update position
        self.current_pos = position
        self.env.agent_pos = position
        self.path_history.append(position)
        self.exploration_order.append(position)
        
        # Update knowledge
        row, col = position
        self.kb.mark_explored(row, col)
        self.kb.mark_safe(row, col)
        
        # Check if reached goal
        if position == self.env.goal:
            self.goal_reached = True
    
    def run(self, max_steps: int = 1000) -> Tuple[bool, List[Tuple[int, int]]]:
        """
        Run the agent until it reaches the goal or gets stuck.
        
        Args:
            max_steps: Maximum number of steps before giving up
        
        Returns:
            (success, path): Whether goal was reached and the path taken
        """
        steps = 0
        
        while steps < max_steps and not self.goal_reached:
            if not self.act():
                break
            steps += 1
        
        return self.goal_reached, self.exploration_order
    
    def get_known_safe_cells(self) -> Set[Tuple[int, int]]:
        """Get all cells known to be safe."""
        safe_cells = set()
        for row in range(self.env.height):
            for col in range(self.env.width):
                if self.kb.is_safe(row, col):
                    safe_cells.add((row, col))
        return safe_cells
    
    def get_explored_cells(self) -> Set[Tuple[int, int]]:
        """Get all explored cells."""
        explored = set()
        for row in range(self.env.height):
            for col in range(self.env.width):
                if self.kb.is_explored(row, col):
                    explored.add((row, col))
        return explored
    
    def get_known_obstacles(self) -> Set[Tuple[int, int]]:
        """Get all known obstacle positions."""
        obstacles = set()
        for row in range(self.env.height):
            for col in range(self.env.width):
                if self.kb.is_obstacle(row, col):
                    obstacles.add((row, col))
        return obstacles
    
    def reset(self):
        """Reset agent to initial state."""
        self.current_pos = self.env.start
        self.env.agent_pos = self.env.start
        self.path_history = [self.env.start]
        self.exploration_order = []
        self.goal_reached = False
        self.kb.clear()
        self._initialize_knowledge()
    
    def get_kb_summary(self) -> str:
        """Get a summary of the knowledge base state."""
        return self.kb.summary()
    
    def __str__(self) -> str:
        return f"LogicAgent(pos={self.current_pos}, facts={len(self.kb.facts)})"


# ============================================================================
# Testing Code
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  🧠 Logic Agent Demo")
    print("=" * 60 + "\n")
    
    # Create test environment
    env = GridWorld(width=8, height=8, cell_size=60)
    
    # Add obstacles
    obstacles = [(2, 2), (2, 3), (3, 2), (5, 5), (5, 6), (6, 5)]
    for obs in obstacles:
        env.add_obstacle(*obs)
    
    env.start = (0, 0)
    env.goal = (7, 7)
    env.agent_pos = env.start
    
    print(f"📍 Grid: {env.width}x{env.height}")
    print(f"🟢 Start: {env.start}")
    print(f"🔴 Goal: {env.goal}")
    print(f"⬛ Obstacles: {len(obstacles)}\n")
    
    # Create agent
    agent = LogicAgent(env)
    
    print("🤖 Running Logic Agent...")
    print("-" * 60)
    
    # Run agent
    success, path = agent.run(max_steps=100)
    
    print(f"\n📊 Results:")
    print(f"   Goal Reached: {'✅ Yes' if success else '❌ No'}")
    print(f"   Steps Taken: {len(path)}")
    print(f"   Cells Explored: {len(agent.get_explored_cells())}")
    print(f"   Facts in KB: {len(agent.kb.facts)}")
    print(f"   Rules Applied: {len(agent.kb.rules)}")
    
    # Show knowledge base state
    print("\n" + "-" * 60)
    print("📚 Knowledge Base State:")
    print(f"   Safe cells: {len(agent.get_known_safe_cells())}")
    print(f"   Known obstacles: {len(agent.get_known_obstacles())}")
    
    # Show path
    if success:
        print(f"\n🛤️ Path taken (first 10 steps):")
        for i, pos in enumerate(path[:10]):
            print(f"   {i+1}. {pos}")
        if len(path) > 10:
            print(f"   ... and {len(path)-10} more steps")
    
    print("\n✨ Logic Agent implementation complete!")
