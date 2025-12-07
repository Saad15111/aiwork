"""
Search Agent - RoboMind Project
SE444 - Artificial Intelligence Course Project

Implements a search-based agent that uses BFS, UCS, and A* 
algorithms to navigate the grid world optimally.

Features:
- Multiple search algorithm support
- Step-by-step execution for visualization
- Performance metrics tracking
- Path animation support

Author: SE444 Student
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment import GridWorld
from typing import Tuple, List, Optional, Dict, Generator
from ai_core.search_algorithms import (
    bfs, ucs, astar, reconstruct_path,
    bfs_with_visualization, ucs_with_visualization, astar_with_visualization
)
import time


class SearchAgent:
    """
    An agent that uses search algorithms to navigate the grid world.
    
    Supports BFS, UCS, and A* algorithms with optional step-by-step
    execution for visualization purposes.
    
    Attributes:
        env: The GridWorld environment
        path: The computed path from start to goal
        current_pos: Agent's current position
        algorithm: Currently selected algorithm
        metrics: Performance metrics from last search
    
    Example:
        >>> env = GridWorld(10, 10)
        >>> agent = SearchAgent(env)
        >>> path, cost, expanded = agent.search('astar')
        >>> agent.animate_path()  # Visualize the solution
    """
    
    def __init__(self, environment: GridWorld):
        """
        Initialize the search agent.
        
        Args:
            environment: The GridWorld environment
        """
        self.env = environment
        self.path: Optional[List[Tuple[int, int]]] = None
        self.current_pos = environment.start
        self.current_step = 0
        self.algorithm = 'bfs'
        
        # Performance metrics
        self.metrics = {
            'path_length': 0,
            'path_cost': 0.0,
            'nodes_expanded': 0,
            'execution_time': 0.0,
            'algorithm': ''
        }
        
        # Visualization state
        self.frontier: set = set()
        self.explored: set = set()
        self.visualization_generator = None
    
    def search(self, algorithm: str = 'bfs', 
               heuristic: str = 'manhattan') -> Tuple[Optional[List], float, int]:
        """
        Find a path from start to goal using the specified algorithm.
        
        Args:
            algorithm: 'bfs', 'ucs', or 'astar'
            heuristic: 'manhattan' or 'euclidean' (for A* only)
        
        Returns:
            path: List of (row, col) tuples forming the path
            cost: Total path cost
            expanded: Number of nodes expanded during search
        """
        self.algorithm = algorithm
        start_time = time.time()
        
        # Call the appropriate search algorithm
        if algorithm == 'bfs':
            path, cost, expanded = bfs(self.env, self.env.start, self.env.goal)
        elif algorithm == 'ucs':
            path, cost, expanded = ucs(self.env, self.env.start, self.env.goal)
        elif algorithm == 'astar':
            path, cost, expanded = astar(self.env, self.env.start, self.env.goal, heuristic)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}. Use 'bfs', 'ucs', or 'astar'")
        
        execution_time = time.time() - start_time
        
        # Store results
        self.path = path
        self.current_step = 0
        
        # Update metrics
        self.metrics = {
            'path_length': len(path) if path else 0,
            'path_cost': cost,
            'nodes_expanded': expanded,
            'execution_time': execution_time,
            'algorithm': algorithm.upper()
        }
        
        # Update environment for visualization
        if path:
            self.env.path = path
            self.env.expanded = expanded
        
        return path, cost, expanded
    
    def search_step_by_step(self, algorithm: str = 'bfs',
                            heuristic: str = 'manhattan') -> Generator:
        """
        Get a generator for step-by-step search visualization.
        
        This allows watching the algorithm explore the grid in real-time.
        
        Args:
            algorithm: 'bfs', 'ucs', or 'astar'
            heuristic: 'manhattan' or 'euclidean' (for A* only)
        
        Yields:
            Visualization state at each step (varies by algorithm)
        
        Example:
            >>> for state in agent.search_step_by_step('astar'):
            >>>     current, frontier, explored, _, _, _, found = state
            >>>     # Update visualization
            >>>     if found:
            >>>         break
        """
        self.algorithm = algorithm
        
        if algorithm == 'bfs':
            self.visualization_generator = bfs_with_visualization(
                self.env, self.env.start, self.env.goal
            )
        elif algorithm == 'ucs':
            self.visualization_generator = ucs_with_visualization(
                self.env, self.env.start, self.env.goal
            )
        elif algorithm == 'astar':
            self.visualization_generator = astar_with_visualization(
                self.env, self.env.start, self.env.goal, heuristic
            )
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        
        return self.visualization_generator
    
    def step_visualization(self) -> Optional[Tuple]:
        """
        Execute one step of the visualization.
        
        Returns:
            Current visualization state or None if finished
        """
        if self.visualization_generator is None:
            return None
        
        try:
            state = next(self.visualization_generator)
            
            # Update internal state
            if len(state) >= 3:
                current = state[0]
                self.frontier = state[1]
                self.explored = state[2]
                
                # Update environment for rendering
                self.env.visited = self.explored
                if current:
                    self.env.agent_pos = current
            
            return state
        except StopIteration:
            self.visualization_generator = None
            return None
    
    def move_along_path(self, delay: float = 0.1) -> bool:
        """
        Move the agent one step along the computed path.
        
        Args:
            delay: Time to wait between steps (for animation)
        
        Returns:
            True if step was taken, False if path complete
        """
        if not self.path or self.current_step >= len(self.path):
            return False
        
        # Move to next position
        self.current_pos = self.path[self.current_step]
        self.env.agent_pos = self.current_pos
        self.env.visited.add(self.current_pos)
        self.current_step += 1
        
        time.sleep(delay)
        return True
    
    def animate_path(self, delay: float = 0.1):
        """
        Animate the agent moving along the entire path.
        
        Args:
            delay: Time between steps
        """
        if not self.path:
            print("❌ No path to animate!")
            return
        
        self.current_step = 0
        print(f"\n🤖 Animating path ({len(self.path)} steps)...")
        
        while self.move_along_path(delay):
            self.env.render()
            
            if self.env.is_goal(self.current_pos):
                print(f"✅ Goal reached!")
                break
    
    def is_path_complete(self) -> bool:
        """Check if agent has reached the goal."""
        return self.current_pos == self.env.goal
    
    def reset(self):
        """Reset agent to start position."""
        self.current_pos = self.env.start
        self.env.agent_pos = self.env.start
        self.path = None
        self.current_step = 0
        self.frontier = set()
        self.explored = set()
        self.visualization_generator = None
        self.env.reset()
    
    def compare_algorithms(self) -> Dict:
        """
        Run all algorithms and compare their performance.
        
        Returns:
            Dictionary mapping algorithm name to performance metrics
        """
        results = {}
        
        algorithms = [
            ('BFS', 'bfs', None),
            ('UCS', 'ucs', None),
            ('A* (Manhattan)', 'astar', 'manhattan'),
            ('A* (Euclidean)', 'astar', 'euclidean'),
        ]
        
        for name, algo, heuristic in algorithms:
            self.reset()
            
            try:
                if heuristic:
                    path, cost, expanded = self.search(algo, heuristic)
                else:
                    path, cost, expanded = self.search(algo)
                
                results[name] = {
                    'success': path is not None,
                    'path_length': len(path) if path else 0,
                    'cost': cost,
                    'expanded': expanded,
                    'time': self.metrics['execution_time']
                }
            except Exception as e:
                results[name] = {
                    'success': False,
                    'error': str(e)
                }
        
        return results
    
    def get_metrics_string(self) -> str:
        """Get formatted string of current metrics."""
        return (
            f"Algorithm: {self.metrics['algorithm']}\n"
            f"Path Length: {self.metrics['path_length']} steps\n"
            f"Path Cost: {self.metrics['path_cost']:.2f}\n"
            f"Nodes Expanded: {self.metrics['nodes_expanded']}\n"
            f"Time: {self.metrics['execution_time']*1000:.2f}ms"
        )
    
    def __str__(self) -> str:
        return f"SearchAgent(algorithm={self.algorithm}, pos={self.current_pos})"


# ============================================================================
# Testing and Demo Code
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  🔍 Search Agent Demo")
    print("=" * 60 + "\n")
    
    # Create a test environment
    env = GridWorld(width=10, height=10, cell_size=50)
    
    # Add obstacles to create an interesting maze
    obstacles = [
        (2, 2), (2, 3), (2, 4), (2, 5),
        (4, 4), (5, 4), (6, 4), (7, 4),
        (4, 7), (5, 7), (6, 7),
    ]
    for obs in obstacles:
        env.add_obstacle(*obs)
    
    env.start = (0, 0)
    env.goal = (9, 9)
    env.agent_pos = env.start
    
    print(f"📍 Grid: {env.width}x{env.height}")
    print(f"🟢 Start: {env.start}")
    print(f"🔴 Goal: {env.goal}")
    print(f"⬛ Obstacles: {len(obstacles)}\n")
    
    # Create agent
    agent = SearchAgent(env)
    
    # Compare all algorithms
    print("📊 Comparing all search algorithms...")
    print("-" * 60)
    
    results = agent.compare_algorithms()
    
    print(f"\n{'Algorithm':<20} {'Success':<10} {'Path':<8} {'Cost':<8} {'Expanded':<10} {'Time':<10}")
    print("-" * 60)
    
    for name, data in results.items():
        if data['success']:
            print(f"{name:<20} {'✅':<10} {data['path_length']:<8} {data['cost']:<8.1f} "
                  f"{data['expanded']:<10} {data['time']*1000:.2f}ms")
        else:
            print(f"{name:<20} {'❌':<10} {'-':<8} {'-':<8} {'-':<10} {'-':<10}")
    
    print("-" * 60)
    
    # Find the winner
    successful = {k: v for k, v in results.items() if v.get('success')}
    if successful:
        fastest = min(successful.items(), key=lambda x: x[1]['expanded'])
        print(f"\n🏆 Most Efficient: {fastest[0]} ({fastest[1]['expanded']} nodes)")
        
        shortest = min(successful.items(), key=lambda x: x[1]['cost'])
        print(f"💰 Lowest Cost: {shortest[0]} (cost={shortest[1]['cost']:.1f})")
    
    print("\n✨ Search Agent implementation complete!")
