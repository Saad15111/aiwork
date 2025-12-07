"""
Search Algorithms - RoboMind Project
SE444 - Artificial Intelligence Course Project

Implemented Search Algorithms:
1. Breadth-First Search (BFS) - Shortest path in steps
2. Uniform Cost Search (UCS) - Lowest cost path (Dijkstra's)
3. A* Search - Optimal path with heuristics

Author: SE444 Student
"""

from typing import Tuple, List, Optional, Dict, Set
from collections import deque
import heapq


def reconstruct_path(parent: Dict[Tuple[int, int], Tuple[int, int]], 
                     start: Tuple[int, int], 
                     goal: Tuple[int, int]) -> List[Tuple[int, int]]:
    """
    Reconstruct path from parent pointers.
    
    Args:
        parent: Dictionary mapping child -> parent node
        start: Starting position (row, col)
        goal: Goal position (row, col)
    
    Returns:
        path: List of positions from start to goal
    
    Time Complexity: O(n) where n is path length
    """
    path = []
    current = goal
    
    # Follow parent pointers backwards from goal to start
    while current is not None:
        path.append(current)
        current = parent.get(current)
    
    # Reverse to get path from start to goal
    path.reverse()
    return path


def bfs(env, start: Tuple[int, int], goal: Tuple[int, int]) -> Tuple[Optional[List], float, int]:
    """
    Breadth-First Search - Find shortest path in terms of number of steps.
    
    BFS explores nodes level by level, guaranteeing the shortest path
    in an unweighted graph (or uniform cost graph).
    
    Algorithm:
        1. Use a FIFO queue to explore nodes level by level
        2. Keep track of visited nodes to avoid cycles
        3. Store parent pointers to reconstruct path
        4. Return immediately when goal is found (optimal in unweighted)
    
    Args:
        env: GridWorld environment with get_neighbors() method
        start: Starting position (row, col)
        goal: Goal position (row, col)
    
    Returns:
        path: List of (row, col) tuples from start to goal (None if no path)
        cost: Total path cost (number of steps for BFS)
        expanded: Number of nodes expanded during search
    
    Time Complexity: O(V + E) where V = vertices, E = edges
    Space Complexity: O(V) for the visited set and queue
    """
    # Edge case: start is goal
    if start == goal:
        return [start], 0, 1
    
    # Initialize data structures
    queue = deque([start])          # FIFO queue for BFS
    visited = {start}               # Set of visited nodes
    parent = {start: None}          # Parent pointers for path reconstruction
    expanded = 0                    # Counter for nodes expanded
    
    while queue:
        # Dequeue the next node to explore
        current = queue.popleft()
        expanded += 1
        
        # Check if we've reached the goal
        if current == goal:
            path = reconstruct_path(parent, start, goal)
            cost = len(path) - 1  # Cost is number of edges (steps)
            return path, float(cost), expanded
        
        # Explore all valid neighbors
        for neighbor in env.get_neighbors(current):
            if neighbor not in visited:
                visited.add(neighbor)
                parent[neighbor] = current
                queue.append(neighbor)
    
    # No path found
    return None, float('inf'), expanded


def ucs(env, start: Tuple[int, int], goal: Tuple[int, int]) -> Tuple[Optional[List], float, int]:
    """
    Uniform Cost Search - Find path with lowest total cost.
    
    UCS is essentially Dijkstra's algorithm. It always expands the node
    with the lowest cumulative cost, guaranteeing optimal paths when
    all edge costs are non-negative.
    
    Algorithm:
        1. Use a priority queue (min-heap) ordered by cumulative cost g(n)
        2. Always expand the lowest-cost node first
        3. Update costs when better paths are found
        4. Return when goal is EXPANDED (not just added to frontier)
    
    Args:
        env: GridWorld environment
        start: Starting position (row, col)
        goal: Goal position (row, col)
    
    Returns:
        path: List of (row, col) tuples from start to goal
        cost: Total path cost
        expanded: Number of nodes expanded
    
    Properties:
        - Complete: Yes (if finite branching factor and positive costs)
        - Optimal: Yes (for non-negative edge costs)
        - Time: O(V log V + E log V) with binary heap
        - Space: O(V)
    """
    # Edge case: start is goal
    if start == goal:
        return [start], 0.0, 1
    
    # Priority queue: (cumulative_cost, counter, position)
    # Counter is used to break ties consistently
    counter = 0
    frontier = [(0.0, counter, start)]
    
    # Track explored nodes and best costs
    explored = set()
    cost_so_far = {start: 0.0}
    parent = {start: None}
    expanded = 0
    
    while frontier:
        # Pop node with lowest cost
        current_cost, _, current = heapq.heappop(frontier)
        
        # Skip if already explored (we may have added duplicates)
        if current in explored:
            continue
        
        # Mark as explored
        explored.add(current)
        expanded += 1
        
        # Check if we've reached the goal
        if current == goal:
            path = reconstruct_path(parent, start, goal)
            return path, current_cost, expanded
        
        # Explore neighbors
        for neighbor in env.get_neighbors(current):
            if neighbor in explored:
                continue
            
            # Calculate new cost to reach neighbor
            edge_cost = env.get_cost(current, neighbor)
            new_cost = current_cost + edge_cost
            
            # If we found a better path to neighbor
            if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                cost_so_far[neighbor] = new_cost
                parent[neighbor] = current
                counter += 1
                heapq.heappush(frontier, (new_cost, counter, neighbor))
    
    # No path found
    return None, float('inf'), expanded


def astar(env, start: Tuple[int, int], goal: Tuple[int, int], 
          heuristic: str = 'manhattan') -> Tuple[Optional[List], float, int]:
    """
    A* Search - Find optimal path using cost + heuristic.
    
    A* combines the benefits of UCS (optimality) with greedy best-first
    (speed) by using f(n) = g(n) + h(n) where:
        - g(n) = actual cost from start to n
        - h(n) = heuristic estimate from n to goal
    
    Algorithm:
        1. Like UCS but priority is f(n) = g(n) + h(n)
        2. Expands nodes in order of f(n) value
        3. If h(n) is admissible, A* is optimal
        4. If h(n) is consistent, A* is optimally efficient
    
    Args:
        env: GridWorld environment
        start: Starting position (row, col)
        goal: Goal position (row, col)
        heuristic: 'manhattan' or 'euclidean'
    
    Returns:
        path: List of (row, col) tuples from start to goal
        cost: Total path cost (actual g(n), not f(n))
        expanded: Number of nodes expanded
    
    Heuristics:
        Manhattan: |x1-x2| + |y1-y2| - Admissible for 4-connected grid
        Euclidean: sqrt((x1-x2)² + (y1-y2)²) - Admissible, less tight
    
    Properties:
        - Complete: Yes
        - Optimal: Yes (if h is admissible)
        - Optimally Efficient: Yes (if h is consistent)
    """
    # Edge case: start is goal
    if start == goal:
        return [start], 0.0, 1
    
    # Select heuristic function
    if heuristic == 'manhattan':
        h = lambda pos: env.manhattan_distance(pos, goal)
    elif heuristic == 'euclidean':
        h = lambda pos: env.euclidean_distance(pos, goal)
    else:
        raise ValueError(f"Unknown heuristic: {heuristic}. Use 'manhattan' or 'euclidean'")
    
    # Initialize data structures
    counter = 0
    initial_h = h(start)
    frontier = [(initial_h, counter, start)]  # (f_score, counter, position)
    
    explored = set()
    g_score = {start: 0.0}      # Actual cost from start
    f_score = {start: initial_h} # Estimated total cost
    parent = {start: None}
    expanded = 0
    
    while frontier:
        # Pop node with lowest f_score
        current_f, _, current = heapq.heappop(frontier)
        
        # Skip if already explored
        if current in explored:
            continue
        
        # Mark as explored
        explored.add(current)
        expanded += 1
        
        # Check if we've reached the goal
        if current == goal:
            path = reconstruct_path(parent, start, goal)
            # Return actual cost (g_score), not f_score
            return path, g_score[current], expanded
        
        # Explore neighbors
        for neighbor in env.get_neighbors(current):
            if neighbor in explored:
                continue
            
            # Calculate tentative g_score
            edge_cost = env.get_cost(current, neighbor)
            tentative_g = g_score[current] + edge_cost
            
            # If we found a better path to neighbor
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                # Update scores
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + h(neighbor)
                parent[neighbor] = current
                
                # Add to frontier
                counter += 1
                heapq.heappush(frontier, (f_score[neighbor], counter, neighbor))
    
    # No path found
    return None, float('inf'), expanded


def bfs_with_visualization(env, start: Tuple[int, int], goal: Tuple[int, int]):
    """
    BFS variant that yields intermediate states for visualization.
    
    This is a generator function that yields the frontier and explored
    sets at each step, allowing for animated visualization.
    
    Yields:
        (current_node, frontier_set, explored_set, parent_dict, found)
    """
    if start == goal:
        yield (start, set(), {start}, {start: None}, True)
        return
    
    queue = deque([start])
    visited = {start}
    parent = {start: None}
    
    while queue:
        current = queue.popleft()
        
        # Yield current state for visualization
        frontier_set = set(queue)
        found = (current == goal)
        yield (current, frontier_set, visited.copy(), parent.copy(), found)
        
        if found:
            return
        
        for neighbor in env.get_neighbors(current):
            if neighbor not in visited:
                visited.add(neighbor)
                parent[neighbor] = current
                queue.append(neighbor)
    
    # No path found
    yield (None, set(), visited, parent, False)


def ucs_with_visualization(env, start: Tuple[int, int], goal: Tuple[int, int]):
    """
    UCS variant that yields intermediate states for visualization.
    
    Yields:
        (current_node, frontier_set, explored_set, parent_dict, cost_dict, found)
    """
    if start == goal:
        yield (start, set(), {start}, {start: None}, {start: 0.0}, True)
        return
    
    counter = 0
    frontier = [(0.0, counter, start)]
    frontier_set = {start}
    explored = set()
    cost_so_far = {start: 0.0}
    parent = {start: None}
    
    while frontier:
        current_cost, _, current = heapq.heappop(frontier)
        frontier_set.discard(current)
        
        if current in explored:
            continue
        
        explored.add(current)
        found = (current == goal)
        
        yield (current, frontier_set.copy(), explored.copy(), parent.copy(), cost_so_far.copy(), found)
        
        if found:
            return
        
        for neighbor in env.get_neighbors(current):
            if neighbor in explored:
                continue
            
            new_cost = current_cost + env.get_cost(current, neighbor)
            
            if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                cost_so_far[neighbor] = new_cost
                parent[neighbor] = current
                counter += 1
                heapq.heappush(frontier, (new_cost, counter, neighbor))
                frontier_set.add(neighbor)
    
    yield (None, set(), explored, parent, cost_so_far, False)


def astar_with_visualization(env, start: Tuple[int, int], goal: Tuple[int, int], 
                             heuristic: str = 'manhattan'):
    """
    A* variant that yields intermediate states for visualization.
    
    Yields:
        (current_node, frontier_set, explored_set, parent_dict, g_scores, f_scores, found)
    """
    if start == goal:
        yield (start, set(), {start}, {start: None}, {start: 0.0}, {start: 0.0}, True)
        return
    
    if heuristic == 'manhattan':
        h = lambda pos: env.manhattan_distance(pos, goal)
    else:
        h = lambda pos: env.euclidean_distance(pos, goal)
    
    counter = 0
    initial_h = h(start)
    frontier = [(initial_h, counter, start)]
    frontier_set = {start}
    explored = set()
    g_score = {start: 0.0}
    f_score = {start: initial_h}
    parent = {start: None}
    
    while frontier:
        current_f, _, current = heapq.heappop(frontier)
        frontier_set.discard(current)
        
        if current in explored:
            continue
        
        explored.add(current)
        found = (current == goal)
        
        yield (current, frontier_set.copy(), explored.copy(), parent.copy(), 
               g_score.copy(), f_score.copy(), found)
        
        if found:
            return
        
        for neighbor in env.get_neighbors(current):
            if neighbor in explored:
                continue
            
            tentative_g = g_score[current] + env.get_cost(current, neighbor)
            
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + h(neighbor)
                parent[neighbor] = current
                counter += 1
                heapq.heappush(frontier, (f_score[neighbor], counter, neighbor))
                frontier_set.add(neighbor)
    
    yield (None, set(), explored, parent, g_score, f_score, False)


# ============================================================================
# Testing Code
# ============================================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, '..')
    from environment import GridWorld
    
    print("=" * 60)
    print("  🔍 Testing Search Algorithms")
    print("=" * 60 + "\n")
    
    # Create a test environment
    env = GridWorld(width=10, height=10)
    
    # Add a wall of obstacles
    for i in range(3, 8):
        env.add_obstacle(i, 5)
    
    start = (0, 0)
    goal = (9, 9)
    
    print(f"📍 Grid: {env.width}x{env.height}")
    print(f"🟢 Start: {start}")
    print(f"🔴 Goal: {goal}")
    print(f"⬛ Obstacles: {(env.grid == 1).sum()}\n")
    
    # Test each algorithm
    algorithms = [
        ('BFS', lambda: bfs(env, start, goal)),
        ('UCS', lambda: ucs(env, start, goal)),
        ('A* (Manhattan)', lambda: astar(env, start, goal, 'manhattan')),
        ('A* (Euclidean)', lambda: astar(env, start, goal, 'euclidean')),
    ]
    
    results = []
    
    for name, algo_func in algorithms:
        print(f"\n🔎 Testing {name}...")
        print("-" * 40)
        try:
            path, cost, expanded = algo_func()
            if path:
                print(f"✅ Success!")
                print(f"   📏 Path length: {len(path)} steps")
                print(f"   💰 Path cost: {cost:.2f}")
                print(f"   🔢 Nodes expanded: {expanded}")
                results.append((name, True, len(path), cost, expanded))
            else:
                print(f"❌ No path found")
                results.append((name, False, 0, 0, 0))
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            results.append((name, False, 0, 0, 0))
    
    # Summary table
    print("\n" + "=" * 70)
    print("  📊 PERFORMANCE COMPARISON")
    print("=" * 70)
    print(f"{'Algorithm':<20} {'Status':<10} {'Path Len':<10} {'Cost':<10} {'Expanded':<10}")
    print("-" * 70)
    
    for name, success, length, cost, expanded in results:
        status = "✅" if success else "❌"
        length_str = str(length) if success else "-"
        cost_str = f"{cost:.2f}" if success else "-"
        expanded_str = str(expanded) if success else "-"
        print(f"{name:<20} {status:<10} {length_str:<10} {cost_str:<10} {expanded_str:<10}")
    
    print("-" * 70)
    
    # Find best algorithm
    successful = [(n, e) for n, s, l, c, e in results if s]
    if successful:
        best = min(successful, key=lambda x: x[1])
        print(f"\n🏆 Most efficient: {best[0]} with only {best[1]} nodes expanded!")
    
    print("\n✨ All search algorithms implemented successfully!")
