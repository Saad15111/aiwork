"""
RoboMind Interactive - Visual AI Agent Simulator
SE444 - Artificial Intelligence Course Project

A stunning, interactive visualization for exploring AI agents.

Features:
🎮 Interactive Controls:
   - Click to add/remove obstacles
   - Drag to move start/goal
   - Keyboard shortcuts for quick actions

🔍 Algorithm Visualization:
   - Watch BFS, UCS, A* explore in real-time
   - See frontier and explored sets animate
   - Compare algorithm performance

🧠 Agent Modes:
   - Search Agent: Pure pathfinding
   - Logic Agent: Knowledge-based reasoning
   - Probabilistic Agent: Handle uncertainty
   - Hybrid Agent: All combined

📊 Live Statistics:
   - Nodes expanded
   - Path cost
   - Execution time
   - Belief probabilities

Author: SE444 Student
"""

import pygame
import sys
import os
import math
import time
import random
from typing import Tuple, List, Optional, Dict
from collections import deque
import numpy as np

# Ensure proper imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from environment import GridWorld
from ai_core.search_algorithms import (
    bfs, ucs, astar,
    bfs_with_visualization, ucs_with_visualization, astar_with_visualization
)
from ai_core.knowledge_base import GridWorldKB
from ai_core.bayes_reasoning import (
    initialize_belief_map, update_belief_map, entropy
)
from agents.search_agent import SearchAgent
from agents.logic_agent import LogicAgent
from agents.probabilistic_agent import ProbabilisticAgent
from agents.hybrid_agent import HybridAgent

# ============================================================================
# Theme Colors - Modern Dark Theme with Neon Accents
# ============================================================================

class Theme:
    """Modern cyberpunk-inspired color theme."""
    # Background colors
    BG_DARK = (15, 15, 25)
    BG_MEDIUM = (25, 25, 40)
    BG_LIGHT = (35, 35, 55)
    BG_PANEL = (20, 20, 35)
    
    # Primary accents (Neon Cyan)
    PRIMARY = (0, 255, 255)
    PRIMARY_DARK = (0, 180, 180)
    PRIMARY_GLOW = (0, 255, 255, 50)
    
    # Secondary accents (Magenta/Pink)
    SECONDARY = (255, 0, 150)
    SECONDARY_DARK = (180, 0, 100)
    
    # Tertiary (Electric Green)
    TERTIARY = (0, 255, 128)
    TERTIARY_DARK = (0, 180, 90)
    
    # Status colors
    SUCCESS = (0, 255, 128)
    WARNING = (255, 200, 0)
    DANGER = (255, 60, 80)
    
    # Grid colors
    GRID_LINE = (50, 50, 70)
    CELL_FREE = (30, 30, 50)
    CELL_OBSTACLE = (60, 60, 80)
    CELL_START = (0, 200, 100)
    CELL_GOAL = (255, 60, 80)
    CELL_PATH = (255, 200, 0)
    CELL_VISITED = (40, 80, 120)
    CELL_FRONTIER = (100, 60, 150)
    CELL_CURRENT = (255, 255, 255)
    
    # Agent color
    AGENT = (0, 200, 255)
    AGENT_GLOW = (0, 200, 255, 100)
    
    # Text
    TEXT_BRIGHT = (255, 255, 255)
    TEXT_NORMAL = (200, 200, 220)
    TEXT_DIM = (120, 120, 150)
    
    # Button states
    BTN_NORMAL = (45, 45, 70)
    BTN_HOVER = (65, 65, 100)
    BTN_ACTIVE = (0, 180, 180)
    BTN_DISABLED = (35, 35, 50)


# ============================================================================
# UI Components
# ============================================================================

class Button:
    """Stylish animated button component."""
    
    def __init__(self, x: int, y: int, width: int, height: int, 
                 text: str, color: Tuple = Theme.PRIMARY):
        self.rect = pygame.Rect(x, y, width, height)
        self.text = text
        self.color = color
        self.is_hovered = False
        self.is_active = False
        self.is_disabled = False
        self.animation_progress = 0
        self.click_animation = 0
    
    def update(self, mouse_pos: Tuple[int, int]):
        """Update button state based on mouse position."""
        self.is_hovered = self.rect.collidepoint(mouse_pos) and not self.is_disabled
        if self.click_animation > 0:
            self.click_animation -= 0.1
    
    def draw(self, screen: pygame.Surface, font: pygame.font.Font):
        """Draw the button with animations."""
        # Determine colors
        if self.is_disabled:
            bg_color = Theme.BTN_DISABLED
            border_color = Theme.TEXT_DIM
            text_color = Theme.TEXT_DIM
        elif self.is_active:
            bg_color = Theme.BTN_ACTIVE
            border_color = self.color
            text_color = Theme.BG_DARK
        elif self.is_hovered:
            bg_color = Theme.BTN_HOVER
            border_color = self.color
            text_color = self.color
        else:
            bg_color = Theme.BTN_NORMAL
            border_color = Theme.TEXT_DIM
            text_color = Theme.TEXT_NORMAL
        
        # Draw glow effect on hover
        if self.is_hovered and not self.is_disabled:
            glow_surf = pygame.Surface((self.rect.width + 20, self.rect.height + 20), pygame.SRCALPHA)
            pygame.draw.rect(glow_surf, (*self.color[:3], 30), 
                           (0, 0, self.rect.width + 20, self.rect.height + 20),
                           border_radius=12)
            screen.blit(glow_surf, (self.rect.x - 10, self.rect.y - 10))
        
        # Draw button background
        pygame.draw.rect(screen, bg_color, self.rect, border_radius=8)
        
        # Draw border
        pygame.draw.rect(screen, border_color, self.rect, 2, border_radius=8)
        
        # Draw click ripple
        if self.click_animation > 0:
            ripple_size = int((1 - self.click_animation) * self.rect.width)
            ripple_surf = pygame.Surface((ripple_size * 2, ripple_size * 2), pygame.SRCALPHA)
            alpha = int(self.click_animation * 100)
            pygame.draw.circle(ripple_surf, (*self.color[:3], alpha), 
                             (ripple_size, ripple_size), ripple_size)
            screen.blit(ripple_surf, 
                       (self.rect.centerx - ripple_size, self.rect.centery - ripple_size))
        
        # Draw text
        text_surf = font.render(self.text, True, text_color)
        text_rect = text_surf.get_rect(center=self.rect.center)
        screen.blit(text_surf, text_rect)
    
    def click(self, mouse_pos: Tuple[int, int] = None) -> bool:
        """Handle click event."""
        # If mouse_pos is provided, check directly
        if mouse_pos is not None:
            clicked = self.rect.collidepoint(mouse_pos) and not self.is_disabled
        else:
            clicked = self.is_hovered and not self.is_disabled
        
        if clicked:
            self.click_animation = 1.0
            return True
        return False


class StatPanel:
    """Statistics display panel with animations."""
    
    def __init__(self, x: int, y: int, width: int, height: int, title: str):
        self.rect = pygame.Rect(x, y, width, height)
        self.title = title
        self.stats: Dict[str, str] = {}
        self.animation_values: Dict[str, float] = {}
    
    def update_stat(self, key: str, value: str):
        """Update a statistic value."""
        self.stats[key] = value
    
    def draw(self, screen: pygame.Surface, fonts: Dict[str, pygame.font.Font]):
        """Draw the statistics panel."""
        # Draw panel background with gradient effect
        pygame.draw.rect(screen, Theme.BG_PANEL, self.rect, border_radius=10)
        pygame.draw.rect(screen, Theme.PRIMARY_DARK, self.rect, 1, border_radius=10)
        
        # Draw title bar
        title_rect = pygame.Rect(self.rect.x, self.rect.y, self.rect.width, 30)
        pygame.draw.rect(screen, Theme.BG_MEDIUM, title_rect, 
                        border_top_left_radius=10, border_top_right_radius=10)
        
        title_surf = fonts['medium'].render(self.title, True, Theme.PRIMARY)
        screen.blit(title_surf, (self.rect.x + 10, self.rect.y + 5))
        
        # Draw stats
        y_offset = 40
        for key, value in self.stats.items():
            # Key
            key_surf = fonts['small'].render(key + ":", True, Theme.TEXT_DIM)
            screen.blit(key_surf, (self.rect.x + 10, self.rect.y + y_offset))
            
            # Value
            value_surf = fonts['small'].render(str(value), True, Theme.TEXT_BRIGHT)
            screen.blit(value_surf, (self.rect.x + self.rect.width - 10 - value_surf.get_width(), 
                                    self.rect.y + y_offset))
            
            y_offset += 22


class AlgorithmSelector:
    """Algorithm selection panel with visual indicators."""
    
    ALGORITHMS = [
        ('BFS', 'Breadth-First Search', Theme.PRIMARY),
        ('UCS', 'Uniform Cost Search', Theme.SECONDARY),
        ('A*', 'A* with Manhattan', Theme.TERTIARY),
        ('A*E', 'A* with Euclidean', Theme.WARNING),
    ]
    
    def __init__(self, x: int, y: int, width: int):
        self.x = x
        self.y = y
        self.width = width
        self.selected = 0
        self.buttons: List[Button] = []
        
        btn_width = width // len(self.ALGORITHMS) - 5
        for i, (abbr, name, color) in enumerate(self.ALGORITHMS):
            btn = Button(x + i * (btn_width + 5), y, btn_width, 35, abbr, color)
            self.buttons.append(btn)
        
        self.buttons[0].is_active = True
    
    def update(self, mouse_pos: Tuple[int, int]):
        for btn in self.buttons:
            btn.update(mouse_pos)
    
    def handle_click(self, mouse_pos: Tuple[int, int] = None) -> Optional[str]:
        if mouse_pos is None:
            mouse_pos = pygame.mouse.get_pos()
        for i, btn in enumerate(self.buttons):
            if btn.click(mouse_pos):
                # Deactivate all
                for b in self.buttons:
                    b.is_active = False
                btn.is_active = True
                self.selected = i
                return self.ALGORITHMS[i][0]
        return None
    
    def draw(self, screen: pygame.Surface, font: pygame.font.Font):
        for btn in self.buttons:
            btn.draw(screen, font)
    
    def get_selected(self) -> str:
        return self.ALGORITHMS[self.selected][0]


class AgentModeSelector:
    """Agent mode selection panel."""
    
    MODES = [
        ('Search', Theme.PRIMARY),
        ('Logic', Theme.SECONDARY),
        ('Prob', Theme.TERTIARY),
        ('Hybrid', Theme.WARNING),
    ]
    
    def __init__(self, x: int, y: int, width: int):
        self.x = x
        self.y = y
        self.width = width
        self.selected = 0
        self.buttons: List[Button] = []
        
        btn_width = width // len(self.MODES) - 5
        for i, (name, color) in enumerate(self.MODES):
            btn = Button(x + i * (btn_width + 5), y, btn_width, 35, name, color)
            self.buttons.append(btn)
        
        self.buttons[0].is_active = True
    
    def update(self, mouse_pos: Tuple[int, int]):
        for btn in self.buttons:
            btn.update(mouse_pos)
    
    def handle_click(self, mouse_pos: Tuple[int, int] = None) -> Optional[str]:
        if mouse_pos is None:
            mouse_pos = pygame.mouse.get_pos()
        for i, btn in enumerate(self.buttons):
            if btn.click(mouse_pos):
                for b in self.buttons:
                    b.is_active = False
                btn.is_active = True
                self.selected = i
                return self.MODES[i][0]
        return None
    
    def draw(self, screen: pygame.Surface, font: pygame.font.Font):
        for btn in self.buttons:
            btn.draw(screen, font)
    
    def get_selected(self) -> str:
        return self.MODES[self.selected][0]


# ============================================================================
# Main Interactive Application
# ============================================================================

class RoboMindInteractive:
    """
    Main interactive application for RoboMind.
    
    Features:
    - Grid editing (obstacles, start, goal)
    - Algorithm selection and visualization
    - Step-by-step or continuous execution
    - Performance comparison
    - Belief map visualization
    """
    
    def __init__(self, grid_width: int = 15, grid_height: int = 15, cell_size: int = 40):
        """Initialize the interactive application."""
        pygame.init()
        pygame.display.set_caption("🤖 RoboMind Interactive - AI Agent Simulator")
        
        # Grid dimensions
        self.grid_width = grid_width
        self.grid_height = grid_height
        self.cell_size = cell_size
        
        # Calculate window dimensions
        self.grid_pixel_width = grid_width * cell_size
        self.grid_pixel_height = grid_height * cell_size
        self.panel_width = 280
        self.screen_width = self.grid_pixel_width + self.panel_width + 40
        self.screen_height = max(self.grid_pixel_height + 100, 700)
        
        # Create display
        self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
        self.clock = pygame.time.Clock()
        
        # Load fonts
        self.fonts = {
            'title': pygame.font.Font(None, 36),
            'large': pygame.font.Font(None, 28),
            'medium': pygame.font.Font(None, 22),
            'small': pygame.font.Font(None, 18),
        }
        
        # Create environment
        self.env = GridWorld(grid_width, grid_height, cell_size)
        self.env.start = (0, 0)
        self.env.goal = (grid_height - 1, grid_width - 1)
        self.env.agent_pos = self.env.start
        
        # Add some initial obstacles for visual appeal
        self._add_initial_obstacles()
        
        # UI Components
        panel_x = self.grid_pixel_width + 30
        
        self.algorithm_selector = AlgorithmSelector(panel_x, 80, self.panel_width - 20)
        self.agent_mode_selector = AgentModeSelector(panel_x, 140, self.panel_width - 20)
        
        # Action buttons
        btn_y = 200
        btn_width = (self.panel_width - 30) // 2
        self.btn_run = Button(panel_x, btn_y, btn_width, 40, "▶ RUN", Theme.SUCCESS)
        self.btn_step = Button(panel_x + btn_width + 10, btn_y, btn_width, 40, "⏭ STEP", Theme.PRIMARY)
        
        btn_y += 50
        self.btn_reset = Button(panel_x, btn_y, btn_width, 40, "↺ RESET", Theme.WARNING)
        self.btn_clear = Button(panel_x + btn_width + 10, btn_y, btn_width, 40, "⊗ CLEAR", Theme.DANGER)
        
        btn_y += 50
        self.btn_random = Button(panel_x, btn_y, self.panel_width - 20, 40, 
                                 "🎲 RANDOM MAZE", Theme.SECONDARY)
        
        btn_y += 50
        self.btn_compare = Button(panel_x, btn_y, self.panel_width - 20, 40,
                                  "📊 COMPARE ALL", Theme.TERTIARY)
        
        # Statistics panel
        self.stats_panel = StatPanel(panel_x, btn_y + 60, self.panel_width - 20, 200, "📈 Statistics")
        self.stats_panel.update_stat("Algorithm", "-")
        self.stats_panel.update_stat("Path Length", "-")
        self.stats_panel.update_stat("Path Cost", "-")
        self.stats_panel.update_stat("Nodes Expanded", "-")
        self.stats_panel.update_stat("Time (ms)", "-")
        self.stats_panel.update_stat("Status", "Ready")
        
        # Visualization state
        self.visualization_active = False
        self.visualization_generator = None
        self.visualization_speed = 50  # ms between steps
        self.last_step_time = 0
        
        self.current_path: Optional[List[Tuple[int, int]]] = None
        self.frontier: set = set()
        self.explored: set = set()
        self.current_node: Optional[Tuple[int, int]] = None
        
        # Agent instances
        self.search_agent: Optional[SearchAgent] = None
        self.logic_agent: Optional[LogicAgent] = None
        self.prob_agent: Optional[ProbabilisticAgent] = None
        self.hybrid_agent: Optional[HybridAgent] = None
        self.active_agent = None
        self.agent_running = False
        
        # Belief map for visualization
        self.beliefs: Dict[Tuple[int, int], float] = {}
        self.show_beliefs = False
        
        # Interaction state
        self.dragging_start = False
        self.dragging_goal = False
        self.adding_obstacles = False
        self.removing_obstacles = False
        
        # Animation state
        self.animation_time = 0
        self.pulse_phase = 0
        
        # Comparison results
        self.comparison_results: Optional[Dict] = None
        self.show_comparison = False
        
        self.running = True
    
    def _add_initial_obstacles(self):
        """Add some initial obstacles for visual appeal."""
        # Create an interesting pattern
        obstacles = [
            (3, 3), (3, 4), (3, 5),
            (5, 7), (6, 7), (7, 7), (8, 7),
            (7, 3), (7, 4),
            (10, 10), (10, 11), (11, 10),
            (2, 10), (3, 10), (4, 10),
        ]
        for r, c in obstacles:
            if r < self.grid_height and c < self.grid_width:
                self.env.add_obstacle(r, c)
    
    def reset_visualization(self):
        """Reset visualization state."""
        self.visualization_active = False
        self.visualization_generator = None
        self.current_path = None
        self.frontier = set()
        self.explored = set()
        self.current_node = None
        self.env.reset()
        self.stats_panel.update_stat("Status", "Ready")
    
    def start_search_visualization(self, algorithm: str):
        """Start step-by-step search visualization."""
        self.reset_visualization()
        
        algo = algorithm.lower()
        if algo == 'bfs':
            self.visualization_generator = bfs_with_visualization(
                self.env, self.env.start, self.env.goal
            )
        elif algo == 'ucs':
            self.visualization_generator = ucs_with_visualization(
                self.env, self.env.start, self.env.goal
            )
        elif algo in ['a*', 'a*e']:
            heuristic = 'euclidean' if algo == 'a*e' else 'manhattan'
            self.visualization_generator = astar_with_visualization(
                self.env, self.env.start, self.env.goal, heuristic
            )
        
        self.visualization_active = True
        self.stats_panel.update_stat("Algorithm", algorithm)
        self.stats_panel.update_stat("Status", "Running...")
    
    def step_visualization(self) -> bool:
        """Execute one step of visualization. Returns False when done."""
        if not self.visualization_generator:
            return False
        
        try:
            state = next(self.visualization_generator)
            
            # Parse state based on algorithm
            if len(state) >= 4:
                self.current_node = state[0]
                self.frontier = state[1]
                self.explored = state[2]
                parent = state[3]
                found = state[-1]
                
                # Update environment visualization
                self.env.visited = self.explored
                if self.current_node:
                    self.env.agent_pos = self.current_node
                
                # Update stats
                self.stats_panel.update_stat("Nodes Expanded", str(len(self.explored)))
                
                if found:
                    # Reconstruct path
                    path = []
                    current = self.env.goal
                    while current is not None:
                        path.append(current)
                        current = parent.get(current)
                    path.reverse()
                    self.current_path = path
                    self.env.path = path
                    
                    self.stats_panel.update_stat("Path Length", str(len(path)))
                    self.stats_panel.update_stat("Status", "✓ Found!")
                    self.visualization_active = False
                    return False
                
                return True
            
        except StopIteration:
            self.stats_panel.update_stat("Status", "✗ No path")
            self.visualization_active = False
            return False
        
        return True
    
    def run_search_instant(self, algorithm: str):
        """Run search algorithm instantly and show results."""
        self.reset_visualization()
        
        start_time = time.time()
        
        algo = algorithm.lower()
        if algo == 'bfs':
            path, cost, expanded = bfs(self.env, self.env.start, self.env.goal)
        elif algo == 'ucs':
            path, cost, expanded = ucs(self.env, self.env.start, self.env.goal)
        elif algo in ['a*', 'a*e']:
            heuristic = 'euclidean' if algo == 'a*e' else 'manhattan'
            path, cost, expanded = astar(self.env, self.env.start, self.env.goal, heuristic)
        else:
            return
        
        elapsed = (time.time() - start_time) * 1000
        
        # Update display
        self.stats_panel.update_stat("Algorithm", algorithm)
        if path:
            self.current_path = path
            self.env.path = path
            self.stats_panel.update_stat("Path Length", str(len(path)))
            self.stats_panel.update_stat("Path Cost", f"{cost:.1f}")
            self.stats_panel.update_stat("Nodes Expanded", str(expanded))
            self.stats_panel.update_stat("Time (ms)", f"{elapsed:.2f}")
            self.stats_panel.update_stat("Status", "✓ Complete")
        else:
            self.stats_panel.update_stat("Status", "✗ No path found")
    
    def run_agent(self, mode: str):
        """Run an AI agent."""
        self.reset_visualization()
        
        if mode == "Search":
            self.search_agent = SearchAgent(self.env)
            path, cost, expanded = self.search_agent.search('astar')
            if path:
                self.current_path = path
                self.env.path = path
            self.stats_panel.update_stat("Algorithm", "Search Agent (A*)")
            self.stats_panel.update_stat("Path Length", str(len(path)) if path else "-")
            self.stats_panel.update_stat("Status", "✓ Complete" if path else "✗ Failed")
            
        elif mode == "Logic":
            self.logic_agent = LogicAgent(self.env)
            success, path = self.logic_agent.run(max_steps=200)
            if path:
                self.current_path = path
            self.stats_panel.update_stat("Algorithm", "Logic Agent")
            self.stats_panel.update_stat("Path Length", str(len(path)))
            self.stats_panel.update_stat("Nodes Expanded", str(len(self.logic_agent.kb.facts)))
            self.stats_panel.update_stat("Status", "✓ Goal!" if success else "Exploring...")
            
        elif mode == "Prob":
            self.prob_agent = ProbabilisticAgent(self.env)
            success, path = self.prob_agent.run(max_steps=200)
            if path:
                self.current_path = path
            self.beliefs = self.prob_agent.beliefs
            self.show_beliefs = True
            stats = self.prob_agent.get_statistics()
            self.stats_panel.update_stat("Algorithm", "Probabilistic Agent")
            self.stats_panel.update_stat("Path Length", str(stats['steps_taken']))
            self.stats_panel.update_stat("Nodes Expanded", str(stats['sensor_readings']))
            self.stats_panel.update_stat("Status", "✓ Goal!" if success else "✗ Stuck")
            
        elif mode == "Hybrid":
            self.hybrid_agent = HybridAgent(self.env)
            success, path = self.hybrid_agent.run(max_steps=200)
            if path:
                self.current_path = path
            self.beliefs = self.hybrid_agent.beliefs
            self.show_beliefs = True
            stats = self.hybrid_agent.get_statistics()
            self.stats_panel.update_stat("Algorithm", "Hybrid Agent")
            self.stats_panel.update_stat("Path Length", str(stats['steps_taken']))
            self.stats_panel.update_stat("Nodes Expanded", str(stats['facts_known']))
            self.stats_panel.update_stat("Status", "✓ Goal!" if success else "✗ Stuck")
    
    def compare_algorithms(self):
        """Compare all search algorithms."""
        self.comparison_results = {}
        
        algorithms = [
            ('BFS', 'bfs', None),
            ('UCS', 'ucs', None),
            ('A* (M)', 'astar', 'manhattan'),
            ('A* (E)', 'astar', 'euclidean'),
        ]
        
        for name, algo, heuristic in algorithms:
            start_time = time.time()
            
            if algo == 'bfs':
                path, cost, expanded = bfs(self.env, self.env.start, self.env.goal)
            elif algo == 'ucs':
                path, cost, expanded = ucs(self.env, self.env.start, self.env.goal)
            else:
                path, cost, expanded = astar(self.env, self.env.start, self.env.goal, heuristic)
            
            elapsed = (time.time() - start_time) * 1000
            
            self.comparison_results[name] = {
                'success': path is not None,
                'path_length': len(path) if path else 0,
                'cost': cost,
                'expanded': expanded,
                'time': elapsed
            }
        
        self.show_comparison = True
    
    def handle_grid_click(self, pos: Tuple[int, int], button: int):
        """Handle mouse click on the grid."""
        # Convert pixel position to grid cell
        col = pos[0] // self.cell_size
        row = pos[1] // self.cell_size
        
        if not (0 <= row < self.grid_height and 0 <= col < self.grid_width):
            return
        
        cell = (row, col)
        
        # Left click
        if button == 1:
            if cell == self.env.start:
                self.dragging_start = True
            elif cell == self.env.goal:
                self.dragging_goal = True
            else:
                # Toggle obstacle
                if self.env.grid[row][col] == 1:
                    self.env.grid[row][col] = 0
                    self.removing_obstacles = True
                else:
                    self.env.grid[row][col] = 1
                    self.adding_obstacles = True
        
        # Clear path when grid is modified
        self.reset_visualization()
    
    def handle_grid_drag(self, pos: Tuple[int, int]):
        """Handle mouse drag on the grid."""
        col = pos[0] // self.cell_size
        row = pos[1] // self.cell_size
        
        if not (0 <= row < self.grid_height and 0 <= col < self.grid_width):
            return
        
        cell = (row, col)
        
        if self.dragging_start and cell != self.env.goal:
            if self.env.grid[row][col] != 1:
                self.env.start = cell
                self.env.agent_pos = cell
        elif self.dragging_goal and cell != self.env.start:
            if self.env.grid[row][col] != 1:
                self.env.goal = cell
        elif self.adding_obstacles:
            if cell != self.env.start and cell != self.env.goal:
                self.env.grid[row][col] = 1
        elif self.removing_obstacles:
            self.env.grid[row][col] = 0
    
    def generate_random_maze(self):
        """Generate a random maze using recursive division."""
        # Clear grid
        self.env.grid = np.zeros((self.grid_height, self.grid_width), dtype=int)
        
        # Add random obstacles
        num_obstacles = int(self.grid_width * self.grid_height * 0.25)
        for _ in range(num_obstacles):
            r = random.randint(0, self.grid_height - 1)
            c = random.randint(0, self.grid_width - 1)
            if (r, c) != self.env.start and (r, c) != self.env.goal:
                self.env.grid[r][c] = 1
        
        # Ensure path exists (simple check)
        # Clear cells around start and goal
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                r1, c1 = self.env.start[0] + dr, self.env.start[1] + dc
                r2, c2 = self.env.goal[0] + dr, self.env.goal[1] + dc
                if 0 <= r1 < self.grid_height and 0 <= c1 < self.grid_width:
                    self.env.grid[r1][c1] = 0
                if 0 <= r2 < self.grid_height and 0 <= c2 < self.grid_width:
                    self.env.grid[r2][c2] = 0
        
        self.reset_visualization()
    
    def draw_grid(self):
        """Draw the grid with all visualizations."""
        for row in range(self.grid_height):
            for col in range(self.grid_width):
                x = col * self.cell_size
                y = row * self.cell_size
                cell = (row, col)
                rect = pygame.Rect(x, y, self.cell_size, self.cell_size)
                
                # Determine cell color
                if cell == self.env.start:
                    color = Theme.CELL_START
                elif cell == self.env.goal:
                    color = Theme.CELL_GOAL
                elif self.current_path and cell in self.current_path:
                    color = Theme.CELL_PATH
                elif cell == self.current_node:
                    color = Theme.CELL_CURRENT
                elif cell in self.frontier:
                    color = Theme.CELL_FRONTIER
                elif cell in self.explored:
                    color = Theme.CELL_VISITED
                elif self.env.grid[row][col] == 1:
                    color = Theme.CELL_OBSTACLE
                elif self.show_beliefs and cell in self.beliefs:
                    # Color by belief probability
                    prob = self.beliefs[cell]
                    r = int(60 + prob * 195)
                    g = int(80 - prob * 60)
                    b = int(120 - prob * 80)
                    color = (r, g, b)
                else:
                    color = Theme.CELL_FREE
                
                pygame.draw.rect(self.screen, color, rect)
                pygame.draw.rect(self.screen, Theme.GRID_LINE, rect, 1)
                
                # Draw belief probability text
                if self.show_beliefs and cell in self.beliefs and self.env.grid[row][col] != 1:
                    prob = self.beliefs[cell]
                    if prob > 0.01:
                        prob_text = self.fonts['small'].render(f"{prob:.0%}", True, Theme.TEXT_DIM)
                        self.screen.blit(prob_text, (x + 2, y + 2))
        
        # Draw agent with glow effect
        agent_row, agent_col = self.env.agent_pos
        center_x = agent_col * self.cell_size + self.cell_size // 2
        center_y = agent_row * self.cell_size + self.cell_size // 2
        radius = self.cell_size // 3
        
        # Pulsing glow
        glow_radius = int(radius * (1.3 + 0.1 * math.sin(self.pulse_phase)))
        glow_surf = pygame.Surface((glow_radius * 4, glow_radius * 4), pygame.SRCALPHA)
        for i in range(3):
            alpha = 80 - i * 25
            pygame.draw.circle(glow_surf, (*Theme.AGENT[:3], alpha),
                             (glow_radius * 2, glow_radius * 2), glow_radius - i * 3)
        self.screen.blit(glow_surf, (center_x - glow_radius * 2, center_y - glow_radius * 2))
        
        # Agent body
        pygame.draw.circle(self.screen, Theme.AGENT, (center_x, center_y), radius)
        pygame.draw.circle(self.screen, Theme.TEXT_BRIGHT, (center_x, center_y), radius, 2)
        
        # Eyes
        eye_offset = radius // 3
        pygame.draw.circle(self.screen, Theme.BG_DARK, (center_x - eye_offset, center_y - 2), 4)
        pygame.draw.circle(self.screen, Theme.BG_DARK, (center_x + eye_offset, center_y - 2), 4)
        pygame.draw.circle(self.screen, Theme.TEXT_BRIGHT, (center_x - eye_offset, center_y - 2), 2)
        pygame.draw.circle(self.screen, Theme.TEXT_BRIGHT, (center_x + eye_offset, center_y - 2), 2)
    
    def draw_ui(self):
        """Draw the UI panel."""
        panel_x = self.grid_pixel_width + 30  # Must match button initialization!
        
        # Panel background (starts a bit before buttons for margin)
        panel_rect = pygame.Rect(self.grid_pixel_width + 10, 0, self.panel_width + 20, self.screen_height)
        pygame.draw.rect(self.screen, Theme.BG_LIGHT, panel_rect)
        pygame.draw.line(self.screen, Theme.PRIMARY_DARK, 
                        (self.grid_pixel_width + 10, 0), (self.grid_pixel_width + 10, self.screen_height), 2)
        
        # Title
        title = self.fonts['title'].render("🤖 RoboMind", True, Theme.PRIMARY)
        self.screen.blit(title, (panel_x + 10, 20))
        
        subtitle = self.fonts['small'].render("AI Agent Simulator", True, Theme.TEXT_DIM)
        self.screen.blit(subtitle, (panel_x + 10, 50))
        
        # Algorithm label
        algo_label = self.fonts['medium'].render("Algorithm:", True, Theme.TEXT_NORMAL)
        self.screen.blit(algo_label, (panel_x + 10, 60))
        
        # Algorithm selector
        self.algorithm_selector.draw(self.screen, self.fonts['small'])
        
        # Agent mode label
        mode_label = self.fonts['medium'].render("Agent Mode:", True, Theme.TEXT_NORMAL)
        self.screen.blit(mode_label, (panel_x + 10, 120))
        
        # Agent mode selector
        self.agent_mode_selector.draw(self.screen, self.fonts['small'])
        
        # Buttons
        self.btn_run.draw(self.screen, self.fonts['medium'])
        self.btn_step.draw(self.screen, self.fonts['medium'])
        self.btn_reset.draw(self.screen, self.fonts['medium'])
        self.btn_clear.draw(self.screen, self.fonts['medium'])
        self.btn_random.draw(self.screen, self.fonts['medium'])
        self.btn_compare.draw(self.screen, self.fonts['medium'])
        
        # Stats panel
        self.stats_panel.draw(self.screen, self.fonts)
        
        # Instructions at bottom
        instructions = [
            "🖱️ Click: Toggle obstacle",
            "🔄 Drag: Move start/goal",
            "Space: Step | Enter: Run",
            "R: Reset | C: Clear | M: Maze",
        ]
        y = self.screen_height - 90
        for instruction in instructions:
            text = self.fonts['small'].render(instruction, True, Theme.TEXT_DIM)
            self.screen.blit(text, (panel_x + 10, y))
            y += 18
    
    def draw_comparison_overlay(self):
        """Draw algorithm comparison results overlay."""
        if not self.comparison_results:
            return
        
        # Semi-transparent overlay
        overlay = pygame.Surface((self.screen_width, self.screen_height), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 200))
        self.screen.blit(overlay, (0, 0))
        
        # Results panel
        panel_width = 500
        panel_height = 300
        panel_x = (self.screen_width - panel_width) // 2
        panel_y = (self.screen_height - panel_height) // 2
        
        pygame.draw.rect(self.screen, Theme.BG_PANEL, 
                        (panel_x, panel_y, panel_width, panel_height),
                        border_radius=15)
        pygame.draw.rect(self.screen, Theme.PRIMARY, 
                        (panel_x, panel_y, panel_width, panel_height), 
                        2, border_radius=15)
        
        # Title
        title = self.fonts['title'].render("📊 Algorithm Comparison", True, Theme.PRIMARY)
        self.screen.blit(title, (panel_x + 20, panel_y + 20))
        
        # Headers
        headers = ["Algorithm", "Path", "Cost", "Expanded", "Time (ms)"]
        x_positions = [30, 120, 200, 280, 390]
        
        for header, x_off in zip(headers, x_positions):
            text = self.fonts['medium'].render(header, True, Theme.TEXT_DIM)
            self.screen.blit(text, (panel_x + x_off, panel_y + 70))
        
        # Data rows
        y = panel_y + 100
        for name, data in self.comparison_results.items():
            color = Theme.SUCCESS if data['success'] else Theme.DANGER
            
            texts = [
                name,
                str(data['path_length']) if data['success'] else "-",
                f"{data['cost']:.1f}" if data['success'] else "-",
                str(data['expanded']) if data['success'] else "-",
                f"{data['time']:.2f}" if data['success'] else "-",
            ]
            
            for text, x_off in zip(texts, x_positions):
                surf = self.fonts['medium'].render(text, True, color)
                self.screen.blit(surf, (panel_x + x_off, y))
            
            y += 30
        
        # Close instruction
        close_text = self.fonts['small'].render("Press any key to close", True, Theme.TEXT_DIM)
        self.screen.blit(close_text, (panel_x + panel_width // 2 - 60, panel_y + panel_height - 30))
    
    def handle_events(self):
        """Handle all pygame events."""
        mouse_pos = pygame.mouse.get_pos()
        
        # Update UI components
        self.algorithm_selector.update(mouse_pos)
        self.agent_mode_selector.update(mouse_pos)
        self.btn_run.update(mouse_pos)
        self.btn_step.update(mouse_pos)
        self.btn_reset.update(mouse_pos)
        self.btn_clear.update(mouse_pos)
        self.btn_random.update(mouse_pos)
        self.btn_compare.update(mouse_pos)
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            
            elif event.type == pygame.KEYDOWN:
                if self.show_comparison:
                    self.show_comparison = False
                    continue
                
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                elif event.key == pygame.K_SPACE:
                    # Step visualization
                    if not self.visualization_active:
                        algo = self.algorithm_selector.get_selected()
                        self.start_search_visualization(algo)
                    else:
                        self.step_visualization()
                elif event.key == pygame.K_RETURN:
                    # Run instantly
                    mode = self.agent_mode_selector.get_selected()
                    if mode == "Search":
                        algo = self.algorithm_selector.get_selected()
                        self.run_search_instant(algo)
                    else:
                        self.run_agent(mode)
                elif event.key == pygame.K_r:
                    self.reset_visualization()
                elif event.key == pygame.K_c:
                    self.env.grid = np.zeros((self.grid_height, self.grid_width), dtype=int)
                    self.reset_visualization()
                elif event.key == pygame.K_m:
                    self.generate_random_maze()
                elif event.key == pygame.K_b:
                    self.show_beliefs = not self.show_beliefs
            
            elif event.type == pygame.MOUSEBUTTONDOWN:
                # Get click position
                click_pos = pygame.mouse.get_pos()
                
                # Check button clicks (pass click position for accurate detection)
                if self.btn_run.click(click_pos):
                    mode = self.agent_mode_selector.get_selected()
                    if mode == "Search":
                        algo = self.algorithm_selector.get_selected()
                        self.run_search_instant(algo)
                    else:
                        self.run_agent(mode)
                
                elif self.btn_step.click(click_pos):
                    if not self.visualization_active:
                        algo = self.algorithm_selector.get_selected()
                        self.start_search_visualization(algo)
                    else:
                        self.step_visualization()
                
                elif self.btn_reset.click(click_pos):
                    self.reset_visualization()
                
                elif self.btn_clear.click(click_pos):
                    self.env.grid = np.zeros((self.grid_height, self.grid_width), dtype=int)
                    self.reset_visualization()
                
                elif self.btn_random.click(click_pos):
                    self.generate_random_maze()
                
                elif self.btn_compare.click(click_pos):
                    self.compare_algorithms()
                
                else:
                    # Check algorithm selector
                    self.algorithm_selector.handle_click(click_pos)
                    self.agent_mode_selector.handle_click(click_pos)
                    
                    # Check grid click
                    if click_pos[0] < self.grid_pixel_width and click_pos[1] < self.grid_pixel_height:
                        self.handle_grid_click(click_pos, event.button)
            
            elif event.type == pygame.MOUSEBUTTONUP:
                self.dragging_start = False
                self.dragging_goal = False
                self.adding_obstacles = False
                self.removing_obstacles = False
            
            elif event.type == pygame.MOUSEMOTION:
                if pygame.mouse.get_pressed()[0]:
                    if mouse_pos[0] < self.grid_pixel_width and mouse_pos[1] < self.grid_pixel_height:
                        self.handle_grid_drag(mouse_pos)
    
    def update(self):
        """Update game state."""
        self.animation_time += 1
        self.pulse_phase += 0.1
        
        # Auto-step visualization
        if self.visualization_active:
            current_time = pygame.time.get_ticks()
            if current_time - self.last_step_time > self.visualization_speed:
                self.step_visualization()
                self.last_step_time = current_time
    
    def draw(self):
        """Draw everything."""
        # Clear screen
        self.screen.fill(Theme.BG_DARK)
        
        # Draw grid
        self.draw_grid()
        
        # Draw UI panel
        self.draw_ui()
        
        # Draw comparison overlay if active
        if self.show_comparison:
            self.draw_comparison_overlay()
        
        # Update display
        pygame.display.flip()
    
    def run(self):
        """Main application loop."""
        print("\n" + "=" * 60)
        print("  🤖 RoboMind Interactive Started!")
        print("=" * 60)
        print("\n📋 Controls:")
        print("  • Click on grid to add/remove obstacles")
        print("  • Drag start (green) or goal (red) to move them")
        print("  • Use buttons or keyboard shortcuts:")
        print("    - SPACE: Step through visualization")
        print("    - ENTER: Run algorithm instantly")
        print("    - R: Reset | C: Clear | M: Random maze")
        print("    - B: Toggle belief visualization")
        print("\n🎯 Select an algorithm and click RUN or STEP!")
        print("=" * 60 + "\n")
        
        while self.running:
            self.handle_events()
            self.update()
            self.draw()
            self.clock.tick(60)
        
        pygame.quit()
        print("\n👋 Thanks for using RoboMind Interactive!")


# ============================================================================
# Entry Point
# ============================================================================

def main():
    """Main entry point."""
    print("""
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║     ██████╗  ██████╗ ██████╗  ██████╗ ███╗   ███╗██╗███╗  ██║
║     ██╔══██╗██╔═══██╗██╔══██╗██╔═══██╗████╗ ████║██║████╗ ██║
║     ██████╔╝██║   ██║██████╔╝██║   ██║██╔████╔██║██║██╔██╗██║
║     ██╔══██╗██║   ██║██╔══██╗██║   ██║██║╚██╔╝██║██║██║╚████║
║     ██║  ██║╚██████╔╝██████╔╝╚██████╔╝██║ ╚═╝ ██║██║██║ ╚███║
║     ╚═╝  ╚═╝ ╚═════╝ ╚═════╝  ╚═════╝ ╚═╝     ╚═╝╚═╝╚═╝  ╚══╝
║                                                              ║
║              🤖 AI Agent Simulator - SE444                   ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    app = RoboMindInteractive(grid_width=15, grid_height=15, cell_size=40)
    app.run()


if __name__ == "__main__":
    main()

