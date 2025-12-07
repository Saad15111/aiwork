"""
RoboMind - Main Entry Point
SE444 - Artificial Intelligence Course Project

A comprehensive AI agent simulation platform demonstrating:
- Search Algorithms (BFS, UCS, A*)
- Logical Reasoning (Knowledge Base + Inference)
- Probabilistic Reasoning (Bayesian Updates)
- Hybrid Integration (All combined)

Run modes:
    python main.py                    # Welcome message & help
    python main.py --demo             # Environment demo (arrow keys)
    python main.py --interactive      # Full interactive GUI (RECOMMENDED!)
    python main.py --test-search      # Test search algorithms
    python main.py --test-logic       # Test logic agent
    python main.py --test-probability # Test probabilistic agent
    python main.py --test-hybrid      # Test hybrid agent
    python main.py --test-all         # Run all tests
    python main.py --compare          # Compare all search algorithms
    python main.py --experiment       # Run comprehensive experiments
"""

import argparse
import sys
import time
from environment import GridWorld, demo as env_demo

# Import agents
from agents.search_agent import SearchAgent
from agents.logic_agent import LogicAgent
from agents.probabilistic_agent import ProbabilisticAgent
from agents.hybrid_agent import HybridAgent


def print_header(title, char="="):
    """Print a formatted header."""
    line = char * 60
    print("\n" + line)
    print("  " + title)
    print(line + "\n")


def print_success(msg):
    print("  ✅ " + msg)


def print_error(msg):
    print("  ❌ " + msg)


def print_warning(msg):
    print("  ⚠️  " + msg)


def print_info(msg):
    print("  ℹ️  " + msg)


def run_demo():
    """Run environment demonstration."""
    print_header("🎮 RoboMind Environment Demo")
    print("This demo shows the grid world environment.")
    print("Use arrow keys to move the agent manually.")
    print("Press 'R' to reset to start position.\n")
    env_demo()


def run_interactive():
    """Run the full interactive GUI."""
    print_header("🤖 RoboMind Interactive")
    try:
        from robomind_interactive import main as interactive_main
        interactive_main()
    except ImportError as e:
        print_error("Could not import interactive module: " + str(e))
        print_info("Make sure pygame is installed: pip install pygame")


def test_search():
    """Test search algorithms with comprehensive output."""
    print_header("🔍 Testing Search Algorithms")
    
    # Create environment
    env = GridWorld(width=12, height=12, cell_size=50)
    
    # Add obstacles
    obstacles = [
        (2, 2), (2, 3), (2, 4), (2, 5),
        (5, 5), (5, 6), (5, 7), (5, 8),
        (8, 2), (8, 3), (8, 4),
        (4, 9), (5, 9), (6, 9),
    ]
    for r, c in obstacles:
        env.add_obstacle(r, c)
    
    env.start = (0, 0)
    env.goal = (11, 11)
    
    print("📍 Grid Size: {}x{}".format(env.width, env.height))
    print("🟢 Start: {}".format(env.start))
    print("🔴 Goal: {}".format(env.goal))
    print("⬛ Obstacles: {}\n".format(len(obstacles)))
    
    # Create agent
    agent = SearchAgent(env)
    
    # Test each algorithm
    algorithms = [
        ('BFS', 'bfs', None),
        ('UCS', 'ucs', None),
        ('A* (Manhattan)', 'astar', 'manhattan'),
        ('A* (Euclidean)', 'astar', 'euclidean'),
    ]
    
    results = []
    all_passed = True
    
    for name, algo, heuristic in algorithms:
        print("Testing {}...".format(name))
        env.reset()
        
        try:
            start_time = time.time()
            if heuristic:
                path, cost, expanded = agent.search(algo, heuristic)
            else:
                path, cost, expanded = agent.search(algo)
            elapsed = (time.time() - start_time) * 1000
            
            if path:
                print_success("Path found! Length: {}, Cost: {:.1f}, Expanded: {}, Time: {:.2f}ms".format(
                    len(path), cost, expanded, elapsed))
                results.append({
                    'name': name,
                    'success': True,
                    'path_length': len(path),
                    'cost': cost,
                    'expanded': expanded,
                    'time': elapsed
                })
            else:
                print_error("No path found")
                results.append({'name': name, 'success': False})
                all_passed = False
                
        except Exception as e:
            print_error("Error: " + str(e))
            results.append({'name': name, 'success': False, 'error': str(e)})
            all_passed = False
    
    # Summary table
    print("\n" + "-" * 70)
    print("{:<18} {:<10} {:<8} {:<8} {:<10} {:<10}".format(
        'Algorithm', 'Status', 'Path', 'Cost', 'Expanded', 'Time'))
    print("-" * 70)
    
    for r in results:
        if r['success']:
            print("{:<18} {:<10} {:<8} {:<8.1f} {:<10} {:.2f}ms".format(
                r['name'], '✅', r['path_length'], r['cost'], r['expanded'], r['time']))
        else:
            print("{:<18} {:<10} {:<8} {:<8} {:<10} {:<10}".format(
                r['name'], '❌', '-', '-', '-', '-'))
    
    print("-" * 70)
    
    if all_passed:
        # Find best algorithm
        successful = [r for r in results if r['success']]
        best_expanded = min(successful, key=lambda x: x['expanded'])
        print("\n🏆 Most Efficient: {} ({} nodes)".format(
            best_expanded['name'], best_expanded['expanded']))
    
    return all_passed


def test_logic():
    """Test logic-based agent."""
    print_header("🧠 Testing Logic Agent")
    
    # Create environment
    env = GridWorld(width=10, height=10, cell_size=50)
    
    obstacles = [(2, 2), (2, 3), (3, 2), (5, 5), (5, 6), (6, 5)]
    for r, c in obstacles:
        env.add_obstacle(r, c)
    
    env.start = (0, 0)
    env.goal = (9, 9)
    
    print("📍 Grid Size: {}x{}".format(env.width, env.height))
    print("🟢 Start: {}".format(env.start))
    print("🔴 Goal: {}".format(env.goal))
    print("⬛ Obstacles: {}\n".format(len(obstacles)))
    
    # Create and run agent
    agent = LogicAgent(env)
    
    print("Running Logic Agent...")
    start_time = time.time()
    success, path = agent.run(max_steps=200)
    elapsed = (time.time() - start_time) * 1000
    
    if success:
        print_success("Goal reached in {} steps!".format(len(path)))
    else:
        print_warning("Did not reach goal. Explored {} cells.".format(len(path)))
    
    # Statistics
    print("\n📊 Statistics:")
    print("   Steps Taken: {}".format(len(path)))
    print("   Cells Explored: {}".format(len(agent.get_explored_cells())))
    print("   Safe Cells Known: {}".format(len(agent.get_known_safe_cells())))
    print("   Obstacles Found: {}".format(len(agent.get_known_obstacles())))
    print("   KB Facts: {}".format(len(agent.kb.facts)))
    print("   Time: {:.2f}ms".format(elapsed))
    
    return success


def test_probability():
    """Test probabilistic agent."""
    print_header("🎲 Testing Probabilistic Agent")
    
    # Create environment
    env = GridWorld(width=10, height=10, cell_size=50)
    
    obstacles = [(2, 3), (3, 3), (4, 3), (5, 6), (6, 6), (7, 6), (4, 8)]
    for r, c in obstacles:
        env.add_obstacle(r, c)
    
    env.start = (0, 0)
    env.goal = (9, 9)
    
    print("📍 Grid Size: {}x{}".format(env.width, env.height))
    print("🟢 Start: {}".format(env.start))
    print("🔴 Goal: {}".format(env.goal))
    print("⬛ Obstacles: {}".format(len(obstacles)))
    print("🎯 Sensor Accuracy: 85%\n")
    
    # Create and run agent
    agent = ProbabilisticAgent(env, sensor_accuracy=0.85)
    
    print("Running Probabilistic Agent...")
    start_time = time.time()
    success, path = agent.run(max_steps=200)
    elapsed = (time.time() - start_time) * 1000
    
    stats = agent.get_statistics()
    
    if success:
        print_success("Goal reached in {} steps!".format(stats['steps_taken']))
    else:
        print_warning("Did not reach goal. Took {} steps.".format(stats['steps_taken']))
    
    print("\n📊 Statistics:")
    print("   Steps Taken: {}".format(stats['steps_taken']))
    print("   Sensor Readings: {}".format(stats['sensor_readings']))
    print("   Prediction Accuracy: {:.1%}".format(stats['prediction_accuracy']))
    print("   Final Entropy: {:.2f} bits".format(stats['current_entropy']))
    print("   Time: {:.2f}ms".format(elapsed))
    
    return success


def test_hybrid():
    """Test hybrid agent."""
    print_header("🤖 Testing Hybrid Agent")
    
    # Create environment
    env = GridWorld(width=12, height=12, cell_size=50)
    
    obstacles = [
        (2, 2), (2, 3), (2, 4), (2, 5),
        (5, 5), (5, 6), (5, 7),
        (8, 3), (8, 4), (9, 4),
        (4, 9), (5, 9),
    ]
    for r, c in obstacles:
        env.add_obstacle(r, c)
    
    env.start = (0, 0)
    env.goal = (11, 11)
    
    print("📍 Grid Size: {}x{}".format(env.width, env.height))
    print("🟢 Start: {}".format(env.start))
    print("🔴 Goal: {}".format(env.goal))
    print("⬛ Obstacles: {}".format(len(obstacles)))
    print("🎯 Sensor Accuracy: 90%\n")
    
    # Create and run agent
    agent = HybridAgent(env, sensor_accuracy=0.9)
    
    print("Running Hybrid Agent...")
    start_time = time.time()
    success, path = agent.run(max_steps=300)
    elapsed = (time.time() - start_time) * 1000
    
    stats = agent.get_statistics()
    
    if success:
        print_success("Goal reached in {} steps!".format(stats['steps_taken']))
    else:
        print_warning("Did not reach goal. Took {} steps.".format(stats['steps_taken']))
    
    print("\n📊 Statistics:")
    print("   Steps Taken: {}".format(stats['steps_taken']))
    print("   Final Mode: {}".format(stats['current_mode']))
    print("\n🧠 Reasoning Breakdown:")
    print("   Search Decisions: {}".format(stats['search_decisions']))
    print("   Logic Decisions: {}".format(stats['logic_decisions']))
    print("   Probability Decisions: {}".format(stats['probability_decisions']))
    print("\n📡 Sensing & Inference:")
    print("   Sensor Readings: {}".format(stats['sensor_readings']))
    print("   Facts Inferred: {}".format(stats['inference_count']))
    print("   KB Facts: {}".format(stats['facts_known']))
    print("   Final Entropy: {:.2f} bits".format(stats['current_entropy']))
    print("   Time: {:.2f}ms".format(elapsed))
    
    # Compare with pure search
    print("\n📊 Comparison with Pure A*:")
    search_agent = SearchAgent(env)
    env.agent_pos = env.start
    search_path, search_cost, search_expanded = search_agent.search('astar')
    
    if search_path:
        print("   A* Path Length: {}".format(len(search_path)))
        print("   Hybrid Path Length: {}".format(len(path)))
        efficiency = (len(search_path) / len(path)) * 100 if path else 0
        print("   Efficiency vs Optimal: {:.1f}%".format(efficiency))
    
    return success


def test_all():
    """Run all tests."""
    print_header("🧪 Running All Tests", "═")
    
    results = {
        'Search': test_search(),
        'Logic': test_logic(),
        'Probability': test_probability(),
        'Hybrid': test_hybrid(),
    }
    
    # Final summary
    print_header("📋 Test Summary", "═")
    
    all_passed = True
    for name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print("   {}: {}".format(name, status))
        if not passed:
            all_passed = False
    
    if all_passed:
        print("\n🎉 All tests passed successfully!")
    else:
        print("\n⚠️ Some tests did not pass completely.")
    
    return all_passed


def compare_algorithms():
    """Run comprehensive algorithm comparison."""
    print_header("📊 Algorithm Comparison Study")
    
    # Test on multiple grid sizes
    sizes = [(8, 8), (12, 12), (16, 16)]
    
    for width, height in sizes:
        print("\n📐 Grid Size: {}x{}".format(width, height))
        print("-" * 50)
        
        env = GridWorld(width=width, height=height)
        env.add_random_obstacles(int(width * height * 0.2))
        env.start = (0, 0)
        env.goal = (height - 1, width - 1)
        
        agent = SearchAgent(env)
        results = agent.compare_algorithms()
        
        print("{:<20} {:<8} {:<8} {:<10}".format('Algorithm', 'Path', 'Cost', 'Expanded'))
        print("-" * 50)
        
        for name, data in results.items():
            if data.get('success'):
                print("{:<20} {:<8} {:<8.1f} {:<10}".format(
                    name, data['path_length'], data['cost'], data['expanded']))
            else:
                print("{:<20} {:<8} {:<8} {:<10}".format(name, 'FAIL', '-', '-'))


def run_experiments():
    """Run comprehensive experiments for the project report."""
    print_header("🔬 Running Experiments", "═")
    
    print("This will run comprehensive experiments for your project report.")
    print("Results will be saved and can be used for analysis.\n")
    
    # Experiment 1: Search algorithm scaling
    print("📈 Experiment 1: Search Algorithm Scaling")
    print("-" * 50)
    
    sizes = [5, 8, 10, 12, 15, 20]
    
    for size in sizes:
        env = GridWorld(width=size, height=size)
        env.add_random_obstacles(int(size * size * 0.2))
        env.start = (0, 0)
        env.goal = (size - 1, size - 1)
        
        agent = SearchAgent(env)
        
        # Test A*
        try:
            _, cost, expanded = agent.search('astar')
            print("   {}x{}: A* expanded {} nodes".format(size, size, expanded))
        except:
            print("   {}x{}: No path found".format(size, size))
    
    # Experiment 2: Sensor accuracy impact
    print("\n📈 Experiment 2: Sensor Accuracy Impact (Probabilistic Agent)")
    print("-" * 50)
    
    accuracies = [0.7, 0.8, 0.85, 0.9, 0.95]
    
    env = GridWorld(width=10, height=10)
    obstacles = [(3, 3), (3, 4), (4, 3), (6, 6), (6, 7), (7, 6)]
    for r, c in obstacles:
        env.add_obstacle(r, c)
    env.start = (0, 0)
    env.goal = (9, 9)
    
    for acc in accuracies:
        agent = ProbabilisticAgent(env, sensor_accuracy=acc)
        success, path = agent.run(max_steps=150)
        stats = agent.get_statistics()
        
        status = '✅' if success else '❌'
        print("   Accuracy {:.0%}: Steps={}, Pred Acc={:.1%}, {}".format(
            acc, stats['steps_taken'], stats['prediction_accuracy'], status))
    
    print("\n✨ Experiments complete!")
    print("Use these results for your IEEE report and analysis.")


def show_welcome():
    """Show welcome message and usage instructions."""
    print("""
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║     ██████╗  ██████╗ ██████╗  ██████╗ ███╗   ███╗██╗███╗   ██╗   ║
║     ██╔══██╗██╔═══██╗██╔══██╗██╔═══██╗████╗ ████║██║████╗  ██║   ║
║     ██████╔╝██║   ██║██████╔╝██║   ██║██╔████╔██║██║██╔██╗ ██║   ║
║     ██╔══██╗██║   ██║██╔══██╗██║   ██║██║╚██╔╝██║██║██║╚████║   ║
║     ██║  ██║╚██████╔╝██████╔╝╚██████╔╝██║ ╚═╝ ██║██║██║ ╚███║   ║
║     ╚═╝  ╚═╝ ╚═════╝ ╚═════╝  ╚═════╝ ╚═╝     ╚═╝╚═╝╚═╝  ╚══║   ║
║                                                                  ║
║              🤖 SE444 - Artificial Intelligence                  ║
║                    Course Project                                ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝

Welcome to RoboMind! A rational AI agent simulation platform.

🚀 QUICK START:
   python main.py --interactive     Launch the interactive GUI (RECOMMENDED!)
   python main.py --demo            Try the basic environment demo

📋 TESTING:
   python main.py --test-search      Test search algorithms (BFS, UCS, A*)
   python main.py --test-logic       Test logic-based reasoning
   python main.py --test-probability Test probabilistic reasoning
   python main.py --test-hybrid      Test hybrid integration
   python main.py --test-all         Run all tests

📊 ANALYSIS:
   python main.py --compare          Compare all search algorithms
   python main.py --experiment       Run experiments for report

📖 For more information, see README.md and QUICKSTART.md

💡 Tip: Start with --interactive for the best experience!
""")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="RoboMind - SE444 AI Course Project",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --interactive      # Launch interactive GUI
  python main.py --demo             # Run environment demo  
  python main.py --test-search      # Test search algorithms
  python main.py --test-all         # Run all tests
  python main.py --compare          # Compare algorithms
        """
    )
    
    parser.add_argument('--demo', action='store_true',
                       help='Run environment demonstration')
    parser.add_argument('--interactive', '-i', action='store_true',
                       help='Launch interactive GUI (RECOMMENDED)')
    parser.add_argument('--test-search', action='store_true',
                       help='Test search algorithms')
    parser.add_argument('--test-logic', action='store_true',
                       help='Test logic-based agent')
    parser.add_argument('--test-probability', action='store_true',
                       help='Test probabilistic agent')
    parser.add_argument('--test-hybrid', action='store_true',
                       help='Test hybrid agent')
    parser.add_argument('--test-all', action='store_true',
                       help='Run all tests')
    parser.add_argument('--compare', action='store_true',
                       help='Compare all algorithms')
    parser.add_argument('--experiment', action='store_true',
                       help='Run experiments for report')
    
    args = parser.parse_args()
    
    # If no arguments, show welcome
    if len(sys.argv) == 1:
        show_welcome()
        return
    
    # Run requested mode
    if args.demo:
        run_demo()
    elif args.interactive:
        run_interactive()
    elif args.test_search:
        test_search()
    elif args.test_logic:
        test_logic()
    elif args.test_probability:
        test_probability()
    elif args.test_hybrid:
        test_hybrid()
    elif args.test_all:
        test_all()
    elif args.compare:
        compare_algorithms()
    elif args.experiment:
        run_experiments()


if __name__ == "__main__":
    main()
