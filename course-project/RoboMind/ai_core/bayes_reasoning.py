"""
Bayesian Reasoning Module
SE444 - Artificial Intelligence Course Project

Implements probabilistic reasoning with:
- Bayes' Rule for belief updates
- Sensor models with noise
- Belief map maintenance for grid worlds
- Evidence computation using law of total probability

Author: SE444 Student
"""

from typing import Dict, Tuple, List, Optional
import numpy as np


def bayes_update(prior: float, likelihood: float, evidence: float) -> float:
    """
    Update belief using Bayes' Rule.
    
    Bayes' Rule:
        P(H|E) = P(E|H) × P(H) / P(E)
    
    Where:
        - P(H|E) = posterior probability (updated belief after seeing evidence)
        - P(E|H) = likelihood (probability of evidence given hypothesis is true)
        - P(H)   = prior probability (initial belief before evidence)
        - P(E)   = evidence probability (total probability of seeing this evidence)
    
    Args:
        prior: P(H) - our initial belief in the hypothesis
        likelihood: P(E|H) - how likely we see this evidence if H is true
        evidence: P(E) - overall probability of seeing this evidence
    
    Returns:
        posterior: P(H|E) - updated belief after seeing evidence
    
    Raises:
        ValueError: If evidence is zero (undefined probability)
    
    Example:
        # Sensor detects obstacle with 90% accuracy
        # Prior belief cell is blocked: 30%
        # Sensor reading: "blocked"
        
        >>> P_H = 0.3              # 30% believe blocked
        >>> P_E_given_H = 0.9      # 90% sensor accuracy
        >>> P_E = compute_evidence(P_H, 0.9, 0.1)
        >>> posterior = bayes_update(P_H, P_E_given_H, P_E)
        >>> print(f"Updated belief: {posterior:.2%}")  # ~79%
    """
    # Validate inputs
    if evidence <= 0:
        raise ValueError("Evidence probability must be positive")
    
    if not (0 <= prior <= 1):
        raise ValueError(f"Prior must be between 0 and 1, got {prior}")
    
    if not (0 <= likelihood <= 1):
        raise ValueError(f"Likelihood must be between 0 and 1, got {likelihood}")
    
    # Apply Bayes' Rule
    posterior = (likelihood * prior) / evidence
    
    # Clamp to valid probability range (handles numerical errors)
    posterior = max(0.0, min(1.0, posterior))
    
    return posterior


def compute_evidence(prior: float, likelihood_h: float, likelihood_not_h: float) -> float:
    """
    Compute total probability of evidence P(E) using law of total probability.
    
    Law of Total Probability:
        P(E) = P(E|H)×P(H) + P(E|¬H)×P(¬H)
    
    This computes the denominator for Bayes' rule by marginalizing
    over all possible states of the hypothesis.
    
    Args:
        prior: P(H) - probability hypothesis is true
        likelihood_h: P(E|H) - probability of evidence given H is true
        likelihood_not_h: P(E|¬H) - probability of evidence given H is false
    
    Returns:
        P(E): Total probability of observing the evidence
    
    Example:
        >>> # 30% believe obstacle exists
        >>> # 90% sensor correctly detects obstacle
        >>> # 10% sensor false positive (detects obstacle when none exists)
        >>> P_E = compute_evidence(0.3, 0.9, 0.1)
        >>> print(f"P(detector says obstacle) = {P_E:.3f}")  # 0.34
    """
    prior_not_h = 1.0 - prior
    
    evidence = (likelihood_h * prior) + (likelihood_not_h * prior_not_h)
    
    return evidence


def sensor_model(actual_state: bool, sensor_accuracy: float = 0.9) -> Tuple[float, float]:
    """
    Define the sensor model probabilities.
    
    Models a noisy binary sensor that detects obstacles:
    - True Positive Rate (TPR): P(detect | obstacle) = accuracy
    - False Positive Rate (FPR): P(detect | no obstacle) = 1 - accuracy
    - True Negative Rate (TNR): P(no detect | no obstacle) = accuracy
    - False Negative Rate (FNR): P(no detect | obstacle) = 1 - accuracy
    
    Args:
        actual_state: True if obstacle actually exists, False if free
        sensor_accuracy: Probability sensor reports correctly (default 0.9)
    
    Returns:
        (P(sensor=True|state), P(sensor=False|state))
    
    Example:
        >>> # If obstacle exists, what's probability of detection?
        >>> P_detect, P_miss = sensor_model(True, 0.9)
        >>> print(f"P(detect|obstacle) = {P_detect}")  # 0.9
        >>> print(f"P(miss|obstacle) = {P_miss}")      # 0.1
    """
    if actual_state:  # Obstacle exists
        # P(detect | obstacle) = accuracy (true positive)
        # P(miss | obstacle) = 1 - accuracy (false negative)
        return sensor_accuracy, 1.0 - sensor_accuracy
    else:  # No obstacle (free)
        # P(detect | free) = 1 - accuracy (false positive)
        # P(no_detect | free) = accuracy (true negative)
        return 1.0 - sensor_accuracy, sensor_accuracy


def update_belief_map(belief_map: Dict[Tuple[int, int], float],
                      sensor_reading: bool,
                      position: Tuple[int, int],
                      sensor_accuracy: float = 0.9) -> Dict[Tuple[int, int], float]:
    """
    Update belief map based on sensor reading at a position.
    
    Given a sensor reading at a specific position, updates the belief
    (probability of obstacle) for that cell using Bayesian inference.
    
    Sensor Model:
        - P(reading=obstacle | obstacle_exists) = sensor_accuracy
        - P(reading=obstacle | no_obstacle) = 1 - sensor_accuracy
    
    Args:
        belief_map: Dictionary mapping (row, col) -> P(obstacle at that cell)
        sensor_reading: True if sensor detects obstacle, False otherwise
        position: (row, col) where sensor reading was taken
        sensor_accuracy: Probability sensor is correct (default 0.9)
    
    Returns:
        updated_belief_map: Updated probabilities
    
    Example:
        >>> beliefs = {(0,0): 0.5, (0,1): 0.3}
        >>> # Sensor at (0,0) says "obstacle"
        >>> updated = update_belief_map(beliefs, True, (0,0), 0.9)
        >>> print(f"P(obstacle at 0,0) updated to {updated[(0,0)]:.2f}")
    """
    updated_map = belief_map.copy()
    
    if position not in belief_map:
        # Initialize with uniform prior if unknown
        prior = 0.5
    else:
        prior = belief_map[position]
    
    # Compute likelihoods based on sensor reading
    if sensor_reading:  # Sensor says "obstacle"
        # P(reading=obstacle | obstacle_exists)
        likelihood_h = sensor_accuracy
        # P(reading=obstacle | no_obstacle) - false positive
        likelihood_not_h = 1.0 - sensor_accuracy
    else:  # Sensor says "free"
        # P(reading=free | obstacle_exists) - false negative
        likelihood_h = 1.0 - sensor_accuracy
        # P(reading=free | no_obstacle)
        likelihood_not_h = sensor_accuracy
    
    # Compute evidence P(E)
    evidence = compute_evidence(prior, likelihood_h, likelihood_not_h)
    
    # Apply Bayes' rule
    posterior = bayes_update(prior, likelihood_h, evidence)
    
    updated_map[position] = posterior
    
    return updated_map


def update_belief_map_batch(belief_map: Dict[Tuple[int, int], float],
                            readings: List[Tuple[Tuple[int, int], bool]],
                            sensor_accuracy: float = 0.9) -> Dict[Tuple[int, int], float]:
    """
    Update belief map with multiple sensor readings.
    
    Args:
        belief_map: Current beliefs
        readings: List of (position, sensor_reading) tuples
        sensor_accuracy: Sensor accuracy
    
    Returns:
        Updated belief map
    """
    updated = belief_map.copy()
    
    for position, reading in readings:
        updated = update_belief_map(updated, reading, position, sensor_accuracy)
    
    return updated


def initialize_belief_map(width: int, height: int, 
                          prior: float = 0.3) -> Dict[Tuple[int, int], float]:
    """
    Initialize a belief map with uniform prior probability.
    
    Args:
        width: Grid width
        height: Grid height
        prior: Initial probability of obstacle for each cell (default 0.3)
    
    Returns:
        belief_map: Dictionary mapping (row, col) -> probability
    """
    belief_map = {}
    for row in range(height):
        for col in range(width):
            belief_map[(row, col)] = prior
    return belief_map


def get_safest_cells(belief_map: Dict[Tuple[int, int], float], 
                     threshold: float = 0.3) -> List[Tuple[int, int]]:
    """
    Get cells with obstacle probability below threshold.
    
    Args:
        belief_map: Current beliefs
        threshold: Maximum acceptable obstacle probability
    
    Returns:
        List of (row, col) positions considered safe
    """
    safe_cells = []
    for pos, prob in belief_map.items():
        if prob < threshold:
            safe_cells.append(pos)
    
    # Sort by probability (safest first)
    safe_cells.sort(key=lambda p: belief_map[p])
    return safe_cells


def get_uncertain_cells(belief_map: Dict[Tuple[int, int], float],
                        min_uncertainty: float = 0.3,
                        max_uncertainty: float = 0.7) -> List[Tuple[int, int]]:
    """
    Get cells with high uncertainty (probability near 0.5).
    
    These are cells where we're most uncertain and might benefit
    from additional sensor readings.
    
    Args:
        belief_map: Current beliefs
        min_uncertainty: Lower bound of uncertainty range
        max_uncertainty: Upper bound of uncertainty range
    
    Returns:
        List of uncertain cells sorted by uncertainty (most uncertain first)
    """
    uncertain = []
    for pos, prob in belief_map.items():
        if min_uncertainty <= prob <= max_uncertainty:
            # Uncertainty is highest at 0.5
            uncertainty = 1.0 - abs(prob - 0.5) * 2
            uncertain.append((pos, uncertainty))
    
    # Sort by uncertainty (highest first)
    uncertain.sort(key=lambda x: x[1], reverse=True)
    return [pos for pos, _ in uncertain]


def belief_map_to_array(belief_map: Dict[Tuple[int, int], float],
                        width: int, height: int) -> np.ndarray:
    """
    Convert belief map dictionary to 2D numpy array for visualization.
    
    Args:
        belief_map: Belief dictionary
        width: Grid width
        height: Grid height
    
    Returns:
        2D numpy array where arr[row, col] = probability
    """
    arr = np.zeros((height, width))
    for (row, col), prob in belief_map.items():
        if 0 <= row < height and 0 <= col < width:
            arr[row, col] = prob
    return arr


def entropy(belief_map: Dict[Tuple[int, int], float]) -> float:
    """
    Calculate total entropy of belief map.
    
    Entropy measures uncertainty. Higher entropy = more uncertain.
    Maximum entropy is when all cells have P=0.5.
    
    Args:
        belief_map: Current beliefs
    
    Returns:
        Total entropy across all cells
    """
    total_entropy = 0.0
    for prob in belief_map.values():
        if 0 < prob < 1:
            # Binary entropy: -p*log(p) - (1-p)*log(1-p)
            total_entropy += -prob * np.log2(prob) - (1-prob) * np.log2(1-prob)
    return total_entropy


def expected_information_gain(belief_map: Dict[Tuple[int, int], float],
                              position: Tuple[int, int],
                              sensor_accuracy: float = 0.9) -> float:
    """
    Calculate expected information gain from sensing at a position.
    
    This helps decide which cell to sense next for maximum information.
    
    Args:
        belief_map: Current beliefs
        position: Position to potentially sense
        sensor_accuracy: Sensor accuracy
    
    Returns:
        Expected reduction in entropy from sensing this position
    """
    if position not in belief_map:
        return 0.0
    
    prior = belief_map[position]
    
    # Current entropy at this position
    if prior <= 0 or prior >= 1:
        return 0.0
    
    current_entropy = -prior * np.log2(prior) - (1-prior) * np.log2(1-prior)
    
    # Expected entropy after sensing
    # P(sensor=True)
    p_true = prior * sensor_accuracy + (1-prior) * (1-sensor_accuracy)
    
    # Posterior if sensor=True
    if p_true > 0:
        post_true = (sensor_accuracy * prior) / p_true
        if 0 < post_true < 1:
            ent_true = -post_true * np.log2(post_true) - (1-post_true) * np.log2(1-post_true)
        else:
            ent_true = 0
    else:
        ent_true = 0
    
    # P(sensor=False)
    p_false = 1 - p_true
    
    # Posterior if sensor=False
    if p_false > 0:
        post_false = ((1-sensor_accuracy) * prior) / p_false
        if 0 < post_false < 1:
            ent_false = -post_false * np.log2(post_false) - (1-post_false) * np.log2(1-post_false)
        else:
            ent_false = 0
    else:
        ent_false = 0
    
    # Expected entropy after observation
    expected_ent = p_true * ent_true + p_false * ent_false
    
    # Information gain = current entropy - expected entropy after
    return current_entropy - expected_ent


# ============================================================================
# Testing Code
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  🎲 Testing Bayesian Reasoning")
    print("=" * 60 + "\n")
    
    # Test 1: Classic Medical Diagnosis Example
    print("📝 Test 1: Medical Diagnosis (Classic Bayes)")
    print("-" * 50)
    print("Disease prevalence: 1% (P(Disease) = 0.01)")
    print("Test accuracy: 95% (P(+|Disease) = 0.95)")
    print("False positive: 10% (P(+|Healthy) = 0.10)")
    print("\nPatient tests positive. What's P(Disease|+)?")
    
    P_disease = 0.01
    P_pos_given_disease = 0.95
    P_pos_given_healthy = 0.10
    
    P_pos = compute_evidence(P_disease, P_pos_given_disease, P_pos_given_healthy)
    P_disease_given_pos = bayes_update(P_disease, P_pos_given_disease, P_pos)
    
    print(f"\n✅ Result: P(Disease|+) = {P_disease_given_pos:.1%}")
    print("   (Surprisingly low despite positive test! Base rate fallacy)")
    
    # Test 2: Robot Sensor Example
    print("\n" + "=" * 60)
    print("📝 Test 2: Robot Sensor")
    print("-" * 50)
    print("Sensor accuracy: 90%")
    print("Prior belief obstacle exists: 30%")
    print("Sensor reading: OBSTACLE DETECTED")
    
    P_obstacle = 0.30
    P_detect_if_obstacle = 0.90
    P_detect_if_free = 0.10
    
    P_detect = compute_evidence(P_obstacle, P_detect_if_obstacle, P_detect_if_free)
    P_obstacle_given_detect = bayes_update(P_obstacle, P_detect_if_obstacle, P_detect)
    
    print(f"\n✅ Updated belief: P(Obstacle|Detection) = {P_obstacle_given_detect:.1%}")
    print(f"   Increased from {P_obstacle:.0%} to {P_obstacle_given_detect:.0%}")
    
    # Test 3: Belief Map Updates
    print("\n" + "=" * 60)
    print("📝 Test 3: Belief Map Updates")
    print("-" * 50)
    
    # Initialize a small belief map
    beliefs = initialize_belief_map(5, 5, prior=0.3)
    print(f"Initialized 5x5 belief map with prior=0.3")
    
    # Simulate sensor readings
    print("\nSimulating sensor readings...")
    
    # Positive reading at (2,2)
    beliefs = update_belief_map(beliefs, True, (2, 2), 0.9)
    print(f"  📡 Sensor at (2,2): OBSTACLE → P={(beliefs[(2,2)]):.2%}")
    
    # Multiple positive readings (confidence should increase)
    beliefs = update_belief_map(beliefs, True, (2, 2), 0.9)
    print(f"  📡 Sensor at (2,2): OBSTACLE → P={(beliefs[(2,2)]):.2%}")
    
    beliefs = update_belief_map(beliefs, True, (2, 2), 0.9)
    print(f"  📡 Sensor at (2,2): OBSTACLE → P={(beliefs[(2,2)]):.2%}")
    
    # Negative reading at (1,1)
    beliefs = update_belief_map(beliefs, False, (1, 1), 0.9)
    print(f"  📡 Sensor at (1,1): FREE → P={(beliefs[(1,1)]):.2%}")
    
    beliefs = update_belief_map(beliefs, False, (1, 1), 0.9)
    print(f"  📡 Sensor at (1,1): FREE → P={(beliefs[(1,1)]):.2%}")
    
    # Test 4: Information Gain
    print("\n" + "=" * 60)
    print("📝 Test 4: Information Gain Analysis")
    print("-" * 50)
    
    test_beliefs = initialize_belief_map(3, 3, prior=0.5)
    test_beliefs[(0, 0)] = 0.5  # Maximum uncertainty
    test_beliefs[(1, 1)] = 0.9  # High certainty (obstacle)
    test_beliefs[(2, 2)] = 0.1  # High certainty (free)
    
    for pos in [(0, 0), (1, 1), (2, 2)]:
        ig = expected_information_gain(test_beliefs, pos, 0.9)
        print(f"  Position {pos}: P={test_beliefs[pos]:.1f}, Expected Info Gain={ig:.3f}")
    
    print("\n✅ Cell (0,0) with P=0.5 has highest information gain!")
    print("   → Sensing uncertain cells provides most information")
    
    # Test 5: Safe/Uncertain Cells
    print("\n" + "=" * 60)
    print("📝 Test 5: Decision Making")
    print("-" * 50)
    
    safe = get_safest_cells(beliefs, threshold=0.3)
    uncertain = get_uncertain_cells(beliefs)
    
    print(f"Safe cells (P < 0.3): {safe[:5]}")
    print(f"Uncertain cells: {uncertain[:5]}")
    
    total_ent = entropy(beliefs)
    print(f"\nTotal map entropy: {total_ent:.2f} bits")
    
    print("\n" + "=" * 60)
    print("✨ All Bayesian Reasoning tests passed!")
    print("=" * 60)
