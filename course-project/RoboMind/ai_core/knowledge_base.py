"""
Knowledge Base - Logic Reasoning Module
SE444 - Artificial Intelligence Course Project

Implements propositional logic knowledge base with:
- Fact storage and retrieval
- Rule representation (Horn clauses)
- Forward chaining inference
- Pattern matching for grid world reasoning

Author: SE444 Student
"""

from typing import Set, List, Dict, Tuple, Optional
import re


class KnowledgeBase:
    """
    A propositional logic knowledge base with forward chaining inference.
    
    Supports:
    - Facts: Simple propositions like "Safe(2,3)", "Obstacle(4,5)"
    - Rules: Horn clauses "If A and B then C"
    - Inference: Forward chaining to derive new facts
    - Queries: Check if a proposition is known or can be inferred
    
    Example Usage:
        >>> kb = KnowledgeBase()
        >>> kb.tell("Safe(2,3)")
        >>> kb.tell("Free(2,3)")
        >>> kb.add_rule(["Safe(2,3)", "Free(2,3)"], "CanMove(2,3)")
        >>> kb.infer()
        >>> kb.ask("CanMove(2,3)")
        True
    """
    
    def __init__(self):
        """Initialize empty knowledge base."""
        self.facts: Set[str] = set()              # Known facts
        self.rules: List[Tuple[List[str], str]] = []  # (premises, conclusion)
        self.inference_log: List[str] = []        # Log of inferences made
        
    def tell(self, fact: str) -> bool:
        """
        Add a fact to the knowledge base.
        
        Args:
            fact: A proposition like "Safe(2,3)" or "Explored(5,6)"
        
        Returns:
            True if fact was new, False if already known
        
        Example:
            >>> kb = KnowledgeBase()
            >>> kb.tell("Safe(2,3)")  # Returns True
            >>> kb.tell("Safe(2,3)")  # Returns False (already known)
        """
        if fact in self.facts:
            return False
        
        self.facts.add(fact)
        return True
    
    def retract(self, fact: str) -> bool:
        """
        Remove a fact from the knowledge base.
        
        Args:
            fact: The proposition to remove
        
        Returns:
            True if fact was removed, False if not present
        """
        if fact in self.facts:
            self.facts.remove(fact)
            return True
        return False
    
    def add_rule(self, premises: List[str], conclusion: str) -> None:
        """
        Add an inference rule (Horn clause).
        
        Args:
            premises: List of propositions that must all be true
            conclusion: Proposition that follows from premises
        
        Example:
            # If Safe(X) AND Free(X) then CanMove(X)
            >>> kb.add_rule(["Safe(2,3)", "Free(2,3)"], "CanMove(2,3)")
        """
        self.rules.append((premises.copy(), conclusion))
    
    def ask(self, query: str) -> bool:
        """
        Check if a query can be inferred from the knowledge base.
        
        This first checks if the query is directly known, then
        attempts forward chaining to derive it.
        
        Args:
            query: A proposition to check
        
        Returns:
            True if query is known or can be inferred, False otherwise
        
        Example:
            >>> kb.tell("Safe(2,3)")
            >>> kb.ask("Safe(2,3)")  # True
            >>> kb.ask("Danger(2,3)")  # False
        """
        # First check if already known
        if query in self.facts:
            return True
        
        # Try to infer it
        self.infer()
        return query in self.facts
    
    def infer(self) -> Set[str]:
        """
        Apply forward chaining to derive new facts from rules.
        
        Forward chaining algorithm:
            1. For each rule: check if all premises are satisfied
            2. If yes and conclusion not known, add conclusion to facts
            3. Repeat until no new facts can be derived (fixed point)
        
        Returns:
            Set of newly inferred facts
        
        Example:
            >>> kb.tell("Safe(2,3)")
            >>> kb.tell("Free(2,3)")
            >>> kb.add_rule(["Safe(2,3)", "Free(2,3)"], "CanMove(2,3)")
            >>> new_facts = kb.infer()
            >>> "CanMove(2,3)" in new_facts
            True
        """
        new_facts = set()
        changed = True
        
        # Keep iterating until no new facts are derived
        while changed:
            changed = False
            
            for premises, conclusion in self.rules:
                # Check if all premises are satisfied
                if all(p in self.facts for p in premises):
                    # Check if conclusion is new
                    if conclusion not in self.facts:
                        self.facts.add(conclusion)
                        new_facts.add(conclusion)
                        self.inference_log.append(
                            f"Inferred: {conclusion} from {' AND '.join(premises)}"
                        )
                        changed = True
        
        return new_facts
    
    def ask_with_proof(self, query: str) -> Tuple[bool, List[str]]:
        """
        Check if query is derivable and return proof trace.
        
        Args:
            query: Proposition to check
        
        Returns:
            (result, proof_steps): Whether query holds and how it was derived
        """
        self.inference_log = []
        
        if query in self.facts:
            return True, [f"Known fact: {query}"]
        
        self.infer()
        
        if query in self.facts:
            return True, self.inference_log
        
        return False, []
    
    def get_all_facts(self) -> Set[str]:
        """Return all known facts."""
        return self.facts.copy()
    
    def get_facts_matching(self, pattern: str) -> Set[str]:
        """
        Get all facts matching a pattern (simple regex).
        
        Args:
            pattern: Regex pattern to match
        
        Returns:
            Set of matching facts
        
        Example:
            >>> kb.tell("Safe(1,1)")
            >>> kb.tell("Safe(2,2)")
            >>> kb.tell("Danger(3,3)")
            >>> kb.get_facts_matching("Safe.*")
            {'Safe(1,1)', 'Safe(2,2)'}
        """
        regex = re.compile(pattern)
        return {f for f in self.facts if regex.match(f)}
    
    def clear(self) -> None:
        """Clear all facts, rules, and logs."""
        self.facts.clear()
        self.rules.clear()
        self.inference_log.clear()
    
    def __str__(self) -> str:
        """String representation of KB."""
        return f"KnowledgeBase(facts={len(self.facts)}, rules={len(self.rules)})"
    
    def __repr__(self) -> str:
        return self.__str__()
    
    def summary(self) -> str:
        """Get a detailed summary of the KB contents."""
        lines = [
            "=" * 50,
            "Knowledge Base Summary",
            "=" * 50,
            f"\n📚 Facts ({len(self.facts)}):"
        ]
        
        for fact in sorted(self.facts):
            lines.append(f"  • {fact}")
        
        lines.append(f"\n📜 Rules ({len(self.rules)}):")
        for premises, conclusion in self.rules:
            lines.append(f"  • IF {' AND '.join(premises)}")
            lines.append(f"    THEN {conclusion}")
        
        if self.inference_log:
            lines.append(f"\n🔍 Recent Inferences:")
            for log in self.inference_log[-5:]:  # Last 5 inferences
                lines.append(f"  • {log}")
        
        lines.append("=" * 50)
        return "\n".join(lines)


class GridWorldKB(KnowledgeBase):
    """
    Specialized Knowledge Base for grid world reasoning.
    
    Provides convenient methods for adding facts about:
    - Cell safety
    - Obstacles
    - Explored areas
    - Adjacency relationships
    """
    
    def __init__(self, width: int, height: int):
        """
        Initialize grid world knowledge base.
        
        Args:
            width: Grid width
            height: Grid height
        """
        super().__init__()
        self.width = width
        self.height = height
        self._setup_adjacency_rules()
    
    def _setup_adjacency_rules(self) -> None:
        """Set up adjacency relationships for all cells."""
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        
        for row in range(self.height):
            for col in range(self.width):
                for dr, dc in directions:
                    nr, nc = row + dr, col + dc
                    if 0 <= nr < self.height and 0 <= nc < self.width:
                        self.tell(f"Adjacent({row},{col},{nr},{nc})")
    
    def mark_safe(self, row: int, col: int) -> None:
        """Mark a cell as safe."""
        self.tell(f"Safe({row},{col})")
    
    def mark_obstacle(self, row: int, col: int) -> None:
        """Mark a cell as having an obstacle."""
        self.tell(f"Obstacle({row},{col})")
        self.tell(f"NotSafe({row},{col})")
    
    def mark_explored(self, row: int, col: int) -> None:
        """Mark a cell as explored."""
        self.tell(f"Explored({row},{col})")
    
    def mark_free(self, row: int, col: int) -> None:
        """Mark a cell as free (no obstacle)."""
        self.tell(f"Free({row},{col})")
    
    def is_safe(self, row: int, col: int) -> bool:
        """Check if a cell is known to be safe."""
        return self.ask(f"Safe({row},{col})")
    
    def is_obstacle(self, row: int, col: int) -> bool:
        """Check if a cell is known to have an obstacle."""
        return self.ask(f"Obstacle({row},{col})")
    
    def is_explored(self, row: int, col: int) -> bool:
        """Check if a cell has been explored."""
        return f"Explored({row},{col})" in self.facts
    
    def can_move_to(self, row: int, col: int) -> bool:
        """Check if agent can safely move to a cell."""
        return self.ask(f"CanMove({row},{col})")
    
    def add_safety_rules(self) -> None:
        """
        Add standard safety inference rules for grid navigation.
        """
        # Rule: If a cell is free and explored, it's safe
        # We add specific rules for each cell
        for row in range(self.height):
            for col in range(self.width):
                # If Free and Explored -> Safe
                self.add_rule(
                    [f"Free({row},{col})", f"Explored({row},{col})"],
                    f"Safe({row},{col})"
                )
                
                # If Safe and Free -> CanMove
                self.add_rule(
                    [f"Safe({row},{col})", f"Free({row},{col})"],
                    f"CanMove({row},{col})"
                )
    
    def get_safe_neighbors(self, row: int, col: int) -> List[Tuple[int, int]]:
        """Get list of adjacent cells known to be safe."""
        safe_neighbors = []
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        
        for dr, dc in directions:
            nr, nc = row + dr, col + dc
            if 0 <= nr < self.height and 0 <= nc < self.width:
                if self.is_safe(nr, nc) or self.can_move_to(nr, nc):
                    safe_neighbors.append((nr, nc))
        
        return safe_neighbors
    
    def get_unexplored_neighbors(self, row: int, col: int) -> List[Tuple[int, int]]:
        """Get list of adjacent cells not yet explored."""
        unexplored = []
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        
        for dr, dc in directions:
            nr, nc = row + dr, col + dc
            if 0 <= nr < self.height and 0 <= nc < self.width:
                if not self.is_explored(nr, nc) and not self.is_obstacle(nr, nc):
                    unexplored.append((nr, nc))
        
        return unexplored


# ============================================================================
# Testing Code
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  🧠 Testing Knowledge Base")
    print("=" * 60 + "\n")
    
    # Test 1: Basic KB operations
    print("📝 Test 1: Basic Operations")
    print("-" * 40)
    
    kb = KnowledgeBase()
    
    # Add facts
    kb.tell("Safe(2,3)")
    kb.tell("Free(2,3)")
    kb.tell("Explored(2,3)")
    print(f"Added 3 facts: {kb.facts}")
    
    # Add rule
    kb.add_rule(["Safe(2,3)", "Free(2,3)"], "CanMove(2,3)")
    print(f"Added rule: Safe AND Free -> CanMove")
    
    # Query before inference
    print(f"\nBefore inference:")
    print(f"  Is CanMove(2,3) known? {kb.ask('CanMove(2,3)')}")
    
    # After inference
    print(f"\nAfter inference:")
    new_facts = kb.infer()
    print(f"  New facts derived: {new_facts}")
    print(f"  Is CanMove(2,3) known? {'CanMove(2,3)' in kb.facts}")
    
    # Test 2: Forward Chaining Chain
    print("\n" + "=" * 60)
    print("📝 Test 2: Chained Inference")
    print("-" * 40)
    
    kb2 = KnowledgeBase()
    kb2.tell("A")
    kb2.tell("B")
    kb2.add_rule(["A", "B"], "C")
    kb2.add_rule(["C"], "D")
    kb2.add_rule(["D", "A"], "E")
    
    print("Initial facts: A, B")
    print("Rules: A∧B→C, C→D, D∧A→E")
    
    new = kb2.infer()
    print(f"\nDerived facts: {new}")
    print(f"Is E known? {kb2.ask('E')}")
    
    # Test 3: Grid World KB
    print("\n" + "=" * 60)
    print("📝 Test 3: Grid World Knowledge Base")
    print("-" * 40)
    
    gkb = GridWorldKB(5, 5)
    gkb.add_safety_rules()
    
    # Simulate exploring
    gkb.mark_free(1, 1)
    gkb.mark_explored(1, 1)
    gkb.mark_obstacle(2, 2)
    
    print(f"Marked (1,1) as Free and Explored")
    print(f"Marked (2,2) as Obstacle")
    
    gkb.infer()
    
    print(f"\nIs (1,1) safe? {gkb.is_safe(1, 1)}")
    print(f"Can move to (1,1)? {gkb.can_move_to(1, 1)}")
    print(f"Is (2,2) obstacle? {gkb.is_obstacle(2, 2)}")
    
    # Test with proof
    print("\n" + "=" * 60)
    print("📝 Test 4: Query with Proof")
    print("-" * 40)
    
    result, proof = kb.ask_with_proof("CanMove(2,3)")
    print(f"Query: CanMove(2,3)")
    print(f"Result: {result}")
    print(f"Proof:")
    for step in proof:
        print(f"  → {step}")
    
    print("\n✨ Knowledge Base tests completed!")
