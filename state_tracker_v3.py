"""
Navigation State Tracker Module

This module implements the Navigation State tracking system as described in
Paper Section §3.2.1: Navigation State and Action Loop.

Core functionality:
- Extract constraints from queries
- Track constraint satisfaction during reasoning
- Calculate coverage ratio ρ(E_t)
- Validate actions against navigation predicates (φ_prog, φ_nov, φ_loop, φ_cont)

Author: Enhanced GraphOTTER Team
Version: 2.0
"""

from typing import Set, List, Dict, Tuple, Any, Optional
from collections import OrderedDict
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def LLM_generate(model, prompt, system_instruction, isrepeated=0.0, response_mime_type=None):
    if 'gemini' not in model.model_name:
        result = model.generate(prompt, system_instruction=system_instruction, isrepeated=isrepeated,
                                     response_mime_type=response_mime_type)
    else:
        # 兼容 prompt 为列表的情况
        prompt_str = '\n'.join(prompt) if isinstance(prompt, list) else prompt
        result = model.generate(prompt_str, system_instruction=system_instruction,
                                     isrepeated=isrepeated,
                                     response_mime_type=response_mime_type)
    return result
class NavigationState:
    """
    Tracks the navigation state through the table graph during reasoning.

    Attributes:
        constraints: Set of constraints extracted from the query
        satisfied_constraints: Set of constraints that have been satisfied
        evidence_set: List of evidence cells collected
        visited_cells: Set of cell IDs that have been visited
        action_history: History of actions taken
        step_counter: Current reasoning step
    """

    def __init__(self):
        self.constraints: Set[str] = set()
        self.satisfied_constraints: Set[str] = set()
        self.evidence_set: List[str] = []
        self.visited_cells: Set[int] = set()
        self.action_history: List[Dict[str, Any]] = []
        self.step_counter: int = 0

    def initialize_constraints(self, constraints: List[str]):
        """Initialize the constraint set from extracted constraints."""
        self.constraints = set(constraints)
        logger.info(f"🎯 Initialized {len(constraints)} constraints: {constraints}")

    def coverage_ratio(self) -> float:
        """
        Calculate constraint coverage ratio ρ(E_t).

        Returns:
            Coverage ratio in [0, 1]
        """
        if len(self.constraints) == 0:
            return 1.0
        return len(self.satisfied_constraints) / len(self.constraints)

    def update_evidence(self, new_evidence: List[str], cell_ids: List[int]):
        """
        Update evidence set and visited cells.

        Args:
            new_evidence: New evidence cells to add
            cell_ids: Corresponding cell IDs
        """
        for evidence, cell_id in zip(new_evidence, cell_ids):
            if evidence not in self.evidence_set:
                self.evidence_set.append(evidence)
            self.visited_cells.add(cell_id)

        logger.debug(f"📦 Evidence updated: {len(self.evidence_set)} cells, {len(self.visited_cells)} visited")

    def update_satisfied_constraints(self, constraints: List[str]):
        """Mark constraints as satisfied."""
        for constraint in constraints:
            if constraint in self.constraints:
                self.satisfied_constraints.add(constraint)

        coverage = self.coverage_ratio()
        logger.info(f"✅ Constraints satisfied: {len(self.satisfied_constraints)}/{len(self.constraints)} (ρ={coverage:.1%})")

    def record_action(self, action: Dict[str, Any], result: Any):
        """Record an action and its result in history."""
        self.action_history.append({
            'step': self.step_counter,
            'action': action,
            'result': result
        })
        self.step_counter += 1

    def check_phi_prog(self, action: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Check φ_prog predicate: Does action target an unsatisfied constraint?

        Returns:
            (is_valid, reason)
        """
        # Extract action intent
        action_type = action.get('Function', {}).get('function_name', '')

        # If all constraints satisfied, any action is valid
        if len(self.satisfied_constraints) == len(self.constraints):
            return True, "All constraints already satisfied"

        # For Answer action, check if we have sufficient evidence
        if action_type == 'Answer':
            coverage = self.coverage_ratio()
            if coverage < 0.7:  # Threshold for sufficient evidence
                return False, f"Coverage ratio too low: {coverage:.1%} < 70%"
            return True, f"Sufficient coverage: {coverage:.1%}"

        # For data gathering actions, always considered progressive
        # (In practice, would need semantic analysis of action target vs unsatisfied constraints)
        return True, "Action targets data gathering"

    def check_phi_nov(self, action: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Check φ_nov predicate: Does action explore new information?

        Returns:
            (is_valid, reason)
        """
        action_type = action.get('Function', {}).get('function_name', '')
        parameters = action.get('Function', {}).get('parameters', [])

        # Answer action doesn't need to be novel
        if action_type == 'Answer':
            return True, "Answer action"

        # Check if target cells are already visited
        # This is simplified; in practice need to parse cell IDs from parameters
        # For now, we'll be permissive
        return True, "Novelty check passed (simplified)"

    def check_phi_loop(self, action: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Check φ_loop predicate: Is action creating a cycle?

        Returns:
            (is_valid, reason)
        """
        # Check for repeated action patterns in recent history
        if len(self.action_history) < 3:
            return True, "Insufficient history for loop detection"

        # Simple loop detection: check if same action repeated consecutively
        recent_actions = [a['action'].get('Function', {}).get('function_name', '')
                         for a in self.action_history[-3:]]

        current_action = action.get('Function', {}).get('function_name', '')

        # If last 3 actions are identical, flag as loop
        if len(set(recent_actions)) == 1 and current_action == recent_actions[0]:
            return False, f"Loop detected: {current_action} repeated 3+ times"

        return True, "No loop detected"

    def check_phi_cont(self) -> Tuple[bool, str]:
        """
        Check φ_cont predicate: Has coverage ratio converged (< 1)?

        Returns:
            (should_continue, reason)
        """
        coverage = self.coverage_ratio()

        if coverage >= 0.95:  # Near complete coverage
            return False, f"Coverage converged: {coverage:.1%} ≥ 95%"

        return True, f"Coverage below threshold: {coverage:.1%} < 95%"

    def validate_action(self, action: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate action against all navigation predicates.

        Returns:
            Validation result dict
        """
        valid_prog, reason_prog = self.check_phi_prog(action)
        valid_nov, reason_nov = self.check_phi_nov(action)
        valid_loop, reason_loop = self.check_phi_loop(action)
        should_cont, reason_cont = self.check_phi_cont()

        all_valid = valid_prog and valid_nov and valid_loop

        result = {
            'valid': all_valid,
            'predicate_results': {
                'φ_prog': {'valid': valid_prog, 'reason': reason_prog},
                'φ_nov': {'valid': valid_nov, 'reason': reason_nov},
                'φ_loop': {'valid': valid_loop, 'reason': reason_loop},
                'φ_cont': {'should_continue': should_cont, 'reason': reason_cont}
            },
            'violations': []
        }

        # Collect violations
        if not valid_prog:
            result['violations'].append('φ_prog')
        if not valid_nov:
            result['violations'].append('φ_nov')
        if not valid_loop:
            result['violations'].append('φ_loop')

        return result

    def get_state_summary(self) -> Dict[str, Any]:
        """Get a summary of current navigation state."""
        return {
            'constraints': list(self.constraints),
            'satisfied_constraints': list(self.satisfied_constraints),
            'coverage_ratio': self.coverage_ratio(),
            'num_evidence': len(self.evidence_set),
            'num_visited': len(self.visited_cells),
            'num_steps': self.step_counter
        }

    def format_state_for_prompt(self) -> str:
        """Format state information for inclusion in LLM prompts."""
        coverage = self.coverage_ratio()

        unsatisfied = self.constraints - self.satisfied_constraints

        state_str = f"""**Current Navigation State:**
- Total Constraints: {len(self.constraints)}
- Satisfied: {len(self.satisfied_constraints)} {list(self.satisfied_constraints)}
- Unsatisfied: {len(unsatisfied)} {list(unsatisfied)}
- Coverage Ratio ρ(E_t): {coverage:.1%}
- Evidence Cells: {len(self.evidence_set)}
- Visited Cells: {len(self.visited_cells)}
- Steps Taken: {self.step_counter}
"""
        return state_str


def extract_constraints_from_query(query: str, llm_model, prompt_template: str) -> List[str]:
    """
    Extract constraints from a query using LLM.

    Args:
        query: The user's question
        llm_model: LLM instance for generation
        prompt_template: Prompt template for constraint extraction

    Returns:
        List of extracted constraints
    """
    try:
        # Format prompt
        prompt = prompt_template.format(question=query)

        # Generate with LLM
        system_instruction = "You are an expert at analyzing queries and extracting constraints."

        response = LLM_generate(
            llm_model,
            prompt,
            system_instruction=system_instruction,
            response_mime_type="application/json" if 'gemini' in llm_model.model_name else {
                "type": "json_schema"}
        )
        # response = llm_model.generate(
        #     [prompt],
        #     system_instruction=system_instruction,
        #     response_mime_type="application/json",
        #     isrepeated=0.0
        # )

        # Parse response
        if isinstance(response, str):
            # Handle JSON string
            if response.strip().startswith('{'):
                result = json.loads(response)
                constraints = result.get('constraints', [])
            else:
                # Fallback: split by common delimiters
                logger.warning("Failed to parse JSON, using fallback")
                constraints = [c.strip() for c in response.split(',')]
        else:
            constraints = []

        # Clean constraints
        constraints = [c for c in constraints if c and len(c.strip()) > 0]

        logger.info(f"🎯 Extracted {len(constraints)} constraints: {constraints}")
        return constraints

    except Exception as e:
        logger.error(f"❌ Error extracting constraints: {e}")
        # Fallback: simple keyword extraction
        keywords = query.lower().split()
        # Filter out common words
        stop_words = {'what', 'is', 'the', 'in', 'for', 'of', 'to', 'a', 'an', 'and', 'or'}
        constraints = [w for w in keywords if w not in stop_words and len(w) > 3]
        return constraints[:5]  # Limit to 5 keywords


def analyze_constraint_satisfaction(
    evidence_set: List[str],
    constraints: Set[str],
    llm_model=None,
    use_llm: bool = True,
    fuzzy_threshold: float = 0.8
) -> List[str]:
    """
    Analyze which constraints are satisfied by current evidence.

    Supports three modes:
    1. LLM-based (most accurate, requires llm_model)
    2. Fuzzy matching (balanced)
    3. Exact matching (fastest, fallback)

    Args:
        evidence_set: Current evidence cells
        constraints: Set of all constraints
        llm_model: Optional LLM for semantic analysis
        use_llm: Whether to use LLM if available
        fuzzy_threshold: Minimum similarity score for fuzzy matching (0-1)

    Returns:
        List of satisfied constraints
    """
    from difflib import SequenceMatcher
    import logging

    logger = logging.getLogger(__name__)

    if not constraints:
        return []

    evidence_text = ' '.join([str(e).lower() for e in evidence_set])

    # ==================================================================
    # Mode 1: LLM-based Semantic Analysis (Most Accurate)
    # ==================================================================
    if use_llm and llm_model is not None:
        try:
            logger.debug("🤖 Using LLM for constraint satisfaction analysis...")

            # Build prompt
            prompt = f"""You are analyzing whether constraints are satisfied by evidence.

**Constraints to check:**
{chr(10).join([f'- {c}' for c in constraints])}

**Available Evidence:**
{chr(10).join([f'- {e}' for e in evidence_set[:20]])}  

**Task:** For each constraint, determine if it is satisfied by the evidence. A constraint is satisfied if:
1. The exact information is present in evidence, OR
2. The evidence semantically contains the constraint (e.g., "Q3 2020" satisfies "third quarter" or "2020 Q3")

**Output Format (JSON):**
{{
  "satisfied": ["constraint1", "constraint2", ...],
  "unsatisfied": ["constraint3", ...]
}}

Respond ONLY with the JSON object."""

            response = LLM_generate(
                llm_model,
                prompt,
                system_instruction="You are a precise constraint analyzer.",
                response_mime_type="application/json" if 'gemini' in llm_model.model_name else {
                    "type": "json_schema"}
            )
            # response = llm_model.generate(
            #     prompt,
            #     system_instruction="You are a precise constraint analyzer.",
            #     response_mime_type="application/json" if hasattr(llm_model, 'model_name') and 'gemini' in llm_model.model_name else {"type": "json_object"}
            # )

            # Parse response
            import json
            result = json.loads(response)
            satisfied = result.get('satisfied', [])

            logger.info(f"✅ LLM analysis: {len(satisfied)}/{len(constraints)} constraints satisfied")
            return satisfied

        except Exception as e:
            logger.warning(f"⚠️ LLM constraint analysis failed: {e}. Falling back to fuzzy matching...")

    # ==================================================================
    # Mode 2: Fuzzy Matching (Balanced)
    # ==================================================================
    satisfied = []

    for constraint in constraints:
        constraint_lower = constraint.lower()

        # Exact match
        if constraint_lower in evidence_text:
            satisfied.append(constraint)
            continue

        # Fuzzy match: check similarity with each evidence piece
        max_similarity = 0.0
        for evidence in evidence_set:
            evidence_lower = str(evidence).lower()

            # Calculate similarity
            similarity = SequenceMatcher(None, constraint_lower, evidence_lower).ratio()
            max_similarity = max(max_similarity, similarity)

            # Also check if constraint words are in evidence
            constraint_words = set(constraint_lower.split())
            evidence_words = set(evidence_lower.split())
            word_overlap = len(constraint_words & evidence_words) / len(constraint_words) if constraint_words else 0

            # Combined score
            combined_score = max(similarity, word_overlap)

            if combined_score >= fuzzy_threshold:
                satisfied.append(constraint)
                logger.debug(f"✓ Fuzzy match: '{constraint}' ≈ '{evidence}' (score: {combined_score:.2f})")
                break

    logger.debug(f"✅ Fuzzy matching: {len(satisfied)}/{len(constraints)} constraints satisfied")
    return satisfied


# ==============================================================================
# USAGE EXAMPLE
# ==============================================================================
if __name__ == "__main__":
    # Example usage
    nav_state = NavigationState()

    # Initialize constraints
    constraints = ["Company A", "Q3 2020", "revenue"]
    nav_state.initialize_constraints(constraints)

    # Simulate evidence collection
    nav_state.update_evidence(
        ["Company A", "$5.2M"],
        [10, 25]
    )

    # Mark some constraints as satisfied
    nav_state.update_satisfied_constraints(["Company A", "revenue"])

    # Check coverage
    print(f"Coverage: {nav_state.coverage_ratio():.1%}")

    # Validate an action
    test_action = {
        'Function': {
            'function_name': 'GetAllNeighbours',
            'parameters': [(3, 5, "Q3")]
        },
        'Explanation': 'Looking for Q3 data'
    }

    validation = nav_state.validate_action(test_action)
    print(f"Action valid: {validation['valid']}")
    print(f"Predicates: {validation['predicate_results']}")

    # Get state summary
    summary = nav_state.get_state_summary()
    print(f"\nState summary: {json.dumps(summary, indent=2)}")