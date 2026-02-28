import json
import re


class NavigationState:
    def __init__(self, constraints=None):
        """
        Navigation State Tracker
        Tracks constraints, evidence, and coverage ratio.
        """
        self.constraints = set(constraints) if constraints else set()
        self.satisfied_constraints = set()
        self.evidence_set = []
        self.visited_cells = set()
        self.action_history = []

    def update_constraints(self, new_constraints):
        """Update constraints list."""
        if new_constraints:
            self.constraints.update(new_constraints)

    def add_evidence(self, evidence_item):
        """Add new evidence and check against constraints."""
        if evidence_item not in self.evidence_set:
            self.evidence_set.append(evidence_item)
            self._check_constraints(evidence_item)

    def mark_visited(self, cell_id):
        self.visited_cells.add(cell_id)

    def record_action(self, action):
        self.action_history.append(action)

    def _check_constraints(self, evidence_text):
        """Simple keyword matching to check if constraints are satisfied."""
        if not self.constraints:
            return

        for constraint in self.constraints:
            if constraint in self.satisfied_constraints:
                continue

            # Simple heuristic: if constraint keyword appears in evidence
            # Clean constraint text (e.g., "Time: 2023" -> "2023")
            keyword = constraint.split(":")[-1].strip().lower()
            if keyword in str(evidence_text).lower():
                self.satisfied_constraints.add(constraint)

    def coverage_ratio(self):
        """Calculate ρ(E_t)"""
        if not self.constraints:
            return 0.0
        return len(self.satisfied_constraints) / len(self.constraints)

    def get_state_summary(self):
        return {
            "constraints": list(self.constraints),
            "satisfied_constraints": list(self.satisfied_constraints),
            "coverage_ratio": self.coverage_ratio(),
            "visited_count": len(self.visited_cells)
        }


def extract_constraints_with_llm(query, llm_func, prompt_template, system_instruction):
    """
    Extract explicit constraints Z_Q using LLM.
    """
    prompt = prompt_template.replace("{question}", query)
    try:
        response = llm_func([prompt], system_instruction=system_instruction)

        # Parse JSON output
        # Handle code blocks if present
        if "```json" in response:
            response = response.split("```json")[1].split("```")[0]
        elif "```" in response:
            response = response.split("```")[1].split("```")[0]

        constraints = json.loads(response.strip())
        return constraints if isinstance(constraints, list) else []
    except Exception as e:
        print(f"⚠️ [State Tracker] Constraint extraction failed: {e}")
        return []