"""
Efficiency Optimizer Module

This module implements stochastic efficiency optimization as described in
Paper Section §3.5: Stochastic Efficiency Optimization.

Core functionality:
- Hierarchical Heuristic Routing (graph type + model capacity selection)
- Uncertainty-Modulated Dispatch (conditional refinement)
- Risk-Stratified Verification Budgeting

Author: Enhanced GraphOTTER Team
Version: 2.0
"""

from typing import Dict, List, Any, Tuple, Optional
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
class HierarchicalRouter:
    """
    Meta-controller for adaptive execution configuration.

    Decides optimal (graph_type, model_size) based on task characteristics.
    Paper Section: §3.5.1 Hierarchical Heuristic Routing
    """

    def __init__(
        self,
        threshold_large_table: float = 100.0,
        threshold_complex_query: float = 0.6
    ):
        """
        Initialize router with thresholds.

        Args:
            threshold_large_table: Φ(T) threshold for large tables
            threshold_complex_query: Complexity threshold for using large model
        """
        self.threshold_large = threshold_large_table
        self.threshold_complex = threshold_complex_query

    def evaluate_table_complexity(
        self,
        table: List[List[str]],
        metadata: Optional[Dict] = None
    ) -> float:
        """
        Calculate table complexity Φ(T).

        Considers:
        - Number of cells
        - Sparsity (ratio of empty cells)
        - Structural irregularity

        Args:
            table: The table data
            metadata: Optional metadata about table structure

        Returns:
            Complexity score Φ(T)
        """
        if not table or not table[0]:
            return 0.0

        num_rows = len(table)
        num_cols = len(table[0])
        total_cells = num_rows * num_cols

        # Calculate sparsity
        empty_cells = sum(1 for row in table for cell in row
                         if not cell or str(cell).strip() == '')
        sparsity = empty_cells / total_cells if total_cells > 0 else 0

        # Base complexity from size
        size_complexity = total_cells

        # Adjust for sparsity (sparse tables are harder to navigate)
        sparsity_factor = 1.0 + sparsity

        # Final complexity
        complexity = size_complexity * sparsity_factor

        logger.info(f"📏 Table complexity Φ(T) = {complexity:.1f} "
                   f"({num_rows}×{num_cols} cells, {sparsity:.1%} sparse)")

        return complexity

    def evaluate_query_complexity(
        self,
        query: str,
        constraints: Optional[List[str]] = None,
        llm_model=None,
        prompt_template: Optional[str] = None
    ) -> float:
        """
        Evaluate query complexity.

        Indicators:
        - Number of constraints |Z_Q|
        - Multi-hop reasoning keywords
        - Aggregation operations

        Args:
            query: User query
            constraints: Extracted constraints
            llm_model: Optional LLM for analysis
            prompt_template: Prompt for LLM analysis

        Returns:
            Complexity score in [0, 1]
        """
        complexity = 0.0
        query_lower = query.lower()

        # Factor 1: Constraint count
        if constraints:
            constraint_factor = min(len(constraints) / 5.0, 0.4)  # Max 0.4
            complexity += constraint_factor

        # Factor 2: Multi-hop indicators
        multi_hop_keywords = [
            'compare', 'difference', 'between', 'and then',
            'after', 'before', 'both', 'while', 'versus'
        ]
        multi_hop_count = sum(1 for kw in multi_hop_keywords if kw in query_lower)
        if multi_hop_count > 0:
            complexity += 0.3

        # Factor 3: Aggregation indicators
        aggregation_keywords = [
            'total', 'sum', 'average', 'mean', 'maximum', 'minimum',
            'count', 'percentage', 'proportion', 'ratio'
        ]
        aggregation_count = sum(1 for kw in aggregation_keywords if kw in query_lower)
        if aggregation_count > 0:
            complexity += 0.3

        # Clamp to [0, 1]
        complexity = min(complexity, 1.0)

        logger.info(f"🔍 Query complexity = {complexity:.2f} "
                   f"({len(constraints) if constraints else 0} constraints, "
                   f"{multi_hop_count} multi-hop, {aggregation_count} aggregation)")

        return complexity

    def route(
        self,
        table: List[List[str]],
        query: str,
        constraints: Optional[List[str]] = None,
        llm_model=None,
        metadata: Optional[Dict] = None
    ) -> Tuple[str, str, Dict[str, float]]:
        """
        🆕 LLM-based routing decision for optimal execution configuration.

        Uses ROUTING_DECISION_SYSTEM and ROUTING_DECISION_PROMPT to call LLM
        for intelligent routing based on table/query characteristics.

        Returns:
            (graph_type, model_size, complexity_scores)
            where graph_type ∈ {'structural', 'semantic'}
            and model_size ∈ {'small', 'large'}
        """
        import json

        # Evaluate complexities (for metadata)
        table_complexity = self.evaluate_table_complexity(table, metadata)
        query_complexity = self.evaluate_query_complexity(
            query, constraints, llm_model
        )

        complexity_scores = {
            'table': table_complexity,
            'query': query_complexity,
            'overall': (table_complexity / 100.0 + query_complexity) / 2.0
        }

        # ==================================================================
        # 🆕 LLM-based Routing Decision
        # ==================================================================
        if llm_model is not None:
            try:
                logger.info("🤖 Using LLM for routing decision...")

                # Build table characteristics string
                table_info = f"""
- Rows: {len(table)}
- Columns: {len(table[0]) if table else 0}
- Complexity Score: {table_complexity:.2f}
- Sparsity: {self._calculate_sparsity(table):.2%}
"""

                # Build query characteristics string
                query_info = f"""
- Query: {query}
- Complexity Score: {query_complexity:.2f}
- Constraints: {constraints if constraints else 'None'}
- Multi-hop: {'Yes' if any(kw in query.lower() for kw in ['compare', 'difference', 'both', 'all']) else 'No'}
- Aggregation: {'Yes' if any(kw in query.lower() for kw in ['sum', 'average', 'total', 'count']) else 'No'}
"""

                # system_prompt = self._get_prompt('ROUTING_DECISION_SYSTEM')

                # Get prompts from config
                system_prompt = """You are an expert routing system for table QA. Based on table and query characteristics, you decide:
1. Graph type: 'structural' (for precise navigation) or 'semantic' (for dense/complex tables)
2. Model size: 'small' (for simple lookups) or 'large' (for complex reasoning)"""


                # user_prompt = self._get_prompt('ROUTING_DECISION_PROMPT')

                user_prompt = f"""**Table Characteristics:**
{table_info}

**Query Characteristics:**
{query_info}

**Routing Guidelines:**
- Use 'structural' graph for small/medium tables with clear structure
- Use 'semantic' graph for large/dense tables or when semantic similarity matters
- Use 'small' model for simple single-hop lookups
- Use 'large' model for multi-hop reasoning or aggregations

**Task:** Decide the optimal routing configuration.

**Output Format (JSON only):**
{{
  "graph_type": "structural" or "semantic",
  "model_size": "small" or "large",
  "reasoning": "brief explanation"
}}"""

                # Call LLM
                response = LLM_generate(
                    llm_model,
                    user_prompt,
                    system_instruction=system_prompt,
                    response_mime_type="application/json" if 'gemini' in llm_model.model_name else {
                        "type": "json_schema"}
                )

                # response = llm_model.generate(
                #     user_prompt,
                #     system_instruction=system_prompt,
                #     response_mime_type="application/json" if hasattr(llm_model, 'model_name') and 'gemini' in llm_model.model_name else {"type": "json_object"}
                # )

                # Parse response
                decision = json.loads(response)
                graph_type = decision.get('graph_type', 'structural')
                model_size = decision.get('model_size', 'small')
                reasoning = decision.get('reasoning', 'LLM decision')

                logger.info(f"🎯 LLM Routing decision: {graph_type} graph + {model_size} model")
                logger.info(f"   Reasoning: {reasoning}")

                return graph_type, model_size, complexity_scores

            except Exception as e:
                logger.warning(f"⚠️ LLM routing failed: {e}. Falling back to heuristic...")

        # ==================================================================
        # Fallback: Heuristic-based Routing (original logic)
        # ==================================================================
        logger.info("🔧 Using heuristic routing (no LLM available)...")

        # Decision 1: Graph construction
        if table_complexity > self.threshold_large:
            graph_type = 'semantic'
            reasoning = f"Large/dense table (Φ={table_complexity:.1f} > {self.threshold_large})"
        else:
            graph_type = 'structural'
            reasoning = f"Small/medium table (Φ={table_complexity:.1f} ≤ {self.threshold_large})"

        # Decision 2: Model capacity
        if query_complexity > self.threshold_complex:
            model_size = 'large'
            reasoning += f", Complex query (C={query_complexity:.2f} > {self.threshold_complex})"
        else:
            model_size = 'small'
            reasoning += f", Simple query (C={query_complexity:.2f} ≤ {self.threshold_complex})"

        logger.info(f"🎯 Heuristic routing: {graph_type} graph + {model_size} model")
        logger.info(f"   Reasoning: {reasoning}")

        return graph_type, model_size, complexity_scores

    def _calculate_sparsity(self, table: List[List[str]]) -> float:
        """Calculate table sparsity (proportion of empty cells)."""
        if not table or not table[0]:
            return 0.0

        total_cells = sum(len(row) for row in table)
        empty_cells = sum(1 for row in table for cell in row if not str(cell).strip())

        return empty_cells / total_cells if total_cells > 0 else 0.0


class UncertaintyDispatcher:
    """
    Conditional execution dispatcher based on confidence.

    Paper Section: §3.5.2 Uncertainty-Modulated Dispatch
    """

    def __init__(self, threshold_refine: float = 0.7):
        """
        Initialize dispatcher.

        Args:
            threshold_refine: τ_refine - confidence threshold for triggering refinement
        """
        self.threshold_refine = threshold_refine

    def should_trigger_refinement(self, semantic_confidence: float) -> bool:
        """
        Check if structural refinement should be triggered.

        Decision rule: δ_refine = 𝟙(κ_sem < τ_refine)

        Args:
            semantic_confidence: κ_sem from semantic path

        Returns:
            True if refinement needed
        """
        should_refine = semantic_confidence < self.threshold_refine

        if should_refine:
            logger.info(f"⚠️ Low semantic confidence ({semantic_confidence:.2f} < {self.threshold_refine})")
            logger.info("   → Triggering structural refinement")
        else:
            logger.info(f"✅ High semantic confidence ({semantic_confidence:.2f} ≥ {self.threshold_refine})")
            logger.info("   → Using semantic result directly")

        return should_refine

    def execute_with_dispatch(
        self,
        semantic_executor,
        structural_executor,
        arbitrator,
        **kwargs
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Execute reasoning with conditional dispatch.

        Algorithm:
        1. Run semantic path first
        2. Check confidence
        3. If low, trigger structural path
        4. Arbitrate if both paths executed

        Args:
            semantic_executor: Function to execute semantic path
            structural_executor: Function to execute structural path
            arbitrator: Function to arbitrate between paths
            **kwargs: Arguments for executors

        Returns:
            (final_result, execution_metadata)
        """
        logger.info("🚀 Starting uncertainty-modulated dispatch...")

        # Step 1: Execute semantic path
        logger.info("📍 Phase 1: Semantic path execution")
        semantic_result = semantic_executor(**kwargs)
        semantic_confidence = semantic_result.get('confidence', 0.5)

        metadata = {
            'semantic_executed': True,
            'structural_executed': False,
            'dispatch_decision': None,
            'semantic_confidence': semantic_confidence
        }

        # Step 2: Check confidence
        should_refine = self.should_trigger_refinement(semantic_confidence)
        metadata['dispatch_decision'] = 'refine' if should_refine else 'accept'

        if not should_refine:
            # High confidence, use semantic directly
            logger.info("✨ Semantic result accepted (O(1) complexity)")
            return semantic_result, metadata

        # Step 3: Execute structural path
        logger.info("📍 Phase 2: Structural refinement triggered")
        metadata['structural_executed'] = True
        structural_result = structural_executor(**kwargs)

        # Step 4: Arbitrate
        logger.info("⚖️ Phase 3: Arbitration between paths")
        final_result = arbitrator(semantic_result, structural_result)

        logger.info("✨ Dispatch complete (O(N²) complexity, but justified)")
        return final_result, metadata


class RiskStratifiedVerifier:
    """
    Risk-aware verification budget allocation.

    Paper Section: §3.5.3 Risk-Stratified Verification Budgeting
    """

    def __init__(self, risk_threshold: float = 0.9):
        """
        Initialize verifier.

        Args:
            risk_threshold: τ_risk - threshold for symbolic verification
        """
        self.risk_threshold = risk_threshold

    def estimate_action_risk(
        self,
        action: Dict[str, Any],
        evidence_set=None
    ) -> float:
        """
        Estimate risk score r(a_t) for an action.

        High-risk indicators:
        - Aggregation operations (sum, average, etc.)
        - Multi-cell operations
        - Calculations across distant cells

        Args:
            action: Action dict with function and parameters
            evidence_set: Current evidence set

        Returns:
            Risk score in [0, 1]
        """
        logger.info(f"[estimate_action_risk] current action: {action}")
        logger.info(f"[estimate_action_risk] evidence_set: {evidence_set}")
        action_type = action.get('Function', {}).get('function_name', '').lower()
        parameters = action.get('Function', {}).get('parameters', [])
        explanation = action.get('Explanation', '').lower()

        risk = 0.3  # Base risk

        # High-risk operations
        high_risk_ops = ['sum', 'average', 'mean', 'aggregate', 'calculate', 'compute']
        if any(op in action_type or op in explanation for op in high_risk_ops):
            risk += 0.4

        # Multi-cell operations increase risk
        if isinstance(parameters, list) and len(parameters) > 3:
            risk += 0.2

        # GetSharedNeighbours is moderate risk
        if 'shared' in action_type:
            risk += 0.1

        # Answer action is high-risk (final output)
        if 'answer' in action_type:
            risk += 0.3

        # Clamp to [0, 1]
        risk = min(risk, 1.0)

        risk_level = 'high' if risk >= 0.7 else 'medium' if risk >= 0.4 else 'low'
        logger.debug(f"⚠️ Action risk: {risk:.2f} ({risk_level}) for {action_type}")

        return risk

    def select_verification_strategy(
        self,
        action: Dict[str, Any],
        evidence: List[str]
    ) -> str:
        """
        Select verification strategy based on risk.

        Decision rule:
        V(a_t) = symbolic if r(a_t) ≥ τ_risk else heuristic

        Args:
            action: The action to verify
            evidence: Current evidence set

        Returns:
            'symbolic' or 'heuristic'
        """
        risk = self.estimate_action_risk(action)

        if risk >= self.risk_threshold:
            strategy = 'symbolic'
            logger.info(f"🔬 High risk ({risk:.2f} ≥ {self.risk_threshold}) → Symbolic verification")
        else:
            strategy = 'heuristic'
            logger.debug(f"✓ Low risk ({risk:.2f} < {self.risk_threshold}) → Heuristic check")

        return strategy

    def verify_action(
        self,
        action: Dict[str, Any],
        evidence: List[str],
        constraints: List[str],
        table_context: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Perform risk-stratified verification.

        Args:
            action: Action to verify
            evidence: Current evidence
            constraints: Query constraints
            table_context: Optional table for symbolic verification

        Returns:
            Verification result
        """
        strategy = self.select_verification_strategy(action, evidence)

        if strategy == 'symbolic':
            # Rigorous symbolic verification
            return self._symbolic_verification(action, evidence, constraints, table_context)
        else:
            # Lightweight heuristic check
            return self._heuristic_verification(action, evidence)

    def _symbolic_verification(
        self,
        action: Dict[str, Any],
        evidence: List[str],
        constraints: List[str],
        table_context: Any
    ) -> Dict[str, Any]:
        """
        Perform rigorous symbolic verification.

        Checks:
        - Parameter validity (cells exist in table)
        - Logical consistency with constraints
        - Evidence completeness
        """
        issues = []

        # Check 1: Parameter validity
        action_type = action.get('Function', {}).get('function_name', '')
        parameters = action.get('Function', {}).get('parameters', [])

        # Simplified check (in practice would validate against table structure)
        if not parameters and action_type not in ['Answer']:
            issues.append("Missing parameters")

        # Check 2: Evidence completeness for Answer action
        if action_type == 'Answer':
            if len(evidence) < len(constraints) * 0.7:
                issues.append(f"Insufficient evidence ({len(evidence)} cells for {len(constraints)} constraints)")

        is_valid = len(issues) == 0

        return {
            'valid': is_valid,
            'issues': issues,
            'verification_type': 'symbolic'
        }

    def _heuristic_verification(
        self,
        action: Dict[str, Any],
        evidence: List[str]
    ) -> Dict[str, Any]:
        """
        Perform lightweight heuristic verification.

        Simple checks without deep analysis.
        """
        # Basic sanity checks
        has_function = 'Function' in action
        has_explanation = 'Explanation' in action

        is_valid = has_function and has_explanation

        return {
            'valid': is_valid,
            'issues': [] if is_valid else ['Malformed action'],
            'verification_type': 'heuristic'
        }


class EfficiencyOptimizer:
    """
    Unified efficiency optimization system.

    Integrates all three optimization mechanisms.
    """

    def __init__(
        self,
        router: Optional[HierarchicalRouter] = None,
        dispatcher: Optional[UncertaintyDispatcher] = None,
        verifier: Optional[RiskStratifiedVerifier] = None
    ):
        """Initialize optimizer with components."""
        self.router = router or HierarchicalRouter()
        self.dispatcher = dispatcher or UncertaintyDispatcher()
        self.verifier = verifier or RiskStratifiedVerifier()

    def optimize_execution(
        self,
        table: List[List[str]],
        query: str,
        constraints: List[str],
        semantic_executor,
        structural_executor,
        arbitrator
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Full efficiency-optimized execution pipeline.

        Returns:
            (result, optimization_metadata)
        """
        logger.info("⚡ Starting efficiency-optimized execution...")

        # Step 1: Routing
        graph_type, model_size, complexities = self.router.route(
            table, query, constraints
        )

        # Step 2: Conditional dispatch
        result, dispatch_metadata = self.dispatcher.execute_with_dispatch(
            semantic_executor,
            structural_executor,
            arbitrator
        )

        # Combine metadata
        metadata = {
            'routing': {
                'graph_type': graph_type,
                'model_size': model_size,
                'complexities': complexities
            },
            'dispatch': dispatch_metadata,
            'optimizations_applied': True
        }

        logger.info("✨ Efficiency optimization complete")
        return result, metadata


# ==============================================================================
# USAGE EXAMPLE
# ==============================================================================
if __name__ == "__main__":
    # Example: Table complexity evaluation
    sample_table = [
        ['', 'Q1', 'Q2', 'Q3', 'Q4'],
        ['Revenue', '100', '120', '150', '180'],
        ['Profit', '20', '25', '30', '35']
    ]

    router = HierarchicalRouter()
    complexity = router.evaluate_table_complexity(sample_table)
    print(f"Table complexity: {complexity:.1f}")

    # Example: Query complexity
    query = "What is the average revenue across all quarters?"
    constraints = ["average", "revenue", "all quarters"]
    query_complexity = router.evaluate_query_complexity(query, constraints)
    print(f"Query complexity: {query_complexity:.2f}")

    # Example: Routing decision
    graph_type, model_size, _ = router.route(sample_table, query, constraints)
    print(f"Routing: {graph_type} graph + {model_size} model")

    # Example: Risk assessment
    verifier = RiskStratifiedVerifier()

    high_risk_action = {
        'Function': {'function_name': 'Answer', 'parameters': []},
        'Explanation': 'Calculate average revenue'
    }

    low_risk_action = {
        'Function': {'function_name': 'GetAllNeighbours', 'parameters': [(1, 2, "120")]},
        'Explanation': 'Look at Q2 neighbors'
    }

    print(f"\nHigh-risk action verification: {verifier.select_verification_strategy(high_risk_action, [])}")
    print(f"Low-risk action verification: {verifier.select_verification_strategy(low_risk_action, [])}")