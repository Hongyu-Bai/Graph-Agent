"""
Confidence Evaluator Module

This module implements confidence evaluation for dual-manifold ensemble arbitration
as described in Paper Section §3.4: Dual-Manifold Ensemble Arbitration.

Core functionality:
- Calculate path confidence κ_P = α·ρ(E_P) + (1-α)·Coh(R_P)
- Evaluate reasoning coherence
- Perform arbitration between structural and semantic paths

Author: Enhanced GraphOTTER Team
Version: 2.0
"""

from typing import Dict, List, Any, Tuple, Optional
import json
import logging
import re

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

class ConfidenceEvaluator:
    """
    Evaluates confidence of reasoning paths for ensemble arbitration.

    The confidence functional κ_P combines:
    - Coverage ratio ρ(E_P): How many constraints are satisfied
    - Coherence Coh(R_P): Internal consistency of reasoning trace
    """

    def __init__(self, alpha: float = 0.6, dataset='hitab'):
        """
        Initialize confidence evaluator.

        Args:
            alpha: Weight for coverage ratio (1-alpha for coherence)
                   Paper default: α = 0.6
        """
        self.alpha = alpha
        self.dataset = dataset

    def calculate_coverage_ratio(
        self,
        evidence_set: List[str],
        constraints: List[str],
        satisfied_constraints: List[str]
    ) -> float:
        """
        Calculate constraint coverage ratio ρ(E_P).

        Args:
            evidence_set: Collected evidence cells
            constraints: All query constraints
            satisfied_constraints: Constraints satisfied by evidence

        Returns:
            Coverage ratio in [0, 1]
        """
        if len(constraints) == 0:
            return 1.0

        # Use satisfied_constraints if provided, else estimate from evidence
        if satisfied_constraints:
            coverage = len(satisfied_constraints) / len(constraints)
        else:
            # Fallback: estimate based on keyword matching
            evidence_text = ' '.join([str(e).lower() for e in evidence_set])
            matched = sum(1 for c in constraints if c.lower() in evidence_text)
            coverage = matched / len(constraints)

        return min(coverage, 1.0)

    def _get_prompt(self, key, default=""):
        """
        🛡️ [Robustness] 安全获取 Prompt，自动修复 Tuple 错误
        """
        try:
            template = PROMPT_TEMPLATE[self.dataset].get(key, default)
            # 如果因为 configs 逗号误写变成了元组，取第一个元素
            if isinstance(template, tuple):
                return str(template[0])
            return str(template)
        except Exception:
            return default

    def to_str(self, value):
        if isinstance(value, list):
            # 用换行符连接所有元素，确保元素本身也是字符串
            return '\n'.join(map(str, value))
        return str(value)


    def calculate_coherence_via_llm(
        self,
        reasoning_trace: str,
        evidence: List[str],
        question: str,
        llm_model,
        prompt_template: str
    ) -> float:
        """
        Calculate reasoning coherence Coh(R_P) using LLM evaluation.

        Args:
            reasoning_trace: The reasoning steps taken
            evidence: Evidence cells used
            question: Original query
            llm_model: LLM instance
            prompt_template: Prompt for coherence evaluation

        Returns:
            Coherence score in [0, 1]
        """
        try:
            # Format prompt
            # prompt = prompt_template.format(
            #     reasoning_trace=reasoning_trace,
            #     evidence=evidence,
            #     question=question
            # )
            # prompt = self._get_prompt('CONFIDENCE_EVALUATION_PROMPT').replace('{reasoning_trace}', reasoning_trace)\
            #     .replace('{evidence}', evidence).replace('{question}', question)
            prompt = (
                self._get_prompt('CONFIDENCE_EVALUATION_PROMPT')
                .replace('{reasoning_trace}', self.to_str(reasoning_trace))
                .replace('{evidence}', self.to_str(evidence))
                .replace('{question}', self.to_str(question))
            )
            # Generate evaluation
            # system_instruction = "You are a reasoning quality assessor."
            system_instruction = self._get_prompt('CONFIDENCE_EVALUATION_SYSTEM')

            response = LLM_generate(
                llm_model,
                prompt,
                system_instruction=system_instruction,
                response_mime_type="application/json" if 'gemini' in llm_model.model_name else {"type": "json_schema"}
            )
            # response = llm_model.generate(
            #     [prompt],
            #     system_instruction=system_instruction,
            #     response_mime_type="application/json",
            #     isrepeated=0.0
            # )

            # Parse response
            if isinstance(response, str):
                result = json.loads(response) if response.strip().startswith('{') else {}
                coherence = float(result.get('coherence_score', 0.7))
            else:
                coherence = 0.7  # Default

            # Clamp to [0, 1]
            coherence = max(0.0, min(1.0, coherence))

            logger.info(f"📊 Coherence score: {coherence:.2f}")
            return coherence

        except Exception as e:
            logger.error(f"❌ Error calculating coherence: {e}")
            # Fallback: heuristic coherence based on trace length
            return self._heuristic_coherence(reasoning_trace)

    def _heuristic_coherence(self, reasoning_trace: str) -> float:
        """
        Fallback heuristic for coherence when LLM fails.

        Simple heuristic based on:
        - Presence of logical connectors
        - Consistent terminology
        - Reasonable length
        """
        score = 0.5  # Base score

        # Check for logical connectors
        connectors = ['therefore', 'because', 'thus', 'since', 'so', 'hence']
        connector_count = sum(1 for c in connectors if c in reasoning_trace.lower())
        score += min(connector_count * 0.05, 0.2)

        # Penalize very short traces
        if len(reasoning_trace) < 100:
            score -= 0.1

        # Reward reasonable length traces
        if 200 < len(reasoning_trace) < 1000:
            score += 0.1

        return max(0.0, min(1.0, score))

    def calculate_path_confidence(
        self,
        evidence_set: List[str],
        reasoning_trace: str,
        constraints: List[str],
        satisfied_constraints: List[str],
        question: str,
        llm_model=None,
        coherence_prompt: str = None
    ) -> Dict[str, float]:
        """
        Calculate overall path confidence κ_P.

        Formula: κ_P = α·ρ(E_P) + (1-α)·Coh(R_P)

        Returns:
            Dict with 'confidence', 'coverage_ratio', 'coherence'
        """
        # Calculate coverage ratio
        coverage = self.calculate_coverage_ratio(
            evidence_set,
            constraints,
            satisfied_constraints
        )

        # Calculate coherence
        if llm_model and coherence_prompt:
            coherence = self.calculate_coherence_via_llm(
                reasoning_trace,
                evidence_set,
                question,
                llm_model,
                coherence_prompt
            )
        else:
            coherence = self._heuristic_coherence(reasoning_trace)

        # Combine with weights
        confidence = self.alpha * coverage + (1 - self.alpha) * coherence

        result = {
            'confidence': confidence,
            'coverage_ratio': coverage,
            'coherence': coherence
        }

        logger.info(f"✨ Path confidence κ_P = {confidence:.2f} "
                   f"(ρ={coverage:.2f}, Coh={coherence:.2f})")

        return result

    def arbitrate_dual_paths(
        self,
        answer_structural: Dict[str, Any],
        answer_semantic: Dict[str, Any],
        confidence_s: float,
        confidence_k: float,
        delta_threshold: float = 0.2,
        llm_model=None,
        llm_judgement_prompt: str = None,
        question: str = None,
        markdown_table: str = None
    ) -> Tuple[Dict[str, Any], str]:
        """
        Arbitrate between structural and semantic path answers.

        Arbitration policy:
        1. If Y_S ≡ Y_K (consensus): Return consensus
        2. If |κ_S - κ_K| > δ_arb: Return higher confidence path
        3. Otherwise: Use LLM for final judgement

        Args:
            answer_structural: Answer from structural path
            answer_semantic: Answer from semantic path
            confidence_s: Structural path confidence κ_S
            confidence_k: Semantic path confidence κ_K
            delta_threshold: Threshold for significant confidence difference
            llm_model: LLM for tie-breaking
            llm_judgement_prompt: Prompt for final judgement
            question: Original query
            markdown_table: Table for context

        Returns:
            (selected_answer, selection_reason)
        """
        logger.info("⚖️ Starting dual-path arbitration...")

        # Extract answers for comparison
        ans_s = answer_structural.get('answer', [])
        ans_k = answer_semantic.get('answer', [])

        # Case 1: Consensus check
        if self._answers_match(ans_s, ans_k):
            logger.info("✅ Consensus: Both paths agree")
            selected = answer_structural
            selected['selected_path'] = 'consensus'
            selected['confidence'] = max(confidence_s, confidence_k)
            return selected, "consensus"

        # Case 2: Confidence differential
        delta = abs(confidence_s - confidence_k)
        logger.info(f"📊 Confidence differential Δκ = {delta:.2f} "
                   f"(threshold δ_arb = {delta_threshold:.2f})")

        if delta > delta_threshold:
            # Select path with higher confidence
            if confidence_s > confidence_k:
                logger.info(f"🏆 Structural path wins (κ_S={confidence_s:.2f} > κ_K={confidence_k:.2f})")
                selected = answer_structural
                selected['selected_path'] = 'structural'
                selected['confidence'] = confidence_s
                return selected, "confidence_differential"
            else:
                logger.info(f"🏆 Semantic path wins (κ_K={confidence_k:.2f} > κ_S={confidence_s:.2f})")
                selected = answer_semantic
                selected['selected_path'] = 'semantic'
                selected['confidence'] = confidence_k
                return selected, "confidence_differential"

        # Case 3: LLM tie-breaking
        logger.info("🤔 Confidence differential too small, invoking LLM arbiter...")

        if llm_model and llm_judgement_prompt:
            selected = self._llm_arbitration(
                answer_structural,
                answer_semantic,
                confidence_s,
                confidence_k,
                llm_model,
                llm_judgement_prompt,
                question,
                markdown_table
            )
            selected['selected_path'] = 'llm_arbitration'
            return selected, "llm_arbitration"
        else:
            # Fallback: select higher confidence even if delta is small
            logger.warning("⚠️ LLM not available, falling back to confidence comparison")
            selected = answer_structural if confidence_s >= confidence_k else answer_semantic
            selected['selected_path'] = 'fallback'
            selected['confidence'] = max(confidence_s, confidence_k)
            return selected, "fallback"

    def _answers_match(self, ans1: List[str], ans2: List[str]) -> bool:
        """
        Check if two answer lists are equivalent.

        Handles various formats and normalizes for comparison.
        """
        if not ans1 or not ans2:
            return False

        # Normalize answers
        norm1 = set([self._normalize_answer(a) for a in ans1])
        norm2 = set([self._normalize_answer(a) for a in ans2])

        return norm1 == norm2

    def _normalize_answer(self, answer: str) -> str:
        """Normalize answer string for comparison."""
        # Convert to lowercase
        normalized = str(answer).lower().strip()

        # Remove extra whitespace
        normalized = ' '.join(normalized.split())

        # Remove common punctuation (but keep meaningful symbols like $, %)
        normalized = re.sub(r'[,\.\(\)]', '', normalized)

        return normalized

    def _llm_arbitration(
        self,
        answer_structural: Dict[str, Any],
        answer_semantic: Dict[str, Any],
        confidence_s: float,
        confidence_k: float,
        llm_model,
        judgement_prompt: str,
        question: str,
        markdown_table: str
    ) -> Dict[str, Any]:
        """
        Use LLM to arbitrate between conflicting answers.

        Returns:
            Selected answer (may be one of inputs or synthesis)
        """
        try:
            # Format prompt with all context
            prompt = judgement_prompt.format(
                question=question,
                markdown_table=markdown_table,
                answer_structure_json=json.dumps(answer_structural, indent=2),
                answer_semantic_json=json.dumps(answer_semantic, indent=2),
                confidence_s=confidence_s,
                confidence_k=confidence_k,
                delta_confidence=abs(confidence_s - confidence_k),
                delta_threshold=0.2
            )

            system_instruction = "You are the chief arbiter for multi-path reasoning."

            response = LLM_generate(
                llm_model,
                prompt,
                system_instruction=system_instruction,
                response_mime_type="application/json" if 'gemini' in llm_model.model_name else {"type": "json_schema"}
            )

            # response = llm_model.generate(
            #     [prompt],
            #     system_instruction=system_instruction,
            #     response_mime_type="application/json",
            #     isrepeated=0.0
            # )

            # Parse response
            if isinstance(response, str):
                # Try to extract JSON
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    result = json.loads(json_match.group())
                    logger.info("✅ LLM arbitration successful")
                    return result

            # Fallback
            logger.warning("⚠️ LLM arbitration failed to parse, using structural path")
            return answer_structural

        except Exception as e:
            logger.error(f"❌ LLM arbitration error: {e}")
            # Fallback to higher confidence
            return answer_structural if confidence_s >= confidence_k else answer_semantic


def format_confidence_for_display(confidence_dict: Dict[str, float]) -> str:
    """Format confidence metrics for human-readable display."""
    return (f"Confidence: {confidence_dict['confidence']:.2f} "
            f"(Coverage: {confidence_dict['coverage_ratio']:.2f}, "
            f"Coherence: {confidence_dict['coherence']:.2f})")


# ==============================================================================
# USAGE EXAMPLE
# ==============================================================================
if __name__ == "__main__":
    # Example usage
    evaluator = ConfidenceEvaluator(alpha=0.6)

    # Simulate structural path
    evidence_s = ["Company A", "$5.2M", "Q3 2020", "Revenue"]
    constraints = ["Company A", "Q3 2020", "revenue"]
    satisfied_s = ["Company A", "Q3 2020", "revenue"]
    trace_s = "First, I located Company A in the table. Then I found Q3 2020 column. Finally, I extracted the revenue value $5.2M."

    confidence_s = evaluator.calculate_path_confidence(
        evidence_s,
        trace_s,
        constraints,
        satisfied_s,
        "What was Company A's revenue in Q3 2020?",
        llm_model=None
    )

    print(f"Structural path: {format_confidence_for_display(confidence_s)}")

    # Simulate semantic path
    evidence_k = ["Company A", "$5.2M", "Q3", "Revenue"]
    satisfied_k = ["Company A", "revenue"]  # Missing one constraint
    trace_k = "I searched for Company A revenue and found $5.2M in the Q3 column."

    confidence_k = evaluator.calculate_path_confidence(
        evidence_k,
        trace_k,
        constraints,
        satisfied_k,
        "What was Company A's revenue in Q3 2020?",
        llm_model=None
    )

    print(f"Semantic path: {format_confidence_for_display(confidence_k)}")

    # Arbitration
    answer_s = {"answer": ["$5.2M"], "cells": evidence_s, "operation": "lookup", "explanation": trace_s}
    answer_k = {"answer": ["$5.2M"], "cells": evidence_k, "operation": "search", "explanation": trace_k}

    selected, reason = evaluator.arbitrate_dual_paths(
        answer_s,
        answer_k,
        confidence_s['confidence'],
        confidence_k['confidence'],
        delta_threshold=0.2
    )

    print(f"\n🏆 Selected answer: {selected['answer']}")
    print(f"Selection reason: {reason}")
    print(f"Path: {selected.get('selected_path', 'unknown')}")