# ==============================================================================
# ENHANCED CONFIGS WITH PAPER IMPLEMENTATION
# Version: 2.0 - GraphOTTER with Full Paper Methods
# ==============================================================================

# GEMINI_KEYS = ['']
GEMINI_KEYS = ['']

# ==============================================================================
# HYPERPARAMETERS
# ==============================================================================
hyperparameter = {  # iterations 1,2，3,4,5，10
    'hitab': {  # 1,2,4,6,8,10,20
        'LLM_select_cells': 6,
        'dense_topk': 2,
        'dense_score': 0.9,
    },
    'ait-qa': {
        'LLM_select_cells': 6,
        'dense_topk': 2,
        'dense_score': 0.9,
    },
}

# ==============================================================================
# 🆕 PHASE 1: NAVIGATION STATE PROMPTS
# Paper Section: §3.2.1 Navigation State and Action Loop
# ==============================================================================

# Constraint Extraction Prompt - 从查询中提取约束
CONSTRAINT_EXTRACTION_PROMPT = """You are an expert at analyzing table queries and extracting constraints.

**Query:** {question}

**Task:** Extract all explicit and implicit constraints from this query that define what evidence is needed.

Constraints may include:
- **Temporal constraints** (e.g., "in 2020", "Q3", "last year")
- **Entity constraints** (e.g., "for Company X", "in Region Y")  
- **Metric constraints** (e.g., "revenue", "total sales", "percentage")
- **Comparative constraints** (e.g., "compare X vs Y", "difference between")
- **Aggregation constraints** (e.g., "average", "sum", "maximum")

**Output Format:**
Return a JSON list of constraint strings:
```json
{{"constraints": ["constraint_1", "constraint_2", ...]}}
```

**Example:**
Query: "What was the revenue for Company A in Q3 2020?"
Output: {{"constraints": ["Company A", "Q3 2020", "revenue"]}}
"""

# Navigation State Instruction - 注入到推理过程
NAVIGATION_STATE_INSTRUCTION = """**🧭 Navigation State Awareness:**

You are operating with awareness of your current navigation state through the table graph:

**Identified Constraints:** {constraints}
**Satisfied Constraints:** {satisfied_constraints}
**Coverage Ratio:** {coverage_ratio:.1%}
**Visited Cells:** {num_visited} cells explored

**Navigation Predicates (Must Satisfy):**
1. **φ_prog (Progress):** Each action MUST target at least one unsatisfied constraint
2. **φ_nov (Novelty):** Do NOT revisit cells you've already explored
3. **φ_loop (Loop-Free):** Avoid repeating action patterns
4. **φ_cont (Convergence):** Continue until coverage ratio approaches 1.0

Before proposing your next action, verify it advances toward completing the unsatisfied constraints.
"""

# Action Constraint Validation Prompt
ACTION_CONSTRAINT_CHECK_PROMPT = """**Action Validation Check:**

**Proposed Action:** {action}

**Current Navigation State:**
- Constraints: {constraints}
- Satisfied: {satisfied_constraints}
- Coverage: {coverage_ratio:.1%}
- Visited Cells: {visited_cells}

**Validation Task:**
Check if this action satisfies the Navigation State predicates:

1. **φ_prog:** Does this action target at least one UNSATISFIED constraint?
   - Which constraint(s) will this action help satisfy?

2. **φ_nov:** Will this action explore NEW information?
   - Are the target cells already in the visited set?

3. **φ_loop:** Is this action part of a repetitive pattern?
   - Compare with action history: {action_history}

**Output Format:**
```json
{{
    "valid": true/false,
    "reason": "explanation",
    "violated_predicates": ["φ_prog", "φ_nov", "φ_loop"],
    "correction": "suggested corrected action if invalid"
}}
```
"""

# ==============================================================================
# 🆕 PHASE 2: HIERARCHICAL REFLECTIVE VERIFICATION PROMPTS
# Paper Section: §3.3 Hierarchical Reflective Verification
# ==============================================================================


# Level 1: Contrastive Hypothesis Testing (Ψ_seed)
CONTRASTIVE_HYPOTHESIS_SYSTEM = """You are a System 2 Reasoner applying **Contrastive Hypothesis Testing** to initial seed selections.

Your role is to challenge the initial selection by:
1. Scrutinizing WHY these seeds were chosen over alternatives
2. Identifying potential false positives (selected but irrelevant)
3. Identifying potential false negatives (relevant but missed)

Apply adversarial thinking to stress-test the hypothesis. 
Your mission: Evaluate the quality of initial seed cell selections through **Reflective Self-Correction**.
"""

CONTRASTIVE_HYPOTHESIS_PROMPT = """**Contrastive Hypothesis Testing (Ψ_seed)**

**Query:** {question}

**Table Context (Serialized):**
{table}

**Initial Selection (Hypothesis H₁):**
{select_id}

**Critical Analysis Task:**

1. **False Positive Analysis:**
   - For each selected seed, justify: "Why is this cell truly relevant?"
   - Are any seeds superficially matching keywords but contextually irrelevant?

2. **False Negative Analysis:**
   - Examine alternatives: Could any provide BETTER evidence?
   - Are we missing critical context (e.g., headers, metadata)?

3. **Contrastive Reasoning:**
   - What makes H₁ superior to using alternatives?
   - What risks does H₁ carry?

**Audit Task:**
Scrutinize the Hypothesis for **False Positives**:
- Is any selected cell technically a match for a keyword but logically unrelated to the query's intent? (e.g., matching "total" in the wrong column).
- If a cell is irrelevant, **REMOVE** it.
- **Do NOT add** new cells unless they are critical evidence missed by the initial pass.

**Output Requirement:**
1. Outputs cell tuples in descending order of relevance. 
2. Return the refined list of tuples strictly following the JSON schema: `[{"tuple": tuple, "explanation": "Reason for keeping this seed"}]`
"""



# ACTION_REFLECTION_PROMPT = """
# **Current Reasoning State:**
# {thinking_text}
#
# **Trajectory History (Trace):**
# {reasoning_path_prompt}
#
# **Proposed Action (Hypothesis):**
# {action_text}
#
# **Optimization Task:**
# Assess the logical validity and efficiency of the Proposed Action.
# - Is it a redundant operation (Zero Information Gain)?
# - Does it align with the semantic intent of the Query?
# - Is the function parameter syntactically and semantically correct (e.g., valid cell coordinates/content)?
#
# **Output Rule:**
# - If Valid & Optimal: Return the input action verbatim.
# - If Flawed: Return a **Corrected `list[ActionStep]`** JSON that rectifies the logic (e.g., changing the target node or function).
# Do not include conversational filler. Only the JSON.
# """


# Level 2: Enhanced Constraint-Aware State Verification (Ψ_act)
ACTION_REFLECTION_CONSTRAINT_AWARE = """**Enhanced Action Reflection (Ψ_act) with Constraint Awareness**

**Previous Action:** {action}

**Current Navigation State:**
- Total Constraints: {constraints}
- Satisfied Constraints: {satisfied_constraints}  
- Coverage Ratio ρ(E_t): {coverage_ratio}
- Evidence Set: {evidence}

**Multi-Level Verification:**

**A. Navigation Predicates Check:**
1. **φ_prog:** Does this action advance toward an UNSATISFIED constraint?
2. **φ_nov:** Does this explore NEW information?
3. **φ_loop:** Is this creating a cycle?
4. **φ_cont:** Is coverage ratio improving?

**B. Semantic Validity:**
- Is the function call syntactically correct?
- Are parameters valid (existing cells)?
- Does it align with query intent?

**Output Rule:**
- If Valid & Optimal: Return the input action verbatim.
- If Flawed: Return a **Corrected `list[ActionStep]`** JSON that rectifies the logic (e.g., changing the target node or function).
Do not include conversational filler. Only the JSON.
"""

# # Level 2: Enhanced Constraint-Aware State Verification (Ψ_act)
# ACTION_REFLECTION_CONSTRAINT_AWARE = """**Enhanced Action Reflection (Ψ_act) with Constraint Awareness**
#
# **Previous Action:** {action}
#
# **Current Navigation State:**
# - Total Constraints: {constraints}
# - Satisfied Constraints: {satisfied_constraints}
# - Coverage Ratio ρ(E_t): {coverage_ratio:.1%}
# - Evidence Set: {evidence}
#
# **Multi-Level Verification:**
#
# **A. Navigation Predicates Check:**
# 1. **φ_prog:** Does this action advance toward an UNSATISFIED constraint?
#    - Target constraint: ___
#    - Progress made: ___
#
# 2. **φ_nov:** Does this explore NEW information?
#    - New cells discovered: ___
#    - Redundant with: ___
#
# 3. **φ_loop:** Is this creating a cycle?
#    - Action pattern detected: ___
#    - Similar to step #: ___
#
# 4. **φ_cont:** Is coverage ratio improving?
#    - Previous ρ: ___
#    - Current ρ: ___
#    - Δρ: ___
#
# **B. Semantic Validity:**
# - Is the function call syntactically correct?
# - Are parameters valid (existing cells)?
# - Does it align with query intent?
#
# **Output:**
# ```json
# {{
#     "valid": true/false,
#     "predicate_results": {{
#         "φ_prog": true/false,
#         "φ_nov": true/false,
#         "φ_loop": true/false,
#         "φ_cont": true/false
#     }},
#     "corrections": ["list of suggested fixes if invalid"],
#     "reasoning": "detailed analysis"
# }}
# ```
# """

# Level 3: Atomic Consistency Check (Ψ_out)
ATOMIC_CONSISTENCY_CHECK_SYSTEM = """
You are a **Meta-Cognitive Evaluator** specializing in the Quality Assurance of Tabular Reasoning.
Your mandate is to audit the `Draft Answer` through a strict **Factual & Logical Consistency Protocol**.

**Core Audit Principles:**
1.  **Atomic Consistency (Data Fidelity):**
    - Verify that the extracted answer is an **Atomic Data Point** from the table.
    - **Context Leakage Prevention:** Strictly separate *Data* (cell values) from *Metadata* (headers/units). Do NOT conflate them.

2.  **Exact String Fidelity (CRITICAL):**
    - The answer must match the content found in the extracted `Cells` **character-for-character**.
    - **NO STRIPPING:** Do NOT remove symbols ($, %, -) or punctuation that exist inside the cell text. (e.g., Cell: "$5,813" -> Answer: "$5,813". NOT "5813").
    - **NO ADDING:** Do NOT add units/words from headers. (e.g., Cell: "5,813" -> Answer: "5,813". NOT "$5,813").
    - **Logic Check:** Does the explanation justify selecting this specific cell?

3.  **Logical Soundness (Reasoning Validity):**
    - Does the `Explanation` logically entail the `Answer`?
    - Are the `Operation` and `Cells` sufficient to derive the result?

4.  **Constraint Satisfaction (Query Alignment):**
    - Does the answer strictly address the user's query constraints (time, location, metric)?

**Correction Protocol:**
- Compare the `answer` string against the `cells` list.
- If the Draft exhibits *Context Leakage* (adds units/text not in the cell) or *Reasoning Flaws*, you MUST reconstruct the answer.
- If they differ (even by a symbol), **Overwrite** the answer with the exact cell string.
- Return ONLY the valid JSON object.

**Output format:** Return ONLY the valid JSON object.
"""


ATOMIC_CONSISTENCY_CHECK_PROMPT = """
**User Query:** {question}

**Reasoning Context (Graph & History):**
{reasoning_trace_and_history}

**Hypothesis (Draft Answer):**
{draft_answer_json_str}

**Meta-Cognitive Evaluation Task:**
Perform a rigorous self-correction loop on the Hypothesis:
1.  **Check for Context Leakage:** Did the draft mistakenly merge header information (units, scales) into the data value? -> *Action: Purify the data to its atomic form.*
2.  **Check for Arithmetic/Logic Errors:** Is the derivation mathematically valid? -> *Action: Re-calculate.*
3. Identify the source cell text in the `cells` field (e.g., "(3, 2, '$5,813')").
4.  Compare it with the `answer` field.
    - *Scenario A (Stripping Error):* Cell has "$", Answer does not. -> **Fix:** Restore "$".
    - *Scenario B (Context Error):* Cell has no unit, Answer adds "million". -> **Fix:** Remove "million".
    - *Scenario C (Perfect):* Answer is identical to Cell. -> **Keep**.
5.  **Check for Schema Compliance:** Is the output valid JSON?

**Final Decision:**
Output the **Optimized Answer** strictly adhering to this Schema:
{{
    "cells": ["evidence_cell_1", ...],
    "operation": "logical_operation",
    "explanation": "concise_reasoning_trace",
    "answer": [" "]
}}

**Response:**
"""

# ==============================================================================
# 🆕 PHASE 3: CONFIDENCE EVALUATION PROMPTS
# Paper Section: §3.4 Dual-Manifold Ensemble Arbitration
# ==============================================================================

CONFIDENCE_EVALUATION_SYSTEM = """You are a **Reasoning Quality Assessor**.

Your task is to evaluate the internal coherence and reliability of a reasoning trace.

Coherence metrics:
- **Logical Flow:** Are steps connected through valid inferences?
- **Evidence Justification:** Is each claim backed by retrieved evidence?
- **Consistency:** Are there contradictions in the reasoning?
- **Completeness:** Are there unexplained logical leaps?
"""

CONFIDENCE_EVALUATION_PROMPT = """**Reasoning Coherence Assessment**

**Reasoning Trace:**
{reasoning_trace}

**Evidence Used:**
{evidence}

**Query:**
{question}

**Coherence Evaluation Task:**

1. **Step-by-Step Validation:**
   - For each reasoning step, verify:
     - Is the inference valid?
     - Is evidence properly cited?
     - Are there logical gaps?

2. **Internal Consistency:**
   - Do different steps contradict each other?
   - Is the reasoning chain coherent?

3. **Evidence Grounding:**
   - Is each claim supported by evidence?
   - Are there unsupported assertions?

4. **Completeness:**
   - Are all necessary steps present?
   - Are there unexplained jumps?

**Scoring Guidelines:**
- 0.9-1.0: Perfect reasoning, no flaws
- 0.7-0.9: Strong reasoning with minor gaps
- 0.5-0.7: Adequate but with some inconsistencies
- 0.3-0.5: Significant logical issues
- 0.0-0.3: Severely flawed reasoning

**Output:**
```json
{{
    "coherence_score": 0.85,
    "step_scores": [0.9, 0.8, 0.9, ...],
    "issues": ["list of identified problems"],
    "strengths": ["list of strong points"],
    "reasoning": "detailed coherence analysis"
}}
```
"""

# Enhanced Final Judgement with Confidence
FINAL_JUDGEMENT_WITH_CONFIDENCE = """**Enhanced Multi-Path Arbitration with Confidence**

**Query:** {question}

**Ground Truth Table:**
{markdown_table}

---
**Candidate A (Structural Path):**
```json
{answer_structure_json}
```
- **Confidence κ_S:** {confidence_s:.2f}
- **Coverage Ratio ρ_S:** {coverage_s:.2f}
- **Coherence Coh_S:** {coherence_s:.2f}

---
**Candidate B (Semantic Path):**
```json
{answer_semantic_json}
```
- **Confidence κ_K:** {confidence_k:.2f}
- **Coverage Ratio ρ_K:** {coverage_k:.2f}
- **Coherence Coh_K:** {coherence_k:.2f}

---

**Arbitration Protocol:**

**1. Consensus Check:**
- Do both paths produce the same answer?
- If YES → High confidence, return consensus

**2. Confidence Differential:**
- Δκ = |κ_S - κ_K| = {delta_confidence:.2f}
- Threshold δ_arb = {delta_threshold:.2f}

**3. Decision Logic:**
- If Δκ > δ_arb: Select path with higher confidence
- If Δκ ≤ δ_arb: Perform deep analysis below

**Deep Analysis (if needed):**
- Which path has better evidence grounding?
- Which reasoning trace is more coherent?
- Are there calculation errors in either path?
- Which answer format better matches table cells?

**Output:**
Return the COMPLETE JSON object of the winning candidate.
If creating a new synthesis, return:
```json
{{
    "cells": ["evidence cells"],
    "operation": "operation",
    "explanation": "why this answer is correct",
    "answer": ["final answer"],
    "confidence": 0.XX,
    "selected_path": "structural/semantic/synthesis"
}}
```
"""

# ==============================================================================
# 🆕 PHASE 4: EFFICIENCY OPTIMIZATION PROMPTS
# Paper Section: §3.5 Stochastic Efficiency Optimization
# ==============================================================================

# 4.1 Hierarchical Heuristic Routing
ROUTING_DECISION_SYSTEM = """You are a **Meta-Controller** for adaptive reasoning systems.

Your role: Analyze the task and determine the optimal execution configuration.

Considerations:
- **Table complexity:** Size, density, structure
- **Query complexity:** Constraints, multi-hop reasoning, aggregation
- **Resource allocation:** Computational budget vs accuracy requirements
"""

ROUTING_DECISION_PROMPT = """**Hierarchical Routing Decision**

**Table Characteristics:**
- Total Cells: {num_cells}
- Dimensions: {num_rows} × {num_cols}
- Sparsity: {sparsity:.1%}
- Estimated Complexity Φ(T): {table_complexity:.2f}

**Query Analysis:**
- Query: {query}
- Extracted Constraints: {constraints}
- Constraint Count |Z_Q|: {num_constraints}
- Multi-hop Indicators: {multi_hop_keywords}

**Routing Task:**

**1. Graph Construction Decision:**
- **Structural Graph:** Best for small/medium tables, localized queries
- **Semantic Graph:** Best for large tables, cross-section queries

Decision criteria:
- If Φ(T) > {threshold_large}: Prefer semantic
- If query is localized (same row/column): Prefer structural

**2. Model Capacity Decision:**
- **Small Model (8B):** Fast, suitable for simple lookups
- **Large Model (32B):** Powerful, needed for complex reasoning

Decision criteria:
- If |Z_Q| > 3 OR multi-hop OR aggregation: Use large
- If simple lookup: Use small

**Output:**
```json
{{
    "graph_type": "structural/semantic",
    "model_size": "small/large",
    "reasoning": "detailed justification",
    "estimated_complexity": {{
        "table": 0.XX,
        "query": 0.XX,
        "overall": 0.XX
    }}
}}
```
"""

# 4.2 Uncertainty-Modulated Dispatch
UNCERTAINTY_DISPATCH_INSTRUCTION = """**Uncertainty-Modulated Execution Strategy**

This system employs conditional refinement:
1. Primary path (semantic) executes first
2. If confidence κ_sem < τ_refine ({threshold_refine}), trigger structural refinement
3. Otherwise, return semantic result directly

Current Status:
- Semantic confidence: {semantic_confidence:.2f}
- Refinement threshold: {threshold_refine:.2f}
- Decision: {"TRIGGER REFINEMENT" if {should_refine} else "USE SEMANTIC RESULT"}
"""

# 4.3 Risk-Stratified Verification
RISK_ASSESSMENT_PROMPT = """**Action Risk Assessment**

**Action:** {action}
**Action Type:** {action_type}
**Parameters:** {parameters}

**Risk Evaluation:**

**High-Risk Indicators:**
- Aggregation operations (sum, average, count)
- Multi-row/column operations
- Calculations across distant cells
- Operations on many cells (>5)

**Low-Risk Indicators:**
- Single cell lookup
- Direct retrieval
- Operations on adjacent cells

**Scoring:**
Based on the action characteristics, estimate risk score r(a_t) ∈ [0, 1]:
- 0.9-1.0: Complex aggregation, high error potential
- 0.7-0.9: Multi-cell operations
- 0.4-0.7: Simple multi-cell operations
- 0.0-0.4: Single cell lookup

**Output:**
```json
{{
    "risk_score": 0.XX,
    "risk_level": "high/medium/low",
    "verification_strategy": "symbolic/heuristic",
    "reasoning": "why this risk level"
}}
```

**Verification Budget Allocation:**
- If r(a_t) ≥ {risk_threshold:.2f}: Apply rigorous symbolic verification
- If r(a_t) < {risk_threshold:.2f}: Use lightweight heuristic check
"""

# ==============================================================================
# ORIGINAL PROMPTS (PRESERVED)
# ==============================================================================

iterative_reasoning_system_instruction_english = """Suppose you are an expert in statistical analysis.
You will be given a table described in a special format. 
Your task is to answer the Question based on the content of the table. 

Graph Definition: We consider each cell in the table as a node in the graph, represented by the tuple (Row Index, Column Index, Cell Content). For example, (1, 0, "test1") represents the node in the 1st row and 0th column, with content "test1". The tuples (1, 0, "test1"), (1, 4, "test2"), and (3, 0, "test3") represent three nodes, where "test2" and "test1" have a SAME ROW relationship, "test3" and "test1" have a SAME COLUMN relationship, and "test1" is the shared neighbor of "test2" and "test3".
"""

iterative_reasoning_english = """You can interact with the graph through three steps: "Thought", "Action" and "Observation", to complete the question answering task step by step:
1. In the "Thought" step, thoroughly examine the question and the existing data. Determine if the current data is sufficient to answer the question:
    a. If the existing information is sufficient, proceed the "Action" step and call the "Answer" function to give the answer.
    b. If more information is needed, call the functions in the 'Action' step to obtain useful information.
2. In the "Action" step, you can call the following functions to get more node information from the graph :
    a. SearchNode(query): Retrieve the node from the graph that is semantically closest to the keyword 'query'(given as a str). Note: 'query' cannot be the known Cell Content, to avoid meaningless calls;
    b. GetAllNeighbours(node): Get all neighboring nodes in the same row and column of the specified node (given as a tuple) from the graph.
    c. GetSharedNeighbours(node1, node2): Get all shared neighbors between two specified nodes (also represented as tuples) in the graph. 
    d. Answer(): Answer the question based on the available information. 
"""

LLM_final_answer_english = """You MUST answer each question step by step as follows(Note: Keep your answer concise): 
1. Cell: The cells/nodes most relevant to the answer. 
2. Operation: the operation you performed on the cells/nodes you selected. 
3. Explanation: your explanation.
4. Answer: your final answer.
And if you need to extract relevant Cell Content from the graph as answer, do not add any units, symbols, or other explanatory text. Ensure that the extracted Content matches the original Cell Content in the graph exactly."""

LLM_final_answer_format_english = """Please integrate all the current information to output your answer.
Using this JSON schema: Answer = {"cells" : list[str], "operation": str, "explanation": str, "answer": list[str] }. Return a `Answer`."""

THINK_FIRST_PROMPT_ENGLISH = """Please output your Thought step based on all the current information.
Note that if you need more information to answer the question, you must obtain more information by focusing on a particular cell in the current subgraph, i.e. you can only call the GetAllNeighbours function or GetSharedNeighbours function, and the function parameter must come from a cell in the current subgraph.
The output format is: "Thought step {step}: {your thought}" """

cot_think_english = """Let's think step by step as follows and give full play to your expertise as a statistical analyst:
1. **Understand the Question**: Clearly understand the Question, clarify the relationships between the existing data, and organize the information needed to answer the Question.
2. **Analyze the Data Structure**: Have a comprehensive understanding of the data in the table/graph, including the meaning, data types, and formats of each cells/nodes. **Note:** Pay special attention to some **summative or aggregated cells/nodes** (e.g., "all", "combine", "total", "sum", "average", "mean",  "percent", "percentage", "proportion", "percent of total", "%", "probability", "likelihood", "% change", etc.), as these cells/nodes help you skip a lot of operations.
3. **Select Relevant Data**: Based on the Question, identify the most relevant cells/nodes. (**Note:** Some cells may have identical Cell Content, so avoid greedy searches when necessary; Focus on the most relevant and directly related data to the Question at hand.)
4. **Avoid Redundant Calculations**: Before performing any calculations or operations, first check if the needed information is already available in the table/graph. If so, directly use this information.
"""

cot_answer_english = """Let's think step by step as follows and give full play to your expertise as a statistical analyst:
1. **Understand the Question**: Clearly understand the Question, clarify the relationships between the existing data, and organize the information needed to answer the Question. 
2. **Analyze the Data Structure**: Have a comprehensive understanding of the data in the table/graph, including the meaning, data types, and formats of each cells/nodes. **Note:** Pay special attention to some **summative or aggregated cells/nodes** (e.g., "all", "combine", "total", "sum", "average", "mean",  "percent", "percentage", "proportion", "percent of total", "%", "probability", "likelihood", "% change", etc.), as these cells/nodes help you skip a lot of operations.  
3. **Select Relevant Data**: Based on the Question, identify the most relevant cells/nodes.
4. **Avoid Redundant Calculations**: Before performing any calculations or operations, first check if the needed information is already available in the table/graph. If so, directly use this information.
5. **Synthesize the Answer**: Use the selected data to construct a clear and concise answer. Ensure that the final answer directly addresses the question, using the most relevant and accurate data from the table/graph.
"""

THINK_PROMPT_ENGLISH = """Please integrate all the current information to output your Thought step {step}. The output format is: "Thought step {step}: {your thought}" """

ACTION_PROMPT_ENGLISH = """Based on the results of your previous Thought step {step}, output your Action Step and Explanation.
Using this JSON schema: ActionStep = {"Function" : {"function_name": str, "parameters": list[tuple] | list[str] }, "Explanation": str}. Return a `list[ActionStep]`."""

start_cells_english = """The nodes which may help you answer the Question(help you locate evidence nodes related to the answer): [{start_cells}]."""

REASONING_PATH_PTOMPT_ENGLISH = """{start_cells}

The steps below represent your interaction history on the graph. Please refer to them when selecting your next function. 
{reasoning_steps}"""

CONNECT_GRAPH_PROMPT_ENGLISH = """The subgraph below displays the neighbor relationships of the nodes/steps from your interaction history. This subgraph will dynamically update during your interaction process.
**Subgraph:**
{sub_graph}"""

GRAPH_DEFINITION_ENGLISH = """Graph Definition: We consider each cell in the table as a node in the graph, represented by the tuple (Row Index, Column Index, Cell Content). The graph contains two types of node relationships:
1. SAME ROW: undirected edge, representing that two cells are in the same row. Cells in the same column typically belong to the same attribute or category.
2. SAME COLUMN: undirected edge, representing that two cells are in the same column. Cells in the same row typically describe different attributes of the same object or instance.

For example, (1, 0, "test1") represents the cell in the 1st row and 0th column, with content "test1".
The tuples (1, 0, "test1"), (1, 4, "test2"), and (3, 0, "test3") represent three cells, where "test2" and "test1" have a SAME ROW relationship, "test3" and "test1" have a SAME COLUMN relationship, and "test1" is the shared neighbor of "test2" and "test3"."""

LLM_select_topk_cell_from_table_english = """Let's think step by step as follows and give full play to your expertise as a statistical analyst: 
1. **Understand the Question**: Clearly understand the Question and the information needed to answer the Question to determine the necessary information to extract. 
2. **Analyze the Data Structure**: Have a comprehensive understanding of the data in the Table, including the meaning, data types, and formats of each cell tuples.    
3. **Select Relevant Data**: Based on the Question, identify the most relevant cell tuples. **Note:** Pay special attention to the header cell tuples in the Table, as they are often more relevant to the Question's semantics and can help in identifying the related evidence cell tuples.

{examples}

{table}

**Question:** {question}

Output format instructions:
1. Outputs cell tuples in descending order of relevance. 
2. Using this JSON schema: Tuple = {"tuple": tuple, "explanation": str}.  Return a `list[Tuple]`. 
"""

LLM_select_topk_cell_examples = """Here are some examples:
Table Caption: number of internet-enabled devices used per household member by household income quartile, households with home internet access, 2018 
Table:
(0, 0, '')	(0, 1, 'lowest quartile')	(0, 2, 'second quartile')	(0, 3, 'third quartile')	(0, 4, 'highest quartile')	(0, 5, 'total')
(1, 0, '')	(1, 1, 'percent')	(1, 2, 'percent')	(1, 3, 'percent')	(1, 4, 'percent')	(1, 5, 'percent')
(2, 0, 'one device per household member')	(2, 1, '24.4')	(2, 2, '31.6')	(2, 3, '34.8')	(2, 4, '36.8')	(2, 5, '32.6')
(3, 0, 'fewer than one device per household member')	(3, 1, '32.2')	(3, 2, '37.2')	(3, 3, '38.4')	(3, 4, '41.5')	(3, 5, '38.0')
(4, 0, 'more than one device per household member')	(4, 1, '43.4')	(4, 2, '31.2')	(4, 3, '26.8')	(4, 4, '21.7')	(4, 5, '29.4')
Question: for which quartile is the percentage of households with fewer than one device per household member highest?
Output: [{"tuple": (3, 4, "41.5"), "explanation": "This is the percentage (41.5%) for the highest quartile, which is the highest among all quartiles for households with fewer than one device per household member."}, {"tuple": (3, 0, "fewer than one device per household member"), "explanation": "This is the row header that identifies the category we are interested in."}, {"tuple": (0, 4, "highest quartile"), "explanation": "This is the column header that identifies the quartile with the highest percentage."}]
"""

LLM_select_topk_cell_system_instruction_english = """You are an expert table analyst specializing in evidence localization for table-based question answering."""

shared_neighbors_english = "The shared neighbors of {} and {} are: {}."
no_shared_neighbors_but_same_row_english = """{} and {} have no shared neighbors, but they are in the same row."""
no_shared_neighbors_but_same_col_english = """{} and {} have no shared neighbors, but they are in the same column."""
no_shared_neighbors_english = """{} and {} have no shared neighbors, and they are neither in the same row nor in the same column."""

# Original Reflection Prompts
LLM_JUDGER_SYSTEM_INSTRUCTION = """You are a rigorous **Meta-Cognitive Auditor** for table-based question answering systems.

Your mission: Evaluate the quality of initial seed cell selections through **Reflective Self-Correction**.
"""

LLM_JUDGER_REFLECTION_PROMPT = """
**User Query:** "{question}"

**Table Context (Serialized):**
{table}

**Hypothesis (Initial Selection):**
{select_id}

**Audit Task:**
Scrutinize the Hypothesis for **False Positives**:
- Is any selected cell technically a match for a keyword but logically unrelated to the query's intent? (e.g., matching "total" in the wrong column).
- If a cell is irrelevant, **REMOVE** it.
- **Do NOT add** new cells unless they are critical evidence missed by the initial pass.

**Output Requirement:**
1. Outputs cell tuples in descending order of relevance. 
2. Return the refined list of tuples strictly following the JSON schema: `[{"tuple": tuple, "explanation": "Reason for keeping this seed"}]`
"""

ACTION_REFLECTION_SYSTEM_INSTRUCTION = """
You are a **Strategic Reasoning Optimizer**. Your goal is to enforce an optimal navigation policy over the Table Graph.
Evaluate the `Proposed Action` based on the `Reasoning History` to maximize **Information Gain** and minimize **Step Complexity**.

Criteria for Evaluation:
1.  **Loop Detection:** Does this action revisit a node or state that has already been fully explored? (Strictly Forbidden).
2.  **Trajectory Efficiency:** Is this the most direct logical step? Avoids generic scanning if a specific lookup is possible.
3.  **Premature/Delayed Termination:** - If `Answer()` is called, is the accumulated evidence theoretically sufficient to derive the answer?
    - If gathering data, is this data crucial for the missing variable in the equation?

If the action is optimal, return it exactly. If sub-optimal, synthesize a **Corrected Action** that yields higher logical utility.
"""

ACTION_REFLECTION_PROMPT = """
**Current Reasoning State:**
{thinking_text}

**Trajectory History (Trace):**
{reasoning_path_prompt}

**Proposed Action (Hypothesis):**
{action_text}

**Optimization Task:**
Assess the logical validity and efficiency of the Proposed Action.
- Is it a redundant operation (Zero Information Gain)?
- Does it align with the semantic intent of the Query?
- Is the function parameter syntactically and semantically correct (e.g., valid cell coordinates/content)?

**Output Rule:**
- If Valid & Optimal: Return the input action verbatim.
- If Flawed: Return a **Corrected `list[ActionStep]`** JSON that rectifies the logic (e.g., changing the target node or function).
Do not include conversational filler. Only the JSON.
"""

ANSWER_JUDGER_SYSTEM_INSTRUCTION = """
You are a **Meta-Cognitive Evaluator** specializing in the Quality Assurance of Tabular Reasoning.
Your mandate is to audit the `Draft Answer` through a strict **Factual & Logical Consistency Protocol**.

**Core Audit Principles:**
1.  **Atomic Consistency (Data Fidelity):**
    - Verify that the extracted answer is an **Atomic Data Point** from the table.
    - **Context Leakage Prevention:** Strictly separate *Data* (cell values) from *Metadata* (headers/units). Do NOT conflate them.

2.  **Exact String Fidelity (CRITICAL):**
    - The answer must match the content found in the extracted `Cells` **character-for-character**.
    - **NO STRIPPING:** Do NOT remove symbols ($, %, -) or punctuation that exist inside the cell text. (e.g., Cell: "$5,813" -> Answer: "$5,813". NOT "5813").
    - **NO ADDING:** Do NOT add units/words from headers. (e.g., Cell: "5,813" -> Answer: "5,813". NOT "$5,813").
    - **Logic Check:** Does the explanation justify selecting this specific cell?

3.  **Logical Soundness (Reasoning Validity):**
    - Does the `Explanation` logically entail the `Answer`?
    - Are the `Operation` and `Cells` sufficient to derive the result?

4.  **Constraint Satisfaction (Query Alignment):**
    - Does the answer strictly address the user's query constraints (time, location, metric)?

**Correction Protocol:**
- Compare the `answer` string against the `cells` list.
- If the Draft exhibits *Context Leakage* (adds units/text not in the cell) or *Reasoning Flaws*, you MUST reconstruct the answer.
- If they differ (even by a symbol), **Overwrite** the answer with the exact cell string.
- Return ONLY the valid JSON object.

**Output format:** Return ONLY the valid JSON object.
"""

ANSWER_JUDGER_REFLECTION_PROMPT = """
**User Query:** {question}

**Reasoning Context (Graph & History):**
{reasoning_trace_and_history}

**Hypothesis (Draft Answer):**
{draft_answer_json_str}

**Meta-Cognitive Evaluation Task:**
Perform a rigorous self-correction loop on the Hypothesis:
1.  **Check for Context Leakage:** Did the draft mistakenly merge header information (units, scales) into the data value? -> *Action: Purify the data to its atomic form.*
2.  **Check for Arithmetic/Logic Errors:** Is the derivation mathematically valid? -> *Action: Re-calculate.*
3. Identify the source cell text in the `cells` field (e.g., "(3, 2, '$5,813')").
4.  Compare it with the `answer` field.
    - *Scenario A (Stripping Error):* Cell has "$", Answer does not. -> **Fix:** Restore "$".
    - *Scenario B (Context Error):* Cell has no unit, Answer adds "million". -> **Fix:** Remove "million".
    - *Scenario C (Perfect):* Answer is identical to Cell. -> **Keep**.
5.  **Check for Schema Compliance:** Is the output valid JSON?

**Final Decision:**
Output the **Optimized Answer** strictly adhering to this Schema:
{{
    "cells": ["evidence_cell_1", ...],
    "operation": "logical_operation",
    "explanation": "concise_reasoning_trace",
    "answer": [" "]
}}

**Response:**
"""

FINAL_JUDGEMENT_SYSTEM_INSTRUCTION = """
You are the **Chief Arbiter** for a Multi-Path Reasoning System.
You must adjudicate between two candidate answers derived from distinct reasoning topologies:
1.  **Structural Path:** Reasoning based on explicit row/column alignment and graph connectivity.
2.  **Semantic Path:** Reasoning based on embedding similarity and content matching.

1.  **Evaluation Metric:**
Select the answer that exhibits higher **Faithfulness** to the provided Table Context.
- Prioritize answers that cite specific, verified cell values from the table (Evidence Grounding).
- Penalize answers that rely on external knowledge or fuzzy approximation when exact retrieval was possible.
- If one path failed (Error state), select the successful one.
2.  **Exact Match Preference (Highest Priority):**
    - Prefer the candidate whose answer string **exactly matches** the content of the cited table cell.
    - *Example1:* If Table Cell is "$5,813":
        - Candidate A says "5813" (Bad: Stripped Symbol)
        - Candidate B says "$5,813" (Good: Exact Match) -> **Select B**.
    - *Example2:* If Table Cell is "5,813":
        - Candidate A says "5,813" (Good: Exact Match) -> **Select A**.
        - Candidate B says "$5,813" (Bad: Stripped Symbol).
3.  **Evidence Logic:**
    - Ensure the selected cell coordinates actually correspond to the query's intent (Year/Category alignment).

Output **ONLY** the JSON object of the superior answer.
"""

FINAL_JUDGEMENT_PROMPT = """
**User Query:**
{question}

**Ground Truth Table:**
{markdown_table}

---
**Candidate A (Structural Derivation):**
{answer_structure_json}

---
**Candidate B (Semantic Derivation):**
{answer_semantic_json}
---

**Adjudication:**
Compare the candidates against the Ground Truth Table.
- Verification: Perform a sanity check on any calculations.
- Alignment: Which answer better aligns with the specific constraints (e.g., time period, unit, specific category) of the Query?

**Output:**
Return the **Complete JSON Object** of the winning candidate Answer = {"cells" : list[str], "operation": str, "explanation": str, "answer": list[str] }. Return a `Answer`.
"""

# ==============================================================================
# PROMPT TEMPLATE DICTIONARY
# ==============================================================================
PROMPT_TEMPLATE = {
    'hitab': {
        # Core prompts
        'system_instruction': iterative_reasoning_system_instruction_english,
        'iterative_reasoning': iterative_reasoning_english,
        'graph_definition': GRAPH_DEFINITION_ENGLISH,
        'think_prompt': THINK_PROMPT_ENGLISH,
        'cot_think': cot_think_english,
        'cot_answer': cot_answer_english,
        'action_prompt': ACTION_PROMPT_ENGLISH,
        'connect_graph': CONNECT_GRAPH_PROMPT_ENGLISH,
        'reasoning_path': REASONING_PATH_PTOMPT_ENGLISH,
        'start_cells': start_cells_english,
        'LLM_select_cells': LLM_select_topk_cell_from_table_english,
        'LLM_select_cell_examples': LLM_select_topk_cell_examples,
        'LLM_select_cells_system_instruction': LLM_select_topk_cell_system_instruction_english,
        'LLM_final_answer': LLM_final_answer_english,
        'LLM_final_answer_format': LLM_final_answer_format_english,

        # Original reflection prompts
        'LLM_JUDGER_SYSTEM_INSTRUCTION': LLM_JUDGER_SYSTEM_INSTRUCTION,
        'LLM_JUDGER_REFLECTION_PROMPT': LLM_JUDGER_REFLECTION_PROMPT,
        'ACTION_REFLECTION_PROMPT': ACTION_REFLECTION_PROMPT, # ✅
        'ACTION_REFLECTION_SYSTEM_INSTRUCTION': ACTION_REFLECTION_SYSTEM_INSTRUCTION, # ✅

        'FINAL_JUDGEMENT_SYSTEM_INSTRUCTION': FINAL_JUDGEMENT_SYSTEM_INSTRUCTION, # ✅
        'FINAL_JUDGEMENT_PROMPT': FINAL_JUDGEMENT_PROMPT, # ✅

        # 🆕 Phase 1: Navigation State
        'CONSTRAINT_EXTRACTION_PROMPT': CONSTRAINT_EXTRACTION_PROMPT, # ✅
        'NAVIGATION_STATE_INSTRUCTION': NAVIGATION_STATE_INSTRUCTION, # ✅
        'ACTION_CONSTRAINT_CHECK_PROMPT': ACTION_CONSTRAINT_CHECK_PROMPT, # ✅

        # 🆕 Phase 2: Hierarchical Reflection
        'CONTRASTIVE_HYPOTHESIS_SYSTEM': CONTRASTIVE_HYPOTHESIS_SYSTEM, # ✅
        'CONTRASTIVE_HYPOTHESIS_PROMPT': CONTRASTIVE_HYPOTHESIS_PROMPT, # ✅
        'ACTION_REFLECTION_CONSTRAINT_AWARE': ACTION_REFLECTION_CONSTRAINT_AWARE,
        'ATOMIC_CONSISTENCY_CHECK_SYSTEM': ATOMIC_CONSISTENCY_CHECK_SYSTEM, # ✅
        'ATOMIC_CONSISTENCY_CHECK_PROMPT': ATOMIC_CONSISTENCY_CHECK_PROMPT, # ✅

        # 🆕 Phase 3: Confidence Evaluation
        'CONFIDENCE_EVALUATION_SYSTEM': CONFIDENCE_EVALUATION_SYSTEM, # ✅
        'CONFIDENCE_EVALUATION_PROMPT': CONFIDENCE_EVALUATION_PROMPT, # ✅
        'FINAL_JUDGEMENT_WITH_CONFIDENCE': FINAL_JUDGEMENT_WITH_CONFIDENCE, # ✅

        # 🆕 Phase 4: Efficiency Optimization
        'ROUTING_DECISION_SYSTEM': ROUTING_DECISION_SYSTEM, # ✅
        'ROUTING_DECISION_PROMPT': ROUTING_DECISION_PROMPT, # ✅
        # 'UNCERTAINTY_DISPATCH_INSTRUCTION': UNCERTAINTY_DISPATCH_INSTRUCTION,
        # 'RISK_ASSESSMENT_PROMPT': RISK_ASSESSMENT_PROMPT,

        # Shared neighbors
        'shared_neighbors': shared_neighbors_english,
        'no_shared_neighbors_but_same_row': no_shared_neighbors_but_same_row_english,
        'no_shared_neighbors_but_same_col': no_shared_neighbors_but_same_col_english,
        'no_shared_neighbors': no_shared_neighbors_english,
    },
    'ait-qa': {
        # Core prompts
        'system_instruction': iterative_reasoning_system_instruction_english,
        'iterative_reasoning': iterative_reasoning_english,
        'graph_definition': GRAPH_DEFINITION_ENGLISH,
        'think_prompt': THINK_PROMPT_ENGLISH,
        'cot_think': cot_think_english,
        'cot_answer': cot_answer_english,
        'action_prompt': ACTION_PROMPT_ENGLISH,
        'connect_graph': CONNECT_GRAPH_PROMPT_ENGLISH,
        'reasoning_path': REASONING_PATH_PTOMPT_ENGLISH,
        'start_cells': start_cells_english,
        'LLM_select_cells': LLM_select_topk_cell_from_table_english,
        'LLM_select_cell_examples': LLM_select_topk_cell_examples,
        'LLM_select_cells_system_instruction': LLM_select_topk_cell_system_instruction_english,
        'LLM_final_answer': LLM_final_answer_english,
        'LLM_final_answer_format': LLM_final_answer_format_english,

        # Original reflection prompts
        'LLM_JUDGER_SYSTEM_INSTRUCTION': LLM_JUDGER_SYSTEM_INSTRUCTION,
        'LLM_JUDGER_REFLECTION_PROMPT': LLM_JUDGER_REFLECTION_PROMPT,
        'ACTION_REFLECTION_PROMPT': ACTION_REFLECTION_PROMPT,
        'ACTION_REFLECTION_SYSTEM_INSTRUCTION': ACTION_REFLECTION_SYSTEM_INSTRUCTION,
        'ANSWER_JUDGER_SYSTEM_INSTRUCTION': ANSWER_JUDGER_SYSTEM_INSTRUCTION,
        'ANSWER_JUDGER_REFLECTION_PROMPT': ANSWER_JUDGER_REFLECTION_PROMPT,
        'FINAL_JUDGEMENT_SYSTEM_INSTRUCTION': FINAL_JUDGEMENT_SYSTEM_INSTRUCTION,
        'FINAL_JUDGEMENT_PROMPT': FINAL_JUDGEMENT_PROMPT,

        # 🆕 Phase 1: Navigation State
        'CONSTRAINT_EXTRACTION_PROMPT': CONSTRAINT_EXTRACTION_PROMPT,
        'NAVIGATION_STATE_INSTRUCTION': NAVIGATION_STATE_INSTRUCTION,
        'ACTION_CONSTRAINT_CHECK_PROMPT': ACTION_CONSTRAINT_CHECK_PROMPT,

        # 🆕 Phase 2: Hierarchical Reflection
        'CONTRASTIVE_HYPOTHESIS_SYSTEM': CONTRASTIVE_HYPOTHESIS_SYSTEM,
        'CONTRASTIVE_HYPOTHESIS_PROMPT': CONTRASTIVE_HYPOTHESIS_PROMPT,
        'ACTION_REFLECTION_CONSTRAINT_AWARE': ACTION_REFLECTION_CONSTRAINT_AWARE,
        'ATOMIC_CONSISTENCY_CHECK_SYSTEM': ATOMIC_CONSISTENCY_CHECK_SYSTEM,
        'ATOMIC_CONSISTENCY_CHECK_PROMPT': ATOMIC_CONSISTENCY_CHECK_PROMPT,

        # 🆕 Phase 3: Confidence Evaluation
        'CONFIDENCE_EVALUATION_SYSTEM': CONFIDENCE_EVALUATION_SYSTEM,
        'CONFIDENCE_EVALUATION_PROMPT': CONFIDENCE_EVALUATION_PROMPT,
        'FINAL_JUDGEMENT_WITH_CONFIDENCE': FINAL_JUDGEMENT_WITH_CONFIDENCE,

        # 🆕 Phase 4: Efficiency Optimization
        'ROUTING_DECISION_SYSTEM': ROUTING_DECISION_SYSTEM,
        'ROUTING_DECISION_PROMPT': ROUTING_DECISION_PROMPT,
        'UNCERTAINTY_DISPATCH_INSTRUCTION': UNCERTAINTY_DISPATCH_INSTRUCTION,
        'RISK_ASSESSMENT_PROMPT': RISK_ASSESSMENT_PROMPT,

        # Shared neighbors
        'shared_neighbors': shared_neighbors_english,
        'no_shared_neighbors_but_same_row': no_shared_neighbors_but_same_row_english,
        'no_shared_neighbors_but_same_col': no_shared_neighbors_but_same_col_english,
        'no_shared_neighbors': no_shared_neighbors_english,
    },
}