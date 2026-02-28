import ast
import re
from configs_v3 import PROMPT_TEMPLATE, GEMINI_KEYS, hyperparameter
from Generator.parse_output import get_action_list, parse_action_json, remove_quotes, LLM_json_output_parse
from collections import OrderedDict
import copy
from tools import table2markdown, choose_action_text
import json  # 确保导入 json
import logging

# 🆕 Import Enhanced Modules - 导入增强模块
try:
    from state_tracker_v3 import NavigationState, extract_constraints_from_query, analyze_constraint_satisfaction
    from confidence_evaluator_v3 import ConfidenceEvaluator, format_confidence_for_display
    from efficiency_optimizer_v3 import HierarchicalRouter, UncertaintyDispatcher, RiskStratifiedVerifier

    ENHANCED_MODULES_AVAILABLE = True
except ImportError as e:
    logging.warning(f"Enhanced modules not available: {e}")
    ENHANCED_MODULES_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GraphReasoner:
    def __init__(self, args, model, query, table, caption, graph_retriever, dataset='hitab'):
        self.cot_think = ''
        self.system_instruction = ''

        self.dataset = dataset
        self.query = query
        self.table_caption = caption
        self.markdown_table = table
        self.user_input = []

        self.step = 1
        self.max_iteration_depth = args.max_iteration_depth

        self.output = ''

        self.start_cells_prompt = ''
        self.args = args

        self.search_cell_history_dict = OrderedDict()  # search 的结果
        self.Intermediate_results = OrderedDict()  # 中间结果
        self.model = model
        self.graph_retriever = graph_retriever

        self.start_cells = ''
        self.connect_graph_prompt = ''  # 子图prompt
        self.conn_graph_result = []  # 当前正在使用的子图数据
        self.reasoning_path = []  #
        self.reasoning_path_dict = OrderedDict()  # 每一步的推理路径
        self.reasoning_path_prompt = ''  # 推理路径prompt

        # 🏆 [ Innovation] 双流形存储 (Dual-Manifold Storage)
        self.structure_connect_graph_result = []
        self.semantic_connect_graph_result = []

        # 新增：分别存储两种视图的初始邻居字典 (用于状态重置时的恢复)
        self.structure_connect_id_cell_dict = OrderedDict()
        self.semantic_connect_id_cell_dict = OrderedDict()

        # [System] 状态快照 (用于重置)
        self.initial_retrieved_cell = []
        self.initial_retrieved_cell_id = []
        self.retrieved_cell = []
        self.retrieved_cell_id = []
        self.hit_cell_neighbors_history_dict = OrderedDict()

        # ==============================================================================
        # 🆕 Phase 1-4: Enhanced Features Initialization
        # ==============================================================================

        # Phase 1: Navigation State Tracking
        self.nav_state = None  # Will be initialized if enabled
        self.constraints = []  # Query constraints

        # Phase 3: Confidence Evaluation
        self.confidence_evaluator = None
        self.structure_confidence = {}  # Confidence metrics for structure path
        self.semantic_confidence = {}  # Confidence metrics for semantic path
        self.structure_evidence = []  # Evidence collected in structure path
        self.semantic_evidence = []  # Evidence collected in semantic path
        self.structure_trace = ""  # Reasoning trace for structure path
        self.semantic_trace = ""  # Reasoning trace for semantic path

        # Phase 4: Efficiency Optimization
        self.router = None
        self.dispatcher = None
        self.verifier = None
        self.routing_decision = None  # Stores routing metadata

        # Initialize enhanced modules if available and enabled
        if ENHANCED_MODULES_AVAILABLE:
            # Phase 1: Navigation State
            if hasattr(args, 'enable_navigation_state') and args.enable_navigation_state:
                self.nav_state = NavigationState()
                logger.info("✅ Navigation State tracking enabled")

            # Phase 3: Confidence Evaluator
            if hasattr(args, 'enable_confidence_arbitration') and args.enable_confidence_arbitration:
                alpha = getattr(args, 'alpha_confidence', 0.6)
                self.confidence_evaluator = ConfidenceEvaluator(alpha=alpha, dataset=dataset)
                logger.info(f"✅ Confidence Arbitration enabled (α={alpha})")

            # Phase 4: Efficiency Optimization
            if hasattr(args, 'enable_efficiency_optimization') and args.enable_efficiency_optimization:
                self.router = HierarchicalRouter()
                self.dispatcher = UncertaintyDispatcher(
                    threshold_refine=getattr(args, 'confidence_threshold', 0.7)
                )
                self.verifier = RiskStratifiedVerifier(
                    risk_threshold=getattr(args, 'risk_threshold', 0.9)
                )
                logger.info("✅ Efficiency Optimization enabled")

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

    def _build_reasoning_trace(self):
        """
        🆕 Build reasoning trace from intermediate results for confidence evaluation
        """
        trace_parts = []
        for step, result in self.Intermediate_results.items():
            trace_parts.append(f"Step {step}:")
            trace_parts.append(f"  Thought: {result.get('think', '')}")
            trace_parts.append(f"  Action: {result.get('action', '')}")
        return "\n".join(trace_parts)

    def _update_navigation_state(self, new_evidence: list, new_cell_ids: list, action: dict):
        """
        🆕 Update Navigation State after collecting new evidence
        """
        if self.nav_state is not None:
            try:
                # Update evidence
                self.nav_state.update_evidence(new_evidence, new_cell_ids)

                # Analyze new constraint satisfaction
                satisfied = analyze_constraint_satisfaction(
                    self.nav_state.evidence_set,
                    self.nav_state.constraints,
                    self.model
                )
                self.nav_state.update_satisfied_constraints(satisfied)

                # Record action
                self.nav_state.record_action(action, new_evidence)

                logger.debug(f"📊 [Nav State] Coverage: {self.nav_state.coverage_ratio():.1%}, "
                             f"Evidence: {self.nav_state.evidence_set}",
                             f"Constraints: {self.nav_state.constraints}")

            except Exception as e:
                logger.error(f"❌ Navigation State update failed: {e}")

    def initialize_prompt(self):
        '''
        初始化 Prompt，并获取两种图（结构图和语义图）的初始状态。
        '''

        # 🚀 [Innovation] 获取双重图数据 (Dual-View Initialization)
        # 解包 6 个返回值，分别获取结构和语义的 字典(Dict) 和 文本描述(Result)
        cell_id_content_topk, cell_tuple_topk, \
        structure_connect_id_cell_dict, self.structure_connect_graph_result, \
        semantic_connect_id_cell_dict, self.semantic_connect_graph_result = \
            self.graph_retriever.initialize_subgraph(query=self.query)

        # ✅ 持久化存储
        self.structure_connect_id_cell_dict = structure_connect_id_cell_dict
        self.semantic_connect_id_cell_dict = semantic_connect_id_cell_dict

        # 🔍 [Debug Log] 打印图结构信息
        print(f"\n📊 [Graph Info] Structure Graph Nodes: {len(structure_connect_id_cell_dict)}")
        print(f"📄 [Graph Content] Structure (Preview):\n{str(self.structure_connect_graph_result)}...")

        print(f"\n📊 [Graph Info] Semantic Graph Nodes: {len(semantic_connect_id_cell_dict)}")
        print(f"📄 [Graph Content] Semantic (Preview):\n{str(self.semantic_connect_graph_result)}...")

        '''
            整理初始 Seed Cells (共用)
        '''
        LLM_select_cells = list(cell_id_content_topk['LLM_select'].values())
        retriever_select_cells = list(cell_id_content_topk['retriever_select'].values())
        all_start_cells = LLM_select_cells + retriever_select_cells
        all_start_tuples = cell_tuple_topk['LLM_select'] + cell_tuple_topk['retriever_select']

        self.start_cells = self._get_prompt('start_cells').replace('{start_cells}', ','.join(
            ['{}'.format(i) for i in all_start_tuples]))

        print('###' * 20)
        print(f'\n🌱 [Seeds] Identified {len(all_start_tuples)} starting cells.')
        print('###' * 20)

        self.cot_think = self._get_prompt('cot_think')
        self.system_instruction = self._get_prompt('system_instruction')
        self.prompt = self._get_prompt('iterative_reasoning').replace('{question}', self.query)

        markdown_table = table2markdown(self.graph_retriever.dealed_rows)
        if self.table_caption:
            self.table_caption = 'Table Caption: {}\n'.format(self.table_caption)

        clean_query = self.query
        self.query = '**Question:** {}'.format(self.query)
        markdown_table = "**Table:**\n{}".format(markdown_table)
        self.markdown_table = self.table_caption + markdown_table

        '''
            初始化检索记录并保存快照
        '''
        self.retrieved_cell_id = list(cell_id_content_topk['LLM_select'].keys()) + list(
            cell_id_content_topk['retriever_select'].keys())
        self.retrieved_cell = copy.deepcopy(all_start_cells)

        # ⚠️ 保存初始状态快照，用于 _reset_state 恢复
        self.initial_retrieved_cell = copy.deepcopy(self.retrieved_cell)
        self.initial_retrieved_cell_id = copy.deepcopy(self.retrieved_cell_id)

        # 预热：这里默认先用结构图初始化一次（保持逻辑完整性）
        self.hit_cell_neighbors_history_dict = OrderedDict()
        if self.retrieved_cell and self.structure_connect_id_cell_dict:
            # 使用第一个检索到的单元格内容作为 key
            self.hit_cell_neighbors_history_dict[self.retrieved_cell[0]] = self.structure_connect_id_cell_dict

        # ==============================================================================
        # 🆕 Phase 1: Extract and Initialize Constraints (Navigation State)
        # ==============================================================================
        if self.nav_state is not None:
            try:
                logger.info("\n🎯 [Phase 1] Extracting constraints from query...")

                # Extract constraints from query
                constraint_prompt = self._get_prompt('CONSTRAINT_EXTRACTION_PROMPT')
                if constraint_prompt:
                    self.constraints = extract_constraints_from_query(
                        clean_query,
                        self.model,
                        constraint_prompt
                    )
                else:
                    # Fallback: simple keyword extraction
                    self.constraints = [w for w in clean_query.split() if len(w) > 3][:5]

                # Initialize navigation state
                self.nav_state.initialize_constraints(self.constraints)

                # Initial evidence
                self.nav_state.update_evidence(all_start_cells, self.retrieved_cell_id)

                # Analyze initial constraint satisfaction
                satisfied = analyze_constraint_satisfaction(
                    all_start_cells,
                    set(self.constraints),
                    self.model
                )
                self.nav_state.update_satisfied_constraints(satisfied)

                logger.info(f"✅ Navigation State initialized: {len(self.constraints)} constraints, "
                            f"{self.nav_state.coverage_ratio():.1%} coverage")
                logger.info(f"Evidence: {self.nav_state.evidence_set},"
                             f"Constraints: {self.nav_state.constraints}")

            except Exception as e:
                logger.error(f"❌ Phase 1 initialization failed: {e}")
                self.nav_state = None  # Disable if failed



    def _reset_state(self, graph_type="Structure"):
        """
        🚀 [System] 环境重置器：为下一个推理 Agent 清理工作区
        并根据 graph_type 恢复对应的初始邻居信息。
        """
        print(f"--- 🔄 [System Reset] Clearing environment for [{graph_type}] path ---")
        self.step = 1
        self.output = ''
        self.search_cell_history_dict = OrderedDict()
        self.Intermediate_results = OrderedDict()

        # 关键 1：从快照恢复检索到的单元格状态
        self.retrieved_cell = copy.deepcopy(self.initial_retrieved_cell)
        self.retrieved_cell_id = copy.deepcopy(self.initial_retrieved_cell_id)

        # 关键 2：根据图类型恢复对应的初始邻居字典
        self.hit_cell_neighbors_history_dict = OrderedDict()

        target_dict = self.structure_connect_id_cell_dict if graph_type == "Structure" else self.semantic_connect_id_cell_dict

        # 确保我们有初始单元格和对应的字典数据
        if self.retrieved_cell and target_dict:
            # 恢复初始邻居信息，使 Agent 知道起点的周围环境
            self.hit_cell_neighbors_history_dict[self.retrieved_cell[0]] = target_dict

        self.conn_graph_result = []
        self.connect_graph_prompt = ''
        self.reasoning_path = []
        self.reasoning_path_dict = OrderedDict()
        self.reasoning_path_prompt = ''

    def LLM_generate(self, prompt, system_instruction, isrepeated=0.0, response_mime_type=None):
        if 'gemini' not in self.model.model_name:
            result = self.model.generate(prompt, system_instruction=system_instruction, isrepeated=isrepeated,
                                         response_mime_type=response_mime_type)
        else:
            # 兼容 prompt 为列表的情况
            prompt_str = '\n'.join(prompt) if isinstance(prompt, list) else prompt
            result = self.model.generate(prompt_str, system_instruction=system_instruction,
                                         isrepeated=isrepeated,
                                         response_mime_type=response_mime_type)
        return result

    def check_repeated_think_action(self, current_action_list, explanation_list,
                                    repeated_action, is_last_action_repeated, Thinking_text, Action_text):
        action_list = []
        result_action_list = []
        for j in range(len(current_action_list)):
            action = current_action_list[j]
            action_type, argument = parse_action_json(action)
            argument = '|'.join([str(i) for i in argument])
            if [action_type, argument] not in action_list:
                action_list.append([action_type, argument])
                result_action_list.append(action)
        for i in range(len(action_list)):
            action = action_list[i]
            for b_step, act in reversed(self.reasoning_path_dict.items()):
                if action in act:
                    if abs(self.step - b_step) > 1:
                        repeated_action.append(
                            [self.step,
                             f"{current_action_list[i]['function_name']}{str(current_action_list[i]['parameters'])}",
                             b_step])
                    else:
                        is_last_action_repeated = True
        if is_last_action_repeated or len(current_action_list) == 0:
            if is_last_action_repeated:
                prompt = copy.deepcopy(self.user_input[:-2]) + [
                    self._get_prompt('think_prompt').replace('{step}', str(self.step))]

                Thinking_text = self.LLM_generate(prompt, system_instruction=self.system_instruction, isrepeated=0.7)

                Action_prompt = self._get_prompt('action_prompt').replace('{step}', str(self.step))

                prompt = prompt[:-1] + ['\n' + Thinking_text.strip().strip('\n'), '\n' + Action_prompt]
            else:
                print(str(self.step) + str(current_action_list) + 'Action 为空')
                prompt = copy.deepcopy(self.user_input)

            Action_text = self.LLM_generate(prompt, system_instruction=self.system_instruction, isrepeated=0.7)

            result_action_list, explanation_list = get_action_list(Action_text)
            is_last_action_repeated = False

            return result_action_list, explanation_list, repeated_action, is_last_action_repeated, Thinking_text, Action_text

        return result_action_list, explanation_list, repeated_action, is_last_action_repeated, Thinking_text, Action_text

    def Thought(self):
        """
        🆕 Enhanced Thought with IB-Guided Constraint Analysis

        Original: Simple reasoning based on table and previous steps
        Enhanced (Phase 1): Information-Bottleneck guided analysis
          1. Sufficiency Check: Is E_t sufficient?
          2. Gap Analysis: Which constraints are unsatisfied?
          3. Target Identification: What evidence to collect next?
        """
        Thinking_prompt = self._get_prompt('think_prompt').replace('{step}', str(self.step))

        # ==================================================================
        # 🆕 Phase 1: Build Constraint-Aware Thinking Prompt
        # ==================================================================
        constraint_guidance = ""

        if self.nav_state is not None and hasattr(self.args,
                                                  'enable_navigation_state') and self.args.enable_navigation_state:
            try:
                # Get current state
                coverage = self.nav_state.coverage_ratio()
                unsatisfied = list(self.nav_state.constraints - self.nav_state.satisfied_constraints)
                satisfied = list(self.nav_state.satisfied_constraints)

                # constraint_guidance = self._get_prompt('NAVIGATION_STATE_INSTRUCTION')

                # Build IB-guided analysis prompt
                constraint_guidance = f"""
**🎯 Navigation State (Information Bottleneck Guidance):**

1️⃣ **Sufficiency Check:**
   - Current Coverage: {coverage:.1%}
   - Evidence Collected: {len(self.nav_state.evidence_set)} cells
   - Status: {"✅ SUFFICIENT - Consider answering" if coverage >= 0.95 else "❌ INSUFFICIENT - Continue exploring"}

2️⃣ **Gap Analysis (Unsatisfied Constraints):**
   - Total Constraints: {len(self.nav_state.constraints)}
   - ✅ Satisfied ({len(satisfied)}): {satisfied if satisfied else 'None'}
   - ❌ Unsatisfied ({len(unsatisfied)}): {unsatisfied if unsatisfied else 'None'}

3️⃣ **Target Identification:**
   - Your NEXT action should target these unsatisfied constraints: {unsatisfied[:3] if unsatisfied else 'All satisfied!'}
   - Prioritize actions that will satisfy pending constraints
   - Avoid revisiting already explored cells: {list(self.nav_state.visited_cells)[:10]}

**Reasoning Guideline:**
Think about: Which action will maximize information gain toward unsatisfied constraints?
"""

                logger.debug(f"✅ Injected constraint guidance (coverage: {coverage:.1%})")

            except Exception as e:
                logger.error(f"❌ Failed to build constraint guidance: {e}")
                constraint_guidance = ""

        # ==================================================================
        # Build Full Input
        # ==================================================================
        self.user_input = [
            self.prompt,
            self.cot_think,
            self.markdown_table,
            '\n' + self.query + '\n',
            self.start_cells + '\n' if self.step == 1 else self.reasoning_path_prompt + '\n',
            self.connect_graph_prompt,
        ]

        # Add constraint guidance if available
        if constraint_guidance:
            self.user_input.append(constraint_guidance)

        if self.step > 1:
            self.user_input += ['\n' + self.Intermediate_results[self.step - 1]['think'],
                                self.Intermediate_results[self.step - 1]['action'],
                                self.Intermediate_results[self.step - 1]['interaction_prompt']]

        self.user_input += ['\n' + Thinking_prompt]

        if self.args.debug:
            print('Thought prompt：', '\n'.join(self.user_input))

        Thinking = self.LLM_generate(self.user_input, system_instruction=self.system_instruction)
        return Thinking

    def reflect_on_action(self, thinking_text, action_text):
        """
        🚀 [Fully Integrated] Action Reflection with All Verifications in Prompt

        将所有验证都集成到一个LLM调用中：
        - Phase 1: Navigation State Validation (φ predicates)
        - Phase 2 Level 2: Constraint-Aware Verification (Ψ_act)

        这个方法只在Risk-Stratified Verification判断需要时才被调用。
        """
        try:
            # ==================================================================
            # Collect Navigation State Information
            # ==================================================================
            nav_state_context = ""
            if self.nav_state is not None:
                try:
                    # Build comprehensive navigation state context
                    coverage = self.nav_state.coverage_ratio()
                    unsatisfied = list(self.nav_state.constraints - self.nav_state.satisfied_constraints)
                    satisfied = list(self.nav_state.satisfied_constraints)
                    # nav_state_context = self._get_prompt('ACTION_CONSTRAINT_CHECK_PROMPT')
                    nav_state_context = f"""
**📊 Navigation State Context (for Phase 1 & 2 Validation):**

**Current State:**
- Coverage Ratio ρ(E_t): {coverage:.1%}
- Evidence Collected: {len(self.nav_state.evidence_set)} cells
- Visited Cells: {list(self.nav_state.visited_cells)[:10]}
- Steps Taken: {self.nav_state.step_counter}

**Constraints Status:**
- ✅ Satisfied ({len(satisfied)}): {satisfied if satisfied else 'None'}
- ❌ Unsatisfied ({len(unsatisfied)}): {unsatisfied if unsatisfied else 'None'}

**📋 Verification Checklist (You MUST verify ALL):**

1️⃣ **φ_prog (Progress Check):**
   Does this action target an unsatisfied constraint?
   - Unsatisfied constraints: {unsatisfied if unsatisfied else 'All satisfied'}
   - Action should help satisfy at least one of them

2️⃣ **φ_nov (Novelty Check):**
   Does this action explore NEW information?
   - Already visited: {list(self.nav_state.visited_cells)[:10]}
   - Action should NOT revisit these cells

3️⃣ **φ_loop (Loop Detection):**
   Is this action repeating a recent pattern?
   - Recent actions: {[a.get('function_name', '') for a in self.nav_state.action_history[-3:]]}
   - Avoid repetitive patterns

4️⃣ **φ_cont (Convergence Check):**
   Should we continue or answer now?
   - If coverage ≥ 95%, consider answering
   - Current: {coverage:.1%}

**🎯 Constraint-Aware Reflection (Ψ_act):**
Based on the above state, evaluate if the proposed action is optimal.
If NOT optimal, suggest a better action that:
- Targets unsatisfied constraints
- Explores new cells
- Avoids loops
- Makes progress toward the answer
"""

                    logger.debug("✅ Built comprehensive nav state context for reflection")

                except Exception as e:
                    logger.error(f"❌ Failed to build nav state context: {e}")
                    nav_state_context = ""

            # ==================================================================
            # Build Reflection Prompt
            # ==================================================================
            system_instruction = self._get_prompt('ACTION_REFLECTION_SYSTEM_INSTRUCTION')
            if not system_instruction:
                system_instruction = """You are a Critical Thinker who reviews and improves reasoning actions.
Your job is to verify the proposed action against navigation constraints and suggest improvements if needed."""

            # Try to use enhanced prompt first
            prompt_template = self._get_prompt('ACTION_REFLECTION_PROMPT')
            # prompt_template = self._get_prompt('ACTION_REFLECTION_CONSTRAINT_AWARE')
            # if not prompt_template or '{constraints}' not in prompt_template:
            #     # Fallback to standard prompt
            #     prompt_template = self._get_prompt('ACTION_REFLECTION_PROMPT')

            if not prompt_template:
                logger.warning("No reflection prompt available, skipping reflection")
                return action_text, thinking_text

            # Build reasoning path context
            reasoning_steps = '\n'.join(
                ['Step {}:'.format(i + 1) + str(self.reasoning_path[i]) for i in range(len(self.reasoning_path))])
            reasoning_path_prompt = self._get_prompt('reasoning_path').replace('{start_cells}',
                                                                               self.start_cells) \
                .replace('{reasoning_steps}', reasoning_steps)

            # Build full prompt
            prompt = prompt_template \
                .replace('{thinking_text}', thinking_text) \
                .replace('{reasoning_path_prompt}', reasoning_path_prompt) \
                .replace('{action_text}', action_text)

            # Inject navigation state context if available
            if nav_state_context:
                nav_prompt_template = self._get_prompt('ACTION_REFLECTION_CONSTRAINT_AWARE').replace('{action}', action_text)\
                        .replace('{constraints}', str(list(self.nav_state.constraints))) \
                        .replace('{satisfied_constraints}', str(list(self.nav_state.satisfied_constraints))) \
                        .replace('{coverage_ratio}', f"{self.nav_state.coverage_ratio():.1%}") \
                        .replace('{evidence}', str(self.nav_state.evidence_set[:10]))

                prompt = nav_state_context + "\n\n" + nav_prompt_template

                # If using enhanced prompt, fill in specific fields
                # if '{constraints}' in prompt:
                #     prompt = prompt.replace('{constraints}', str(list(self.nav_state.constraints))) \
                #         .replace('{satisfied_constraints}', str(list(self.nav_state.satisfied_constraints))) \
                #         .replace('{coverage_ratio}', f"{self.nav_state.coverage_ratio():.1%}") \
                #         .replace('{evidence}', str(self.nav_state.evidence_set[:10]))

            # 🔍 [Debug Log]
            print('\n' + '-' * 20 + ' 🧠 [Integrated Action Reflection] ' + '-' * 20)
            if self.args.debug:
                print(f"[Prompt Preview]:\n{prompt[:800]}...")

            # Call LLM for reflection
            refined_action_text = self.LLM_generate(
                prompt,
                system_instruction=system_instruction,
                response_mime_type="application/json" if 'gemini' in self.model.model_name else {"type": "json_schema"}
            )

            # # 🔍 [Debug Log]
            # print(f'📜 [Original Action]: {action_text}')
            # print(f'✨ [Refined Action]: {refined_action_text}')
            # print('-' * 60 + '\n')
            #
            # # Validate response
            # if refined_action_text and refined_action_text.strip().startswith('['):
            #     logger.info("✅ Action refined successfully")
            #     return refined_action_text, thinking_text
            # else:
            #     logger.warning("⚠️ Refined action invalid, using original")
            #     return action_text, thinking_text

            # 🔍 [Debug Log]
            print(f'📜 [Original Action]: {action_text}')
            print(f'✨ [Refined Action]: {refined_action_text}')
            print('-' * 60 + '\n')

            # ✅ Validate + Normalize（保留你的调用形态与返回）
            final_action_text, source = choose_action_text(refined_action_text, action_text)
            if source == "refined":
                logger.info("✅ Action refined successfully")
            elif source == "original":
                logger.warning("⚠️ Refined action invalid (case2/bad JSON), using original")
            else:
                logger.error("❌ Using raw text (both invalid JSON)")

            return final_action_text, thinking_text

        except Exception as e:
            logger.error(f'❌ [Action Reflection Failed]: {e}')
            return action_text, thinking_text

    def Action(self, Thinking_text):
        """
        🆕 Enhanced Action with Confidence Estimation

        The LLM generates actions with confidence scores, which will be used
        for Risk-Stratified Verification Budgeting.
        """
        Action_prompt = self._get_prompt('action_prompt').replace('{step}', str(self.step))

        # 🆕 Add confidence request to prompt
        confidence_instruction = """
**⚠️ IMPORTANT: Include Confidence Score**
For EACH action, estimate your confidence (0.0-1.0):
- 1.0: Highly certain this action is correct
- 0.7-0.9: Confident but some uncertainty
- 0.5-0.7: Moderate confidence
- <0.5: Low confidence, action may need verification

Add "confidence": <score> to each action's JSON.
"""

        self.user_input = [
            self.prompt,
            self.markdown_table,
            '\n' + self.query + '\n',
            self.start_cells + '\n' if self.step == 1 else self.reasoning_path_prompt + '\n',
            self.connect_graph_prompt,
        ]
        if self.step > 1:
            self.user_input += ['\n' + self.Intermediate_results[self.step - 1]['think'],
                                self.Intermediate_results[self.step - 1]['action'],
                                self.Intermediate_results[self.step - 1]['interaction_prompt']]

        self.user_input += [
            '\n' + Thinking_text.strip().strip('\n') + '\n',
            confidence_instruction,
            Action_prompt
        ]

        if self.args.debug:
            print('---' * 30)
            print('\n'.join(self.user_input))
            print('---' * 30)

        Action = self.LLM_generate(self.user_input, system_instruction=self.system_instruction,
                                   response_mime_type="application/json" if 'gemini' in self.model.model_name else {
                                       "type": "json_schema"})
        return Action

    def reflect_on_answer(self, thinking_text, draft_answer_json):
        """
        🚀 [ Innovation] Answer Reflection (Atomic Consistency Verification)
        引入“原子一致性”理论，防止单位幻觉。
        """
        try:
            if isinstance(draft_answer_json, dict):
                draft_answer_json_str = json.dumps(draft_answer_json, indent=2, ensure_ascii=False)
            else:
                draft_answer_json_str = str(draft_answer_json)

            # 收集所有历史记录
            history = []
            if self.step > 1:
                history.append('\n' + self.Intermediate_results[self.step - 1]['think'])
                history.append(self.Intermediate_results[self.step - 1]['action'])
                history.append(self.Intermediate_results[self.step - 1]['interaction_prompt'])
            history.append('\n' + thinking_text.strip().strip('\n'))

            reasoning_trace_and_history = f"**Current Subgraph:**\n{self.connect_graph_prompt}\n**Interaction History:**\n{''.join(history)}"

            # system_instruction = self._get_prompt('ANSWER_JUDGER_SYSTEM_INSTRUCTION')
            # prompt = self._get_prompt('ANSWER_JUDGER_REFLECTION_PROMPT') \
            #     .replace('{question}', self.query) \
            #     .replace('{reasoning_trace_and_history}', reasoning_trace_and_history) \
            #     .replace('{draft_answer_json_str}', draft_answer_json_str)

            system_instruction = self._get_prompt('ATOMIC_CONSISTENCY_CHECK_SYSTEM')
            prompt = self._get_prompt('ATOMIC_CONSISTENCY_CHECK_PROMPT') \
                .replace('{question}', self.query) \
                .replace('{reasoning_trace_and_history}', reasoning_trace_and_history) \
                .replace('{draft_answer_json_str}', draft_answer_json_str)

            # 🔍 [Debug Log] 打印反思 Prompt
            print('\n' + '-' * 20 + ' 🛡️ [Answer Reflection Start] ' + '-' * 20)
            if self.args.debug:
                print(f"[Prompt Preview]:\n{prompt[:500]}...")

            # 呼叫 LLM 评审答案
            refined_answer_output = self.LLM_generate(
                prompt,
                system_instruction=system_instruction,
                response_mime_type="application/json" if 'gemini' in self.model.model_name else {"type": "json_schema"}
            )

            # 🔍 [Debug Log] 打印前后对比
            print(f'📜 [Draft Answer]:\n{draft_answer_json_str}')
            print(f'✨ [Refined Answer]:\n{refined_answer_output}')
            print('-' * 60 + '\n')

            # 解析修正后的答案
            final_answer_json = LLM_json_output_parse(refined_answer_output)

            # Schema 校验
            if isinstance(final_answer_json, dict) and 'answer' in final_answer_json:
                return final_answer_json
            else:
                print("⚠️ [Answer Judgement Warning] Invalid schema, fallback to draft.")
                return draft_answer_json

        except Exception as e:
            print(f'⚠️ [Answer Judgement Step Failed] ⚠️: {e}')
            return draft_answer_json

    def Answer(self, Thinking_text, answer_explan='', last_interact_step='', enable_answer_reflection=True):
        """
        Answer 方法，增加了 enable_answer_reflection 参数控制
        返回完整的 JSON 对象，以便 Arbiter 进行判断。
        """
        final_answer_prompt = self._get_prompt('LLM_final_answer')
        cot_answer = self._get_prompt('cot_answer')

        # 1. 构建生成 "草稿答案" 的 Prompt
        user_input_draft = [
            cot_answer,
            final_answer_prompt + '\n',
            self.markdown_table,
            '\n' + self.query + '\n',
            self.start_cells + '\n',
            self.connect_graph_prompt,
        ]
        if self.step > 1:
            user_input_draft += ['\n' + self.Intermediate_results[self.step - 1]['think'],
                                 self.Intermediate_results[self.step - 1]['action'],
                                 self.Intermediate_results[self.step - 1]['interaction_prompt']]

        user_input_draft += ['\n' + Thinking_text.strip().strip('\n') + '\n' + answer_explan, last_interact_step,
                             self._get_prompt('LLM_final_answer_format')]

        if self.args.debug:
            print('--- [Generating Draft Answer] ---')

        # 2. 生成 "草稿答案"
        draft_output_str = self.LLM_generate(user_input_draft,
                                             system_instruction=self.system_instruction,
                                             response_mime_type="application/json" if 'gemini' in self.model.model_name else {
                                                 "type": "json_schema"})

        print('LLM的答案草稿 (Raw):', draft_output_str)

        try:
            draft_answer_json = LLM_json_output_parse(draft_output_str)
        except Exception as e:
            print(f"⚠️ [Draft Answer Parse Failed] ⚠️: {e}. Returning raw text dict.")
            draft_answer_json = {"answer": [draft_output_str], "explanation": "Raw output due to parse error",
                                 "cells": [], "operation": "Error"}

        # 3. 根据参数决定是否进行反思
        if enable_answer_reflection:
            print("--- 🚀 [Answer Reflection Enabled] Starting Reflection... ---")
            final_answer_json = self.reflect_on_answer(Thinking_text, draft_answer_json)
        else:
            print("--- ⏭️ [Answer Reflection Disabled] Skipping Reflection. ---")
            final_answer_json = draft_answer_json

        return final_answer_json

    def filter_actions(self, current_action_list, explanation_list):
        if len(current_action_list) > 1:
            temp, temp_ = [], []
            for i in range(len(current_action_list)):
                if 'answer' not in current_action_list[i]['function_name'].lower():
                    temp.append(current_action_list[i])
                    temp_.append(explanation_list[i])
            return temp, temp_
        return current_action_list, explanation_list

    def tuple2cell(self, argument):
        if (type(argument) == str and argument.startswith('(') and argument.endswith(')')) or type(
                argument) == tuple:
            nei_cell_tuple = ast.literal_eval(argument) if type(argument) == str else argument
            nei_cell_id_exist = True
            col_num = int(nei_cell_tuple[1])
            row_num = int(nei_cell_tuple[0])
            nei_cell_id = len(self.graph_retriever.dealed_rows[0]) * row_num + col_num
        else:
            nei_cell_id_exist, nei_cell_id = self.get_cell_id(argument)
        return nei_cell_id_exist, nei_cell_id

    def get_cell_id(self, argument):
        if argument in self.retrieved_cell:
            cell_index = self.retrieved_cell.index(argument)
            cell_id = self.retrieved_cell_id[cell_index]
            return True, cell_id
        else:
            is_arg_in_search_his = False
            if len(self.search_cell_history_dict) > 0:
                for hit_cell_id, his in self.search_cell_history_dict.items():
                    if is_arg_in_search_his: break
                    for k, v in his.items():
                        if k == argument:
                            is_arg_in_search_his = True
                            cell_id = hit_cell_id
                            break
            if len(self.hit_cell_neighbors_history_dict) > 0 and not is_arg_in_search_his:
                is_hit = False
                for _, neighbors in self.hit_cell_neighbors_history_dict.items():
                    if is_hit: break
                    for k, v in neighbors.items():
                        if v == argument:
                            cell_id = k
                            is_hit = True
                            break
        try:
            cell_id
        except NameError:
            return False, None
        return True, cell_id

    def _select_best_answer(self, ans_struct, ans_sem):
        """
        🚀 [Enhanced] 最终评审员 with Confidence-Based Arbitration

        Arbitration Policy (Paper §3.4):
        1. If Y_S ≡ Y_K (consensus): Return consensus
        2. If |κ_S - κ_K| > δ_arb: Return higher confidence path
        3. Otherwise: Use LLM for final judgement
        """
        print("\n" + "=" * 20 + " ⚖️ [Final Judgement] " + "=" * 20)
        print("--- ⚖️ [Ensemble] Adjudicating between Dual Paths... ---")

        # ==============================================================================
        # 🆕 Phase 3: Confidence-Based Arbitration
        # ==============================================================================
        if self.confidence_evaluator is not None:
            try:
                logger.info("\n🎯 [Phase 3] Performing confidence-based arbitration...")

                # Calculate confidence for both paths
                confidence_s_dict = self.confidence_evaluator.calculate_path_confidence(
                    evidence_set=self.structure_evidence,
                    reasoning_trace=self.structure_trace,
                    constraints=self.constraints,
                    satisfied_constraints=list(self.nav_state.satisfied_constraints) if self.nav_state else [],
                    question=self.query,
                    llm_model=self.model,
                    coherence_prompt=self._get_prompt('CONFIDENCE_EVALUATION_PROMPT')
                )

                confidence_k_dict = self.confidence_evaluator.calculate_path_confidence(
                    evidence_set=self.semantic_evidence,
                    reasoning_trace=self.semantic_trace,
                    constraints=self.constraints,
                    satisfied_constraints=list(self.nav_state.satisfied_constraints) if self.nav_state else [],
                    question=self.query,
                    llm_model=self.model,
                    coherence_prompt=self._get_prompt('CONFIDENCE_EVALUATION_PROMPT')
                )

                # Store for logging
                self.structure_confidence = confidence_s_dict
                self.semantic_confidence = confidence_k_dict

                # Display confidence
                print(f"📊 [Structure Path] {format_confidence_for_display(confidence_s_dict)}")
                print(f"📊 [Semantic Path] {format_confidence_for_display(confidence_k_dict)}")

                # Perform arbitration
                delta_threshold = getattr(self.args, 'arbitration_delta', 0.2)

                selected_answer, selection_reason = self.confidence_evaluator.arbitrate_dual_paths(
                    answer_structural=ans_struct,
                    answer_semantic=ans_sem,
                    confidence_s=confidence_s_dict['confidence'],
                    confidence_k=confidence_k_dict['confidence'],
                    delta_threshold=delta_threshold,
                    llm_model=self.model,
                    llm_judgement_prompt=self._get_prompt('FINAL_JUDGEMENT_WITH_CONFIDENCE'),
                    question=self.query,
                    markdown_table=self.markdown_table
                )

                print(f"\n🏆 [Phase 3 Decision] Selected by: {selection_reason}")
                print(
                    f"   Confidence differential: |{confidence_s_dict['confidence']:.2f} - {confidence_k_dict['confidence']:.2f}| = {abs(confidence_s_dict['confidence'] - confidence_k_dict['confidence']):.2f}")
                print("=" * 60 + "\n")

                return selected_answer

            except Exception as e:
                logger.error(f"❌ [Phase 3] Confidence arbitration failed: {e}")
                logger.info("   Falling back to original arbitration...")

        # ==============================================================================
        # Original Arbitration Logic (Fallback)
        # ==============================================================================

        # 1. 完美一致性检查
        if ans_struct == ans_sem:
            print("✅ [Consensus] Structure and Semantic paths match. High Confidence.")
            return ans_struct

        # 2. 序列化
        try:
            str_struct = json.dumps(ans_struct, indent=2, ensure_ascii=False)
            str_sem = json.dumps(ans_sem, indent=2, ensure_ascii=False)
        except Exception:
            return ans_struct

        # 🔍 [Debug Log] 打印仲裁输入
        print(f"🤔 [Candidate 1 - Structure]:\n{str_struct}")
        print(f"🤔 [Candidate 2 - Semantic]:\n{str_sem}")

        # 3. 调用仲裁 LLM
        sys_inst = self._get_prompt('FINAL_JUDGEMENT_SYSTEM_INSTRUCTION',
                                    """You are a Chief Arbiter. Choose the best answer based on correctness.""")
        prompt_template = self._get_prompt('FINAL_JUDGEMENT_PROMPT',
                                           """Original Query: {question}\nAnswer 1: {answer_structure_json}\nAnswer 2: {answer_semantic_json}\nTask: Return JSON of best answer.""")

        prompt = prompt_template \
            .replace('{question}', self.query) \
            .replace('{markdown_table}', self.markdown_table) \
            .replace('{answer_structure_json}', str_struct) \
            .replace('{answer_semantic_json}', str_sem)

        best_answer_str = self.LLM_generate(
            prompt,
            system_instruction=sys_inst,
            response_mime_type="application/json" if 'gemini' in self.model.model_name else {"type": "json_schema"}
        )

        print(f'\n🏆 [Arbiter Verdict]:\n{best_answer_str}')
        print("=" * 60 + "\n")

        try:
            best_answer_json = LLM_json_output_parse(best_answer_str)
            if "answer" in best_answer_json:
                return best_answer_json
            else:
                print("⚠️ [Arbiter Warning] Invalid JSON. Defaulting to structure path.")
                return ans_struct
        except Exception:
            return ans_struct

    def _run_reasoning_loop(self, graph_type, initial_graph, enable_action_reflection=True,
                            enable_answer_reflection=True):
        """
        🚀 核心推理循环：可以在不同流形（Manifold）上复用
        """
        print(f"\n=== 🏁 Starting Reasoning Path: [{graph_type}] ===")

        # 1. 设置初始图
        self.conn_graph_result = initial_graph
        self.connect_graph_prompt = self._get_prompt('connect_graph').replace('{sub_graph}', self.conn_graph_result)

        repeated_action = []
        is_last_action_repeated = False

        while True:
            # 1. 思考
            Thinking_text = self.Thought()
            print(f'[{graph_type}] 💭 Think: {Thinking_text}')

            # 2. 行动 (带置信度)
            Action_text = self.Action(Thinking_text)

            should_reflect = False
            reflection_reason = "init"

            if enable_action_reflection:
                try:
                    # --- Step 1: 解析动作列表 ---
                    try:
                        parsed = get_action_list(Action_text)
                        if not parsed:
                            raise ValueError("get_action_list returned empty")
                        action_list = parsed[0]  # 可能是 list 或 None
                        if not isinstance(action_list, list) or not action_list:
                            raise ValueError(f"action_list invalid: {type(action_list)} / empty={not action_list}")
                    except Exception:
                        logger.exception("❌ Parse action_list failed")
                        should_reflect = True
                        reflection_reason = "Parse failed, reflecting for safety"
                        # 解析失败就直接反思，不继续走后面的风险评估
                        raise

                    # --- Step 2: 取第一个 action 并抽取 confidence ---
                    try:
                        first_action = action_list[0]
                        if not isinstance(first_action, dict):
                            raise TypeError(f"first_action must be dict, got {type(first_action)}")
                        action_confidence = first_action.get('confidence', 0.5)
                        if not isinstance(action_confidence, (int, float)):
                            raise TypeError(f"confidence must be number, got {type(action_confidence)}")
                    except Exception:
                        logger.exception("❌ Extract first_action / confidence failed")
                        should_reflect = True
                        reflection_reason = "Confidence extraction failed"
                        raise

                    # --- Step 3: 风险评估（可能依赖 verifier/nav_state） ---
                    try:
                        if self.verifier is not None:
                            action_risk = self.verifier.estimate_action_risk(
                                first_action,
                                self.nav_state.evidence_set if self.nav_state else []
                            )
                            risk_threshold = getattr(self.args, 'risk_threshold', 0.9)
                            confidence_threshold = getattr(self.args, 'confidence_threshold', 0.7)

                            if action_risk >= risk_threshold:
                                should_reflect = True
                                reflection_reason = f"High risk ({action_risk:.2f} ≥ {risk_threshold})"
                            elif action_confidence < confidence_threshold:
                                should_reflect = True
                                reflection_reason = f"Low confidence ({action_confidence:.2f} < {confidence_threshold})"
                            else:
                                reflection_reason = f"Skipped (risk={action_risk:.2f}, conf={action_confidence:.2f})"
                        else:
                            confidence_threshold = 0.7
                            should_reflect = action_confidence < confidence_threshold
                            reflection_reason = f"Confidence-based ({action_confidence:.2f})"
                    except Exception:
                        logger.exception("❌ Risk estimation failed")
                        should_reflect = True
                        reflection_reason = "Risk estimation error"
                        raise

                except Exception:
                    # 统一在外层打印一条（可选），上面已经分段打印过细节
                    logger.error("❌ Risk assessment failed (see previous stack above)")
                    # 这里不再覆盖 should_reflect/reflection_reason，保留分段里更精确的原因


            # ==================================================================
            # 🆕 Phase 4: Risk-Stratified Verification Budgeting
            # ==================================================================
            # should_reflect = False
            # reflection_reason = ""
            #
            # if enable_action_reflection:
            #     try:
            #         # Extract confidence from action
            #         action_list = get_action_list(Action_text)[0]
            #         if action_list:
            #             first_action = action_list[0]
            #             action_confidence = first_action.get('confidence', 0.5)  # Default 0.5 if not provided
            #
            #             # Estimate action risk
            #             if self.verifier is not None:
            #                 action_risk = self.verifier.estimate_action_risk(
            #                     first_action,
            #                     self.nav_state.evidence_set if self.nav_state else []
            #                 )
            #
            #                 # Decision: Reflect if high risk OR low confidence
            #                 risk_threshold = getattr(self.args, 'risk_threshold', 0.9)
            #                 confidence_threshold = getattr(self.args, 'confidence_threshold', 0.7)
            #
            #                 if action_risk >= risk_threshold:
            #                     should_reflect = True
            #                     reflection_reason = f"High risk ({action_risk:.2f} ≥ {risk_threshold})"
            #                 elif action_confidence < confidence_threshold:
            #                     should_reflect = True
            #                     reflection_reason = f"Low confidence ({action_confidence:.2f} < {confidence_threshold})"
            #                 else:
            #                     reflection_reason = f"Skipped (risk={action_risk:.2f}, conf={action_confidence:.2f})"
            #             else:
            #                 # No verifier, use confidence only
            #                 confidence_threshold = 0.7
            #                 should_reflect = action_confidence < confidence_threshold
            #                 reflection_reason = f"Confidence-based ({action_confidence:.2f})"
            #         else:
            #             # Can't parse action, reflect to be safe
            #             should_reflect = True
            #             reflection_reason = "Parse failed, reflecting for safety"
            #
            #     except Exception as e:
            #         logger.error(f"❌ Risk assessment failed: {e}")
            #         # On error, reflect to be safe
            #         should_reflect = True
            #         reflection_reason = "Error in risk assessment"

            # 3. 行动反思 (条件触发)
            if should_reflect:
                logger.info(f"🔍 [Phase 4] Triggering reflection: {reflection_reason}")
                Action_text, Thinking_text = self.reflect_on_action(Thinking_text, Action_text)
            else:
                logger.info(f"⚡ [Phase 4] Skipping reflection: {reflection_reason}")

            print(f'[{graph_type}] 🎬 Action: {Action_text}')

            self.reasoning_path_dict[self.step] = []
            interaction_result = []

            current_action_list, explanation_list = get_action_list(Action_text)

            current_action_list, explanation_list, repeated_action, \
            is_last_action_repeated, Thinking_text, Action_text = self.check_repeated_think_action(current_action_list,
                                                                                                   explanation_list,
                                                                                                   repeated_action,
                                                                                                   is_last_action_repeated,
                                                                                                   Thinking_text,
                                                                                                   Action_text)

            current_action_list, explanation_list = self.filter_actions(current_action_list, explanation_list)

            current_explanation_list = []
            if current_action_list:
                one_step_path = []
                for t_action in range(len(current_action_list)):
                    tmp_action = current_action_list[t_action]
                    try:
                        action_type, argument = parse_action_json(tmp_action)
                        tmp_action_str = f"{tmp_action['function_name']}({', '.join([str(i) for i in tmp_action['parameters']])})"
                    except Exception as e:
                        print(f'[{graph_type}] Action Parse Error: {tmp_action}')
                        continue

                    # 注意：Phase 1和Phase 2的验证现在都已经在reflect_on_action的prompt中完成
                    # 这里不再需要额外的验证步骤

                    # === Case 1: 回答问题 ===
                    if action_type == 'Answer' or 'Answer' in action_type:
                        answer_explan_pattern = r'Explanation:(.*)'
                        match = re.search(answer_explan_pattern, explanation_list[t_action])
                        answer_explan = match.group(1).strip('\n') if match else explanation_list[t_action].strip('\n')

                        # 调用 Answer 获取 JSON
                        answer_json = self.Answer(
                            Thinking_text=Thinking_text,
                            answer_explan=answer_explan,
                            enable_answer_reflection=enable_answer_reflection
                        )

                        # ==============================================================================
                        # 🆕 Save evidence and trace for confidence calculation
                        # ==============================================================================
                        if graph_type == "Structure":
                            self.structure_evidence = self.retrieved_cell.copy()
                            self.structure_trace = self._build_reasoning_trace()
                        elif graph_type == "Semantic":
                            self.semantic_evidence = self.retrieved_cell.copy()
                            self.semantic_trace = self._build_reasoning_trace()

                        print(f"--- 🏁 [{graph_type}] Path Finished 🏁 ---")
                        return answer_json

                    # === Case 2: 工具调用 ===
                    elif action_type == 'SearchNode':
                        argument = str(argument[0])
                        search_cell, search_cell_id, search_cell_tuple = self.graph_retriever.search_cell(
                            query=argument,
                            topk=1)
                        if len(search_cell_id) > 0:
                            self.search_cell_history_dict[search_cell_id[0]] = {argument: search_cell[0]}

                        interaction_result.append([tmp_action, search_cell_tuple])
                        self.reasoning_path_dict[self.step].append(
                            [action_type, '|'.join([str(i) for i in [argument]])])

                        one_step_path.append(tmp_action)
                        current_explanation_list.append(explanation_list[t_action])

                        if len(search_cell) > 0 and search_cell[0] not in self.retrieved_cell:
                            self.retrieved_cell.append(search_cell[0])
                            self.retrieved_cell_id.append(search_cell_id[0])

                            # 🆕 Update Navigation State
                            self._update_navigation_state(
                                [search_cell[0]],
                                [search_cell_id[0]],
                                tmp_action
                            )

                            # 动态更新图 (Dynamic Graph Evolution)
                            hit_cell_same_row_col = self.graph_retriever.getSameRow_ColCells(
                                match_cell_id=self.retrieved_cell_id)
                            # 注意：这里根据 graph_type 使用不同的图构建逻辑
                            # 为了代码复用，我们可以假设 graph_retriever 有方法处理这个，
                            # 或者这里统一使用 hit_cell_structure_connect_graph (这通常是基于结构的)
                            # 如果语义图也需要动态更新，可能需要 graph_retriever 支持。
                            # 暂时复用原逻辑：
                            _, _, self.conn_graph_result = self.graph_retriever.hit_cell_structure_connect_graph(
                                hit_cell_same_row_col)

                    elif action_type == 'GetAllNeighbours':
                        argument = argument[0]
                        nei_cell_id_exist, nei_cell_id = self.tuple2cell(argument)

                        if not nei_cell_id_exist:
                            nei_cell_id, nei_cell_id_exist = self.graph_retriever.check_arg_exists(argument)
                        if not nei_cell_id_exist:
                            print(f'[{graph_type}] GetAllNeighbours Not Found: {argument}')
                        else:
                            cell_topk, nei_cells, hit_cell_neighbors_content_id = self.graph_retriever.get_neighbors(
                                add_id_list=[nei_cell_id],
                                get_same_row=False,
                                get_all_nei=True)
                            self.hit_cell_neighbors_history_dict[nei_cell_id] = hit_cell_neighbors_content_id

                            interaction_result.append([tmp_action, '\n' + nei_cells])
                            self.reasoning_path_dict[self.step].append(
                                [action_type, '|'.join([str(i) for i in [argument]])])
                            one_step_path.append(tmp_action)
                            current_explanation_list.append(explanation_list[t_action])

                            if len(cell_topk) > 0 and cell_topk[0] not in self.retrieved_cell:
                                self.retrieved_cell.append(cell_topk[0])
                                self.retrieved_cell_id.append(nei_cell_id)

                                # 🆕 Update Navigation State
                                self._update_navigation_state(
                                    [cell_topk[0]],
                                    [nei_cell_id],
                                    tmp_action
                                )

                                hit_cell_same_row_col = self.graph_retriever.getSameRow_ColCells(
                                    match_cell_id=self.retrieved_cell_id)
                                _, _, self.conn_graph_result = self.graph_retriever.hit_cell_structure_connect_graph(
                                    hit_cell_same_row_col)
                            del nei_cell_id

                    elif action_type == 'GetSharedNeighbours':
                        try:
                            cell1, cell2 = argument if len(argument) == 2 else argument[:2]
                            cell1 = remove_quotes(cell1) if type(cell1) == str else cell1
                            cell2 = remove_quotes(cell2) if type(cell2) == str else cell2
                        except Exception as e:
                            print(f'[{graph_type}] GetSharedNeighbours Parse Error: {argument}')
                        else:
                            cell1_exists, cell1_id = self.tuple2cell(cell1)
                            cell2_exists, cell2_id = self.tuple2cell(cell2)

                            if not cell1_exists:
                                cell1_id, cell1_exists = self.graph_retriever.check_arg_exists(cell1)
                            if not cell2_exists:
                                cell2_id, cell2_exists = self.graph_retriever.check_arg_exists(cell2)
                            if not cell1_exists or not cell2_exists:
                                print(f'[{graph_type}] GetSharedNeighbours Cells Not Found')
                            else:
                                hit_cell_same_row_col = self.graph_retriever.getSameRow_ColCells(
                                    match_cell_id=[cell1_id, cell2_id])
                                _, connect_id_cell_dict, cell_shared_neighbors = self.graph_retriever.hit_cell_structure_connect_graph(
                                    hit_cell_same_row_col, get_shared_nei=True)

                                interaction_result.append([tmp_action, '\n' + cell_shared_neighbors])
                                self.reasoning_path_dict[self.step].append(
                                    [action_type, '|'.join([str(i) for i in argument])])
                                one_step_path.append(tmp_action)
                                current_explanation_list.append(explanation_list[t_action])

                                self.hit_cell_neighbors_history_dict[cell1_id] = connect_id_cell_dict
                self.reasoning_path.append(str(one_step_path))

            # 更新交互结果和Prompt
            interaction_result = '\n'.join(
                ['{}. The result of {} is: {}'.format(i + 1, interaction_result[i][0], interaction_result[i][1]) for i
                 in
                 range(len(interaction_result))])

            print('****' * 20)
            print(f'[{graph_type} - Step {self.step}] 查询结果为：', interaction_result)
            print('****' * 20)

            if len(repeated_action) > 0 and not is_last_action_repeated:
                repeated_action_prompt = self._get_prompt('repeated_action_attention').replace('{step}',
                                                                                               str(self.step)) \
                    .replace('{action}', ','.join([str(i[1]) for i in repeated_action])) \
                    .replace('{last_step}', ','.join(list(set([str(i[2]) for i in repeated_action]))))
                Interaction_prompt = """Observation Step {}:\n{}\n\n{}""".format(str(self.step), interaction_result,
                                                                                 repeated_action_prompt)
                repeated_action = []
            else:
                Interaction_prompt = """Observation Step {}:\n{}""".format(str(self.step), interaction_result)

            self.Intermediate_results[self.step] = {
                'think': Thinking_text.strip().strip('\n').replace('\n', ''),
                'action': f"Action Step {self.step}:\n" + '\n'.join(
                    ['{}. {}'.format(i + 1, current_explanation_list[i]) for i in
                     range(len(current_explanation_list))]),
                'interaction_prompt': Interaction_prompt,
            }

            reasoning_steps = '\n'.join(
                ['Step {}:'.format(i + 1) + str(self.reasoning_path[i]) for i in range(len(self.reasoning_path))])
            self.reasoning_path_prompt = self._get_prompt('reasoning_path').replace('{start_cells}',
                                                                                    self.start_cells) \
                .replace('{reasoning_steps}', reasoning_steps)

            self.connect_graph_prompt = self._get_prompt('connect_graph').replace('{sub_graph}', self.conn_graph_result)

            if self.step > self.max_iteration_depth:
                print("迭代次数超过{}次，该次推理必须回答".format(self.max_iteration_depth))

                answer_json = self.Answer(Thinking_text=Thinking_text,
                                          last_interact_step=f"{self.Intermediate_results[self.step]['action']}\n{self.Intermediate_results[self.step]['interaction_prompt']}\n",
                                          enable_answer_reflection=enable_answer_reflection)
                print(f"--- 🏁 [{graph_type}] Path Finished (Max Iterations) 🏁 ---")
                return answer_json

            self.step += 1

    def iterative_reasoning(self, enable_action_reflection=True, enable_answer_reflection=True):
        """
        🚀 [Enhanced] 协调器：智能路由 + 双路推理 + 置信度仲裁

        原有逻辑：双路径执行（结构图 + 语义图）→ LLM仲裁

        增强逻辑 (Phase 4):
        - 如果启用efficiency_optimization:
          1. Router决定执行策略（单路径vs双路径，图类型，模型大小）
          2. Dispatcher基于置信度决定是否触发精化
        - 否则：保持原有双路径逻辑
        """
        # 1. 初始化 (获取 seeds 和 初始双图)
        self.initialize_prompt()

        # ==================================================================
        # 🆕 Phase 4: Efficiency Optimization with Router & Dispatcher
        # ==================================================================
        if self.router is not None and self.dispatcher is not None:
            logger.info("\n⚡ [Phase 4] Efficiency Optimization Enabled")

            try:
                # Step 1: Hierarchical Routing Decision
                logger.info("🎯 [Phase 4] Step 1: Hierarchical Routing...")
                table_data = self.graph_retriever.dealed_rows if hasattr(self.graph_retriever, 'dealed_rows') else []

                graph_type, model_size, complexities = self.router.route(
                    table=table_data,
                    query=self.query,
                    constraints=self.constraints if self.constraints else None
                )

                self.routing_decision = {
                    'graph_type': graph_type,
                    'model_size': model_size,
                    'complexities': complexities
                }

                logger.info(f"✅ Routing Decision: {graph_type} graph + {model_size} model")
                logger.info(f"   Table complexity: {complexities['table']:.2f}")
                logger.info(f"   Query complexity: {complexities['query']:.2f}")

                # Step 2: Execute Primary Path (based on routing)
                logger.info(f"\n🚀 [Phase 4] Step 2: Executing Primary Path ({graph_type})...")

                primary_graph = self.semantic_connect_graph_result if graph_type == 'semantic' else self.structure_connect_graph_result
                primary_graph_name = "Semantic" if graph_type == 'semantic' else "Structure"

                self._reset_state(graph_type=primary_graph_name)

                try:
                    primary_answer_json = self._run_reasoning_loop(
                        graph_type=primary_graph_name,
                        initial_graph=primary_graph,
                        enable_action_reflection=enable_action_reflection,
                        enable_answer_reflection=enable_answer_reflection
                    )
                except Exception as e:
                    logger.error(f"❌ Primary path ({primary_graph_name}) failed: {e}")
                    primary_answer_json = {"answer": [f"{primary_graph_name} path failed"],
                                           "explanation": str(e), "cells": [], "operation": "Error"}

                # Step 3: Check if refinement needed (Uncertainty-Modulated Dispatch)
                logger.info("\n🤔 [Phase 4] Step 3: Uncertainty-Modulated Dispatch...")

                # Get primary path confidence
                if graph_type == 'semantic':

                    confidence_k_dict = self.confidence_evaluator.calculate_path_confidence(
                        evidence_set=self.semantic_evidence,
                        reasoning_trace=self.semantic_trace,
                        constraints=self.constraints,
                        satisfied_constraints=list(self.nav_state.satisfied_constraints) if self.nav_state else [],
                        question=self.query,
                        llm_model=self.model,
                        coherence_prompt=self._get_prompt('CONFIDENCE_EVALUATION_PROMPT')
                    )

                    # Store for logging
                    self.semantic_confidence = confidence_k_dict

                    primary_confidence = self.semantic_confidence.get('confidence',
                                                                      0.5) if self.semantic_confidence else 0.5
                else:
                    confidence_s_dict = self.confidence_evaluator.calculate_path_confidence(
                        evidence_set=self.structure_evidence,
                        reasoning_trace=self.structure_trace,
                        constraints=self.constraints,
                        satisfied_constraints=list(self.nav_state.satisfied_constraints) if self.nav_state else [],
                        question=self.query,
                        llm_model=self.model,
                        coherence_prompt=self._get_prompt('CONFIDENCE_EVALUATION_PROMPT')
                    )

                    # Store for logging
                    self.structure_confidence = confidence_s_dict

                    primary_confidence = self.structure_confidence.get('confidence',
                                                                       0.5) if self.structure_confidence else 0.5

                should_refine = self.dispatcher.should_trigger_refinement(primary_confidence)

                if should_refine:
                    logger.info(f"⚠️ Low confidence ({primary_confidence:.2f}), triggering refinement path...")

                    # Execute refinement path (the other graph)
                    refinement_graph_name = "Structure" if graph_type == 'semantic' else "Semantic"
                    refinement_graph = self.structure_connect_graph_result if graph_type == 'semantic' else self.semantic_connect_graph_result

                    self._reset_state(graph_type=refinement_graph_name)

                    try:
                        refinement_answer_json = self._run_reasoning_loop(
                            graph_type=refinement_graph_name,
                            initial_graph=refinement_graph,
                            enable_action_reflection=enable_action_reflection,
                            enable_answer_reflection=enable_answer_reflection
                        )
                    except Exception as e:
                        logger.error(f"❌ Refinement path ({refinement_graph_name}) failed: {e}")
                        refinement_answer_json = {"answer": [f"{refinement_graph_name} path failed"],
                                                  "explanation": str(e), "cells": [], "operation": "Error"}

                    # Arbitrate between both paths
                    logger.info("\n⚖️ [Phase 4] Both paths executed, performing arbitration...")

                    if graph_type == 'semantic':
                        final_answer_json = self._select_best_answer(refinement_answer_json, primary_answer_json)
                    else:
                        final_answer_json = self._select_best_answer(primary_answer_json, refinement_answer_json)

                    logger.info("✨ Optimization result: O(N²) complexity (both paths executed)")

                else:
                    logger.info(f"✅ High confidence ({primary_confidence:.2f}), using primary path directly")
                    final_answer_json = primary_answer_json
                    logger.info("✨ Optimization result: O(1) complexity (single path)")

            except Exception as e:
                logger.error(f"❌ Phase 4 Efficiency Optimization failed: {e}")
                logger.info("   Falling back to original dual-path logic...")

                # Fallback to original logic
                return self._execute_dual_path_original(enable_action_reflection, enable_answer_reflection)

        else:
            # ==================================================================
            # Original Logic: Dual-Path Execution
            # ==================================================================
            return self._execute_dual_path_original(enable_action_reflection, enable_answer_reflection)

        # 格式化输出
        if isinstance(final_answer_json, dict):
            answer_list = final_answer_json.get('answer', ['Error: No answer field in final JSON'])
            final_answer_str = ', '.join([str(i) for i in answer_list])

            print(f"\n--- 🏆🏆🏆 Final Selected Answer: {final_answer_str} 🏆🏆🏆 ---")
            return final_answer_str
        else:
            return ""

    def _execute_dual_path_original(self, enable_action_reflection=True, enable_answer_reflection=True):
        """
        🔄 Original dual-path execution logic (for backward compatibility)
        """
        logger.info("\n🔄 Executing original dual-path logic...")

        # 2. 路径 A: 结构图推理 (Structural Path)
        self._reset_state(graph_type="Structure")
        try:
            answer_structure_json = self._run_reasoning_loop(
                graph_type="Structure",
                initial_graph=self.structure_connect_graph_result,
                enable_action_reflection=enable_action_reflection,
                enable_answer_reflection=enable_answer_reflection
            )
        except Exception as e:
            print(f"🔥🔥🔥 [Structure Path Failed] 🔥🔥🔥: {e}")
            answer_structure_json = {"answer": ["Structure path failed"], "explanation": str(e), "cells": [],
                                     "operation": "Error"}

        # 3. 路径 B: 语义图推理 (Semantic Path)
        self._reset_state(graph_type="Semantic")
        try:
            answer_semantic_json = self._run_reasoning_loop(
                graph_type="Semantic",
                initial_graph=self.semantic_connect_graph_result,
                enable_action_reflection=enable_action_reflection,
                enable_answer_reflection=enable_answer_reflection
            )
        except Exception as e:
            print(f"🔥🔥🔥 [Semantic Path Failed] 🔥🔥🔥: {e}")
            answer_semantic_json = {"answer": ["Semantic path failed"], "explanation": str(e), "cells": [],
                                    "operation": "Error"}

        # 4. 最终仲裁 (Final Judgement)
        final_answer_json = self._select_best_answer(
            answer_structure_json,
            answer_semantic_json
        )

        # 格式化输出
        if isinstance(final_answer_json, dict):
            answer_list = final_answer_json.get('answer', ['Error: No answer field in final JSON'])
            final_answer_str = ', '.join([str(i) for i in answer_list])

            print(f"--- 🏆🏆🏆 Final Selected Answer: {final_answer_str} 🏆🏆🏆 ---")
            return final_answer_str
        else:
            return ""