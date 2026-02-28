import ast
import re
from configs_v1 import PROMPT_TEMPLATE, GEMINI_KEYS, hyperparameter
from Generator.parse_output import get_action_list, parse_action_json, remove_quotes, LLM_json_output_parse
from collections import OrderedDict
import copy
from tools import table2markdown
import json  # 确保导入 json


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

        # 🏆 [ICML Innovation] 双流形存储 (Dual-Manifold Storage)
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

    def _get_prompt(self, key, default=""):
        """
        🛡️ [Robustness] 安全获取 Prompt，自动修复 Tuple 错误
        """
        try:
            template = PROMPT_TEMPLATE[self.dataset].get(key, default)
            if isinstance(template, tuple):
                return str(template[0])
            return str(template)
        except Exception:
            return default

    def initialize_prompt(self):
        '''
        初始化 Prompt，并获取两种图（结构图和语义图）的初始状态。
        '''
        print("\n" + "=" * 50)
        print("🚀 [Initialization] Starting Dual-Manifold Graph Construction...")
        print("=" * 50)

        # 🚀 [ICML Innovation] 获取双重图数据 (Dual-View Initialization)
        cell_id_content_topk, cell_tuple_topk, \
        structure_connect_id_cell_dict, self.structure_connect_graph_result, \
        semantic_connect_id_cell_dict, self.semantic_connect_graph_result = \
            self.graph_retriever.initialize_subgraph(query=self.query)

        # ✅ 持久化存储
        self.structure_connect_id_cell_dict = structure_connect_id_cell_dict
        self.semantic_connect_id_cell_dict = semantic_connect_id_cell_dict

        # 🔍 [Debug Log] 打印图结构信息
        print(f"\n📊 [Graph Info] Structure Graph Nodes: {len(structure_connect_id_cell_dict)}")
        print(f"📄 [Graph Content] Structure (Preview):\n{str(self.structure_connect_graph_result)[:300]}...")

        print(f"\n📊 [Graph Info] Semantic Graph Nodes: {len(semantic_connect_id_cell_dict)}")
        print(f"📄 [Graph Content] Semantic (Preview):\n{str(self.semantic_connect_graph_result)[:300]}...")

        # 整理初始 Seed Cells
        LLM_select_cells = list(cell_id_content_topk['LLM_select'].values())
        retriever_select_cells = list(cell_id_content_topk['retriever_select'].values())
        all_start_cells = LLM_select_cells + retriever_select_cells
        all_start_tuples = cell_tuple_topk['LLM_select'] + cell_tuple_topk['retriever_select']

        self.start_cells = self._get_prompt('start_cells').replace('{start_cells}', ','.join(
            ['{}'.format(i) for i in all_start_tuples]))

        print(f'\n🌱 [Seeds] Identified {len(all_start_tuples)} starting cells.')

        self.cot_think = self._get_prompt('cot_think')
        self.system_instruction = self._get_prompt('system_instruction')
        self.prompt = self._get_prompt('iterative_reasoning').replace('{question}', self.query)

        markdown_table = table2markdown(self.graph_retriever.dealed_rows)
        if self.table_caption:
            self.table_caption = 'Table Caption: {}\n'.format(self.table_caption)

        self.query = '**Question:** {}'.format(self.query)
        markdown_table = "**Table:**\n{}".format(markdown_table)
        self.markdown_table = self.table_caption + markdown_table

        # 保存快照
        self.retrieved_cell_id = list(cell_id_content_topk['LLM_select'].keys()) + list(
            cell_id_content_topk['retriever_select'].keys())
        self.retrieved_cell = copy.deepcopy(all_start_cells)

        self.initial_retrieved_cell = copy.deepcopy(self.retrieved_cell)
        self.initial_retrieved_cell_id = copy.deepcopy(self.retrieved_cell_id)

        # 预热邻居字典
        self.hit_cell_neighbors_history_dict = OrderedDict()
        if self.retrieved_cell and self.structure_connect_id_cell_dict:
            self.hit_cell_neighbors_history_dict[self.retrieved_cell[0]] = self.structure_connect_id_cell_dict

    def _reset_state(self, graph_type="Structure"):
        """
        🚀 [System] 环境重置器
        """
        print(f"\n🔄 [System Reset] Switching context to [{graph_type}] Manifold...")
        self.step = 1
        self.output = ''
        self.search_cell_history_dict = OrderedDict()
        self.Intermediate_results = OrderedDict()

        # 恢复初始检索状态
        self.retrieved_cell = copy.deepcopy(self.initial_retrieved_cell)
        self.retrieved_cell_id = copy.deepcopy(self.initial_retrieved_cell_id)

        # 恢复对应图的邻居信息
        self.hit_cell_neighbors_history_dict = OrderedDict()
        target_dict = self.structure_connect_id_cell_dict if graph_type == "Structure" else self.semantic_connect_id_cell_dict

        if self.retrieved_cell and target_dict:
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
        Thinking_prompt = self._get_prompt('think_prompt').replace('{step}', str(self.step))
        self.user_input = [
            self.prompt,
            self.cot_think,
            self.markdown_table,
            '\n' + self.query + '\n',
            self.start_cells + '\n' if self.step == 1 else self.reasoning_path_prompt + '\n',
            self.connect_graph_prompt,
        ]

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
        🚀 [Action Reflection] 动作反思与优化
        """
        try:
            system_instruction = self._get_prompt('ACTION_REFLECTION_SYSTEM_INSTRUCTION')
            prompt_template = self._get_prompt('ACTION_REFLECTION_PROMPT')

            if not system_instruction or not prompt_template:
                return action_text, thinking_text

            reasoning_steps = '\n'.join(
                ['Step {}:'.format(i + 1) + str(self.reasoning_path[i]) for i in range(len(self.reasoning_path))])
            reasoning_path_prompt = self._get_prompt('reasoning_path').replace('{start_cells}',
                                                                               self.start_cells) \
                .replace('{reasoning_steps}', reasoning_steps)

            prompt = prompt_template \
                .replace('{thinking_text}', thinking_text) \
                .replace('{reasoning_path_prompt}', reasoning_path_prompt) \
                .replace('{action_text}', action_text)

            # 🔍 [Debug Log] 打印反思 Prompt
            print('\n' + '-' * 20 + ' 🧠 [Action Reflection Start] ' + '-' * 20)
            if self.args.debug:
                print(f"[Prompt Preview]:\n{prompt[:500]}...")  # 只打印前500字符避免刷屏

            # 呼叫 LLM
            refined_action_text = self.LLM_generate(
                prompt,
                system_instruction=system_instruction,
                response_mime_type="application/json" if 'gemini' in self.model.model_name else {"type": "json_schema"}
            )

            # 🔍 [Debug Log] 打印前后对比
            print(f'📜 [Original Action]: {action_text}')
            print(f'✨ [Refined Action]: {refined_action_text}')
            print('-' * 60 + '\n')

            # 检查返回是否有效
            if refined_action_text and refined_action_text.strip().startswith('['):
                return refined_action_text, thinking_text
            else:
                return action_text, thinking_text

        except Exception as e:
            print(f'⚠️ [Action Reflection Failed] {e}')
            return action_text, thinking_text

    def Action(self, Thinking_text):
        Action_prompt = self._get_prompt('action_prompt').replace('{step}', str(self.step))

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
        self.user_input += ['\n' + Thinking_text.strip().strip('\n') + '\n', Action_prompt]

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
        🚀 [Answer Reflection] 答案反思与原子一致性校验
        """
        try:
            if isinstance(draft_answer_json, dict):
                draft_answer_json_str = json.dumps(draft_answer_json, indent=2, ensure_ascii=False)
            else:
                draft_answer_json_str = str(draft_answer_json)

            history = []
            if self.step > 1:
                history.append('\n' + self.Intermediate_results[self.step - 1]['think'])
                history.append(self.Intermediate_results[self.step - 1]['action'])
                history.append(self.Intermediate_results[self.step - 1]['interaction_prompt'])
            history.append('\n' + thinking_text.strip().strip('\n'))

            reasoning_trace_and_history = f"**Current Subgraph:**\n{self.connect_graph_prompt}\n**Interaction History:**\n{''.join(history)}"

            system_instruction = self._get_prompt('ANSWER_JUDGER_SYSTEM_INSTRUCTION')
            prompt = self._get_prompt('ANSWER_JUDGER_REFLECTION_PROMPT') \
                .replace('{question}', self.query) \
                .replace('{reasoning_trace_and_history}', reasoning_trace_and_history) \
                .replace('{draft_answer_json_str}', draft_answer_json_str)

            # 🔍 [Debug Log] 打印反思 Prompt
            print('\n' + '-' * 20 + ' 🛡️ [Answer Reflection Start] ' + '-' * 20)
            if self.args.debug:
                print(f"[Prompt Preview]:\n{prompt[:500]}...")

            refined_answer_output = self.LLM_generate(
                prompt,
                system_instruction=system_instruction,
                response_mime_type="application/json" if 'gemini' in self.model.model_name else {"type": "json_schema"}
            )

            # 🔍 [Debug Log] 打印前后对比
            print(f'📜 [Draft Answer]:\n{draft_answer_json_str}')
            print(f'✨ [Refined Answer]:\n{refined_answer_output}')
            print('-' * 60 + '\n')

            final_answer_json = LLM_json_output_parse(refined_answer_output)

            if isinstance(final_answer_json, dict) and 'answer' in final_answer_json:
                return final_answer_json
            else:
                print("⚠️ [Answer Judgement Warning] Invalid schema, fallback to draft.")
                return draft_answer_json

        except Exception as e:
            print(f'⚠️ [Answer Judgement Failed] {e}')
            return draft_answer_json

    def Answer(self, Thinking_text, answer_explan='', last_interact_step='', enable_answer_reflection=True):
        final_answer_prompt = self._get_prompt('LLM_final_answer')
        cot_answer = self._get_prompt('cot_answer')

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

        draft_output_str = self.LLM_generate(user_input_draft,
                                             system_instruction=self.system_instruction,
                                             response_mime_type="application/json" if 'gemini' in self.model.model_name else {
                                                 "type": "json_schema"})

        try:
            draft_answer_json = LLM_json_output_parse(draft_output_str)
        except Exception as e:
            print(f"⚠️ [Draft Answer Parse Failed] ⚠️: {e}. Returning raw text dict.")
            draft_answer_json = {"answer": [draft_output_str], "explanation": "Raw output due to parse error",
                                 "cells": [], "operation": "Error"}

        # 3. 根据参数决定是否进行反思
        if enable_answer_reflection:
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
        🚀 [Ensemble Arbitration] 最终仲裁
        """
        print("\n" + "=" * 20 + " ⚖️ [Final Judgement] " + "=" * 20)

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
        print(f"\n>>> 🏁 Starting Reasoning Path: [{graph_type}] <<<")

        # 1. 设置初始图
        self.conn_graph_result = initial_graph
        self.connect_graph_prompt = self._get_prompt('connect_graph').replace('{sub_graph}', self.conn_graph_result)

        repeated_action = []
        is_last_action_repeated = False

        while True:
            # 1. 思考
            Thinking_text = self.Thought()
            print(f'[{graph_type}] 💭 Think: {Thinking_text}')

            # 2. 行动
            Action_text = self.Action(Thinking_text)

            # 3. 行动反思
            if enable_action_reflection:
                Action_text, Thinking_text = self.reflect_on_action(Thinking_text, Action_text)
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
                        tmp_action = f"{tmp_action['function_name']}({', '.join([str(i) for i in tmp_action['parameters']])})"
                    except Exception as e:
                        print(f'[{graph_type}] Action Parse Error: {tmp_action}')
                        continue

                    # === Case 1: 回答问题 ===
                    if action_type == 'Answer' or 'Answer' in action_type:
                        answer_explan_pattern = r'Explanation:(.*)'
                        match = re.search(answer_explan_pattern, explanation_list[t_action])
                        answer_explan = match.group(1).strip('\n') if match else explanation_list[t_action].strip('\n')

                        answer_json = self.Answer(
                            Thinking_text=Thinking_text,
                            answer_explan=answer_explan,
                            enable_answer_reflection=enable_answer_reflection
                        )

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

                            # 动态更新图: 获取新节点及其相关行列
                            hit_cell_same_row_col = self.graph_retriever.getSameRow_ColCells(
                                match_cell_id=self.retrieved_cell_id)

                            # 注意：这里根据 graph_type 使用不同的图构建逻辑
                            # 为了代码复用，我们可以假设 graph_retriever 有方法处理这个，
                            # 或者这里统一使用 hit_cell_connect_graph (这通常是基于结构的)
                            # 如果语义图也需要动态更新，可能需要 graph_retriever 支持。
                            # 暂时复用原逻辑：
                            _, _, self.conn_graph_result = self.graph_retriever.hit_cell_connect_graph(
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
                                hit_cell_same_row_col = self.graph_retriever.getSameRow_ColCells(
                                    match_cell_id=self.retrieved_cell_id)
                                _, _, self.conn_graph_result = self.graph_retriever.hit_cell_connect_graph(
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
                                _, connect_id_cell_dict, cell_shared_neighbors = self.graph_retriever.hit_cell_connect_graph(
                                    hit_cell_same_row_col, get_shared_nei=True)

                                interaction_result.append([tmp_action, '\n' + cell_shared_neighbors])
                                self.reasoning_path_dict[self.step].append(
                                    [action_type, '|'.join([str(i) for i in argument])])
                                one_step_path.append(tmp_action)
                                current_explanation_list.append(explanation_list[t_action])

                                self.hit_cell_neighbors_history_dict[cell1_id] = connect_id_cell_dict
                self.reasoning_path.append(str(one_step_path))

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
        🚀 协调器：双路推理与仲裁
        """
        self.initialize_prompt()

        # 1. 路径 A: 结构图推理 (Structural Path)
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

        # 2. 路径 B: 语义图推理 (Semantic Path)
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

        # 3. 最终仲裁 (Final Judgement)
        final_answer_json = self._select_best_answer(
            answer_structure_json,
            answer_semantic_json
        )

        # 格式化输出
        answer_list = final_answer_json.get('answer', ['Error: No answer field in final JSON'])
        final_answer_str = ', '.join([str(i) for i in answer_list])

        print(f"--- 🏆🏆🏆 Final Selected Answer: {final_answer_str} 🏆🏆🏆 ---")
        return final_answer_str