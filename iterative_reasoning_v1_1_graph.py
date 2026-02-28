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
        self.conn_graph_result = []  # 子图
        self.reasoning_path = []  #
        self.reasoning_path_dict = OrderedDict()  # 每一步的推理路径
        self.reasoning_path_prompt = ''  # 推理路径prompt

    '''
        这个函数是整个推理过程的**“战略准备室”或“作战指挥中心”** 🎯。
        在AI开始任何真正的“思考”之前，这个函数负责收集所有必要的情报，并将它们组装成结构清晰、内容丰富的“作战简报”（即提示词 Prompts），
        然后分发给大语言模型（LLM）。它为整个迭代推理过程奠定了基础。
    '''

    def initialize_prompt(self):
        '''
        可以把 initialize_prompt 函数看作是推理任务的**“总装备师”**。它负责在战斗开始前，为AI士兵（LLM）配发所有必需的装备和信息：
            一把精确的地图（格式化的表格）。
            一个明确的任务（格式化的问题）。
            一个建议的登陆点（start_cells）。
            一份登陆点的详细环境报告（connect_graph_prompt）。
            一套行动指南和纪律手册（system_instruction 和 cot_think）。
        当这个函数执行完毕，系统就万事俱备，可以正式启动 iterative_reasoning 的核心循环了。
        '''

        '''
            self.graph_retriever.initialize_subgraph(...): 这是整个函数的第一炮，也是最关键的一步。
            它调用了 GraphRetriever 模块（系统的“眼睛”和“耳朵”），并下达指令：“根据用户的提问 (query)，
            到表格里去找出最相关的初始信息”。
            这个调用会触发我们之前分析过的复杂检索流程，结合AI智能选择和传统关键词搜索两种方法，找出最关键的几个“种子”单元格。
            返回值: 它带回了四份核心情报：
            cell_id_content_topk: 一个字典，包含了最佳单元格的内容，并按来源（AI选择/检索器选择）分类。
            cell_tuple_topk: 内容同上，但单元格格式为更易读的元组，如 (行, 列, '内容')。
            conn_id_cell_dict: 一个辅助字典，包含了与“种子”单元格相连的邻居信息。
            self.conn_graph_result: 一份至关重要的文本摘要，用自然语言描述了这些“种子”单元格以及它们的邻居。
            这是所谓的“连接子图”，它能帮助LLM理解表格的局部结构和关系。这份情报被直接存入 self，供后续使用。
        '''
        # cell_id_content_topk, cell_tuple_topk, conn_id_cell_dict, self.conn_graph_result = \
        #     self.graph_retriever.initialize_subgraph(query=self.query)

        cell_id_content_topk, cell_tuple_topk, \
        conn_id_cell_dict, self.conn_graph_result, \
        semantic_connect_id_cell_dict, self.semantic_connect_graph_result = \
            self.graph_retriever.initialize_subgraph(query=self.query)

        # cell_id_content_topk, cell_tuple_topk, \
        # structure_connect_id_cell_dict, self.structure_connect_graph_result, \
        # semantic_connect_id_cell_dict, self.semantic_connect_graph_result = \
        #     self.graph_retriever.initialize_subgraph(query=self.query)

        '''
            这个代码块的任务很简单：整理和合并上一步搜集到的情报。
            它将不同来源（LLM_select 和 retriever_select）的结果合并到两个统一的列表中：
            all_start_cells: 所有“种子”单元格的内容列表。
            all_start_tuples: 所有“种子”单元格的元组列表。
            这样做使得后续构建提示词时，调用信息更方便。
        '''
        LLM_select_cells = list(cell_id_content_topk['LLM_select'].values())
        retriever_select_cells = list(cell_id_content_topk['retriever_select'].values())
        all_start_cells = LLM_select_cells + retriever_select_cells
        all_start_tuples = cell_tuple_topk['LLM_select'] + cell_tuple_topk['retriever_select']

        '''
        这是函数的核心部分，它像一个秘书一样，使用预先定义好的模板（PROMPT_TEMPLATE），将搜集到的情报填入其中，生成一份份清晰的指令。
        self.start_cells: 它拿来一个模板，比如 "根据问题，最相关的初始单元格是: {start_cells}"，
        然后用 all_start_tuples 列表替换掉 {start_cells} 占位符。最终生成一句清晰的话，告诉LLM应该从哪里开始它的分析。
        self.connect_graph_prompt: 同理，它使用另一个模板，比如 "以下是这些单元格的关联关系描述: {sub_graph}"，
        然后把之前获取的 self.conn_graph_result 文本（连接子图）填进去。这为LLM提供了至关重要的上下文，让它明白这些单元格不是孤立的。

        这两部分被合并成一个 search_content 变量，并打印到控制台。这是一个调试步骤，让开发者可以清楚地看到第一步喂给模型的信息是什么样的。
        '''
        self.start_cells = PROMPT_TEMPLATE[self.dataset]['start_cells'].replace('{start_cells}', ','.join(
            ['{}'.format(i) for i in all_start_tuples]))

        self.connect_graph_prompt = PROMPT_TEMPLATE[self.dataset]['connect_graph'].replace('{sub_graph}',self.conn_graph_result)

        search_content = self.start_cells + '\n\n' + self.connect_graph_prompt
        print('###' * 20)
        print('检索到的单元格及其连通图', search_content)
        print('###' * 20)
        '''
        self.cot_think: 加载一个用于“思维链”（Chain-of-Thought）的提示词模板。这个模板会引导LLM进行一步一步的、有逻辑的思考。
        self.system_instruction: 加载系统级的指令，为AI设定一个整体的角色和必须遵守的规则（例如，“你是一个专业的表格数据分析师…”）。
        self.prompt: 加载整个迭代推理任务的主提示词，并将用户真正的问题 query 填入其中。
        '''
        self.cot_think = PROMPT_TEMPLATE[self.dataset]['cot_think']

        self.system_instruction = PROMPT_TEMPLATE[self.dataset]['system_instruction']

        self.prompt = PROMPT_TEMPLATE[self.dataset]['iterative_reasoning'].replace('{question}', self.query)

        '''
        table2markdown(...): 为了让LLM能更好地理解整个表格，这里将原始的表格数据转换成对AI非常友好的Markdown格式。
        然后，代码为这个Markdown表格添加了清晰的标题 (**Table:**)，并附上表格的说明（caption）。
        同时，也为用户的问题添加了 (**Question:**) 标题。
        最终，self.markdown_table 变量保存了这份格式精美、随时可用的“全局地图”。
        '''
        markdown_table = table2markdown(self.graph_retriever.dealed_rows)
        # markdown_table = table2Tuple(graph_retriever.dealed_rows)
        if self.table_caption:
            self.table_caption = 'Table Caption: {}\n'.format(self.table_caption)

        self.query = '**Question:** {}'.format(self.query)
        markdown_table = "**Table:**\n{}".format(markdown_table)
        self.markdown_table = self.table_caption + markdown_table
        '''
            self.retrieved_cell_id: 存储所有已发现单元格的ID列表。这用于后续避免重复探索同一个地方。
            self.retrieved_cell: 存储所有已发现单元格的内容列表。
            self.hit_cell_neighbors_history_dict: 初始化一个“历史记录”字典，用于缓存已经探索过的单元格的邻居信息。
            这是一个性能优化，避免重复劳动。这里，它被预先填入了第一个“种子”单元格的邻居信息。
        '''
        self.retrieved_cell_id = list(cell_id_content_topk['LLM_select'].keys()) + list(
            cell_id_content_topk['retriever_select'].keys())
        self.retrieved_cell = copy.deepcopy(all_start_cells)
        self.hit_cell_neighbors_history_dict = OrderedDict()
        self.hit_cell_neighbors_history_dict[self.retrieved_cell[0]] = conn_id_cell_dict

    # def LLM_generate(self, prompt, system_instruction=self.system_instruction, isrepeated=0.0, response_mime_type=None):
    #     if 'gemini' not in self.model.model_name:
    #         result = self.model.generate(prompt, system_instruction=self.system_instruction, isrepeated=isrepeated,
    #                                      response_mime_type=response_mime_type)
    #     else:
    #         result = self.model.generate('\n'.join(prompt), system_instruction=self.system_instruction,
    #                                      isrepeated=isrepeated,
    #                                      response_mime_type=response_mime_type)
    #     return result

    def LLM_generate(self, prompt, system_instruction, isrepeated=0.0, response_mime_type=None):
        if 'gemini' not in self.model.model_name:
            result = self.model.generate(prompt, system_instruction=system_instruction, isrepeated=isrepeated,
                                         response_mime_type=response_mime_type)
        else:
            result = self.model.generate('\n'.join(prompt), system_instruction=system_instruction,
                                         isrepeated=isrepeated,
                                         response_mime_type=response_mime_type)
        return result

    def check_repeated_think_action(self, current_action_list, explanation_list,
                                    repeated_action, is_last_action_repeated, Thinking_text, Action_text):
        action_list = []
        result_action_list = []
        # 转换格式存储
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
                        # repeated_action.append([step,temp_action_list[i],b_step])
                        repeated_action.append(
                            [self.step,
                             f"{current_action_list[i]['function_name']}{str(current_action_list[i]['parameters'])}",
                             b_step])
                    else:
                        is_last_action_repeated = True
        if is_last_action_repeated or len(current_action_list) == 0:
            if is_last_action_repeated:
                prompt = copy.deepcopy(self.user_input[:-2]) + [
                    PROMPT_TEMPLATE[self.dataset]['think_prompt'].replace('{step}', str(self.step))]

                Thinking_text = self.LLM_generate(prompt,system_instruction=self.system_instruction, isrepeated=0.7)

                # Thinking_text = Thinking['text']
                Action_prompt = PROMPT_TEMPLATE[self.dataset]['action_prompt'].replace('{step}', str(self.step))

                prompt = prompt[:-1] + ['\n' + Thinking_text.strip().strip('\n'), '\n' + Action_prompt]
            else:
                print(str(self.step) + str(current_action_list) + 'Action 为空')
                prompt = copy.deepcopy(self.user_input)

            Action_text = self.LLM_generate(prompt,system_instruction=self.system_instruction, isrepeated=0.7)

            # Action_text = Action['text']

            result_action_list, explanation_list = get_action_list(Action_text)
            is_last_action_repeated = False

            return result_action_list, explanation_list, repeated_action, is_last_action_repeated, Thinking_text, Action_text

        return result_action_list, explanation_list, repeated_action, is_last_action_repeated, Thinking_text, Action_text

    def Thought(self):
        '''
        我们来详细解析 Thought 这个函数。
        这个函数是AI在进行“思考”阶段的**“简报官”** 🧠。它的唯一目的就是收集所有相关的信息——
        包括最初的任务、全局的地图、过去采取的行动以及最近获得的情报——并将它们组装成一个单一、全面、上下文丰富的提示词（Prompt）。
        这份“简报”随后会被发送给大语言模型（LLM），以指导它进行下一步的推理。
        这是“思考-行动”（Think-Act）周期中的前半环。
        '''
        '''
        这行代码加载了一个简单的指令模板，这个模板的内容可能是类似于 "思考步骤 {step}: 
        基于以上信息，请概述你的推理思路和下一步的行动计划。"
        它将占位符 {step} 替换成当前的步骤编号（例如 1, 2, 3...）。
        这个小细节至关重要，因为它构建了对话的结构，并提醒模型这是一个持续的、迭代的过程。

        代码首先创建了一个名为 self.user_input 的列表，并填入在每一步都至关重要的基础信息：
        self.prompt: 主要的任务描述（例如，“你是一个用于表格推理的AI助手…”）。
        self.cot_think: 指示模型使用“思维链”（Chain-of-Thought）的指令，鼓励它进行一步一步的逻辑思考。
        self.markdown_table: 经过Markdown格式化的完整表格，方便模型阅读。
        self.query: 用户的原始问题。
        接下来，它添加了根据当前步骤而变化的信息：
        如果是第一步 (self.step == 1): 它会包含 self.start_cells（初始的“种子”单元格）
        和 self.connect_graph_prompt（描述这些种子单元格如何关联的文本）。这是最初的“情报报告”。
        如果是后续步骤 (第2步或之后): 它会包含 self.reasoning_path_prompt，这是一个到目前为止所有已执行动作的摘要。
        这扮演了智能体（Agent）的**“记忆”**，让它记得自己已经尝试过什么。
        '''
        Thinking_prompt = PROMPT_TEMPLATE[self.dataset]['think_prompt'].replace('{step}', str(self.step))
        self.user_input = [
            self.prompt,
            self.cot_think,
            self.markdown_table,
            '\n' + self.query + '\n',
            self.start_cells + '\n' if self.step == 1 else self.reasoning_path_prompt + '\n',
            self.connect_graph_prompt,
        ]
        '''
        这是至关重要的反馈循环机制。对于第一步之后的所有步骤，它都会把前一步的完整记录追加进去：
        模型上一步的思考过程。
        基于该思考所采取的行动。
        执行这些行动后得到的观察结果。
        这种结构清晰地向模型展示了其先前决策所带来的后果，使其能够从中学习并调整后续的策略。
        '''
        if self.step > 1:
            self.user_input += ['\n' + self.Intermediate_results[self.step - 1]['think'],
                                self.Intermediate_results[self.step - 1]['action'],
                                self.Intermediate_results[self.step - 1]['interaction_prompt']]
        self.user_input += ['\n' + Thinking_prompt]
        # self.user_input.append('\n'+Thinking_prompt)
        # iterative_process.append('\n'.join(self.user_input))

        if self.args.debug:
            print('Thought prompt：', '\n'.join(self.user_input))

        # dialogs = [{"role": "user", "content": '\n'.join(self.user_input)}]

        Thinking = self.LLM_generate(self.user_input,system_instruction=self.system_instruction)
        return Thinking

    def reflect_on_action(self, thinking_text, action_text):
        """
        🚀 Action Reflection Step.
        在执行动作前，呼叫 "Critical Thinker" Persona 来评审该动作。
        """
        try:
            system_instruction = PROMPT_TEMPLATE[self.dataset]['ACTION_REFLECTION_SYSTEM_INSTRUCTION']

            # 获取当前的推理路径作为历史
            reasoning_steps = '\n'.join(
                ['Step {}:'.format(i + 1) + str(self.reasoning_path[i]) for i in range(len(self.reasoning_path))])
            reasoning_path_prompt = PROMPT_TEMPLATE[self.dataset]['reasoning_path'].replace('{start_cells}',
                                                                                            self.start_cells) \
                .replace('{reasoning_steps}', reasoning_steps)

            prompt = PROMPT_TEMPLATE[self.dataset]['ACTION_REFLECTION_PROMPT'] \
                .replace('{thinking_text}', thinking_text) \
                .replace('{reasoning_path_prompt}', reasoning_path_prompt) \
                .replace('{action_text}', action_text)

            if self.args.debug:
                print('--- 🚀 [Action Reflection Step Started] 🚀 ---')
                print(prompt)

            # 呼叫 LLM 进行动作评审
            refined_action_text = self.LLM_generate(
                prompt,
                system_instruction=system_instruction,
                response_mime_type="application/json" if 'gemini' in self.model.model_name else {"type": "json_schema"}
            )

            print(f'--- [Action Reflection] 原始动作: {action_text} ---')
            print(f'--- [Action Reflection] 修正动作: {refined_action_text} ---')

            # 检查返回是否有效
            if refined_action_text and refined_action_text.strip().startswith('['):
                # 总是使用修正后的动作，即使它和原来的一样
                return refined_action_text, thinking_text
            else:
                print('⚠️ [Action Reflection Warning] ⚠️: Invalid JSON response, falling back to original action.')
                return action_text, thinking_text

        except Exception as e:
            print(f'⚠️ [Action Reflection Step Failed] ⚠️: {e.__str__()}')
            print('--- Fallback to original action ---')
            return action_text, thinking_text  # 失败时，回退到原始动作

    def Action(self, Thinking_text):
        '''
            Action 函数，这是“思考-行动-更新”循环中的第二步，也是将 LLM 的“想法”转化为具体“行动”的关键环节。
            函数解析: def Action(self, Thinking_text):
            这个函数的目标非常明确：根据上一步 LLM 生成的“思考”文本，构建一个新的提示（Prompt），
            并请求 LLM 从工具箱中选择一个具体的“行动”（Action）。

            可以把这个过程想象成一个指挥官和参谋的对话：
            思考（Thought）阶段：指挥官（代码）问参谋（LLM）：“根据当前战况，你觉得我们该怎么办？” 参谋给出一大段分析（Thinking_text）。
            行动（Action）阶段：指挥官听完分析后说：“很好，你的分析很有道理。现在，请从‘进攻’、‘防守’、‘侦察’这几个选项中，
            给出一个明确的指令！” Action 函数就是负责发出这第二段指令。
        '''
        Action_prompt = PROMPT_TEMPLATE[self.dataset]['action_prompt'].replace('{step}', str(self.step))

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

        print('---' * 30)
        if self.args.debug:
            print('\n'.join(self.user_input))
            print('---' * 30)

        Action = self.LLM_generate(self.user_input,system_instruction=self.system_instruction,
                                   response_mime_type="application/json" if 'gemini' in self.model.model_name else {
                                       "type": "json_schema"})
        # add reflection 结合历史记录、输入输出 ✅
        return Action

    def get_cell_id(self, argument):
        if argument in self.retrieved_cell:  # 如果该cell是已经检索过的单元格
            cell_index = self.retrieved_cell.index(argument)
            cell_id = self.retrieved_cell_id[cell_index]
        else:
            is_arg_in_search_his = False
            if len(self.search_cell_history_dict) > 0:  # 如果该cell是所有检索过的单元格中的某个别称
                for hit_cell_id, his in self.search_cell_history_dict.items():
                    if is_arg_in_search_his:
                        is_arg_in_search_his = False
                        break
                    for k, v in his.items():
                        if k == argument:
                            is_arg_in_search_his = True
                            cell_id = hit_cell_id
                            break
            if len(self.hit_cell_neighbors_history_dict) > 0 and not is_arg_in_search_his:  # 如果该cell是所有检索过的单元格中的邻居单元格
                is_hit = False
                for _, neighbors in self.hit_cell_neighbors_history_dict.items():
                    if is_hit:
                        is_hit = False
                        break
                    for k, v in neighbors.items():
                        if v == argument:
                            cell_id = k
                            is_hit = True
                            break
        try:
            cell_id
        except NameError:
            cell_id_exist = False
            cell_id = None
        else:
            cell_id_exist = True
        return cell_id_exist, cell_id

    #
    # 修改 Answer 方法，包含 "答案反思"
    #
    def reflect_on_answer(self, thinking_text, draft_answer_json):
        """
        🚀 Answer Reflection Step (Self-Correction).
        在返回最终答案前，呼叫 "Judger" Persona 来评审草稿。
        """
        try:
            draft_answer_json_str = json.dumps(draft_answer_json, indent=2)

            # 收集所有历史记录
            history = []
            if self.step > 1:
                history.append('\n' + self.Intermediate_results[self.step - 1]['think'])
                history.append(self.Intermediate_results[self.step - 1]['action'])
                history.append(self.Intermediate_results[self.step - 1]['interaction_prompt'])
            history.append('\n' + thinking_text.strip().strip('\n'))

            reasoning_trace_and_history = f"""
    **Current Subgraph:**
    {self.connect_graph_prompt}

    **Interaction History:**
    {''.join(history)}
    """
            system_instruction = PROMPT_TEMPLATE[self.dataset]['ANSWER_JUDGER_SYSTEM_INSTRUCTION']
            prompt = PROMPT_TEMPLATE[self.dataset]['ANSWER_JUDGER_REFLECTION_PROMPT'] \
                .replace('{question}', self.query) \
                .replace('{reasoning_trace_and_history}', reasoning_trace_and_history) \
                .replace('{draft_answer_json_str}', draft_answer_json_str)

            if self.args.debug:
                print('--- 🚀 [Final Answer Judgement Step Started] 🚀 ---')
                print(prompt)

            # 呼叫 LLM 评审答案
            refined_answer_output = self.LLM_generate(
                prompt,
                system_instruction=system_instruction,
            )

            print(f'--- [Answer Judgement] 答案草稿: {draft_answer_json_str} ---')
            print(f'--- [Answer Judgement] 最终答案: {refined_answer_output} ---')

            # 解析修正后的答案
            final_answer_json = LLM_json_output_parse(refined_answer_output)
            return final_answer_json

        except Exception as e:
            print(f'⚠️ [Answer Judgement Step Failed] ⚠️: {e.__str__()}')
            print('--- Fallback to draft answer ---')
            return draft_answer_json  # 失败时，回退到原始草稿

    def Answer(self, Thinking_text, answer_explan='', last_interact_step='', enable_answer_reflection=True):
        """
        Answer 方法，增加了 enable_answer_reflection 参数控制
        """
        final_answer_prompt = PROMPT_TEMPLATE[self.dataset]['LLM_final_answer']
        cot_answer = PROMPT_TEMPLATE[self.dataset]['cot_answer']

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
                             PROMPT_TEMPLATE[self.dataset]['LLM_final_answer_format']]

        if self.args.debug:
            print('--- [Generating Draft Answer] ---')

        # 2. 生成 "草稿答案"
        draft_output_str = self.LLM_generate(user_input_draft,
                                             system_instruction=self.system_instruction)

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

        answer = final_answer_json['answer']
        return answer


    def filter_actions(self, current_action_list, explanation_list):

        if len(current_action_list) > 1:
            temp = []
            temp_ = []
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

    def iterative_reasoning(self, enable_action_reflection=True):

        self.initialize_prompt()

        repeated_action = []
        is_last_action_repeated = False
        while True:

            Thinking_text = self.Thought()

            # Thinking_text = Thinking['text']

            print('模型思考步骤为 {}'.format(Thinking_text))

            Action_text = self.Action(Thinking_text)
            # Action_text = Action['text'].replace(f'Action Step {self.step}:', '').replace(f'Action step {self.step}:', '')

            print('模型行动步骤为 {}'.format(Action_text))

            if enable_action_reflection:
                Action_text, Thinking_text = self.reflect_on_action(Thinking_text, Action_text)
                print('模型行动步骤为 (Refined) {}'.format(Action_text))
            else:
                # 为调试添加一个打印（假设有 self.args.debug）
                if hasattr(self, 'args') and self.args.debug:
                    print("🚫 [Action Reflection Disabled] Using original action.")
                pass

            self.reasoning_path_dict[self.step] = []
            interaction_result = []

            # get action
            current_action_list, explanation_list = get_action_list(Action_text)
            #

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
                        print(f'There is something wrong with the generated target actions {tmp_action}.')
                        raise Exception(f"Action解析错误 {e.__str__()}")
                    if action_type == 'Answer' or 'Answer' in action_type:
                        answer_explan_pattern = r'Explanation:(.*)'
                        match = re.search(answer_explan_pattern, explanation_list[t_action])
                        answer_explan = match.group(1).strip('\n') if match else explanation_list[t_action].strip('\n')
                        answer = self.Answer(
                            Thinking_text=Thinking_text, answer_explan=answer_explan)
                        # return answer, step, prompt_length, iterative_process
                        # ✅ add ref反思。action list、table、question ，继续反思一下现在的answer对不对。
                        # ✅ reflection 两个table是分开并行做的。 两个table都做一样的操作。对前面通过结构和语义构图获得的初始图分别平行展开做，两个选一个最好的。
                        # 具体来说：我们有两个 table ，我们两个 table 其实都这样去改，改完之后会得到两个 answer。我们让 LLM 选最好的就行了。

                        answer = ', '.join([str(i) for i in answer])
                        return answer

                    elif action_type == 'SearchNode':
                        # one_step_path.append(argument)
                        argument = str(argument[0])
                        search_cell, search_cell_id, search_cell_tuple = self.graph_retriever.search_cell(
                            query=argument,
                            topk=1)
                        if len(search_cell_id) > 0:
                            self.search_cell_history_dict[search_cell_id[0]] = {argument: search_cell[0]}

                        # interaction_result.append([tmp_action, search_cell])
                        interaction_result.append([tmp_action, search_cell_tuple])
                        self.reasoning_path_dict[self.step].append(
                            [action_type, '|'.join([str(i) for i in [argument]])])

                        one_step_path.append(tmp_action)
                        current_explanation_list.append(explanation_list[t_action])

                        if len(search_cell) > 0 and search_cell[0] not in self.retrieved_cell:
                            self.retrieved_cell.append(search_cell[0])
                            self.retrieved_cell_id.append(search_cell_id[0])
                            hit_cell_same_row_col = self.graph_retriever.getSameRow_ColCells(
                                match_cell_id=self.retrieved_cell_id)
                            _, _, self.conn_graph_result = self.graph_retriever.hit_cell_connect_graph(
                                hit_cell_same_row_col)

                    elif action_type == 'GetAllNeighbours':
                        argument = argument[0]

                        nei_cell_id_exist, nei_cell_id = self.tuple2cell(argument)

                        if not nei_cell_id_exist:
                            nei_cell_id, nei_cell_id_exist = self.graph_retriever.check_arg_exists(argument)
                        if not nei_cell_id_exist:
                            print('GetAllNeighbours 没找到cell', argument)
                            raise Exception(f'GetAllNeighbours 没找到cell {argument}')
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
                            print('GetSharedNeighbours 解析报错', argument)
                            raise Exception(f'GetSharedNeighbours 解析报错 {argument}')
                        else:
                            cell1_exists, cell1_id = self.tuple2cell(cell1)
                            cell2_exists, cell2_id = self.tuple2cell(cell2)

                            if not cell1_exists:
                                cell1_id, cell1_exists = self.graph_retriever.check_arg_exists(cell1)
                            if not cell2_exists:
                                cell2_id, cell2_exists = self.graph_retriever.check_arg_exists(cell2)
                            if not cell1_exists or not cell2_exists:

                                print('GetSharedNeighbours 没找到cell', argument)
                                raise Exception(f'GetSharedNeighbours 没找到cell {argument}')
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
            print('查询结果为：', interaction_result)
            print('****' * 20)

            if len(repeated_action) > 0 and not is_last_action_repeated:
                repeated_action_prompt = PROMPT_TEMPLATE[self.dataset]['repeated_action_attention'].replace('{step}',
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
            self.reasoning_path_prompt = PROMPT_TEMPLATE[self.dataset]['reasoning_path'].replace('{start_cells}',
                                                                                                 self.start_cells) \
                .replace('{reasoning_steps}', reasoning_steps)

            self.connect_graph_prompt = PROMPT_TEMPLATE[self.dataset]['connect_graph'].replace('{sub_graph}',self.conn_graph_result)

            if self.step > self.max_iteration_depth:
                print("迭代次数超过{}次，该次推理必须回答".format(self.max_iteration_depth))

                answer = self.Answer(Thinking_text=Thinking_text,
                                     last_interact_step=f"{self.Intermediate_results[self.step]['action']}\n{self.Intermediate_results[self.step]['interaction_prompt']}\n")
                answer = ', '.join([str(i) for i in answer])

                return answer
            self.step += 1

