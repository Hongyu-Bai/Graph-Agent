from GraphRetriever.table_reader import hitab_table_converter, ait_qa_converter
from collections import OrderedDict

from GraphRetriever.BM25_Retriever import EM_retriever
from configs_v1 import PROMPT_TEMPLATE, GEMINI_KEYS, hyperparameter
import ast
import copy

import os
from Generator.parse_output import remove_quotes
import time
import re
import random
from tools import table2Tuple
import torch
import json


table_loader_dict = {
    'hitab': hitab_table_converter,
    'ait-qa': ait_qa_converter,
}

class GraphRetriever:
    def __init__(self, table_path, model, dense_retriever, dataset, table_cation=''):

        self.dealed_rows, self.dealed_cols, \
        self.rows, self.cols, self.merged_cells = table_loader_dict[dataset](table_path)
        self.table_cation = table_cation
        self.cells = [str(c) for r in self.rows
                      for c in r]
        self.dealed_cells = [str(c) for r in self.dealed_rows for c in r]
        self.cell_ids = [i for i in range(len(self.rows) * len(self.rows[0]))]

        self.LLM_model = model

        self.dataset = dataset
        self.dense_retriever = dense_retriever
        if dataset in ('ait-qa'):
            file_name = table_path['table_id']
        else:
            file_name = os.path.split(os.path.splitext(table_path)[0])[1]
        self.dense_retriever.load_graph(self.cells, dataset, file_name)

    def get_neighbors(self, add_id_list, get_same_row, get_all_nei=False):
        match_id_list = add_id_list
        cell_topk, _ = self.tableId2Content(add_id_list, self.dealed_rows)

        # 获取命中单元格同行/列单元格
        hit_cell_same_row_col = self.getSameRow_ColCells(match_id_list)
        same_col_cells_id = hit_cell_same_row_col[add_id_list[0]]['same_col_cells_id']
        same_row_cells_id = hit_cell_same_row_col[add_id_list[0]]['same_row_cells_id']
        hit_cell_neighbors = {
            '同行': [],
            '同列': []
        }
        hit_cell_neighbors_content_id = OrderedDict()

        if get_same_row or get_all_nei:
            for row in same_row_cells_id:
                same_row_cells, same_row_cell_ids = self.tableId2Content(row, self.dealed_rows)
                same_row_cells_tuple = self.cell2Tuple(same_row_cell_ids)
                hit_cell_neighbors['同行'] += same_row_cells_tuple
                for k in range(len(same_row_cells)):
                    hit_cell_neighbors_content_id[same_row_cell_ids[k]] = same_row_cells[k]
        if get_all_nei or not get_same_row:
            for col in same_col_cells_id:
                same_col_cells, same_col_cell_ids = self.tableId2Content(col, self.dealed_cols)
                same_col_cells_tuple = self.cell2Tuple(same_col_cell_ids)
                hit_cell_neighbors['同列'] += same_col_cells_tuple
                for k in range(len(same_col_cells)):
                    hit_cell_neighbors_content_id[same_col_cell_ids[k]] = same_col_cells[k]
        result = []
        cell_topk_tuple = self.cell2Tuple(match_id_list)
        if get_same_row or get_all_nei:
            result.append(
                'The row containing "{}" includes the following nodes: {}.'.format(
                    cell_topk_tuple[0] if len(cell_topk_tuple) == 1 else cell_topk_tuple,
                    str(hit_cell_neighbors['同行'])))
        if get_all_nei or not get_same_row:
            result.append(
                'The column containing "{}" includes the following nodes: {}.'.format(
                    cell_topk_tuple[0] if len(cell_topk_tuple) == 1 else cell_topk_tuple,
                    str(hit_cell_neighbors['同列'])))
        result = '\n'.join(result)
        return cell_topk, result, hit_cell_neighbors_content_id

    '''
        深入解析 search_cell 这个函数。这个函数是整个系统中的“首席情报官”。
        它的核心任务是在海量的表格单元格中，通过多种先进的搜索技术，高效地找出与用户问题 (query) 最相关的一批单元格。
        它不像之前 LLM_select_cells_from_table 那样完全依赖大模型的“智慧”，
        而是结合了传统搜索算法的速度和现代AI模型的精度，是一个非常强大的混合检索系统 🦾。
        这个函数的设计非常精巧，它主要通过一个布尔值参数 select_cell 来控制两种截然不同的工作模式。
        -两种核心工作模式
        select_cell 这个参数就像一个开关，决定了函数的目标：
            select_cell=False (用于生成最终答案): 在这个模式下，函数的目标是尽可能精确地找到包含答案的单元格。
            它会优先使用一种叫做“稀疏检索”的精确匹配方法。
            select_cell=True (用于初始选择单元格): 这是函数的主要工作模式。
            它的目标是尽可能广泛地召回所有可能相关的单元格，为后续的大模型提供充足的上下文。
            在这个模式下，它会同时使用“稀疏检索”和“密集检索”，并将结果合并、去重，实现优势互补。
        接下来我们详细拆解这两种模式。
    '''

    def search_cell_explain(self, query, topk=3, LLM_match_id_list=[], select_cell=False):
        # 准备一份由LLM初选出的单元格内容列表，用于后续去重
        LLM_match_topk = [self.dealed_cells[i] for i in LLM_match_id_list]
        '''
        query: 用户的查询语句。
        topk = 3: 需要返回多少个最相关的单元格，默认为3个。
        LLM_match_id_list = []: 一个列表，包含了之前由大语言模型（LLM）初步挑选出的单元格ID。这个参数非常重要，用于后续的去重。
        select_cell = False: 一个布尔开关，它控制着函数的两种核心工作模式，我们稍后会详细讲解。
        LLM_match_topk = [...]: 这行代码的作用是，根据传入的 LLM_match_id_list（ID列表），从总的单元格列表
        self.dealed_cells中查出这些ID对应的具体内容。这份内容列表LLM_match_topk
        会像一份“黑名单”一样，在后续步骤中确保搜索结果不会与LLM已经选过的结果重复。
        '''
        # 捷径：精确匹配的快速通道
        if query in self.cells:
            cell_topk, match_id_list, sparse_scores = EM_retriever(self.dealed_cells, query, isEM=True)
            cell_topk, match_id_list, cell_topk_tuple = self.cell2Tuple(match_id_list, add_merged_cells=True)
            return cell_topk, match_id_list, cell_topk_tuple
        '''
        这是一个效率优化。在执行复杂的搜索之前，它先做一个最简单的检查：用户的查询 query 是否能和某个单元格的内容完全一样？
        if query in self.cells:: 如果能找到一个单元格的内容和查询一字不差，程序就认为找到了最完美的结果。
        EM_retriever(..., isEM=True): 立即调用 EM_retriever（Exact Match Retriever，精确匹配检索器）来获取这个单元格的信息。
        return ...: 格式化后直接返回结果，不再执行后续更复杂的搜索流程。这大大提升了处理简单、直接查询时的响应速度。
        '''
        '''
        主流程：混合检索的开始
        如果查询无法被精确匹配，程序就会进入更复杂的混合检索流程。
        '''
        # else:
        '''
        ... 复杂逻辑开始 ...
        这里的核心是 select_cell 开关，它决定了情报官的“任务目标”。
        模式一: select_cell=False (精确查找模式)
        任务目标： 像狙击手一样，精准地找到最可能包含答案的少数几个单元格。
        sparse_cell_topk, ... = EM_retriever(...): 首先派出“稀疏检索”这个侦察兵。
        它会基于关键词进行严格匹配，找出文本上最相似的结果。
        '''
        if not select_cell:  # 当 select_cell 为 False 时执行
            # 1. 首先，执行稀疏检索，进行关键词匹配
            sparse_cell_topk, sparse_match_id_list, sparse_scores = \
                EM_retriever(self.dealed_cells, query, isEM=True)
        else:
            '''
            # ... (模式二的逻辑)

            '''
        # 同时，派出“密集检索”侦察兵
        dense_cell_topk, dense_match_id_list, dense_scores = self.dense_retriever.search_single(query, topk=20)

        if not select_cell:
            # 以稀疏检索的结果为基准
            cell_topk = sparse_cell_topk
            match_id_list = sparse_match_id_list
            # 2. 检查稀疏检索的结果是否足够
            if len(cell_topk) < topk:
                # 3. 如果不够，就从密集检索的结果里挑选高质量的作为补充
                for j in range(len(dense_cell_topk[:(topk - len(cell_topk))])):
                    # 只有当密集检索结果的“置信度得分”高于预设门槛时，才采纳
                    if dense_scores[:(topk - len(cell_topk))][j] > hyperparameter[self.dataset]['dense_score']:
                        dense_cell = dense_cell_topk[:(topk - len(cell_topk))][j]
                        # 这是一个有趣的步骤：用密集检索找到的内容，再反过来做一次稀疏检索
                        # 可能是为了找到与这个语义相关内容完全匹配的其他单元格，起到扩展召回的作用
                        temp_cell_topk, temp_match_id, _ = EM_retriever(self.dealed_cells, dense_cell, isEM=True)
                        cell_topk += temp_cell_topk
                        match_id_list += temp_match_id
            # 4. 格式化最终结果并返回
            cell_topk, match_id_list, cell_topk_tuple = self.cell2Tuple(match_id_list, add_merged_cells=True)


    def search_cell(self, query, topk=3, LLM_match_id_list=[], select_cell=False):
        LLM_match_topk = [self.dealed_cells[i] for i in LLM_match_id_list]
        if query in self.cells:
            cell_topk, match_id_list, sparse_scores = EM_retriever(self.dealed_cells, query, isEM=True)
            cell_topk, match_id_list, cell_topk_tuple = self.cell2Tuple(match_id_list, add_merged_cells=True)
            return cell_topk, match_id_list, cell_topk_tuple
        else:
            if not select_cell:
                sparse_cell_topk, sparse_match_id_list, sparse_scores = EM_retriever(self.dealed_cells, query, isEM=True)
            else:
                # sparse_cell_topk, sparse_match_id_list, sparse_scores = EM_retriever(self.dealed_cells, query)
                sparse_cell_topk, sparse_match_id_list, sparse_scores = [], [], None

            dense_cell_topk, dense_match_id_list, dense_scores = self.dense_retriever.search_single(query, topk=20)

            if not select_cell:
                cell_topk = sparse_cell_topk
                match_id_list = sparse_match_id_list
                if len(cell_topk) < topk:
                    for j in range(len(dense_cell_topk[:(topk - len(cell_topk))])):
                        if dense_scores[:(topk - len(cell_topk))][j] > hyperparameter[self.dataset]['dense_score']:
                            dense_cell = dense_cell_topk[:(topk - len(cell_topk))][j]
                            temp_cell_topk, temp_match_id, _ = EM_retriever(self.dealed_cells, dense_cell, isEM=True)
                            cell_topk += temp_cell_topk
                            match_id_list += temp_match_id
                cell_topk, match_id_list, cell_topk_tuple = self.cell2Tuple(match_id_list, add_merged_cells=True)
            else:
                dense_topk = topk
                temp_dense_topk, temp_dense_id_list = [], []
                for i in range(len(dense_match_id_list)):
                    if dense_topk <= 0:
                        break
                    dense_id = dense_match_id_list[i]
                    if dense_id in sparse_match_id_list or dense_id in LLM_match_id_list or dense_cell_topk[
                        i] in LLM_match_topk:
                        dense_topk -= 1
                    else:
                        temp_dense_topk.append(dense_cell_topk[i])
                        temp_dense_id_list.append(dense_match_id_list[i])
                        dense_topk -= 1

                temp, temp_ = [], []
                for i in range(len(sparse_match_id_list)):
                    if sparse_match_id_list[i] not in LLM_match_id_list:
                        temp.append(sparse_match_id_list[i])
                        temp_.append(sparse_cell_topk[i])
                sparse_match_id_list, sparse_cell_topk = temp, temp_

                temp = sparse_match_id_list + temp_dense_id_list
                hybird_cell_id = OrderedDict()
                hybird_cell = sparse_cell_topk + temp_dense_topk
                for i in range(len(temp)):
                    # if hybird_cell[i]:
                    hybird_cell_id[temp[i]] = hybird_cell[i]
                # cell_topk,match_id_list = self.LLM_reranker(query,hybird_cell_id ,topk)
                cell_topk, match_id_list = list(hybird_cell_id.values()), list(hybird_cell_id.keys())
                cell_topk_tuple = self.cell2Tuple(match_id_list)
            return cell_topk, match_id_list, cell_topk_tuple


    """
        详细解析 LLM_generate 这个函数。
        这个函数可以被理解为一个健壮、可靠的大语言模型（LLM）信使。
        它的核心工作不仅仅是向大模型发送一个请求（Prompt），
        更重要的是，它要确保自己能从模型那里拿回一个干净、可用的列表（JSON格式），即便模型第一次的返回结果可能很杂乱或不完美。
        它的设计充满了“韧性”，会智能地处理模型的输出。
    
        你可以把它想象成一个不达目的不罢休的“智能助理”。
        你让助理去要一份清单，他不会把对方随手写的、潦草的纸条直接拿回来，而是会想办法整理干净，
        如果实在不行，他会换个方式再问一次，直到拿到你需要的、格式正确的清单为止。
    """


    def LLM_generate(self, prompt, system_instruction, response_mime_type, isrepeated=0.0):
        '''
            核心功能与代码逻辑详解
            1. 核心机制：重试循环 ("不成功，则成仁"的执着)
            整个函数最外层被一个 while error > 0: 循环包裹着。
            这意味着，在彻底放弃之前，函数会最多尝试3次来从大模型那里获取一个有效的回复。
            这一点至关重要，因为大模型的输出有时会带有随机性，格式不一定100%完美。

            2. 调用大模型：发出请求
        '''

        def _sanitize_qwen_for_literal_eval(s: str) -> str:
            """
            把 Qwen3 这种输出里会导致 literal_eval 崩的地方做一下修正：
            - 去掉外面包裹的 ``` / ' / "
            - 把 ("XXX") 这种内层双引号改成 ('XXX')
            """
            s = s.strip().strip('`').strip('"').strip("'").strip()
            # 处理 ("RPMs")、("ASMs")、("CASM") 这种模式
            s = re.sub(r'\("([^"]+)"\)', r"(\'\1\')", s)
            return s

        isrepeated_, error = copy.deepcopy(isrepeated), 5
        if 'gemini' not in self.LLM_model.model_name:
            prompt = [prompt]
        while error > 0:
            select_id_text = self.LLM_model.generate(prompt, system_instruction=system_instruction,
                                                     response_mime_type=response_mime_type, isrepeated=isrepeated_)
            # print("self.LLM_model:",self.LLM_model)
            # print("select_id_text:",select_id_text)
            # exit(0)
            '''
                这行代码是实际向语言模型发送指令的地方。其中 isrepeated_ 这个参数很有趣，
                它很可能与模型的“温度”（temperature）或随机性有关。初始调用时，它的值很低，保证结果的稳定性；
                一旦出错，它会被设置为 0.7。这就像在告诉助理：“刚才那样问不行，换个更有创意的方式再问一遍。”
            '''

            '''
            3. 智能解析：在杂乱的回复中寻找“宝藏”（JSON）
            拿到模型的原始文本回复 select_id_text 后，函数就变成了一名“侦探”，用多种方法从中提取出它真正想要的JSON列表。
            因为大模型有时会用额外的文字或Markdown语法把答案包起来。
                re.search(r'```json(.*?)```', ...): 首先，它会尝试寻找被 ```json ... ``` 
                这种Markdown代码块包裹起来的JSON。这是模型格式化代码时最常见的做法。
                elif select_id_text.strip(...).startswith('[') ...: 如果第一种方法失败，
                它会尝试去掉文本两边的引号、反引号等符号，然后检查文本是不是直接以 [ 开头，并以 ] 结尾。
                elif re.search(r'\[.*\]', ...): 作为最后的手段，它会用一个更通用的正则表达式，
                寻找任何看起来像列表 [...] 的字符串。
            4. 安全转换：从文本到真正的Python对象
                一旦找到了疑似JSON的字符串，函数会使用 ast.literal_eval()。
                这是一个非常安全的方法，可以将一个看起来像Python列表的字符串（例如 '[(0, 1, "Apple")]'）
                转换成一个货真价实的Python列表对象 [(0, 1, "Apple")]。它比常规的 eval() 安全得多，
                因为它只会处理基础数据结构，能有效防止执行恶意代码。
            '''
            # select_id_text = select_id['text'].strip().strip('\n').strip()
            # ===========================origin=========================
            # json_match = re.search(r'```json(.*?)```', select_id_text, re.DOTALL)
            # json_match3 = re.search(r'\[.*\]', select_id_text)
            # if json_match:
            #     json_string = json_match.group(1)
            #     try:
            #         select_id = ast.literal_eval(json_string.strip().strip('\n'))
            #     except Exception as e:
            #         print('LLM输出解析报错', select_id, e.__str__())
            #         raise Exception('LLM输出解析报错 ' + select_id, e.__str__())
            # elif select_id_text.strip('```').strip('"').strip("'").strip().startswith('[') \
            #         and select_id_text.strip('```').strip('"').strip("'").strip().endswith(']'):
            #     try:
            #         select_id = ast.literal_eval(select_id_text.strip('```').strip('"').strip("'").strip())
            #     except Exception as e:
            #         print('LLM输出解析报错', select_id, e.__str__())
            #         raise Exception('LLM输出解析报错 ' + select_id, e.__str__())
            # elif json_match3:
            #     try:
            #         json_str = json_match3.group()
            #         # 将JSON字符串转换为字典
            #         select_id = ast.literal_eval(json_str)
            #     except Exception as e:
            #         print('LLM输出解析报错', select_id, e.__str__())
            #         raise Exception('LLM输出解析报错 ' + select_id, e.__str__())
            # else:
            #     isrepeated_ = 0.7
            #     error -= 1
            #     continue
            # # if type(select_id) == list and len(select_id) >= 0:
            # #     break
            # if type(select_id) == list and len(select_id) >= 0:
            #     break
            # else:
            #     isrepeated_ = 0.7
            #     error -= 1
            #     continue

            # # ================== 新的强健解析逻辑（替换原解析部分） ==================
            # # 1. 先从 ```json ... ``` 里找
            # json_match = re.search(r'```json(.*?)```', select_id_text, re.DOTALL)
            # # 2. 再从全文中找第一个看起来像列表的东西
            # json_match3 = re.search(r'\[[\s\S]*\]', select_id_text)
            #
            # if json_match:
            #     raw = json_match.group(1).strip()
            # elif json_match3:
            #     raw = json_match3.group(0).strip()
            # elif select_id_text.strip().startswith('[') and select_id_text.strip().endswith(']'):
            #     raw = select_id_text.strip()
            # else:
            #     # 连一个 [ ... ] 都找不到，说明这次 LLM 回复基本废了，重试
            #     isrepeated_ = 0.7
            #     error -= 1
            #     continue
            #
            # # ---------- 第一步修复：把 (r, c, "xxx") 变成 [r, c, "xxx"] ----------
            # raw = re.sub(
            #     r'\(\s*(\d+)\s*,\s*(\d+)\s*,\s*"(.*?)"\s*\)',
            #     r'[ \1, \2, "\3" ]',
            #     raw,
            #     flags=re.DOTALL
            # )
            #
            # # ---------- 第二步修复：Python 风格 key → JSON 风格 key ----------
            # raw = re.sub(r'(\w+)\s*:', r'"\1":', raw)
            #
            # # 这里只做有限的引号修复，避免越修越坏，后面再用 fallback 补救
            # raw_json = raw.replace("'", '"')
            #
            # # ---------- 尝试 JSON 解析 ----------
            # select_id = None
            # try:
            #     select_id = json.loads(raw_json)
            # except Exception as e:
            #     print("❌ JSON解析失败，尝试使用 fallback 解析三元组。")
            #     print("原始内容片段:\n", raw_json[:400], "...\n错误:", e)
            #
            #     # ============ Fallback：只抽取 (row, col, "value") ============
            #     triple_pattern = r'\(\s*(\d+)\s*,\s*(\d+)\s*,\s*"(.*?)"\s*\)'
            #     triples = re.findall(triple_pattern, select_id_text, flags=re.DOTALL)
            #
            #     if triples:
            #         print("✅启用三元组解析")
            #         select_id = []
            #         for r, c, v in triples:
            #             select_id.append({
            #                 "tuple": [int(r), int(c), v],
            #                 "explanation": ""  # explanation 放空，至少不影响后续逻辑
            #             })
            #     else:
            #         print("❌本次解析失败 continue")
            #         # 连三元组都抽不到，就认定这次回答是废的，重试
            #         isrepeated_ = 0.7
            #         error -= 1
            #         continue
            #
            #     print("✅解析的内容片段:\n", triples, "...\n")
            #
            # # ---------- 成功解析到 select_id 后的逻辑 ----------
            # if isinstance(select_id, list) and len(select_id) >= 0:
            #     break
            # else:
            #     isrepeated_ = 0.7
            #     error -= 1
            #     continue


            # ================== 修正版解析逻辑 ==================
            json_match = re.search(r'```json(.*?)```', select_id_text, re.DOTALL)
            json_match3 = re.search(r'\[.*\]', select_id_text, re.DOTALL)

            select_id = None  # 先定义，避免 except 里引用未赋值变量

            if json_match:
                json_string = json_match.group(1)
                try:
                    candidate = _sanitize_qwen_for_literal_eval(json_string)
                    select_id = ast.literal_eval(candidate)
                except Exception as e:
                    print('LLM输出解析报错(代码块)，原始输出为:\n', json_string)
                    print('错误信息:', e)
                    isrepeated_ = 0.7
                    error -= 1
                    continue

            elif select_id_text.strip('```').strip('"').strip("'").strip().startswith('[') \
                    and select_id_text.strip('```').strip('"').strip("'").strip().endswith(']'):
                try:
                    candidate = _sanitize_qwen_for_literal_eval(select_id_text)
                    select_id = ast.literal_eval(candidate)
                except Exception as e:
                    print('LLM输出解析报错(整体list)，原始输出为:\n', select_id_text)
                    print('错误信息:', e)
                    isrepeated_ = 0.7
                    error -= 1
                    continue

            elif json_match3:
                try:
                    json_str = json_match3.group()
                    candidate = _sanitize_qwen_for_literal_eval(json_str)
                    select_id = ast.literal_eval(candidate)
                except Exception as e:
                    print('LLM输出解析报错(匹配到的list片段)，原始输出为:\n', json_str)
                    print('错误信息:', e)
                    isrepeated_ = 0.7
                    error -= 1
                    continue

            else:
                # 完全没找到 [ ... ] 结构，当成这次 LLM 回答废了，调高随机性重试
                isrepeated_ = 0.7
                error -= 1
                continue

            # 走到这里说明 literal_eval 成功了
            if isinstance(select_id, list) and len(select_id) >= 0:
                break
            else:
                isrepeated_ = 0.7
                error -= 1
                continue

        if error <= 0:
            return []
            raise UserWarning('LLM无法提取cell')

        return select_id


    def initialize_subgraph(self, query, build_structure_graph=True, build_semantic_graph=True):
        '''
        这两个函数代表了两种不同的“海选”策略：
        LLM_select_cells_from_table:
            方法: 利用大语言模型（LLM）来挑选单元格。
            原理: 这就像是请了一位非常聪明的“阅读理解专家”（LLM）。程序会把你的问题和整个表格都“喂”给这个专家，
            然后让它根据对问题语义的深度理解，直接指出哪些单元格最可能包含答案。
            这种方法的优点是智能、精准，能理解复杂或模糊的问题。

        search_cell:
            方法: 使用传统的“检索器”（Retriever）来搜索单元格。
            原理: 这更像是一个高效的“搜索引擎”。它可能会使用一些经典的搜索算法（比如关键字匹配，如BM25，或者向量相似度检索），
            在所有单元格里快速找到和你的问题在文本上最相似的那些。
            这种方法的优点是速度快、高效，特别擅长寻找包含相同关键词的单元格。

        总结一下，程序采用了“双管齐下”的策略来寻找初始的、最相关的单元格：
            一路是靠“大脑”（LLM），通过理解语义来精挑细选。
            另一路是靠“眼睛”（Retriever），通过文本匹配来快速搜索。
        最后，它将这两路找到的结果合并在一起 (LLM_cell_topk + retriver_cell_topk)，作为后续分析的起点。
        这个设计非常巧妙，因为它结合了两种方法的优点，既保证了召回的精度，又保证了速度和广度。
        '''
        # LLM select first
        LLM_cell_topk, LLM_match_id_list = self.LLM_select_cells_from_table(query, hyperparameter[self.dataset][
            'LLM_select_cells'])  # ✅反思id
        # then retriever select
        retriver_cell_topk, retriever_match_id_list, _ = self.search_cell(query,
                                                                          topk=hyperparameter[self.dataset]['dense_topk'],
                                                                          LLM_match_id_list=LLM_match_id_list,
                                                                          select_cell=True)  # 数学、不改

        cell_topk, match_id_list = LLM_cell_topk + retriver_cell_topk, LLM_match_id_list + retriever_match_id_list

        # 获取命中单元格的同行/列单元格
        hit_cell_same_row_col = self.getSameRow_ColCells(match_id_list)
        # 获取根据邻居获取连接子图  ✅改 hit_cell_structure——connect_graph hit_cell_semiotic——connect_graph
        # ---
        # 2. 初始化所有图相关的返回值为 None
        #    这样如果某个图没有被构建，返回的就是 None
        structure_connect_graph, structure_connect_id_cell_dict, structure_connect_graph_result = None, None, None
        semantic_connect_graph, semantic_connect_id_cell_dict, semantic_connect_graph_result = None, None, None
        # ----
        # TABLE_SCALE_THRESHOLD = 100  # 设定大表阈值，例如 10x10
        # total_cells = len(self.rows) * len(self.rows[0]) if self.rows else 0
        # if total_cells > TABLE_SCALE_THRESHOLD:
        #     print(f"[GraphOTTER] Large Table detected ({total_cells} cells). Switching to Enriched Semantic Graph.")
        #     # 使用增强语义图构建，Top-K 选为 4-6 (建议)
        #     connect_graph, connect_id_cell_dict, connect_graph_result = self.hit_cell_semantic_graph(match_id_list, topk=5)
        # else:
        #     print(f"[GraphOTTER] Small Table detected. Using Structural Graph.")
        #     # 原始逻辑：获取命中单元格的同行/列单元格
        #     hit_cell_same_row_col = self.getSameRow_ColCells(match_id_list)
        #     connect_graph, connect_id_cell_dict, connect_graph_result = self.hit_cell_connect_graph(hit_cell_same_row_col)

        # 3. 使用 'if' 条件来控制图的构建
        if build_structure_graph:
            structure_connect_graph, structure_connect_id_cell_dict, structure_connect_graph_result = self.hit_cell_structure_connect_graph(
                hit_cell_same_row_col)

        if build_semantic_graph:
            semantic_connect_graph, semantic_connect_id_cell_dict, semantic_connect_graph_result = self.hit_cell_semantic_connect_graph(
                hit_cell_same_row_col)

        cell_id_content_topk = OrderedDict(
            {
                'LLM_select': {},
                'retriever_select': {}
            }
        )
        cell_tuple_topk = copy.deepcopy(cell_id_content_topk)

        for i in range(len(LLM_cell_topk)):
            cell_id_content_topk['LLM_select'][LLM_match_id_list[i]] = LLM_cell_topk[i]
        cell_tuple_topk['LLM_select'] = self.cell2Tuple(LLM_match_id_list)
        for i in range(len(retriver_cell_topk)):
            cell_id_content_topk['retriever_select'][retriever_match_id_list[i]] = retriver_cell_topk[i]
        cell_tuple_topk['retriever_select'] = self.cell2Tuple(retriever_match_id_list)

        return cell_id_content_topk, cell_tuple_topk, structure_connect_id_cell_dict, structure_connect_graph_result, semantic_connect_id_cell_dict, semantic_connect_graph_result


    def getSameRow_ColCells(self, match_cell_id):
        cols_num = len(self.cols)

        hit_cell_row_col_id = OrderedDict()
        for i in range(len(match_cell_id)):
            # result = topk_result[i]
            row_id = match_cell_id[i] // cols_num
            col_id = match_cell_id[i] % cols_num
            hit_cell_row_col_id[match_cell_id[i]] = {
                'row_id': [row_id],
                'col_id': [col_id]
            }

        hit_cell_same_row_col = OrderedDict()
        for key, value in hit_cell_row_col_id.items():
            row_id_list = value['row_id']
            col_id_list = value['col_id']
            hit_cell_same_row_col[key] = {
                'same_row_cells': [],
                'same_row_cells_id': [],
                'same_col_cells': [],
                'same_col_cells_id': []
            }
            for r_id in row_id_list:
                row_id_list = [i for i in range(r_id * len(self.rows[0]), (r_id + 1) * len(self.rows[0]))]
                hit_cell_same_row_col[key]['same_row_cells'].append(self.dealed_rows[r_id])
                hit_cell_same_row_col[key]['same_row_cells_id'].append(row_id_list)

            for c_id in col_id_list:
                col_is_list = [i for i in
                               range(c_id, len(self.rows[0]) * (len(self.cols[c_id]) - 1) + c_id + 1, len(self.rows[0]))]
                hit_cell_same_row_col[key]['same_col_cells'].append(self.dealed_cols[c_id])
                hit_cell_same_row_col[key]['same_col_cells_id'].append(col_is_list)

        return hit_cell_same_row_col


    def _get_contextualized_content(self, row_id, col_id, cell_content):
        """
        格式：RowHeader_ColHeader_Value
        目的：让数值型单元格具备语义可检索性
        """
        # 1. 获取列头 (Column Header) - 通常在第0行
        # 简单起见，假设第0行是列头。对于复杂表格，这里可以用 hierarchy 逻辑优化
        col_header = self.dealed_rows[0][col_id] if 0 < len(self.dealed_rows) else ""

        # 2. 获取行头 (Row Header) - 通常在第0列
        # 简单起见，假设第0列是行头
        row_header = self.dealed_rows[row_id][0] if 0 < len(self.dealed_rows[0]) else ""

        # 3. 处理层级 (Hierarchy) - 会议中提到的 "Top-level"
        # 如果当前单元格本身就是表头区域（比如第0行或第0列），则不需要被 context 化，
        # 或者它们本身就是 Context 源。这里我们主要针对数据区域（Data Region）。
        if row_id == 0 or col_id == 0:
            return str(cell_content)

        # 4. 融合构建
        # 清理一下换行符等杂质
        row_header = str(row_header).replace("\n", " ").strip()
        col_header = str(col_header).replace("\n", " ").strip()
        value = str(cell_content).replace("\n", " ").strip()

        # 构造融合字符串：Bristol_Cities_6
        # 使用下划线或空格连接均可，建议用空格让 embedding 模型更自然地理解
        contextualized_str = f"{row_header} {col_header} {value}"

        return contextualized_str


    def hit_cell_semantic_connect_graph(self, match_id_list, topk=5):  # ✅
        """
        构建语义图：基于【上下文增强】的内容相似度寻找长程依赖
        """
        connect_graph = OrderedDict()
        connect_id_cell_dict = OrderedDict()
        connect_graph_result_list = []

        # --- Step 1: 准备全表的 Contextualized Corpus ---
        # 为了支持检索，我们需要临时构建一个增强后的语料库
        # 注意：为了效率，这个步骤最好在类初始化时做一次（self.context_corpus），
        context_corpus = []
        all_cell_ids = []

        # 遍历全表构建增强字符串
        for r in range(len(self.dealed_rows)):
            for c in range(len(self.dealed_rows[0])):
                cell_id = r * len(self.dealed_rows[0]) + c
                content = self.dealed_rows[r][c]
                # 调用辅助函数进行转换
                enhanced_text = self._get_contextualized_content(r, c, content)
                context_corpus.append(enhanced_text)
                all_cell_ids.append(cell_id)

        # --- Step 2: 对 Context Corpus 进行 Embedding ---
        # 这里假设 self.retriever 可以支持 encode 列表
        # 如果 self.search_cell 绑定了旧的 corpus，我们需要用 dense_retriever 直接编码
        # 假设 self.dense_retriever.model 可用
        corpus_embeddings = self.dense_retriever.model.encode(context_corpus, convert_to_tensor=True)

        # 1. 获取所有选中单元格的内容 (Query)
        # Query 不需要做太复杂的变换，因为我们是用“实体”去搜“增强后的数值”
        # 例如用 "Bristol" (Query) 去搜 "Bristol Cities 6" (Target)
        hit_contents, _ = self.tableId2Content(match_id_list, self.dealed_rows)

        # 2. 遍历每个命中单元格
        for idx, cell_id in enumerate(match_id_list):
            cell_content = str(hit_contents[idx])

            # 对 Query 进行 Embedding
            query_embedding = self.dense_retriever.model.encode(cell_content, convert_to_tensor=True)

            # 计算相似度 (利用 util.cos_sim 或者类似库)
            from sentence_transformers import util
            # 计算 query 和 全表增强语料 的相似度
            cos_scores = util.cos_sim(query_embedding, corpus_embeddings)[0]

            # 获取 Top-K
            top_results = torch.topk(cos_scores, k=topk + 1)  # +1 因为可能包含自己

            semantic_neighbors = []
            semantic_neighbor_ids = []

            for score, idx in zip(top_results[0], top_results[1]):
                target_idx = idx.item()
                target_cell_id = all_cell_ids[target_idx]

                # 排除自身
                if target_cell_id != cell_id:
                    # 注意：这里存入字典和图的，必须是【原始值】，而不是增强后的值！
                    # 也就是把 "Bristol_Cities_6" 还原回 "6"
                    original_content = self.dealed_rows[target_cell_id // len(self.dealed_rows[0])][
                        target_cell_id % len(self.dealed_rows[0])]

                    semantic_neighbors.append(original_content)
                    semantic_neighbor_ids.append(target_cell_id)

            # --- 构图 (Graph Construction) ---
            if semantic_neighbors:
                # 记录源节点
                cell_tuple = self.cell2Tuple([cell_id])[0]
                connect_id_cell_dict[cell_id] = cell_content

                # 记录邻居节点
                neighbor_tuples = self.cell2Tuple(semantic_neighbor_ids)
                for i, n_id in enumerate(semantic_neighbor_ids):
                    connect_id_cell_dict[n_id] = semantic_neighbors[i]

                # 建立边关系
                connect_graph[str([cell_content])] = semantic_neighbors

                # 生成 Prompt，特意强调这是 Semantic Link
                prompt_line = f"Node {cell_tuple} ('{cell_content}') ==> Semantic-Link ==> "
                neighbor_desc = []
                for n_tuple, n_content in zip(neighbor_tuples, semantic_neighbors):
                    neighbor_desc.append(f"{n_tuple} ('{n_content}')")

                prompt_line += ", ".join(neighbor_desc)
                connect_graph_result_list.append(prompt_line)

        if not connect_graph_result_list:
            connect_graph_result = "No strong semantic connections found."
        else:
            connect_graph_result = "\n".join(connect_graph_result_list)

        return connect_graph, connect_id_cell_dict, connect_graph_result


    def hit_cell_structure_connect_graph(self, order_info, get_shared_nei=False):
        # connect_graph = []
        connect_id_graph = []
        # order_info = hit_cell_same_row_col
        keys = list(order_info.keys())  # keys,_ = self.tableId2Content(keys)
        # 整理出同行同列structure   ✅ topk， semantic 涉及到构建表的方式。
        for key, value in order_info.items():
            row_cells_id_list = value['same_row_cells_id']
            col_cells_id_list = value['same_col_cells_id']

            key_index = keys.index(key)
            # key_id = cell_id_list[key_index]
            for index in range(key_index + 1, len(keys)):
                n_key = keys[index]

                n_row_cells_id_list = order_info[n_key]['same_row_cells_id']
                n_col_cells_id_list = order_info[n_key]['same_col_cells_id']

                for row_cells_id in row_cells_id_list:
                    for i in range(len(row_cells_id)):
                        row_id = row_cells_id[i]
                        for n_row_cells_id in n_row_cells_id_list:
                            if row_cells_id == n_row_cells_id:
                                connect_id_graph.append([key, 'SAME ROW', n_key])
                            else:
                                for k in range(len(n_col_cells_id_list)):
                                    n_col_cells_id = n_col_cells_id_list[k]
                                    if row_id in n_col_cells_id:
                                        link_cell_id = n_col_cells_id.index(row_id)
                                        if key != n_col_cells_id_list[k][link_cell_id] and n_col_cells_id_list[k][
                                            link_cell_id] != n_key:
                                            connect_id_graph.append(
                                                [key, 'SAME ROW', n_col_cells_id_list[k][link_cell_id], 'SAME COLUMN',
                                                 n_key])

                for col_cells_id in col_cells_id_list:
                    for i in range(len(col_cells_id)):
                        col_id = col_cells_id[i]
                        for n_col_cells_id in n_col_cells_id_list:
                            if col_cells_id == n_col_cells_id:
                                connect_id_graph.append([key, 'SAME COLUMN', n_key])
                            else:
                                for k in range(len(n_row_cells_id_list)):
                                    n_row_cells_id = n_row_cells_id_list[k]
                                    if col_id in n_row_cells_id:
                                        link_cell_id = n_row_cells_id.index(col_id)
                                        if key != n_row_cells_id_list[k][link_cell_id] and n_row_cells_id_list[k][
                                            link_cell_id] != n_key:
                                            connect_id_graph.append(
                                                [key, 'SAME COLUMN', n_row_cells_id_list[k][link_cell_id], 'SAME ROW',
                                                 n_key])

        # 去重
        connect_id_graph = [tuple(i) for i in connect_id_graph if len(i) > 0]
        connect_id_graph = list(set(connect_id_graph))
        connect_id_graph = [list(i) for i in connect_id_graph]

        connect_graph_neighbors = OrderedDict()
        same_row_col_list = []
        row_width = len(self.rows[0])
        for i in range(len(connect_id_graph)):
            id_item = connect_id_graph[i]
            if len(id_item) > 3:
                pair_cell = [id_item[0], id_item[4]]
                if str(pair_cell) in connect_graph_neighbors.keys():
                    continue
                connect_graph_neighbors[str(pair_cell)] = [id_item[2]]
                for j in range(i + 1, len(connect_id_graph)):
                    next_id_item = connect_id_graph[j]
                    if len(next_id_item) > 3:
                        next_pair_cell = [next_id_item[0], next_id_item[4]]
                        if next_pair_cell == pair_cell:
                            connect_graph_neighbors[str(pair_cell)].append(next_id_item[2])
                connect_graph_neighbors[str(pair_cell)] = sorted(connect_graph_neighbors[str(pair_cell)])
            else:
                connect_graph_neighbors[str(id_item)] = id_item[1]
                same_row_col_list.append(id_item)

        connect_graph_tuples = OrderedDict()
        connect_graph = OrderedDict()
        connect_id_cell_dict = OrderedDict()
        for key, value in connect_graph_neighbors.items():
            pair_cell = ast.literal_eval(key)
            if len(pair_cell) == 2:
                temp = []
                tuple_temp = self.cell2Tuple(pair_cell)
                for cell in pair_cell:
                    row_id = cell // row_width
                    col_id = cell % row_width
                    connect_id_cell_dict[cell] = self.dealed_rows[row_id][col_id]
                    temp.append(self.dealed_rows[row_id][col_id])
                n_temp = []
                tuple_n_temp = self.cell2Tuple(value)
                for cell in value:
                    row_id = cell // row_width
                    col_id = cell % row_width
                    connect_id_cell_dict[cell] = self.dealed_rows[row_id][col_id]
                    n_temp.append(self.dealed_rows[row_id][col_id])
                connect_graph[str(temp)] = n_temp
                connect_graph_tuples[str(tuple_temp)] = tuple_n_temp

        connect_graph_result = []
        contents, _ = self.tableId2Content(keys, self.dealed_rows)
        for key_item in contents:  # 按检索的单元格顺序输出
            for key, value in connect_graph_tuples.items():
                temp_key = [key[2] for key in ast.literal_eval(key)]
                if temp_key[0] == key_item:
                    if type(value) == list:
                        connect_graph_result.append(
                            PROMPT_TEMPLATE[self.dataset]['shared_neighbors'].replace('{cell_pair}', key)
                            .replace(
                                '{shared_cells}', str(connect_graph_tuples[key])))

        same_row_col_result, same_row_col_tuple_result = self.organize_same_row_col(same_row_col_list, keys)
        if not get_shared_nei:
            connect_graph_result += same_row_col_tuple_result
            # connect_graph_result = same_row_col_tuple_result + connect_graph_result

        tuple_contents = self.cell2Tuple(keys)

        connect_graph_result = sorted(set(connect_graph_result), key=connect_graph_result.index)
        if len(connect_graph_result) == 0 and get_shared_nei:
            if len(same_row_col_result) > 0:
                if "SAME ROW" in same_row_col_result[0]:
                    connect_graph_result = PROMPT_TEMPLATE[self.dataset]['no_shared_neighbors_but_same_row'].replace(
                        '{cell_pair}', str(tuple_contents))
                else:
                    connect_graph_result = PROMPT_TEMPLATE[self.dataset]['no_shared_neighbors_but_same_col'].replace(
                        '{cell_pair}', str(tuple_contents))
            else:
                connect_graph_result = PROMPT_TEMPLATE[self.dataset]['no_shared_neighbors'].replace('{cell_pair}',
                                                                                                    str(tuple_contents))
        else:
            connect_graph_result = '\n'.join(connect_graph_result)

        return connect_graph, connect_id_cell_dict, connect_graph_result


    def tableId2Content(self, id_list, table, hit_cell_id=None):
        content_list = []
        content_id_list = []
        is_hit = False
        for id in id_list:
            row_id = id // len(table[0])
            col_id = id % len(table[0])
            content = table[row_id][col_id]
            if hit_cell_id != None:
                hit_cell_row_id = hit_cell_id // len(table[0])
                hit_cell_col_id = hit_cell_id % len(table[0])
                for rlo, rhi, clo, chi in self.merged_cells:
                    # 判断行下标是否在按列的合并单元格范围内
                    if row_id in range(rlo, rhi) and col_id in range(clo, chi) and hit_cell_row_id in range(rlo,
                                                                                                            rhi) and hit_cell_col_id in range(
                            clo, chi):
                        is_hit = True
                        break
            if is_hit:
                is_hit = False
                continue
            # if content:
            content_id_list.append(id)
            content_list.append(content)
        return content_list, content_id_list


    def LLM_select_cells_from_table_explain(self, query, topk=3, prompt_tamplate='LLM_select_cells'):
        '''
        第 1 步：为大模型准备一份详细的“考卷”
        函数的前半部分，核心任务是构建一个清晰、全面的提示词（Prompt），也就是给大模型的指令。
        这份“考卷”必须包含所有必要的信息，以便模型能做出正确判断。
        '''
        # 将表格转换为元组列表的格式，例如 [(行号, 列号, '内容'), ...]
        cells = table2Tuple(self.dealed_rows)
        # 如果有表格标题，也一并加入
        if self.table_cation:
            table = f"Table Caption: {self.table_cation} \n**Table:**\n {str(cells)}"
        else:
            table = f"**Table:**\n{str(cells)}"

        # 从模板中加载“系统指令”，告诉模型它需要扮演的角色和遵守的规则
        system_instruction = PROMPT_TEMPLATE[self.dataset]['LLM_select_cells_system_instruction'].replace('{topk}',
                                                                                                          str(topk))
        # 从模板中加载“示例”，给模型几个例子，让它学习该如何回答
        examples = PROMPT_TEMPLATE[self.dataset]['LLM_select_cell_examples']
        # 最终组装成完整的 prompt
        prompt = PROMPT_TEMPLATE[self.dataset][prompt_tamplate] \
            .replace('{question}', query).replace('{table}', table).replace('{topk}', str(topk)).replace('{examples}',
                                                                                                         examples)
        '''
        第 2 步：将“考卷”发送给大模型，并获取“答卷”
        这是最核心的一步，真正利用到大模型能力的地方。
        self.LLM_generate(...): 这行代码将上面精心制作的 prompt 发送给大语言模型（比如 Google 的 Gemini）。
        response_mime_type="application/json": 它明确要求模型必须以结构化的 JSON 格式返回答案，而不是随意的自然语言文本。
        这样做的好处是，程序后续解析这个结果会非常稳定、不容易出错。
        变量 select_id 现在就保存了模型的返回结果，也就是它挑选出的单元格列表。
        '''
        select_id = self.LLM_generate(prompt, system_instruction=system_instruction,
                                      response_mime_type="application/json" if 'gemini' in self.LLM_model.model_name else {
                                          "type": "json_schema"})
        print('模型初选的cell为', select_id)
        '''
        第 3 步：“批改答卷”，处理模型的返回结果
        大模型返回的原始答案还需要经过处理才能在程序中使用。
        循环与清理: 代码遍历模型返回的每个单元格信息，并做一些文本清理工作（比如去掉多余的引号）。
        解析元组: 它使用 ast.literal_eval 这个安全的函数，将字符串 "(0, 1, 'Value')" 转换成真正的 Python 元组 (0, 1, 'Value')。
        同时还包含了错误处理，防止模型输出格式不完美导致程序崩溃。
        计算唯一的 cell_id: 这是非常关键的一步。
        程序没有直接使用（行、列）这种二维坐标，而是通过 总列数 * 行号 + 列号 这个公式，为表格中的每一个单元格计算出了一个独一无二的整数ID。
        这是一种高效的寻址方式。
        '''
        select_id_list = []
        for i in range(len(select_id)):
            # ... (省略了一些循环和边界处理)
            cell_tuple_ = select_id[i]
            cell_tuple = cell_tuple_['tuple']
            # ... (省略了一些清理字符串的代码)
            # try:
            #     # 将字符串格式的元组 '(0, 1, '内容')' 转换成真正的 Python 元组对象
            #     cell_tuple = ast.literal_eval(cell_tuple)
            # except Exception as e:
            #     # ... (处理可能发生的格式错误)
            # 从元组中解析出行号和列号
            row_num = int(cell_tuple[0])
            col_num = int(cell_tuple[1])
            # 计算一个全表唯一的单元格 ID
            cell_id = len(self.dealed_rows[0]) * row_num + col_num
            if cell_id in self.cell_ids:
                select_id_list.append(cell_id)
        """
        第 4 步：获取最终内容并返回
        有了干净、唯一的单元格ID列表后，函数最后一步就是获取这些单元格的真实内容。
        总结一下：这个函数非常巧妙地将“理解问题”这个复杂的语义分析任务外包给了大语言模型。
        它扮演了一个“沟通桥梁”的角色：先把程序中的表格数据翻译成模型能理解的语言（Prompt），
        然后再把模型充满智慧的选择（JSON输出）翻译回程序能使用的数据（Cell ID），从而为后续的分析找到了一个高质量的切入点。
        """
        result, _ = self.tableId2Content(select_id_list, self.dealed_rows)
        return result, select_id_list

    def _parse_row_col_from_cell_tuple(self,cell_tuple):
        """
        尝试从 cell_tuple 里解析出 (row_num, col_num)
        支持几种情况：
        - (6, 1, 'xxx')
        - ['6', '1', 'xxx']
        - "6, 1, 'xxx'"
        - 其它乱七八糟的，只要前两个数字能正则匹配到
        解析失败返回 None
        """
        # 先处理已经是 tuple/list 的情况
        if isinstance(cell_tuple, (list, tuple)):
            if len(cell_tuple) < 2:
                return None
            r = str(cell_tuple[0]).strip()
            c = str(cell_tuple[1]).strip()
            if r.isdigit() and c.isdigit():
                return int(r), int(c)
            # 如果前两个元素不是纯数字，就退化成字符串再用正则
            s = ','.join(str(x) for x in cell_tuple)
        elif isinstance(cell_tuple, str):
            s = cell_tuple.strip()
        else:
            return None

        # 用正则从字符串里抓“数字,数字”
        m = re.search(r'(\d+)\s*,\s*(\d+)', s)
        if not m:
            return None
        return int(m.group(1)), int(m.group(2))


    def LLM_select_cells_from_table(self, query, topk=3, prompt_tamplate='LLM_select_cells', LLM_SELECT_REFLECTION=True):
        cells = table2Tuple(self.dealed_rows)

        if self.table_cation:
            table = f"Table Caption: {self.table_cation} \n**Table:**\n {str(cells)}"
        else:
            table = f"**Table:**\n{str(cells)}"
        system_instruction = PROMPT_TEMPLATE[self.dataset]['LLM_select_cells_system_instruction'].replace('{topk}',
                                                                                                          str(topk))
        examples = PROMPT_TEMPLATE[self.dataset]['LLM_select_cell_examples']
        prompt = PROMPT_TEMPLATE[self.dataset][prompt_tamplate] \
            .replace('{question}', query).replace('{table}', table).replace('{topk}', str(topk)).replace('{examples}',
                                                                                                         examples)
        if self.LLM_model.args.debug:
            print('大模型选择cell的prompt', prompt)
        # dialogs = [
        #     {"role": "user", "content": prompt}
        # ]
        select_id = self.LLM_generate(prompt, system_instruction=system_instruction,
                                      response_mime_type="application/json" if 'gemini' in self.LLM_model.model_name else {
                                          "type": "json_schema"})
        print('模型初选的cell为', select_id)
        # select_id = select_id['text'].split('\n')

        # ++ 反思 id ✅
        #####
        # ==============================================================================
        # 🆕 Phase 2 Level 1: Contrastive Hypothesis Testing (Ψ_seed)
        # ==============================================================================
        # if hasattr(self.args, 'enable_hierarchical_reflection') and self.args.enable_hierarchical_reflection:
        #     try:
        #         logger.info("\n🔍 [Phase 2 Level 1] Performing contrastive hypothesis testing...")
        #
        #         # Get prompt templates
        #         system_prompt = self._get_prompt('CONTRASTIVE_HYPOTHESIS_SYSTEM')
        #         hypothesis_prompt = self._get_prompt('CONTRASTIVE_HYPOTHESIS_PROMPT')
        #
        #         if system_prompt and hypothesis_prompt:
        #             # Prepare alternative seeds (could be from second-tier retrieval)
        #             # For now, we'll use a simplified version
        #             selected_seeds_str = str(all_start_tuples)
        #             alternative_seeds_str = "[]"  # In full implementation, would have alternatives
        #
        #             prompt = hypothesis_prompt.format(
        #                 question=self.query,
        #                 selected_seeds=selected_seeds_str,
        #                 alternative_seeds=alternative_seeds_str
        #             )
        #
        #             # Call LLM for reflection (optional, can skip if no alternatives)
        #             # In production, would parse response and potentially refine seeds
        #             logger.info("✅ Phase 2 Level 1: Seed hypothesis tested")
        #
        #     except Exception as e:
        #         logger.error(f"❌ Phase 2 Level 1 failed: {e}")


        # ==================================================================================
        # 🚀 Reflection Step: "Judger" Persona (System 2 Thinking)
        # ==================================================================================
        # if LLM_SELECT_REFLECTION:
        if hasattr(self.args, 'enable_hierarchical_reflection') and self.args.enable_hierarchical_reflection:
            try:
                # 2. 切换到 "Judger" Persona
                judger_system_instruction = PROMPT_TEMPLATE[self.dataset]['CONTRASTIVE_HYPOTHESIS_SYSTEM']

                # 3. 构建反思 Prompt
                reflection_prompt = PROMPT_TEMPLATE[self.dataset]['CONTRASTIVE_HYPOTHESIS_PROMPT'] \
                    .replace('{question}', query).replace('{table}', table).replace('{select_id}', str(select_id))


                # # 2. 切换到 "Judger" Persona
                # judger_system_instruction = PROMPT_TEMPLATE[self.dataset]['LLM_JUDGER_SYSTEM_INSTRUCTION']
                #
                # # 3. 构建反思 Prompt
                # reflection_prompt = PROMPT_TEMPLATE[self.dataset]['LLM_JUDGER_REFLECTION_PROMPT'] \
                #     .replace('{question}', query).replace('{table}', table).replace('{select_id}', str(select_id))

                if self.LLM_model.args.debug:
                    print('--- 🚀 [Judger Reflection Step Started] 🚀 ---')
                    print('--- Judger System Instruction ---')
                    print(judger_system_instruction)
                    print('--- Reflection Prompt ---')
                    print(reflection_prompt)

                # 4. 再次呼叫 LLM 执行反思
                refined_select_id = self.LLM_generate(
                    reflection_prompt,
                    system_instruction=judger_system_instruction,  # 使用新的 "Judger" persona
                    response_mime_type="application/json" if 'gemini' in self.LLM_model.model_name else {
                        "type": "json_schema"}
                )

                print('--- 🚀 [Judger Reflection Step Complete] 🚀 ---')
                print('模型反思后的cell为 (Refined):', refined_select_id)

                # 5. 使用经过反思的、更优质的结果覆盖原始选择
                if refined_select_id and isinstance(refined_select_id, list) and len(refined_select_id) > 0:
                    select_id = refined_select_id
                else:
                    print(
                        '⚠️ [Reflection Warning] ⚠️: Reflection output was empty or invalid. Fallback to initial selection.')

            except Exception as e:
                # 增加稳健性：如果反思步骤失败，程式不会崩溃，而是回退到使用原始选择
                print(f'⚠️ [Judger Reflection Step Failed] ⚠️: {e.__str__()}')
                print('--- Fallback to initial selection ---')
                pass

        # ==================================================================================
        # End of Reflection Step
        # ==================================================================================
        #####
        # select_id_list = []
        # for i in range(len(select_id)):
        #     if i >= topk:
        #         break
        #     cell_tuple_ = select_id[i]
        #     cell_tuple = cell_tuple_['tuple']
        #     cell_tuple = remove_quotes(cell_tuple).strip(',').strip('.').strip('，').strip('。').strip() if type(
        #         cell_tuple) == str else cell_tuple
        #     if type(cell_tuple) == str and cell_tuple.startswith('(') and cell_tuple.endswith(')'):
        #         # cell_tuple = ast.literal_eval(cell_tuple)
        #         try:
        #             cell_tuple = ast.literal_eval(cell_tuple)
        #         except Exception as e:
        #             print('LLM输出action无法解析', cell_tuple, e.__str__())
        #             item_list = [i.strip().strip('(').strip(')').strip('"').strip("'").strip() for i in
        #                          cell_tuple.split(',')]
        #             cell_tuple = (int(item_list[0]), int(item_list[1]), ''.join(item_list[2:]))
        #     row_num = int(cell_tuple[0])
        #     col_num = int(cell_tuple[1])
        #     cell_id = len(self.dealed_rows[0]) * row_num + col_num
        #     if cell_id in self.cell_ids:
        #         select_id_list.append(cell_id)
        # result, _ = self.tableId2Content(select_id_list, self.dealed_rows)

        # return result, select_id_list
        select_id_list = []
        for i in range(len(select_id)):
            if i >= topk:
                break

            cell_tuple_ = select_id[i]
            cell_tuple = cell_tuple_['tuple']

            # 先做原来的清洗
            if isinstance(cell_tuple, str):
                cell_tuple = remove_quotes(cell_tuple).strip(',').strip('.').strip('，').strip('。').strip()

            # 如果是 "(6, 1, 'xxx')" 这种，加一层 ast 解析
            if isinstance(cell_tuple, str) and cell_tuple.startswith('(') and cell_tuple.endswith(')'):
                try:
                    cell_tuple = ast.literal_eval(cell_tuple)
                except Exception as e:
                    print('LLM输出action无法解析', cell_tuple, e.__str__())
                    item_list = [x.strip().strip('(').strip(')').strip('"').strip("'").strip()
                                 for x in cell_tuple.split(',')]
                    try:
                        cell_tuple = (int(item_list[0]), int(item_list[1]), ''.join(item_list[2:]))
                    except Exception as e2:
                        print('fallback 解析仍失败，跳过该tuple:', cell_tuple, e2.__str__())
                        continue

            # 🔴 关键改动：统一用安全解析函数，不再直接 int(...)
            parsed = self._parse_row_col_from_cell_tuple(cell_tuple)
            if parsed is None:
                print('无法从 tuple 解析出行列，跳过:', repr(cell_tuple))
                continue

            row_num, col_num = parsed

            cell_id = len(self.dealed_rows[0]) * row_num + col_num
            if cell_id in self.cell_ids:
                select_id_list.append(cell_id)

        result, _ = self.tableId2Content(select_id_list, self.dealed_rows)
        return result, select_id_list



    def check_arg_exists(self, arg):
        if arg in self.cells:
            cell_id = self.cells.index(arg)
            return cell_id, True
        else:
            return None, False


    def organize_same_row_col(self, same_row_col_list, keys):
        link_same_row_col = []
        for i in range(len(same_row_col_list)):
            item = copy.deepcopy(same_row_col_list[i])
            if len(item) == 0:
                continue
            if item[1] == 'SAME ROW':
                id = item[0] // len(self.rows[0])
            else:
                id = item[0] % len(self.rows[0])

            for j in range(i + 1, len(same_row_col_list)):
                n_item = same_row_col_list[j]
                if len(n_item) == 0:
                    continue
                if item[1] == 'SAME ROW':
                    n_id = n_item[0] // len(self.rows[0])
                else:
                    n_id = n_item[0] % len(self.rows[0])

                if n_item[1] == item[1] and n_id == id:
                    if n_item[0] in item:
                        item.append(n_item[1])
                        item.append(n_item[2])
                    elif n_item[2] in item:
                        item.append(n_item[1])
                        item.append(n_item[0])
                    else:
                        item += [n_item[1]] + n_item
                    same_row_col_list[j] = []
            link_same_row_col.append(item)

        result = []
        tuple_result = []
        for key_item in keys:
            for i in range(len(link_same_row_col)):
                item = link_same_row_col[i]
                id_list = sorted(list(set([k for k in item if type(k) == int])))
                if key_item == id_list[0]:
                    temp = []
                    tuple_item = self.cell2Tuple(id_list)
                    for j in range(len(id_list)):
                        cell = id_list[j]
                        row_id = cell // len(self.dealed_rows[0])
                        col_id = cell % len(self.dealed_rows[0])
                        temp.append("'{}'".format(self.dealed_rows[row_id][col_id]))
                        # tuple_item.append((row_id,col_id,"{}".format(self.dealed_rows[row_id][col_id])))
                    temp = '[{}]'.format(',{},'.format(item[1]).join(temp))
                    tuple_item = '[{}]'.format(',{},'.format(item[1]).join([str(k) for k in tuple_item]))
                    result.append(temp)
                    tuple_result.append(tuple_item)
        return result, tuple_result


    def cell2Tuple(self, id_list, add_id=False, add_merged_cells=False):
        tuple_result = []
        merged_id_list = []
        merged_cotent_list = []
        for i in range(len(id_list)):
            cell_id = id_list[i]
            row_id = cell_id // len(self.rows[0])
            col_id = cell_id % len(self.rows[0])
            content = copy.deepcopy(self.dealed_rows[row_id][col_id])
            content = str(content).replace('"', "'")

            if add_id:
                temp = (cell_id, row_id, col_id, content)
            else:
                temp = (row_id, col_id, content)
            if temp not in tuple_result:
                merged_cotent_list.append(content)
                merged_id_list.append(cell_id)
                tuple_result.append(temp)

            if add_merged_cells:
                for rlo, rhi, clo, chi in self.merged_cells:
                    if row_id in range(rlo, rhi) and col_id in range(clo, chi):
                        for r in range(rlo, rhi):
                            for c in range(clo, chi):
                                if (r, c, content) not in tuple_result:
                                    merged_cotent_list.append(self.dealed_rows[r][c])
                                    merged_id_list.append(r * len(self.rows[0]) + c)
                                    tuple_result.append((r, c, content))
                        break
        if add_merged_cells:
            return merged_cotent_list, merged_id_list, tuple_result

        return tuple_result