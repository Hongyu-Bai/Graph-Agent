from configs_v3 import GEMINI_KEYS, hyperparameter
# from GraphRetriever.graph_retriver import GraphRetriever
# from configs_v1 import GEMINI_KEYS,hyperparameter
from GraphRetriever.graph_retriver_v2 import GraphRetriever

from Generator.openai_api import ChatGPTTool
from GraphRetriever.dense_retriever import load_dense_retriever
from Generator.Gemini_model import GeminiTool
# from vertexai.preview import tokenization
import argparse

import tiktoken
from dashscope import get_tokenizer
# from iterative_reasoning import GraphReasoner
# from iterative_reasoning_v1_one_graph import GraphReasoner
from iterative_reasoning_v3_graph import GraphReasoner

from compute_score_v2 import eval_ex_match, LLM_eval
import json
import jsonlines
import os

global tokenizer
logger = None


def augments():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", type=str, default='')
    parser.add_argument("--router_model_path", type=str, default='')

    parser.add_argument("--base_url", type=str, default='')
    parser.add_argument("--key", type=str, default='key')
    parser.add_argument("--dataset", type=str, default='')
    parser.add_argument("--qa_path", type=str, required=True)
    parser.add_argument("--table_folder", type=str, )

    parser.add_argument("--max_iteration_depth", type=int, required=True)
    parser.add_argument("--start", required=True, type=int, default=0)
    parser.add_argument("--end", required=True, type=int, default=20)

    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--embed_cache_dir", type=str)
    parser.add_argument("--embedder_path", type=str, default='')
    parser.add_argument(
        "--reasoning_model_path",
        type=str,
        default="gemini-2.5-flash",
        help="用于推理阶段的生成模型名称，例如 gemini-pro 或 gpt-4-turbo"
    )

    parser.add_argument("--debug", type=bool, default=False)

    # ==============================================================================
    # 🆕 NEW: Plugin Control Parameters for Paper Methods
    # ==============================================================================

    # Phase 1: Navigation State
    parser.add_argument(
        "--enable_navigation_state",
        type=bool,
        default=False,
        help="Enable Navigation State tracking with constraint-aware verification (§3.2.1)"
    )

    # Phase 2: Hierarchical Reflective Verification
    parser.add_argument(
        "--enable_hierarchical_reflection",
        type=bool,
        default=False,
        help="Enable 3-level reflective verification: Ψ_seed, Ψ_act, Ψ_out (§3.3)"
    )

    # Phase 3: Confidence-based Arbitration
    parser.add_argument(
        "--enable_confidence_arbitration",
        type=bool,
        default=False,
        help="Enable confidence-based dual-manifold arbitration (§3.4)"
    )

    # Phase 4: Efficiency Optimization
    parser.add_argument(
        "--enable_efficiency_optimization",
        type=bool,
        default=False,
        help="Enable efficiency optimization: routing + dispatch + risk budgeting (§3.5)"
    )

    # Threshold Parameters
    parser.add_argument(
        "--confidence_threshold",
        type=float,
        default=0.7,
        help="Confidence threshold τ_refine for uncertainty-modulated dispatch"
    )

    parser.add_argument(
        "--arbitration_delta",
        type=float,
        default=0.2,
        help="Arbitration threshold δ_arb for confidence differential"
    )

    parser.add_argument(
        "--risk_threshold",
        type=float,
        default=0.9,
        help="Risk threshold τ_risk for symbolic vs heuristic verification"
    )

    parser.add_argument(
        "--coverage_threshold",
        type=float,
        default=0.95,
        help="Coverage threshold for φ_cont convergence check"
    )

    parser.add_argument(
        "--alpha_confidence",
        type=float,
        default=0.6,
        help="Weight α for confidence calculation: κ = α·ρ + (1-α)·Coh"
    )

    args = parser.parse_args()

    return args


def load_model(args):
    if 'gemini' in args.model:
        gemini_key_index = 0
        gemini_key = GEMINI_KEYS[gemini_key_index]
        model = GeminiTool(gemini_key, args)
    else:
        model = ChatGPTTool(args)

    dense_retriever = load_dense_retriever(args)

    return model, dense_retriever


def load_data(args):
    querys, answers, table_captions, tables, table_paths = [], [], [], [], []
    if args.dataset in ('hitab', 'Hitab'):
        qas = []
        # 读取 jsonl 格式的主文件
        if not os.path.exists(args.qa_path):
            print(f"Error: QA path not found: {args.qa_path}")
            return [], [], [], [], []

        with open(args.qa_path, "r", encoding='utf-8') as f:
            for item in jsonlines.Reader(f):
                qas.append(item)

        # 切片处理
        # 如果 end 超过长度，python 切片会自动处理，不会报错
        real_end = min(len(qas), args.end) if args.end is not None else len(qas)
        # qas = qas[args.start:real_end]
        qas = qas[args.start:]
        print(f"正在处理 {len(qas)} 个样本 (Range: {args.start} to {real_end})...")

        for qa in qas:
            # 拼接表格路径
            table_filename = str(qa['table_id']) + '.json'
            table_path = os.path.join(args.table_folder, table_filename)

            try:
                # 尝试读取表格文件
                with open(table_path, "r", encoding='utf-8') as f:
                    table_file_content = json.load(f)

                # [关键修正 1]: 处理列表包裹结构 (List Wrapper)
                if isinstance(table_file_content, list) and len(table_file_content) > 0:
                    entry = table_file_content[0]
                else:
                    entry = table_file_content

                # [关键修正 2]: 处理嵌套的 table_content
                table_content = entry.get('table_content', {})

                # 提取数据
                table_captions.append(table_content.get('title', ''))
                tables.append(table_content.get('texts', []))

                # 处理 QA 部分
                answers.append('|'.join([str(i) for i in qa.get('answer', [])]))
                querys.append(qa.get('question', ''))
                table_paths.append(table_path)

            except FileNotFoundError:
                # 遇到缺失文件时的处理：填入空值以保持对齐
                # print(f"  [提示] 找不到表格: {table_filename} (这是预期的，如果您没上传所有文件)")
                table_captions.append('')
                tables.append([])
                answers.append('|'.join([str(i) for i in qa.get('answer', [])]))
                querys.append(qa.get('question', ''))
                table_paths.append(table_path)
            except Exception as e:
                print(f"  [错误] 读取 {table_path} 失败: {e}")
                # 发生错误也要填空值，防止列表长度不一致
                table_captions.append('')
                tables.append([])
                answers.append('')
                querys.append('')
                table_paths.append(table_path)

    # if args.dataset in ('hitab', 'Hitab'):
    #     qas = []
    #     with open(args.qa_path, "r+", encoding='utf-8') as f:
    #         for item in jsonlines.Reader(f):
    #             qas.append(item)
    #     qas = qas[args.start:args.end]
    #     print("qas:", qas)
    #
    #     for qa in qas:
    #         table_path = args.table_folder + qa['table_id'] + '.json'
    #         with open(table_path, "r+", encoding='utf-8') as f:
    #             table = json.load(f)
    #         table_captions.append(table['title'])
    #         answers.append('|'.join([str(i) for i in qa['answer']]))
    #         querys.append(qa['question'])
    #         table_paths.append(table_path)
    #         tables.append(table['texts'])
    #     # print("querys,answers,table_captions,tables,table_paths:", querys, answers, table_captions, tables, table_paths)
    #     # exit(0)

    elif args.dataset in ('AIT-QA', 'ait-qa'):
        with open(args.qa_path, 'r', encoding='utf-8') as f:
            qas = json.load(f)
        qas = qas[args.start:]
        # print("Number of QA items:", len(qas))
        # exit(0)
        for qa in qas:
            tables.append(qa['table'])
            answers.append('|'.join([str(i) for i in qa['answers']]))
            querys.append(qa['question'])
            table_captions.append('')
            table_paths.append(qa)
    return querys, answers, table_captions, tables, table_paths


def main():
    args = augments()

    model, dense_retriever = load_model(args)
    querys, answers, table_captions, tables, table_paths = load_data(args)

    total_num, EM, LLM_EVAL = 0, 0, 0
    for idx, (query, answer, caption, table, table_path) in enumerate(
            zip(querys, answers, table_captions, tables, table_paths), start=1):
        # for query,answer,caption,table,table_path in zip(querys, answers, table_captions, tables, table_paths):
        #     print(f"Processing {args.dataset} item {idx} / {len(querys)} ...")
        idx += args.start
        print("\n" + "=" * 80)
        print(f"🚀  Processing Item {idx} / {len(querys)}")
        print(f"📄  Dataset: {args.dataset}")
        print("=" * 80 + "\n")
        print(f"🤔 Query: {query}  ✅ Answers: {answer}")
        print(f"🤔 table_captions: {caption}")
        print(f"🤔 tables: {table}")
        # tables 是不需要的
        unsafe = False
        error = 3
        graph_retriever = GraphRetriever(table_path, model, dense_retriever, args.dataset, table_cation=caption)
        graph_reasoner = GraphReasoner(args, model, query, table, caption, graph_retriever, args.dataset)

        output = graph_reasoner.iterative_reasoning()

        print('模型回答为', output, '答案为', answer)
        total_num += 1
        EM += eval_ex_match(output, answer)

        LLM_EVAL += LLM_eval(model, query, output, answer)
        print("total_num:", total_num)
        print("EM:", EM)
        print("LLM_EVAL:", LLM_EVAL)
    print('EM:', EM / total_num)
    print('LLM EVAL:', LLM_EVAL / total_num)


if __name__ == '__main__':
    main()