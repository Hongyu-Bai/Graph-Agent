import re
import string
import time
import unicodedata

import re
import ast

def remove_quotes(s):
    s = s.strip().strip('\n').strip().strip('\n').strip('(').strip(')').strip('（').strip('）')
    if s.startswith(("'", '"','‘','’','“','”')):
        s = s[1:]
    if s.endswith(("'", '"','‘','’','“','”')):
        s = s[:-1]
    return s

# ================= 辅助函数 =================

def normalize_text(text):
    """文本标准化：转小写、去引号、去逗号、合并空格"""
    if not isinstance(text, str):
        text = str(text)

    text = text.lower().strip()
    text = re.sub(r"^['\"]+|['\"]+$", "", text)  # 去引号
    text = text.replace(",", "")  # 去逗号 (保护 1,000)
    text = re.sub(r"\s+", " ", text)  # 合并空格
    if text.endswith("."):
        text = text[:-1].strip()
    return text


def parse_number(text):
    """解析数字，支持去掉 % $ 等符号"""
    try:
        # 去掉 % $ , 等干扰字符
        clean = text.replace(",", "").replace("%", "").replace("$", "").strip()
        return float(clean)
    except ValueError:
        return None


def get_decimal_places(text):
    """获取小数位数，用于动态精度判断"""
    if "." not in text:
        return 0
    return len(text.strip().split(".")[-1])


def check_numeric_match(g_str, p_str):
    """
    增强版数值匹配：支持 0.01 误差 + 动态四舍五入
    """
    g_num = parse_number(g_str)
    p_num = parse_number(p_str)

    if g_num is None or p_num is None:
        return False

    # 1. 绝对误差匹配 (原逻辑)
    if abs(g_num - p_num) < 0.01:
        return True

    # 2. 动态精度匹配 (解决 53.06% vs 53.1 和 2.54 vs 2.538...)
    # 逻辑：取两者中“较粗”的精度进行四舍五入
    # 例如：53.1 (1位) vs 53.06 (2位) -> 都 round 到 1 位比较
    g_clean_str = g_str.replace("%", "").replace("$", "").replace(",", "").strip()
    p_clean_str = p_str.replace("%", "").replace("$", "").replace(",", "").strip()

    min_places = min(get_decimal_places(g_clean_str), get_decimal_places(p_clean_str))

    if round(g_num, min_places) == round(p_num, min_places):
        return True

    return False


def split_answer(text):
    """拆分函数 (只认竖线)"""
    text = str(text)
    if '|' in text:
        return [x.strip() for x in text.split('|')]
    return [text.strip()]


def flatten_and_split(data):
    """递归解析列表和字符串"""
    if isinstance(data, list):
        result = []
        for item in data:
            result.extend(flatten_and_split(item))
        return result

    text = str(data).strip()
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return flatten_and_split(parsed)
        except:
            pass
    return split_answer(text)


# ================= 核心评估函数 =================

def eval_ex_match(pred, gold_result):
    # 1. 解析与拆分
    gold_items = flatten_and_split(gold_result)
    pred_items = flatten_and_split(pred)

    # 2. 归一化
    gold_norm = [normalize_text(x) for x in gold_items if x.strip()]
    pred_norm = [normalize_text(x) for x in pred_items if x.strip()]

    # 3. 逐元素灵活匹配 (子集匹配逻辑)
    # 逻辑：只要 Gold 中的每一个元素，都能在 Pred 中找到对应项（支持数值模糊匹配），就算对。
    # 这解决了 "10.4|2.6" 包含 "10.4" 的情况

    matched_count = 0
    for g_item in gold_norm:
        is_item_matched = False
        for p_item in pred_norm:
            # A. 字符串完全相等
            if g_item == p_item:
                is_item_matched = True
            # B. 数值灵活相等 (处理 53.06% vs 53.1)
            elif check_numeric_match(g_item, p_item):
                is_item_matched = True
            # C. 极简字符相等
            else:
                g_pure = re.sub(r"[^a-z0-9]", "", g_item)
                p_pure = re.sub(r"[^a-z0-9]", "", p_item)
                if g_pure and p_pure and g_pure == p_pure:
                    is_item_matched = True

            if is_item_matched:
                break  # 找到了就停止当前 Gold 元素的搜索

        if is_item_matched:
            matched_count += 1

    # 如果 Gold 中的所有元素都找到了归宿，则 Pass
    if matched_count == len(gold_norm):
        return True

    return False

prompt_template = """Instruction: You are CompareGPT, a machine to verify the correctness of predictions. Answer with only yes/no.

You are given a question, the corresponding ground-truth answer and a prediction from a model. Compare the "Ground-truth Answer" and the "Prediction" to determine whether the prediction correctly answers the question. 
All information in the Ground-truth Answer must be present in the Prediction, including numbers and dates. 
You must answer "no" if there are any specific details in the Ground-truth Answer that are not mentioned in the Prediction. 
There should be no contradicting statements in the Prediction. The Prediction may contain extra information. If the Prediction states something as a possibility, treat it as a definitive answer.

Question: {question}
Ground-truth Answer: {ground_truth}
Prediction:  {response}

CompareGPT response:"""

def LLM_eval(model,query,response,answer):
    pred = remove_quotes(response.lower())
    gold_result = str(answer).lower()
    compare_1 = pred.replace(".", "").replace(",", "").replace("%", "")
    if len(compare_1) == 0:
        compare_1 = " "
    compare_2 = gold_result.replace(".", "").replace(",", "").replace("%", "")
    if len(compare_2) == 0:
        compare_2 = " "
    if compare_1[0] == "-":
        compare_1 = compare_1[1:]
    if compare_2[0] == "-":
        compare_2 = compare_2[1:]
    if (
            compare_1.isdigit() == True
            and compare_2.isdigit() == True
            and pred.count(".") < 2
            and gold_result != "-"
    ):
        if pred[-1] == ".":
            pred = pred[0: len(pred) - 1]
        gold_result = gold_result.replace(",", "").replace("%", "")
        if gold_result[-1] == '.':
            gold_result = gold_result[:-1]
        pred = pred.replace(",", "").replace("%", "")
        pred = abs(float(pred))
        gold_result = abs(float(gold_result))
        if abs(pred - gold_result) < 0.01:
            return 1  # 统一返回 1
        else:
            return 0  # 统一返回 0
        # if abs(pred - gold_result) < 0.01:
        #     return True,'',''
        # else:
        #     return False,'',''

    if '|' in answer:
        # gold_result = [span.strip() for span in gold_result.split('|')]
        answer = answer.replace('|', ', ')
    answer = answer.lower()
    response = response.lower()

    prompt = prompt_template.replace('{question}',query).replace('{ground_truth}',answer).replace('{response}',response)

    # res = LLM_generate(
    #     prompt,
    #     response_mime_type="application/json" if 'gemini' in model.model_name else {"type": "json_schema"}
    # )

    res = model.generate(prompt)
    time.sleep(1.0)

    res = res.lower().strip().strip('\n')
    # print(query,'###',answer,'###',response,'###',res)
    if 'yes' in res:
        return 1
    else:
        return 0
