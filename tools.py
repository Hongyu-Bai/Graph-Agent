import logging
from logging.handlers import TimedRotatingFileHandler
import pandas as pd
import os
import json
import logging
import re
from typing import Any, Optional, Tuple

logger = logging.getLogger(__name__)

# ---- 工具：去掉 ``` 或 ```json 围栏，并从杂糅文本里取首个可解析 JSON ----

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

def _unfence(text: str) -> str:
    if not text:
        return text
    m = _CODE_FENCE_RE.search(text)
    return (m.group(1).strip() if m else text.strip())

def _first_json_slice(text: str) -> Optional[str]:
    if not text:
        return None
    m = re.search(r"[\[{]", text)
    if not m:
        return None
    start = m.start()

    # 优先尝试看起来完整的边界
    cand = []
    rb = text.rfind("]")
    if rb > start:
        cand.append(rb + 1)
    rb2 = text.rfind("}")
    if rb2 > start:
        cand.append(rb2 + 1)

    for end in sorted(cand):
        chunk = text[start:end].strip()
        try:
            json.loads(chunk)
            return chunk
        except Exception:
            pass

    # 逐步收缩
    for end in range(len(text), start, -1):
        chunk = text[start:end].strip()
        if not chunk or chunk[-1] not in "]}":
            continue
        try:
            json.loads(chunk)
            return chunk
        except Exception:
            continue
    return None

# ---- 规则：只允许 case1 的 {}→[] 纠正；拒绝 case2 ----

def _is_action_object(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    fn = obj.get("Function")
    if not isinstance(fn, dict):
        return False
    if not isinstance(fn.get("function_name"), str):
        return False
    if "parameters" in fn and not isinstance(fn["parameters"], list):
        return False
    return True

def _is_action_list(obj: Any) -> bool:
    return isinstance(obj, list) and all(_is_action_object(x) for x in obj)

def _coerce_actions(parsed: Any) -> Optional[list]:
    # 允许：动作列表
    if _is_action_list(parsed):
        return parsed
    # 允许：单个动作对象（case1）→ 包成列表
    if _is_action_object(parsed):
        return [parsed]
    # 拒绝：其它字典（如 {"Corrected Action": [...] } 等，case2）
    return None

def _normalize_actions_text(text: Optional[str]) -> Optional[str]:
    """
    返回规范化后的 JSON 字符串（始终是 list 形态，如 '[{...}]'），失败返回 None
    """
    if not text:
        return None
    cleaned = _unfence(text)
    json_slice = _first_json_slice(cleaned)
    if json_slice is None:
        return None
    try:
        parsed = json.loads(json_slice)
    except Exception:
        return None
    coerced = _coerce_actions(parsed)
    if coerced is None:
        return None
    # 紧凑输出；如需缩进可加 indent=2
    return json.dumps(coerced, ensure_ascii=False)

def choose_action_text(refined_action_text: Optional[str],
                       original_action_text: Optional[str]) -> Tuple[str, str]:
    """
    兼容你原有流程：优先 refined（含 {}→[] 的 case1 修正、代码块、杂糅文本），
    失败就回退 original（也做同样规范化；若也失败，则按原样返回 original，标记 raw）。
    返回：(最终动作JSON字符串或原样文本, 来源标记)
    来源标记 ∈ {"refined", "original", "raw"}。
    """
    normalized_refined = _normalize_actions_text(refined_action_text)
    if normalized_refined:
        logger.info("✅ Action refined successfully")
        return normalized_refined, "refined"

    normalized_original = _normalize_actions_text(original_action_text)
    if normalized_original:
        logger.warning("⚠️ Refined action invalid, using original")
        return original_action_text, "original"

    logger.error("❌ Both refined and original actions invalid;  back to raw original")
    return original_action_text, "original"

# 日志
def logger_config(logging_name,logging_path):
    '''
    配置log
    :param log_path: 输出log路径
    :param logging_name: 记录中name，可随意
    :return:
    '''
    '''
    logger是日志对象，handler是流处理器，console是控制台输出（没有console也可以，将不会在控制台输出，会在日志文件中输出）
    '''
    # 获取logger对象,取名
    logger = logging.getLogger(logging_name)
    # 输出DEBUG及以上级别的信息，针对所有输出的第一层过滤
    logger.setLevel(level=logging.DEBUG)
    # 获取文件日志句柄并设置日志级别，第二层过滤
    # handler = logging.FileHandler(settings.LOG_PATH, encoding='UTF-8')
    handler = TimedRotatingFileHandler(filename=logging_path, when="D", interval=1, backupCount=7,encoding='utf-8')
    handler.setLevel(logging.INFO)
    # 生成并设置文件日志格式
    formatter = logging.Formatter("%(asctime)s %(pathname)s %(filename)s %(funcName)s %(lineno)s \
      %(levelname)s - %(message)s", "%Y-%m-%d %H:%M:%S")
    handler.setFormatter(formatter)
    # # console相当于控制台输出，handler文件输出。获取流句柄并设置日志级别，第二层过滤
    console = logging.StreamHandler()
    console.setLevel(logging.DEBUG)
    # 为logger对象添加句柄
    logger.addHandler(handler)
    logger.addHandler(console)
    return logger

def table2markdown(table_list):
    header = table_list[0]
    table_head = '| ' + ' | '.join(header) + ' |' + "\n"  # 拼接表头
    # 获取表格主体
    table_body = table_list[1:]
    new_table_body = []
    # 将每一个列表项转换为字符串
    for i in table_body:
        row = []
        for j in i:  # 对这一行的遍历
            row.append(str(j))  # 转换为字符串并加入row列表
        new_table_body.append(row)  # 再将row加入new_table_body
    # 拼接列表主体
    table_body = '\n'.join(['| ' + ' | '.join(i) + ' |' for i in new_table_body])
    # 制作列表分隔符
    table_split = '| --- ' * len(header) + ' |' + "\n"
    # 拼接成table变量
    table = table_head + table_split + table_body

    return table

'''
它将一个标准的二维列表（可以看作一个表格）转换成一种特定格式的字符串。
这样做的核心目的是为了让后续的大语言模型（LLM）能够更容易地阅读和理解表格的结构和内容。
'''
def table2Tuple(table):
    # 1. 初始化一个空列表，用来存放每一行转换后的结果
    cells = []
    # 2. 开始遍历表格的每一行
    for r in range(len(table)):
        # 对于每`一行，也初始化一个空列表
        row_tuple = []
        # 3. 在当前行内，遍历每一个单元格（每一列）
        for c in range(len(table[r])):
            # 4. 这是核心步骤：
            # 将单元格的坐标 (r, c) 和内容 (table[r][c])
            # 组合成一个 Python 元组 (tuple)
            # 例如：(0, 1, '产品名称')
            row_tuple.append((r,c,table[r][c]))

        # 5. 将一行内的所有元组转换成字符串，并用制表符 '\t' 分隔开
        # 例如："(0, 0, 'ID')\t(0, 1, '产品名称')"
        row_tuple = '\t'.join([str(i) for i in row_tuple])

        # 6. 将处理好的一整行字符串，添加到最初的 cells 列表中
        cells.append(row_tuple)

    # 7. 最后，将所有行用换行符 '\n' 连接起来，形成一个完整的多行字符串
    cells = '\n'.join(cells)

    # 8. 返回最终的字符串结果
    return str(cells)

# def table2Tuple(table):
#     cells = []
#     for r in range(len(table)):
#         row_tuple = []
#         for c in range(len(table[r])):
#             row_tuple.append((r,c,table[r][c]))
#         row_tuple = '\t'.join([str(i) for i in row_tuple])
#         cells.append(row_tuple)
#     cells = '\n'.join(cells)
#     return str(cells)


def mkdir(path):
    folder = os.path.exists(path)
    if not folder:  # 判断是否存在文件夹如果不存在则创建为文件夹
        os.makedirs(path)  # makedirs 创建文件时如果路径不存在会创建这个路径
    else:
        pass



