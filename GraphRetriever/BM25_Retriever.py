import jieba
from GraphRetriever.rank_bm25 import BM25Okapi
from nltk.stem.snowball import SnowballStemmer


def BM25_retriever(corpus, query, topk=3, return_scores=True):


    tokenized_corpus =[jieba.lcut(doc) for doc in corpus]

    bm25 = BM25Okapi(tokenized_corpus)

    tokenized_query = jieba.lcut(query)
    topk_result, match_cell_id = bm25.get_top_n(tokenized_query, corpus, n=topk)

    if return_scores:
        scores = bm25.get_scores(tokenized_query)
        scores = [scores[i] for i in match_cell_id.tolist()]
        return  topk_result,match_cell_id.tolist(),scores

    return topk_result,match_cell_id.tolist()



'''
这个函数的名字 EM_retriever 代表 "Exact Match Retriever"，即精确匹配检索器。
它的本质是一个相对简单的、基于关键词的搜索引擎。
它的任务是在一个语料库（corpus，这里指所有单元格内容的列表）中，
找出与用户查询（query）在文本上完全匹配或包含的条目。
它就是我们之前讨论的稀疏检索 (Sparse Retrieval) 🕵️‍♂️ 的具体实现。
'''


def EM_retriever_explain(corpus, query, isEM=False, topk=3):
    '''
        1. 预处理：文本标准化 (Stemming)
        在进行任何比较之前，代码做的第一件事是标准化文本。
        这可以防止因为大小写或单词形态不同（如 "run" vs "running"）而导致的匹配失败。
        SnowballStemmer("english"): "词干提取" (Stemming) 是一种文本处理技术，它会将单词简化为它们的“词干”或“词根”形式。例如：
        "running", "runs", "ran" → "run"
        "computers", "computing" → "comput"
        "easily", "easier" → "easili" 这样做的好处是，即使用户查询用的是 "running"，也能成功匹配到内容为 "run" 的单元格。
        .lower(): 将所有字母转为小写，确保 "Apple" 和 "apple" 可以被视为相同。
        query_stem 和 corpus_stem: 经过这几步处理，我们得到了两个处理过的、标准化的文本列表，为后续的精确比较做好了准备。
    '''

    result = {}
    # 1. 初始化一个“词干提取器”
    snowball_stemmer = SnowballStemmer("english")
    # 2. 处理用户的查询语句
    # 将查询分割成单词，对每个单词提取词干，并转为小写，最后再拼接回来
    query_stem = ' '.join([snowball_stemmer.stem(item).lower() for item in query.split(' ')])
    # 3. 用同样的方式处理整个语料库（所有单元格）
    corpus_stem = []
    for item in corpus:
        temp = []
        for i in item.split(' '):
            temp.append(snowball_stemmer.stem(i).lower())
        corpus_stem.append(' '.join(temp))

    '''
    2. 核心逻辑：多策略匹配
    接下来是函数的核心，它在一个循环中遍历所有（处理过的）单元格，并使用一套有优先级的匹配规则来寻找匹配项。
    '''
    # 遍历每一个处理过的单元格
    for i in range(len(corpus_stem)):
        cell = corpus_stem[i]
        # 策略一：当查询只有一个词时 (例如 query="apple")
        if len(query_stem.split(' ')) == 1:
            # 要求单元格内容必须与这个词完全相等
            if cell == query_stem:
                result[i] = corpus[i]
        # 策略二：当单元格只有一个词时 (例如 cell="apple")
        elif len(cell.split(' ')) == 1:
            # 要求这个词必须出现在查询中 (例如 query="which apple...")
            if cell in query_stem.split(' '):
                result[i] = corpus[i]
        # 策略三：对于多词对多词的情况 (最常见)
        elif cell in query_stem or query_stem in cell:
            # 只要一个字符串是另一个的子串，就视为匹配
            # 例如 cell="apple price" in query="what is the apple price" -> 匹配
            # 或者 query="apple" in cell="apple price" -> 匹配
            result[i] = corpus[i]
    '''
    result = {}: 使用一个字典来存储结果。
    键 i 是单元格在原始列表中的索引，值 corpus[i] 是单元格的原始文本（未经处理的）。这样做既能记录匹配项，又能保留其原始位置和内容。
    
    匹配策略的优先级: 这个 if/elif/elif 结构是有顺序的。
    它会优先尝试最严格的匹配（单对单全等），然后逐步放宽条件，这有助于提高匹配的准确性。
    '''

    '''
    3. 返回值
    最后，函数将收集到的结果整理成固定的格式并返回。
    list(result.values()): 返回所有匹配到的单元格的原始内容列表。
    list(result.keys()): 返回这些单元格对应的原始索引（ID）列表。
    None: 返回一个 None 值。这通常是一个占位符，因为更复杂的检索器（比如 dense_retriever）可能会在这个位置返回一个“置信度得分”列表。
    为了保持API接口的统一，即使 EM_retriever 没有得分，它也会返回一个 None 来占据这个位置。
    总结 🎯
    EM_retriever 是一个高效、直接但“智商”不高的检索器。
        优点:
            速度快：纯文本操作，没有复杂的计算。
            精准：对于关键词明确的查询，能给出非常准确的结果。
        缺点:
            死板：它无法理解语义。如果你搜“笔记本”，它绝对找不到内容为“手提电脑”的单元格。
            过于宽泛: in 操作符可能会导致一些意想不到的匹配（例如，搜 "art" 可能会匹配到 "start"）。
    它在整个系统中的角色就像一个快速反应部队，专门用来处理那些最简单、最直接的查询，或者作为其他更智能检索器的第一道防线。
    '''

    return list(result.values()),list(result.keys()),None


def EM_retriever(corpus, query, isEM=False,topk=3):
    result = {}
    snowball_stemmer = SnowballStemmer("english")

    query_stem = ' '.join([snowball_stemmer.stem(item).lower() for item  in query.split(' ')])
    corpus_stem = []
    for item in corpus:
        temp = []
        for i in item.split(' '):
            temp.append(snowball_stemmer.stem(i).lower())
        corpus_stem.append(' '.join(temp))
    for i in range(len(corpus_stem)):
        cell = corpus_stem[i]
        if len(query_stem.split(' ')) == 1:
            if cell == query_stem:
                result[i] = corpus[i]
        elif len(cell.split(' ')) == 1:
            if cell in query_stem.split(' ') :
                result[i] = corpus[i]
        elif cell in query_stem or query_stem in cell :
                result[i] = corpus[i]
    return list(result.values()),list(result.keys()),None

