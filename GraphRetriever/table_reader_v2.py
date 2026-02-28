import json
import os
import copy
import jsonlines
import xlrd
import pandas as pd
import csv

def im_tqa_excelReader(file):
    # table_list = []
    # for file in os.listdir(excel_folder):
    file_name = os.path.splitext(file)[0]
    # 打开Excel
    wb = xlrd.open_workbook(file)
    sheets = wb.sheet_names()
    assert len(sheets) == 1

    sheet = wb.sheet_by_name(sheets[0])
    # 获取总行数
    rows_num = sheet.nrows
    # 获取总列数
    cols_num = sheet.ncols

    merged_cells = sheet.merged_cells

    dealed_rows = []
    rows = []
    for ri in range(rows_num):
        row_cells = sheet.row_values(ri)
        rows.append(sheet.row_values(ri))
        for rlo, rhi, clo, chi in merged_cells:
            # 判断行下标是否在合并单元格范围内
            if ri in range(rlo, rhi) and chi > clo + 1:
                for coli in range(clo, chi):
                    row_cells[coli] = sheet.cell_value(rlo, clo)
            # 判断行下标是否在合并单元格范围内
            if ri in range(rlo, rhi) and rhi > rlo + 1:
                for coli in range(clo, chi):
                    row_cells[coli] = sheet.cell_value(rlo, clo)
        # row_cells = ','.join([repr(i) for i in row_cells if i])
        dealed_rows.append(row_cells)
    dealed_cols = []
    cols = []
    for ci in range(cols_num):
        col_cells = sheet.col_values(ci)
        cols.append(sheet.col_values(ci))
        for rlo, rhi, clo, chi in merged_cells:
            # 判断行下标是否在合并单元格范围内
            if ci in range(clo, chi) and rhi > rlo + 1:
                for rowi in range(rlo, rhi):
                    col_cells[rowi] = sheet.cell_value(rlo, clo)

            if ci in range(clo, chi) and chi > clo + 1:
                for rowi in range(rlo, rhi):
                    col_cells[rowi] = sheet.cell_value(rlo, clo)
        # col_cells = ','.join([repr(i) for i in col_cells if i])
        dealed_cols.append(col_cells)

        # table_list = [{file_name :{ 'rows':rows, 'cols':cols}}]

    return dealed_rows,dealed_cols,rows,cols,merged_cells

# def hitab_table_converter(table_path):
#     with open(table_path) as f:
#         table = json.load(f)
#     merged_cells = []
#     table['texts'] = [[c.lower() for c in r ] for r in table['texts'] ]
#     table_text = copy.deepcopy(table['texts'])
#     for merged_cell in table['merged_regions']:
#         rlo,rhi,clo,chi = merged_cell['first_row'],merged_cell['last_row'],merged_cell['first_column'],merged_cell['last_column']
#         merged_r, merged_c = rhi + 1, chi+1
#         if rhi >= len(table_text):
#             merged_r = len(table_text)
#         if chi >= len(table_text[0]):
#             merged_c = len(table_text[0])
#         merged_cells.append((rlo, merged_r, clo, merged_c))
#
#         for r in range(rlo,rhi+1):
#             for c in range(clo,chi+1):
#                 try:
#                     table_text[r][c] = table_text[rlo][clo]
#                 except IndexError:
#                     print(table_path,len(table_text),len(table_text[0]),r,c,'数据集原始索引有问题')
#                     continue
#     cols = []
#     dealed_cols = []
#     for j in range(len(table['texts'][0])):
#         temp = []
#         dealed_temp = []
#         for i in range(len(table['texts'])):
#             temp.append(table['texts'][i][j])
#         cols.append(temp)
#         for i in range(len(table_text)):
#             dealed_temp.append(table_text[i][j])
#         dealed_cols.append(dealed_temp)
#     return table_text,dealed_cols,table['texts'],cols,merged_cells

def hitab_table_converter(table_path):
    # 1. 读取 JSON 文件
    with open(table_path, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    # [修正点 1] 处理列表包裹: 如果最外层是 list，取第一个元素
    if isinstance(raw_data, list):
        entry = raw_data[0]
    else:
        entry = raw_data

    # [修正点 2] 提取 table_content: 核心数据(texts, merged_regions)都在这里面
    table = entry.get('table_content', {})

    # [防御性处理] 如果没有 texts，给一个空列表，防止后面报错
    if 'texts' not in table:
        table['texts'] = []

    merged_cells = []

    # 2. 将所有单元格转为小写 (原逻辑保持不变)
    # 注意：这里 raw_rows (即 table['texts']) 也会被转为小写，这是符合预期的
    table['texts'] = [[str(c).lower() for c in r] for r in table['texts']]

    # 创建副本用于填充操作，保留 table['texts'] 作为原始参照
    table_text = copy.deepcopy(table['texts'])

    # 3. 处理合并单元格 (原逻辑保持不变，但加入了防御性 get)
    # 注意：merged_regions 也在 table_content (即现在的 table变量) 里
    merged_regions = table.get('merged_regions', [])

    for merged_cell in merged_regions:
        rlo, rhi, clo, chi = merged_cell['first_row'], merged_cell['last_row'], merged_cell['first_column'], \
                             merged_cell['last_column']

        # 计算 GraphRetriever 所需的区间 (右边界 +1)
        merged_r, merged_c = rhi + 1, chi + 1

        if rhi >= len(table_text):
            merged_r = len(table_text)
        if chi >= len(table_text[0]):
            merged_c = len(table_text[0])

        merged_cells.append((rlo, merged_r, clo, merged_c))

        # 执行填充 (Fill-Down)：将区域内的空值替换为左上角的值
        for r in range(rlo, rhi + 1):
            for c in range(clo, chi + 1):
                try:
                    table_text[r][c] = table_text[rlo][clo]
                except IndexError:
                    print(table_path, len(table_text), len(table_text[0]), r, c, '数据集原始索引有问题')
                    continue

    # 4. 生成列数据 (Transposing)
    cols = []
    dealed_cols = []

    # 防止空表格导致 IndexError
    if len(table['texts']) > 0:
        # 生成原始列
        for j in range(len(table['texts'][0])):
            temp = []
            for i in range(len(table['texts'])):
                temp.append(table['texts'][i][j])
            cols.append(temp)

        # 生成填充后的列
        for j in range(len(table_text[0])):
            dealed_temp = []
            for i in range(len(table_text)):
                dealed_temp.append(table_text[i][j])
            dealed_cols.append(dealed_temp)

    # 返回值说明：
    # 1. table_text    -> self.dealed_rows (填充后的完整表格，LLM主要看这个)
    # 2. dealed_cols   -> self.dealed_cols (填充后的列数据)
    # 3. table['texts']-> self.rows (原始含空值的表格，用于定位引用)
    # 4. cols          -> self.cols (原始列数据)
    # 5. merged_cells  -> self.merged_cells (合并区域坐标，用于图构建)
    return table_text, dealed_cols, table['texts'], cols, merged_cells


def crt_qa_table_converter(table_path):
    table = pd.read_csv(table_path,delimiter='#')
    table_list = []
    row_index = table.keys().to_list()
    table_list.append(row_index)
    for row in table.iterrows():
        index,col = row
        col = col.to_list()

        table_list.append(col)
    cols = []
    for j in range(len(table_list[0])):
        temp = []
        for i in range(len(table_list)):
            temp.append(table_list[i][j])
        cols.append(temp)

    return table_list,cols,table_list,cols,[]

def wtq_table_converter(table_path):
    table_list = []
    with open(table_path) as f:
        max_row_length = 0
        for row in csv.reader(f):
            table_list.append(row)
            if len(row) > max_row_length:
                max_row_length = len(row)
    table_list = [row+['']*(max_row_length-len(row)) for row in table_list]

    cols = []
    for j in range(len(table_list[0])):
        temp = []
        for i in range(len(table_list)):
            temp.append(table_list[i][j])
        cols.append(temp)

    return table_list,cols,table_list,cols,[]

def im_tqa_load_table(table_path):
    table_id_dict = {}
    with open(table_path, "r+",encoding='utf-8') as f:
        tables = json.load(f)
    for table in tables:
        cell_ID_matrix = table['cell_ID_matrix']
        english_cell_value_list = []
        for i in cell_ID_matrix:
            temp = []
            for j in i:
                # temp.append(table['chinese_cell_value_list'][j])
                temp.append(table['english_cell_value_list'][j])

            english_cell_value_list.append(temp)
        table['organized_english_cell_value_list'] = english_cell_value_list
        table_id_dict[table['table_id']] = table
    return table_id_dict
def im_tqa_tableId2Answer(id_list, table):
    content_dict = {}
    # row_id = id // len(table[0])
    # col_id = id % len(table[0])
    # content = table[row_id][col_id]
    for r in range(len(table['cell_ID_matrix'])):
        for c in range(len(table['cell_ID_matrix'][r])):
            for id in id_list:
                if table['cell_ID_matrix'][r][c] == id :
                    # content_dict[id] = table['organized_chinese_cell_value_list'][r][c]
                    content_dict[id] = table['organized_english_cell_value_list'][r][c]
    return list(content_dict.values())

def im_tqa_tableId2Content(table):

    table_list = table['organized_english_cell_value_list']
    cols = []
    for j in range(len(table_list[0])):
        temp = []
        for i in range(len(table_list)):
            temp.append(table_list[i][j])
        cols.append(temp)
    table_path = '/public/mm24/datasets/IM-TQA/data/Excel_tables/' + table['file_name'] + '.xlsx'
    # table_path = '/data/qianlong_data/Code/Document_understanding/TU/Datsets/IM-TQA/data/Excel_tables/' + table['file_name'] + '.xlsx'
    wb = xlrd.open_workbook(table_path)
    sheets = wb.sheet_names()
    sheet = wb.sheet_by_name(sheets[0])
    merged_cells = sheet.merged_cells

    return table_list, cols, table_list, cols, merged_cells


'''
这个函数的功能非常专一和明确，它是一个数据格式转换器。
它的核心作用是接收一个以“行”为单位组织的表格，然后将其转换（或者说“转置”）成一个以“列”为单位组织的表格。

可以把它想象成一个文书助理 👨‍💼，你给他一张横着写的花名册，他会帮你重新抄写一份竖着写的版本，
方便你按不同的维度（比如按“部门”而不是按“姓名”）来查看。
'''

def ait_qa_converter_explain(qa):
    # 1. 从输入的 qa 字典中，提取出名为 'table' 的二维列表
    table = qa['table']
    # 2. 初始化一个空列表 cols，准备用来存放转换后的“列”数据
    cols = []
    # 3. 外层循环：遍历每一“列”的索引。
    # len(table[0]) 获取的是第一行的长度，也就是表格的总列数。
    for j in range(len(table[0])):
        # 4. 对于即将开始处理的每一列，都新建一个临时的空列表 temp
        temp = []
        # 5. 内层循环：遍历每一“行”的索引。
        # len(table) 获取的是表格的总行数。
        for i in range(len(table)):
            # 6. 核心操作：从第 i 行中，取出第 j 个元素 (table[i][j])，
            # 并将其添加到 temp 列表中。
            temp.append(table[i][j])

        # 7. 当内层循环结束后，temp 列表就完整地包含了一整列的数据。
        # 将这一列添加到 cols 列表中。
        cols.append(temp)

    # 8. 返回一个包含5个元素的元组
    return table, cols, table, cols, []


def ait_qa_converter(qa):
    table = qa['table']
    cols = []
    for j in range(len(table[0])):
        temp = []
        for i in range(len(table)):
            temp.append(table[i][j])
        cols.append(temp)
    return table, cols, table, cols, []


def TableJsonReader(json_path,dataset='aitqa'):

    if dataset == 'hitab':
        table_list = []
        for file in os.listdir(json_path):
            file_name = os.path.splitext(file)[0]
            with open(json_path + file,'r') as f:
                table_json = json.load(f)
            table_texts = table_json['texts']
            if len(table_json['merged_regions']) > 0:
                for merge_cell in table_json['merged_regions']:
                    first_row = merge_cell['first_row']
                    last_row = merge_cell['last_row']
                    first_column = merge_cell['first_column']
                    last_column = merge_cell['last_column']
                    for row_index in range(first_row,last_row+1):
                        for col_index in range(first_column,last_column+1):
                            table_texts[row_index][col_index] = table_texts[first_row][first_column]

            col_max_depth = 0
            for item in table_texts:
                if len(item) > col_max_depth:
                    col_max_depth = len(item)
            cols = []
            for j in range(col_max_depth):
                col = []
                for i in range(len(table_texts)):
                    col.append(table_texts[i][j])
                cols.append(col)

            table_list.append({file_name :{ 'rows':table_texts, 'cols':cols}})


    elif dataset == 'aitqa':
        with open(json_path,'r',encoding='utf-8') as f:
            tables_list = [json.loads(line) for line in f ]
        table_list = []
        for table in tables_list:

            table_matrix = []
            col_max_depth = 0
            for item in table['column_header']:
                if len(item) > col_max_depth:
                    col_max_depth = len(item)
            row_max_depth = 0
            for item in table['row_header']:
                if len(item) > row_max_depth:
                    row_max_depth = len(item)

            for k in range(col_max_depth):
                if len(table['row_header']) > 0:
                    temp = ['']*row_max_depth
                else:
                    temp = []
                for c_h in table['column_header']:
                    if len(c_h) > k:
                        temp.append(c_h[k])
                table_matrix.append(temp)

            for i in range(len(table['data'])):
                if len(table['row_header']) > 0:
                    temp = table['row_header'][i] + table['data'][i]
                else:
                    temp = table['data'][i]
                table_matrix.append(temp)

            cols = []
            for k in range(row_max_depth):
                col = ['']*col_max_depth
                for i in range(len(table['row_header'])):
                    r = table['row_header'][i]
                    if len(r) > k:
                        col.append(r[k])
                    else:
                        col.append('')
                cols.append(col)
            for j in range(len(table['column_header'])):
                col = []
                col.append(''.join(table['column_header'][j]))
                for i in range(len(table['data'])):
                    r = table['data'][i]
                    col.append(r[j])
                cols.append(col)

            table_list.append({table['id'] :{ 'rows':table_matrix, 'cols':cols}})
    return table_list




if __name__ == '__main__':
    # json_path = '/public/mm24/datasets/CRT-QA/CRT-QA/all_csv/1-1921-1.html.csv'
    # table_list,cols,table_list,cols,_ = crt_qa_table_converter(json_path)
    # print(table_list)
    # print(cols)
    qa_path = '/public/mm24/datasets/WikiTableQuestions/pristine-unseen-tables.tsv'
    wtq_qas = pd.read_csv(qa_path, sep='\t')

    for temp_qa in wtq_qas.iterrows():
        index, qa = temp_qa
        qa = qa.to_list()
        query = qa[1]
        id = qa[0]
        table_path =  qa[2]
        answer = qa[3]
        print(id,table_path,answer)

