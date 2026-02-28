## Prerequisites
- python 3.9
- CUDA 11.4
- openai
- google-generativeai
- torch
- faiss
- nltk
- jieba
- pandas
- tiktoken
- dashscope
torch需要2.1

## Usage
```bash
bash start.sh
```

The script `start.sh` includes several configurable parameters:
- `--model`: LLM for reasoning and evaluation.
- `--base_url`: We deployed Qwen2 using [vllm](https://qwen.readthedocs.io/zh-cn/latest/deployment/vllm.html#openai-compatible-api-service), which can be accessed via an OpenAI-compatible API. Experiments with Gemini 1.5 can be performed without setting this parameter.
- `--dataset`: Name of the dataset (choose from [hitab,ait-qa]).
- `--qa_path`: The path of the Test QA pair.
- `--table_folder`: Paths for tables (Only for hitab).
- `--embedder_path`: Path of dense encoder.
- `--embed_cache_dir`: Path to the table embedding storage.
- `--temperature`: Temperature to reasoning and evaluation.
- `--max_iteration_depth`: Maximum number of iterations.
- `--seed`: Seed to reasoning and evaluation.

Given a complex table in a document, we cannot definitively determine the location of headers beforehand. In this case, our experiments follows this real-world setting and removes the annotated table header information from the both datasets. For AIT-QA, we deleted tables that could not eliminate the effects of known headers, and the deleted tables are in `dataset/AIT-QA/aitqa_clean_tables.json`.
