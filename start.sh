#CUDA_VISIBLE_DEVICES=0 python main.py --model Qwen/Qwen/Qwen3-4B \
#CUDA_VISIBLE_DEVICES=0 python main.py --model Llama/LLM-Research/Meta-Llama-3.1-8B \
#CUDA_VISIBLE_DEVICES=0 python main.py --model Qwen/Qwen/Qwen2.5-3B-Instruct \
CUDA_VISIBLE_DEVICES=6 python main.py --model Meta-Llama-3-8B-instruct \
--reasoning_model_path gemini-2.5-flash-preview-09-2025 \
--base_url http://127.0.0.1:7777/v1/ \
--dataset ait-qa \
--qa_path ./dataset/AIT-QA/aitqa_clean_questions.json \
--table_folder ./dataset/hitab/raw/ \
--embedder_path thenlper/gte-base \
--embed_cache_dir ./dataset/hitab/ \
--temperature 0.0 \
--max_iteration_depth 4 \
--seed 42 \
--start 43 \
--end 158


#CUDA_VISIBLE_DEVICES=0 python main.py --model gemini \
#--base_url http://127.0.0.1:7777/v1/ \
#--dataset hitab \
#--qa_path dataset/hitab/test_samples.jsonl \
#--table_folder dataset/hitab/raw/ \
#--embedder_path thenlper/gte-base \
#--embed_cache_dir dataset/hitab/ \
#--temperature 0.0 \
#--max_iteration_depth 4 \
#--seed 42 \
#--start 0 \
#--end 3
