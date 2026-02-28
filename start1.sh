#CUDA_VISIBLE_DEVICES=1 python main1.py --model Qwen/Qwen/Qwen3-4B \
#CUDA_VISIBLE_DEVICES=0 python main1.py --model gemini \
#CUDA_VISIBLE_DEVICES=1 python main1.py --model Qwen/Qwen/Qwen2.5-7B-Instruct \
#CUDA_VISIBLE_DEVICES=7 python main1.py --model Meta-Llama-3-8B-instruct \
CUDA_VISIBLE_DEVICES=7 python main1.py --model Qwen/Qwen/Qwen2.5-14B-Instruct \
--base_url http://127.0.0.1:7777/v1/ \
--dataset ait-qa \
--qa_path ./dataset/AIT-QA/aitqa_clean_questions.json \
--table_folder ./dataset/hitab/raw/ \
--embedder_path thenlper/gte-base \
--embed_cache_dir ./dataset/hitab/ \
--temperature 0.0 \
--max_iteration_depth 4 \
--seed 42 \
--start 0 \
--end 11 \
--enable_structure_search False \
--enable_semantic_search True \
--enable_action_reflection False \
--enable_answer_reflection False \

#--enable_structure_search True \
#--enable_semantic_search True \
#--enable_action_reflection False \
#--enable_answer_reflection False \
#--enable_structure_search True \
#--enable_semantic_search False \
#--enable_action_reflection True \
#--enable_answer_reflection True \







#--enable_structure_search False \
#--enable_semantic_search True \
#--enable_action_reflection False \
#--enable_answer_reflection False \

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
