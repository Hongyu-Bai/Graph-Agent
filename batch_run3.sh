#!/bin/bash

# ================= 配置区域 =================
# 基础配置
BASE_URL="http://127.0.0.1:7777/v1/"
DATASET="hitab"
QA_PATH="dataset/hitab/test_samples.jsonl"
TABLE_FOLDER="dataset/hitab/raw/"
EMBEDDER="thenlper/gte-base"
CACHE_DIR="./dataset/hitab/"

# V3 特有参数开关
ENABLE_NAV_STATE="True"
ENABLE_HIER_REFLECT="True"
ENABLE_CONF_ARB="True"
ENABLE_EFF_OPT="True" # 开启效率优化通常需要 Router

# 阈值配置
CONF_THRESH=0.7
ARB_DELTA=0.2
RISK_THRESH=0.9
COV_THRESH=0.95
ALPHA_CONF=0.6

# 创建日志文件夹
mkdir -p logs

# ================= 定义运行函数 =================
run_task() {
    local GPU_ID=$1
    local LOG_FILE=$2
    local MODEL_NAME=$3
    local ROUTER_MODEL=$4  # <--- 这里改成了 Router Model
    local START_IDX=$5
    local END_IDX=$6

    echo "----------------------------------------------------------------"
    echo "Starting Task (V3 with Router):"
    echo "  GPU: $GPU_ID"
    echo "  Main Model: $MODEL_NAME"
    echo "  Router Model: $ROUTER_MODEL"
    echo "  Range: $START_IDX - $END_IDX"
    echo "  Log: logs/$LOG_FILE"
    echo "----------------------------------------------------------------"

    # 执行命令
    CUDA_VISIBLE_DEVICES=$GPU_ID python main3.py \
        --model "$MODEL_NAME" \
        --router_model_path "$ROUTER_MODEL" \
        --base_url "$BASE_URL" \
        --dataset "$DATASET" \
        --qa_path "$QA_PATH" \
        --table_folder "$TABLE_FOLDER" \
        --embedder_path "$EMBEDDER" \
        --embed_cache_dir "$CACHE_DIR" \
        --temperature 0.0 \
        --max_iteration_depth 4 \
        --seed 42 \
        --start "$START_IDX" \
        --end "$END_IDX" \
        --enable_navigation_state "$ENABLE_NAV_STATE" \
        --enable_hierarchical_reflection "$ENABLE_HIER_REFLECT" \
        --enable_confidence_arbitration "$ENABLE_CONF_ARB" \
        --enable_efficiency_optimization "$ENABLE_EFF_OPT" \
        --confidence_threshold $CONF_THRESH \
        --arbitration_delta $ARB_DELTA \
        --risk_threshold $RISK_THRESH \
        --coverage_threshold $COV_THRESH \
        --alpha_confidence $ALPHA_CONF \
        2>&1 | tee -a "logs/$LOG_FILE"

    echo "Task finished. Log saved to logs/$LOG_FILE"
    echo ""
}

# ================= 任务执行区域 =================
# 参数顺序: GPU | Log文件名 | 主模型(Generator) | Router模型 | Start | End

# 💡 提示: Router 模型通常用小模型 (如 gemini-flash, qwen-7b) 以节省开销

# --- 任务 1 ---
run_task \
    "0" \
    "output_hitab_v3_qwen3_14_router_1224_renew_state_contra.txt" \
    "Qwen/Qwen/Qwen3-14B" \
    "Qwen/Qwen/Qwen3-14B" \
    0 \
    20

# --- 任务 2 (示例: 本地模型) ---
# run_task \
#     "1" \
#     "v3_hitab_qwen_router_20_40.txt" \
#     "Qwen/Qwen2.5-14B-Instruct" \
#     "Qwen/Qwen2.5-7B-Instruct" \
#     20 \
#     40