import time
from openai import OpenAI
import openai
LLM_CALL_COUNT = 0

class ChatGPTTool(object):
    def __init__(self, args):
        self.API_SECRET_KEY = args.key
        self.BASE_URL = args.base_url
        self.model_name = args.model

        self.args = args

        if self.BASE_URL:
            self.client = OpenAI(api_key=self.API_SECRET_KEY, base_url=self.BASE_URL)
        else:
            self.client = OpenAI(api_key=self.API_SECRET_KEY)

    def generate(self, prompt, system_instruction='You are a helpful AI bot.', isrepeated=0.0, response_mime_type=None):
        import datetime

        global LLM_CALL_COUNT
        LLM_CALL_COUNT += 1
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")

        print("\n" + "#" * 90)
        print(f"[{timestamp}] 🚀 LLM CALL #{LLM_CALL_COUNT}  |  MODEL = {self.model_name}")
        print("#" * 90 + "\n")

        # 动态温度
        if isrepeated > 0.0:
            temperature = self.args.temperature + isrepeated
        else:
            temperature = self.args.temperature

        error = 3

        enable_think=False
        # 判断是否为 Qwen 系列模型
        is_qwen = self.model_name.startswith("Qwen") or self.model_name.startswith("Qwen3/")
        # 判断是否是 Llama 模型
        is_llama = self.model_name.startswith("Meta-Llama") or self.model_name.startswith("Llama")

        print("模型名称:", self.model_name)
        print("Qwen 模型？", is_qwen)
        print("Llama 模型？", is_llama)
        resp = None
        while error > 0:
            try:
                # --------------------------------------------------------
                # Case 1: Qwen 模型的调用方式（包含 extra_body）
                # --------------------------------------------------------
                if is_qwen:
                    # 选择端口与模型
                    if self.model_name == "Qwen/Qwen/Qwen3-8B":
                        api_base = "http://localhost:8000/v1"
                        model_to_call = "Qwen/Qwen/Qwen3-8B"

                    elif self.model_name == "Qwen/Qwen/Qwen3-14B":
                        api_base = "http://localhost:8001/v1"
                        model_to_call = "Qwen/Qwen/Qwen3-14B"

                    elif self.model_name == "Qwen/Qwen/Qwen3-4B":
                        api_base = "http://localhost:8002/v1"
                        model_to_call = "Qwen/Qwen/Qwen3-4B"

                    elif self.model_name == "Qwen/Qwen/Qwen3-32B":
                        api_base = "http://localhost:8003/v1"
                        model_to_call = "Qwen/Qwen/Qwen3-32B"

                    elif self.model_name == "Qwen/Qwen/Qwen2.5-3B-Instruct":
                        api_base = "http://localhost:8001/v1"
                        model_to_call = "Qwen/Qwen2.5-3B-Instruct"
                    elif self.model_name == "Qwen/Qwen/Qwen2.5-7B-Instruct":
                        api_base = "http://localhost:8002/v1"
                        model_to_call = "Qwen/Qwen2.5-7B-Instruct"
                    elif self.model_name == "Qwen/Qwen/Qwen2.5-14B-Instruct":
                        api_base = "http://localhost:8003/v1"
                        model_to_call = "Qwen/Qwen2.5-14B-Instruct"
                    elif self.model_name == "Qwen/Qwen/Qwen2.5-32B-Instruct":
                        api_base = "http://localhost:8004/v1"
                        model_to_call = "Qwen/Qwen2.5-32B-Instruct"

                    client = OpenAI(api_key="EMPTY", base_url=api_base)

                    if enable_think:

                        chat_response = client.chat.completions.create(
                            model=model_to_call,
                            # messages=[
                            #     {"role": "user", "content": "Give me a short introduction to diffusion."},
                            # ],
                            messages=[
                                {"role": "system", "content": system_instruction},
                                {"role": "user", "content": '\n'.join(prompt)},
                            ],
                            max_tokens=32768,
                            temperature=0.6,
                            top_p=0.95,
                            extra_body={
                                "top_k": 20,
                            },
                        )
                        import re

                        text = chat_response.choices[0].message.content

                        think_match = re.search(r"<think>(.*?)</think>", text, flags=re.DOTALL)
                        think_text = think_match.group(1).strip() if think_match else None

                        final_text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

                        print("Qwen思考过程 think:\n", think_text)
                        print("Qwen输出:\n", final_text)
                    else:
                        chat_response = client.chat.completions.create(
                            model=model_to_call,
                            # messages=[
                            #     {"role": "user", "content": "Give me a short introduction to large language models."},
                            # ],
                            messages=[
                                {"role": "system", "content": system_instruction},
                                {"role": "user", "content": '\n'.join(prompt)},
                            ],
                            max_tokens=8192,
                            temperature=0.7,
                            top_p=0.8,
                            presence_penalty=1.5,
                            extra_body={
                                "top_k": 20,
                                "chat_template_kwargs": {"enable_thinking": False},
                            },
                        )
                        final_text = chat_response.choices[0].message.content
                        print("Qwen3输出为:", final_text)

                    return final_text
                # --------------------------------------------------------
                # Case 2: Llama 模型的调用方式
                # (基于之前的 Ollama 多端口配置: 3-8B@11435, 3.1-8B@11436)
                # --------------------------------------------------------
                if is_llama:
                    # 初始化默认值
                    api_base = ""
                    model_to_call = ""

                    # 逻辑分支：根据 model_name 决定端口和实际模型名
                    # 1. Llama-3.2-3B (Port 11437) - 优先匹配 3B
                    if "3B" in self.model_name:
                        api_base = "http://localhost:11437/v1"
                        model_to_call = "meta-llama-3.2-3b-instruct"

                    # 2. Llama-3.1-8B (Port 11436)
                    elif "3.1-8B" in self.model_name:
                        api_base = "http://localhost:11436/v1"
                        model_to_call = "meta-llama-3.1-8b-instruct"

                    # 3. Llama-3-8B (Port 11435)
                    elif "3-8B" in self.model_name:
                        api_base = "http://localhost:11435/v1"
                        model_to_call = "meta-llama-3-8b-instruct"

                    # 4. 70B (预留)
                    elif "70B" in self.model_name:
                        api_base = "http://localhost:11434/v1"
                        model_to_call = "meta-llama-3-70b-instruct"

                    else:
                        print(f"⚠️ 警告: 未知的 Llama 模型名称 {self.model_name}，尝试使用默认配置 (11435)")
                        api_base = "http://localhost:11435/v1"
                        model_to_call = self.model_name

                    # 初始化客户端
                    client = OpenAI(api_key="ollama", base_url=api_base)

                    # Llama 调用
                    # 注意：去掉 Qwen 特有的 extra_body，防止报错
                    chat_response = client.chat.completions.create(
                        model=model_to_call,
                        messages=[
                            {"role": "system", "content": system_instruction},
                            {"role": "user", "content": '\n'.join(prompt)},
                        ],
                        # max_tokens=8192,
                        # temperature=0.6,  # Llama 推荐温度，通常比 Qwen 稍微低一点点或持平
                        # top_p=0.9,
                    )
                    final_text = chat_response.choices[0].message.content
                    print(f"Llama ({model_to_call}) 输出:\n", final_text)
                    return final_text
                # --------------------------------------------------------
                # Case 3: 非 Qwen\llama 模型，按原来的方式调用
                # --------------------------------------------------------
                else:

                    resp = self.client.chat.completions.create(
                        model=self.model_name,
                        messages=[
                            {"role": "system", "content": system_instruction},
                            {"role": "user", "content": '\n'.join(prompt)},
                        ],
                        temperature=temperature,
                        seed=42,
                        top_p=0.95,
                        frequency_penalty=0,
                        presence_penalty=0,
                    )
                break

            except openai.RateLimitError as r:
                print("openai限流了:", r.__str__())
                error -= 1
                time.sleep(4.0)

            except openai.InternalServerError as r:
                print("openai奔溃了:", r.__str__())
                error -= 1
                time.sleep(2.0)

            except openai.APITimeoutError as a:
                print("openai超时:", a.__str__())
                raise UserWarning(f"openai超时: {a.__str__()}")

            except Exception as r:
                print("openai报错:", r.__str__())
                error -= 1
                time.sleep(2.0)

        output = resp.choices[0].message.content
        return output
