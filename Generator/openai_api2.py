# import time
# from openai import OpenAI
# import openai
#
#
# class ChatGPTTool(object):
#     def __init__(self,args):
#         self.API_SECRET_KEY = args.key
#         self.BASE_URL = args.base_url
#         self.model_name = args.model
#
#         self.args = args
#         # chat
#         if self.BASE_URL:
#             self.client = OpenAI(api_key=self.API_SECRET_KEY, base_url=self.BASE_URL)
#         else:
#             self.client = OpenAI(api_key=self.API_SECRET_KEY)
#
#
#     def generate(self,prompt,system_instruction = 'You are a helpful AI bot.',isrepeated=0.0,response_mime_type=None):
#
#         if isrepeated > 0.0:
#             temperature = self.args.temperature + isrepeated
#         else:
#             temperature = self.args.temperature
#         error = 3
#         while error > 0:
#             try:
#                 resp = self.client.chat.completions.create(
#                     model=self.model_name,
#                     messages=[
#                         {"role": "system", "content": system_instruction},
#                         {"role": "user", "content": '\n'.join(prompt)}
#                     ],
#                     temperature=temperature,
#                     seed=42,
#                     top_p=0.95,
#                     frequency_penalty=0,
#                     presence_penalty=0,
#                     # response_format=response_mime_type,
#                 )
#
#                 break
#             except openai.RateLimitError as r:
#                 print('openai限流了',r.__str__())
#                 error -= 1
#                 time.sleep(4.0)
#             except openai.InternalServerError as r:
#                 print('openai奔溃了', r.__str__())
#                 error -= 1
#                 time.sleep(2.0)
#             except openai.APITimeoutError as a:
#                 print('openai超时', a.__str__())
#                 # error -= 1
#                 # time.sleep(2.0)
#                 raise UserWarning(f' openai超时 {a.__str__()}')
#             except Exception as r:
#                 print('openai报错了',r.__str__())
#                 error -= 1
#                 time.sleep(2.0)
#         output = resp.choices[0].message.content
#
#         return output
#
#
#
#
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
        temperature = self.args.temperature + isrepeated if isrepeated > 0.0 else self.args.temperature

        # 判断是否为 Qwen3 模型
        is_qwen = self.model_name.startswith("Qwen/Qwen3")
        print("Qwen 模型？", is_qwen)

        error = 3
        resp = None

        while error > 0:
            try:
                # --------------------------------------------------------
                # Case 1: Qwen 系列模型（8B / 14B 分别走不同端口）
                # --------------------------------------------------------
                if is_qwen:

                    # 选择端口与模型
                    if self.model_name == "Qwen/Qwen3-8B":
                        api_base = "http://localhost:8000/v1"
                        model_to_call = "Qwen/Qwen3-8B"

                    elif self.model_name == "Qwen/Qwen3-14B":
                        api_base = "http://localhost:8001/v1"
                        model_to_call = "Qwen/Qwen3-14B"

                    else:
                        raise ValueError(f"暂不支持的 Qwen 模型: {self.model_name}")

                    print(f"➡ 使用端口: {api_base}   |   调用模型: {model_to_call}")

                    client = OpenAI(api_key="EMPTY", base_url=api_base)

                    chat_response = client.chat.completions.create(
                        model=model_to_call,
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
                    print("Qwen 返回内容:", final_text)
                    return final_text

                # --------------------------------------------------------
                # Case 2: OpenAI / 其他模型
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
                print("openai 限流:", r)
                error -= 1
                time.sleep(4)

            except openai.InternalServerError as r:
                print("openai 崩溃:", r)
                error -= 1
                time.sleep(2)

            except openai.APITimeoutError as a:
                print("openai 超时:", a)
                raise UserWarning(f"openai 超时: {a}")

            except Exception as r:
                print("其他错误:", r)
                error -= 1
                time.sleep(2)

        output = resp.choices[0].message.content
        return output
