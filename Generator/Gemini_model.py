import google.generativeai as genai
from configs import GEMINI_KEYS
import random
import datetime
import time
from google.api_core.exceptions import ResourceExhausted

LLM_CALL_COUNT = 0

class GeminiTool:
    def __init__(self ,key ,args):

        self.key_index = random.randint(0, len(GEMINI_KEYS) - 1)

        self.model_name = args.model

        self.args = args
        # self.key_index = GEMINI_KEYS.index(key)

        # Create the model
        # See https://ai.google.dev/api/python/google/generativeai/GenerativeModel
        self.safety_settings = [
            {
                "category": "HARM_CATEGORY_HARASSMENT",
                "threshold": "BLOCK_NONE",
            },
            {
                "category": "HARM_CATEGORY_HATE_SPEECH",
                "threshold": "BLOCK_NONE",
            },
            {
                "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                "threshold": "BLOCK_NONE",
            },
            {
                "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                "threshold": "BLOCK_NONE",
            },
            {
                "category": "HARM_CATEGORY_SEXUAL",
                "threshold": "BLOCK_NONE",
            },

        ]


    '''
    深入解析 generate 这个函数。
    这个函数是整个程序中直接与AI模型（这里是Google的Gemini）进行底层通信的“引擎室”。
    它的主要职责是配置并发送请求，同时处理各种可能发生的意外错误，确保通信的稳定和成功。

    可以把它想象成一个经验丰富的“通信官”，负责与远方的总部（AI模型）联络。
    他不仅知道如何正确地发送电报（API请求），还随身携带了多部电台（多个API Key）和一本应急手册（错误处理与重试逻辑），
    以应对信号不好或设备故障等突发状况。
    '''

    def generate_explain(self, prompt, system_instruction='You are a helpful AI bot.', isrepeated=0.0, response_mime_type=None):
        '''
        代码逻辑分步详解
        1. 精心配置：准备“电报”的内容和格式
            在发送请求之前，函数会细致地配置所有参数，以控制AI模型的行为和输出。
            genai.configure(...): 设置本次通信使用的“密码”——API Key。
            generation_config: 这是一个参数字典，用来微调模型的输出：
                temperature (温度): 控制输出的创造性/随机性。值越高，回答越有创意；值越低，回答越确定。
                这里有个巧妙的设计：在重试时 (isrepeated > 0.0)，它会稍微提高一点温度。
                这就像在告诉AI：“刚才的回答不行，请换个思路再试一次。”
                top_p, top_k: 这两个参数也用来控制生成文本的多样性。
                max_output_tokens: 限制回复的最大长度，防止无休止的输出。
                response_mime_type: 至关重要的参数。它告诉模型返回什么格式的数据。
                默认为普通文本 ("text/plain")，但可以设置为"application/json"来获取结构化的数据，这能大大减少后续解析的麻烦。
                genai.GenerativeModel(...): 最后，用以上所有的配置（包括模型名称、安全设置、系统指令等）来创建一个随时可以调用的模型实例。
                system_instruction 用来给AI设定一个角色，比如“你是一个乐于助人的AI助手”。
        '''
        # 配置要使用的 API Key
        genai.configure(api_key=GEMINI_KEYS[self.key_index])
        # 定义生成参数，控制模型的输出风格
        generation_config = {
            "temperature": self.args.temperature + isrepeated if isrepeated > 0.0 else self.args.temperature,
            "top_p": 0.95,
            "top_k": 64,
            "max_output_tokens": 8192,
            "response_mime_type": response_mime_type if response_mime_type != None else "text/plain",
        }
        # 初始化生成模型

        model = genai.GenerativeModel(
            model_name=self.args.reasoning_model_path,
            safety_settings=self.safety_settings,
            generation_config=generation_config,
            system_instruction=system_instruction,
        )

        '''
        2. 健壮的通信：包含“重试”和“换台”的应急预案
        这是函数最核心、最能体现其健壮性的部分。它把真正的API调用放在一个循环里，并准备好了应对各种失败。
        '''

        error = 3
        while error > 0:
            try:
                # 尝试发送请求并获取输出
                output = model.generate_content(prompt)
                result = output.text
                break  # 如果成功，就跳出循环
            except ValueError as v:
                # 捕获“不安全输入”的错误
                raise UserWarning('unsafe input ' + v.__str__())
            except Exception as e:
                # 捕获所有其他类型的错误（网络问题、Key失效等）
                gemini_key_index = self.key_index
                print(GEMINI_KEYS[gemini_key_index], '报错了', e.__str__())
                # 核心策略：更换一个API Key再试！
                gemini_key_index = random.randint(0, len(GEMINI_KEYS) - 1)
                genai.configure(api_key=GEMINI_KEYS[gemini_key_index])
                model = genai.GenerativeModel(...)  # 用新Key重新初始化模型
                self.key_index = gemini_key_index
                print('更换Gemini key为', GEMINI_KEYS[gemini_key_index])
                time.sleep(2.0)  # 等待2秒再重试，避免请求过于频繁
                error -= 1  # 减少一次重试机会
        if error <= 0:
            raise UserWarning('gemini 报错')

        return result

    def generate(self ,prompt,system_instruction = 'You are a helpful AI bot.',isrepeated=0.0,response_mime_type=None):
        genai.configure(api_key=GEMINI_KEYS[self.key_index])
        generation_config = {
            "temperature": self.args.temperature + isrepeated if isrepeated > 0.0 else self.args.temperature,
            "top_p": 0.95,
            "top_k": 64,
            "max_output_tokens": 8192,
            "response_mime_type": response_mime_type if response_mime_type != None else "text/plain",
        }
        print("reasoning_model_path:", self.args.reasoning_model_path)

        global LLM_CALL_COUNT
        LLM_CALL_COUNT += 1
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")

        print("\n" + "#" * 90)
        print(f"[{timestamp}] 🚀 LLM CALL #{LLM_CALL_COUNT}  |  MODEL = {self.model_name}")
        print("#" * 90 + "\n")
        # exit(0)
 
        
        retries = 0
        max_retries = 500
        retry_delay = 4
        while retries < max_retries:
            try:
                response = client.chat.completions.create(
                    # model="gemini-2.5-flash-preview-09-2025",
                    model = "gemini-2.5-flash",
                    # model="x-ai/grok-4.1-fast",
                    messages=[
                        {
                            "role": "system",
                            "content": "{}".format(system_instruction)
                        },
                        {
                            "role": "user",
                            "content": "{}".format(prompt)
                        }
                    ]
                )
                print("origin response:", response)
                text = response.choices[0].message.content
                # 如果输出包含错误信息，进行重试
                if "所有API密钥均请求失败" in text:
                    raise ValueError("API 密钥请求失败，重试中...")

                print("gemini-2.5-flash-preview-09-2025输出为:", text)
                return text  # 如果请求成功，返回响应
            except (Exception, ValueError) as e:
                print(f"Attempt {retries + 1} failed: {e}")
                retries += 1
                if retries < max_retries:
                    print(f"Retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)  # 延迟后重试
                else:
                    print("Max retries reached. The request has failed.")
                    raise  # 如果重试次数已达到最大，抛出异常

        response = client.chat.completions.create(
            model="gemini-2.5-flash-preview-09-2025",
            # model="x-ai/grok-4.1-fast",
            messages=[
                {
                    "role": "system",
                    "content": "{}".format(system_instruction)
                },
                {
                    "role": "user",
                    "content": "{}".format(prompt)
                }
            ]
        )
        print("yes!")
        print("response:",response)
        exit(0)
        
        print("prompt:", prompt)
        print("system_instruction:",system_instruction)

        # response = client.chat.completions.create(
        #     model=self.args.reasoning_model_path,
        #     messages=[{f"role": "{prompt}", "content": "Hello World!"}]
        #     # messages=prompt
        # )
        

        print("prompt:", prompt)
        print("response:",response)

        return response

        model = genai.GenerativeModel(
            model_name=self.args.reasoning_model_path,
            safety_settings=self.safety_settings,
            generation_config=generation_config,
            system_instruction=system_instruction,
        )


        error = 3
        while error > 0:
            try:
                output = model.generate_content(prompt)
                result = output.text
                break
            except ValueError as v:
                raise UserWarning('unsafe input ' + v.__str__())
            except Exception as e:
                gemini_key_index = self.key_index
                print(GEMINI_KEYS[gemini_key_index], '报错了', e.__str__())
                gemini_key_index = random.randint(0, len(GEMINI_KEYS) - 1)
                genai.configure(api_key=GEMINI_KEYS[gemini_key_index])
                model = genai.GenerativeModel(
                    model_name=self.args.reasoning_model_path,
                    safety_settings=self.safety_settings,
                    generation_config=generation_config,
                    system_instruction=system_instruction,
                )
                self.key_index = gemini_key_index
                print('更换Gemini key为', GEMINI_KEYS[gemini_key_index])
                time.sleep(2.0)
                error -= 1
        if error <= 0:
            raise UserWarning('gemini 报错')

        return result
