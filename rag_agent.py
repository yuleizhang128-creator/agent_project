import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()
llm = ChatOpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
    model=os.getenv("MODEL_NAME"),
    temperature=0
)

# 模拟文档内容直接塞进提示
doc_content = "人工智能是计算机科学的分支，机器学习是AI的子领域。"
question = "这篇文章主要讲了什么？"
prompt = f"根据以下文档回答问题：\n文档：{doc_content}\n问题：{question}\n回答："

response = llm.invoke(prompt)
print(response.content)