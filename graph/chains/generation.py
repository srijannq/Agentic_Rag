from langsmith import Client
from langchain_core.output_parsers import StrOutputParser

from langchain_nvidia_ai_endpoints import ChatNVIDIA


llm = ChatNVIDIA(model="openai/gpt-oss-120b")


hub = Client()
prompt = hub.pull_prompt("rlm/rag-prompt")

generation_chain = prompt | llm | StrOutputParser()
