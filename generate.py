import os
from typing import List, Dict

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def format_context(results: List[Dict]) -> str:
    context_parts = []
    for i, item in enumerate(results, start=1):
        context_parts.append(
            f"[参考片段 {i}]\n"
            f"来源文件: {item['source']}\n"
            f"片段编号: {item['chunk_id']}\n"
            f"内容:\n{item['text']}\n"
        )
    return "\n".join(context_parts)


def get_client_and_model():
    api_key = os.getenv("API_KEY")
    base_url = os.getenv("BASE_URL")
    model_name = os.getenv("MODEL")

    if not api_key:
        raise ValueError("缺少环境变量 API_KEY")
    if not base_url:
        raise ValueError("缺少环境变量 BASE_URL")
    if not model_name:
        raise ValueError("缺少环境变量 MODEL")

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
    )
    return client, model_name


def generate_answer(query: str, results: List[Dict]) -> str:
    client, model_name = get_client_and_model()
    context_text = format_context(results)

    prompt = f"""
你是一个文档问答助手。请严格基于参考片段回答，不要编造。
如果参考内容不足，请明确说明“根据当前检索到的内容，无法完全确定”。

用户问题：
{query}

参考片段：
{context_text}

请用中文简洁回答，并尽量在结尾简要说明参考来源文件。
"""

    response = client.responses.create(
        model=model_name,
        input=prompt
    )

    return response.output_text