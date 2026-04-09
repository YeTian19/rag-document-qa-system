# 基于 RAG 的多文档智能问答系统

一个基于 Python、Streamlit 和大模型接口构建的多文档智能问答系统。  
系统支持上传 PDF、DOCX、TXT 文档，完成文档解析、文本切分、语义检索，并结合大模型生成基于参考片段的回答。

## 项目简介

本项目实现了一个基础的 RAG（Retrieval-Augmented Generation，检索增强生成）流程：

1. 上传文档
2. 解析文档内容
3. 将文本切分为多个片段
4. 使用 embedding 模型进行语义检索
5. 将检索结果作为上下文提供给大模型
6. 生成最终回答并展示参考片段

该项目适合用于：
- 多文档问答
- 课程资料问答
- 技术文档检索
- 简单知识库原型验证

## 功能特点

- 支持 PDF / DOCX / TXT 文档上传
- 支持多文档统一管理
- 支持文档解析与文本切分
- 支持基于向量语义的相似度检索
- 支持结合大模型生成最终回答
- 支持展示参考片段，提高回答可解释性
- 基于 Streamlit 构建可交互页面，便于演示

## 技术栈

- Python
- Streamlit
- PyPDF
- python-docx
- sentence-transformers
- scikit-learn
- OpenAI Python SDK
- 火山方舟大模型 API

## 项目结构

```text
rag_project/
├── app.py                # Streamlit 前端页面
├── ingest.py             # 文档解析与文本切分
├── retrieve.py           # 向量检索逻辑
├── generate.py           # 大模型生成回答
├── utils.py              # 测试或辅助工具
├── data/                 # 存放上传文档
├── vector_store/         # 预留的向量索引目录
├── requirements.txt      # 项目依赖
├── .env.example          # 环境变量示例
├── .gitignore
└── README.md