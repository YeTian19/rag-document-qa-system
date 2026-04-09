from pathlib import Path
import streamlit as st

from ingest import process_documents, DATA_DIR
from retrieve import SimpleRetriever
from generate import generate_answer


st.set_page_config(
    page_title="RAG 多文档智能问答系统",
    page_icon="📚",
    layout="wide"
)

DATA_DIR.mkdir(exist_ok=True)


def save_uploaded_files(uploaded_files):
    saved_files = []
    for uploaded_file in uploaded_files:
        file_path = DATA_DIR / uploaded_file.name
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        saved_files.append(uploaded_file.name)
    return saved_files


def build_retriever():
    chunks = process_documents(DATA_DIR)
    if not chunks:
        return None, 0

    retriever = SimpleRetriever()
    retriever.build_index(chunks)
    return retriever, len(chunks)


if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0


st.title("📚 RAG 多文档智能问答系统")
st.caption("支持 PDF / DOCX / TXT 文档上传、检索与大模型问答")

with st.sidebar:
    st.header("文档管理")

    uploaded_files = st.file_uploader(
        "上传文档",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )

    if st.button("保存上传文件"):
        if uploaded_files:
            saved = save_uploaded_files(uploaded_files)
            st.success(f"已保存 {len(saved)} 个文件：{', '.join(saved)}")
        else:
            st.warning("请先选择文件。")

    if st.button("重建索引"):
        with st.spinner("正在处理文档并建立索引，请稍候..."):
            retriever, chunk_count = build_retriever()
            st.session_state.retriever = retriever
            st.session_state.chunk_count = chunk_count

        if retriever is not None:
            st.success(f"索引构建完成，共生成 {chunk_count} 个文本片段。")
        else:
            st.error("未找到可用文档，请先上传文件到 data 文件夹。")

    st.divider()

    st.subheader("当前文档")
    current_files = [p.name for p in DATA_DIR.iterdir() if p.is_file()]
    if current_files:
        for name in current_files:
            st.write(f"- {name}")
    else:
        st.write("暂无文档")

    st.divider()
    st.subheader("系统状态")
    if st.session_state.retriever is not None:
        st.success(f"索引已加载（{st.session_state.chunk_count} 个片段）")
    else:
        st.warning("索引未构建")


col1, col2 = st.columns([3, 2])

with col1:
    st.subheader("提问")
    query = st.text_area(
        "请输入你的问题",
        placeholder="例如：这份文档主要讲了什么？",
        height=120
    )

    top_k = st.slider("检索片段数量", min_value=1, max_value=5, value=3)

    ask_button = st.button("开始提问", type="primary")

with col2:
    st.subheader("提示")
    st.info(
        "使用步骤：\n"
        "1. 在左侧上传文档\n"
        "2. 点击“重建索引”\n"
        "3. 输入问题并提问"
    )


if ask_button:
    if not query.strip():
        st.warning("请先输入问题。")
    elif st.session_state.retriever is None:
        st.warning("请先上传文档并重建索引。")
    else:
        with st.spinner("正在检索相关内容..."):
            results = st.session_state.retriever.search(
                query=query,
                top_k=top_k,
                source_filter=None
            )

        if not results:
            st.error("没有检索到相关内容。")
        else:
            with st.spinner("正在生成回答..."):
                try:
                    answer = generate_answer(query, results)
                except Exception as e:
                    st.error(f"生成回答失败：{e}")
                    answer = None

            if answer:
                st.subheader("最终回答")
                st.write(answer)

            st.subheader("参考片段")
            for i, item in enumerate(results, start=1):
                with st.expander(
                    f"片段 {i} ｜ 来源：{item['source']} ｜ chunk_id={item['chunk_id']} ｜ score={item['score']:.4f}"
                ):
                    st.write(item["text"])