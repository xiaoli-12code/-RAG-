"""
本地RAG知识库问答系统 — Streamlit Web 界面
===========================================
功能：
  1. 上传 PDF/TXT 文档，自动构建向量知识库
  2. 支持多文档、多轮问答
  3. 检索相关片段并调用本地大模型（Ollama + Qwen）生成回答
  4. 展示引用的原文片段（可折叠查看）
  5. 知识库持久化（关闭浏览器不丢失）

启动方式：
  streamlit run app.py

使用前请确保：
  1. 已安装 Ollama: https://ollama.com
  2. 已下载模型: ollama pull qwen2.5:0.5b
  3. Ollama 服务正在运行（安装后默认自动启动）

如果 Ollama 不可用：
  系统仍可运行，会展示检索到的原文作为"回退模式"回答。
  这仍然可以完整演示 RAG 的检索流程。
"""

import os
import sys
import time
from datetime import datetime

import streamlit as st

# ========== 页面配置 ==========
st.set_page_config(
    page_title="本地RAG知识库问答系统",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ========== 自定义CSS样式 ==========
st.markdown("""
<style>
    /* 主标题 */
    .main-title {
        text-align: center;
        font-size: 2rem;
        font-weight: bold;
        color: #2c3e50;
        padding: 0.8rem 0;
    }
    /* 聊天消息样式 */
    .user-msg {
        background: #e3f2fd;
        border-radius: 12px;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0;
        border-left: 4px solid #2196f3;
    }
    .assistant-msg {
        background: #f5f5f5;
        border-radius: 12px;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0;
        border-left: 4px solid #4caf50;
    }
    /* 引用来源样式 */
    .source-block {
        background: #fff8e1;
        border: 1px solid #ffcc80;
        border-radius: 8px;
        padding: 0.8rem;
        margin: 0.3rem 0;
        font-size: 0.9rem;
    }
    .source-header {
        color: #e65100;
        font-weight: bold;
        margin-bottom: 0.3rem;
    }
    /* 状态卡片 */
    .status-card {
        background: #e8f5e9;
        border-radius: 8px;
        padding: 0.8rem;
        margin: 0.3rem 0;
        text-align: center;
    }
    /* 信息提示 */
    .info-box {
        background: #e3f2fd;
        border-left: 4px solid #2196f3;
        padding: 0.8rem 1rem;
        border-radius: 4px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """
    初始化 Streamlit 的会话状态。

    Streamlit 每次用户交互都会重新运行整个脚本，
    session_state 用于在不同"运行"之间保持数据不丢失。
    """
    # 聊天历史：列表，每项 {"role": "user"|"assistant", "content": "..."}
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # 向量库管理器（只初始化一次，存在session中避免重复加载）
    if "vector_store_manager" not in st.session_state:
        st.session_state.vector_store_manager = None

    # RAG链（只初始化一次）
    if "rag_chain" not in st.session_state:
        st.session_state.rag_chain = None

    # 引用来来源缓存（最近一次回答的引用）
    if "last_sources" not in st.session_state:
        st.session_state.last_sources = []


def init_managers():
    """
    延迟初始化向量库管理器和RAG链。
    放在这里而不是 __main__ 是为了避免每次都初始化。
    """
    from vector_store import VectorStoreManager
    from llm_chain import RAGChain, OllamaManager

    if st.session_state.vector_store_manager is None:
        st.session_state.vector_store_manager = VectorStoreManager()

    if st.session_state.rag_chain is None:
        st.session_state.rag_chain = RAGChain()


def render_kb_status():
    """
    在侧边栏顶部显示知识库状态。
    包括：Ollama 连接状态、向量库文档数、模型就绪状态。
    """
    from llm_chain import OllamaManager

    st.markdown("### 📊 系统状态")

    # 检查 Ollama
    ollama_installed = OllamaManager.check_ollama_installed()
    ollama_running = OllamaManager.check_ollama_running() if ollama_installed else False
    model_ready = OllamaManager.check_model_exists("qwen2.5:0.5b") if ollama_running else False

    col1, col2 = st.columns(2)

    with col1:
        if ollama_installed:
            st.success("Ollama ✓")
        else:
            st.error("Ollama ✗")

    with col2:
        if model_ready:
            st.success("模型 ✓")
        else:
            st.warning("模型 ✗")

    # 向量库状态
    if st.session_state.vector_store_manager:
        doc_count = st.session_state.vector_store_manager.get_document_count()
        st.metric("知识库文档块", doc_count)

    if not ollama_installed:
        st.markdown("""
        <div class="info-box">
        <b>Ollama 未安装</b><br>
        安装: <a href="https://ollama.com">ollama.com</a><br>
        然后运行: <code>ollama pull qwen2.5:0.5b</code>
        </div>
        """, unsafe_allow_html=True)
    elif not ollama_running:
        st.markdown("""
        <div class="info-box">
        <b>Ollama 未运行</b><br>
        请启动 Ollama 桌面应用或运行 <code>ollama serve</code>
        </div>
        """, unsafe_allow_html=True)
    elif not model_ready:
        if st.button("📥 自动下载模型", use_container_width=True):
            with st.spinner("正在下载 qwen2.5:0.5b (~400MB)..."):
                success = OllamaManager.pull_model("qwen2.5:0.5b")
                if success:
                    st.success("模型下载完成！")
                    st.rerun()
                else:
                    st.error("下载失败，请手动执行: ollama pull qwen2.5:0.5b")


def handle_file_upload(uploaded_files):
    """
    处理用户上传的文件：加载 → 切分 → 向量化 → 存入向量库。

    支持同时上传多个文件，逐个处理并显示进度。
    """
    from document_loader import load_and_split

    if not uploaded_files:
        return

    vs = st.session_state.vector_store_manager
    all_chunks = []
    progress_bar = st.progress(0)
    status_text = st.empty()

    for i, uploaded_file in enumerate(uploaded_files):
        filename = uploaded_file.name
        status_text.text(f"正在处理: {filename} ({i+1}/{len(uploaded_files)})")

        # 保存上传文件到本地
        from config import UPLOAD_DIR
        save_path = os.path.join(UPLOAD_DIR, filename)
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        # 加载并切分
        try:
            chunks = load_and_split(save_path)
            all_chunks.extend(chunks)
        except Exception as e:
            st.error(f"处理 {filename} 失败: {e}")
            continue

        progress_bar.progress((i + 1) / len(uploaded_files))

    progress_bar.progress(1.0)
    status_text.text(f"处理完成：{len(uploaded_files)} 个文件 → {len(all_chunks)} 个文档块")

    # 向量化并存入向量库
    if all_chunks:
        with st.spinner(f"正在向量化 {len(all_chunks)} 个文档块（可能需要几秒到几分钟）..."):
            try:
                vs.add_documents(all_chunks)
                vs.save_index()
                st.success(f"知识库已更新！共 {vs.get_document_count()} 个文档块")
            except Exception as e:
                st.error(f"向量化失败: {e}")

    return all_chunks


def handle_question(question, vs, rag_chain):
    """
    处理用户提问的完整RAG流程：
      检索 → 组装Prompt → LLM生成 → 返回。

    参数:
        question: 用户输入的问题
        vs: VectorStoreManager 实例
        rag_chain: RAGChain 实例
    """
    # 添加到聊天历史
    st.session_state.chat_history.append({
        "role": "user",
        "content": question,
        "time": datetime.now().strftime("%H:%M:%S"),
    })

    # 第一步：向量检索
    retrieved = []
    if vs and vs.get_document_count() > 0:
        try:
            retrieved = vs.search(question)
        except Exception as e:
            st.error(f"检索失败: {e}")

    # 第二步：RAG生成回答
    if retrieved:
        answer, sources = rag_chain.answer(question, retrieved)
    else:
        answer = "（知识库为空。请先在左侧上传文档并构建知识库。\n\n如果尚未安装Ollama，系统将展示检索到的原文片段。\n安装Ollama和Qwen模型后，可获得LLM生成的自然语言回答。）"
        sources = []

    # 添加到聊天历史
    st.session_state.chat_history.append({
        "role": "assistant",
        "content": answer,
        "time": datetime.now().strftime("%H:%M:%S"),
        "sources": sources,  # 引用来源（暂存，用于折叠展示）
    })

    return answer, sources


def render_chat():
    """
    渲染聊天记录区域。

    每条消息包括：角色标识、时间戳、内容。
    助手消息额外包含：可折叠的引用来源片段。
    """
    st.markdown("### 💬 对话")

    # 聊天显示区域
    chat_container = st.container()

    with chat_container:
        if not st.session_state.chat_history:
            st.markdown("""
            <div class="info-box" style="text-align:center; padding:2rem;">
            <h3>📚 欢迎使用本地RAG知识库问答系统</h3>
            <p>完全离线运行，数据不出本地，无需付费API</p>
            <hr>
            <p><b>快速开始：</b></p>
            <ol style="text-align:left;">
                <li>在左侧上传 PDF/TXT 文档</li>
                <li>系统自动构建向量知识库</li>
                <li>在下方的输入框输入问题</li>
                <li>查看AI基于你的文档生成的回答</li>
            </ol>
            </div>
            """, unsafe_allow_html=True)

        for msg in st.session_state.chat_history:
            role = msg["role"]
            content = msg["content"]
            msg_time = msg.get("time", "")

            if role == "user":
                st.markdown(f"""
                <div class="user-msg">
                <b>🧑 你</b> <small>{msg_time}</small><br>
                {content}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="assistant-msg">
                <b>🤖 助手</b> <small>{msg_time}</small><br>
                {content}
                </div>
                """, unsafe_allow_html=True)

                # 可折叠的引用来源
                sources = msg.get("sources", [])
                if sources:
                    with st.expander(f"📖 查看引用来源（共 {len(sources)} 个相关片段）"):
                        for i, src in enumerate(sources, 1):
                            score = src.get("score", 0)
                            source_name = src.get("source", "未知")
                            page = src.get("page")
                            content_preview = src.get("content", "")

                            # 来源标识行
                            page_info = f" | 第{page}页" if page else ""
                            st.markdown(f"""
                            <div class="source-block">
                            <div class="source-header">📄 片段{i}：{source_name}{page_info} | 相关度: {score:.3f}</div>
                            <div>{content_preview}...</div>
                            </div>
                            """, unsafe_allow_html=True)


def main():
    """Streamlit 主界面入口"""
    init_session_state()
    init_managers()

    vs = st.session_state.vector_store_manager
    rag_chain = st.session_state.rag_chain

    # ===== 侧边栏 =====
    with st.sidebar:
        st.title("📚 知识库管理")
        st.markdown("---")

        # 系统状态
        render_kb_status()

        st.markdown("---")

        # 文件上传区
        st.subheader("📤 上传文档")
        uploaded_files = st.file_uploader(
            "选择 PDF 或 TXT 文件",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            help="支持同时上传多个文件。PDF会自动解析文本，TXT使用UTF-8编码。",
            key="file_uploader",
        )

        if uploaded_files:
            if st.button("🔄 构建/更新知识库", type="primary", use_container_width=True):
                handle_file_upload(uploaded_files)
                # 清空上传列表（通过重置key实现，这里用rerun）
                st.rerun()

        st.markdown("---")

        # 知识库管理
        st.subheader("⚙️ 管理")
        doc_count = vs.get_document_count() if vs else 0

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("🗑 清空知识库", use_container_width=True, disabled=(doc_count == 0)):
                vs.clear_index()
                st.session_state.chat_history = []
                st.success("知识库已清空")
                st.rerun()

        with col_b:
            if st.button("💾 保存索引", use_container_width=True, disabled=(doc_count == 0)):
                vs.save_index()
                st.success("索引已保存")

        st.markdown("---")

        # 配置信息展示
        st.subheader("📋 当前配置")
        from config import EMBEDDING_MODEL_NAME, LLM_MODEL_NAME, CHUNK_SIZE, TOP_K

        config_text = f"""
        | 参数 | 值 |
        |------|-----|
        | 嵌入模型 | `{EMBEDDING_MODEL_NAME.split('/')[-1]}` |
        | LLM模型 | `{LLM_MODEL_NAME}` |
        | 文档块大小 | {CHUNK_SIZE} 字符 |
        | 检索数量 | Top-{TOP_K} |
        """
        st.markdown(config_text)

        # 修改配置的提示
        st.caption("修改配置请编辑 `config.py` 文件")

    # ===== 主内容区 =====
    st.markdown('<div class="main-title">📚 本地RAG知识库问答系统</div>', unsafe_allow_html=True)
    st.caption("完全本地运行 | 数据不出设备 | 无需付费API | 基于开源模型")

    # 渲染聊天记录
    render_chat()

    # ===== 底部输入区 =====
    st.markdown("---")

    # 输入框和发送按钮
    col_input, col_btn = st.columns([5, 1])

    with col_input:
        question = st.text_input(
            "输入你的问题",
            placeholder="例如：请根据上传的文档，解释什么是人工智能...",
            label_visibility="collapsed",
            key="question_input",
        )

    with col_btn:
        send_btn = st.button("发送 📨", type="primary", use_container_width=True)

    # 处理提问
    if send_btn and question.strip():
        handle_question(question.strip(), vs, rag_chain)
        st.rerun()

    # 也支持回车发送（text_input的回车事件）
    if question and question.strip() and "last_question" not in st.session_state:
        st.session_state.last_question = ""
    if question and question.strip() and question != st.session_state.get("last_question", ""):
        st.session_state.last_question = question
        handle_question(question.strip(), vs, rag_chain)
        st.rerun()

    # 清空对话按钮
    if st.session_state.chat_history:
        st.markdown("---")
        if st.button("🗑 清空对话记录", use_container_width=False):
            st.session_state.chat_history = []
            st.rerun()


if __name__ == "__main__":
    main()
