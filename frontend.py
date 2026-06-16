"""
企业级RAG知识库系统 — Streamlit 前端
=====================================
通过 HTTP 请求调用 FastAPI 后端。

启动方式：
  streamlit run frontend.py

前置条件：
  1. FastAPI 后端已启动: uvicorn backend.main:app --port 8000
  2. Ollama 服务已运行（可选，回退模式下仍可用）
"""

import os
import sys
import time
import json
from datetime import datetime
from io import BytesIO

import streamlit as st
import requests
from requests.exceptions import ConnectionError, Timeout

# ========== 后端API配置 ==========
BACKEND_URL = os.environ.get("RAG_BACKEND_URL", "http://localhost:8000")
API_PREFIX = "/api/v1"
REQUEST_TIMEOUT = 120  # 请求超时（秒），大模型生成可能需要较长时间


def api_url(path: str) -> str:
    """构建完整的API URL"""
    return f"{BACKEND_URL}{API_PREFIX}{path}"


# ========== 页面配置 ==========
st.set_page_config(
    page_title="企业级RAG知识库系统",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ========== 自定义CSS ==========
st.markdown("""
<style>
    .main-title { text-align: center; font-size: 2rem; font-weight: bold; color: #1a237e; padding: 0.8rem 0; }
    .user-msg { background: #e3f2fd; border-radius: 12px; padding: 0.8rem 1rem; margin: 0.5rem 0; border-left: 4px solid #1565c0; }
    .assistant-msg { background: #f5f5f5; border-radius: 12px; padding: 0.8rem 1rem; margin: 0.5rem 0; border-left: 4px solid #2e7d32; }
    .source-block { background: #fff8e1; border: 1px solid #ffcc80; border-radius: 8px; padding: 0.8rem; margin: 0.3rem 0; font-size: 0.85rem; }
    .source-header { color: #e65100; font-weight: bold; margin-bottom: 0.3rem; }
    .stat-card { background: #e8f5e9; border-radius: 8px; padding: 0.6rem; margin: 0.2rem 0; text-align: center; border: 1px solid #c8e6c9; }
    .stat-number { font-size: 1.4rem; font-weight: bold; color: #1b5e20; }
    .stat-label { font-size: 0.8rem; color: #4e4e4e; }
    .info-box { background: #e3f2fd; border-left: 4px solid #1565c0; padding: 0.8rem 1rem; border-radius: 4px; margin: 0.5rem 0; }
    .doc-card { background: #fafafa; border: 1px solid #e0e0e0; border-radius: 8px; padding: 0.6rem 1rem; margin: 0.3rem 0; }
    .metric-row { display: flex; gap: 0.5rem; }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """初始化会话状态"""
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "backend_available" not in st.session_state:
        st.session_state.backend_available = False


def check_backend() -> bool:
    """检查后端是否可用"""
    try:
        resp = requests.get(f"{BACKEND_URL}/api/v1/health", timeout=5)
        st.session_state.backend_available = resp.status_code == 200
        return st.session_state.backend_available
    except (ConnectionError, Timeout):
        st.session_state.backend_available = False
        return False


def handle_file_upload(uploaded_files):
    """上传文件到后端API"""
    if not uploaded_files:
        return

    all_results = []
    progress_bar = st.progress(0)
    status_text = st.empty()

    for i, uploaded_file in enumerate(uploaded_files):
        status_text.text(f"正在上传: {uploaded_file.name} ({i+1}/{len(uploaded_files)})")

        try:
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(),
                             "application/pdf" if uploaded_file.name.endswith(".pdf") else "text/plain")}
            resp = requests.post(
                api_url("/documents/upload"),
                files=files,
                timeout=REQUEST_TIMEOUT,
            )

            if resp.status_code == 200:
                data = resp.json()
                all_results.append(data)
            else:
                st.error(f"上传 {uploaded_file.name} 失败: {resp.json().get('detail', resp.text)}")
        except ConnectionError:
            st.error("无法连接后端服务，请确保 FastAPI 已启动 (uvicorn backend.main:app --port 8000)")
            return
        except Exception as e:
            st.error(f"上传 {uploaded_file.name} 出错: {e}")
            continue

        progress_bar.progress((i + 1) / len(uploaded_files))

    progress_bar.progress(1.0)
    total_chunks = sum(r.get("chunk_count", 0) for r in all_results)
    status_text.text(f"处理完成：{len(all_results)} 个文件 → {total_chunks} 个文档块")

    if all_results:
        st.success(f"知识库已更新！共 {len(uploaded_files)} 个文档，{total_chunks} 个文档块")
        st.rerun()


def handle_question(question):
    """发送问题到后端API"""
    if not question.strip():
        return

    # 添加用户消息
    st.session_state.chat_history.append({
        "role": "user",
        "content": question,
        "time": datetime.now().strftime("%H:%M:%S"),
    })

    try:
        resp = requests.post(
            api_url("/chat/query"),
            json={"question": question},
            timeout=REQUEST_TIMEOUT,
        )

        if resp.status_code == 200:
            data = resp.json()
            answer = data.get("answer", "（无回答）")
            sources = data.get("sources", [])
            response_time = data.get("response_time_ms", 0)
        else:
            answer = f"API 错误: {resp.status_code} — {resp.text}"
            sources = []
            response_time = 0
    except ConnectionError:
        answer = "❌ 无法连接后端服务。请确保 FastAPI 已启动:\n```bash\nuvicorn backend.main:app --port 8000\n```"
        sources = []
        response_time = 0
    except Timeout:
        answer = "⏱️ 请求超时。可能模型生成时间过长，请重试。"
        sources = []
        response_time = 0

    st.session_state.chat_history.append({
        "role": "assistant",
        "content": answer,
        "time": datetime.now().strftime("%H:%M:%S"),
        "sources": sources,
        "response_time_ms": response_time,
    })


def fetch_documents():
    """从后端获取文档列表"""
    try:
        resp = requests.get(api_url("/documents"), timeout=10)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return {"total": 0, "documents": []}


def fetch_stats():
    """从后端获取统计信息"""
    try:
        resp = requests.get(api_url("/chat/stats"), timeout=10)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return {}


def export_history():
    """从后端下载对话历史"""
    try:
        resp = requests.get(api_url("/chat/history/export"), timeout=10)
        if resp.status_code == 200:
            return resp.content
    except Exception:
        pass
    return None


def delete_document(doc_id: int):
    """删除指定文档"""
    try:
        resp = requests.delete(api_url(f"/documents/{doc_id}"), timeout=10)
        return resp.status_code == 200, resp.json().get("message", "")
    except Exception as e:
        return False, str(e)


def render_kb_status():
    """在侧边栏顶部显示知识库状态"""
    st.markdown("### 📊 系统状态")

    # 检查后端
    backend_ok = check_backend()

    col1, col2 = st.columns(2)
    with col1:
        if backend_ok:
            st.success("后端 ✓")
        else:
            st.error("后端 ✗")
            st.markdown("""
            <div class="info-box">
            <b>后端未启动</b><br>
            <code>uvicorn backend.main:app --port 8000</code>
            </div>
            """, unsafe_allow_html=True)
            return

    # 获取统计
    stats = fetch_stats()

    with col2:
        if stats.get("ollama_available"):
            if stats.get("ollama_running"):
                st.success("Ollama ✓")
            else:
                st.warning("Ollama 未运行")
        else:
            st.warning("Ollama 未安装")

    # 知识库状态
    st.metric("知识库文档块", stats.get("total_chunks", 0))
    st.metric("已上传文档", stats.get("total_documents", 0))

    # 对话统计
    total_conv = stats.get("total_conversations", 0)
    avg_time = stats.get("avg_response_time_ms")
    if total_conv > 0:
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(f'<div class="stat-card"><div class="stat-number">{total_conv}</div><div class="stat-label">总对话数</div></div>', unsafe_allow_html=True)
        with col_b:
            if avg_time:
                st.markdown(f'<div class="stat-card"><div class="stat-number">{avg_time}ms</div><div class="stat-label">平均响应</div></div>', unsafe_allow_html=True)


def render_document_manager():
    """文档管理面板"""
    st.markdown("### 📄 文档管理")

    doc_data = fetch_documents()
    documents = doc_data.get("documents", [])

    if not documents:
        st.info("暂无已上传文档")
    else:
        for doc in documents:
            status_icon = "✅" if doc.get("status") == "ready" else "⏳" if doc.get("status") == "processing" else "❌"
            size_mb = doc.get("file_size", 0) / (1024 * 1024)
            with st.container():
                st.markdown(f"""
                <div class="doc-card">
                {status_icon} <b>{doc.get('filename', '?')}</b><br>
                <small>ID: {doc.get('id')} | 分块: {doc.get('chunk_count', 0)} | 大小: {size_mb:.2f}MB | {doc.get('created_at', '')[:10] if doc.get('created_at') else ''}</small>
                </div>
                """, unsafe_allow_html=True)
                if st.button(f"🗑 删除", key=f"del_{doc['id']}"):
                    success, msg = delete_document(doc["id"])
                    if success:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)


def render_chat():
    """渲染聊天记录"""
    st.markdown("### 💬 对话")

    if not st.session_state.chat_history:
        st.markdown("""
        <div class="info-box" style="text-align:center; padding:2rem;">
        <h3>📚 企业级 RAG 知识库问答系统</h3>
        <p>完全离线运行 | 前后端分离架构 | 数据不出本地</p>
        <hr>
        <p><b>快速开始：</b></p>
        <ol style="text-align:left;">
            <li>在左侧上传 PDF/TXT 文档 → 点击"构建知识库"</li>
            <li>在底部输入框输入问题 → 回车发送</li>
            <li>查看 AI 基于你的文档生成的回答</li>
            <li>展开查看引用来源，确认答案可信度</li>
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
            <b>🧑 用户</b> <small>{msg_time}</small><br>
            {content}
            </div>
            """, unsafe_allow_html=True)
        else:
            resp_time = msg.get("response_time_ms", 0)
            time_info = f" | ⏱️ {resp_time}ms" if resp_time else ""
            st.markdown(f"""
            <div class="assistant-msg">
            <b>🤖 助手</b> <small>{msg_time}{time_info}</small><br>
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

    # ===== 侧边栏 =====
    with st.sidebar:
        st.title("📚 企业级 RAG 系统")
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
            help="支持同时上传多个文件。PDF 自动解析文本，TXT 使用 UTF-8 编码。",
            key="file_uploader",
        )

        if uploaded_files:
            if st.button("🔄 构建/更新知识库", type="primary", use_container_width=True):
                handle_file_upload(uploaded_files)
                st.rerun()

        st.markdown("---")

        # 文档管理
        render_document_manager()

        st.markdown("---")

        # 对话管理
        st.subheader("⚙️ 对话管理")

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("🗑 清空对话", use_container_width=True):
                try:
                    requests.delete(api_url("/chat/history"), timeout=10)
                except Exception:
                    pass
                st.session_state.chat_history = []
                st.rerun()

        with col_b:
            # 导出按钮
            export_data = export_history()
            if export_data:
                st.download_button(
                    label="📥 导出对话",
                    data=export_data,
                    file_name=f"rag_chat_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True,
                )
            else:
                st.button("📥 导出对话", disabled=True, use_container_width=True,
                          help="需要后端运行且有对话记录")

        st.markdown("---")

        # 配置信息
        st.subheader("📋 架构说明")
        st.markdown("""
        | 层级 | 技术 |
        |------|------|
        | 前端 | Streamlit |
        | 后端 | FastAPI |
        | 数据库 | SQLite + SQLAlchemy |
        | 向量库 | FAISS |
        | 嵌入 | BGE-Small-Zh |
        | LLM | Ollama + Qwen2.5 |
        """)
        st.caption(f"后端地址: {BACKEND_URL}")
        st.caption("API 文档: {:8000}/docs")

    # ===== 主内容区 =====
    st.markdown('<div class="main-title">📚 企业级 RAG 知识库问答系统</div>', unsafe_allow_html=True)
    st.caption("FastAPI 后端 + Streamlit 前端 + SQLite 数据库 | 完全本地运行 | 前后端分离架构")

    # 渲染聊天记录
    render_chat()

    # ===== 底部输入区 =====
    st.markdown("---")

    col_input, col_btn = st.columns([5, 1])

    with col_input:
        question = st.text_input(
            "输入你的问题",
            placeholder="例如：请根据上传的文档，解释什么是RAG技术...",
            label_visibility="collapsed",
            key="question_input",
        )

    with col_btn:
        send_btn = st.button("发送 📨", type="primary", use_container_width=True)

    if send_btn and question.strip():
        handle_question(question.strip())
        st.rerun()

    # 回车发送
    if question and question.strip() and question != st.session_state.get("last_question", ""):
        st.session_state.last_question = question
        handle_question(question.strip())
        st.rerun()


if __name__ == "__main__":
    main()
