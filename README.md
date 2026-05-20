# 本地RAG知识库问答系统（Tiny-RAG）

完全离线运行的 RAG（检索增强生成）知识库问答系统。上传 PDF/TXT 文档 → 自动构建向量知识库 → 提问 → LLM 基于你的文档生成回答。数据不出本地，无需付费 API。

## 功能

- 支持 PDF / TXT 文档上传和解析
- 文档智能分段 + HuggingFace 嵌入向量化 + FAISS 向量检索
- 通过 Ollama 调用本地大模型（Qwen2.5）生成回答
- 展示引用来源（可追溯到原文具体片段）
- 向量库持久化保存（关闭浏览器不丢失）
- **无需GPU，普通笔记本CPU即可运行**

## 技术栈

| 层级 | 技术 | 说明 |
|------|------|------|
| 文档处理 | PyMuPDF + LangChain | PDF文本提取、智能分段 |
| 向量嵌入 | HuggingFace BGE-Small-Zh | 中文语义向量化（100MB模型） |
| 向量检索 | FAISS | Facebook开源向量搜索库 |
| 语言模型 | Ollama + Qwen2.5:0.5B | 本地推理，~400MB显存 |
| 界面 | Streamlit | Web交互界面 |

## RAG 工作流程

```
用户上传PDF/TXT
    ↓
文档加载（PyMuPDFLoader / TextLoader）
    ↓
智能切分（RecursiveCharacterTextSplitter，512字符/块）
    ↓
向量化（BGE-Small-Zh → 768维向量）
    ↓
存入FAISS索引（持久化到本地）
    ↓
用户提问 → 向量检索Top-3相关块
    ↓
组装Prompt（上下文 + 问题 + 指令）
    ↓
Ollama Qwen2.5生成回答
    ↓
返回答案 + 引用来源
```

## 安装

### 第一步：安装 Ollama

1. 访问 [ollama.com](https://ollama.com) 下载并安装
2. 安装完成后，Ollama 会在后台自动启动
3. 打开终端，下载模型：

```bash
# 下载最小的Qwen模型（推荐，约400MB）
ollama pull qwen2.5:0.5b

# 或下载更好的版本（约1GB）
ollama pull qwen2.5:1.5b
```

4. 验证模型是否安装成功：

```bash
ollama list
# 输出中应该能看到 qwen2.5:0.5b
```

### 第二步：安装 Python 依赖

```bash
# 进入项目目录
cd tiny_rag

# 安装依赖（清华镜像）
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

注意：首次运行时会自动下载嵌入模型 `bge-small-zh`（约100MB），请耐心等待。

## 使用

### 启动系统

```bash
streamlit run app.py
```

浏览器会自动打开 http://localhost:8501

### 使用步骤

1. **上传文档**：左侧边栏 → 选择 PDF/TXT 文件 → 点击"构建知识库"
2. **等待向量化**：系统自动进行文档解析、分段、向量化（100页PDF约需30秒）
3. **提问**：在底部输入框输入问题 → 回车或点击发送
4. **查看结果**：系统显示AI回答，可展开查看引用的原文片段

### 修改配置

编辑 `config.py` 文件可以修改：

```python
EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh"  # 嵌入模型
LLM_MODEL_NAME = "qwen2.5:0.5b"              # LLM模型
CHUNK_SIZE = 512                              # 文档块大小
TOP_K = 3                                     # 检索数量
```

### 各模块独立运行

```bash
# 测试文档加载和切分
python document_loader.py

# 测试向量存储和检索
python vector_store.py

# 测试RAG链（需Ollama运行中）
python llm_chain.py
```

## 项目结构

```
tiny_rag/
├── app.py               # Streamlit Web界面（主入口）
├── config.py            # 全局配置文件
├── document_loader.py   # 文档加载与切分模块
├── vector_store.py      # FAISS向量存储与检索模块
├── llm_chain.py         # RAG检索增强生成链 + Ollama管理
├── requirements.txt     # Python依赖
├── README.md            # 本文档
├── faiss_index/         # 向量库持久化存储（自动生成）
└── uploaded_docs/       # 用户上传文档暂存（自动生成）
```

## 常见问题

**Q: Ollama 模型下载很慢怎么办？**
A: 模型托管在 Ollama 官方服务器，国内下载可能较慢。可尝试：
- 使用代理
- 或者换用更小的模型：`ollama pull qwen2.5:0.5b`

**Q: 提示 "Ollama 未运行"？**
A: 打开 Ollama 桌面应用，或者在终端运行 `ollama serve`。

**Q: 没有安装 Ollama 能用吗？**
A: 系统仍可运行。知识库构建和向量检索完全独立于 Ollama。提问时，系统会展示检索到的原文片段作为"回退模式"回答（而非LLM生成回答）。

**Q: 向量化的速度很慢？**
A: CPU推理确实比GPU慢。100页PDF约需30-60秒。这是正常的，向量化只需做一次，结果会保存到本地。

**Q: 如何提高回答质量？**
A: 三方面优化：
1. 换更好的LLM模型（如 `qwen2.5:1.5b` 或 `qwen2.5:7b`）
2. 换更好的嵌入模型（如 `m3e-base`）
3. 调整 `CHUNK_SIZE` 和 `TOP_K` 参数

## Prompt 模板

```
你是一个基于文档的知识助手。
请严格根据以下提供的资料回答问题。

要求：
1. 如果资料中有明确答案，直接引用并总结。
2. 如果资料中部分涉及，说明"根据资料"并给出已有信息。
3. 如果资料中完全没有相关信息，请回答"根据现有资料无法回答此问题"。
4. 回答简洁、准确，不要编造资料中没有的内容。

【参考资料】
{检索到的文档块内容}

【用户问题】
{用户输入的问题}

【回答】
```

这个模板的设计要点：
- 明确角色定位
- 严格约束数据来源（防止幻觉）
- 定义边缘情况的处理方式
- 要求简洁准确的回答风格

## 简历描述参考

见项目根目录的 `RESUME_CHATCHAT.md`。
