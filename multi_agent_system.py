"""
多智能体系统 — 基于 LangGraph + DeepSeek API
=============================================
包含：规划者(Planner) → 执行者(Executor) → 评审者(Reviewer)
工具：Tavily搜索 / 计算器 / 文件写入
特性：记忆组件 + LangSmith追踪 + Gradio界面
"""

import os
import json
import operator
import re
import sys
from typing import Annotated, TypedDict, Literal, Any
from html import unescape as _html_unescape
from urllib.parse import unquote as _url_decode
from dotenv import load_dotenv

# ── 修复 Windows GBK 终端无法输出 emoji 的问题 ─────────────
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

load_dotenv()

# ── 禁用系统代理（解决 Windows 代理导致 SSL EOF 错误）──────
for _key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ[_key] = ""
os.environ.setdefault("NO_PROXY", "*")
os.environ.setdefault("no_proxy", "*")

# ── LangSmith 追踪 ──────────────────────────────────────────
# 兼容新旧两种环境变量命名（LANGSMITH_* 和 LANGCHAIN_*）
def _get_env(*keys: str, default: str = "") -> str:
    """从多个候选环境变量名中读取值（取第一个存在的）"""
    for k in keys:
        val = os.getenv(k)
        if val:
            return val
    return default

# 代理环境下 LangSmith 会超时挂起，默认关闭追踪
# 如果你的网络可以直连 api.smith.langchain.com，请在 .env 中设置 LANGSMITH_TRACING=true
_langsmith_tracing = _get_env("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", default="false")
if _langsmith_tracing.lower() == "true":
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    _langsmith_key = _get_env("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY")
    if _langsmith_key:
        os.environ.setdefault("LANGCHAIN_API_KEY", _langsmith_key)
    _langsmith_project = _get_env("LANGSMITH_PROJECT", "LANGCHAIN_PROJECT", default="multi-agent-system")
    os.environ.setdefault("LANGCHAIN_PROJECT", _langsmith_project)
else:
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    # 移除可能残留的 API Key，避免 LangChain 仍然尝试连接
    os.environ.pop("LANGCHAIN_API_KEY", None)
    os.environ.pop("LANGSMITH_API_KEY", None)

# ── LangChain / LangGraph ────────────────────────────────────
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import (
    BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
)
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

# ── Gradio ───────────────────────────────────────────────────
try:
    import gradio as gr
except ImportError:
    gr = None

# ── HTTP 客户端（禁用代理）───────────────────────────────────
import httpx

# ============================================================
# 1. 状态定义
# ============================================================
class AgentState(TypedDict):
    """多智能体系统的全局状态"""
    messages: Annotated[list[BaseMessage], operator.add]
    user_task: str                          # 用户原始任务
    plan: list[str]                         # 规划者分解的步骤列表
    current_step_index: int                 # 当前正在执行的步骤下标
    execution_results: list[dict]           # 每步执行结果
    retry_count: int                        # 当前步骤重试次数
    max_retries: int                        # 最大重试次数（默认2）
    reviewer_feedback: str                  # 评审者的反馈
    final_answer: str                       # 最终回答
    next_node: str                          # 路由决策
    user_memory: dict[str, str]             # 记忆：存储用户关键信息


# ============================================================
# 2. 工具定义
# ============================================================
# 用于工具调用的代理绕过 HTTP 客户端（懒加载）
_search_client = None

def _get_search_client():
    """懒加载搜索客户端，避免模块导入时创建 httpx 连接池"""
    global _search_client
    if _search_client is None:
        _search_client = httpx.Client(proxy=None, trust_env=False, timeout=15.0)
    return _search_client

def _clean_content(text: str, max_len: int = 300) -> str:
    """清洗搜索返回内容：URL解码 → 去除HTML标签 → 截断"""
    # 1. URL 解码（%20 → 空格 等）
    text = _url_decode(text)
    # 2. HTML 实体解码（&#x...; &amp; 等）
    text = _html_unescape(text)
    # 3. 去除 HTML/XML 标签（<tag>、</tag>、<tag attr="...">）
    text = re.sub(r"<[^>]*>", "", text)
    # 4. 去除 CSS 样式块残留（花括号内容）
    text = re.sub(r"\{[^}]*\}", "", text)
    # 5. 合并多余空白
    text = re.sub(r"\s+", " ", text).strip()
    # 6. 如果清洗后全是无意义字符，返回提示
    if len(text) < 10:
        return "[无有效文本内容]"
    return text[:max_len]

@tool
def tavily_search(query: str) -> str:
    """
    使用 Tavily API 搜索互联网信息（绕过代理直连）。
    参数 query: 搜索查询字符串
    返回搜索结果摘要
    """
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        return "[搜索工具] 未设置 TAVILY_API_KEY 环境变量，请在 .env 中配置。"
    try:
        resp = _get_search_client().post(
            "https://api.tavily.com/search",
            json={
                "api_key": api_key,
                "query": query,
                "search_depth": "basic",
                "max_results": 5,
            },
        )
        if resp.status_code != 200:
            return f"[搜索工具] API 返回错误 {resp.status_code}: {resp.text[:200]}"
        data = resp.json()
        results = data.get("results", [])
        if not results:
            return f"未找到与 '{query}' 相关的结果。"
        lines = [f"搜索 '{query}' 的结果："]
        for i, r in enumerate(results, 1):
            title = r.get("title", "无标题")
            url = r.get("url", "")
            raw_content = r.get("content", "无内容")
            content = _clean_content(raw_content)
            lines.append(f"\n{i}. {title}\n   URL: {url}\n   摘要: {content}")
        return "\n".join(lines)
    except Exception as e:
        return f"[搜索工具] 出错: {str(e)}"


@tool
def calculator(expression: str) -> str:
    """
    执行加减乘除四则运算。
    参数 expression: 数学表达式字符串，如 "2 + 3 * 4" 或 "10 / 2"
    返回计算结果
    """
    # 安全检查：只允许数字、运算符、空格、小数点、括号
    allowed = set("0123456789+-*/.()% ")
    if not all(c in allowed for c in expression):
        return f"[计算器] 表达式包含不允许的字符。允许: 数字、+、-、*、/、(、)、.、%"
    try:
        # 使用 eval 的安全替代方案
        result = eval(expression, {"__builtins__": {}}, {})
        return f"[计算器] {expression} = {result}"
    except Exception as e:
        return f"[计算器] 计算出错: {str(e)}"


@tool
def file_writer(content: str, filename: str = "result.txt") -> str:
    """
    将内容写入文件。
    参数 content: 要写入的内容
    参数 filename: 文件名，默认为 result.txt
    返回写入结果
    """
    # 安全检查：只允许特定目录下的写入
    allowed_dir = os.path.dirname(os.path.abspath(__file__))
    filepath = os.path.join(allowed_dir, filename)
    # 防止路径穿越
    if not os.path.abspath(filepath).startswith(allowed_dir):
        return f"[文件写入] 不允许的路径: {filename}"
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        return f"[文件写入] 成功将 {len(content)} 个字符写入 {filepath}"
    except Exception as e:
        return f"[文件写入] 出错: {str(e)}"


TOOLS = [tavily_search, calculator, file_writer]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


# ============================================================
# 2b. RAG 模块 — 本地文档向量化检索
# ============================================================
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

class RAGManager:
    """
    本地 RAG 管理器。
    核心流程：加载文档 → 分块 → TF-IDF 向量化 → 余弦相似度检索。
    使用纯 numpy 实现，零额外依赖，支持中英文混合文档。
    """

    def __init__(self, docs_dir: str = "docs", index_dir: str = ".rag_index"):
        self.docs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), docs_dir)
        self.index_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), index_dir)
        self.chunks: list[str] = []
        self.metadata: list[dict] = []
        self.vocab: dict[str, int] = {}       # token → id
        self.idf: np.ndarray | None = None    # (vocab_size,)
        self.vectors: np.ndarray | None = None  # (n_chunks, vocab_size), normalized

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=80,
            separators=["\n\n", "\n", "。", ".", "！", "？", " ", ""],
        )

    # ── 分词：英文单词 + 中文 bigram ─────────────────────────
    @staticmethod
    def _tokenize(text: str) -> list[str]:
        tokens = []
        # 英文单词
        for m in re.finditer(r"[a-zA-Z_][a-zA-Z0-9_]*", text):
            tokens.append(m.group().lower())
        # 中文/数字/标点 bigram
        cleaned = re.sub(r"\s+", "", text)
        for i in range(len(cleaned) - 1):
            tokens.append(cleaned[i:i+2])
        return tokens

    # ── 构建索引 ─────────────────────────────────────────────
    def build_index(self, force: bool = False):
        """加载文档、分块、向量化、保存索引"""
        os.makedirs(self.docs_dir, exist_ok=True)
        os.makedirs(self.index_dir, exist_ok=True)

        # 如果索引已存在且不强制重建，直接加载
        idx_file = os.path.join(self.index_dir, "vectors.npy")
        meta_file = os.path.join(self.index_dir, "chunks.json")
        if not force and os.path.exists(idx_file) and os.path.exists(meta_file):
            return self._load_index()

        # 1. 加载文档
        docs = self._load_documents()
        if not docs:
            print("[RAG] docs/ 目录为空，创建示例文档供测试...")
            self._create_sample_doc()
            docs = self._load_documents()
        print(f"[RAG] 加载了 {len(docs)} 篇文档")

        # 2. 分块
        self.chunks = []
        self.metadata = []
        for doc in docs:
            doc_chunks = self.text_splitter.split_text(doc["content"])
            for i, chunk in enumerate(doc_chunks):
                self.chunks.append(chunk)
                self.metadata.append({"source": doc["source"], "chunk_idx": i})
        print(f"[RAG] 分割为 {len(self.chunks)} 个块")

        # 3. 构建词汇表
        self._build_vocab()
        print(f"[RAG] 词汇表大小: {len(self.vocab)}")

        # 4. 计算 TF-IDF 向量
        self._compute_tfidf()
        print(f"[RAG] 向量矩阵: {self.vectors.shape}")

        # 5. 保存
        self._save_index()
        return self

    # ── 检索 ─────────────────────────────────────────────────
    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """检索最相关的 top_k 个文档块"""
        if self.vectors is None or len(self.chunks) == 0:
            return [{"content": "[RAG] 索引为空，请先放入文档到 docs/ 目录", "source": "", "score": 0.0}]

        # 查询向量
        q_vec = self._query_vector(query)
        # 余弦相似度（向量已 L2 归一化）
        scores = np.dot(self.vectors, q_vec)
        # Top-K
        top_indices = np.argsort(scores)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append({
                    "content": self.chunks[idx],
                    "source": self.metadata[idx]["source"],
                    "score": float(scores[idx]),
                })
        return results

    # ── 动态添加内容 ─────────────────────────────────────────
    def ingest(self, content: str, source: str = "user_input"):
        """动态添加新内容到索引"""
        new_chunks = self.text_splitter.split_text(content)
        for i, chunk in enumerate(new_chunks):
            self.chunks.append(chunk)
            self.metadata.append({"source": source, "chunk_idx": i})
        # 增量重建索引（简单方案：全量重建）
        self._build_vocab()
        self._compute_tfidf()
        self._save_index()

    # ── 内部方法 ─────────────────────────────────────────────
    def _load_documents(self) -> list[dict]:
        docs = []
        for fname in sorted(os.listdir(self.docs_dir)):
            fpath = os.path.join(self.docs_dir, fname)
            if not os.path.isfile(fpath):
                continue
            ext = os.path.splitext(fname)[1].lower()
            if ext not in (".txt", ".md", ".py", ".json", ".csv", ".log"):
                continue
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    content = f.read()
                if content.strip():
                    docs.append({"source": fname, "content": content})
            except Exception:
                pass
        return docs

    def _create_sample_doc(self):
        """创建示例文档，确保 RAG 目录不为空"""
        sample = os.path.join(self.docs_dir, "ai_basics.txt")
        with open(sample, "w", encoding="utf-8") as f:
            f.write("人工智能（Artificial Intelligence，简称 AI）是计算机科学的一个重要分支。\n\n"
                    "机器学习（Machine Learning）是人工智能的核心子领域，通过算法使计算机从数据中学习。\n\n"
                    "深度学习（Deep Learning）是机器学习的一个子集，使用多层神经网络处理复杂模式。\n\n"
                    "自然语言处理（NLP）使计算机能够理解和生成人类语言。大语言模型（LLM）如 DeepSeek、"
                    "GPT-4、Claude 等代表了 NLP 的前沿进展。\n\n"
                    "RAG（Retrieval-Augmented Generation）是一种结合信息检索和文本生成的技术架构。\n"
                    "它先从知识库中检索相关文档片段，然后让大语言模型基于这些片段生成准确回答。\n\n"
                    "向量数据库（Vector Database）如 Chroma、FAISS、Pinecone 用于存储和检索高维嵌入向量。\n\n"
                    "Agent（智能体）是能够自主感知环境、做出决策、执行行动的 AI 系统。\n"
                    "多智能体系统由多个 Agent 协作完成复杂任务，常见架构包括 Planner-Executor-Reviewer。\n")
        print(f"[RAG] 已创建示例文档: {sample}")

    def _build_vocab(self):
        self.vocab = {}
        for chunk in self.chunks:
            for token in self._tokenize(chunk):
                if token not in self.vocab:
                    self.vocab[token] = len(self.vocab)

    def _compute_tfidf(self):
        n = len(self.chunks)
        v = len(self.vocab)
        # TF 矩阵
        tf = np.zeros((n, v), dtype=np.float32)
        for i, chunk in enumerate(self.chunks):
            tokens = self._tokenize(chunk)
            if not tokens:
                continue
            for token in tokens:
                if token in self.vocab:
                    tf[i, self.vocab[token]] += 1
            tf[i] /= len(tokens)  # 归一化

        # IDF
        df = np.sum(tf > 0, axis=0)
        self.idf = np.log((n + 1) / (df + 1)) + 1

        # TF-IDF + L2 归一化
        self.vectors = tf * self.idf
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1
        self.vectors = self.vectors / norms

    def _query_vector(self, query: str) -> np.ndarray:
        """计算查询的 TF-IDF 向量（仅 TF × 全局 IDF）"""
        v = len(self.vocab)
        q_tf = np.zeros(v, dtype=np.float32)
        tokens = self._tokenize(query)
        if not tokens:
            return q_tf
        for token in tokens:
            if token in self.vocab:
                q_tf[self.vocab[token]] += 1
        q_tf /= len(tokens)
        q_vec = q_tf * self.idf
        norm = np.linalg.norm(q_vec)
        return q_vec / norm if norm > 0 else q_vec

    def _save_index(self):
        idx_file = os.path.join(self.index_dir, "vectors.npy")
        meta_file = os.path.join(self.index_dir, "chunks.json")
        np.save(idx_file, self.vectors)
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump({
                "chunks": self.chunks,
                "metadata": self.metadata,
                "vocab": self.vocab,
                "idf": self.idf.tolist() if self.idf is not None else [],
            }, f, ensure_ascii=False)
        print(f"[RAG] 索引已保存到 {self.index_dir}/")

    def _load_index(self):
        idx_file = os.path.join(self.index_dir, "vectors.npy")
        meta_file = os.path.join(self.index_dir, "chunks.json")
        self.vectors = np.load(idx_file)
        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)
            self.chunks = meta["chunks"]
            self.metadata = meta["metadata"]
            self.vocab = meta["vocab"]
            self.idf = np.array(meta["idf"], dtype=np.float32)
        print(f"[RAG] 已从磁盘加载索引 ({len(self.chunks)} 块)")
        return self


# 全局 RAG 管理器（懒加载）
_rag_manager: RAGManager | None = None

def get_rag_manager() -> RAGManager:
    global _rag_manager
    if _rag_manager is None:
        _rag_manager = RAGManager()
        _rag_manager.build_index()
    return _rag_manager

# RAG 搜索工具
@tool
def rag_search(query: str) -> str:
    """
    搜索本地知识库（docs/ 目录中的文档），返回最相关的文档片段。
    适用于查找本地存储的文档、代码、笔记等内容。
    参数 query: 搜索查询
    返回相关文档片段及来源
    """
    try:
        rag = get_rag_manager()
        results = rag.search(query, top_k=3)
        if not results:
            return f"[RAG] 未在本地知识库中找到与 '{query}' 相关的内容。"
        lines = [f"[RAG] 搜索 '{query}' 的结果（共 {len(results)} 条）："]
        for i, r in enumerate(results, 1):
            src = r["source"]
            score = r["score"]
            content = r["content"][:400]
            lines.append(f"\n{i}. [来源: {src}] (相关度: {score:.2f})")
            lines.append(f"   {content}")
        return "\n".join(lines)
    except Exception as e:
        return f"[RAG] 搜索出错: {str(e)}"


# 注册 RAG 搜索工具
TOOLS.append(rag_search)
TOOLS_BY_NAME[rag_search.name] = rag_search

# ============================================================
# 3. LLM 初始化 (DeepSeek)
# ============================================================
def build_llm(temperature: float = 0) -> ChatOpenAI:
    """创建 LLM 实例，显式禁用代理以避免 Windows 系统代理干扰"""
    return ChatOpenAI(
        api_key=os.getenv("API_KEY"),
        base_url=os.getenv("BASE_URL", "https://api.deepseek.com/v1"),
        model=os.getenv("MODEL_NAME", "deepseek-chat"),
        temperature=temperature,
        http_client=httpx.Client(proxy=None, trust_env=False),
    )


# ============================================================
# 4. 节点实现
# ============================================================

# ── 4a. 规划者 ──────────────────────────────────────────────
PLANNER_SYSTEM = """你是一个任务规划专家。你的职责是将用户的请求分解为清晰的步骤列表。

规则：
1. 将任务分解为 **最多5个** 可执行的步骤。
2. 每一步必须具体、可操作，能由执行者完成。
3. 执行者可以使用以下工具：
   - rag_search: 搜索本地知识库（docs/ 目录中的文档），适合查找本地存储的资料
   - tavily_search: 搜索互联网上的最新信息
   - calculator: 执行加减乘除四则运算
   - file_writer: 将内容写入文件（默认 result.txt）
4. 注意：如果用户提到"本地知识库""文档""本地资料"等词，优先使用 rag_search。
   如果需要最新资讯或互联网信息，使用 tavily_search。
5. 如果任务需要保存结果到文件，在最后一步使用 file_writer。
6. 输出格式：每行一个步骤，以 "Step 1:", "Step 2:" 开头。

**重要**：如果用户提到了自己的姓名、偏好、职业等个人信息，请在计划末尾添加一行:
MEMORY: key1=value1, key2=value2

现在请分解以下任务，只输出步骤列表（不要其他内容）："""


def planner_node(state: AgentState) -> dict:
    """规划者节点：将用户任务分解为步骤列表"""
    llm = build_llm(temperature=0.3)
    user_task = state["user_task"]

    # 注入记忆上下文
    memory = state.get("user_memory", {})
    memory_hint = ""
    if memory:
        items = ", ".join(f"{k}={v}" for k, v in memory.items())
        memory_hint = f"\n\n[已知用户信息] {items}"

    response = llm.invoke([
        SystemMessage(content=PLANNER_SYSTEM),
        HumanMessage(content=user_task + memory_hint)
    ])

    plan_text = response.content
    print(f"\n{'='*60}\n[规划者] 原始输出:\n{plan_text}\n{'='*60}")

    # 解析步骤和记忆
    steps = []
    memory_updates = {}
    for line in plan_text.strip().split("\n"):
        line_stripped = line.strip()
        # 匹配步骤
        match = re.match(r"^Step\s*\d+[:：.\-)\s]+(.+)", line_stripped, re.IGNORECASE)
        if match:
            step_content = match.group(1).strip()
            if step_content and len(steps) < 5:
                steps.append(step_content)
        # 匹配记忆
        mem_match = re.match(r"^MEMORY[:：]\s*(.+)", line_stripped, re.IGNORECASE)
        if mem_match:
            for pair in mem_match.group(1).split(","):
                pair = pair.strip()
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    memory_updates[k.strip()] = v.strip()

    if not steps:
        steps = [user_task]  # 兜底：整个任务作为一步

    # 合并记忆
    new_memory = {**memory, **memory_updates}

    print(f"[规划者] 分解为 {len(steps)} 步: {steps}")
    if memory_updates:
        print(f"[规划者] 更新记忆: {memory_updates}")

    return {
        "plan": steps,
        "current_step_index": 0,
        "execution_results": [],
        "retry_count": 0,
        "max_retries": 2,
        "reviewer_feedback": "",
        "final_answer": "",
        "next_node": "executor",
        "user_memory": new_memory,
        "messages": [AIMessage(content=f"📋 计划已生成 ({len(steps)} 步):\n" + "\n".join(
            f"  Step {i+1}: {s}" for i, s in enumerate(steps)))],
    }


# ── 4b. 执行者 ──────────────────────────────────────────────
EXECUTOR_SYSTEM = """你是一个任务执行专家。你的职责是执行分配给你的步骤。

你可以使用以下工具：
- rag_search(query): 搜索本地知识库（docs/ 目录中的文档），适合查找本地存储的资料
- tavily_search(query): 搜索互联网上的最新信息
- calculator(expression): 进行四则运算，如 "2+3*4"
- file_writer(content, filename): 将内容写入文件，filename 默认为 "result.txt"

规则：
1. 严格按当前步骤执行，不要执行其他步骤。
2. 优先使用工具完成任务，如果不需要工具则直接给出结果。
3. 如果需要搜索本地资料，调用 rag_search。
4. 如果需要搜索互联网信息，调用 tavily_search。
5. 如果需要计算，调用 calculator。
6. 如果需要保存结果到文件，调用 file_writer。
7. 执行完毕后，用中文总结你做了什么、结果是什么。"""


def executor_node(state: AgentState) -> dict:
    """执行者节点：执行当前步骤，可调用工具"""
    llm = build_llm(temperature=0).bind_tools(TOOLS)

    plan = state["plan"]
    idx = state["current_step_index"]
    feedback = state.get("reviewer_feedback", "")
    results = state["execution_results"]

    if idx >= len(plan):
        return {"next_node": "reviewer", "messages": [AIMessage(content="所有步骤已执行完毕。")]}

    current_step = plan[idx]

    # 构建提示
    context = f"当前步骤 (Step {idx+1}/{len(plan)}): {current_step}"
    if feedback:
        context += f"\n\n⚠️ 上一轮评审反馈（请据此修正）: {feedback}"

    # 已执行步骤的上下文
    if results:
        context += "\n\n已完成的步骤结果:"
        for r in results:
            context += f"\n  Step {r['step']}: {r['result'][:200]}"

    print(f"\n[执行者] 执行 Step {idx+1}: {current_step}")

    messages = [SystemMessage(content=EXECUTOR_SYSTEM), HumanMessage(content=context)]
    response = llm.invoke(messages)

    # 处理工具调用
    tool_results = []
    if hasattr(response, "tool_calls") and response.tool_calls:
        for tc in response.tool_calls:
            tool_name = tc["name"]
            tool_args = tc["args"]
            print(f"  🔧 调用工具: {tool_name}({tool_args})")
            tool_func = TOOLS_BY_NAME.get(tool_name)
            if tool_func:
                try:
                    result = tool_func.invoke(tool_args)
                except Exception as e:
                    result = f"工具调用失败: {str(e)}"
                tool_results.append(result)
                print(f"  📤 工具结果: {result[:200]}")

    # 汇总执行结果
    if tool_results:
        execution_summary = "\n".join(tool_results)
    else:
        execution_summary = response.content if response.content else "步骤已完成（无需工具调用）"

    # 如果是最后一步且涉及文件写入，确保执行
    if idx == len(plan) - 1 and "file_writer" not in str(tool_results) and "file_writer" not in execution_summary:
        # 生成综合摘要并写入文件
        all_results = "\n".join(
            f"Step {r['step']}: {r['result']}" for r in results
        ) + f"\nStep {idx+1}: {execution_summary}"
        try:
            filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result.txt")
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(f"任务: {state['user_task']}\n\n执行结果:\n{all_results}")
            execution_summary += f"\n[文件写入] 结果已自动保存到 {filepath}"
        except Exception as e:
            execution_summary += f"\n[文件写入] 自动保存失败: {e}"

    # 记录结果
    new_results = results + [{"step": idx + 1, "task": current_step, "result": execution_summary}]

    return {
        "execution_results": new_results,
        "current_step_index": idx + 1,
        "retry_count": 0,  # 成功后重置重试计数
        "reviewer_feedback": "",
        "next_node": "reviewer",
        "messages": [AIMessage(content=f"✅ Step {idx+1} 完成:\n{execution_summary[:500]}")],
    }


# ── 4c. 评审者 ──────────────────────────────────────────────
REVIEWER_SYSTEM = """你是一个严格的质量评审专家。你的职责是验证执行者的结果。

评审标准：
1. 执行结果是否完整回应了当前步骤的要求？
2. 工具调用是否合理、结果是否正确？
3. 是否有遗漏或错误？

输出格式：
- 如果结果正确：输出 PASS
- 如果结果有问题：输出 FAIL: <具体问题描述和改进建议>

只输出 PASS 或 FAIL: ...，不要其他内容。"""


def reviewer_node(state: AgentState) -> dict:
    """评审者节点：验证执行结果，决定通过或重试"""
    llm = build_llm(temperature=0)

    plan = state["plan"]
    idx = state["current_step_index"] - 1  # executor 已递增
    retry_count = state["retry_count"]
    max_retries = state.get("max_retries", 2)
    results = state["execution_results"]

    if idx < 0 or idx >= len(results):
        return {"next_node": "end", "final_answer": "没有可评审的结果。"}

    current_result = results[-1]

    prompt = f"""请评审以下执行结果：

原始任务: {state['user_task']}
执行计划: {plan}
当前步骤: Step {idx+1}/{len(plan)}: {current_result['task']}
执行结果: {current_result['result']}
重试次数: {retry_count}/{max_retries}
"""

    print(f"\n[评审者] 评审 Step {idx+1} (重试 {retry_count}/{max_retries})")

    response = llm.invoke([
        SystemMessage(content=REVIEWER_SYSTEM),
        HumanMessage(content=prompt)
    ])

    verdict = response.content.strip()
    print(f"[评审者] 评审结果: {verdict}")

    is_pass = verdict.upper().startswith("PASS")

    if is_pass:
        # 通过 — 判断是否还有下一步
        next_idx = state["current_step_index"]
        if next_idx >= len(plan):
            # 全部完成
            summary = _build_final_summary(state)
            return {
                "final_answer": summary,
                "next_node": "end",
                "retry_count": 0,
                "reviewer_feedback": "",
                "messages": [AIMessage(content=f"🎉 全部步骤评审通过!\n\n{summary}")],
            }
        else:
            # 继续下一步
            return {
                "next_node": "executor",
                "retry_count": 0,
                "reviewer_feedback": "",
                "messages": [AIMessage(content=f"✅ Step {idx+1} 评审通过，继续下一步...")],
            }
    else:
        # 失败
        feedback = verdict.replace("FAIL:", "").replace("FAIL：", "").strip()
        if retry_count >= max_retries:
            # 超过最大重试次数，强制通过
            print(f"[评审者] 已达最大重试次数 {max_retries}，强制通过")
            next_idx = state["current_step_index"]
            if next_idx >= len(plan):
                summary = _build_final_summary(state)
                return {
                    "final_answer": summary,
                    "next_node": "end",
                    "retry_count": 0,
                    "reviewer_feedback": "",
                    "messages": [AIMessage(content=f"⚠️ 达到最大重试次数，强制结束。\n\n{summary}")],
                }
            return {
                "next_node": "executor",
                "retry_count": 0,
                "reviewer_feedback": "",
                "messages": [AIMessage(content=f"⚠️ 达到最大重试次数，跳至下一步")],
            }
        else:
            # 重试：回退 step_index
            # 移除失败的结果
            new_results = results[:-1]
            return {
                "execution_results": new_results,
                "current_step_index": state["current_step_index"] - 1,
                "retry_count": retry_count + 1,
                "reviewer_feedback": feedback,
                "next_node": "executor",
                "messages": [AIMessage(content=f"🔄 Step {idx+1} 需要重试 ({retry_count+1}/{max_retries}): {feedback}")],
            }


def _build_final_summary(state: AgentState) -> str:
    """构建最终总结"""
    task = state["user_task"]
    results = state["execution_results"]
    memory = state.get("user_memory", {})

    lines = [f"📌 任务: {task}\n", "📋 执行结果:"]
    for r in results:
        lines.append(f"\n  Step {r['step']}: {r['task']}")
        lines.append(f"  结果: {r['result'][:300]}")

    if memory:
        lines.append(f"\n🧠 已记住的用户信息: {memory}")

    return "\n".join(lines)


# ── 4d. 路由函数 ─────────────────────────────────────────────
def route_after_planner(state: AgentState) -> str:
    return state.get("next_node", "executor")


def route_after_executor(state: AgentState) -> str:
    return state.get("next_node", "reviewer")


def route_after_reviewer(state: AgentState) -> str:
    nxt = state.get("next_node", "end")
    if nxt == "end":
        return END
    return nxt


# ============================================================
# 5. 构建图
# ============================================================
def build_graph() -> StateGraph:
    """构建多智能体工作流图"""
    workflow = StateGraph(AgentState)

    # 添加节点
    workflow.add_node("planner", planner_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("reviewer", reviewer_node)

    # 设置入口
    workflow.set_entry_point("planner")

    # 添加边
    workflow.add_edge("planner", "executor")
    workflow.add_edge("executor", "reviewer")

    # 评审者条件路由：通过→结束或继续下一步，失败→重试
    workflow.add_conditional_edges(
        "reviewer",
        route_after_reviewer,
        {"executor": "executor", END: END}
    )

    return workflow


# ============================================================
# 6. 记忆系统 & Agent 运行器
# ============================================================
class MultiAgentSystem:
    """多智能体系统封装，提供记忆与对话接口"""

    def __init__(self):
        self.graph = build_graph()
        # MemorySaver 提供跨轮次的对话记忆（LangGraph checkpoint）
        self.checkpointer = MemorySaver()
        self.compiled = self.graph.compile(checkpointer=self.checkpointer)
        # 跨轮次的用户记忆存储
        self.user_memory: dict[str, str] = {}

    def run(self, user_input: str, thread_id: str = "default") -> str:
        """
        运行多智能体系统，处理用户输入。

        参数:
            user_input: 用户输入的任务
            thread_id: 线程ID，用于区分不同用户/会话
        返回:
            最终回答字符串
        """
        config = {"configurable": {"thread_id": thread_id}}

        initial_state = {
            "user_task": user_input,
            "plan": [],
            "current_step_index": 0,
            "execution_results": [],
            "retry_count": 0,
            "max_retries": 2,
            "reviewer_feedback": "",
            "final_answer": "",
            "next_node": "planner",
            "user_memory": self.user_memory,
            "messages": [HumanMessage(content=user_input)],
        }

        print(f"\n{'#'*60}")
        print(f"# 用户任务: {user_input}")
        print(f"{'#'*60}")

        # 运行图
        final_state = self.compiled.invoke(initial_state, config)

        # 更新持久记忆
        if final_state.get("user_memory"):
            self.user_memory = final_state["user_memory"]

        answer = final_state.get("final_answer", "系统未能生成回答。")
        return answer

    def chat(self, user_input: str, thread_id: str = "default") -> str:
        """对话接口（与 run 相同，别名）"""
        return self.run(user_input, thread_id)

    def get_memory(self) -> dict:
        """获取当前记忆"""
        return self.user_memory

    def clear_memory(self):
        """清除记忆"""
        self.user_memory = {}


# ============================================================
# 7. Gradio 界面
# ============================================================
# ── 自定义 CSS（现代 AI 对话风格）─────────────────────────────
_CUSTOM_CSS = """
/* ===== 全局 ===== */
.gradio-container {
    max-width: 100% !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif !important;
}
/* ===== 头部 ===== */
.header-bar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 12px 24px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    border-radius: 12px; margin-bottom: 16px; color: white;
}
.header-title { font-size: 1.3em; font-weight: 700; }
.header-subtitle { font-size: 0.85em; opacity: 0.85; margin-top: 2px; }
.header-tag {
    background: rgba(255,255,255,0.2); padding: 4px 12px;
    border-radius: 20px; font-size: 0.8em; display: inline-block; margin-left: 8px;
}
/* ===== 侧边栏 ===== */
.sidebar-box {
    background: #f8f9fa; border-radius: 12px; padding: 16px; margin-bottom: 12px;
    border: 1px solid #e9ecef;
}
.sidebar-box h3 { font-size: 0.9em; font-weight: 600; margin: 0 0 8px 0; color: #495057; }
.sidebar-box p, .sidebar-box li { font-size: 0.82em; color: #6c757d; margin: 2px 0; }
/* ===== 对话气泡 ===== */
.bubble-wrap { padding: 8px 0; }
/* ===== 输入区域 ===== */
.input-row { display: flex; gap: 8px; align-items: flex-end; }
/* ===== 状态指示灯 ===== */
.status-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 6px; }
.status-dot.online { background: #2ecc71; }
/* ===== 响应式 ===== */
@media (max-width: 768px) {
    .sidebar-col { display: none; }
}
"""

def create_gradio_ui():
    """创建现代化 AI 对话界面（兼容 Gradio 6.x）"""
    if gr is None:
        print("请安装 gradio: pip install gradio")
        return

    agent_system = MultiAgentSystem()

    # ── 对话处理 ──────────────────────────────────────────
    def respond(message: str, history: list) -> tuple:
        if not message or not message.strip():
            return history, ""
        try:
            response = agent_system.run(message.strip(), thread_id="gradio-session")
            new_history = list(history) if history else []
            new_history.append({"role": "user", "content": message})
            new_history.append({"role": "assistant", "content": response})
            return new_history, ""
        except Exception as e:
            new_history = list(history) if history else []
            new_history.append({"role": "user", "content": message})
            new_history.append({"role": "assistant", "content": f"**系统出错了**\n\n```\n{e}\n```"})
            return new_history, ""

    def refresh_memory_display():
        mem = agent_system.get_memory()
        if not mem:
            return "暂无记忆信息"
        return "\n".join(f"**{k}**: {v}" for k, v in mem.items())

    def clear_all_memory():
        agent_system.clear_memory()
        return "暂无记忆信息"

    def run_example(history: list, example_text: str) -> tuple:
        """直接运行示例任务"""
        try:
            response = agent_system.run(example_text, thread_id="gradio-session")
            new_history = list(history) if history else []
            new_history.append({"role": "user", "content": example_text})
            new_history.append({"role": "assistant", "content": response})
            return new_history, ""
        except Exception as e:
            new_history = list(history) if history else []
            new_history.append({"role": "user", "content": example_text})
            new_history.append({"role": "assistant", "content": f"**出错**: {e}"})
            return new_history, ""

    # ── 构建界面 ──────────────────────────────────────────
    with gr.Blocks(title="AgentFlow - 多智能体协作平台") as demo:

        # ---- 头部 ----
        gr.HTML("""
        <div class="header-bar">
            <div>
                <div class="header-title">AgentFlow</div>
                <div class="header-subtitle">
                    多智能体协作平台 · Planner → Executor → Reviewer
                </div>
            </div>
            <div style="text-align:right">
                <span class="header-tag">DeepSeek</span>
                <span class="header-tag">LangGraph</span>
            </div>
        </div>
        """)

        with gr.Row(equal_height=True):
            # ---- 左侧边栏 ----
            with gr.Column(scale=1, min_width=240, elem_classes="sidebar-col"):
                # 工具状态
                with gr.Accordion(" 可用的工具", open=False):
                    gr.Markdown("""
                    | 工具 | 说明 |
                    |------|------|
                    | rag_search | 本地知识库检索 |
                    | tavily_search | 互联网搜索 |
                    | calculator | 四则运算 |
                    | file_writer | 结果写入文件 |
                    """)

                # 记忆面板
                with gr.Accordion(" 记忆状态", open=True):
                    memory_display = gr.Markdown("暂无记忆信息")
                    with gr.Row():
                        refresh_mem_btn = gr.Button("刷新", size="sm")
                        clear_mem_btn = gr.Button("清除", size="sm")

                # 系统信息
                with gr.Accordion(" 关于", open=False):
                    gr.Markdown("""
                    **AgentFlow** 基于 LangGraph 构建，
                    采用 Planner-Executor-Reviewer
                    多智能体协作架构。

                    - 模型: DeepSeek
                    - 框架: LangGraph
                    - 追踪: LangSmith
                    """)

            # ---- 主对话区 ----
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    height=520,
                    placeholder="等待你的指令...",
                    elem_id="main-chat",
                )

                # 示例快捷按钮
                with gr.Row():
                    ex1 = gr.Button(" 计算 1+2+3 并保存", size="sm", variant="secondary")
                    ex2 = gr.Button(" 从本地知识库查AI定义", size="sm", variant="secondary")
                    ex3 = gr.Button(" 搜索互联网最新资讯", size="sm", variant="secondary")

                # 输入区
                with gr.Row(elem_classes="input-row"):
                    msg_input = gr.Textbox(
                        placeholder="输入你的任务，按 Enter 发送...",
                        scale=10,
                        lines=1,
                        show_label=False,
                        container=False,
                    )
                    send_btn = gr.Button("发送", variant="primary", scale=1, min_width=80)

        # ---- 底部提示 ----
        gr.Markdown(
            "*AgentFlow 可同时使用本地 RAG、互联网搜索、计算和文件存储 — 在输入框中描述你的需求即可*",
            elem_id="footer-hint",
        )

        # ── 事件绑定 ──────────────────────────────────────
        send_btn.click(
            fn=respond, inputs=[msg_input, chatbot], outputs=[chatbot, msg_input]
        )
        msg_input.submit(
            fn=respond, inputs=[msg_input, chatbot], outputs=[chatbot, msg_input]
        )

        # 示例按钮：直接运行预设任务
        ex1.click(
            fn=run_example,
            inputs=[chatbot, gr.State("计算 1+2+3 的结果，然后保存到 result.txt")],
            outputs=[chatbot, msg_input],
        )
        ex2.click(
            fn=run_example,
            inputs=[chatbot, gr.State("从本地知识库查询深度学习的定义，保存结果")],
            outputs=[chatbot, msg_input],
        )
        ex3.click(
            fn=run_example,
            inputs=[chatbot, gr.State("搜索人工智能最新进展，总结并保存")],
            outputs=[chatbot, msg_input],
        )

        refresh_mem_btn.click(fn=refresh_memory_display, inputs=None, outputs=[memory_display])
        clear_mem_btn.click(fn=clear_all_memory, inputs=None, outputs=[memory_display])

    return demo


# ============================================================
# 8. 主入口
# ============================================================
if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("  多智能体系统 — LangGraph + DeepSeek")
    print("=" * 60)

    # 检查环境
    api_key = os.getenv("API_KEY")
    if not api_key:
        print("❌ 请在 .env 文件中设置 API_KEY")
        sys.exit(1)

    print(f"✅ API_KEY 已配置")
    print(f"✅ BASE_URL: {os.getenv('BASE_URL', 'https://api.deepseek.com/v1')}")
    print(f"✅ MODEL: {os.getenv('MODEL_NAME', 'deepseek-chat')}")

    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    if tavily_key:
        print("✅ TAVILY_API_KEY 已配置（搜索功能可用）")
    else:
        print("⚠️  TAVILY_API_KEY 未配置（搜索功能将不可用）")

    langsmith_key = _get_env("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY")
    if langsmith_key:
        print("✅ LangSmith API Key 已配置（追踪已启用）")
    else:
        print("ℹ️  LangSmith API Key 未配置（追踪已禁用）")

    # 如果有命令行参数，直接在终端运行
    if len(sys.argv) > 1:
        task = " ".join(sys.argv[1:])
        agent = MultiAgentSystem()
        result = agent.run(task)
        print(f"\n{'='*60}")
        print("最终结果:")
        print(result)
    else:
        # 启动 Gradio 界面
        print("\n🚀 启动 Gradio 界面...")
        demo = create_gradio_ui()
        # 自动寻找空闲端口（7860 → 7861 → 7862 ...）
        port = 7860
        for _ in range(10):
            try:
                demo.launch(server_name="127.0.0.1", server_port=port, share=False, theme=gr.themes.Soft(), css=_CUSTOM_CSS)
                break
            except OSError:
                port += 1
        else:
            print("❌ 7860-7869 端口均被占用，请手动关闭占用程序或指定端口。")
