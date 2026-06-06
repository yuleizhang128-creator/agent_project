# 🤖 多智能体协作系统

基于 **LangGraph** + **DeepSeek API** 构建的多智能体系统，包含规划者、执行者、评审者三个智能体节点，支持工具调用、记忆、追踪和 Web 界面。

## 架构

```
用户输入
   ↓
┌──────────────────────────────────────────────┐
│                多智能体系统                     │
│                                              │
│  Planner ──→ Executor ──→ Reviewer           │
│  (规划者)     (执行者)      (评审者)            │
│     │            │             │              │
│     │       ┌────┴────┐    ┌──┴──┐           │
│     │    Search  Calc  File  PASS  FAIL      │
│     │    (搜索) (计算)(写入)  ↓     ↓(重试)     │
│     │                      END   Executor    │
│                                              │
│  记忆组件 ←→ LangSmith 追踪 ←→ Gradio UI      │
└──────────────────────────────────────────────┘
```

## 节点说明

| 节点 | 职责 | 工具 |
|------|------|------|
| **Planner** (规划者) | 将用户任务分解为 ≤5 个可执行步骤 | LLM 推理 |
| **Executor** (执行者) | 执行当前步骤，调用工具完成任务 | Tavily 搜索、计算器、文件写入 |
| **Reviewer** (评审者) | 验证执行结果，通过则继续，失败则要求重试（最多2次） | LLM 评审 |

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements_multi_agent.txt
```

### 2. 配置环境变量

编辑项目根目录的 `.env` 文件：

```env
# DeepSeek API（必填）
API_KEY=sk-your-deepseek-api-key
BASE_URL=https://api.deepseek.com/v1
MODEL_NAME=deepseek-chat

# Tavily 搜索（可选，用于互联网搜索功能）
TAVILY_API_KEY=tvly-your-tavily-api-key

# LangSmith 追踪（可选，用于调试和监控）
LANGCHAIN_API_KEY=ls__your-langsmith-api-key
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=multi-agent-system
```

> 免费获取 API Key:
> - DeepSeek: https://platform.deepseek.com/api_keys
> - Tavily: https://tavily.com （免费额度 1000次/月）
> - LangSmith: https://smith.langchain.com （免费个人版）

### 3. 运行

**启动 Gradio Web 界面：**

```bash
python multi_agent_system.py
```

然后在浏览器打开 http://127.0.0.1:7860

**命令行直接运行：**

```bash
python multi_agent_system.py "搜索量子计算最新进展，总结要点并保存到result.txt"
```

## 示例任务

在 Gradio 界面中尝试：

1. **搜索 + 保存**
   ```
   搜索人工智能在医疗领域的最新应用，总结3个要点，保存到result.txt
   ```

2. **计算 + 保存**
   ```
   计算 (2024 * 365) + (100 / 3) 的结果，并将计算过程保存到文件
   ```

3. **带记忆的对话**
   ```
   我叫张三，是软件工程师 → 系统记住你的名字和职业
   搜索Python最新版本 → 后续对话自动关联你的背景
   ```

4. **多步骤复杂任务**
   ```
   先搜索GPT-4o最新功能，再搜索Claude 4.5特性，对比两者优缺点，保存对比结果到result.txt
   ```

## 项目文件

| 文件 | 说明 |
|------|------|
| `multi_agent_system.py` | 主程序：图定义、节点、工具、Gradio UI |
| `requirements_multi_agent.txt` | Python 依赖列表 |
| `result.txt` | 执行结果输出文件（自动生成） |
| `.env` | 环境变量配置（需自行填写 API Key） |

## 关键设计

### 重试机制
评审者发现执行结果不正确时，会反馈给执行者重试，最多重试 **2次**。超过限制则强制通过，避免死循环。

### 记忆系统
- **短期记忆**: LangGraph `MemorySaver` — 保存对话历史，同一会话内上下文连续
- **长期记忆**: `user_memory` 字典 — 跨轮次记住用户姓名、偏好等关键信息

### 工具安全
- `calculator`: 仅允许数字和运算符，使用受限 `eval` 防止代码注入
- `file_writer`: 限制写入目录，防止路径穿越攻击

### LangSmith 追踪
设置 `LANGCHAIN_API_KEY` 后，每次图执行自动上报到 LangSmith，可在 https://smith.langchain.com 查看完整的执行链路、工具调用、token 消耗等。

## 自定义

### 修改模型
编辑 `.env` 中的 `MODEL_NAME`：
- `deepseek-chat` — DeepSeek V3（默认）
- `deepseek-reasoner` — DeepSeek R1 推理模型

### 添加新工具
在 `multi_agent_system.py` 中添加 `@tool` 装饰的函数，然后加入 `TOOLS` 列表即可。

### 调整最大重试次数
修改 `AgentState` 中 `max_retries` 的默认值（当前为 2）。

---

**Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>**
