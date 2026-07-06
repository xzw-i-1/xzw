# AgentForge 🛠️

> A lightweight, modular AI agent framework for building intelligent autonomous agents.

**AgentForge** 是一个从零构建的 AI Agent 框架，专注于可扩展性、清晰的架构和开发者体验。它展示了完整的 Agent 系统设计：工具系统、多层级记忆、任务规划、多 LLM 提供商支持，以及生产级工程实践。

> 这个项目是我 Agent 开发能力的完整展示——从架构设计到工程实现。

---

## ✨ 核心特性

| 特性 | 说明 |
|------|------|
| **🧩 模块化工具系统** | Pydantic 驱动的工具定义，支持继承、装饰器、动态注册 |
| **🧠 三层记忆架构** | 短期记忆（窗口缓存）、工作记忆（KV Store）、长期记忆（SQLite 持久化） |
| **📋 任务规划器** | 任务分解、依赖管理、进度追踪、批量执行 |
| **🔌 多 LLM 支持** | OpenAI / Anthropic / Ollama，可插拔的 Provider 抽象 |
| **⚡ Async 原生** | 全异步架构，支持流式响应 |
| **🛡️ 安全执行** | 沙箱计算、超时控制、错误隔离 |
| **📦 一键扩展** | 继承 `Tool` 或使用 `@tool` 装饰器即可添加自定义工具 |

---

## 🏗️ 架构设计

```
┌──────────────────────────────────────────────────────────┐
│                        Agent                             │
│   ┌─────────────┐  ┌────────────┐  ┌──────────────────┐ │
│   │  ToolSystem  │  │   Memory   │  │     Planner      │ │
│   │  ┌───────┐   │  │ ┌───────┐  │  │ ┌──────────────┐│ │
│   │  │Registry│   │  │ │Short  │  │  │ │Task Decompose││ │
│   │  ├───────┤   │  │ ├───────┤  │  │ ├──────────────┤│ │
│   │  │Execute │   │  │ │Working│  │  │ │Dependency    ││ │
│   │  ├───────┤   │  │ ├───────┤  │  │ ├──────────────┤│ │
│   │  │Safety │   │  │ │Long   │  │  │ │Progress      ││ │
│   │  └───────┘   │  │ └───────┘  │  │ └──────────────┘│ │
│   └──────┬───────┘  └─────┬──────┘  └────────┬─────────┘ │
└──────────┼────────────────┼──────────────────┼───────────┘
           │                │                  │
    ┌──────┴──────┐   ┌────┴────┐       ┌─────┴──────┐
    │  LLM Abstraction │  │  Tools  │       │ Exec Engine  │
    │ ┌─────┐┌───┐┌──┐│  │ ┌─────┐ │       │ ┌─────────┐│
    │ │Open ││Ant││Ol││  │ │Cal  │ │       │ │Iteration ││
    │ │ AI  ││hro││la││  │ ├─────┤ │       │ ├─────────┤│
    │ │     ││pic││ma││  │ │Search│ │       │ │Tool Loop ││
    │ └─────┘└───┘└──┘│  │ └─────┘ │       │ └─────────┘│
    └─────────────────┘  └─────────┘       └─────────────┘
```

### 设计哲学

- **接口优先**：每个子系统都有清晰的抽象基类，确保可替换性
- **渐进式复杂度**：从简单对话到复杂任务规划，同一套 API
- **安全第一**：工具执行有超时、错误隔离、沙箱计算
- **开发者体验**：完整的类型提示、装饰器支持、详细的日志

---

## 🚀 快速开始

### 安装

```bash
# 克隆仓库
git clone https://github.com/yourusername/agentforge.git
cd agentforge

# 安装核心依赖
pip install -e .

# 安装 LLM 提供商支持（按需）
pip install -e ".[openai]"       # OpenAI
pip install -e ".[anthropic]"    # Anthropic Claude
pip install -e ".[ollama]"       # Ollama (本地模型)
pip install -e ".[all]"          # 全部

# 安装开发工具
pip install -e ".[dev]"
```

### 一分钟上手

```python
import asyncio
from agentforge import Agent
from agentforge.core.llm import OpenAIProvider
from agentforge.tools.calculator import Calculator

async def main():
    # 创建 Agent
    agent = Agent(
        llm_provider=OpenAIProvider(model="gpt-4o-mini"),
        system_prompt="You are a helpful assistant.",
    )

    # 注册工具
    agent.register_tool(Calculator())

    # 运行
    response = await agent.run("What is 42 * 42?")
    print(response)  # 42 * 42 = 1764

asyncio.run(main())
```

---

## 📚 进阶用法

### 自定义工具（两种方式）

**方式一：继承 Tool 基类**

```python
from pydantic import BaseModel, Field
from agentforge.core.tool import Tool, ToolResult

class WeatherTool(Tool):
    name = "get_weather"
    description = "Get weather for a city"

    class Parameters(BaseModel):
        city: str = Field(description="City name")

    async def execute(self, city: str, **kwargs) -> ToolResult:
        # 你的业务逻辑
        return ToolResult.ok(f"Weather in {city}: Sunny, 25C")

agent.register_tool(WeatherTool())
```

**方式二：@tool 装饰器**

```python
from agentforge.core.tool import tool

@tool(name="reverse_text", description="Reverse a string")
async def reverse_text(text: str) -> str:
    return text[::-1]

agent.register_tool(reverse_text)
```

### 使用规划器

```python
from agentforge.core.config import Config

config = Config(
    planner_enabled=True,
    max_iterations=20,
)

agent = Agent(llm_provider=provider, config=config)
await agent.plan("Build a web scraper that extracts product prices")

# 查看计划
print(agent.planner.get_plan_context())

# 执行计划
result = await agent.execute_plan()
```

### 使用记忆系统

```python
from agentforge.core.memory import (
    MemoryItem, ShortTermMemory, LongTermMemory
)

# 短期记忆（对话缓存）
stm = ShortTermMemory(window=50)
await stm.add(MemoryItem(role="user", content="Hello"))

# 长期记忆（SQLite 持久化）
ltm = LongTermMemory(db_path="memories.db")
await ltm.add(MemoryItem(role="system", content="User prefers concise answers"))
results = await ltm.search("concise")
```

---

## 🧪 测试

```bash
# 安装测试依赖
pip install -e ".[dev]"

# 运行全部测试
pytest tests/ -v

# 运行带覆盖率的测试
pytest tests/ -v --cov=agentforge --cov-report=term

# 类型检查
mypy agentforge

# 代码风格
ruff check .
```

---

## 📁 项目结构

```
agentforge/
├── agentforge/
│   ├── __init__.py          # 包入口，版本信息
│   ├── __main__.py          # CLI 入口: python -m agentforge
│   ├── core/
│   │   ├── agent.py         # Agent 主类：编排核心循环
│   │   ├── tool.py          # 工具系统：Tool 基类、Registry、@tool 装饰器
│   │   ├── memory.py        # 记忆系统：短期 / 工作 / 长期记忆
│   │   ├── llm.py           # LLM 抽象：OpenAI / Anthropic / Ollama
│   │   ├── planner.py       # 规划器：任务分解、依赖管理、进度追踪
│   │   └── config.py        # 配置管理：环境变量 + 编程式配置
│   ├── tools/               # 内置工具
│   │   ├── calculator.py    # 安全数学计算器
│   │   ├── web_search.py    # Web 搜索
│   │   ├── file_ops.py      # 文件读写操作
│   │   └── python_exec.py   # Python 代码执行
│   └── memory/              # 记忆扩展
├── examples/                # 示例代码
│   ├── basic_agent.py       # 基础对话示例
│   ├── custom_tool.py       # 自定义工具示例
│   ├── memory_demo.py       # 记忆系统示例
│   └── research_agent.py    # 研究 Agent 示例
├── tests/
│   ├── test_tool.py         # 工具系统测试
│   ├── test_memory.py       # 记忆系统 + 规划器测试
│   └── test_imports.py      # 导入完整性测试
├── .github/workflows/       # CI/CD
├── pyproject.toml           # 项目配置
├── requirements.txt         # 依赖清单
├── LICENSE                  # MIT 协议
└── README.md                # 本文件
```

---

## 🔧 技术亮点

### 1. 干净的抽象层

每个子系统都有清晰的抽象基类，使得替换实现变得简单：

```python
# 添加新的 LLM 提供商 = 实现 2 个方法
class MyCustomProvider(BaseLLMProvider):
    async def chat(self, messages, tools=None, **kwargs) -> LLMResponse: ...
    async def chat_stream(self, messages, tools=None, **kwargs) -> AsyncGenerator: ...
```

### 2. 生产级工具执行

```python
# 内置安全特性
- 执行超时控制 (tool_timeout)
- 错误隔离 (每个工具独立 try/except)
- 执行时间追踪 (duration 监控)
- 参数校验 (Pydantic schema)
```

### 3. 三层记忆架构

| 类型 | 存储 | 用途 | 特征 |
|------|------|------|------|
| ShortTerm | 内存列表 | 对话上下文 | 滑动窗口，自动裁剪 |
| Working | 内存字典 | 任务状态 | KV 存储，快速存取 |
| LongTerm | SQLite | 持久化知识 | 文本搜索，归档清理 |

### 4. 智能规划器

- 自动任务分解（依赖 LLM 分析）
- 依赖图管理（DAG 执行顺序）
- 进度追踪（百分比 + 状态机）
- 容错处理（失败任务标记 + 跳过）

---

## 🎯 面试官视角

这个项目展示了以下工程能力：

1. **系统架构设计** — 清晰的模块划分和抽象层次
2. **Python 工程化** — 类型提示、异常处理、日志、配置管理
3. **异步编程** — asyncio、并发工具执行
4. **测试意识** — 单元测试、mock 测试、覆盖率
5. **API 设计** — 一致的接口、装饰器语法糖、直观的命名
6. **文档习惯** — 中文 + 英文文档、示例代码、架构图
7. **工程规范** — CI/CD、代码风格、类型检查

---

## 📄 License

MIT License — 详见 [LICENSE](LICENSE)

---

## 🤝 贡献

欢迎 PR、Issue 和讨论！这个项目还在持续进化中。
