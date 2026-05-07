"""
Text2SQL 子图构建器
基于 LangGraph 构建的 Text2SQL 工作流。

流程: START → guardrails → [条件路由: proceed/end]
      → query_analysis → sql_generation → sql_validation
      → [条件路由: retry/execute] → sql_execution → format_answer → END
"""

from typing import Optional

from langgraph.graph import StateGraph, START, END
from langgraph.graph.state import CompiledStateGraph

from gustobot.application.agents.text2sql_sub_graph.guardrails import (
    create_guardrails_node,
)
from gustobot.application.agents.text2sql_sub_graph.query_analysis import (
    create_query_analysis_node,
)
from gustobot.application.agents.text2sql_sub_graph.sql_generation import (
    create_sql_generation_node,
)
from gustobot.application.agents.text2sql_sub_graph.sql_validation import (
    create_sql_validation_node,
)
from gustobot.application.agents.text2sql_sub_graph.sql_execution import (
    create_sql_execution_node,
)
from gustobot.application.agents.text2sql_sub_graph.format_answer import (
    create_answer_formatter_node,
)
from gustobot.application.agents.text2sql_sub_graph.states import (
    Text2SQLState,
    Text2SQLInputState,
    Text2SQLOutputState,
)
from gustobot.infrastructure.core.logger import get_logger

logger = get_logger(service="text2sql_builder")


def _route_after_guardrails(state: Text2SQLState) -> str:
    """guardrails 后条件路由：proceed → 继续查询分析，end → 直接格式化输出。"""
    return "format_answer" if state.get("next_action") == "end" else "query_analysis"


def _should_retry_or_execute(state: Text2SQLState) -> str:
    """验证后条件路由：通过 → 执行，失败 → 重试或跳到执行（会被执行节点短路）。"""
    if state.get("is_valid", False):
        return "sql_execution"
    if state.get("retry_count", 0) < state.get("max_retries", 3):
        return "sql_generation"
    return "sql_execution"


def build_text2sql_subgraph(
    connection_string: Optional[str] = None,
    db_type: str = "MySQL",
) -> CompiledStateGraph:
    """
    构建 Text2SQL 子图工作流。

    Parameters
    ----------
    connection_string : Optional[str]
        数据库连接字符串，为 None 时使用 settings 默认配置。
    db_type : str
        数据库类型，默认 "MySQL"。
    """
    logger.info("构建 Text2SQL 子图")

    # 创建各节点（LLM 由各节点内部通过 get_llm() 获取）
    """创建 Guardrails 节点，负责判断问题是否在数据库范围内。"""
    guardrails = create_guardrails_node()
    """创建 Query Analysis 节点，负责解析问题，提取查询条件。"""
    query_analysis = create_query_analysis_node()
    """创建 SQL Generation 节点，负责根据查询条件，生成 SQL 查询语句。"""
    sql_generation = create_sql_generation_node(db_type=db_type)
    """创建 SQL Validation 节点，负责验证生成的 SQL 查询语句是否合法。"""
    sql_validation = create_sql_validation_node(db_type=db_type)
    """创建 SQL Execution 节点，负责执行 SQL 查询语句。"""
    sql_execution = create_sql_execution_node(connection_string=connection_string)
    """创建 Answer Formatter 节点，负责格式化执行结果，生成最终输出。"""
    format_answer = create_answer_formatter_node()

    # 构建状态图
    builder = StateGraph(
        Text2SQLState,
        input=Text2SQLInputState,
        output=Text2SQLOutputState,
    )

    # 注册节点
    builder.add_node("guardrails", guardrails)
    builder.add_node("query_analysis", query_analysis)
    builder.add_node("sql_generation", sql_generation)
    builder.add_node("sql_validation", sql_validation)
    builder.add_node("sql_execution", sql_execution)
    builder.add_node("format_answer", format_answer)

    # 连接边
    builder.add_edge(START, "guardrails")

    # guardrails 条件路由：proceed → 查询分析，end → 直接格式化
    builder.add_conditional_edges(
        "guardrails",
        _route_after_guardrails,
        {
            "query_analysis": "query_analysis",
            "format_answer": "format_answer",
        },
    )

    builder.add_edge("query_analysis", "sql_generation")
    builder.add_edge("sql_generation", "sql_validation")

    # 验证后条件路由：通过→执行，失败→重试或执行（短路）
    builder.add_conditional_edges(
        "sql_validation",
        _should_retry_or_execute,
        {
            "sql_execution": "sql_execution",
            "sql_generation": "sql_generation",
        },
    )

    builder.add_edge("sql_execution", "format_answer")
    builder.add_edge("format_answer", END)

    return builder.compile()


# =============================================================================
# Text2SQL 子图流程图（每个节点的输入/输出/是否用 LLM）
# =============================================================================
#
#  输入: {"question": "川菜有多少道"}
#
#  START
#    │
#    ▼
#  ┌─────────────────────────────────────────────────────────┐
#  │ guardrails（⚠️ 关键词+LLM+代码）                        │
#  │                                                         │
#  │ 输入: question                                          │
#  │                                                         │
#  │ 第1层: 关键词匹配（纯代码）                              │
#  │   "多少" 命中 → 直接通过                                 │
#  │                                                         │
#  │ 第2层: LLM 范围判定（用 LLM）                            │
#  │   "今天天气" → LLM 判断超出范围 → end → 拒绝             │
#  │                                                         │
#  │ 第3层: Schema 检索（纯代码）                             │
#  │   从 MySQL INFORMATION_SCHEMA 读取表结构                 │
#  │   按关键词过滤相关表（评分排序，最多6张）                 │
#  │                                                         │
#  │ 输出: next_action, schema_context                       │
#  └────────────────────────────┬────────────────────────────┘
#                               │
#               ┌───────────────┴───────────────┐
#               ▼                               ▼
#          proceed                           end
#               │                               │
#               ▼                               ▼
#  ┌─────────────────────────┐    ┌─────────────────────────┐
#  │ query_analysis（✅ LLM） │    │ format_answer           │
#  │                         │    │ 输出拒绝消息 → END       │
#  │ 输入: question          │    └─────────────────────────┘
#  │        schema_context   │
#  │                         │
#  │ 处理: LLM 解析问题      │
#  │                         │
#  │ 输出: analysis          │
#  │   query_intent          │
#  │   required_tables       │
#  │   required_columns      │
#  │   join_conditions       │
#  │   filter_conditions     │
#  │   aggregation           │
#  │   order_by              │
#  └────────────┬────────────┘
#               │
#               ▼
#  ┌─────────────────────────┐
#  │ sql_generation（✅ LLM） │
#  │                         │
#  │ 输入: question          │
#  │        schema_context   │
#  │        analysis         │
#  │                         │
#  │ 处理: LLM 生成 SQL      │
#  │                         │
#  │ 输出: sql_query         │
#  │   "SELECT COUNT(*)      │
#  │    FROM recipes r       │
#  │    JOIN cuisines c      │
#  │    ON r.cuisine_id=c.id │
#  │    WHERE c.name='川菜'" │
#  └────────────┬────────────┘
#               │
#               ▼
#  ┌─────────────────────────┐
#  │ sql_validation（❌ 代码）│
#  │                         │
#  │ 输入: sql_query         │
#  │        schema_context   │
#  │                         │
#  │ 处理:                   │
#  │   1. 语法检查（解析器）  │
#  │   2. 安全检查（禁DROP）  │
#  │   3. 表名校验            │
#  │                         │
#  │ 输出: is_valid, errors  │
#  └────────────┬────────────┘
#               │
#       ┌───────┴───────┐
#       ▼               ▼
#   is_valid=True   is_valid=False
#       │               │
#       │          retry<3?
#       │          ├── Yes → 回到 sql_generation（重试）
#       │          └── No  → 强制执行（会被拦截）
#       ▼
#  ┌─────────────────────────┐
#  │ sql_execution（❌ 代码） │
#  │                         │
#  │ 输入: sql_query         │
#  │                         │
#  │ 处理: pymysql 执行 SQL  │
#  │                         │
#  │ 输出: query_result      │
#  │   columns: ["dish_count"]│
#  │   rows: [{dish_count:128}]│
#  └────────────┬────────────┘
#               │
#               ▼
#  ┌─────────────────────────┐
#  │ format_answer（✅ LLM）  │
#  │                         │
#  │ 输入: question          │
#  │        query_result     │
#  │        analysis         │
#  │                         │
#  │ 处理: LLM 格式化回答    │
#  │                         │
#  │ 输出: answer            │
#  │   "川菜共有 128 道菜。" │
#  └────────────┬────────────┘
#               │
#               ▼
#              END
#
#  输出: {"answer": "川菜共有 128 道菜。"}
#
#  LLM 调用次数: 3~4 次（query_analysis + sql_generation + format_answer
#                       + 可能的 guardrails LLM 判定）
#  MySQL 调用: 2 次（Schema 检索 + SQL 执行）
