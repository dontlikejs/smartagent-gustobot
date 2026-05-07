import asyncio
from types import SimpleNamespace
from typing import Any, Callable, Coroutine, Dict, List, Optional
from gustobot.application.agents.utils.llm_factory import get_llm

from gustobot.application.agents.rag_sub_graph.rag_states import QueryInputState
from gustobot.application.agents.rag_sub_graph.components.graph_rag.rag_modules import (
    GraphRAGRetrieval,
    HybridRetrievalModule,
    IntelligentQueryRouter,
    GenerationIntegrationModule,
    MilvusIndexConstructorModule,
    GraphDataPreparation,
)

from gustobot.config.settings import Settings
from gustobot.infrastructure.core.logger import get_logger

logger = get_logger(service="graphrag_query_node")


def create_graphrag_query_node(
    top_k: int = 5,
) -> Callable[[QueryInputState], Coroutine[Any, Any, Dict[str, Any]]]:
    """
    创建 GraphRAG 查询节点。

    内部初始化 IntelligentQueryRouter（路由 + 检索）
    通过 Settings 读取所有配置。

    Parameters
    ----------
    top_k : int
        每次检索返回的最大文档数，默认 5。
    """
    logger.info("正在创建 GraphRAG 查询节点")
    # config — SimpleNamespace 供属性访问（GraphRAGRetrieval / HybridRetrieval / Router / Indexing）
    _cfg = SimpleNamespace(
        neo4j_uri=Settings.NEO4J_URI,
        neo4j_user=Settings.NEO4J_USER,
        neo4j_password=Settings.NEO4J_PASSWORD,
        llm_model=Settings.LLM_MODEL,
    )
    # GraphDataPreparation 需要 dict（内部用 .get()）
    _neo4j_dict = {
        "uri": Settings.NEO4J_URI,
        "username": Settings.NEO4J_USER,
        "password": Settings.NEO4J_PASSWORD,
    }
    llm = get_llm(tags=["graphrag_query_node"])

    # 模块准备
    milvus_module = MilvusIndexConstructorModule()
    data_module = GraphDataPreparation(_neo4j_dict)
    graphrag_module = GraphRAGRetrieval(config=_cfg, llm_client=llm)
    generator_module = GenerationIntegrationModule()

    # hybrid_module 与 router_module 延迟到首次查询时初始化
    _initialized = False
    _init_lock = asyncio.Lock()
    _init_task: Optional[asyncio.Task[Any]] = None
    hybrid_module: HybridRetrievalModule | None = None
    router_module: IntelligentQueryRouter | None = None

    async def _ensure_initialized():
        """初始化：连接 Neo4j、加载数据、构建图索引与向量检索器。"""
        nonlocal _initialized, hybrid_module, router_module
        if _initialized:
            return

        async with _init_lock:
            if _initialized:
                return

            # 异步加载图数据 → 构建文档 → 分块
            await data_module.connect()
            await data_module.load_graph_data()
            await data_module.build_recipe_documents()
            data_module.chunk_documents()

            chunks = data_module.chunks
            if milvus_module is not None and chunks:
                hybrid_module = HybridRetrievalModule(
                    config=_cfg,
                    milvus_module=milvus_module,
                    data_module=data_module,
                    llm_client=llm,
                )
                hybrid_module.initialize(chunks)

            router_module = IntelligentQueryRouter(
                traditional_retrieval=hybrid_module,
                graph_rag_retrieval=graphrag_module,
                llm_client=llm,
                config=_cfg,
            )
            _initialized = True
            logger.info("GraphRAG 节点初始化完成（预热）")

    def _start_background_warmup() -> None:
        """在节点创建阶段启动后台预热，避免首个 GraphRAG 查询冷启动。"""
        nonlocal _init_task
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.warning("未检测到运行中的事件循环，跳过 GraphRAG 预热")
            return

        if _init_task is None or _init_task.done():

            async def _warmup() -> None:
                try:
                    await _ensure_initialized()
                except Exception as exc:
                    logger.error(f"GraphRAG 预热失败: {exc}")

            _init_task = loop.create_task(_warmup())
            logger.info("已触发 GraphRAG 后台预热任务")

    async def graphrag_query(state: QueryInputState) -> Dict[str, Any]:
        question = state.get("task", "")
        logger.info(f"GraphRAG 节点收到查询: {question}")

        errors: List[str] = []
        records: List[Dict[str, Any]] = []
        answer = ""
        strategy_used = ""

        try:
            await _ensure_initialized()
            assert router_module is not None, "router_module 初始化失败"

            # 1. 智能路由检索
            documents, analysis = await router_module.route_query(question, top_k=top_k)
            strategy_used = analysis.recommended_strategy.value
            logger.info(f"检索完成: 策略={strategy_used}, 文档数={len(documents)}")

            records = [
                {
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                }
                for doc in documents
            ]

            # 2. 生成回答
            if documents:
                answer = generator_module.generate_adaptive_answer(question, documents)
            else:
                answer = "未检索到相关文档，无法生成回答。"
                errors.append("GraphRAG 未检索到任何文档")

        except Exception as exc:
            logger.error(f"GraphRAG 查询失败: {exc}")
            errors.append(f"GraphRAG 查询异常: {exc}")

        return {
            "cyphers": [
                {
                    "task": question,
                    "statement": f"[GraphRAG:{strategy_used}]",
                    "parameters": state.get("query_parameters", {}),
                    "errors": errors,
                    "records": records if records else ["未检索到相关文档"],
                    "steps": ["graphrag_query"],
                }
            ],
            "summary": answer,
            "steps": ["graphrag_query"],
            "history": [
                {
                    "question": question,
                    "answer": answer,
                    "cyphers": [
                        {
                            "task": question,
                            "statement": f"[GraphRAG:{strategy_used}]",
                            "records": records if records else [],
                        }
                    ],
                }
            ],
        }

    _start_background_warmup()

    return graphrag_query


# =============================================================================
# 完整数据流：从原始文件到查询结果
# =============================================================================
#
#  ┌───────────────────────────────────────────────────────────────┐
#  │ 阶段1：数据工程（部署时，kg_generator）                        │
#  └───────────────────────────────────────────────────────────────┘
#
#  原始菜谱文件（Markdown）
#      │  dishes/vegetable_dish/皮蛋豆腐.md
#      │  "# 皮蛋豆腐的做法\n## 必备原料和工具\n- 皮蛋 2个..."
#      │
#      ▼
#  RecipeAgent.extract_recipe_info()         ← recipe_ai_agent.py:136
#      │  LLM 解析 → 返回 JSON → json.loads() → RecipeInfo
#      │
#      ▼
#  RecipeInfo
#      │  name="皮蛋豆腐", difficulty=1, category="素菜"
#      │  ingredients=[IngredientInfo(name="皮蛋", amount="2")]
#      │  steps=[CookingStep(step_number=1, description="剥壳切瓣")]
#      │
#      ▼
#  process_recipe()                          ← recipe_ai_agent.py:667
#      │  转成节点和关系
#      │  节点：Concept {nodeId:"201000001", conceptType:"Recipe", name:"皮蛋豆腐"}
#      │  关系：201000001 -[801000001]-> 201000002 (has_ingredient)
#      │
#      ▼
#  export_to_neo4j_csv()                     ← recipe_ai_agent.py:1135
#      │  生成 nodes.csv + relationships.csv + neo4j_import.cypher
#      │
#      ▼
#  手动执行 neo4j_import.cypher → Neo4j 有了数据
#
#  ┌───────────────────────────────────────────────────────────────┐
#  │ 阶段2：索引构建（首次查询时，graph_data_preparation + indexing）│
#  └───────────────────────────────────────────────────────────────┘
#
#  Neo4j（完整图数据）
#      │
#      ▼
#  data_module.load_graph_data()             ← graph_data_preparation.py:79
#      │  MATCH (r:Concept {conceptType:'Recipe'})     → self.recipes
#      │  MATCH (i:Concept {conceptType:'Ingredient'}) → self.ingredients
#      │  MATCH (s:Concept {conceptType:'CookingStep'})→ self.cooking_steps
#      │
#      ▼
#  GraphNode
#      │  GraphNode(node_id="201000001", name="皮蛋豆腐", properties={category:"素菜"})
#      │
#      ▼
#  data_module.build_recipe_documents()      ← graph_data_preparation.py:193
#      │  查询每个菜谱的食材和步骤 → 拼接成 Document
#      │
#      ▼
#  Document
#      │  page_content="# 皮蛋豆腐\n## 所需食材\n1.皮蛋(2个)..."
#      │  metadata={node_id:"201000001", recipe_name:"皮蛋豆腐", category:"素菜"}
#      │
#      ▼
#  data_module.chunk_documents()             ← graph_data_preparation.py:340
#      │  MarkdownHeaderTextSplitter（按标题切）
#      │  RecursiveCharacterTextSplitter（按500字符切）
#      │
#      ▼
#  chunks = [chunk1, chunk2, ...]
#      │
#      ├──→ hybrid_module.initialize(chunks) ← hybrid_retrieval.py:81
#      │    │
#      │    ├── BM25Retriever.from_documents(chunks)  ← BM25 关键词检索器
#      │    │
#      │    └── _build_graph_index()         ← hybrid_retrieval.py:108
#      │        │
#      │        ├── graph_indexing.create_entity_key_values(recipes, ingredients, cooking_steps)
#      │        │   ← graph_indexing.py:152
#      │        │   EntityKeyValue(name="皮蛋豆腐", keys=["皮蛋豆腐"], content="...")
#      │        │   → entities_kv_store["201000001"]
#      │        │   → key_to_entities["皮蛋豆腐"] = ["201000001"]
#      │        │
#      │        ├── _extract_relation_from_graph()  ← hybrid_retrieval.py:142
#      │        │   MATCH (source)-[r]->(target) → relationships
#      │        │
#      │        └── graph_indexing.create_relation_key_values(relationships)
#      │            ← graph_indexing.py:380
#      │            RelationKeyValue(keys=["801000001","食材搭配","皮蛋"], ...)
#      │            → relations_kv_store["rel_0"]
#      │            → key_to_relations["食材搭配"] = ["rel_0"]
#      │
#      └──→ rebuild_milvus_index.py（手动） → Milvus 向量索引
#
#  ┌───────────────────────────────────────────────────────────────┐
#  │ 阶段3：用户查询（每次请求）                                    │
#  └───────────────────────────────────────────────────────────────┘
#
#  用户："红烧肉怎么做"
#      │
#      ▼
#  graphrag_query()                          ← graph_rag/node.py:120
#      │
#      ▼
#  router_module.route_query(query)          ← intelligent_query_router.py:65
#      │
#      ├── HYBRID_SEARCH（简单查询）
#      │   │
#      │   ▼
#      │   hybrid_module.hybrid_search()     ← hybrid_retrieval.py:123
#      │   │
#      │   ├── dual_level_retrieval()        ← hybrid_retrieval.py:176
#      │   │   │
#      │   │   ├── extract_query_keywords()  ← hybrid_retrieval.py:219
#      │   │   │   LLM 提取：entity=["红烧肉"], topic=["做法"]
#      │   │   │
#      │   │   ├── entity_level_retrieval()  ← hybrid_retrieval.py:278
#      │   │   │   │
#      │   │   │   ├── graph_indexing.get_entities_by_key("红烧肉")
#      │   │   │   │   ← graph_indexing.py:353
#      │   │   │   │   key_to_entities["红烧肉"] → ["201000003"]
#      │   │   │   │   entities_kv_store["201000003"] → EntityKeyValue(...)
#      │   │   │   │
#      │   │   │   ├── _get_node_neighbors("201000003")
#      │   │   │   │   ← hybrid_retrieval.py:323
#      │   │   │   │   Neo4j 查一跳邻居：["五花肉","冰糖","生抽"]
#      │   │   │   │
#      │   │   │   └── _neo4j_entity_level_search()
#      │   │   │       ← hybrid_retrieval.py:343
#      │   │   │       Neo4j 全文索引兜底
#      │   │   │
#      │   │   └── topic_level_retrieval()   ← hybrid_retrieval.py:394
#      │   │       │
#      │   │       ├── graph_indexing.get_relations_by_key("做法")
#      │   │       │   ← graph_indexing.py:359
#      │   │       │   key_to_relations["做法"] → ["rel_5"]
#      │   │       │   relations_kv_store["rel_5"] → RelationKeyValue(...)
#      │   │       │
#      │   │       └── _neo4j_topic_level_search()
#      │   │           ← hybrid_retrieval.py:480
#      │   │           Neo4j 属性匹配兜底
#      │   │
#      │   └── vector_search_enhanced()      ← hybrid_retrieval.py:547
#      │       ├── BM25 关键词检索（内存）
#      │       ├── Milvus 向量检索
#      │       ├── RRF 融合打分（k=60）
#      │       └── _get_node_neighbors()     图信息增强
#      │
#      ├── GRAPH_RAG（需要推理）
#      │   │
#      │   ▼
#      │   graphrag_module.graph_rag_search() ← graph_rag_retrieval.py:143
#      │   │
#      │   ├── understand_graph_query()       ← graph_rag_retrieval.py:174
#      │   │   LLM 理解意图
#      │   │   → query_type=MULTI_HOP, source=["红烧肉"], target=["蔬菜"]
#      │   │
#      │   ├── multi_hop_traversal()          ← graph_rag_retrieval.py:310
#      │   │   Cypher 多跳遍历
#      │   │
#      │   ├── extract_knowledge_subgraph()   ← graph_rag_retrieval.py:430
#      │   │   提取子图
#      │   │
#      │   ├── graph_structure_reasoning()    ← graph_rag_retrieval.py:550
#      │   │   LLM 图结构推理
#      │   │
#      │   └── reverse_ingredient_search()    ← graph_rag_retrieval.py:700
#      │       反向食材搜索
#      │
#      └── COMBINED（复杂查询）
#          │
#          ▼
#          _combined_search()                 ← intelligent_query_router.py:214
#          ├── hybrid_search(query, top_k//2)
#          └── graph_rag_search(query, top_k//2)
#      │
#      ▼
#  _post_process_results()                   ← intelligent_query_router.py:254
#      │  Reranker 语义重排序
#      │
#      ▼
#  generator_module.generate_adaptive_answer() ← generation_integration.py
#      │  LLM 把检索文档组织成自然语言回答
#      │
#      ▼
#  返回 {"cyphers": [...], "summary": "红烧肉的做法是..."}
#
