"""
图索引模块

职责：把 Neo4j 图谱数据转成内存中的键值对索引，支持快速关键词查找。
被 hybrid_retrieval.py 调用，用于实体级检索和主题级检索。

核心设计：
- 实体索引：用实体名做键，EntityKeyValue 做值
- 关系索引：用关系类型+主题词+实体名做键，RelationKeyValue 做值
- 反向索引：关键词 → 实体/关系 ID 列表（支持快速查找）

关联模块：
- hybrid_retrieval.py — 调用本模块构建索引，使用 get_entities_by_key / get_relations_by_key 查询
- graph_rag_retrieval.py — GraphRAG 检索模块，也会用到图索引
"""

from collections import defaultdict
import json
from dataclasses import dataclass, field
from typing import List, Any, Dict
from gustobot.infrastructure.core.logger import get_logger

logger = get_logger(service="GraphIndexingModule")


@dataclass
class EntityKeyValue:
    """实体键值对 —— 图索引中实体的数据结构。

    示例：
        EntityKeyValue(
            entity_name="红烧肉",
            index_keys=["红烧肉"],                  # 索引键（用名字查找）
            content_value="菜谱名称：红烧肉\n菜系：川菜\n难度：中等",  # 内容（给 LLM 看）
            entity_type="recipe",
            metadata={"node_id": "001", "properties": {...}}
        )
    """

    entity_name: str  # 实体名称（如"红烧肉"）
    index_keys: List[str]  # 索引键列表（用这些键查找该实体）
    content_value: str  # 实体内容（详细描述，给 LLM 参考）
    entity_type: str  # 实体类型（recipe / ingredient / cooking_step）
    metadata: Dict[str, Any] = field(
        default_factory=dict
    )  # 附加元数据（node_id、properties 等）


@dataclass
class RelationKeyValue:
    """关系键值对 —— 图索引中关系的数据结构。

    示例：
        RelationKeyValue(
            relation_id="rel_001",
            index_keys=["REQUIRES", "食材搭配", "红烧肉_食材", "五花肉"],  # 多个索引键
            content_value="关系类型：REQUIRES\n源实体：红烧肉\n目标实体：五花肉",
            relation_type="REQUIRES",
            source_entity="红烧肉",
            target_entity="五花肉"
        )
    """

    relation_id: str  # 关系唯一 ID
    index_keys: List[str]  # 索引键列表（关系类型 + 主题词 + 实体名）
    content_value: str  # 关系内容（详细描述）
    relation_type: str  # 关系类型（REQUIRES / BELONGS_TO_CATEGORY 等）
    source_entity: str  # 源实体名称
    target_entity: str  # 目标实体名称
    metadata: Dict[str, Any] = field(default_factory=dict)  # 附加元数据


class GraphIndexingModule:
    """图索引模块 —— 把 Neo4j 图谱数据转成内存键值对索引。

    核心功能：
    1. create_entity_key_values()  — 为实体创建键值对（菜谱、食材、步骤）
    2. create_relation_key_values() — 为关系创建键值对（REQUIRES、BELONGS_TO 等）
    3. deduplicate_entities_and_relations() — 去重
    4. get_entities_by_key() — 按关键词查找实体
    5. get_relations_by_key() — 按关键词查找关系

    存储结构：
        entities_kv_store    — node_id → EntityKeyValue（实体存储）
        relations_kv_store   — relation_id → RelationKeyValue（关系存储）
        key_to_entities      — 关键词 → node_id 列表（实体反向索引）
        key_to_relations     — 关键词 → relation_id 列表（关系反向索引）
    """

    def __init__(self, config, llm_client):
        self.config = config
        self.llm_client = llm_client

        # 实体存储：node_id → EntityKeyValue
        self.entities_kv_store: Dict[str, EntityKeyValue] = {}

        # 关系存储：relation_id → RelationKeyValue
        self.relations_kv_store: Dict[str, RelationKeyValue] = {}

        # 实体反向索引：关键词 → node_id 列表
        # 例如："红烧肉" → ["node_001"]
        self.key_to_entities: Dict[str, List[str]] = defaultdict(list)

        # 关系反向索引：关键词 → relation_id 列表
        # 例如："食材搭配" → ["rel_001", "rel_002", ...]
        self.key_to_relations: Dict[str, List[str]] = defaultdict(list)

    @staticmethod
    def _get_value(item: Any, key: str, default: Any = None) -> Any:
        """兼容字典和对象属性访问。

        Neo4j 返回的数据可能是 dict 或对象，这个方法统一处理。
        """
        if isinstance(item, dict):
            return item.get(key, default)
        return getattr(item, key, default)

    def _generate_relation_index_keys(
        self,
        source_entity: EntityKeyValue,
        target_entity: EntityKeyValue,
        relation_type: str,
    ) -> List[str]:
        """为关系生成多个索引键，包含全局主题词。

        一个关系会有多个索引键，这样从不同角度都能找到它。

        示例：
            关系：红烧肉 -[REQUIRES]-> 五花肉
            生成的键：["REQUIRES", "食材搭配", "烹饪原料", "红烧肉_食材", "五花肉"]

        Args:
            source_entity: 源实体（如红烧肉）
            target_entity: 目标实体（如五花肉）
            relation_type: 关系类型（如 REQUIRES）

        Returns:
            索引键列表
        """
        keys = [relation_type]

        # 根据关系类型生成主题词
        if relation_type == "REQUIRES":
            # 菜谱-食材关系
            keys.extend(
                [
                    "食材搭配",
                    "烹饪原料",
                    f"{source_entity.entity_name}_食材",
                    target_entity.entity_name,
                ]
            )
        elif relation_type == "HAS_STEP":
            # 菜谱-步骤关系
            keys.extend(
                [
                    "制作步骤",
                    "烹饪方法",
                    f"{source_entity.entity_name}_步骤",
                ]
            )
        elif relation_type == "BELONGS_TO_CATEGORY":
            # 菜谱-分类关系
            keys.extend(
                [
                    "菜系分类",
                    f"{target_entity.entity_name}菜品",
                    target_entity.entity_name,
                ]
            )
        else:
            # 其他关系类型
            keys.extend(
                [
                    source_entity.entity_name,
                    target_entity.entity_name,
                ]
            )

        return keys

    def _llm_enhance_relation_keys(
        self,
        source_entity: EntityKeyValue,
        target_entity: EntityKeyValue,
        relation_type: str,
    ) -> List[str]:
        """用 LLM 增强关系索引键，生成更多主题词。

        当固定规则生成的键不够用时，调用 LLM 生成额外的主题关键词。

        Args:
            source_entity: 源实体
            target_entity: 目标实体
            relation_type: 关系类型

        Returns:
            LLM 生成的额外索引键列表
        """
        prompt = f"""
        分析以下实体关系，生成相关的主题关键词：

        源实体: {source_entity.entity_name} ({source_entity.entity_type})
        目标实体: {target_entity.entity_name} ({target_entity.entity_type})
        关系类型: {relation_type}

        请生成3-5个相关的主题关键词，用于索引和检索。
        返回JSON格式：{{"keywords": ["关键词1", "关键词2", "关键词3"]}}
        """
        try:
            logger.info(
                f"调用LLM增强关系索引键，关系类型：{relation_type}，源实体：{source_entity.entity_name}，目标实体：{target_entity.entity_name}"
            )

            response = self.llm_client.chat.completions.create(
                model=self.config.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,  # 越小越确定
                max_tokens=200,
            )

            raw_content = response.choices[0].message.content.strip()
            # 去除 LLM 可能返回的 Markdown 代码块标记
            if raw_content.startswith("```"):
                raw_content = raw_content.split("\n", 1)[-1]
                raw_content = raw_content.rsplit("```", 1)[0]
            result = json.loads(raw_content)
            keys = result.get("keywords", [])

            logger.info(f"LLM生成的关系索引键：{keys}")
            return keys
        except Exception as e:
            logger.error(f"LLM增强关系索引键失败: {e}")
            return []

    def _rebuild_key_mappings(self):
        """重建反向索引（关键词 → 实体/关系 ID）。

        去重后需要重建，因为删除了重复的实体/关系。
        """
        self.key_to_entities = defaultdict(list)
        self.key_to_relations = defaultdict(list)

        # 实体：每个索引键都指向该实体
        for entity_id, entity in self.entities_kv_store.items():
            for key in entity.index_keys:
                self.key_to_entities[key].append(entity_id)

        # 关系：每个索引键都指向该关系
        for rel_id, relation in self.relations_kv_store.items():
            for key in relation.index_keys:
                self.key_to_relations[key].append(rel_id)

    def create_entity_key_values(
        self,
        recipes: List[Any],
        ingredients: List[Any],
        cooking_steps: List[Any],
    ) -> Dict[str, EntityKeyValue]:
        """为实体创建键值对结构。

        遍历所有菜谱、食材、烹饪步骤，为每个实体创建 EntityKeyValue，
        存入 entities_kv_store 和 key_to_entities。

        Args:
            recipes: 菜谱列表（从 Neo4j 加载）
            ingredients: 食材列表
            cooking_steps: 烹饪步骤列表

        Returns:
            entities_kv_store（实体存储）
        """
        logger.info("开始创建实体键值对...")

        # 处理菜谱
        for recipe in recipes:
            node_id = self._get_value(recipe, "node_id")
            name = self._get_value(recipe, "name") or f"菜谱_{node_id}"

            # 拼接内容文本
            content_parts = [f"菜谱名称：{name}"]
            prop = self._get_value(recipe, "properties", {}) or {}
            if prop:
                if prop.get("description"):
                    content_parts.append(f"描述：{prop['description']}")
                if prop.get("category"):
                    content_parts.append(f"类别：{prop['category']}")
                if prop.get("cuisineType"):
                    content_parts.append(f"菜系：{prop['cuisineType']}")
                if prop.get("difficulty"):
                    content_parts.append(f"难度：{prop['difficulty']}")
                if prop.get("cooking_time"):
                    content_parts.append(f"烹饪时间：{prop['cooking_time']}分钟")

            content = "\n".join(content_parts)

            # 创建实体键值对
            entity = EntityKeyValue(
                entity_name=name,
                index_keys=[name],  # 用名字做索引键
                content_value=content,
                entity_type="recipe",
                metadata={
                    "node_id": node_id,
                    "properties": prop,
                },
            )

            # 存入存储和反向索引
            self.entities_kv_store[node_id] = entity
            self.key_to_entities[name].append(node_id)

        # 处理食材
        for ingredient in ingredients:
            node_id = self._get_value(ingredient, "node_id")
            name = self._get_value(ingredient, "name") or f"食材_{node_id}"

            content_parts = [f"食材名称：{name}"]
            prop = self._get_value(ingredient, "properties", {}) or {}
            if prop:
                if prop.get("category"):
                    content_parts.append(f"类别：{prop['category']}")
                if prop.get("nutrition"):
                    content_parts.append(f"营养信息：{prop['nutrition']}")
                if prop.get("storage"):
                    content_parts.append(f"存储方式：{prop['storage']}")

            content = "\n".join(content_parts)

            entity = EntityKeyValue(
                entity_name=name,
                index_keys=[name],
                content_value=content,
                entity_type="ingredient",
                metadata={
                    "node_id": node_id,
                    "properties": prop,
                },
            )

            self.entities_kv_store[node_id] = entity
            self.key_to_entities[name].append(node_id)

        # 处理烹饪步骤
        for step in cooking_steps:
            node_id = self._get_value(step, "node_id")
            name = self._get_value(step, "name") or f"烹饪步骤_{node_id}"

            content_parts = [f"烹饪步骤：{name}"]
            prop = self._get_value(step, "properties", {}) or {}
            if prop:
                if prop.get("description"):
                    content_parts.append(f"步骤描述：{prop['description']}")
                if prop.get("order"):
                    content_parts.append(f"步骤顺序：{prop['order']}")
                if prop.get("technique"):
                    content_parts.append(f"技巧：{prop['technique']}")
                if prop.get("time"):
                    content_parts.append(f"时间：{prop['time']}")

            content = "\n".join(content_parts)

            entity = EntityKeyValue(
                entity_name=name,
                index_keys=[name],
                content_value=content,
                entity_type="cooking_step",
                metadata={
                    "node_id": node_id,
                    "properties": prop,
                },
            )

            self.entities_kv_store[node_id] = entity
            self.key_to_entities[name].append(node_id)

        logger.info(f"完成创建实体键值对，当前实体数量：{len(self.entities_kv_store)}")
        return self.entities_kv_store

    def create_relation_key_values(
        self, relations: List[Any]
    ) -> Dict[str, RelationKeyValue]:
        """为关系创建键值对结构。

        遍历所有关系三元组 (source_id, target_id, relation_type)，
        为每个关系创建 RelationKeyValue，存入 relations_kv_store 和 key_to_relations。

        Args:
            relations: 关系三元组列表 [(source_id, target_id, relation_type), ...]

        Returns:
            relations_kv_store（关系存储）
        """
        logger.info("开始创建关系键值对...")

        for idx, (start_id, end_id, relation_type) in enumerate(relations):
            relation_id = f"relation_{idx}_{start_id}_{end_id}"

            # 查找源实体和目标实体
            start_entity = self.entities_kv_store.get(start_id)
            end_entity = self.entities_kv_store.get(end_id)

            if not start_entity or not end_entity:
                logger.warning(f"关系 {relation_id} 的起始或结束实体不存在，跳过")
                continue

            # 拼接内容文本
            content_parts = [
                f"关系类型：{relation_type}",
                f"源实体：{start_entity.entity_name}（类型：{start_entity.entity_type}）",
                f"目标实体：{end_entity.entity_name}（类型：{end_entity.entity_type}）",
            ]
            content = "\n".join(content_parts)

            # 生成多个索引键
            index_keys = self._generate_relation_index_keys(
                start_entity, end_entity, relation_type
            )

            # 创建关系键值对
            relation = RelationKeyValue(
                relation_id=relation_id,
                index_keys=index_keys,
                content_value=content,
                relation_type=relation_type,
                source_entity=start_entity.entity_name,
                target_entity=end_entity.entity_name,
                metadata={
                    "source_name": start_entity.entity_name,
                    "target_name": end_entity.entity_name,
                    "created_from_graph": True,
                },
            )

            # 存入存储和反向索引
            self.relations_kv_store[relation_id] = relation

            for key in index_keys:
                self.key_to_relations[key].append(relation_id)

        return self.relations_kv_store

    def deduplicate_entities_and_relations(self):
        """去重相同的实体和关系。

        同名实体合并：保留第1个，其他的内容追加为"补充信息"。
        同源同目标同类型的关系合并：保留第1个，删除重复的。
        去重后重建反向索引。
        """
        logger.info("开始去重实体和关系...")

        # 实体去重：按名字分组
        entity_to_id = defaultdict(list)
        for entity_id, entity in self.entities_kv_store.items():
            entity_to_id[entity.entity_name].append(entity_id)

        duplicate_entities = []
        for entity_name, ids in entity_to_id.items():
            if len(ids) > 1:
                # 保留第1个，其他的内容追加为"补充信息"
                primary_id = ids[0]
                primary_entity = self.entities_kv_store[primary_id]
                for duplicate_id in ids[1:]:
                    duplicate_entity = self.entities_kv_store[duplicate_id]
                    primary_entity.content_value += (
                        f"\n\n 补充信息：{duplicate_entity.content_value}"
                    )
                    duplicate_entities.append(duplicate_id)

        # 删除重复实体
        for duplicate_id in duplicate_entities:
            del self.entities_kv_store[duplicate_id]
            logger.info(f"去除重复实体：{duplicate_id}")

        # 关系去重：按"源实体_目标实体_关系类型"分组
        relation_to_id = defaultdict(list)
        for rel_id, relation in self.relations_kv_store.items():
            signature = f"{relation.source_entity}_{relation.target_entity}_{relation.relation_type}"
            relation_to_id[signature].append(rel_id)

        duplicate_relations = []
        for signature, ids in relation_to_id.items():
            if len(ids) > 1:
                duplicate_relations.extend(ids[1:])  # 保留第1个，删除其余

        # 删除重复关系
        for duplicate_id in duplicate_relations:
            del self.relations_kv_store[duplicate_id]
            logger.info(f"去除重复关系：{duplicate_id}")

        # 重建反向索引
        self._rebuild_key_mappings()
        logger.info(
            f"去重完成 - 删除了 {len(duplicate_entities)} 个重复实体，{len(duplicate_relations)} 个重复关系"
        )

    def get_entities_by_key(self, key: str) -> List[EntityKeyValue]:
        """按关键词查找实体。

        Args:
            key: 索引键（如"红烧肉"）

        Returns:
            匹配的 EntityKeyValue 列表

        示例：
            entities = graph_indexing.get_entities_by_key("红烧肉")
            # → [EntityKeyValue(entity_name="红烧肉", ...)]
        """
        entity_ids = self.key_to_entities.get(key, [])
        return [
            self.entities_kv_store[eid]
            for eid in entity_ids
            if eid in self.entities_kv_store
        ]

    def get_relations_by_key(self, key: str) -> List[RelationKeyValue]:
        """按关键词查找关系。

        Args:
            key: 索引键（如"川菜"、"食材搭配"）

        Returns:
            匹配的 RelationKeyValue 列表

        示例：
            relations = graph_indexing.get_relations_by_key("川菜")
            # → [RelationKeyValue(source="麻婆豆腐", target="川菜", ...)]
        """
        relation_ids = self.key_to_relations.get(key, [])
        return [
            self.relations_kv_store[rid]
            for rid in relation_ids
            if rid in self.relations_kv_store
        ]

    def get_statistics(self):
        """获取索引统计信息。

        Returns:
            包含实体数、关系数、键数、各类型实体数的字典
        """
        return {
            "total_entities": len(self.entities_kv_store),
            "total_relations": len(self.relations_kv_store),
            "total_entity_keys": sum(
                len(kv.index_keys) for kv in self.entities_kv_store.values()
            ),
            "total_relation_keys": sum(
                len(kv.index_keys) for kv in self.relations_kv_store.values()
            ),
            "entity_types": {
                "Recipe": len(
                    [
                        kv
                        for kv in self.entities_kv_store.values()
                        if kv.entity_type == "Recipe"
                    ]
                ),
                "Ingredient": len(
                    [
                        kv
                        for kv in self.entities_kv_store.values()
                        if kv.entity_type == "Ingredient"
                    ]
                ),
                "CookingStep": len(
                    [
                        kv
                        for kv in self.entities_kv_store.values()
                        if kv.entity_type == "CookingStep"
                    ]
                ),
            },
        }
