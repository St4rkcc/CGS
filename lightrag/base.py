from dataclasses import dataclass, field    #导入 dataclass 和 field 用于定义数据类
from typing import TypedDict, Union, Literal, Generic, TypeVar    #导入 TypedDict 用于定义带有类型的字典，Union 表示可以是多种类型，Literal 用于限定特定值，Generic 和 TypeVar 用于定义泛型

import numpy as np    #导入 numpy，常用于数值计算

from .utils import EmbeddingFunc      #导入 EmbeddingFunc，可能是一个用于处理嵌入的函数或类

TextChunkSchema = TypedDict(   #定义一个 TypedDict 类型 TextChunkSchema，用于描述文本块的结构，包含以下字段：
    "TextChunkSchema",
    {"tokens": int, "content": str, "full_doc_id": str, "chunk_order_index": int},
)   #tokens: 整数，表示标记数,content: 字符串，表示文本内容,full_doc_id: 字符串，表示完整文档的 ID,chunk_order_index: 整数，表示文本块的顺序索引

SingleCommunitySchema = TypedDict(    #社区存储结构
    "SingleCommunitySchema",
    {
        "level": int,
        "title": str,
        "edges": list[list[str, str]],
        "nodes": list[str],
        "chunk_ids": list[str],
        "occurrence": float,
        "sub_communities": list[str],
    },
)


class CommunitySchema(SingleCommunitySchema):  #添加了字符串格式以及json格式报告的社区class，在_storage.py中有更详细的定义
    report_string: str
    report_json: dict



T = TypeVar("T")     #定义一个类型变量 T，用于泛型类


@dataclass
class QueryParam:     #定义一个数据类 QueryParam，用于存储查询参数
    mode: Literal["local", "global", "hybrid", "naive"] = "global"    #mode 字段，限定为四种字符串值之一，默认为 "global"
    only_need_context: bool = False   #only_need_context 和 only_need_prompt 字段，布尔类型，默认值为 False，表示是否只需要上下文或提示
    only_need_prompt: bool = False
    response_type: str = "Multiple Paragraphs"     #response_type 字段，字符串类型，默认值为 "Multiple Paragraphs"，表示响应的类型
    # Number of top-k items to retrieve; corresponds to entities in "local" mode and relationships in "global" mode.
    top_k: int = 60    #top_k 字段，表示要检索的前 K 项的数量，默认值为 60
    # Number of document chunks to retrieve.
    # top_n: int = 10
    # Number of tokens for the original chunks.
    max_token_for_text_unit: int = 4000    #表示不同上下文的最大标记数，默认值均为 4000
    # Number of tokens for the relationship descriptions

    max_token_for_global_context: int = 4000   #graphrag当中是16384，这里改成4000
    # Number of tokens for the entity descriptions
    max_token_for_local_context: int = 4000

    local_max_token_for_text_unit: int = 4000  # 12000 * 0.33
    local_max_token_for_local_context: int = 4000  # 12000 * 0.4
    local_max_token_for_community_report: int = 4000  # 12000 * 0.27
    local_community_single_one: bool = False

    global_max_token_for_community_report: int = 4000

    global_min_community_rating: float = 0
    global_max_consider_community: float = 512
    global_special_community_map_llm_kwargs: dict = field(
        default_factory=lambda: {"response_format": {"type": "json_object"}}
    )




@dataclass
class StorageNameSpace:    #定义一个数据类 StorageNameSpace，用于存储命名空间和全局配置
    namespace: str        #namespace 字段，表示当前的命名空间
    global_config: dict        #global_config 字段，表示全局配置的字典

    async def index_start_callback(self):
        """commit the storage operations after indexing"""
        pass

    async def index_done_callback(self):     #异步方法 index_done_callback，用于在索引完成后提交存储操作
        """commit the storage operations after indexing"""
        pass

    async def query_done_callback(self):     #异步方法 query_done_callback，用于在查询完成后提交存储操作
        """commit the storage operations after querying"""
        pass


@dataclass  #定义一个数据类 BaseVectorStorage，继承自 StorageNameSpace，用于存储向量数据
class BaseVectorStorage(StorageNameSpace):
    embedding_func: EmbeddingFunc    #embedding_func 字段，表示用于生成嵌入的函数
    meta_fields: set = field(default_factory=set)     #meta_fields 字段，集合类型，存储元数据字段，默认值为空集合

    async def query(self, query: str, top_k: int) -> list[dict]:    #异步方法 query，用于查询数据。未实现，抛出 NotImplementedError
        raise NotImplementedError

    async def upsert(self, data: dict[str, dict]):    #异步方法 upsert，用于插入或更新数据，未实现，抛出 NotImplementedError
        """Use 'content' field from value for embedding, use key as id.
        If embedding_func is None, use 'embedding' field from value
        """
        raise NotImplementedError


@dataclass
class BaseKVStorage(Generic[T], StorageNameSpace):   #定义一个泛型数据类 BaseKVStorage，继承自 StorageNameSpace，用于存储键值对
    embedding_func: EmbeddingFunc      #embedding_func 字段，表示用于生成嵌入的函数

    async def all_keys(self) -> list[str]:     #异步方法 all_keys，返回所有键的列表，未实现，抛出 NotImplementedError
        raise NotImplementedError

    async def get_by_id(self, id: str) -> Union[T, None]:     #异步方法 get_by_id，根据 ID 获取数据，未实现，抛出 NotImplementedError
        raise NotImplementedError

    async def get_by_ids(      #异步方法 get_by_ids，根据多个 ID 获取数据，未实现，抛出 NotImplementedError
        self, ids: list[str], fields: Union[set[str], None] = None
    ) -> list[Union[T, None]]:
        raise NotImplementedError

    async def filter_keys(self, data: list[str]) -> set[str]:   #异步方法 filter_keys，返回不存在的键，未实现，抛出 NotImplementedError
        """return un-exist keys"""
        raise NotImplementedError

    async def upsert(self, data: dict[str, T]):    #异步方法 upsert，插入或更新数据，未实现，抛出 NotImplementedError
        raise NotImplementedError

    async def drop(self):     #异步方法 drop，用于删除存储的数据，未实现，抛出 NotImplementedError
        raise NotImplementedError


@dataclass
class BaseGraphStorage(StorageNameSpace):   #定义一个数据类 BaseGraphStorage，继承自 StorageNameSpace。这个类用于处理图数据的存储和操作
    embedding_func: EmbeddingFunc = None   #embedding_func 字段，类型为 EmbeddingFunc，用于生成节点或边的嵌入。如果未提供，则默认值为 None

    async def has_node(self, node_id: str) -> bool:  #has_node 方法接收一个节点 ID，返回一个布尔值，表示图中是否存在该节点
        raise NotImplementedError

    async def has_edge(self, source_node_id: str, target_node_id: str) -> bool:  #has_edge 方法接收源节点和目标节点的 ID，返回一个布尔值，表示是否存在连接这两个节点的边
        raise NotImplementedError

    async def node_degree(self, node_id: str) -> int:   #node_degree 方法接收节点 ID，返回该节点的度（即与之相连的边的数量）
        raise NotImplementedError

    async def edge_degree(self, src_id: str, tgt_id: str) -> int:   #edge_degree 方法接收源节点和目标节点的 ID，返回这条边的度（通常是与这条边相连的节点数量）
        raise NotImplementedError

    async def get_node(self, node_id: str) -> Union[dict, None]:   #get_node 方法接收节点 ID，返回与该节点相关的数据（以字典形式），如果节点不存在，则返回 None
        raise NotImplementedError

    async def get_edge(    #get_edge 方法接收源节点和目标节点的 ID，返回与这条边相关的数据（以字典形式），如果边不存在，则返回 None
        self, source_node_id: str, target_node_id: str
    ) -> Union[dict, None]:
        raise NotImplementedError

    async def get_node_edges(    #get_node_edges 方法接收源节点 ID，返回与该节点相连的边的列表，每条边表示为一对节点 ID 的元组。如果没有相连的边，则返回 None
        self, source_node_id: str
    ) -> Union[list[tuple[str, str]], None]:
        raise NotImplementedError

    async def upsert_node(self, node_id: str, node_data: dict[str, str]):   #upsert_node 方法接收节点 ID 和节点数据，插入或更新图中的节点。如果节点已存在则更新，否则插入新节点
        raise NotImplementedError

    async def upsert_edge(   #upsert_edge 方法接收源节点 ID、目标节点 ID 和边的数据，插入或更新这条边
        self, source_node_id: str, target_node_id: str, edge_data: dict[str, str]
    ):
        raise NotImplementedError

    async def clustering(self, algorithm: str):   #clustering: 进行图聚类。
        raise NotImplementedError

    async def community_schema(self) -> dict[str, SingleCommunitySchema]:   #community_schema: 获取社区结构。
        """Return the community representation with report and nodes"""
        raise NotImplementedError

    async def delete_node(self, node_id: str):   #delete_node 方法接收节点 ID，删除图中的该节点及其相关的边
        raise NotImplementedError

    #embed_nodes 方法接收算法名称，返回一个元组，包含节点的嵌入数组和节点 ID 的列表。此方法未实现，并提供了一个说明，表示在当前上下文中不使用节点嵌入
    async def embed_nodes(self, algorithm: str) -> tuple[np.ndarray, list[str]]:
        raise NotImplementedError("Node embedding is not used in lightrag.")
