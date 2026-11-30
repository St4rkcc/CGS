import asyncio
import os
from tqdm.asyncio import tqdm as tqdm_async
from dataclasses import asdict, dataclass, field    #asdict: 将 dataclass 转换为字典。dataclass: 用于定义简单的数据结构。field: 用于指定 dataclass 字段的默认值或工厂函数。
from datetime import datetime   # 用于处理日期和时间（例如生成时间戳）
from functools import partial  #用于创建部分函数，将部分参数固定后返回一个新函数。

from typing import Type, cast    #Type: 用于类型提示，表示一个类类型。cast: 用于类型转换时的静态类型检查。

from .llm import (   #从当前模块的 llm 文件中导入
    gpt_4o_mini_complete,    #gpt_4o_mini_complete：一个可能用于调用 GPT 模型（例如 OpenAI 的小型版本 GPT-4o-mini）的函数。
    openai_embedding,   #openai_embedding：用于生成嵌入向量的函数，可能基于 OpenAI 的嵌入 API。
)
from .operate import (    #从 operate 模块中导入：
    chunking_by_token_size,     #可能是用于将文本按 token 切块的函数。
    extract_entities,     #一个提取实体（如命名实体）的函数
    #local_query,global_query,hybrid_query,
    kg_query,  #用来查询知识图谱（Knowledge Graph，KG）的函数
    naive_query,   #一个简单的查询函数
    generate_community_report,
)

from .utils import (    #从 utils 模块中导入：
    EmbeddingFunc,   #一个表示嵌入函数的类型定义或类
    compute_mdhash_id,   #一个用于计算唯一哈希 ID 的函数
    limit_async_func_call,   #限制异步函数并发调用数量的工具。
    convert_response_to_json,    #将模型响应转换为 JSON 格式的函数
    logger,    #日志记录器
    set_logger,      #设置日志记录器的函数
)
from .base import (    #从 base 模块中导入基础存储和查询功能：
    BaseGraphStorage,     #知识图谱存储的基类
    BaseKVStorage,     #键值存储（Key-Value Storage）的基类
    BaseVectorStorage,      #向量存储的基类
    StorageNameSpace,      #用于存储命名空间的定义
    QueryParam,      #查询参数的定义类
)

from .storage import (     #从 storage 模块中导入具体存储实现:
    JsonKVStorage,    #JsonKVStorage：基于 JSON 文件的键值存储实现
    NanoVectorDBStorage,    #一个轻量级的向量数据库存储实现
    NetworkXStorage,     #基于 NetworkX 的知识图谱存储实现
)

from .kg.neo4j_impl import Neo4JStorage     #从 kg.neo4j_impl 模块中导入 Neo4JStorage：可能是基于 Neo4j 图数据库的知识图谱存储实现。
from .kg.oracle_impl import OracleKVStorage, OracleGraphStorage, OracleVectorDBStorage
#从 kg.oracle_impl 模块中导入 Oracle 数据库相关的存储实现：OracleKVStorage：键值存储。OracleGraphStorage：图存储。OracleVectorDBStorage：向量数据库存储。
# future KG integrations

# from .kg.ArangoDB_impl import (
#     GraphStorage as ArangoDBStorage
# )


def always_get_an_event_loop() -> asyncio.AbstractEventLoop:
    """
    Ensure that there is always an event loop available.
     确保始终有一个事件循环可用。如果当前事件循环不存在或已关闭，则创建一个新的事件循环。
    This function tries to get the current event loop. If the current event loop is closed or does not exist,
    it creates a new event loop and sets it as the current event loop.

    Returns:
        asyncio.AbstractEventLoop: The current or newly created event loop.
    """
    try:
        # Try to get the current event loop
        current_loop = asyncio.get_event_loop()    # 获取当前线程的事件循环
        if current_loop._closed:    # 如果当前事件循环已关闭，抛出异常
            raise RuntimeError("Event loop is closed.")
        return current_loop       # 返回当前事件循环

    except RuntimeError:
        # If no event loop exists or it is closed, create a new one
        logger.info("Creating a new event loop in main thread.")    # 记录日志
        new_loop = asyncio.new_event_loop()     # 创建一个新的事件循环
        asyncio.set_event_loop(new_loop)     # 设置为当前线程的事件循环
        return new_loop      # 返回新的事件循环


@dataclass
class LightRAG:
    """
        LightRAG 是一个轻量级的检索增强生成（RAG）框架的数据类，包含配置和默认参数。
    """
    working_dir: str = field(
        default_factory=lambda: f"./lightrag_cache_{datetime.now().strftime('%Y-%m-%d-%H:%M:%S')}"
    )   # 工作目录，默认是带时间戳的缓存目录。
    kv_storage: str = field(default="JsonKVStorage")    # 键值存储的类型，默认为 JSON 文件存储。
    vector_storage: str = field(default="NanoVectorDBStorage")     # 向量存储类型。
    graph_storage: str = field(default="NetworkXStorage")     # 图存储类型。

    current_log_level = logger.level    # 日志级别
    log_level: str = field(default=current_log_level)

    # text chunking    # 文本分块配置
    chunk_token_size: int = 1200     # 每个文本块的最大 token 数量。
    chunk_overlap_token_size: int = 100      # 文本块之间的重叠 token 数量。
    tiktoken_model_name: str = "gpt-4o-mini"       # 用于分块的模型名称。

    # entity extraction     # 实体提取配置
    entity_extract_max_gleaning: int = 1        # 最大提取实体次数。
    entity_summary_to_max_tokens: int = 500       # 实体摘要的最大 token 数量。

    # 社区聚类算法，默认为莱顿算法
    graph_cluster_algorithm: str = "hdrf"
    # HDRF 边分区数量。实验脚本通过 --k 传入，避免逐次修改源码。
    graph_cluster_num: int = 20

    # 生成社区报告时使用的信息结构：实体+关系、仅实体或仅关系。
    community_report_content: str = "entity-relationship"


    # node embedding    # 节点嵌入配置
    node_embedding_algorithm: str = "node2vec"     # 节点嵌入算法。
    node2vec_params: dict = field(
        default_factory=lambda: {
            "dimensions": 1536,     # 嵌入维度。
            "num_walks": 10,     # 每个节点的游走次数。
            "walk_length": 40,      # 每次游走的长度。
            "window_size": 2,      # 上下文窗口大小。
            "iterations": 3,      # 算法迭代次数。
            "random_seed": 3,    # 随机种子。
        }
    )

    # community reports
    # 以json格式返回社区报告
    special_community_report_llm_kwargs: dict = field(
        default_factory=lambda: {"response_format": {"type": "json_object"}}
    )

    # embedding_func: EmbeddingFunc = field(default_factory=lambda:hf_embedding)   # 嵌入函数配置
    embedding_func: EmbeddingFunc = field(default_factory=lambda: openai_embedding)     # 嵌入函数。
    embedding_batch_num: int = 32    # 每批嵌入的大小。
    embedding_func_max_async: int = 16      # 嵌入函数的最大并发数。

    # LLM     # LLM（大语言模型）配置
    llm_model_func: callable = gpt_4o_mini_complete  # hf_model_complete#     # 使用的 LLM 函数。
    llm_model_name: str = "meta-llama/Llama-3.2-1B-Instruct"  #'meta-llama/Llama-3.2-1B'#'google/gemma-2-2b-it'     # 模型名称
    llm_model_max_token_size: int = 32768    # 模型支持的最大 token 数。
    llm_model_max_async: int = 6     # 模型调用的最大并发数。      原本是16
    llm_model_kwargs: dict = field(default_factory=dict)     # 模型的额外参数。

    # storage    # 存储配置
    vector_db_storage_cls_kwargs: dict = field(default_factory=dict)

    enable_llm_cache: bool = True                          # 是否启用 LLM 缓存,原本是True

    # extension     # 扩展配置
    # 用于传递额外参数的字典
    addon_params: dict = field(default_factory=dict)
    # 用于将 LLM 输出转换为 JSON 的函数
    convert_response_to_json_func: callable = convert_response_to_json      # 响应转换函数。
    # 在对象初始化后调用此方法，主要作用为打印配置信息和根据配置进行一些设置调整
    def __post_init__(self):  #__post_init__ 是 dataclass 的内置方法，会在对象初始化（__init__）方法运行后自动调用。
        log_file = os.path.join(self.working_dir, "lightrag.log")  #定义日志文件路径，存储在 working_dir 目录下，文件名称为 "lightrag.log"。
        set_logger(log_file)   #将日志输出设置为写入 log_file。
        logger.setLevel(self.log_level)   #设置日志的级别为用户定义的日志级别（self.log_level）。

        logger.info(f"Logger initialized for working directory: {self.working_dir}")   #告知当前日志已经初始化，并提供工作目录路径
        #asdict(self)：将数据类的所有字段及其值转化为字典。_print_config：格式化所有配置参数为字符串形式，用逗号分隔。logger.debug：输出调试级别的日志，显示初始化时的所有参数。
        _print_config = ",\n  ".join([f"{k} = {v}" for k, v in asdict(self).items()])
        logger.debug(f"LightRAG init with param:\n  {_print_config}\n")

        # @TODO: should move all storage setup here to leverage initial start params attached to self.
        #调用 _get_storage_class 方法，根据用户配置的 kv_storage、vector_storage 和 graph_storage，获取对应的存储类。
        self.key_string_value_json_storage_cls: Type[BaseKVStorage] = (
            self._get_storage_class()[self.kv_storage]
        )
        self.vector_db_storage_cls: Type[BaseVectorStorage] = self._get_storage_class()[
            self.vector_storage
        ]
        self.graph_storage_cls: Type[BaseGraphStorage] = self._get_storage_class()[
            self.graph_storage
        ]

        if not os.path.exists(self.working_dir):  #检查工作目录是否存在：如果 working_dir 不存在，则创建该目录。
            logger.info(f"Creating working directory {self.working_dir}")
            os.makedirs(self.working_dir)   #递归创建目录。
        # 根据配置初始化LLM响应缓存，如果配置为启用则创建缓存实例
        self.llm_response_cache = (  #llm_response_cache：用于存储 LLM（大语言模型）的响应缓存。
            self.key_string_value_json_storage_cls(   #是否启用缓存：如果 enable_llm_cache 为 True，则创建一个键值存储实例。
                namespace="llm_response_cache",    #使用 key_string_value_json_storage_cls（如 JsonKVStorage）初始化存储，命名空间为 "llm_response_cache"。
                global_config=asdict(self),
                embedding_func=None   #此处嵌入函数设置为 None，因为缓存不需要嵌入功能。
            )
            if self.enable_llm_cache
            else None
        )

        # 初始化存储类实例，用于存储社区报告
        self.community_reports = self.key_string_value_json_storage_cls(
            namespace="community_reports",
            global_config=asdict(self),
            embedding_func=self.embedding_func
        )

        # 限制embedding函数的异步调用次数
        self.embedding_func = limit_async_func_call(self.embedding_func_max_async)(   #limit_async_func_call：限制异步函数的并发调用数量。
            self.embedding_func        #self.embedding_func_max_async：最大允许的并发异步调用数。将原始的 embedding_func 包装为一个限制并发的版本。
        )

        ####
        # add embedding func by walter
        ##### 初始化存储类实例，用于存储完整文档
        self.full_docs = self.key_string_value_json_storage_cls(
            namespace="full_docs",    #full_docs：存储完整文档。
            global_config=asdict(self),
            embedding_func=self.embedding_func
        )
        # 初始化存储类实例，用于存储文本块
        self.text_chunks = self.key_string_value_json_storage_cls(
            namespace="text_chunks",     #text_chunks：存储文档的分块内容。
            global_config=asdict(self),
            embedding_func=self.embedding_func
        )
        self.chunk_entity_relation_graph = self.graph_storage_cls(
            namespace="chunk_entity_relation", global_config=asdict(self)     #chunk_entity_relation_graph：存储文档块之间的实体关系图。
        )     #以上三者都使用了用户配置的存储类，并传入嵌入函数和全局配置。
        ####
        # add embedding func by walter over
        ####
        # 根据配置初始化向量数据库存储类实例，用于存储实体
        self.entities_vdb = self.vector_db_storage_cls(
            namespace="entities",     #entities_vdb：存储实体向量，元字段为 "entity_name"。
            global_config=asdict(self),
            embedding_func=self.embedding_func,
            meta_fields={"entity_name"}
        )
        self.relationships_vdb = self.vector_db_storage_cls(
            namespace="relationships",       #relationships_vdb：存储关系向量，元字段为 "src_id" 和 "tgt_id"。
            global_config=asdict(self),
            embedding_func=self.embedding_func,
            meta_fields={"src_id", "tgt_id"}
        )
        # 根据配置初始化向量数据库存储类实例，用于存储块
        self.chunks_vdb = self.vector_db_storage_cls(
            namespace="chunks",      #chunks_vdb：存储文本块的向量。
            global_config=asdict(self),
            embedding_func=self.embedding_func
        )

        self.llm_model_func = limit_async_func_call(self.llm_model_max_async)(     #limit_async_func_call：限制 LLM 模型的最大异步调用数。
            partial(     #partial：为 LLM 模型函数添加默认参数：
                self.llm_model_func,
                hashing_kv=self.llm_response_cache,    #hashing_kv：关联缓存存储
                **self.llm_model_kwargs    #self.llm_model_kwargs：传入用户指定的额外参数。
            )
        )

    def _get_storage_class(self) -> Type[BaseGraphStorage]:   #返回存储类字典
        return {
            # kv storage
            "JsonKVStorage": JsonKVStorage,     #根据用户配置的存储名称（如 "JsonKVStorage"），从字典中获取对应的存储类。
            "OracleKVStorage": OracleKVStorage,
            # vector storage
            "NanoVectorDBStorage": NanoVectorDBStorage,
            "OracleVectorDBStorage": OracleVectorDBStorage,
            # graph storage
            "NetworkXStorage": NetworkXStorage,
            "Neo4JStorage": Neo4JStorage,
            "OracleGraphStorage": OracleGraphStorage,
            # "ArangoDBStorage": ArangoDBStorage
        }

    def insert(self, string_or_strings):
        loop = always_get_an_event_loop()    #always_get_an_event_loop：确保有一个事件循环可用
        return loop.run_until_complete(self.ainsert(string_or_strings))   #run_until_complete：运行异步函数 ainsert，等待其完成后返回结果。
         #ainsert：需要实现的异步插入逻辑，用于将字符串插入存储。
    async def ainsert(self, string_or_strings):    #ainsert 是一个异步方法，用于插入文档或文档列表，并执行与文档相关的分块、存储和实体提取等操作。string_or_strings：可以是一个字符串（单个文档）或字符串列表（多个文档）。
        """
                        异步插入字符串或字符串列表到文档和片段数据库中，并更新知识图谱和社区报告。
                        参数:
                            string_or_strings (str 或 List[str]): 要插入的字符串或字符串列表。
        """
        update_storage = False    #update_storage：标记是否更新了存储，用于在 finally 块中执行清理操作。
        try:
            if isinstance(string_or_strings, str):   #如果输入是单个字符串（文档），将其包装为一个列表，方便后续统一处理。
                string_or_strings = [string_or_strings]
            # 为每个文档生成唯一 ID
            new_docs = {   #compute_mdhash_id：计算文档的唯一哈希 ID，添加前缀 "doc-"。
                compute_mdhash_id(c.strip(), prefix="doc-"): {"content": c.strip()}
                for c in string_or_strings   #new_docs：字典形式存储文档，其中键是文档的唯一 ID，值是一个字典，包含文档内容。
            }
            #过滤已存在的文档
            _add_doc_keys = await self.full_docs.filter_keys(list(new_docs.keys()))   #self.full_docs.filter_keys：检查哪些文档的 ID 已经存在于存储中。
            new_docs = {k: v for k, v in new_docs.items() if k in _add_doc_keys}     #保留新文档：将已经存在的文档排除，只保留尚未存储的文档。
            #如果没有新文档，直接返回
            if not len(new_docs):   #如果没有要插入的新文档，记录警告日志并退出函数
                logger.warning("All docs are already in the storage")
                return
            #标记需要更新存储
            update_storage = True    #update_storage = True：标记后续需要调用 _insert_done 方法。
            logger.info(f"[New Docs] inserting {len(new_docs)} docs")   #记录日志：显示插入的新文档数量。
            #为新文档生成分块
            inserting_chunks = {}
            for doc_key, doc in tqdm_async(   #tqdm_async：显示异步任务的进度条，标注 "Chunking documents"。
                new_docs.items(), desc="Chunking documents", unit="doc"
            ):
                chunks = {
                    compute_mdhash_id(dp["content"], prefix="chunk-"): {    #为每个分块计算唯一哈希 ID，添加前缀 "chunk-"。
                        **dp,
                        "full_doc_id": doc_key,
                    }
                    for dp in chunking_by_token_size(  #chunking_by_token_size：将文档分块，参数包括：
                        doc["content"],    #返回一个包含分块内容的列表。
                        overlap_token_size=self.chunk_overlap_token_size,   #重叠 token 数量（self.chunk_overlap_token_size）。
                        max_token_size=self.chunk_token_size,    #最大 token 数量（self.chunk_token_size）。
                        tiktoken_model=self.tiktoken_model_name,    #分块使用的模型（self.tiktoken_model_name）。
                    )
                }
                inserting_chunks.update(chunks)    #保存所有分块，键是分块 ID，值是分块内容和所属文档 ID。
            #过滤已存在的分块
            _add_chunk_keys = await self.text_chunks.filter_keys(    #过滤分块：检查哪些分块已经存在于存储中，排除已存在的分块。
                list(inserting_chunks.keys())
            )
            inserting_chunks = {
                k: v for k, v in inserting_chunks.items() if k in _add_chunk_keys
            }
            if not len(inserting_chunks):   #如果没有新分块，直接返回
                logger.warning("All chunks are already in the storage")
                return    #如果没有要插入的新分块，记录警告日志并退出函数。
            logger.info(f"[New Chunks] inserting {len(inserting_chunks)} chunks")
            #插入新分块到向量数据库
            await self.chunks_vdb.upsert(inserting_chunks)    #upsert：将新分块插入到向量数据库中（chunks_vdb）

            # 由于目前不支持增量更新社区，因此删除所有现有的社区报告
            # TODO: no incremental update for communities now, so just drop all
            await self.community_reports.drop()

            # 提取新实体和关系，并更新到知识图谱中
            logger.info("[Entity Extraction]...")
            maybe_new_kg = await extract_entities(    #extract_entities： 提取分块中的实体和关系。
                inserting_chunks,     #参数包括分块内容、知识图谱实例（chunk_entity_relation_graph）、实体和关系向量数据库。
                knowledge_graph_inst=self.chunk_entity_relation_graph,
                entity_vdb=self.entities_vdb,
                relationships_vdb=self.relationships_vdb,
                global_config=asdict(self),
            )
            if maybe_new_kg is None:
                logger.warning("No new entities and relationships found")
                return
            self.chunk_entity_relation_graph = maybe_new_kg   #更新知识图谱：如果提取到了新的实体和关系，更新知识图谱实例。

            #---------- update clusterings of graph
            # 更新知识图谱的聚类
            logger.info("[Community Report]...")
            await self.chunk_entity_relation_graph.clustering(
                self.graph_cluster_algorithm
            )
            # 生成并更新社区报告
            await generate_community_report(
                self.community_reports, self.chunk_entity_relation_graph, asdict(self)
            )

            #插入文档和分块到存储
            await self.full_docs.upsert(new_docs)    #插入新文档：将新文档保存到 full_docs 存储。
            await self.text_chunks.upsert(inserting_chunks)    #插入新分块：将新分块保存到 text_chunks 存储
        #清理操作
        finally:
            if update_storage:
                await self._insert_done()    #_insert_done：在存储更新后调用，用于执行存储索引的回调

    async def _insert_done(self):    #_insert_done：遍历所有存储实例（如文档存储、分块存储、向量数据库等），对每个存储实例调用 index_done_callback 方法，执行索引更新或清理操作
        tasks = []
        for storage_inst in [
            self.full_docs,
            self.text_chunks,
            self.llm_response_cache,
            self.community_reports,
            self.entities_vdb,
            self.relationships_vdb,
            self.chunks_vdb,
            self.chunk_entity_relation_graph,
        ]:
            if storage_inst is None:
                continue
            tasks.append(cast(StorageNameSpace, storage_inst).index_done_callback())
        await asyncio.gather(*tasks)   #asyncio.gather：并发运行所有存储的回调任务

    def insert_custom_kg(self, custom_kg: dict): #graphrag.py当中没有这个函数  #同步方法，用于插入自定义知识图谱（custom_kg）
        loop = always_get_an_event_loop()
        return loop.run_until_complete(self.ainsert_custom_kg(custom_kg))   #调用异步方法：通过事件循环执行 ainsert_custom_kg（未提供的自定义异步插入逻辑）。
    """
    ainsert 的功能：
        接收文档（或文档列表），对其分块并生成唯一 ID。
        插入新文档和分块到存储。
        提取分块中的实体和关系，更新知识图谱。
    _insert_done：在插入完成后，对所有存储实例执行索引更新。
    insert_custom_kg：封装插入自定义知识图谱的逻辑。
    
    """

    async def ainsert_custom_kg(self, custom_kg: dict): #graphrag.py当中没有这个函数 #用于插入自定义知识图谱数据（包括实体和关系）。custom_kg：一个字典，包含 "entities" 和 "relationships" 两部分
        update_storage = False    #update_storage：标记是否对存储进行了更新，用于在 finally 块中执行清理操作。
        try:
            # Insert entities into knowledge graph
            all_entities_data = []    #存储所有实体数据，用于后续操作
            for entity_data in custom_kg.get("entities", []):  #遍历 custom_kg 中的 "entities" 列表：
                entity_name = f'"{entity_data["entity_name"].upper()}"'   #将实体名称转换为大写并加双引号，作为知识图谱中的节点名称。
                entity_type = entity_data.get("entity_type", "UNKNOWN")   #获取实体类型，默认为 "UNKNOWN"。
                description = entity_data.get("description", "No description provided")    #获取实体描述，默认为 "No description provided"。
                source_id = entity_data["source_id"]   #实体的唯一标识符。

                # Prepare node data
                node_data = {   #存储实体的详细信息，包括实体类型、描述和来源 ID。
                    "entity_type": entity_type,
                    "description": description,
                    "source_id": source_id,
                }
                # Insert node data into the knowledge graph
                await self.chunk_entity_relation_graph.upsert_node(  #向知识图谱中插入或更新节点（实体）。
                    entity_name, node_data=node_data    #entity_name：实体名称，node_data：实体的详细信息
                )
                node_data["entity_name"] = entity_name  #将实体名称添加到 node_data 中，并将其存储到 all_entities_data。
                all_entities_data.append(node_data)
                update_storage = True    #update_storage = True：标记存储已更新

            # Insert relationships into knowledge graph    插入关系
            all_relationships_data = []   #存储所有关系数据，用于后续操作
            for relationship_data in custom_kg.get("relationships", []):  #遍历 custom_kg 中的 "relationships" 列表：
                src_id = f'"{relationship_data["src_id"].upper()}"'
                tgt_id = f'"{relationship_data["tgt_id"].upper()}"'   #将源节点和目标节点的 ID 转为大写并加双引号
                description = relationship_data["description"]   #关系的描述
                keywords = relationship_data["keywords"]    #keywords：关系的关键词。
                weight = relationship_data.get("weight", 1.0)    #weight：关系的权重，默认为 1.0。
                source_id = relationship_data["source_id"]     #source_id：关系的来源 ID。

                # Check if nodes exist in the knowledge graph
                for need_insert_id in [src_id, tgt_id]:   #检查节点是否存在：
                    if not (   #对关系中的源节点（src_id）和目标节点（tgt_id），如果节点不存在，则插入默认数据。
                        await self.chunk_entity_relation_graph.has_node(need_insert_id)
                    ):
                        await self.chunk_entity_relation_graph.upsert_node(
                            need_insert_id,
                            node_data={   #默认数据包括：source_id：来源 ID。description 和 entity_type：默认为 "UNKNOWN"。
                                "source_id": source_id,
                                "description": "UNKNOWN",
                                "entity_type": "UNKNOWN",
                            },
                        )

                # Insert edge into the knowledge graph
                await self.chunk_entity_relation_graph.upsert_edge(    #upsert_edge：插入或更新知识图谱中的边（关系）。
                    src_id,    #src_id：源节点 ID
                    tgt_id,    #tgt_id：目标节点 ID
                    edge_data={   #edge_data：关系的详细信息，包括权重、描述、关键词和来源 ID
                        "weight": weight,
                        "description": description,
                        "keywords": keywords,
                        "source_id": source_id,
                    },
                )
                edge_data = {   #将关系数据存储到 all_relationships_data，并标记存储已更新
                    "src_id": src_id,
                    "tgt_id": tgt_id,
                    "description": description,
                    "keywords": keywords,
                }
                all_relationships_data.append(edge_data)
                update_storage = True

            # Insert entities into vector storage if needed   插入实体和关系到向量数据库
            if self.entities_vdb is not None:  #如果 entities_vdb（实体向量存储）不为 None：
                data_for_vdb = {
                    compute_mdhash_id(dp["entity_name"], prefix="ent-"): {   #为每个实体生成唯一 ID，前缀为 "ent-"
                        "content": dp["entity_name"] + dp["description"],
                        "entity_name": dp["entity_name"],    #插入实体内容和名称到向量数据库
                    }
                    for dp in all_entities_data
                }
                await self.entities_vdb.upsert(data_for_vdb)

            # Insert relationships into vector storage if needed
            if self.relationships_vdb is not None:   #如果 relationships_vdb（关系向量存储）不为 None：
                data_for_vdb = {
                    compute_mdhash_id(dp["src_id"] + dp["tgt_id"], prefix="rel-"): {   #为每对关系生成唯一 ID，前缀为 "rel-"
                        "src_id": dp["src_id"],
                        "tgt_id": dp["tgt_id"],
                        "content": dp["keywords"]   #插入关系的内容（包括关键词、源节点 ID、目标节点 ID和描述）到向量数据库。
                        + dp["src_id"]
                        + dp["tgt_id"]
                        + dp["description"],
                    }
                    for dp in all_relationships_data
                }
                await self.relationships_vdb.upsert(data_for_vdb)
        finally:  #清理操作
            if update_storage:   #如果存储已更新，调用 _insert_done 方法执行清理操作
                await self._insert_done()

    def query(self, query: str, param: QueryParam = QueryParam()):    #query：同步查询方法，使用事件循环运行异步查询方法 aquery
        loop = always_get_an_event_loop()
        return loop.run_until_complete(self.aquery(query, param))

    async def aquery(self, query: str, param: QueryParam = QueryParam()):
        if param.mode in ["local", "global", "hybrid"]:   #根据 param.mode 执行不同的查询逻辑：
            response = await kg_query(  #local, global, hybrid：调用 kg_query，查询知识图谱和存储。
                query,
                self.chunk_entity_relation_graph,
                self.entities_vdb,
                self.relationships_vdb,
                self.community_reports,
                param,
                asdict(self),
            )
        elif param.mode == "naive":   #naive：调用 naive_query，执行简单查询。
            response = await naive_query(
                query,
                self.chunks_vdb,
                self.text_chunks,
                param,
                asdict(self),
            )
        else:
            raise ValueError(f"Unknown mode {param.mode}")
        await self._query_done()     #清理操作：调用 _query_done 方法。
        return response    #返回查询结果

    async def _query_done(self):
        tasks = []
        for storage_inst in [self.llm_response_cache]:
            if storage_inst is None:
                continue
            tasks.append(cast(StorageNameSpace, storage_inst).index_done_callback())
        await asyncio.gather(*tasks)
    # 删除实体方法
    def delete_by_entity(self, entity_name: str):  #graphrag.py当中没有这个函数 #delete_by_entity：同步方法，用于根据实体名称删除实体。
        loop = always_get_an_event_loop()
        return loop.run_until_complete(self.adelete_by_entity(entity_name))

    async def adelete_by_entity(self, entity_name: str):  #graphrag.py当中没有这个函数 #异步删除实体，将实体名称转换为大写并加双引号
        entity_name = f'"{entity_name.upper()}"'

        try:   #删除实体及其相关数据：
            await self.entities_vdb.delete_entity(entity_name)   #从实体向量存储中删除实体。
            await self.relationships_vdb.delete_relation(entity_name)   #从关系向量存储中删除相关关系。
            await self.chunk_entity_relation_graph.delete_node(entity_name)    #从知识图谱中删除实体节点。

            logger.info(
                f"Entity '{entity_name}' and its relationships have been deleted."
            )
            await self._delete_by_entity_done()    #调用 _delete_by_entity_done 方法，完成删除后的清理
        except Exception as e:
            logger.error(f"Error while deleting entity '{entity_name}': {e}")



    async def _delete_by_entity_done(self):     #graphrag.py当中没有这个函数
        tasks = []
        for storage_inst in [
            self.entities_vdb,
            self.relationships_vdb,
            self.chunk_entity_relation_graph,
        ]:
            if storage_inst is None:
                continue
            tasks.append(cast(StorageNameSpace, storage_inst).index_done_callback())
        await asyncio.gather(*tasks)
        """
        ainsert_custom_kg：插入自定义知识图谱，包括节点和边，同时更新向量数据库。
        aquery：支持多种查询模式，返回查询结果。
        adelete_by_entity：根据实体名称删除相关数据。
        清理方法：通过 _insert_done 和 _delete_by_entity_done 维护存储的一致性。
        
        
        """
