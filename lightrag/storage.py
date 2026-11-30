import asyncio
import html
import json
import os
from tqdm.asyncio import tqdm as tqdm_async
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Union, cast
import networkx as nx
import numpy as np
from nano_vectordb import NanoVectorDB

from .utils import (
    logger,
    load_json,
    write_json,
    compute_mdhash_id,
)

from .base import (
    BaseGraphStorage,
    BaseKVStorage,
    BaseVectorStorage,
    SingleCommunitySchema
)

from .prompt import GRAPH_FIELD_SEP

@dataclass
class JsonKVStorage(BaseKVStorage):   #定义一个数据类 JsonKVStorage，继承自 BaseKVStorage，用于实现一个基于 JSON 文件的键值存储
    def __post_init__(self):    #定义 __post_init__ 方法，在初始化后执行额外的操作
        working_dir = self.global_config["working_dir"]    #从全局配置中获取工作目录
        self._file_name = os.path.join(working_dir, f"kv_store_{self.namespace}.json")   #生成 JSON 文件的完整路径，文件名包含当前命名空间
        self._data = load_json(self._file_name) or {}     #加载 JSON 文件中的数据，如果文件不存在或为空，则初始化为空字典
        logger.info(f"Load KV {self.namespace} with {len(self._data)} data")    #记录日志，显示加载的键值对的数量

    async def all_keys(self) -> list[str]:   #异步方法 all_keys，返回存储中所有键的列表
        return list(self._data.keys())

    async def index_done_callback(self):    #异步方法 index_done_callback，在索引完成后，将当前数据写回 JSON 文件
        write_json(self._data, self._file_name)

    async def get_by_id(self, id):    #异步方法 get_by_id，根据 ID 返回对应的值，如果不存在则返回 None
        return self._data.get(id, None)

    async def get_by_ids(self, ids, fields=None):    #异步方法 get_by_ids，接收一个 ID 列表，返回对应的值
        if fields is None:      #如果未指定字段，返回所有 ID 的值列表
            return [self._data.get(id, None) for id in ids]
        return [    #如果指定了字段，返回仅包含这些字段的值列表
            (
                {k: v for k, v in self._data[id].items() if k in fields}
                if self._data.get(id, None)
                else None
            )
            for id in ids
        ]

    async def filter_keys(self, data: list[str]) -> set[str]:    #异步方法 filter_keys，返回输入数据中不存在于存储中的键的集合
        return set([s for s in data if s not in self._data])

    async def upsert(self, data: dict[str, dict]):    #异步方法 upsert，接收一个字典，将新数据插入存储
        left_data = {k: v for k, v in data.items() if k not in self._data}    #过滤出存储中不存在的键值对
        self._data.update(left_data)     #更新存储，将新数据添加到现有数据中
        return left_data     #返回新增的数据

    async def drop(self):   #异步方法 drop，清空存储中的所有数据
        self._data = {}


@dataclass
class NanoVectorDBStorage(BaseVectorStorage):   #定义一个数据类 NanoVectorDBStorage，继承自 BaseVectorStorage，用于实现基于矢量数据库的存储
    cosine_better_than_threshold: float = 0.2    #定义一个字段 cosine_better_than_threshold，用于设定相似度阈值，默认为 0.2

    def __post_init__(self):    #定义 __post_init__ 方法，在初始化后执行额外的操作
        self._client_file_name = os.path.join(   #生成矢量数据库文件的完整路径，文件名包含当前命名空间
            self.global_config["working_dir"], f"vdb_{self.namespace}.json"
        )
        self._max_batch_size = self.global_config["embedding_batch_num"]   #获取最大批处理大小，用于嵌入计算
        self._client = NanoVectorDB(   #创建一个 NanoVectorDB 实例，传入嵌入维度和存储文件路径
            self.embedding_func.embedding_dim, storage_file=self._client_file_name
        )
        self.cosine_better_than_threshold = self.global_config.get(    #从全局配置中获取相似度阈值，如果未提供则使用默认值
            "cosine_better_than_threshold", self.cosine_better_than_threshold
        )

    async def upsert(self, data: dict[str, dict]):   #异步方法 upsert，接收一个字典，将新向量数据插入存储
        # Chunk IDs hash their content. If an insert stopped after chunk vectors
        # were persisted but before document metadata was committed, those exact
        # vectors are safe to reuse. Entity/relation vectors are still refreshed
        # because their merged descriptions may change.
        if self.namespace == "chunks" and data:
            existing = self._client.get(list(data.keys()))
            existing_ids = {item["__id__"] for item in existing}
            if existing_ids:
                data = {
                    item_id: item
                    for item_id, item in data.items()
                    if item_id not in existing_ids
                }
                logger.info(
                    "Reusing %s existing chunk vectors after resume",
                    len(existing_ids),
                )
        logger.info(f"Inserting {len(data)} vectors to {self.namespace}")    #记录日志，显示插入向量的数量
        if not len(data):    #检查数据是否为空，如果为空则记录警告并返回空列表
            logger.warning("You insert an empty data to vector DB")
            return []
        list_data = [   #将输入数据转换为一个列表，每个字典包含一个 ID 和对应的元字段
            {
                "__id__": k,
                **{k1: v1 for k1, v1 in v.items() if k1 in self.meta_fields},
            }
            for k, v in data.items()
        ]
        contents = [v["content"] for v in data.values()]    #提取所有内容字段，准备进行嵌入计算
        batches = [       #将内容分批，以满足最大批处理大小
            contents[i : i + self._max_batch_size]
            for i in range(0, len(contents), self._max_batch_size)
        ]
        async def embed_batch(batch_index, batch):
            return batch_index, await self.embedding_func(batch)

        embedding_tasks = [
            embed_batch(batch_index, batch)
            for batch_index, batch in enumerate(batches)
        ]
        # as_completed returns batches in completion order. Store each result at
        # its original index so vectors remain aligned with their source texts.
        embeddings_list = [None] * len(embedding_tasks)
        for f in tqdm_async(
            asyncio.as_completed(embedding_tasks),
            total=len(embedding_tasks),
            desc="Generating embeddings",
            unit="batch",
        ):
            batch_index, batch_embeddings = await f
            embeddings_list[batch_index] = batch_embeddings
        embeddings = np.concatenate(embeddings_list)     #将所有嵌入结果合并为一个数组
        for i, d in enumerate(list_data):      #将生成的嵌入向量添加到对应的数据字典中
            d["__vector__"] = embeddings[i]
        results = self._client.upsert(datas=list_data)    #调用矢量数据库的 upsert 方法，将数据插入数据库
        return results     #返回插入操作的结果

    async def query(self, query: str, top_k=5):   #异步方法 query，接收查询字符串和返回的前 K 个结果的数量
        embedding = await self.embedding_func([query])    #计算查询字符串的嵌入
        embedding = embedding[0]
        results = self._client.query(    #在矢量数据库中执行查询，返回与查询嵌入相似的前 K 个结果
            query=embedding,
            top_k=top_k,
            better_than_threshold=self.cosine_better_than_threshold,
        )
        results = [    #格式化查询结果，将 ID 和距离添加到每个结果中
            {**dp, "id": dp["__id__"], "distance": dp["__metrics__"]} for dp in results
        ]
        return results     #返回查询结果

    @property
    def client_storage(self):  #定义一个属性 client_storage，用于访问 _client 中的私有存储 _NanoVectorDB__storage，通过 getattr 动态获取
        return getattr(self._client, "_NanoVectorDB__storage")

    async def delete_entity(self, entity_name: str):  # #异步方法 delete_entity，接收一个实体名称并删除对应的实体
        try:      #使用 compute_mdhash_id 函数生成实体 ID，前缀为 "ent-"
            entity_id = [compute_mdhash_id(entity_name, prefix="ent-")]

            if self._client.get(entity_id):   #检查 _client 中是否存在该实体 ID
                self._client.delete(entity_id)    #如果存在，调用 _client 的 delete 方法删除实体，并记录日志
                logger.info(f"Entity {entity_name} have been deleted.")
            else:   #如果不存在，记录日志说明未找到该实体
                logger.info(f"No entity found with name {entity_name}.")
        except Exception as e:   #捕获异常，记录错误日志
            logger.error(f"Error while deleting entity {entity_name}: {e}")

    async def delete_relation(self, entity_name: str):  #异步方法 delete_relation，接收实体名称并删除与该实体相关的所有关系
        try:    #从 client_storage 中获取所有与指定实体名称相关的关系
            relations = [
                dp
                for dp in self.client_storage["data"]
                if dp["src_id"] == entity_name or dp["tgt_id"] == entity_name
            ]
            ids_to_delete = [relation["__id__"] for relation in relations]   #提取要删除的关系 ID

            if ids_to_delete:   #如果有关系 ID，调用 _client 的 delete 方法删除这些关系，并记录日志
                self._client.delete(ids_to_delete)
                logger.info(
                    f"All relations related to entity {entity_name} have been deleted."
                )
            else:  #如果没有相关关系，记录日志说明未找到关系
                logger.info(f"No relations found for entity {entity_name}.")
        except Exception as e:  #捕获异常，记录错误日志
            logger.error(
                f"Error while deleting relations for entity {entity_name}: {e}"
            )

    async def index_done_callback(self):    #异步方法 index_done_callback，调用 _client 的 save 方法保存当前状态
        self._client.save()


@dataclass
class NetworkXStorage(BaseGraphStorage):   #定义一个数据类 NetworkXStorage，继承自 BaseGraphStorage，用于处理图数据
    @staticmethod     #静态方法 load_nx_graph，从指定文件加载 NetworkX 图
    def load_nx_graph(file_name) -> nx.Graph:   #在加载图数据时，检查节点和边的属性。如果发现 partitions 是字符串类型，尝试将其解析为列表。
        if os.path.exists(file_name):
            graph = nx.read_graphml(file_name)

            # 将字符串类型的 partitions 转换为列表
            for node, attrs in graph.nodes(data=True):
                if "partitions" in attrs and isinstance(attrs["partitions"], str):
                    graph.nodes[node]["partitions"] = attrs["partitions"].split(",")

            for u, v, attrs in graph.edges(data=True):
                if "partitions" in attrs and isinstance(attrs["partitions"], str):
                    graph.edges[u, v]["partitions"] = attrs["partitions"].split(",")

            return graph
        return None

    @staticmethod
    def write_nx_graph(graph: nx.Graph, file_name):   #静态方法 write_nx_graph，将 NetworkX 图写入指定文件
        logger.info(  # 记录日志，显示图的节点和边的数量
            f"Writing graph with {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges"
        )
        # Ensure all node and edge attributes are compatible with GraphML
        for node, attrs in graph.nodes(data=True):  ## 将列表转换为逗号分隔的字符串
            for key, value in attrs.items():
                if isinstance(value, list):  # Convert lists to comma-separated strings
                    graph.nodes[node][key] = ",".join(map(str, value))

        for u, v, attrs in graph.edges(data=True):
            for key, value in attrs.items():
                if isinstance(value, list):  # Convert lists to comma-separated strings# 将列表转换为逗号分隔的字符串
                    graph.edges[u, v][key] = ",".join(map(str, value))

        # Write the graph to the file
        nx.write_graphml(graph, file_name)
    @staticmethod
    def stable_largest_connected_component(graph: nx.Graph) -> nx.Graph:    #静态方法 stable_largest_connected_component，返回图中最大的连通分量
        """Refer to https://github.com/microsoft/graphrag/index/graph/utils/stable_lcc.py
        Return the largest connected component of the graph, with nodes and edges sorted in a stable way.
        """
        from graspologic.utils import largest_connected_component      #导入 largest_connected_component 函数

        graph = graph.copy()    #复制图并计算最大的连通分量
        graph = cast(nx.Graph, largest_connected_component(graph))
        node_mapping = {    #创建节点映射，将节点名称标准化为大写并去除空格
            node: html.unescape(node.upper().strip()) for node in graph.nodes()
        }  # type: ignore
        graph = nx.relabel_nodes(graph, node_mapping)    #使用新的节点映射重命名图中的节点
        return NetworkXStorage._stabilize_graph(graph)    #调用 _stabilize_graph 方法以确保图的稳定性并返回

    @staticmethod
    def _stabilize_graph(graph: nx.Graph) -> nx.Graph:     #调用 _stabilize_graph 方法以确保图的稳定性并返回
        """Refer to https://github.com/microsoft/graphrag/index/graph/utils/stable_lcc.py
        Ensure an undirected graph with the same relationships will always be read the same way.
        """
        fixed_graph = nx.DiGraph() if graph.is_directed() else nx.Graph()     #根据输入图的类型（有向或无向）创建一个固定图

        sorted_nodes = graph.nodes(data=True)    #获取图的节点，并根据节点名称排序
        sorted_nodes = sorted(sorted_nodes, key=lambda x: x[0])

        fixed_graph.add_nodes_from(sorted_nodes)     #向固定图中添加排序后的节点
        edges = list(graph.edges(data=True))      #获取图的边列表及其数据

        if not graph.is_directed():    #如果图是无向的，执行以下操作

            def _sort_source_target(edge):     #定义内部函数 _sort_source_target，用于确保边的源和目标按照一定顺序排列
                source, target, edge_data = edge
                if source > target:
                    temp = source
                    source = target
                    target = temp
                return source, target, edge_data

            edges = [_sort_source_target(edge) for edge in edges]    #对所有边进行排序处理

        def _get_edge_key(source: Any, target: Any) -> str:    #定义内部函数 _get_edge_key，用于生成边的唯一键
            return f"{source} -> {target}"

        edges = sorted(edges, key=lambda x: _get_edge_key(x[0], x[1]))    #根据边的键对边进行排序

        fixed_graph.add_edges_from(edges)      #向固定图中添加排序后的边
        return fixed_graph      #返回稳定的图对象

    def __post_init__(self):     #定义 __post_init__ 方法，在初始化后执行额外的操作
        self._graphml_xml_file = os.path.join(    #生成图文件的完整路径，文件名包含当前命名空间
            self.global_config["working_dir"], f"graph_{self.namespace}.graphml"
        )
        preloaded_graph = NetworkXStorage.load_nx_graph(self._graphml_xml_file)    #尝试从文件加载先前保存的图
        if preloaded_graph is not None:    #如果成功加载图，记录日志显示图的节点和边的数量
            logger.info(
                f"Loaded graph from {self._graphml_xml_file} with {preloaded_graph.number_of_nodes()} nodes, {preloaded_graph.number_of_edges()} edges"
            )
        self._graph = preloaded_graph or nx.Graph()    #如果没有加载图，则初始化一个空的 NetworkX 图
        self._clustering_algorithms = {
            "hdrf": self._hdrf_clustering,
        }
        self._node_embed_algorithms = {     #初始化一个字典，映射节点嵌入算法名称到对应的实现方法
            "node2vec": self._node2vec_embed,
        }

    async def index_done_callback(self):    #异步方法 index_done_callback，在索引完成后，将当前图写回文件
        NetworkXStorage.write_nx_graph(self._graph, self._graphml_xml_file)

    async def has_node(self, node_id: str) -> bool:   #异步方法 has_node，检查图中是否存在指定节点
        return self._graph.has_node(node_id)

    async def has_edge(self, source_node_id: str, target_node_id: str) -> bool:     #异步方法 has_edge，检查图中是否存在从源节点到目标节点的边
        return self._graph.has_edge(source_node_id, target_node_id)

    async def get_node(self, node_id: str) -> Union[dict, None]:    #异步方法 get_node，返回指定节点的数据，如果不存在则返回 None
        return self._graph.nodes.get(node_id)

    async def node_degree(self, node_id: str) -> int:    #异步方法 node_degree，返回指定节点的度
        return self._graph.degree(node_id)

    async def edge_degree(self, src_id: str, tgt_id: str) -> int:    #异步方法 edge_degree，返回两个节点的度之和
        return self._graph.degree(src_id) + self._graph.degree(tgt_id)

    async def get_edge(    #异步方法 get_edge，返回指定边的数据，如果不存在则返回 None
        self, source_node_id: str, target_node_id: str
    ) -> Union[dict, None]:
        return self._graph.edges.get((source_node_id, target_node_id))

    async def get_node_edges(self, source_node_id: str):    #异步方法 get_node_edges，返回与指定节点相连的所有边的列表，如果节点不存在则返回 None
        if self._graph.has_node(source_node_id):
            return list(self._graph.edges(source_node_id))
        return None

    async def upsert_node(self, node_id: str, node_data: dict[str, str]):    #异步方法 upsert_node，插入或更新指定节点及其数据
        self._graph.add_node(node_id, **node_data)

    async def upsert_edge(    #异步方法 upsert_edge，插入或更新指定边及其数据
        self, source_node_id: str, target_node_id: str, edge_data: dict[str, str]
    ):
        self._graph.add_edge(source_node_id, target_node_id, **edge_data)

    async def clustering(self, algorithm: str):  # # 根据指定的算法执行聚类操作。
        if algorithm not in self._clustering_algorithms:
            raise ValueError(f"Clustering algorithm {algorithm} not supported")
        await self._clustering_algorithms[algorithm]()


    async def community_schema(self) -> dict[str, SingleCommunitySchema]:   #函数名称不变，内容变了
        """
        生成社区架构的异步方法。

        该方法通过遍历图中的所有边，提取边所属的社区，并构建社区的详细信息字典。
        每个社区是同一级别的，不存在层级信息。

        Returns:
            一个字典，键为社区键，值为包含社区详细信息的字典。
        """
        # 初始化结果字典，为每个社区准备默认属性
        results = defaultdict(
            lambda: dict(
                level=None,
                title=None,
                edges=set(),
                nodes=set(),
                chunk_ids=set(),
                occurrence=0.0
            )
        )

        max_num_ids = 0  # 用于记录社区中最大的 chunk_ids 数量
        levels = defaultdict(set)  # # 用于存储社区
        # 遍历图中的所有边，收集社区信息
        for u, v, edge_data in self._graph.edges(data=True):
            if "partitions" not in edge_data:  # 如果边没有分区信息，则跳过
                continue
            partitions = edge_data["partitions"]  # 提取边的社区信息

            # 遍历边的所有社区信息
            for partition in partitions:
                partition_key = str(partition)  # 确保分区键是字符串    #确保社区键是字符串类型。

                levels[partition_key].add(partition_key)
                results[partition_key]["level"] = partition_key  # 设置社区层级
                results[partition_key]["title"] = f"Partition {partition_key}"  # 设置社区标题
 
                # 添加边到对应社区
                results[partition_key]["edges"].add(tuple(sorted([u, v])))

                # 添加边的两个节点到社区
                results[partition_key]["nodes"].update([u, v])

                # 提取并更新边的 chunk_ids 信息
                chunk_ids = edge_data.get("source_id", "").split(GRAPH_FIELD_SEP)
                results[partition_key]["chunk_ids"].update(chunk_ids)

                # 更新最大的 chunk_ids 数量
                max_num_ids = max(max_num_ids, len(results[partition_key]["chunk_ids"]))

        # 处理并标准化结果字典中的数据
        for k, v in results.items():
            v["edges"] = [list(e) for e in v["edges"]]  # 将 edges 从集合转换为列表
            v["nodes"] = list(v["nodes"])  # 将 nodes 从集合转换为列表
            v["chunk_ids"] = list(v["chunk_ids"])  # 将 chunk_ids 从集合转换为列表

            # 计算社区的出现率
            v["occurrence"] = len(v["chunk_ids"]) / max_num_ids if max_num_ids > 0 else 0.0

        return dict(results)

    def _assign_partitions_to_graph(self, partitions):  # 原来的_cluster_data_to_subgraphs函数
        """
        将聚类/社区划分结果写入图中每条边和每个节点的属性。
        在此过程中，会覆盖原有的 partitions 信息，防止重复。
        """

        # 1. 先清除所有旧的分区信息 （如果存在）           这一步是增量更新需要加的代码，原本的代码当中是没有这一步的
        for u, v in self._graph.edges():
            if "partitions" in self._graph[u][v]:
                self._graph[u][v].pop("partitions")

        for node in self._graph.nodes():
            if "partitions" in self._graph.nodes[node]:
                self._graph.nodes[node].pop("partitions")

        # 2. 写入新的分区数据
        for partition_id, data in partitions.items():
            # 将 partition_id 转换为字符串

            partition_id_str = str(partition_id)

            for u, v in data["edges"]:
                # 添加字符串形式的 partition_id
                # 如果边属性中没有 'partitions' 键，则初始化为空列表
                if "partitions" not in self._graph[u][v]:
                    self._graph[u][v]["partitions"] = []
                self._graph[u][v]["partitions"].append(partition_id_str)

            for node in data["nodes"]:
                # 如果节点属性中没有 'partitions' 键，则初始化为空列表
                if "partitions" not in self._graph.nodes[node]:
                    self._graph.nodes[node]["partitions"] = []
                self._graph.nodes[node]["partitions"].append(partition_id_str)
    async def _hdrf_clustering(self):  #原来的def _leiden_clustering(self)
        """
        基于 HDRF 算法的图聚类方法
        """
        # 参数配置
        k = int(self.global_config.get("graph_cluster_num", 20))  # 分区数量
        if k <= 0:
            raise ValueError("graph_cluster_num must be a positive integer")
        LAMBDA = 1  # 平衡因子
        EPSILON = 1  # 防止分母为零

        # 初始化分区字典，每个分区存储边和节点
        partitions = {i: {"edges": set(), "nodes": set()} for i in range(k)}
        maxsize = 0  # 最大分区大小
        minsize = 0  # 最小分区大小

        # 遍历图中的所有边
        for u, v in self._graph.edges():
            # 计算部分度
            degree_u = len([p for p in partitions.values() if u in p["nodes"]])
            degree_v = len([p for p in partitions.values() if v in p["nodes"]])

            # 计算归一化参数 θ
            theta_u = degree_u / (degree_u + degree_v) if degree_u + degree_v > 0 else 0.5
            theta_v = 1 - theta_u

            # 计算每个分区的得分
            scores = []
            for i in range(k):
                # 负载平衡项
                partition_size = len(partitions[i]["edges"])
                C_HDRF_BAL = LAMBDA * (maxsize - partition_size) / (EPSILON + maxsize - minsize) if maxsize > minsize else 0

                # 顶点复制项
                C_HDRF_REP = 0
                if u in partitions[i]["nodes"]:
                    C_HDRF_REP += 1 + (1 - theta_u)
                if v in partitions[i]["nodes"]:
                    C_HDRF_REP += 1 + (1 - theta_v)

                # 总得分
                C_HDRF = C_HDRF_BAL + C_HDRF_REP
                scores.append((i, C_HDRF))

            # 选择得分最高的分区
            best_partition = max(scores, key=lambda x: x[1])[0]

            # 分配边到最佳分区
            partitions[best_partition]["edges"].add((u, v))
            partitions[best_partition]["nodes"].update([u, v])

            # 更新最大和最小分区大小
            maxsize = max(len(p["edges"]) for p in partitions.values())
            minsize = min(len(p["edges"]) for p in partitions.values())

        # 将分区结果存储到图中
        self._assign_partitions_to_graph(partitions)




    async def delete_node(self, node_id: str):    #异步方法 delete_node，删除指定节点。如果节点存在则删除并记录日志，否则记录警告
        """
        Delete a node from the graph based on the specified node_id.

        :param node_id: The node_id to delete
        """
        if self._graph.has_node(node_id):
            self._graph.remove_node(node_id)
            logger.info(f"Node {node_id} deleted from the graph.")
        else:
            logger.warning(f"Node {node_id} not found in the graph for deletion.")

    async def embed_nodes(self, algorithm: str) -> tuple[np.ndarray, list[str]]:   #异步方法 embed_nodes，根据指定算法生成节点嵌入。如果算法不支持则抛出异常
        if algorithm not in self._node_embed_algorithms:
            raise ValueError(f"Node embedding algorithm {algorithm} not supported")
        return await self._node_embed_algorithms[algorithm]()

    # @TODO: NOT USED
    async def _node2vec_embed(self):    #异步方法 _node2vec_embed，实现具体的节点嵌入算法，这里标记为未使用
        from graspologic import embed     #导入 embed 模块并使用 node2vec_embed 函数生成嵌入

        embeddings, nodes = embed.node2vec_embed(
            self._graph,
            **self.global_config["node2vec_params"],
        )

        nodes_ids = [self._graph.nodes[node_id]["id"] for node_id in nodes]    #提取嵌入结果中的节点 ID，并返回嵌入和节点 ID 列表
        return embeddings, nodes_ids
