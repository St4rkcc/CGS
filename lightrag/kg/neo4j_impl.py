import asyncio    #导入 asyncio 模块，用于编写异步代码。
import os      #导入 os 模块，用于访问操作系统的功能，如环境变量
from dataclasses import dataclass      #从 dataclasses 模块导入 dataclass 装饰器，用于简化类的定义，自动生成初始化方法等
from typing import Any, Union, Tuple, List, Dict     #从 typing 模块导入类型注解，支持静态类型检查
import inspect       #导入 inspect 模块，用于获取对象的内部信息（如函数名、参数等）
from lightrag.utils import logger      #从 lightrag 库中导入 logger，用于日志记录
from ..base import BaseGraphStorage          #从上级目录的 base 模块导入 BaseGraphStorage 类，作为基类
from neo4j import (         #从 neo4j 库导入异步图数据库相关的类和异常处理
    AsyncGraphDatabase,
    exceptions as neo4jExceptions,
    AsyncDriver,
    AsyncManagedTransaction,
)


from tenacity import (      #从 tenacity 库导入重试机制的工具，便于处理重试逻辑
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)


@dataclass
class Neo4JStorage(BaseGraphStorage):      #定义一个数据类 Neo4JStorage，继承自 BaseGraphStorage。使用 @dataclass 装饰器简化类的定义
    @staticmethod
    def load_nx_graph(file_name):       #定义一个静态方法 load_nx_graph，用于加载图，但在生产环境中只打印信息，不执行实际操作
        print("no preloading of graph with neo4j in production")

    def __init__(self, namespace, global_config, embedding_func):     #定义初始化方法，接收 namespace、global_config 和 embedding_func 参数
        super().__init__(         #调用父类 BaseGraphStorage 的初始化方法，传递参数
            namespace=namespace,
            global_config=global_config,
            embedding_func=embedding_func,
        )
        self._driver = None        #初始化 _driver 为 None，并创建一个异步锁 _driver_lock
        self._driver_lock = asyncio.Lock()
        URI = os.environ["NEO4J_URI"]         #从环境变量中获取 Neo4j 数据库的 URI、用户名和密码
        USERNAME = os.environ["NEO4J_USERNAME"]
        PASSWORD = os.environ["NEO4J_PASSWORD"]
        self._driver: AsyncDriver = AsyncGraphDatabase.driver(      #使用获取的 URI 和凭证创建异步数据库驱动 AsyncDriver
            URI, auth=(USERNAME, PASSWORD)
        )
        return None       #初始化方法的末尾，显式返回 None（可省略）

    def __post_init__(self):      #定义后初始化方法，适合在数据类中使用
        self._node_embed_algorithms = {        #初始化 _node_embed_algorithms 字典，映射算法名称到具体实现
            "node2vec": self._node2vec_embed,
        }

    async def close(self):        #定义异步方法 close，用于关闭数据库连接
        if self._driver:       #如果 _driver 存在，则关闭它并将其设置为 None
            await self._driver.close()
            self._driver = None

    async def __aexit__(self, exc_type, exc, tb):       #定义异步上下文管理器的退出方法
        if self._driver:
            await self._driver.close()        #在退出时关闭 _driver（如果存在）

    async def index_done_callback(self):       #定义异步方法 index_done_callback，在知识图谱成功索引时打印信息
        print("KG successfully indexed.")

    async def has_node(self, node_id: str) -> bool:      #定义异步方法 has_node，检查指定节点是否存在
        entity_name_label = node_id.strip('"')       #去掉 node_id 两端的引号，得到实体名称标签

        async with self._driver.session() as session:       #使用 async with 创建一个数据库会话
            query = (        #构建 Cypher 查询，检查节点是否存在
                f"MATCH (n:`{entity_name_label}`) RETURN count(n) > 0 AS node_exists"
            )
            result = await session.run(query)      #异步执行查询
            single_result = await result.single()      #获取查询结果的单个结果
            logger.debug(        #记录调试日志，包含当前函数名、查询和结果
                f'{inspect.currentframe().f_code.co_name}:query:{query}:result:{single_result["node_exists"]}'
            )
            return single_result["node_exists"]      #返回节点是否存在的布尔值

    async def has_edge(self, source_node_id: str, target_node_id: str) -> bool:    #定义异步方法 has_edge，检查源节点和目标节点之间的边是否存在
        entity_name_label_source = source_node_id.strip('"')      #去掉源节点和目标节点 ID 的引号
        entity_name_label_target = target_node_id.strip('"')

        async with self._driver.session() as session:      #使用 async with 创建数据库会话
            query = (      #构建 Cypher 查询，检查源节点和目标节点之间是否存在边
                f"MATCH (a:`{entity_name_label_source}`)-[r]-(b:`{entity_name_label_target}`) "
                "RETURN COUNT(r) > 0 AS edgeExists"
            )
            result = await session.run(query)    #异步执行查询
            single_result = await result.single()     #获取查询结果的单个结果
            logger.debug(       #记录调试日志，包含当前函数名、查询和结果
                f'{inspect.currentframe().f_code.co_name}:query:{query}:result:{single_result["edgeExists"]}'
            )
            return single_result["edgeExists"]      #返回边是否存在的布尔值

    async def get_node(self, node_id: str) -> Union[dict, None]:      #定义一个异步方法 get_node，接收一个节点 ID，返回一个字典或 None
        async with self._driver.session() as session:     #创建一个异步数据库会话
            entity_name_label = node_id.strip('"')      #去掉 node_id 两端的引号，得到实体名称标签
            query = f"MATCH (n:`{entity_name_label}`) RETURN n"       #构建 Cypher 查询，匹配指定标签的节点并返回该节点
            result = await session.run(query)      #异步执行查询
            record = await result.single()      #获取查询结果的单个记录
            if record:     #检查是否有记录返回
                node = record["n"]       #从记录中提取节点
                node_dict = dict(node)          #将节点转换为字典格式
                logger.debug(         #记录调试日志，包含当前函数名、查询和结果
                    f"{inspect.currentframe().f_code.co_name}: query: {query}, result: {node_dict}"
                )
                return node_dict       #返回节点的字典表示
            return None       #如果没有记录，返回 None

    async def node_degree(self, node_id: str) -> int:     #定义一个异步方法 node_degree，接收一个节点 ID，返回该节点的度（边的数量）
        entity_name_label = node_id.strip('"')       #去掉 node_id 两端的引号

        async with self._driver.session() as session:       #创建异步数据库会话
            query = f"""        
                MATCH (n:`{entity_name_label}`)
                RETURN COUNT{{ (n)--() }} AS totalEdgeCount
            """   #构建 Cypher 查询，计算与节点相连的边的数量
            result = await session.run(query)          #异步执行查询
            record = await result.single()      #获取查询结果的单个记录
            if record:       #检查是否有记录返回
                edge_count = record["totalEdgeCount"]       #从记录中提取边的数量
                logger.debug(      #记录调试日志，包含当前函数名、查询和结果
                    f"{inspect.currentframe().f_code.co_name}:query:{query}:result:{edge_count}"
                )
                return edge_count      #返回边的数量
            else:
                return None      #如果没有记录，返回 None

    async def edge_degree(self, src_id: str, tgt_id: str) -> int:      #定义一个异步方法 edge_degree，接收源节点 ID 和目标节点 ID，返回这两个节点的度的总和
        entity_name_label_source = src_id.strip('"')      #去掉源节点和目标节点 ID 的引号
        entity_name_label_target = tgt_id.strip('"')
        src_degree = await self.node_degree(entity_name_label_source)     #分别获取源节点和目标节点的度
        trg_degree = await self.node_degree(entity_name_label_target)

        # Convert None to 0 for addition
        src_degree = 0 if src_degree is None else src_degree     #将 None 值转换为 0，以便进行加法运算
        trg_degree = 0 if trg_degree is None else trg_degree

        degrees = int(src_degree) + int(trg_degree)      #计算两个节点的度的总和
        logger.debug(      #记录调试日志，包含当前函数名和结果
            f"{inspect.currentframe().f_code.co_name}:query:src_Degree+trg_degree:result:{degrees}"
        )
        return degrees       #返回两个节点度的总和

    async def get_edge(       #定义一个异步方法 get_edge，接收源节点 ID 和目标节点 ID，返回它们之间的边的属性字典或 None
        self, source_node_id: str, target_node_id: str
    ) -> Union[dict, None]:
        entity_name_label_source = source_node_id.strip('"')      #去掉源节点和目标节点 ID 的引号
        entity_name_label_target = target_node_id.strip('"')
        """
        Find all edges between nodes of two given labels

        Args:
            source_node_label (str): Label of the source nodes
            target_node_label (str): Label of the target nodes

        Returns:
            list: List of all relationships/edges found
        """
        async with self._driver.session() as session:     #创建异步数据库会话
            query = f"""       
            MATCH (start:`{entity_name_label_source}`)-[r]->(end:`{entity_name_label_target}`)
            RETURN properties(r) as edge_properties
            LIMIT 1
            """.format(
                entity_name_label_source=entity_name_label_source,
                entity_name_label_target=entity_name_label_target,
            )    ##构建 Cypher 查询，匹配源节点和目标节点之间的边，并返回边的属性

            result = await session.run(query)      #异步执行查询
            record = await result.single()      #获取查询结果的单个记录
            if record:     #检查是否有记录返回
                result = dict(record["edge_properties"])     #将边的属性转换为字典格式
                logger.debug(      #记录调试日志，包含当前函数名、查询和结果
                    f"{inspect.currentframe().f_code.co_name}:query:{query}:result:{result}"
                )
                return result     #返回边的属性字典
            else:
                return None     #如果没有记录，返回 None
    #定义一个异步方法 get_node_edges，接收一个源节点 ID，返回一个包含元组的列表，每个元组代表边的源标签和目标标签
    async def get_node_edges(self, source_node_id: str) -> List[Tuple[str, str]]:
        node_label = source_node_id.strip('"')      #去掉 source_node_id 两端的引号，得到节点标签
        #文档字符串，描述该方法的功能：检索特定节点的所有边（关系）
        """
        Retrieves all edges (relationships) for a particular node identified by its label.
        :return: List of dictionaries containing edge information
        """
        query = f"""MATCH (n:`{node_label}`)    
                OPTIONAL MATCH (n)-[r]-(connected)
                RETURN n, r, connected"""     #构建 Cypher 查询，匹配指定标签的节点 n，可选地匹配与 n 连接的节点 connected 及其边 r
        async with self._driver.session() as session:      #创建一个异步数据库会话
            results = await session.run(query)       #异步执行查询并获取结果集
            edges = []      #初始化一个空列表 edges，用于存储边的信息
            async for record in results:      #异步遍历查询结果中的每个记录
                source_node = record["n"]            #从记录中提取源节点和连接节点
                connected_node = record["connected"]

                source_label = (       #获取源节点的标签，如果没有标签则为 None
                    list(source_node.labels)[0] if source_node.labels else None
                )
                target_label = (       #获取连接节点的标签，如果没有标签则为 None
                    list(connected_node.labels)[0]
                    if connected_node and connected_node.labels
                    else None
                )

                if source_label and target_label:     #检查源标签和目标标签是否存在
                    edges.append((source_label, target_label))          #将源标签和目标标签作为元组添加到 edges 列表中

            return edges      #返回包含所有边的标签元组的列表

    @retry(       #使用 tenacity 库的重试装饰器，定义重试策略：最多重试 3 次，使用指数退避策略，针对特定异常类型（如服务不可用、瞬态错误等）进行重试
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception_type(
            (
                neo4jExceptions.ServiceUnavailable,
                neo4jExceptions.TransientError,
                neo4jExceptions.WriteServiceUnavailable,
                neo4jExceptions.ClientError,
            )
        ),
    )
    async def upsert_node(self, node_id: str, node_data: Dict[str, Any]):   #定义一个异步方法 upsert_node，接收节点 ID 和节点数据字典
        """
        Upsert a node in the Neo4j database.

        Args:
            node_id: The unique identifier for the node (used as label)
            node_data: Dictionary of node properties
        """
        label = node_id.strip('"')      #去掉 node_id 的引号，得到节点的标签
        properties = node_data        #将节点数据赋值给 properties

        async def _do_upsert(tx: AsyncManagedTransaction):     #定义一个内部异步函数 _do_upsert，用于在事务中执行节点的合并操作
            query = f"""
            MERGE (n:`{label}`)
            SET n += $properties
            """     #构建 Cypher 查询，使用 MERGE 确保节点存在，并设置或更新其属性
            await tx.run(query, properties=properties)     #在事务中运行查询，将 properties 作为参数传递
            logger.debug(      #记录调试日志，指示节点已被合并和更新
                f"Upserted node with label '{label}' and properties: {properties}"
            )

        try:      #尝试在一个异步数据库会话中执行 _do_upsert 函数
            async with self._driver.session() as session:
                await session.execute_write(_do_upsert)
        except Exception as e:      #捕获异常，记录错误日志，然后抛出异常
            logger.error(f"Error during upsert: {str(e)}")
            raise

    @retry(     #重试装饰器，定义与 upsert_node 相同的重试策略，但不包括 ClientError
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception_type(
            (
                neo4jExceptions.ServiceUnavailable,
                neo4jExceptions.TransientError,
                neo4jExceptions.WriteServiceUnavailable,
            )
        ),
    )
    async def upsert_edge(      #定义异步方法 upsert_edge，接收源节点 ID、目标节点 ID 和边数据字典
        self, source_node_id: str, target_node_id: str, edge_data: Dict[str, Any]
    ):
        """
        Upsert an edge and its properties between two nodes identified by their labels.

        Args:
            source_node_id (str): Label of the source node (used as identifier)
            target_node_id (str): Label of the target node (used as identifier)
            edge_data (dict): Dictionary of properties to set on the edge
        """
        source_node_label = source_node_id.strip('"')     #去掉源节点和目标节点 ID 的引号
        target_node_label = target_node_id.strip('"')
        edge_properties = edge_data         #将边数据赋值给 edge_properties

        async def _do_upsert_edge(tx: AsyncManagedTransaction):     #定义一个内部异步函数 _do_upsert_edge，用于在事务中执行边的合并操作
            query = f"""
            MATCH (source:`{source_node_label}`)
            WITH source
            MATCH (target:`{target_node_label}`)
            MERGE (source)-[r:DIRECTED]->(target)
            SET r += $properties
            RETURN r
            """    #构建 Cypher 查询，匹配源节点和目标节点，合并它们之间的边，并设置或更新边的属性
            await tx.run(query, properties=edge_properties)    #在事务中运行查询，将 edge_properties 作为参数传递
            logger.debug(     #记录调试日志，指示边已被合并和更新
                f"Upserted edge from '{source_node_label}' to '{target_node_label}' with properties: {edge_properties}"
            )

        try:    #尝试在一个异步数据库会话中执行 _do_upsert_edge 函数
            
            async with self._driver.session() as session:
                await session.execute_write(_do_upsert_edge)
        except Exception as e:    #捕获异常，记录错误日志，然后抛出异常
            logger.error(f"Error during edge upsert: {str(e)}")
            raise

    async def _node2vec_embed(self):     #定义一个异步方法 _node2vec_embed，该方法的具体实现尚未完成
        print("Implemented but never called.")     #打印一条信息，表明该方法已实现但从未被调用
