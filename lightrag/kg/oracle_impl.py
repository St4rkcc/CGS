import asyncio     #导入 asyncio 模块，用于异步编程

# import html
# import os
from dataclasses import dataclass        #从 dataclasses 模块导入 dataclass 装饰器，用于简化数据类的定义
from typing import Union        #从 typing 模块导入 Union 类型，用于类型注解，表示可能的多种类型
import numpy as np        #导入 numpy 库，常用于数值计算和数组操作
import array        #导入 Python 的内置 array 模块，用于创建数组对象

from ..utils import logger           #从上级目录的 utils 模块导入 logger，用于日志记录
from ..base import (          #从上级目录的 base 模块导入三个基类：BaseGraphStorage、BaseKVStorage 和 BaseVectorStorage
    BaseGraphStorage,
    BaseKVStorage,
    BaseVectorStorage,
)

import oracledb        #导入 oracledb 库，用于与 Oracle 数据库进行交互


class OracleDB:       #定义一个名为 OracleDB 的类，表示 Oracle 数据库连接的封装
    def __init__(self, config, **kwargs):        #定义初始化方法，接收数据库配置和其他可选参数
        self.host = config.get("host", None)
        self.port = config.get("port", None)        #从配置字典中提取数据库连接的相关信息，包括主机、端口、用户名、密码、数据源名称（DSN）、配置目录、钱包位置、钱包密码和工作空间
        self.user = config.get("user", None)
        self.password = config.get("password", None)
        self.dsn = config.get("dsn", None)
        self.config_dir = config.get("config_dir", None)
        self.wallet_location = config.get("wallet_location", None)
        self.wallet_password = config.get("wallet_password", None)
        self.workspace = config.get("workspace", None)
        self.max = 12       #设置连接池的最大连接数和增量
        self.increment = 1
        logger.info(f"Using the label {self.workspace} for Oracle Graph as identifier")     #记录日志，指示正在使用的工作空间标签
        if self.user is None or self.password is None:    #如果缺少用户名或密码，则引发错误
            raise ValueError("Missing database user or password in addon_params")

        try:    #尝试设置 oracledb 的默认行为，禁用大对象（LOBs）的自动提取
            oracledb.defaults.fetch_lobs = False

            self.pool = oracledb.create_pool_async(    #创建一个异步连接池，使用提供的数据库连接参数
                user=self.user,
                password=self.password,
                dsn=self.dsn,
                config_dir=self.config_dir,
                wallet_location=self.wallet_location,
                wallet_password=self.wallet_password,
                min=1,
                max=self.max,
                increment=self.increment,
            )
            logger.info(f"Connected to Oracle database at {self.dsn}")    #记录日志，指示已成功连接到 Oracle 数据库
        except Exception as e:    #捕获连接异常，记录错误日志并抛出异常
            logger.error(f"Failed to connect to Oracle database at {self.dsn}")
            logger.error(f"Oracle database error: {e}")
            raise

    def numpy_converter_in(self, value):   #定义一个方法，将 NumPy 数组转换为 Python 的 array.array
        """Convert numpy array to array.array"""
        if value.dtype == np.float64:   #根据 NumPy 数组的数据类型，确定相应的 array 类型代码
            dtype = "d"
        elif value.dtype == np.float32:
            dtype = "f"
        else:
            dtype = "b"
        return array.array(dtype, value)    #返回转换后的 array.array 对象

    def input_type_handler(self, cursor, value, arraysize):   #定义一个方法，用于设置输入数据的类型处理器
        """Set the type handler for the input data"""
        if isinstance(value, np.ndarray):    #如果输入值是 NumPy 数组，则返回一个游标变量，指定使用 numpy_converter_in 进行转换
            return cursor.var(
                oracledb.DB_TYPE_VECTOR,
                arraysize=arraysize,
                inconverter=self.numpy_converter_in,
            )

    def numpy_converter_out(self, value):       #定义一个方法，将 array.array 转换为 NumPy 数组
        """Convert array.array to numpy array"""
        if value.typecode == "b":      #根据 array.array 的类型代码，确定相应的 NumPy 数据类型
            dtype = np.int8
        elif value.typecode == "f":
            dtype = np.float32
        else:
            dtype = np.float64
        return np.array(value, copy=False, dtype=dtype)      #返回转换后的 NumPy 数组

    def output_type_handler(self, cursor, metadata):        #定义一个方法，用于设置输出数据的类型处理器
        """Set the type handler for the output-4omini data"""
        if metadata.type_code is oracledb.DB_TYPE_VECTOR:     #如果输出数据的类型代码是 DB_TYPE_VECTOR，则返回一个游标变量，指定使用 numpy_converter_out 进行转换
            return cursor.var(
                metadata.type_code,
                arraysize=cursor.arraysize,
                outconverter=self.numpy_converter_out,
            )
    #这段代码实现了一个 OracleDB 类，封装了与 Oracle 数据库的连接和数据处理。主要功能包括
    async def check_tables(self):    #定义一个异步方法 check_tables，用于检查数据库中是否存在特定表
        for k, v in TABLES.items():      #遍历 TABLES 字典，k 为表名，v 为与该表相关的元数据（如 DDL）
            try:    #开始一个 try 块以处理可能的异常
                if k.lower() == "lightrag_graph":     #检查表名是否为 lightrag_graph，忽略大小写
                    await self.query(    #如果是 lightrag_graph 表，则执行特定查询以检查该图表的存在性
                        "SELECT id FROM GRAPH_TABLE (lightrag_graph MATCH (a) COLUMNS (a.id)) fetch first row only"
                    )
                else:  #对于其他表，执行简单查询以确认表的存在性
                    await self.query("SELECT 1 FROM {k}".format(k=k))
            except Exception as e:     #捕获在查询表时可能发生的异常
                logger.error(f"Failed to check table {k} in Oracle database")    #记录错误日志，指示检查表时失败
                logger.error(f"Oracle database error: {e}")      #记录与数据库相关的错误信息
                try:   #尝试执行表的 DDL（数据定义语言）语句以创建表
                    # print(v["ddl"])
                    await self.execute(v["ddl"])
                    logger.info(f"Created table {k} in Oracle database")   #记录日志，指示已成功创建表
                except Exception as e:    #捕获在创建表时可能发生的异常
                    logger.error(f"Failed to create table {k} in Oracle database")   #记录错误日志，指示创建表时失败
                    logger.error(f"Oracle database error: {e}")     #记录与数据库相关的错误信息

        logger.info("Finished check all tables in Oracle database")     #记录日志，指示所有表的检查已完成

    async def query(   #定义一个异步方法 query，接收 SQL 查询字符串、参数字典和一个布尔值 multirows，返回一个字典或 None
        self, sql: str, params: dict = None, multirows: bool = False
    ) -> Union[dict, None]:
        async with self.pool.acquire() as connection:    #异步获取一个连接池中的连接
            connection.inputtypehandler = self.input_type_handler       #设置连接的输入和输出类型处理器
            connection.outputtypehandler = self.output_type_handler
            with connection.cursor() as cursor:      #创建游标以执行 SQL 查询
                try:   #尝试异步执行查询，传递 SQL 语句和参数
                    await cursor.execute(sql, params)
                except Exception as e:   #捕获执行查询时的异常，记录错误信息并打印 SQL 和参数，随后抛出异常
                    logger.error(f"Oracle database error: {e}")
                    print(sql)
                    print(params)
                    raise
                columns = [column[0].lower() for column in cursor.description]    #获取查询结果的列名，并将其转换为小写
                if multirows:   #检查是否需要获取多行结果
                    rows = await cursor.fetchall()    #异步获取所有结果行
                    if rows:     #如果有结果行，将其转换为字典格式；如果没有结果，返回空列表
                        data = [dict(zip(columns, row)) for row in rows]
                    else:
                        data = []
                else:      #如果只需要单行结果，异步获取一行
                    row = await cursor.fetchone()
                    if row:      #如果有结果行，将其转换为字典；如果没有结果，返回 None
                        data = dict(zip(columns, row))
                    else:
                        data = None
                return data          #返回查询结果（字典或列表）

    async def execute(self, sql: str, data: list | dict = None):    #定义一个异步方法 execute，接收 SQL 语句和可选的参数（列表或字典）
        # logger.info("go into OracleDB execute method")
        try:     #尝试获取连接池中的连接
            async with self.pool.acquire() as connection:
                connection.inputtypehandler = self.input_type_handler     #设置连接的输入和输出类型处理器
                connection.outputtypehandler = self.output_type_handler
                with connection.cursor() as cursor:    #创建游标以执行 SQL 语句
                    if data is None:     #如果没有参数，则直接执行 SQL 语句
                        await cursor.execute(sql)
                    else:      #如果有参数，则使用参数执行 SQL 语句
                        # print(data)
                        # print(sql)
                        await cursor.execute(sql, data)
                    await connection.commit()     #提交事务，保存更改
        except Exception as e:     #捕获异常，记录错误信息，打印 SQL 和参数，并抛出异常
            logger.error(f"Oracle database error: {e}")
            print(sql)
            print(data)
            raise
        #这段代码主要用于管理 Oracle 数据库中的表，包括检查表的存在性和创建缺失的表

@dataclass
class OracleKVStorage(BaseKVStorage):    #定义一个数据类 OracleKVStorage，继承自 BaseKVStorage。使用 @dataclass 装饰器，自动生成初始化方法等
    # should pass db object to self.db
    def __post_init__(self):    #定义一个后初始化方法 __post_init__，在初始化后执行额外的设置
        self._data = {}      #初始化一个空字典 _data，用于存储键值对
        self._max_batch_size = self.global_config["embedding_batch_num"]    #从全局配置中获取嵌入批处理大小，赋值给 _max_batch_size

    ################ QUERY METHODS ################

    async def get_by_id(self, id: str) -> Union[dict, None]:   #定义一个异步方法 get_by_id，根据给定的 ID 获取文档的完整数据，返回一个字典或 None
        """根据 id 获取 doc_full 数据."""
        SQL = SQL_TEMPLATES["get_by_id_" + self.namespace]   #从 SQL_TEMPLATES 中获取相应的 SQL 模板，使用当前命名空间构建 SQL 查询
        params = {"workspace": self.db.workspace, "id": id}   #构建参数字典，包含工作空间和文档 ID
        # print("get_by_id:"+SQL)
        res = await self.db.query(SQL, params)   #异步执行查询，获取结果
        if res:     #如果查询结果存在，将其赋值给 data
            data = res  # {"data":res}
            # print (data)
            return data   #返回查询结果
        else:
            return None    #如果没有结果，返回 None

    # Query by id
    async def get_by_ids(self, ids: list[str], fields=None) -> Union[list[dict], None]:   #定义一个异步方法 get_by_ids，根据给定的 ID 列表获取文档的切片数据，返回一个字典列表或 None
        """根据 id 获取 doc_chunks 数据"""
        SQL = SQL_TEMPLATES["get_by_ids_" + self.namespace].format(   #从 SQL_TEMPLATES 中获取相应的 SQL 模板，并格式化 SQL 查询，将 ID 列表转换为字符串
            ids=",".join([f"'{id}'" for id in ids])
        )
        params = {"workspace": self.db.workspace}    #构建参数字典，包含工作空间
        # print("get_by_ids:"+SQL)
        # print(params)
        res = await self.db.query(SQL, params, multirows=True)    #异步执行查询，获取多个结果行
        if res:    #如果查询结果存在，将其赋值给 data
            data = res  # [{"data":i} for i in res]
            # print(data)
            return data    #返回查询结果
        else:
            return None   #如果没有结果，返回 None

    async def filter_keys(self, keys: list[str]) -> set[str]:   #定义一个异步方法 filter_keys，接收一个键的列表，返回一个集合，集合中包含不重复的键
        """过滤掉重复内容"""
        SQL = SQL_TEMPLATES["filter_keys"].format(    #从 SQL_TEMPLATES 中获取相应的 SQL 模板，格式化查询，将键列表转换为字符串
            table_name=N_T[self.namespace], ids=",".join([f"'{id}'" for id in keys])
        )
        params = {"workspace": self.db.workspace}     #构建参数字典，包含工作空间
        try:     #尝试异步执行查询，检查是否有重复的键
            await self.db.query(SQL, params)
        except Exception as e:    #捕获异常，记录错误日志并打印 SQL 和参数
            logger.error(f"Oracle database error: {e}")
            print(SQL)
            print(params)
        res = await self.db.query(SQL, params, multirows=True)    #异步执行查询，以获取多个结果行
        data = None      #初始化 data 为 None
        if res:    #如果查询结果存在，提取存在的键
            exist_keys = [key["id"] for key in res]
            data = set([s for s in keys if s not in exist_keys])    #创建一个集合，包含输入的键中不在存在键列表中的键
        else:    #如果查询结果不存在，将存在键初始化为空列表，并返回所有输入键的集合
            exist_keys = []
            data = set([s for s in keys if s not in exist_keys])
        return data   #返回过滤后的键集合
        #这段代码实现了一个 OracleKVStorage 类，用于在 Oracle 数据库中进行键值存储操作
    ################ INSERT METHODS ################
    async def upsert(self, data: dict[str, dict]):    #定义一个异步方法 upsert，接收一个字典 data，其键为字符串，值为字典。该方法的目的是将数据插入或更新到数据库中
        left_data = {k: v for k, v in data.items() if k not in self._data}    #创建一个字典 left_data，包含在 data 中但不在 _data 中的项
        self._data.update(left_data)   #将 left_data 中的项更新到实例的 _data 字典中
        # print(self._data)   #注释掉的打印语句，用于调试，显示当前 _data 的状态
        # values = []
        if self.namespace == "text_chunks":    #检查当前命名空间是否为 "text_chunks"
            list_data = [   #构建一个列表 list_data，将每个项的键与值组合，添加一个新的键 "__id__"，其值为原字典的键
                {
                    "__id__": k,
                    **{k1: v1 for k1, v1 in v.items()},
                }
                for k, v in data.items()
            ]
            contents = [v["content"] for v in data.values()]   #提取 data 中每个项的 "content" 字段，生成一个列表 contents
            batches = [    #将 contents 列表分割成多个批次，大小为 _max_batch_size，生成一个批次列表 batches
                contents[i : i + self._max_batch_size]
                for i in range(0, len(contents), self._max_batch_size)
            ]
            embeddings_list = await asyncio.gather(   #异步并行调用 self.embedding_func 函数处理每个批次，以生成嵌入向量，结果存储在 embeddings_list 中
                *[self.embedding_func(batch) for batch in batches]
            )
            embeddings = np.concatenate(embeddings_list)    #将所有批次生成的嵌入向量合并为一个 NumPy 数组 embeddings
            for i, d in enumerate(list_data):   #将生成的嵌入向量添加到 list_data 中的每个项，键为 "__vector__"
                d["__vector__"] = embeddings[i]
            # print(list_data)      #注释掉的打印语句，用于调试，显示当前的 list_data 状态
            for item in list_data:      #遍历 list_data 中的每个项进行数据库插入或更新操作
                merge_sql = SQL_TEMPLATES["merge_chunk"]    #从 SQL_TEMPLATES 中获取适用于插入或更新的 SQL 语句模板
                data = {     #构建一个字典 data，包含插入或更新所需的字段
                    "check_id": item["__id__"],
                    "id": item["__id__"],
                    "content": item["content"],
                    "workspace": self.db.workspace,
                    "tokens": item["tokens"],
                    "chunk_order_index": item["chunk_order_index"],
                    "full_doc_id": item["full_doc_id"],
                    "content_vector": item["__vector__"],
                }
                # print(merge_sql)    #注释掉的打印语句，用于调试，显示当前的 SQL 语句
                await self.db.execute(merge_sql, data)     #异步执行 SQL 语句，将数据插入或更新到数据库中

        if self.namespace == "full_docs":    #检查当前命名空间是否为 "full_docs"
            for k, v in self._data.items():      #遍历 _data 中的每个项
                # values.clear()
                merge_sql = SQL_TEMPLATES["merge_doc_full"]     #从 SQL_TEMPLATES 中获取适用于插入或更新的 SQL 语句模板
                data = {     #构建一个字典 data，包含插入或更新所需的字段
                    "check_id": k,
                    "id": k,
                    "content": v["content"],
                    "workspace": self.db.workspace,
                }
                # print(merge_sql)
                await self.db.execute(merge_sql, data)     #异步执行 SQL 语句，将数据插入或更新到数据库中
        return left_data    #返回 left_data，即新添加到 _data 的数据

    async def index_done_callback(self):     #定义一个异步方法 index_done_callback，用于处理索引完成后的回调
        if self.namespace in ["full_docs", "text_chunks"]:    #检查当前命名空间是否为 "full_docs" 或 "text_chunks"
            logger.info("full doc and chunk data had been saved into oracle db!")    #记录日志，指示完整文档和切片数据已成功保存到 Oracle 数据库中
    #这段代码主要实现了一个 upsert 方法和一个回调方法 index_done_callback，用于在 Oracle 数据库中插入或更新键值数据

@dataclass
class OracleVectorDBStorage(BaseVectorStorage):#定义一个数据类 OracleVectorDBStorage，继承自 BaseVectorStorage。使用 @dataclass 装饰器，自动生成初始化方法等
    cosine_better_than_threshold: float = 0.2    #定义一个浮点数属性 cosine_better_than_threshold，默认值为 0.2。该属性用于设定余弦相似度的阈值，以过滤查询结果

    def __post_init__(self):   #定义一个后初始化方法 __post_init__，在初始化后执行额外的设置。当前实现为空，不执行任何操作
        pass

    async def upsert(self, data: dict[str, dict]):   #定义一个异步方法 upsert，接收一个字典 data，其键为字符串，值为字典。该方法的目的是向向量数据库中插入数据
        """向向量数据库中插入数据"""
        pass    #当前实现为空，未执行任何操作

    async def index_done_callback(self):   #定义一个异步方法 index_done_callback，用于处理索引完成后的回调
        pass

    #################### query method ###############
    async def query(self, query: str, top_k=5) -> Union[dict, list[dict]]:   #定义一个异步方法 query，接收一个查询字符串 query 和一个可选参数 top_k（默认值为 5），用于指定返回的结果数量。该方法返回一个字典或字典列表
        """从向量数据库中查询数据"""
        embeddings = await self.embedding_func([query])   #异步调用 self.embedding_func 计算查询字符串的嵌入向量，结果存储在 embeddings 中
        embedding = embeddings[0]   #提取计算得到的第一个嵌入向量（假设只返回一个）
        # 转换精度
        dtype = str(embedding.dtype).upper()    #获取嵌入向量的数据类型，并将其转换为大写字符串
        dimension = embedding.shape[0]    #获取嵌入向量的维度，即向量中元素的数量
        embedding_string = "[" + ", ".join(map(str, embedding.tolist())) + "]"   #将嵌入向量转换为字符串格式，以便在 SQL 查询中使用

        SQL = SQL_TEMPLATES[self.namespace].format(dimension=dimension, dtype=dtype)    #从 SQL_TEMPLATES 中获取适用于当前命名空间的 SQL 查询模板，并格式化 SQL 语句，插入向量的维度和数据类型
        params = {    #构建参数字典 params，包含查询所需的嵌入向量字符串、工作空间、返回结果数量和余弦相似度阈值
            "embedding_string": embedding_string,
            "workspace": self.db.workspace,
            "top_k": top_k,
            "better_than_threshold": self.cosine_better_than_threshold,
        }
        # print(SQL)    #注释掉的打印语句，用于调试，显示当前的 SQL 语句
        results = await self.db.query(SQL, params=params, multirows=True)    #异步执行 SQL 查询，获取结果，允许返回多行
        # print("vector search result:",results)
        return results    #返回查询结果
        #这段代码实现了一个 OracleVectorDBStorage 类,适合用于需要处理向量数据存储和检索的应用场景

@dataclass
class OracleGraphStorage(BaseGraphStorage):   #定义一个数据类 OracleGraphStorage，继承自 BaseGraphStorage。使用 @dataclass 装饰器，自动生成初始化方法等
    """基于Oracle的图存储模块"""

    def __post_init__(self):   #定义一个后初始化方法 __post_init__，在初始化后执行额外的设置
        """从graphml文件加载图"""    #方法说明，表明该方法的功能是加载图结构
        self._max_batch_size = self.global_config["embedding_batch_num"]   #从全局配置中获取嵌入批处理大小，赋值给 _max_batch_size

    #################### insert method ################

    async def upsert_node(self, node_id: str, node_data: dict[str, str]):   #定义一个异步方法 upsert_node，接收节点 ID 和节点数据字典，目的是插入或更新节点
        """插入或更新节点"""
        # print("go into upsert node method")       #注释掉的打印语句，用于调试，指示已进入 upsert_node 方法
        entity_name = node_id       #提取节点的各种信息，并记录调试日志
        entity_type = node_data["entity_type"]
        description = node_data["description"]
        source_id = node_data["source_id"]
        logger.debug(f"entity_name:{entity_name}, entity_type:{entity_type}")

        content = entity_name + description       #构建内容字符串，将节点名称与描述拼接
        contents = [content]       #将内容放入列表 contents 中
        batches = [    #将内容列表分割成多个批次，大小为 _max_batch_size
            contents[i : i + self._max_batch_size]
            for i in range(0, len(contents), self._max_batch_size)
        ]
        embeddings_list = await asyncio.gather(     #异步并行调用 self.embedding_func 处理每个批次，以生成嵌入向量，结果存储在 embeddings_list 中
            *[self.embedding_func(batch) for batch in batches]
        )
        embeddings = np.concatenate(embeddings_list)   #将所有批次生成的嵌入向量合并为一个 NumPy 数组 embeddings
        content_vector = embeddings[0]     #提取第一个嵌入向量作为 content_vector
        merge_sql = SQL_TEMPLATES["merge_node"]       #从 SQL_TEMPLATES 中获取适用于插入或更新节点的 SQL 语句模板
        data = {      #构建一个字典 data，包含插入或更新所需的字段
            "workspace": self.db.workspace,
            "name": entity_name,
            "entity_type": entity_type,
            "description": description,
            "source_chunk_id": source_id,
            "content": content,
            "content_vector": content_vector,
        }
        # print(merge_sql)
        await self.db.execute(merge_sql, data)   #异步执行 SQL 语句，将数据插入或更新到数据库中
        # self._graph.add_node(node_id, **node_data)    #注释掉的代码，表示可以将节点添加到图中（当前未执行）

    async def upsert_edge(   #定义一个异步方法 upsert_edge，接收源节点 ID、目标节点 ID 和边的数据字典，目的是插入或更新边
        self, source_node_id: str, target_node_id: str, edge_data: dict[str, str]
    ):
        """插入或更新边"""
        # print("go into upsert edge method")    #注释掉的打印语句，用于调试，指示已进入 upsert_edge 方法
        source_name = source_node_id     #提取边的各种信息，并记录调试日志
        target_name = target_node_id
        weight = edge_data["weight"]
        keywords = edge_data["keywords"]
        description = edge_data["description"]
        source_chunk_id = edge_data["source_id"]
        logger.debug(
            f"source_name:{source_name}, target_name:{target_name}, keywords: {keywords}"
        )

        content = keywords + source_name + target_name + description     #构建内容字符串，将关键词、源节点名称、目标节点名称和描述拼接
        contents = [content]     #将内容放入列表 contents 中
        batches = [       #将内容列表分割成多个批次，大小为 _max_batch_size
            contents[i : i + self._max_batch_size]
            for i in range(0, len(contents), self._max_batch_size)
        ]
        embeddings_list = await asyncio.gather(     #异步并行调用 self.embedding_func 处理每个批次，以生成嵌入向量，结果存储在 embeddings_list 中
            *[self.embedding_func(batch) for batch in batches]
        )
        embeddings = np.concatenate(embeddings_list)      #将所有批次生成的嵌入向量合并为一个 NumPy 数组 embeddings
        content_vector = embeddings[0]      #提取第一个嵌入向量作为 content_vector
        merge_sql = SQL_TEMPLATES["merge_edge"]     #从 SQL_TEMPLATES 中获取适用于插入或更新边的 SQL 语句模板
        data = {      #构建一个字典 data，包含插入或更新所需的字段
            "workspace": self.db.workspace,
            "source_name": source_name,
            "target_name": target_name,
            "weight": weight,
            "keywords": keywords,
            "description": description,
            "source_chunk_id": source_chunk_id,
            "content": content,
            "content_vector": content_vector,
        }
        # print(merge_sql)
        await self.db.execute(merge_sql, data)     #异步执行 SQL 语句，将数据插入或更新到数据库中
        # self._graph.add_edge(source_node_id, target_node_id, **edge_data)      #注释掉的代码，表示可以将边添加到图中（当前未执行）

    async def embed_nodes(self, algorithm: str) -> tuple[np.ndarray, list[str]]:     #定义一个异步方法 embed_nodes，接收一个算法名称，返回节点的嵌入向量和节点 ID 列表
        """为节点生成向量"""
        if algorithm not in self._node_embed_algorithms:    #检查所给算法是否在支持的节点嵌入算法列表中，不支持则抛出异常
            raise ValueError(f"Node embedding algorithm {algorithm} not supported")
        return await self._node_embed_algorithms[algorithm]()      #调用指定的嵌入算法并返回结果

    async def _node2vec_embed(self):     #定义一个异步方法 _node2vec_embed，用于为节点生成向量
        """为节点生成向量"""
        from graspologic import embed        #导入 graspologic 库中的 embed 模块

        embeddings, nodes = embed.node2vec_embed(     #使用 node2vec 算法生成节点的嵌入向量
            self._graph,
            **self.config["node2vec_params"],
        )

        nodes_ids = [self._graph.nodes[node_id]["id"] for node_id in nodes]    #提取生成的节点 ID
        return embeddings, nodes_ids     #返回嵌入向量和节点 ID 列表

    async def index_done_callback(self):     #定义一个异步方法 index_done_callback，用于处理索引完成后的回调
        """写入graphhml图文件"""
        logger.info(    #记录日志，指示节点和边的数据已成功保存到 Oracle 数据库中
            "Node and edge data had been saved into oracle db already, so nothing to do here!"
        )
    #这段代码实现了一个 OracleGraphStorage 类，主要用于在 Oracle 数据库中插入或更新图数据
    #################### query method #################
    async def has_node(self, node_id: str) -> bool:   #定义一个异步方法 has_node，接收一个字符串 node_id，用于检查节点是否存在
        """根据节点id检查节点是否存在"""
        SQL = SQL_TEMPLATES["has_node"]   #从 SQL_TEMPLATES 中获取用于查询节点是否存在的 SQL 语句模板
        params = {"workspace": self.db.workspace, "node_id": node_id}      #构建参数字典 params，包含工作空间和节点 ID
        # print(SQL)
        # print(self.db.workspace, node_id)
        res = await self.db.query(SQL, params)    #异步执行 SQL 查询，检查节点是否存在，结果存储在 res 中
        if res:    #如果查询结果存在，返回 True，表示节点存在
            # print("Node exist!",res)
            return True
        else:    #如果查询结果不存在，返回 False，表示节点不存在
            # print("Node not exist!")
            return False

    async def has_edge(self, source_node_id: str, target_node_id: str) -> bool:   #定义一个异步方法 has_edge，接收源节点 ID 和目标节点 ID，用于检查边是否存在
        """根据源和目标节点id检查边是否存在"""
        SQL = SQL_TEMPLATES["has_edge"]   #从 SQL_TEMPLATES 中获取用于查询边是否存在的 SQL 语句模板
        params = {    #构建参数字典 params，包含工作空间、源节点 ID 和目标节点 ID
            "workspace": self.db.workspace,
            "source_node_id": source_node_id,
            "target_node_id": target_node_id,
        }
        # print(SQL)    #异步执行 SQL 查询，检查边是否存在，结果存储在 res 中
        res = await self.db.query(SQL, params)
        if res:    #如果查询结果存在，返回 True，表示边存在
            # print("Edge exist!",res)
            return True
        else:     #如果查询结果不存在，返回 False，表示边不存在
            # print("Edge not exist!")
            return False

    async def node_degree(self, node_id: str) -> int:    #定义一个异步方法 node_degree，接收节点 ID，用于获取节点的度
        """根据节点id获取节点的度"""
        SQL = SQL_TEMPLATES["node_degree"]    #从 SQL_TEMPLATES 中获取用于查询节点度的 SQL 语句模板
        params = {"workspace": self.db.workspace, "node_id": node_id}     #构建参数字典 params，包含工作空间和节点 ID
        # print(SQL)
        res = await self.db.query(SQL, params)      #异步执行 SQL 查询，获取节点度，结果存储在 res 中
        if res:     #如果查询结果存在，返回节点的度
            # print("Node degree",res["degree"])
            return res["degree"]
        else:      #如果查询结果不存在，返回 0，表示节点的度为零
            # print("Edge not exist!")
            return 0

    async def edge_degree(self, src_id: str, tgt_id: str) -> int:    #定义一个异步方法 edge_degree，接收源节点 ID 和目标节点 ID，用于获取边的度
        """根据源和目标节点id获取边的度"""
        degree = await self.node_degree(src_id) + await self.node_degree(tgt_id)    #分别获取源节点和目标节点的度，并将其相加，结果存储在 degree 中
        # print("Edge degree",degree)
        return degree    #返回边的度

    async def get_node(self, node_id: str) -> Union[dict, None]:     #定义一个异步方法 get_node，接收节点 ID，用于获取节点数据
        """根据节点id获取节点数据"""
        SQL = SQL_TEMPLATES["get_node"]    #从 SQL_TEMPLATES 中获取用于查询节点数据的 SQL 语句模板
        params = {"workspace": self.db.workspace, "node_id": node_id}     #构建参数字典 params，包含工作空间和节点 ID
        # print(self.db.workspace, node_id)
        # print(SQL)
        res = await self.db.query(SQL, params)    #异步执行 SQL 查询，获取节点数据，结果存储在 res 中
        if res:      #如果查询结果存在，返回节点数据
            # print("Get node!",self.db.workspace, node_id,res)
            return res
        else:     #如果查询结果不存在，返回 None
            # print("Can't get node!",self.db.workspace, node_id)
            return None

    async def get_edge(      #定义一个异步方法 get_edge，接收源节点 ID 和目标节点 ID，用于获取边数据
        self, source_node_id: str, target_node_id: str
    ) -> Union[dict, None]:
        """根据源和目标节点id获取边"""
        SQL = SQL_TEMPLATES["get_edge"]    #从 SQL_TEMPLATES 中获取用于查询边数据的 SQL 语句模板
        params = {     #构建参数字典 params，包含工作空间、源节点 ID 和目标节点 ID
            "workspace": self.db.workspace,
            "source_node_id": source_node_id,
            "target_node_id": target_node_id,
        }
        res = await self.db.query(SQL, params)     #异步执行 SQL 查询，获取边数据，结果存储在 res 中
        if res:     #如果查询结果存在，返回边数据
            # print("Get edge!",self.db.workspace, source_node_id, target_node_id,res[0])
            return res
        else:     #如果查询结果不存在，返回 None
            # print("Edge not exist!",self.db.workspace, source_node_id, target_node_id)
            return None

    async def get_node_edges(self, source_node_id: str):     #定义一个异步方法 get_node_edges，接收源节点 ID，用于获取该节点的所有边
        """根据节点id获取节点的所有边"""
        if await self.has_node(source_node_id):    #检查源节点是否存在
            SQL = SQL_TEMPLATES["get_node_edges"]     #从 SQL_TEMPLATES 中获取查询该节点所有边的 SQL 语句，并执行查询
            params = {"workspace": self.db.workspace, "source_node_id": source_node_id}
            res = await self.db.query(sql=SQL, params=params, multirows=True)
            if res:     #如果查询结果存在，将每条边的源节点和目标节点名称提取到列表 data 中并返回
                data = [(i["source_name"], i["target_name"]) for i in res]
                # print("Get node edge!",self.db.workspace, source_node_id,data)
                return data
            else:     #如果查询结果不存在，返回空列表
                # print("Node Edge not exist!",self.db.workspace, source_node_id)
                return []

    async def get_all_nodes(self, limit: int):    #定义一个异步方法 get_all_nodes，接收一个整数 limit，用于查询所有节点
        """查询所有节点"""
        SQL = SQL_TEMPLATES["get_all_nodes"]     #从 SQL_TEMPLATES 中获取查询所有节点的 SQL 语句模板
        params = {"workspace": self.db.workspace, "limit": str(limit)}    #构建参数字典 params，包含工作空间和限制的节点数量
        res = await self.db.query(sql=SQL, params=params, multirows=True)     #异步执行 SQL 查询，获取所有节点，结果存储在 res 中
        if res:      #如果查询结果存在，返回所有节点的数据
            return res

    async def get_all_edges(self, limit: int):     #定义一个异步方法 get_all_edges，接收一个整数 limit，用于查询所有边
        """查询所有边"""
        SQL = SQL_TEMPLATES["get_all_edges"]      #从 SQL_TEMPLATES 中获取查询所有边的 SQL 语句模板
        params = {"workspace": self.db.workspace, "limit": str(limit)}     #构建参数字典 params，包含工作空间和限制的边数量
        res = await self.db.query(sql=SQL, params=params, multirows=True)     #异步执行 SQL 查询，获取所有边，结果存储在 res 中
        if res:     #如果查询结果存在，返回所有边的数据
            return res
    #这段代码实现了一个图数据库的操作接口，主要用于检查、查询节点和边的状态及其相关数据
    async def get_statistics(self):     #定义一个异步方法 get_statistics，用于获取图数据库的统计信息
        SQL = SQL_TEMPLATES["get_statistics"]       #从 SQL_TEMPLATES 中获取用于计算节点和边数量的 SQL 查询模板
        params = {"workspace": self.db.workspace}       #构建参数字典 params，包含当前工作空间
        res = await self.db.query(sql=SQL, params=params, multirows=True)      #异步执行 SQL 查询，获取结果，存储在 res 中
        if res:    #如果查询结果存在，则返回统计信息
            return res


N_T = {    #定义一个字典 N_T，将不同类型的名称映射到对应的数据库表名。这使得后续操作可以直接使用这些键来引用特定的表
    "full_docs": "LIGHTRAG_DOC_FULL",
    "text_chunks": "LIGHTRAG_DOC_CHUNKS",
    "chunks": "LIGHTRAG_DOC_CHUNKS",
    "entities": "LIGHTRAG_GRAPH_NODES",
    "relationships": "LIGHTRAG_GRAPH_EDGES",
}

TABLES = {    #定义一个字典 TABLES，其中包含多个数据库表的结构（DDL）。每个表都有一个对应的创建语句
    "LIGHTRAG_DOC_FULL": {     #LIGHTRAG_DOC_FULL 表用于存储完整文档的信息
        "ddl": """CREATE TABLE LIGHTRAG_DOC_FULL (
                    id varchar(256)PRIMARY KEY,
                    workspace varchar(1024),
                    doc_name varchar(1024),
                    content CLOB,
                    meta JSON,
                    createtime TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updatetime TIMESTAMP DEFAULT NULL
                    )"""
    },
    "LIGHTRAG_DOC_CHUNKS": {    #LIGHTRAG_DOC_CHUNKS 表用于存储文档的分块信息
        "ddl": """CREATE TABLE LIGHTRAG_DOC_CHUNKS (
                    id varchar(256) PRIMARY KEY,
                    workspace varchar(1024),
                    full_doc_id varchar(256),
                    chunk_order_index NUMBER,
                    tokens NUMBER,
                    content CLOB,
                    content_vector VECTOR,
                    createtime TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updatetime TIMESTAMP DEFAULT NULL
                    )"""
    },
    "LIGHTRAG_GRAPH_NODES": {     #LIGHTRAG_GRAPH_NODES 表用于存储图的节点信息
        "ddl": """CREATE TABLE LIGHTRAG_GRAPH_NODES (
                    id NUMBER GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
                    workspace varchar(1024),
                    name varchar(2048),
                    entity_type varchar(1024),
                    description CLOB,
                    source_chunk_id varchar(256),
                    content CLOB,
                    content_vector VECTOR,
                    createtime TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updatetime TIMESTAMP DEFAULT NULL
                    )"""
    },
    "LIGHTRAG_GRAPH_EDGES": {   #LIGHTRAG_GRAPH_EDGES 表用于存储图的边信息
        "ddl": """CREATE TABLE LIGHTRAG_GRAPH_EDGES (
                    id NUMBER GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
                    workspace varchar(1024),
                    source_name varchar(2048),
                    target_name varchar(2048),
                    weight NUMBER,
                    keywords CLOB,
                    description CLOB,
                    source_chunk_id varchar(256),
                    content CLOB,
                    content_vector VECTOR,
                    createtime TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updatetime TIMESTAMP DEFAULT NULL
                    )"""
    },
    "LIGHTRAG_LLM_CACHE": {   #LIGHTRAG_LLM_CACHE 表用于存储与大语言模型（LLM）相关的缓存数据
        "ddl": """CREATE TABLE LIGHTRAG_LLM_CACHE (
                    id varchar(256) PRIMARY KEY,
                    send clob,
                    return clob,
                    model varchar(1024),
                    createtime TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updatetime TIMESTAMP DEFAULT NULL
                    )"""
    },
    "LIGHTRAG_GRAPH": {    #LIGHTRAG_GRAPH 表定义图的属性结构，包括节点和边
        "ddl": """CREATE OR REPLACE PROPERTY GRAPH lightrag_graph
                VERTEX TABLES (
                    lightrag_graph_nodes KEY (id)
                        LABEL entity
                        PROPERTIES (id,workspace,name) -- ,entity_type,description,source_chunk_id)
                )
                EDGE TABLES (
                    lightrag_graph_edges KEY (id)
                        SOURCE KEY (source_name) REFERENCES lightrag_graph_nodes(name)
                        DESTINATION KEY (target_name) REFERENCES lightrag_graph_nodes(name)
                        LABEL  has_relation
                        PROPERTIES (id,workspace,source_name,target_name) -- ,weight, keywords,description,source_chunk_id)
                ) OPTIONS(ALLOW MIXED PROPERTY TYPES)"""
    },
}
#每个表的结构包括字段名称、类型、主键和默认值

SQL_TEMPLATES = {    #定义一个字典 SQL_TEMPLATES，包含了一系列 SQL 查询模板，用于各种操作
    # SQL for KVStorage    #get_by_id_full_docs 和 get_by_id_text_chunks：根据 ID 获取完整文档和文档分块的信息
    "get_by_id_full_docs": "select ID,NVL(content,'') as content from LIGHTRAG_DOC_FULL where workspace=:workspace and ID=:id",
    "get_by_id_text_chunks": "select ID,TOKENS,NVL(content,'') as content,CHUNK_ORDER_INDEX,FULL_DOC_ID from LIGHTRAG_DOC_CHUNKS where workspace=:workspace and ID=:id",
    "get_by_ids_full_docs": "select ID,NVL(content,'') as content from LIGHTRAG_DOC_FULL where workspace=:workspace and ID in ({ids})",
    "get_by_ids_text_chunks": "select ID,TOKENS,NVL(content,'') as content,CHUNK_ORDER_INDEX,FULL_DOC_ID  from LIGHTRAG_DOC_CHUNKS where workspace=:workspace and ID in ({ids})",
    "filter_keys": "select id from {table_name} where workspace=:workspace and id in ({ids})",
    #merge_doc_full 和 merge_chunk：用于插入或更新文档和分块信息
    "merge_doc_full": """ MERGE INTO LIGHTRAG_DOC_FULL a
                    USING DUAL
                    ON (a.id = :check_id)
                    WHEN NOT MATCHED THEN
                    INSERT(id,content,workspace) values(:id,:content,:workspace)
                    """,
    "merge_chunk": """MERGE INTO LIGHTRAG_DOC_CHUNKS a
                    USING DUAL
                    ON (a.id = :check_id)
                    WHEN NOT MATCHED THEN
                    INSERT(id,content,workspace,tokens,chunk_order_index,full_doc_id,content_vector)
                    values (:id,:content,:workspace,:tokens,:chunk_order_index,:full_doc_id,:content_vector) """,
    # SQL for VectorStorage
    #entities 和 relationships：根据嵌入向量查询相关实体和关系
    "entities": """SELECT name as entity_name FROM
        (SELECT id,name,VECTOR_DISTANCE(content_vector,vector(:embedding_string,{dimension},{dtype}),COSINE) as distance
        FROM LIGHTRAG_GRAPH_NODES WHERE workspace=:workspace)
        WHERE distance>:better_than_threshold ORDER BY distance ASC FETCH FIRST :top_k ROWS ONLY""",
    "relationships": """SELECT source_name as src_id, target_name as tgt_id FROM
        (SELECT id,source_name,target_name,VECTOR_DISTANCE(content_vector,vector(:embedding_string,{dimension},{dtype}),COSINE) as distance
        FROM LIGHTRAG_GRAPH_EDGES WHERE workspace=:workspace)
        WHERE distance>:better_than_threshold ORDER BY distance ASC FETCH FIRST :top_k ROWS ONLY""",
    "chunks": """SELECT id FROM
        (SELECT id,VECTOR_DISTANCE(content_vector,vector(:embedding_string,{dimension},{dtype}),COSINE) as distance
        FROM LIGHTRAG_DOC_CHUNKS WHERE workspace=:workspace)
        WHERE distance>:better_than_threshold ORDER BY distance ASC FETCH FIRST :top_k ROWS ONLY""",
    # SQL for GraphStorage
    #has_node 和 has_edge：检查节点和边是否存在
    "has_node": """SELECT * FROM GRAPH_TABLE (lightrag_graph
        MATCH (a)
        WHERE a.workspace=:workspace AND a.name=:node_id
        COLUMNS (a.name))""",
    "has_edge": """SELECT * FROM GRAPH_TABLE (lightrag_graph
        MATCH (a) -[e]-> (b)
        WHERE e.workspace=:workspace and a.workspace=:workspace and b.workspace=:workspace
        AND a.name=:source_node_id AND b.name=:target_node_id
        COLUMNS (e.source_name,e.target_name)  )""",
    "node_degree": """SELECT count(1) as degree FROM GRAPH_TABLE (lightrag_graph
        MATCH (a)-[e]->(b)
        WHERE a.workspace=:workspace and a.workspace=:workspace and b.workspace=:workspace
        AND a.name=:node_id or b.name = :node_id
        COLUMNS (a.name))""",
    #get_node 和 get_edge：获取节点和边的详细信息
    "get_node": """SELECT t1.name,t2.entity_type,t2.source_chunk_id as source_id,NVL(t2.description,'') AS description
        FROM GRAPH_TABLE (lightrag_graph
        MATCH (a)
        WHERE a.workspace=:workspace AND a.name=:node_id
        COLUMNS (a.name)
        ) t1 JOIN LIGHTRAG_GRAPH_NODES t2 on t1.name=t2.name
        WHERE t2.workspace=:workspace""",
    "get_edge": """SELECT t1.source_id,t2.weight,t2.source_chunk_id as source_id,t2.keywords,
        NVL(t2.description,'') AS description,NVL(t2.KEYWORDS,'') AS keywords
        FROM GRAPH_TABLE (lightrag_graph
        MATCH (a)-[e]->(b)
        WHERE e.workspace=:workspace and a.workspace=:workspace and b.workspace=:workspace
        AND a.name=:source_node_id and b.name = :target_node_id
        COLUMNS (e.id,a.name as source_id)
        ) t1 JOIN LIGHTRAG_GRAPH_EDGES t2 on t1.id=t2.id""",
    "get_node_edges": """SELECT source_name,target_name
            FROM GRAPH_TABLE (lightrag_graph
            MATCH (a)-[e]->(b)
            WHERE e.workspace=:workspace and a.workspace=:workspace and b.workspace=:workspace
            AND a.name=:source_node_id
            COLUMNS (a.name as source_name,b.name as target_name))""",
    "merge_node": """MERGE INTO LIGHTRAG_GRAPH_NODES a
                    USING DUAL
                    ON (a.workspace = :workspace and a.name=:name and a.source_chunk_id=:source_chunk_id)
                WHEN NOT MATCHED THEN
                    INSERT(workspace,name,entity_type,description,source_chunk_id,content,content_vector)
                    values (:workspace,:name,:entity_type,:description,:source_chunk_id,:content,:content_vector) """,
    "merge_edge": """MERGE INTO LIGHTRAG_GRAPH_EDGES a
                    USING DUAL
                    ON (a.workspace = :workspace and a.source_name=:source_name and a.target_name=:target_name and a.source_chunk_id=:source_chunk_id)
                WHEN NOT MATCHED THEN
                    INSERT(workspace,source_name,target_name,weight,keywords,description,source_chunk_id,content,content_vector)
                    values (:workspace,:source_name,:target_name,:weight,:keywords,:description,:source_chunk_id,:content,:content_vector) """,
    #get_all_nodes 和 get_all_edges：查询所有节点和边的详细信息
    "get_all_nodes": """WITH t0 AS (
                        SELECT name AS id, entity_type AS label, entity_type, description,
                            '["' || replace(source_chunk_id, '<SEP>', '","') || '"]'     source_chunk_ids
                        FROM lightrag_graph_nodes
                        WHERE workspace = :workspace
                        ORDER BY createtime DESC fetch first :limit rows only
                    ), t1 AS (
                        SELECT t0.id, source_chunk_id
                        FROM t0, JSON_TABLE ( source_chunk_ids, '$[*]' COLUMNS ( source_chunk_id PATH '$' ) )
                    ), t2 AS (
                        SELECT t1.id, LISTAGG(t2.content, '\n') content
                        FROM t1 LEFT JOIN lightrag_doc_chunks t2 ON t1.source_chunk_id = t2.id
                        GROUP BY t1.id
                    )
                    SELECT t0.id, label, entity_type, description, t2.content
                    FROM t0 LEFT JOIN t2 ON t0.id = t2.id""",
    "get_all_edges": """SELECT t1.id,t1.keywords as label,t1.keywords, t1.source_name as source, t1.target_name as target,
                t1.weight,t1.DESCRIPTION,t2.content
                FROM LIGHTRAG_GRAPH_EDGES t1
                LEFT JOIN LIGHTRAG_DOC_CHUNKS t2 on t1.source_chunk_id=t2.id
                WHERE t1.workspace=:workspace
                order by t1.CREATETIME DESC
                fetch first :limit rows only""",
    "get_statistics": """select  count(distinct CASE WHEN type='node' THEN id END) as nodes_count,
                count(distinct CASE WHEN type='edge' THEN id END) as edges_count
                FROM (
                select 'node' as type, id FROM GRAPH_TABLE (lightrag_graph
                    MATCH (a) WHERE a.workspace=:workspace columns(a.name as id))
                UNION
                select 'edge' as type, TO_CHAR(id) id FROM GRAPH_TABLE (lightrag_graph
                    MATCH (a)-[e]->(b) WHERE e.workspace=:workspace columns(e.id))
                )""",
}
#这段代码主要用于定义一个图数据库的接口，包括统计信息获取：get_statistics 方法用于获取当前工作空间中的节点和边的统计信息。
#表结构定义：通过 TABLES 字典定义了多个数据库表的结构，以便于后续的创建和管理。
#SQL 查询模板：通过 SQL_TEMPLATES 字典定义了多种 SQL 查询模板，方便进行数据库操作，如数据插入、查询和更新。