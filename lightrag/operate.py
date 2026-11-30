import asyncio
import json
import re
from tqdm.asyncio import tqdm as tqdm_async
from typing import Union
from collections import Counter, defaultdict
import warnings
from .utils import (
    logger,
    clean_str,
    compute_mdhash_id,
    decode_tokens_by_tiktoken,
    encode_string_by_tiktoken,
    is_float_regex,
    list_of_list_to_csv,
    pack_user_ass_to_openai_messages,
    split_string_by_multi_markers,
    truncate_list_by_token_size,
    process_combine_contexts,
)
from .base import (
    BaseGraphStorage,
    BaseKVStorage,
    BaseVectorStorage,
    SingleCommunitySchema,
    CommunitySchema,
    TextChunkSchema,
    QueryParam,
)
from .prompt import GRAPH_FIELD_SEP, PROMPTS
from .llm import EmptyLLMResponseError


def chunking_by_token_size(  #定义一个名为 chunking_by_token_size 的函数，用于将文本按照 token 的数量进行分块。
    content: str, overlap_token_size=128, max_token_size=1024, tiktoken_model="gpt-4o"   #content: str：输入文本内容，需要被分块的字符串.max_token_size=1024：表示每个分块的最大 token 数量，包括重叠部分。
):      #调用一个外部函数 encode_string_by_tiktoken，将输入的文本 content 转换为 token 列表。
    tokens = encode_string_by_tiktoken(content, model_name=tiktoken_model)  #model_name=tiktoken_model：指定用于编码的分词器模型
    results = []    #GPT 模型处理的是 token 而非直接处理文本，因此需要将文本转换为 token,该函数返回一个 token 列表，tokens 变量存储了该列表
    for index, start in enumerate(   #index：当前分块的序号  start：当前分块在 token 列表中的起始位置
        range(0, len(tokens), max_token_size - overlap_token_size)
    ):
        chunk_content = decode_tokens_by_tiktoken(    #调用外部函数 decode_tokens_by_tiktoken，将 token 列表解码回字符串文本：
            tokens[start : start + max_token_size], model_name=tiktoken_model     #当前分块的 token 列表  .model_name=tiktoken_model：指定用于解码的分词器模型
        )       #返回解码后的字符串文本 chunk_content
        results.append(    #将当前分块的结果（字典形式）添加到 results 列表中。
            {
                "tokens": min(max_token_size, len(tokens) - start),
                "content": chunk_content.strip(),
                "chunk_order_index": index,
            }
        )
    return results
    """
    输入：
    content = "This is a sample text containing many words and will be split into smaller chunks."
    overlap_token_size = 5
    max_token_size = 10
    tiktoken_model = "gpt-4o-mini"
    假设分词结果：
    tokens = ["This", "is", "a", "sample", "text", "containing", "many", "words", "and", "will", "be", "split", "into", "smaller", "chunks"]
    输出分块结果：
    [
    {
        "tokens": 10,
        "content": "This is a sample text containing many words",
        "chunk_order_index": 0
    },
    {
        "tokens": 10,
        "content": "words and will be split into smaller chunks",
        "chunk_order_index": 1
    }
]
    
    """

async def _handle_entity_relation_summary(   #async def定义一个异步函数 _handle_entity_relation_summary，可以使用 await 调用异步任务。异步函数通常用于处理耗时的操作（例如网络请求）。
    entity_or_relation_name: str,    #表示实体或关系的名称。是一个字符串类型参数，用于标识当前需要处理的实体或关系
    description: str,    #description: str：该实体或关系的描述信息（原始文本）
    global_config: dict,   #一个全局配置字典，包含与 LLM 模型、分词器以及摘要逻辑相关的参数。
) -> str:   #声明函数的返回值类型是字符串（str），即生成的摘要文本。
    use_llm_func: callable = global_config["llm_model_func"]    #从 global_config 中提取键 "llm_model_func" 的值，赋值给变量 use_llm_func。use_llm_func 是一个可调用对象（函数），用于与 LLM（大语言模型）交互，生成摘要文本。
    llm_max_tokens = global_config["llm_model_max_token_size"]    #LLM 模型每次生成的最大 token 数量限制
    tiktoken_model_name = global_config["tiktoken_model_name"]    #指定用于编码和解码 token 的分词器模型名称。
    summary_max_tokens = global_config["entity_summary_to_max_tokens"]      #生成的摘要文本的最大 token 数量限制
    language = global_config["addon_params"].get(     #从 global_config["addon_params"] 中获取键 "language" 的值。如果 "language" 不存在，则使用 PROMPTS["DEFAULT_LANGUAGE"] 作为默认值。
        "language", PROMPTS["DEFAULT_LANGUAGE"]    #含义：指定摘要生成的语言。
    )

    tokens = encode_string_by_tiktoken(description, model_name=tiktoken_model_name)    #使用分词器模型 tiktoken_model_name 对描述 description 进行编码，返回一个 token 列表。
    if len(tokens) < summary_max_tokens:  # No need for summary     #判断是否需要摘要，如果描述的 token 数量小于 summary_max_tokens，说明描述已经足够简短，无需进行摘要。
        return description
    prompt_template = PROMPTS["summarize_entity_descriptions"]    #准备生成摘要的 Prompt
    use_description = decode_tokens_by_tiktoken(    #调用 decode_tokens_by_tiktoken 将截取的 token 列表解码为字符串形式，得到部分描述文本。
        tokens[:llm_max_tokens], model_name=tiktoken_model_name           #tokens[:llm_max_tokens]截取描述的前 llm_max_tokens 个 token，确保传递给 LLM 的 token 数量不会超出模型限制。
    )
    context_base = dict(   #构建一个上下文字典 context_base，包含以下键值
        entity_name=entity_or_relation_name,    #实体或关系的名称
        description_list=use_description.split(GRAPH_FIELD_SEP),    #将描述拆分为多个部分，用于生成摘要时的上下文。  description_list：分割后的描述列表
        language=language,  #language：生成摘要的语言。
    )
    use_prompt = prompt_template.format(**context_base)    #使用 .format 方法，将 context_base 中的值填充到 Prompt 模板中，生成最终的摘要 Prompt use_prompt。
    logger.debug(f"Trigger summary: {entity_or_relation_name}")    #记录调试日志，说明当前正在为某个实体或关系 entity_or_relation_name 触发摘要生成。
    summary = await use_llm_func(use_prompt, max_tokens=summary_max_tokens)     #使用 await 调用异步函数 use_llm_func，向 LLM 发送生成摘要的请求。
    return summary     #返回 LLM 生成的摘要文本。


async def _handle_single_entity_extraction(
    record_attributes: list[str],
    chunk_key: str,
):
    if len(record_attributes) < 4 or record_attributes[0] != '"entity"':
        return None
    # add this record as a node in the G
    entity_name = clean_str(record_attributes[1].upper())
    if not entity_name.strip():
        return None
    entity_type = clean_str(record_attributes[2].upper())
    entity_description = clean_str(record_attributes[3])
    entity_source_id = chunk_key
    return dict(
        entity_name=entity_name,
        entity_type=entity_type,
        description=entity_description,
        source_id=entity_source_id,
    )

    '''
    输入：
    record_attributes = ['"entity"', "Einstein", "Scientist", "A theoretical physicist."]
    chunk_key = "source_file_chunk_1"
    输出：
    {
    "entity_name": "EINSTEIN",
    "entity_type": "SCIENTIST",
    "description": "A theoretical physicist.",
    "source_id": "source_file_chunk_1",
}

    '''
async def _handle_single_relationship_extraction(
    record_attributes: list[str],   #类型：list[str]（字符串列表）。表示单条记录的所有属性，通常是解析后的字符串列表，包含该记录中与关系提取有关的信息。
    chunk_key: str,  #类型：str。含义：表示该记录所属文本块的唯一标识符，用于标记来源。
):
    #判断是否是有效的关系记录
    if len(record_attributes) < 5 or record_attributes[0] != '"relationship"':  #检查 record_attributes 列表的长度。如果长度小于 5，说明记录缺少必要的属性，直接返回 None。
        return None  #检查记录的第一个元素是否为字符串 '"relationship"'如果不是，说明该记录不是关系记录，直接返回 None。
    # add this record as edge
    #提取关系的源节点和目标节点
    source = clean_str(record_attributes[1].upper())     #record_attributes[1] 和 record_attributes[2]：分别表示关系的源节点（source）和目标节点（target）。
    target = clean_str(record_attributes[2].upper())    #record_attributes[1].upper() 和 record_attributes[2].upper()：将源节点和目标节点的名称转换为大写，确保统一格式（避免大小写影响匹配或存储）。
    #提取关系的描述
    edge_description = clean_str(record_attributes[3])   #调用 clean_str 函数对节点名称进行清洗，通常用于去除多余的空格、标点符号或转义字符，统一格式。
    #提取关系的关键词
    edge_keywords = clean_str(record_attributes[4])
    edge_source_id = chunk_key    #记录关系的来源 。表示当前记录所属的文本块标识符（chunk_key）。
    weight = (      #使用正则表达式检查 record_attributes[-1] 是否是有效的浮点数。
        float(record_attributes[-1]) if is_float_regex(record_attributes[-1]) else 1.0     #record_attributes[-1]：表示记录的最后一个属性，通常是关系的权重。
    )     #float(record_attributes[-1])：如果 record_attributes[-1] 是浮点数，将其转换为 float 类型。  如果 record_attributes[-1] 不是浮点数，则使用默认值 1.0。
    return dict(
        src_id=source,
        tgt_id=target,
        weight=weight,
        description=edge_description,
        keywords=edge_keywords,    #记住在这里，将关系当中提取的关键词赋值给了keywords
        source_id=edge_source_id,
    )


async def _merge_nodes_then_upsert(
    entity_name: str,
    nodes_data: list[dict],
    knowledge_graph_inst: BaseGraphStorage,
    global_config: dict,
):
    already_entitiy_types = []
    already_source_ids = []
    already_description = []

    already_node = await knowledge_graph_inst.get_node(entity_name)
    if already_node is not None:     #如果存在，提取其实体类型、描述和来源 ID。
        already_entitiy_types.append(already_node["entity_type"])
        already_source_ids.extend(
            split_string_by_multi_markers(already_node["source_id"], [GRAPH_FIELD_SEP])
        )
        already_description.append(already_node["description"])

    entity_type = sorted(
        Counter(
            [dp["entity_type"] for dp in nodes_data] + already_entitiy_types
        ).items(),
        key=lambda x: x[1],
        reverse=True,
    )[0][0]
    description = GRAPH_FIELD_SEP.join(
        sorted(set([dp["description"] for dp in nodes_data] + already_description))
    )
    source_id = GRAPH_FIELD_SEP.join(
        set([dp["source_id"] for dp in nodes_data] + already_source_ids)
    )
    description = await _handle_entity_relation_summary(   #在已有实体描述的情况下，若合并之后的实体描述过长，则进行 _handle_entity_relation_summary函数操作生成简化描述。
        entity_name, description, global_config
    )
    node_data = dict(
        entity_type=entity_type,
        description=description,
        source_id=source_id,
    )
    await knowledge_graph_inst.upsert_node(    #插入或更新节点：异步调用 knowledge_graph_inst 的 upsert_node 方法，将合并后的节点数据插入或更新到知识图中。
        entity_name,
        node_data=node_data,
    )
    node_data["entity_name"] = entity_name
    return node_data
    '''
    函数整体逻辑总结
    查询节点：从知识图谱中查询是否已有对应节点。
    如果存在，提取其实体类型、描述和来源 ID。
    合并数据：将新的节点数据与已存在的数据进行合并：确定频率最高的实体类型。合并并去重描述信息。合并并去重来源 ID。
    生成摘要：如果合并后描述信息过长，使用摘要函数生成简化描述。
    插入或更新节点：将合并后的节点数据插入或更新到知识图谱中。
    返回结果：返回包含合并后数据的节点字典。
    输入：
    entity_name = "Einstein"
    nodes_data = [
    {"entity_type": "Scientist", "description": "A physicist.", "source_id": "source_1"},
    {"entity_type": "Scientist", "description": "Developed relativity.", "source_id": "source_2"},
]
    knowledge_graph_inst = some_graph_storage_instance
    global_config = {...}
    输出：
    {
    "entity_name": "Einstein",
    "entity_type": "Scientist",
    "description": "A physicist. | Developed relativity.",
    "source_id": "source_1 | source_2",
    }
    '''

async def _merge_edges_then_upsert(
    src_id: str,       #src_id：关系的源节点 ID（起点）
    tgt_id: str,     #tgt_id：关系的目标节点 ID（终点）
    edges_data: list[dict],   #edges_data：包含待合并的关系数据的列表，每个元素是一个字典，表示一个关系的属性信息
    knowledge_graph_inst: BaseGraphStorage,    #knowledge_graph_inst：知识图谱存储实例，用于查询和更新图中的节点和关系。
    global_config: dict,   #global_config：全局配置字典，包含与 LLM 调用、分词器等相关的配置信息。
):
    #初始化已存在的关系属性
    already_weights = []    #存储已存在关系的权重。
    already_source_ids = []     #存储已存在关系的来源标识符
    already_description = []    #存储已存在关系的描述
    already_keywords = []   #存储已存在关系的关键词 。 为合并新关系和已有关系的属性做准备
    #检查关系是否已存在
    if await knowledge_graph_inst.has_edge(src_id, tgt_id):   #knowledge_graph_inst.has_edge(src_id, tgt_id)：异步检查知识图谱中是否已经存在从 src_id 到 tgt_id 的关系。
        already_edge = await knowledge_graph_inst.get_edge(src_id, tgt_id)    #knowledge_graph_inst.get_edge(src_id, tgt_id)：如果关系已存在，获取该关系的详细信息，返回一个字典，包含关系的所有属性。
        already_weights.append(already_edge["weight"])    #从已有关系中提取权重，并添加到 already_weights 列表中。
        already_source_ids.extend(  #split_string_by_multi_markers：将已有关系的 source_id 和 keywords 按分隔符 GRAPH_FIELD_SEP 拆分为列表。并分别添加到 already_source_ids 和 already_keywords 中。
            split_string_by_multi_markers(already_edge["source_id"], [GRAPH_FIELD_SEP])
        )
        already_description.append(already_edge["description"])   #将已有关系的描述信息添加到 already_description 列表中。
        already_keywords.extend(
            split_string_by_multi_markers(already_edge["keywords"], [GRAPH_FIELD_SEP])  #如果当前关系已经存在于知识图谱中，其 keywords 会被提取并合并到 already_keywords 列表中。
        )   #新提取的 edge_keywords 会与 already_keywords 一起去重并合并：
    #合并关系属性
    weight = sum([dp["weight"] for dp in edges_data] + already_weights)   #将新关系（edges_data）和已有关系的权重相加，得到合并后的权重。
    description = GRAPH_FIELD_SEP.join(   #将新关系和已有关系的描述去重（使用 set），按字母顺序排序（sorted），并用分隔符 GRAPH_FIELD_SEP 连接。
        sorted(set([dp["description"] for dp in edges_data] + already_description))
    )
    keywords = GRAPH_FIELD_SEP.join(   #将新关系和已有关系的关键词去重、排序，并用分隔符 GRAPH_FIELD_SEP 连接。
        sorted(set([dp["keywords"] for dp in edges_data] + already_keywords))   #最终存储： 合并后的 keywords 会存储到知识图谱关系数据中：
    )
    source_id = GRAPH_FIELD_SEP.join(    #将新关系和已有关系的 source_id 去重，并用分隔符 GRAPH_FIELD_SEP 连接。
        set([dp["source_id"] for dp in edges_data] + already_source_ids)
    )
    #确保源节点和目标节点存在于知识图谱中
    for need_insert_id in [src_id, tgt_id]:   #遍历 src_id 和 tgt_id：检查源节点和目标节点是否存在于知识图谱中。
        if not (await knowledge_graph_inst.has_node(need_insert_id)):
            await knowledge_graph_inst.upsert_node(      #如果节点不存在：调用 upsert_node 插入或更新节点信息，默认使用 "UNKNOWN" 作为节点类型。
                need_insert_id,
                node_data={
                    "source_id": source_id,             #确保与关系关联的节点在知识图谱中存在。
                    "description": description,
                    "entity_type": '"UNKNOWN"',
                },
            )
    #生成关系描述的摘要
    description = await _handle_entity_relation_summary(         #调用 _handle_entity_relation_summary 生成关系描述的摘要。如果描述过长，该函数会对描述内容进行压缩和优化。
        (src_id, tgt_id), description, global_config
    )
    #插入或更新关系到知识图谱
    await knowledge_graph_inst.upsert_edge(    #调用 upsert_edge 插入或更新关系信息到知识图谱中。
        src_id,
        tgt_id,         #提交的数据包括：
        edge_data=dict(
            weight=weight,    #合并后的权重
            description=description,        #合并并压缩后的描述
            keywords=keywords,     #合并后的关键词  ，# 保存合并后的关键词
            source_id=source_id,         #合并后的来源标识符
        ),
    )
    #返回最终的关系数据
    edge_data = dict(     #构造最终的关系数据字典：包括 src_id、tgt_id、description 和 keywords。
        src_id=src_id,
        tgt_id=tgt_id,
        description=description,
        keywords=keywords,
    )

    return edge_data        #返回关系数据，供调用方使用


async def extract_entities(  #这段代码定义了一个异步函数 extract_entities，用于从文本块（chunks）中提取实体和关系，并将它们插入到知识图谱和向量存储中。它通过调用 LLM（大语言模型）来识别实体和关系，并进行处理与存储。
    chunks: dict[str, TextChunkSchema],   #一个字典，键是块的标识符（str），值是 TextChunkSchema（表示块的内容和元数据）
    knowledge_graph_inst: BaseGraphStorage,   #知识图谱存储实例，提供插入和查询节点、关系的操作。
    entity_vdb: BaseVectorStorage,   #实体向量存储实例，用于存储实体的向量化表示。
    relationships_vdb: BaseVectorStorage,   #关系向量存储实例，用于存储关系的向量化表示
    global_config: dict,    #全局配置字典，包含 LLM 的调用逻辑、提示模板等配置项。

) -> Union[BaseGraphStorage, None]:
    use_llm_func: callable = global_config["llm_model_func"]     #从 global_config 中提取 LLM 的调用函数，赋值给 use_llm_func，用于生成实体提取的结果
    entity_extract_max_gleaning = global_config["entity_extract_max_gleaning"]   #从 global_config 中提取实体提取的最大循环次数。（entity_extract_max_gleaning），表示从 LLM 提取结果时最多允许的迭代次数

    ordered_chunks = list(chunks.items())    #对文本块进行排序。将 chunks 字典的键值对转换为列表，以便后续按顺序处理每个文本块。
    # add language and example number params to prompt  设置语言和示例参数
    language = global_config["addon_params"].get(    #从 global_config["addon_params"] 中获取语言参数（language），如果未指定，则使用默认语言（PROMPTS["DEFAULT_LANGUAGE"]）。
        "language", PROMPTS["DEFAULT_LANGUAGE"]
    )
    example_number = global_config["addon_params"].get("example_number", None)    #获取用户指定的示例数量（example_number）。如果用户未指定，则为 None
    #构建实体提取的示例与提示模板
    if example_number and example_number < len(PROMPTS["entity_extraction_examples"]):  #如果指定了 example_number，且示例数量小于实体提取示例的总数，则取前 example_number 个示例。
        examples = "\n".join(
            PROMPTS["entity_extraction_examples"][: int(example_number)]
        )
    else:
        examples = "\n".join(PROMPTS["entity_extraction_examples"])    #否则，使用所有示例。

    entity_extract_prompt = PROMPTS["entity_extraction"]   #加载实体提取的提示模板，用于生成 LLM 调用的初始提示。
    #构建提示上下文
    context_base = dict(
        tuple_delimiter=PROMPTS["DEFAULT_TUPLE_DELIMITER"],   #tuple_delimiter：元组分隔符。
        record_delimiter=PROMPTS["DEFAULT_RECORD_DELIMITER"],   #记录分隔符。
        completion_delimiter=PROMPTS["DEFAULT_COMPLETION_DELIMITER"],    #完成分隔符。
        entity_types=",".join(PROMPTS["DEFAULT_ENTITY_TYPES"]),    #支持的实体类型。
        examples=examples,   #实体提取的示例。
        language=language,   #提取时使用的语言。
    )
    #设置循环提取的提示
    continue_prompt = PROMPTS["entiti_continue_extraction"]   #设置循环提取的提示
    if_loop_prompt = PROMPTS["entiti_if_loop_extraction"]    #加载用于判断是否需要继续提取的提示模板。

    already_processed = 0   #记录已处理的文本块数量。
    already_entities = 0    #记录已提取的实体数量（包括重复）
    already_relations = 0   #记录已提取的关系数量（包括重复）
    #定义单个文本块的处理函数
    async def _process_single_content(chunk_key_dp: tuple[str, TextChunkSchema]):    #定义一个嵌套的异步函数，用于处理单个文本块，提取实体和关系
        nonlocal already_processed, already_entities, already_relations    #nonlocal：声明变量为外层函数中的非局部变量，以便在当前函数中修改这些变量。
        #提取文本块内容并生成初始提示
        chunk_key = chunk_key_dp[0]      #chunk_key 和 chunk_dp解包文本块的键值对，分别获取块的标识符和文本内容
        chunk_dp = chunk_key_dp[1]
        content = chunk_dp["content"]
        hint_prompt = entity_extract_prompt.format(**context_base, input_text=content)     #hint_prompt使用初始提示模板 entity_extract_prompt，将上下文和文本内容填充到提示中。
        try:
            final_result = await use_llm_func(hint_prompt)
        except Exception as error:
            raise RuntimeError(
                f"Initial entity extraction failed for chunk {chunk_key}: {error}"
            ) from error
        #迭代补充提取结果
        history = pack_user_ass_to_openai_messages(hint_prompt, final_result)   #将初始提示和结果打包为对话历史
        for now_glean_index in range(entity_extract_max_gleaning):   #循环提取补充结果，最多执行 entity_extract_max_gleaning 次。
            try:
                glean_result = await use_llm_func(
                    continue_prompt, history_messages=history
                )
            except EmptyLLMResponseError as error:
                if error.finish_reason == "content_filter":
                    logger.warning(
                        "Skipping optional entity gleaning for chunk %s because "
                        "the provider content filter rejected the continuation",
                        chunk_key,
                    )
                    break
                raise RuntimeError(
                    f"Entity gleaning failed for chunk {chunk_key}: {error}"
                ) from error
            except Exception as error:
                raise RuntimeError(
                    f"Entity gleaning failed for chunk {chunk_key}: {error}"
                ) from error

            history += pack_user_ass_to_openai_messages(continue_prompt, glean_result)
            final_result += glean_result
            if now_glean_index == entity_extract_max_gleaning - 1:
                break

            if_loop_result: str = await use_llm_func(
                if_loop_prompt, history_messages=history
            )
            if_loop_result = if_loop_result.strip().strip('"').strip("'").lower()
            if if_loop_result != "yes":   #如果判断无需继续提取，提前退出循环
                break
        #解析提取的记录
        records = split_string_by_multi_markers(   #split_string_by_multi_markers，使用记录分隔符和完成分隔符，将提取结果拆分为独立的记录。
            final_result,   #使用指定的分隔符（record_delimiter 和 completion_delimiter）将 final_result 分割为独立的记录。
            [context_base["record_delimiter"], context_base["completion_delimiter"]],
        )   #records 是一个列表，每个元素表示一条提取的记录
        #使用 defaultdict(list) 初始化两个容器：
        maybe_nodes = defaultdict(list)   #maybe_nodes：存储提取的实体信息。
        maybe_edges = defaultdict(list)      #maybe_edges：存储提取的关系信息。
        #遍历记录并分类提取
        for record in records:
            record = re.search(r"\((.*)\)", record)   #使用正则表达式 r"\((.*)\)" 提取记录中括号内的内容。
            if record is None:    #如果未匹配到括号内容，跳过该记录。
                continue
            record = record.group(1)
            record_attributes = split_string_by_multi_markers(    #record_attributes：使用元组分隔符（tuple_delimiter）将记录内容分割为属性列表。
                record, [context_base["tuple_delimiter"]]
            )
            #分类提取实体和关系   ，调用 _handle_single_entity_extraction：异步处理记录属性，提取实体信息。如果提取到实体，将其添加到 maybe_nodes 中。
            if_entities = await _handle_single_entity_extraction(  #_handle_single_entity_extraction解析记录中的实体部分。
                record_attributes, chunk_key
            )
            if if_entities is not None:
                maybe_nodes[if_entities["entity_name"]].append(if_entities)
                continue
            #提取关系信息
            if_relation = await _handle_single_relationship_extraction(   #_handle_single_relationship_extraction解析记录中的关系部分。异步处理记录属性，提取关系信息。
                record_attributes, chunk_key
            )
            if if_relation is not None:
                maybe_edges[(if_relation["src_id"], if_relation["tgt_id"])].append(
                    if_relation     #如果提取到关系，将其添加到 maybe_edges 中。
                )
        already_processed += 1    #增加已处理文本块的数量
        already_entities += len(maybe_nodes)     #增加提取的实体和关系数量（包括重复的）。
        already_relations += len(maybe_edges)
        #打印处理进度
        now_ticks = PROMPTS["process_tickers"][   #now_ticks：根据已处理块的数量，循环选择一个进度标记符（process_tickers）
            already_processed % len(PROMPTS["process_tickers"])
        ]
        print(     #印当前处理的进度，包括已处理的块数、提取的实体数量和关系数量。
            f"{now_ticks} Processed {already_processed} chunks, {already_entities} entities(duplicated), {already_relations} relations(duplicated)\r",
            end="",
            flush=True,
        )
        return dict(maybe_nodes), dict(maybe_edges)    #将 maybe_nodes 和 maybe_edges 转换为普通字典，并返回：maybe_nodes：提取的实体信息。maybe_edges：提取的关系信息。
        #上面返回的就是单个文档处理的结果，很重要，下面处理的就是将重复的实体和关系进行合并
        """
        输入示例：
        records = [
("entity"{tuple_delimiter}"Alex"{tuple_delimiter}"person"{tuple_delimiter}"Alex is a character who experiences frustration and is observant of the dynamics among other characters."){record_delimiter}
("entity"{tuple_delimiter}"Taylor"{tuple_delimiter}"person"{tuple_delimiter}"Taylor is portrayed with authoritarian certainty and shows a moment of reverence towards a device, indicating a change in perspective."){record_delimiter}
("entity"{tuple_delimiter}"Jordan"{tuple_delimiter}"person"{tuple_delimiter}"Jordan shares a commitment to discovery and has a significant interaction with Taylor regarding a device."){record_delimiter}
("entity"{tuple_delimiter}"Cruz"{tuple_delimiter}"person"{tuple_delimiter}"Cruz is associated with a vision of control and order, influencing the dynamics among other characters."){record_delimiter}
("entity"{tuple_delimiter}"The Device"{tuple_delimiter}"technology"{tuple_delimiter}"The Device is central to the story, with potential game-changing implications, and is revered by Taylor."){record_delimiter}
("relationship"{tuple_delimiter}"Alex"{tuple_delimiter}"Taylor"{tuple_delimiter}"Alex is affected by Taylor's authoritarian certainty and observes changes in Taylor's attitude towards the device."{tuple_delimiter}"power dynamics, perspective shift"{tuple_delimiter}7){record_delimiter}
("relationship"{tuple_delimiter}"Alex"{tuple_delimiter}"Jordan"{tuple_delimiter}"Alex and Jordan share a commitment to discovery, which contrasts with Cruz's vision."{tuple_delimiter}"shared goals, rebellion"{tuple_delimiter}6){record_delimiter}
("relationship"{tuple_delimiter}"Taylor"{tuple_delimiter}"Jordan"{tuple_delimiter}"Taylor and Jordan interact directly regarding the device, leading to a moment of mutual respect and an uneasy truce."{tuple_delimiter}"conflict resolution, mutual respect"{tuple_delimiter}8){record_delimiter}
("relationship"{tuple_delimiter}"Jordan"{tuple_delimiter}"Cruz"{tuple_delimiter}"Jordan's commitment to discovery is in rebellion against Cruz's vision of control and order."{tuple_delimiter}"ideological conflict, rebellion"{tuple_delimiter}5){record_delimiter}
("relationship"{tuple_delimiter}"Taylor"{tuple_delimiter}"The Device"{tuple_delimiter}"Taylor shows reverence towards the device, indicating its importance and potential impact."{tuple_delimiter}"reverence, technological significance"{tuple_delimiter}9){record_delimiter}
("content_keywords"{tuple_delimiter}"power dynamics, ideological conflict, discovery, rebellion"){completion_delimiter}
,
]
    最终结果
    maybe_nodes：
    {
"Alex": [
    {
        "entity_name": "Alex",
        "entity_type": "person",
        "description": "Alex is a character who experiences frustration and is observant of the dynamics among other characters.",
        "source_id": chunk_key
        
    }
],
"Taylor": [
    {
        "entity_name": "Taylor",
        "entity_type": "person",
        "description": "Taylor is portrayed with authoritarian certainty and shows a moment of reverence towards a device, indicating a change in perspective.",
        "source_id": chunk_key
    }
],
}
maybe_edges：
{("Alex", "Taylor"): [
        {
            "src_id": "Alex",
            "tgt_id": "Taylor",
            "relationship": "Alex is affected by Taylor's authoritarian certainty and observes changes in Taylor's attitude towards the device.",
            "keywords": "power dynamics, perspective shift",
            "weight": 7,
            "source_id": chunk_key
            
        }
    ],
    ("Alex", "Jordan"): [
        {
            "src_id": "Alex",
            "tgt_id": "Jordan",
            "relationship": "Alex and Jordan share a commitment to discovery, which contrasts with Cruz's vision.",
            "keywords": "shared goals, rebellion",
            "weight": 6,
            "source_id": chunk_key
            
        }
    ],
}

这一步就是构建键值对
        
    """
    #并发处理文本块
    results = []  #find_most_related_entities_from_relationships
    for result in tqdm_async(     #调用 _process_single_content 函数并发处理 ordered_chunks 中的每个文本块，提取实体和关系。
        asyncio.as_completed([_process_single_content(c) for c in ordered_chunks]),
        total=len(ordered_chunks),   #ordered_chunks 是一个文本块的有序列表，每个元素是键值对 (chunk_key, TextChunkSchema)。
        desc="Extracting entities from chunks",   #asyncio.as_completed 按任务完成的顺序返回结果，而不是按任务启动的顺序。
        unit="chunk",
    ):
        results.append(await result)  #result 的内容：每个文本块处理的返回值为一个元组 (maybe_nodes, maybe_edges)，分别存储提取的实体和关系。

    maybe_nodes = defaultdict(list)  #初始化一个字典，用于存储所有文本块中提取的实体信息：键：实体名称。值：包含该实体的属性信息的列表。
    maybe_edges = defaultdict(list)  #初始化一个字典，用于存储所有文本块中提取的关系信息：键：关系的 (src_id, tgt_id) 元组。值：包含该关系的属性信息的列表。
    for m_nodes, m_edges in results:  #results 中的每个元素是一个元组 (m_nodes, m_edges)：m_nodes：当前文本块中提取的实体字典。m_edges：当前文本块中提取的关系字典。
        for k, v in m_nodes.items():  #合并实体信息：遍历 m_nodes 中的所有键值对：
            maybe_nodes[k].extend(v)  #maybe_nodes[k].extend(v)：将 v 中的属性列表追加到 maybe_nodes[k]。
        for k, v in m_edges.items():  #合并关系信息：遍历 m_edges 中的所有键值对：tuple(sorted(k))：对关系的键进行排序，确保一致性（即 (src_id, tgt_id) 和 (tgt_id, src_id) 被视为同一个关系）。
            maybe_edges[tuple(sorted(k))].extend(v)   #maybe_edges[tuple(sorted(k))].extend(v)：将 v 中的属性列表追加到 maybe_edges[k]。
    #插入实体到知识图谱
    logger.info("Inserting entities into storage...")   #记录日志，表明开始将提取的实体插入到知识图谱中
    all_entities_data = []  #初始化一个列表，用于存储所有插入或更新的实体数据。
    for result in tqdm_async(  #tqdm_async显示插入实体的进度条：
        asyncio.as_completed(
            [
                _merge_nodes_then_upsert(k, v, knowledge_graph_inst, global_config)   #对 maybe_nodes 中的每个实体调用 _merge_nodes_then_upsert 函数：
                for k, v in maybe_nodes.items()  #k：实体名称。v：该实体的所有属性列表。knowledge_graph_inst：知识图谱存储实例。global_config：全局配置，用于控制插入逻辑。
            ]
        ),
        total=len(maybe_nodes),  #总任务数为实体的数量。
        desc="Inserting entities",  #进度条的描述信息。
        unit="entity",  #单位为 "entity"。
    ):
        all_entities_data.append(await result)  #将每个插入或更新实体的返回结果追加到 all_entities_data 列表中。
    #插入关系到知识图谱
    logger.info("Inserting relationships into storage...")  #记录日志，表明开始将提取的关系插入到知识图谱中
    all_relationships_data = []  #初始化一个列表，用于存储所有插入或更新的关系数据。
    for result in tqdm_async(  #tqdm_async，显示插入关系的进度条
        asyncio.as_completed(
            [
                _merge_edges_then_upsert(  #对 maybe_edges 中的每个关系调用
                    k[0], k[1], v, knowledge_graph_inst, global_config  #k[0] 和 k[1]：关系的源实体和目标实体。v：该关系的所有属性列表
                )#knowledge_graph_inst 和 global_config：知识图谱存储实例和全局配置。
                for k, v in maybe_edges.items()
            ]
        ),
        total=len(maybe_edges),  #total=len(maybe_edges)：总任务数为关系的数量。
        desc="Inserting relationships", #进度条的描述信息。
        unit="relationship",  #单位为 "relationship"。
    ):
        all_relationships_data.append(await result) #将每个插入或更新关系的返回结果追加到 all_relationships_data 列表中。
    #检查提取结果
    if not len(all_entities_data): #检查 all_entities_data：如果没有提取到任何实体，记录警告日志并返回 None。
        logger.warning("Didn't extract any entities, maybe your LLM is not working")
        return None
    if not len(all_relationships_data): #检查 all_relationships_data：如果没有提取到任何关系，记录警告日志并返回 None。
        logger.warning(
            "Didn't extract any relationships, maybe your LLM is not working"
        )
        return None
#上面这一步就是构建知识图谱

    #插入向量存储
    #实体向量存储
    if entity_vdb is not None:#如果实体向量存储 entity_vdb 不为空，开始插入实体的向量化数据。
        data_for_vdb = {
            compute_mdhash_id(dp["entity_name"], prefix="ent-"): {#遍历 all_entities_data，为每个实体生成向量存储的数据格式：
                "content": dp["entity_name"] + dp["description"],#键：由 compute_mdhash_id 生成的唯一 ID。
                "entity_name": dp["entity_name"], #值：包含 content 和 entity_name。
            }#这里的转向量是将"content"里面的内容进行转为向量，再将keywords与"content"里面的向量做相似性对比，
            for dp in all_entities_data
        }
        await entity_vdb.upsert(data_for_vdb)  #异步调用 entity_vdb.upsert 插入或更新数据
    #关系向量存储
    if relationships_vdb is not None: #如果关系向量存储 relationships_vdb 不为空，开始插入关系的向量化数据。
        data_for_vdb = {  #遍历 all_relationships_data，为每个关系生成向量存储的数据格式：
            compute_mdhash_id(dp["src_id"] + dp["tgt_id"], prefix="rel-"): {
                "src_id": dp["src_id"], #键：由 compute_mdhash_id 生成的唯一 ID。值：包含 src_id、tgt_id 和 content。
                "tgt_id": dp["tgt_id"],
                "content": dp["keywords"]
                + dp["src_id"]
                + dp["tgt_id"]
                + dp["description"],
            } #这里的转向量是将"content"里面的内容进行转为向量，再将keywords与"content"里面的向量做相似性对比，
            for dp in all_relationships_data
        }
        await relationships_vdb.upsert(data_for_vdb)  #异步调用 relationships_vdb.upsert 插入或更新数据

    return knowledge_graph_inst  #返回更新后的知识图谱实例 knowledge_graph_inst
    """
    提取到的实体数据 (all_entities_data):
    all_entities_data = [
    {
        "entity_name": "Alex",
        "entity_type": "person",
        "description": "Alex is a character who experiences frustration and is observant of the dynamics among other characters.",
        "source_id": "chunk_1"
    },
    {
        "entity_name": "Taylor",
        "entity_type": "person",
        "description": "Taylor is portrayed with authoritarian certainty and shows a moment of reverence towards a device, indicating a change in perspective.",
        "source_id": "chunk_2"
    },
    {
        "entity_name": "The Device",
        "entity_type": "technology",
        "description": "The Device is central to the story, with potential game-changing implications, and is revered by Taylor.",
        "source_id": "chunk_3"
    }
]
提取到的关系数据 (all_relationships_data):
all_relationships_data = [
    {
        "src_id": "Alex",
        "tgt_id": "Taylor",
        "relationship": "Alex is affected by Taylor's authoritarian certainty and observes changes in Taylor's attitude towards the device.",
        "keywords": "power dynamics, perspective shift",
        "description": "Alex is affected by Taylor's authoritarian certainty and observes changes in Taylor's attitude towards the device.",
        "source_id": "chunk_1"
    },
    {
        "src_id": "Taylor",
        "tgt_id": "The Device",
        "relationship": "Taylor shows reverence towards the device, indicating its importance and potential impact.",
        "keywords": "reverence, technological significance",
        "description": "Taylor shows reverence towards the device, indicating its importance and potential impact.",
        "source_id": "chunk_2"
    }
]
结果：
data_for_vdb = {
    "ent-1a2b3c4d": {
        "content": "AlexAlex is a character who experiences frustration and is observant of the dynamics among other characters.",
        "entity_name": "Alex"
    },
    "ent-5e6f7g8h": {
        "content": "TaylorTaylor is portrayed with authoritarian certainty and shows a moment of reverence towards a device, indicating a change in perspective.",
        "entity_name": "Taylor"
    },
    "ent-9i0j1k2l": {
        "content": "The DeviceThe Device is central to the story, with potential game-changing implications, and is revered by Taylor.",
        "entity_name": "The Device"
    }
}
data_for_vdb = {
    "rel-3x4y5z6w": {
        "src_id": "Alex",
        "tgt_id": "Taylor",
        "content": "power dynamics, perspective shiftAlexTaylorAlex is affected by Taylor's authoritarian certainty and observes changes in Taylor's attitude towards the device."
    },
    "rel-7u8v9w0x": {
        "src_id": "Taylor",
        "tgt_id": "The Device",
        "content": "reverence, technological significanceTaylorThe DeviceTaylor shows reverence towards the device, indicating its importance and potential impact."
    }
}
    
    """




async def _pack_single_community_describe(  #它接收一个社区 community 的信息，通过节点和边的详细数据生成该社区的描述，最终将其格式化为一个多段 CSV 输出（包含报告、实体和关系信息）
    knowledge_graph_inst: BaseGraphStorage, #知识图谱存储实例，用于获取社区中节点和边的详细信息，提供节点和边的度数等功能。
    community: SingleCommunitySchema, #类型为 SingleCommunitySchema。单个社区对象，包含以下重要信息：nodes: 社区中的节点列表。edges: 社区中的边列表（存储为 (source, target)）.sub_communities: 子社区的 ID 列表。title: 社区的标题等。
    max_token_size: int = 12000, #最大 token 限制，用于控制生成的描述内容的大小。
    global_config: dict = {}, #全局配置字
) -> str:
    """
    返回一个格式化描述字符串。根据 community_report_content，包含实体、关系或两者。
    """
    report_content = global_config.get(
        "community_report_content", "entity-relationship"
    ).strip().lower()
    valid_report_contents = {
        "entity-relationship",
        "entity-only",
        "relationship-only",
    }
    if report_content not in valid_report_contents:
        raise ValueError(
            "community_report_content must be one of: "
            "entity-relationship, entity-only, relationship-only"
        )

    include_entities = report_content in {"entity-relationship", "entity-only"}
    include_relationships = report_content in {
        "entity-relationship",
        "relationship-only",
    }

    #对社区的节点和边进行排序：
    nodes_in_order = sorted(community["nodes"])  #按节点 ID 的字典序排序。
    edges_in_order = sorted(community["edges"], key=lambda x: x[0] + x[1])  #按边的 (source + target) 的值排序，以确保输出的顺序是固定的。
    # 获取节点和边的信息
    nodes_data = (
        await asyncio.gather(
            *[knowledge_graph_inst.get_node(n) for n in nodes_in_order]
        )
        if include_entities
        else []
    )
    edges_data = (
        await asyncio.gather(
            *[
                knowledge_graph_inst.get_edge(src, tgt)
                for src, tgt in edges_in_order
            ]
        )
        if include_relationships
        else []
    )

    # 完整报告平分 token 预算；单一信息源使用全部预算，避免额外截断造成混杂变量。
    entity_token_budget = (
        max_token_size // 2 if include_relationships else max_token_size
    )
    relationship_token_budget = (
        max_token_size // 2 if include_entities else max_token_size
    )
    # 构造节点的描述
    node_fields = ["id", "entity", "type", "description", "degree"] #node_fields: 定义节点 CSV 的列名。#id: 节点的索引。entity: 节点名称。type: 节点类型。description: 节点描述。degree: 节点的度数。
    nodes_list_data = [ #构造每个节点的数据，包含上述字段的信息。使用 node_degree 方法获取每个节点的度数。
        [
            i,
            node_name,
            node_data.get("entity_type", "UNKNOWN"),
            node_data.get("description", "UNKNOWN"),
            await knowledge_graph_inst.node_degree(node_name),
        ]
        for i, (node_name, node_data) in enumerate(zip(nodes_in_order, nodes_data))
    ]
    nodes_list_data = sorted(nodes_list_data, key=lambda x: x[-1], reverse=True)  #按节点的度数降序排序，优先保留高连接的节点。
    nodes_may_truncate_list_data = truncate_list_by_token_size(  #使用 truncate_list_by_token_size 函数，根据节点描述字段（x[3]）的 token 数量截断列表。
        nodes_list_data, key=lambda x: x[3], max_token_size=entity_token_budget
    )

    # 构造边的描述
    edge_fields = ["id", "source", "target", "description", "rank"]  # edge_fields: 定义边 CSV 的列名。id: 边的索引。source: 边的起点。target: 边的终点。description: 边的描述。rank: 边的度数。
    edges_list_data = [  #构造每条边的数据，包含上述字段的信息。使用 edge_degree 方法获取每条边的度数。
        [
            i,
            edge_name[0],
            edge_name[1],
            edge_data.get("description", "UNKNOWN"),
            await knowledge_graph_inst.edge_degree(*edge_name),
        ]
        for i, (edge_name, edge_data) in enumerate(zip(edges_in_order, edges_data))
    ]
    edges_list_data = sorted(edges_list_data, key=lambda x: x[-1], reverse=True) #按边的度数降序排序，优先保留高重要性的边。
    edges_may_truncate_list_data = truncate_list_by_token_size(
        edges_list_data, key=lambda x: x[3], max_token_size=relationship_token_budget
    )



    sections = []
    if include_entities:
        nodes_describe = list_of_list_to_csv(
            [node_fields] + nodes_may_truncate_list_data
        )
        sections.append(f"-----Entities-----\n```csv\n{nodes_describe}\n```")
    if include_relationships:
        edges_describe = list_of_list_to_csv(
            [edge_fields] + edges_may_truncate_list_data
        )
        sections.append(
            f"-----Relationships-----\n```csv\n{edges_describe}\n```"
        )
    return "\n".join(sections)


def _community_report_json_to_str(parsed_output: dict) -> str:  #返回一个 str 类型的字符串，包含报告的标题、摘要和发现部分，格式化为 Markdown 格式
    """refer official graphrag: index/graph/extractors/community_reports"""
    title = parsed_output.get("title", "Report")  #报告的标题（字符串）。从 parsed_output 中提取报告的标题。如果 parsed_output 中没有 title 字段，则默认使用 "Report" 作为标题。
    summary = parsed_output.get("summary", "")  #报告的摘要（字符串）。从 parsed_output 中提取报告的摘要。如果 parsed_output 中没有 summary 字段，则默认为空字符串。
    findings = parsed_output.get("findings", [])  #报告的发现列表（列表，每个元素是一个字典或字符串，表示具体的发现内容）。从 parsed_output 中提取所有发现的列表。默认为空列表。

    def finding_summary(finding: dict): #提取单个发现的摘要信息。
        if isinstance(finding, str):  #如果发现是一个字符串，直接返回该字符串。
            return finding
        return finding.get("summary")  #如果发现是一个字典，则尝试获取其 summary 字段。

    def finding_explanation(finding: dict):  #提取单个发现的详细解释。
        if isinstance(finding, str):  #如果发现是一个字符串，返回空字符串（因为字符串类型的发现不包含解释部分）。
            return ""
        return finding.get("explanation")  #如果发现是一个字典，则尝试获取其 explanation 字段。

    report_sections = "\n\n".join(
        f"## {finding_summary(f)}\n\n{finding_explanation(f)}" for f in findings  #遍历所有的发现（findings 列表），对每个发现 f：
    ) #使用 finding_summary(f) 提取其摘要信息。 使用 finding_explanation(f) 提取其详细解释。生成一个 Markdown 格式的字符串：每个发现的摘要作为二级标题（##）。每个发现的解释作为正文内容。多个发现之间用两个换行符（\n\n）分隔。
    #report_sections:包含所有发现的 Markdown 格式化内容。
    return f"# {title}\n\n{summary}\n\n{report_sections}"  #构造最终的报告字符串
"""
流程总结
提取报告的标题（title）、摘要（summary）和发现列表（findings）。
遍历发现列表，为每个发现生成 Markdown 格式的内容：
使用二级标题（##）显示发现的摘要。
在二级标题下显示发现的解释。
将标题、摘要和发现部分组合为一个 Markdown 格式的字符串并返回。
"""


def _is_valid_community_report(data) -> bool:
    if not isinstance(data, dict):
        return False
    findings = data.get("findings", [])
    return isinstance(findings, list) and all(
        isinstance(finding, (dict, str)) for finding in findings
    )

async def generate_community_report(   #生成社区报告，同样调用了很多其他函数。
    community_report_kv: BaseKVStorage[CommunitySchema],  #是一个支持键值存储的类实例。用于存储生成的社区报告，支持异步的存储和更新操作。
    knowledge_graph_inst: BaseGraphStorage,  #是一个知识图谱存储的类实例。提供社区模式（community schema）以及节点和边的相关信息。
    global_config: dict,  #一个字典，包含生成社区报告所需的各种全局配置项，例如语言模型配置、最大 token 限制等。
):
    """
        异步生成社区报告函数
        该函数用于异步生成社区报告，根据提供的知识图谱实例和全局配置，
        从社区模式中提取数据，并利用语言模型生成社区报告。
        参数:
        - community_report_kv: 实现了社区模式存储的BaseKVStorage实例。
        - knwoledge_graph_inst: 实现了知识图谱存储的BaseGraphStorage实例。
        - global_config: 包含生成社区报告所需的各种配置项的字典。
        返回值:
        无返回值，但会打印处理进度，并将生成的社区报告存储在community_report_kv中。
    """

    # 从全局配置中提取语言模型的额外参数、使用的模型函数和字符串到JSON的转换函数
    llm_extra_kwargs = global_config["special_community_report_llm_kwargs"]  #提取语言模型的额外参数（如温度、最大生成长度等），用于控制语言模型的行为。
    use_llm_func: callable = global_config["llm_model_func"]   #提取生成报告过程中使用的语言模型函数，通常是一个异步函数（如 GPT 的调用接口）。
    use_string_json_convert_func: callable = global_config[   #use_string_json_convert_func:提取用于将语言模型生成的字符串结果转换为 JSON 格式的函数。
        "convert_response_to_json_func"
    ]

    # 加载社区报告的提示模板
    community_report_prompt = PROMPTS["community_report"]   #从全局 PROMPTS 配置中加载社区报告的提示模板（prompt）。
    # 从知识图谱实例中获取所有社区模式，并初始化已处理社区计数器
    communities_schema = await knowledge_graph_inst.community_schema()  #异步获取社区模式（community schema），返回一个字典，键为社区 ID，值为社区的详细模式信息。
    community_keys, community_values = list(communities_schema.keys()), list(
        communities_schema.values()
    )    #分别存储社区模式的键（社区 ID 列表）和值（社区详细信息列表）。
    already_processed = 0
    # 定义异步函数_form_single_community_report，用于生成单个社区的报告
    async def _form_single_community_report(
        community: SingleCommunitySchema
    ):  #初始化已处理社区的计数器，用于跟踪生成报告的进度。
        nonlocal already_processed
        # 为当前社区生成描述文本
        describe = await _pack_single_community_describe( #调用 _pack_single_community_describe 函数：该函数会根据社区的节点、边以及子社区信息生成描述文本（详见之前的代码解析）。
            knowledge_graph_inst,
            community,
            max_token_size=global_config["llm_model_max_token_size"],  #限制生成的描述文本的最大 token 数量。
            global_config=global_config,
        )
        # 构建完整的prompt并使用语言模型生成响应
        prompt = community_report_prompt.format(input_text=describe)  #使用社区报告模板，将生成的描述文本（describe）填入模板中，构造用于发送给语言模型的输入。
        data = None
        last_report_error = None
        max_report_attempts = 3
        for report_attempt in range(1, max_report_attempts + 1):
            call_kwargs = dict(llm_extra_kwargs)
            if report_attempt > 1:
                # A malformed first response may already be in the LLM cache.
                # Bypass only that cached response when retrying this community.
                call_kwargs["hashing_kv"] = None
            response = await use_llm_func(prompt, **call_kwargs)
            try:
                parsed_data = use_string_json_convert_func(response)
                if not _is_valid_community_report(parsed_data):
                    findings_type = type(
                        parsed_data.get("findings")
                        if isinstance(parsed_data, dict)
                        else parsed_data
                    ).__name__
                    raise ValueError(
                        "community report has an invalid findings structure "
                        f"({findings_type})"
                    )
                data = parsed_data
                break
            except (AssertionError, json.JSONDecodeError, TypeError, ValueError) as error:
                last_report_error = error
                if report_attempt < max_report_attempts:
                    logger.warning(
                        "Invalid community report; retrying this community "
                        f"({report_attempt}/{max_report_attempts}): {error}"
                    )

        if data is None:
            raise ValueError(
                "Failed to generate a valid community report after "
                f"{max_report_attempts} attempts"
            ) from last_report_error
        # 使用 use_string_json_convert_func 将模型响应转换为 JSON，并更新进度计数器
        already_processed += 1
        now_ticks = PROMPTS["process_tickers"][  #使用 PROMPTS["process_tickers"] 显示旋转效果的进度指示符。
            already_processed % len(PROMPTS["process_tickers"])
        ]
        print(
            f"{now_ticks} Processed {already_processed} communities\r",
            end="",
            flush=True,
        )
        return data #返回生成的报告数据
    async def _form_single_community_report_with_context(
        community_key: str, community: SingleCommunitySchema
    ):
        try:
            return await _form_single_community_report(community)
        except Exception as error:
            raise RuntimeError(
                f"Community report generation failed for community "
                f"{community_key!r} at level {community.get('level')!r}"
            ) from error
    # 按社区级别排序，并从高到低处理
    levels = sorted(set([c["level"] for c in community_values]), reverse=True)
    logger.info(f"Generating by levels: {levels}")
    community_datas = {}
    for level in levels:
        # 筛选当前级别的社区，并并行生成报告
        this_level_community_keys, this_level_community_values = zip(
            *[
                (k, v)
                for k, v in zip(community_keys, community_values)
                if v["level"] == level
            ]
        )
        this_level_communities_reports = await asyncio.gather(  #使用 asyncio.gather 并发调用 _form_single_community_report，为该层级的所有社区生成报告。
            *[
                _form_single_community_report_with_context(k, c)
                for k, c in zip(
                    this_level_community_keys, this_level_community_values
                )
            ]
        )
        # 将生成的报告整合到社区数据字典中
        community_datas.update( #将生成的报告字符串（report_string）和 JSON 格式（report_json）添加到对应的社区数据中，并更新到 community_datas。
            {
                k: {
                    "report_string": _community_report_json_to_str(r),
                    "report_json": r,
                    **v,
                }
                for k, r, v in zip(
                    this_level_community_keys,
                    this_level_communities_reports,
                    this_level_community_values,
                )
            }
        )
    print()  # clear the progress bar
    await community_report_kv.upsert(community_datas)    #调用 community_report_kv.upsert 方法，将生成的社区报告存储到指定的存储实例中。
"""
总结
整体流程:
提取社区模式（community schema）。
按层级排序社区。
为每个社区生成描述性报告，并存储结果。
关键点:
使用 _pack_single_community_describe 生成社区描述。
调用语言模型生成社区报告，并将结果转换为 JSON 格式。
按层级并发生成报告，提高效率。
功能分工:
每个社区的报告生成由 _form_single_community_report 处理。
整体的社区报告生成由 generate_community_report 协调完成。
异步特性:
利用了异步操作（如 asyncio.gather 和 await），以高效处理大量社区的数据和生成任务。

"""










async def kg_query(  #async def：定义一个异步函数，支持 await 调用其他异步任务
    query,  #query：用户输入的查询字符串
    knowledge_graph_inst: BaseGraphStorage,  #知识图谱的存储实例，提供查询和存储图数据的功能
    entities_vdb: BaseVectorStorage,  #实体向量存储实例，用于语义搜索实体
    relationships_vdb: BaseVectorStorage, #关系向量存储实例，用于语义搜索关系
    community_reports: BaseKVStorage[CommunitySchema],  #文本块存储，用于检索源文本
    query_param: QueryParam,  #查询参数对象，包含模式、响应类型、是否仅需要上下文等配置
    global_config: dict,  #全局配置字典，包含提示模板、语言模型调用函数等
) -> str: #返回一个字符串，表示查询的最终响应
    #初始化上下文和示例数量
    context = None  #context = None：初始化查询上下文为空，用于后续构建上下文数据。
    example_number = global_config["addon_params"].get("example_number", None)  #从 global_config["addon_params"] 中提取示例数量。如果未指定，默认为 None
    if example_number and example_number < len(PROMPTS["keywords_extraction_examples"]): #如果示例数量 example_number 存在且小于预定义的示例总数，则取前 example_number 个示例
        examples = "\n".join( #否则，使用所有示例
            PROMPTS["keywords_extraction_examples"][: int(example_number)]
        )
    else:
        examples = "\n".join(PROMPTS["keywords_extraction_examples"])
    language = global_config["addon_params"].get(
        "language", PROMPTS["DEFAULT_LANGUAGE"]  #获取语言设置，默认为 PROMPTS["DEFAULT_LANGUAGE"]
    )

    # Set mode 检查查询模式
    if query_param.mode not in ["local", "global", "hybrid"]: #query_param.mode：检查查询模式是否在允许的范围内（local, global, hybrid）
        logger.error(f"Unknown mode {query_param.mode} in kg_query")
        return PROMPTS["fail_response"] #如果模式不合法，记录错误日志并返回失败响应

    # LLM generate keywords  构建关键词提取提示并调用 LLM
    use_model_func = global_config["llm_model_func"] #use_model_func：从全局配置中提取语言模型调用函数
    kw_prompt_temp = PROMPTS["keywords_extraction"] #使用 PROMPTS["keywords_extraction"] 模板，将用户查询、示例和语言填充到提示中，生成关键词提取的输入
    kw_prompt = kw_prompt_temp.format(query=query, examples=examples, language=language)
    result = await use_model_func(kw_prompt, keyword_extraction=True) #通过 use_model_func 异步调用 LLM，并传入生成的关键词提取提示。结果存储在 result 中
    logger.info("kw_prompt result:")  #日志记录：记录 LLM 的返回结果
    print(result)
    #解析关键词提取结果
    try:  #假设 LLM 的结果是 JSON 格式，使用 json.loads 解析。
        # json_text = locate_json_string_body_from_string(result) # handled in use_model_func
        keywords_data = json.loads(result)  #解析出两个关键词列表：hl_keywords：高层次关键词。ll_keywords：低层次关键词。
        hl_keywords = keywords_data.get("high_level_keywords", [])
        ll_keywords = keywords_data.get("low_level_keywords", [])

    # Handle parsing error
    except json.JSONDecodeError as e:  #如果解析失败（如 JSON 格式错误），记录错误日志并返回失败响应。
        print(f"JSON parsing error: {e} {result}")
        return PROMPTS["fail_response"]

    # Handdle keywords missing  验证关键词
    if hl_keywords == [] and ll_keywords == []:  #如果高层次和低层次关键词都为空，记录警告并返回失败响应。
        logger.warning("low_level_keywords and high_level_keywords is empty")
        return PROMPTS["fail_response"]
    if ll_keywords == [] and query_param.mode in ["local", "hybrid"]: #如果模式是 local 或 hybrid，但低层次关键词为空，记录警告并返回失败响应。
        logger.warning("low_level_keywords is empty")
        return PROMPTS["fail_response"]
    else:
        ll_keywords = ", ".join(ll_keywords)  #否则，将低层次关键词拼接为逗号分隔的字符串。
    if hl_keywords == [] and query_param.mode in ["global", "hybrid"]: #如果模式是 global 或 hybrid，但高层次关键词为空，记录警告并返回失败响应。
        logger.warning("high_level_keywords is empty")
        return PROMPTS["fail_response"]
    else:
        hl_keywords = ", ".join(hl_keywords)  #否则，将高层次关键词拼接为逗号分隔的字符串。

    # Build context  构建查询上下文
    keywords = [ll_keywords, hl_keywords]  #将低层次和高层次关键词组合为一个列表 keywords
    context = await _build_query_context(  #调用 _build_query_context 函数，基于关键词和数据源构建查询上下文：
        keywords,  #输入：关键词列表、知识图谱、实体向量存储、关系向量存储、文本块存储、查询参数。
        knowledge_graph_inst,
        entities_vdb,     # _build_query_context这个函数很重要
        relationships_vdb, #输出：上下文数据 context。
        community_reports,
        query_param,
    )
    #返回上下文或生成响应
    # print(context)
    # print("/n/n/n")
    if query_param.only_need_context:  #如果查询参数 only_need_context 为真，直接返回上下文。
        return context
    if context is None:  #如果上下文为空，返回失败响应
        return PROMPTS["fail_response"]
    sys_prompt_temp = PROMPTS["rag_response"] #使用 PROMPTS["rag_response"] 模板，将上下文数据和响应类型填充到系统提示中。
    sys_prompt = sys_prompt_temp.format(
        context_data=context, response_type=query_param.response_type
    )
    if query_param.only_need_prompt:  #如果查询参数 only_need_prompt 为真，直接返回系统提示
        return sys_prompt
    response = await use_model_func(  #调用 use_model_func，传入用户查询和系统提示，生成最终的回答
        query,
        system_prompt=sys_prompt,
    )
    #清理并返回响应
    if len(response) > len(sys_prompt):  #如果响应内容比系统提示长，说明 LLM 返回的结果包含提示内容。
        response = (  #清理掉提示相关的冗余信息（如 sys_prompt、user、model），并去除首尾空格。
            response.replace(sys_prompt, "")
            .replace("user", "")
            .replace("model", "")
            .replace(query, "")
            .replace("<system>", "")
            .replace("</system>", "")
            .strip()
        )

    return response  #返回清理后的最终回答


async def _build_query_context( #这个函数很重要 。async def：定义一个异步函数，支持 await 异步操作。
    query: list,#包含两个元素的列表，分别是低层次关键词（ll_keywords）和高层次关键词（hl_keywords）。
    knowledge_graph_inst: BaseGraphStorage,  #知识图谱存储实例，用于查询实体和关系。
    entities_vdb: BaseVectorStorage,  #实体向量存储实例，用于语义搜索实体。
    relationships_vdb: BaseVectorStorage,  #关系向量存储实例，用于语义搜索关系。
    community_reports: BaseKVStorage[CommunitySchema],
    query_param: QueryParam  #查询参数，包含模式（local、global、hybrid）、仅需上下文等选项。
):
    ll_kewwords, hl_keywrds = query[0], query[1]  #解包 query 列表：ll_kewwords：低层次关键词（low-level keywords），通常更具体，适合查询局部上下文。hl_keywrds：高层次关键词（high-level keywords），通常更抽象，适合查询全局上下文。
    if query_param.mode in ["local", "hybrid"]: #处理 local 和 hybrid 模式的低层次关键词  。如果查询模式是 local 或 hybrid，需要处理低层次关键词。
        if ll_kewwords == "": #如果 ll_kewwords 为空：
            ll_entities_context, ll_relations_context, ll_communities_context = (
                "", #初始化 ll_entities_context、ll_relations_context 和 ll_text_units_context 为空字符串。
                "",
                "",
            )
            warnings.warn(  #记录警告，说明低层次上下文为空
                "Low Level context is None. Return empty Low entity/relationship/source"
            )
            query_param.mode = "global"  #将查询模式切换为 global
        else: #如果 ll_kewwords 不为空，调用 _get_node_data 异步函数，获取基于低层次关键词的上下文数据：
            (
                ll_entities_context,  #低层次实体上下文。
                ll_relations_context,  #低层次关系上下文。
                ll_communities_context,  #低层次文本源上下文
            ) = await _get_node_data(
                ll_kewwords,
                knowledge_graph_inst,
                entities_vdb,
                community_reports,
                query_param
            )
    if query_param.mode in ["global", "hybrid"]:  #如果查询模式是 global 或 hybrid，需要处理高层次关键词
        if hl_keywrds == "":#如果 hl_keywrds 为空
            hl_entities_context, hl_relations_context, hl_communities_context = (
                "", #初始化 hl_entities_context、hl_relations_context 和 hl_text_units_context 为空字符串。
                "",
                "",
            )
            warnings.warn(  #记录警告，说明高层次上下文为空
                "High Level context is None. Return empty High entity/relationship/source"
            )
            query_param.mode = "local"  #将查询模式切换为 local
        else:  #如果 hl_keywrds 不为空，调用 _get_edge_data 异步函数
            (   #获取基于高层次关键词的上下文数据：
                hl_entities_context,  #高层次实体上下文。
                hl_relations_context,   #高层次关系上下文
                hl_communities_context,    #高层次文本源上下文
            ) = await _get_edge_data(
                hl_keywrds,
                knowledge_graph_inst,
                relationships_vdb,
                community_reports,
                query_param
            )
    #合并上下文数据。根据 query_param.mode 合并或选择上下文数据：
    if query_param.mode == "hybrid":  #hybrid 模式：调用 combine_contexts，将高层次和低层次的实体、关系和文本源上下文数据合并。
        entities_context, relations_context, communities_context = combine_contexts(
            [hl_entities_context, ll_entities_context],
            [hl_relations_context, ll_relations_context],
            [hl_communities_context, ll_communities_context],
        )
    elif query_param.mode == "local":#local 模式：直接使用低层次上下文数据。
        entities_context, relations_context, communities_context = (
            ll_entities_context,
            ll_relations_context,
            ll_communities_context,
        )
    elif query_param.mode == "global": #global 模式：直接使用高层次上下文数据。
        entities_context, relations_context, communities_context = (
            hl_entities_context,
            hl_relations_context,
            hl_communities_context,
        )
        """
        合并结果：
        entities_context：合并后的实体上下文。
        relations_context：合并后的关系上下文。
        text_units_context：合并后的文本源上下文。

        """
    return f"""  
-----Entities-----
```csv
{entities_context}
```
-----Relationships-----
```csv
{relations_context}
```
-----Sources-----
```csv
{communities_context}
```
"""

"""
#### **关键逻辑**
1. **识别查询模式**：根据模式提取低层次或高层次的上下文数据。
2. **调用数据提取函数**：
   - `_get_node_data`：基于低层次关键词提取实体和文本数据。
   - `_get_edge_data`：基于高层次关键词提取关系和文本数据。
3. **合并上下文**：在 `hybrid` 模式下合并高层次和低层次上下文数据。
4. **格式化并返回**：将提取的上下文数据格式化为结构化的字符串。


"""
async def _get_node_data(  #这是一个用于处理本地查询（local 或 hybrid 模式）时，基于实体关键词从知识图谱、实体向量存储和文本块中提取相关上下文数据的关键函数。
    query,  #用户输入的低层次关键词，用于在实体向量存储中进行查询。
    knowledge_graph_inst: BaseGraphStorage, #知识图谱存储实例，用于获取实体和相关关系信息
    entities_vdb: BaseVectorStorage,  #实体向量存储实例，用于语义搜索实体，与关键词匹配度最高的实体会被返回
    community_reports: BaseKVStorage[CommunitySchema],
    query_param: QueryParam  #查询参数对象，包含查询所需的配置，如返回结果的数量（top_k）
):
    # get similar entities
    results = await entities_vdb.query(query, top_k=query_param.top_k) #使用实体向量存储进行语义查询，返回与 query 匹配的 top_k 个实体。query_param.top_k 控制返回的实体数量
    if not len(results):  #如果没有返回任何结果，说明关键词没有匹配的实体，直接返回 None。
        return None
    # get entity information
    node_datas = await asyncio.gather( #异步并发调用 knowledge_graph_inst.get_node 方法，获取每个实体的详细信息。
        *[knowledge_graph_inst.get_node(r["entity_name"]) for r in results]  #r["entity_name"]：从查询结果中提取实体名称
    )  #node_datas 是一个列表，包含每个实体的详细信息字典
    if not all([n is not None for n in node_datas]):  #如果某些实体数据为 None，记录警告日志，提示知识图谱存储可能存在损坏
        logger.warning("Some nodes are missing, maybe the storage is damaged")

    # get entity degree
    node_degrees = await asyncio.gather(  #异步并发调用，获取每个实体的度（连接关系的数量）
        *[knowledge_graph_inst.node_degree(r["entity_name"]) for r in results]
    ) #返回的 node_degrees 是一个列表，与 results 中的实体顺序一致。
    #合并数据
    node_datas = [ #遍历 results（查询结果）、node_datas（实体信息）和 node_degrees（实体度）。
        {**n, "entity_name": k["entity_name"], "rank": d}  #对于每个实体：合并实体信息（n）和新增字段.entity_name：实体名称。rank：实体的度。
        for k, n, d in zip(results, node_datas, node_degrees)
        if n is not None # 仅保留实体信息不为 None 的实体
    ]  # what is this text_chunks_db doing.  dont remember it in airvx.  check the diagram.

    #print(node_datas)

    use_communities = await _find_most_related_community_from_entities(
        node_datas, query_param, community_reports
    )

    # get relate edges  获取相关的关系
    use_relations = await _find_most_related_edges_from_entities(  #调用辅助函数，基于当前提取的实体，从知识图谱中检索相关的关系。
        node_datas, query_param, knowledge_graph_inst  #输入：node_datas：当前提取的实体数据.query_param：查询参数.knowledge_graph_inst：知识图谱存储实例
    ) #输出:use_relations：与实体相关的关系列表
    logger.info(
        f"Local query uses {len(node_datas)} entites, {len(use_relations)} relations, {len(use_communities)} communities"
    ) #记录本地查询中使用的实体、关系和文本块的数量，便于调试和监控。

    # build prompt  构建实体上下文
    entites_section_list = [["id", "entity", "type", "description", "rank"]] #创建一个列表，用于构建实体表格，包含字段：id：实体序号。entity：实体名称。type：实体类型。description：实体描述。rank：实体的度。
    for i, n in enumerate(node_datas): #遍历 node_datas，将每个实体的信息按行添加到表格中。
        entites_section_list.append(
            [
                i,
                n["entity_name"],
                n.get("entity_type", "UNKNOWN"), #如果某个字段缺失，使用默认值 UNKNOWN。
                n.get("description", "UNKNOWN"),
                n["rank"],
            ]
        )
    entities_context = list_of_list_to_csv(entites_section_list) #调用 list_of_list_to_csv 函数，将二维列表转换为 CSV 格式字符串。
    #构建关系上下文
    relations_section_list = [ #创建一个列表，用于构建关系表格，包含字段：id：关系序号。source：关系的源实体。target：关系的目标实体。description：关系描述。keywords：关系关联的关键词。weight：关系权重。rank：关系的重要性。
        ["id", "source", "target", "description", "keywords", "weight", "rank"]
    ]
    for i, e in enumerate(use_relations): #遍历 use_relations，将每个关系的信息按行添加到表格中。
        relations_section_list.append(
            [
                i,
                e["src_tgt"][0],
                e["src_tgt"][1],
                e["description"],
                e["keywords"],
                e["weight"],
                e["rank"],
            ]
        )
    relations_context = list_of_list_to_csv(relations_section_list) #调用 list_of_list_to_csv 函数，将二维列表转换为 CSV 格式字符串。
    #构建社区报告上下文
    communities_section_list = [["id", "content"]]
    for i, c in enumerate(use_communities):
        communities_section_list.append([i, c["report_string"]])
    communities_context = list_of_list_to_csv(communities_section_list)
    return entities_context, relations_context, communities_context  #返回实体、关系和文本块的上下文，分别为 CSV 格式的字符串。
"""
假设提取到以下数据：
实体：
id,entity,type,description,rank
0,Alex,person,Observes Taylor,5
1,Taylor,person,Reveres the Device,7

关系：
id,source,target,description,keywords,weight,rank
0,Alex,Taylor,Power dynamics,perspective shift,3,2

文本块：
id,content
0,Alex observes Taylor's authoritarian attitude.

最终返回：
entities_context = "id,entity,type,description,rank\n0,Alex,person,Observes Taylor,5\n1,Taylor,person,Reveres the Device,7"
relations_context = "id,source,target,description,keywords,weight,rank\n0,Alex,Taylor,Power dynamics,perspective shift,3,2"
text_units_context = "id,content\n0,Alex observes Taylor's authoritarian attitude."
"""














async def _find_most_related_text_unit_from_entities(
    node_datas: list[dict], #实体数据列表，每个字典包含实体的详细信息（如名称、描述、源 ID 等）
    query_param: QueryParam, #查询参数对象，包含查询相关的设置（如最大返回 token 数等）
    text_chunks_db: BaseKVStorage[TextChunkSchema], #文本块存储实例，用于通过 ID 获取具体的文本块内容。
    knowledge_graph_inst: BaseGraphStorage,  #知识图谱存储实例，用于查询实体的相关边和节点信息。
):
    #提取实体关联的文本块 ID
    text_units = [
        split_string_by_multi_markers(dp["source_id"], [GRAPH_FIELD_SEP]) #将每个实体的 source_id（关联文本块的标识符）按分隔符 GRAPH_FIELD_SEP 拆分，得到一个列表
        for dp in node_datas  #text_units 是一个二维列表，其中每个子列表包含当前实体关联的文本块 ID
    ]
    #获取实体的一跳邻居节点
    edges = await asyncio.gather( #knowledge_graph_inst.get_node_edges：异步并发调用，获取每个实体的所有边（关系）
        *[knowledge_graph_inst.get_node_edges(dp["entity_name"]) for dp in node_datas]
    ) #返回的 edges 是一个二维列表，其中每个子列表包含当前实体的一跳邻居节点的边信息
    all_one_hop_nodes = set() #提取一跳邻居节点：
    for this_edges in edges: #遍历每个实体的边（this_edges），提取目标节点（e[1]）
        if not this_edges:
            continue
        all_one_hop_nodes.update([e[1] for e in this_edges]) #使用 set 去重，得到所有实体的一跳邻居节点集合。
    #获取一跳邻居节点的详细信息
    all_one_hop_nodes = list(all_one_hop_nodes) #将去重后的邻居节点集合转为列表。
    all_one_hop_nodes_data = await asyncio.gather( #异步并发调用 knowledge_graph_inst.get_node，获取每个邻居节点的详细信息。
        *[knowledge_graph_inst.get_node(e) for e in all_one_hop_nodes]
    ) #all_one_hop_nodes_data 是邻居节点详细信息的列表

    # Add null check for node data 构建一跳邻居节点的文本块索引
    all_one_hop_text_units_lookup = {
        k: set(split_string_by_multi_markers(v["source_id"], [GRAPH_FIELD_SEP])) #对于每个邻居节点，提取其 source_id 并按分隔符拆分，构建一个映射字典：键：邻居节点名称.值：关联的文本块 ID 集合。
        for k, v in zip(all_one_hop_nodes, all_one_hop_nodes_data) #遍历一跳邻居节点及其详细信息：k：邻居节点的名称。v：邻居节点的详细信息
        if v is not None and "source_id" in v  # Add source_id check  #过滤掉 v 为 None 或缺少 source_id 的节点
    }
    #构建所有文本块的全局索引
    all_text_units_lookup = {}
    for index, (this_text_units, this_edges) in enumerate(zip(text_units, edges)):#遍历实体的 text_units 和 edges。
        for c_id in this_text_units: #对每个实体关联的文本块 ID（c_id）
            if c_id not in all_text_units_lookup: #如果 c_id 不在全局索引中，添加一个新条目：
                all_text_units_lookup[c_id] = {
                    "data": await text_chunks_db.get_by_id(c_id), #data：通过 text_chunks_db.get_by_id 获取文本块的内容。
                    "order": index, #order：文本块所属实体的索引，用于排序
                    "relation_counts": 0, #relation_counts：初始化为 0，用于记录与邻居节点的关系数。
                }

            if this_edges: #统计文本块的关系数：
                for e in this_edges: #如果当前实体有边（this_edges），遍历每条边：
                    if ( #如果目标节点（e[1]）的文本块集合包含当前文本块 ID，则将 relation_counts 加 1。
                        e[1] in all_one_hop_text_units_lookup
                        and c_id in all_one_hop_text_units_lookup[e[1]]
                    ):
                        all_text_units_lookup[c_id]["relation_counts"] += 1

    # Filter out None values and ensure data has content 过滤无效的文本块
    all_text_units = [ #遍历全局索引，保留以下条件的文本块：
        {"id": k, **v}
        for k, v in all_text_units_lookup.items()
        if v is not None and v.get("data") is not None and "content" in v["data"] #索引条目 v 不为 None.文本块数据存在且包含 content 字段。
    ]

    if not all_text_units:#如果没有有效的文本块，记录警告日志并返回空列表
        logger.warning("No valid text units found")
        return []

    all_text_units = sorted( #先按 order（文本块所属实体的索引）升序排序。再按 relation_counts（关系数）降序排序。
        all_text_units, key=lambda x: (x["order"], -x["relation_counts"])
    )

    all_text_units = truncate_list_by_token_size(
        all_text_units,
        key=lambda x: x["data"]["content"], #指定文本内容作为 Token 的统计依据。
        max_token_size=query_param.max_token_for_text_unit, #按 query_param.max_token_for_text_unit 限制总的 Token 数。
    )

    all_text_units = [t["data"] for t in all_text_units] #提取排序和截断后的文本块的 data 部分（即文本块的具体内容）。
    return all_text_units  #返回最终的文本块列表。

"""
一定要懂
核心目标
构建全局文本块索引：
将所有实体及其关联的文本块（text_units）存储到一个统一的字典（all_text_units_lookup）中。
每个文本块 ID（c_id）作为字典的键，值为一个字典，包含该文本块的内容、所属实体的顺序（order），以及与邻居节点的关系计数（relation_counts）。

统计与邻居节点的关系数：
检查每个文本块是否与当前实体的邻居节点有关联。
如果一个文本块既属于当前实体，又同时关联到邻居节点，则该文本块的关系计数（relation_counts）增加。

在代码中，文本块的排序是通过以下规则完成的：

先按 order 升序排序：
order 表示文本块所属实体的索引（即文本块与哪一个实体关联）。
目的是确保与靠前实体关联的文本块优先。
再按 relation_counts 降序排序：
relation_counts 表示文本块与邻居节点的关系数，关系数越高，说明文本块与邻居节点的关联性越强。
目的是在同一个实体的范围内，优先选择与邻居节点关联性更强的文本块。




"""

async def _find_most_related_community_from_entities(
    node_datas: list[dict],
    query_param: QueryParam,
    community_reports: BaseKVStorage[CommunitySchema]
):
    # 1. 遍历实体数据，提取相关的社区信息
    related_communities = []
    for node_d in node_datas:
        # 跳过没有 partitions 的实体
        if "partitions" not in node_d:
            continue

        # 检查 partitions 的类型
        if isinstance(node_d["partitions"], list):  # 如果是列表，直接扩展
            related_communities.extend(node_d["partitions"])
        else:  # 如果 partitions 不是列表，抛出异常
            raise TypeError(
                f"Invalid type for 'partitions': {type(node_d['partitions'])}. "
                "Expected list."
            )

    # 2. 筛选社区信息并统计社区出现次数
    related_community_dup_keys = []
    for dp in related_communities:
        # 确保 dp 是字符串，因为 partitions 中的元素是字符串
        if isinstance(dp, str):
            related_community_dup_keys.append(dp)
        else:
            logger.warning(f"Skipping invalid community data: {dp}")

    # 统计社区出现次数
    related_community_keys_counts = dict(Counter(related_community_dup_keys))

    # 3. 异步获取社区报告数据
    _related_community_datas = await asyncio.gather(
        *[community_reports.get_by_id(k) for k in related_community_keys_counts.keys()]
    )
    related_community_datas = {
        k: v
        for k, v in zip(related_community_keys_counts.keys(), _related_community_datas)
        if v is not None
    }

    # 4. 根据规则对社区进行排序
    related_community_keys = sorted(
        related_community_keys_counts.keys(),
        key=lambda k: (
            related_community_keys_counts[k],
            related_community_datas[k]["report_json"].get("rating", -1),
        ),
        reverse=True,
    )

    # 5. 按排序提取社区报告
    sorted_community_datas = [
        related_community_datas[k] for k in related_community_keys
    ]

    # 6. 根据 token 限制截断社区报告列表
    use_community_reports = truncate_list_by_token_size(
        sorted_community_datas,
        key=lambda x: x["report_string"],
        max_token_size=query_param.local_max_token_for_community_report,
    )

    # 7. 如果只需要一个社区，返回最相关的一个
    if query_param.local_community_single_one:
        use_community_reports = use_community_reports[:1]

    #print(use_community_reports)
    return use_community_reports





async def _find_most_related_edges_from_entities(
    node_datas: list[dict],
    query_param: QueryParam,
    knowledge_graph_inst: BaseGraphStorage,
):
    all_related_edges = await asyncio.gather(
        *[knowledge_graph_inst.get_node_edges(dp["entity_name"]) for dp in node_datas]
    )
    all_edges = []
    seen = set()

    for this_edges in all_related_edges:
        for e in this_edges:
            sorted_edge = tuple(sorted(e))
            if sorted_edge not in seen:
                seen.add(sorted_edge)
                all_edges.append(sorted_edge)

    all_edges_pack = await asyncio.gather(
        *[knowledge_graph_inst.get_edge(e[0], e[1]) for e in all_edges]
    )
    all_edges_degree = await asyncio.gather(
        *[knowledge_graph_inst.edge_degree(e[0], e[1]) for e in all_edges]
    )
    all_edges_data = [
        {"src_tgt": k, "rank": d, **v}
        for k, v, d in zip(all_edges, all_edges_pack, all_edges_degree)
        if v is not None
    ]
    all_edges_data = sorted(
        all_edges_data, key=lambda x: (x["rank"], x["weight"]), reverse=True
    )
    all_edges_data = truncate_list_by_token_size(
        all_edges_data,
        key=lambda x: x["description"],
        max_token_size=query_param.max_token_for_global_context,
    )
    return all_edges_data
"""
函数功能
从给定实体中提取相关的边（关系）。
去重并汇总所有边的数据。
按边的重要性和权重排序，并根据查询参数截断返回的边数据。
关键逻辑
获取实体的所有边：
调用 knowledge_graph_inst.get_node_edges 获取实体相关的边。
去重并汇总边：
对边进行排序，并使用集合去重，确保不重复处理相同的边。
获取边的详细信息和度信息：
调用 get_edge 和 edge_degree 获取边的属性和重要性。
排序和截断：
按边的重要性和权重排序，确保返回的边数据符合查询参数的限制。
按排序规则：
第一优先级（rank）：边的度（重要性），降序。
假设知识图谱中有以下节点及其连接数：
node_degrees = {
    "Alex": 10,    # Alex 连接了 10 个节点
    "Taylor": 7,   # Taylor 连接了 7 个节点
    "Device": 3,   # Device 连接了 3 个节点
}
边的度可以通过以下公式计算：
def edge_degree(src, tgt):
    return node_degrees[src] + node_degrees[tgt]
对应：
edge_degree("Alex", "Taylor") = 10 + 7 = 17
edge_degree("Alex", "Device") = 10 + 3 = 13
edge_degree("Taylor", "Device") = 7 + 3 = 10
第二优先级（weight）：边的权重，降序。
输出示例
假设提取到以下边数据：

边 1：{"src_tgt": ("Alex", "Taylor"), "rank": 5, "weight": 3, "description": "Alex observes Taylor"}
边 2：{"src_tgt": ("Taylor", "Device"), "rank": 7, "weight": 2, "description": "Taylor reveres the Device"}
排序后返回的结果为：
[
    {"src_tgt": ("Taylor", "Device"), "rank": 7, "weight": 2, "description": "Taylor reveres the Device"},
    {"src_tgt": ("Alex", "Taylor"), "rank": 5, "weight": 3, "description": "Alex observes Taylor"}
]
"""

async def _get_edge_data( #这个函数的主要功能是基于关键词，从知识图谱关系存储中提取相关边（关系），并从中获取关联的实体和文本块，最终构建结构化的上下文数据。
    keywords, #关键词列表，用于查询关系向量库存储中与之匹配的边
    knowledge_graph_inst: BaseGraphStorage,#知识图谱存储实例，用于查询边及其相关信息。
    relationships_vdb: BaseVectorStorage,  #关系向量存储实例，用于基于语义搜索找到与关键词匹配的关系（边）
    community_reports: BaseKVStorage[CommunitySchema],
    query_param: QueryParam #查询参数对象，包含查询相关的配置（如返回的最大边数、最大 token 数等）
):
    #查询关系向量存储
    results = await relationships_vdb.query(keywords, top_k=query_param.top_k)  #使用关系向量存储进行查询，返回与 keywords 匹配的 top_k 个关系。query_param.top_k：控制返回的关系数量

    if not len(results): #如果没有返回任何结果，说明没有匹配的关系，直接返回 None。
        return None
    #获取关系的详细信息
    edge_datas = await asyncio.gather(#edge_datas 是一个列表，其中每个元素是对应关系的详细信息字典。
        *[knowledge_graph_inst.get_edge(r["src_id"], r["tgt_id"]) for r in results] #调用 knowledge_graph_inst.get_edge，异步并发获取每个关系的详细信息。
    )#r["src_id"] 和 r["tgt_id"]：从查询结果中提取关系的两个端点

    if not all([n is not None for n in edge_datas]):#如果某些关系的详细信息为 None，记录警告日志，提示知识图谱存储可能存在损坏
        logger.warning("Some edges are missing, maybe the storage is damaged")
    #获取关系的度信息
    edge_degree = await asyncio.gather( #edge_degree 是一个列表，其中每个元素是对应关系的度信息。
        *[knowledge_graph_inst.edge_degree(r["src_id"], r["tgt_id"]) for r in results]  #关系度的求解：关系的头实体和尾实体度之和
    )#knowledge_graph_inst.edge_degree：异步并发调用，获取每个关系的度（重要性或权重）
    #合并关系数据
    edge_datas = [
        {"src_id": k["src_id"], "tgt_id": k["tgt_id"], "rank": d, **v}#遍历 results（查询结果）、edge_datas（关系详细信息）、edge_degree（关系度信息）
        for k, v, d in zip(results, edge_datas, edge_degree)#对于每个关系，构建一个字典：src_id 和 tgt_id：关系的两个端点。rank：关系的度信息。**v：解包关系的详细信息字典。
        if v is not None #过滤掉无效关系：如果关系的详细信息 v 为 None，则跳过该关系
    ]
    #print(edge_datas)
    #print("/n/n")
    #对关系进行排序
    edge_datas = sorted(
        edge_datas, key=lambda x: (x["rank"], x["weight"]), reverse=True
    )#x["rank"]：关系的度（重要性）。x["weight"]：关系的权重（可选，表示关系的强度或关联性）。reverse=True：按降序排序（重要性和权重越高，排名越靠前）。

    #按最大 Token 数截断关系数据
    edge_datas = truncate_list_by_token_size(#truncate_list_by_token_size：对关系数据进行截断，确保总 Token 数不超过 query_param.max_token_for_global_context。
        edge_datas,
        key=lambda x: x["description"], #使用关系的描述字段计算 Token 数。
        max_token_size=query_param.max_token_for_global_context,
    )
    use_communities = await _find_most_related_community_from_entities(
        edge_datas, query_param, community_reports
    )

    #获取相关实体信息
    use_entities = await _find_most_related_entities_from_relationships( #从关系中提取相关的实体。
        edge_datas, query_param, knowledge_graph_inst #输入：edge_datas：筛选后的关系数据。query_param：查询参数。knowledge_graph_inst：知识图谱存储实例。
    )#输出：use_entities 是一个列表，包含与关系相关的实体信息。

    #记录日志
    logger.info(#记录全局查询中使用的实体、关系和文本块的数量，便于调试和监控。
        f"Global query uses {len(use_entities)} entites, {len(edge_datas)} relations, {len(use_communities)} communities"
    )
    #构建关系上下文
    relations_section_list = [#创建一个二维列表，用于存储关系表格，表头包含字段：
        ["id", "source", "target", "description", "keywords", "weight", "rank"]
    ]
    for i, e in enumerate(edge_datas):#遍历 edge_datas，将每个关系的信息按行添加到表格中。
        relations_section_list.append(
            [
                i,
                e["src_id"],
                e["tgt_id"],
                e["description"],
                e["keywords"],
                e["weight"],
                e["rank"],
            ]
        )
    relations_context = list_of_list_to_csv(relations_section_list) #调用 list_of_list_to_csv 将表格转换为 CSV 格式。
    #构建实体上下文：
    entites_section_list = [["id", "entity", "type", "description", "rank"]]
    for i, n in enumerate(use_entities): #遍历 use_entities，将每个实体的信息按行添加到表格中。
        entites_section_list.append(
            [
                i,
                n["entity_name"],
                n.get("entity_type", "UNKNOWN"),
                n.get("description", "UNKNOWN"),
                n["rank"],
            ]
        )
    entities_context = list_of_list_to_csv(entites_section_list) #调用 list_of_list_to_csv 将表格转换为 CSV 格式。
    #构建文本块上下文
    communities_section_list = [["id", "content"]] #创建一个二维列表，用于存储文本块表格，表头包含字段：id：文本块序号。content：文本块的内容。
    for i, t in enumerate(use_communities):
        communities_section_list.append([i, t["report_string"]]) #遍历 use_text_units，将每个文本块的信息按行添加到表格中。
    communities_context = list_of_list_to_csv(communities_section_list)  #调用 list_of_list_to_csv 将表格转换为 CSV 格式。
    return entities_context, relations_context, communities_context
    #返回实体、关系和文本块的上下文，分别为 CSV 格式的字符串。








async def _find_most_related_entities_from_relationships(
    edge_datas: list[dict],
    query_param: QueryParam,
    knowledge_graph_inst: BaseGraphStorage
):
    entity_names = []
    seen = set()

    for e in edge_datas:
        if e["src_id"] not in seen:
            entity_names.append(e["src_id"])
            seen.add(e["src_id"])
        if e["tgt_id"] not in seen:
            entity_names.append(e["tgt_id"])
            seen.add(e["tgt_id"])

    node_datas = await asyncio.gather(
        *[knowledge_graph_inst.get_node(entity_name) for entity_name in entity_names]
    )

    node_degrees = await asyncio.gather(
        *[knowledge_graph_inst.node_degree(entity_name) for entity_name in entity_names]
    )
    node_datas = [
        {**n, "entity_name": k, "rank": d}
        for k, n, d in zip(entity_names, node_datas, node_degrees)
    ]

    node_datas = truncate_list_by_token_size(
        node_datas,
        key=lambda x: x["description"],
        max_token_size=query_param.max_token_for_local_context,
    )

    return node_datas

"""
关键逻辑
提取实体名称：
遍历关系数据，提取所有源实体和目标实体，并去重。
异步获取实体信息和度信息：
并发调用知识图谱存储，获取实体的详细信息和度信息。
合并数据：
将实体名称、详细信息和度信息合并到一个统一的数据结构中。
截断数据：
根据描述字段的 Token 数限制返回的实体数据量。

假设输入的关系数据为：
edge_datas = [
    {"src_id": "Alex", "tgt_id": "Taylor", "description": "Alex observes Taylor"},
    {"src_id": "Taylor", "tgt_id": "Device", "description": "Taylor reveres the Device"},
]
获取到的实体详细信息和度信息为：

Alex：
描述："A person observing Taylor"
度：5
Taylor：
描述："A person revering the Device"
度：7
Device：
描述："A technological device"
度：3

截断后的结果为：
[
    {"entity_name": "Taylor", "description": "A person revering the Device", "rank": 7},
    {"entity_name": "Alex", "description": "A person observing Taylor", "rank": 5},
    {"entity_name": "Device", "description": "A technological device", "rank": 3},
]



"""

async def _find_most_related_community_from_relationships(
    edge_datas: list[dict],
    query_param: QueryParam,
    community_reports: BaseKVStorage[CommunitySchema],
):
    # 1. 遍历关系数据，提取相关的社区信息
    related_communities = []
    for edge_data in edge_datas:
        if "partitions" not in edge_data:
            continue
        # 检查 partitions 的类型
        if isinstance(edge_data["partitions"], list):  # 如果是列表，直接扩展
            related_communities.extend(edge_data["partitions"])
        elif isinstance(edge_data["partitions"], str):  # 如果是字符串，解析为列表
            related_communities.extend(json.loads(edge_data["partitions"]))
        else:  # 如果既不是列表也不是字符串，则抛出错误
            raise TypeError(
                f"Invalid type for 'partitions': {type(edge_data['partitions'])}. "
                "Expected list or JSON string."
            )

    # 2. 筛选社区信息并统计社区出现次数
    related_community_dup_keys = [
        str(dp["partitions"]) for dp in related_communities
    ]
    related_community_keys_counts = dict(Counter(related_community_dup_keys))

    # 3. 异步获取社区报告数据
    _related_community_datas = await asyncio.gather(
        *[community_reports.get_by_id(k) for k in related_community_keys_counts.keys()]
    )
    related_community_datas = {
        k: v
        for k, v in zip(related_community_keys_counts.keys(), _related_community_datas)
        if v is not None
    }

    # 4. 根据规则对社区进行排序
    related_community_keys = sorted(
        related_community_keys_counts.keys(),
        key=lambda k: (
            related_community_keys_counts[k],  # 社区出现次数
            related_community_datas[k]["report_json"].get("rating", -1),  # 社区评分
        ),
        reverse=True,
    )

    # 5. 按排序提取社区报告
    sorted_community_datas = [
        related_community_datas[k] for k in related_community_keys
    ]

    # 6. 根据 Token 限制截断社区报告列表
    use_community_reports = truncate_list_by_token_size(
        sorted_community_datas,
        key=lambda x: x["report_string"],
        max_token_size=query_param.local_max_token_for_community_report,
    )

    # 7. 如果只需要一个社区，返回最相关的一个
    if query_param.local_community_single_one:
        use_community_reports = use_community_reports[:1]

    #print(use_community_reports)
    #print("/n/n")
    return use_community_reports







async def _find_related_text_unit_from_relationships(
    edge_datas: list[dict],
    query_param: QueryParam,
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    knowledge_graph_inst: BaseGraphStorage,
):
    text_units = [
        split_string_by_multi_markers(dp["source_id"], [GRAPH_FIELD_SEP])
        for dp in edge_datas
    ]

    all_text_units_lookup = {}

    for index, unit_list in enumerate(text_units):
        for c_id in unit_list:
            if c_id not in all_text_units_lookup:
                all_text_units_lookup[c_id] = {
                    "data": await text_chunks_db.get_by_id(c_id),
                    "order": index,
                }

    if any([v is None for v in all_text_units_lookup.values()]):
        logger.warning("Text chunks are missing, maybe the storage is damaged")
    all_text_units = [
        {"id": k, **v} for k, v in all_text_units_lookup.items() if v is not None
    ]
    #结果：all_text_units 是按顺序排序的文本块列表。
    all_text_units = sorted(all_text_units, key=lambda x: x["order"]) #排序规则：按 order（文本块在输入中的顺序）升序排序。
    all_text_units = truncate_list_by_token_size(
        all_text_units,
        key=lambda x: x["data"]["content"],
        max_token_size=query_param.max_token_for_text_unit,
    )
    all_text_units: list[TextChunkSchema] = [t["data"] for t in all_text_units]

    return all_text_units
"""
关键逻辑
提取文本块 ID：
从关系数据的 source_id 字段中提取关联的文本块 ID，并按分隔符拆分。
异步获取文本块详细信息：
使用 text_chunks_db.get_by_id 获取每个文本块的内容，并记录其顺序。
排序和截断：
按输入顺序对文本块进行排序，并根据 Token 数限制截断结果。

假设输入的关系数据为：
edge_datas = [
    {"source_id": "chunk1|chunk2", "description": "relation 1"},
    {"source_id": "chunk3", "description": "relation 2"},
]

获取到的文本块内容为：

chunk1：{"content": "Text for chunk1"}
chunk2：{"content": "Text for chunk2"}
chunk3：{"content": "Text for chunk3"}

经过排序和截断后，返回的结果为：
[
    {"content": "Text for chunk1"},
    {"content": "Text for chunk2"},
    {"content": "Text for chunk3"}
]




"""

def combine_contexts(entities, relationships, sources):
    # Function to extract entities, relationships, and sources from context strings
    hl_entities, ll_entities = entities[0], entities[1]
    hl_relationships, ll_relationships = relationships[0], relationships[1]
    hl_sources, ll_sources = sources[0], sources[1]
    # Combine and deduplicate the entities
    combined_entities = process_combine_contexts(hl_entities, ll_entities)

    # Combine and deduplicate the relationships
    combined_relationships = process_combine_contexts(
        hl_relationships, ll_relationships
    )

    # Combine and deduplicate the sources
    combined_sources = process_combine_contexts(hl_sources, ll_sources)

    return combined_entities, combined_relationships, combined_sources


async def naive_query(
    query,
    chunks_vdb: BaseVectorStorage,
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
    global_config: dict,
):
    use_model_func = global_config["llm_model_func"]
    results = await chunks_vdb.query(query, top_k=query_param.top_k)
    if not len(results):
        return PROMPTS["fail_response"]
    chunks_ids = [r["id"] for r in results]
    chunks = await text_chunks_db.get_by_ids(chunks_ids)

    maybe_trun_chunks = truncate_list_by_token_size(
        chunks,
        key=lambda x: x["content"],
        max_token_size=query_param.max_token_for_text_unit,
    )
    logger.info(f"Truncate {len(chunks)} to {len(maybe_trun_chunks)} chunks")
    section = "\n--New Chunk--\n".join([c["content"] for c in maybe_trun_chunks])     ## 将文本块内容用分隔符连接成完整上下文
    if query_param.only_need_context:    ## 如果只需要上下文内容，直接返回拼接后的文本
        return section
    sys_prompt_temp = PROMPTS["naive_rag_response"]       ## 使用模板生成系统提示，包含上下文和响应类型参数
    sys_prompt = sys_prompt_temp.format(
        content_data=section, response_type=query_param.response_type
    )
    if query_param.only_need_prompt:    ## 如果只需要查看最终生成的提示词模板，直接返回
        return sys_prompt
    response = await use_model_func(                ## 调用LLM模型生成最终响应
        query,
        system_prompt=sys_prompt,
    )

    if len(response) > len(sys_prompt):      ## 对生成的响应进行后处理（清理冗余内容）
        response = (
            response[len(sys_prompt) :]           # 截断系统提示部分
            .replace(sys_prompt, "")         # 二次清理（冗余操作）
            .replace("user", "")           # 移除对话标签
            .replace("model", "")       # 移除对话标签
            .replace(query, "")
            .replace("<system>", "")     ## 清理XML标签
            .replace("</system>", "")     ## 清理XML标签
            .strip()           # 去除首尾空格
        )

    return response
