"""
Complete RAG System Components for Streamlit Application
完整的 RAG 系统组件，从 rag_development.ipynb 提取

包含以下主要功能模块：
1. 数据加载和预处理
2. 推荐模型训练 (Collaborative Filtering)
3. 向量存储和检索 (Qdrant)
4. RAG 问答链 (LangChain + OpenAI)
5. 个性化推荐系统
"""

import os
import pandas as pd
import numpy as np
import logging
from scipy.sparse import csr_matrix
from implicit.als import AlternatingLeastSquares
from datetime import datetime

# LangChain 和向量存储相关
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_qdrant import QdrantVectorStore
from langchain.chains import RetrievalQA
from qdrant_client import QdrantClient
from langchain.schema import Document
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 加载环境变量
load_dotenv()

# =============================================================================
# 1. 数据加载和预处理模块
# =============================================================================

def load_and_merge_data():
    """
    加载并合并所有必要的数据文件
    """
    try:
        # 读取基础数据文件
        products = pd.read_csv("data/products.csv")
        aisles = pd.read_csv("data/aisles.csv")
        departments = pd.read_csv("data/departments.csv")
        
        # 合并产品信息
        df = products.merge(aisles, on="aisle_id", how="left")
        df = df.merge(departments, on="department_id", how="left")
        
        # 生成文档描述
        df["doc"] = df.apply(
            lambda row: f"Product: {row['product_name']}, Department: {row['department']}, Aisle: {row['aisle']}", 
            axis=1
        )
        
        logger.info(f"✅ 成功加载产品数据: {len(df)} 个产品")
        return df
        
    except Exception as e:
        logger.error(f"❌ 数据加载失败: {e}")
        return None

def load_user_interaction_data():
    """
    加载用户交互数据（购买历史）
    """
    try:
        interaction_file = "data/joined_test_data_top50users.parquet"
        if os.path.exists(interaction_file):
            df = pd.read_parquet(interaction_file)
            logger.info(f"✅ 成功加载用户交互数据: {len(df)} 条记录, {df['user_id'].nunique()} 个用户")
            return df
        else:
            logger.warning("⚠️ 用户交互数据文件不存在")
            return None
    except Exception as e:
        logger.error(f"❌ 用户交互数据加载失败: {e}")
        return None

# =============================================================================
# 2. 协同过滤推荐模型模块
# =============================================================================

def prepare_recommendation_data(df):
    """
    为协同过滤准备用户-物品交互矩阵
    """
    try:
        # 创建用户-产品交互数据
        interaction_df = df.groupby(['user_id', 'product_id']).size().reset_index(name='rating')
        
        # 为了避免数据稀疏性，我们使用二进制评分（购买过=1）
        interaction_df['rating'] = 1
        
        logger.info(f"✅ 交互数据准备完成: {len(interaction_df)} 条交互记录")
        return interaction_df
        
    except Exception as e:
        logger.error(f"❌ 交互数据准备失败: {e}")
        return None

def create_user_item_matrix(interaction_df):
    """
    创建用户-物品稀疏矩阵
    """
    try:
        # 创建用户和产品的映射
        user_to_idx = {user: idx for idx, user in enumerate(interaction_df['user_id'].unique())}
        product_to_idx = {product: idx for idx, product in enumerate(interaction_df['product_id'].unique())}
        
        # 创建稀疏矩阵
        rows = [user_to_idx[user] for user in interaction_df['user_id']]
        cols = [product_to_idx[product] for product in interaction_df['product_id']]
        data = interaction_df['rating'].values
        
        user_item_matrix = csr_matrix((data, (rows, cols)), 
                                     shape=(len(user_to_idx), len(product_to_idx)))
        
        logger.info(f"✅ 用户-物品矩阵创建完成: {user_item_matrix.shape}")
        return user_item_matrix, user_to_idx, product_to_idx
        
    except Exception as e:
        logger.error(f"❌ 用户-物品矩阵创建失败: {e}")
        return None, None, None

def train_recommendation_model(user_item_matrix):
    """
    训练协同过滤推荐模型
    """
    try:
        # 初始化 ALS 模型
        model = AlternatingLeastSquares(
            factors=50,          # 潜在因子数量
            regularization=0.1,  # 正则化参数
            iterations=20,       # 迭代次数
            alpha=40.0          # 置信度参数
        )
        
        # 训练模型（注意：implicit 需要转置矩阵）
        model.fit(user_item_matrix.T)
        
        logger.info("✅ 推荐模型训练完成")
        return model
        
    except Exception as e:
        logger.error(f"❌ 推荐模型训练失败: {e}")
        return None

def get_recommendations_optimized(model, user_id, user_to_idx, product_to_idx, product_ids, 
                                products_df, top_k=10):
    """
    获取优化版本的推荐结果
    """
    try:
        if user_id not in user_to_idx:
            return None
            
        user_idx = user_to_idx[user_id]
        
        # 获取推荐
        recommendations, scores = model.recommend(user_idx, None, N=top_k)
        
        # 转换为产品信息
        recommended_products = []
        for idx, score in zip(recommendations, scores):
            if idx < len(product_ids):
                product_id = product_ids[idx]
                product_info = products_df[products_df['product_id'] == product_id].iloc[0]
                
                recommended_products.append({
                    'product_id': product_id,
                    'product_name': product_info['product_name'],
                    'department': product_info['department'],
                    'aisle': product_info['aisle'],
                    'score': float(score)
                })
        
        return recommended_products
        
    except Exception as e:
        logger.error(f"❌ 推荐生成失败: {e}")
        return None

# =============================================================================
# 3. 向量存储和检索模块
# =============================================================================

def init_vector_store_optimized(products_df, collection_name="product_recommendations"):
    """
    初始化向量存储，优化版本
    """
    try:
        # 检查是否有有效的 OpenAI API Key
        if not os.getenv('OPENAI_API_KEY'):
            logger.error("❌ OpenAI API Key 未设置")
            return None
            
        # 初始化嵌入模型
        embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")
        
        # 准备文档数据
        documents = []
        for _, row in products_df.iterrows():
            doc_content = row["doc"]
            metadata = {
                "product_name": row["product_name"],
                "department": row["department"],
                "aisle": row["aisle"],
                "product_id": row["product_id"]
            }
            documents.append(Document(page_content=doc_content, metadata=metadata))
        
        # 创建向量存储
        vector_store = QdrantVectorStore.from_documents(
            documents,
            embeddings,
            url="http://localhost:6333",
            collection_name=collection_name,
            force_recreate=True
        )
        
        logger.info(f"✅ 向量存储初始化完成: {len(documents)} 个文档")
        return vector_store, embeddings
        
    except Exception as e:
        logger.error(f"❌ 向量存储初始化失败: {e}")
        return None, None

def check_vector_store_status(collection_name="product_recommendations"):
    """
    检查向量存储状态
    """
    try:
        client = QdrantClient(host="localhost", port=6333)
        collections = client.get_collections()
        
        collection_exists = any(col.name == collection_name for col in collections.collections)
        
        if collection_exists:
            collection_info = client.get_collection(collection_name)
            logger.info(f"✅ 集合 '{collection_name}' 存在，包含 {collection_info.vectors_count} 个向量")
            return True
        else:
            logger.warning(f"⚠️ 集合 '{collection_name}' 不存在")
            return False
            
    except Exception as e:
        logger.error(f"❌ 向量存储状态检查失败: {e}")
        return False

# =============================================================================
# 4. RAG 问答链模块
# =============================================================================

def create_enhanced_qa_chain_optimized(vector_store, embeddings):
    """
    创建增强的问答链，优化版本，支持英文提示模板
    """
    try:
        # 英文版提示模板
        template = """You are an intelligent product recommendation assistant for a grocery store. Your goal is to provide helpful, accurate, and personalized product recommendations based on the available product database.

Context Information:
{context}

User Question: {question}

Please follow these guidelines when providing recommendations:

1. **Product Understanding**: Analyze the user's question to understand what type of products they're looking for (category, dietary preferences, occasion, etc.)

2. **Recommendation Strategy**:
   - Provide specific product names from the database
   - Include department and aisle information for easy shopping
   - Explain why each product is recommended
   - Consider factors like popularity, nutritional value, and versatility

3. **Response Format**:
   - Start with a brief understanding of the user's need
   - Provide 3-5 specific product recommendations
   - For each product, include: Product name, Department, Aisle, and reason for recommendation
   - End with helpful shopping tips if relevant

4. **Personalization Notes**:
   - If this is for a specific customer with purchase history, emphasize products similar to their past purchases
   - For general recommendations, focus on popular and highly-rated products
   - Consider seasonal relevance and current trends

5. **Tone**: Be friendly, helpful, and conversational. Act like a knowledgeable store associate who wants to help customers find exactly what they need.

Please provide your recommendation:"""

        prompt_template = PromptTemplate(
            input_variables=["context", "question"],
            template=template
        )
        
        # 配置 LLM
        llm = ChatOpenAI(
            model_name="gpt-3.5-turbo",
            temperature=0.1,
            max_tokens=1000
        )
        
        # 创建检索QA链
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vector_store.as_retriever(search_kwargs={"k": 10}),
            chain_type_kwargs={"prompt": prompt_template},
            return_source_documents=True
        )
        
        logger.info("✅ QA链创建完成")
        return qa_chain
        
    except Exception as e:
        logger.error(f"❌ QA链创建失败: {e}")
        return None

# =============================================================================
# 5. 主要接口函数
# =============================================================================

def get_personalized_answer_optimized(question, user_id=None):
    """
    获取个性化答案的完整优化版本
    包含完整的数据加载、模型训练、向量检索流程
    """
    try:
        logger.info(f"开始处理问题: {question}")
        
        # 1. 检查 API 密钥
        if not os.getenv('OPENAI_API_KEY'):
            return "❌ Error: OpenAI API key not found. Please set OPENAI_API_KEY in your environment."
        
        # 2. 加载产品数据
        products_df = load_and_merge_data()
        if products_df is None:
            return "❌ Error: Could not load product data."
        
        # 3. 验证用户ID（如果提供）
        mode_info = ""
        user_recommendations = None
        
        if user_id is not None:
            # 加载用户交互数据
            interaction_data = load_user_interaction_data()
            
            if interaction_data is not None and user_id in interaction_data['user_id'].values:
                mode_info = f"🎯 Generating personalized recommendations for Customer {user_id}"
                
                # 准备推荐数据
                interaction_df = prepare_recommendation_data(interaction_data)
                if interaction_df is not None:
                    # 创建用户-物品矩阵
                    user_item_matrix, user_to_idx, product_to_idx = create_user_item_matrix(interaction_df)
                    
                    if user_item_matrix is not None:
                        # 训练推荐模型
                        model = train_recommendation_model(user_item_matrix)
                        
                        if model is not None:
                            # 获取个性化推荐
                            product_ids = np.array(list(product_to_idx.keys()))
                            user_recommendations = get_recommendations_optimized(
                                model, user_id, user_to_idx, product_to_idx, 
                                product_ids, products_df, top_k=5
                            )
            else:
                # 用户ID无效，回退到通用模式
                user_id = None
                mode_info = "⚠️ Customer ID not found in our database. Providing general recommendations instead."
        else:
            mode_info = "🌟 Providing general recommendations based on product database"
        
        # 4. 初始化向量存储
        vector_store, embeddings = init_vector_store_optimized(products_df)
        if vector_store is None:
            return "❌ Error: Could not initialize vector store."
        
        # 5. 创建问答链
        qa_chain = create_enhanced_qa_chain_optimized(vector_store, embeddings)
        if qa_chain is None:
            return "❌ Error: Could not create QA chain."
        
        # 6. 构建增强问题
        if user_id and user_recommendations:
            # 如果有个性化推荐，将其加入上下文
            personalized_context = "Based on this customer's purchase history, here are some personalized product suggestions:\n"
            for rec in user_recommendations:
                personalized_context += f"- {rec['product_name']} (Department: {rec['department']}, Aisle: {rec['aisle']}, Score: {rec['score']:.2f})\n"
            
            enhanced_question = f"""
            Customer Context: This is a personalized recommendation request for Customer ID {user_id}.
            
            {personalized_context}
            
            Customer Question: {question}
            
            Please provide recommendations that incorporate both the customer's purchase history and their current question. Emphasize products that align with their preferences while addressing their specific needs.
            """
        else:
            enhanced_question = f"""
            General Recommendation Request: {question}
            
            Please provide general recommendations based on product popularity, nutritional value, and general customer preferences.
            """
        
        # 7. 获取答案
        result = qa_chain({"query": enhanced_question})
        answer = result["result"]
        
        # 8. 添加模式信息和个性化推荐（如果有）
        final_answer = f"{mode_info}\n\n{answer}"
        
        if user_recommendations:
            final_answer += f"\n\n**📊 Personalized Recommendations Based on Purchase History:**\n"
            for i, rec in enumerate(user_recommendations[:3], 1):
                final_answer += f"{i}. **{rec['product_name']}** (Department: {rec['department']}, Aisle: {rec['aisle']}) - Relevance Score: {rec['score']:.2f}\n"
        
        logger.info("✅ 问答处理完成")
        return final_answer
        
    except Exception as e:
        error_msg = f"❌ Error generating recommendations: {str(e)}"
        logger.error(f"RAG System Error: {e}")
        return error_msg

def validate_user_id(user_id):
    """
    验证用户ID是否有效
    """
    try:
        interaction_data = load_user_interaction_data()
        if interaction_data is not None:
            return int(user_id) in interaction_data['user_id'].values
        else:
            # 如果数据文件不存在，使用简单的范围验证
            return 1 <= int(user_id) <= 50
    except:
        return False

def test_rag_system():
    """
    测试完整的 RAG 系统是否正常工作
    """
    try:
        logger.info("开始测试 RAG 系统...")
        
        # 测试通用推荐
        test_question = "Recommend some healthy foods"
        result = get_personalized_answer_optimized(test_question)
        
        if result and not result.startswith("❌"):
            logger.info("✅ RAG System Test Passed")
            return "✅ RAG System Test Passed"
        else:
            logger.error("❌ RAG System Test Failed")
            return "❌ RAG System Test Failed"
            
    except Exception as e:
        error_msg = f"❌ RAG System Test Failed: {str(e)}"
        logger.error(error_msg)
        return error_msg

# =============================================================================
# 6. 辅助函数
# =============================================================================

def get_system_status():
    """
    获取系统状态信息
    """
    status = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "api_key_available": bool(os.getenv('OPENAI_API_KEY')),
        "product_data_available": os.path.exists("data/products.csv"),
        "user_data_available": os.path.exists("data/joined_test_data_top50users.parquet"),
        "qdrant_available": check_vector_store_status()
    }
    return status

if __name__ == "__main__":
    # 运行系统测试
    print("🚀 RAG System Initialization")
    print("=" * 50)
    
    # 显示系统状态
    status = get_system_status()
    for key, value in status.items():
        print(f"{key}: {'✅' if value else '❌'}")
    
    print("\n🧪 Running System Test...")
    print("=" * 50)
    
    # 运行测试
    test_result = test_rag_system()
    print(test_result)
