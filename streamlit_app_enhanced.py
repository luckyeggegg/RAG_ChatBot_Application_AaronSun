import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import sys
import os
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# 添加当前目录到路径，以便导入我们的模块
sys.path.append('.')

# 导入 RAG 系统组件
try:
    from rag_system import (
        get_personalized_answer_optimized,
        validate_user_id,
        test_rag_system
    )
    RAG_AVAILABLE = True
except ImportError as e:
    st.error(f"Failed to import RAG components: {e}")
    RAG_AVAILABLE = False

# 初始化 session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'rag_system_loaded' not in st.session_state:
    st.session_state.rag_system_loaded = False

# 配置页面
st.set_page_config(
    page_title="🛒 Intelligent Product Recommendation System",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 主标题
st.title("🛒 RAG-based Intelligent Product Recommendation System")
st.markdown("---")

# 侧边栏配置
st.sidebar.header("⚙️ System Configuration")

# API 密钥输入 - 优先使用环境变量
api_key_from_env = os.getenv('OPENAI_API_KEY')
if api_key_from_env:
    st.sidebar.success("✅ OpenAI API Key loaded from environment")
    api_key = api_key_from_env
else:
    api_key = st.sidebar.text_input("OpenAI API Key", type="password", 
                                    help="Please enter your OpenAI API key or set OPENAI_API_KEY in .env file")

# RAG 系统状态
if RAG_AVAILABLE and api_key:
    st.sidebar.success("🤖 RAG System Available")
    # 添加测试按钮
    if st.sidebar.button("🧪 Test RAG System"):
        with st.spinner("Testing RAG system..."):
            try:
                test_result = test_rag_system()
                if "Passed" in test_result:
                    st.sidebar.success(test_result)
                else:
                    st.sidebar.error(test_result)
            except Exception as e:
                st.sidebar.error(f"Test failed: {e}")
else:
    st.sidebar.error("❌ RAG System Not Available")

st.sidebar.markdown("---")
st.sidebar.header("👤 Customer Information (Optional)")

# 用户ID输入（改进版本）
st.sidebar.markdown("💡 **Existing Customer Benefits**: Enter your Customer ID for personalized recommendations!")
user_id_input = st.sidebar.text_input(
    "Customer ID", 
    value="", 
    placeholder="e.g., 123456", 
    help="If you are an existing customer, enter your Customer ID for personalized recommendations based on purchase history"
)

# 处理用户ID输入
user_id = None
user_id_status = ""
valid_user_id = False

if user_id_input.strip():
    try:
        user_id = int(user_id_input.strip())
        # 验证用户ID是否存在于数据中
        if RAG_AVAILABLE:
            try:
                valid_user_id = validate_user_id(user_id)
                if valid_user_id:
                    user_id_status = f"✅ Valid Customer ID: {user_id}"
                else:
                    user_id_status = f"⚠️ Customer ID {user_id} not found - will use general recommendations"
                    user_id = None  # 设置为 None 以触发通用推荐模式
            except Exception as e:
                user_id_status = f"⚠️ Error validating Customer ID: {str(e)}"
                user_id = None
        else:
            user_id_status = f"⚠️ Cannot validate Customer ID - RAG system not available"
            user_id = None
    except ValueError:
        user_id_status = "⚠️ Invalid Customer ID format (please enter numbers)"

if user_id_status:
    st.sidebar.markdown(f"**Status**: {user_id_status}")

# 显示推荐模式
if user_id:
    st.sidebar.success("🎯 Personalized Recommendation Mode")
    st.sidebar.markdown("The system will provide personalized recommendations based on your purchase history")
else:
    st.sidebar.info("🌟 General Recommendation Mode")
    st.sidebar.markdown("The system will provide general recommendations based on product popularity and categories")

# 主界面布局
col1, col2 = st.columns([2, 1])

with col1:
    st.header("💬 Intelligent Q&A")
    
    # 显示当前模式
    if user_id:
        st.info(f"🎯 **Personalized Mode** - Exclusive recommendations for customer {user_id}")
    else:
        st.info("🌟 **General Mode** - General recommendations based on product data")
    
    # 问题输入
    question = st.text_area(
        "Please enter your question:", 
        placeholder="e.g., Recommend some healthy foods, What products are in the dairy eggs department?, What products are suitable for breakfast?",
        height=100
    )
    
    # 快速问题按钮
    st.markdown("**🚀 Quick Questions**:")
    col_q1, col_q2, col_q3 = st.columns(3)
    
    with col_q1:
        if st.button("Healthy Food Recommendations", use_container_width=True):
            question = "Recommend some healthy foods"
    
    with col_q2:
        if st.button("Breakfast Product Recommendations", use_container_width=True):
            question = "What products are suitable for breakfast?"
    
    with col_q3:
        if st.button("Popular Product Query", use_container_width=True):
            question = "Which products are most popular?"
    
    # Submit button
    if st.button("🔍 Get Recommendations", type="primary", use_container_width=True):
        if not api_key:
            st.error("⚠️ Please configure OpenAI API Key first (either in sidebar or .env file)")
        elif not RAG_AVAILABLE:
            st.error("❌ RAG system is not available. Please check the imports.")
        elif not question.strip():
            st.error("⚠️ Please enter your question")
        else:
            with st.spinner("🤖 AI is analyzing your question and generating recommendations..."):
                try:
                    # 设置环境变量中的 API 密钥
                    os.environ['OPENAI_API_KEY'] = api_key
                    
                    # 调用真实的 RAG 系统
                    answer = get_personalized_answer_optimized(question, user_id)
                    
                    # 显示答案
                    st.markdown("### 💡 AI Response")
                    st.markdown(answer)
                    
                    # 添加到历史记录
                    st.session_state.chat_history.append({
                        "question": question,
                        "answer": answer,
                        "user_id": user_id,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "mode": "Personalized" if user_id else "General"
                    })
                    
                    # 显示推荐模式信息
                    if user_id:
                        st.info(f"🎯 **Personalized recommendations** generated for Customer {user_id}")
                    else:
                        st.info("🌟 **General recommendations** based on product database")
                    
                except Exception as e:
                    st.error(f"❌ Error occurred while generating recommendations: {str(e)}")
                    st.error("Please check if all RAG components are properly loaded.")

with col2:
    st.header("📊 System Status")
    
    # System status indicators
    st.metric("Total Products", "5,264", "100%")
    st.metric("Registered Customers", "50", "Active")
    if user_id:
        st.metric("Recommendation Mode", "Personalized", "🎯")
    else:
        st.metric("Recommendation Mode", "General", "🌟")
    
    # RAG System Status
    if RAG_AVAILABLE:
        st.metric("RAG System", "Online", "🟢")
    else:
        st.metric("RAG System", "Offline", "🔴")
    
    st.markdown("---")
    
    st.header("🔥 Popular Products")
    
    # Simulated popular products list
    popular_products = pd.DataFrame({
        "Product Name": ["Banana", "Bag of Organic Bananas", "Organic Strawberries", "Organic Baby Spinach"],
        "Department": ["produce", "produce", "produce", "produce"],
        "Purchase Count": [156, 134, 98, 87]
    })
    
    st.dataframe(popular_products, use_container_width=True)
    
    # Customer data statistics
    if user_id:
        st.markdown("---")
        st.header("👤 Customer Information")
        st.markdown(f"""
        **Customer ID**: {user_id}  
        **Recommendations Available**: ✅  
        **Historical Data**: Based on purchase records  
        **Recommendation Accuracy**: Personalized
        """)
    
    # Chat History
    if st.session_state.chat_history:
        st.markdown("---")
        st.header("💬 Chat History")
        for i, chat in enumerate(reversed(st.session_state.chat_history[-3:])):  # Show last 3 chats
            with st.expander(f"Q{len(st.session_state.chat_history)-i}: {chat['question'][:50]}..."):
                st.markdown(f"**Question:** {chat['question']}")
                st.markdown(f"**Mode:** {chat['mode']}")
                st.markdown(f"**Time:** {chat['timestamp']}")
                if st.button(f"Clear History", key=f"clear_{i}"):
                    st.session_state.chat_history = []
                    st.rerun()

# Bottom information
st.markdown("---")
st.markdown("### ℹ️ System Information")

with st.expander("📖 Feature Introduction"):
    st.markdown("""
    **Main System Features:**
    
    1. **Intelligent Q&A**: Based on RAG technology, understands natural language questions and provides accurate answers
    2. **Personalized Recommendations**: Combines user purchase history to provide personalized product recommendations
    3. **General Recommendations**: Based on product popularity and categories, provides general recommendations for new users
    4. **Product Search**: Supports search by department, aisle, product name and other dimensions
    5. **Purchase Analysis**: Analyzes product popularity, repurchase rates and other metrics
    
    **Technology Stack:**
    - 🤖 LangChain + OpenAI GPT
    - 🔍 Qdrant Vector Database
    - 📊 Collaborative Filtering Recommendation Algorithm
    - 🎨 Streamlit Frontend Interface
    """)

with st.expander("🚀 Usage Guide"):
    st.markdown("""
    **Basic Usage:**
    1. **Configure API Key**: Enter your OpenAI API key in the sidebar
    2. **Choose Recommendation Mode**:
       - 🌟 **General Mode**: Don't enter Customer ID, get general recommendations based on product data
       - 🎯 **Personalized Mode**: Enter Customer ID, get personalized recommendations based on purchase history
    3. **Enter Question**: Input your question in the Q&A box or use quick question buttons
    4. **View Results**: The system will return relevant product recommendations and detailed explanations
    
    **Customer ID Function:**
    - Existing customers can enter their correct Customer ID to get personalized recommendations
    - Customer ID must be in numeric format (e.g., 123456)
    - The system will validate the Customer ID's validity
    - Invalid or non-existent Customer IDs will automatically switch to general recommendation mode
    
    **Example Questions:**
    - "Recommend some healthy foods"
    - "What products are in the dairy eggs department?"
    - "Which products have the highest repurchase rates?"
    - "What products are suitable for breakfast?"
    """)

# Runtime information
st.sidebar.markdown("---")
st.sidebar.markdown("### 📈 Runtime Status")
st.sidebar.success("🟢 System running normally")
st.sidebar.info(f"🕐 Current time: {datetime.now().strftime('%H:%M:%S')}")

# Customer ID help information
if not user_id_input.strip():
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 💡 Customer ID Information")
    st.sidebar.markdown("""
    **How to get personalized recommendations?**
    1. Enter your Customer ID above
    2. Customer ID must be numeric (e.g., 123456)
    3. The system will validate ID validity
    4. Valid IDs will enable personalized recommendation mode
    
    **Currently available Customer ID range**:
    50 customers based on historical purchase data
    """)
