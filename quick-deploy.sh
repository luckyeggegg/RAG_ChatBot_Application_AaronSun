#!/bin/bash
# quick-deploy.sh - RAG 应用一键部署脚本

echo "🚀 RAG 应用一键部署"
echo "==================="

# 检查Docker
if ! command -v docker &> /dev/null; then
    echo "❌ Docker 未安装！"
    echo "安装命令: curl -fsSL https://get.docker.com -o get-docker.sh && sudo sh get-docker.sh"
    exit 1
fi

# 检查必需文件
required_files=("Dockerfile" "docker-compose.yml" "streamlit_app_enhanced.py" "rag_system.py" "requirements.txt" "data/products.csv")

echo "📋 检查文件..."
for file in "${required_files[@]}"; do
    if [ ! -f "$file" ]; then
        echo "❌ 缺少文件: $file"
        exit 1
    fi
done

# 检查 .env 文件
if [ ! -f ".env" ]; then
    echo "⚠️  未找到 .env 文件"
    read -p "请输入 OpenAI API key: " api_key
    [ -z "$api_key" ] && echo "❌ API key 不能为空！" && exit 1
    echo "OPENAI_API_KEY=$api_key" > .env
    echo "✅ .env 文件已创建"
fi

# 清理现有容器
echo "🛑 清理现有服务..."
docker stop streamlit_app qdrant 2>/dev/null || true
docker rm streamlit_app qdrant 2>/dev/null || true

# 创建数据目录
mkdir -p qdrant_data

# 构建并启动
echo "🐳 构建并启动服务..."
docker build -t rag-streamlit-app . || { echo "❌ 构建失败！"; exit 1; }

echo "🚀 启动 Qdrant..."
docker run -d --name qdrant -p 6333:6333 -v $(pwd)/qdrant_data:/qdrant/storage qdrant/qdrant:latest

echo "⏳ 等待 Qdrant 启动..."
sleep 10

echo "🚀 启动 Streamlit..."
docker run -d --name streamlit_app -p 8501:8501 --link qdrant:qdrant \
    -e QDRANT_HOST=qdrant -e QDRANT_PORT=6333 --env-file .env rag-streamlit-app

echo "⏳ 等待应用启动..."
sleep 15

# 验证
if docker ps | grep -q "streamlit_app\|qdrant"; then
    echo ""
    echo "🎉 部署成功！"
    echo "📊 应用地址: http://localhost:8501"
    echo "🔍 管理界面: http://localhost:6333/dashboard"
    echo ""
    echo "📝 查看日志: docker logs streamlit_app"
    echo "🛑 停止服务: docker stop streamlit_app qdrant"
else
    echo "❌ 部署失败，检查日志:"
    docker logs streamlit_app 2>/dev/null || echo "Streamlit 未启动"
    docker logs qdrant 2>/dev/null || echo "Qdrant 未启动"
    exit 1
fi
