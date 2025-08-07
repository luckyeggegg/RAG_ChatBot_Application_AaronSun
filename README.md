# � RAG Product Recommendation System

一个基于检索增强生成（RAG）技术的智能产品推荐系统，结合协同过滤和向量检索，提供个性化的产品推荐服务。

## ✨ 主要特性

- 🤖 **智能问答**: 基于 OpenAI GPT-3.5-turbo 的自然语言处理
- 🔍 **向量检索**: 使用 Qdrant 向量数据库进行语义搜索
- 👥 **协同过滤**: 基于用户购买历史的个性化推荐
- 🎯 **双模式推荐**: 通用推荐 + 个性化推荐
- 🌐 **Web 界面**: 基于 Streamlit 的友好用户界面
- 🐳 **容器化部署**: 完整的 Docker 解决方案

## 🚀 快速开始

### 环境配置
```bash
# 克隆仓库
git clone https://github.com/your-username/rag-product-recommendation.git
cd rag-product-recommendation

# 配置环境变量
cp .env.example .env
# 编辑 .env 文件，添加你的 OpenAI API key
```

## 📋 系统要求
- Docker Engine 20.10+
- 至少 4GB 可用内存
- 至少 2GB 可用磁盘空间

## 🚀 快速启动

### 方法1：一键部署（推荐）
```bash
# 使用快速部署脚本
chmod +x quick-deploy.sh
./quick-deploy.sh
```

### 方法2：Docker Compose
```bash
# 确保 .env 文件包含你的 OpenAI API key
echo "OPENAI_API_KEY=your_api_key_here" > .env

# 构建并启动所有服务
docker compose up --build -d
```

### 方法3：手动启动
```bash
# 构建镜像
docker build -t rag-streamlit-app .

# 启动 Qdrant
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant:latest

# 启动 Streamlit 应用
docker run -d --name streamlit_app -p 8501:8501 \
    --link qdrant:qdrant \
    -e QDRANT_HOST=qdrant \
    -e QDRANT_PORT=6333 \
    --env-file .env \
    rag-streamlit-app
```

## 🌐 访问应用
- **Streamlit RAG 应用**: http://localhost:8501
- **Qdrant 管理界面**: http://localhost:6333/dashboard

## 🔧 管理命令

### 查看服务状态
```bash
docker ps
docker compose logs streamlit_app
docker compose logs qdrant
```

### 停止和清理
```bash
# 停止服务
docker compose down

# 完全清理（包括数据）
docker compose down -v
docker system prune -f
```

## 📁 新机器部署完整指南

### 🎯 新机器部署步骤（4 步完成）

#### 步骤1: 准备文件
将以下所有文件上传到新机器的同一个工作目录：

**🔧 Docker 配置文件**
- `Dockerfile` - 应用容器构建
- `docker-compose.yml` - 服务编排  
- `docker-entrypoint.sh` - 容器启动脚本
- `.dockerignore` - 构建优化

**🐍 应用代码文件**
- `streamlit_app_enhanced.py` - 前端应用
- `rag_system.py` - 后端系统
- `requirements.txt` - Python 依赖

**📊 数据文件目录**
- `data/aisles.csv`
- `data/departments.csv` 
- `data/products.csv`
- `data/joined_test_data_top50users.parquet`
- `data/joined_test_data.parquet`

**⚙️ 部署脚本**
- `quick-deploy.sh` - 一键部署脚本

#### 步骤2: 安装 Docker
```bash
# 安装 Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh

# 验证安装
docker --version
```

#### 步骤3: 配置环境
```bash
# 创建环境变量文件（替换为你的实际 API key）
echo "OPENAI_API_KEY=sk-proj-your_actual_api_key_here" > .env
```

#### 步骤4: 一键部署
```bash
# 使脚本可执行并运行
chmod +x quick-deploy.sh
./quick-deploy.sh
```

### ✅ 部署完成验证
部署成功后，访问以下地址：
- **RAG 应用**: http://localhost:8501
- **Qdrant 管理**: http://localhost:6333/dashboard

### 📦 文件结构检查
确保新机器上的目录结构如下：
```
your-project-folder/
├── Dockerfile
├── docker-compose.yml
├── docker-entrypoint.sh
├── .dockerignore
├── streamlit_app_enhanced.py
├── rag_system.py
├── requirements.txt
├── quick-deploy.sh
├── .env
└── data/
    ├── aisles.csv
    ├── departments.csv
    ├── products.csv
    ├── joined_test_data_top50users.parquet
    └── joined_test_data.parquet
```

## 🛠️ 故障排除

### 常见问题
1. **端口冲突**: 确保 8501 和 6333 端口未被占用
2. **内存不足**: 增加 Docker 内存限制  
3. **API 错误**: 验证 OpenAI API key 有效性
4. **构建失败**: 检查网络连接和文件完整性

### 健康检查
```bash
# 检查应用状态
curl -f http://localhost:8501/_stcore/health
curl -f http://localhost:6333/

# 查看详细日志
docker logs streamlit_app
docker logs qdrant
```

## ⚠️ 重要提示
1. 首次启动需要几分钟初始化向量数据库
2. 确保 `.env` 文件包含有效的 OpenAI API key
3. 数据文件必须完整，特别是 `data/` 目录
4. 生产环境建议使用外部 Qdrant 集群
