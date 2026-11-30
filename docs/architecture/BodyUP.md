# BodyUP V1 工程地图

本仓库的可执行链路覆盖心血管风险评分、干预建议、个体预测、群体归因与报告验签。五月的 V1 实施说明和工程日记记录了当时的选择，V2 文档记录后续设想。模型工件、生产配置、数据库和用户设备均由部署环境提供。与 Android 工程的继承关系见同目录的 workspace.md。

## 依赖与数据流

```mermaid
flowchart LR
    Edge["端上调度 DreamScheduler"] --> Features["特征提取与 AES-GCM 健康记忆"]
    Features --> Sanitized["HealthDesensitizer"]
    Sanitized --> Client["BodyUPClient / 调用方"]
    Client --> HTTP["FastAPI 患者、医生、管理员及推理接口"]
    Browser["管理员浏览器"] --> HTTP
    HTTP --> Templates["Jinja 模板"]
    HTTP --> Repos["User / Health / Notification / Config Repository"]
    Repos --> SQL["SQLAlchemy / SQLite"]
    HTTP --> Engine["评分、处方、预测、归因与签名引擎"]
    Engine --> LLM["配置选择的 LLM 服务"]
    Engine --> Model["部署提供的 CatBoost 工件"]
    Engine --> Schema["CVD-16 输入契约"]
    ETL["数据源适配器"] --> Schema
```

箭头包含导入或运行时调用。端上调度与 HTTP 客户端分别可独立使用，调用方负责把脱敏产物交给客户端。运行时 Python 模块的静态依赖图由 tests/test_architecture.py 从实际源码构建，包括函数内导入和相对导入。测试对内部图做拓扑排序，动态加载的模型和供应商通过各自契约验证。

| 业务或状态 | 权威位置与公开接口 | 修改边界 |
| --- | --- | --- |
| 进程配置 | bodyup_cloud/config/settings.py 的 Settings 读取环境与 .env | 配置只放示例占位值。生产模型路径、管理凭据、签名密钥由运行环境提供 |
| 启动与服务状态 | app/main.py 的 lifespan 完成建表、首位管理员、密钥准备和服务装配，app/dependencies.py 装载评分注册表、处方器和签名器 | 正常请求读取本次服务生命周期状态。关闭 ASGI lifespan 的部署可以按应用惰性加载评分器 |
| HTTP 契约 | app/routers 下的 auth_router、patient、doctor、admin、inference、attribution、verification 拥有路由，db/schemas.py 拥有已声明的 Pydantic 请求和响应类型 | Bearer 面向 API 客户端，管理员浏览器使用 HttpOnly Cookie，验签有独立的公开路由。OpenAPI 由同一个 ASGI 入口生成 |
| 身份 | app/auth.py 校验签名、JWT 主体与账户启用状态，角色来自 users 表 | 两种传输共用账户解析。现有路由决定角色限制、401、403 或登录重定向 |
| 浏览器界面 | templates/base.html 的导航和布局，页面模板输出后台视图，admin.py 绑定数据 | 后台依赖外部 Tailwind CDN。static/style.css 是可访问的静态资源，模板和静态文件随 wheel 发布 |
| 持久化 | db/models.py 声明用户和医患关系、健康记录、观测值、风险历史、脱敏上传、通知、内容和配置。db/database.py 提供会话，db/repository.py 持有查询 | 普通写入由请求会话收尾，部分写端点在响应前显式提交。筛选、排序和条数截断属于数据仓库 |
| 模型契约 | config/cvd_features.json 与 bodyup_cloud.cvd 定义 V2 工件的列序、类别特征和风险级别。模型注册表按名称持有已加载的评分器 | score、反事实干预归因、数据集适配共用定义。SDK 发布副本和历史训练脚本列序由契约测试核对 |
| 医学推理 | engine/risk_scorer、individual_prediction、intervention_attributor、group_attribution 分别输出评分、个人轨迹、两时点反事实和群体归因 | 这些问题的输入、假设和消费者各异。修改统计逻辑需要代表性数据和临床验收 |
| 处方与报告 | engine/prescription_generator 使用 llm_provider 的 generate 接口，engine/report_signer 实现 Ed25519 签名和校验 | 供应商差异由 provider 适配。管理端保存的 LLM 配置与进程启动配置的关系见任务池 |
| 端侧 | bodyup_edge_sdk/core 的 memory_manager 拥有本机密文和 schema_version，feature_extractor 提取窗口特征，desensitizer 生成上传结构，dream_scheduler 协调运行 | network/api_client.py 拥有设备标识、内存令牌和 HTTP 操作。边缘模块通过 HTTP 与云端协作 |
| 数据源与实验 | data_sources 提供 NHANES、CHARLS、MIMIC-IV 适配器和 DataSourceRegistry。train 下各版脚本生成有版本和本地数据依赖的研究工件 | 线上运行时代码独立于训练脚本。历史版本和数据重现入口保留原名 |
| 错误与观测 | app/main.py 有请求计时、统一 500 和日志。无已配置模型或 LLM 的推理路由返回 503，SDK 使用 HTTP 状态传播失败 | 上传、报警和注册涉及写入。引入重试前先约定幂等键和保留期 |
| 工具链 | requirements/runtime.txt、dev.txt、train.txt 各自拥有对应依赖集。pyproject.toml 声明打包、Python 版本和 pytest 入口 | requirements.txt 保留从任意目录安装运行及测试依赖的用法。CI 执行 pytest 并在仓库外读取安装后的包 |

## 工程决策

| 决策 | 选择与理由 | 行为证据 |
| --- | --- | --- |
| ADR-01 身份解析 | 将令牌签名、主体转换和启用账户查询合在一个函数内。复制解析让 Cookie 和 Bearer 需要同步修改，合并传输又会抹掉浏览器重定向契约 | tests/test_http_contracts.py 经过完整的注册、登录、鉴权和角色依赖 |
| ADR-02 数据访问 | 复用 HealthRepository 和 NotificationRepository，迁入两个散落的患者查询。通知查询允许调用方显式选类型。加密工具归属配置，数据库无需依赖 HTTP 包 | 同一数据集的病人隔离、时间倒序、过滤后截断和旧 JSON 字段有 HTTP 测试；AST 约束覆盖运行时代码 |
| ADR-03 发布输入 | 将依赖组抽成 setuptools 和 pip 都能读取的文件；保留 requirements.txt 的相对包含机制。直接使用本地项目路径会受安装命令当前目录影响 | 安装前后比对 wheel 元数据；CI 从安装目录加载 OpenAPI、模板和随包资源 |
| ADR-04 生命周期 | 使用 Starlette 原生 lifespan 状态，将模型、签名器和处方器一次性交给请求。四个进程全局变量会在配置切换后保留前一个应用的对象 | tests/test_runtime_lifecycle.py 在重叠的两个生命周期中切换可用配置 |
| ADR-05 训练与推理 | 版本化源契约驱动共用列序和风险级别，历史训练文件、CLI 和边端发布位置有调用意义，作为可验证的独立产物保留 | tests/test_cvd_contract.py 核对 JSON、DataFrame、训练列序与阈值，具体变更见提交历史 |

## 验证入口

在仓库根运行 `python -m pytest -q`。HTTP 测试使用临时 SQLite 和构造数据。CI 在安装后切换到仓库外执行资源检查，避免源码路径遮蔽缺失文件。train/test_* 是单独的训练或端到端实验，所需重现条件有本地数据和模型权重。当前自动化结果覆盖的是合约、合成数据与本地执行路径，真实人群有效性、第三方 LLM、实际部署和保险方验签仍需要独立的环境验收。
