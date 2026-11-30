# ReHealth 工作区架构与改动入口

2026-11-28 的本地基线有三个独立仓库。工作区根目录存放资料、文稿构建工具及输出。以下依赖以 Git 祖先、实际 Python 导入、HTTP 路由装配、资源挂载和前端入口为依据。

| 仓库、基线、跟踪文件数 | 业务和交付边界 | 从哪里开始修改 |
| --- | --- | --- |
| Project · `66fe352` · 119 | BodyUP 云端服务、设备 Python SDK、数据源和模型训练 | 云端从 `bodyup_cloud/app/main.py` 装配；模型输入和评分分级在 `bodyup_cloud/cvd.py`，特征清单、类型和范围由 `bodyup_cloud/config/cvd_features.json` 定义。设备数据从 SDK 经 HTTP 上传。 |
| rehealth-android · `671217f` · 452 | HealthAgent 模拟、PIAS 两个 HTTP 版本与保险路由、Vue 风险看板，以及合入的 BodyUP | PIAS 从 `api/main.py` 装配，模拟入口为 `simulate.py` 和 `healthagent/run.py`，看板入口为 `frontend/src/main.js`。本地基线已经包含一项尚未推送的提交。 |
| RehealthCore_website · `f1e4c7e` · 137 | 医疗、保险、企业、药企网站，静态前端和 FastAPI BFF | 站点根为 `frontend/`，后端从 `backend/api/main.py` 装配，Jeecg 客户端与会话管理联接外部系统。本地基线已包含两项尚未推送的提交。 |

~~~mermaid
flowchart LR
  edge["设备提取、脱敏、本地记忆"] -->|HTTP| cloud["BodyUP FastAPI + 管理页"]
  cloud --> repo["Repository / SQLAlchemy"]
  cloud --> engine["BodyUP 评分、预测、签名"]
  training["数据源 / 版本化训练"] --> artifacts["发布模型及特征顺序"]
  artifacts --> engine
  agent["HealthAgent CLI / DeerFlow / PIAS API"] -->|V1 评分与归因| engine
  agent --> patients["患者 SQLite / 进程内模拟状态"]
  dash["Vue 区县看板"] --> geo["随包地图与区域数据"]
  pages["官网多角色静态页面"] --> bff["网站 FastAPI"]
  bff --> session["Redis 会话"]
  bff --> jeecg["外部 JeecgBoot / 业务数据库"]
  bff --> webmodel["网站版本化模型、PSM 与报告渲染"]
~~~

## 跨仓所有权决策

`66fe352` 是 `671217f` 的 Git 祖先。逐个比较同路径 Git blob，Project 的 119 个文件在下游全部存在，其中 116 个完全相同。三个例外为 `.env.example`、`.gitignore` 和 `requirements.txt`。下游继承的是同一段历史。BodyUP 的代码、训练树和包元数据在 Project 修改、测试、提交后合入下游。下游自己的客户端安装入口、地图资产、PIAS 响应和模拟配置由下游负责。

评估过提取远程包、将三个仓库拼成单仓、继续分别修改副本，以及沿既有 Git 祖先关系合并。当前没有独立 BodyUP 制品发布服务或跨仓部署的版本承诺，沿祖先合并能保留现有离线检出、导入和构建入口。下游记录已集成的上游 revision 并自动检查共享目录和契约测试。未来是否发布独立 SDK 由其版本和安装契约决定。

## 数据与契约边界

| 概念 | 所有者和迁移规则 |
| --- | --- |
| 患者身份和持久状态 | BodyUP 的 SQLAlchemy 账号/设备、HealthAgent 的患者 SQLite，以及网站 Jeecg 租户与 Redis 会话是三个独立的身份域。跨系统映射需要明示协议。 |
| CVD-16 模型输入 | BodyUP JSON 和 Python 适配负责输入顺序、分类转换。设备 SDK 随包保留 JSON 资源，测试比对发布副本。V2 独立训练脚本的特征顺序受同一契约测试约束。网站加载自己模型制品的特征顺序。 |
| 评分、预测、归因 | 下游 V1 复用 BodyUP 的个人预测、群体估计和模型注册。HealthAgent 容许解释器缺失时返回预测，BodyUP 的评分器要求解释可用。基础版、增强版及 Jeecg v2 共用确定性匹配步骤，各自负责统计配置、报告字段和错误格式。 |
| 健康与保险状态 | 模型概率、预测趋势、归因结果、保险测算和网页演示数据分别由各自契约负责。跨版本结果存在不同分母、阈值、措辞和数据承诺，变更需提供版本化样本。 |
| 凭据、缓存和重试 | BodyUP 在应用生命周期装配依赖；HealthAgent 按模拟调用建立模型客户端；网站通过 Redis 会话和按凭据类型区分的 Jeecg 客户端访问业务。修改重试前必须考虑写操作的上游幂等性。 |
| 设计和运行时 | BodyUP 后台使用 Jinja；PIAS 看板使用 Vue/ECharts；官网提供 Nginx 或本地 FastAPI 托管的 HTML/JS。组件及样式在实际部署目录维护。 |

三仓各自的架构图、状态所有权、已完成批次、验证和任务池在各仓的 `docs/architecture/`。并行任务按上表的运行入口或业务域认领。涉及共享 CVD、设备上报格式、PIAS 响应或网站租户权限时，把其调用方契约纳入同一批提交和验证。

## 待确认

- 模型分级、设备标签的历史编码、时间序列顺序、保险结算规则及模拟数据能否用于真实输出，需要产品或模型负责人确认预期样本。保留当前可观察数值并记录所在路径。
- 真实设备、临床数据、线上模型服务、Jeecg 租户和生产 Redis 的整体验收需要对应部署环境。本轮使用本地合成数据、测试账户替身和离线资源。
- 独立包发布、保单与同意记录持久化、跨系统身份合并均涉及部署或数据迁移。现有工作树可按提交审阅、回滚或单独合入。
