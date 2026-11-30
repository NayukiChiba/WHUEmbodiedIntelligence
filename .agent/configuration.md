# 配置管理

## 目录和加载入口

```text
configs/
├── __init__.py     # 公共入口，加载、合并、校验并导出完整配置
├── app.yaml        # 应用参数、功能开关、服务参数
└── paths.yaml      # 数据目录、输入文件、缓存和输出路径
```

- 根目录的 `configs/` 集中维护所有可调的运行参数，包含默认值、端口、超时、重试、并发数、功能开关和路径。代码通过配置对象获取这些值。领域不变量和协议定义保留在负责它们的模块。
- `configs/__init__.py` 是统一入口。由此入口读取配置文件、应用覆盖值、校验类型和取值、解析路径，并通过 `get_settings()` 暴露包含所有配置分组的配置快照。项目支持热重载时，同时暴露 `reload_settings()`。加载细节可放在 `configs/` 内的私有模块。
- 配置覆盖顺序采用「配置文件默认值 → 环境变量 → 显式启动参数」，后者覆盖前者。需要环境变量时，配置文档应列明变量名及其对应的配置键。凭据由环境变量或项目指定的机密来源提供。
- 配置文件中的相对数据路径以仓库根目录为基准。例如，从 `configs/__init__.py` 可用 `Path(__file__).resolve().parent.parent` 获取本地仓库根目录。独立部署时，由启动环境指定配置文件位置和相对数据路径基准，并随部署提供对应文件。

## 配置示例

`configs/app.yaml`

```yaml
http:
  host: "127.0.0.1"
  port: 8000
outbound:
  request_timeout_seconds: 5
  max_retries: 2
features:
  enable_record_export: false
```

`configs/paths.yaml`

```yaml
data_dir: "var/data"
cache_dir: "var/cache"
export_dir: "var/exports"
```

加载时检查 `http.port` 的端口范围、`outbound.request_timeout_seconds` 是否大于零、`outbound.max_retries` 是否为非负整数，以及开关字段是否为布尔值。路径字段统一解析为 `Path`。例如，环境变量 `RECORD_SERVICE_HTTP_PORT=9000` 可以覆盖 `http.port`，相同字段的显式启动参数优先级更高。

## API 层如何使用配置

API 层从 `configs` 导入入口，并把当前操作需要的值传给用例或基础设施。以下示例位于 `src/record_service/api/_wiring.py`，假设上游客户端的超时和重试参数支持热重载。

```python
from configs import get_settings

from record_service.infrastructure.upstream_client import UpstreamClient


def create_upstream_client() -> UpstreamClient:
    """按当前配置构建一次操作所需的上游客户端。"""
    settings = get_settings()
    return UpstreamClient(
        timeout_seconds=settings.app.outbound.request_timeout_seconds,
        max_retries=settings.app.outbound.max_retries,
    )
```

## 热重载

1. 启动时加载并校验完整配置，生成只读快照。所有配置分组在同一快照中可读，例如 `settings.app.http`、`settings.app.features` 和 `settings.paths`。
2. 收到重载信号后，由 `reload_settings()` 重新读取、合并和校验所有配置文件，再原子替换当前快照。校验失败时保留上一版，并报告出错的配置键。
3. 处理每次请求或任务时读取一次快照，本次操作始终沿用该快照。这样，修改请求超时后，新操作可读取新值，正在处理的操作仍用原值。
4. 文档逐项注明哪些配置支持热重载。监听地址、端口和创建后长期复用的资源通常需要重启或受控重建。运行中发现这类键变化时，重载应提示需要重启，并继续使用原配置。
