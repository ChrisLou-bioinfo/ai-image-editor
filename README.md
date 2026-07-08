# AI 图片编辑

本地运行的网页版 AI 图片编辑工具。支持**图生图修改**、**纯文生图**、**选区编辑**、**多参考图**、**画布标注**、**迭代生成**。

后端是单文件 Flask，前端是单页 HTML，**API key 只存在浏览器 localStorage**，服务端无状态、不存任何密钥。

## 支持的模型

| 模型 | Provider | 选区编辑方式 | 网络环境 |
|------|----------|---------------|----------|
| **gpt-image-2** (OpenAI 旗舰) | CometAPI | 原生 mask | 国际 |
| gpt-image-1 | CometAPI | 原生 mask | 国际 |
| gemini-3-pro-image | CometAPI | 前端硬合成 | 国际 |
| **doubao-seedream-5.0** (最新) | 火山方舟 | 前端硬合成 | **国内可用** |
| doubao-seedream-4.5 | 火山方舟 | 前端硬合成 | 国内可用 |
| doubao-seedream-4.0 | 火山方舟 | 前端硬合成 | 国内可用 |

按需配置任意一个或两个 provider 的 key，模型下拉会自动启用对应选项。

## 功能特性

- **图生图修改**：上传图片 + 自然语言指令 → AI 应用修改
- **纯文生图**：不传图直接生成（科学插图、海报等）
- **选区编辑**：框选图像局部，仅修改选区内（gpt-image-2 用原生 mask，精度高）
- **多参考图**：最多 4 张，在 prompt 里用"参考图1/2/3"引用
- **画布标注**：画笔 / 矩形 / 箭头 / 文字 4 种工具，Pointer Events 统一鼠标+触摸+触控笔
- **迭代生成**：上一轮结果一键作为下一轮输入
- **撤销栈**：标注非破坏性，支持撤销/清除
- **分辨率选择**：1K / 2K / 4K（gpt-image-2 上限 1536，Seedream 原生 4K）
- **prompt 智能优化**：自动翻译为英文 + 加入上下文 hint（图生图模式、选区、参考图）
- **SSE 流式反馈**：实时显示状态 + 完整优化后的 prompt

## 快速开始

### 1. 安装

```bash
git clone <your-repo-url>
cd ai-image-editor
pip install -r requirements.txt
```

> Pillow 是可选的，仅在模型返回 URL 时用于服务端转 PNG；不装也能用。

### 2. 获取 API key

至少需要一个 provider 的 key：

- **CometAPI**（聚合平台，一个 key 用 gpt-image / gemini / deepseek）：
  - 注册 https://www.cometapi.com/
  - 控制台获取 `sk-xxx...` 格式的 key
- **火山方舟**（豆包 Seedream，国内首选）：
  - 注册 https://www.volcengine.com/product/ark
  - 创建 API Key，并在「在线推理」开通至少一个 doubao-seedream 模型

### 3. 运行

```bash
python app.py
```

浏览器自动打开 `http://localhost:5002`。首次进入点右上角 **⚙ 设置** 粘贴 key，点「测试」验证，保存后即可使用。

## 工作原理

```
浏览器 (localStorage)
  ├── CometAPI Key ─┐
  └── 火山引擎 Key ─┤
                    │ X-Cometapi-Key / X-Volc-Key (header)
                    ▼
                Flask 服务 (无状态)
                    │
        ┌───────────┼───────────┐
        ▼           ▼           ▼
   gpt-image-2  gemini-3    Seedream
   (CometAPI)   (CometAPI)  (火山方舟)
```

**模型路由**（按模型名前缀分发）：
- `gpt-image-*` → CometAPI `/v1/images/edits` 或 `/v1/images/generations`
- `gemini-*` → CometAPI `/v1beta/.../generateContent`
- `doubao-*` / `seedream-*` → 火山方舟 `/api/v3/images/generations`

**选区编辑**：
- gpt-image-2 路径：前端生成 RGBA mask PNG（透明=可编辑），通过 multipart 发送，**模型原生尊重 mask 边界**
- 其他路径：通过 prompt 提示 + 前端硬合成（取生成图选区部分覆盖原图）兜底

## 文件结构

```
.
├── app.py                # 单文件 Flask 后端 (~530 行)
├── templates/
│   └── index.html        # 单页前端 (~1300 行，CSS+JS 内嵌)
├── requirements.txt
├── LICENSE               # MIT
└── README.md
```

## 限制

- 单用户本地工具，无鉴权 / 持久化 / 多租户
- 浏览器刷新即清空状态（结果只在浏览器内存中，点"下载"主动保存）
- 没有 HTTPS（localhost 不需要）
- 标注是栅格化绘制，不支持矢量编辑

## 依赖

- Flask
- requests
- Pillow（可选）

## License

[MIT](LICENSE)
