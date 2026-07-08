#!/usr/bin/env python3
"""
AI 图片编辑 - Public 版
======================
支持多家图像生成模型，API key 由前端 localStorage 通过 HTTP header 传入。

模型路由：
  gpt-image-2 / gpt-image-1     → CometAPI OpenAI 兼容 (/v1/images/edits|generations)
  gemini-3-pro-image            → CometAPI Gemini 原生 (v1beta generateContent)
  doubao-seedream-4-0-250828 等 → 火山方舟 (ark.cn-beijing.volces.com，国内可用)

依赖:
    pip install flask requests
用法:
    python app.py
    浏览器自动打开 http://localhost:5002
"""

import os
import json
import base64
import re
import io
import requests

from flask import Flask, render_template, request, jsonify, Response

# PIL 可选：有则用（标准化为 PNG），无则透传 base64 + 上游 mime
try:
    from PIL import Image
    _PIL_AVAILABLE = True
except ImportError:
    _PIL_AVAILABLE = False

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 20 * 1024 * 1024  # 20MB

# === 端点常量（不含 key，key 由请求 header 传入） ===
COMETAPI_BASE = "https://api.cometapi.com"
CHAT_ENDPOINT = f"{COMETAPI_BASE}/v1/chat/completions"
GEMINI_IMAGE_ENDPOINT = f"{COMETAPI_BASE}/v1beta/models/gemini-3-pro-image:generateContent"
OPENAI_GENERATIONS_ENDPOINT = f"{COMETAPI_BASE}/v1/images/generations"
OPENAI_EDITS_ENDPOINT = f"{COMETAPI_BASE}/v1/images/edits"

VOLC_BASE = "https://ark.cn-beijing.volces.com/api/v3"
VOLC_IMAGE_ENDPOINT = f"{VOLC_BASE}/images/generations"
VOLC_CHAT_ENDPOINT = f"{VOLC_BASE}/chat/completions"  # 用于 key 测试

# 提示词优化默认走 CometAPI 的 deepseek-v4-pro
# WHY: 火山引擎也有 doubao-seedream-4-0 内置 optimize_prompt_options，
# 但用户可能只配了火山 key 没配 CometAPI；那时跳过我们的优化步，让 Seedream 自己优化。
PROMPT_MODEL = "deepseek-v4-pro"
PROMPT_TIMEOUT = 60
IMAGE_TIMEOUT = 180

# 模型注册表：name → {provider, requires_cometapi, requires_volc}
# 前端按 localStorage 里有哪些 key 来决定哪些可选
IMAGE_MODELS = {
    "gpt-image-2":              {"provider": "cometapi", "label": "GPT Image 2 (OpenAI 旗舰)"},
    "gpt-image-1":              {"provider": "cometapi", "label": "GPT Image 1"},
    "gemini-3-pro-image":       {"provider": "cometapi", "label": "Gemini 3 Pro Image"},
    "doubao-seedream-4-0-250828": {"provider": "volc", "label": "豆包 Seedream 4.0 (国内)"},
    "doubao-seedream-4-5-251128": {"provider": "volc", "label": "豆包 Seedream 4.5 (国内)"},
    "doubao-seedream-5-0-260128": {"provider": "volc", "label": "豆包 Seedream 5.0 (国内, 最新)"},
}


def sse(obj):
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


# ===== Key 读取 helper =====
def get_cometapi_key():
    """从请求 header 读 CometAPI key；缺失返回 None。"""
    return (request.headers.get('X-Cometapi-Key') or '').strip() or None


def get_volc_key():
    """从请求 header 读火山引擎 key；缺失返回 None。"""
    return (request.headers.get('X-Volc-Key') or '').strip() or None


# ===== Prompt 优化 =====
def optimize_prompt(prompt, num_references=0, has_selection=False,
                    has_main_image=False, cometapi_key=None):
    """用 deepseek-v4-pro (CometAPI) 优化并翻译为英文 prompt。
    cometapi_key 缺失时抛 RuntimeError，调用方决定是否降级。"""
    if not cometapi_key:
        raise RuntimeError("未配置 CometAPI key，跳过 prompt 优化")

    hint = ""
    if has_main_image:
        hint += (
            "\nCRITICAL: This is an IMAGE-TO-IMAGE modification task. "
            "The user has provided an input image and wants it MODIFIED "
            "according to their instructions. Your optimized prompt MUST "
            "clearly state what specific changes to apply to the input image. "
            "Use imperative phrasing like 'Modify the input image: <changes>'. "
            "Preserve ALL elements the user did not ask to change.\n"
        )
    if num_references > 0:
        hint += (f"\nNote: {num_references} reference image(s) will be provided. "
                 f"When the user mentions 参考图1/参考图2/reference image N, "
                 f"they mean the N-th reference image.\n")
    if has_selection:
        hint += ("\nNote: A region is marked for modification. The user wants only "
                 "the content INSIDE that region to be modified; keep everything "
                 "outside unchanged.\n")
        if num_references > 0:
            hint += ("\nCRITICAL: A reference image has been pasted into the marked "
                     "region. Blend its edges with surrounding background; keep its "
                     "content visible. Do NOT replace or redraw it.\n")

    body = {
        "model": PROMPT_MODEL,
        "messages": [{
            "role": "user",
            "content": (
                "Optimize the following prompt for image generation. "
                "Translate to English if not already."
                + hint +
                "\nOutput must be only the optimized prompt.\n\n"
                f"Prompt: {prompt}"
            ),
        }],
        "max_tokens": 65536,
        "temperature": 0.4,
    }
    headers = {
        "Authorization": f"Bearer {cometapi_key}",
        "Content-Type": "application/json",
    }
    r = requests.post(CHAT_ENDPOINT, headers=headers, json=body, timeout=PROMPT_TIMEOUT)
    if r.status_code != 200:
        raise RuntimeError(f"prompt 优化 HTTP {r.status_code}: {r.text[:200]}")
    data = r.json()
    return data["choices"][0]["message"]["content"].strip()


# 分辨率对应表（仅用于校验）
RESOLUTION_DIMS = {"1k": ("1024", "1024"), "2k": ("2048", "2048"), "4k": ("4096", "4096")}


# ===== Gemini 路径 (CometAPI) =====
def generate_image_gemini(prompt, image_b64=None, mime_type="image/jpeg",
                          references=None, resolution="1k", cometapi_key=None):
    """调 gemini-3-pro-image 生成图片（fallback 路径）。"""
    res_hint = {
        "1k": "high detail",
        "2k": "very high detail, 2K resolution",
        "4k": "ultra high detail, 4K resolution",
    }.get(resolution, "high detail")
    prompt_with_res = f"{prompt} ({res_hint})"

    parts = []
    if references:
        for i, ref in enumerate(references, 1):
            parts.append({"text": f"Reference image {i}:"})
            parts.append({"inline_data": {"mime_type": ref["mime"], "data": ref["b64"]}})
    parts.append({"text": prompt_with_res})
    if image_b64 is not None:
        parts.append({"inline_data": {"mime_type": mime_type, "data": image_b64}})

    body = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
    }
    headers = {
        "Authorization": cometapi_key,    # v1beta 无 Bearer 前缀
        "Content-Type": "application/json",
    }
    r = requests.post(GEMINI_IMAGE_ENDPOINT, headers=headers, json=body, timeout=IMAGE_TIMEOUT)
    if r.status_code != 200:
        raise RuntimeError(f"图像生成 HTTP {r.status_code}: {r.text[:300]}")
    data = r.json()
    parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
    if not parts:
        raise RuntimeError(f"响应无 candidates/parts: {json.dumps(data, ensure_ascii=False)[:300]}")

    for part in parts:
        if part.get("inlineData", {}).get("data"):
            mime = part["inlineData"].get("mimeType", "image/png")
            return {"type": "base64", "mime": mime, "data": part["inlineData"]["data"]}
        if "text" in part:
            m = re.search(r'data:image/([a-zA-Z]+);base64,([A-Za-z0-9+/=]+)', part["text"])
            if m:
                return {"type": "base64", "mime": f"image/{m.group(1)}", "data": m.group(2)}
            u = re.search(r'!\[.*?\]\((https?://[^\)]+)\)', part["text"])
            if u:
                return {"type": "url", "data": u.group(1)}

    raise RuntimeError(f"响应未含图片数据或 URL: {json.dumps(data, ensure_ascii=False)[:300]}")


# ===== OpenAI 兼容路径 (CometAPI) =====
OPENAI_SIZE_MAP = {"1k": "1024x1024", "2k": "1536x1024", "4k": "1536x1024"}


def generate_image_openai(prompt, image_bytes=None, mime_type="image/png",
                          mask_bytes=None, references=None, resolution="1k",
                          model="gpt-image-2", cometapi_key=None):
    """OpenAI 兼容图像生成。"""
    size = OPENAI_SIZE_MAP.get(resolution, "1024x1024")
    headers = {"Authorization": f"Bearer {cometapi_key}"}

    if image_bytes is None:
        body = {"model": model, "prompt": prompt, "n": 1, "size": size}
        r = requests.post(OPENAI_GENERATIONS_ENDPOINT,
                          headers={**headers, "Content-Type": "application/json"},
                          json=body, timeout=IMAGE_TIMEOUT)
    else:
        files = [("image[]", ("main.png", image_bytes, mime_type or "image/png"))]
        if references:
            for i, ref in enumerate(references, 1):
                files.append(("image[]", (f"ref{i}.png",
                                          base64.b64decode(ref["b64"]), ref["mime"])))
        data = {"model": model, "prompt": prompt, "n": "1", "size": size}
        if mask_bytes:
            files.append(("mask", ("mask.png", mask_bytes, "image/png")))
        r = requests.post(OPENAI_EDITS_ENDPOINT, headers=headers,
                          files=files, data=data, timeout=IMAGE_TIMEOUT)

    if r.status_code != 200:
        raise RuntimeError(f"图像生成 HTTP {r.status_code}: {r.text[:400]}")
    data = r.json()
    items = data.get("data") or []
    if not items:
        raise RuntimeError(f"响应无 data: {json.dumps(data, ensure_ascii=False)[:300]}")
    item = items[0]
    if item.get("b64_json"):
        return {"type": "base64", "mime": "image/png", "data": item["b64_json"]}
    if item.get("url"):
        return {"type": "url", "data": item["url"]}
    raise RuntimeError(f"响应未含 b64_json 或 url: {json.dumps(item, ensure_ascii=False)[:300]}")


# ===== Seedream 路径 (火山方舟，国内可用) =====
SEEDREAM_SIZE_MAP = {"1k": "1K", "2k": "2K", "4k": "4K"}


def generate_image_seedream(prompt, image_b64=None, mime_type="image/png",
                            references=None, resolution="1k", model="doubao-seedream-4-0-250828",
                            volc_key=None):
    """调火山方舟 Seedream 模型。
    - image_b64 + references 全部以 data URL 放到 body.image 数组
    - 无原生 mask 支持，选区修改走前端硬合成
    - 用内置 optimize_prompt_options fast 模式加速
    - 原生支持 2K/4K（不像 gpt-image-2 上限 1536）"""
    if not volc_key:
        raise RuntimeError("未配置火山引擎 key")

    size = SEEDREAM_SIZE_MAP.get(resolution, "2K")
    image_array = []
    if image_b64 is not None:
        image_array.append(f"data:{mime_type};base64,{image_b64}")
    if references:
        for ref in references:
            image_array.append(f"data:{ref['mime']};base64,{ref['b64']}")

    body = {
        "model": model,
        "prompt": prompt,
        "size": size,
        "response_format": "b64_json",
        "watermark": False,
        "stream": False,
        "optimize_prompt_options": {"mode": "fast"},
        "output_format": "png",
    }
    if image_array:
        body["image"] = image_array

    headers = {
        "Authorization": f"Bearer {volc_key}",
        "Content-Type": "application/json",
    }
    r = requests.post(VOLC_IMAGE_ENDPOINT, headers=headers, json=body, timeout=IMAGE_TIMEOUT)
    if r.status_code != 200:
        raise RuntimeError(f"图像生成 HTTP {r.status_code}: {r.text[:400]}")
    data = r.json()
    items = data.get("data") or []
    if not items:
        raise RuntimeError(f"响应无 data: {json.dumps(data, ensure_ascii=False)[:300]}")
    item = items[0]
    if item.get("b64_json"):
        return {"type": "base64", "mime": "image/png", "data": item["b64_json"]}
    if item.get("url"):
        return {"type": "url", "data": item["url"]}
    raise RuntimeError(f"响应未含 b64_json 或 url: {json.dumps(item, ensure_ascii=False)[:300]}")


def proxy_url_to_data_url(url):
    """服务端下载远程图片，转 data URL。避免 CORS。"""
    r = requests.get(url, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"下载远程图片失败 ({r.status_code})")
    if _PIL_AVAILABLE:
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        return f"data:image/png;base64,{b64}"
    else:
        mime = r.headers.get('Content-Type', 'image/jpeg').split(';')[0].strip()
        b64 = base64.b64encode(r.content).decode()
        return f"data:{mime};base64,{b64}"


# ===== 路由 =====
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/models')
def list_models():
    """返回所有支持的模型 + provider 信息。
    前端按 localStorage 里有哪些 key 来决定哪些可选。"""
    return jsonify({"models": IMAGE_MODELS})


@app.route('/api/test-key', methods=['POST'])
def test_key():
    """测试 API key 是否有效。
    body: {provider: 'cometapi' | 'volc', key: 'xxx'}
    返回 {ok: bool, msg: str, latency_ms: int}"""
    body = request.get_json() or {}
    provider = (body.get('provider') or '').strip()
    key = (body.get('key') or '').strip()
    if not provider or not key:
        return jsonify({"ok": False, "msg": "缺少 provider 或 key"}), 400

    import time
    t0 = time.time()
    try:
        if provider == "cometapi":
            # 用 chat/completions + 1 token 验证 key
            r = requests.post(CHAT_ENDPOINT,
                              headers={"Authorization": f"Bearer {key}",
                                       "Content-Type": "application/json"},
                              json={"model": PROMPT_MODEL,
                                    "messages": [{"role": "user", "content": "hi"}],
                                    "max_tokens": 1},
                              timeout=20)
        elif provider == "volc":
            # 火山用 chat 端点 + doubao-pro-32k 测试（最小 token）
            # 没有专门 ping 端点，所以发个最小 chat
            r = requests.post(VOLC_CHAT_ENDPOINT,
                              headers={"Authorization": f"Bearer {key}",
                                       "Content-Type": "application/json"},
                              json={"model": "doubao-seed-1-6-250615",
                                    "messages": [{"role": "user", "content": "hi"}],
                                    "max_tokens": 1},
                              timeout=20)
        else:
            return jsonify({"ok": False, "msg": f"未知 provider: {provider}"}), 400

        latency = int((time.time() - t0) * 1000)
        if r.status_code == 200:
            return jsonify({"ok": True, "msg": "✅ 密钥有效", "latency_ms": latency})
        else:
            # 提取错误信息
            try:
                err = r.json().get('error', {}).get('message', r.text[:200])
            except Exception:
                err = r.text[:200]
            return jsonify({"ok": False, "msg": f"HTTP {r.status_code}: {err}",
                            "latency_ms": latency})
    except requests.exceptions.Timeout:
        return jsonify({"ok": False, "msg": "超时（>20s）"}), 200
    except Exception as e:
        return jsonify({"ok": False, "msg": str(e)}), 200


@app.route('/api/generate', methods=['POST'])
def generate():
    """SSE 端点：上传图片 + prompt → 优化 prompt → 生成图片 → 返回 data URL。"""
    prompt = (request.form.get('prompt') or '').strip()
    if not prompt:
        return jsonify({'error': '请输入提示词'}), 400

    cometapi_key = get_cometapi_key()
    volc_key = get_volc_key()

    model = (request.form.get('model') or 'gpt-image-2').strip()
    # 路由：按模型名前缀判断走哪条路径
    if model.startswith("gemini"):
        route = "gemini"
        if not cometapi_key:
            return jsonify({'error': 'Gemini 路径需要 CometAPI key，请在设置里配置'}), 401
    elif model.startswith("doubao") or model.startswith("seedream"):
        route = "seedream"
        if not volc_key:
            return jsonify({'error': 'Seedream 路径需要火山引擎 key，请在设置里配置'}), 401
    else:
        # gpt-image-* 等走 OpenAI 兼容
        route = "openai"
        if not cometapi_key:
            return jsonify({'error': 'GPT Image 路径需要 CometAPI key，请在设置里配置'}), 401

    raw_bytes = None
    mime = "image/jpeg"
    if 'image' in request.files and request.files['image'].filename:
        f = request.files['image']
        raw_bytes = f.read()
        mime = f.mimetype or "image/jpeg"
    elif request.form.get('prev_data_url'):
        m = re.match(r'data:([\w/]+);base64,(.+)', request.form['prev_data_url'], re.DOTALL)
        if not m:
            return jsonify({'error': 'prev_data_url 格式错误'}), 400
        mime = m.group(1)
        try:
            raw_bytes = base64.b64decode(m.group(2))
        except Exception:
            return jsonify({'error': 'prev_data_url base64 解码失败'}), 400

    image_b64 = None
    if raw_bytes is not None:
        if len(raw_bytes) > app.config['MAX_CONTENT_LENGTH']:
            return jsonify({'error': '图片过大 (>20MB)'}), 413
        image_b64 = base64.b64encode(raw_bytes).decode()

    mask_bytes = None
    if route == "openai" and 'mask' in request.files and request.files['mask'].filename:
        mask_bytes = request.files['mask'].read()

    references = []
    ref_files = request.files.getlist('refs')
    for rf in ref_files[:4]:
        if not rf or not rf.filename:
            continue
        ref_bytes = rf.read()
        if len(ref_bytes) > app.config['MAX_CONTENT_LENGTH']:
            return jsonify({'error': f'参考图过大: {rf.filename}'}), 413
        references.append({"mime": rf.mimetype or "image/jpeg",
                           "b64": base64.b64encode(ref_bytes).decode()})

    resolution = (request.form.get('resolution') or '1k').lower()
    if resolution not in RESOLUTION_DIMS:
        resolution = '1k'

    has_selection = request.form.get('has_selection') == '1'

    def run():
        try:
            # Prompt 优化：仅当有 CometAPI key 时进行；火山可走 Seedream 内置优化
            optimized = None
            if cometapi_key:
                yield sse({'type': 'status', 'stage': 'optimizing', 'msg': '优化提示词中...'})
                try:
                    optimized = optimize_prompt(
                        prompt,
                        num_references=len(references),
                        has_selection=has_selection,
                        has_main_image=image_b64 is not None,
                        cometapi_key=cometapi_key,
                    )
                except Exception as e:
                    yield sse({'type': 'log', 'msg': f'⚠️ Prompt 优化失败: {e}'})
                    optimized = None
            if optimized is None:
                optimized = prompt
                if route == "seedream":
                    yield sse({'type': 'log', 'msg': 'ℹ️ 无 CometAPI key，使用 Seedream 内置 optimize_prompt_options'})
                else:
                    yield sse({'type': 'log', 'msg': 'ℹ️ 跳过 prompt 优化，使用原文'})

            extra = [f"模型 {model}"]
            if references:
                extra.append(f"{len(references)} 张参考图")
            if has_selection:
                extra.append("含选区" + ("（原生 mask）" if route == "openai" and mask_bytes else
                                          "（前端硬合成）" if route != "openai" else ""))
            extra.append(f"分辨率 {resolution}")
            yield sse({'type': 'status', 'stage': 'generating',
                       'msg': f'生成图像中... ({", ".join(extra)})'})
            yield sse({'type': 'log',
                       'msg': f'📝 提示词（完整，{len(optimized)} 字符）:\n{optimized}'})

            if route == "openai":
                result = generate_image_openai(
                    optimized, image_bytes=raw_bytes, mime_type=mime,
                    mask_bytes=mask_bytes, references=references or None,
                    resolution=resolution, model=model, cometapi_key=cometapi_key,
                )
            elif route == "gemini":
                result = generate_image_gemini(
                    optimized, image_b64, mime,
                    references=references or None,
                    resolution=resolution, cometapi_key=cometapi_key,
                )
            else:  # seedream
                result = generate_image_seedream(
                    optimized, image_b64, mime,
                    references=references or None,
                    resolution=resolution, model=model, volc_key=volc_key,
                )

            if result['type'] == 'base64':
                data_url = f"data:{result.get('mime','image/png')};base64,{result['data']}"
            else:
                yield sse({'type': 'log', 'msg': '模型返回 URL，服务端代理下载中...'})
                data_url = proxy_url_to_data_url(result['data'])

            yield sse({'type': 'done', 'image': data_url, 'optimized_prompt': optimized})
        except requests.exceptions.Timeout:
            yield sse({'type': 'error', 'msg': 'API 超时，请重试'})
        except Exception as e:
            yield sse({'type': 'error', 'msg': str(e)})

    return Response(run(), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


if __name__ == '__main__':
    print("=" * 50)
    print("  AI 图片编辑 - Public 版")
    print("  http://localhost:5002")
    print("=" * 50)

    import threading, time, platform

    def open_browser():
        time.sleep(1.5)
        if platform.system() == 'Darwin':
            os.system('open http://localhost:5002')
        else:
            import webbrowser
            webbrowser.open('http://localhost:5002')

    threading.Thread(target=open_browser, daemon=True).start()
    app.run(host='127.0.0.1', port=5002, debug=False)
