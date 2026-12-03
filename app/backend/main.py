"""后端入口：FastAPI 应用，定义对外的 HTTP 接口。

压测相关改动（相对上一版）：
  * 三个查询端点全部改成 async，重活（前向、图片解码）交给线程池，
    事件循环不再被任何一次推理挡住；
  * 文本/图像两条塔各挂一个动态批处理器，并发请求自动攒批；
  * 加 /api/metrics，把排队时间、编码时间、检索时间分开暴露给压测客户端；
  * 用 PERF_MAX_CONCURRENCY 做并发闸门，超限直接 503，避免排队雪崩。
"""

from app.backend import paths  # noqa: F401  必须最先导入：它负责把 src 加进 sys.path

# 先导入编码器：src/model.py 会在 import transformers 之前把 HF_HUB_OFFLINE 置上，
# 顺序颠倒会让启动时去 HF 拉 tokenizer，白等二十几秒网络超时。
from app.backend import metrics as metrics_mod
from app.backend.batcher import BatchEncoder, default_inflight
from app.backend.encoder import encode_image_batch, encode_text_batch, load_model
from app.backend.gallery import build_filename_index, load_captions, project_gallery
from app.backend.perf import CONFIG as PERF
from app.backend.retriever import BruteForceRetriever, HNSWRetriever

import io
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from transformers import BertTokenizer

from src.preprocess import get_image_transform

ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = ROOT / "data" / "raw" / "flickr30k" / "flickr30k-images"

# 全局容器：启动时填充，请求时读取
state = {}
RETRIEVER_NAME = os.environ.get("RETRIEVER", "hnsw")  # "brute" 或 "hnsw"


def _decode_image(raw):
    """把上传的字节解码成 RGB 的 PIL 图片（在后台线程里调用）。

    Args:
        raw: 上传文件的原始字节。
    Returns:
        PIL.Image（RGB 模式）。
    """
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _encode_text_rows(model, tokenizer, texts):
    """批量编码文本，返回逐条 [256] 向量的列表（给批处理器用）。

    Args:
        model: DualTowerModel。
        tokenizer: BertTokenizer。
        texts: 文本列表。
    Returns:
        列表，每个元素是形状 [256] 的张量。
    """
    emb = encode_text_batch(model, tokenizer, texts)
    return list(emb.unbind(0))


def _encode_image_rows(model, transform, images):
    """批量编码图片，返回逐条 [256] 向量的列表（给批处理器用）。

    Args:
        model: DualTowerModel。
        transform: 图像预处理流水线。
        images: PIL.Image 列表。
    Returns:
        列表，每个元素是形状 [256] 的张量。
    """
    emb = encode_image_batch(model, transform, images)
    return list(emb.unbind(0))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时一次性加载模型、图库、检索器，并启动批处理器。

    Args:
        app: FastAPI 应用实例。
    """
    t_start = time.perf_counter()
    marks = {}

    def mark(name):
        """记一个启动阶段的分界点，便于在报告里解释冷启动时间。"""
        marks[name] = round(time.perf_counter() - t_start, 2)

    PERF.apply()
    metrics_mod.configure_window(PERF.metrics_window)

    CONVNEXT_PATH = ROOT / "data" / "raw" / "convnext_tiny_1k_224_ema.pth"
    PROJ_PATH = ROOT / "output" / "models" / "projection_flickr30k.pth"
    model = load_model(CONVNEXT_PATH, PROJ_PATH)
    model.eval()
    state["model"] = model
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    state["tokenizer"] = tokenizer
    mark("模型")

    transform = get_image_transform()
    state["transform"] = transform

    FEATURE_PATH = ROOT / "output" / "features" / "image_features.pth"
    data = torch.load(FEATURE_PATH)
    emb_img = project_gallery(data["features"], model.proj_img)
    state["filenames"] = data["filenames"]
    state["emb_img"] = emb_img
    mark("图库投影")

    # 建索引和查索引的线程数需求相反：建图要抢满所有核（本机 15.6s → 1.3s），
    # 查询只要 1 个核就够（0.3ms），开满反而被线程调度拖慢。所以这里临时拉满，
    # 建完再按 PERF_FAISS_THREADS 切回去。
    try:
        import faiss

        faiss.omp_set_num_threads(max(1, os.cpu_count() or 4))
    except Exception:  # noqa: BLE001  faiss 是可选依赖
        pass
    if RETRIEVER_NAME == "hnsw":
        retriever = HNSWRetriever(emb_img)
    else:
        retriever = BruteForceRetriever(emb_img)
    state["retriever"] = retriever
    state["retriever_name"] = RETRIEVER_NAME
    PERF.apply()  # 恢复检索期的线程数
    mark("索引")

    CSV_PATH = ROOT / "data" / "annotations" / "captions_flickr30k.csv"
    captions = load_captions(CSV_PATH)
    filename_index = build_filename_index(data["filenames"])
    state["captions"] = captions
    state["filename_index"] = filename_index
    mark("标注")

    # 动态批处理：文本塔、图像塔各一个
    max_inflight = default_inflight(PERF.torch_threads)
    if PERF.batch_enabled:
        txt_batcher = BatchEncoder(
            "text",
            lambda texts: _encode_text_rows(model, tokenizer, texts),
            max_batch=PERF.max_batch,
            max_wait_ms=PERF.max_wait_ms,
            max_inflight=max_inflight,
        )
        img_batcher = BatchEncoder(
            "image",
            lambda imgs: _encode_image_rows(model, transform, imgs),
            max_batch=PERF.max_batch,
            max_wait_ms=PERF.max_wait_ms,
            # 图像前向更占内存，同时在飞的批数减半
            max_inflight=max(1, max_inflight // 2),
        )
        await txt_batcher.start()
        await img_batcher.start()
        state["txt_batcher"] = txt_batcher
        state["img_batcher"] = img_batcher

    # 预热：两种塔各跑一次，避免第一个真实请求吃到"首次调用"的开销
    await run_in_threadpool(encode_text_batch, model, tokenizer, ["a dog"])
    await run_in_threadpool(
        encode_image_batch, model, transform, [Image.new("RGB", (224, 224))]
    )
    state["startup_s"] = round(time.perf_counter() - t_start, 2)
    marks["预热"] = state["startup_s"]

    print(
        f"[启动] 图库 {tuple(emb_img.shape)} 检索器 {RETRIEVER_NAME} "
        f"耗时 {state['startup_s']}s 阶段 {marks}"
    )
    print(f"[启动] 性能配置 {PERF.to_dict()}")
    if PERF.batch_enabled:
        print(
            f"[启动] 动态批处理 已开启 max_batch={PERF.max_batch} "
            f"max_wait={PERF.max_wait_ms}ms max_inflight={max_inflight}"
        )
    else:
        print("[启动] 动态批处理 未开启（每请求单独前向）")
    yield
    if PERF.batch_enabled:
        await state["txt_batcher"].stop()
        await state["img_batcher"].stop()
    state.clear()


class TextQuery(BaseModel):
    """文本搜索的请求体。

    Attributes:
        query: 查询文本。
        top_k: 返回条数，默认 20。
    """

    query: str
    top_k: int = 20


app = FastAPI(lifespan=lifespan)


@app.middleware("http")
async def count_and_gate(request: Request, call_next):
    """统计在飞请求数，并在超过并发闸门时直接 503。

    Args:
        request: 进来的 HTTP 请求。
        call_next: 下游处理函数。
    Returns:
        HTTP 响应；超限时是 503。
    """
    if not request.url.path.startswith("/api/"):
        return await call_next(request)
    if request.url.path in ("/api/metrics", "/api/health"):
        # 观测接口自己也计数就会污染在飞数（压测每秒拉一次），直接放行
        return await call_next(request)

    metrics_mod.METRICS.enter()
    if PERF.max_concurrency and metrics_mod.METRICS.inflight > PERF.max_concurrency:
        metrics_mod.METRICS.exit(error=True)
        return JSONResponse(
            status_code=503,
            content={"detail": f"并发超过上限 {PERF.max_concurrency}"},
        )
    try:
        response = await call_next(request)
    except Exception:
        metrics_mod.METRICS.exit(error=True)
        raise
    metrics_mod.METRICS.exit(error=response.status_code >= 500)
    return response


@app.get("/api/health")
def health():
    """健康检查：返回服务当前状态，用来确认服务活着。

    Returns:
        dict：FastAPI 会自动把它转成 JSON。
    """
    n = state["emb_img"].shape[0]
    dim = state["emb_img"].shape[1]
    return {
        "index_size": n,
        "dim": dim,
        "retriever": state["retriever_name"],
        "startup_s": state.get("startup_s"),
        "perf": PERF.to_dict(),
    }


@app.get("/api/metrics")
def metrics():
    """运行期指标：压测时用来把排队、编码、检索三段拆开看。

    Returns:
        包含在飞数、累计请求数和各阶段滚动分布的字典。
    """
    snapshot = metrics_mod.METRICS.snapshot()
    snapshot["retriever"] = state.get("retriever_name")
    snapshot["perf"] = PERF.to_dict()
    return snapshot


def build_response(q_vec, top_k, t0):
    """由查询向量得到完整响应（文本搜图、图搜图共用）。

    Args:
        q_vec: 已投影并 L2 归一化的查询向量，形状 [256]。
        top_k: 返回条数。
        t0: 请求开始时间，由 time.perf_counter() 得到。

    Returns:
        符合接口契约的字典。
    """
    t_ret = time.perf_counter()
    idx, scores = state["retriever"].search_vector(q_vec, top_k)
    metrics_mod.METRICS.retriever.add((time.perf_counter() - t_ret) * 1000.0)
    idx = idx.tolist()
    scores = scores.tolist()
    results = []
    for i, s in zip(idx, scores):
        fn = state["filenames"][i]
        results.append(
            {
                "filename": fn,
                "score": round(s, 4),
                "url": f"/images/{fn}",
                "captions": state["captions"][fn],
            }
        )
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "latency_ms": latency_ms,
        "retriever": state["retriever_name"],
        "results": results,
    }


async def _encode_text(text):
    """文本编码的异步入口：开批处理就走队列，否则直接用线程池。

    Args:
        text: 查询文本。
    Returns:
        形状 [256] 的张量。
    """
    if PERF.batch_enabled:
        return await state["txt_batcher"].encode(text)
    emb = await run_in_threadpool(
        encode_text_batch, state["model"], state["tokenizer"], [text]
    )
    return emb[0]


async def _encode_image(img):
    """图像编码的异步入口：开批处理就走队列，否则直接用线程池。

    Args:
        img: PIL.Image。
    Returns:
        形状 [256] 的张量。
    """
    if PERF.batch_enabled:
        return await state["img_batcher"].encode(img)
    emb = await run_in_threadpool(
        encode_image_batch, state["model"], state["transform"], [img]
    )
    return emb[0]


@app.post("/api/search/text")
async def search_txt(body: TextQuery):
    """以文搜图：输入一句文本，返回最相似的图片。

    Args:
        body: 请求体，含 query（查询文本）和 top_k（返回条数）。

    Returns:
        build_response 组装好的字典。
    """
    t0 = time.perf_counter()
    if body.top_k < 1 or body.top_k > 100:
        raise HTTPException(status_code=422, detail="top_k 必须在 1~100 之间")
    q_vec = await _encode_text(body.query)
    return build_response(q_vec, body.top_k, t0)


@app.post("/api/search/image")
async def search_image(file: UploadFile = File(...), top_k: int = 20):
    """以图搜图：上传一张图片，返回最相似的图片。

    Args:
        file: 上传的图片文件（jpg 或 png）。
        top_k: 返回条数，默认 20。

    Returns:
        build_response 组装好的字典。
    """
    t0 = time.perf_counter()
    if top_k < 1 or top_k > 100:
        raise HTTPException(status_code=422, detail="top_k 必须在 1~100 之间")
    raw = await file.read()
    try:
        img = await run_in_threadpool(_decode_image, raw)
    except Exception as exc:  # noqa: BLE001  坏图不该让服务 500
        raise HTTPException(status_code=422, detail=f"无法解析的图片：{exc}")
    q_vec = await _encode_image(img)
    return build_response(q_vec, top_k, t0)


app.mount("/images", StaticFiles(directory=IMAGE_DIR))

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
