"""
FastAPI接口 + Redis缓存
用于工业产线实时缺陷检测
"""
import torch
import torch.nn as nn
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import redis
import numpy as np
from PIL import Image
import io
import base64
from typing import Optional, List
import os
from datetime import datetime
import json
from model import create_model
from torchvision import transforms


# 初始化FastAPI应用
app = FastAPI(
    title="工业金属表面缺陷识别API",
    description="基于深度学习的实时缺陷检测系统",
    version="1.0.0"
)

# 配置CORS（允许前端跨域访问）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应设置为具体的前端域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Redis连接配置
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_DB = int(os.getenv("REDIS_DB", 0))

# 初始化Redis客户端
try:
    redis_client = redis.Redis(
        host=REDIS_HOST,
        port=REDIS_PORT,
        db=REDIS_DB,
        decode_responses=True  # 自动解码字符串
    )
    # 测试连接
    redis_client.ping()
    print(f"✓ Redis连接成功: {REDIS_HOST}:{REDIS_PORT}")
except Exception as e:
    print(f"⚠️  Redis连接失败: {e}")
    print("将使用内存缓存（仅用于演示）")
    redis_client = None

# 全局变量：模型和设备
model = None
device = None
class_names = None

# 类别名称
CLASS_NAMES = [
    'crazing',           # 龟裂
    'inclusion',         # 夹杂
    'patches',           # 斑块
    'pitted_surface',    # 麻面
    'rolled-in_scale',   # 氧化铁皮压入
    'scratches'          # 划痕
]

# 图像预处理（与训练时一致）
def get_preprocess_transform():
    """获取图像预处理变换"""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])


def load_model_for_inference(model_path: str = "checkpoints/best_model.pth"):
    """
    加载模型用于推理
    模型只加载一次，提高推理速度
    """
    global model, device
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    model = create_model(num_classes=len(CLASS_NAMES), pretrained=False, device=device)
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✓ 模型加载成功: {model_path}")
    return model


def predict_image(image: Image.Image) -> dict:
    """
    对单张图片进行预测
    
    Args:
        image: PIL Image对象
        
    Returns:
        预测结果字典
    """
    global model, device
    
    if model is None:
        raise RuntimeError("模型未加载，请先调用load_model_for_inference()")
    
    # 预处理
    transform = get_preprocess_transform()
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    # 推理
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)
    
    # 获取所有类别的概率
    all_probs = probs[0].cpu().numpy()
    
    # 构建结果
    result = {
        'defect_type': CLASS_NAMES[predicted.item()],
        'defect_id': int(predicted.item()),
        'confidence': float(confidence.item()),
        'all_probabilities': {
            class_name: float(prob) 
            for class_name, prob in zip(CLASS_NAMES, all_probs)
        },
        'timestamp': datetime.now().isoformat()
    }
    
    return result


def save_to_redis(item_id: str, result: dict, ttl: int = 3600):
    """
    将检测结果保存到Redis
    
    Args:
        item_id: 零件ID
        result: 检测结果
        ttl: 过期时间（秒），默认1小时
    """
    if redis_client is None:
        # 如果没有Redis，使用内存（仅用于演示）
        return
    
    try:
        # 将结果序列化为JSON
        result_json = json.dumps(result, ensure_ascii=False)
        
        # 保存到Redis
        redis_client.setex(
            f"defect:{item_id}",  # Key格式: defect:零件ID
            ttl,
            result_json
        )
        
        print(f"✓ 结果已保存到Redis: defect:{item_id}")
    except Exception as e:
        print(f"⚠️  Redis保存失败: {e}")


def get_from_redis(item_id: str) -> Optional[dict]:
    """
    从Redis获取检测结果
    
    Args:
        item_id: 零件ID
        
    Returns:
        检测结果字典，如果不存在则返回None
    """
    if redis_client is None:
        return None
    
    try:
        result_json = redis_client.get(f"defect:{item_id}")
        if result_json:
            return json.loads(result_json)
    except Exception as e:
        print(f"⚠️  Redis读取失败: {e}")
    
    return None


@app.on_event("startup")
async def startup_event():
    """应用启动时加载模型"""
    try:
        load_model_for_inference()
    except Exception as e:
        print(f"⚠️  模型加载失败: {e}")
        print("请确保已训练模型并放在 checkpoints/best_model.pth")


@app.get("/")
async def root():
    """根路径，返回API信息"""
    return {
        "message": "工业金属表面缺陷识别API",
        "version": "1.0.0",
        "endpoints": {
            "/predict": "POST - 上传图片进行缺陷检测",
            "/predict_batch": "POST - 批量检测",
            "/result/{item_id}": "GET - 查询检测结果",
            "/health": "GET - 健康检查"
        }
    }


@app.get("/health")
async def health_check():
    """健康检查接口"""
    status = {
        "status": "healthy",
        "model_loaded": model is not None,
        "redis_connected": redis_client is not None if redis_client else False,
        "device": str(device) if device else "unknown"
    }
    return status


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    item_id: Optional[str] = None
):
    """
    单张图片缺陷检测接口
    
    Args:
        file: 上传的图片文件
        item_id: 零件ID（可选，用于Redis缓存）
        
    Returns:
        检测结果JSON
    """
    if model is None:
        raise HTTPException(status_code=503, detail="模型未加载")
    
    try:
        # 读取图片
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert('RGB')
        
        # 如果没有提供item_id，使用时间戳生成
        if item_id is None:
            item_id = f"item_{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
        
        # 检查Redis缓存
        cached_result = get_from_redis(item_id)
        if cached_result:
            return JSONResponse({
                "status": "ok",
                "from_cache": True,
                "item_id": item_id,
                **cached_result
            })
        
        # 模型推理
        result = predict_image(image)
        
        # 保存到Redis
        save_to_redis(item_id, result)
        
        return JSONResponse({
            "status": "ok",
            "from_cache": False,
            "item_id": item_id,
            **result
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"预测失败: {str(e)}")


@app.post("/predict_batch")
async def predict_batch(files: List[UploadFile] = File(...)):
    """
    批量检测接口
    """
    if model is None:
        raise HTTPException(status_code=503, detail="模型未加载")
    
    results = []
    
    for file in files:
        try:
            image_data = await file.read()
            image = Image.open(io.BytesIO(image_data)).convert('RGB')
            result = predict_image(image)
            results.append({
                "filename": file.filename,
                **result
            })
        except Exception as e:
            results.append({
                "filename": file.filename,
                "error": str(e)
            })
    
    return JSONResponse({
        "status": "ok",
        "total": len(results),
        "results": results
    })


@app.get("/result/{item_id}")
async def get_result(item_id: str):
    """
    查询检测结果（从Redis获取）
    
    Args:
        item_id: 零件ID
        
    Returns:
        检测结果
    """
    result = get_from_redis(item_id)
    
    if result is None:
        raise HTTPException(status_code=404, detail=f"未找到零件ID: {item_id}的结果")
    
    return JSONResponse({
        "status": "ok",
        "item_id": item_id,
        **result
    })


@app.get("/stats")
async def get_stats():
    """
    获取Redis统计信息
    """
    if redis_client is None:
        return {"status": "redis_not_available"}
    
    try:
        # 获取所有defect相关的key
        keys = redis_client.keys("defect:*")
        
        stats = {
            "total_cached_results": len(keys),
            "redis_info": redis_client.info("memory")
        }
        
        return stats
    except Exception as e:
        return {"error": str(e)}


# 添加静态文件服务（用于提供前端页面）
@app.get("/index")
async def serve_index():
    """返回前端页面"""
    from fastapi.responses import FileResponse
    return FileResponse("index.html")

if __name__ == "__main__":
    import uvicorn
    
    # 启动服务
    uvicorn.run(
        "api:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
