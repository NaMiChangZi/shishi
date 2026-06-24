import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image

# --- 1. 页面配置 ---
st.set_page_config(page_title="落球法粘滞系数模拟平台", layout="wide")
st.title("🎯 落球法粘滞系数智能分析平台")

# --- 2. 加载AI模型（自动下载） ---
@st.cache_resource
def load_model():
    # 首次运行会自动下载 yolo26n.pt 或 yolov8n.pt
    # 建议使用 yolo26n.pt 或 yolov8n.pt
    return YOLO('yolov8n.pt') 

model = load_model()

# --- 3. 创建视频流占位符和数据显示区 ---
col1, col2 = st.columns([2, 1])
video_placeholder = col1.empty()
info_placeholder = col2.empty()

# --- 4. 核心逻辑：处理每一帧，进行目标检测和物理分析 ---
def process_frame(frame):
    # 4.1 用YOLO模型检测 '球'
    results = model(frame, classes=[0])  # COCO数据集中 'person' 是0，'sports ball' 是32? 
                                             # 建议用实际检测时的类别ID，简单起见先全部检测后筛选
    
    # 简化：获取检测结果，找到类别为 'sports ball' (COCO ID: 32) 的物体
    # 若你的模型不同，请调整筛选条件
    
    # 这里为了示例清晰，我们假设检测到了一个小球并获取其位置
    # 实际使用请仔细调试 results 对象
    annotated_frame = results[0].plot() # 自带画框，但我们替换为自定义绿框
    
    # --- 模拟物理分析（需替换为真实逻辑）---
    # 真实情况：你需要维护一个位置队列，计算速度，判断匀速区间
    # 伪代码：
    # if len(position_history) > 10:
    #    current_speed = calculate_speed(position_history[-5:])
    #    if speed_variance < threshold:
    #        is_uniform = True
    #        viscosity = calculate_viscosity(current_speed)
    #        info_placeholder.success(f"✅ 已进入匀速区间！粘滞系数: {viscosity:.4f} Pa·s")
    
    # 示例：在画面上加个绿框（如果检测到球）
    # 这里简化，直接用annotated_frame，它自带默认框
    # 如果要完全自定义绿框，需从 results[0].boxes 中提取坐标，用 cv2.rectangle 画
        
    return annotated_frame

# --- 5. 主循环：启动摄像头 ---
run = st.checkbox('开始实时分析')
FRAME_WINDOW = st.image([]) # 用st.image循环更新实现视频流效果

cap = cv2.VideoCapture(0) # 0 代表默认摄像头

while run:
    ret, frame = cap.read()
    if not ret:
        st.warning("无法打开摄像头")
        break
    
    # 调用处理函数
    processed_frame = process_frame(frame)
    
    # 显示结果
    FRAME_WINDOW.image(processed_frame, channels="BGR")
else:
    cap.release()
    st.info("点击 '开始实时分析' 启动摄像头")
