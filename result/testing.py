from pathlib import Path
import numpy as np
from scipy.io import loadmat

# =========================
# 根目录：改成你的实际路径
# =========================
root_dir = Path(r"./")   # 例如 Path(r"C:\Users\Sun\Desktop\your_project")

model_dirs = ["ac", "glow", "iaf", "iresnet", "nice", "realnvp", "revnet"]
dataset_dirs = [
    "8gaussians_2d",
    "circles_2d",
    "correlated_curve_hd",
    "gaussian_mixture_hd",
    "moons_2d",
    "nonlinear_manifold_hd"
]

def get_loss_history_length(mat_path):
    """
    读取 mat 文件中 loss_history 的长度
    """
    data = loadmat(mat_path)
    
    if "loss_history" not in data:
        raise KeyError(f"'loss_history' not found in {mat_path}")
    
    loss_history = data["loss_history"]
    
    # 转成一维后取长度，兼容 (1,N)、(N,1) 等情况
    loss_history = np.ravel(loss_history)
    return len(loss_history)

for model in model_dirs:
    for dataset in dataset_dirs:
        folder = root_dir / model / dataset
        mat_file = folder / "loss_history.mat"
        
        if not mat_file.exists():
            print(f"[缺失文件] {folder}")
            continue
        
        try:
            length = get_loss_history_length(mat_file)
            if length < 20000:
                print(f"{folder} -> loss_history length = {length}")
        except Exception as e:
            print(f"[读取失败] {folder} -> {e}")
