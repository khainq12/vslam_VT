import matplotlib.pyplot as plt
import numpy as np

def load_trajectory(file_path):
    """Load ORB-SLAM3 trajectory file."""
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            if line.startswith("#") or len(line.strip()) == 0:
                continue
            vals = line.strip().split()
            if len(vals) >= 8:
                tx, ty, tz = map(float, vals[1:4])
                data.append([tx, ty, tz])
    return np.array(data)

def compute_ate_re(positions):
    """Tính sai số ATE và RE so với ground truth giả (đường thẳng theo trục X)."""
    # Tạo ground truth giả: di chuyển thẳng theo trục X
    gt = np.zeros_like(positions)
    gt[:, 0] = np.linspace(positions[:, 0].min(), positions[:, 0].max(), len(positions))

    # --- ATE ---
    ate_errors = np.linalg.norm(positions - gt, axis=1)
    ate_rmse = np.sqrt(np.mean(ate_errors ** 2))

    # --- RE ---
    rel_errors = []
    for i in range(1, len(positions)):
        gt_delta = gt[i] - gt[i - 1]
        est_delta = positions[i] - positions[i - 1]
        rel_errors.append(np.linalg.norm(gt_delta - est_delta))
    re_mean = np.mean(rel_errors)
    re_std = np.std(rel_errors)

    print("\n=== Evaluation Metrics ===")
    print(f"ATE RMSE: {ate_rmse:.3f} m")
    print(f"RE Mean: {re_mean:.3f} m")
    print(f"RE Std:  {re_std:.3f} m")

    return ate_rmse, re_mean, re_std

def plot_trajectory_2d(positions):
    """Plot 2D trajectory with reference lines and proper scale."""
    plt.figure(figsize=(10, 8))

    # Vẽ quỹ đạo
    plt.plot(positions[:, 0], positions[:, 1], 'b-', linewidth=2, label='Trajectory')

    # Xác định min/max của tọa độ
    x_min, x_max = positions[:, 0].min(), positions[:, 0].max()
    y_min, y_max = positions[:, 1].min(), positions[:, 1].max()

    # Thêm đường tham chiếu y=0 và x=0
    extra = 3.0
    plt.plot([x_min - extra, x_max + extra], [0, 0],
             'k--', linewidth=1.5, label='Reference line (y=0)')
    plt.axvline(x=0, color='gray', linestyle='--', linewidth=1.5, label='Reference line (x=0)')

    # Đánh dấu điểm đầu/cuối
    plt.scatter(positions[0, 0], positions[0, 1], c='g', s=60, label='Start')
    plt.scatter(positions[-1, 0], positions[-1, 1], c='r', s=60, label='End')

    # ==== THAY PHẦN NÀY ====
    ate_rmse, re_mean, re_std = compute_ate_re(positions)

    # Hiển thị kết quả trên biểu đồ
    plt.text(0.05, 0.95, 
             f"ATE RMSE = {ate_rmse:.3f} m\nRE Mean = {re_mean:.3f} m\nRE Std = {re_std:.3f} m",
             transform=plt.gca().transAxes,
             fontsize=12, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Cấu hình hiển thị
    plt.title("ORB-SLAM3 Trajectory (2D)")
    plt.xlabel("X [m]")
    plt.ylabel("Y [m]")
    plt.legend()
    plt.grid(True)
    plt.axis('equal')

    # Kéo dài trục thêm 3m mỗi phía
    margin = 3.0
    plt.xlim(x_min - margin, x_max + margin)
    plt.ylim(y_min - margin, y_max + margin)

    plt.show()

if __name__ == "__main__":
    file_path = "/home/khai/ros2_test/src/ros2_orb_slam3/trajectories/KeyFrameTrajectory.txt"

    print(f"Loading trajectory from: {file_path}")
    positions = load_trajectory(file_path)

    if positions.size == 0:
        print("Không đọc được dữ liệu! Hãy kiểm tra file trajectory.")
    else:
        print(f"Loaded {positions.shape[0]} poses.")

        # --- Nhân scale 2 để khớp quỹ đạo với thực tế ---
        scale_factor = 4.0
        positions *= scale_factor

        # Vẽ quỹ đạo 2D + tính ATE/RE
        plot_trajectory_2d(positions)
