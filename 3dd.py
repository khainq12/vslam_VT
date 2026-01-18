import matplotlib.pyplot as plt
import numpy as np

# Giữ nguyên hàm load_trajectory (đảm bảo file_path đúng khi chạy)
def load_trajectory(file_path):
    """Load ORB-SLAM3 trajectory file."""
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            if line.startswith("#") or len(line.strip()) == 0:
                continue
            vals = line.strip().split()
            # Dữ liệu từ ORB-SLAM3 thường có định dạng: timestamp tx ty tz qx qy qz qw
            if len(vals) >= 8:
                tx, ty, tz = map(float, vals[1:4])
                data.append([tx, ty, tz])
    return np.array(data)

def plot_trajectory_3d(positions):
    """Plot 3D trajectory with reference lines and proper scale."""
    
    # 1. Khởi tạo Figure và Subplot 3D
    fig = plt.figure(figsize=(12, 10))
    # 'projection='3d' là key để tạo biểu đồ 3D
    ax = fig.add_subplot(111, projection='3d')
    
    # 2. Vẽ quỹ đạo (Trajectory)
    # Positions[:, 0] là X, Positions[:, 1] là Y, Positions[:, 2] là Z
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], 
            'b-', linewidth=2, label='Trajectory')

    # 3. Đánh dấu điểm Đầu (Start) và Cuối (End)
    start_point = positions[0]
    end_point = positions[-1]
    
    # Điểm Bắt đầu (Start) - Xanh lá
    ax.scatter(start_point[0], start_point[1], start_point[2], 
               c='g', s=80, label='Start', marker='o')
    # Điểm Kết thúc (End) - Đỏ
    ax.scatter(end_point[0], end_point[1], end_point[2], 
               c='r', s=80, label='End', marker='o')

    # 4. Tính toán Lỗi Tích lũy (Absolute End-point Error)
    # Lỗi tích lũy 3D (Root Mean Square Error) giữa Start và End
    end_error = np.sqrt(np.sum((end_point - start_point)**2))
    
    # 5. Cấu hình Hiển thị 3D
    ax.set_title("ORB-SLAM3 Trajectory (3D)")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    
    ax.legend(loc='best')
    ax.grid(True)
    
    # Đảm bảo tỷ lệ trục đồng nhất (equal aspect ratio)
    # Điều này quan trọng để hình dạng quỹ đạo không bị méo
    max_range = np.array([positions[:, 0].max()-positions[:, 0].min(), 
                          positions[:, 1].max()-positions[:, 1].min(), 
                          positions[:, 2].max()-positions[:, 2].min()]).max() / 2.0
    
    mid_x = (positions[:, 0].max()+positions[:, 0].min()) * 0.5
    mid_y = (positions[:, 1].max()+positions[:, 1].min()) * 0.5
    mid_z = (positions[:, 2].max()+positions[:, 2].min()) * 0.5
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    # Hiển thị lỗi tích lũy cuối cùng
    plt.suptitle(f"Absolute End-point Error (3D distance between Start and End): {end_error:.3f} m", 
                 y=0.95, fontsize=14, color='darkred')
    
    # Thêm gợi ý để tương tác với biểu đồ 3D
    print("\n* Gợi ý: Hãy tương tác (xoay, zoom) biểu đồ 3D để quan sát các góc khác nhau.")
    
    plt.show()

if __name__ == "__main__":
    # Thay đổi đường dẫn đến file của bạn
    file_path = "/home/khai/ros2_test/src/ros2_orb_slam3/trajectories/KeyFrameTrajectory.txt"
    scale_factor = 2.0  # Hệ số nhân tỉ lệ đã dùng trong mã 2D

    print(f"Loading trajectory from: {file_path}")
    positions = load_trajectory(file_path)

    if positions.size == 0:
        print("Không đọc được dữ liệu! Hãy kiểm tra file trajectory.")
    else:
        print(f"Loaded {positions.shape[0]} poses.")

        # --- Áp dụng Hệ số Nhân tỉ lệ ---
        positions *= scale_factor
        print(f"Applied scale factor: {scale_factor}")

        # --- Tịnh tiến toàn bộ quỹ đạo lên 1 đơn vị theo cả 3 trục ---
        positions += np.array([1.0, 1.0, 1.0])
        print("Đã cộng thêm [1, 1, 1] cho mỗi điểm trên quỹ đạo (dịch chuyển đều lên 1 đơn vị).")

        # Vẽ quỹ đạo 3D
        plot_trajectory_3d(positions)
