import matplotlib.pyplot as plt
import numpy as np

def load_trajectory(file_path):
    """Load ORB-SLAM3 trajectory file (timestamp tx ty tz qx qy qz qw)."""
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


def compute_ate_re_y_only(est_positions, gt_positions=None):
    """
    Tính ATE và RE chỉ theo trục Y.
    Nếu không có ground truth, giả sử quỹ đạo chuẩn nằm trên trục X (y_gt = 0).
    """
    y_est = est_positions[:, 1]
    if gt_positions is not None:
        y_gt = gt_positions[:, 1]
    else:
        y_gt = np.zeros_like(y_est)

    # --- ATE ---
    ate_errors = y_est - y_gt
    ate_rmse = np.sqrt(np.mean(ate_errors ** 2))

    # --- RE ---
    delta_est = np.diff(y_est)
    delta_gt = np.diff(y_gt)
    re_errors = np.abs(delta_est - delta_gt)
    re_mean = np.mean(re_errors)
    re_std = np.std(re_errors)

    print("\n=== Evaluation (Y-axis only) ===")
    print(f"ATE_RMSE_y = {ate_rmse:.4f} m")
    print(f"RE_mean_y  = {re_mean:.4f} m")
    print(f"RE_std_y   = {re_std:.4f} m")

    return ate_rmse, re_mean, re_std, ate_errors, re_errors


def plot_trajectory_y(est_positions, gt_positions=None):
    plt.figure(figsize=(12, 6))

    # --- Quỹ đạo ---
    plt.plot(est_positions[:, 0], est_positions[:, 1], 'b-', label='Estimated trajectory')
    x_min, x_max = est_positions[:, 0].min(), est_positions[:, 0].max()

    # --- Đường tham chiếu ---
    if gt_positions is not None:
        plt.plot(gt_positions[:, 0], gt_positions[:, 1], 'g--', label='Ground truth')
    else:
        plt.plot([x_min, x_max], [0, 0], 'k--', label='Reference (y=0)')

    # --- Tính sai số ---
    ate_rmse, re_mean, re_std, _, _ = compute_ate_re_y_only(est_positions, gt_positions)

    # --- Ghi thông tin ---
    plt.text(0.05, 0.95,
             f"ATE_RMSE_y = {ate_rmse:.3f} m\n"
             f"RE_mean_y  = {re_mean:.3f} m\n"
             f"RE_std_y   = {re_std:.3f} m",
             transform=plt.gca().transAxes,
             fontsize=12, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.title("ATE & RE ")
    plt.xlabel("X [m]")
    plt.ylabel("Y [m]")
    plt.legend()
    plt.grid(True)
    plt.axis('equal')
    plt.show()


if __name__ == "__main__":
    # File quỹ đạo ORB-SLAM3
    file_path = "/home/khai/ros2_test/src/ros2_orb_slam3/trajectories/KeyFrameTrajectory.txt"
    print(f"Loading estimated trajectory: {file_path}")
    est_positions = load_trajectory(file_path)

    if est_positions.size == 0:
        print("Không đọc được dữ liệu!")
    else:
        print(f"Loaded {est_positions.shape[0]} poses.")
        # Scale nếu cần
        scale = 4.0
        est_positions *= scale

        # Nếu có ground truth thì load thêm ở đây, ví dụ:
        # gt_positions = load_trajectory("D:/saisso/groundtruth.txt")
        gt_positions = None

        # Vẽ và tính sai số
        plot_trajectory_y(est_positions, gt_positions)
