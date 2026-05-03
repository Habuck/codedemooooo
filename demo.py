# Logistic Sigmoid Regression Demo
# Support for both Python 2 and Python 3
from __future__ import division, print_function, unicode_literals
import numpy as np 
import matplotlib.pyplot as plt

# Thiết lập seed để tái tạo kết quả
np.random.seed(2)

print("=" * 60)
print("LOGISTIC SIGMOID REGRESSION DEMO")
print("=" * 60)

# Dữ liệu gốc: số giờ học và kết quả pass/fail
X = np.array([[0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 1.75, 2.00, 2.25, 2.50, 
              2.75, 3.00, 3.25, 3.50, 4.00, 4.25, 4.50, 4.75, 5.00, 5.50]])
y = np.array([0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1])

print("\nDữ liệu training:")
print(f"  - Số mẫu: {X.shape[1]}")
print(f"  - X (giờ học): {X[0]}")
print(f"  - y (pass=1/fail=0): {y}")

# Mở rộng dữ liệu: thêm hàng 1 cho bias term
X = np.concatenate((np.ones((1, X.shape[1])), X), axis=0)
print(f"\nDữ liệu sau khi thêm bias term:")
print(f"  - Shape: {X.shape}")
print(f"  - X[0]: {X[0]} (bias term)")
print(f"  - X[1]: {X[1]} (feature: giờ học)")


def sigmoid(s):
    """
    Hàm sigmoid: σ(s) = 1 / (1 + e^(-s))
    Chuyển đổi giá trị thực thành xác suất [0, 1]
    """
    return 1 / (1 + np.exp(-s))


def logistic_sigmoid_regression(X, y, w_init, eta, tol=1e-4, max_count=10000):
    """
    Huấn luyện mô hình logistic sigmoid regression sử dụng Stochastic Gradient Descent (SGD)
    
    Args:
        X: Ma trận dữ liệu (d x N) - d là số features, N là số mẫu
        y: Vector nhãn (N,)
        w_init: Vector trọng số khởi tạo (d x 1)
        eta: Learning rate
        tol: Ngưỡng dừng (tolerance)
        max_count: Số lần lặp tối đa
    
    Returns:
        w: Danh sách các vector trọng số qua từng vòng lặp
    """
    w = [w_init]    
    it = 0
    N = X.shape[1]  # Số mẫu
    d = X.shape[0]  # Số features
    count = 0
    check_w_after = 20  # Kiểm tra điều kiện dừng sau mỗi 20 lần cập nhật
    
    print("\nBắt đầu huấn luyện...")
    
    while count < max_count:
        # Trộn dữ liệu ngẫu nhiên
        mix_id = np.random.permutation(N)
        
        for i in mix_id:
            # Lấy một mẫu dữ liệu
            xi = X[:, i].reshape(d, 1)
            yi = y[i]
            
            # Dự đoán với hàm sigmoid
            zi = sigmoid(np.dot(w[-1].T, xi))
            
            # Cập nhật trọng số: w_new = w + eta * (y - z) * x
            w_new = w[-1] + eta * (yi - zi) * xi
            count += 1
            
            # Kiểm tra điều kiện dừng
            if count % check_w_after == 0:                
                if np.linalg.norm(w_new - w[-check_w_after]) < tol:
                    print(f"  ✓ Hội tụ sau {count} lần lặp")
                    return w
            
            w.append(w_new)
    
    print(f"  ✓ Đạt số lần lặp tối đa: {count}")
    return w



eta = 0.05  # Learning rate
d = X.shape[0]
w_init = np.random.randn(d, 1)

print(f"\nTham số huấn luyện:")
print(f"  - Learning rate (eta): {eta}")
print(f"  - Trọng số khởi tạo: {w_init.T}")

w = logistic_sigmoid_regression(X, y, w_init, eta)

print(f"\nTrọng số tối ưu (w*):")
w_optimal = w[-1]
print(f"  - w0 (bias): {w_optimal[0][0]:.6f}")
print(f"  - w1 (weight): {w_optimal[1][0]:.6f}")


# Tính xác suất dự đoán cho tập training
y_pred_prob = sigmoid(np.dot(w[-1].T, X))[0]

print(f"\nXác suất dự đoán (một số mẫu):")
for i in range(0, min(5, len(y_pred_prob))):
    print(f"  - X={X[1, i]:.2f}, y_actual={y[i]}, y_pred_prob={y_pred_prob[i]:.4f}")
print("  ...")

# Chuyển thành nhãn nhị phân (threshold = 0.5)
y_pred = (y_pred_prob >= 0.5).astype(int)
accuracy = np.mean(y_pred == y)
print(f"\nĐộ chính xác trên tập training: {accuracy * 100:.2f}%")


fig, ax = plt.subplots(figsize=(10, 6))

# Vẽ dữ liệu training
X0 = X[1, np.where(y == 0)][0]
y0 = y[np.where(y == 0)]
X1 = X[1, np.where(y == 1)][0]
y1 = y[np.where(y == 1)]

ax.plot(X0, y0, 'ro', markersize=10, label='Fail (y=0)', alpha=0.7)
ax.plot(X1, y1, 'bs', markersize=10, label='Pass (y=1)', alpha=0.7)

# Vẽ đường sigmoid
xx = np.linspace(0, 6, 1000)
w0 = w[-1][0][0]
w1 = w[-1][1][0]
threshold = -w0 / w1
yy = sigmoid(w0 + w1 * xx)

ax.plot(xx, yy, 'g-', linewidth=2.5, label='Sigmoid curve')

# Vẽ điểm threshold (nơi xác suất = 0.5)
ax.plot(threshold, 0.5, 'y^', markersize=12, label=f'Threshold (x={threshold:.2f})')

# Cấu hình biểu đồ
ax.set_xlim([-0.5, 6])
ax.set_ylim([-0.2, 1.2])
ax.set_xlabel('Số giờ học (hours)', fontsize=12, fontweight='bold')
ax.set_ylabel('Xác suất pass', fontsize=12, fontweight='bold')
ax.set_title('Logistic Sigmoid Regression: Dự đoán khả năng Pass/Fail\n' + 
             f'Model: y = sigmoid({w0:.4f} + {w1:.4f}*x)', 
             fontsize=13, fontweight='bold')
ax.legend(loc='best', fontsize=10)
ax.grid(True, alpha=0.3)

# Thêm grid và trang trí
ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, linewidth=1)
ax.axvline(x=threshold, color='yellow', linestyle='--', alpha=0.5, linewidth=1)

plt.tight_layout()
plt.savefig('logistic_regression_visualization.png', dpi=300, bbox_inches='tight')
print("\n✓ Biểu đồ đã được lưu: logistic_regression_visualization.png")

plt.show()


print("\n" + "=" * 60)
print("GIẢI THÍCH KẾT QUẢ")
print("=" * 60)
print(f"\nPhương trình dự đoán:")
print(f"  P(pass) = sigmoid({w0:.4f} + {w1:.4f} * x)")
print(f"\nĐiểm ngưỡng (decision boundary):")
print(f"  Khi P = 0.5: x = {threshold:.4f} giờ")
print(f"\nÝ nghĩa:")
print(f"  - Nếu học < {threshold:.2f} giờ: xác suất fail cao")
print(f"  - Nếu học > {threshold:.2f} giờ: xác suất pass cao")
print(f"  - Hệ số w1 = {w1:.4f} > 0: mối quan hệ thuận chiều")
print(f"    (học nhiều → xác suất pass tăng)")
print("\n" + "=" * 60)