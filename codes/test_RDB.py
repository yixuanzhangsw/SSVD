import torch
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
from models.archs.RDB import RDNFeatureExtractor

# 加载并预处理图像
def load_image(image_path):
    img = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((256, 448)),  # 可以根据需要调整图像大小
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # 适配ResNet标准
    ])
    return transform(img).unsqueeze(0)  # 增加batch维度

# 反标准化
def unnormalize(tensor, mean, std):
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)  # 反标准化
    return tensor

# 可视化特征图（添加颜色映射）
def visualize_features(features, num_columns=8):
    num_features = features.shape[1]
    num_rows = (num_features + num_columns - 1) // num_columns  # 计算行数

    fig, axes = plt.subplots(num_rows, num_columns, figsize=(15, num_rows * 2))
    axes = axes.flatten()

    # 取消归一化
    features = unnormalize(features, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    for i in range(num_features):
        ax = axes[i]
        feature_map = features[0, i].detach().cpu().numpy()

        if feature_map.ndim == 3:  # 如果特征图有 3 个维度（C, H, W）
            # 使用热图的方式来显示每个通道的特征
            ax.imshow(feature_map.transpose(1, 2, 0))  # 转换为 H x W x C
        else:  # 如果是单通道特征图，直接显示
            ax.imshow(feature_map, cmap='jet')  # 使用jet颜色映射
        ax.axis('off')

    for i in range(num_features, len(axes)):
        axes[i].axis('off')

    plt.show()

# 测试模型并可视化特征
def test_rdb_visualization(image_path):
    # 加载图像
    img_tensor = load_image(image_path)

    # 初始化RDB模型
    rdb = RDNFeatureExtractor(num_channels=3, num_features=64, growth_rate=64, num_blocks=4, num_layers=3)  # 根据你的RDB模型参数设置

    # 将图像传入RDB模型
    with torch.no_grad():
        features = rdb(img_tensor)  # 这里返回的是经过RDB处理后的特征图

    # 可视化第1个RDB块的输出特征图
    visualize_features(features)

# 运行可视化
if __name__ == '__main__':
    image_path = r"D:\gehang_experiment\im3.png"  # 替换为你要测试的图片路径
    test_rdb_visualization(image_path)
