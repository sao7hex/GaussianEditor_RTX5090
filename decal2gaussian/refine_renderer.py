import cv2
import numpy as np

def refine_Image_merge(wall_path, shape_path, opacity=0.9, displace_strength=1.5, wear_amount=0.15):
    # 1. 画像読み込み（壁はBGR、図形はBGRAで読み込む）
    wall = cv2.imread(wall_path).astype(np.float32) / 255.0
    shape = cv2.imread(shape_path, cv2.IMREAD_UNCHANGED).astype(np.float32) / 255.0

    # サイズが異なる場合は図形を壁に合わせる
    if wall.shape[:2] != shape.shape[:2]:
        shape = cv2.resize(shape, (wall.shape[1], wall.shape[0]), interpolation=cv2.INTER_AREA)

    h, w = wall.shape[:2]
    wall_gray = cv2.cvtColor(wall, cv2.COLOR_BGR2GRAY)

    # 暗い素材でも凹凸を拾えるよう対数圧縮した輝度を作成（完全な黒では勾配0のまま）
    log_scale = 0.08
    norm_gray = (np.log1p(wall_gray / log_scale) / np.log1p(1.0 / log_scale)).astype(np.float32)

    # 2. 壁の微細な凹凸に合わせて図形を数ピクセル歪ませる（Displace処理）
    # 細かいノイズ成分（高周波）と大きな凹凸を抽出
    blur_gray = cv2.GaussianBlur(norm_gray, (9, 9), 0)
    grad_x = cv2.Sobel(blur_gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blur_gray, cv2.CV_32F, 0, 1, ksize=3)

    map_x, map_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x += grad_x * displace_strength
    map_y += grad_y * displace_strength
    shape_displaced = cv2.remap(shape, map_x, map_y, interpolation=cv2.INTER_LINEAR)

    shape_bgr = shape_displaced[:, :, :3]
    alpha = shape_displaced[:, :, 3]

    # 3. 溝の透過と「かすれ（経年劣化）」の生成（局所的な相対比ベース）
    # モルフォロジー・クロージングで周囲の基準面を推定することで、
    # 黒背景や暗い物体でも消えず、かつ輪郭にハローを出さずに実際の溝・微細凹みだけを透過させる
    eps = 0.05

    # 壁の暗い溝（レンガの目地や深いヒビ）は塗料が乗らないようにマスクを削る
    crevice_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    crevice_ref = cv2.morphologyEx(wall_gray, cv2.MORPH_CLOSE, crevice_kernel)
    crevice_ratio = (wall_gray + eps) / (crevice_ref + eps)
    crevice_mask = np.clip((crevice_ratio - 0.45) / 0.40, 0.0, 1.0)

    # 壁表面の細かな凹凸（微細凹み・ザラつき）から不規則なかすれマスクを生成
    detail_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    detail_ref = cv2.morphologyEx(wall_gray, cv2.MORPH_CLOSE, detail_kernel)
    detail_ratio = (wall_gray + eps) / (detail_ref + eps)
    wear_drop = np.maximum(0.0, 1.0 - detail_ratio)
    wear_mask = np.clip(1.0 - wear_drop * (wear_amount * 18.0), 0.0, 1.0)

    # マスクを統合し、エッジをわずかにぼかしてデジタル特有の硬さを消す
    combined_alpha = alpha * crevice_mask * wear_mask
    final_alpha = cv2.GaussianBlur(combined_alpha, (3, 3), 0) * opacity
    final_alpha = np.expand_dims(final_alpha, axis=2)

    # 4. 壁の陰影・照明（ライティング）と表面ハイライトの転写
    # 分子・分母の両方にバイアスを足すことで、黒背景(0/0)でも暗く沈まず、
    # 明るい壁でも暗い素材でも局所的な凹凸・影が自然に浮き出る
    light_eps = 0.08
    local_mean = cv2.GaussianBlur(wall_gray, (101, 101), 0)
    lighting_map = np.expand_dims((wall_gray + light_eps) / (local_mean + light_eps), axis=2)
    lighting_map = np.clip(lighting_map, 0.45, 1.25)

    # 表面の局所的なハイライト（光沢・反射）をわずかにペイント上に乗せる
    local_mean_bgr = cv2.GaussianBlur(wall, (101, 101), 0)
    specular = np.maximum(0.0, wall - local_mean_bgr) * 0.25

    # 陰影とハイライトを適用したペイント色
    painted_bgr = np.clip(shape_bgr * lighting_map + specular, 0.0, 1.0)

    # 5. 最終合成
    result = wall * (1.0 - final_alpha) + painted_bgr * final_alpha
    result = np.clip(result * 255.0, 0, 255).astype(np.uint8)

    return result

# 実行例
# out = blend_paint_texture("wall.jpg", "shape.png", opacity=0.92, displace_strength=2.0, wear_amount=0.12)
# cv2.imwrite("painted_wall.jpg", out)
