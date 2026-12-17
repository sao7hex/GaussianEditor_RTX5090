import cv2
import numpy as np

def refine_Image_merge(
    wall_path,
    shape_path,
    opacity=1.0,
    displace_strength=1.5,
    wear_amount=0.15,
    saturation_scale=0.92,
    env_blend=0.0,
    black_lift=0.35,
):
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

    # 4. デカール周辺リングの黒浮き合わせ (無彩色の黒レベルのみを参照し、背景の固有色が移らないようにする)
    fg_mask = (alpha > 0.05).astype(np.uint8)
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    ring_mask = (cv2.dilate(fg_mask, ring_kernel) - fg_mask) > 0
    if np.any(ring_mask):
        ring_pixels = wall[ring_mask]
        ring_gray = wall_gray[ring_mask]
        black_level = float(np.percentile(ring_gray, 5))
        shape_bgr = black_level * black_lift + shape_bgr * (1.0 - black_level * black_lift)
        if env_blend > 0.0:
            ring_mean_bgr = np.mean(ring_pixels, axis=0)
            shape_bgr = shape_bgr * (1.0 - env_blend) + ring_mean_bgr * env_blend

    # 5. 彩度の調整 (CG特有の鮮やかさを抑えて写真に馴染ませる)
    hsv = cv2.cvtColor(np.clip(shape_bgr, 0.0, 1.0).astype(np.float32), cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation_scale, 0.0, 1.0)
    shape_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # 6. 壁の陰影・照明（ライティング）と表面ハイライトの転写
    # 背景の固有色（赤など）が白いデカールに移らないよう、輝度 (wall_gray) ベースで陰影と光沢を計算する
    light_eps = 0.08
    local_mean = cv2.GaussianBlur(wall_gray, (101, 101), 0)
    lighting_map = np.expand_dims((wall_gray + light_eps) / (local_mean + light_eps), axis=2)
    lighting_map = np.clip(lighting_map, 0.45, 1.25)

    # 表面の局所的なハイライト（光沢・反射）を無彩色としてわずかにペイント上に乗せる
    specular = np.expand_dims(np.maximum(0.0, wall_gray - local_mean) * 0.25, axis=2)

    # 陰影とハイライトを適用したペイント色
    painted_bgr = np.clip(shape_bgr * lighting_map + specular, 0.0, 1.0)

    # 7. 最終合成
    result = wall * (1.0 - final_alpha) + painted_bgr * final_alpha
    result = np.clip(result * 255.0, 0, 255).astype(np.uint8)

    return result

# 実行例
# out = blend_paint_texture("wall.jpg", "shape.png", opacity=0.92, displace_strength=2.0, wear_amount=0.12)
# cv2.imwrite("painted_wall.jpg", out)
