import cv2
import numpy as np

_INTRINSIC_MODELS = None


def _get_intrinsic_models():
    """compphoto/Intrinsic のモデルを1回だけロードしてキャッシュする"""
    global _INTRINSIC_MODELS
    if _INTRINSIC_MODELS is None:
        from intrinsic.pipeline import load_models

        _INTRINSIC_MODELS = load_models("v2")
    return _INTRINSIC_MODELS


def _extract_light_and_shadow_intrinsic(wall_bgr: np.ndarray):
    """
    compphoto/Intrinsic を使って元画像から「光 (ハイライト) と影 (シェーディング) の成分」を抽出する。
    物体本来の色 (hr_alb) を分離し、無彩色の照明マップと反射光マップを返す。
    """
    from intrinsic.pipeline import run_pipeline

    models = _get_intrinsic_models()
    wall_rgb = cv2.cvtColor(np.clip(wall_bgr, 0.0, 1.0), cv2.COLOR_BGR2RGB)
    results = run_pipeline(wall_rgb, models=models)

    shading = results["hr_shd"]
    if shading.ndim == 3:
        # 物体色が混入しないよう輝度成分のみを使用
        shading_gray = cv2.cvtColor(shading.astype(np.float32), cv2.COLOR_RGB2GRAY)
    else:
        shading_gray = shading.astype(np.float32)

    h, w = wall_bgr.shape[:2]
    if shading_gray.shape[:2] != (h, w):
        shading_gray = cv2.resize(shading_gray, (w, h), interpolation=cv2.INTER_LINEAR)

    # 基準明るさ (中央値付近) を 1.0 に揃えて、影 (<1.0) と光 (>1.0) を抽出
    base_level = max(float(np.median(shading_gray)), 1e-4)
    rel_shading = shading_gray / base_level

    shadow_map = np.clip(rel_shading, 0.45, 1.25)[:, :, None]
    specular = np.clip(rel_shading - 1.0, 0.0, 0.6)[:, :, None] * 0.35
    return shadow_map.astype(np.float32), specular.astype(np.float32)


def _extract_light_and_shadow_fallback(wall_gray: np.ndarray):
    """Intrinsic が未インストールの場合の輝度ベースフォールバック"""
    light_eps = 0.08
    local_mean = cv2.GaussianBlur(wall_gray, (101, 101), 0)
    shadow_map = np.expand_dims((wall_gray + light_eps) / (local_mean + light_eps), axis=2)
    shadow_map = np.clip(shadow_map, 0.45, 1.25)
    specular = np.expand_dims(np.maximum(0.0, wall_gray - local_mean) * 0.25, axis=2)
    return shadow_map.astype(np.float32), specular.astype(np.float32)


def refine_Image_merge(
    wall_path,
    shape_path,
    opacity=1.0,
    wear_amount=0.15,
):
    # 1. 画像読み込み（壁はBGR、図形はBGRAで読み込む）
    wall = cv2.imread(wall_path).astype(np.float32) / 255.0
    shape = cv2.imread(shape_path, cv2.IMREAD_UNCHANGED).astype(np.float32) / 255.0

    # サイズが異なる場合は図形を壁に合わせる
    if wall.shape[:2] != shape.shape[:2]:
        shape = cv2.resize(shape, (wall.shape[1], wall.shape[0]), interpolation=cv2.INTER_AREA)

    wall_gray = cv2.cvtColor(wall, cv2.COLOR_BGR2GRAY)
    shape_bgr = shape[:, :, :3]
    alpha = shape[:, :, 3]

    # 2. モルフォロジー・クロージングによる溝の透過とかすれマスクの生成
    eps = 0.05

    # 暗い溝（目地やヒビ）は塗料が乗らないようにマスクを削る
    crevice_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    crevice_ref = cv2.morphologyEx(wall_gray, cv2.MORPH_CLOSE, crevice_kernel)
    crevice_ratio = (wall_gray + eps) / (crevice_ref + eps)
    crevice_mask = np.clip((crevice_ratio - 0.45) / 0.40, 0.0, 1.0)

    # 微細な凹み・ザラつきからかすれマスクを生成
    detail_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    detail_ref = cv2.morphologyEx(wall_gray, cv2.MORPH_CLOSE, detail_kernel)
    detail_ratio = (wall_gray + eps) / (detail_ref + eps)
    wear_drop = np.maximum(0.0, 1.0 - detail_ratio)
    wear_mask = np.clip(1.0 - wear_drop * (wear_amount * 18.0), 0.0, 1.0)

    # マスクを統合し、エッジをわずかにぼかす
    combined_alpha = alpha * crevice_mask * wear_mask
    final_alpha = cv2.GaussianBlur(combined_alpha, (3, 3), 0) * opacity
    final_alpha = np.expand_dims(final_alpha, axis=2)

    # 3. Intrinsic AI による光と影の成分の抽出・転写 (未導入時は従来方式にフォールバック)
    try:
        shadow_map, specular = _extract_light_and_shadow_intrinsic(wall)
    except ImportError:
        shadow_map, specular = _extract_light_and_shadow_fallback(wall_gray)

    painted_bgr = np.clip(shape_bgr * shadow_map + specular, 0.0, 1.0)

    # 4. 最終合成
    result = wall * (1.0 - final_alpha) + painted_bgr * final_alpha
    result = np.clip(result * 255.0, 0, 255).astype(np.uint8)

    return result
