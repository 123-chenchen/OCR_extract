# căn chỉnh ảnh bằng paddleX OCR 
from pathlib import Path
import shutil
import cv2
from paddlex import create_pipeline
import cvs

def _find_latest_image(folder: Path):
    exts = ["*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp"]
    files = []
    for ext in exts:
        files.extend(folder.glob(ext))
        files.extend(folder.glob(f"**/{ext}"))
    files = sorted(set(files), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def _crop_right_panel_from_preview(preview_path: Path, out_path: Path):
    img = cv2.imread(str(preview_path))
    if img is None:
        raise RuntimeError(f"Không đọc được preview image: {preview_path}")

    h, w = img.shape[:2]

    # preview có 3 cột: Original | Rotated | Unwarping
    x1 = int(w * 2 / 3)
    cropped = img[:, x1:w]

    # cắt caption dưới
    bottom_cut = int(h * 0.06)
    if bottom_cut > 0 and h - bottom_cut > 20:
        cropped = cropped[: h - bottom_cut, :]

    cv2.imwrite(str(out_path), cropped)


def normalize_image(
    input_path: str,
    use_doc_orientation_classify: bool = True,
    use_doc_unwarping: bool = True,
):
    input_path = Path(input_path)

    # lưu ảnh normalized cùng thư mục ảnh gốc
    normalized_path = input_path.parent / "normalized.png"

    # thư mục tạm
    tmp_dir = input_path.parent / "_doc_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    doc_pipeline = create_pipeline(pipeline="doc_preprocessor")

    doc_res = next(
        doc_pipeline.predict(
            str(input_path),
            use_doc_orientation_classify=use_doc_orientation_classify,
            use_doc_unwarping=use_doc_unwarping,
        )
    )

    data = getattr(doc_res, "json", None)
    if isinstance(data, dict):
        for key in ("output_img", "output_image", "output_path", "doctr_preprocessing_image"):
            val = data.get(key)
            if isinstance(val, str) and Path(val).exists():
                shutil.copy(str(val), str(normalized_path))
                print(f"Saved normalized image: {normalized_path}")
                return str(normalized_path)

    # fallback: save preview rồi crop
    doc_res.save_to_img(str(tmp_dir))
    preview_path = _find_latest_image(tmp_dir)

    if preview_path is None:
        raise RuntimeError("Không tìm thấy ảnh preview từ doc_preprocessor.")

    _crop_right_panel_from_preview(preview_path, normalized_path)

    print(f"Saved normalized image: {normalized_path}")
    return str(normalized_path)


if __name__ == "__main__":
    normalize_image(
        input_path="image.png",
        use_doc_orientation_classify=True,
        use_doc_unwarping=True,
    )