from __future__ import annotations

import uuid
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

import config
from matcher import ImageMatcher


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH

    config.LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    config.VISUALIZATION_DIR.mkdir(parents=True, exist_ok=True)

    matcher = ImageMatcher(
        library_dir=config.LIBRARY_DIR,
        orb_nfeatures=config.ORB_NFEATURES,
        ratio_test=config.RATIO_TEST,
        ransac_reproj_threshold=config.RANSAC_REPROJ_THRESHOLD,
        min_good_matches=config.MIN_GOOD_MATCHES,
        min_inliers=config.MIN_INLIERS,
        small_query_keypoints=config.SMALL_QUERY_KEYPOINTS,
        min_good_matches_small=config.MIN_GOOD_MATCHES_SMALL,
        min_inliers_small=config.MIN_INLIERS_SMALL,
        min_inlier_ratio=config.MIN_INLIER_RATIO,
        fallback_min_good_matches=config.FALLBACK_MIN_GOOD_MATCHES,
    )
    matcher.build_index()

    def render_index_page(
        *,
        results,
        query_meta,
        message,
        error,
    ):
        return render_template(
            "index.html",
            results=results,
            query_meta=query_meta,
            message=message,
            error=error,
            top_k=config.TOP_K,
            indexed_count=matcher.indexed_count,
            library_total=matcher.library_total,
            skipped_files=matcher.skipped_files,
            last_error=matcher.last_error,
        )

    @app.get("/")
    def index():
        return render_index_page(
            results=None,
            query_meta=None,
            message=None,
            error=None,
        )

    @app.get("/health")
    def health():
        if matcher.indexed_count > 0:
            status = "ok"
        elif matcher.library_total == 0:
            status = "library_empty"
        else:
            status = "no_usable_feature"

        return jsonify(
            {
                "status": status,
                "library_total": matcher.library_total,
                "indexed_count": matcher.indexed_count,
                "skipped_files": matcher.skipped_files,
                "last_error": matcher.last_error,
            }
        )

    @app.get("/uploads/<path:filename>")
    def uploaded_file(filename: str):
        return send_from_directory(config.UPLOAD_DIR, filename)

    @app.get("/library/<path:filename>")
    def library_file(filename: str):
        return send_from_directory(config.LIBRARY_DIR, filename)

    @app.post("/search")
    def search():
        pasted = request.files.get("pasted_image")
        uploaded = request.files.get("image")
        visualize = request.form.get("visualize") == "on"

        source = ""
        selected = None
        original_name = ""
        extension = ".png"

        if pasted is not None and pasted.filename:
            source = "pasted"
            selected = pasted
            extension = _extension_from_mimetype(pasted.mimetype)
            if not extension:
                safe_name = secure_filename(pasted.filename)
                extension = Path(safe_name).suffix.lower() or ".png"
            original_name = f"pasted{extension}"
        elif uploaded is not None and uploaded.filename:
            if not _allowed_file(uploaded.filename):
                return render_index_page(
                    results=[],
                    query_meta=None,
                    message=None,
                    error="仅支持 png/jpg/jpeg 图片上传。",
                )

            source = "file"
            selected = uploaded
            safe_name = secure_filename(uploaded.filename)
            extension = Path(safe_name).suffix.lower() or ".png"
            original_name = uploaded.filename
        else:
            return render_index_page(
                results=[],
                query_meta=None,
                message=None,
                error="请先选择文件或在粘贴区域粘贴图片后再提交。",
            )

        file_bytes = selected.read() if selected is not None else b""
        if not file_bytes:
            return render_index_page(
                results=[],
                query_meta=None,
                message=None,
                error="未读取到图片内容，请重试。",
            )

        np_buffer = np.frombuffer(file_bytes, dtype=np.uint8)
        query_color = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
        if query_color is None:
            return render_index_page(
                results=[],
                query_meta=None,
                message=None,
                error="图片读取失败，请确认文件未损坏。",
            )

        query_gray = cv2.cvtColor(query_color, cv2.COLOR_BGR2GRAY)

        token = uuid.uuid4().hex[:12]
        saved_name = f"{token}{extension}"
        saved_path = config.UPLOAD_DIR / saved_name
        cv2.imwrite(str(saved_path), query_color)

        search_output = matcher.search(
            query_gray=query_gray,
            top_k=config.TOP_K,
            visualize=visualize,
            query_color=query_color,
            visualization_dir=config.VISUALIZATION_DIR if visualize else None,
            visualization_prefix=token,
        )

        query_meta = search_output["query_meta"]
        query_meta["filename"] = original_name
        query_meta["source"] = source
        query_meta["uploaded_url"] = f"/uploads/{saved_name}"
        query_meta["visualize"] = visualize
        for result in search_output["results"]:
            result["library_url"] = f"/library/{result['filename']}"

        return render_index_page(
            results=search_output["results"],
            query_meta=query_meta,
            message=search_output["message"],
            error=None,
        )

    @app.errorhandler(413)
    def request_too_large(_error):
        return (
            render_index_page(
                results=[],
                query_meta=None,
                message=None,
                error="上传图片过大，请控制在 10MB 以内。",
            ),
            413,
        )

    return app


def _allowed_file(filename: str) -> bool:
    if "." not in filename:
        return False
    extension = filename.rsplit(".", 1)[1].lower()
    return extension in config.ALLOWED_EXTENSIONS


def _extension_from_mimetype(mimetype: str | None) -> str:
    if not mimetype:
        return ""
    mapping = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/jpg": ".jpg",
    }
    return mapping.get(mimetype.lower(), "")


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
