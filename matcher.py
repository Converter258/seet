from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class LibraryFeature:
    filename: str
    path: Path
    keypoints: list[cv2.KeyPoint]
    descriptors: np.ndarray


class ImageMatcher:
    def __init__(
        self,
        library_dir: Path,
        orb_nfeatures: int,
        ratio_test: float,
        ransac_reproj_threshold: float,
        min_good_matches: int,
        min_inliers: int,
        small_query_keypoints: int,
        min_good_matches_small: int,
        min_inliers_small: int,
        min_inlier_ratio: float,
        fallback_min_good_matches: int,
    ) -> None:
        self.library_dir = library_dir
        self.ratio_test = ratio_test
        self.ransac_reproj_threshold = ransac_reproj_threshold
        self.min_good_matches = min_good_matches
        self.min_inliers = min_inliers
        self.small_query_keypoints = small_query_keypoints
        self.min_good_matches_small = min_good_matches_small
        self.min_inliers_small = min_inliers_small
        self.min_inlier_ratio = min_inlier_ratio
        self.fallback_min_good_matches = fallback_min_good_matches

        self.orb = cv2.ORB_create(nfeatures=orb_nfeatures)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        self.features: list[LibraryFeature] = []
        self.library_total = 0
        self.indexed_count = 0
        self.skipped_files: list[str] = []
        self.last_error: str | None = None

    def build_index(self) -> None:
        self.features.clear()
        self.skipped_files.clear()
        self.last_error = None

        if not self.library_dir.exists():
            self.library_total = 0
            self.indexed_count = 0
            self.last_error = f"图库目录不存在: {self.library_dir}"
            return

        image_paths = sorted(
            [
                path
                for path in self.library_dir.iterdir()
                if path.is_file() and path.suffix.lower() == ".png"
            ],
            key=lambda p: p.name.lower(),
        )
        self.library_total = len(image_paths)

        for image_path in image_paths:
            gray = _read_image(image_path, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                self.skipped_files.append(image_path.name)
                continue

            keypoints, descriptors = self.orb.detectAndCompute(gray, None)
            if descriptors is None or len(keypoints) < 4:
                self.skipped_files.append(image_path.name)
                continue

            self.features.append(
                LibraryFeature(
                    filename=image_path.name,
                    path=image_path,
                    keypoints=keypoints,
                    descriptors=descriptors,
                )
            )

        self.indexed_count = len(self.features)

    def search(
        self,
        query_gray: np.ndarray,
        top_k: int,
        visualize: bool = False,
        query_color: np.ndarray | None = None,
        visualization_dir: Path | None = None,
        visualization_prefix: str = "query",
    ) -> dict[str, Any]:
        if self.indexed_count == 0:
            return {
                "query_meta": {
                    "width": int(query_gray.shape[1]),
                    "height": int(query_gray.shape[0]),
                    "status": "no_index",
                },
                "results": [],
                "message": "图库尚未建立可用索引，请检查 ./library 中是否有可识别的 PNG 图片。",
            }

        query_keypoints, query_descriptors = self.orb.detectAndCompute(query_gray, None)
        if query_descriptors is None or len(query_keypoints) < 2:
            return {
                "query_meta": {
                    "width": int(query_gray.shape[1]),
                    "height": int(query_gray.shape[0]),
                    "status": "no_feature",
                },
                "results": [],
                "message": "上传图片特征极少，无法匹配，请尽量截取更多纹理区域。",
            }

        if len(query_keypoints) <= self.small_query_keypoints:
            active_min_good = self.min_good_matches_small
            active_min_inliers = self.min_inliers_small
        else:
            active_min_good = self.min_good_matches
            active_min_inliers = self.min_inliers

        raw_results: list[dict[str, Any]] = []
        for item in self.features:
            try:
                knn_matches = self.matcher.knnMatch(query_descriptors, item.descriptors, k=2)
            except cv2.error:
                continue

            good_matches = []
            for pair in knn_matches:
                if len(pair) < 2:
                    continue
                first, second = pair
                if first.distance < self.ratio_test * second.distance:
                    good_matches.append(first)

            if len(good_matches) < self.fallback_min_good_matches:
                continue

            match_mode = "fallback"
            inlier_ratio = 0.0
            inlier_mask = [1 for _ in good_matches]
            inliers = 0

            if len(good_matches) >= 4:
                src_points = np.float32(
                    [query_keypoints[m.queryIdx].pt for m in good_matches]
                ).reshape(-1, 1, 2)
                dst_points = np.float32(
                    [item.keypoints[m.trainIdx].pt for m in good_matches]
                ).reshape(-1, 1, 2)

                homography, mask = cv2.findHomography(
                    src_points,
                    dst_points,
                    cv2.RANSAC,
                    self.ransac_reproj_threshold,
                )
                if homography is not None and mask is not None:
                    inlier_mask = mask.ravel().astype(int).tolist()
                    inliers = int(sum(inlier_mask))
                    if inliers >= 4:
                        inlier_ratio = inliers / len(good_matches)
                        score = inlier_ratio
                        match_mode = "homography"
                    else:
                        score = _fallback_score(good_matches, len(query_keypoints))
                else:
                    score = _fallback_score(good_matches, len(query_keypoints))
            else:
                score = _fallback_score(good_matches, len(query_keypoints))

            if match_mode == "homography":
                is_reliable = (
                    len(good_matches) >= active_min_good
                    and inliers >= active_min_inliers
                    and inlier_ratio >= self.min_inlier_ratio
                )
            else:
                fallback_reliable_good = max(self.fallback_min_good_matches + 1, active_min_good - 1)
                is_reliable = len(good_matches) >= fallback_reliable_good and score >= 0.30

            raw_results.append(
                {
                    "filename": item.filename,
                    "score": float(score),
                    "good_matches": len(good_matches),
                    "inliers": inliers,
                    "inlier_ratio": float(inlier_ratio),
                    "match_mode": match_mode,
                    "is_reliable": is_reliable,
                    "_feature": item,
                    "_good_matches": good_matches,
                    "_inlier_mask": inlier_mask,
                }
            )

        raw_results.sort(
            key=lambda r: (
                r["match_mode"] == "homography",
                r["score"],
                r["inliers"],
                r["good_matches"],
            ),
            reverse=True,
        )
        top_results = raw_results[:top_k]

        if visualize and query_color is not None and visualization_dir is not None:
            visualization_dir.mkdir(parents=True, exist_ok=True)
            for index, result in enumerate(top_results, start=1):
                draw = self._draw_matches(
                    query_color=query_color,
                    query_keypoints=query_keypoints,
                    library_feature=result["_feature"],
                    good_matches=result["_good_matches"],
                    inlier_mask=result["_inlier_mask"],
                )
                if draw is None:
                    continue
                output_name = f"{visualization_prefix}_top{index}.jpg"
                output_path = visualization_dir / output_name
                cv2.imwrite(str(output_path), draw)
                result["visualization"] = f"results/{output_name}"

        for result in top_results:
            result.pop("_feature", None)
            result.pop("_good_matches", None)
            result.pop("_inlier_mask", None)

        if not top_results:
            message = "未找到可能来源图，请尝试更完整或更清晰的查询图片。"
        elif not top_results[0]["is_reliable"]:
            if top_results[0]["match_mode"] == "fallback":
                message = "已找到候选结果（小范围截图弱匹配），建议人工复核。"
            else:
                message = "找到候选图片，但当前结果置信度较低，请人工复核。"
        else:
            message = "已找到高置信度候选结果。"

        return {
            "query_meta": {
                "width": int(query_gray.shape[1]),
                "height": int(query_gray.shape[0]),
                "status": "ok",
            },
            "results": top_results,
            "message": message,
        }

    def _draw_matches(
        self,
        query_color: np.ndarray,
        query_keypoints: list[cv2.KeyPoint],
        library_feature: LibraryFeature,
        good_matches: list[cv2.DMatch],
        inlier_mask: list[int],
    ) -> np.ndarray | None:
        library_color = _read_image(library_feature.path, cv2.IMREAD_COLOR)
        if library_color is None:
            return None
        return cv2.drawMatches(
            query_color,
            query_keypoints,
            library_color,
            library_feature.keypoints,
            good_matches,
            None,
            matchesMask=inlier_mask,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )


def _read_image(path: Path, flag: int) -> np.ndarray | None:
    try:
        file_bytes = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if file_bytes.size == 0:
        return None
    return cv2.imdecode(file_bytes, flag)


def _fallback_score(good_matches: list[cv2.DMatch], query_keypoints_count: int) -> float:
    if not good_matches:
        return 0.0
    mean_distance = float(np.mean([match.distance for match in good_matches]))
    distance_quality = max(0.0, 1.0 - min(mean_distance / 90.0, 1.0))
    coverage = min(len(good_matches) / max(1, query_keypoints_count), 1.0)
    return 0.60 * coverage + 0.40 * distance_quality
