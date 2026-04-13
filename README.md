# 图片溯源检索（剪切 + 缩放）

本项目是一个本地 Web 工具：用户上传一张可能经过剪切/缩放的图片，在 `./library` 图库中检索最可能来源图，默认返回 Top-3。

## 技术方案

- ORB 特征提取
- BFMatcher KNN 匹配 + Lowe Ratio Test
- RANSAC（`findHomography`）内点过滤
- 小截图自适应阈值 + 弱匹配兜底评分
- 评分规则：`score = inliers / good_matches`，并输出匹配统计

## 目录约定

- `library/`：放图库图片（建议 `.png`）
- `uploads/`：运行时上传缓存（自动创建）
- `static/results/`：可视化输出（自动创建）

## 安装

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 启动

```bash
python app.py
```

访问：`http://127.0.0.1:5000`

## 健康检查

```bash
curl http://127.0.0.1:5000/health
```

返回索引状态、图库总数、可用特征数量、跳过文件列表等信息。

## 使用说明

1. 将图库图片放入 `library/`。
2. 打开网页上传查询图（支持 png/jpg/jpeg）。
3. 也可点击“粘贴图片区域”后按 `Ctrl+V`，粘贴截图后会自动检索。
4. 可勾选“生成匹配可视化”，查看关键点匹配连线结果。
5. 页面显示 Top-3 候选、分数、good matches、inliers、置信度。

## 阈值调优（小范围截图）

可在 `config.py` 调整以下参数：

- `MIN_GOOD_MATCHES`、`MIN_INLIERS`：常规截图阈值
- `SMALL_QUERY_KEYPOINTS`、`MIN_GOOD_MATCHES_SMALL`、`MIN_INLIERS_SMALL`：小截图自适应阈值
- `FALLBACK_MIN_GOOD_MATCHES`：极小截图弱匹配下限
