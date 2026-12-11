# 集成与迁移指南

首次构建和运行示例见[项目首页](../README.md)。C、Python 和 Rust 接入方法见[语言示例](../examples/README.md)。

## 运行库与模型版本

- C ABI 版本由 `vf_shape_abi_version()` 查询，当前版本为 **3**。调用约定、结构体和错误码以 [C ABI 头文件](../include/shape_matching.h) 为准。
- Python 和 Rust 绑定根据 `SHAPE_SDK_RUNTIME` 定位运行库。仓内开发可使用缺省的 `dist/runtime`。部署时应随绑定分发整套运行库，保留 `runtime-manifest.json` 中的文件哈希和构建标识。
- 使用 OpenCV 5 构建的当前引擎在新模型中记录 OpenCV 版本。带版本标记的模型在版本不匹配时会返回 `VF_SHAPE_MODEL_OPENCV_MISMATCH`。当前运行库可加载符合其他校验规则的无版本标记旧模型。
- 可通过 `vf_shape_runtime_opencv_version` 和 `vf_shape_model_opencv_version` 查询版本。旧运行库拒绝含有新版本标记的模型。升级时用同一套新运行库训练和匹配。

## 训练容量与性能验证

训练预算受姿态个数、工作画布尺寸和像素总量限制。可使用 `estimate_training` 或 `estimate_training_ex` 在训练前查询预算。具体上限与错误参数以 [C ABI 头文件](../include/shape_matching.h) 为准。

[角度覆盖基准](../benchmarks/capacity/angle_coverage.py)默认使用合成帧。采用经授权的外部样本时，可同时传入 `--real-dir` 与 `--real-manifest`，并用可重复的 `--reference` 指定样本。影响结果的条件包括训练模板、目标材质、拍摄环境、角度范围和匹配阈值。选择角度档距时，以实际样本上测得的召回、误报和耗时为准。

## 多边形模板能力（ABI v3）

在矩形 ROI 之外支持任意多边形训练掩码（外环+洞），位姿/预算/导出/加载/匹配
全部复用矩形路径（外环外接矩形即 ROI），矩形训练零行为变化。

```python
from shape_sdk import train_polygon_model, suggest_contours

# 自动轮廓提取建议（Canny→外轮廓→多边形逼近，确定性；返回顶点集合）
suggestions = suggest_contours(reference_bgr)          # 或 roi_hint=(x, y, w, h)

# 训练：outline 3–64 顶点任意绕向（SDK 归一）；洞 ≤8、每洞面积 ≥64px²
# 且完全在外环内；角度/缩放/阈值语义与 train_model 同名参数一致
data = train_polygon_model(reference_bgr, outline, holes=[hole],
                           angle_min=-30, angle_max=30, angle_step=15,
                           scale_min=1.0, scale_max=1.0, scale_step=1.0)
model = NativeModel(data)
model.polygon_metadata   # {"outline": [...], "hole_count": 1}（矩形资产回退 ROI 四角、洞数 0）
```

Rust 绑定同构：`train_polygon_model` / `suggest_contours` / `Model::polygon_metadata`
（`PolygonTrainParams` / `PolygonVertex` / `PolygonMetadata`）。

- **几何合同**：顶点须落在参考图坐标域内；外环不得自交或退化；外接矩形满足
  24..4096 像素合同并作为姿态/画布/像素预算记账基（短边 <48px 时两级粗层无法
  满足最小 ROI 合同，与矩形训练同一行为）；洞语义=训练特征提取期掩蔽
  （洞内像素不产特征），洞间重叠按并集掩蔽不校验
- **错误码**：几何非法返回 `VF_SHAPE_INVALID_POLYGON(17)`，params 为
  [细分类型, 主参数, 次参数]（细分类型含义见头文件枚举注释）
- **`vf_shape_suggest_contours` 返回值语义特殊**：≥0 为建议条数（0=无建议，
  非错误），-1=可报告失败，-2=未分类原生失败
- **参数化建议（`vf_shape_suggest_contours_ex`，加性导出）**：Canny 阈值
  （canny_low/canny_high，0=默认 50/150）与逼近精度（epsilon_factor，0=默认
  0.02×周长，域 0.001–0.2）可调；params=NULL 时与 v1 逐字节一致。阈值语义与
  训练 detector 三参同类（正且递增的边缘阈值族），越界按
  `VF_SHAPE_DETECTOR_PARAMS(8)` 带码拒绝。低阈值可提取弱边缘轮廓，小 epsilon
  提高顶点密度（顶点数仍受 max_vertices_per 约束，逼近循环会加粗 epsilon
  直到顶点入限）。Python `suggest_contours_ex` / Rust `SuggestParams` +
  `suggest_contours_ex`
- **容器兼容承诺**：多边形资产容器 meta 段携带可选 `poly` 键（归一化外环顶点+
  洞分段+外接矩形）；**旧版本库加载多边形容器=合法**（忽略 poly 键、按外接矩形
  回退解读，几何回读为外接矩形近似）；新版本库加载旧容器（无 poly 键）=矩形
  语义不变；poly 键几何非法或与 cfg.roi 不一致按 MODEL_TAMPER/INVALID_POLYGON 拒绝

### 多边形预算查询（`vf_shape_estimate_training_ex`，加性导出）

训练前无副作用预查多边形训练账本，params=NULL 时与矩形 `estimate_training`
完全一致（formula_version=1、逐字段相等）；给定 outline/holes 时与
`train_polygon_model` 同参语义（角度/缩放/阈值即训练实参），formula_version=2
并新增 `polygon_fill_ratio`（掩码面积/外接矩形面积比，外环−洞面积直减、洞间
重叠不消重，建议性密度提示；矩形路径恒 1.0）。

```python
from shape_sdk import estimate_training_ex

# 矩形路径（与 estimate_training 逐字段一致，formula_version=1）
estimate_training_ex((480, 480), roi_xywh=(90, 90, 220, 220),
                     angle_min=-30, angle_max=30, angle_step=15,
                     scale_min=1.0, scale_max=1.0, scale_step=1.0)
# 多边形路径（formula_version=2 + polygon_fill_ratio）
estimate_training_ex((480, 480), [(90, 90), (310, 90), (310, 310), (90, 310)],
                     angle_min=-30, angle_max=30, angle_step=15,
                     scale_min=1.0, scale_max=1.0, scale_step=1.0)
```

Rust 绑定同构：`ShapeLibrary::estimate_training_ex(w, h, TrainingShape::…)`，
`TrainingShape::Rect(&TrainParams)` / `TrainingShape::Polygon(&PolygonTrainParams)`。

- **账本合同**：多边形路径与其外接矩形路径同式同序（pose/canvas/pixel 三账本
  逐字段一致，外接矩形即 ROI）；版本演进规则=尾部加性追加 + formula_version
  递增，既有字段偏移永不变化
- **struct_size 兼容**：`vf_shape_budget_report` v1（追加前，64 字节）与 v2
  （追加后，72 字节）两种布局均接受，库按调用方 struct_size 只回写前缀字段；
  formula_version=1 时 polygon_fill_ratio 不构成消费承诺
- **错误码**：几何非法复用 `INVALID_POLYGON(17)` 细分；角度/缩放域沿用
  INVALID_ANGLE_RANGE/INVALID_SCALE_RANGE

## 模板健康体检与区分度审计（ABI v3）

零输入体检（模型结构与质量分级）与建议性阈值推荐（advisory），训练/匹配主链
零行为变化。

```python
from shape_sdk import NativeModel, model_health, audit_discriminability

model = NativeModel(data)
model_health(model)   # {"verdict": 0, "verdict_text": "健康…", "self_score": 9x.x,
                      #  "pose_count": …, "template_width/height": …, "detector_…": …}
audit_discriminability(model, pos_frames, neg_frames)
# {"flag": 0, "confidence": 1, "pos_p25": …, "neg_max": …, "separation": …,
#  "recommend_lo": 30.0, "recommend_hi": 85.0, …}   # 区间为建议性（advisory）
```

Rust 绑定同构：`Model::health()` / `Model::audit_discriminability(&pos, &neg)`
（`HealthReport` / `AuditReport` + `health_verdict` / `audit_flag` /
`audit_confidence` 常量组）。

- **体检分级（取更重）**：WEAK=实测自匹配 <70 或任一层特征数触训练下限（≤4）；
  DEGRADED=未达 WEAK 且自匹配 <90 或任一层特征数 <8；其余 HEALTHY。自匹配=
  容器内模板灰图渲染 BGR 对模型自身匹配一次（阈值 70 只取最高分）；单级旧资产
  无容器模板图（self_score_valid=0），自匹配项不参与分级，仅按特征数判定
- **审计口径**：逐帧取现有匹配路径最高分构成组内分布（两级路径内部粗/精门槛
  以下的帧计零命中、不进分布，属诚实口径）；负组可选（缺省只报正组分布，
  flag=NO_NEGATIVE，不推荐区间）；正组须至少 1 帧
- **推荐区间（建议性，advisory，非合同承诺）**：lo=max(30, neg_max+5)、
  hi=min(85, pos_p25−5)；lo>hi 时 flag=INSEPARABLE（正负分数重叠，区间字段
  仅为计算中间值，不得消费）；任一组有效分数样本 <5 时 confidence=LOW；
  消费方结合场景调整，不构成精度承诺
- **错误码**：参考 ROI 内边缘特征不足返回 `VF_SHAPE_INSUFFICIENT_FEATURES(18)`
  （params：特征数下限 4）；两级容器粗层全部 K 档失败返回
  `VF_SHAPE_COARSE_TRAIN_FAILED(19)`（params：尝试的 K 档数）

## 兼容性与迁移

0.1.0 起持久化校验收紧：detector 三参在持久化侧必须为正值。旧版使用默认训练参数生成的部分两级容器，其 `meta.cfg` 三参写为 `[0,0,0]`，当前版本加载将拒绝
（错误 `persisted detector thresholds must be positive`）。单级旧格式资产不受此收紧
影响（其段内始终序列化实际三参）。

更早方言（两级容器 meta 段无 `ref`/`cfg` 键）的加载受容为**合同行为**：
按派生回退语义成功加载（参考尺寸派生为模板灰图尺寸、角度步派生为 fine 组细分步、
三参取段内序列化实际值），未来版本不会收紧拒绝。`migrate_zero_cfg.py` 对该方言
幂等直通（原样输出，无需迁移）。

迁移决策树：

1. **有原始参考图与训练配置** → 用当前版本重新训练并导出，最干净；
2. **无原图** → 用迁移工具从容器内各 fine 段恢复实际三参并回填 `meta.cfg`：
   ```
   python scripts/migrate_zero_cfg.py <旧容器> <新容器>
   ```
   工具校验各 fine 段序列化三参一致后改写元数据，并用当前版本加载核对 metadata
   三参；段间不一致或三参已非零时原样输出（幂等）；
3. **保留旧版本库** → 只读消费旧资产（容器 magic 与 ABI 未变，旧库可继续读取其
   自产资产）。

**不要**通过删除 `ref`/`cfg` 元数据规避校验：参考尺寸与训练配置会永久丢失，容器
退化为弱回退解读（参考图几何仅剩派生值），不可逆。

## 遮挡补救（P1，待验收）

两级匹配先走原有流程。有达阈结果就原样返回，不额外补救同帧中漏掉的目标。
仅在原流程正常完成且发生合法精层漏检时，才尝试在已搜索的精修窗内按可见特征重整分数。
补救不扩大粗层搜索范围，也不绕过几何或歧义拒绝、输入校验和搜索预算。
遮挡恢复效果、误报与耗时以本批次新制品的实测验收为准，不作为已发布能力承诺。

`last_match_info` 的 v2 字段仅记录实际执行的救分：`window_collect_best_scores`
是各救分窗重整前的最高原始分，`rescued_candidates` 是重整后过阈的候选数，
不等于最终目标数。未尝试的窗填 `0`，表示未测，而不是测得低分；尝试后无候选也为 `0`。
低于救分收集门槛的分数不可见。旧调用方仍可按 v1（112 字节）读取原有前缀。
