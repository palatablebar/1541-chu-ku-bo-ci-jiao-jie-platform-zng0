# 出库波次交接台验证目录

AI/ML · 传统ML · 中型

修改业务链路时先检查受影响模块的测试，再运行整套 `pytest`。回归记录须能够定位到具体单据或计算值。

## 功能模块

| 编号 | 功能 | 核对内容 | 核心文件 | 独立测试 |
|---|---|---|---|---|
| M1 | 波次入站 | 单据版次与隔离 | `src/waveclerk/pick_manifests/service.py` | `tests/test_pick_manifests.py` |
| M2 | 交班记录 | 截止日和成熟标签 | `src/waveclerk/shift_vintage/service.py` | `tests/test_shift_vintage.py` |
| M3 | 通道负荷 | 原始数据到特征 | `src/waveclerk/aisle_load/service.py` | `tests/test_aisle_load.py` |
| M4 | 完工推算 | 训练及可重复推断 | `src/waveclerk/handoff_duration/service.py` | `tests/test_handoff_duration.py` |
| M5 | 回放误差 | 回放误差及可信区间 | `src/waveclerk/completion_bands/service.py` | `tests/test_completion_bands.py` |
| M6 | 货型变化 | 差异定位和外推审查 | `src/waveclerk/order_mix/service.py` | `tests/test_order_mix.py` |
| M7 | 通道分派 | 硬规则与额度分配 | `src/waveclerk/aisle_dispatch/service.py` | `tests/test_aisle_dispatch.py` |
| M8 | 交班凭证 | 单据及额度证据 | `src/waveclerk/wave_recap/service.py` | `tests/test_wave_recap.py` |
| M9 | 临时分区借样签发 | 邻区工况覆盖、多区互证、区间/缓冲闸门与不可变估时凭证 | `src/waveclerk/zone_issue/service.py` | `tests/test_zz_borrow_issue_checks.py` |

## 深度登记

| 编号 | 边界 | 判断 | 处理位置 | 测试定位 |
|---|---|---|---|---|
| TRAP-14 | 同版不同读数 | 两条都隔离，换序结论一致 | `src/waveclerk/pick_manifests/service.py` | `tests/test_pick_manifests.py::test_conflicting_same_version_is_order_independent` |
| TRAP-19 | 多个规则或外推标记重叠 | 硬约束优先，保留全部命中码 | `src/waveclerk/aisle_dispatch/service.py` | `tests/test_aisle_dispatch.py::test_hard_rule_precedes_outside_reference` |
| TRAP-23 | 标签落在窗口的终点 | 终点进入隔离段，窗口为半开区间 | `src/waveclerk/shift_vintage/service.py` | `tests/test_shift_vintage.py::test_half_open_days` |
| TRAP-32 | 大偏移细方差与常数列 | 中心化后累加，常数列尺度为一 | `src/waveclerk/aisle_load/service.py` | `tests/test_aisle_load.py::test_cancellation_safe_scaling` |
| TRAP-42 | 拟合窗口后才回传结果 | 依标签成熟时间屏蔽，未来数据不参与拟合 | `src/waveclerk/shift_vintage/service.py` | `tests/test_shift_vintage.py::test_mature_label_cannot_cross_partition` |
| TRAP-43 | 回放没有成熟记录 | 记录未定义状态，避免以零误差替代 | `src/waveclerk/completion_bands/service.py` | `tests/test_completion_bands.py::test_no_outcome_gets_undefined_metrics` |
| TRAP-44 | 校准样本不足 | 分派前转人工判读并保留原因 | `src/waveclerk/completion_bands/service.py` | `tests/test_completion_bands.py::test_empty_calibration_requires_review` |
| TRAP-53 | 单条推断与混批 | 复用冻结参数，各条估计完全一致 | `src/waveclerk/handoff_duration/service.py` | `tests/test_handoff_duration.py::test_input_batch_invariance` |
| TRAP-54 | 特征版本与模型不配对 | 拒绝继续推断并要求重拟合 | `src/waveclerk/handoff_duration/service.py` | `tests/test_handoff_duration.py::test_mismatched_model_input_version_fails` |
| TRAP-61 | 混借多数快单掩盖大件慢单 | 只认覆盖本单工况的邻区实绩，轻单不计入大件工况覆盖 | `src/waveclerk/zone_issue/coverage.py` | `tests/test_zz_borrow_issue_checks.py::test_light_majority_does_not_cover_bulky_condition` |
| TRAP-62 | 单一邻区样本不足 | 大件慢单须两个以上作业区互证，否则留人工 | `src/waveclerk/zone_issue/coverage.py` | `tests/test_zz_borrow_issue_checks.py::test_single_heavy_neighbor_is_insufficient` |
| TRAP-63 | 训练/校准缺工况覆盖 | 两角色分别要求覆盖实绩，校准不覆盖则上/下沿置空 | `src/waveclerk/zone_issue/service.py` | `tests/test_zz_borrow_issue_checks.py::test_non_covering_calibration_is_not_credible` |
| TRAP-64 | 区间上沿碰到缓冲线 | 含边界 `upper >= slack_min-6` 即转人工 | `src/waveclerk/zone_issue/service.py` | `tests/test_zz_borrow_issue_checks.py::test_upper_at_buffer_forces_manual` |
| TRAP-65 | 晚到实绩回改已签凭证 | 凭证内容寻址、只增不撤，晚到实绩只进入后续评估 | `src/waveclerk/zone_issue/service.py` | `tests/test_zz_borrow_issue_checks.py::test_signed_voucher_is_frozen_under_late_actuals` |
