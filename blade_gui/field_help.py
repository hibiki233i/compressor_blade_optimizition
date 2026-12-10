"""Explanations for the 项目设置 fields.

Each entry says what the value does *in this code*, a recommended value or
range, and how to derive it. ``live_hint`` turns normalised values into degrees
for the current variable bounds. No Qt imports: the config page renders these,
and tests check that every entry names a field that exists.
"""
from __future__ import annotations

import html
from dataclasses import dataclass
from math import comb
from typing import Any

from .project import CODE_DIR  # noqa: F401 - puts the repository modules on sys.path
from blade_shape_convergence import RESTART_ITERATIONS_RANGE, REVIEW_RMS_MAX, RMS_TARGET_MAX  # noqa: E402

_RMS = f"{RMS_TARGET_MAX:g}"
_RESTART = f"{RESTART_ITERATIONS_RANGE[0]}–{RESTART_ITERATIONS_RANGE[1]}"

# What else a change touches; appended to the entries that are part of it.
PHYSICAL = ("属于物理签名（blade_shape_signature.physical_signature）：训练记录、待评估队列和边界方案都带着生成时的签名。"
            "修改后，输出目录里旧签名的记录不再参与训练和 Pareto，run / run-boundary 会列出变化并停下；"
            "换一个输出目录另起研究，或确认旧记录在新输入下仍有效后用 --accept-input-change 填写原因继续。")
SLICE = "属于 slice_id：修改后当前切片的预测校准与诊断窗口从零开始累计。"
LOCAL = "改动任一局部搜索设置都会重置 local_search_state.json（半径回到初始值，成功/失败计数清零）。"
CFX = "属于 CFX 输入签名：已有算例在签名改变后不再复用其结果（cfx_state.json 会拒绝）。"
#: short names for the notes above, used as tags in the full help sheet
NOTE_TAGS = {PHYSICAL: "物理签名", SLICE: "切片校准", LOCAL: "局部搜索状态", CFX: "CFX 签名"}
NORM = "“归一化”指各变量先除以自身范围（上限 − 下限）再求欧氏距离，因此 0.02 相当于单个变量移动其范围的 2%。"


@dataclass(frozen=True)
class Help:
    hint: str                 # short text for the hint column
    text: str                 # what it does, recommendation, how to derive
    notes: tuple[str, ...] = ()


HELP: dict[str, Help] = {
    # ------------------------------------------------------------ runtime / CFX
    "runtime.cfx_cores": Help(
        "≤ 物理核数",
        "CFX 求解的本地并行分区数（cfx5solve -par-local -part N）。\n"
        "推荐：不超过本机物理核数（不算超线程）；单通道网格较小时分区过多反而变慢，每个分区宜保留数万个以上节点。\n"
        "不进入任何签名：只记录在算例的 cfx_state.json 中，修改后已有算例照常续跑。"),
    "cfx_convergence.rms_target": Help(
        f"推荐 {_RMS}；上限 {_RMS}",
        "最终验收门槛：.out 中最后一次输出的动量、质量、能量方程 RMS 残差的最大值必须 ≤ 此值，否则该算例记为失败，结果不进入训练集。湍流方程与 CFX 自身的停止判据一致，只记录不卡。"
        f"代码只接受 (0, {_RMS}]（blade_shape_convergence.RMS_TARGET_MAX）。\n"
        f"推荐：{_RMS} 是叶轮机械稳态计算常用的“充分收敛”水平；要分辨很小的效率差可取 1e-6，但迭代数与失败率会上升。\n"
        "残差只是必要条件：效率、流量监测点是否走平以及进出口质量守恒仍需人工检查。",
        (CFX, PHYSICAL)),
    "cfx_convergence.restart_iterations": Help(
        _RESTART,
        "首次求解用完模板中的最大迭代数仍未达到 RMS 门槛时，自动接着该结果的运行历史续算一次（迭代编号累计，aitern 不归零），续算追加的最大迭代数取此值。"
        f"只续算一次；代码限定为 {_RESTART} 的整数（blade_shape_convergence.RESTART_ITERATIONS_RANGE）。"
        "该范围来自本叶轮的经验：此前未收敛的算例若能从续算达到门槛，基本在这一追加步数内；更少很少收敛，更多也很少有帮助。",
        (CFX, PHYSICAL)),
    "cfx_review.rms_limit": Help(
        f"推荐 {REVIEW_RMS_MAX:g}；上限 {REVIEW_RMS_MAX:g}",
        "续算用完追加步数仍未达到 RMS 门槛时，如果最终残差表中超标的方程都不超过此值（legacy_count 模式还检查个数），"
        "该点照常做 CFX-Post，记为 status=review（待审核），而不是直接丢弃；超过此值记为失败。"
        "待审核的点不进 Pareto；开启“送审点参与训练”时先以较大噪声进入代理模型。"
        "要在「运行控制 → 审核送审点」或命令行 review 中人工接受后才成为正式结果；否决则记为失败。\n"
        f"代码只接受 (0, {REVIEW_RMS_MAX:g}]（blade_shape_convergence.REVIEW_RMS_MAX）。本叶轮停在 1e-4 量级的算例仍有可用的性能值，"
        "所以交给人判断；更差的不再送审。\n"
        "不进入物理签名：它只决定结果是否交给人判断，不改变计算结果；修改后已有记录照常使用，已分类的点不会重新分类。"),
    "cfx_review.auto_accept_rms": Help(
        "推荐 1e-4；0 = 全部人工审核",
        "送审的点如果残差表中所有方程（含湍流）都 ≤ 此值，并且末段历史窗口里残差没有冲过 rms_limit，"
        "就按此规则直接记为 success（review_decision = auto_accepted），不再等人工；e-4 量级的点仍送审。\n"
        "取值 [0, rms_limit]，0 关闭自动接受。只在求解时分类一次：修改后已分类的点不会重新分类；"
        "reassess 重新评估的历史失败算例始终交给人。\n"
        "不进入物理签名。自动接受仍不代替对守恒、网格和监测点的工程检查。"),
    "cfx_review.max_equations_above_target": Help(
        "legacy_count 推荐 3；0 关闭送审",
        "legacy_count 模式限制超标方程数；residual_limit 模式下正数不限制数量。"
        "设为 0 关闭人工审核，恢复严格判据。攻角验证始终使用严格判据。\n"
        "不进入物理签名。"),
    "cfx_review.mode": Help(
        "新配置 residual_limit；旧配置 legacy_count",
        "residual_limit 按残差上限送审，不以超标方程数量拒绝。legacy_count 保留旧规则。"
        "两种模式下，未达到“自动接受残差”的送审点都需人工接受；方程数设为 0 均关闭送审；不改变求解停机目标。"),
    "cfx_review.history_window": Help(
        "200 步", "用于审核证据的末段残差统计窗口：范围、中位数及超限次数。只作警示，不自动证明性能稳定。"),
    "cfx_convergence.flow_analysis": Help(
        "与模板一致",
        "CFX 模板中求解分析对象 FLOW 的名称（默认 “Flow Analysis 1”），用于指定收敛控制 CCL 作用于哪一个分析。"
        "必须与模板中的 FLOW 名称完全一致；程序在启动 CFX-Solver 时加载此 CCL，名称不匹配会导致设置无法正确应用或求解报错。"
        "它不是网格区域、Domain 或边界名称。",
        (CFX, PHYSICAL)),
    "runtime.n_blades": Help(
        "主叶片数",
        "两个作用：① 始终以 -BladeCount 传给几何脚本，由其写入 TurboGrid，决定周期面（脚本副本未声明该参数时运行前即报错）；② 把单通道的 MassFlow 和 Power 乘以此数，换算成整圈。\n"
        "必须等于 CFturbo 模板中的主叶片数。当前模板未启用分流叶片。",
        (CFX, PHYSICAL)),
    "runtime.rpm": Help(
        "仅记录；check-pre --def 可核对",
        "当前代码不会把它传给 CFturbo 或 CFX：实际转速由 CFX 模板（BaseModel.cfx）决定。"
        "它只进入物理签名，用来标明这批数据对应的工况。请填写与模板一致的值；在这里修改不会改变 CFD。\n"
        "核对：blade_shape_cfx_runner.py check-pre --def 已有算例的 Impeller.def，会用 cfx5cmds 只读导出其 CCL，"
        "把各 Angular Velocity（数值或命名表达式，rpm 或 rad/s）与此值比较；不一致时返回 1，"
        "无法解析的 CEL 表达式报告为 unverified。",
        (PHYSICAL,)),
    "runtime.mass_flow": Help(
        "仅记录，不写入 CFX",
        "当前代码不会把它传给 CFX：进口条件由模板决定，计算得到的 MassFlow 是结果而不是输入。"
        "它只进入物理签名，用于记录设计工况；在这里修改不会改变 CFD。check-pre --def 不比较此项。",
        (PHYSICAL,)),
    "runtime.alpha0": Help(
        "仅记录，不写入 CFX",
        "当前代码不会把它传给 CFX：进口气流角由模板中的进口边界条件决定。它只进入物理签名；在这里修改不会改变 CFD。"
        "check-pre --def 不比较此项。",
        (PHYSICAL,)),
    "runtime.p_out_pa": Help(
        "写入 MyBackPressure",
        "每个算例都写入 update_bc.ccl：MyBackPressure = 值 [Pa]，由模板的出口边界引用。\n"
        "CFX 边界压力相对于模板的 Reference Pressure：若参考压力为 1 atm，这里填的是相对压力（表压），不是绝对压力。"
        "具体是静压、平均静压还是其他形式，取决于模板出口边界如何引用该表达式。",
        (CFX, PHYSICAL)),
    "runtime.initial_samples": Help(
        "推荐 ≈ 10 × 活动变量数，或分两段",
        "首次建模前的 DOE 点数：training_data.csv 的记录数（含失败）少于此值时，先按「DOE」设置补点，再开始主动学习。\n"
        "推荐：GP 代理常用“10 × 维数”的经验规则，即约 10 × 活动变量数；预算紧张时不宜少于 5 × 维数。"
        "也可分两段：先取约 2 × 维数，看过各变量的效应和失败位置后调整范围，再调高此值续跑补齐（已有点会被避开）。"
        "已有数据时只补足差额。"),
    "doe.include_baseline": Help(
        "推荐开启",
        "DOE 的第一个点取基准几何（全部偏移为 0）。它给出所有偏移的参照值，也能尽早发现模板或网格本身的问题。"
        "已有相同点（重复距离以内）时跳过。"),
    "doe.lhs_designs": Help(
        "推荐 50–200",
        "生成多少组拉丁超立方，取其中最近两点距离最大的一组（含已有点）。每组按顺序取满足几何约束和下一项筛选的点。"
        "1 即旧做法（只用一组）。组数越多点越分散，但耗时随之增加（100 组约数秒）。"
        "逐点挑最远点的做法会把点挤到边界上，这里不用。"),
    "doe.max_shroud_front_raise_deg": Help(
        "推荐 2.5；留空不限",
        "只在 DOE 阶段使用：shroud 叶片角曲线在前半弦（x ≤ 0.5）的平均抬高量超过此值（度）的点不进 DOE。\n"
        "依据：已有 70 个算例中，前半弦平均抬高超过 1° 时 79% 停在 5e-4 到 8e-4 的残差，低于 1° 时只有 5%。"
        "这是流动边界而不是几何限制，所以主动学习阶段不受此限制。2.5° 时约 1/5 的 DOE 点仍落在该区域，可以看清过渡带。"),
    "runtime.iterations": Help(
        "主动学习轮数",
        "主动学习的轮数。每轮重新训练代理模型并选出 batch_size 个点送去 CFD。"
        "本次新增 CFD 总数 ≤ min(iterations × batch_size + DOE 补点数, max_new_cfd)。"),
    "runtime.batch_size": Help(
        "推荐取角色数的整数倍",
        "每轮选出的点数。批内按“候选角色顺序”轮流选点（第 1 个 ehvi，第 2 个 uncertainty，……）。\n"
        "推荐：取角色数（默认 3）的整数倍，使各角色份额相同；批越大，每次训练后获得的新信息越分散。"),
    "runtime.max_new_cfd": Help(
        "本次新增上限",
        "单次运行最多新增的真实 CFD 尝试次数（含失败），是预算的硬上限。续跑时同样生效。"),
    "runtime.candidate_pool_size": Help(
        "300–2000",
        "每轮除 NSGA-II 结果外再生成的候选点数：开启局部搜索时按“局部候选比例”从局部框内抽取，其余为全局随机可行点。"
        "这些点都由代理模型打分。\n"
        "计算量约为 (候选池 + NSGA-II 种群) × EHVI 总采样数，相对一次 CFD 可以忽略。维数越高、约束越紧，越需要更大的候选池。"),
    "runtime.nsga2_pop_size": Help(
        "推荐 ≥ 10 × 活动变量数",
        "在代理模型预测均值上运行的 NSGA-II 种群大小；最后一代并入候选集。推荐不小于 10 × 活动变量数（7 个活动变量时 80 左右）。"),
    "runtime.nsga2_generations": Help(
        "50–100",
        "NSGA-II 代数。只调用代理模型，不消耗 CFD；代数越多，预测前沿越收敛。"
        "由于最终仍由 EHVI 等角色挑点，过度收敛的意义不大，50–100 通常足够。"),
    "runtime.seed": Help(
        "可复现",
        "随机种子。DOE、候选池、NSGA-II 和 EHVI 采样都由它派生（每轮加上固定偏移）。"
        "相同数据和种子会选出相同的点；想换一组候选时修改它。"),
    # ------------------------------------------------------------ surrogate
    "surrogate.model": Help(
        "推荐 gp",
        "gp：高斯过程（Kriging，scikit-learn），给出校准较好的预测不确定度，EHVI 和 uncertainty 角色都依赖它。\n"
        "rbf_ridge_ensemble：RBF 岭回归集成，用模型间的离散度近似不确定度。\n"
        "gp 无法建立（未安装 scikit-learn，或样本少于 3 个）时改用“回退模型”。其他名称是配置错误，不会悄悄换成 RBF。"),
    "surrogate.fallback_model": Help(
        "gp 不可用时使用；none = 报错停止",
        "主模型为 gp 但无法建立（未安装 scikit-learn，或样本少于 3 个）时改用此模型，并在日志打印原因。\n"
        "rbf_ridge_ensemble（默认）：沿用以往行为。none：不换模型，直接报错停止，适合要求全程同一代理模型的对比实验。"
        "选 gp 作为回退没有意义，gp 不可用时同样报错。\n"
        "诊断记录中的 surrogate_model 列记下实际使用的模型，预测校准只用同一模型的历史残差。"),
    "surrogate.train_on_review": Help(
        "推荐开启",
        "开启时，待审核（status=review）的点先作为临时标签进入代理模型、EHVI 的已观测前沿和局部搜索；"
        "两个 Pareto 前沿文件仍只取已接受（success）的点，送审点要经人工接受才进入。\n"
        "否决后该点记为失败，下一轮建模时自动移出。边界实验的中心点只取已接受的点。"),
    "surrogate.review_noise_tol": Help(
        "推荐 2（个容差）",
        "临时标签的额外噪声标准差，以 Pareto 容差为单位：效率为 此值 × 效率容差，流量同理。"
        "GP 把它加在该行的对角噪声上，所以模型可以偏离这些点约这么多，已接受的点仍主导拟合。\n"
        "rbf_ridge_ensemble 回退模型不区分噪声，临时标签与已接受的点同等对待。"),
    "surrogate.ehvi_y_samples": Help(
        "推荐 256",
        "EHVI（期望超体积改进）用蒙特卡洛估计：对每个候选，从预测分布抽取若干目标值样本，求平均超体积增量。"
        "此值是粗估阶段的样本数；蒙特卡洛误差约与 1/√N 成正比。"),
    "surrogate.ehvi_validation_samples": Help(
        "推荐 ≥ 4 × 粗估采样数",
        "EHVI 实际使用的总样本数（不小于粗估采样数），前 ehvi_y_samples 个样本另给出粗估值。"
        "两者之差以 ehvi_sampling_change 写入诊断 CSV。\n"
        "判断方法：若 sampling_change 相对 EHVI 本身很小，采样已足够；若会改变候选排序，应加大采样数。"),
    # ------------------------------------------------------------ pareto
    "pareto.use_engineering_tolerance": Help(
        "推荐开启",
        "开启时，pareto_front.csv 使用 ε-支配：差距在容差以内的点不算被支配，避免前沿里只因数值噪声而胜出的点挤掉其他点。"
        "严格前沿始终另存为 pareto_front_strict.csv。\n"
        "注意：关闭后，uncertainty 角色不再用容差统一两个目标的量纲，选点会偏向数值单位较大的目标。"),
    "pareto.tolerances.Efficiency": Help(
        "≈ CFD 数值不确定度",
        "单位与 training_data.csv 中 Efficiency 列相同。它同时用于三处：\n"
        "① 工程 Pareto 的 ε；② uncertainty 角色中预测标准差的归一化尺度；"
        "③ 诊断门：EHVI 点的预测 MAE ≤ 容差，且 2σ 覆盖率 ≥ 诊断门最低覆盖率（默认 5/6）时才算通过。\n"
        "如何确定：取同一几何在可接受设置变化下 Efficiency 的差值，例如 RMS 1e-5 与 1e-6 两次计算之差、相邻两级网格之差（或 GCI），"
        "取其中较大者。不要小于 CFD 本身能分辨的差异。"),
    "pareto.tolerances.MassFlow": Help(
        "≈ CFD 数值不确定度",
        "单位与 training_data.csv 中 MassFlow 列相同（整圈值，已乘叶片数）。三处用途与效率容差相同。\n"
        "如何确定：同上，取收敛水平或网格变化引起的 MassFlow 差值；也可参考进出口质量流量的不平衡量。"),
    # ------------------------------------------------------------ constraints
    "constraints.max_beta_offset_deg": Help(
        "β 曲线相对基准的包络",
        "CFturbo 用 hub、shroud 各 5 个 β 控制点画一条 Bezier 曲线 β(x)；此值限制这条曲线在任一位置相对基准曲线的最大改变量（度）。\n"
        "首尾控制点的偏移 1:1 传到曲线上，中间三点只传 0.42、0.375、0.42 倍，所以中间点的变量范围可以比端点宽 2.4 倍左右。"
        "多个控制点同向偏移时改变量会叠加，此值就是用来限制这种叠加的。\n"
        "推荐约 1.5 × 单个变量能造成的曲线改变量。旁边的提示给出当前变量范围下曲线最多能变多少度。"),
    "constraints.max_theta_offset_deg": Help(
        "θ 相对基准的包络",
        "hub、shroud θ 偏移的最大绝对值（度）。与变量自身上下限同时生效：变量边界都在此值以内时，这条约束不起作用。"),
    "constraints.max_generated_beta_step_deg": Help(
        "叶片角光顺度",
        "在 hub、shroud 的 Bezier β(x) 曲线上取子午归一化位置 0–1 的 31 个等距点（间距 1/30），要求相邻两点的 |Δβ| 不超过："
        "max(此值, 基准曲线自身的最大相邻步长 + 基准步长余量)。用来限制叶片角突变（局部曲率过大）。"
        "按曲线而不是控制点折线计算：折线在陡峭的端段会高估步长，在 2026-11-16 放宽后的范围内会误拒约 1/3 的候选。\n"
        "如何确定：先看基准的最大相邻步长，再按允许叶型比基准“更陡”多少来设定。设得过小，几乎所有偏离基准的候选都会被拒绝。"),
    "constraints.baseline_step_margin_deg": Help(
        "推荐 0.5",
        "光顺约束的余量。基准本身的最大步长若已超过上一项，实际门槛取“基准最大步长 + 此余量”，保证基准及其附近的平缓变化总是可行。"),
    "constraints.duplicate_distance_norm": Help(
        "推荐 0.01–0.05",
        "候选与已有点（仅比较同一切片的记录）在活动变量上的最小归一化距离，小于此值视为重复而丢弃。" + NORM + "\n"
        "如何确定：取一个几何差值，使它引起的目标变化大于 Pareto 容差（即 CFD 能分辨）。"
        "过大会使候选池凑不满，甚至出现 “No feasible candidates”；过小则把 CFD 预算浪费在噪声级别的差异上。"),
    # ------------------------------------------------------------ search
    "search.slice_tolerance_norm": Help(
        "推荐 1e-8（精确匹配）",
        "当前切片的判定：一条记录的固定变量与当前固定值之间的归一化距离 ≤ 此值时，算作“同一切片”。"
        "挑战模型、局部搜索、重复判定和诊断都只用同切片的记录。" + NORM + "\n"
        "1e-8 表示只认按这组固定值生成的记录（数值上完全相同）。只有在有意把固定值略有差异的旧数据也算进来时才放宽，"
        "例如 0.01（约为各固定变量范围的 1%）。",
        (SLICE,)),
    # ------------------------------------------------------------ refinement
    "refinement.challenger_min_samples": Help(
        "推荐 ≈ 2 × 活动变量数",
        "同一切片的成功样本达到此数后，另训练一个只用活动变量的“挑战”模型，与全 12 变量的主模型对照（结果写入诊断）。"
        "实际下限为 4。推荐约 2 × 活动变量数；样本过少时挑战模型不可靠。"),
    "refinement.diagnostic_min_points": Help(
        "推荐 6–10",
        "诊断窗口内的前瞻预测点（先预测、后经 CFD 验证）达到此数后，开始两件事："
        "① 用残差放大预测标准差，使 2σ 覆盖率达标；② 判定诊断门（MAE ≤ 容差且 2σ 覆盖率 ≥ 诊断门最低覆盖率）。\n"
        "与最低覆盖率配套：默认阈值 5/6 时至少需要 6 个点，才能做到“允许 1 个落在区间外”。"),
    "refinement.diagnostic_gate.min_coverage_2sigma": Help(
        "默认 5/6",
        "诊断门的覆盖率条件：最近窗口内 EHVI 点的真实值落在预测 ±2σ 区间内的比例须 ≥ 此值（同时 MAE ≤ 容差、点数 ≥ 诊断门最少点数）。"
        "结果与所用阈值一起写入 local_diagnostic_gate.json。\n"
        "与“诊断门最少点数”绑定：覆盖率只能取 k/n，默认 5/6 配 6 个点，即允许 1 个点落在区间外；"
        "点数改为 12 时，5/6 允许 2 个。正态且校准良好的 2σ 区间理论覆盖约 95%，"
        "5/6 是小样本下的放宽，避免一次偶然偏离就判失败。\n"
        "推荐：保持 5/6；只有在增加最少点数后才考虑提高到 0.9 左右。取值范围 (0, 1]；未设置时按 5/6。"),
    "refinement.diagnostic_window": Help(
        "推荐 2–3 × 最少点数",
        "校准和诊断只使用本切片最近的 N 个前瞻预测。窗口越大，统计越稳定，但对模型改进的反应越慢。",
        (SLICE,)),
    "refinement.candidate_roles": Help(
        "逗号分隔，按序轮换",
        "批内选点的角色顺序（循环使用）：\n"
        "ehvi：期望超体积改进最大，即最可能推进 Pareto 前沿；\n"
        "uncertainty：预测标准差 ÷ Pareto 容差的平均值最大，偏重探索；\n"
        "diversity：离已有点最远，用于填补空白。\n"
        "可重复或删减，例如 “ehvi, ehvi, uncertainty” 更偏向利用。"),
    "refinement.boundary_variables": Help(
        "恰好 4 个活动变量",
        "write-boundary-plan 用到的 4 个活动变量：singles 阶段对它们各做 1 个单变量点，pairs 阶段做 6 个两两组合。"
        "通常选取在当前最优点附近已贴近边界的变量。必须恰好 4 个，且互不相同。"),
    "refinement.extension.variable": Help(
        "须为边界变量之一",
        "extension 阶段要外推的变量：先在其上限处计算对照点，再计算超出上限的外推点，用来检验放宽该变量上限是否值得。"),
    "refinement.extension.value": Help(
        "须大于该变量上限",
        "外推点的取值（度），必须严格大于该变量当前的上限。"),
    "refinement.local_search.enabled": Help(
        "信赖域式局部搜索",
        "开启后，围绕同切片 Pareto 前沿上的 3 个点（效率最高、流量最大、拐点）构造局部框，"
        "部分候选和 NSGA-II 初始种群都在这些框内生成。",
        (LOCAL,)),
    "refinement.local_search.fraction": Help(
        "推荐 0.5–0.8",
        "候选池中来自局部框的比例，其余为全局随机可行点。比例越高越偏向利用；数据少或前沿尚未成形时宜调低。",
        (LOCAL,)),
    "refinement.local_search.initial_radius_norm": Help(
        "推荐 0.1–0.2",
        "局部框的初始半宽：每个变量取 中心 ± 半径 × (上限 − 下限)，再截到变量边界内。须满足 最小 ≤ 初始 ≤ 最大。",
        (LOCAL,)),
    "refinement.local_search.min_radius_norm": Help(
        "≥ 重复距离阈值",
        "半径收缩的下限。宜明显大于“重复距离阈值”，否则框内很难找到不重复的候选。",
        (LOCAL,)),
    "refinement.local_search.max_radius_norm": Help(
        "推荐 0.3–0.5",
        "半径扩大的上限。达到 0.5 时，框基本覆盖整个变量范围，局部搜索退化为全局搜索。",
        (LOCAL,)),
    "refinement.local_search.successes_to_expand": Help(
        "推荐 2–3",
        "连续成功（超体积增益 > 阈值）达到此次数后，半径加倍（不超过最大值）。",
        (LOCAL,)),
    "refinement.local_search.failures_to_shrink": Help(
        "推荐 3–5",
        "连续失败（含 CFD 失败或增益不足）达到此次数后，半径减半（不低于最小值）。"
        "取值宜大于“扩大所需成功数”：CFD 噪声较大时，可避免框因偶然失败而过早收缩。",
        (LOCAL,)),
    "refinement.local_search.min_relative_hv_gain": Help(
        "推荐 1e-4（0.01%）",
        "一次 CFD 算作“成功”的门槛：超体积增量 > 此值 × 增加前的超体积。\n"
        "如何确定：门槛过低，CFD 噪声也会被算作成功；可参照“目标各移动一个 Pareto 容差”所带来的超体积相对变化来设定。",
        (LOCAL,)),
    # ------------------------------------------------------------ tip clearance
    "tip_clearance.slip_correction": Help(
        "勾选即用；关闭 = 模板原样",
        "开启后，每个算例在 CFX-Pre 之后多做一步：把 TurboGrid 网格的 SHROUD Passage 按叶顶六面体柱精确拆成"
        " Shroud_TipBand（正对叶顶的机匣带，面数与 BLD SHROUD TIP 一一对应）和其余机匣 SHROUD_Passage，"
        "再把定义文件改绑到拆分后的网格：\n"
        "· bladetip（叶顶）与 shroudtip（Shroud_TipBand）施加 Beskok–Karniadakis 速度滑移、热蠕变"
        "（Specified Shear）和温度跳跃（换热系数 hJump，外侧温度 TwallJump / TwallJumpShroud），光滑壁；\n"
        "· R1 Shroud 只留叶顶带以外的机匣，保持无滑移反转壁（Counter Rotating Wall），换热与粗糙度沿用模板；\n"
        "· hTip 取该算例网格实测的平均叶顶间隙（不再写死），omega 取域的转速，σv/σT 取下方设置。\n"
        "写出的 .def 会用 cfx5cmds 回读核对；任一步失败该点记为 Pre 失败。关闭时完全按模板计算，签名不变。",
        (CFX, PHYSICAL)),
    "tip_clearance.shroud_tip_layers": Help(
        "空 = 模板值",
        "TurboGrid 叶顶间隙内的网格层数（.tst 中 MESH DATA > Number Of Shroud Tip Elements）。"
        "选“使用模板值”时不改模板；手动设置时，每个算例写一份带新层数的 .tst 副本交给 TurboGrid，"
        "模板和几何脚本本身不变。\n"
        "只在 Shroud Tip Distribution Option 为 End Ratio / Element Count and Size / Uniform 时有效"
        "（三者都按层数分布），且须大于 Number Of Constant Shroud Tip Elements。"
        "改变网格，所以进入几何与物理签名；开启滑移修正时，分离步骤按实际层数步进并记录。",
        (PHYSICAL,)),
    "tip_clearance.sigma_v": Help(
        "推荐 0.8；范围 (0, 1]",
        "切向动量调节系数，进入滑移系数 CSlip = (2 − σv)/σv。1 为完全漫反射，越小滑移越强。"
        "写入 CCL 表达式 sigmaV。",
        (CFX, PHYSICAL)),
    "tip_clearance.sigma_t": Help(
        "推荐 0.8；范围 (0, 1]",
        "热调节系数，进入温度跳跃长度 ATJump 中的 (2 − σT)/σT。写入 CCL 表达式 sigmaT。",
        (CFX, PHYSICAL)),
    "tip_clearance.shroud_wall_temperature": Help(
        "profile（推荐）",
        "Shroud_TipBand 温度跳跃的外侧壁温 TwallRawShroud 从哪里来：\n"
        "· profile：机匣壁温 Profile CSV（下方路径；留空则沿用 CFX 模板里 FUNCTION 引用的文件），"
        "文件须存在，否则该点在 Pre 阶段停下而不是悄悄换成别的温度；\n"
        "· tip_polynomial：改用叶顶壁温多项式 TwallRaw（c0…c5），不需要 CSV，作为没有机匣温度数据时的明确回退。",
        (CFX, PHYSICAL)),
    "paths.shroud_profile_csv": Help(
        "留空 = 模板里的文件",
        "CFX profile 格式（[Name]、[Spatial Fields] x, y, z、[Data] 中含 Temperature，坐标单位 m）。"
        "填写后改写 CCL 中该 FUNCTION 的 File Name（函数名随文件的 [Name]），其内容哈希进入物理签名；"
        "保存在本机 blade_shape_local.ini。"),
    "paths.tip_split_python": Help(
        "留空 = 自动探测",
        "运行 Shroud_TipBand 分离的 Python，需要 numpy 和 h5py。留空时先看当前 Python 是否有 h5py，"
        "再找 CFX bin 所属 ANSYS 安装自带的 CPython（commonfiles/CPython/…/python.exe）。保存在本机 INI，不进签名。"),
}


# ---------------------------------------------------------------- live hints
def _variables(config: dict[str, Any]) -> list[dict[str, Any]]:
    items = config.get("variables")
    return [v for v in items if isinstance(v, dict)] if isinstance(items, list) else []


def _spans(config: dict[str, Any], fixed: bool) -> list[float]:
    search = config.get("search") if isinstance(config.get("search"), dict) else {}
    frozen = search.get("fixed_variables") if isinstance(search.get("fixed_variables"), dict) else {}
    spans = []
    for v in _variables(config):
        try:
            span = float(v["upper"]) - float(v["lower"])
        except (KeyError, TypeError, ValueError):
            continue
        if (v.get("name") in frozen) == fixed and span > 0:
            spans.append(span)
    return spans


def _degrees(value: float, spans: list[float], prefix: str = "") -> str:
    if not spans:
        return ""
    lo, hi = value * min(spans), value * max(spans)
    text = f"{lo:.3g}°" if abs(hi - lo) < 5e-4 else f"{lo:.3g}–{hi:.3g}°"
    return f"{prefix}{text}"


def _max_abs_bound(config: dict[str, Any], names: tuple[str, ...]) -> float | None:
    values = []
    for v in _variables(config):
        if any(token in str(v.get("name", "")) for token in names):
            try:
                values += [abs(float(v["lower"])), abs(float(v["upper"]))]
            except (KeyError, TypeError, ValueError):
                continue
    return max(values) if values else None


def beta_curve_reach(config: dict[str, Any]) -> float | None:
    """Largest change of a Bezier beta(x) curve the variable bounds allow, in degrees.

    The curve moves by sum_i B_i(t) * offset_i with Bernstein weights B_i >= 0,
    so the extreme sits at all-upper or all-lower offsets on one side. A fixed
    variable contributes its fixed value.
    """
    search = config.get("search") if isinstance(config.get("search"), dict) else {}
    frozen = search.get("fixed_variables") if isinstance(search.get("fixed_variables"), dict) else {}
    reach = None
    for side in ("hub", "shroud"):
        lows, highs = [], []
        for i in range(5):
            name = f"{side}_beta_{i}_deg_offset"
            item = next((v for v in _variables(config) if v.get("name") == name), None)
            try:
                low, high = ((float(frozen[name]),) * 2 if name in frozen
                             else (float(item["lower"]), float(item["upper"])))
            except (KeyError, TypeError, ValueError):
                return None
            lows.append(low)
            highs.append(high)
        for step in range(201):
            t = step / 200
            weights = [comb(4, i) * t**i * (1 - t)**(4 - i) for i in range(5)]
            side_reach = max(sum(w * h for w, h in zip(weights, highs)), -sum(w * lo for w, lo in zip(weights, lows)))
            reach = side_reach if reach is None else max(reach, side_reach)
    return reach


def live_hint(key: str, config: dict[str, Any], value: Any) -> str:
    """A hint computed from the current form (degrees, counts), or ``""``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = None
    active = len(_spans(config, fixed=False))
    if number is not None and key == "constraints.duplicate_distance_norm":
        return _degrees(number, _spans(config, False), "单变量 ≈ ")
    if number is not None and key == "search.slice_tolerance_norm":
        if number < 1e-6:
            return "精确匹配"
        return _degrees(number, _spans(config, True), "固定变量 ≈ ")
    if number is not None and key.startswith("refinement.local_search.") and key.endswith("radius_norm"):
        return _degrees(number, _spans(config, False), "± ")
    if key == "runtime.initial_samples" and active:
        return f"推荐 ≈ 10×{active} = {10 * active}"
    if key == "runtime.nsga2_pop_size" and active:
        return f"推荐 ≥ 10×{active} = {10 * active}"
    if key == "refinement.challenger_min_samples" and active:
        return f"推荐 ≈ 2×{active} = {2 * active}"
    if key == "refinement.diagnostic_gate.min_coverage_2sigma" and number is not None and 0 < number <= 1:
        refinement = config.get("refinement") if isinstance(config.get("refinement"), dict) else {}
        try:
            points = int(refinement.get("diagnostic_min_points", 6))
        except (TypeError, ValueError):
            points = 0
        if points > 0:
            misses = max(k for k in range(points + 1) if (points - k) / points >= number)
            return f"{points} 点时允许 {misses} 个落在 2σ 外"
    if key == "runtime.batch_size" and number is not None:
        roles = (config.get("refinement") or {}).get("candidate_roles") if isinstance(config.get("refinement"), dict) else None
        count = len(roles) if isinstance(roles, list) and roles else 3
        return f"角色数 {count}" + ("，已整除" if number % count == 0 else "，未整除")
    if number is not None and key == "constraints.max_beta_offset_deg":
        reach = beta_curve_reach(config)
        if reach is not None:
            return f"边界内曲线最多变 {reach:.3g}°：" + ("不起作用" if number >= reach else "比边界更严")
    if number is not None and key == "constraints.max_theta_offset_deg":
        bound = _max_abs_bound(config, ("theta",))
        if bound is not None:
            return f"边界最大 {bound:g}°：" + ("不起作用" if number >= bound else "比边界更严")
    return ""


# ---------------------------------------------------------------- rendering
def _paragraphs(entry: Help, *, tags: bool = False) -> str:
    parts = [html.escape(line) for line in entry.text.split("\n")]
    if tags and entry.notes:
        parts.append("<i>修改影响：" + html.escape("、".join(NOTE_TAGS[note] for note in entry.notes)) + "</i>")
    else:
        parts += [f"<i>{html.escape(note)}</i>" for note in entry.notes]
    return "".join(f"<p style='margin:0 0 5px 0'>{part}</p>" for part in parts)


def tooltip_html(key: str, label: str) -> str:
    """Rich-text tooltip (Qt wraps rich text, plain text would be one long line)."""
    entry = HELP.get(key)
    if entry is None:
        return ""
    return (f"<div style='max-width:420px'><b>{html.escape(label)}</b>"
            f" <span style='color:gray'>{html.escape(key)}</span>{_paragraphs(entry)}</div>")


def help_document_html(sections: list[tuple[str, list[tuple[str, str]]]]) -> str:
    """Every documented field, grouped like the form: ``[(section, [(key, label)])]``."""
    out = ["<p>" + html.escape(NORM) + "</p>", "<p><b>修改影响</b>（各参数末尾标注）：</p>"]
    out += [f"<p style='margin:0 0 4px 12px'><b>{html.escape(tag)}</b>：{html.escape(note)}</p>"
            for note, tag in NOTE_TAGS.items()]
    for title, fields in sections:
        rows = [(key, label) for key, label in fields if key in HELP]
        if not rows:
            continue
        out.append(f"<h3>{html.escape(title)}</h3>")
        for key, label in rows:
            out.append(f"<p style='margin:8px 0 2px 0'><b>{html.escape(label)}</b>"
                       f" <span style='color:gray'>{html.escape(key)} · {html.escape(HELP[key].hint)}</span></p>")
            out.append(_paragraphs(HELP[key], tags=True))
    return "".join(out)
