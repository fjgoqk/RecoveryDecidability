
# RecoveryDecidability (P8 Z3/SMT 原型)

## 环境说明（可复现性）

- 依赖安装采用 **PyPI 官方 `z3-solver==4.15.4.0`** wheel；论文实验记录 `z3.get_version_string()`。
- 离线环境（无 PyPI 访问）可用本机 Homebrew z3 打包 wheel 兜底，但**论文结论不依赖该离线打包方式**。

## 规范包路径与目录结构约定

- **分发包名**：`recovery-decidability`（`pyproject.toml`）
- **规范 Python 导入包路径**：`src/decidability/`（包含 `model.py`、`encoding.py`、`cli.py`、`__init__.py`），取代早期任务规格草稿中的占位路径 `src/recovery_decidability/{model,encoders,oracle,mus,bench}`。
- **CLI 入口**：`p8`（`decidability.cli:main`）或 `PYTHONPATH=src python -m decidability.cli`。

## v1.2 形式化草案对齐说明（残余 #4–#7）

本仓库原型已完整对齐 `00-形式化草案-P8-v1.2.md`（§1.2–1.3、§3.1–3.3、§4.2–4.3 及 §9.2 残余 #4–#7）：

- **A) `C-Schema (sub)` 未定义字段交集守卫（残余 #4）**：
  - `src/decidability/model.py`（`SchemaSpec.is_subtype_of`）与 `src/decidability/encoding.py` 三编码器（`bv_schema_sub_cond`、`int_schema_sub_cond`、`SMT-QUANT`）仅在双侧均声明的公共字段交集 $F_{\tau_1} \cap F_{\tau_2}$ 上比较基础类型（V1 类型 ID 位宽对齐 $W_{\text{id}}$），且仅在双侧类型均为 `num` 时访问并比较有符号数值闭区间，杜绝访问未声明字段或非数值字段的 `field_types`/`num_domains`。
- **B) V3 (`AUFLIA`) 有限整数范围守卫与空集边界（残余 #5）**：
  - V3 全部全称量词 $\forall p, \forall \ell, \forall f$ 均显式携带有限整数范围守卫 $0 \le p < |P|$、$0 \le \ell < m_L$、$0 \le f < |\mathcal{F}|$，模式子类型公式携带 `HasInField`/`HasOutField` 交集守卫与双侧 `NUM` 守卫，并补齐 `InCat(Assign(v))` 基项表公理；空全集 $|P|=m_L=|\mathcal{F}|=0$ 在三变体下均安全空真。
  - `global:empty_catalog` **仅在 $F \neq \emptyset \land R = \emptyset$ 时断言**；当 $F = \emptyset$（含 $R = \emptyset$）时不断言 `global:empty_catalog`，并修复 `_decode_witness` 空故障集返回 `{}`，严格满足定义 5 与命题 1。
- **C) `C-IdemRO` 与 `eff(c)` 显式联动（残余 #6）**：
  - `model.py` 新增 `EFFECT_TO_INT`（五值枚举 `0..4`）与 `ToolContract.satisfies_idem_ro()` / `is_effect_consistent()`，允许构造含配置漂移的契约对象以供静态验证与求解器直接检出。
  - `encoding.py` 三编码器同步接入 `eff(c)` 枚举守卫（`BitWidthSpec.w_eff = 3`、`bvule(eff_bv, 1)`、`0 <= eff <= 1`、`Eff(Assign(v))`），直接拒绝 `FINANCIAL` / `NON_IDEMPOTENT_WRITE` / `EXTERNAL_NOTIFY` 误标 `idem=True` 或 `IDEMPOTENT_WRITE` 误标 `ro=True` 的漂移配置。
- **D) AC3 MUS 验证器超时对齐与状态分类、文案与包路径统一（残余 #7）**：
  - `verify_mus_minimality` 与新增的 `verify_mus_minimality_status` 默认单步超时对齐主超时 **`30,000 ms`**，并在 `SolveResult.mus_status` 与 `CSV_FIELDS` 中显式区分 `MUS-verified`、`MUS-timeout-approx`、`MUS-failed`、`MUS-unverified`、`N/A`（超时保守保留或复验 `unknown` 不再误记为 `False`/`MUS-failed`）。
  - 修复 `results/report_full.md` 中的规模与 AC3 文案残留，并统一规范包路径命名说明。
- **E) 测试与小规模回归验证（v1.2）**：
  - `uv run --offline pytest`：**58/58 全绿**（在 v1.1 的 44 项基础上新增 10 个测试函数 / 14 项测试用例，覆盖未定义字段交集守卫、双 `NUM` 守卫、V3 范围守卫与域外对抗谓词、空集边界、五类 `eff/ro/idem` 漂移检出、`WFR-k` 漂移拒绝及 AC3 MUS 超时分类）。
  - 小规模性能矩阵 `results/perf_small_v12.csv`（`n ∈ {10, 20, 50}` × `{SSR, PBR-Uniform, PBR-Coupled}` × `{BV, INT, QUANT}` × `{SAT-easy, SAT-tight, UNSAT-conflict}` × `seeds {42, 43}`，共 162 行）：三变体交叉一致率 **54/54 (100.0%)**，0 超时，SAT 见证校验 **108/108 (100.0%)**，UNSAT MUS 极小性验证 **54/54 `MUS-verified` (100.0%)**（0 `MUS-timeout-approx`、0 `MUS-failed`），与 v1.1 判定结果 0 回归，双轮复跑全部 23 个确定性列 100% 一致。
  - 复现命令：
    ```bash
    uv run --offline pytest
    PYTHONPATH=src uv run --offline python -m decidability.cli bench \
      --n-list 10,20,50 --queries SSR,PBR-Uniform,PBR-Coupled \
      --variants BV,INT,QUANT --regimes SAT-easy,SAT-tight,UNSAT-conflict \
      --modes B --schema-mode sub --seeds 42,43 --verify-mus \
      --out results/perf_small_v12.csv
    ```

## v1.1 形式化草案对齐说明

本仓库原型已对齐 `00-形式化草案-P8-v1.1.md`（§1.2 定义 1 与 §3.2 编码规格），补齐开放记录结构子类型的声明字段覆盖条件 $F_{\tau_2} \subseteq F_{\tau_1}$：

- **`src/decidability/model.py`**：
  - `SchemaSpec.is_subtype_of(other)`（判定 $\tau_1 \sqsubseteq_{\text{sub}} \tau_2$）在原有必填字段覆盖（$F_{\tau_2}^{\text{req}} \subseteq F_{\tau_1}^{\text{req}}$）、基础类型一致与有符号数值闭区间包含的基础上，新增声明字段宽度覆盖条件 **$F_{\tau_2} \subseteq F_{\tau_1}$**，并对全体 $f \in F_{\tau_2}$ 校验深度类型与数值区间（消除 v1 交集检验导致的传递性失效及开放记录可选字段反例，确立结构四元组上的偏序与完整五元组上的预序）。
  - `sub` 模式下仍遵循函数类型的**输入逆变**（$\tau^{\text{in}}(t) \sqsubseteq_{\text{sub}} \tau^{\text{in}}(c')$，即 $F_{\tau^{\text{in}}(c')} \subseteq F_{\tau^{\text{in}}(t)}$）与**输出协变**（$\tau^{\text{out}}(c') \sqsubseteq_{\text{sub}} \tau^{\text{out}}(t)$，即 $F_{\tau^{\text{out}}(t)} \subseteq F_{\tau^{\text{out}}(c')}$）。
- **`src/decidability/encoding.py`**：
  - `SMT-BV`（`QF_BV`）：为工具输入/输出声明字段集 $F_\tau$ 增加定宽位掩码 `cat_infld_bv` / `cat_outfld_bv` / `t_infld_bv` / `t_outfld_bv`，在 `bv_schema_sub_cond` 中增加 `(sup_fld_bv & ~sub_fld_bv) == 0` 约束。
  - `SMT-INT`（`QF_LIA`）：在 `int_schema_sub_cond` 中增加逐字段 $0/1$ 声明指示不等式 `has_sup <= has_sub`。
  - `SMT-QUANT`（`AUFLIA`）：在 `schema_in` / `schema_out` 全称量化公式中分别增加 `HasInField(Assign(v), f) => HasInField(t_v, f)` 与 `HasOutField(t_v, f) => HasOutField(Assign(v), f)`。
  - 模式 A（Clearance 精确相等）、模式 B（Denning 格区间）及 `sig` 模式保持不变；同步补齐 `_effective_field_universe`（确保未显式列入 `field_universe` 的模式字段亦纳入编码）与 `verify_mus_minimality` 超时对齐（继承 `solve_pbr` 的 `timeout_ms`）。
- **测试与小规模回归验证**：
  - `uv run pytest`：**44/44 全绿**（新增 8 项 v1.1 专项测试，覆盖开放记录宽度子类型接受/拒绝、可选字段缺失反例、预序/传递性、数值区间边界、深度类型冲突、`sig`/`sub` 一致性与差异及引理 2 全模式隔离）。
  - 小规模性能矩阵 `results/perf_small_v11.csv`（`n ∈ {10, 20, 50}` × `{SSR, PBR-Uniform, PBR-Coupled}` × `{BV, INT, QUANT}` × `{SAT-easy, SAT-tight, UNSAT-conflict}` × `seeds {42, 43}`，共 162 行）：三变体交叉一致率 **54/54 (100.0%)**，0 超时，SAT 见证校验 **108/108 (100.0%)**，UNSAT MUS 极小性验证 **54/54 (100.0%)**，与 v1 `results/perf_small.csv` 判定结果 0 回归，且双轮复跑全部 21 个确定性列 100% 一致。
  - 复现命令：
    ```bash
    uv run pytest
    PYTHONPATH=src uv run --offline python -m decidability.cli bench \
      --n-list 10,20,50 --queries SSR,PBR-Uniform,PBR-Coupled \
      --variants BV,INT,QUANT --regimes SAT-easy,SAT-tight,UNSAT-conflict \
      --modes B --schema-mode sub --seeds 42,43 --verify-mus \
      --out results/perf_small_v11.csv
    ```
