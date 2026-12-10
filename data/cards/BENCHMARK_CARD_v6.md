# 基准卡（benchmark card）

- 数据：`data10k_geo2`（14662 个口袋 / 6000 个 case）
- 切分：`domain_split/split_v6.json`（md5 `3a5f2c87b320c5cb55cbfd331510ca28`）
- 命中表：`/tmp/all02.tsv`；域注释：`domain_split/pocket_domain_units.json`

## A. 规模与组成

| split | cases | pockets | 配体类（前 4） | 最常见 CCD |
|---|---:|---:|---|---|
| train | 3994 | 9563 | druglike×6441, cofactor×2200, metal_cluster×433, glycan×293 | FAD×530, NAD×278, ADP×271 |
| val | 893 | 2371 | druglike×1520, cofactor×513, metal_cluster×211, glycan×90 | ADP×170, PEB×163, ATP×116 |
| test | 862 | 2061 | druglike×1297, cofactor×373, metal_cluster×249, NA×83 | HEM×182, GSH×151, TPP×75 |

- test 的域单元覆盖 74.3%；折叠（CATH topology / SCOP fold）覆盖 51.8%

## B. 泄漏审计（test → 非 test）

每个 test 口袋到"非 test"库的**最大序列同一性**：

| 统计量 | 值 |
|---|---:|
| p50 | null |
| p90 | null |
| p99 | null |
| max | null |

> 注：no hit at >=20% identity and >=0.8 coverage; max identity not measured below that threshold。

> 注：命中表只含 ≥20% 同一性的命中；"0.000" 表示**没有 ≥20% 的同源**，
> 不代表完全没有微弱相似。更灵敏的独立复核（`-s 9.5`）：v5 上 2/2,061（0.1%）。

| 阈值 | test 口袋中"存在 ≥ 该同一性同源"的比例 |
|---|---:|
| ≥20% | 0.00% |
| ≥30% | 0.00% |
| ≥40% | 0.00% |
| ≥50% | 0.00% |

## B2. 结构通道（Foldseek TM，test → train/val）

| 阈值 | 蛋白层面 | 且同 CCD |
|---|---:|---:|
| TM ≥ 0.5 | 64.3% | 11.1% |
| TM ≥ 0.7 | 30.5% | 0.0% |
| TM ≥ 0.9 | 2.5% | 0.0% |

- 命中表：`tmp_chains_tm.m8`（TMalign，TM≥0.4 起收）；口径为**单链** TM。

## C. 复现

- split md5：`3a5f2c87b320c5cb55cbfd331510ca28`
- 命中表：`/tmp/all02.tsv`（mmseqs easy-search，min-seq-id 0.2，-c 0.8，cov-mode 0）
- 生成：`make_splits_v5.py`（Pfam ∪ 两两命中边 → 并查集 → 80/10/10）
- 体检：`bench/benchmark_card.py`（本文件）
