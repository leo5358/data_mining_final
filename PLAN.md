# 期末專題研究計畫

**中文題目**　高維語意資料的非監督降維評估——線性投影、流形學習與結構保留壓縮之比較研究

**英文題目**　Evaluating Structure Preservation and Cross-Domain Generalization in Unsupervised Dimensionality Reduction of Semantic Data

## 1. 研究動機與資料探勘定位

文字向量常有數百至數萬維。壓縮向量有機會降低儲存、近鄰檢索與分群成本，也可能把不同意圖的句子混在一起，或改變領域之間的相對距離。

本研究使用團隊共用的 **CLINC150**，固定文字表示、凍結預訓練模型，探討三件事。

- **局部語意**　壓縮後，一句話的近鄰中還有多少具有相同意圖（Intent）？
- **領域結構**　同領域（Domain）的不同意圖是否仍比跨領域意圖更接近？
- **泛化能力**　降維器套用到未參與擬合的句子或領域時，能維持多少原始語意結構？

主要成果為各方法的維度–語意保留曲線、達到預設保留門檻的最小受測維度，以及未見領域的逐組比較。下游分群與效率實驗列為第二優先。

## 2. 資料、切分與品質檢查

### 2.1 資料版本與標籤用途

使用 [CLINC150 官方資料快照 828f809](https://github.com/clinc/oos-eval/tree/828f8093932c8fe6ca7936c3d2e52903b1c523de/data) 中的 `data_full.json` 與 `domains.json`。合併 `train`、`val`、`test` 的範圍內語句，排除所有 `oos_*`，再依本研究規則切分。每個 Intent 有 150 筆，每個 Domain 有 15 個 Intent，共 **22,500 筆、150 個 Intent、10 個 Domain**。報告註明使用自訂切分，避免與[原論文](https://aclanthology.org/D19-1131/)的官方測試成績直接比較。

樣本 ID 由原始切分名稱與從零起算的列號組成（如 `train:0`）。檢查重複時，先將文字做 Unicode NFKC 正規化並轉為小寫，再去除首尾空白，將連續空白合併為單一空格。此版本有 5 組重複文字，其中 4 組涉及不同 Intent，1 組跨 Domain。輸出衝突清單，保留原文與原始標註。

無監督主實驗只將標籤用於切分與事後評估，降維器的 `fit` 不傳入標籤。另列的 k-NN 分類與 LDA 有監督對照可使用 Train 標籤。事先固定實驗設定。若需調參或提早停止，從當次 Train 另切驗證集，並只用內層訓練集擬合前處理與降維器。

### 2.2 Setting A 與 B

**Setting A · 同領域新樣本**　每個 Intent 分為 105 筆 Train（70%）和 45 筆 Test（30%）。將重複文字組全部留在 Train，其餘樣本按 Intent 分層。每層依 `SHA256("42|樣本ID")` 由小到大排列，前 45 筆為 Test。所有雜湊輸入均用 UTF-8 編碼，例如第一筆原始訓練資料使用 `42|train:0`。

**Setting B · 未見領域**　每次保留 3 個完整 Domain 當 Test，其他 7 個 Domain 當 Train。若某句同時出現在兩側，保留 Test 並在擬合前移除 Train 中的同文列。各組固定如下，10 個 Domain 都至少被留出一次。

| 切分 | Test 範圍 | Train 筆數 | Test 筆數 | TF-IDF 零向量 | 共同評估筆數 | 幾何子集筆數 |
|---|---|---:|---:|---:|---:|---:|
| A | 全部 10 個 Domain，依 Intent 分層 | 15,750 | 6,750 | 9 | 6,741 | 4,500 |
| B1 | `auto_and_commute`、`banking`、`credit_cards` | 15,750 | 6,750 | 3 | 6,747 | 1,350 |
| B2 | `home`、`kitchen_and_dining`、`meta` | 15,749 | 6,750 | 47 | 6,703 | 1,350 |
| B3 | `small_talk`、`travel`、`utility` | 15,749 | 6,750 | 42 | 6,708 | 1,350 |
| B4 | `work`、`auto_and_commute`、`home` | 15,750 | 6,750 | 2 | 6,748 | 1,350 |

表中數字已用上述快照及第 4.1 節的 TF-IDF 設定試算。B2、B3 各移除 1 筆訓練資料。B 的 Train 有 105 個 Intent，Test 有 45 個，兩側的 Intent 和 Domain 均無交集。每次擬合前檢查 Train 與 Test 的 ID、正規化文字均無重疊。

### 2.3 共同評估集與 Setting C 幾何子集

1. **檢查詞彙覆蓋率**　只在當次 Train 學習 TF-IDF 詞彙與 IDF。若測試句沒有任何詞項出現在詞彙表中，就會得到零向量，無法定義餘弦方向。記錄零向量 ID、各 Intent 的零向量數及覆蓋率（非零筆數 ÷ Test 筆數）。
2. **建立共同評估集**　在 TF-IDF 降維前先排除 Test 零向量。所有輸入表示、降維方法與各自的 `Original` 共用餘下的 ID。另報 MiniLM 在完整 Test 上的近鄰純度與領域對齊度，檢查排除未見詞彙樣本的影響。
3. **抽取 Setting C**　C 是每個切分內用於計算成對距離與繪圖的固定測試子集。從共同評估集依 Intent 分層，按 `SHA256("2025|樣本ID")` 由小到大各取前 30 筆。A 為 150 × 30 = 4,500 筆，每組 B 為 45 × 30 = 1,350 筆。保存索引，主實驗直接擷取已投影的座標，不在 C 重新擬合。若任一 Intent 不足 30 筆，先檢查資料版本與前處理，不從 Train 補樣。

## 3. 研究問題與判讀方式

| 問題 | 實驗設計 | 主要判讀依據 |
|---|---|---|
| RQ1　局部與全域語意是否存在權衡？ | 在 A 固定輸入表示與維度，比較不同降維方法 | Intent 近鄰純度與 Domain 對齊度相對於原始空間的變化 |
| RQ2　維度壓縮到哪裡仍能保留語意？ | 在 A 逐步降低維度，並在 B 各組重複量測 | 保留至少 95% 原始近鄰純度的最小受測維度，另列該維度的 Domain 指標 |
| RQ3　降維對下游分群和效率有何影響？ | 比較原始空間與 16、32、64 維的分群及近鄰檢索 | 分群 NMI、ARI、Silhouette、耗時及實際儲存大小 |
| RQ4　哪些映射能泛化到未見領域？ | 在 B1–B4 各自擬合、投影與評估 | 逐組比較相對於該組原始空間的純度保留率及 Domain 對齊度變化 |

## 4. 實驗設計與方法矩陣

### 4.1 輸入表示與快取

- **P0 · TF-IDF**　將原文交給 [`TfidfVectorizer`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)，採用 `analyzer="word"`、`ngram_range=(1, 2)`、`lowercase=True`、`norm="l2"`，其餘採 scikit-learn 1.10.0 預設值。各切分獨立擬合，快取鍵包含 Train ID 清單的雜湊與向量化設定。
- **P0 · MiniLM**　使用 `sentence-transformers/all-MiniLM-L6-v2`（384 維）。逐句編碼並做 L2 正規化。固定模型版本、輸入格式和樣本 ID 後，可跨切分重用向量。
- **P1 · 768 維對照**　使用 `BAAI/bge-base-en-v1.5`，固定版本、不加前綴，取 CLS 向量並做 L2 正規化。

### 4.2 實驗範圍與優先順序

| 優先度 | 方法 | 實驗規則 |
|---|---|---|
| P0 核心 | `Original` | 每個切分與輸入表示保留未降維基準 |
| P0 核心 | Gaussian Random Projection | 兩種輸入表示都執行，作為隨機投影基準 |
| P0 核心 | PCA / TruncatedSVD | 稠密向量用 PCA，稀疏 TF-IDF 用 TruncatedSVD |
| P0 核心 | [UMAP](https://umap-learn.readthedocs.io/en/latest/transform.html) | 固定 `metric="cosine"`、`output_metric="euclidean"`、`n_neighbors=15`、`min_dist=0.1` |
| P1 加分 | Autoencoder（AE） | 先在 MiniLM 做 MSE 重建，使用 Train 內的驗證集決定停止輪次 |
| P1 加分 | KMeans、k-NN 檢索 | 完成 RQ3 的品質與成本比較 |
| P2 延伸 | UMAP 鄰居數、All-but-the-Top、Whitening、MRL、距離保留 AE | 逐項改變一個條件，檢驗結果對設定的敏感度 |
| P2 延伸 | t-SNE | 僅在 C 上擬合並繪製 2D 探索圖。圖說註明擬合與繪圖共用樣本，結果不納入泛化排名與臨界維度估計 |
| P2 延伸 | LDA（有監督參考） | 僅在 A 用 Train Intent 標籤擬合，維度上限為訓練類別數減一，結果單獨呈現 |

**主實驗**涵蓋 A 與 B1–B4、兩種 P0 輸入、三種降維方法，以及 `d ∈ {2, 8, 16, 32, 64, 128}`。每個切分只用 Train 擬合前處理與降維器，再以同一映射轉換 Test。2D 圖採相同樣本，分別依 Domain 與代表性 Intent 上色。

### 4.3 重複實驗與彙整

- 固定切分及 C 的索引。隨機方法各跑 `[11, 23, 42]` 三個種子，UMAP 同步指定 `random_state` 與 `transform_seed`。完全確定性的方法只執行一次。
- 每個切分先報各種子的平均值與樣本標準差，單次結果的標準差記為 `N/A`。另列 B1–B4 各組數值及四組等權平均。部分領域重複出現，四組結果無法視為獨立樣本。
- 若投影含非有限值，標記失敗並記錄原因，維持各方法相同的樣本清單。缺少預定種子或維度時，標明缺項，待補齊後再報該組的臨界維度。
- A 與 B 的候選 Intent 數、每類筆數和 Domain 組成都不同。跨情境比較採各組相對於自身 `Original` 的變化，避免用原始分數差直接推論跨領域損失。

## 5. 量化評估指標

### 5.1 局部語意與臨界維度（RQ1、RQ2、RQ4）

**主指標為 Intent 近鄰純度（Neighborhood Purity@15）**。A 和 B 均在各自的共同評估集內互找近鄰，排除查詢樣本本身。距離相同時以 `SHA256("42|樣本ID")` 由小到大排序，避免標籤或資料列順序影響結果。近鄰名單確定後才讀取 Intent 標籤。

- 每筆查詢的純度為前 `k` 個近鄰中與查詢同 Intent 的比例。所有查詢取平均得到 `P@k`，以 `k=15` 為主，`k=5` 檢查敏感度。
- **A 額外報分類準確率**。以 Train 為有標籤的參考庫，對共同評估集做 k-NN 分類（`k=5, 15`）。採多數決，同票時取候選類別中距離最近者。**B 不做 Train → Test 的 Intent 分類**，因為 45 個測試 Intent 全未出現在訓練集。
- **距離規則**　原始向量均經 L2 正規化，主比較在原始及低維空間統一採歐氏距離。原始非零單位向量的近鄰排序與餘弦距離一致。低維座標維持降維器的輸出尺度，尤其保留 UMAP 的歐氏幾何。

**臨界維度的操作定義**　固定切分、輸入表示與方法，令 `P₀` 為同一批樣本在 `Original` 的 `P@15`，`P_d` 為維度 `d` 在各種子上的平均 `P@15`。

$$
R_d = \frac{P_d}{P_0}, \qquad
d_{95} = \min\{d \in \{2,8,16,32,64,128\} \mid R_d \ge 0.95\}.
$$

95% 是事先指定的**相對保留率**。例如原始純度為 0.80，目標為 0.76。保留率可超過 100%。若 `P₀ = 0` 則記為無法計算，若所有維度都未達標則記為「受測範圍內未達標」。同步呈現完整曲線，避免假設曲線單調。`d₉₅` 只描述受測維度下的語意保留情況，不能據此推定資料的內在維度，也不據此回頭調參。

### 5.2 領域與階層結構（RQ1、RQ4）

- **Intent 中心與 Domain 對齊度**　在共同評估集依真實 Intent 計算中心，再以歐氏距離和 average linkage 做階層分群。A 將 **150 個中心分為 10 群**，每個 B 將 **45 個中心分為 3 群**。對照中心所屬的真實 Domain，報 NMI、ARI 及其相對於 `Original` 的差值。這是使用標籤的事後結構檢查，與 RQ3 的逐句分群分開。
- **層級距離比**　在 C 計算「跨 Domain 句對的平均距離 ÷ 同 Domain 且不同 Intent 句對的平均距離」。大於 1 表示跨領域句對平均較遠。分母為 0 時記 `N/A`。
- **輔助指標**　在共同評估集分別依 Intent 和 Domain 計算 Silhouette，與未降維基準並列。

### 5.3 無標籤幾何保真度（Setting C）

對同一份 C 的原始向量與低維座標，使用第 5.1 節的距離規則和一致的樣本順序。

| 指標 | 衡量內容 |
|---|---|
| Trustworthiness（`k=15`） | 依原始空間的名次，懲罰降維後新增的假近鄰 |
| Continuity（`k=15`） | 依低維空間的名次，懲罰降維後遺失的原始近鄰 |
| 距離的 Spearman 等級相關係數 `ρ` | 取兩個距離矩陣嚴格上三角的對應句對，衡量全域距離排序的一致性 |

### 5.4 下游分群、檢索與成本（RQ3）

P1 先在 A 的共同評估集比較 `Original` 與 16、32、64 維。KMeans 對單句向量分群，固定 `n_clusters=150`、`n_init=10`，以 Intent 標籤計算 NMI、ARI，另報依預測群集計算的 Silhouette。若延伸至 B，每組改為 45 群。

在相同硬體與執行緒設定下，依第 5.1 節的近鄰純度規則，在共同評估集內執行精確的 15 近鄰檢索。分開記錄擬合、投影、分群與查詢耗時，暖機後重複計時三次取中位數。儲存量按實際陣列位元組計算，稀疏矩陣包含數值、索引與列指標。

P2 可加做 Agglomerative Clustering、DBSCAN 與多樣性分析。DBSCAN 同報群數、雜訊比例及評估涵蓋率，群數不足時將無法定義的指標記為 `N/A`。多樣性分析在固定 C 比較平均成對距離、平均最近鄰距離與 Vendi Score，註明距離尺度及相似度定義。

## 6. 建議專案目錄與可重現性

```text
data_mining_final/
├── data/                       # 本機資料、切分索引與向量快取，Git 忽略
│   ├── clinc150/
│   ├── splits/
│   └── embeddings/
├── configs/
│   └── experiment.yaml         # 資料版本、切分、方法、維度、種子與門檻
├── src/
│   ├── data_loader.py          # A、B1–B4 切分與重複檢查
│   ├── embeddings.py           # 輸入表示、零向量檢查與共同評估集
│   ├── minilm.py               # 固定版本的 MiniLM、BGE 編碼與向量快取
│   ├── reducers.py             # Train 擬合、Test 投影
│   ├── metrics.py              # 近鄰純度與意圖中心的領域對齊度
│   ├── geometry.py             # 固定 C 子集的近鄰與成對距離指標
│   ├── domain_diagnostics.py   # 逐句分群、領域連結方式與近鄰分析
│   ├── extensions.py           # 內層驗證、AE 與白化 PCA
│   ├── downstream.py           # 分群、檢索與計時
│   └── summary.py              # 多種子彙整與臨界維度
├── scripts/
│   ├── 01_prepare_data.py      # 準備資料與向量，建立並驗證 C 索引
│   ├── 02_run_reduction.py     # RQ1、RQ2、RQ4
│   ├── 03_run_downstream.py    # RQ3
│   ├── 04_plot_figures.py      # 單次實驗的語意結構圖
│   ├── 05_summarize.py         # 多種子比較圖與彙整表
│   ├── 06_run_minilm.py        # MiniLM 向量快取及 Original 基準
│   ├── 07_geometry.py          # C 子集的單組與跨領域幾何保真度
│   ├── 08_plot_projections.py  # 同一批 C 樣本的領域與意圖二維圖
│   ├── 09_label_silhouette.py  # 共同評估集的真實標籤 Silhouette
│   ├── 10_benchmark.py         # A 的分群、檢索、成本與分類
│   ├── 11_benchmark_tables.py  # 驗證各種子並重建下游表格
│   ├── 12_extensions.py        # MiniLM 與 BGE 的延伸比較
│   ├── 13_extension_report.py  # 重建延伸實驗彙整表與圖
│   ├── 14_domain_diagnostics.py # S1–S3 逐次分數
│   └── 15_domain_report.py      # 補充實驗彙整表與圖
├── outputs/                    # 各次實驗結果、彙整表與圖
├── PLAN.md
├── requirements.txt
└── README.md
```

每次輸出保留資料版本、切分名稱與索引雜湊、輸入表示、降維方法及參數、目標維度、種子、樣本數、指標與執行狀態。保存套件版本與硬體資訊。公開報告僅附彙整結果與重現指令。

## 7. 執行時程與驗收（3–4 週）

### 第 1 週 · 資料與基準（P0）

- [x] 建立 Python 3.12 環境，固定 TF-IDF 實驗的相依套件與設定檔。
- [x] 檢查標籤映射與重複文字，驗證第 2 節表中的五組筆數、標籤交集、TF-IDF 覆蓋率及 C 索引。
- [x] 完成各切分的 TF-IDF 快取，用小型人工資料測試排除自身、平手排序與門檻判定。
- [x] 固定 MiniLM 模型版本，完成向量快取與各切分、各輸入表示的 `Original` 分數。MiniLM 另有完整 Test 對照。[MiniLM 基準結果](docs/MINILM_BASELINE.md)

### 第 2 週 · 同領域壓縮（P0）

- [x] 完成 A 的 TF-IDF、TruncatedSVD 與 Random Projection 六個維度、三個種子的[保留率與領域對齊度比較](docs/PROGRESS_AND_PRESENTATION.md)，判定兩方法的 `d₉₅`。
- [x] 在 A 上以 MiniLM 向量執行 [PCA 和 Random Projection](docs/MINILM_REDUCTION.md)，彙整六個維度與 `d₉₅`。
- [x] 為 A 的兩種輸入補上 [UMAP 實驗](docs/UMAP_SETTING_A.md)，涵蓋六個維度與三個種子。
- [x] 產出 A 的 [RQ1 領域對齊度與 RQ2 保留曲線、`d₉₅` 表及種子變異](docs/UMAP_SETTING_A.md)。在 C 上以原始向量對照自身，三項幾何保真度指標均為 1（容許浮點誤差）。

### 第 3 週 · 跨領域泛化與主報告（P0）

- [x] 完成 B1–B4 的 [TF-IDF 基準比較](docs/TFIDF_CROSS_DOMAIN.md)，逐組列出覆蓋率、P@15 保留率、領域對齊度與 `d₉₅`，另報四組等權平均。
- [x] 完成 B1–B4 的 [MiniLM PCA 與隨機投影比較](docs/MINILM_REDUCTION.md)，逐組列出 `d₉₅` 與領域對齊度，另報四組等權平均。
- [x] 完成 B1–B4 的 144 組 UMAP 投影與 384 組 C 子集幾何評估，彙整[逐組數據與種子變異](docs/RESULTS.md)。
- [x] 完成 [RQ1、RQ2、RQ4 核心報告](docs/CORE_REPORT.md)，附二維投影、逐句 Silhouette、限制和重現指令。A 的 k-NN 分類和 RQ3 正式比較見第 4 週。

### 第 4 週 · 下游驗證及延伸（P1 / P2）

- [x] 完成 A 的 [RQ3 分群、近鄰檢索與成本比較](docs/DOWNSTREAM.md)，並在相同維度評估 Train → Test 的 k-NN 分類。
- [x] 加入 [768 維 BGE 對照及 MiniLM Autoencoder](docs/EXTENSIONS.md)，完成五組切分和六個維度的比較。
- [x] 選做 P2 的 PCA 白化消融，更新報告與 README，以保存的設定、索引和各次分數重建彙整表與保留曲線。

## 8. 補充實驗 · Intent 與 Domain 的結構檢查

詳見[補充實驗計畫](docs/SUPPLEMENTARY_PLAN.md)、[正式報告](docs/DOMAIN_DIAGNOSTICS.md)與[逐組數據](docs/DOMAIN_TABLES.md)。本輪針對 RQ1、RQ3、RQ4 的判讀做事後敏感度分析，保留原始平均連結結果與 RQ2 的 `d₉₅` 定義。

- [x] S1 在 A 的同一批句子上，比較 10 個 Domain 與 150 個 Intent 的 KMeans 分群。
- [x] S2 在 A、B1–B4 固定意圖中心，比較平均連結與 Ward 的分群大小、NMI 和 ARI。
- [x] S3 在同一批中心量測跨意圖的同領域近鄰比例，對照隨機期望與降維前後變化。
- [x] 核對完整結果，重建圖表並將限制寫入核心報告。

選做的 Qwen3 尚缺可核對樣本 ID 的共用向量，本輪未執行。
