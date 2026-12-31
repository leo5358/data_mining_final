# Data Mining Final Project

本專案使用 CLINC150，研究高維語意向量降維後，句子的近鄰是否仍有相同意圖（Intent），以及意圖之間能否保留領域（Domain）結構。

**[個人期末書面報告（LaTeX）](docs/41371216h_final_report.tex)**

## 重現書面報告的實驗

在專案根目錄執行下列指令。需有 Make 和 Python 3.12，首次執行需連網下載套件、CLINC150 和 MiniLM 模型。

```sh
make experiment
```

指令會建立或使用 `.venv`，安裝固定版本的相依套件並準備資料。如果現有的 `.venv` 使用其他 Python 版本，可用 `make experiment EXPERIMENT_ENV=venv` 另建 Python 3.12 環境。

[實驗程式](scripts/17_experiment.py) 依照[設定檔](configs/experiment.yaml)執行 A、B1–B4。MiniLM 比較 PCA、UMAP 和高斯隨機投影，TF-IDF 比較 Truncated SVD、UMAP 和高斯隨機投影。每種方法測試 2、8、16、32、64、128 維。PCA 每個維度跑一次，其他方法使用種子 11、23、42，共 480 次投影。

每個切分都在共同評估集內排除自己，計算同意圖的 P@15。先平均各種子的 P@15，再除以同切分、同表示法的原始 P@15。最小達標維度 `d95` 依未四捨五入的保留率判定。B 的曲線是 B1–B4 保留率的等權平均。

結果寫入 `outputs/clinc150/experiment/`，不修改報告原始檔。

| 檔案 | 內容 |
|---|---|
| `results.md` | 原始純度、最小達標維度、各維度的保留率與實測 P@15 |
| `retention.png` | MiniLM 與 TF-IDF 在 A 和 B 的四張保留率曲線圖 |
| `summary.json` | 未四捨五入的彙整數據、設定與版本 |
| `scores/` | 各組的原始分數與逐種子、逐維度的計算進度 |

UMAP 耗時較長。中斷後再次執行 `make experiment` 會重用設定相符的已完成分數。預設最多同時處理四組，記憶體有限時可用 `make experiment EXPERIMENT_JOBS=1`。如需從頭重算並保留舊結果，可用 `make experiment EXPERIMENT_ARGS="--work-dir /tmp/clinc-new"` 指定新的空目錄。

為重現報告的初步實驗，這個指令對未降維的 TF-IDF 使用原版 scikit-learn 歐氏距離計算。第 2 步的一般流程仍採修正後的同距判定，兩者的結果分開儲存。跨平台執行時，浮點運算與 UMAP 的數值可能略有差異。

## 編譯書面報告

在專案根目錄使用 XeLaTeX 編譯。圖表由 TikZ 繪製，無須額外的圖片檔。

```sh
xelatex -output-directory=docs docs/41371216h_final_report.tex
xelatex -output-directory=docs docs/41371216h_final_report.tex
```

第二次編譯會更新書籤。PDF 輸出至 `docs/41371216h_final_report.pdf`，只保存在本機。

## 實驗結果摘要

MiniLM 搭配 PCA 在 A 和 B1–B4 都於 32 維首次達到 95% 門檻。UMAP 在 A 用兩種輸入都只需 2 維，但在未見領域中，兩種輸入的六個維度都未達標。固定在 32 維，MiniLM 的 PCA 和 UMAP 分別保留四組平均 96.98% 和 42.19% 的原始 P@15。

**延伸實驗**　768 維 BGE 與 384 維 MiniLM 搭配 PCA，五組切分都在 32 維首次達標。A 的 32 維 P@15 分別為 86.25% 和 79.46%。MiniLM 的 Autoencoder 在 B1 則要到 64 維才達標。

**補充實驗 S1–S3**　在四組未見領域中，MiniLM 和 BGE 的 PCA 32 維都保留了至少 95% 的同意圖近鄰純度。但排除同意圖後，兩模型最近五個意圖中心的同領域比例平均分別下降 10.78 和 12.56 個百分點。

核心流程支援 **TF-IDF 與 MiniLM** 的資料切分、向量快取、降維、語意與幾何評估、KMeans 與繪圖。TF-IDF 使用 TruncatedSVD，MiniLM 使用 PCA，兩者都能與高斯隨機投影和 UMAP 比較。

**Setting A 的 UMAP 與幾何保真度**　兩種輸入的 UMAP 都在 2 維首次達到 95% 門檻。TF-IDF 和 MiniLM 分別保留原始 P@15 的 101.93% 和 99.24%。在固定的 4,500 句子集上，兩者的成對距離 Spearman 相關係數卻只有 0.135 和 0.181。

**MiniLM 降維結果**　A 和 B1–B4 的 PCA 都在 32 維首次保留至少 95% 的原始 P@15。隨機投影在 A 的受測範圍內未達標，在 B1–B4 則於 64 或 128 維達標。

**TF-IDF 降維結果**　書面報告的 Setting A 初步實驗中，128 維的 SVD 與隨機投影分別保留原始 P@15 的 78.58% 和 66.71%。兩者在六個受測維度都未達 95% 門檻。使用第 2 步修正後的同距排序，SVD 在 128 維的保留率為 78.59%。

## 正式資料的離線展示

在 Python 3.12 虛擬環境中，首次準備資料、切分和 MiniLM 向量需要網路。若本機已有完整快取，直接執行最後一行即可。

```sh
python -m pip install -r requirements-minilm.txt
python scripts/01_prepare_data.py --download
python scripts/06_run_minilm.py
make demo-real
```

開啟終端機列出的 `outputs/clinc150/demo-real/index.html`。程式用 B1 訓練集擬合 PCA，重算 6,747 句的原始與 32 維 P@15，再列出第一句的前 15 個近鄰。若本機有 MiniLM 跨領域比較圖，程式會將它嵌入頁尾。可用 `python scripts/16_demo_real.py --sample-id train:101` 更換示例。頁面含資料集原句，只存本機。展示不下載檔案，缺少快取時會提醒先完成準備。

## 結果版本與投影檔案

TF-IDF 的同距判定已改用稀疏單位向量的內積。第 2 步將距離版本及各維度投影的 SHA-256 寫入實驗紀錄。第 3、7、8、9 步讀座標時會核對檔案內容。舊檔若缺少雜湊、版本過舊或內容不符，請用相同切分、方法與種子重跑第 2 步。`--run-missing` 只補缺少紀錄的實驗，請勿混用不同批次。若要保留舊結果，請在各步驟用 `--work-dir` 指定同一個新工作目錄。

## 快速開始

在專案根目錄使用 Python 3.12 建立環境。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make demo
make test
```

`make demo` 使用 360 筆合成句子，安裝相依套件後可完全離線執行。它會準備五組切分，再以 A、SVD、種子 11 完成示範。打開 `outputs/demo/A/svd-11/structure.png` 即可查看結果。圖上的虛線代表原始 TF-IDF 分數。**示範數值只用來檢查流程，請勿引用為 CLINC150 的研究結果。**

沒有 Make 時可逐步執行下列指令。

```sh
python scripts/01_prepare_data.py --demo
python scripts/02_run_reduction.py --demo
python scripts/03_run_downstream.py --demo
python scripts/04_plot_figures.py --demo
python -m unittest discover -s tests -v
```

## 使用 CLINC150

第一步會核對 [CLINC150 官方快照](https://github.com/clinc/oos-eval/tree/828f8093932c8fe6ca7936c3d2e52903b1c523de/data) 的 SHA-256。加上 `--download` 才會下載缺少的檔案，既有檔案不會被覆寫。若已有相同版本的 `data_full.json` 與 `domains.json`，請放在 `data/clinc150/` 並省略 `--download`。

```sh
python scripts/01_prepare_data.py --download
python scripts/02_run_reduction.py --split A --method svd --seed 11
python scripts/03_run_downstream.py --split A --method svd --seed 11
python scripts/04_plot_figures.py --split A --method svd --seed 11
```

第 1 步同時產生 A 與 B1–B4，並依各組共同評估集抽出 C 子集。每組測試集有 6,750 句，排除 TF-IDF 零向量後的共同評估筆數見[書面報告](docs/41371216h_final_report.tex)。第 2–4 步一次處理一組設定，請在三個指令中使用相同的參數。繪圖只需要第 2 步的結果，可略過分群。

### 比較多個種子與臨界維度

完成第 1 步後，可以直接執行下列指令。它會用第 2 步補跑缺少的 SVD 與隨機投影結果，再彙整同一切分的所有種子。第 3、4 步不影響此比較。

```sh
python scripts/05_summarize.py --split A --run-missing
```

已備妥結果時，省略 `--run-missing` 即可只讀取各次的 `reduction.json`。若出現失敗紀錄、樣本或參數不一致，請檢查錯誤訊息並用第 2 步重跑指定的方法及種子。程式不會以缺漏的結果估計 `d₉₅`。離線示範可在 `make demo` 後執行 `python scripts/05_summarize.py --demo --run-missing`。

第 5 步在 `outputs/clinc150/A/` 產生 `retention.png` 與 `summary.json`。後者提供平均值、樣本標準差、領域指標差值與 `d₉₅`。每個方法的狀態為 `reached`（達標）、`not_reached`（受測範圍內未達標）或 `undefined`（原始純度為零）。門檻固定為原始 P@15 的 95%。

### 比較未見領域

```sh
python scripts/05_summarize.py --cross-domain --run-missing
```

此指令會保留 B1–B4 各自的彙整，並在 `outputs/clinc150/cross-domain/` 產生總表 `summary.json` 和比較圖 `retention.png`。先以每組自身的原始分數計算 P@15 保留率、領域 NMI 與 ARI 差值，再將各組結果等權平均。`d₉₅` 逐組列出。若任一組原始 P@15 為零，該方法各維度的等權平均保留率記為 `null`。

### 重現 MiniLM 未降維基準

```sh
python -m pip install -r requirements-minilm.txt
python scripts/01_prepare_data.py --download
python scripts/06_run_minilm.py
```

第 6 步評估全部五組切分，將分數寫入 `outputs/clinc150/minilm/original.json`。第一次依設定下載模型並核對 SHA-256。所有句子的 384 維 L2 正規化向量會快取在 `data/embeddings/clinc150/minilm/`，之後可離線跨切分重用。向量依樣本 ID 對齊，`common` 使用第 1 步的評估集，`full_test` 使用未排除零向量樣本前的完整 Test。若已完成第 1 步，可直接執行第 6 步。

### 比較 MiniLM 降維方法

完成第 1 步並安裝 MiniLM 相依套件後即可執行。第 5 步會呼叫第 2 步補跑缺少的實驗，兩者都能建立或重用第 6 步的向量快取。第 6 步另提供完整 Test 基準。

```sh
python scripts/05_summarize.py --representation minilm --split A --run-missing
python scripts/05_summarize.py --representation minilm --cross-domain --run-missing
```

結果位於 `outputs/clinc150/minilm/`，與 TF-IDF 分開。例如 `A/pca/` 保存確定性的 PCA 結果，`A/rp-11/` 保存種子 11 的隨機投影。PCA 各維度使用完整 SVD 執行一次，樣本標準差為 `null`。第 3 步對 PCA 結果做 KMeans 時使用設定檔第一個種子。

### 加入 UMAP 與 Setting C 幾何評估

完成第 1 步後執行下列指令。只做 TF-IDF 時可省略 MiniLM 相依套件及指定 `--representation minilm` 的指令。

```sh
python -m pip install -r requirements-umap.txt -r requirements-minilm.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python scripts/05_summarize.py --include-umap --run-missing
python scripts/05_summarize.py --include-umap --representation minilm --run-missing
python scripts/07_geometry.py --method umap
python scripts/07_geometry.py --method umap --representation minilm
```

第 5 步沿用已有的單次實驗，將三方法比較另存到各切分的 `with-umap/`。也可加上 `--cross-domain`，四組平均另存於 `cross-domain/with-umap/`。預設兩方法比較與 `make demo` 都不需要 UMAP 套件。

第 7 步在單一切分一次彙整一個方法，直接從各種子的 `d*.npy` 取出 C 的座標。輸出 `geometry/<方法>.json` 含各種子分數、平均與樣本標準差。請保留第 2 步輸出的座標。若只剩 `reduction.json`，請用第 2 步重跑對應的方法及種子。幾何指標固定使用 15 個近鄰，需要超過 30 筆樣本。離線示範請用 A，示範版 B 的子集只有 24 筆。

### 跨領域幾何、二維圖與逐句評估

以下指令重現 B1–B4 的三方法比較，再以 B1 為例查看投影與真實標籤下的 Silhouette。將 `minilm` 改為 `tfidf` 可重現另一組輸入。

```sh
python scripts/05_summarize.py --representation minilm --cross-domain --include-umap --run-missing
python scripts/07_geometry.py --representation minilm --cross-domain --include-umap
python scripts/08_plot_projections.py --representation minilm --split B1 --include-umap
python scripts/09_label_silhouette.py --representation minilm --split B1 --include-umap
```

- 第 7 步加上 `--cross-domain` 後，每組只計算一次原始 C 子集的距離排名，供各方法共用。四組等權平均與各組分數存於 `cross-domain/with-umap/geometry.json`，圖表為 `geometry.png`。任一組指標無法計算時，該指標的等權平均為 `null`。
- 第 8 步在 `B1/with-umap/projections.png` 顯示同一批 C 樣本，按領域與代表性意圖上色。隨機方法取設定檔的第一個種子。依名稱排序後，選第一個領域中的前四個意圖，各方法都沿用相同選擇。
- 第 9 步使用完整共同評估集，分別以真實意圖與領域計算 Silhouette，輸出 `B1/with-umap/label_silhouette.json`。第 3 步則以 KMeans 預測的群集計算 Silhouette，兩者的標籤來源不同。

第 7–9 步讀取已完成的投影，不會重新擬合。上面四個指令都省略 `--include-umap` 時會比較兩種基準方法，彙整與圖表直接寫在各切分或 `cross-domain/` 下。

### Setting A 的下游分群、檢索與 k-NN 分類

第 10 步只需要第 1 步的資料和索引。它重新擬合降維器，以同一映射轉換 Train 和共同評估集，分開量測擬合、測試投影、KMeans 和精確 15 近鄰檢索耗時。若只想快速試跑，可在 `make demo` 後執行 `python scripts/10_benchmark.py --demo`，比較原始向量、16 與 32 維的 SVD 和 RP。

```sh
python -m pip install -r requirements-minilm.txt -r requirements-umap.txt
python scripts/01_prepare_data.py --download
python scripts/10_benchmark.py --representation minilm --include-umap
python scripts/10_benchmark.py --representation tfidf --include-umap
python scripts/11_benchmark_tables.py outputs/clinc150/minilm/A/with-umap/benchmark.json --figure minilm-downstream.png
python scripts/11_benchmark_tables.py outputs/clinc150/A/with-umap/benchmark.json --figure tfidf-downstream.png
```

第 10 步會固定數值運算庫的執行緒設定。請依序執行，完整計時會多次擬合 UMAP。省略 `--include-umap` 時，結果放在 A 目錄下。第 11 步核對完成狀態、種子和統計後，將 Markdown 表格印到終端機，加上 `--figure` 可另存圖表。

### 延伸比較 · Autoencoder、768 維 BGE 與 PCA 白化

第 12 步使用第 1 步的五組切分。兩種表示都使用 ONNX Runtime 和 Tokenizers，套件版本沿用 MiniLM 環境。首次執行會取得缺少的模型，BGE 模型檔約 416 MiB。第 12 步各自執行完整比較，無需先跑第 2–11 步。

```sh
python -m pip install -r requirements-minilm.txt
python scripts/01_prepare_data.py --download
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/12_extensions.py --representation minilm
python scripts/12_extensions.py --representation bge
python scripts/13_extension_report.py
```

- 第 12 步在 `outputs/clinc150/extensions/` 寫入 `minilm.json` 和 `bge.json`。兩者都含各組原始分數、PCA 和白化 PCA。MiniLM 另含內層 PCA、AE 三種子的逐維結果、驗證索引和各輪重建誤差。
- 第 13 步讀取兩份結果，核對設定、索引、向量快取鍵、維度與種子，再產生 `summary.json`、`tables.md` 和 `retention.png`。相同設定可直接重建圖表，無須重新編碼或訓練。原始資料和第 1 步索引需保留。
- `--demo` 示範需在第 1、12、13 步都指定，第 1 步請省略 `--download`。兩種模型首次編碼仍需下載。

### S1–S3 · 意圖與領域分群、連結方式及同領域近鄰

完成第 1 步、安裝 `requirements-minilm.txt` 後即可執行。第 14 步可建立或重用 MiniLM 和 BGE 快取，首次編碼需要取得模型。若使用示範資料，請在第 1、14、15 步都指定 `--demo`。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/14_domain_diagnostics.py
python scripts/15_domain_report.py
```

第 14 步在 `outputs/clinc150/domain-diagnostics/` 產生 `runs.json`。第 15 步檢查切分、種子與快取鍵，重建 `summary.json`、`tables.md`、`linkage.png` 和 `neighbors.png`。

### 命令列參數

| 參數 | 用途 |
|---|---|
| `--representation` | 第 2–5、7–10 步選擇 `tfidf`（預設）或 `minilm`。第 12 步須指定 `minilm` 或 `bge` |
| `--split` | `A` 評估同領域新樣本，`B1` 至 `B4` 各保留三個未見領域 |
| `--cross-domain` | 第 5、7 步一次比較 B1–B4，與 `--split`、`--method` 互斥 |
| `--include-umap` | 第 5、8–10 步與第 7 步的跨領域模式在原本兩種方法外加入 UMAP |
| `--method` | 第 2–4 步與第 7 步的單一切分模式預設為 TF-IDF 的 `svd` 或 MiniLM 的 `pca`，兩者均可指定 `rp` 或 `umap` |
| `--seed` | 隨機方法在第 2–4 步預設 11，第 5、7、9、10 步使用設定檔內的所有種子（11、23、42）。PCA 請省略此參數 |
| `--config` | 改用其他 YAML，預設為 [configs/experiment.yaml](configs/experiment.yaml) |
| `--work-dir` | 指定 `data/` 與 `outputs/` 的父目錄，預設為專案根目錄 |

## 程式與輸出

| 模組 | 負責項目 |
|---|---|
| [data_loader.py](src/data_loader.py) | 版本檢查、排除 OOS、同文檢查、分層抽樣與跨領域切分 |
| [embeddings.py](src/embeddings.py) | 僅用 Train 擬合 TF-IDF，記錄 Test 零向量與共同評估 ID |
| [minilm.py](src/minilm.py) | 以固定版本的 MiniLM 或 BGE 編碼並驗證跨切分向量快取 |
| [reducers.py](src/reducers.py) | 僅用 Train 擬合降維器，投影共同評估集 |
| [metrics.py](src/metrics.py) | 測試集內排除自身的 P@5、P@15、意圖中心對領域的 NMI、ARI，以及真實標籤的 Silhouette |
| [geometry.py](src/geometry.py) | 固定 C 子集的 Trustworthiness、Continuity、距離 Spearman 相關係數與層級距離比 |
| [downstream.py](src/downstream.py) | 逐句 KMeans、分類準確率、計時及實際陣列儲存量 |
| [domain_diagnostics.py](src/domain_diagnostics.py) | 分群交叉評分、意圖中心平均連結與 Ward、同領域近鄰及配對差值 |
| [extensions.py](src/extensions.py) | 內層驗證切分、AE 早停、PCA 對照與延伸實驗核對 |
| [summary.py](src/summary.py) | 驗證不同種子的結果是否可比，彙整分數、保留率、臨界維度與留出組的等權平均 |

切分索引與重複清單位於 `data/splits/`，稀疏向量位於 `data/embeddings/`。變更切分或 TF-IDF 設定後需重跑第 1 步。各次結果依資料來源、切分、方法及種子區分，例如下列正式資料輸出。

```text
outputs/clinc150/A/svd-11/
├── reduction.json     # 設定、執行狀態、原始與各維度的語意指標
├── d16.npy            # 16 維投影，其他維度各有一個檔案
├── downstream.json    # KMeans 分群結果
└── structure.png      # 近鄰純度與領域對齊度曲線
```

`data/` 與實驗輸出由 Git 忽略。重跑相同組合會更新該目錄。若要隔離不同版本，可指定另一個 `--work-dir`。

## 後續工作

後續可測試 UMAP 鄰居數或加入距離保留損失，檢查未見領域的結論對設定是否敏感。
