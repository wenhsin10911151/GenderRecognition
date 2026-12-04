# (參考用，建議直接看 4. 程式執行順序總表 的部分) 圖形識別專題｜PCA 程式執行與測試手冊

> 本筆記整理 資料前處理、五折交叉驗證、PCA 特徵萃取、資料交付與最終測試流程。
> 採用最新版 `createFolds.m`，不使用 `cvpartition()` 或 `pca()`，PCA 以 Gram Matrix 搭配 `eig()` 自行實作。
> 以下以先前已建立的 MATLAB 程式為基礎，提供執行指令及測試程式碼；不是將所有既有函式重新實作一次。

[TOC]

## 1. 組員 A 的工作目標

- 讀取原始影像、自動建立標籤、統一影像尺寸與向量格式。
- 建立四種分類方法可以共同使用的五折資料分割。
- 每一折只使用當折訓練資料建立 PCA，再投影訓練與驗證資料。
- 將不同 PCA 維度的特徵提供給組員 B（Bayes）及 C（MLP）。
- 等 B、C 完成模型選擇後，使用完整訓練集重建 PCA，並投影獨立測試集。
- 整理平均影像、PCA 維度上限、記憶體、解釋變異量及時間分析，支援報告與 Demo。

### 1.1 共用資料規格

| 項目 | 規格 |
| --- | --- |
| 訓練集 | 200 張，男性與女性各 100 張 |
| 獨立測試集 | 100 張，男性與女性各 50 張 |
| 影像大小 | 640 × 640 × 3（RGB） |
| 原始特徵數 $d$ | 1,228,800 |
| 標籤 | `man_` → 0；`woman_` → 1 |
| 資料排列 | 每一 row 是一張圖片，每一 column 是一個特徵 |
| 原始資料 `X` | `single`；像素正規化為 [0, 1] |
| PCA 投影 `coeff` / `mu` / `Z` | 依前版函式：single / double / double |
| 五折分割 | 依人物群組分層，固定亂數種子 42 |
| 初次維度實驗 | `kList = [5, 10, 20]` |
| 正式維度實驗（建議） | `kList = [5, 10, 20, 30, 50, 80, 100, 150]`，以有效秩為限 |

影像數量來自專題說明；標籤、儲存型別、亂數種子與候選維度是本組建議的實作規格。人物群組的定義是假設 `man_46_1.png` 與 `man_46_2.png` 是同一人物的兩張照片，需與老師資料集規則確認。

## 2. 專題資料夾結構

```text
GenderRecognition/
├── train/                       # 200 張訓練圖片
├── test/                        # 100 張獨立測試圖片
├── test0.txt                    # 原始練習程式，保留參考
├── makeLabelFile.m              # Script：建立訓練標籤
├── train_labels.csv             # 自動產生
├── test_labels.csv              # 最終測試前建立
├── loadDataset.m                # Function：讀圖與向量化
├── checkDataset.m               # Script：檢查資料前處理
├── showMeanImages.m             # Script：顯示平均影像
├── createFolds.m                # Function：人物群組五折分割
├── checkFolds.m                 # Script：驗證並儲存分割
├── fitPCA.m                     # Function：訓練 PCA
├── transformPCA.m               # Function：PCA 投影
├── testPCA.m                    # 新增建議：小矩陣單元測試
├── testOneFold.m                # 新增建議：真實資料單折測試
├── prepareCV.m                  # Script：正式五折 PCA
├── checkCVOutput.m              # 新增建議：驗證五折輸出
├── plotExplainedVariance.m      # 新增建議：繪製 PCA 分析圖
├── prepareFinal.m               # Script：最終 PCA 與測試投影
├── checkFinalOutput.m           # 新增建議：驗證最終輸出
├── showEigenfaces.m             # 新增建議：選用視覺化
└── results/
    ├── cv_folds.mat
    ├── cv_folds.csv
    ├── pca_cv_data.mat
    ├── pca_final_data.mat
    └── pca_model.mat
```

:::info
**Script 與 Function 的差別**：Script 可直接按 Run 或輸入檔名執行；Function 必須傳入參數，通常由其他 Script 呼叫。不要直接按 Run 執行 `loadDataset.m`、`createFolds.m`、`fitPCA.m` 或 `transformPCA.m`，否則可能遇到 Not enough input arguments。
:::

## 3. 完整工作流程圖

```mermaid
flowchart TD
    A[train：200 張訓練影像] --> B[makeLabelFile.m 建立標籤]
    B --> C[train_labels.csv]
    A --> D[loadDataset.m 讀圖及向量化]
    C --> D
    D --> E[checkDataset.m 驗證 X、Y、filenames]
    E --> F[showMeanImages.m 平均影像分析]
    E --> G[createFolds.m 群組五折分割]
    G --> H[checkFolds.m 驗證及儲存分割]
    H --> I[cv_folds.mat / csv 供全組共用]
    J[fitPCA.m 與 transformPCA.m] --> K[testPCA.m 小矩陣測試]
    I --> L[testOneFold.m 單折 PCA 測試]
    K --> L
    L --> M[prepareCV.m 正式五折 PCA]
    I --> M
    M --> N[checkCVOutput.m 驗證輸出]
    N --> O[pca_cv_data.mat]
    O --> P[組員 B：PCA + Bayes]
    O --> Q[組員 C：PCA + MLP]
    O --> R[plotExplainedVariance.m]
    P --> S[依 CV 結果確認 kBayes 和分類器設定]
    Q --> T[依 CV 結果確認 kMLP 和分類器設定]
    S --> U[prepareFinal.m]
    T --> U
    A --> U
    V[test：100 張獨立測試影像] --> U
    W[test_labels.csv] --> U
    U --> X[checkFinalOutput.m]
    X --> Y[pca_final_data.mat]
    X --> Z[pca_model.mat]
    Y --> AA[B、C 最終模型與測試評估]
    Z --> AB[Demo 與 Eigenfaces]
```

平均影像是探索性分析，不是正式五折 PCA 的輸入。`test/` 只在最終階段使用。

### 3.1 每一折 PCA 的內部流程

```mermaid
flowchart TD
    A[foldID：選擇當前 fold] --> B[X_train：160 張]
    A --> C[X_val：40 張]
    B --> D[fitPCA：計算訓練平均向量 mu]
    D --> E[資料中心化 A = X_train - mu]
    E --> F[分塊計算 Gram Matrix]
    F --> G[eig、排序、移除近零 eigenvalues]
    G --> H[取得 PCA 投影矩陣 coeff]
    H --> I[transformPCA：投影訓練資料]
    B --> I
    H --> J[transformPCA：投影驗證資料]
    C --> J
    I --> K[Z_train：160 x k]
    J --> L[Z_val：40 x k]
    K --> M[儲存特徵、標籤、索引與時間]
    L --> M
    M --> N{五折完成？}
    N -->|否| A
    N -->|是| O[輸出 pca_cv_data.mat]
```

**關鍵：**每折的 `mu`、`coeff` 必須只從 `X_train` 估計；`X_val` 不參與 PCA 訓練。

## 4. 程式執行順序總表

| 順序 | 程式 | 類型 | 目的 | 成功判斷 |
| --- | --- | --- | --- | --- |
| 1 | `makeLabelFile.m` | Script | 依檔名前綴建立標籤 | `train_labels.csv`，200 筆 |
| 2 | `loadDataset.m` | Function | 讀圖、resize、normalize、vectorization | `X`、`Y`、`filenames` |
| 3 | `checkDataset.m` | Script | 確認資料矩陣及標籤 | X 為 200 × 1228800，Y 為 200 × 1 |
| 4 | `showMeanImages.m` | Script | 平均影像與向量方向檢查 | 顯示男、女、整體平均影像 |
| 5 | `createFolds.m` | Function | 建立分層人物群組五折 | `foldID`、`groupID` |
| 6 | `checkFolds.m` | Script | 檢查各折、保存共用分割 | 每折 160/40，重疊群組 0 |
| 7 | `fitPCA.m` | Function | 訓練 PCA | `coeff`、`mu`、`explained` |
| 8 | `transformPCA.m` | Function | 使用既有 PCA 投影資料 | `Z` 為 n × k |
| 9 | `testPCA.m` | Script（新增） | 小矩陣驗證 PCA 數值正確性 | `Small PCA test passed!` |
| 10 | `testOneFold.m` | Script（新增） | 真實資料單折測試 | 160 × 20、40 × 20（有效秩足夠時） |
| 11 | `prepareCV.m` | Script | 完整五折、匯出 PCA 特徵 | `pca_cv_data.mat` |
| 12 | `checkCVOutput.m` | Script（新增） | 驗證五折輸出一致性 | `All CV output checks passed!` |
| 13 | `plotExplainedVariance.m` | Script（新增） | 繪製累積解釋變異量 | 五折曲線 |
| 14 | 建立 `test_labels.csv` | 準備工作 | 對應測試影像標籤 | 100 筆，男女各 50 |
| 15 | `prepareFinal.m` | Script | 完整訓練集 PCA 與測試投影 | `pca_final_data.mat`、`pca_model.mat` |
| 16 | `checkFinalOutput.m` | Script（新增） | 驗證最終資料與模型 | `Final PCA output checks passed!` |
| 17 | `showEigenfaces.m` | Script（選用） | 顯示 PCA 特徵方向 | Eigenfaces 視覺化 |

上述 Function 只需要先建立、儲存，真正執行時由 Script 自動呼叫。第 4、13、17 項是分析與視覺化，不是完成分類所必須的程式依賴。

## 5. 第一階段：資料前處理

### Step 1 — `makeLabelFile.m`

**目的：**讀取 `train/` 的檔名，自動建立 `filename`、`label` 兩欄，避免依檔案排序猜測標籤。

在 MATLAB Current Folder 切換至專題目錄後，執行：

```matlab
makeLabelFile
```

預期輸出：

```text
圖片總數：200
男性數量：100
女性數量：100
Label 建立完成！
```

產生 `train_labels.csv`，例如：

| filename | label |
| --- | ---: |
| man_1_1.png | 0 |
| man_1_2.png | 0 |
| woman_1_1.png | 1 |
| woman_1_2.png | 1 |

**測試程式碼（Command Window）：**

```matlab
T = readtable('train_labels.csv', 'TextType', 'string');
assert(height(T) == 200);
assert(numel(unique(T.filename)) == 200);
assert(all(ismember(T.label, [0, 1])));
assert(sum(T.label == 0) == 100);
assert(sum(T.label == 1) == 100);
assert(all(startsWith(T.filename(T.label == 0), 'man_')));
assert(all(startsWith(T.filename(T.label == 1), 'woman_')));
disp(T(1:5, :));
disp('Label check passed!');
```

如果出現找不到圖片或數量錯誤，檢查 Current Folder、`train/` 路徑、PNG 副檔名和檔名規則。

### Step 2 — `loadDataset.m`

**目的：**將原始影像轉為統一的數值資料矩陣，並依檔名對應正確標籤。

最新版函式介面必須包含第三個輸出：

```matlab
function [X, Y, filenames] = loadDataset(inputFolder, labelFile)
```

影像讀取流程：

```mermaid
flowchart LR
    A[PNG] --> B[RGB 三通道]
    B --> C[Resize 640 x 640]
    C --> D[im2single 正規化]
    D --> E[展平成 row vector]
    E --> F[寫入 X 的一列]
    G[CSV 標籤] --> H[依檔名對應 Y]
```

**測試程式碼：**

```matlab
[X, Y, filenames] = loadDataset('train', 'train_labels.csv');
size(X)
size(Y)
size(filenames)
whos X Y filenames
```

預期結果：

| 變數 | 大小 | 型別 |
| --- | --- | --- |
| `X` | 200 × 1228800 | single |
| `Y` | 200 × 1 | double |
| `filenames` | 200 × 1 | string |

`X` 的記憶體約為 983,040,000 bytes（983.04 MB，十進位）；不含其他暫存資料。

### Step 3 — `checkDataset.m`

**目的：**正式確認資料量、矩陣方向、標籤與圖片可還原性。

```matlab
checkDataset
```

如果舊版 `checkDataset.m` 有 `cvpartition`、`training(cv, fold)` 或 `test(cv, fold)`，移除那段舊的分割程式，或改用最新版 `createFolds`；不要再使用 Statistics and Machine Learning Toolbox 的分割函式。

**補充測試程式碼（執行 Step 2 或最新版 checkDataset 後，確認 Workspace 有 X、Y、filenames）：**

```matlab
assert(isequal(size(X), [200, 1228800]));
assert(isequal(size(Y), [200, 1]));
assert(isequal(size(filenames), [200, 1]));
assert(isa(X, 'single'));
assert(sum(Y == 0) == 100 && sum(Y == 1) == 100);
assert(all(startsWith(filenames(Y == 0), 'man_')));
assert(all(startsWith(filenames(Y == 1), 'woman_')));

% 分塊檢查像素值，避免配置整個大型 logical 矩陣
for first = 1:8192:size(X, 2)
    cols = first:min(first+8191, size(X, 2));
    B = X(:, cols);
    assert(all(isfinite(B(:))));
    assert(min(B(:)) >= 0 && max(B(:)) <= 1);
end
clear B

% 還原第一張圖片
img = reshape(X(1, :), [640, 640, 3]);
figure; imshow(img); title(filenames(1), 'Interpreter', 'none');
disp('Dataset check passed!');
```

預期：200 張影像，男性與女性各 100 張；第一張還原影像應與原始影像縮放後一致。

### Step 4 — `showMeanImages.m`

**目的：**理解平均向量是對相同位置的像素跨樣本取平均，而非計算每張圖片的平均亮度。

```matlab
showMeanImages
```

核心計算：

```matlab
men_meanVector = mean(X(Y == 0, :), 1);
women_meanVector = mean(X(Y == 1, :), 1);
total_meanVector = mean(X, 1);
```

**測試程式碼（執行 Script 後）：**

```matlab
assert(isequal(size(men_meanVector), [1, 1228800]));
assert(isequal(size(women_meanVector), [1, 1228800]));
assert(isequal(size(total_meanVector), [1, 1228800]));

% 兩類樣本數相等，因此整體平均約等於兩類平均的平均
err = max(abs(double(total_meanVector) - ...
    (double(men_meanVector) + double(women_meanVector))/2));
assert(err < 1e-5);
fprintf('Mean image check passed, error = %.3g\n', err);
```

預期：三個平均向量都是 1 × 1228800；三張平均影像是 640 × 640 × 3，可能比單張照片模糊。

:::warning
平均影像使用全部 200 張訓練資料，只用於探索性分析。五折 PCA 必須另行計算各折訓練平均，不可沿用此處的平均向量。
:::

## 6. 第二階段：建立五折交叉驗證

### Step 5 — `createFolds.m`

**目的：**根據人物群組進行分層五折，避免同一人物的成對照片分散到訓練與驗證資料。

```matlab
[foldID, groupID] = createFolds(filenames, Y);
```

預期兩個輸出均為 200 × 1。示例（Fold 編號僅示意）：

| filenames | groupID | foldID |
| --- | --- | ---: |
| man_46_1.png | man_46 | 3 |
| man_46_2.png | man_46 | 3 |
| woman_1_1.png | woman_1 | 1 |
| woman_1_2.png | woman_1 | 1 |

**測試程式碼（接續資料載入）：**

```matlab
[foldID, groupID] = createFolds(filenames, Y);
assert(isequal(size(foldID), [200, 1]));
assert(isequal(size(groupID), [200, 1]));
assert(all(ismember(foldID, 1:5)));
assert(numel(unique(groupID)) == 100);

% 每個群組兩張，而且只能屬於一折
G = unique(groupID);
for i = 1:numel(G)
    idx = groupID == G(i);
    assert(nnz(idx) == 2);
    assert(numel(unique(foldID(idx))) == 1);
    assert(numel(unique(Y(idx))) == 1);
end

% 固定 seed 應重現相同分割
[foldID2, groupID2] = createFolds(filenames, Y);
assert(isequal(foldID, foldID2));
assert(isequal(groupID, groupID2));
disp('Group fold check passed!');
```

### Step 6 — `checkFolds.m`

**目的：**確認五折資料分配合理，並將共用分割檔交付全組。

```matlab
checkFolds
```

預期每一折：

```text
Training images: 160
Validation images: 40
Training Male: 80
Training Female: 80
Validation Male: 20
Validation Female: 20
Overlapping groups: 0
```

| 項目 | 每折訓練 | 每折驗證 |
| --- | ---: | ---: |
| 男性圖片 | 80 | 20 |
| 女性圖片 | 80 | 20 |
| 總張數 | 160 | 40 |
| 人物群組數 | 80 | 20 |

產生 `results/cv_folds.mat`、`results/cv_folds.csv`（依先前加入儲存段落的版本）。

**補充測試程式碼：**

```matlab
S = load('results/cv_folds.mat');
coverage = zeros(numel(S.Y), 1);
for fold = 1:5
    tr = S.foldID ~= fold;
    va = S.foldID == fold;
    assert(nnz(tr) == 160 && nnz(va) == 40);
    assert(nnz(S.Y(tr) == 0) == 80 && nnz(S.Y(tr) == 1) == 80);
    assert(nnz(S.Y(va) == 0) == 20 && nnz(S.Y(va) == 1) == 20);
    assert(isempty(intersect(S.groupID(tr), S.groupID(va))));
    coverage = coverage + double(va);
end
assert(all(coverage == 1));
disp('All folds passed!');
```

`coverage == 1` 表示每張圖片恰好成為一次驗證資料。

## 7. 第三階段：PCA 核心函式與單元測試

### Step 7 — `fitPCA.m`

**目的：**從當折訓練資料計算 PCA 平均向量、投影方向與解釋變異量。

```matlab
[coeff, mu, explained] = fitPCA(X_train, k);
```

數學流程（樣本為 rows）：

$$
\mu=\frac{1}{n}\sum_{i=1}^{n}x_i,\qquad A=X_{train}-\mathbf{1}\mu
$$

原始 Scatter Matrix：

$$S=A^TA\in\mathbb{R}^{d\times d}$$

因為 $d=1,228,800$，直接建立 double 矩陣約需：

$$d^2\times8=12,079,595,520,000\text{ bytes}\approx12.08\text{ TB}$$

因此改用：

$$G=AA^T\in\mathbb{R}^{n\times n}$$

$$Gu_i=\lambda_i u_i,\qquad w_i=\frac{A^Tu_i}{\sqrt{\lambda_i}}\quad(\lambda_i>0)$$

$$W_k=[w_1,\ldots,w_k]$$

每折 160 張時，Gram Matrix 僅為 160 × 160，double 約 204.8 KB（不包含原始資料、投影矩陣等）。

$$k_{\max}\leq\min(d,n-1)$$

| 情況 | 理論最大有效主成分 |
| --- | ---: |
| 五折中的 160 張訓練資料 | 159 |
| 完整 200 張訓練資料 | 199 |

以前版 `fitPCA` 為例，會過濾近零特徵值，因此實際輸出維度可能小於要求的 k。

### Step 8 — `transformPCA.m`

**目的：**使用已經訓練完成的 `coeff`、`mu`，將任意相同前處理規格的影像向量投影至 PCA 空間。

$$Z=(X-\mathbf{1}\mu)W_k$$

```matlab
Z_train = transformPCA(X_train, coeff, mu);
Z_val = transformPCA(X_val, coeff, mu);
```

| 變數（k = 20，且有效秩足夠） | 預期大小 |
| --- | --- |
| `coeff` | 1228800 × 20 |
| `mu` | 1 × 1228800 |
| `explained` | 20 × 1 |
| `Z_train` | 160 × 20 |
| `Z_val` | 40 × 20 |

### Step 9 — 建立 `testPCA.m`（小矩陣單元測試）

**目的：**先用可手算的資料檢查 PCA 數值是否正確，不必每次都讀取 200 張大圖片。

以下為完整測試 Script：

```matlab
clear; clc;
X = single([3 0; -3 0; 0 1; 0 -1]);
k = 2;
[coeff, mu, explained] = fitPCA(X, k);
Z = transformPCA(X, coeff, mu);

assert(isequal(size(coeff), [2, 2]));
assert(isequal(size(mu), [1, 2]));
assert(isequal(size(Z), [4, 2]));
assert(norm(mu) < 1e-8);
assert(norm(double(coeff)'*double(coeff) - eye(k), 'fro') < 1e-5);
assert(norm(mean(Z, 1)) < 1e-6);
assert(norm(explained(:) - [90; 10]) < 1e-5);

% 與直接投影公式比對
expectedZ = (double(X) - mu) * double(coeff);
assert(norm(Z - expectedZ, 'fro') < 1e-6);

% 新資料使用同一組 PCA 參數
Xnew = single([2 3]);
Znew = transformPCA(Xnew, coeff, mu);
assert(isequal(size(Znew), [1, 2]));
assert(norm(Znew - (double(Xnew)-mu)*double(coeff)) < 1e-6);

% 中心化後最大有效維度為 2；要求 10 維時應自動限制
[W2, ~, ~] = fitPCA(X, 10);
assert(size(W2, 2) == 2);

disp('Explained variance (%):');
disp(explained);
disp('Small PCA test passed!');
```

執行 `testPCA`，預期：

```text
Explained variance (%):
    90
    10
Small PCA test passed!
```

本例 Scatter Matrix 為 $\operatorname{diag}(18,2)$。PCA 特徵向量的正負號可以不同，不能以固定正負號判定錯誤，因此測試使用正交性、變異量與投影公式檢查。

### Step 10 — 建立 `testOneFold.m`（真實資料單折測試）

**目的：**只測試 Fold 1 的 20 維 PCA，確保整個流程正確，再執行五折。

```matlab
clear; clc;
[X, Y, filenames] = loadDataset('train', 'train_labels.csv');
[foldID, groupID] = createFolds(filenames, Y);
fold = 1;
tr = foldID ~= fold;
va = foldID == fold;
assert(nnz(tr) == 160 && nnz(va) == 40);
assert(isempty(intersect(groupID(tr), groupID(va))));

X_train = X(tr, :); Y_train = Y(tr);
X_val = X(va, :); Y_val = Y(va);
clear X

k = 20;
[coeff, mu, explained] = fitPCA(X_train, k);
Z_train = transformPCA(X_train, coeff, mu);
Z_val = transformPCA(X_val, coeff, mu);
r = size(coeff, 2);
assert(r >= 1 && r <= k);
assert(isequal(size(mu), [1, 1228800]));
assert(isequal(size(coeff), [1228800, r]));
assert(isequal(size(Z_train), [160, r]));
assert(isequal(size(Z_val), [40, r]));
assert(all(isfinite(Z_train(:))) && all(isfinite(Z_val(:))));
assert(all(isfinite(explained(:))) && all(explained(:) >= 0));
assert(sum(explained) <= 100 + 1e-6);

% 訓練投影應接近零平均；驗證投影不必是零平均
relativeMean = norm(mean(Z_train, 1)) / max(1, norm(Z_train, 'fro'));
assert(relativeMean < 1e-6);

% 分塊檢查投影矩陣是否近似正交
WtW = zeros(r, r);
for first = 1:8192:size(coeff, 1)
    idx = first:min(first+8191, size(coeff, 1));
    Wb = double(coeff(idx, :));
    WtW = WtW + Wb'*Wb;
end
orthError = norm(WtW-eye(r), 'fro');
assert(orthError < 1e-3);

fprintf('Training size: %d x %d\n', size(Z_train,1), size(Z_train,2));
fprintf('Validation size: %d x %d\n', size(Z_val,1), size(Z_val,2));
fprintf('Actual PCA dimension: %d\n', r);
fprintf('Orthogonality error: %.3g\n', orthError);
if r < k
    warning('Effective PCA rank is below requested dimension.');
end
disp('One fold PCA test passed!');
```

預期（有效秩至少 20 時）：

```text
Training size: 160 x 20
Validation size: 40 x 20
Actual PCA dimension: 20
Orthogonality error: 接近 0
One fold PCA test passed!
```

實際浮點誤差依資料與 MATLAB 環境而異；若誤差檢查不通過，先查數值精度與近零特徵值，而不是任意放寬門檻。

## 8. 第四階段：正式五折 PCA 與資料交付

### Step 11 — `prepareCV.m`

**目的：**將五折分割、PCA 訓練、訓練與驗證投影、計時和結果輸出整合成一個 Script。

必須使用最新版的群組分割寫法：

```matlab
[X, Y, filenames] = loadDataset('train', 'train_labels.csv');
[foldID, groupID] = createFolds(filenames, Y);

for fold = 1:5
    trainIdx = foldID ~= fold;
    valIdx = foldID == fold;
    % 後續依既有 prepareCV.m 訓練與投影 PCA、儲存結果
end
```

上面只是確認關鍵介面的片段，不是完整 `prepareCV.m` 的替代版本；請保留上一版完整的 PCA、計時與存檔程式。

先設定 `kList = [5, 10, 20];`，執行：

```matlab
prepareCV
```

預期每折的輸出（有效秩足夠時）：

```text
===== Processing Fold 1 =====
Training images: 160
Validation images: 40
Overlapping groups: 0
Training size: 160 x 20
Validation size: 40 x 20
PCA Training Time: (實測秒數)
Training Projection Time: (實測秒數)
Validation Projection Time: (實測秒數)
...
PCA Cross Validation 資料準備完成！
```

成功後再修改為 `kList = [5, 10, 20, 30, 50, 80, 100, 150];` 並重新執行。若某折有效秩不足，程式會移除超過各折共同有效維度的候選值；正式結果以儲存的 `kList` 為準。

| 檔案 | 用途 |
| --- | --- |
| `results/pca_cv_data.mat` | PCA 特徵、標籤、維度、索引與計時 |
| `results/cv_folds.mat` | 全組共用五折分割 |
| `results/cv_folds.csv` | 方便人工核對與依檔名對照分割 |

:::warning
正式實驗應凍結分割規則。現行 `prepareCV.m` 會重新呼叫 `createFolds`，固定種子與相同資料規格下可重現分割；交付後若修改群組演算法、資料或亂數種子，應通知全組重新執行比較實驗。其他組員應使用交付的分割檔，而非各自隨機切割。
:::

### Step 12 — 建立 `checkCVOutput.m`

**目的：**驗證五折 PCA 特徵檔確實可供分類器使用，並確認與共用分割檔一致。

```matlab
clear; clc;
D = load('results/pca_cv_data.mat');
S = load('results/cv_folds.mat');
folds = D.folds;
kList = D.kList;
assert(numel(folds) == 5);
assert(~isempty(kList) && all(kList > 0));
assert(all(kList == floor(kList)));
assert(isequal(D.filenames, S.filenames));
assert(isequal(D.foldID, S.foldID));
assert(isequal(D.groupID, S.groupID));

coverage = zeros(numel(S.Y), 1);
for f = 1:5
    F = folds(f);
    tr = F.trainIdx(:); va = F.valIdx(:);
    assert(isequal(tr, find(S.foldID ~= f)));
    assert(isequal(va, find(S.foldID == f)));
    assert(isempty(intersect(S.groupID(tr), S.groupID(va))));
    assert(isequal(F.Y_train, S.Y(tr)));
    assert(isequal(F.Y_val, S.Y(va)));
    assert(size(F.Z_train, 1) == 160);
    assert(size(F.Z_val, 1) == 40);
    assert(size(F.Z_train, 2) == size(F.Z_val, 2));
    assert(size(F.Z_train, 2) >= max(kList));
    assert(size(F.Z_train, 2) <= 159);
    assert(all(isfinite(F.Z_train(:))));
    assert(all(isfinite(F.Z_val(:))));
    assert(numel(F.explained) == size(F.Z_train, 2));
    assert(all(isfinite(F.explained(:))) && all(F.explained(:) >= 0));
    assert(sum(F.explained) <= 100 + 1e-6);
    times = [F.pcaTrainTime, F.trainProjectionTime, F.valProjectionTime];
    assert(all(isfinite(times)) && all(times >= 0));
    coverage(va) = coverage(va) + 1;
    fprintf('Fold %d: train %d x %d, val %d x %d\n', f, ...
        size(F.Z_train,1), size(F.Z_train,2), ...
        size(F.Z_val,1), size(F.Z_val,2));
end
assert(all(coverage == 1));
disp('Available PCA dimensions:'); disp(kList);
disp('All CV output checks passed!');
```

執行 `checkCVOutput`，預期五折均通過，並顯示可使用的 PCA 維度。初次測試正常時，每折為 160 × 20、40 × 20；正式實驗有效秩足夠時則為 160 × 150、40 × 150。

### 8.1 提供給組員 B、C 的使用方式

分類器只需要讀取同一份 PCA 特徵檔，不必各自重新計算 PCA。

```matlab
load('results/pca_cv_data.mat');
fold = 1;
k = 10;
assert(ismember(k, kList));
Z_train = folds(fold).Z_train(:, 1:k);
Y_train = folds(fold).Y_train;
Z_val = folds(fold).Z_val(:, 1:k);
Y_val = folds(fold).Y_val;
```

| 變數 | 大小（k = 10） |
| --- | --- |
| Z_train | 160 × 10 |
| Y_train | 160 × 1 |
| Z_val | 40 × 10 |
| Y_val | 40 × 1 |

對所有候選維度及五折進行分類實驗：

```matlab
for k = kList
    for fold = 1:5
        Z_train = folds(fold).Z_train(:, 1:k);
        Y_train = folds(fold).Y_train;
        Z_val = folds(fold).Z_val(:, 1:k);
        Y_val = folds(fold).Y_val;
        % B/C 在此訓練分類器及計算 Accuracy、ROC、AUC
    end
end
```

每折 PCA 的座標系可能不同，因此每折應使用自己的訓練特徵建立分類器，不應直接混合不同 fold 的 PCA 特徵訓練同一模型。

### Step 13 — 建立 `plotExplainedVariance.m`

**目的：**觀察增加 PCA 維度時，累積解釋變異量如何改變。

$$R(k)=100\times\frac{\sum_{i=1}^{k}\lambda_i}{\sum_j\lambda_j}\%$$

```matlab
clear; clc;
load('results/pca_cv_data.mat', 'folds');
figure; hold on;
for f = 1:5
    cumulative = cumsum(folds(f).explained);
    assert(all(diff(cumulative) >= -1e-8));
    assert(cumulative(end) <= 100 + 1e-6);
    plot(1:numel(cumulative), cumulative, 'LineWidth', 1.5);
end
xlabel('Number of PCA Components');
ylabel('Cumulative Explained Variance (%)');
title('PCA Explained Variance');
legend('Fold 1','Fold 2','Fold 3','Fold 4','Fold 5', 'Location','best');
grid on; ylim([0 100]);
saveas(gcf, 'results/pca_explained_variance.png');
```

執行 `plotExplainedVariance` 後，預期圖中有五條非遞減曲線。若只保留 20 個主成分，曲線不一定到達 100%；較高的解釋變異量也不保證較高的分類準確率。

## 9. 第五階段：最終訓練與獨立測試

**開始條件：**組員 B、C 已使用交叉驗證選定 `kBayes`、`kMLP` 和各自分類器的設定。不得根據獨立測試集成績反覆挑選維度。

### Step 14 — 建立 `test_labels.csv`

若 `test/` 的檔名也遵循 `man_` / `woman_` 規則，可在 Command Window 執行：

```matlab
files = dir(fullfile('test', '*.png'));
filename = string({files.name})';
isMan = startsWith(filename, 'man_');
isWoman = startsWith(filename, 'woman_');
assert(numel(filename) == 100);
assert(all(isMan | isWoman), '未知的測試圖片命名規則');
assert(nnz(isMan) == 50 && nnz(isWoman) == 50);
label = double(isWoman);
T = table(filename, label);
writetable(T, 'test_labels.csv');
disp('Test labels saved!');
```

若測試圖片命名規則不同，必須依老師提供的正確標註建立 CSV，不能猜測。不要直接用舊的 `makeLabelFile.m` 覆蓋 `train_labels.csv`。

### Step 15 — `prepareFinal.m`

**目的：**使用全部 200 張訓練影像重新建立 PCA，接著使用同一組 `mu`、`coeff` 投影 100 張獨立測試影像。

```mermaid
flowchart TD
    A[CV 結果：確認 kBayes、kMLP] --> B[kMax = max of selected dimensions]
    C[200 張訓練影像] --> D[fitPCA 最終 PCA]
    B --> D
    D --> E[保存 mu、coeff、explained]
    C --> F[transformPCA 訓練投影]
    E --> F
    G[100 張測試影像] --> H[transformPCA 測試投影]
    E --> H
    F --> I[Z_train 和 Y_train]
    H --> J[Z_test 和 Y_test]
    I --> K[pca_final_data.mat]
    J --> K
    E --> L[pca_model.mat]
    K --> M[組員 B/C 訓練最終分類器及測試]
```

執行：

```matlab
prepareFinal
```

輸入示例（不是實驗所得最佳維度）：

```text
Bayes PCA dimension: 20
MLP PCA dimension: 50
最終 PCA 資料準備完成
```

若 `kBayes = 20`、`kMLP = 50`，則 `kMax = 50`，預期結果：

| 變數 | 大小 |
| --- | --- |
| Z_train | 200 × 50 |
| Y_train | 200 × 1 |
| Z_test | 100 × 50 |
| Y_test | 100 × 1 |
| coeff | 1228800 × 50 |
| mu | 1 × 1228800 |
| explained | 50 × 1 |

產生 `results/pca_final_data.mat` 和 `results/pca_model.mat`。

### Step 16 — 建立 `checkFinalOutput.m`

**目的：**檢查最終資料矩陣、標籤數量、所選維度及 PCA 模型是否一致。

```matlab
clear; clc;
D = load('results/pca_final_data.mat');
kMax = max([D.kBayes, D.kMLP]);
assert(all([D.kBayes, D.kMLP] >= 1));
assert(all(mod([D.kBayes, D.kMLP], 1) == 0));
assert(isequal(size(D.Z_train), [200, kMax]));
assert(isequal(size(D.Z_test), [100, kMax]));
assert(isequal(size(D.Y_train), [200, 1]));
assert(isequal(size(D.Y_test), [100, 1]));
assert(nnz(D.Y_train == 0) == 100 && nnz(D.Y_train == 1) == 100);
assert(nnz(D.Y_test == 0) == 50 && nnz(D.Y_test == 1) == 50);
assert(all(isfinite(D.Z_train(:))) && all(isfinite(D.Z_test(:))));

% 以 matfile 檢查模型尺寸，不必載入整個投影矩陣
M = matfile('results/pca_model.mat');
assert(isequal(size(M, 'coeff'), [1228800, kMax]));
assert(isequal(size(M, 'mu'), [1, 1228800]));
assert(isequal(size(M, 'explained'), [kMax, 1]));

% 訓練 PCA 投影應接近零平均
relativeMean = norm(mean(D.Z_train,1)) / max(1,norm(D.Z_train,'fro'));
assert(relativeMean < 1e-6);
disp('Final PCA output checks passed!');
```

這是輸出一致性測試，不能單獨證明整個過程沒有資料洩漏；仍須檢查 `prepareFinal.m` 只從訓練集估計 PCA，並確認測試集未用於模型選擇。若訓練與測試資料的人物編號使用同一個全域命名空間，也應確認兩者人物群組不重疊；若編號在兩套資料中各自重新編號，單靠檔名無法驗證身份重疊。

組員 B、C 取得各自所需資料的方式：

```matlab
load('results/pca_final_data.mat');
Z_train_bayes = Z_train(:, 1:kBayes);
Z_test_bayes = Z_test(:, 1:kBayes);
Z_train_mlp = Z_train(:, 1:kMLP);
Z_test_mlp = Z_test(:, 1:kMLP);
% Y_train / Y_test 為共用標籤。
% B/C 必須用完整訓練特徵重新訓練各自的分類器。
```

### Step 17 — 建立 `showEigenfaces.m`（選用）

**目的：**將 PCA 投影方向還原為影像，協助說明 PCA 學到哪些主要變異方向。

```matlab
clear; clc;
M = matfile('results/pca_model.mat');
k = size(M, 'coeff');
numFaces = min(10, k(2));
figure;
for i = 1:numFaces
    face = reshape(M.coeff(:, i), [640, 640, 3]);
    face = mat2gray(face);
    subplot(2, 5, i); imshow(face);
    title(sprintf('PC %d', i));
end
saveas(gcf, 'results/eigenfaces.png');
```

預期顯示最多 10 張特徵方向影像。Eigenfaces 不是原始人臉照片，正負號及亮暗視覺化也可能因特徵向量符號而不同。

## 10. Command Window 執行速查

### 現在先執行（模型選擇前）

```matlab
% 確認全部依賴函式已放在 Current Folder
makeLabelFile
checkDataset
showMeanImages
checkFolds
testPCA
testOneFold
prepareCV
checkCVOutput
plotExplainedVariance
```

第一次 `prepareCV` 用小維度；通過後改正式候選維度並重新執行 `prepareCV`、`checkCVOutput`、`plotExplainedVariance`。各 Script 會自行清理 Workspace 或載入資料，建議逐一執行，方便定位錯誤。若要執行各節的 Workspace 測試片段，請先執行該節指定的前置程式。

### B、C 確認最佳參數後再執行

先完成 Step 14 建立 `test_labels.csv`，再執行：

```matlab
prepareFinal
checkFinalOutput
showEigenfaces
```

## 11. 最終交付清單

| 交付項目 | 接收者 | 用途 |
| --- | --- | --- |
| `cv_folds.csv`、`cv_folds.mat` | 全組（含 LDA） | 統一五折分割，依檔名對照 |
| `pca_cv_data.mat` | B、C | 五折與多維度分類實驗 |
| `pca_final_data.mat` | B、C | 最終模型訓練與獨立測試 |
| `pca_model.mat` | 系統整合與 Demo | 新影像使用相同 PCA 投影 |
| `loadDataset.m`、`createFolds.m`、`fitPCA.m`、`transformPCA.m` | 全組 | 可重現程式與共同介面 |
| 平均影像、解釋變異量、Eigenfaces（選用） | 報告負責人 | PCA 分析圖表 |

## 12. 報告與時間分析注意事項

| 項目 | 應說明的內容 |
| --- | --- |
| PCA 理論 | 中心化、Scatter Matrix、Gram Matrix、Eigenvector、投影公式 |
| 記憶體 | 原始特徵矩陣、Gram Matrix、投影矩陣分別計算 |
| 維度上限 | 160 張訓練最多 159 維，完整 200 張最多 199 維；實際依有效秩 |
| 維度實驗 | 使用多種 k，結合 B/C 的 Accuracy、ROC、AUC 討論 |
| Training Time | PCA fit、訓練投影、分類器訓練的成本與計時範圍 |
| Inference Time | PCA 投影與分類器預測；是否包含讀圖與前處理必須統一註明 |
| 模型參數 | 分類器參數與 PCA 儲存量分開，PCA 需保存 d 個均值及 d × k 個投影係數 |

目前 `prepareCV.m` 記錄的是最大候選維度 `kMax` 的共同 PCA 訓練及投影時間，不能直接宣稱為每個 k 的獨立實測時間。若要比較不同 k 的端到端時間，需額外依統一計時規則實測，並與 B、C 使用同一硬體環境、相同計時範圍。`prepareFinal.m` 的現行版本保存 PCA 訓練與測試投影時間；若還需要最終訓練資料投影時間，可另外加 `tic/toc`。不要將離線預先投影後的分類器預測時間誤報為整個系統的推論時間。

## 13. 常見錯誤與排查

| 錯誤或現象 | 處理方式 |
| --- | --- |
| `Unrecognized function or variable 'cvpartition'` | 刪除所有舊分割程式，改用 `createFolds` 及 `foldID` |
| `Too many output arguments` | 確認最新版 `loadDataset` 有第三個輸出 `filenames`；用 `which loadDataset -all` 檢查重名 |
| `Not enough input arguments` | Function 不可無參數直接 Run；從 Script 或 Command Window 傳入參數 |
| `找不到 PNG 圖片` | 檢查 MATLAB Current Folder、資料夾路徑與檔名 |
| `每個人物群組應該有兩張圖片` | 檢查人物編號、缺圖、重複檔案及老師的命名規則 |
| `Overlapping groups` 非 0 | 停止實驗並修正資料分割 |
| Out of memory | 確認 X 為 single、PCA 分塊計算、未建立完整 d × d Scatter Matrix；清理大型暫存矩陣 |
| PCA 實際維度少於 k | 檢查有效秩，使用各折共同允許的維度 |
| 找不到 `pca_cv_data.mat` | 先執行 `prepareCV` 並確認 results 目錄 |
| 缺少 `imresize`、`mat2gray` 等函式 | 確認 Image Processing Toolbox；本筆記僅移除 Statistics Toolbox 的 PCA/CV 依賴，不代表所有程式完全不需工具箱 |

## 14. 組員 A 進度 Checklist

- [ ] 建立 `train_labels.csv`，男女各 100 張
- [ ] 確認 X、Y、filenames 的形狀與對應正確
- [ ] 完成原始影像還原及三張平均影像
- [ ] 完成 `createFolds`，五折分割無人物群組重疊
- [ ] 儲存並交付 `cv_folds.mat` / `cv_folds.csv`
- [ ] 通過 `testPCA` 小矩陣測試
- [ ] 通過 `testOneFold` 單折測試
- [ ] 完成初次三個候選 PCA 維度的五折資料
- [ ] 完成正式多維度五折資料及輸出檢查
- [ ] 交付 `pca_cv_data.mat` 給 B、C
- [ ] 完成 PCA 累積解釋變異量分析
- [ ] 確認 B、C 已選定最終參數
- [ ] 建立 `test_labels.csv`
- [ ] 完成 `prepareFinal` 及 `checkFinalOutput`
- [ ] 交付最終特徵、PCA 模型及 Demo 所需程式
- [ ] 整理記憶體、時間、維度與 PCA 原理，完成報告

## 15. 來源與限制

- 《PR_2026_專題說明文件_v1.pdf》：第 1–4 頁（四種分類方法、資料量、實驗要求），第 8–10 頁（向量化、平均影像、五折、Scatter Matrix、Eigenvectors、維度上限與 PCA 維度實驗）。
- 原始練習 `test0.txt`：影像讀取、resize、normalization、vectorization；後續修正了矩陣方向與平均向量計算。
- 本對話中的最新版 `makeLabelFile.m`、`loadDataset.m`、`createFolds.m`、`checkFolds.m`、`fitPCA.m`、`transformPCA.m`、`prepareCV.m`、`prepareFinal.m`。
- 本次新增的測試 Script 與繪圖 Script 是建議的驗證工具，並非老師指定檔名。沒有使用實際 300 張影像或在使用者的 MATLAB 環境執行，所有列出的輸出均為預期值或小矩陣理論結果，不是已取得的實驗成績。人物群組假設、測試集命名、有效 PCA 秩及時間需以實際資料確認。
