PCA程式執行順序總表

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
