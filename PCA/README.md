# PCA使用說明
## 確保資料夾內有
'pca.m', 'makeLabelFile.m', 'loadDataset.m', 'createFolds.m', 'fitPCA.m', 'transformPCA.m', 'cropFace.m', 以及 train ( ps.去ecourse2下載 )

## 直接執行pca.m
以下預期輸出結果:

       filename       label
    ______________    _____

    "man_10_1.png"      0  
    "man_10_2.png"      0  
    "man_11_1.png"      0  
    "man_11_2.png"      0  
    "man_12_1.png"      0  
    "man_12_2.png"      0  
    "man_13_1.png"      0  
    "man_13_2.png"      0  

    {'filename'}    {'label'}

圖片總數：200

男性數量：100

女性數量：100

Label 建立完成！


===== Stage 1: Dataset preparation =====

CSV file path:

C:\Users\lab401b\Desktop\GenderRecognition\PCA\train_labels.csv

CSV variable names:

    {'filename'}    {'label'}

       filename       label
    ______________    _____

    "man_10_1.png"      0  
    "man_10_2.png"      0  
    "man_11_1.png"      0  
    "man_11_2.png"      0  
    "man_12_1.png"      0  
    "man_12_2.png"      0  
    "man_13_1.png"      0  
    "man_13_2.png"      0  

1/200: man_10_1.png - Face cropped

...

199/200: woman_9_1.png - Face cropped

200/200: woman_9_2.png - Face cropped

All images processed successfully!

Image loading time: 14.8002 seconds

X: 200 x 409600, Y: 200 x 1

Male: 100, Female: 100

  Name             Size                    Bytes  Class     Attributes

  X              200x409600            327680000  single              
  Y              200x1                      1600  double              
  filenames      200x1                     14112  string              

Dataset check passed!

Mean image check passed, error = 2.68e-07

===== Stage 2: Group-based 5-fold CV =====

Fold 1: Training 160, Validation 40, Overlapping groups: 0

Fold 2: Training 160, Validation 40, Overlapping groups: 0

Fold 3: Training 160, Validation 40, Overlapping groups: 0

Fold 4: Training 160, Validation 40, Overlapping groups: 0

Fold 5: Training 160, Validation 40, Overlapping groups: 0

All folds passed!

Cross Validation folds saved!

===== Stage 4: PCA cross-validation =====

===== Processing Fold 1 =====

Training size: 160 x 20

Validation size: 40 x 20

PCA Training Time: 0.5534 seconds

Training Projection Time: 0.2396 seconds

Validation Projection Time: 0.0854 seconds

===== Processing Fold 2 =====

Training size: 160 x 20

Validation size: 40 x 20

PCA Training Time: 0.5227 seconds

Training Projection Time: 0.2373 seconds

Validation Projection Time: 0.0855 seconds

===== Processing Fold 3 =====

Training size: 160 x 20

Validation size: 40 x 20

PCA Training Time: 0.5351 seconds

Training Projection Time: 0.2432 seconds

Validation Projection Time: 0.0876 seconds

===== Processing Fold 4 =====

Training size: 160 x 20

Validation size: 40 x 20

PCA Training Time: 0.5536 seconds

Training Projection Time: 0.2440 seconds

Validation Projection Time: 0.0917 seconds

===== Processing Fold 5 =====

Training size: 160 x 20

Validation size: 40 x 20

PCA Training Time: 0.5467 seconds

Training Projection Time: 0.2464 seconds

Validation Projection Time: 0.0937 seconds

Available PCA dimensions:

     5    10    20

All CV output checks passed!

===== All requested stages completed =====


Results: C:\Users\lab401b\Desktop\GenderRecognition\PCA\results
