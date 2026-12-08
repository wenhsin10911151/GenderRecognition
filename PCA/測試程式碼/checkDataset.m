clear;
clc;
close all;

%[X, Y] = loadDataset('train', 'train_labels.csv');
[X, Y, filenames] = loadDataset('train', 'train_labels.csv');

% 查看矩陣大小
size(X)
size(Y)

% 查看男女數量
sum(Y == 0)
sum(Y == 1)

% 確認資料集符合老師規定
assert(size(X, 1) == 200);
assert(sum(Y == 0) == 100);
assert(sum(Y == 1) == 100);

% 查看記憶體使用量
whos X Y

img = reshape(X(1, :), [640, 640, 3]);

figure;
imshow(img);
title('Reconstructed Image');

% 建立五折交叉驗證
[foldID, groupID] = createFolds(filenames, Y);

for fold = 1:5

    % 取得訓練集與驗證集索引
    trainIdx = (foldID ~= fold);
    valIdx = (foldID == fold);

    fprintf('\nFold %d\n', fold);

    fprintf('Training: %d\n', sum(trainIdx));
    fprintf('Validation: %d\n', sum(valIdx));

    % 檢查是否有重複的人物群組
    trainGroups = unique(groupID(trainIdx));
    valGroups = unique(groupID(valIdx));

    overlap = intersect(trainGroups, valGroups);

    fprintf('Overlapping groups: %d\n', numel(overlap));

    assert(sum(trainIdx) == 160);
    assert(sum(valIdx) == 40);
    assert(isempty(overlap));

end

%取得當前 Fold 的訓練資料及驗證資料
X_train = X(trainIdx, :);
Y_train = Y(trainIdx);

X_val = X(valIdx, :);
Y_val = Y(valIdx);

% 訓練 PCA
[coeff, mu, explained] = fitPCA(X_train, 20);
%輸出	預期大小（有效維度足夠時）	意義
%coeff	1,228,800 × 20	         PCA 投影矩陣
%mu	    1 × 1,228,800	        訓練資料平均向量
%explained	20 × 1	          每個主成分保留的變異量百分比

% 訓練資料降維
Z_train = transformPCA(X_train, coeff, mu);

% 驗證資料降維
Z_val = transformPCA(X_val, coeff, mu);

size(Z_train)
size(Z_val)
