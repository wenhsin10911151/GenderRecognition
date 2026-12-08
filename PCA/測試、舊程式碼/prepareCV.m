clear;
clc;

%% 1. 讀取訓練資料

[X, Y, filenames] = loadDataset( ...
    'train', 'train_labels.csv');

% 確認資料集數量
assert(size(X, 1) == 200);
assert(sum(Y == 0) == 100);
assert(sum(Y == 1) == 100);

%% 2. 設定 PCA 維度

%kList = [5, 10, 20];

% 確認程式正常後，可以改成：
kList = [5, 10, 20, 30, 50, 80, 100, 150];

kMax = max(kList);

%% 3. 建立五折交叉驗證

% 使用自行撰寫的 createFolds
[foldID, groupID] = createFolds(filenames, Y);

%% 4. 執行五折 PCA

for fold = 1:5

    fprintf('\n===== Processing Fold %d =====\n', fold);

    % 取得訓練集與驗證集索引
    trainIdx = (foldID ~= fold);
    valIdx = (foldID == fold);

    % 確認資料數量
    assert(sum(trainIdx) == 160);
    assert(sum(valIdx) == 40);

    % 確認男女數量均衡
    assert(sum(Y(trainIdx) == 0) == 80);
    assert(sum(Y(trainIdx) == 1) == 80);

    assert(sum(Y(valIdx) == 0) == 20);
    assert(sum(Y(valIdx) == 1) == 20);

    % 確認沒有重複的人物群組
    trainGroups = unique(groupID(trainIdx));
    valGroups = unique(groupID(valIdx));

    overlap = intersect(trainGroups, valGroups);

    assert(isempty(overlap), ...
        '訓練集與驗證集有重複人物群組');

    %% 5. 取得當前 Fold 的資料

    X_train = X(trainIdx, :);
    Y_train = Y(trainIdx);

    X_val = X(valIdx, :);
    Y_val = Y(valIdx);

    %% 6. 訓練 PCA 並計時

    tic;

    [coeff, mu, explained] = fitPCA(X_train, kMax);

    pcaTrainTime = toc;

    %% 7. 訓練資料投影

    tic;

    Z_train = transformPCA(X_train, coeff, mu);

    trainProjectionTime = toc;

    %% 8. 驗證資料投影

    tic;

    Z_val = transformPCA(X_val, coeff, mu);

    valProjectionTime = toc;

    %% 9. 儲存該 Fold 的結果

    folds(fold).Z_train = Z_train;
    folds(fold).Y_train = Y_train;

    folds(fold).Z_val = Z_val;
    folds(fold).Y_val = Y_val;

    folds(fold).trainIdx = find(trainIdx);
    folds(fold).valIdx = find(valIdx);

    folds(fold).explained = explained;

    folds(fold).pcaTrainTime = pcaTrainTime;

    folds(fold).trainProjectionTime = ...
        trainProjectionTime;

    folds(fold).valProjectionTime = ...
        valProjectionTime;

    %% 10. 顯示執行結果

    fprintf('Training images: %d\n', sum(trainIdx));

    fprintf('Validation images: %d\n', sum(valIdx));

    fprintf('Overlapping groups: %d\n', numel(overlap));

    fprintf('Training size: %d x %d\n', ...
        size(Z_train, 1), size(Z_train, 2));

    fprintf('Validation size: %d x %d\n', ...
        size(Z_val, 1), size(Z_val, 2));

    fprintf('PCA Training Time: %.4f seconds\n', ...
        pcaTrainTime);

    fprintf('Training Projection Time: %.4f seconds\n', ...
        trainProjectionTime);

    fprintf('Validation Projection Time: %.4f seconds\n', ...
        valProjectionTime);

    %% 11. 釋放大型矩陣

    clear X_train X_val coeff mu

end

%% 12. 確保 PCA 維度在每個 Fold 都有效

maxCommonK = min(arrayfun( ...
    @(f) size(f.Z_train, 2), folds));

kList = kList(kList <= maxCommonK);

assert(~isempty(kList), ...
    '沒有共同有效的 PCA 維度');

%% 13. 建立 results 資料夾

if ~exist('results', 'dir')
    mkdir('results');
end

%% 14. 儲存 PCA Cross Validation 結果

save('results/pca_cv_data.mat', ...
    'folds', 'kList', 'filenames', ...
    'foldID', 'groupID');

%% 15. 儲存共用的五折分割結果

save('results/cv_folds.mat', ...
    'foldID', 'groupID', 'filenames', 'Y');

T = table(filenames, Y, groupID, foldID);

writetable(T, 'results/cv_folds.csv');

disp(' ');
disp('PCA Cross Validation 資料準備完成！');
