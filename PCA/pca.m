function pca(kList)
% pca.m  組員 A：第一、第二、第四階段，只讀取一次原始影像。
% pca.m                    初步測試 [5 10 20]
% pca.m([5 10 20 30 50 80 100 150])   正式實驗
% 依賴：makeLabelFile.m, loadDataset.m, createFolds.m,
%       fitPCA.m, transformPCA.m（沿用最新版介面）。
% 其他檢查與繪圖 Script 保留供獨立測試，pca.m 不再呼叫它們。

    if nargin == 0
        kList = [5, 10, 20];
    end
    validateattributes(kList, {'numeric'}, ...
        {'vector','nonempty','real','finite','integer','positive','<=',159});
    kList = unique(double(kList(:).'), 'sorted');
    kMax = max(kList);

    root = fileparts(mfilename('fullpath'));
    oldFolder = pwd;
    restoreFolder = onCleanup(@() cd(oldFolder)); 
    cd(root);
    required = {'makeLabelFile.m', 'loadDataset.m', 'createFolds.m', ...
        'fitPCA.m', 'transformPCA.m', 'cropFace.m'};
    for i = 1:numel(required)
        assert(isfile(required{i}), 'Missing file: %s', required{i});
    end
    assert(isfolder('train'), 'Missing train folder');
    if ~isfolder('results'), mkdir('results'); end
    clc;

    %% Stage 1: 建立標籤、載入一次、檢查、平均影像
    runLabelScript();  % 只列舉檔名並建立 CSV，不讀取像素
    fprintf('\n===== Stage 1: Dataset preparation =====\n');
    t = tic;
    [X, Y, filenames] = loadDataset('train', 'train_labels.csv');
    fprintf('Image loading time: %.4f seconds\n', toc(t));
    Y = Y(:);
    filenames = string(filenames(:));
    checkDatasetInMemory(X, Y, filenames);
    showMeanImagesInMemory(X, Y);

    %% Stage 2: 建立一次共用五折，後續直接使用
    fprintf('\n===== Stage 2: Group-based 5-fold CV =====\n');
    [foldID, groupID] = createFolds(filenames, Y);
    checkFoldsInMemory(foldID, groupID, Y);
    save('results/cv_folds.mat', 'foldID', 'groupID', 'filenames', 'Y');
    T = table(filenames, Y, groupID, foldID);
    writetable(T, 'results/cv_folds.csv');
    disp('Cross Validation folds saved!');

    %% Stage 4: 正式 PCA（每折只使用該折訓練資料 fit）
    fprintf('\n===== Stage 4: PCA cross-validation =====\n');
    for fold = 1:5
        fprintf('\n===== Processing Fold %d =====\n', fold);
        trainIdx = (foldID ~= fold);
        valIdx = (foldID == fold);

        X_train = X(trainIdx, :);  % RAM 內選取資料，不重新讀圖
        t = tic;
        [coeff, mu, explained] = fitPCA(X_train, kMax);
        pcaTrainTime = toc(t);

        t = tic;
        Z_train = transformPCA(X_train, coeff, mu);
        trainProjectionTime = toc(t);
        clear X_train  % 先釋放大型訓練矩陣，再建立驗證矩陣

        X_val = X(valIdx, :);
        t = tic;
        Z_val = transformPCA(X_val, coeff, mu);
        valProjectionTime = toc(t);
        clear X_val coeff mu

        folds(fold).Z_train = Z_train; %#ok<AGROW>
        folds(fold).Y_train = Y(trainIdx);
        folds(fold).Z_val = Z_val;
        folds(fold).Y_val = Y(valIdx);
        folds(fold).trainIdx = find(trainIdx);
        folds(fold).valIdx = find(valIdx);
        folds(fold).explained = explained;
        folds(fold).pcaTrainTime = pcaTrainTime;
        folds(fold).trainProjectionTime = trainProjectionTime;
        folds(fold).valProjectionTime = valProjectionTime;

        fprintf('Training size: %d x %d\n', size(Z_train,1), size(Z_train,2));
        fprintf('Validation size: %d x %d\n', size(Z_val,1), size(Z_val,2));
        fprintf('PCA Training Time: %.4f seconds\n', pcaTrainTime);
        fprintf('Training Projection Time: %.4f seconds\n', trainProjectionTime);
        fprintf('Validation Projection Time: %.4f seconds\n', valProjectionTime);
    end
    clear X  % 已不再需要原始影像

    maxCommonK = min(arrayfun(@(f) size(f.Z_train,2), folds));
    kList = kList(kList <= maxCommonK);
    assert(~isempty(kList), 'No common valid PCA dimension');
    checkCVInMemory(folds, kList, foldID, groupID, Y);
    save('results/pca_cv_data.mat', 'folds', 'kList', 'filenames', ...
        'foldID', 'groupID');

    % 重新載入小型輸出檔驗證存檔，不會讀取原始影像
    D = load('results/pca_cv_data.mat');
    S = load('results/cv_folds.mat');
    assert(isequal(D.filenames, S.filenames));
    assert(isequal(D.foldID, S.foldID));
    assert(isequal(D.groupID, S.groupID));
    assert(isequal(D.kList, kList) && isequal(D.folds, folds));
    assert(isequal(S.Y, Y));
    plotVarianceInMemory(folds);

    disp('Available PCA dimensions:'); disp(kList);
    disp('All CV output checks passed!');
    fprintf('\n===== All requested stages completed =====\n');
    fprintf('Results: %s\n', fullfile(root, 'results'));
end

function runLabelScript()
% 隔離舊 Script 的 clear / clc，避免影響 pca.m 的工作區。
    run('makeLabelFile.m');
end

function checkDatasetInMemory(X, Y, filenames)
    assert(isequal(size(X), [200, 409600]));
    assert(isequal(size(Y), [200, 1]));
    assert(isequal(size(filenames), [200, 1]));
    assert(isa(X, 'single'), 'Expected single image matrix');
    assert(numel(unique(filenames)) == 200);
    assert(nnz(Y == 0) == 100 && nnz(Y == 1) == 100);
    assert(all(startsWith(filenames(Y == 0), 'man_')));
    assert(all(startsWith(filenames(Y == 1), 'woman_')));
    for first = 1:8192:size(X,2)
        cols = first:min(first+8191, size(X,2));
        B = X(:,cols);
        assert(all(isfinite(B(:))));
        assert(min(B(:)) >= 0 && max(B(:)) <= 1);
    end
    fprintf('X: %d x %d, Y: %d x %d\n', ...
        size(X,1), size(X,2), size(Y,1), size(Y,2));
    fprintf('Male: %d, Female: %d\n', nnz(Y==0), nnz(Y==1));
    whos X Y filenames
    figure('Name','Dataset check','NumberTitle','off');
    imshow(reshape(X(1,:), [640 640]));
    title(char(filenames(1)), 'Interpreter','none');
    disp('Dataset check passed!');
end

function showMeanImagesInMemory(X, Y)
% 分塊計算平均，避免建立整個男女影像子矩陣。
    d = size(X,2);
    men = zeros(1,d,'single');
    women = zeros(1,d,'single');
    total = zeros(1,d,'single');
    for first = 1:8192:d
        cols = first:min(first+8191,d);
        B = X(:,cols);
        men(cols) = mean(B(Y==0,:),1);
        women(cols) = mean(B(Y==1,:),1);
        total(cols) = mean(B,1);
    end
    err = max(abs(double(total) - (double(men)+double(women))/2));
    assert(err < 1e-5);
    fprintf('Mean image check passed, error = %.3g\n', err);
    fig = figure('Name','Mean images','NumberTitle','off');
    subplot(1,3,1); imshow(reshape(men,[640 640])); title('Male Mean Image');
    subplot(1,3,2); imshow(reshape(women,[640 640])); title('Female Mean Image');
    subplot(1,3,3); imshow(reshape(total,[640 640])); title('Total Mean Image');
    saveas(fig, 'results/mean_images.png');
    % 此處平均影像只供探索性分析，不傳給 fitPCA。
end

function checkFoldsInMemory(foldID, groupID, Y)
    assert(isequal(size(foldID),[200 1]));
    assert(isequal(size(groupID),[200 1]));
    assert(all(ismember(foldID,1:5)));
    G = unique(groupID);
    assert(numel(G)==100);
    for i = 1:numel(G)
        idx = groupID == G(i);
        assert(nnz(idx)==2 && numel(unique(foldID(idx)))==1);
        assert(numel(unique(Y(idx)))==1);
    end
    coverage = zeros(numel(Y),1);
    for f = 1:5
        tr = foldID ~= f; va = foldID == f;
        overlap = intersect(groupID(tr),groupID(va));
        assert(nnz(tr)==160 && nnz(va)==40);
        assert(nnz(Y(tr)==0)==80 && nnz(Y(tr)==1)==80);
        assert(nnz(Y(va)==0)==20 && nnz(Y(va)==1)==20);
        assert(isempty(overlap));
        coverage = coverage + double(va);
        fprintf('Fold %d: Training %d, Validation %d, Overlapping groups: %d\n', ...
            f, nnz(tr), nnz(va), numel(overlap));
    end
    assert(all(coverage==1));
    disp('All folds passed!');
end

function checkCVInMemory(folds, kList, foldID, groupID, Y)
    assert(numel(folds)==5);
    coverage = zeros(numel(Y),1);
    for f = 1:5
        F = folds(f);
        tr = F.trainIdx(:); va = F.valIdx(:);
        assert(isequal(tr,find(foldID~=f)) && isequal(va,find(foldID==f)));
        assert(isempty(intersect(groupID(tr),groupID(va))));
        assert(isequal(F.Y_train,Y(tr)) && isequal(F.Y_val,Y(va)));
        assert(size(F.Z_train,1)==160 && size(F.Z_val,1)==40);
        k = size(F.Z_train,2);
        assert(k==size(F.Z_val,2) && k>=max(kList) && k<=159);
        assert(all(isfinite(F.Z_train(:))) && all(isfinite(F.Z_val(:))));
        assert(numel(F.explained)==k);
        assert(all(isfinite(F.explained(:))) && all(F.explained(:)>=0));
        assert(sum(F.explained)<=100+1e-6);
        times = [F.pcaTrainTime,F.trainProjectionTime,F.valProjectionTime];
        assert(all(isfinite(times)) && all(times>=0));
        coverage(va) = coverage(va)+1;
    end
    assert(all(coverage==1));
end

function plotVarianceInMemory(folds)
    fig = figure('Name','PCA explained variance','NumberTitle','off');
    hold on;
    for f = 1:5
        cumulative = cumsum(folds(f).explained);
        assert(all(diff(cumulative)>=-1e-8) && cumulative(end)<=100+1e-6);
        plot(1:numel(cumulative), cumulative, 'LineWidth',1.5);
    end
    xlabel('Number of PCA Components');
    ylabel('Cumulative Explained Variance (%)');
    title('PCA Explained Variance');
    legend('Fold 1','Fold 2','Fold 3','Fold 4','Fold 5','Location','best');
    grid on; ylim([0 100]);
    saveas(fig,'results/pca_explained_variance.png');
end
