%% 1. 設定及讀取照片（單檔：Kmax sweep + PCA / LDA + Bayes / MLP 三種 Loss）
clear;
clc;
close all;
root = fileparts(mfilename('fullpath')); % 程式所在資料夾
trainFolder = fullfile(root,'train');    % 訓練資料夾
testFolder = fullfile(root,'test');     % 獨立測試圖片資料夾
imageSize = [128 128];                   % 對齊後的人臉影像尺寸
KmaxList = [20 40 60 80 100 120 140 Inf]; % 每組 PCA 上限（仍受 Noriginal-C 與有效 rank 限制）
H = 8;                                  % 隱藏神經元數量
epochs = 100;                         % MLP 訓練輪數
eta = 0.05;                              % 學習率
seed = 42;                              % 固定亂數種子
runTest = true;                         % 預設執行五折後，再用全部 train 預測 test
printEvery = 1;                         % 每幾輪印出一次，CSV 保存全部輪數
sweepRoot = fullfile(root,'results_kmax_comparison'); % 新資料夾，不覆蓋舊實驗
out = sweepRoot; % 共用前處理結果置於根目錄
% 保留原六個版本的順序與欄位；新增 LDA-BCE、PCA-BCE 於第 7、8 欄。
% Method 仍沿用老師的四種方法，以 LossFunction / Classifier 區分 MLP。
methodIds = [2;4;4;1;3;3;4;3];
lossNames = ["N/A";"Squared Error";"Categorical Cross-Entropy";"N/A";"Squared Error";"Categorical Cross-Entropy";"Binary Cross-Entropy";"Binary Cross-Entropy"];
variantNames = ["LDA+Bayes";"LDA+MLP (SE)";"LDA+MLP (CE)";"PCA+Bayes";"PCA+MLP (SE)";"PCA+MLP (CE)";"LDA+MLP (BCE)";"PCA+MLP (BCE)"];
featureNames = ["LDA";"LDA";"LDA";"PCA";"PCA";"PCA";"LDA";"PCA"];
outputActivations = ["N/A";"Scaled Tanh";"Softmax";"N/A";"Scaled Tanh";"Softmax";"Sigmoid";"Sigmoid"];
shortNames = {'LDA-B','LDA-SE','LDA-CCE','PCA-B','PCA-SE','PCA-CCE','LDA-BCE','PCA-BCE'};
rocStyles = {'b-','r-','m-','b--','r--','m--','g-','g--'};
rocFiles = {'test_roc_bayes.csv','test_roc_mlp.csv','test_roc_mlp_ce.csv', ...
    'test_roc_pca_bayes.csv','test_roc_pca_mlp.csv','test_roc_pca_mlp_ce.csv', ...
    'test_roc_mlp_bce.csv','test_roc_pca_mlp_bce.csv'};
filePrefixes = {'bayes','mlp','mlp_ce','pca_bayes','pca_mlp','pca_mlp_ce','mlp_bce','pca_mlp_bce'};
columnPrefixes = {'Bayes','MLP','MLPCE','PCABayes','PCAMLP','PCAMLPCE','MLPBCE','PCAMLPBCE'};
Mcount = numel(methodIds);
mlpIdx = [2 3 7 5 6 8]; % 圖表依 LDA / PCA，各自排列 SE、CCE、BCE
mlpCount = numel(mlpIdx);
pcaRidgeRelative = 1e-6; % PCA 多變量 Gaussian covariance 對角正則化（固定、不用驗證資料）
assert(isfinite(pcaRidgeRelative) && pcaRidgeRelative>0,'PCA covariance ridge 必須為正');
% [新增] 每張原圖額外產生 2 張；設為 0 可停用增強。
aug.perImage = 2;
aug.flipProbability = 0.5;
aug.rotationDegrees = 5;
aug.translationPixels = 3;
aug.brightnessDelta = 0.05;       % [0,1] 灰階的加減量
aug.blurProbability = 0.5;
aug.blurSigmaRange = [0.4 0.8];
aug.noiseProbability = 0.5;
aug.noiseStd = 0.01;
aug.seed = seed+10000;            % 獨立亂數流，不改變分折或 MLP 初始化
assert(isscalar(aug.perImage) && isfinite(aug.perImage) && ...
    aug.perImage>=0 && aug.perImage==floor(aug.perImage),'aug.perImage 必須為非負整數');
assert(exist('vision.CascadeObjectDetector','class')==8,'需要 Computer Vision Toolbox');
if ~isfolder(out)
    mkdir(out);                         % 建立輸出資料夾
end
if ~isfolder(trainFolder) && isfile(fullfile(root,'train.zip'))
    unzip(fullfile(root,'train.zip'),root); % 若只有 ZIP，先解壓縮
end
assert(isfolder(trainFolder),'找不到 train 資料夾');
if runTest
    assert(isfolder(testFolder),'找不到 test 資料夾，請建立後放入測試圖片');
    testFiles = dir(testFolder);         % 先確認測試資料夾有圖片，不讀取內容或答案
    testFiles = testFiles(~[testFiles.isdir]);
    testFileNames = string({testFiles.name})';
    assert(any(endsWith(lower(testFileNames),[".png" ".jpg" ".jpeg" ".bmp" ".tif" ".tiff"])),'test 資料夾沒有支援的圖片');
end
assert(isnumeric(KmaxList) && isreal(KmaxList) && isvector(KmaxList) && ~isempty(KmaxList) && ...
    all(KmaxList(:)>=1 & (isinf(KmaxList(:)) | KmaxList(:)==floor(KmaxList(:)))), ...
    'KmaxList 必須包含正整數或 Inf');
assert(numel(unique(KmaxList))==numel(KmaxList),'KmaxList 不可重複');
KmaxList = KmaxList(:)';
assert(H>=1 && H==floor(H) && epochs>=1 && epochs==floor(epochs) && eta>0,'MLP 設定錯誤');
assert(printEvery>=1 && printEvery==floor(printEvery),'printEvery 必須是正整數');

% 找出所有支援的圖片，依檔名排序
files = dir(trainFolder);
files = files(~[files.isdir]);
names = string({files.name})';
valid = endsWith(lower(names),[".png" ".jpg" ".jpeg" ".bmp" ".tif" ".tiff"]);
names = sort(names(valid));
n = numel(names);                       % 自動取得圖片數量
assert(n>0,'沒有訓練圖片');
D = prod(imageSize);                    % 每張圖片的特徵數
X = zeros(n,D);                         % 每張照片一列
Xaligned = zeros(n,D);                  % [新增] 遮罩前對齊圖，只供訓練增強
id = (1:n)';                            % 每張照片自己的獨立 ID
% 逐張保存處理後的臉部圖，以及偵測/對齊狀態（不讀標籤）。
trainPreview = fullfile(out,'faces_train');
if ~isfolder(trainPreview), mkdir(trainPreview); end
trainStatus = strings(n,1);
trainFaceCount = zeros(n,1);
for i = 1:n
    [im,map] = imread(fullfile(trainFolder,char(names(i))));
    if ~isempty(map), im = ind2rgb(im,map); end
    [X(i,:),face,trainStatus(i),trainFaceCount(i),aligned] = preprocessFace(im,imageSize);
    Xaligned(i,:) = aligned(:)';
    imwrite(face,fullfile(trainPreview,char(names(i)+".png")));
    fprintf('Train %d/%d: %s | %s\n',i,n,names(i),trainStatus(i));
end
TfaceTrain = table(names,trainStatus,trainFaceCount,'VariableNames',{'Filename','FaceStatus','FaceCount'});
writetable(TfaceTrain,fullfile(out,'train_face_status.csv'));
fprintf('Train aligned: %d/%d; fallback: %d\n',sum(trainStatus=="Aligned"),n,sum(trainStatus~="Aligned"));
if any(trainStatus~="Aligned" | trainFaceCount>1)
    warning('部分 train 圖片未成功對齊或有多張臉，請檢查 faces_train 與 train_face_status.csv');
end

% 正確答案與圖片資料分開；CSV 優先，否則用檔名前綴
y = nan(n,1);
labelPath = fullfile(trainFolder,'labels.csv');
if isfile(labelPath)
    L = readtable(labelPath,'TextType','string');
    assert(all(ismember({'Filename','Label'},L.Properties.VariableNames)),'CSV 欄位須為 Filename,Label');
    keys = strtrim(string(L.Filename));
    assert(~any(ismissing(keys)) && numel(unique(keys))==numel(keys),'CSV 檔名不可遺漏或重複');
    [found,loc] = ismember(names,keys);
    labels = lower(strtrim(string(L.Label)));
    for i = find(found)'
        label = labels(loc(i));
        if ismissing(label)
            continue;
        end
        if any(label==["man" "male" "-1"])
            y(i) = -1;
        elseif any(label==["woman" "female" "1" "+1"])
            y(i) = 1;
        end
    end
else
    y(startsWith(lower(names),["man" "male"])) = -1;
    y(startsWith(lower(names),["woman" "female"])) = 1;
end
assert(all(ismember(y,[-1 1])),'訓練圖片缺少有效標籤');
assert(sum(y==-1)>=5 && sum(y==1)>=5,'五折驗證每類至少5張');

%% 2. 五折分層隨機分組（每張照片只驗證一次）
rng(seed,'twister');
fold = zeros(n,1);                      % 每張照片所屬的折數
male = find(y==-1);
female = find(y==1);
male = male(randperm(numel(male)));     % 男性照片隨機打亂
female = female(randperm(numel(female))); % 女性照片隨機打亂
fold(male) = mod(0:numel(male)-1,5)+1;
fold(female) = mod((0:numel(female)-1)+mod(numel(male),5),5)+1;
% 分組只做一次；每組 Kmax 使用相同 fold。
writetable(table(id,names,y,fold,'VariableNames',{'ID','Filename','Truth','Fold'}), ...
    fullfile(sweepRoot,'fold_assignment.csv'));
% Test 圖片只做一次前處理，標籤仍在每組模型預測後才讀取。
if runTest
    assert(isfolder(testFolder),'找不到 test 資料夾');
    files = dir(testFolder);
    files = files(~[files.isdir]);
    testNames = string({files.name})';
    valid = endsWith(lower(testNames),[".png" ".jpg" ".jpeg" ".bmp" ".tif" ".tiff"]);
    testNames = sort(testNames(valid));
   
    assert(~isempty(testNames),'沒有測試圖片');
    XtestCached = zeros(numel(testNames),D);
    testPreview = fullfile(out,'faces_test');
    if ~isfolder(testPreview), mkdir(testPreview); end
    testStatus = strings(numel(testNames),1);
    testFaceCount = zeros(numel(testNames),1);
    for i = 1:numel(testNames)
        [im,map] = imread(fullfile(testFolder,char(testNames(i))));
        if ~isempty(map), im = ind2rgb(im,map); end
        % Train 和 test 都使用同一個人臉前處理函式。
        [XtestCached(i,:),face,testStatus(i),testFaceCount(i)] = preprocessFace(im,imageSize);
        imwrite(face,fullfile(testPreview,char(testNames(i)+".png")));
        fprintf('Test %d/%d: %s | %s\n',i,numel(testNames),testNames(i),testStatus(i));
    end
    TfaceTest = table(testNames,testStatus,testFaceCount,'VariableNames',{'Filename','FaceStatus','FaceCount'});
    writetable(TfaceTest,fullfile(out,'test_face_status.csv'));
    fprintf('Test aligned: %d/%d; fallback: %d\n',sum(testStatus=="Aligned"),numel(testNames),sum(testStatus~="Aligned"));
    if any(testStatus~="Aligned" | testFaceCount>1)
        warning('部分 test 圖片未成功對齊或有多張臉，請檢查 faces_test 與 test_face_status.csv');
    end
end
save(fullfile(sweepRoot,'sweep_config.mat'),'KmaxList','aug','seed','imageSize', ...
    'H','epochs','eta','runTest','pcaRidgeRelative','fold');

%% Kmax sweep：每組獨立建模，保留相同的 seed+k 與資料增強種子
for sweepIdx = 1:numel(KmaxList)
    Kmax = KmaxList(sweepIdx);
    if isinf(Kmax)
        kmaxTag = 'Inf';
    else
        kmaxTag = sprintf('%d',Kmax);
    end
    out = fullfile(sweepRoot,['Kmax_' kmaxTag]);
    if ~isfolder(out), mkdir(out); end
    fprintf('\n========== Kmax %s (%d/%d) ==========\n',kmaxTag,sweepIdx,numel(KmaxList));
    rows = zeros(5*Mcount,15);             % 5折 x 8版本，含特徵/投影/標準化參數
    pred = nan(n,Mcount);                  % 八種模型的折外預測
    score = nan(n,Mcount);
    history = zeros(5*mlpCount*epochs,8); % 5折 x 6個 MLP x epochs；最後一欄為 VariantID
    rocFig = figure('Name',['5-fold ROC | Kmax=' kmaxTag]);
    % [新增] 每次訓練一列，第 6 列（若有）為完整 train 的最終模型。
    augmentationStats = zeros(5+double(runTest),8+Mcount);
    save(fullfile(out,'augmentation_config.mat'),'aug','seed','Kmax','imageSize','pcaRidgeRelative');

    % 前5次為交叉驗證，第6次（選用）使用全部訓練資料建模
    for k = 1:(5+double(runTest))
        if k<=5
            tr = fold~=k;                  % 此折訓練索引
            va = fold==k;                  % 此折驗證索引
            Xtr = X(tr,:);                 % 訓練圖片
            ytr = y(tr);                   % 訓練答案
            Xva = X(va,:);                 % 驗證圖片，不取答案
        else
            fprintf('\n=== Independent test: train on all %d training images ===\n',n);
            Xtr = X;                       % 最終模型使用全部訓練圖片
            ytr = y;
            Xva = XtestCached;              % 所有 Kmax 共用同一份前處理 test 圖片
        end
        % [新增] 分折完成後才增強；驗證/test 影像完全不進入增強函式。
        Noriginal = size(Xtr,1);
        if k<=5
            alignedTrain = Xaligned(tr,:);
        else
            alignedTrain = Xaligned;
        end
        augTimer = tic;
        [Xtr,ytr] = augmentFaces(Xtr,ytr,alignedTrain,imageSize,aug,aug.seed+k);
        augmentationTime = toc(augTimer);
        clear alignedTrain
        N = size(Xtr,1);                    % 原圖 + 增強圖，供八個模型使用
        fprintf('Run %d augmentation: original %d + added %d = %d | %.3f sec\n', ...
            k,Noriginal,N-Noriginal,N,augmentationTime);
        Nv = size(Xva,1);                   % 本次預測樣本數
        C = numel(unique(ytr));             % 類別數

        %% 3. Dual PCA：只使用訓練圖片（計時不含影像前處理）
        tic;
        mu = mean(Xtr,1);                   % 共同平均臉
        A = Xtr-mu;                        % 全部訓練圖片減去平均臉
        G = A*A';                          % 小型 N x N Gram 矩陣
        G = (G+G')/2;                      % 消除浮點非對稱誤差
        [U,L] = eig(G);                    % 特徵向量及特徵值
        [lambda,idx] = sort(diag(L),'descend'); % 特徵值由大到小
        U = U(:,idx);                      % 特徵向量同步排序
        tol = N*eps(max(lambda));          % 排除數值上接近零的特徵值
        K = min([Noriginal-C,D,sum(lambda>tol),Kmax]); % Fisherfaces 中間維度上限
        initialK = K;
        pcaBaseTime = toc; % 共用 PCA：中心化、Gram、eig、排序
        tic;

        %% 4. Fisher LDA：若 Sw 不可穩定求解，自動降低 PCA 維度
        while K>=1
            Uk = U(:,1:K);                 % 選前 K 個特徵向量
            lk = lambda(1:K);              % 對應的前 K 個特徵值
            P = Uk.*sqrt(lk');             % 等價於 A*Wpca 的訓練 PCA 特徵
            PM = P(ytr==-1,:);              % 男性 PCA 特徵
            PF = P(ytr==1,:);               % 女性 PCA 特徵
            cM = mean(PM,1);               % 男性類別中心
            cF = mean(PF,1);               % 女性類別中心
            RM = PM-cM;                    % 男性偏差矩陣
            RF = PF-cF;                    % 女性偏差矩陣
            Sw = RM'*RM+RF'*RF;            % 類別內散布矩陣
            d = (cF-cM)';                  % 類別中心差（直向向量）
            Sb = d*d';                     % 類別間散布矩陣，供理解 Fisher 公式
            if rank(Sw)==K && rcond(Sw)>=1e-12 && norm(d)>0
                break;                     % 可穩定求解才停止
            end
            K = K-1;                       % 只依訓練資料降低維度，不看驗證成績
        end
        assert(K>=1,'無有效 LDA 方向；請檢查資料或改用正則化 LDA');
        if K<initialK
            fprintf('PCA dimension reduced: %d -> %d\n',initialK,K);
        end
        wLDA = Sw\d;                       % 解 Sw*w=d，等價於反矩陣乘法
        assert(all(isfinite(wLDA)) && norm(wLDA)>0,'LDA 方向無效');
        wLDA = wLDA/norm(wLDA);            % 投影向量單位化
        % Wpca=A'*Uk*diag(1./sqrt(lk))；先乘 wLDA 可省去大型 Wpca
        Wopt = A'*(Uk*(wLDA./sqrt(lk)));   % 合併 PCA 與 LDA 投影方向
        bias = -mu*Wopt;                   % 等價於減去訓練平均臉
        ztr = Xtr*Wopt+bias;               % 訓練資料降為 N x 1
        ldaExtraTime = toc;
        featureTime = pcaBaseTime+ldaExtraTime;

        % 直接使用 LDA 前相同的 K 個 PCA 主成分，不乘 wLDA。
        % PCA 路徑不使用 LDA 求解/合併投影的時間；K 若因 Sw 降低，兩路徑共用最終 K。
        tic;
        Wpca = A'*(Uk./sqrt(lk'));           % D x K 正交 PCA 投影矩陣
        biasPCA = -mu*Wpca;                 % 1 x K，合併中心化
        Ptr = Uk.*sqrt(lk');                % N x K，等價於 Xtr*Wpca+biasPCA
        pcaFeatureTime = pcaBaseTime+toc;
        clear A G U L Uk PM PF RM RF P Sw Sb

        %% 5. Gaussian Bayes 訓練：估計統計參數
        tic;
        zM = ztr(ytr==-1);                 % 男性一維訓練特徵
        zF = ztr(ytr==1);                  % 女性一維訓練特徵
        muM = mean(zM);                    % 男性平均值
        muF = mean(zF);                    % 女性平均值
        varM = max(var(zM,1),1e-12);       % 男性 MLE 變異數（防除零）
        varF = max(var(zF,1),1e-12);       % 女性 MLE 變異數（防除零）
        priorM = numel(zM)/N;              % 男性先驗機率
        priorF = numel(zF)/N;              % 女性先驗機率
        bayesTrainTime = toc;

        %% 6. MLP 訓練：三種 Loss 獨立訓練，共用同一折的 LDA 特徵
        % 同一 seed+k、相同 W1/W2 初始值、H、eta、epochs、訓練增強資料。
        % 每個模型獨立計時，包含標準化、初始化、訓練與權重快照。
        tic;
        [mlpSE,traceSE] = trainLossMLP(ztr,ytr,H,epochs,eta,seed+k,1);
        mlpTrainTime = toc;
        tic;
        [mlpCE,traceCE] = trainLossMLP(ztr,ytr,H,epochs,eta,seed+k,2);
        mlpCETrainTime = toc;
        % PCA 分支：多維 Gaussian Bayes（各類完整共變異數）及三種 MLP。
        tic;
        pcaBayes = trainPCABayes(Ptr,ytr,pcaRidgeRelative);
        pcaBayesTrainTime = toc;
        tic;
        [pcaMLPSE,pcaTraceSE] = trainLossMLP(Ptr,ytr,H,epochs,eta,seed+k,1);
        pcaSETrainTime = toc;
        tic;
        [pcaMLPCE,pcaTraceCE] = trainLossMLP(Ptr,ytr,H,epochs,eta,seed+k,2);
        pcaCETrainTime = toc;
        % 新增 BCE：與同一特徵路徑的 SE/CCE 共用初始權重、標準化與訓練資料。
        tic;
        [mlpBCE,traceBCE] = trainLossMLP(ztr,ytr,H,epochs,eta,seed+k,3);
        mlpBCETrainTime = toc;
        tic;
        [pcaMLPBCE,pcaTraceBCE] = trainLossMLP(Ptr,ytr,H,epochs,eta,seed+k,3);
        pcaBCETrainTime = toc;
        trainTimes = [featureTime+[bayesTrainTime;mlpTrainTime;mlpCETrainTime]; ...
            pcaFeatureTime+[pcaBayesTrainTime;pcaSETrainTime;pcaCETrainTime]; ...
            featureTime+mlpBCETrainTime; pcaFeatureTime+pcaBCETrainTime];
        augmentationStats(k,:) = [k Noriginal N-Noriginal N augmentationTime ...
            min([Noriginal-C,D,Kmax]) initialK K (augmentationTime+trainTimes)'];
        Taugmentation = array2table(augmentationStats(1:k,:),'VariableNames', ...
            {'Run','NtrainOriginal','NtrainAdded','NtrainTotal','Augmentation_sec', ...
            'PCA_cap','PCA_initial_dim','PCA_final_dim','BayesTrainWithAug_sec','MLPTrainWithAug_sec','MLPCETrainWithAug_sec', ...
            'PCABayesTrainWithAug_sec','PCAMLPTrainWithAug_sec','PCAMLPCETrainWithAug_sec', ...
            'MLPBCETrainWithAug_sec','PCAMLPBCETrainWithAug_sec'});
        Taugmentation.Kmax = repmat(Kmax,height(Taugmentation),1);
        writetable(Taugmentation,fullfile(out,'augmentation_stats.csv'));

        %% 7. 預測：只接收圖片，不使用驗證答案
        tic;
        zv = Xva*Wopt+bias;                % 使用訓練好的投影模型
        projectionTime = toc;
        tic;
        gM = -0.5*log(2*pi*varM)-(zv-muM).^2/(2*varM)+log(priorM); % 男性判別分數
        gF = -0.5*log(2*pi*varF)-(zv-muF).^2/(2*varF)+log(priorF); % 女性判別分數
        sb = gF-gM;                       % Bayes 連續分數：女性為正類
        pb = -ones(Nv,1);                 % 預設 Male，平手也判 Male
        pb(sb>0) = 1;                     % 女分數較大則預測 Female
        bayesInferTime = toc;
        tic;
        xv = (zv-mlpSE.zMean)/mlpSE.zStd;
        ov = lossMLPForward(xv,mlpSE.W1,mlpSE.b1,mlpSE.W2,mlpSE.b2,1);
        sm = ov(:,2)-ov(:,1);             % SE：女減男的 tanh 分數
        pm = 2*(sm>0)-1;
        mlpInferTime = toc;
        tic;
        xvCE = (zv-mlpCE.zMean)/mlpCE.zStd;
        ovCE = lossMLPForward(xvCE,mlpCE.W1,mlpCE.b1,mlpCE.W2,mlpCE.b2,2);
        sc = ovCE(:,2)-ovCE(:,1);          % CE：女減男的 softmax 機率
        pc = 2*(sc>0)-1;
        mlpCEInferTime = toc;
        tic;
        Pva = Xva*Wpca+biasPCA;             % Nv x K，使用同一組訓練 PCA 基底
        pcaProjectionTime = toc;
        tic;
        spb = predictPCABayes(Pva,pcaBayes);
        ppb = 2*(spb>0)-1;
        pcaBayesInferTime = toc;
        tic;
        opse = lossMLPForward((Pva-pcaMLPSE.zMean)./pcaMLPSE.zStd, ...
            pcaMLPSE.W1,pcaMLPSE.b1,pcaMLPSE.W2,pcaMLPSE.b2,1);
        sps = opse(:,2)-opse(:,1);
        pps = 2*(sps>0)-1;
        pcaSEInferTime = toc;
        tic;
        opce = lossMLPForward((Pva-pcaMLPCE.zMean)./pcaMLPCE.zStd, ...
            pcaMLPCE.W1,pcaMLPCE.b1,pcaMLPCE.W2,pcaMLPCE.b2,2);
        spc = opce(:,2)-opce(:,1);
        ppc = 2*(spc>0)-1;
        pcaCEInferTime = toc;
        % 兩個獨立 sigmoid 輸出：比較 Female 與 Male 分數，平手判 Male。
        tic;
        ovBCE = lossMLPForward((zv-mlpBCE.zMean)./mlpBCE.zStd, ...
            mlpBCE.W1,mlpBCE.b1,mlpBCE.W2,mlpBCE.b2,3);
        slbce = ovBCE(:,2)-ovBCE(:,1);
        plbce = 2*(slbce>0)-1;
        mlpBCEInferTime = toc;
        tic;
        opbce = lossMLPForward((Pva-pcaMLPBCE.zMean)./pcaMLPBCE.zStd, ...
            pcaMLPBCE.W1,pcaMLPBCE.b1,pcaMLPBCE.W2,pcaMLPBCE.b2,3);
        spbce = opbce(:,2)-opbce(:,1);
        ppbce = 2*(spbce>0)-1;
        pcaBCEInferTime = toc;
        allPred = [pb pm pc ppb pps ppc plbce ppbce];
        allScores = [sb sm sc spb sps spc slbce spbce];
        assert(all(isfinite(allScores(:))),'分類分數出現 NaN 或 Inf');
        inferTimes = [projectionTime+[bayesInferTime;mlpInferTime;mlpCEInferTime]; ...
            pcaProjectionTime+[pcaBayesInferTime;pcaSEInferTime;pcaCEInferTime]; ...
            projectionTime+mlpBCEInferTime; pcaProjectionTime+pcaBCEInferTime]/Nv;
        featureDims = [1;1;1;K;K;K;1;K];
        ldaDims = [1;1;1;0;0;0;1;0]; % 0 表示沒有使用 LDA
        % Bayes: 2*K 個均值 + 2 個對稱 covariance 的獨立元素 + 1 個獨立 prior。
        % MLP: K*H+H+2*H+2。PCA bias: K 個；標準化: 每維均值及 std。
        classifierParams = [5;4*H+2;4*H+2;2*K+K*(K+1)+1;K*H+3*H+2;K*H+3*H+2;4*H+2;K*H+3*H+2];
        projectionParams = (D+1)*featureDims;
        standardParams = [0;2;2;0;2*K;2*K;2;2*K];

        %% 8. 預測完成後才取得答案，計算 Accuracy
        if k<=5
            yv = y(va);                   % 取出驗證答案
            pred(va,:) = allPred;         % 保存每張圖片的折外預測
            score(va,:) = allScores;        % 保存每張圖片的折外分數
        else
            % 只有預測完成後才利用檔名取得真正答案（不參與學習）
            yv = nan(Nv,1);
            lowerNames = lower(testNames); % 不區分英文大小寫
            yv(startsWith(lowerNames,["man" "male"])) = -1;
            yv(startsWith(lowerNames,["woman" "female"])) = 1;
            % 選用 CSV：僅補充無法由檔名前綴判斷的圖片
            labelPath = fullfile(testFolder,'labels.csv');
            if any(isnan(yv)) && isfile(labelPath)
                L = readtable(labelPath,'Delimiter',',','ReadVariableNames',true,'TextType','string');
                assert(all(ismember({'Filename','Label'},L.Properties.VariableNames)),'CSV 欄位須為 Filename,Label');
                keys = strtrim(string(L.Filename));
                assert(~any(ismissing(keys)) && numel(unique(keys))==numel(keys),'CSV 檔名不可遺漏或重複');
                [found,loc] = ismember(testNames,keys);
                labels = lower(strtrim(string(L.Label)));
                for i = find(found & isnan(yv))'
                    label = labels(loc(i));
                    if ismissing(label)
                        continue;
                    end
                    if any(label==["man" "male" "-1"])
                        yv(i) = -1;
                    elseif any(label==["woman" "female" "1" "+1"])
                        yv(i) = 1;
                    end
                end
            end
        end
        known = isfinite(yv);
        acc = nan(1,Mcount); auc = nan(1,Mcount);
        if any(known)
            acc = 100*mean(allPred(known,:)==yv(known),1);
        end

        %% 9. ROC / AUC：女性為正類，改變分數門檻
        if any(yv==1) && any(yv==-1)
            if k<=5
                figure(rocFig);
                subplot(2,3,k);
            else
                testFig = figure('Name','Independent test ROC');
            end
            hold on;
            for j = 1:Mcount
                s = allScores(known,j);  % 本分類器的連續分數
                truth = yv(known);       % 正確答案
                thresholds = [Inf; unique(s,'sorted'); -Inf]; % 建立門檻候選
                thresholds = sort(thresholds,'descend');     % 由高至低
                TPR = zeros(numel(thresholds),1);
                FPR = zeros(numel(thresholds),1);
                for q = 1:numel(thresholds)
                    positive = s>=thresholds(q); % 分數達門檻就判正類
                    TP = sum(positive & truth==1); % 真女性且判女性
                    FP = sum(positive & truth==-1); % 真男性卻判女性
                    TPR(q) = TP/sum(truth==1); % 真正女性被找出的比例
                    FPR(q) = FP/sum(truth==-1); % 真正男性被誤判的比例
                end
                auc(j) = trapz(FPR,TPR);  % ROC 曲線下面積
                % 獨立測試的 ROC 原始座標，方便報告重畫
                if k>5
                    rocTable = table(thresholds,FPR,TPR,'VariableNames',{'Threshold','FPR','TPR'});
                    writetable(rocTable,fullfile(out,rocFiles{j}));
                end
                plot(FPR,TPR,rocStyles{j},'LineWidth',1.5);
            end
            plot([0 1],[0 1],'k--');
            axis([0 1 0 1]);
            axis square;
            grid on;
            xlabel('FPR');
            ylabel('TPR');
            if k<=5
                title(sprintf('Fold %d',k));
            else
                title(sprintf('Independent test ROC (n=%d labeled)',sum(known)));
            end
            legendText = arrayfun(@(j) sprintf('%s (%.4f)',shortNames{j},auc(j)),1:Mcount,'UniformOutput',false);
            legend([legendText {'Random'}],'Location','southeast','FontSize',7);
            hold off;
        end

        %% 10. 五折結果及獨立測試
        if k<=5
            featureTrain = {ztr,ztr,ztr,Ptr,Ptr,Ptr};
            featureVal = {zv,zv,zv,Pva,Pva,Pva};
            models = {mlpSE,mlpCE,mlpBCE,pcaMLPSE,pcaMLPCE,pcaMLPBCE};
            traces = {traceSE,traceCE,traceBCE,pcaTraceSE,pcaTraceCE,pcaTraceBCE};
            trainAcc = zeros(Mcount,1);
            gMt = -0.5*log(2*pi*varM)-(ztr-muM).^2/(2*varM)+log(priorM);
            gFt = -0.5*log(2*pi*varF)-(ztr-muF).^2/(2*varF)+log(priorF);
            trainAcc(1) = 100*mean((2*(gFt>gMt)-1)==ytr);
            trainAcc(4) = 100*mean((2*(predictPCABayes(Ptr,pcaBayes)>0)-1)==ytr);
            for m=1:mlpCount
                j = mlpIdx(m);
                [hh,trainAcc(j)] = replayLossMLP(featureTrain{m},ytr,featureVal{m},yv, ...
                    models{m},traces{m},k,epochs,printEvery,models{m}.lossID,char(featureNames(j)));
                hr = ((k-1)*mlpCount+m-1)*epochs+(1:epochs);
                history(hr,:) = [hh repmat(j,epochs,1)];
            end
            for j=1:Mcount
                rows((k-1)*Mcount+j,:) = [k methodIds(j) N Nv K ldaDims(j) acc(j) auc(j) ...
                    trainAcc(j) classifierParams(j) trainTimes(j) inferTimes(j) ...
                    featureDims(j) projectionParams(j) standardParams(j)];
                fprintf('Fold %d | %s | K=%d | Accuracy %.2f%% | AUC %.4f\n', ...
                    k,char(variantNames(j)),K,acc(j),auc(j));
            end
            clear featureTrain featureVal models traces
        else
            % 保留原有 LDA 預測欄位，PCA 欄位使用 PCA 前綴。
            truthLabel = repmat("Unknown",Nv,1);
            truthLabel(yv==-1) = "Male"; truthLabel(yv==1) = "Female";
            Ttest = table((1:Nv)',testNames,truthLabel,yv,'VariableNames',{'ID','Filename','TruthLabel','Truth'});
            correct = nan(Mcount,1); wrong = nan(Mcount,1);
            for j=1:Mcount
                prefix = columnPrefixes{j};
                lab = repmat("Male",Nv,1); lab(allPred(:,j)==1) = "Female";
                ok = known & allPred(:,j)==yv; bad = known & allPred(:,j)~=yv;
                res = repmat("Unknown",Nv,1); res(ok) = "Correct"; res(bad) = "Wrong";
                Ttest.([prefix 'Label']) = lab;
                Ttest.([prefix 'Result']) = res;
                Ttest.([prefix 'Prediction']) = allPred(:,j);
                Ttest.([prefix 'Score']) = allScores(:,j);
                if any(known), correct(j) = sum(ok); wrong(j) = sum(bad); end
            end
            Ttest.MLPCEProbMale = ovCE(:,1); Ttest.MLPCEProbFemale = ovCE(:,2);
            Ttest.PCAMLPCEProbMale = opce(:,1); Ttest.PCAMLPCEProbFemale = opce(:,2);
            % BCE 是兩個獨立 sigmoid 輸出，不強制兩者相加為 1。
            Ttest.MLPBCEProbMale = ovBCE(:,1); Ttest.MLPBCEProbFemale = ovBCE(:,2);
            Ttest.PCAMLPBCEProbMale = opbce(:,1); Ttest.PCAMLPBCEProbFemale = opbce(:,2);
            Ttest.FaceStatus = testStatus; Ttest.FaceCount = testFaceCount;
            Ttest.LDAFeature = zv;
            Ttest.Kmax = repmat(Kmax,Nv,1);
            writetable(Ttest,fullfile(out,'test_predictions.csv'));
            % PCA 特徵矩陣另存，避免逐張預測表過寬。
            TP = [table(testNames,'VariableNames',{'Filename'}) array2table(Pva,'VariableNames',cellstr(compose("PC%d",1:K)))];
            TP.Kmax = repmat(Kmax,height(TP),1);
            writetable(TP,fullfile(out,'test_pca_features.csv'));
            for j=1:Mcount
                ok = known & allPred(:,j)==yv; bad = known & allPred(:,j)~=yv;
                writetable(Ttest(ok,:),fullfile(out,['test_' filePrefixes{j} '_correct.csv']));
                writetable(Ttest(bad,:),fullfile(out,['test_' filePrefixes{j} '_wrong.csv']));
            end
            writetable(Ttest(known & any(allPred~=yv,2),:),fullfile(out,'test_any_wrong.csv'));
            writetable(Ttest(~known,:),fullfile(out,'test_unknown.csv'));
            rN = @(v) repmat(v,Mcount,1);
            testResult = table(methodIds,variantNames,rN(N),rN(Nv),rN(sum(known)),rN(sum(~known)), ...
                rN(sum(yv==-1)),rN(sum(yv==1)),rN(K),ldaDims,correct,wrong,acc',auc', ...
                classifierParams,standardParams,projectionParams,trainTimes,inferTimes, ...
                'VariableNames',{'Method','Classifier','Ntrain','Ntest','Nlabeled','Nunknown','Nmale','Nfemale','PCA_dim','LDA_dim','Correct','Wrong','Accuracy_pct','AUC','ClassifierParams','StandardizationParams','ProjectionParams','Train_sec','Infer_sec_per_image'});
            testResult.FeatureExtractor = featureNames; testResult.Feature_dim = featureDims;
            testResult.LossFunction = lossNames; testResult.OutputActivation = outputActivations;
            testResult.NAligned = rN(sum(testStatus=="Aligned"));
            testResult.NFaceFallback = rN(sum(testStatus=="NoFace_CenterFallback"));
            testResult.NEyeFallback = rN(sum(testStatus=="NoEyes_FaceCropFallback"));
            testResult.NtrainOriginal = rN(Noriginal); testResult.NtrainAdded = rN(N-Noriginal);
            testResult.Augmentation_sec = rN(augmentationTime);
            testResult.TrainWithAug_sec = trainTimes+augmentationTime;
            testResult.Kmax = repmat(Kmax,Mcount,1);
            writetable(testResult,fullfile(out,'test_summary.csv'));
            writetable(testResult(mlpIdx,:),fullfile(out,'test_mlp_loss_comparison.csv'));
            if all(isfinite(auc))
                saveas(testFig,fullfile(out,'roc_test.png'));
            else
                oldFiles = [{'roc_test.png'} rocFiles];
                for j=1:numel(oldFiles)
                    f = fullfile(out,oldFiles{j}); if isfile(f), delete(f); end
                end
            end
            if any(known)
                testMetricsFig = figure('Name','Independent test results','Color','w','Position',[100 100 1450 450]);
                subplot(1,3,1); bar(acc); ylim([0 110]); ylabel('Accuracy (%)'); title('Test accuracy');
                set(gca,'XTick',1:Mcount,'XTickLabel',shortNames); xtickangle(35); grid on;
                for j=1:Mcount, text(j,acc(j)+2,sprintf('%.1f',acc(j)),'HorizontalAlignment','center'); end
                subplot(1,3,2); bar([correct wrong],'stacked'); title('Test correct / wrong'); ylabel('Images');
                set(gca,'XTick',1:Mcount,'XTickLabel',shortNames); xtickangle(35); legend('Correct','Wrong'); grid on;
                subplot(1,3,3);
                if all(isfinite(auc))
                    bar(auc); ylim([0 1.1]); title('Test AUC');
                    set(gca,'XTick',1:Mcount,'XTickLabel',shortNames); xtickangle(35); grid on;
                    for j=1:Mcount, text(j,auc(j)+.02,sprintf('%.3f',auc(j)),'HorizontalAlignment','center'); end
                else
                    axis off; text(.5,.5,'AUC requires both classes','HorizontalAlignment','center');
                end
                saveas(testMetricsFig,fullfile(out,'test_metrics.png'));
            else
                f = fullfile(out,'test_metrics.png'); if isfile(f), delete(f); end
            end
            % 保留 LDA 舊模型變數，同時保存 PCA 投影與所有模型。
            zMean = mlpSE.zMean; zStd = mlpSE.zStd;
            W1 = mlpSE.W1; b1 = mlpSE.b1; W2 = mlpSE.W2; b2 = mlpSE.b2;
            save(fullfile(out,'final_model.mat'),'Wopt','bias','mu','K','imageSize', ...
                'muM','muF','varM','varF','priorM','priorF','zMean','zStd','W1','b1','W2','b2', ...
                'mlpSE','mlpCE','mlpBCE','Wpca','biasPCA','pcaBayes','pcaMLPSE','pcaMLPCE','pcaMLPBCE','pcaRidgeRelative', ...
                'aug','seed','Noriginal','N','Kmax','augmentationTime','H','epochs','eta');
            disp(testResult);
            fprintf('Independent test files saved in: %s\n',out);
        end
        clear Xtr Xva Ptr Pva Wpca traceSE traceCE traceBCE pcaTraceSE pcaTraceCE pcaTraceBCE
    end

    %% 11. 八組實驗結果及六種 MLP 學習曲線
    T = array2table(rows,'VariableNames',{'Fold','Method','Ntrain','Nval','PCA_dim','LDA_dim','Accuracy_pct','AUC','TrainAccuracy_pct','ClassifierParams','Train_sec','Infer_sec_per_image','Feature_dim','ProjectionParams','StandardizationParams'});
    T.Classifier = repmat(variantNames,5,1);
    T.FeatureExtractor = repmat(featureNames,5,1);
    T.LossFunction = repmat(lossNames,5,1);
    T.OutputActivation = repmat(outputActivations,5,1);
    T.NtrainOriginal = augmentationStats(T.Fold,2);
    T.NtrainAdded = augmentationStats(T.Fold,3);
    T.Augmentation_sec = augmentationStats(T.Fold,5);
    T.TrainWithAug_sec = T.Train_sec+T.Augmentation_sec;
    T.Kmax = repmat(Kmax,height(T),1);
    writetable(T,fullfile(out,'cv_results.csv'));
    assert(all(isfinite(pred(:))) && all(isfinite(score(:))),'部分照片未完成折外預測');
    Tpred = table(id,names,y,fold,'VariableNames',{'ID','Filename','Truth','Fold'});
    for j=1:Mcount
        Tpred.([columnPrefixes{j} 'Prediction']) = pred(:,j);
        Tpred.([columnPrefixes{j} 'Score']) = score(:,j);
    end
    Tpred.FaceStatus = trainStatus; Tpred.FaceCount = trainFaceCount;
    Tpred.Kmax = repmat(Kmax,height(Tpred),1);
    writetable(Tpred,fullfile(out,'cv_predictions.csv'));
    summary = zeros(Mcount,14);
    for j=1:Mcount
        r = T(T.Classifier==variantNames(j),:);
        summary(j,:) = [methodIds(j) mean(r.Accuracy_pct) std(r.Accuracy_pct) 100*mean(pred(:,j)==y) ...
            mean(r.AUC) mean(r.Train_sec) mean(r.Infer_sec_per_image) mean(r.ClassifierParams) ...
            mean(r.ProjectionParams) mean(r.StandardizationParams) mean(r.Feature_dim) ...
            min(r.Feature_dim) max(r.Feature_dim) mean(r.PCA_dim)];
    end
    S = array2table(summary,'VariableNames',{'Method','MeanAccuracy_pct','StdAccuracy_pct','OverallAccuracy_pct','MeanAUC','MeanTrain_sec','MeanInfer_sec_per_image','ClassifierParams','ProjectionParams','StandardizationParams','MeanFeature_dim','MinFeature_dim','MaxFeature_dim','MeanPCA_dim'});
    % 若 K 各折不同，summary 的參數量為五折平均，精確整數見 cv_results.csv。
    S.Classifier = variantNames; S.FeatureExtractor = featureNames; S.LossFunction = lossNames; S.OutputActivation = outputActivations;
    S.MeanAugmentation_sec = repmat(mean(augmentationStats(1:5,5)),Mcount,1);
    S.MeanTrainWithAug_sec = S.MeanTrain_sec+S.MeanAugmentation_sec;
    S.Kmax = repmat(Kmax,Mcount,1);
    % 同時保存每組 Kmax 在五折中實際保留的 PCA 維度範圍。
    S.MinPCA_dim = zeros(Mcount,1); S.MaxPCA_dim = zeros(Mcount,1);
    for j=1:Mcount
        rr = T(T.Classifier==variantNames(j),:);
        S.MinPCA_dim(j) = min(rr.PCA_dim); S.MaxPCA_dim(j) = max(rr.PCA_dim);
    end
    writetable(S,fullfile(out,'cv_summary.csv'));
    writetable(T(ismember(T.Method,[3 4]),:),fullfile(out,'mlp_loss_cv_results.csv'));
    writetable(S(mlpIdx,:),fullfile(out,'mlp_loss_comparison.csv'));
    disp(S);
    E = array2table(history,'VariableNames',{'Fold','Epoch','TrainLoss','TrainAccuracy_pct','ValLoss','ValAccuracy_pct','LossID','VariantID'});
    E.LossFunction = lossNames(E.VariantID); E.Classifier = variantNames(E.VariantID);
    E.FeatureExtractor = featureNames(E.VariantID);
    E.OutputActivation = outputActivations(E.VariantID);
    E.Kmax = repmat(Kmax,height(E),1);
    writetable(E,fullfile(out,'mlp_epoch_history.csv'));
    saveas(rocFig,fullfile(out,'roc_cv.png'));
    learningFiles = {'mlp_learning_se.png','mlp_learning_ce.png','mlp_learning_bce.png', ...
        'pca_mlp_learning_se.png','pca_mlp_learning_ce.png','pca_mlp_learning_bce.png'};
    meanHistory = zeros(mlpCount*epochs,7);
    for m=1:mlpCount
        j = mlpIdx(m);
        learningFig = figure('Name',char(variantNames(j)),'Position',[100 50 1000 850]);
        for k=1:5
            r = E(E.Fold==k & E.VariantID==j,:);
            subplot(5,2,2*k-1); plot(r.Epoch,r.TrainLoss,'b',r.Epoch,r.ValLoss,'r');
            title(sprintf('Fold %d %s Loss',k,char(variantNames(j)))); xlabel('Epoch'); legend('Train','Val'); grid on;
            subplot(5,2,2*k); plot(r.Epoch,r.TrainAccuracy_pct,'b',r.Epoch,r.ValAccuracy_pct,'r');
            ylim([0 100]); title(sprintf('Fold %d Accuracy',k)); xlabel('Epoch'); legend('Train','Val'); grid on;
        end
        saveas(learningFig,fullfile(out,learningFiles{m}));
        if m==1, saveas(learningFig,fullfile(out,'mlp_learning.png')); end
        for e=1:epochs
            r = E(E.VariantID==j & E.Epoch==e,:);
            meanHistory((m-1)*epochs+e,:) = [j e mean(r.TrainLoss) mean(r.ValLoss) ...
                mean(r.TrainAccuracy_pct) mean(r.ValAccuracy_pct) r.LossID(1)];
        end
    end
    ME = array2table(meanHistory,'VariableNames',{'VariantID','Epoch','MeanTrainLoss','MeanValLoss','MeanTrainAccuracy_pct','MeanValAccuracy_pct','LossID'});
    ME.LossFunction = lossNames(ME.VariantID); ME.Classifier = variantNames(ME.VariantID);
    ME.FeatureExtractor = featureNames(ME.VariantID);
    ME.OutputActivation = outputActivations(ME.VariantID);
    ME.Kmax = repmat(Kmax,height(ME),1);
    writetable(ME,fullfile(out,'mlp_mean_epoch_history.csv'));
    % 各種 loss 分開畫，避免直接比較 SE 與 CE 絕對大小。
    compareFig = figure('Name','Six MLP learning curves','Position',[100 50 1450 950]);
    for m=1:mlpCount
        j=mlpIdx(m); r=ME(ME.VariantID==j,:);
        subplot(3,3,m); plot(r.Epoch,r.MeanTrainLoss,'b',r.Epoch,r.MeanValLoss,'r','LineWidth',1.3);
        title(char(variantNames(j))); xlabel('Epoch'); ylabel('Mean loss'); legend('Train','Val'); grid on;
    end
    subplot(3,3,7); hold on;
    for j=mlpIdx
        r=ME(ME.VariantID==j,:); plot(r.Epoch,r.MeanValAccuracy_pct,'LineWidth',1.5);
    end
    xlabel('Epoch'); ylabel('Accuracy (%)'); title('Mean validation accuracy'); ylim([0 100]);
    legend(shortNames(mlpIdx),'Location','best'); grid on; hold off;
    subplot(3,3,8); bar(S.MeanAccuracy_pct(mlpIdx)); hold on;
    errorbar(1:mlpCount,S.MeanAccuracy_pct(mlpIdx)',S.StdAccuracy_pct(mlpIdx)','k.'); hold off;
    set(gca,'XTick',1:mlpCount,'XTickLabel',shortNames(mlpIdx)); xtickangle(35); ylabel('Accuracy (%)'); title('Mean accuracy (+/- SD)'); grid on;
    subplot(3,3,9); bar(S.MeanAUC(mlpIdx)); ylim([0 1]);
    set(gca,'XTick',1:mlpCount,'XTickLabel',shortNames(mlpIdx)); xtickangle(35); title('Mean AUC'); grid on;
    saveas(compareFig,fullfile(out,'mlp_loss_comparison.png'));

    % 四種指定方法、八個模型版本的共同指標比較圖。
    allFig = figure('Name','PCA vs LDA comparison','Position',[100 100 1450 820]);
    subplot(2,3,1); bar(S.MeanAccuracy_pct); hold on;
    errorbar(1:Mcount,S.MeanAccuracy_pct',S.StdAccuracy_pct','k.'); hold off;
    set(gca,'XTick',1:Mcount,'XTickLabel',shortNames); xtickangle(35); ylabel('%'); title('Mean Accuracy (+/- SD)'); grid on;
    metricCols = {'MeanAUC','MeanTrain_sec','MeanInfer_sec_per_image','ClassifierParams','ProjectionParams'};
    metricTitles = {'Mean AUC','Mean Training Time (s)','Mean Inference (s/image)','Mean Classifier Parameters','Mean Projection Parameters'};
    for m=1:5
        subplot(2,3,m+1); bar(S.(metricCols{m}));
        set(gca,'XTick',1:Mcount,'XTickLabel',shortNames); xtickangle(35); title(metricTitles{m}); grid on;
        if m==1, ylim([0 1]); end
    end
    saveas(allFig,fullfile(out,'pca_lda_comparison.png'));
    % 各 Kmax 的原有 CSV/PNG/MAT 都已保存在自己的資料夾。
    % 逐組合併並更新總表；避免中途停止時已完成的結果遺失。
    if sweepIdx==1
        allCVResults = T; allCVSummary = S;
        allEpochHistory = E; allMeanHistory = ME;
        allAugmentationStats = Taugmentation;
        if runTest, allTestSummary = testResult; end
    else
        allCVResults = [allCVResults; T];
        allCVSummary = [allCVSummary; S];
        allEpochHistory = [allEpochHistory; E];
        allMeanHistory = [allMeanHistory; ME];
        allAugmentationStats = [allAugmentationStats; Taugmentation];
        if runTest, allTestSummary = [allTestSummary; testResult]; end
    end
    writetable(allCVResults,fullfile(sweepRoot,'kmax_cv_results.csv'));
    writetable(allCVSummary,fullfile(sweepRoot,'kmax_cv_summary.csv'));
    writetable(allCVSummary(ismember(allCVSummary.Method,[3 4]),:), ...
        fullfile(sweepRoot,'kmax_mlp_loss_comparison.csv'));
    writetable(allEpochHistory,fullfile(sweepRoot,'kmax_mlp_epoch_history.csv'));
    writetable(allMeanHistory,fullfile(sweepRoot,'kmax_mlp_mean_epoch_history.csv'));
    writetable(allAugmentationStats,fullfile(sweepRoot,'kmax_augmentation_stats.csv'));
    if runTest
        writetable(allTestSummary,fullfile(sweepRoot,'kmax_test_summary.csv'));
    end
    fprintf('Kmax %s completed; results saved in %s\n',kmaxTag,out);
    % 每組會產生多張圖；存檔後關閉，避免八組累積大量視窗。
    close all;
end % Kmax sweep

%% 11B. 跨 Kmax 比較與最佳設定（只依五折驗證，不使用 test 成績）
assert(height(allCVResults)==numel(KmaxList)*5*Mcount && ...
    height(allCVSummary)==numel(KmaxList)*Mcount,'Kmax 結果筆數錯誤');
assert(height(allEpochHistory)==numel(KmaxList)*5*mlpCount*epochs, ...
    'Kmax MLP history 筆數錯誤');
if runTest
    assert(height(allTestSummary)==numel(KmaxList)*Mcount,'Kmax test 結果筆數錯誤');
end
% 每個模型分別選擇平均 Accuracy 最高的 Kmax；平手比較 AUC，再選較小 Kmax。
% 這是調參用 CV 結果，不是無偏的最終測試成績。
bestRows = zeros(Mcount,1);
for j=1:Mcount
    idxRows = find(allCVSummary.Classifier==variantNames(j));
    r = allCVSummary(idxRows,:);
    [~,order] = sortrows([-r.MeanAccuracy_pct, -r.MeanAUC, r.Kmax],[1 2 3]);
    bestRows(j) = idxRows(order(1));
end
bestCV = allCVSummary(bestRows,:);
writetable(bestCV,fullfile(sweepRoot,'kmax_best_cv.csv'));
disp(bestCV(:,{'Classifier','Kmax','MeanPCA_dim','MeanAccuracy_pct','MeanAUC'}));

% Inf 是上限設定，不是實際無窮維度。用等距索引與文字刻度表示八組設定。
kLabels = arrayfun(@(v) sprintf('%g',v),KmaxList,'UniformOutput',false);
metricCols = {'MeanAccuracy_pct','MeanAUC','MeanTrain_sec','MeanInfer_sec_per_image','ClassifierParams','MeanPCA_dim'};
metricTitles = {'5-fold mean accuracy (%)','5-fold mean AUC','Mean training (s)','Mean inference (s/image)','Mean classifier parameters','Actual mean PCA dimension'};
sweepFig = figure('Name','Kmax cross-validation comparison','Position',[80 80 1500 850]);
for m=1:numel(metricCols)
    subplot(2,3,m); hold on;
    for j=1:Mcount
        vals = nan(1,numel(KmaxList));
        for q=1:numel(KmaxList)
            r = allCVSummary(allCVSummary.Kmax==KmaxList(q) & allCVSummary.Classifier==variantNames(j),:);
            assert(height(r)==1,'Kmax summary 分組錯誤');
            vals(q) = r.(metricCols{m});
        end
        plot(1:numel(KmaxList),vals,rocStyles{j},'Marker','o','LineWidth',1.3);
    end
    set(gca,'XTick',1:numel(KmaxList),'XTickLabel',kLabels);
    xlabel('Kmax'); title(metricTitles{m}); grid on; hold off;
    if m==1, ylim([0 100]); end
    if m==2, ylim([0 1]); end
    if m==1, legend(shortNames,'Location','best','FontSize',8); end
end
saveas(sweepFig,fullfile(sweepRoot,'kmax_cv_comparison.png'));
if runTest
    testSweepFig = figure('Name','Kmax independent test (report only)','Position',[100 100 1200 480]);
    testCols = {'Accuracy_pct','AUC'};
    for m=1:2
        subplot(1,2,m); hold on;
        for j=1:Mcount
            vals = nan(1,numel(KmaxList));
            for q=1:numel(KmaxList)
                r = allTestSummary(allTestSummary.Kmax==KmaxList(q) & allTestSummary.Classifier==variantNames(j),:);
                assert(height(r)==1,'Kmax test summary 分組錯誤');
                vals(q) = r.(testCols{m});
            end
            plot(1:numel(KmaxList),vals,rocStyles{j},'Marker','o','LineWidth',1.3);
        end
        set(gca,'XTick',1:numel(KmaxList),'XTickLabel',kLabels);
        xlabel('Kmax'); grid on; hold off;
        if m==1, title('Test accuracy (%)'); ylim([0 100]); else, title('Test AUC'); ylim([0 1]); end
        if m==1, legend(shortNames,'Location','best','FontSize',8); end
    end
    saveas(testSweepFig,fullfile(sweepRoot,'kmax_test_comparison.png'));
end
fprintf('\nAll Kmax experiments completed: %s\n',sweepRoot);

%% 12. 本地函式：人臉前處理（與主程式放在同一個 main.m）
% 下方 function 由上方 train 和 test 讀圖區段呼叫。
% 不需要另外建立 preprocessFace.m。
function [feature,faceMasked,status,faceCount,faceAligned] = preprocessFace(im,imageSize)
% 統一人臉前處理：灰階、人臉偵測、雙眼定位、對齊裁切、固定遮罩、攤平。
% Input: im = 一張 RGB 或灰階圖片；imageSize = [高度 寬度]，預設由 main 設為 128x128。
% Output: feature = 1 x prod(imageSize)；faceMasked = 處理後灰階圖；
% status = 對齊成功或退回方案；faceCount = 偵測到的人臉數。
% 注意：本函式不接收任何男女標籤，也不根據資料集學習參數。

%% 1. 建立偵測器（persistent：第一次建立，以後重複使用）
persistent faceDetector leftEyeDetector rightEyeDetector
if isempty(faceDetector)
    faceDetector = vision.CascadeObjectDetector('FrontalFaceCART');
    leftEyeDetector = vision.CascadeObjectDetector('LeftEyeCART','MergeThreshold',4);
    rightEyeDetector = vision.CascadeObjectDetector('RightEyeCART','MergeThreshold',4);
end
if size(im,3)==3
    im = rgb2gray(im);
end
assert(ismatrix(im),'不支援的影像通道格式');
gray = im2double(im);
% 太大的照片先等比例縮小，節省偵測時間（不改變長寬比）。
if max(size(gray))>1000
    gray = imresize(gray,1000/max(size(gray)));
end
assert(min(size(gray))>=24,'照片太小，無法進行人臉前處理');

%% 2. 人臉偵測，選擇最大人臉框
boxes = step(faceDetector,im2uint8(gray));
faceCount = size(boxes,1);
[height,width] = size(gray);
if faceCount==0
    % 不刪除圖片：取中央方形作為退回方案，但必須標記失敗。
    side = max(2,round(0.8*min(height,width)));
    x1 = floor((width-side)/2)+1; x2 = x1+side-1;
    y1 = floor((height-side)/2)+1; y2 = y1+side-1;
    status = "NoFace_CenterFallback";
else
    [~,i] = max(boxes(:,3).*boxes(:,4));
    b = boxes(i,:);
    x1 = max(1,b(1)); y1 = max(1,b(2));
    x2 = min(width,b(1)+b(3)-1); y2 = min(height,b(2)+b(4)-1);
    status = "NoEyes_FaceCropFallback";
end
assert(x2>x1 && y2>y1,'人臉框無效');

%% 3. 在人臉框上半部尋找雙眼（以影像左、右位置區分）
% 在 256x256 的暫時人臉圖偵測眼睛，不是最後的輸出尺寸。
eyeLeft = []; eyeRight = [];
if faceCount>0
    face = imresize(gray(y1:y2,x1:x2),[256 256]);
    upper = im2uint8(face(1:153,:));
    % 合併兩種眼睛偵測器結果，避免左右眼名稱方向混淆。
    eyeBoxes = [step(leftEyeDetector,upper); step(rightEyeDetector,upper)];
    centers = eyeBoxes(:,1:2)+(eyeBoxes(:,3:4)-1)/2;
    % 排除太靠近邊緣或不合理的候選框。
    ok = centers(:,1)>=20 & centers(:,1)<=236 & ...
         centers(:,2)>=38 & centers(:,2)<=150 & ...
         eyeBoxes(:,3)>=15 & eyeBoxes(:,3)<=100;
    centers = centers(ok,:);
    left = centers(centers(:,1)<128,:);
    right = centers(centers(:,1)>128,:);
    best = Inf;
    % 依雙眼距離、高度與常見眼睛位置選擇合理的一對。
    for a = 1:size(left,1)
        for b = 1:size(right,1)
            dx = right(b,1)-left(a,1);
            dy = right(b,2)-left(a,2);
            if dx<55 || dx>155 || abs(dy)>0.42*dx
                continue;
            end
            cost = sum((left(a,:)-[77 95]).^2)+ ...
                   sum((right(b,:)-[179 95]).^2)+2*dy^2;
            if cost<best
                best = cost;
                eyeLeft = left(a,:);
                eyeRight = right(b,:);
            end
        end
    end
end

%% 4. 對齊與裁切：將雙眼放在固定的相對位置
% xx,yy 是輸出圖每個像素的相對座標 (0~1)。
[xx,yy] = meshgrid(linspace(0,1,imageSize(2)),linspace(0,1,imageSize(1)));
if ~isempty(eyeLeft) && ~isempty(eyeRight)
    % 將暫時人臉圖中的眼睛座標還原到原灰階影像座標。
    scale = [(x2-x1+1)/256 (y2-y1+1)/256];
    L = [x1-0.5 y1-0.5]+(eyeLeft-0.5).*scale;
    R = [x1-0.5 y1-0.5]+(eyeRight-0.5).*scale;
    mid = (L+R)/2;
    distance = norm(R-L);
    direction = (R-L)/distance;
    % 左右眼對齊到輸出圖 (0.30,0.34) 與 (0.70,0.34)。
    % 使用相似變換：同時處理平移、旋轉、等比例縮放。
    u = (xx-0.50)*distance/0.40;
    v = (yy-0.34)*distance/0.40;
    srcX = mid(1)+u*direction(1)-v*direction(2);
    srcY = mid(2)+u*direction(2)+v*direction(1);
    status = "Aligned";
else
    % 無可靠雙眼時，只裁切人臉框（或中央區域），不假裝已對齊。
    srcX = x1+xx*(x2-x1);
    srcY = y1+yy*(y2-y1);
end
faceAligned = interp2(gray,srcX,srcY,'linear',0);

%% 5. 固定橢圓遮罩：去掉外圍頭髮、背景與上方部分額頭
% 1=保留、0=排除。每張 train/test 使用完全相同的遮罩。
mask = ((xx-0.50)/0.40).^2+((yy-0.55)/0.43).^2<=1;
mask = mask & yy>=0.20; % 額頭上方額外裁掉，減少瀏海干擾
faceMasked = faceAligned;
faceMasked(~mask) = 0; % 遮罩外所有像素固定為0，不提供變化資訊

%% 6. 攤平為 PCA / LDA 可直接使用的橫向向量
feature = faceMasked(:)';
end

%% 13. [新增] 各 fold 的訓練資料增強（保留全部原圖）
function [Xaug,yaug] = augmentFaces(Xoriginal,yoriginal,Xaligned,imageSize,aug,randomSeed)
% 在遮罩前對齊圖上變換，再套用與 preprocessFace 相同的固定遮罩。
% 不接收 validation/test，也不擬合任何驗證資料的統計量。
Noriginal = size(Xoriginal,1);
D = prod(imageSize);
assert(isequal(size(Xoriginal),size(Xaligned)) && size(Xoriginal,2)==D, ...
    '增強輸入尺寸不符');
assert(numel(yoriginal)==Noriginal,'增強輸入標籤數量不符');
Xaug = zeros(Noriginal*(aug.perImage+1),D,'like',Xoriginal);
Xaug(1:Noriginal,:) = Xoriginal; % 原始遮罩圖逐值保留
yaug = repmat(yoriginal(:),aug.perImage+1,1);
if aug.perImage==0, return; end
stream = RandStream('mt19937ar','Seed',randomSeed);
[xx,yy] = meshgrid(linspace(0,1,imageSize(2)),linspace(0,1,imageSize(1)));
mask = ((xx-0.50)/0.40).^2+((yy-0.55)/0.43).^2<=1;
mask = mask & yy>=0.20;
[gridX,gridY] = meshgrid(1:imageSize(2),1:imageSize(1));
centerX = (imageSize(2)+1)/2;
centerY = (imageSize(1)+1)/2;
for a = 1:aug.perImage
    for i = 1:Noriginal
        I = reshape(Xaligned(i,:),imageSize);
        if rand(stream)<aug.flipProbability, I = fliplr(I); end
        angle = (2*rand(stream)-1)*aug.rotationDegrees;
        dx = (2*rand(stream)-1)*aug.translationPixels;
        dy = (2*rand(stream)-1)*aug.translationPixels;
        % 反向取樣，一次完成旋轉和平移，避免多次插值。
        u = gridX-centerX-dx;
        v = gridY-centerY-dy;
        srcX = cosd(angle)*u+sind(angle)*v+centerX;
        srcY = -sind(angle)*u+cosd(angle)*v+centerY;
        % 邊界複製，避免新增黑色三角形。
        srcX = min(max(srcX,1),imageSize(2));
        srcY = min(max(srcY,1),imageSize(1));
        I = interp2(I,srcX,srcY,'linear');
        I = I+(2*rand(stream)-1)*aug.brightnessDelta;
        if rand(stream)<aug.blurProbability
            sigma = aug.blurSigmaRange(1)+rand(stream)*diff(aug.blurSigmaRange);
            I = imgaussfilt(I,sigma,'Padding','replicate');
        end
        if rand(stream)<aug.noiseProbability
            I = I+aug.noiseStd*randn(stream,imageSize);
        end
        I = min(max(I,0),1);
        I(~mask) = 0;
        Xaug(a*Noriginal+i,:) = I(:)';
    end
end
end


%% 14. [新增] 以同一個 MLP 架構訓練指定 Loss（單檔本地函式）
function [M,trace] = trainLossMLP(ztr,ytr,H,epochs,eta,randomSeed,lossID)
% lossID: 1=SE + scaled tanh；2=CCE + softmax；3=BCE + independent sigmoid。
% 三種模型皆只使用訓練集，不接收 validation/test。
assert(ismember(lossID,[1 2 3]),'Unknown lossID');
rng(randomSeed,'twister');
zMean = mean(ztr,1);
zStd = max(std(ztr,1,1),1e-12);
x = (ztr-zMean)./zStd;
N = size(x,1);
if lossID~=1
    t = double([ytr==-1 ytr==1]);  % 男=[1,0]，女=[0,1]
else
    t = 2*[ytr==-1 ytr==1]-1;      % 男=[1,-1]，女=[-1,1]
end
inputDim = size(x,2);
W1 = 0.1*randn(inputDim,H); b1 = zeros(1,H);
W2 = 0.1*randn(H,2); b2 = zeros(1,2);
trace.W1 = zeros(inputDim,H,epochs); trace.b1 = zeros(1,H,epochs);
trace.W2 = zeros(H,2,epochs); trace.b2 = zeros(1,2,epochs);
for e=1:epochs
    h = 1.716*tanh((2/3)*(x*W1+b1));
    netO = h*W2+b2;
    if lossID==2
        % Softmax + Categorical Cross-Entropy 的輸出層負梯度：t-o。
        [o,~] = stableSoftmax(netO);
        delta2 = t-o;
    elseif lossID==3
        % Sigmoid + Binary Cross-Entropy：每個輸出獨立計算，負梯度也是 t-o。
        o = stableSigmoid(netO);
        delta2 = t-o;
    else
        % 原始 SE + scaled tanh 的輸出層負梯度。
        o = 1.716*tanh((2/3)*netO);
        slopeO = 1.716*(2/3)*(1-(o/1.716).^2);
        delta2 = (t-o).*slopeO;
    end
    slopeH = 1.716*(2/3)*(1-(h/1.716).^2);
    delta1 = (delta2*W2').*slopeH; % 使用更新前的 W2
    W2 = W2+eta*(h'*delta2)/N;
    b2 = b2+eta*mean(delta2,1);
    W1 = W1+eta*(x'*delta1)/N;
    b1 = b1+eta*mean(delta1,1);
    trace.W1(:,:,e) = W1; trace.b1(:,:,e) = b1;
    trace.W2(:,:,e) = W2; trace.b2(:,:,e) = b2;
end
assert(all(isfinite([W1(:);b1(:);W2(:);b2(:)])),'MLP 權重非有限值');
M = struct('zMean',zMean,'zStd',zStd,'W1',W1,'b1',b1,'W2',W2,'b2',b2,'useCE',lossID==2,'lossID',lossID); % useCE 保留舊 CCE 欄位；新程式以 lossID 為準
end

%% 15. [新增] 穩定 Softmax 與 log-softmax（不需要額外深度學習工具箱）
function [p,logp] = stableSoftmax(net)
% 減去每列最大值，避免 exp 溢位；logp 直接計算，避免 log(0)。
shift = net-max(net,[],2);
logp = shift-log(sum(exp(shift),2));
p = exp(logp);
end

%% 16. [新增] 前向傳播（推論與逐輪評估共用）
function [o,logp,log1mp] = lossMLPForward(x,W1,b1,W2,b2,lossID)
h = 1.716*tanh((2/3)*(x*W1+b1));
netO = h*W2+b2;
log1mp = [];
if lossID==2
    [o,logp] = stableSoftmax(netO);
elseif lossID==3
    [o,logp,log1mp] = stableSigmoid(netO);
else
    o = 1.716*tanh((2/3)*netO);
    logp = [];
end
end

% BCE 的 sigmoid、log(sigmoid) 與 log(1-sigmoid)；不使用機率裁切。
function [p,logp,log1mp] = stableSigmoid(net)
a = exp(-abs(net)); % 指數參數非正，避免 overflow
p = 1./(1+a);
neg = net<0;
p(neg) = a(neg)./(1+a(neg));
if nargout>1
    q = log1p(a);
    logp = -max(-net,0)-q;
    log1mp = -max(net,0)-q;
end
end

%% 17. [新增] 訓練結束後重播權重，計算各自的 Loss 與 Accuracy
function [hist,trainAcc] = replayLossMLP(ztr,ytr,zv,yv,M,trace,k,epochs,printEvery,lossID,featureLabel)
x = (ztr-M.zMean)./M.zStd;
xv = (zv-M.zMean)./M.zStd;
N = size(x,1); Nv = size(xv,1);
if lossID~=1
    t = double([ytr==-1 ytr==1]); tv = double([yv==-1 yv==1]);
else
    t = 2*[ytr==-1 ytr==1]-1; tv = 2*[yv==-1 yv==1]-1;
end
lossLabels = {'SE','CCE','BCE'};
lossLabel = lossLabels{lossID};
hist = zeros(epochs,7);
for e=1:epochs
    [ot,logpt,log1mpt] = lossMLPForward(x,trace.W1(:,:,e),trace.b1(:,:,e),trace.W2(:,:,e),trace.b2(:,:,e),lossID);
    [oe,logpe,log1mpe] = lossMLPForward(xv,trace.W1(:,:,e),trace.b1(:,:,e),trace.W2(:,:,e),trace.b2(:,:,e),lossID);
    if lossID==2
        trainLoss = -sum(sum(t.*logpt))/N;
        valLoss = -sum(sum(tv.*logpe))/Nv;
    elseif lossID==3
        % 老師公式 (22)：每個輸出皆有正類項與負類項；對樣本取平均。
        trainLoss = -sum(sum(t.*logpt+(1-t).*log1mpt))/N;
        valLoss = -sum(sum(tv.*logpe+(1-tv).*log1mpe))/Nv;
    else
        trainLoss = sum(sum((t-ot).^2))/(2*N);
        valLoss = sum(sum((tv-oe).^2))/(2*Nv);
    end
    trainPred = 2*(ot(:,2)>ot(:,1))-1;
    valPred = 2*(oe(:,2)>oe(:,1))-1;
    trainAcc = 100*mean(trainPred==ytr);
    valAcc = 100*mean(valPred==yv);
    hist(e,:) = [k e trainLoss trainAcc valLoss valAcc lossID];
    if mod(e,printEvery)==0 || e==1 || e==epochs
        fprintf('Fold %d %s-MLP-%s Epoch %d | Train loss %.6f acc %.2f%% | Val loss %.6f acc %.2f%%\n', ...
            k,featureLabel,lossLabel,e,trainLoss,trainAcc,valLoss,valAcc);
    end
end
assert(all(isfinite(hist(:))),'MLP 學習曲線出現 NaN 或 Inf');
end

%% 18. 多維 Gaussian Bayes：完整共變異數 + 微量 ridge
function B = trainPCABayes(P,y,ridgeRelative)
% 每一類分別估計均值及完整 MLE covariance；只用訓練特徵。
% ridge 使用共同訓練變異數的平均值作為尺度，避免奇異或病態矩陣。
K = size(P,2);
scale = max(mean(var(P,1,1)),1e-12);
B = struct('mu',zeros(2,K),'cov',zeros(K,K,2),'R',zeros(K,K,2), ...
    'logPrior',zeros(2,1),'ridge',ridgeRelative*scale,'ridgeRelative',ridgeRelative);
classes = [-1 1];
for c=1:2
    Z = P(y==classes(c),:);
    B.mu(c,:) = mean(Z,1);
    Q = Z-B.mu(c,:);
    S = (Q'*Q)/size(Z,1);
    S = (S+S')/2+B.ridge*eye(K);
    [R,flag] = chol(S);
    assert(flag==0,'PCA Bayes covariance 非正定，請增加 pcaRidgeRelative');
    B.cov(:,:,c) = S; B.R(:,:,c) = R;
    B.logPrior(c) = log(size(Z,1)/size(P,1));
end
end

function s = predictPCABayes(P,B)
% S=R'*R，Mahalanobis squared = ||(P-mu)/R||^2；不直接求逆或 determinant。
K = size(P,2); g = zeros(size(P,1),2);
for c=1:2
    R = B.R(:,:,c);
    Z = (P-B.mu(c,:))/R;
    g(:,c) = -.5*K*log(2*pi)-sum(log(diag(R)))-.5*sum(Z.^2,2)+B.logPrior(c);
end
s = g(:,2)-g(:,1);
end
