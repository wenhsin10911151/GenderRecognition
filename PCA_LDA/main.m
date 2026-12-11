%% 1. 設定及讀取照片（只有人臉前處理使用自訂函式）
clear;
clc;
close all;
root = fileparts(mfilename('fullpath')); % 程式所在資料夾
trainFolder = fullfile(root,'train');    % 訓練資料夾
testFolder = fullfile(root,'test');     % 獨立測試圖片資料夾
imageSize = [128 128];                   % 對齊後的人臉影像尺寸
Kmax = 80;                             % PCA 上限：依增強前 Noriginal-C 控制
H = 8;                                  % 隱藏神經元數量
epochs = 100;                         % MLP 訓練輪數
eta = 0.05;                              % 學習率
seed = 42;                              % 固定亂數種子
runTest = true;                         % 預設執行五折後，再用全部 train 預測 test
printEvery = 1;                         % 每幾輪印出一次，CSV 保存全部輪數
out = fullfile(root,'results_face_augmentation'); % 新資料夾，保留舊實驗結果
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
assert(Kmax>=1 && (isinf(Kmax) || Kmax==floor(Kmax)),'Kmax 必須是正整數或 Inf');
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
rows = zeros(10,12);                   % 5折 x 2種分類器
pred = nan(n,2);                       % 每張照片的兩種折外預測
score = nan(n,2);                      % 每張照片的兩種折外分數
history = zeros(5*epochs,6);           % 所有折的逐輪數據
rocFig = figure('Name','5-fold ROC');
% [新增] 每次訓練一列，第 6 列（若有）為完整 train 的最終模型。
augmentationStats = zeros(5+double(runTest),10);
save(fullfile(out,'augmentation_config.mat'),'aug','seed','Kmax','imageSize');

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
        assert(isfolder(testFolder),'找不到 test 資料夾');
        files = dir(testFolder);
        files = files(~[files.isdir]);
        testNames = string({files.name})';
        valid = endsWith(lower(testNames),[".png" ".jpg" ".jpeg" ".bmp" ".tif" ".tiff"]);
        testNames = sort(testNames(valid));
       
        assert(~isempty(testNames),'沒有測試圖片');
        Xva = zeros(numel(testNames),D);
        testPreview = fullfile(out,'faces_test');
        if ~isfolder(testPreview), mkdir(testPreview); end
        testStatus = strings(numel(testNames),1);
        testFaceCount = zeros(numel(testNames),1);
        for i = 1:numel(testNames)
            [im,map] = imread(fullfile(testFolder,char(testNames(i))));
            if ~isempty(map), im = ind2rgb(im,map); end
            % Train 和 test 都使用同一個人臉前處理函式。
            [Xva(i,:),face,testStatus(i),testFaceCount(i)] = preprocessFace(im,imageSize);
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
    N = size(Xtr,1);                    % 原圖 + 增強圖，供兩個分類器使用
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
    featureTime = toc;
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

    %% 6. MLP 訓練：標準化、前向傳播、反向傳播及更新
    tic;
    rng(seed+k,'twister');
    zMean = mean(ztr);                 % 訓練特徵共同平均值
    zStd = max(std(ztr,1),1e-12);      % 訓練特徵共同標準差
    x = (ztr-zMean)/zStd;              % 標準化輸入 N x 1
    t = 2*[ytr==-1 ytr==1]-1;         % 男=[1,-1]、女=[-1,1]
    W1 = 0.1*randn(1,H);               % 輸入到隱藏層權重
    b1 = zeros(1,H);                   % 隱藏層偏置
    W2 = 0.1*randn(H,2);               % 隱藏到輸出層權重
    b2 = zeros(1,2);                   % 輸出層偏置
    % 保存每輪模型，稍後重播批改，不讓驗證資料影響訓練
    W1hist = zeros(1,H,epochs);
    b1hist = zeros(1,H,epochs);
    W2hist = zeros(H,2,epochs);
    b2hist = zeros(1,2,epochs);
    for e = 1:epochs
        netH = x*W1+b1;                % 隱藏層加權總和
        h = 1.716*tanh((2/3)*netH);    % 隱藏層激活輸出
        netO = h*W2+b2;                % 輸出層加權總和
        o = 1.716*tanh((2/3)*netO);    % 輸出層兩類分數
        slopeO = 1.716*(2/3)*(1-(o/1.716).^2); % 輸出層激活函數導數
        slopeH = 1.716*(2/3)*(1-(h/1.716).^2); % 隱藏層激活函數導數
        delta2 = (t-o).*slopeO;        % 輸出層負梯度訊號
        delta1 = (delta2*W2').*slopeH; % 隱藏層負梯度訊號（使用舊 W2）
        W2 = W2+eta*(h'*delta2)/N;    % 更新隱藏到輸出層權重
        b2 = b2+eta*mean(delta2,1);   % 更新輸出層偏置
        W1 = W1+eta*(x'*delta1)/N;    % 更新輸入到隱藏層權重
        b1 = b1+eta*mean(delta1,1);   % 更新隱藏層偏置
        W1hist(:,:,e) = W1;            % 保存此輪更新後權重
        b1hist(:,:,e) = b1;
        W2hist(:,:,e) = W2;
        b2hist(:,:,e) = b2;
    end
    mlpTrainTime = toc;
    augmentationStats(k,:) = [k Noriginal N-Noriginal N augmentationTime ...
        min([Noriginal-C,D,Kmax]) initialK K ...
        augmentationTime+featureTime+bayesTrainTime ...
        augmentationTime+featureTime+mlpTrainTime];
    Taugmentation = array2table(augmentationStats(1:k,:),'VariableNames', ...
        {'Run','NtrainOriginal','NtrainAdded','NtrainTotal','Augmentation_sec', ...
        'PCA_cap','PCA_initial_dim','PCA_final_dim','BayesTrainWithAug_sec','MLPTrainWithAug_sec'});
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
    xv = (zv-zMean)/zStd;             % 使用訓練時的標準化參數
    hv = 1.716*tanh((2/3)*(xv*W1+b1)); % 隱藏層輸出
    ov = 1.716*tanh((2/3)*(hv*W2+b2)); % 輸出層分數
    sm = ov(:,2)-ov(:,1);             % MLP 連續分數：女減男
    pm = -ones(Nv,1);
    pm(sm>0) = 1;
    mlpInferTime = toc;
    assert(all(isfinite([sb;sm])),'分類分數出現 NaN 或 Inf');

    %% 8. 預測完成後才取得答案，計算 Accuracy
    if k<=5
        yv = y(va);                   % 取出驗證答案
        pred(va,:) = [pb pm];         % 保存每張圖片的折外預測
        score(va,:) = [sb sm];        % 保存每張圖片的折外分數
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
    known = isfinite(yv);             % 有正確答案的圖片才批改
    acc = [NaN NaN];
    if any(known)
        acc(1) = 100*mean(pb(known)==yv(known));
        acc(2) = 100*mean(pm(known)==yv(known));
    end
    auc = [NaN NaN];

    %% 9. ROC / AUC：女性為正類，改變分數門檻
    allScores = [sb sm];              % 第一欄 Bayes、第二欄 MLP
    if any(yv==1) && any(yv==-1)
        if k<=5
            figure(rocFig);
            subplot(2,3,k);
        else
            testFig = figure('Name','Independent test ROC');
        end
        hold on;
        for j = 1:2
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
                if j==1
                    writetable(rocTable,fullfile(out,'test_roc_bayes.csv'));
                else
                    writetable(rocTable,fullfile(out,'test_roc_mlp.csv'));
                end
            end
            if j==1
                plot(FPR,TPR,'b-','LineWidth',1.5);
            else
                plot(FPR,TPR,'r-','LineWidth',1.5);
            end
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
        legend(sprintf('Bayes (AUC=%.4f)',auc(1)),sprintf('MLP (AUC=%.4f)',auc(2)),'Random','Location','southeast');
        hold off;
    end

    %% 10. 重播每輪 MLP：計算 Loss 與 Accuracy，不更新任何參數
    if k<=5
        tv = 2*[yv==-1 yv==1]-1;      % 驗證目標，僅用於批改
        for e = 1:epochs
            ht = 1.716*tanh((2/3)*(x*W1hist(:,:,e)+b1hist(:,:,e)));
            ot = 1.716*tanh((2/3)*(ht*W2hist(:,:,e)+b2hist(:,:,e)));
            he = 1.716*tanh((2/3)*(xv*W1hist(:,:,e)+b1hist(:,:,e)));
            oe = 1.716*tanh((2/3)*(he*W2hist(:,:,e)+b2hist(:,:,e)));
            trainLoss = sum(sum((t-ot).^2))/(2*N); % 每筆平均平方誤差的一半
            valLoss = sum(sum((tv-oe).^2))/(2*Nv);
            trainPred = 2*(ot(:,2)>ot(:,1))-1;
            valPred = 2*(oe(:,2)>oe(:,1))-1;
            trainAcc = 100*mean(trainPred==ytr);
            valAcc = 100*mean(valPred==yv);
            history((k-1)*epochs+e,:) = [k e trainLoss trainAcc valLoss valAcc];
            if mod(e,printEvery)==0 || e==1 || e==epochs
                fprintf('Fold %d Epoch %d | Train loss %.6f acc %.2f%% | Val loss %.6f acc %.2f%%\n',k,e,trainLoss,trainAcc,valLoss,valAcc);
            end
        end
        gMt = -0.5*log(2*pi*varM)-(ztr-muM).^2/(2*varM)+log(priorM);
        gFt = -0.5*log(2*pi*varF)-(ztr-muF).^2/(2*varF)+log(priorF);
        bayesTrainAcc = 100*mean((2*(gFt>gMt)-1)==ytr);
        rows(2*k-1,:) = [k 2 N Nv K 1 acc(1) auc(1) bayesTrainAcc 5 featureTime+bayesTrainTime (projectionTime+bayesInferTime)/Nv];
        rows(2*k,:) = [k 4 N Nv K 1 acc(2) auc(2) trainAcc 4*H+2 featureTime+mlpTrainTime (projectionTime+mlpInferTime)/Nv];
        fprintf('Fold %d | K=%d | Bayes %.2f%% AUC %.4f | MLP %.2f%% AUC %.4f\n',k,K,acc(1),auc(1),acc(2),auc(2));
    else
        % 將數字預測轉成可直接閱讀的 Male / Female 文字
        bayesLabel = repmat("Male",Nv,1);
        bayesLabel(pb==1) = "Female";
        mlpLabel = repmat("Male",Nv,1);
        mlpLabel(pm==1) = "Female";
        truthLabel = repmat("Unknown",Nv,1);
        truthLabel(yv==-1) = "Male";
        truthLabel(yv==1) = "Female";
        % 逐張批改：未知答案不能被當成判錯
        bayesOK = known & (pb==yv);
        mlpOK = known & (pm==yv);
        bayesWrong = known & (pb~=yv);
        mlpWrong = known & (pm~=yv);
        bayesResult = repmat("Unknown",Nv,1);
        bayesResult(bayesOK) = "Correct";
        bayesResult(bayesWrong) = "Wrong";
        mlpResult = repmat("Unknown",Nv,1);
        mlpResult(mlpOK) = "Correct";
        mlpResult(mlpWrong) = "Wrong";
        testID = (1:Nv)';
        Ttest = table(testID,testNames,truthLabel,bayesLabel,bayesResult,mlpLabel,mlpResult,yv,pb,pm,sb,sm, ...
            'VariableNames',{'ID','Filename','TruthLabel','BayesLabel','BayesResult','MLPLabel','MLPResult','Truth','BayesPrediction','MLPPrediction','BayesScore','MLPScore'});
        Ttest.FaceStatus = testStatus;
        Ttest.FaceCount = testFaceCount;
        Ttest.LDAFeature = zv;
        writetable(Ttest,fullfile(out,'test_predictions.csv')); % 全部測試圖片
        writetable(Ttest(bayesWrong,:),fullfile(out,'test_bayes_wrong.csv'));
        writetable(Ttest(mlpWrong,:),fullfile(out,'test_mlp_wrong.csv'));
        writetable(Ttest(bayesOK,:),fullfile(out,'test_bayes_correct.csv'));
        writetable(Ttest(mlpOK,:),fullfile(out,'test_mlp_correct.csv'));
        writetable(Ttest(bayesWrong | mlpWrong,:),fullfile(out,'test_any_wrong.csv'));
        writetable(Ttest(~known,:),fullfile(out,'test_unknown.csv'));

        % 統計每個分類器答對、答錯數量，以及 Accuracy/AUC
        correct = [NaN;NaN];
        wrong = [NaN;NaN];
        if any(known)
            correct = [sum(bayesOK);sum(mlpOK)];
            wrong = [sum(bayesWrong);sum(mlpWrong)];
        end
        testResult = table([2;4],["LDA+Bayes";"LDA+MLP"],repmat(N,2,1),repmat(Nv,2,1),repmat(sum(known),2,1), ...
            repmat(sum(~known),2,1),repmat(sum(yv==-1),2,1),repmat(sum(yv==1),2,1), ...
            repmat(K,2,1),ones(2,1),correct,wrong,acc',auc',[5;4*H+2],[0;2],repmat(D+1,2,1), ...
            [featureTime+bayesTrainTime;featureTime+mlpTrainTime],(projectionTime+[bayesInferTime;mlpInferTime])/Nv, ...
            'VariableNames',{'Method','Classifier','Ntrain','Ntest','Nlabeled','Nunknown','Nmale','Nfemale','PCA_dim','LDA_dim','Correct','Wrong','Accuracy_pct','AUC','ClassifierParams','StandardizationParams','ProjectionParams','Train_sec','Infer_sec_per_image'});
        testResult.NAligned = repmat(sum(testStatus=="Aligned"),2,1);
        testResult.NFaceFallback = repmat(sum(testStatus=="NoFace_CenterFallback"),2,1);
        testResult.NEyeFallback = repmat(sum(testStatus=="NoEyes_FaceCropFallback"),2,1);
        testResult.NtrainOriginal = repmat(Noriginal,2,1);
        testResult.NtrainAdded = repmat(N-Noriginal,2,1);
        testResult.Augmentation_sec = repmat(augmentationTime,2,1);
        testResult.TrainWithAug_sec = testResult.Train_sec+augmentationTime;
        writetable(testResult,fullfile(out,'test_summary.csv'));

        % 保存獨立 test ROC；如果缺少兩類答案，移除過期圖表與座標
        if all(isfinite(auc))
            saveas(testFig,fullfile(out,'roc_test.png'));
        else
            oldFiles = ["roc_test.png" "test_roc_bayes.csv" "test_roc_mlp.csv"];
            for i = 1:numel(oldFiles)
                oldPath = fullfile(out,oldFiles(i));
                if isfile(oldPath)
                    delete(oldPath);
                end
            end
        end

        % 另外畫 test 正確率、答對/答錯數量、AUC，與五折圖分開
        if any(known)
            testMetricsFig = figure('Name','Independent test results','Color','w','Position',[100 100 1050 400]);
            subplot(1,3,1);
            bar(acc);
            ylim([0 110]);
            set(gca,'XTick',1:2,'XTickLabel',{'Bayes','MLP'});
            ylabel('Accuracy (%)');
            title(sprintf('Test accuracy (n=%d)',sum(known)));
            grid on;
            for j=1:2
                text(j,acc(j)+2,sprintf('%.2f%%',acc(j)),'HorizontalAlignment','center');
            end
            subplot(1,3,2);
            bar([correct wrong],'stacked');
            set(gca,'XTick',1:2,'XTickLabel',{'Bayes','MLP'});
            ylabel('Images');
            title('Test correct / wrong');
            legend('Correct','Wrong','Location','best');
            grid on;
            subplot(1,3,3);
            if all(isfinite(auc))
                bar(auc);
                ylim([0 1.1]);
                set(gca,'XTick',1:2,'XTickLabel',{'Bayes','MLP'});
                ylabel('AUC');
                title('Test AUC');
                grid on;
                for j=1:2
                    text(j,auc(j)+0.02,sprintf('%.4f',auc(j)),'HorizontalAlignment','center');
                end
            else
                axis off;
                text(0.5,0.5,'AUC requires both classes','HorizontalAlignment','center');
            end
            saveas(testMetricsFig,fullfile(out,'test_metrics.png'));
        else
            oldPath = fullfile(out,'test_metrics.png');
            if isfile(oldPath)
                delete(oldPath);
            end
        end
        fprintf('\n========== INDEPENDENT TEST RESULTS ==========\n');
        fprintf('Test images: %d | Labeled: %d | Unknown: %d\n',Nv,sum(known),sum(~known));
        fprintf('Male: %d | Female: %d\n',sum(yv==-1),sum(yv==1));
        if any(known)
            fprintf('Bayes: correct %d/%d | wrong %d | Accuracy %.2f%% | AUC %.4f\n',correct(1),sum(known),wrong(1),acc(1),auc(1));
            fprintf('MLP:   correct %d/%d | wrong %d | Accuracy %.2f%% | AUC %.4f\n',correct(2),sum(known),wrong(2),acc(2),auc(2));
        end
        if ~all(known)
            fprintf('Unknown test labels are excluded from accuracy and ROC/AUC.\n');
        end
        if ~all(isfinite(auc))
            fprintf('ROC/AUC requires labeled images from both classes.\n');
        end
        fprintf('\nBayes misclassified images:\n');
        disp(Ttest(bayesWrong,{'Filename','TruthLabel','BayesLabel','BayesResult'}));
        fprintf('MLP misclassified images:\n');
        disp(Ttest(mlpWrong,{'Filename','TruthLabel','MLPLabel','MLPResult'}));
        save(fullfile(out,'final_model.mat'),'Wopt','bias','mu','K','imageSize','muM','muF','varM','varF','priorM','priorF','zMean','zStd','W1','b1','W2','b2','aug','seed','Noriginal','N','Kmax','augmentationTime');
        disp(Ttest);
        disp(testResult);
        fprintf('Independent test files saved in: %s\n',out);
    end
    clear Xtr Xva W1hist b1hist W2hist b2hist
end

%% 11. 保存五折結果及學習曲線
T = array2table(rows,'VariableNames',{'Fold','Method','Ntrain','Nval','PCA_dim','LDA_dim','Accuracy_pct','AUC','TrainAccuracy_pct','ClassifierParams','Train_sec','Infer_sec_per_image'});
T.ProjectionParams = repmat(D+1,height(T),1); % 合併投影權重及偏置
T.StandardizationParams = 2*(T.Method==4);   % MLP 標準化參數
% 原 Train_sec 保留原定義（特徵學習 + 分類器）；新欄位含增強時間。
T.NtrainOriginal = augmentationStats(T.Fold,2);
T.NtrainAdded = augmentationStats(T.Fold,3);
T.Augmentation_sec = augmentationStats(T.Fold,5);
T.TrainWithAug_sec = T.Train_sec+T.Augmentation_sec;
writetable(T,fullfile(out,'cv_results.csv'));
assert(all(isfinite(pred(:))),'部分照片未完成折外預測');
Tpred = table(id,names,y,fold,pred(:,1),pred(:,2),score(:,1),score(:,2),'VariableNames',{'ID','Filename','Truth','Fold','BayesPrediction','MLPPrediction','BayesScore','MLPScore'});
Tpred.FaceStatus = trainStatus;
Tpred.FaceCount = trainFaceCount;
writetable(Tpred,fullfile(out,'cv_predictions.csv'));
summary = zeros(2,7);
for j = 1:2
    method = 2*j;
    r = T(T.Method==method,:);
    summary(j,:) = [method mean(r.Accuracy_pct) std(r.Accuracy_pct) 100*mean(pred(:,j)==y) mean(r.AUC) mean(r.Train_sec) mean(r.Infer_sec_per_image)];
end
S = array2table(summary,'VariableNames',{'Method','MeanAccuracy_pct','StdAccuracy_pct','OverallAccuracy_pct','MeanAUC','MeanTrain_sec','MeanInfer_sec_per_image'});
S.MeanAugmentation_sec = repmat(mean(augmentationStats(1:5,5)),2,1);
S.MeanTrainWithAug_sec = S.MeanTrain_sec+S.MeanAugmentation_sec;
writetable(S,fullfile(out,'cv_summary.csv'));
disp(S);                             % 方法2=Bayes，方法4=MLP
E = array2table(history,'VariableNames',{'Fold','Epoch','TrainLoss','TrainAccuracy_pct','ValLoss','ValAccuracy_pct'});
writetable(E,fullfile(out,'mlp_epoch_history.csv'));
saveas(rocFig,fullfile(out,'roc_cv.png'));
figure('Name','MLP learning curves');
for k = 1:5
    r = E(E.Fold==k,:);
    subplot(5,2,2*k-1);
    plot(r.Epoch,r.TrainLoss,'b',r.Epoch,r.ValLoss,'r');
    title(sprintf('Fold %d Loss',k));
    xlabel('Epoch');
    legend('Train','Val');
    subplot(5,2,2*k);
    plot(r.Epoch,r.TrainAccuracy_pct,'b',r.Epoch,r.ValAccuracy_pct,'r');
    ylim([0 100]);
    title(sprintf('Fold %d Accuracy',k));
    xlabel('Epoch');
end
saveas(gcf,fullfile(out,'mlp_learning.png'));

% 最後將獨立 test 的結果圖切換到前景，方便查看（不影響五折結果）
if runTest
    if exist('testMetricsFig','var') && isgraphics(testMetricsFig)
        figure(testMetricsFig);
    end
    if exist('testFig','var') && isgraphics(testFig)
        figure(testFig);
    end
end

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
