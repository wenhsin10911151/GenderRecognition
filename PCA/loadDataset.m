function [X, Y, filenames] = loadDataset(inputFolder, labelFile)

    %% 1. 讀取圖片及標籤

    imageFiles = dir(fullfile(inputFolder, '*.png'));

    filenames = string({imageFiles.name})';

    T = readtable(labelFile, ...
    'Delimiter', ',', ...
    'ReadVariableNames', true, ...
    'TextType', 'string');

    % 顯示讀取結果
    disp('CSV file path:');
    disp(fullfile(pwd, labelFile));

    disp('CSV variable names:');
    disp(T.Properties.VariableNames);

    disp(head(T));
    %
    
    % 檢查 CSV 欄位
    n = numel(imageFiles);

    assert(n > 0, '找不到 PNG 圖片');

    assert(height(T) == n, ...
        '圖片與標籤數量不同');

    assert(numel(unique(T.filename)) == n, ...
        '標籤清單含有重複檔名');

    assert(isnumeric(T.label) && ...
        all(ismember(T.label, [0, 1])), ...
        'Label 必須是 0 或 1');


    %% 2. 設定灰階影像尺寸

    targetSize = [640, 640];

    d = prod(targetSize);


    %% 3. 預先配置記憶體

    X = zeros(n, d, 'single');

    Y = zeros(n, 1);


    %% 4. 建立人臉偵測器

    faceDetector = vision.CascadeObjectDetector( ...
        'FrontalFaceCART');


    %% 5. 逐一處理圖片

    for i = 1:n

        fileName = fullfile(inputFolder, ...
                            imageFiles(i).name);

        % 5.1 讀取圖片
        [img, map] = imread(fileName);

        % 5.2 處理索引色圖片
        if ~isempty(map)
            img = ind2rgb(img, map);
        end

        % 5.3 RGB 轉灰階
        if size(img, 3) == 3
            img = rgb2gray(img);
        end

        assert(size(img, 3) == 1, ...
            '圖片必須為灰階影像');

        % 5.4 擷取人臉
        try
            img = cropFace(img, faceDetector);
        catch ME
            error('人臉擷取失敗：%s\n原因：%s', ...
                fileName, ME.message);
        end

        % 5.5 統一尺寸
        img = imresize(img, targetSize);

        % 5.6 正規化
        img = im2single(img);

        % 5.7 向量化
        vec = img(:)';

        % 5.8 儲存影像特徵
        X(i, :) = vec;

        % 5.9 尋找對應 Label
        idx = T.filename == filenames(i);

        assert(nnz(idx) == 1, ...
            '找不到對應標籤');

        Y(i) = T.label(idx);

        fprintf('%d/%d: %s - Face cropped\n', ...
                i, n, imageFiles(i).name);

    end

    disp('All images processed successfully!');

end
