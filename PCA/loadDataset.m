
function [X, Y, filenames] = loadDataset(inputFolder, labelFile)

% 1. 讀取圖片與標籤清單
imageFiles = dir(fullfile(inputFolder, '*.png'));
filenames = string({imageFiles.name})';


T = readtable(labelFile, ...
    'Delimiter', ',', ...
    'TextType', 'string', ...
    'ReadVariableNames', true);

assert(all(ismember({'filename', 'label'}, ...
    T.Properties.VariableNames)), ...
    'CSV 必須包含 filename 和 label 欄位');

n = numel(imageFiles);

assert(n > 0, '找不到 PNG 圖片');

% 確認標籤與圖片一一對應
assert(height(T) == n, '圖片與標籤數量不同');

assert(numel(unique(T.filename)) == n, ...
    '標籤清單含有重複檔名');

assert(isnumeric(T.label) && ...
    all(ismember(T.label, [0, 1])), ...
    'Label 必須是 0 或 1');

% 2. 設定圖片大小
targetSize = [640, 640];

d = 640 * 640 * 3;

% 3. 預先配置記憶體
X = zeros(n, d, 'single');
Y = zeros(n, 1);

% 4. 逐一讀取圖片
for i = 1:n

    fileName = fullfile(inputFolder, ...
        imageFiles(i).name);

    [img, map] = imread(fileName);

    % 處理索引色 PNG
    if ~isempty(map)
        img = ind2rgb(img, map);
    end

    % 若為灰階圖片，轉換成三個通道
    if size(img, 3) == 1
        img = repmat(img, [1, 1, 3]);
    end

    assert(size(img, 3) == 3, ...
        '圖片必須為 RGB 或灰階影像');

    % 調整大小
    img = imresize(img, targetSize);

    % 正規化到 [0, 1]
    if isinteger(img)
        img = single(img) / single(intmax(class(img)));
    else
        img = single(img);
    end

    % 展平成 Row Vector
    vec = img(:)';

    X(i, :) = vec;

    % 根據檔名尋找正確 Label
    idx = T.filename == string(imageFiles(i).name);

    assert(nnz(idx) == 1, '找不到對應標籤');

    Y(i) = T.label(idx);

    fprintf('%d/%d: %s 完成\n', ...
        i, n, imageFiles(i).name);
end

end
