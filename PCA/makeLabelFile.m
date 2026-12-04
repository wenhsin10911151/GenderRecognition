clear;
clc;

% 1. 設定資料夾
inputFolder = 'train';

% 2. 讀取所有圖片檔名
imageFiles = dir(fullfile(inputFolder, '*.png'));

n = numel(imageFiles);

assert(n == 200, '圖片數量不是 200 張');

% 3. 建立檔名與標籤
filename = string({imageFiles.name})';

label = zeros(n, 1);

% 4. 根據檔名建立 Label
for i = 1:n

    if startsWith(filename(i), 'man_')

        label(i) = 0;

    elseif startsWith(filename(i), 'woman_')

        label(i) = 1;

    else

        error('無法辨識的檔名：%s', filename(i));

    end

end

% 5. 檢查男女圖片數量
assert(sum(label == 0) == 100);
assert(sum(label == 1) == 100);

% 6. 明確指定 Table 欄位名稱
T = table(filename, label, ...
    'VariableNames', {'filename', 'label'});

% 7. 儲存 CSV
writetable(T, 'train_labels.csv');

% 8. 檢查結果
disp(head(T));

disp(T.Properties.VariableNames);

fprintf('圖片總數：%d\n', n);
fprintf('男性數量：%d\n', sum(label == 0));
fprintf('女性數量：%d\n', sum(label == 1));

disp('Label 建立完成！');
