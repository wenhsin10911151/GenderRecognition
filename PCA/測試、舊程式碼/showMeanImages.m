clear;
clc;
close all;

% 1. 讀取訓練資料
[X, Y] = loadDataset('train', 'train_labels.csv');

% 2. 計算男性平均向量
men_meanVector = mean(X(Y == 0, :), 1);

% 3. 計算女性平均向量
women_meanVector = mean(X(Y == 1, :), 1);

% 4. 計算所有訓練圖片的平均向量
total_meanVector = mean(X, 1);

% 5. 確認平均向量大小
disp('Male mean vector:');
disp(size(men_meanVector));

disp('Female mean vector:');
disp(size(women_meanVector));

disp('Total mean vector:');
disp(size(total_meanVector));

% 6. 將向量還原成圖片
men_meanImage = reshape(men_meanVector, [640, 640, 3]);

women_meanImage = reshape(women_meanVector, [640, 640, 3]);

total_meanImage = reshape(total_meanVector, [640, 640, 3]);

% 7. 顯示平均影像
figure;

subplot(1, 3, 1);
imshow(men_meanImage);
title('Male Mean Image');

subplot(1, 3, 2);
imshow(women_meanImage);
title('Female Mean Image');

subplot(1, 3, 3);
imshow(total_meanImage);
title('Total Mean Image');
