clear;
clc;
close all;

%% 1. 取得測試圖片

imageFiles = dir(fullfile('train', '*.png'));

assert(~isempty(imageFiles));

%可以修改以下這行，測試不同圖片：
fileName = fullfile('train', imageFiles(1).name);

[img, map] = imread(fileName);

if ~isempty(map)
    img = ind2rgb(img, map);
end

%% 2. 轉換灰階

if size(img, 3) == 3
    grayImg = rgb2gray(img);
else
    grayImg = img;
end

%% 3. 建立人臉偵測器

faceDetector = vision.CascadeObjectDetector( ...
    'FrontalFaceCART');

%% 4. 擷取人臉

[faceImg, bbox, roi] = cropFace( ...
    grayImg, faceDetector);

%% 5. Resize

faceResized = imresize(faceImg, [640, 640]);

%% 6. 顯示處理結果

figure;

subplot(2, 2, 1);
imshow(img);
title('Original Image');

subplot(2, 2, 2);
imshow(grayImg);
title('Face Detection');

hold on;

rectangle('Position', bbox, ...
    'EdgeColor', 'g', ...
    'LineWidth', 2);

rectangle('Position', roi, ...
    'EdgeColor', 'y', ...
    'LineWidth', 2);

hold off;

subplot(2, 2, 3);
imshow(faceImg);
title('Cropped Face');

subplot(2, 2, 4);
imshow(faceResized);
title('Resized Face');

%% 7. 檢查影像大小

disp('Cropped face size:');
disp(size(faceImg));

disp('Resized face size:');
disp(size(faceResized));

assert(isequal(size(faceResized), [640, 640]));

disp('Face cropping test passed!');
