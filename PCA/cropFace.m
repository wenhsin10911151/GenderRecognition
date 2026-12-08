function [faceImg, bbox, roi] = cropFace(img, faceDetector)

% 1. 偵測人臉
bboxes = faceDetector(img);

% 2. 檢查是否成功偵測
if isempty(bboxes)
    error('FaceCrop:NoFace', '無法偵測到人臉');
end

% 3. 若偵測到多張臉，選擇面積最大者
areas = bboxes(:, 3) .* bboxes(:, 4);

[~, idx] = max(areas);

bbox = bboxes(idx, :);

if size(bboxes, 1) > 1
    warning('偵測到多張人臉，選擇面積最大者');
end

% 4. 取得人臉 Bounding Box
x = bbox(1);
y = bbox(2);
w = bbox(3);
h = bbox(4);

% 5. 設定臉部擷取比例
leftRatio   = 0.12;
rightRatio  = 0.12;
topRatio    = 0.18;
bottomRatio = 0.05;

% 6. 縮小擷取範圍
x1 = max(1, ceil(x + w * leftRatio));

x2 = min(size(img, 2), ...
    floor(x + w - 1 - w * rightRatio));

y1 = max(1, ceil(y + h * topRatio));

y2 = min(size(img, 1), ...
    floor(y + h - 1 - h * bottomRatio));

% 7. 確認擷取範圍有效
assert(x2 >= x1 && y2 >= y1, ...
    'Invalid face crop region');

% 8. 擷取人臉
faceImg = img(y1:y2, x1:x2, :);

% 9. 記錄實際擷取範圍
roi = [x1, y1, x2-x1+1, y2-y1+1];

end
