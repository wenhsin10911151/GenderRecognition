function [foldID, groupID] = createFolds(filenames, Y)

n = numel(filenames);

assert(numel(Y) == n);
assert(all(ismember(Y, [0, 1])));

% 1. 建立人物群組編號
groupID = strings(n, 1);

for i = 1:n

    parts = split(filenames(i), '_');

    assert(numel(parts) == 3, ...
        '檔名格式錯誤');

    % 例如 man_46_1.png -> man_46
    groupID(i) = parts(1) + "_" + parts(2);

end

% 2. 取得不重複的男性及女性人物群組
maleGroups = unique(groupID(Y == 0));

femaleGroups = unique(groupID(Y == 1));

% 確認群組數量
assert(numel(maleGroups) == 50);
assert(numel(femaleGroups) == 50);

allGroups = unique(groupID);

for i = 1:numel(allGroups)

    idx = groupID == allGroups(i);

    assert(sum(idx) == 2, ...
        '每個人物群組應該有兩張圖片');

    assert(numel(unique(Y(idx))) == 1, ...
        '同一群組的 Label 不一致');

end

% 3. 固定亂數種子
rng(42, 'twister');

% 4. 隨機排列人物群組
maleGroups = maleGroups( ...
    randperm(numel(maleGroups)));

femaleGroups = femaleGroups( ...
    randperm(numel(femaleGroups)));

% 5. 建立每張圖片的 Fold 編號
foldID = zeros(n, 1);

% 6. 將男女群組平均分配到五折
for fold = 1:5

    startIdx = (fold - 1) * 10 + 1;
    endIdx = fold * 10;

    selectedMale = maleGroups(startIdx:endIdx);

    selectedFemale = femaleGroups(startIdx:endIdx);

    selectedGroups = [selectedMale; selectedFemale];

    idx = ismember(groupID, selectedGroups);

    foldID(idx) = fold;

end

assert(all(ismember(foldID, 1:5)), ...
    '存在尚未分配 Fold 的圖片');

end
