%使用 Gram Matrix

function [coeff, mu, explained] = fitPCA(X, k)

% n: 樣本數量
% d: 原始特徵維度
[n, d] = size(X);

assert(n >= 2 && k >= 1 && k == floor(k));

% 1. 計算平均向量
mu = mean(X, 1, 'double');

% 2. 計算 Gram Matrix G = A * A'
G = zeros(n, n);

blockSize = 8192;

for startCol = 1:blockSize:d

    idx = startCol:min(startCol + blockSize - 1, d);

    % 取出一個區塊並中心化
    Ablock = double(X(:, idx)) - mu(idx);

    % 累加 Gram Matrix
    G = G + Ablock * Ablock';

end

% 避免浮點誤差造成矩陣不完全對稱
G = (G + G') / 2;

% 3. 計算 Eigenvalues 和 Eigenvectors
[U, D] = eig(G);

% 4. Eigenvalues 由大到小排列
[lambda, order] = sort(diag(D), 'descend');

U = U(:, order);

assert(lambda(1) > 0, '資料沒有有效變異量');

% 5. 過濾接近零的 Eigenvalues
tol = n * eps(lambda(1));

effectiveRank = sum(lambda > tol);

% 防止 PCA 維度超過理論及數值上限
k = min([k, n - 1, d, effectiveRank]);

assert(k >= 1, '沒有有效的 PCA 主成分');

% 6. 計算投影方向
V = U(:, 1:k) ./ sqrt(lambda(1:k))';

coeff = zeros(d, k, 'single');

for startCol = 1:blockSize:d

    idx = startCol:min(startCol + blockSize - 1, d);

    Ablock = double(X(:, idx)) - mu(idx);

    coeff(idx, :) = single(Ablock' * V);

end

% 7. 計算各主成分解釋變異量百分比
explained = 100 * lambda(1:k) / sum(max(lambda, 0));

end
