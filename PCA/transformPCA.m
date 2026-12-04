%它的數學效果與下面這行相同，只是採用分區塊的方式降低大型暫存矩陣的記憶體需求
% Z = (X - mu) * coeff;

function Z = transformPCA(X, coeff, mu)

[n, d] = size(X);

k = size(coeff, 2);

assert(size(coeff, 1) == d);
assert(numel(mu) == d);

Z = zeros(n, k);

blockSize = 8192;

for startCol = 1:blockSize:d

    idx = startCol:min(startCol + blockSize - 1, d);

    Ablock = double(X(:, idx)) - mu(idx);

    Z = Z + Ablock * double(coeff(idx, :));

end

end
