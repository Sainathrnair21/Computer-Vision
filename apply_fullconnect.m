function outarray = apply_fullconnect(inarray, filterbank, biasvals)

[N, M, D1] = size(inarray);
[~, ~, ~, D2] = size(filterbank);

outarray = zeros(1, 1, D2);
for l = 1:D2
    current_filter = filterbank(:, :, :, l);
    dot_product = sum(sum(sum(inarray .* current_filter)));
    outarray(1, 1, l) = dot_product + biasvals(l);
end

end