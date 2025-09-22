function outarray = apply_maxpool(inarray)

[rows, cols, channels] = size(inarray);
out_rows = rows / 2;
out_cols = cols / 2;
outarray = zeros(out_rows, out_cols, channels);

for c = 1:channels
    for i = 1:out_rows
        for j = 1:out_cols
            row_start = 2*i - 1;
            row_end = 2*i;
            col_start = 2*j - 1;
            col_end = 2*j;
            block = inarray(row_start:row_end, col_start:col_end, c);
            outarray(i, j, c) = max(block(:));
        end
    end
end

end