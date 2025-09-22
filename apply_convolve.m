function outarray = apply_convolve(inarray, filterbank, biasvals)

[N, M, D1] = size(inarray);
[R, C, ~, D2] = size(filterbank);

outarray = zeros(N, M, D2);

for l = 1:D2
    current_filter = filterbank(:, :, :, l);
    channel_sum = zeros(N, M);
    for k = 1:D1
        conv_result = imfilter(inarray(:,:,k), current_filter(:,:,k), 'conv', 'same');
        channel_sum = channel_sum + conv_result;
    end
    outarray(:, :, l) = channel_sum + biasvals(l);
end

end