function outarray = apply_softmax(inarray)
input_vec = squeeze(inarray);
D = length(input_vec);

alpha = max(input_vec);
numerator = exp(input_vec - alpha);
denominator = sum(numerator);
output_vec = numerator / denominator;

outarray = reshape(output_vec, size(inarray));

end

