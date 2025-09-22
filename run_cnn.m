function [predictions, probabilities] = run_cnn(input_image)

load('CNNparameters.mat');

% Initialize with input image
current_data = input_image;

% Layer 1: Image normalization
current_data = apply_imnormalize(current_data);

% Layer 2: Convolution
current_data = apply_convolve(current_data, filterbanks{2}, biasvectors{2});

% Layer 3: ReLU
current_data = apply_relu(current_data);

% Layer 4: Convolution  
current_data = apply_convolve(current_data, filterbanks{4}, biasvectors{4});

% Layer 5: ReLU
current_data = apply_relu(current_data);

% Layer 6: Maxpool
current_data = apply_maxpool(current_data);

% Layer 7: Convolution
current_data = apply_convolve(current_data, filterbanks{7}, biasvectors{7});

% Layer 8: ReLU
current_data = apply_relu(current_data);

% Layer 9: Convolution
current_data = apply_convolve(current_data, filterbanks{9}, biasvectors{9});

% Layer 10: ReLU
current_data = apply_relu(current_data);

% Layer 11: Maxpool
current_data = apply_maxpool(current_data);

% Layer 12: Convolution
current_data = apply_convolve(current_data, filterbanks{12}, biasvectors{12});

% Layer 13: ReLU
current_data = apply_relu(current_data);

% Layer 14: Convolution
current_data = apply_convolve(current_data, filterbanks{14}, biasvectors{14});

% Layer 15: ReLU
current_data = apply_relu(current_data);

% Layer 16: Maxpool
current_data = apply_maxpool(current_data);

% Layer 17: Fully Connected
current_data = apply_fullconnect(current_data, filterbanks{17}, biasvectors{17});

% Layer 18: Softmax
probabilities = apply_softmax(current_data);

% Get prediction
[~, predictions] = max(squeeze(probabilities));

end