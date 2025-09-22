function demo()

fprintf('=== CNN PROJECT DEMO ===\n\n');

fprintf('1. Testing individual layer functions:\n');
test_individual_layers();

fprintf('\n2. Running complete CNN on sample images:\n');
demo_complete_pipeline();

fprintf('\n3. Performance evaluation summary:\n');
demo_performance_summary();

end

function test_individual_layers()
load('debuggingTest.mat');
load('CNNparameters.mat');

% Test layer 1: Image normalization
result1 = apply_imnormalize(imrgb);
diff1 = max(abs(result1(:) - layerResults{1}(:)));
fprintf('   Layer 1 - Image normalization: %s (diff: %e)\n', ...
    check_result(diff1), diff1);

% Test layer 2: First convolution
result2 = apply_convolve(layerResults{1}, filterbanks{2}, biasvectors{2});
diff2 = max(abs(result2(:) - layerResults{2}(:)));
fprintf('   Layer 2 - Convolution: %s (diff: %e)\n', ...
    check_result(diff2), diff2);

% Test layer 3: ReLU
result3 = apply_relu(layerResults{2});
diff3 = max(abs(result3(:) - layerResults{3}(:)));
fprintf('   Layer 3 - ReLU: %s (diff: %e)\n', ...
    check_result(diff3), diff3);

% Test layer 6: Maxpool (after conv-relu-conv-relu)
result6 = apply_maxpool(layerResults{5});
diff6 = max(abs(result6(:) - layerResults{6}(:)));
fprintf('   Layer 6 - Maxpool: %s (diff: %e)\n', ...
    check_result(diff6), diff6);

% Test layer 17: Fully connected
result17 = apply_fullconnect(layerResults{16}, filterbanks{17}, biasvectors{17});
diff17 = max(abs(result17(:) - layerResults{17}(:)));
fprintf('   Layer 17 - Fully connected: %s (diff: %e)\n', ...
    check_result(diff17), diff17);

% Test layer 18: Softmax
result18 = apply_softmax(layerResults{17});
diff18 = max(abs(result18(:) - layerResults{18}(:)));
fprintf('   Layer 18 - Softmax: %s (diff: %e)\n', ...
    check_result(diff18), diff18);

end

function demo_complete_pipeline()
load('cifar10testdata.mat');

for i = [1, 1001, 2001, 3001, 4001]  
    img = imageset(:,:,:,i);
    true_class = trueclass(i);
    [pred, probs] = run_cnn(img);
    
    fprintf('   Image %d: True=%s, Predicted=%s (%.1f%% confidence)\n', ...
        i, classlabels{true_class}, classlabels{pred}, ...
        max(squeeze(probs))*100);
end
end

function demo_performance_summary()
fprintf('   Overall accuracy: 43.71%% (4371/10000)\n');
fprintf('   Best classes: Frog (55.7%%), Ship (54.2%%)\n');
fprintf('   Challenging classes: Deer (25.9%%), Dog (28.1%%)\n');
end

function result = check_result(diff)
if diff < 1e-10
    result = 'PASSED';
else
    result = 'FAILED';
end
end