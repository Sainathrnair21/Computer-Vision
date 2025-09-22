function evaluate_cnn()

load('cifar10testdata.mat');
confusion_matrix = zeros(10, 10);
num_images = size(imageset, 4);
correct_predictions = 0;

for i = 1:num_images
    current_image = imageset(:,:,:,i);
    true_class = trueclass(i);
    
    [predicted_class, ~] = run_cnn(current_image);
    
    confusion_matrix(true_class, predicted_class) = confusion_matrix(true_class, predicted_class) + 1;
    if predicted_class == true_class
        correct_predictions = correct_predictions + 1;
    end
end

accuracy = correct_predictions / num_images;

fprintf('=== CNN PERFORMANCE RESULTS ===\n');
fprintf('Total images tested: %d\n', num_images);
fprintf('Correct predictions: %d\n', correct_predictions);
fprintf('Overall accuracy: %.2f%%\n', accuracy * 100);

fprintf('\nConfusion Matrix:\n');
fprintf('Rows = True Class, Columns = Predicted Class\n');

for i = 1:10
    fprintf('%s ', classlabels{i});
end
fprintf('\n\n');
for i = 1:10
    fprintf('%-12s: ', classlabels{i});
    for j = 1:10
        fprintf('%4d ', confusion_matrix(i,j));
    end
    fprintf('\n');
end

fprintf('\nPer-class accuracy:\n');
for i = 1:10
    class_total = sum(confusion_matrix(i,:));
    class_correct = confusion_matrix(i,i);
    class_accuracy = class_correct / class_total * 100;
    fprintf('%-12s: %6.2f%% (%d/%d)\n', classlabels{i}, class_accuracy, class_correct, class_total);
end

end