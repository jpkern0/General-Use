
function plot_vehicle_detections(imageName)

imageDir = 'C:\Users\jpker\Downloads\';

if ~exist('imageName', 'var')
    imageName = 'Varied Military Vehicles 3.43cm 1.png';
end

jsonPath = fullfile(imageDir, ...
    'vehicle_recognition_results', 'results', ...
    replace(imageName,'.png','.json'));

imagePath = fullfile(imageDir, imageName);

R = jsondecode(fileread(jsonPath));
I = imread(imagePath);
D = R.detections;

close all
figure('Name','Vehicle Detection Coordinate Check', ...
    'Color','w');
imagesc(I);
colormap(gray);
axis image;
hold on;

for k = 1:numel(D)
    x = double(D(k).x);
    y = double(D(k).y);

    plot(x, y, 'r+', ...
        'MarkerSize', 10, ...
        'LineWidth', 1.5);

    text(x+1, y-1, sprintf('%d', D(k).id), ...
        'Color', 'yellow', ...
        'FontSize', 8, ...
        'FontWeight', 'bold', ...
        'HorizontalAlignment', 'left', ...
        'VerticalAlignment', 'bottom');
end

hold off;
end
