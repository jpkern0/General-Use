
function plot_vehicle_detections(imageName)
% Display vehicle detections with identification and recognition labels.
% No changes to detection results or JSON files.

imageDir = 'C:\Users\jpker\Downloads\';

if nargin < 1 || isempty(imageName)
    imageName = 'Varied Military Vehicles 3.43cm 1.png';
end

jsonPath = fullfile(imageDir, ...
    'vehicle_recognition_results', 'results', ...
    replace(imageName,'.png','.json'));

imagePath = fullfile(imageDir,imageName);

R = jsondecode(fileread(jsonPath));
I = imread(imagePath);
D = R.detections;

if iscell(D)
    D = [D{:}];
end

close all;

fig = figure( ...
    'Name',imageName, ...
    'Color','w', ...
    'Position',[100 100 1500 850]);

% Image on the left.
ax = axes('Parent',fig, ...
    'Units','normalized', ...
    'Position',[0.04 0.08 0.63 0.84]);

image(ax,I);
colormap(ax,gray);
axis(ax,'image','off');
hold(ax,'on');

% Classification table on the right.
n = numel(D);
tableData = cell(n,3);

for k = 1:n

    x = double(D(k).x);
    y = double(D(k).y);

    if isfield(D,'id') && ~isempty(D(k).id)
        id = double(D(k).id);
    else
        id = k;
    end

    identification = char(string(D(k).detection));
    recognition = char(string(D(k).recognition));

    % Preserve original crosses and numeric labels.
    plot(ax,x,y,'r+', ...
        'MarkerSize',10, ...
        'LineWidth',1.5);

    text(ax,x+1,y-1,sprintf('%d',id), ...
        'Color','yellow', ...
        'FontSize',8, ...
        'FontWeight','bold', ...
        'HorizontalAlignment','left', ...
        'VerticalAlignment','bottom');

    tableData{k,1} = id;
    tableData{k,2} = identification;
    tableData{k,3} = recognition;
end

hold(ax,'off');

title(ax,sprintf('%s - %d detections',imageName,n), ...
    'Interpreter','none','FontSize',16);

uitable('Parent',fig, ...
    'Units','normalized', ...
    'Position',[0.69 0.08 0.30 0.84], ...
    'Data',tableData, ...
    'ColumnName',{'ID','Identification','Recognition'}, ...
    'ColumnWidth',{45,100,230}, ...
    'RowName',[], ...
    'FontSize',11);

end
